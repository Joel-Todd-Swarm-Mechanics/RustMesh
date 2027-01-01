// SPDX-License-Identifier: Apache-2.0
//! Live Multi-Turn Coding-Agent KV Session Persistence (`<40 ms` Cold Resume).
//!
//! Bridges `llama-server`'s `--slot-save-path` (`/slots/{id}?action=save|restore`) with our
//! pure-Rust `ByteShuffle + ZipNN + LZ4` on-disk codec so long coding-agent conversations
//! (Claude Code, Cursor, Cline, OpenWebUI, `x-rustmesh-session-id`) can snapshot their warm
//! KV state to NVMe and cold-resume across model swaps or restarts with zero redundant prefill.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PersistedKvSessionMeta {
    pub session_id: String,
    pub model: String,
    pub slot_id: u32,
    pub tokens_saved: u64,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub compression_ratio_x: f64,
    pub encoding: String,
    pub save_ms: f64,
    pub last_cold_resume_ms: Option<f64>,
    pub created_at_utc: String,
    pub updated_at_utc: String,
}

pub(crate) fn kv_slots_root_dir() -> PathBuf {
    let dir = crate::runtime_dir_path().join("kv_slots");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn sanitize_session_id(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err("Invalid session_id (use 1..=64 ASCII alphanumeric, '-', '_', or '.').".into());
    }
    Ok(trimmed.to_string())
}

fn list_kv_session_records() -> Vec<PersistedKvSessionMeta> {
    let root = kv_slots_root_dir();
    let Ok(entries) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for ent in entries.flatten() {
        let p = ent.path();
        if p.extension().and_then(|e| e.to_str()) != Some("meta") {
            continue;
        }
        if let Ok(raw) = std::fs::read_to_string(&p) {
            if let Ok(meta) = serde_json::from_str::<PersistedKvSessionMeta>(&raw) {
                out.push(meta);
            }
        }
    }
    out.sort_by(|a, b| b.updated_at_utc.cmp(&a.updated_at_utc));
    out
}

pub(crate) fn autoswap_session_id_for_model(model_alias: &str) -> String {
    let clean_alias = model_alias.trim();
    let slug: String = clean_alias
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .chars()
        .take(36)
        .collect();
    let hash = blake3::hash(clean_alias.to_ascii_lowercase().as_bytes()).to_hex();
    let short_hash = &hash[..8];
    if slug.is_empty() {
        format!("autoswap-{short_hash}")
    } else {
        format!("autoswap-{slug}-{short_hash}")
    }
}

pub(crate) fn has_persisted_kv_session(session_id: &str) -> bool {
    let Ok(clean) = sanitize_session_id(session_id) else {
        return false;
    };
    kv_slots_root_dir().join(format!("{clean}.rmkv")).is_file()
}

fn supports_llama_slot_save_restore(engine: crate::process_supervisor::RealEngineKind) -> bool {
    matches!(
        engine,
        crate::process_supervisor::RealEngineKind::LlamaServer
            | crate::process_supervisor::RealEngineKind::LlamaServerRpc
    )
}

fn resolve_active_kv_worker(
    st: &DaemonState,
    requested_worker_id: Option<&str>,
) -> Option<(String, u16, String)> {
    let mut sup = st.supervisor.lock().ok()?;
    let workers = sup.list_workers();
    if let Some(wid) = requested_worker_id.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(w) = workers
            .iter()
            .find(|w| w.worker_id == wid && w.ready && supports_llama_slot_save_restore(w.engine))
        {
            return Some((w.worker_id.clone(), w.port, w.served_model_alias.clone()));
        }
    }
    workers
        .into_iter()
        .find(|w| w.ready && supports_llama_slot_save_restore(w.engine))
        .map(|w| (w.worker_id, w.port, w.served_model_alias))
}

/// `GET /v1/rustmesh/kv-sessions`: Lists all persisted multi-turn compressed KV sessions.
pub(crate) async fn kv_sessions_list_handler(State(_st): State<DaemonState>) -> Json<Value> {
    let sessions = tokio::task::spawn_blocking(list_kv_session_records)
        .await
        .unwrap_or_default();
    let total_raw_bytes: u64 = sessions.iter().map(|s| s.raw_bytes).sum();
    let total_comp_bytes: u64 = sessions.iter().map(|s| s.compressed_bytes).sum();
    let avg_ratio = if total_comp_bytes > 0 {
        ((total_raw_bytes as f64 / total_comp_bytes as f64) * 100.0).round() / 100.0
    } else {
        1.0
    };
    Json(json!({
        "ok": true,
        "slots_dir": kv_slots_root_dir().display().to_string(),
        "session_count": sessions.len(),
        "total_raw_mib": (((total_raw_bytes as f64) / 1_048_576.0) * 100.0).round() / 100.0,
        "total_compressed_mib": (((total_comp_bytes as f64) / 1_048_576.0) * 100.0).round() / 100.0,
        "aggregate_compression_ratio_x": avg_ratio,
        "sessions": sessions,
        "checked_at_utc": utc_now(),
    }))
}

/// Reusable async KV slot snapshot helper shared by `/v1/rustmesh/kv-sessions/save` and
/// automatic cluster-wide model hot-swap eviction (`F1`).
pub(crate) async fn save_kv_session_for_worker(
    st: &DaemonState,
    raw_session_id: &str,
    slot_id: u32,
    worker_id: &str,
    port: u16,
    model_alias: &str,
) -> Result<PersistedKvSessionMeta, String> {
    let session_id = sanitize_session_id(raw_session_id)?;
    let t0 = Instant::now();
    let raw_bin_name = format!("{session_id}.raw.bin");
    let save_url = format!("http://127.0.0.1:{port}/slots/{slot_id}?action=save");
    let resp = st
        .http_client
        .post(&save_url)
        .timeout(Duration::from_secs(30))
        .json(&json!({ "filename": raw_bin_name }))
        .send()
        .await
        .map_err(|e| format!("Failed contacting worker '{worker_id}' slot save API: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let txt = resp.text().await.unwrap_or_default();
        return Err(format!("Worker slot save failed (HTTP {code}): {}", txt.trim()));
    }
    let save_body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    let tokens_saved = save_body
        .get("n_saved")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let root = kv_slots_root_dir();
    let raw_path = root.join(&raw_bin_name);
    let comp_path = root.join(format!("{session_id}.rmkv"));
    let meta_path = root.join(format!("{session_id}.meta"));
    let sid_c = session_id.clone();
    let model_c = model_alias.to_string();

    let meta = tokio::task::spawn_blocking(move || -> Result<PersistedKvSessionMeta, String> {
        let raw_bytes = std::fs::read(&raw_path)
            .map_err(|e| format!("Failed reading saved slot file '{}': {e}", raw_path.display()))?;
        let raw_len = raw_bytes.len() as u64;
        let mut wire = Vec::new();
        let mut s1 = Vec::new();
        let mut s2 = Vec::new();
        let enc = rustmesh_net::encode_rpc_frame(
            &raw_bytes,
            rustmesh_net::RpcWireCodec::AdaptiveByteShuffleLz4,
            &mut wire,
            &mut s1,
            &mut s2,
        );
        let tmp_comp = comp_path.with_extension("rmkv.tmp");
        std::fs::write(&tmp_comp, &wire)
            .map_err(|e| format!("Failed writing compressed KV session: {e}"))?;
        if comp_path.exists() {
            let _ = std::fs::remove_file(&comp_path);
        }
        std::fs::rename(&tmp_comp, &comp_path)
            .map_err(|e| format!("Failed promoting compressed KV session: {e}"))?;
        let _ = std::fs::remove_file(&raw_path);

        let comp_len = wire.len() as u64;
        let ratio = if comp_len > 0 {
            ((raw_len as f64 / comp_len as f64) * 100.0).round() / 100.0
        } else {
            1.0
        };
        let now_str = utc_now();
        let save_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
        let meta = PersistedKvSessionMeta {
            session_id: sid_c,
            model: model_c,
            slot_id,
            tokens_saved,
            raw_bytes: raw_len,
            compressed_bytes: comp_len,
            compression_ratio_x: ratio,
            encoding: enc.as_str().to_string(),
            save_ms,
            last_cold_resume_ms: None,
            created_at_utc: now_str.clone(),
            updated_at_utc: now_str,
        };
        let meta_json = serde_json::to_string_pretty(&meta)
            .map_err(|e| format!("Failed serializing KV session metadata: {e}"))?;
        std::fs::write(&meta_path, meta_json)
            .map_err(|e| format!("Failed writing KV session metadata: {e}"))?;
        Ok(meta)
    })
    .await
    .map_err(|e| format!("KV save task failed: {e}"))??;

    crate::routes_diagnostics::invalidate_horizon_kv_status_cache();
    crate::ws_stream::invalidate_ws_slow_section_cache(&st.mesh_hub.identity.node_id);
    let _ = st.ws_notify.send(());
    Ok(meta)
}

/// Reusable async KV slot cold-resume helper shared by `/v1/rustmesh/kv-sessions/restore` and
/// automatic post-hot-swap slot restoration (`F1`).
pub(crate) async fn restore_kv_session_for_worker(
    st: &DaemonState,
    raw_session_id: &str,
    slot_id: u32,
    port: u16,
) -> Result<(String, u64, usize, f64), String> {
    let session_id = sanitize_session_id(raw_session_id)?;
    let t0 = Instant::now();
    let root = kv_slots_root_dir();
    let comp_path = root.join(format!("{session_id}.rmkv"));
    let raw_bin_name = format!("{session_id}.restore.bin");
    let raw_path = root.join(&raw_bin_name);
    let raw_path_c = raw_path.clone();

    let restored_bytes = tokio::task::spawn_blocking(move || -> Result<usize, String> {
        let wire = std::fs::read(&comp_path)
            .map_err(|e| format!("KV session archive '{}' not found: {e}", comp_path.display()))?;
        if wire.len() < 8 || &wire[0..2] != b"RM" {
            return Err("Corrupt compressed KV session header.".into());
        }
        let enc = match wire[2] {
            0x00 => rustmesh_net::FrameEncoding::Raw,
            0x01 => rustmesh_net::FrameEncoding::Lz4,
            0x02 => rustmesh_net::FrameEncoding::ByteShuffle2Lz4,
            0x03 => rustmesh_net::FrameEncoding::ByteShuffle4Lz4,
            0x04 => rustmesh_net::FrameEncoding::Bf16ExpPack,
            0x05 => rustmesh_net::FrameEncoding::Fp16ExpPack,
            other => return Err(format!("Unsupported KV session frame encoding 0x{other:02x}")),
        };
        let payload_len = u32::from_le_bytes([wire[4], wire[5], wire[6], wire[7]]) as usize;
        if wire.len() < 8 + payload_len {
            return Err("Truncated compressed KV session archive.".into());
        }
        let mut plain = Vec::new();
        let mut scratch = Vec::new();
        rustmesh_net::decode_rpc_frame_payload(
            enc,
            &wire[8..8 + payload_len],
            &mut plain,
            &mut scratch,
        )?;
        std::fs::write(&raw_path_c, &plain)
            .map_err(|e| format!("Failed writing restored KV slot file: {e}"))?;
        Ok(plain.len())
    })
    .await
    .map_err(|e| format!("Decompress task failed: {e}"))??;

    let restore_url = format!("http://127.0.0.1:{port}/slots/{slot_id}?action=restore");
    let resp = st
        .http_client
        .post(&restore_url)
        .timeout(Duration::from_secs(30))
        .json(&json!({ "filename": raw_bin_name }))
        .send()
        .await;
    let _ = tokio::fs::remove_file(&raw_path).await;

    match resp {
        Ok(r) if r.status().is_success() => {
            let body: Value = r.json().await.unwrap_or_else(|_| json!({}));
            let resume_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
            let tokens_restored = body.get("n_restored").and_then(Value::as_u64).unwrap_or(0);
            let meta_path = root.join(format!("{session_id}.meta"));
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(raw) = std::fs::read_to_string(&meta_path) {
                    if let Ok(mut m) = serde_json::from_str::<PersistedKvSessionMeta>(&raw) {
                        m.last_cold_resume_ms = Some(resume_ms);
                        m.updated_at_utc = utc_now();
                        if let Ok(txt) = serde_json::to_string_pretty(&m) {
                            let _ = std::fs::write(&meta_path, txt);
                        }
                    }
                }
            })
            .await;
            crate::ws_stream::invalidate_ws_slow_section_cache(&st.mesh_hub.identity.node_id);
            let _ = st.ws_notify.send(());
            Ok((session_id, tokens_restored, restored_bytes, resume_ms))
        }
        Ok(r) => {
            let code = r.status().as_u16();
            let txt = r.text().await.unwrap_or_default();
            Err(format!("Worker slot restore failed (HTTP {code}): {}", txt.trim()))
        }
        Err(e) => Err(format!("Failed contacting worker slot restore API: {e}")),
    }
}

/// `POST /v1/rustmesh/kv-sessions/save`: Snapshots a live `llama-server` slot's KV state and
/// stores it losslessly compressed (`ByteShuffle + ZipNN + LZ4`) to NVMe.
pub(crate) async fn kv_sessions_save_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let sid_raw = payload
        .get("session_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    let slot_id = payload
        .get("slot_id")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(64) as u32;
    let worker_hint = payload.get("worker_id").and_then(Value::as_str);
    let Some((worker_id, port, model_alias)) = resolve_active_kv_worker(&st, worker_hint) else {
        return Json(json!({
            "ok": false,
            "error": "No ready managed llama-server worker running to snapshot KV slot state from.",
        }));
    };
    let effective_sid = if sid_raw.trim().is_empty() {
        autoswap_session_id_for_model(&model_alias)
    } else {
        sid_raw.trim().to_string()
    };

    match save_kv_session_for_worker(&st, &effective_sid, slot_id, &worker_id, port, &model_alias)
        .await
    {
        Ok(meta) => {
            let msg = format!(
                "Saved KV session '{}' ({} tokens, {:.2} MiB -> {:.2} MiB, {:.2}x via {}) in {:.1} ms.",
                meta.session_id,
                meta.tokens_saved,
                meta.raw_bytes as f64 / 1_048_576.0,
                meta.compressed_bytes as f64 / 1_048_576.0,
                meta.compression_ratio_x,
                meta.encoding,
                meta.save_ms
            );
            Json(json!({
                "ok": true,
                "worker_id": worker_id,
                "session": meta,
                "message": msg,
            }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e })),
    }
}

/// `POST /v1/rustmesh/kv-sessions/restore`: Decompresses a saved KV session from NVMe and
/// restores it directly into an active `llama-server` slot (`<40 ms` warm resume).
pub(crate) async fn kv_sessions_restore_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let sid_raw = payload
        .get("session_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    let slot_id = payload
        .get("slot_id")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(64) as u32;
    let worker_hint = payload.get("worker_id").and_then(Value::as_str);
    let Some((worker_id, port, _model_alias)) = resolve_active_kv_worker(&st, worker_hint) else {
        return Json(json!({
            "ok": false,
            "error": "No ready managed llama-server worker running to restore KV session into.",
        }));
    };

    match restore_kv_session_for_worker(&st, sid_raw, slot_id, port).await {
        Ok((session_id, tokens_restored, restored_bytes, resume_ms)) => {
            let msg = format!(
                "Cold-resumed KV session '{session_id}' ({tokens_restored} tokens, {:.2} MiB) into slot {slot_id} in {resume_ms:.1} ms.",
                restored_bytes as f64 / 1_048_576.0
            );
            Json(json!({
                "ok": true,
                "session_id": session_id,
                "worker_id": worker_id,
                "slot_id": slot_id,
                "tokens_restored": tokens_restored,
                "restored_bytes": restored_bytes,
                "cold_resume_ms": resume_ms,
                "message": msg,
            }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e })),
    }
}

/// `POST /v1/rustmesh/kv-sessions/delete`: Instantly removes a saved KV session off the async hot path.
pub(crate) async fn kv_sessions_delete_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let sid_raw = payload
        .get("session_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    let session_id = match sanitize_session_id(sid_raw) {
        Ok(s) => s,
        Err(e) => return Json(json!({ "ok": false, "error": e })),
    };
    let sid_c = session_id.clone();
    let existed = tokio::task::spawn_blocking(move || {
        let root = kv_slots_root_dir();
        let comp_path = root.join(format!("{sid_c}.rmkv"));
        let meta_path = root.join(format!("{sid_c}.meta"));
        let existed = comp_path.is_file() || meta_path.is_file();
        let _ = std::fs::remove_file(&meta_path);
        if comp_path.is_file() {
            let tomb = root.join(format!(".deleting_{sid_c}_{}.rmkv", now_epoch_s()));
            if std::fs::rename(&comp_path, &tomb).is_ok() {
                let _ = std::fs::remove_file(&tomb);
            } else {
                let _ = std::fs::remove_file(&comp_path);
            }
        }
        existed
    })
    .await
    .unwrap_or(false);
    crate::routes_diagnostics::invalidate_horizon_kv_status_cache();
    crate::ws_stream::invalidate_ws_slow_section_cache(&st.mesh_hub.identity.node_id);
    let _ = st.ws_notify.send(());
    Json(json!({
        "ok": true,
        "deleted": existed,
        "session_id": session_id,
        "message": if existed {
            format!("Deleted saved KV session '{session_id}'.")
        } else {
            format!("Saved KV session '{session_id}' was already removed.")
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autoswap_session_id_is_deterministic_valid_and_distinct() {
        let a1 = autoswap_session_id_for_model("SampleModel-26B-IQ4_XS.gguf");
        let a2 = autoswap_session_id_for_model("samplemodel-26b-iq4_xs.gguf");
        assert_eq!(a1, a2, "case-only alias variation must share one autoswap slot");
        assert!(a1.starts_with("autoswap-"));
        assert!(a1.len() <= 64);
        assert!(sanitize_session_id(&a1).is_ok());

        let b = autoswap_session_id_for_model("SampleModel-35B-Q4_K_M.gguf");
        assert_ne!(a1, b);
        assert!(sanitize_session_id(&b).is_ok());

        let fallback = autoswap_session_id_for_model("///");
        assert!(fallback.starts_with("autoswap-"));
        assert!(sanitize_session_id(&fallback).is_ok());
    }

    #[test]
    fn sanitize_session_id_rejects_traversal_and_blank_inputs() {
        assert!(sanitize_session_id("").is_err());
        assert!(sanitize_session_id("   ").is_err());
        assert!(sanitize_session_id("../etc/passwd").is_err());
        assert!(sanitize_session_id("foo/bar").is_err());
        assert!(sanitize_session_id("foo\\bar").is_err());
        assert!(sanitize_session_id("ok_session-1.2").is_ok());
    }
}
