//! Hub-dispatched QUIC peer control handlers (remote model serve/stop, inventory, and safe admin actions).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rustmesh_net::{
    expand_multishard_gguf_names, MeshQuicPeerClient, MeshStreamHeader, MeshStreamReply,
    SafeAdminAction,
};
use tokio::sync::oneshot;

use crate::engine_cli::{detect_local_engine_backend, resolve_engine_install_dir};
use crate::hardening::enforce_node_power_and_nic_hygiene;
use crate::inventory::collect_endpoint_system_inventory;
use crate::local_engines::{
    is_local_llama_server_busy, resolve_llama_server_binary, resolve_rpc_server_binary,
    spawn_local_cuda_llama_server, spawn_local_cuda_llama_server_if_idle,
    wait_local_http_health, wait_local_http_health_guarded, LocalServeChildGuard, RpcChildGuard,
};
use crate::quic_join_session::SessionExit;
use crate::quic_shard_and_ota::handle_shard_or_ota_ctrl;

fn idle_serve_rejection(
    serve: &mut LocalServeChildGuard,
    advertised_openai_port: Option<u16>,
) -> Option<String> {
    if let Some(child) = serve.child.as_mut() {
        match child.try_wait() {
            Ok(Some(_)) => {
                serve.child = None;
                serve.served_alias = None;
                serve.idle_rpc_lease = None;
            }
            Ok(None) => return Some("PEER_MODEL_RESIDENT: A managed model is already resident.".to_string()),
            Err(e) => return Some(format!("PEER_MODEL_STATE_UNKNOWN: Cannot establish child idleness: {e}")),
        }
    }
    if serve.served_alias.is_some() || advertised_openai_port.is_some() {
        return Some("PEER_OPENAI_RESIDENT: An OpenAI service is already advertised.".to_string());
    }
    // Binding tests availability without sending probe traffic into a co-tenant.
    // Every error is fail-closed; the new command never stops an external owner.
    match std::net::TcpListener::bind(std::net::SocketAddr::from(([127, 0, 0, 1], serve.port))) {
        Ok(_available_port) => None,
        Err(e) => Some(format!("PEER_OPENAI_PORT_UNAVAILABLE: Cannot reserve the managed serve port: {e}")),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn handle_peer_ctrl_message(
    ctrl_hdr: MeshStreamHeader,
    rep_tx: oneshot::Sender<MeshStreamReply>,
    client: &MeshQuicPeerClient,
    models_cache_dir: &Path,
    local_serve: &Arc<tokio::sync::Mutex<LocalServeChildGuard>>,
    shared_openai_port: &Arc<Mutex<Option<u16>>>,
    active_openai_port: Option<u16>,
    active_rpc_port: Option<u16>,
    rpc_guard: &mut RpcChildGuard,
    cache_dir: &Path,
    cached_llama_build: &mut Option<u64>,
) -> Option<SessionExit> {
    let serve_only_if_idle = matches!(&ctrl_hdr, MeshStreamHeader::RemoteServeModelIfIdle { .. });
    match ctrl_hdr {

                    MeshStreamHeader::RemoteServeModel {
                        model_file_name,
                        alias,
                        context_tokens,
                        kv_cache_quant,
                        parallel_slots,
                        spec_type,
                    }
                    | MeshStreamHeader::RemoteServeModelIfIdle {
                        model_file_name,
                        alias,
                        context_tokens,
                        kv_cache_quant,
                        parallel_slots,
                        spec_type,
                    } => {
                        let safe_name = model_file_name.trim().to_string();
                        if safe_name.is_empty() || safe_name.contains("..") || safe_name.contains('/') || safe_name.contains('\\') {
                            let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                ok: false,
                                served_model: String::new(),
                                local_openai_port: None,
                                message: "Invalid model_file_name (basename only).".to_string(),
                            });
                            return None;
                        }
                        if serve_only_if_idle && (active_openai_port.is_some()
                            || (active_rpc_port.is_none() && rpc_guard.child.is_some()))
                        {
                            let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                ok: false,
                                served_model: String::new(),
                                local_openai_port: active_openai_port,
                                message: "PEER_EXTERNAL_ENGINE: External OpenAI or untracked RPC engine prevents idle admission.".to_string(),
                            });
                            return None;
                        }
                        // Run multi-shard pull + spawn + 180s health wait on a
                        // background task so 5s heartbeats NEVER stall during long model loads!
                        let mdir = models_cache_dir.to_path_buf();
                        let bg_client = client.clone();
                        let bg_serve = Arc::clone(local_serve);
                        let bg_oai_port = Arc::clone(shared_openai_port);
                        tokio::spawn(async move {
                            if serve_only_if_idle {
                                let mut ls = bg_serve.lock().await;
                                let advertised = *bg_oai_port.lock().unwrap_or_else(|p| p.into_inner());
                                if let Some(message) = idle_serve_rejection(&mut ls, advertised) {
                                    let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                        ok: false,
                                        served_model: ls.served_alias.clone().unwrap_or_default(),
                                        local_openai_port: advertised,
                                        message,
                                    });
                                    return;
                                }
                            }
                            let _ = std::fs::create_dir_all(&mdir);
                            let shards = expand_multishard_gguf_names(&safe_name);
                            for shard_name in &shards {
                                let shard_path = mdir.join(shard_name);
                                println!(
                                    "[rustmesh-node] Verifying/pulling GGUF shard '{shard_name}' ({} part(s)) over QUIC BBR...",
                                    shards.len()
                                );
                                if let Err(e) = bg_client.pull_shard_verified(shard_name, &shard_path).await {
                                    let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                        ok: false,
                                        served_model: String::new(),
                                        local_openai_port: None,
                                        message: format!("Shard '{shard_name}' pull failed: {e}"),
                                    });
                                    return;
                                }
                            }
                            let local_model_path = mdir.join(&safe_name);
                            let use_alias = if alias.trim().is_empty() { safe_name.clone() } else { alias.trim().to_string() };
                            let mut ls = bg_serve.lock().await;
                            let idle_rpc_lease = if serve_only_if_idle {
                                let advertised = *bg_oai_port.lock().unwrap_or_else(|p| p.into_inner());
                                if let Some(message) = idle_serve_rejection(&mut ls, advertised) {
                                    let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                        ok: false,
                                        served_model: ls.served_alias.clone().unwrap_or_default(),
                                        local_openai_port: advertised,
                                        message,
                                    });
                                    return;
                                }
                                match bg_client.try_reserve_idle_rpc(active_rpc_port) {
                                    Ok(lease) => lease,
                                    Err(message) => {
                                        let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                            ok: false,
                                            served_model: String::new(),
                                            local_openai_port: None,
                                            message,
                                        });
                                        return;
                                    }
                                }
                            } else { None };
                            let already_alive = ls
                                .child
                                .as_mut()
                                .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
                                && ls
                                    .served_alias
                                    .as_deref()
                                    .is_some_and(|a| a.eq_ignore_ascii_case(&use_alias));
                            if already_alive && wait_local_http_health(ls.port, 1).await {
                                *bg_oai_port.lock().unwrap_or_else(|p| p.into_inner()) = Some(ls.port);
                                let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                    ok: true,
                                    served_model: use_alias,
                                    local_openai_port: Some(ls.port),
                                    message: format!("Reused already-warm llama-server on 127.0.0.1:{}", ls.port),
                                });
                                return;
                            }
                            // Never kill an actively processing local llama-server mid-stream.
                            if ls.is_running() && is_local_llama_server_busy(ls.port).await {
                                let active_alias = ls
                                    .served_alias
                                    .clone()
                                    .unwrap_or_else(|| "active-model".to_string());
                                let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                    ok: false,
                                    served_model: active_alias.clone(),
                                    local_openai_port: Some(ls.port),
                                    message: format!(
                                        "Peer busy serving active request on '{active_alias}'; refusing mid-stream replacement for '{use_alias}'."
                                    ),
                                });
                                return;
                            }
                            if !serve_only_if_idle {
                                let _ = ls.stop();
                            }
                            let spawn = if serve_only_if_idle {
                                spawn_local_cuda_llama_server_if_idle
                            } else {
                                spawn_local_cuda_llama_server
                            };
                            match spawn(
                                &local_model_path,
                                &use_alias,
                                ls.port,
                                context_tokens,
                                &kv_cache_quant,
                                parallel_slots,
                                &spec_type,
                            ) {
                                Ok(child) => {
                                    let launched_pid = child.id();
                                    ls.child = Some(child);
                                    ls.served_alias = Some(use_alias.clone());
                                    ls.idle_rpc_lease = idle_rpc_lease;
                                    let serve_port = ls.port;
                                    let serve_started = std::time::Instant::now();
                                    drop(ls);
                                    let health_res = wait_local_http_health_guarded(
                                        serve_port,
                                        180,
                                        launched_pid,
                                        &bg_serve,
                                    )
                                    .await;
                                    let ready_ms = serve_started.elapsed().as_millis() as u64;
                                    let mut launch_guard = if serve_only_if_idle {
                                        let guard = bg_serve.lock().await;
                                        if guard.child.as_ref().map(std::process::Child::id) != Some(launched_pid) {
                                            let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                                ok: false,
                                                served_model: String::new(),
                                                local_openai_port: None,
                                                message: "PEER_MODEL_CHANGED: JIT child changed during startup.".to_string(),
                                            });
                                            return;
                                        }
                                        Some(guard)
                                    } else { None };
                                    let healthy = health_res.is_ok()
                                        && launch_guard.as_mut().is_none_or(|guard| {
                                            guard.child.as_mut().is_some_and(|child| matches!(child.try_wait(), Ok(None)))
                                        });
                                    if healthy {
                                        *bg_oai_port.lock().unwrap_or_else(|p| p.into_inner()) = Some(serve_port);
                                        rustmesh_core::record_flight_event(
                                            "peer_node",
                                            "remote_serve_ready",
                                            "info",
                                            serde_json::json!({
                                                "alias": &use_alias,
                                                "port": serve_port,
                                                "ready_ms": ready_ms,
                                            }),
                                        );
                                        println!("[rustmesh-node] Local native llama-server READY on 127.0.0.1:{serve_port} serving '{use_alias}' (zero LAN RPC hops!).");
                                        let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                            ok: true,
                                            served_model: use_alias,
                                            local_openai_port: Some(serve_port),
                                            message: format!("Native local llama-server ready on 127.0.0.1:{serve_port}"),
                                        });
                                    } else {
                                        if let Some(mut guard) = launch_guard {
                                            let _ = guard.stop();
                                        } else {
                                            let _ = bg_serve.lock().await.stop();
                                        }
                                        let fail_msg = health_res.err().unwrap_or_else(|| {
                                            "Local llama-server exited before becoming healthy.".to_string()
                                        });
                                        rustmesh_core::record_flight_event(
                                            "peer_node",
                                            "remote_serve_failed",
                                            "error",
                                            serde_json::json!({
                                                "alias": &use_alias,
                                                "ready_ms": ready_ms,
                                                "early_exit": fail_msg.contains("exited prematurely"),
                                                "error": &fail_msg,
                                            }),
                                        );
                                        let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                            ok: false,
                                            served_model: String::new(),
                                            local_openai_port: None,
                                            message: fail_msg,
                                        });
                                    }
                                }
                                Err(e) => {
                                    let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                                        ok: false,
                                        served_model: String::new(),
                                        local_openai_port: None,
                                        message: e,
                                    });
                                }
                            }
                        });
                    }
                    MeshStreamHeader::RemoteStopModel => {
                        let msg = local_serve.lock().await.stop();
                        *shared_openai_port.lock().unwrap_or_else(|p| p.into_inner()) = active_openai_port;
                        println!("[rustmesh-node] {msg}");
                        let _ = rep_tx.send(MeshStreamReply::RemoteServeStatus {
                            ok: true,
                            served_model: String::new(),
                            local_openai_port: active_openai_port,
                            message: msg,
                        });
                    }
                    MeshStreamHeader::QuerySystemInventory => {
                        let mdir = models_cache_dir.to_path_buf();
                        tokio::spawn(async move {
                            let inv = tokio::task::spawn_blocking(move || {
                                collect_endpoint_system_inventory(&mdir)
                            })
                            .await
                            .unwrap_or_default();
                            let _ = rep_tx.send(MeshStreamReply::SystemInventory {
                                inventory: Box::new(inv),
                            });
                        });
                    }
                    MeshStreamHeader::FetchPeerFlightLogs { max_bytes } => {
                        tokio::spawn(async move {
                            let cap = (max_bytes as usize).clamp(4_096, 360_000);
                            let (flight_jsonl, stderr_tail) = tokio::task::spawn_blocking(move || {
                                let ndir = crate::local_engines::node_data_dir();
                                let read_tail = |path: PathBuf, limit: usize| -> String {
                                    let Ok(raw) = std::fs::read_to_string(&path) else {
                                        return String::new();
                                    };
                                    if raw.len() <= limit {
                                        return raw;
                                    }
                                    let mut start = raw.len().saturating_sub(limit);
                                    while !raw.is_char_boundary(start) && start < raw.len() {
                                        start += 1;
                                    }
                                    if let Some(nl) = raw[start..].find('\n') {
                                        raw[start + nl + 1..].to_string()
                                    } else {
                                        raw[start..].to_string()
                                    }
                                };
                                let flight = read_tail(
                                    ndir.join("telemetry").join("node-flight-recorder.jsonl"),
                                    cap,
                                );
                                let stderr = read_tail(ndir.join("llama-server-stderr.log"), 65_536);
                                (flight, stderr)
                            })
                            .await
                            .unwrap_or_default();
                            let _ = rep_tx.send(MeshStreamReply::PeerFlightLogs {
                                ok: true,
                                flight_jsonl,
                                stderr_tail,
                                message: "Collected peer flight recorder and worker stderr tail.".to_string(),
                            });
                        });
                    }
                    MeshStreamHeader::ExecuteSafeAdminAction { action } => {
                        match action {
                            SafeAdminAction::RefreshInventory => {
                                let mdir = models_cache_dir.to_path_buf();
                                tokio::spawn(async move {
                                    let inv = tokio::task::spawn_blocking(move || {
                                        collect_endpoint_system_inventory(&mdir)
                                    })
                                    .await
                                    .unwrap_or_default();
                                    let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                        ok: true,
                                        action: "refresh_inventory".to_string(),
                                        message: format!(
                                            "Inventory refreshed: {} {} ({}, {:.1} GB cache free)",
                                            inv.manufacturer,
                                            inv.chassis_model,
                                            inv.cpu_model,
                                            inv.shard_cache_free_gb
                                        ),
                                        before_state: "stale".to_string(),
                                        after_state: format!("{} cached shards", inv.cached_gguf_shards.len()),
                                    });
                                });
                            }
                            SafeAdminAction::VerifyPowerAndNicHygiene => {
                                let mdir = models_cache_dir.to_path_buf();
                                tokio::spawn(async move {
                                    let (enforced_summary, inv) = tokio::task::spawn_blocking(move || {
                                        let summary = enforce_node_power_and_nic_hygiene();
                                        let inv = collect_endpoint_system_inventory(&mdir);
                                        (summary, inv)
                                    })
                                    .await
                                    .unwrap_or_else(|_| ("hygiene_task_error".to_string(), Default::default()));
                                    let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                        ok: true,
                                        action: "verify_power_and_nic_hygiene".to_string(),
                                        message: format!(
                                            "{} | Power='{}' | AutoStart='{}' | NICs={}",
                                            enforced_summary,
                                            inv.power_plan_and_psu_note,
                                            inv.auto_start_status,
                                            inv.active_nics.join(", ")
                                        ),
                                        before_state: inv.auto_start_status.clone(),
                                        after_state: "anti_sleep_enforced".to_string(),
                                    });
                                });
                            }
                            SafeAdminAction::HealLoopbackRpc => {
                                let reply = if let Some(p) = active_rpc_port {
                                    let was_up = rpc_guard.is_running(p);
                                    rpc_guard.stop_all_on_port(Some(p));
                                    match rpc_guard.ensure_running(p, cache_dir) {
                                        Ok(_) => MeshStreamReply::SafeAdminResult {
                                            ok: true,
                                            action: "heal_loopback_rpc".to_string(),
                                            message: format!("Re-launched & verified 127.0.0.1:{p} rpc-server cleanly."),
                                            before_state: format!("running={was_up}"),
                                            after_state: format!("running={}", rpc_guard.is_running(p)),
                                        },
                                        Err(e) => MeshStreamReply::SafeAdminResult {
                                            ok: false,
                                            action: "heal_loopback_rpc".to_string(),
                                            message: format!("RPC heal failed: {e}"),
                                            before_state: format!("running={was_up}"),
                                            after_state: "running=false".to_string(),
                                        },
                                    }
                                } else {
                                    MeshStreamReply::SafeAdminResult {
                                        ok: false,
                                        action: "heal_loopback_rpc".to_string(),
                                        message: "RPC server not enabled on this node.".to_string(),
                                        before_state: "disabled".to_string(),
                                        after_state: "disabled".to_string(),
                                    }
                                };
                                let _ = rep_tx.send(reply);
                            }
                            SafeAdminAction::PruneStaleShardCache { keep_recent } => {
                                let keep = keep_recent.max(1);
                                let mdir = models_cache_dir.to_path_buf();
                                let active_served = local_serve
                                    .lock()
                                    .await
                                    .served_alias
                                    .clone()
                                    .map(|s| s.to_ascii_lowercase());
                                tokio::spawn(async move {
                                    let (before_cnt, removed, freed_mb) = tokio::task::spawn_blocking(move || {
                                        // Group multi-shard GGUF sets (`*-00001-of-NNNNN.gguf`..`*-NNNNN-of-NNNNN.gguf`)
                                        // as atomic model families (`P1-07` fix) and protect any actively served model!
                                        fn shard_family_key(name: &str) -> String {
                                            let low = name.to_ascii_lowercase();
                                            if let Some(stem) = low.strip_suffix(".gguf") {
                                                if let Some((prefix, tot)) = stem.rsplit_once("-of-") {
                                                    if let Some((base, idx)) = prefix.rsplit_once('-') {
                                                        if !base.is_empty()
                                                            && idx.len() >= 4
                                                            && tot.len() >= 4
                                                            && idx.chars().all(|c| c.is_ascii_digit())
                                                            && tot.chars().all(|c| c.is_ascii_digit())
                                                        {
                                                            return format!("{base}-multishard-{tot}");
                                                        }
                                                    }
                                                }
                                            }
                                            low
                                        }

                                        type ModelShardFamilyEntry =
                                            (std::time::SystemTime, Vec<(PathBuf, u64)>, bool);
                                        let mut families: std::collections::BTreeMap<
                                            String,
                                            ModelShardFamilyEntry,
                                        > = std::collections::BTreeMap::new();
                                        let mut before_cnt = 0usize;
                                        if let Ok(entries) = std::fs::read_dir(&mdir) {
                                            for e in entries.flatten() {
                                                let p = e.path();
                                                if p.is_file()
                                                    && p.extension()
                                                        .and_then(|x| x.to_str())
                                                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                                                {
                                                    if let (Some(fname), Ok(md)) =
                                                        (p.file_name().and_then(|n| n.to_str()), p.metadata())
                                                    {
                                                        before_cnt += 1;
                                                        let mtime = md.modified().unwrap_or(std::time::UNIX_EPOCH);
                                                        let key = shard_family_key(fname);
                                                        let is_active = active_served.as_deref().is_some_and(|act| {
                                                            let fl = fname.to_ascii_lowercase();
                                                            fl.contains(act) || act.contains(fl.trim_end_matches(".gguf"))
                                                        });
                                                        let entry = families.entry(key).or_insert((
                                                            mtime,
                                                            Vec::new(),
                                                            false,
                                                        ));
                                                        if mtime > entry.0 {
                                                            entry.0 = mtime;
                                                        }
                                                        entry.2 |= is_active;
                                                        entry.1.push((p, md.len()));
                                                    }
                                                }
                                            }
                                        }
                                        let mut inactive_groups: Vec<(std::time::SystemTime, Vec<(PathBuf, u64)>)> =
                                            families
                                                .into_values()
                                                .filter(|(_, _, is_active)| !*is_active)
                                                .map(|(mt, list, _)| (mt, list))
                                                .collect();
                                        inactive_groups.sort_by_key(|g| std::cmp::Reverse(g.0));
                                        let mut removed = 0usize;
                                        let mut freed_mb = 0u64;
                                        for (_, group_files) in inactive_groups.into_iter().skip(keep) {
                                            for (p, sz) in group_files {
                                                if std::fs::remove_file(&p).is_ok() {
                                                    removed += 1;
                                                    freed_mb += sz / (1024 * 1024);
                                                }
                                            }
                                        }
                                        (before_cnt, removed, freed_mb)
                                    })
                                    .await
                                    .unwrap_or((0, 0, 0));
                                    let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                        ok: true,
                                        action: "prune_stale_shard_cache".to_string(),
                                        message: format!("Pruned {removed} older shard(s), freed {freed_mb} MiB (kept {keep} most recent model families + active models)."),
                                        before_state: format!("{before_cnt} shards"),
                                        after_state: format!("{} shards", before_cnt.saturating_sub(removed)),
                                    });
                                });
                            }
                            SafeAdminAction::FlushIdleLocalServe => {
                                // Guard against killing an actively serving local llama-server mid-stream
                                // unless GPU temperature is at critical overheat (>= 82C).
                                let running_port = {
                                    let mut ls = local_serve.lock().await;
                                    if ls.is_running() {
                                        Some(ls.port)
                                    } else {
                                        None
                                    }
                                };
                                if let Some(port) = running_port {
                                    if is_local_llama_server_busy(port).await {
                                        let live_temp_c = tokio::task::spawn_blocking(|| {
                                            rustmesh_hw::sample_all_local_gpus(0, 85)
                                                .into_iter()
                                                .map(|g| g.temperature_c)
                                                .max()
                                                .unwrap_or(0)
                                        })
                                        .await
                                        .unwrap_or(0);
                                        if live_temp_c < 82 {
                                            let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                                ok: false,
                                                action: "flush_idle_local_serve".to_string(),
                                                message: format!(
                                                    "PEER_SERVE_BUSY: Local llama-server on 127.0.0.1:{port} is actively serving a request at {live_temp_c}C (< 82C critical); deferring idle flush."
                                                ),
                                                before_state: "serving=busy".to_string(),
                                                after_state: "unchanged".to_string(),
                                            });
                                            return None;
                                        }
                                    }
                                }
                                let (had, msg) = {
                                    let mut ls = local_serve.lock().await;
                                    let had = ls.served_alias.clone().unwrap_or_else(|| "none".to_string());
                                    let msg = ls.stop();
                                    (had, msg)
                                };
                                *shared_openai_port.lock().unwrap_or_else(|p| p.into_inner()) = active_openai_port;
                                let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                    ok: true,
                                    action: "flush_idle_local_serve".to_string(),
                                    message: msg,
                                    before_state: format!("serving={had}"),
                                    after_state: "serving=none".to_string(),
                                });
                            }
                            SafeAdminAction::DeleteCachedShard { file_name } => {
                                let clean = file_name.trim().to_string();
                                if clean.is_empty()
                                    || !clean.to_ascii_lowercase().ends_with(".gguf")
                                    || clean.contains("..")
                                    || clean.contains('/')
                                    || clean.contains('\\')
                                {
                                    let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                        ok: false,
                                        action: "delete_cached_shard".to_string(),
                                        message: "Invalid file_name (expected single .gguf basename).".to_string(),
                                        before_state: "unchanged".to_string(),
                                        after_state: "unchanged".to_string(),
                                    });
                                    return None;
                                }
                                let active_served = local_serve
                                    .lock()
                                    .await
                                    .served_alias
                                    .clone()
                                    .map(|s| s.to_ascii_lowercase());
                                if let Some(ref act) = active_served {
                                    let fl = clean.to_ascii_lowercase();
                                    if fl.contains(act) || act.contains(fl.trim_end_matches(".gguf")) {
                                        let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                            ok: false,
                                            action: "delete_cached_shard".to_string(),
                                            message: format!("Refusing to delete '{clean}' while actively served on this peer; unload first."),
                                            before_state: format!("serving={act}"),
                                            after_state: format!("serving={act}"),
                                        });
                                        return None;
                                    }
                                }
                                let mdir = models_cache_dir.to_path_buf();
                                let targets = expand_multishard_gguf_names(&clean);
                                tokio::spawn(async move {
                                    let (removed_cnt, freed_mb) = tokio::task::spawn_blocking(move || {
                                        let mut removed = 0usize;
                                        let mut freed = 0u64;
                                        if let Ok(entries) = std::fs::read_dir(&mdir) {
                                            for e in entries.flatten() {
                                                let p = e.path();
                                                if let Some(nm) = p.file_name().and_then(|n| n.to_str()) {
                                                    if targets.iter().any(|t| t.eq_ignore_ascii_case(nm)) {
                                                        let sz = p.metadata().map(|m| m.len()).unwrap_or(0);
                                                        if std::fs::remove_file(&p).is_ok() {
                                                            removed += 1;
                                                            freed += sz / (1024 * 1024);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        (removed, freed)
                                    })
                                    .await
                                    .unwrap_or((0, 0));
                                    let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                        ok: true,
                                        action: "delete_cached_shard".to_string(),
                                        message: format!("Removed {removed_cnt} cached shard file(s) for '{clean}' ({freed_mb} MiB freed)."),
                                        before_state: clean,
                                        after_state: format!("removed={removed_cnt}"),
                                    });
                                });
                            }
                            SafeAdminAction::UpgradeInferenceEngine {
                                tag,
                                backend,
                                stage_only,
                                hub_archive_names,
                                expected_sha256s,
                            } => {
                                // Check active inference load FIRST so we NEVER disrupt a running generation stream!
                                if !stage_only {
                                    let serve_port = {
                                        let mut ls = local_serve.lock().await;
                                        if ls.is_running() {
                                            Some(ls.port)
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(port) = serve_port {
                                        if is_local_llama_server_busy(port).await {
                                            let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                                ok: false,
                                                action: "upgrade_inference_engine".to_string(),
                                                message: format!(
                                                    "PEER_INFERENCE_BUSY: Local llama-server on 127.0.0.1:{port} is actively serving a request; refusing mid-stream engine upgrade. Retry when idle or pass stage_only=true."
                                                ),
                                                before_state: "busy".to_string(),
                                                after_state: "unchanged".to_string(),
                                            });
                                            return None;
                                        }
                                    }
                                }

                                let target_dir = resolve_engine_install_dir();
                                let eff_backend = backend
                                    .as_deref()
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
                                    .map(str::to_string)
                                    .unwrap_or_else(detect_local_engine_backend);
                                let before_build = tokio::task::spawn_blocking(|| {
                                    resolve_llama_server_binary()
                                        .or_else(resolve_rpc_server_binary)
                                        .map(|p| rustmesh_core::probe_llama_binary_version(&p))
                                        .and_then(|v| v.build_number)
                                })
                                .await
                                .ok()
                                .flatten();
                                let before_state_str = format!(
                                    "b{}",
                                    before_build
                                        .map(|b| b.to_string())
                                        .unwrap_or_else(|| "unknown".into())
                                );

                                // Phase 1: Download/relay, SHA-256 verify, extract, and smoke-test in staging
                                // BEFORE stopping `local_serve` or `rpc_guard` (zero downtime during transfer/download!).
                                let matching_hub_archives: Vec<String> = hub_archive_names
                                    .iter()
                                    .filter(|nm| {
                                        rustmesh_core::hub_archive_matches_peer(
                                            nm,
                                            std::env::consts::OS,
                                            std::env::consts::ARCH,
                                            &eff_backend,
                                        )
                                    })
                                    .cloned()
                                    .collect();
                                let tag_for_stage = tag.clone().unwrap_or_else(|| "hub-relayed".to_string());

                                // Pure `stage_only` runs fully detached on a spawned task so heartbeats never pause!
                                if stage_only {
                                    let bg_client = client.clone();
                                    let tdir_bg = target_dir.clone();
                                    let bk_bg = eff_backend.clone();
                                    let tag_bg = tag.clone();
                                    tokio::spawn(async move {
                                        let mut relayed_local: Vec<(PathBuf, Option<String>)> = Vec::new();
                                        if !matching_hub_archives.is_empty() {
                                            let dl_stage = match rustmesh_core::engine_updater::staging_dir_for_tag_and_backend(
                                                &tdir_bg,
                                                &tag_for_stage,
                                                &bk_bg,
                                            ) {
                                                Ok(r) => r.join("downloads"),
                                                Err(e) => {
                                                    let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                                        ok: false,
                                                        action: "upgrade_inference_engine".to_string(),
                                                        message: format!("Engine staging rejected unsafe tag or path: {e}"),
                                                        before_state: before_state_str,
                                                        after_state: "unchanged".to_string(),
                                                    });
                                                    return;
                                                }
                                            };
                                            let _ = std::fs::create_dir_all(&dl_stage);
                                            let mut all_ok = true;
                                            for fname in &matching_hub_archives {
                                                if !rustmesh_core::engine_updater::is_safe_single_filename(fname) {
                                                    let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                                        ok: false,
                                                        action: "upgrade_inference_engine".to_string(),
                                                        message: format!(
                                                            "Engine staging rejected unsafe hub archive filename '{fname}'."
                                                        ),
                                                        before_state: before_state_str,
                                                        after_state: "unchanged".to_string(),
                                                    });
                                                    return;
                                                }
                                                let dst = dl_stage.join(fname);
                                                if bg_client.pull_shard_verified(fname, &dst).await.is_ok() {
                                                    let exp_sha = expected_sha256s.iter().find_map(|pair| {
                                                        let (k, v) = pair.split_once('=')?;
                                                        k.eq_ignore_ascii_case(fname).then(|| v.to_string())
                                                    });
                                                    relayed_local.push((dst, exp_sha));
                                                } else {
                                                    all_ok = false;
                                                    break;
                                                }
                                            }
                                            if !all_ok {
                                                relayed_local.clear();
                                            }
                                        }
                                        let stage_res = if !relayed_local.is_empty() {
                                            let exp_b = rustmesh_core::parse_llama_cpp_build_number(&tag_for_stage).unwrap_or(0);
                                            tokio::task::spawn_blocking(move || {
                                                rustmesh_core::apply_local_engine_archives(
                                                    &tdir_bg,
                                                    &tag_for_stage,
                                                    exp_b,
                                                    &bk_bg,
                                                    std::env::consts::OS,
                                                    true,
                                                    &relayed_local,
                                                )
                                            })
                                            .await
                                        } else {
                                            let opts = rustmesh_core::EngineUpgradeOptions {
                                                target_dir: tdir_bg,
                                                requested_tag: tag_bg,
                                                backend: bk_bg,
                                                include_cudart: false,
                                                dry_run: false,
                                                stage_only: true,
                                                os_family: std::env::consts::OS.to_string(),
                                                arch: std::env::consts::ARCH.to_string(),
                                            };
                                            tokio::task::spawn_blocking(move || {
                                                rustmesh_core::execute_atomic_engine_upgrade(&opts)
                                            })
                                            .await
                                        };
                                        let reply = match stage_res {
                                            Ok(Ok(rep)) => MeshStreamReply::SafeAdminResult {
                                                ok: rep.ok,
                                                action: "upgrade_inference_engine".to_string(),
                                                message: rep.message,
                                                before_state: before_state_str,
                                                after_state: format!("b{} ({})", rep.target_build, rep.mode),
                                            },
                                            Ok(Err(e)) => MeshStreamReply::SafeAdminResult {
                                                ok: false,
                                                action: "upgrade_inference_engine".to_string(),
                                                message: format!("Engine staging failed: {e}"),
                                                before_state: before_state_str,
                                                after_state: "unchanged".to_string(),
                                            },
                                            Err(e) => MeshStreamReply::SafeAdminResult {
                                                ok: false,
                                                action: "upgrade_inference_engine".to_string(),
                                                message: format!("Engine staging task error: {e}"),
                                                before_state: before_state_str,
                                                after_state: "unchanged".to_string(),
                                            },
                                        };
                                        let _ = rep_tx.send(reply);
                                    });
                                    return None;
                                }

                                let mut relayed_local: Vec<(PathBuf, Option<String>)> = Vec::new();
                                if !matching_hub_archives.is_empty() {
                                    let dl_stage = match rustmesh_core::engine_updater::staging_dir_for_tag_and_backend(
                                        &target_dir,
                                        &tag_for_stage,
                                        &eff_backend,
                                    ) {
                                        Ok(r) => r.join("downloads"),
                                        Err(e) => {
                                            let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                                ok: false,
                                                action: "upgrade_inference_engine".to_string(),
                                                message: format!("Engine upgrade rejected unsafe tag or path: {e}"),
                                                before_state: before_state_str,
                                                after_state: "unchanged".to_string(),
                                            });
                                            return None;
                                        }
                                    };
                                    let _ = std::fs::create_dir_all(&dl_stage);
                                    let mut all_ok = true;
                                    for fname in &matching_hub_archives {
                                        if !rustmesh_core::engine_updater::is_safe_single_filename(fname) {
                                            let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                                ok: false,
                                                action: "upgrade_inference_engine".to_string(),
                                                message: format!(
                                                    "Engine upgrade rejected unsafe hub archive filename '{fname}'."
                                                ),
                                                before_state: before_state_str,
                                                after_state: "unchanged".to_string(),
                                            });
                                            return None;
                                        }
                                        let dst = dl_stage.join(fname);
                                        if client.pull_shard_verified(fname, &dst).await.is_ok() {
                                            let exp_sha = expected_sha256s
                                                .iter()
                                                .find_map(|pair| {
                                                    let (k, v) = pair.split_once('=')?;
                                                    if k.eq_ignore_ascii_case(fname) {
                                                        Some(v.to_string())
                                                    } else {
                                                        None
                                                    }
                                                });
                                            relayed_local.push((dst, exp_sha));
                                        } else {
                                            all_ok = false;
                                            break;
                                        }
                                    }
                                    if !all_ok {
                                        relayed_local.clear();
                                    }
                                }

                                // Run full download + SHA-256 verify + extract + pre-swap smoke check into staging
                                // BEFORE stopping running inference services!
                                let stage_res = if !relayed_local.is_empty() {
                                    let tdir = target_dir.clone();
                                    let tag_str = tag_for_stage.clone();
                                    let exp_b = rustmesh_core::parse_llama_cpp_build_number(&tag_str).unwrap_or(0);
                                    let bk_str = eff_backend.clone();
                                    let relayed_c = relayed_local.clone();
                                    tokio::task::spawn_blocking(move || {
                                        rustmesh_core::apply_local_engine_archives(
                                            &tdir,
                                            &tag_str,
                                            exp_b,
                                            &bk_str,
                                            std::env::consts::OS,
                                            true,
                                            &relayed_c,
                                        )
                                    })
                                    .await
                                } else {
                                    let opts = rustmesh_core::EngineUpgradeOptions {
                                        target_dir: target_dir.clone(),
                                        requested_tag: tag.clone(),
                                        backend: eff_backend.clone(),
                                        include_cudart: false,
                                        dry_run: false,
                                        stage_only: true,
                                        os_family: std::env::consts::OS.to_string(),
                                        arch: std::env::consts::ARCH.to_string(),
                                    };
                                    tokio::task::spawn_blocking(move || {
                                        rustmesh_core::execute_atomic_engine_upgrade(&opts)
                                    })
                                    .await
                                };

                                let staged_report = match stage_res {
                                    Ok(Ok(rep)) if rep.ok => rep,
                                    Ok(Ok(rep)) => {
                                        let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                            ok: false,
                                            action: "upgrade_inference_engine".to_string(),
                                            message: rep.message,
                                            before_state: before_state_str,
                                            after_state: "unchanged".to_string(),
                                        });
                                        return None;
                                    }
                                    Ok(Err(e)) => {
                                        let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                            ok: false,
                                            action: "upgrade_inference_engine".to_string(),
                                            message: format!("Engine pre-swap staging failed (live engines untouched): {e}"),
                                            before_state: before_state_str,
                                            after_state: "unchanged".to_string(),
                                        });
                                        return None;
                                    }
                                    Err(e) => {
                                        let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                            ok: false,
                                            action: "upgrade_inference_engine".to_string(),
                                            message: format!("Engine staging task join error (live engines untouched): {e}"),
                                            before_state: before_state_str,
                                            after_state: "unchanged".to_string(),
                                        });
                                        return None;
                                    }
                                };

                                // If already running the target build and not pinned, skip restart cleanly.
                                if staged_report.mode == "already_current" {
                                    let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                        ok: true,
                                        action: "upgrade_inference_engine".to_string(),
                                        message: staged_report.message,
                                        before_state: before_state_str,
                                        after_state: format!("b{} (already_current)", staged_report.target_build),
                                    });
                                    return None;
                                }

                                // Re-check active inference load right before stopping services (in case a request started during download).
                                {
                                    let serve_port = {
                                        let mut ls = local_serve.lock().await;
                                        if ls.is_running() {
                                            Some(ls.port)
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(port) = serve_port {
                                        if is_local_llama_server_busy(port).await {
                                            let _ = rep_tx.send(MeshStreamReply::SafeAdminResult {
                                                ok: false,
                                                action: "upgrade_inference_engine".to_string(),
                                                message: format!(
                                                    "PEER_INFERENCE_BUSY: New engine {} is staged & verified on disk, but local llama-server on 127.0.0.1:{port} is actively serving; retry when idle to activate instantly.",
                                                    staged_report.target_tag
                                                ),
                                                before_state: before_state_str,
                                                after_state: format!("b{} (staged_only)", staged_report.target_build),
                                            });
                                            return None;
                                        }
                                    }
                                }

                                // Phase 2: Now that verified binaries are staged on disk, stop local children,
                                // perform the instant atomic swap + post-swap smoke check, and restart rpc-server!
                                let _ = local_serve.lock().await.stop();
                                *shared_openai_port.lock().unwrap_or_else(|p| p.into_inner()) = active_openai_port;
                                rpc_guard.stop_all_on_port(active_rpc_port);
                                tokio::time::sleep(Duration::from_millis(200)).await;

                                // Infer the exact backend slug used by `staged_report.staged_dir` (e.g. if CUDA 13
                                // auto-fell back to `cuda12_legacy` during Phase 1 staging!).
                                let activation_backend = staged_report
                                    .staged_dir
                                    .as_deref()
                                    .and_then(|sd| {
                                        let marker = format!("{}-", staged_report.target_tag);
                                        Path::new(sd)
                                            .components()
                                            .filter_map(|c| c.as_os_str().to_str())
                                            .find_map(|seg| seg.strip_prefix(&marker).map(str::to_string))
                                    })
                                    .unwrap_or_else(|| eff_backend.clone());

                                let tdir_act = target_dir.clone();
                                let tag_act = staged_report.target_tag.clone();
                                let bld_act = staged_report.target_build;
                                let dl_arcs = staged_report.downloaded_archives.clone();
                                let ver_shas = staged_report.verified_sha256s.clone();
                                let upg_res = tokio::task::spawn_blocking(move || {
                                    rustmesh_core::engine_updater::activate_verified_staged_engine(
                                        &tdir_act,
                                        &tag_act,
                                        bld_act,
                                        &activation_backend,
                                        std::env::consts::OS,
                                        dl_arcs,
                                        ver_shas,
                                    )
                                })
                                .await;

                                if let Some(p) = active_rpc_port {
                                    let _ = rpc_guard.ensure_running(p, cache_dir);
                                }
                                let reply = match upg_res {
                                    Ok(Ok(rep)) => {
                                        if rep.ok && !rep.rolled_back && rep.target_build > 0 {
                                            *cached_llama_build = Some(rep.target_build);
                                        }
                                        let after_state = if rep.rolled_back {
                                            format!("{before_state_str} (rolled_back)")
                                        } else {
                                            format!("b{} ({})", rep.target_build, rep.mode)
                                        };
                                        MeshStreamReply::SafeAdminResult {
                                            ok: rep.ok,
                                            action: "upgrade_inference_engine".to_string(),
                                            message: rep.message,
                                            before_state: before_state_str,
                                            after_state,
                                        }
                                    }
                                    Ok(Err(e)) => MeshStreamReply::SafeAdminResult {
                                        ok: false,
                                        action: "upgrade_inference_engine".to_string(),
                                        message: format!("Engine activation failed: {e}"),
                                        before_state: before_state_str,
                                        after_state: "unchanged".to_string(),
                                    },
                                    Err(e) => MeshStreamReply::SafeAdminResult {
                                        ok: false,
                                        action: "upgrade_inference_engine".to_string(),
                                        message: format!("Engine activation task join error: {e}"),
                                        before_state: before_state_str,
                                        after_state: "unchanged".to_string(),
                                    },
                                };
                                let _ = rep_tx.send(reply);
                            }
                        }
                    }
        other => {
            return handle_shard_or_ota_ctrl(
                other,
                rep_tx,
                client,
                models_cache_dir,
                local_serve,
                active_rpc_port,
                rpc_guard,
                cache_dir,
            )
            .await;
        }
    }
    None
}
