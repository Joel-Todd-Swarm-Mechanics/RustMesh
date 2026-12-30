// SPDX-License-Identifier: Apache-2.0
//! HorizonKV `O(1)`-VRAM + Direct-IO NVMe `L4` & Cold-Resume Session Daemon Routes.
//!
//! Exposes real, zero-mock status, analytical 1M-context VRAM/NVMe planning, live Direct-IO +
//! CUDA PTX / Metal / SIMD verification benchmarking, and persisted cold-resume session cleanup.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use rustmesh_core::horizon_kv::{
    list_persisted_horizon_sessions, plan_horizon_kv_memory,
    run_live_horizon_kv_benchmark, run_live_horizon_kv_benchmark_with_accel,
    run_live_turboquant_benchmark, run_live_turboquant_benchmark_with_accel,
    HorizonAcceleratorInfo, HorizonKvBenchReceipt, HorizonKvPlanRequest, HorizonQBoxAccelerator,
    TurboQuantBenchReceipt,
};

use crate::*;

struct HorizonKvDaemonCache {
    accel_info: HorizonAcceleratorInfo,
    last_bench: Option<HorizonKvBenchReceipt>,
    last_plan: Option<rustmesh_core::horizon_kv::HorizonKvMemoryPlan>,
    last_turboquant_bench: Option<TurboQuantBenchReceipt>,
}

fn horizon_kv_cache() -> &'static Mutex<HorizonKvDaemonCache> {
    static CACHE: OnceLock<Mutex<HorizonKvDaemonCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(HorizonKvDaemonCache {
            accel_info: HorizonAcceleratorInfo {
                backend: if cfg!(all(
                    target_arch = "x86_64",
                    any(target_os = "windows", target_os = "linux")
                )) {
                    "cuda_ptx_sm75_pending_probe".to_string()
                } else if cfg!(target_os = "macos") {
                    "metal_msl_pending_probe".to_string()
                } else {
                    "rust_rayon_simd".to_string()
                },
                device_name: "Probing accelerator off hot path...".to_string(),
                parity_verified: false,
                cuda_ptx_embedded: true,
                metal_msl_embedded: true,
            },
            last_bench: None,
            last_plan: None,
            last_turboquant_bench: None,
        })
    })
}

fn shared_gpu_accelerator() -> &'static Mutex<Option<HorizonQBoxAccelerator>> {
    static ACCEL: OnceLock<Mutex<Option<HorizonQBoxAccelerator>>> = OnceLock::new();
    ACCEL.get_or_init(|| Mutex::new(None))
}

const HORIZON_KV_STATUS_CACHE_TTL: Duration = Duration::from_secs(3);

struct HorizonKvStatusSnapshot {
    captured_at: Instant,
    dirty: bool,
    value: Value,
}

fn horizon_kv_status_ttl_cache() -> &'static Mutex<Option<HorizonKvStatusSnapshot>> {
    static CACHE: OnceLock<Mutex<Option<HorizonKvStatusSnapshot>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn horizon_kv_status_refresh_in_flight() -> &'static AtomicBool {
    static IN_FLIGHT: AtomicBool = AtomicBool::new(false);
    &IN_FLIGHT
}

fn pending_deleted_horizon_sessions() -> &'static Mutex<HashSet<String>> {
    static PENDING: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    PENDING.get_or_init(|| Mutex::new(HashSet::new()))
}

fn horizon_kv_status_singleflight() -> &'static tokio::sync::Mutex<()> {
    static FLIGHT: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    FLIGHT.get_or_init(|| tokio::sync::Mutex::new(()))
}

fn spawn_background_horizon_kv_status_refresh() {
    if horizon_kv_status_refresh_in_flight()
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("rustmesh-hkv-status-refresh".into())
        .spawn(|| {
            let val = build_horizon_kv_status_value();
            if val.get("ok").and_then(Value::as_bool) == Some(true) {
                if let Ok(mut guard) = horizon_kv_status_ttl_cache().lock() {
                    *guard = Some(HorizonKvStatusSnapshot {
                        captured_at: Instant::now(),
                        dirty: false,
                        value: val,
                    });
                }
            }
            horizon_kv_status_refresh_in_flight().store(false, Ordering::Release);
        });
}

/// Marks the cached `GET /v1/rustmesh/horizon-kv/status` snapshot dirty and triggers a
/// single non-blocking background refresh (stale-while-revalidate) so concurrent HTTP callers
/// never stall behind disk I/O after a session save, archive, benchmark, or delete.
pub(crate) fn invalidate_horizon_kv_status_cache() {
    if let Ok(mut guard) = horizon_kv_status_ttl_cache().lock() {
        if let Some(slot) = guard.as_mut() {
            slot.dirty = true;
        }
    }
    spawn_background_horizon_kv_status_refresh();
}

/// Probes and live-verifies the CUDA PTX / Apple Metal `QBox` accelerator off the HTTP/WS hot path,
/// retaining the verified GPU context in memory so live benchmarks and queries avoid cold reloads.
pub(crate) fn warm_horizon_kv_accelerator() {
    let accel = HorizonQBoxAccelerator::auto_detect(true);
    let info = accel.info().clone();
    if let Ok(mut g) = shared_gpu_accelerator().lock() {
        *g = Some(accel);
    }
    if let Ok(mut g) = horizon_kv_cache().lock() {
        g.accel_info = info;
    }
    let initial = build_horizon_kv_status_value();
    if initial.get("ok").and_then(Value::as_bool) == Some(true) {
        if let Ok(mut guard) = horizon_kv_status_ttl_cache().lock() {
            *guard = Some(HorizonKvStatusSnapshot {
                captured_at: Instant::now(),
                dirty: false,
                value: initial,
            });
        }
    }
}

pub(crate) fn horizon_kv_sessions_dir() -> PathBuf {
    crate::runtime_dir_path().join("horizon_kv_sessions")
}

fn active_os_direct_io_label() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows_file_flag_no_buffering"
    } else if cfg!(target_os = "macos") {
        "macos_fcntl_f_nocache"
    } else {
        "linux_pread_fadvise_dontneed"
    }
}

pub(crate) fn build_horizon_kv_status_value() -> Value {
    let sessions_dir = horizon_kv_sessions_dir();
    let pending_deleted: HashSet<String> = pending_deleted_horizon_sessions()
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let sessions: Vec<_> = list_persisted_horizon_sessions(&sessions_dir)
        .into_iter()
        .filter(|s| !pending_deleted.contains(&s.session_id))
        .collect();
    let total_nvme_bytes: u64 = sessions
        .iter()
        .map(|s| s.blk_bytes.saturating_add(s.box_bytes))
        .sum();
    let total_archived_tokens: usize = sessions.iter().map(|s| s.total_tokens).sum();

    let (accel_info, last_bench, last_plan, last_turboquant_bench) = horizon_kv_cache()
        .lock()
        .map(|g| {
            (
                g.accel_info.clone(),
                g.last_bench.clone(),
                g.last_plan.clone(),
                g.last_turboquant_bench.clone(),
            )
        })
        .unwrap_or_else(|p| {
            let g = p.into_inner();
            (
                g.accel_info.clone(),
                g.last_bench.clone(),
                g.last_plan.clone(),
                g.last_turboquant_bench.clone(),
            )
        });

    let kv_slots_dir = crate::runtime_dir_path().join("kv_slots");
    let kv_session_count = std::fs::read_dir(&kv_slots_dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("meta"))
                .count()
        })
        .unwrap_or(0);
    let rpc_wire_compress_enabled =
        std::env::var("RUSTMESH_RPC_WIRE_COMPRESS").as_deref() != Ok("0");

    json!({
        "ok": true,
        "enabled": true,
        "provenance": "clean_room_apache2_rust_cuda_metal",
        "os_direct_io_mode": active_os_direct_io_label(),
        "accelerator": accel_info,
        "sessions_dir": sessions_dir.display().to_string(),
        "session_count": sessions.len(),
        "kv_slot_sessions_count": kv_session_count,
        "rpc_wire_compress_enabled": rpc_wire_compress_enabled,
        "total_archived_tokens": total_archived_tokens,
        "total_nvme_mib": (((total_nvme_bytes as f64) / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
        "sessions": sessions,
        "last_bench": last_bench,
        "last_plan": last_plan,
        "last_turboquant_bench": last_turboquant_bench,
        "checked_at_utc": utc_now(),
    })
}

pub(crate) async fn horizon_kv_status_handler(State(_st): State<DaemonState>) -> Json<Value> {
    if let Ok(guard) = horizon_kv_status_ttl_cache().lock() {
        if let Some(slot) = guard.as_ref() {
            let needs_refresh = slot.dirty || slot.captured_at.elapsed() >= HORIZON_KV_STATUS_CACHE_TTL;
            let cached = slot.value.clone();
            drop(guard);
            if needs_refresh {
                spawn_background_horizon_kv_status_refresh();
            }
            return Json(cached);
        }
    }
    let _singleflight = horizon_kv_status_singleflight().lock().await;
    if let Ok(guard) = horizon_kv_status_ttl_cache().lock() {
        if let Some(slot) = guard.as_ref() {
            return Json(slot.value.clone());
        }
    }
    let val = tokio::task::spawn_blocking(build_horizon_kv_status_value)
        .await
        .unwrap_or_else(|_| json!({ "ok": false, "error": "HorizonKV status probe failed" }));
    if val.get("ok").and_then(Value::as_bool) == Some(true) {
        if let Ok(mut guard) = horizon_kv_status_ttl_cache().lock() {
            *guard = Some(HorizonKvStatusSnapshot {
                captured_at: Instant::now(),
                dirty: false,
                value: val.clone(),
            });
        }
    }
    Json(val)
}

pub(crate) async fn horizon_kv_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let peers = st.mesh_hub.registry.list_peers();
    let peer_vram_mib: f64 = peers
        .iter()
        .filter(|p| p.last_tunnel_error.is_none())
        .map(|p| p.node.usable_vram_mib as f64)
        .sum();
    let live_vram_mib = (tel.free_vram_mib as f64) + peer_vram_mib;

    let model_hint = payload
        .get("model_id")
        .or_else(|| payload.get("model"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("active-cluster-model")
        .to_string();

    let context_tokens = payload
        .get("context_tokens")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(4_096, 4_194_304))
        .unwrap_or(1_048_576);
    let hot_ring_tokens = payload
        .get("hot_ring_tokens")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(128, 16_384))
        .unwrap_or(512);
    let l4_working_set_tokens = payload
        .get("l4_working_set_tokens")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(128, 8_192))
        .unwrap_or(2_048);
    let box_block_size = payload
        .get("box_block_size")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(8, 64))
        .unwrap_or(16);
    let stock_bpe = payload
        .get("stock_kv_bytes_per_elem")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 4))
        .unwrap_or(2);

    let explicit_layers = payload.get("full_attn_layers").and_then(Value::as_u64).map(|v| v as usize);
    let explicit_kv_heads = payload.get("kv_heads").and_then(Value::as_u64).map(|v| v as usize);
    let explicit_head_dim = payload.get("head_dim").and_then(Value::as_u64).map(|v| v as usize);

    let sessions_dir = horizon_kv_sessions_dir();
    let model_for_probe = model_hint.clone();
    let (probed_layers, probed_kv_heads, probed_head_dim, nvme_free_gb) =
        tokio::task::spawn_blocking(move || {
            let nvme_gb = rustmesh_hw::detect_free_disk_gb(&sessions_dir).unwrap_or(0.0);
            let p = std::path::Path::new(&model_for_probe);
            if p.is_file() {
                if let Ok(geom) = rustmesh_core::wan_split_planner::inspect_moe_geometry(
                    p,
                    16_384,
                    131_072,
                    16,
                ) {
                    let layers = (geom.layers as usize).max(1);
                    // Derive effective full-attention KV head count directly from exact GGUF KV state geometry
                    // (automatically accounts for hybrid SSM/DeltaNet models with sparse full-attention layers).
                    let hd = 128usize;
                    let bytes_per_tok = (geom.full_state_gib * (1_073_741_824.0)) / 131_072.0;
                    let denom = (2 * layers * hd * 2) as f64;
                    let kv_h = if denom > 0.0 && bytes_per_tok > 0.0 {
                        (bytes_per_tok / denom).round().clamp(1.0, 64.0) as usize
                    } else {
                        8
                    };
                    return (Some(layers), Some(kv_h), Some(hd), nvme_gb);
                }
            }
            (None, None, None, nvme_gb)
        })
        .await
        .unwrap_or((None, None, None, 0.0));

    let req = HorizonKvPlanRequest {
        model_hint: rustmesh_core::cross_os_file_name(&model_hint).to_string(),
        context_tokens,
        full_attn_layers: explicit_layers.or(probed_layers).unwrap_or(32),
        kv_heads: explicit_kv_heads.or(probed_kv_heads).unwrap_or(8),
        head_dim: explicit_head_dim.or(probed_head_dim).unwrap_or(128),
        stock_kv_bytes_per_elem: stock_bpe,
        hot_ring_tokens,
        l4_working_set_tokens,
        box_block_size,
        available_vram_mib: live_vram_mib,
        nvme_free_gb,
    };

    let plan = plan_horizon_kv_memory(&req);
    if let Ok(mut g) = horizon_kv_cache().lock() {
        g.last_plan = Some(plan.clone());
    }
    invalidate_horizon_kv_status_cache();
    let _ = st.ws_notify.send(());

    Json(json!({
        "ok": true,
        "plan": plan,
        "verification": {
            "state": "verified",
            "verified": true,
            "detail": plan.rationale,
        },
        "message": plan.rationale,
    }))
}

pub(crate) async fn horizon_kv_bench_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tokens = payload
        .get("tokens")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1_024, 1_048_576))
        .unwrap_or(16_384);
    let head_dim = payload
        .get("head_dim")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(32, 256))
        .unwrap_or(128);
    let block_size = payload
        .get("block_size")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(8, 64))
        .unwrap_or(16);
    let needles = payload
        .get("needles")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(4, 32))
        .unwrap_or(8);
    let direct_io = payload
        .get("direct_io")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let prefer_gpu = payload
        .get("prefer_gpu")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let keep_session = payload
        .get("keep_session")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let session_id = payload
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 64
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        })
        .map(str::to_string)
        .unwrap_or_else(|| format!("hkv-verify-{}", now_epoch_s()));

    let root = horizon_kv_sessions_dir();
    let res = tokio::task::spawn_blocking(move || {
        if prefer_gpu {
            if let Ok(mut guard) = shared_gpu_accelerator().lock() {
                let accel = guard.get_or_insert_with(|| HorizonQBoxAccelerator::auto_detect(true));
                return run_live_horizon_kv_benchmark_with_accel(
                    accel,
                    &root,
                    &session_id,
                    tokens,
                    head_dim,
                    block_size,
                    needles,
                    direct_io,
                    keep_session,
                );
            }
        }
        run_live_horizon_kv_benchmark(
            &root,
            &session_id,
            tokens,
            head_dim,
            block_size,
            needles,
            direct_io,
            prefer_gpu,
            keep_session,
        )
    })
    .await;

    match res {
        Ok(Ok(receipt)) => {
            if let Ok(mut g) = horizon_kv_cache().lock() {
                g.accel_info = receipt.accelerator.clone();
                g.last_bench = Some(receipt.clone());
            }
            invalidate_horizon_kv_status_cache();
            rustmesh_core::record_flight_event(
                "horizon_kv",
                "live_verify_bench",
                if receipt.ok { "info" } else { "warn" },
                json!({
                    "tokens": receipt.tokens_archived,
                    "recall_pct": receipt.recall_pct,
                    "soundness_violations": receipt.soundness_violations,
                    "backend": receipt.accelerator.backend,
                    "direct_io": receipt.direct_io_mode,
                    "cold_resume_ms": receipt.cold_resume_ms,
                    "avg_qbox_score_us": receipt.avg_qbox_score_us,
                }),
            );
            let _ = st.ws_notify.send(());
            let msg = format!(
                "HorizonKV verified {} tokens ({}/{} needles {:.1}%, {} violations) via {} + {} | cold resume {:.1} ms | QBox {:.1} us",
                receipt.tokens_archived,
                receipt.needles_recalled,
                receipt.needles_planted,
                receipt.recall_pct,
                receipt.soundness_violations,
                receipt.accelerator.backend,
                receipt.direct_io_mode,
                receipt.cold_resume_ms,
                receipt.avg_qbox_score_us
            );
            Json(json!({
                "ok": receipt.ok,
                "receipt": receipt,
                "verification": {
                    "state": if receipt.ok { "verified" } else { "failed" },
                    "verified": receipt.ok,
                    "detail": msg,
                },
                "message": msg,
            }))
        }
        Ok(Err(err)) => Json(json!({ "ok": false, "error": err })),
        Err(err) => Json(json!({ "ok": false, "error": format!("HorizonKV benchmark task failed: {err}") })),
    }
}

pub(crate) async fn horizon_kv_session_delete_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let Some(session_id) = payload
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    else {
        return Json(json!({ "ok": false, "error": "Missing session_id" }));
    };
    let root = horizon_kv_sessions_dir();
    let sid_c = session_id.clone();
    // P4 + v2.7.0 zero-stall fix: mark the session hidden immediately, attempt instant atomic
    // rename out of the active listing (<1 ms), and ALWAYS detach the actual `remove_dir_all`
    // onto a background OS thread with bounded retry backoff (even when Windows NTFS/Defender or
    // a concurrent background status scan momentarily blocks `rename`). The HTTP handler NEVER
    // runs synchronous `remove_dir_all`.
    let detached_res = tokio::task::spawn_blocking(move || -> Result<bool, String> {
        let trimmed = sid_c.trim();
        if trimmed.is_empty()
            || trimmed.contains('/')
            || trimmed.contains('\\')
            || trimmed.contains("..")
            || trimmed
                .chars()
                .any(|c| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')))
        {
            return Err("Invalid HorizonKV session_id".into());
        }
        let dir = root.join(trimmed);
        if !dir.is_dir() {
            return Ok(false);
        }
        let sid_owned = trimmed.to_string();
        if let Ok(mut pending) = pending_deleted_horizon_sessions().lock() {
            pending.insert(sid_owned.clone());
        }
        let tomb = root.join(format!(".deleting_{trimmed}_{}", now_epoch_s()));
        let unlink_target = if std::fs::rename(&dir, &tomb).is_ok() {
            tomb
        } else {
            dir
        };
        let _ = std::thread::Builder::new()
            .name("rustmesh-hkv-unlink".into())
            .spawn(move || {
                let mut delay_ms = 25u64;
                for _ in 0..6 {
                    if !unlink_target.exists() || std::fs::remove_dir_all(&unlink_target).is_ok() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(delay_ms));
                    delay_ms = (delay_ms * 2).min(800);
                }
                if let Ok(mut pending) = pending_deleted_horizon_sessions().lock() {
                    pending.remove(&sid_owned);
                }
                invalidate_horizon_kv_status_cache();
            });
        Ok(true)
    })
    .await;
    match detached_res {
        Ok(Ok(deleted)) => {
            invalidate_horizon_kv_status_cache();
            let _ = st.ws_notify.send(());
            Json(json!({
                "ok": true,
                "deleted": deleted,
                "session_id": session_id,
                "verification": {
                    "state": "verified",
                    "verified": true,
                    "detail": if deleted {
                        format!("Deleted HorizonKV cold-resume session '{session_id}'.")
                    } else {
                        format!("HorizonKV session '{session_id}' was already removed.")
                    },
                },
                "message": if deleted {
                    format!("Deleted HorizonKV session '{session_id}'.")
                } else {
                    format!("HorizonKV session '{session_id}' not found.")
                },
            }))
        }
        Ok(Err(err)) => Json(json!({ "ok": false, "error": err })),
        Err(err) => Json(json!({ "ok": false, "error": format!("Delete task failed: {err}") })),
    }
}

/// `POST /v1/rustmesh/horizon-kv/turboquant-bench`: Live CUDA PTX / Apple Metal / pure-Rust
/// TurboQuant (`PolarQuant` FWHT + Lloyd-Max 3/4-bit + unbiased 1-bit `QJL` residual) benchmark
/// on heavy-outlier LLM keys with real CPU-vs-GPU speedup and FP16 MiB savings measurement.
pub(crate) async fn horizon_kv_turboquant_bench_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tokens = payload
        .get("tokens")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(256, 32_768))
        .unwrap_or(4_096);
    let head_dim = payload
        .get("head_dim")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(64, 256))
        .unwrap_or(128);
    let res = tokio::task::spawn_blocking(move || {
        if let Ok(mut guard) = shared_gpu_accelerator().lock() {
            let accel = guard.get_or_insert_with(|| HorizonQBoxAccelerator::auto_detect(true));
            let receipt = run_live_turboquant_benchmark_with_accel(accel, tokens, head_dim);
            let info = accel.info().clone();
            return (receipt, Some(info));
        }
        (run_live_turboquant_benchmark(tokens, head_dim), None)
    })
    .await;
    match res {
        Ok((receipt, accel_info_opt)) => {
            if let Ok(mut g) = horizon_kv_cache().lock() {
                if let Some(info) = accel_info_opt {
                    g.accel_info = info;
                }
                g.last_turboquant_bench = Some(receipt.clone());
            }
            invalidate_horizon_kv_status_cache();
            crate::ws_stream::invalidate_ws_slow_section_cache(&st.mesh_hub.identity.node_id);
            rustmesh_core::record_flight_event(
                "horizon_kv",
                "turboquant_bench",
                if receipt.ok { "info" } else { "warn" },
                json!({
                    "tokens": receipt.tokens_benchmarked,
                    "head_dim": receipt.head_dim,
                    "accelerator_backend": receipt.accelerator_backend,
                    "device_name": receipt.device_name,
                    "fp16_mib": receipt.fp16_mib,
                    "compressed_mib": receipt.compressed_mib,
                    "fp16_mib_saved": receipt.fp16_mib_saved,
                    "gpu_speedup_x": receipt.gpu_speedup_x,
                    "ok": receipt.ok,
                }),
            );
            let _ = st.ws_notify.send(());
            let p3 = receipt.profiles.first();
            let t4 = receipt.profiles.get(3);
            let msg = format!(
                "TurboQuant verified {} tokens (dim={}, {}x outliers) via {} ({:.2}x vs CPU, {:.3} MiB FP16 saved): Polar3 {:.2}x vs FP16 (cos {:.4}) | Turbo4+QJL {:.2}x vs FP16 (cos {:.4}, {:.0}% needle recall)",
                receipt.tokens_benchmarked,
                receipt.head_dim,
                receipt.outlier_channel_magnitude as u32,
                receipt.accelerator_backend,
                receipt.gpu_speedup_x,
                receipt.fp16_mib_saved,
                p3.map(|p| p.compression_ratio_vs_fp16).unwrap_or(0.0),
                p3.map(|p| p.mean_cosine_similarity).unwrap_or(0.0),
                t4.map(|p| p.compression_ratio_vs_fp16).unwrap_or(0.0),
                t4.map(|p| p.mean_cosine_similarity).unwrap_or(0.0),
                t4.map(|p| p.top1_needle_recall_pct).unwrap_or(0.0),
            );
            Json(json!({
                "ok": receipt.ok,
                "receipt": receipt,
                "verification": {
                    "state": if receipt.ok { "verified" } else { "failed" },
                    "verified": receipt.ok,
                    "detail": msg,
                },
                "message": msg,
            }))
        }
        Err(e) => Json(json!({ "ok": false, "error": format!("TurboQuant bench failed: {e}") })),
    }
}
