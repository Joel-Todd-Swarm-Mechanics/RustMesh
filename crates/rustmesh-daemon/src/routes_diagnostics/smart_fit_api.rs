//! Unified Smart Fit Execution Planner (`POST /v1/rustmesh/smart-fit/plan`).
//!
//! Computes deterministic, hardware-honest placement plans across:
//! 1. `local_hub_only` (strict default: Primary Hub GPU(s), FreeToken `q*` RAM spill, or Magnitude 3-tier NVMe)
//! 2. `remote_peer` (whole-model native `llama-server` on a single enrolled QUIC peer)
//! 3. `cooperative_mesh` (Hub GPUs + `<15ms` non-stale wired RPC peers in `[RPC0..M, Hub_GPU0..K]` split order)

use std::path::{Path, PathBuf};

use crate::*;
use rustmesh_core::friendly_node_display_name;

#[derive(Debug, Clone, Default, serde::Deserialize)]
pub(crate) struct SmartFitPlanRequest {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub target_scope: Option<String>,
    #[serde(default)]
    pub peer_node_id: Option<String>,
    #[serde(default)]
    pub placement_mode: Option<String>,
    #[serde(default)]
    pub context_tokens: Option<u32>,
    #[serde(default)]
    pub kv_cache_quant: Option<String>,
    #[serde(default)]
    pub parallel_slots: Option<u32>,
    #[serde(default)]
    pub model_size_gib: Option<f64>,
}

fn round2(v: f64) -> f64 {
    ((v * 100.0).round()) / 100.0
}

fn normalize_target_scope(raw: Option<&str>) -> &'static str {
    match raw.unwrap_or("local_hub_only").trim().to_ascii_lowercase().as_str() {
        "remote_peer" | "remote" | "peer" | "single_remote" => "remote_peer",
        "cooperative_mesh" | "mesh" | "cooperative" | "rpc_split" => "cooperative_mesh",
        _ => "local_hub_only",
    }
}

fn normalize_placement_mode(raw: Option<&str>) -> &'static str {
    match raw.unwrap_or("auto").trim().to_ascii_lowercase().as_str() {
        "local_gpu" | "vram_only" | "llama_server" => "local_gpu",
        "freetoken_qstar" | "freetoken" | "qstar" => "freetoken_qstar",
        "magnitude_3tier" | "magnitude" | "three_tier" => "magnitude_3tier",
        _ => "auto",
    }
}

fn estimate_kv_cache_gib(
    total_params_b: f64,
    active_params_b: f64,
    is_sparse_moe: bool,
    context_tokens: u32,
    parallel_slots: u32,
    kv_quant: &str,
) -> f64 {
    let attn_b = if is_sparse_moe {
        active_params_b.clamp(2.0, 64.0)
    } else {
        total_params_b.clamp(1.0, 405.0)
    };
    let scale = (attn_b / 8.0).sqrt().clamp(0.45, 3.8);
    let quant_mult = match kv_quant.trim().to_ascii_lowercase().as_str() {
        "f16" | "bf16" => 1.0,
        "q4_0" | "q4_1" | "iq4_nl" | "nvfp4" => 0.29,
        _ => 0.53,
    };
    let ctx_mult = (context_tokens.max(1_024) as f64) / 8_192.0;
    let slot_mult = 1.0 + (parallel_slots.saturating_sub(1) as f64) * 0.35;
    let kv_only = 0.095 * scale * ctx_mult * slot_mult * quant_mult;
    // Include 0.35 GiB runtime compute/activation scratch buffer so fit checks never cut to 0 MiB margin.
    round2((kv_only + 0.35).max(0.40))
}

fn resolve_local_model_bytes(st: &DaemonState, model_hint: &str) -> Option<u64> {
    let trimmed = model_hint.trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = Path::new(trimmed);
    if direct.is_file() {
        let sz = rustmesh_core::total_gguf_model_bytes(direct);
        if sz > 0 {
            return Some(sz);
        }
        if let Ok(meta) = std::fs::metadata(direct) {
            if meta.len() > 0 {
                return Some(meta.len());
            }
        }
    }
    if let Some(b) = process_supervisor::resolve_model_bytes_cached(trimmed) {
        if b > 0 {
            return Some(b);
        }
    }
    let base = rustmesh_core::cross_os_file_name(trimmed);
    if !base.is_empty() {
        let discovered = crate::v2_features::discover_local_gguf_files(st);
        if let Some((_, path, sz)) = discovered
            .into_iter()
            .find(|(name, _, _)| name.eq_ignore_ascii_case(base))
        {
            let total = rustmesh_core::total_gguf_model_bytes(&path);
            return Some(if total > 0 { total } else { sz });
        }
    }
    None
}

fn snap_context_bucket(raw: u32) -> u32 {
    for b in [
        4_096u32, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576, 2_097_152,
        4_194_304,
    ] {
        if raw <= b {
            return b;
        }
    }
    4_194_304
}

pub(crate) async fn smart_fit_plan_handler(
    State(st): State<DaemonState>,
    Json(req): Json<SmartFitPlanRequest>,
) -> Json<Value> {
    let target_scope = normalize_target_scope(req.target_scope.as_deref());
    let placement_mode = normalize_placement_mode(req.placement_mode.as_deref());
    let raw_ctx = req.context_tokens.unwrap_or(16_384).clamp(1_024, 4_194_304);
    let context_tokens = snap_context_bucket(raw_ctx);
    let parallel_slots = req.parallel_slots.unwrap_or(2).clamp(1, 16);
    let model_trimmed = req.model.trim().to_string();

    let tel = st.telemetry_rx.borrow().clone();
    let hub_id = st.mesh_hub.identity.node_id.clone();
    let hub_yielded = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
    let enrolled_peers = st.mesh_hub.registry.list_peers();

    let (op_thresh, hub_thermal_latched, latched_peers) = st
        .patrol
        .lock()
        .map(|mut p| {
            let th = p.thresholds.clone();
            let now_s = now_epoch_s();
            let hub_l = p.update_thermal_hysteresis_latch(
                &hub_id,
                tel.gpu_temp_c,
                th.thermal_auto_yield_c,
                th.thermal_resume_c,
                now_s,
            ) || p.is_node_thermally_latched("hub-local");
            let mut peer_l = std::collections::BTreeSet::new();
            for peer in &enrolled_peers {
                let pol = rustmesh_core::resolve_device_training_policy(
                    &th,
                    &peer.node.node_id,
                    &peer.node.gpu_model,
                    peer.node.total_vram_or_uma_mib,
                    &peer.node.os_family,
                    false,
                );
                let trip = pol.thermal_pause_c.min(th.thermal_auto_yield_c);
                let res = pol.thermal_resume_c.min(th.thermal_resume_c);
                if p.update_thermal_hysteresis_latch(
                    &peer.node.node_id,
                    peer.gpu_temp_c,
                    trip,
                    res,
                    now_s,
                ) {
                    peer_l.insert(peer.node.node_id.clone());
                }
            }
            (th, hub_l, peer_l)
        })
        .unwrap_or_else(|_| {
            (
                rustmesh_core::OperatorThresholds::default(),
                false,
                std::collections::BTreeSet::new(),
            )
        });

    let hub_thermal_blocked = hub_thermal_latched
        || tel.gpu_temp_c >= op_thresh.thermal_auto_yield_c
        || tel.thermal_throttling;

    let hub_tune = rustmesh_hw::synthesize_accelerator_tuning(
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let hub_is_uma = hub_tune.supports_unified_memory_zero_copy;
    let hub_vram_guard_label =
        rustmesh_core::vram_guard_label_for_os(std::env::consts::OS, hub_is_uma);

    let hub_gpu_slices_mib = crate::routes_mesh::extract_hub_gpu_usable_slices(&tel);
    let hub_slices_sum_mib: u64 = hub_gpu_slices_mib.iter().sum();
    let hub_safe_vram_mib = if tel.local_gpus.len() > 1 {
        hub_slices_sum_mib
    } else {
        tel.wddm_safe_allocatable_mib.max(hub_slices_sum_mib)
    };
    let hub_safe_vram_gib = round2(hub_safe_vram_mib as f64 / 1024.0);

    let shard_probe_path = st
        .mesh_hub
        .registry
        .shard_dir()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let st_for_bytes = st.clone();
    let model_for_bytes = model_trimmed.clone();
    let explicit_gib = req.model_size_gib.filter(|&g| g > 0.0);
    let (resolved_bytes, host_total_ram_mib, host_free_ram_mib, hub_nvme_free_gib) =
        tokio::task::spawn_blocking(move || {
            let bytes = if let Some(gib) = explicit_gib {
                Some((gib * 1024.0 * 1024.0 * 1024.0) as u64)
            } else {
                resolve_local_model_bytes(&st_for_bytes, &model_for_bytes)
            };
            let tot_ram = rustmesh_hw::detect_host_total_ram_mib();
            let free_ram = rustmesh_hw::detect_host_free_ram_mib();
            let disk_gb = rustmesh_hw::detect_free_disk_gb(&shard_probe_path).unwrap_or(0.0);
            (bytes, tot_ram, free_ram, disk_gb)
        })
        .await
        .unwrap_or_else(|_| {
            (
                None,
                rustmesh_hw::detect_host_total_ram_mib(),
                rustmesh_hw::detect_host_free_ram_mib(),
                0.0,
            )
        });

    let os_ram_reserve_gib = if host_total_ram_mib >= 64 * 1024 {
        4.5
    } else {
        3.0
    };
    let hub_safe_ram_budget_gib = if hub_is_uma {
        0.0
    } else {
        round2(((host_free_ram_mib as f64 / 1024.0) - os_ram_reserve_gib).max(0.0))
    };

    let (inferred_gb, total_params_b, active_params_b) = if model_trimmed.is_empty() {
        (0.0, 8.0, 8.0)
    } else {
        rustmesh_core::infer_moe_model_footprint(
            &model_trimmed,
            resolved_bytes,
            (5.2, 8.0, 8.0),
        )
    };
    let weights_gib = round2(explicit_gib.unwrap_or(inferred_gb));
    let est_model_bytes =
        resolved_bytes.unwrap_or((weights_gib * 1024.0 * 1024.0 * 1024.0) as u64);
    let is_sparse_moe = (total_params_b >= 24.0
        && active_params_b > 0.0
        && active_params_b <= total_params_b * 0.45)
        || rustmesh_core::is_ultra_sparse_moe_arch("", &model_trimmed);

    // Evaluate `<15ms` non-stale wired RPC eligibility across all enrolled QUIC peers.
    let mut eligible_rpc_peers: Vec<Value> = Vec::new();
    let mut excluded_rpc_peers: Vec<Value> = Vec::new();
    let mut eligible_peer_slices_mib: Vec<u64> = Vec::new();
    let mut eligible_rpc_endpoints: Vec<String> = Vec::new();
    let mut rpc_target_devices: Vec<Value> = Vec::new();

    for p in &enrolled_peers {
        let p_display = friendly_node_display_name(&p.node.node_id, &p.node.hostname);
        let route = if p.connection_route.is_empty() {
            "unknown"
        } else {
            p.connection_route.as_str()
        };
        let route_low = route.to_ascii_lowercase();
        let is_stale = p.stale || p.heartbeat_age_s >= rustmesh_core::PEER_HEARTBEAT_STALE_SECS;
        let is_thermally_blocked = latched_peers.contains(&p.node.node_id)
            || p.gpu_temp_c >= op_thresh.thermal_auto_yield_c;
        let is_wifi = route_low.contains("wifi") || route_low.contains("wlan");
        let is_high_rtt = p.node.rtt_ms >= 15.0
            || !crate::routes_mesh::is_auto_rpc_split_latency_eligible(route, p.node.rtt_ms);

        let exclusion: Option<(&'static str, String)> = if is_stale {
            Some((
                "stale_heartbeat",
                format!(
                    "Heartbeat stale ({}s >= {}s threshold)",
                    p.heartbeat_age_s,
                    rustmesh_core::PEER_HEARTBEAT_STALE_SECS
                ),
            ))
        } else if !p.auth_verified {
            Some((
                "unverified_auth",
                "Mutual Ed25519 ticket verification is incomplete.".to_string(),
            ))
        } else if let Some(ref terr) = p.last_tunnel_error.as_ref().or(p.last_rpc_tunnel_error.as_ref()) {
            Some(("tunnel_degraded", format!("QUIC/RPC tunnel degraded: {terr}")))
        } else if p.local_rpc_tunnel_endpoint.is_none() {
            Some((
                "rpc_not_running",
                "Peer has no active ggml-rpc tunnel (--start-rpc disabled).".to_string(),
            ))
        } else if is_thermally_blocked {
            Some((
                "thermal_cooldown",
                format!("Peer GPU at {}C is in thermal cooldown.", p.gpu_temp_c),
            ))
        } else if is_wifi {
            Some((
                "wifi_link_excluded",
                "Wi-Fi link excluded from per-token RPC barrier split (use wired Ethernet/TB5 or Single Remote Machine).".to_string(),
            ))
        } else if is_high_rtt {
            Some((
                "rtt_over_15ms",
                format!(
                    "RTT {:.1} ms >= 15.0 ms cooperative RPC ceiling (use Single Remote Machine whole-model serve instead).",
                    p.node.rtt_ms
                ),
            ))
        } else if p.node.usable_vram_mib < 1_536 {
            Some((
                "insufficient_vram",
                format!(
                    "Usable VRAM ({} MiB) is below 1,536 MiB minimum RPC slice.",
                    p.node.usable_vram_mib
                ),
            ))
        } else {
            None
        };

        if let Some((code, reason)) = exclusion {
            excluded_rpc_peers.push(json!({
                "node_id": p.node.node_id,
                "display_name": p_display,
                "hostname": p.node.hostname,
                "os_family": p.node.os_family,
                "gpu_model": p.node.gpu_model,
                "rtt_ms": round2(p.node.rtt_ms),
                "heartbeat_age_s": p.heartbeat_age_s,
                "stale": is_stale,
                "connection_route": route,
                "reason_code": code,
                "reason": reason,
            }));
        } else if let Some(ref ep) = p.local_rpc_tunnel_endpoint {
            let rpc_idx = eligible_rpc_peers.len();
            let peer_tune = rustmesh_hw::synthesize_accelerator_tuning(
                &p.node.gpu_model,
                p.node.total_vram_or_uma_mib,
                &p.node.os_family,
            );
            let peer_guard = rustmesh_core::vram_guard_label_for_os(
                &p.node.os_family,
                peer_tune.supports_unified_memory_zero_copy,
            );
            let peer_safe_gib = round2(p.node.usable_vram_mib as f64 / 1024.0);
            eligible_peer_slices_mib.push(p.node.usable_vram_mib);
            eligible_rpc_endpoints.push(ep.clone());
            eligible_rpc_peers.push(json!({
                "node_id": p.node.node_id,
                "display_name": p_display,
                "hostname": p.node.hostname,
                "os_family": p.node.os_family,
                "gpu_model": p.node.gpu_model,
                "usable_vram_mib": p.node.usable_vram_mib,
                "safe_vram_gib": peer_safe_gib,
                "rtt_ms": round2(p.node.rtt_ms),
                "heartbeat_age_s": p.heartbeat_age_s,
                "connection_route": route,
                "rpc_endpoint": ep,
                "vram_guard_label": peer_guard,
            }));
            rpc_target_devices.push(json!({
                "slot": format!("RPC{rpc_idx}"),
                "role": "rpc_peer",
                "node_id": p.node.node_id,
                "display_name": p_display,
                "gpu_model": p.node.gpu_model,
                "os_family": p.node.os_family,
                "safe_vram_gib": peer_safe_gib,
                "rtt_ms": round2(p.node.rtt_ms),
                "vram_guard_label": peer_guard,
            }));
        }
    }

    let hub_target_devices: Vec<Value> = if !tel.local_gpus.is_empty() {
        tel.local_gpus
            .iter()
            .map(|g| {
                let usable = if g.wddm_safe_mib > 0 {
                    g.wddm_safe_mib
                } else {
                    g.free_vram_mib
                };
                json!({
                    "slot": format!("Hub_GPU{}", g.index),
                    "role": "hub_gpu",
                    "node_id": hub_id,
                    "display_name": format!("Primary Hub GPU #{}", g.index),
                    "gpu_model": g.name,
                    "os_family": std::env::consts::OS,
                    "safe_vram_gib": round2(usable as f64 / 1024.0),
                    "rtt_ms": 0.0,
                    "vram_guard_label": hub_vram_guard_label,
                })
            })
            .collect()
    } else {
        vec![json!({
            "slot": "Hub_GPU0",
            "role": "hub_gpu",
            "node_id": hub_id,
            "display_name": "Primary Hub GPU #0",
            "gpu_model": tel.gpu_device_name,
            "os_family": std::env::consts::OS,
            "safe_vram_gib": hub_safe_vram_gib,
            "rtt_ms": 0.0,
            "vram_guard_label": hub_vram_guard_label,
        })]
    };

    let pooled_rpc_peers_mib: u64 = eligible_peer_slices_mib.iter().sum();
    let pooled_mesh_safe_mib = pooled_rpc_peers_mib.saturating_add(hub_safe_vram_mib);
    let pooled_mesh_safe_gib = round2(pooled_mesh_safe_mib as f64 / 1024.0);
    let auto_mesh_split = crate::routes_mesh::build_auto_rpc_first_tensor_split(
        &eligible_peer_slices_mib,
        &hub_gpu_slices_mib,
    );

    // Resolve adaptive or explicit KV quantization for the active target scope's VRAM pool.
    let requested_kv_raw = req
        .kv_cache_quant
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("auto");
    let kv_is_auto = requested_kv_raw.eq_ignore_ascii_case("auto");

    let selected_peer = req
        .peer_node_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|pid| {
            enrolled_peers
                .iter()
                .find(|p| p.node.node_id == pid || p.node.hostname.eq_ignore_ascii_case(pid))
        });

    let scope_pool_mib = match target_scope {
        "remote_peer" => selected_peer.map(|p| p.node.usable_vram_mib).unwrap_or(0),
        "cooperative_mesh" => pooled_mesh_safe_mib,
        _ => hub_safe_vram_mib,
    };
    let resolved_kv_quant = if kv_is_auto {
        let base_kv = if target_scope == "remote_peer" {
            if let Some(p) = selected_peer {
                rustmesh_hw::synthesize_accelerator_tuning(
                    &p.node.gpu_model,
                    p.node.total_vram_or_uma_mib,
                    &p.node.os_family,
                )
                .recommended_kv_quant
            } else {
                hub_tune.recommended_kv_quant.clone()
            }
        } else {
            hub_tune.recommended_kv_quant.clone()
        };
        crate::routes_mesh::select_adaptive_kv_cache_quant_for_bytes(
            est_model_bytes,
            scope_pool_mib,
            &base_kv,
            if target_scope == "cooperative_mesh" {
                RealEngineKind::LlamaServerRpc
            } else {
                RealEngineKind::LlamaServer
            },
        )
    } else {
        requested_kv_raw.to_ascii_lowercase()
    };

    let kv_cache_gib = if model_trimmed.is_empty() {
        0.0
    } else {
        estimate_kv_cache_gib(
            total_params_b,
            active_params_b,
            is_sparse_moe,
            context_tokens,
            parallel_slots,
            &resolved_kv_quant,
        )
    };
    let total_in_vram_need_gib = round2(weights_gib + kv_cache_gib);

    // Pre-compute the 4 mode alternatives for `Compare All Modes` so the operator always sees
    // honest capacity numbers across Local GPU, Cooperative Mesh, FreeToken q*, and Magnitude 3-Tier.
    let hub_block_reason: Option<String> = if hub_yielded {
        Some("HUB_GPU_YIELDED: Primary Hub GPU is yielded to external training; disable Yield Local GPU or select Single Remote Machine.".to_string())
    } else if hub_thermal_blocked {
        Some(format!(
            "THERMAL_COOLDOWN_BLOCK: Primary Hub GPU at {}C must cool <= {}C before spawning local GPU workers.",
            tel.gpu_temp_c, op_thresh.thermal_resume_c
        ))
    } else if model_trimmed.is_empty() {
        Some("MODEL_REQUIRED: Select or enter a GGUF model to compute placement.".to_string())
    } else {
        None
    };

    // Row 1: Local Hub GPU (`local_gpu`)
    let alt_local_ok = hub_block_reason.is_none()
        && hub_safe_vram_gib > 0.0
        && total_in_vram_need_gib <= hub_safe_vram_gib;
    let alt_local_reason = if let Some(ref b) = hub_block_reason {
        b.clone()
    } else if alt_local_ok {
        format!(
            "Fits 100% inside Primary Hub safe VRAM ({total_in_vram_need_gib:.2} / {hub_safe_vram_gib:.2} GiB, {hub_vram_guard_label}) with zero PCIe spill."
        )
    } else {
        format!(
            "Needs {total_in_vram_need_gib:.2} GiB ({weights_gib:.2} GiB weights + {kv_cache_gib:.2} GiB KV), exceeding Hub safe ceiling ({hub_safe_vram_gib:.2} GiB)."
        )
    };

    // Row 2: Cooperative Mesh Split (`cooperative_mesh`)
    let alt_mesh_ok = hub_block_reason.is_none()
        && !eligible_rpc_peers.is_empty()
        && total_in_vram_need_gib <= pooled_mesh_safe_gib;
    let alt_mesh_reason = if let Some(ref b) = hub_block_reason {
        b.clone()
    } else if eligible_rpc_peers.is_empty() {
        "No <15 ms non-stale wired QUIC peers with active ggml-rpc tunnels are currently online.".to_string()
    } else if alt_mesh_ok {
        format!(
            "Pools {} wired RPC peer(s) + Primary Hub ({total_in_vram_need_gib:.2} / {pooled_mesh_safe_gib:.2} GiB pooled safe VRAM; split {}).",
            eligible_rpc_peers.len(),
            auto_mesh_split.as_deref().unwrap_or("auto")
        )
    } else {
        format!(
            "Needs {total_in_vram_need_gib:.2} GiB, exceeding pooled Hub + wired RPC safe VRAM ({pooled_mesh_safe_gib:.2} GiB)."
        )
    };

    // Row 3: FreeToken q* (`freetoken_qstar`) - spills cold weights and, for giant 1M-4M contexts,
    // overflows KV cache into unswapped Host RAM (`--no-kv-offload`) so single-GPU hosts never OOM.
    let ft_kv_in_host_ram = (kv_cache_gib + 1.0) > hub_safe_vram_gib;
    let ft_vram_weights_gib = if ft_kv_in_host_ram {
        round2(weights_gib.min((hub_safe_vram_gib - 0.5).max(0.0)))
    } else {
        round2(weights_gib.min((hub_safe_vram_gib - kv_cache_gib).max(0.0)))
    };
    let ft_ram_spill_gib = if ft_kv_in_host_ram {
        round2(kv_cache_gib + (weights_gib - ft_vram_weights_gib).max(0.0))
    } else {
        round2((weights_gib - ft_vram_weights_gib).max(0.0))
    };
    let alt_ft_ok = hub_block_reason.is_none()
        && hub_safe_vram_gib >= 1.0
        && ft_ram_spill_gib <= hub_safe_ram_budget_gib;
    let alt_ft_reason = if let Some(ref b) = hub_block_reason {
        b.clone()
    } else if hub_safe_vram_gib < 1.0 {
        format!(
            "Primary Hub safe VRAM ({hub_safe_vram_gib:.2} GiB) is too low to keep active compute buffers on GPU."
        )
    } else if alt_ft_ok && ft_kv_in_host_ram {
        format!(
            "Giant KV cache ({kv_cache_gib:.2} GiB) exceeds Primary Hub safe VRAM ({hub_safe_vram_gib:.2} GiB); keeps {ft_vram_weights_gib:.2} GiB of weights on GPU and spills KV cache into unswapped Host RAM ({ft_ram_spill_gib:.2} / {hub_safe_ram_budget_gib:.2} GiB RAM via Host-RAM KV offload)."
        )
    } else if alt_ft_ok {
        format!(
            "Keeps {ft_vram_weights_gib:.2} GiB hot ClassLRU experts + {kv_cache_gib:.2} GiB KV in VRAM (`--moe-cache-fit` / FreeToken q*) and co-executes {ft_ram_spill_gib:.2} GiB in Host RAM ({hub_safe_ram_budget_gib:.2} GiB unswapped budget)."
        )
    } else {
        format!(
            "Needs {ft_ram_spill_gib:.2} GiB Host RAM spill (weights + KV), exceeding unswapped Host RAM budget ({hub_safe_ram_budget_gib:.2} GiB)."
        )
    };

    // Row 4: Magnitude 3-Tier (`magnitude_3tier`)
    let mag_vram_weights_gib = ft_vram_weights_gib;
    let mag_ram_spill_gib = round2(ft_ram_spill_gib.min(hub_safe_ram_budget_gib));
    let mag_nvme_stream_gib = round2((weights_gib - mag_vram_weights_gib - mag_ram_spill_gib).max(0.0));
    let alt_mag_ok = hub_block_reason.is_none()
        && (kv_cache_gib + 1.0) <= hub_safe_vram_gib
        && mag_nvme_stream_gib <= hub_nvme_free_gib.max(weights_gib);
    let alt_mag_reason = if let Some(ref b) = hub_block_reason {
        b.clone()
    } else if (kv_cache_gib + 1.0) > hub_safe_vram_gib {
        format!(
            "KV cache + hot weights ({:.2} GiB) exceeds Primary Hub safe VRAM ({hub_safe_vram_gib:.2} GiB).",
            kv_cache_gib + 1.0
        )
    } else {
        format!(
            "3-tier streaming: {mag_vram_weights_gib:.2} GiB VRAM + {mag_ram_spill_gib:.2} GiB RAM + {mag_nvme_stream_gib:.2} GiB read-only Direct-IO NVMe (built-in predictive prefetch)."
        )
    };

    // Compute the primary execution plan for the selected `target_scope` + `placement_mode`.
    let mut ok = true;
    let where_label: String;
    let vram_guard_label: String;
    let resolved_engine_id: String;
    let engine_badge: String;
    let safe_vram_ceiling_gib: f64;
    let mut vram_weights_used_gib: f64 = weights_gib;
    let mut host_ram_spill_gib: f64 = 0.0;
    let mut nvme_stream_gib: f64 = 0.0;
    let mut rpc_first_tensor_split: Option<String> = None;
    let target_devices: Vec<Value>;
    let why_chosen: String;
    let mut blocking_error: Option<String> = None;
    let selected_alt_key: &'static str;
    let cta_label: String;
    let dispatch_endpoint: &'static str;

    match target_scope {
        "remote_peer" => {
            dispatch_endpoint = "/v1/rustmesh/peers/serve";
            resolved_engine_id = "quic_peer_llama_server".to_string();
            engine_badge = "Remote Native llama-server (QUIC Tunnel)".to_string();
            selected_alt_key = "remote_peer";
            if let Some(p) = selected_peer {
                let p_display = friendly_node_display_name(&p.node.node_id, &p.node.hostname);
                let p_tune = rustmesh_hw::synthesize_accelerator_tuning(
                    &p.node.gpu_model,
                    p.node.total_vram_or_uma_mib,
                    &p.node.os_family,
                );
                vram_guard_label = rustmesh_core::vram_guard_label_for_os(
                    &p.node.os_family,
                    p_tune.supports_unified_memory_zero_copy,
                )
                .to_string();
                where_label = format!("Single Remote Machine ({p_display})");
                cta_label = format!("Load on Remote Node ({p_display})");
                safe_vram_ceiling_gib = round2(p.node.usable_vram_mib as f64 / 1024.0);
                target_devices = vec![json!({
                    "slot": "Remote_GPU0",
                    "role": "remote_peer_gpu",
                    "node_id": p.node.node_id,
                    "display_name": p_display,
                    "gpu_model": p.node.gpu_model,
                    "os_family": p.node.os_family,
                    "safe_vram_gib": safe_vram_ceiling_gib,
                    "rtt_ms": round2(p.node.rtt_ms),
                    "vram_guard_label": vram_guard_label,
                })];

                let is_stale =
                    p.stale || p.heartbeat_age_s >= rustmesh_core::PEER_HEARTBEAT_STALE_SECS;
                let is_therm = latched_peers.contains(&p.node.node_id)
                    || p.gpu_temp_c >= op_thresh.thermal_auto_yield_c;
                if model_trimmed.is_empty() {
                    ok = false;
                    blocking_error = Some(
                        "MODEL_REQUIRED: Select or enter a GGUF model to serve on the remote machine."
                            .to_string(),
                    );
                    why_chosen = "Awaiting model selection for remote peer placement.".to_string();
                } else if is_stale {
                    ok = false;
                    blocking_error = Some(format!(
                        "PEER_STALE_BLOCK: Peer '{p_display}' heartbeat is stale ({}s >= {}s threshold). Wait for QUIC reconnect or run Patrol.",
                        p.heartbeat_age_s,
                        rustmesh_core::PEER_HEARTBEAT_STALE_SECS
                    ));
                    why_chosen = format!("Peer '{p_display}' is currently stale.");
                } else if let Some(ref terr) = p.last_tunnel_error {
                    ok = false;
                    blocking_error = Some(format!(
                        "PEER_TUNNEL_DEGRADED: Peer '{p_display}' has a degraded QUIC tunnel ({terr})."
                    ));
                    why_chosen = format!("Peer '{p_display}' tunnel requires recovery before serving.");
                } else if is_therm {
                    ok = false;
                    blocking_error = Some(format!(
                        "PEER_THERMAL_BLOCK: Peer '{p_display}' GPU is at {}C and cooling down.",
                        p.gpu_temp_c
                    ));
                    why_chosen = format!("Peer '{p_display}' is thermally protected.");
                } else if total_in_vram_need_gib > safe_vram_ceiling_gib {
                    ok = false;
                    blocking_error = Some(format!(
                        "VRAM_OVER_ALLOCATION_BLOCK: Model weights ({weights_gib:.2} GiB) + KV cache ({kv_cache_gib:.2} GiB) = {total_in_vram_need_gib:.2} GiB exceeds '{p_display}' safe VRAM ceiling ({safe_vram_ceiling_gib:.2} GiB, {vram_guard_label}). Choose Cooperative Mesh Split or a smaller quantization."
                    ));
                    why_chosen = format!(
                        "Blocked unsafe over-allocation ({total_in_vram_need_gib:.2} GiB > {safe_vram_ceiling_gib:.2} GiB) on '{p_display}'."
                    );
                } else {
                    why_chosen = format!(
                        "Whole-model native serve on '{p_display}' ({}, {:.1} ms RTT) over encrypted QUIC OpenAI tunnel: {total_in_vram_need_gib:.2} / {safe_vram_ceiling_gib:.2} GiB ({vram_guard_label}), zero per-token LAN RPC hops.",
                        p.node.gpu_model, p.node.rtt_ms
                    );
                }
            } else {
                where_label = "Single Remote Machine (Unselected)".to_string();
                vram_guard_label = hub_vram_guard_label.to_string();
                safe_vram_ceiling_gib = 0.0;
                target_devices = Vec::new();
                cta_label = "Load on Remote Node".to_string();
                ok = false;
                blocking_error = Some(
                    "REMOTE_PEER_REQUIRED: Select an online enrolled remote machine from the peer dropdown."
                        .to_string(),
                );
                why_chosen = "No remote machine selected.".to_string();
            }
        }
        "cooperative_mesh" => {
            where_label = "Cooperative Mesh Split (Hub + <15ms Wired Peers)".to_string();
            vram_guard_label = format!("{hub_vram_guard_label} + Wired QUIC RPC Pool");
            cta_label = "Launch Cooperative Mesh Split".to_string();
            safe_vram_ceiling_gib = pooled_mesh_safe_gib;
            rpc_first_tensor_split = auto_mesh_split.clone();
            let mut devs = rpc_target_devices;
            devs.extend(hub_target_devices);
            target_devices = devs;

            if placement_mode == "freetoken_qstar" {
                dispatch_endpoint = "/v1/rustmesh/engines/freetoken/serve";
                resolved_engine_id = "freetoken".to_string();
                engine_badge = "FreeToken q* + Cluster RPC Pool".to_string();
                selected_alt_key = "freetoken_qstar";
                vram_weights_used_gib =
                    round2(weights_gib.min((pooled_mesh_safe_gib - kv_cache_gib).max(0.0)));
                host_ram_spill_gib = round2((weights_gib - vram_weights_used_gib).max(0.0));
                if let Some(ref b) = hub_block_reason {
                    ok = false;
                    blocking_error = Some(b.clone());
                    why_chosen = b.clone();
                } else if eligible_rpc_peers.is_empty() {
                    ok = false;
                    blocking_error = Some(
                        "NO_ELIGIBLE_WIRED_RPC_PEERS: Cooperative Mesh Split requires at least 1 healthy non-stale <15 ms wired QUIC peer with an active RPC tunnel."
                            .to_string(),
                    );
                    why_chosen = "No <15 ms wired RPC peers available.".to_string();
                } else if host_ram_spill_gib > hub_safe_ram_budget_gib {
                    ok = false;
                    blocking_error = Some(format!(
                        "RAM_OVER_ALLOCATION_BLOCK: Remaining {host_ram_spill_gib:.2} GiB spill exceeds Primary Hub unswapped Host RAM budget ({hub_safe_ram_budget_gib:.2} GiB)."
                    ));
                    why_chosen = "Exceeds pooled VRAM + unswapped Host RAM.".to_string();
                } else {
                    why_chosen = format!(
                        "Pools {} <15 ms wired RPC peer(s) + Primary Hub ({pooled_mesh_safe_gib:.2} GiB VRAM, split {}) and spills {host_ram_spill_gib:.2} GiB cold experts to Host RAM.",
                        eligible_rpc_peers.len(),
                        rpc_first_tensor_split.as_deref().unwrap_or("auto")
                    );
                }
            } else {
                dispatch_endpoint = "/v1/rustmesh/workers/spawn";
                resolved_engine_id = "llama_server_rpc".to_string();
                engine_badge = "llama-server --rpc (RPC-First Tensor Split)".to_string();
                selected_alt_key = "cooperative_mesh";
                if let Some(ref b) = hub_block_reason {
                    ok = false;
                    blocking_error = Some(b.clone());
                    why_chosen = b.clone();
                } else if eligible_rpc_peers.is_empty() {
                    ok = false;
                    blocking_error = Some(
                        "NO_ELIGIBLE_WIRED_RPC_PEERS: Cooperative Mesh Split requires at least 1 healthy non-stale <15 ms wired QUIC peer with an active ggml-rpc tunnel."
                            .to_string(),
                    );
                    why_chosen =
                        "No eligible <15 ms non-stale wired RPC peers are currently connected."
                            .to_string();
                } else if total_in_vram_need_gib > pooled_mesh_safe_gib {
                    ok = false;
                    blocking_error = Some(format!(
                        "VRAM_OVER_ALLOCATION_BLOCK: Model ({weights_gib:.2} GiB) + KV ({kv_cache_gib:.2} GiB) = {total_in_vram_need_gib:.2} GiB exceeds pooled Hub + wired RPC safe VRAM ceiling ({pooled_mesh_safe_gib:.2} GiB). Add another GPU node or switch Placement Mode to FreeToken q* / Magnitude 3-Tier."
                    ));
                    why_chosen = format!(
                        "Blocked unsafe pooled VRAM over-allocation ({total_in_vram_need_gib:.2} GiB > {pooled_mesh_safe_gib:.2} GiB)."
                    );
                } else {
                    why_chosen = format!(
                        "Splits {total_in_vram_need_gib:.2} GiB across {} <15 ms wired RPC peer(s) + {} Hub GPU(s) ({pooled_mesh_safe_gib:.2} GiB pooled safe VRAM) using proportional RPC-first --tensor-split [{}].",
                        eligible_rpc_peers.len(),
                        hub_gpu_slices_mib.len().max(1),
                        rpc_first_tensor_split.as_deref().unwrap_or("auto")
                    );
                }
            }
        }
        _ => {
            where_label = "This Machine (Primary Hub)".to_string();
            vram_guard_label = hub_vram_guard_label.to_string();
            cta_label = "Load on Primary Hub".to_string();
            safe_vram_ceiling_gib = hub_safe_vram_gib;
            target_devices = hub_target_devices;

            let chosen_mode = match placement_mode {
                "auto" => {
                    if alt_local_ok {
                        "local_gpu"
                    } else if alt_ft_ok {
                        "freetoken_qstar"
                    } else if alt_mag_ok {
                        "magnitude_3tier"
                    } else {
                        "local_gpu"
                    }
                }
                explicit => explicit,
            };
            selected_alt_key = chosen_mode;

            match chosen_mode {
                "freetoken_qstar" => {
                    dispatch_endpoint = "/v1/rustmesh/engines/freetoken/serve";
                    resolved_engine_id = "freetoken".to_string();
                    engine_badge = "FreeToken q* (GPU + Host RAM Co-Exec)".to_string();
                    vram_weights_used_gib = ft_vram_weights_gib;
                    host_ram_spill_gib = ft_ram_spill_gib;
                    if let Some(ref b) = hub_block_reason {
                        ok = false;
                        blocking_error = Some(b.clone());
                        why_chosen = b.clone();
                    } else if !alt_ft_ok {
                        ok = false;
                        blocking_error = Some(format!(
                            "RAM_OR_VRAM_OVER_ALLOCATION_BLOCK: {alt_ft_reason}"
                        ));
                        why_chosen = alt_ft_reason.clone();
                    } else {
                        why_chosen = if placement_mode == "auto" && !ft_kv_in_host_ram {
                            format!(
                                "Model + KV ({total_in_vram_need_gib:.2} GiB) exceeds Hub safe VRAM ({hub_safe_vram_gib:.2} GiB, {hub_vram_guard_label}), so Smart Fit keeps {ft_vram_weights_gib:.2} GiB + {kv_cache_gib:.2} GiB KV in VRAM and co-executes {ft_ram_spill_gib:.2} GiB in unswapped Host RAM."
                            )
                        } else {
                            alt_ft_reason.clone()
                        };
                    }
                }
                "magnitude_3tier" => {
                    dispatch_endpoint = "/v1/rustmesh/engines/magnitude/serve";
                    resolved_engine_id = "magnitude".to_string();
                    engine_badge = "Magnitude 3-Tier (VRAM + RAM + Direct-IO NVMe)".to_string();
                    vram_weights_used_gib = mag_vram_weights_gib;
                    host_ram_spill_gib = mag_ram_spill_gib;
                    nvme_stream_gib = mag_nvme_stream_gib;
                    if let Some(ref b) = hub_block_reason {
                        ok = false;
                        blocking_error = Some(b.clone());
                        why_chosen = b.clone();
                    } else if !alt_mag_ok {
                        ok = false;
                        blocking_error = Some(format!(
                            "THREE_TIER_CAPACITY_BLOCK: {alt_mag_reason}"
                        ));
                        why_chosen = alt_mag_reason.clone();
                    } else {
                        why_chosen = if placement_mode == "auto" {
                            format!(
                                "Model ({weights_gib:.2} GiB) exceeds combined VRAM ({hub_safe_vram_gib:.2} GiB) + unswapped RAM ({hub_safe_ram_budget_gib:.2} GiB), so Smart Fit activates 3-tier GPU + RAM + zero-wear NVMe streaming ({mag_nvme_stream_gib:.2} GiB NVMe, built-in predictive prefetch)."
                            )
                        } else {
                            alt_mag_reason.clone()
                        };
                    }
                }
                _ => {
                    dispatch_endpoint = "/v1/rustmesh/workers/spawn";
                    resolved_engine_id = "llama_server".to_string();
                    engine_badge = if tel.local_gpus.len() > 1 {
                        format!("llama-server ({} Local Hub GPUs)", tel.local_gpus.len())
                    } else {
                        "llama-server (100% Local GPU)".to_string()
                    };
                    if let Some(ref b) = hub_block_reason {
                        ok = false;
                        blocking_error = Some(b.clone());
                        why_chosen = b.clone();
                    } else if !alt_local_ok {
                        ok = false;
                        blocking_error = Some(format!(
                            "VRAM_OVER_ALLOCATION_BLOCK: Model weights ({weights_gib:.2} GiB) + KV cache ({kv_cache_gib:.2} GiB) = {total_in_vram_need_gib:.2} GiB exceeds Primary Hub safe VRAM ceiling ({hub_safe_vram_gib:.2} GiB, {hub_vram_guard_label}). Switch Placement Mode to Auto / FreeToken q* or select Cooperative Mesh Split."
                        ));
                        why_chosen = alt_local_reason.clone();
                    } else {
                        why_chosen = format!(
                            "Fits 100% inside Primary Hub safe VRAM ({total_in_vram_need_gib:.2} / {hub_safe_vram_gib:.2} GiB, {hub_vram_guard_label}) using {resolved_kv_quant} KV @ {context_tokens} ctx for maximum local tok/s."
                        );
                    }
                }
            }
        }
    }

    let mode_alternatives = vec![
        json!({
            "mode_id": "local_gpu",
            "title": "Primary Hub GPU (100% VRAM)",
            "engine_badge": "llama-server",
            "where_label": "This Machine (Primary Hub)",
            "eligible": alt_local_ok,
            "selected": selected_alt_key == "local_gpu",
            "vram_weights_gib": round2(weights_gib.min(hub_safe_vram_gib)),
            "kv_cache_gib": kv_cache_gib,
            "safe_vram_ceiling_gib": hub_safe_vram_gib,
            "host_ram_spill_gib": 0.0,
            "nvme_stream_gib": 0.0,
            "speed_tier": "Fastest (Zero Spill)",
            "summary": alt_local_reason,
        }),
        json!({
            "mode_id": "cooperative_mesh",
            "title": "Cooperative Mesh Split (<15ms Wired RPC)",
            "engine_badge": "llama-server --rpc",
            "where_label": "Hub + <15ms Wired Peers",
            "eligible": alt_mesh_ok,
            "selected": selected_alt_key == "cooperative_mesh",
            "vram_weights_gib": round2(weights_gib.min(pooled_mesh_safe_gib)),
            "kv_cache_gib": kv_cache_gib,
            "safe_vram_ceiling_gib": pooled_mesh_safe_gib,
            "host_ram_spill_gib": 0.0,
            "nvme_stream_gib": 0.0,
            "rpc_first_tensor_split": auto_mesh_split,
            "speed_tier": "High (Pooled Multi-GPU VRAM)",
            "summary": alt_mesh_reason,
        }),
        json!({
            "mode_id": "freetoken_qstar",
            "title": "FreeToken q* (GPU VRAM + Host DDR5 RAM)",
            "engine_badge": "FreeToken q*",
            "where_label": "This Machine (GPU + Host RAM)",
            "eligible": alt_ft_ok,
            "selected": selected_alt_key == "freetoken_qstar",
            "vram_weights_gib": ft_vram_weights_gib,
            "kv_cache_gib": kv_cache_gib,
            "safe_vram_ceiling_gib": hub_safe_vram_gib,
            "host_ram_spill_gib": ft_ram_spill_gib,
            "nvme_stream_gib": 0.0,
            "speed_tier": "Balanced (Bandwidth-Adaptive Co-Exec)",
            "summary": alt_ft_reason,
        }),
        json!({
            "mode_id": "magnitude_3tier",
            "title": "Magnitude 3-Tier (VRAM + RAM + Direct-IO NVMe)",
            "engine_badge": "Magnitude 3-Tier",
            "where_label": "This Machine (3-Tier NVMe)",
            "eligible": alt_mag_ok,
            "selected": selected_alt_key == "magnitude_3tier",
            "vram_weights_gib": mag_vram_weights_gib,
            "kv_cache_gib": kv_cache_gib,
            "safe_vram_ceiling_gib": hub_safe_vram_gib,
            "host_ram_spill_gib": mag_ram_spill_gib,
            "nvme_stream_gib": mag_nvme_stream_gib,
            "speed_tier": "Max Capacity (Zero-Wear NVMe)",
            "summary": alt_mag_reason,
        }),
    ];

    Json(json!({
        "ok": ok,
        "model": model_trimmed,
        "target_scope": target_scope,
        "placement_mode": placement_mode,
        "selected_mode": selected_alt_key,
        "where_label": where_label,
        "vram_guard_label": vram_guard_label,
        "resolved_engine_id": resolved_engine_id,
        "engine_badge": engine_badge,
        "context_tokens": context_tokens,
        "parallel_slots": parallel_slots,
        "weights_gib": weights_gib,
        "vram_weights_used_gib": vram_weights_used_gib,
        "kv_cache_gib": kv_cache_gib,
        "total_vram_required_gib": total_in_vram_need_gib,
        "resolved_kv_quant": resolved_kv_quant,
        "safe_vram_ceiling_gib": safe_vram_ceiling_gib,
        "host_ram_spill_gib": host_ram_spill_gib,
        "host_ram_safe_budget_gib": hub_safe_ram_budget_gib,
        "nvme_stream_gib": nvme_stream_gib,
        "rpc_first_tensor_split": rpc_first_tensor_split,
        "rpc_endpoints": if target_scope == "cooperative_mesh" { eligible_rpc_endpoints } else { Vec::new() },
        "target_devices": target_devices,
        "eligible_rpc_peers": eligible_rpc_peers,
        "excluded_rpc_peers": excluded_rpc_peers,
        "why_chosen": why_chosen,
        "blocking_error": blocking_error,
        "cta_label": cta_label,
        "dispatch_endpoint": dispatch_endpoint,
        "mode_alternatives": mode_alternatives,
        "checked_at_utc": utc_now(),
    }))
}
