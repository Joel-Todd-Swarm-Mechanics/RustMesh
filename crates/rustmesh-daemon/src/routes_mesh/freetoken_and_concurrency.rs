use super::engines_and_bootstrap::check_hub_gpu_spawn_guard;
use crate::*;

/// Dynamic WDDM-safe sizing result for local single-host oversized MoE execution via
/// `llama-server --cpu-moe --moe-cache-mib <M> --moe-cache-cpu-share <S>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LocalOversizedMoeCacheSizing {
    pub moe_cache_mib: u32,
    pub moe_cache_cpu_share: f32,
    pub safe_vram_budget_mib: u64,
    pub reserved_non_expert_mib: u64,
    pub headroom_mib: u64,
}

/// Computes an explicit WDDM-safe `moe_cache_mib` and hybrid CPU co-execution share for an
/// oversized local MoE model (`model_bytes > safe_vram_budget`).
///
/// - On Windows WDDM (>= 16 GiB GPU), preserves at least `4,096 MiB` of free VRAM headroom so
///   `llama-server` never spills into shared system RAM (`3.5 tok/s` WDDM cliff).
/// - Deducts dense attention + KV + CUDA scratch reserve while keeping hot-expert cache within
///   `60-72%` of the safe allocatable VRAM budget (snapped to 256 MiB), preventing both
///   under-allocated `512 MiB` starvation and WDDM overflow.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_wddm_safe_local_moe_cache_sizing(
    os_family: &str,
    total_vram_mib: u64,
    free_vram_mib: u64,
    wddm_safe_allocatable_mib: u64,
    model_bytes: u64,
    dense_attention_gib: f64,
    kv_and_state_gib: f64,
    is_unified_memory: bool,
) -> Option<LocalOversizedMoeCacheSizing> {
    if model_bytes == 0 {
        return None;
    }
    let is_windows = !is_unified_memory && os_family.trim().eq_ignore_ascii_case("windows");
    let headroom_mib: u64 = if is_windows {
        if total_vram_mib >= 16_384 {
            4_096
        } else if total_vram_mib > 0 {
            (total_vram_mib / 4).clamp(1_536, 4_096)
        } else {
            2_048
        }
    } else if is_unified_memory {
        2_048
    } else {
        1_536
    };
    let from_free = if free_vram_mib > 0 {
        free_vram_mib.saturating_sub(headroom_mib)
    } else {
        0
    };
    let safe_vram_budget_mib = match (wddm_safe_allocatable_mib > 0, from_free > 0) {
        (true, true) => wddm_safe_allocatable_mib.min(from_free),
        (true, false) => wddm_safe_allocatable_mib,
        (false, true) => from_free,
        (false, false) => return None,
    };
    let model_mib = model_bytes / (1024 * 1024);
    // Only engage CPU-MoE expert caching when the full model exceeds safe VRAM budget.
    if model_mib <= safe_vram_budget_mib || safe_vram_budget_mib < 2_048 {
        return None;
    }
    let clean_dense_gib = if dense_attention_gib.is_finite() && dense_attention_gib > 0.0 {
        dense_attention_gib
    } else {
        ((model_mib as f64 / 1024.0) * 0.13).clamp(1.6, 12.5)
    };
    let clean_kv_gib = if kv_and_state_gib.is_finite() && kv_and_state_gib > 0.0 {
        kv_and_state_gib
    } else {
        0.75
    };
    let scratch_mib: u64 = if total_vram_mib >= 16_384 { 1_536 } else { 1_024 };
    let raw_non_expert_mib = ((clean_dense_gib + clean_kv_gib) * 1024.0).round() as u64 + scratch_mib;
    // Reserve realistic dense attention + MLA + shared experts + KV + CUDA scratch headroom:
    // 28-40% for 30-50 GiB MoEs, and up to 70% for 80-120+ GiB frontier MoEs (such as 284B)
    // so total VRAM never breaches the Windows WDDM paging wall while keeping >=2 GiB hot cache.
    let min_non_expert_mib = (safe_vram_budget_mib * 28) / 100;
    let max_non_expert_pct: u64 = if model_mib >= 65_536 { 70 } else { 40 };
    let max_non_expert_mib = (safe_vram_budget_mib * max_non_expert_pct) / 100;
    let reserved_non_expert_mib = raw_non_expert_mib.clamp(min_non_expert_mib, max_non_expert_mib);
    let raw_cache_mib = safe_vram_budget_mib.saturating_sub(reserved_non_expert_mib);
    let expert_upper_mib = model_mib
        .saturating_sub((clean_dense_gib * 1024.0).floor() as u64)
        .max(1_024);
    let clamped_cache_mib = raw_cache_mib.min(expert_upper_mib);
    // Cap on discrete Windows GPUs so desktop + dense + KV + cache stays well clear of WDDM paging.
    let windows_max_share_mib = if is_windows && total_vram_mib >= 16_384 {
        (total_vram_mib / 2).max(10_240)
    } else {
        clamped_cache_mib
    };
    let capped_mib = clamped_cache_mib.min(windows_max_share_mib);
    let snapped_mib = ((capped_mib / 256) * 256).max(512).min(i32::MAX as u64) as u32;
    let moe_cache_cpu_share = if is_unified_memory { 0.0 } else { 0.50 };
    Some(LocalOversizedMoeCacheSizing {
        moe_cache_mib: snapped_mib,
        moe_cache_cpu_share,
        safe_vram_budget_mib,
        reserved_non_expert_mib,
        headroom_mib,
    })
}

/// Builds a live `ClusterPooledMoePlan` combining the Hub GPU, all healthy enrolled QUIC Mesh
/// endpoint GPUs (over their loopback encrypted RPC tunnels), and the Hub's unswapped DDR5 RAM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_live_cluster_pooled_moe_plan(
    st: &DaemonState,
    model_id: &str,
    total_model_gb: f64,
    total_params_b: f64,
    active_params_b: f64,
    detected_layers: u32,
    routed_top_k: u32,
    hub_usable_vram_gb: f64,
    hub_vram_bw_gbps: f64,
    hub_pcie_gbps: f64,
    hub_total_ram_gb: f64,
    hub_free_ram_gb: f64,
    hub_ram_bw_gbps: f64,
    hub_cpu_cores: u32,
    hub_nvme_free_gb: f64,
    context_tokens: u32,
    os_ram_reserve_gb: f64,
    detected_draft_model: Option<String>,
    geometry: Option<&rustmesh_core::wan_split_planner::MoeGeometry>,
    unified_memory: bool,
    pool_peers: bool,
) -> rustmesh_core::ClusterPooledMoePlan {
    let candidates = if pool_peers {
        st.mesh_hub.registry.list_peers()
    } else {
        Vec::new()
    };
    let all_peers: Vec<(bool, rustmesh_core::ClusterEndpointVramSlice)> = candidates
        .into_iter()
        .filter(|p| p.auth_verified && p.last_rpc_tunnel_error.is_none())
        .filter_map(|p| {
            let ep = p.local_rpc_tunnel_endpoint?;
            let usable_gb = p.node.usable_vram_mib as f64 / 1024.0;
            if usable_gb < 1.5 {
                return None;
            }
            let is_wired = !matches!(
                p.node.interconnect,
                rustmesh_core::InterconnectTier::WifiOrWanOverlay
            ) && p.connection_route != "tailscale_encrypted_wan";
            Some((
                is_wired,
                rustmesh_core::ClusterEndpointVramSlice {
                    node_id: p.node.node_id,
                    gpu_model: p.node.gpu_model,
                    usable_vram_gb: usable_gb,
                    mem_bandwidth_gbps: p.node.mem_bandwidth_gbps,
                    rpc_tunnel_endpoint: Some(ep),
                    rtt_ms: p.node.rtt_ms,
                },
            ))
        })
        .collect();
    let safe_hub_ram_gb = if unified_memory {
        0.0
    } else {
        (hub_free_ram_gb - os_ram_reserve_gb).max(0.0)
    };
    let wired_vram_gb: f64 = all_peers
        .iter()
        .filter(|(w, _)| *w)
        .map(|(_, s)| s.usable_vram_gb)
        .sum();
    let has_wired = all_peers.iter().any(|(w, _)| *w);
    let peers: Vec<rustmesh_core::ClusterEndpointVramSlice> =
        if has_wired && (hub_usable_vram_gb + wired_vram_gb + safe_hub_ram_gb) >= total_model_gb {
            all_peers
                .into_iter()
                .filter_map(|(w, s)| w.then_some(s))
                .collect()
        } else {
            all_peers.into_iter().map(|(_, s)| s).collect()
        };
    rustmesh_core::plan_cluster_pooled_moe_for_model(
        &rustmesh_core::ClusterPooledMoeRequest {
            model_id: model_id.to_string(),
            total_model_gb,
            total_params_b,
            active_params_b,
            total_layers: detected_layers,
            routed_experts_top_k: routed_top_k,
            hub_usable_vram_gb,
            hub_vram_bandwidth_gbps: hub_vram_bw_gbps,
            hub_pcie_dma_gbps: hub_pcie_gbps,
            hub_total_ram_gb,
            hub_free_ram_gb,
            hub_ram_bandwidth_gbps: hub_ram_bw_gbps,
            hub_cpu_logical_cores: hub_cpu_cores,
            hub_nvme_free_gb,
            hub_nvme_read_gbps: std::env::var("RUSTMESH_NVME_READ_GBPS")
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.0),
            context_tokens,
            os_ram_reserve_gb,
            peers,
            detected_draft_model,
        },
        geometry,
        Some(unified_memory),
    )
}

/// Live FreeToken (`FlashML-org/FreeToken`, Apache-2.0, `arXiv:2608.16157`) Bandwidth-Adaptive MoE
/// (`q*` CPU + PCIe + GPU co-execution & elastic KV/expert VRAM) status endpoint.
pub(crate) async fn freetoken_status_handler(State(st): State<DaemonState>) -> Json<Value> {
    let ft_cfg = st
        .patrol
        .lock()
        .map(|p| p.thresholds.freetoken.clone())
        .unwrap_or_default();
    let distro_for_probe = ft_cfg.wsl_distro.clone();
    // Run discovery, hardware probes and loopback I/O independently. A cold PATH
    // scan on a mounted filesystem must not serialise all three.
    let discovery = tokio::task::spawn_blocking(move || {
        let fb = process_supervisor::resolve_freetoken_binary_path();
        let wb = process_supervisor::resolve_wsl_binary_path_cached();
        let wr = process_supervisor::cached_wsl2_freetoken_cli_ready_for(
            wb.as_deref(),
            &distro_for_probe,
        );
        if wb.is_some() && !process_supervisor::is_wsl2_freetoken_cli_cache_warm(&distro_for_probe)
        {
            let wb_bg = wb.clone();
            std::thread::spawn(move || {
                let _ = process_supervisor::probe_wsl2_freetoken_cli_ready(
                    wb_bg.as_deref(),
                    &distro_for_probe,
                );
            });
        }
        (fb, wr)
    });
    let fallback = tokio::task::spawn_blocking(|| {
        process_supervisor::resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server")
    });
    let hardware = tokio::task::spawn_blocking(|| {
        (
            rustmesh_hw::sample_local_pcie_link(),
            rustmesh_hw::detect_host_total_ram_mib(),
            rustmesh_hw::detect_host_free_ram_mib(),
        )
    });
    let default_port: u16 = std::env::var("RUSTMESH_FREETOKEN_PORT")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(ft_cfg.loopback_port);
    let supervised_workers: Vec<process_supervisor::ManagedWorkerSummary> = st
        .supervisor
        .lock()
        .map(|mut s| {
            s.list_workers()
                .into_iter()
                .filter(|w| w.engine == RealEngineKind::FreeToken)
                .collect()
        })
        .unwrap_or_default();
    let probe_port = supervised_workers
        .first()
        .map(|w| w.port)
        .unwrap_or(default_port);
    let (live_models, discovery, fallback, hardware) = tokio::join!(
        process_supervisor::probe_loopback_freetoken_server(&st.http_client, probe_port),
        discovery,
        fallback,
        hardware,
    );
    let Ok((binary_path, wsl_ready)) = discovery else {
        return Json(json!({"ok":false,"error":"FreeToken binary discovery failed"}));
    };
    let wsl2_bridge_ready = cfg!(target_os = "windows") && ft_cfg.wsl_bridge_enabled && wsl_ready;
    let fallback_available = fallback
        .ok()
        .map(|bin| ft_cfg.native_windows_qstar_fallback && bin.is_some());
    let (pcie_link, total_ram_mib, free_ram_mib) = hardware
        .ok()
        .map(|(link, total, free)| {
            (
                link,
                (total > 0).then_some(total),
                (total > 0).then_some(free),
            )
        })
        .unwrap_or_default();
    let loopback_alive = live_models.is_some();
    let default_backend = RealProcessSupervisor::freetoken_backend(
        ft_cfg.experimental_enabled,
        binary_path.is_some(),
        wsl2_bridge_ready,
        fallback_available == Some(true),
    );
    let install_cmd = if cfg!(target_os = "windows") {
        "wsl -d Ubuntu -- uv tool install \"freetoken[accel]\"  # or install FreeToken Desktop from https://www.flashml.ai"
    } else {
        "uv tool install \"freetoken[accel]\"  # or: pip install \"freetoken[accel]\""
    };
    let is_exp = ft_cfg.release_stage != "ga";
    Json(json!({
        "ok": true,
        "engine": "freetoken",
        "experimental": is_exp,
        "release_stage": ft_cfg.release_stage,
        "experimental_enabled": ft_cfg.experimental_enabled,
        "available": default_backend.is_some() || (ft_cfg.experimental_enabled && loopback_alive),
        "launch_available": default_backend.is_some(),
        "attach_available": ft_cfg.experimental_enabled && loopback_alive,
        "default_backend": default_backend,
        "cli_available": binary_path.is_some() || wsl2_bridge_ready,
        "paper": "arXiv:2608.16157",
        "repository": "https://github.com/FlashML-org/FreeToken",
        "license": "Apache-2.0",
        "installed": binary_path.is_some(),
        "wsl2_bridge_ready": wsl2_bridge_ready,
        "native_cross_os_qstar_kernel_ready": null,
        "llama_fallback_available": fallback_available,
        "binary_path": binary_path,
        "loopback_port": probe_port,
        "loopback_base_url": format!("http://127.0.0.1:{probe_port}/v1"),
        "loopback_alive": loopback_alive,
        "loaded_models": live_models.unwrap_or_default(),
        "supervised_workers": supervised_workers,
        "host_ram_total_mib": total_ram_mib,
        "host_ram_free_mib": free_ram_mib,
        "pcie_link": pcie_link,
        "settings": ft_cfg,
        "install_command": install_cmd,
        "checked_at_utc": utc_now(),
    }))
}

/// Starts a RustMesh-supervised `ft serve` loopback worker OR attaches an already-running
/// loopback FreeToken server (`127.0.0.1:1919/v1`) into RustMesh's OpenAI/Anthropic gateway
/// behind thermal, Yield GPU, WDDM VRAM, and live zero-swap free-RAM guards.
pub(crate) async fn freetoken_serve_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let ft_cfg = st
        .patrol
        .lock()
        .map(|p| p.thresholds.freetoken.clone())
        .unwrap_or_default();
    if !ft_cfg.experimental_enabled {
        return (
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "error": "FREETOKEN_EXPERIMENTAL_DISABLED",
                "message": "Experimental FreeToken integration is currently disabled in Settings (POST /v1/rustmesh/engines/freetoken/config with experimental_enabled=true to enable).",
            })),
        );
    }
    let worker_id = payload
        .get("worker_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("freetoken-qstar")
        .to_string();
    let requested_model = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let port: u16 = payload
        .get("port")
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok())
        .unwrap_or_else(|| {
            std::env::var("RUSTMESH_FREETOKEN_PORT")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(ft_cfg.loopback_port)
        });
    let attach_existing = payload
        .get("attach_existing")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let estimated_vram_mib = payload
        .get("estimated_vram_mib")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    // 1. Check if FreeToken (`ft serve`) is already alive on loopback (read-only attach).
    process_supervisor::invalidate_loopback_port_probe_cache(port);
    if attach_existing {
        if super::high_concurrency_routes::is_self_daemon_loopback_port(&st.http_client, port).await
        {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "SELF_ATTACH_FORBIDDEN: cannot attach rustmesh-daemon's own HTTP port as a FreeToken upstream worker."
                })),
            );
        }
        if let Some(models) =
            process_supervisor::probe_loopback_freetoken_server(&st.http_client, port).await
        {
            let alias = match requested_model.as_ref() {
                Some(requested) if models.contains(requested) => requested.clone(),
                None if models.len() == 1 => models[0].clone(),
                _ => {
                    return (
                        StatusCode::CONFLICT,
                        Json(json!({
                            "ok": false, "error": "FREETOKEN_TARGET_MISMATCH",
                            "message": "Select one exact model reported by this FreeToken server."
                        })),
                    )
                }
            };
            let attached = st
                .supervisor
                .lock()
                .map_err(|_| "supervisor lock poisoned".to_string())
                .and_then(|mut s| {
                    s.attach_external_freetoken_worker(&worker_id, port, &alias, estimated_vram_mib)
                });
            return match attached {
                Ok(summary) => {
                    let _ = st.ws_notify.send(());
                    (
                        StatusCode::OK,
                        Json(json!({
                            "ok": true,
                            "experimental": ft_cfg.release_stage != "ga",
                            "release_stage": ft_cfg.release_stage,
                            "mode": "attached_loopback",
                            "worker": summary,
                            "loaded_models": models,
                            "verification": {
                                "verified": true,
                                "state": "verified",
                                "method": "loopback_freetoken_models_probe",
                                "port": port,
                                "verified_at_epoch_ms": now_epoch_ms(),
                            },
                            "message": format!("Attached live loopback FreeToken server on 127.0.0.1:{port}/v1 serving '{alias}' behind RustMesh."),
                        })),
                    )
                }
                Err(e) => (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": e,
                        "verification": {
                            "verified": false,
                            "state": "failed_postcondition",
                            "method": "loopback_freetoken_models_probe",
                            "port": port,
                            "verified_at_epoch_ms": now_epoch_ms(),
                        },
                    })),
                ),
            };
        }
    }

    // 2. Enforce Hub GPU Yield & Schmitt thermal latch before spawning a new local GPU child.
    let tel = match check_hub_gpu_spawn_guard(&st, true) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    let Some(model) = requested_model.clone() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "MODEL_REQUIRED",
                "message": "Pass `\"model\": \"<path-to-gguf-or-hf-id>\"` to spawn a new `ft serve` worker (or start `ft serve` first and call with `attach_existing: true`).",
            })),
        );
    };
    if let Some(parent) = std::path::Path::new(model.trim())
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(std::path::Path::to_path_buf)
    {
        let st_reg = st.clone();
        let _ = tokio::task::spawn_blocking(move || {
            if parent.is_dir() {
                crate::v2_features::register_and_persist_model_dir(&st_reg, parent);
            }
        })
        .await;
    }

    let pool_cluster_vram = payload
        .get("pool_cluster_vram")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let target_wsl_distro = payload
        .get("wsl_distro")
        .and_then(Value::as_str)
        .unwrap_or(&ft_cfg.wsl_distro)
        .to_string();
    let target_wsl_for_probe = target_wsl_distro.clone();
    let (native_bin, wsl_distro_ok, llama_bin) = tokio::task::spawn_blocking(move || {
        let nb = process_supervisor::resolve_freetoken_binary_path();
        let wb = process_supervisor::resolve_wsl_binary_path_cached();
        let wok = process_supervisor::probe_wsl2_freetoken_cli_ready(
            wb.as_deref(),
            &target_wsl_for_probe,
        );
        let lb =
            process_supervisor::resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server");
        (nb, wok, lb)
    })
    .await
    .unwrap_or((None, false, None));
    let wsl_allowed = payload
        .get("wsl_bridge_enabled")
        .and_then(Value::as_bool)
        .unwrap_or(ft_cfg.wsl_bridge_enabled);
    let native_qstar_allowed = payload
        .get("native_windows_qstar_fallback")
        .and_then(Value::as_bool)
        .unwrap_or(ft_cfg.native_windows_qstar_fallback);
    // An explicitly pooled request needs RPC. For normal launches use the
    // same backend order and policy that Studio sees in discovery and status.
    let backend = RealProcessSupervisor::freetoken_backend(
        ft_cfg.experimental_enabled,
        !pool_cluster_vram && native_bin.is_some(),
        !pool_cluster_vram && cfg!(target_os = "windows") && wsl_allowed && wsl_distro_ok,
        (pool_cluster_vram || native_qstar_allowed) && llama_bin.is_some(),
    );
    let use_native_qstar_kernel = backend == Some("llama_server");

    if backend.is_none() {
        let install_cmd = if cfg!(target_os = "windows") {
            "wsl --install -d Ubuntu-24.04 && wsl -d Ubuntu-24.04 -- uv tool install \"freetoken[accel]\""
        } else {
            "uv tool install \"freetoken[accel]\"  # or: pip install \"freetoken[accel]\""
        };
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": "FREETOKEN_NOT_INSTALLED",
                "install_command": install_cmd,
                "message": format!("FreeToken CLI (`freetoken` / `ft`) not found. Install Apache-2.0 FreeToken via `{install_cmd}` (or enable native_windows_qstar_fallback), then retry."),
            })),
        );
    }

    let spawn_port = if port >= 1024 && process_supervisor::is_loopback_port_available(port) {
        port
    } else {
        std::net::TcpListener::bind(("127.0.0.1", 0))
            .ok()
            .and_then(|l| l.local_addr().ok().map(|a| a.port()))
            .unwrap_or(11_919)
    };

    let safe_ratio = if tel.total_vram_mib > 0 {
        ((tel.wddm_safe_allocatable_mib.min(tel.free_vram_mib) as f32 / tel.total_vram_mib as f32)
            * 0.94)
            .min(0.90)
    } else {
        0.0
    };
    let cfg_capped_ratio = ft_cfg.memory_ratio.min(safe_ratio);
    let mem_frac = payload
        .get("memory_ratio")
        .or_else(|| payload.get("gpu_memory_fraction"))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| (v as f32).min(safe_ratio))
        .unwrap_or(cfg_capped_ratio);
    let moe_strategy = payload
        .get("moe_strategy")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| ft_cfg.default_moe_strategy.clone());
    let host_ram_reserve_gb = payload
        .get("host_ram_reserve_gb")
        .and_then(Value::as_f64)
        .map(|v| v.clamp(1.0, 64.0))
        .unwrap_or(ft_cfg.host_ram_reserve_gb as f64);
    let total_ram_gb = rustmesh_hw::detect_host_total_ram_mib() as f64 / 1024.0;
    let free_ram_gb = rustmesh_hw::detect_host_free_ram_mib() as f64 / 1024.0;
    let safe_pin_gb = ((free_ram_gb - host_ram_reserve_gb)
        .max(2.0)
        .min((total_ram_gb * 0.46).max(2.0))
        .floor()
        .clamp(2.0, 256.0)) as u32;

    let mut sizing_source = "backend";
    let mut spawn_req = if use_native_qstar_kernel {
        let model_for_probe = model.clone();
        let context = payload
            .get("context_tokens")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .filter(|v| *v > 0);
        // Read the same decoder geometry as the preview. Keep header-based
        // sizing for variants that cannot yet expose per-tensor geometry.
        let inspected = tokio::task::spawn_blocking(move || {
            let path = process_supervisor::resolve_gguf_model_path(&model_for_probe)?;
            let path = std::path::Path::new(&path);
            let bytes = rustmesh_core::total_gguf_model_bytes(path);
            if bytes == 0 {
                return Err("Cannot read the selected GGUF weights.".to_owned());
            }
            let ctx = context.unwrap_or(if bytes >= 70_u64 << 30 { 8_192 } else { 16_384 });
            let kv_bits = if ctx >= 65_536 { 4 } else { 8 };
            let geometry =
                rustmesh_core::wan_split_planner::inspect_moe_geometry(path, ctx, ctx, kv_bits)
                    .ok();
            let header = geometry
                .is_none()
                .then(|| rustmesh_core::inspect_gguf_header_quick(path));
            Ok((geometry, header, bytes, ctx))
        })
        .await;
        let (geometry, header, bytes, ctx_req) = match inspected {
            Ok(Ok(info)) => info,
            Ok(Err(error)) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"ok":false, "error":error})),
                )
            }
            Err(_) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"ok":false, "error":"GGUF inspection failed."})),
                )
            }
        };
        let (mdl_gb, tot_b, act_b, detected_layers, top_k) = if let Some(g) = &geometry {
            sizing_source = "gguf";
            (
                g.weights_gib,
                g.total_params_b,
                g.active_params_b,
                g.layers,
                g.top_k,
            )
        } else {
            sizing_source = "file_size_estimate";
            let gib = bytes as f64 / (1_u64 << 30) as f64;
            let (size, total, active) =
                rustmesh_core::infer_moe_model_footprint(&model, Some(bytes), (gib, gib, gib));
            let count = |key: &str| {
                payload
                    .get(key)
                    .and_then(Value::as_u64)
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|&n| n > 0)
            };
            let layers = header
                .and_then(|h| h.block_count)
                .or_else(|| count("layers"))
                .unwrap_or_default();
            (
                size,
                total,
                active,
                layers,
                count("routed_experts_top_k").unwrap_or_default(),
            )
        };
        let hub_usable_mib = if tel.wddm_safe_allocatable_mib > 0 {
            tel.wddm_safe_allocatable_mib
        } else {
            tel.free_vram_mib
        };
        let hub_usable_gb = hub_usable_mib as f64 / 1024.0;
        let hub_tune = rustmesh_hw::synthesize_accelerator_tuning(
            &tel.gpu_device_name,
            tel.total_vram_mib,
            std::env::consts::OS,
        );
        let profile = |field: &str, variable: &str| {
            payload
                .get(field)
                .and_then(Value::as_f64)
                .or_else(|| std::env::var(variable).ok()?.trim().parse().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or_default()
        };
        let pcie_gbps = profile("pcie_dma_gbps", "RUSTMESH_FREETOKEN_PINNED_GBPS");
        let host_gbps = profile("ram_bandwidth_gbps", "RUSTMESH_FREETOKEN_HOST_EXPERT_GBPS");
        let shard_probe_path = st
            .mesh_hub
            .registry
            .shard_dir()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let hub_nvme_free_gb = rustmesh_hw::detect_free_disk_gb(&shard_probe_path).unwrap_or(0.0);
        let cplan = compute_live_cluster_pooled_moe_plan(
            &st,
            &model,
            mdl_gb,
            tot_b,
            act_b,
            detected_layers,
            top_k,
            hub_usable_gb,
            hub_tune.performance_estimate.mem_bandwidth_gbps,
            pcie_gbps,
            total_ram_gb,
            free_ram_gb,
            host_gbps,
            rustmesh_hw::detect_logical_cpu_cores(),
            hub_nvme_free_gb,
            ctx_req,
            host_ram_reserve_gb,
            payload
                .get("draft_model_path")
                .and_then(Value::as_str)
                .map(str::to_owned),
            geometry.as_ref(),
            hub_tune.supports_unified_memory_zero_copy,
            pool_cluster_vram,
        );
        let default_ready_timeout = if cplan.rpc_endpoints.is_empty() {
            180
        } else {
            420
        };
        let default_parallel = if !cplan.rpc_endpoints.is_empty() || mdl_gb >= 28.0 {
            1
        } else {
            2
        };
        let mut tensor_overrides = Vec::new();
        if let Some(ref tail_ot) = cplan.tail_cpu_moe_override {
            tensor_overrides.push(tail_ot.clone());
        }
        let dense_est_gib = geometry.as_ref().map_or_else(
            || {
                let ratio = if tot_b > 0.0 {
                    (act_b / tot_b).clamp(0.05, 0.40)
                } else {
                    0.12
                };
                (mdl_gb * (ratio * 0.70).clamp(0.08, 0.25)).clamp(1.6, 7.5)
            },
            |g| g.dense_gib,
        );
        let kv_est_gib = geometry.as_ref().map_or_else(
            || {
                let per_1k = if ctx_req >= 65_536 { 0.013 } else { 0.022 };
                let width = (act_b.max(1.0) / 8.0).sqrt().clamp(0.55, 2.5);
                ((ctx_req as f64 / 1024.0) * per_1k * width).clamp(0.3, 256.0)
            },
            |g| g.live_state_gib,
        );
        let safe_vram_gib = (tel.wddm_safe_allocatable_mib.min(tel.free_vram_mib) as f64) / 1024.0;
        let auto_host_ram_kv = cplan.rpc_endpoints.is_empty()
            && safe_vram_gib > 0.5
            && (kv_est_gib + 1.0) > safe_vram_gib
            && free_ram_gb >= (kv_est_gib + host_ram_reserve_gb);
        let eff_no_kv_offload = payload
            .get("no_kv_offload")
            .and_then(Value::as_bool)
            .or(auto_host_ram_kv.then_some(true));
        let vram_kv_budget_gib = if eff_no_kv_offload == Some(true) {
            0.25
        } else {
            kv_est_gib
        };
        let local_oversized_sizing = if cplan.rpc_endpoints.is_empty() {
            compute_wddm_safe_local_moe_cache_sizing(
                std::env::consts::OS,
                tel.total_vram_mib,
                tel.free_vram_mib,
                tel.wddm_safe_allocatable_mib,
                bytes,
                dense_est_gib,
                vram_kv_budget_gib,
                hub_tune.supports_unified_memory_zero_copy,
            )
        } else {
            None
        };
        let explicit_moe_cache_fit = payload.get("moe_cache_fit").and_then(Value::as_bool);
        let explicit_fit_target_mib = payload
            .get("fit_target_mib")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let explicit_moe_cache_mib = payload
            .get("moe_cache_mib")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let explicit_moe_cache_cpu_share = payload
            .get("moe_cache_cpu_share")
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let (eff_cpu_moe, eff_n_cpu_moe, eff_moe_cache_fit, eff_fit_target_mib, eff_moe_cache_mib, eff_moe_cache_cpu_share) =
            if let Some(sizing) = local_oversized_sizing {
                let fit_on = explicit_moe_cache_fit.unwrap_or(false);
                let fitt = if fit_on {
                    explicit_fit_target_mib.or_else(|| {
                        Some(process_supervisor::wddm_safe_moe_cache_fit_target_mib(
                            std::env::consts::OS,
                            tel.total_vram_mib,
                            tel.free_vram_mib,
                        ))
                    })
                } else {
                    None
                };
                let cache_mib = if fit_on {
                    None
                } else {
                    explicit_moe_cache_mib.or(Some(sizing.moe_cache_mib))
                };
                let cpu_share = explicit_moe_cache_cpu_share.or(Some(
                    if cplan.cpu_share_profiled && cplan.moe_cache_cpu_share > 0.0 {
                        cplan.moe_cache_cpu_share as f32
                    } else {
                        sizing.moe_cache_cpu_share
                    },
                ));
                (Some(true), None, Some(fit_on), fitt, cache_mib, cpu_share)
            } else {
                let fit_on = explicit_moe_cache_fit.unwrap_or(cplan.use_moe_cache_fit);
                let fitt = explicit_fit_target_mib.or(if fit_on {
                    Some(process_supervisor::wddm_safe_moe_cache_fit_target_mib(
                        std::env::consts::OS,
                        tel.total_vram_mib,
                        tel.free_vram_mib,
                    ))
                } else if cplan.fit_target_mib > 0 {
                    Some(cplan.fit_target_mib)
                } else {
                    None
                });
                let cache_mib = explicit_moe_cache_mib.or(
                    if !fit_on && cplan.distributed_moe_cache_mib > 0 {
                        Some(cplan.distributed_moe_cache_mib)
                    } else {
                        None
                    },
                );
                let cpu_share = explicit_moe_cache_cpu_share.or(if cplan.cpu_share_profiled {
                    Some(cplan.moe_cache_cpu_share as f32)
                } else {
                    None
                });
                let n_cpu = if !cplan.use_full_cpu_moe_with_gpu_cache
                    && cplan.tail_cpu_moe_override.is_none()
                    && cplan.n_cpu_moe_layers > 0
                {
                    Some(cplan.n_cpu_moe_layers)
                } else {
                    None
                };
                (
                    Some(cplan.use_full_cpu_moe_with_gpu_cache),
                    n_cpu,
                    Some(fit_on),
                    fitt,
                    cache_mib,
                    cpu_share,
                )
            };
        // Empirical >=45 GB CPU-MoE mmap & thread tuning:
        // Models >=45 GB running CPU-MoE (e.g. ~81 GiB 280B sparse MoEs) load 9.3x faster
        // (18.7s vs 173.6s) and avoid Windows VirtualAlloc commit exhaustion with file-backed mmap.
        let uses_cpu_moe = eff_cpu_moe == Some(true)
            || cplan.tail_cpu_moe_override.is_some()
            || eff_n_cpu_moe.unwrap_or(0) > 0;
        let use_no_mmap =
            !(hub_tune.supports_unified_memory_zero_copy || (mdl_gb >= 45.0 && uses_cpu_moe));
        let tuned_threads = rustmesh_hw::detect_cpu_core_topology().recommended_decode_threads();
        SpawnWorkerRequest {
            worker_id: worker_id.clone(),
            engine: if cplan.rpc_endpoints.is_empty() {
                "llama_server".to_string()
            } else {
                "llama_server_rpc".to_string()
            },
            model: model.clone(),
            served_model_alias: payload
                .get("served_model_alias")
                .or_else(|| payload.get("alias"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| Some(model.clone())),
            context_tokens: Some(ctx_req),
            parallel_slots: payload
                .get("parallel_slots")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .or(Some(default_parallel)),
            chunked_prefill_tokens: payload
                .get("max_prefill_length")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .or(Some(512)),
            kv_cache_quant: Some(cplan.kv_cache_quant),
            n_gpu_layers: Some(999),
            draft_model_path: payload
                .get("draft_model_path")
                .and_then(Value::as_str)
                .map(str::to_string),
            keep_warm: Some(true),
            rpc_peers: cplan.rpc_endpoints,
            tensor_split: if cplan.tensor_split.is_empty() {
                None
            } else {
                Some(cplan.tensor_split)
            },
            tensor_overrides,
            estimated_vram_mib: Some(estimated_vram_mib),
            port: Some(spawn_port),
            no_mmap: Some(use_no_mmap),
            no_kv_offload: eff_no_kv_offload,
            wait_ready: Some(true),
            idle_ttl_secs: Some(0),
            ready_timeout_secs: Some(
                payload
                    .get("ready_timeout_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or(default_ready_timeout),
            ),
            cpu_moe: eff_cpu_moe,
            n_cpu_moe: eff_n_cpu_moe,
            moe_cache_fit: eff_moe_cache_fit,
            fit_target_mib: eff_fit_target_mib,
            moe_cache_mib: eff_moe_cache_mib,
            moe_cache_cpu_share: eff_moe_cache_cpu_share,
            mmproj_path: payload
                .get("mmproj_path")
                .and_then(Value::as_str)
                .map(str::to_string),
            no_mmproj_offload: payload.get("no_mmproj_offload").and_then(Value::as_bool),
            cpu_threads: Some(tuned_threads),
            ..Default::default()
        }
    } else {
        SpawnWorkerRequest {
            worker_id: worker_id.clone(),
            engine: "freetoken".to_string(),
            model: model.clone(),
            served_model_alias: payload
                .get("served_model_alias")
                .or_else(|| payload.get("alias"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| Some(model.clone())),
            context_tokens: payload
                .get("context_tokens")
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            parallel_slots: payload
                .get("parallel_slots")
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            chunked_prefill_tokens: payload
                .get("max_prefill_length")
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            draft_model_path: payload
                .get("draft_model_path")
                .and_then(Value::as_str)
                .map(str::to_string),
            spec_type: Some(moe_strategy),
            keep_warm: Some(true),
            device: payload
                .get("device")
                .and_then(Value::as_str)
                .map(str::to_string),
            estimated_vram_mib: Some(estimated_vram_mib),
            port: Some(spawn_port),
            wsl_distro: payload
                .get("wsl_distro")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| Some(ft_cfg.wsl_distro.clone())),
            gpu_memory_fraction: Some(mem_frac),
            wait_ready: Some(true),
            idle_ttl_secs: Some(0),
            ready_timeout_secs: Some(
                payload
                    .get("ready_timeout_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or(90),
            ),
            freetoken_kv_reserve_tokens: Some(
                payload
                    .get("kv_reserve_tokens")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(ft_cfg.kv_reserve_tokens),
            ),
            freetoken_pin_budget_gb: Some(safe_pin_gb),
            freetoken_wsl_bridge: Some(wsl_allowed),
            freetoken_prefill_hit_d2d: Some(
                payload
                    .get("enable_prefill_hit_d2d")
                    .and_then(Value::as_bool)
                    .unwrap_or(ft_cfg.enable_prefill_hit_d2d),
            ),
            freetoken_timings_report: Some(
                payload
                    .get("enable_timings_and_cache_report")
                    .and_then(Value::as_bool)
                    .unwrap_or(ft_cfg.enable_timings_and_cache_report),
            ),
            freetoken_auto_spec_sidecar: Some(
                payload
                    .get("auto_spec_sidecar")
                    .and_then(Value::as_bool)
                    .unwrap_or(ft_cfg.auto_spec_sidecar),
            ),
            freetoken_host_embed_low_vram: Some(
                payload
                    .get("auto_host_embed_low_vram")
                    .or_else(|| payload.get("host_embed_low_vram"))
                    .and_then(Value::as_bool)
                    .unwrap_or(ft_cfg.auto_host_embed_low_vram),
            ),
            freetoken_kv_cache_dtype: Some(
                payload
                    .get("kv_cache_dtype")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| ft_cfg.kv_cache_dtype.clone()),
            ),
            freetoken_tp_size: Some(
                payload
                    .get("tp_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u8)
                    .unwrap_or(ft_cfg.tp_size),
            ),
            ..Default::default()
        }
    };
    let ready_timeout = spawn_req.ready_timeout_secs.unwrap_or(90).clamp(5, 600);
    let safe_vram_mib = tel.wddm_safe_allocatable_mib;
    let effective_est_vram_mib = if estimated_vram_mib > 0 {
        estimated_vram_mib
    } else {
        safe_vram_mib.saturating_sub(1_536)
    };
    spawn_req.estimated_vram_mib = Some(effective_est_vram_mib);
    let sup_spawn = Arc::clone(&st.supervisor);
    let req_spawn = spawn_req.clone();
    let spawned = tokio::task::spawn_blocking(move || {
        RealProcessSupervisor::spawn_worker_lock_minimized(&sup_spawn, &req_spawn, safe_vram_mib)
    })
    .await
    .unwrap_or_else(|e| Err(format!("spawn_blocking join error: {e}")));
    let (mut summary, _, pending_guard) = match spawned {
        Ok(res) => res,
        Err(e) => {
            let status = if e.starts_with("VRAM_SAFETY_BLOCK") {
                StatusCode::INSUFFICIENT_STORAGE
            } else {
                StatusCode::BAD_REQUEST
            };
            return (status, Json(json!({ "ok": false, "error": e })));
        }
    };
    let ready_res = pending_guard.wait(&st.http_client, ready_timeout).await;
    if let Err(e) = ready_res {
        drop(pending_guard);
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "ok": false,
                "error": e,
                "verification": {
                    "verified": false,
                    "state": "failed_postcondition",
                    "method": "loopback_http_health_and_process_alive",
                    "port": summary.port,
                    "verified_at_epoch_ms": now_epoch_ms(),
                },
            })),
        );
    }
    let loaded = if summary.engine == RealEngineKind::FreeToken {
        let Some(names) =
            process_supervisor::probe_loopback_freetoken_server(&st.http_client, summary.port)
                .await
        else {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "ok":false, "error":"FREETOKEN_RUNTIME_NOT_CONFIRMED",
                    "message":"The worker did not supply both FreeToken statistics and a loaded model."
                })),
            );
        };
        names
    } else {
        Vec::new()
    };
    let adopted = loaded
        .first()
        .filter(|_| payload.get("served_model_alias").is_none());
    if !pending_guard.mark_ready_and_disarm(adopted.map(String::as_str)) {
        return (
            StatusCode::CONFLICT,
            Json(json!({"ok": false, "error": "Worker exited or was replaced during startup."})),
        );
    }
    if let Some(real_alias) = adopted {
        summary.served_model_alias = real_alias.clone();
        summary.resolved_model = real_alias.clone();
    }
    summary.ready = true;
    let _ = st.ws_notify.send(());
    let spawn_mode = if use_native_qstar_kernel {
        if summary.engine == RealEngineKind::LlamaServerRpc {
            "supervised_llama_rpc"
        } else {
            "supervised_llama_local"
        }
    } else {
        "supervised_freetoken"
    };
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "mode": spawn_mode,
            "execution_engine": summary.engine,
            "sizing_source": sizing_source,
            "worker": summary,
            "loaded_models": loaded,
            "verification": {
                "verified": true,
                "state": "verified",
                "method": "loopback_http_health_and_process_alive",
                "port": summary.port,
                "verified_at_epoch_ms": now_epoch_ms(),
            },
            "message": format!("Started supervised {:?} worker ({spawn_mode}) on 127.0.0.1:{}/v1.", summary.engine, summary.port),
        })),
    )
}

pub(crate) async fn freetoken_stop_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let default_ft_port = st
        .patrol
        .lock()
        .map(|p| p.thresholds.freetoken.loopback_port)
        .unwrap_or(1919);
    let explicit_id = payload
        .get("worker_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let sup_arc = Arc::clone(&st.supervisor);
    let stopped_list = tokio::task::spawn_blocking(move || {
        sup_arc
            .lock()
            .map_err(|_| "supervisor lock poisoned".to_string())
            .and_then(|mut s| {
                let out = if let Some(ref wid) = explicit_id {
                    if let Ok(sum) = s.stop_worker(wid) {
                        vec![sum]
                    } else if wid != "freetoken-qstar" {
                        return Err(format!("No active FreeToken worker matching '{wid}'."));
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                let out = if !out.is_empty() {
                    out
                } else {
                    let matching_ids: Vec<String> = s
                        .list_workers()
                        .into_iter()
                        .filter(|w| {
                            w.engine == process_supervisor::RealEngineKind::FreeToken
                                || w.port == default_ft_port
                                || w.worker_id == "freetoken-qstar"
                                || w.worker_id.starts_with("gui-qstar")
                                || w.worker_id.starts_with("gui-pool")
                                || w.worker_id.starts_with("freetoken")
                                || w.worker_id.contains("qstar")
                                || w.worker_id.contains("pooled-moe")
                        })
                        .map(|w| w.worker_id)
                        .collect();
                    if matching_ids.is_empty() {
                        return Err(
                            "No active FreeToken / q* MoE workers are currently running.".to_string(),
                        );
                    }
                    let mut acc = Vec::new();
                    for id in matching_ids {
                        if let Ok(sum) = s.stop_worker(&id) {
                            acc.push(sum);
                        }
                    }
                    acc
                };
                let stopped_ids: std::collections::BTreeSet<String> =
                    out.iter().map(|w| w.worker_id.clone()).collect();
                let still_present = s
                    .list_workers()
                    .into_iter()
                    .any(|w| stopped_ids.contains(&w.worker_id) && w.alive);
                Ok((out, still_present))
            })
    })
    .await
    .unwrap_or_else(|e| Err(format!("stop_worker task failed: {e}")));
    match stopped_list {
        Ok((workers, still_present)) => {
            let _ = st.ws_notify.send(());
            let ids: Vec<String> = workers.iter().map(|w| w.worker_id.clone()).collect();
            let ids_joined = ids.join(", ");
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "stopped": ids,
                    "stopped_count": workers.len(),
                    "worker": workers.first(),
                    "workers": workers,
                    "verification": {
                        "verified": !still_present,
                        "state": if !still_present { "verified" } else { "failed_postcondition" },
                        "method": "supervisor_process_reaped_and_unregistered",
                        "verified_at_epoch_ms": now_epoch_ms(),
                    },
                    "message": format!("Stopped FreeToken / q* MoE worker(s) [{ids_joined}] cleanly."),
                })),
            )
        }
        Err(e) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": e,
                "verification": {
                    "verified": false,
                    "state": "failed_postcondition",
                    "method": "supervisor_process_reaped_and_unregistered",
                    "verified_at_epoch_ms": now_epoch_ms(),
                },
            })),
        ),
    }
}

#[cfg(test)]
mod wddm_moe_cache_tests {
    use super::compute_wddm_safe_local_moe_cache_sizing;

    const GIB: u64 = 1_073_741_824;

    #[test]
    fn windows_24gb_oversized_moe_35b_74b_122b_sizes_in_safe_band() {
        let total_vram_mib = 24_564;
        let free_vram_mib = 21_500;
        let wddm_safe_mib = 18_432;

        // 35B MoE (~22 GiB weights)
        let s35 = compute_wddm_safe_local_moe_cache_sizing(
            "windows",
            total_vram_mib,
            free_vram_mib,
            wddm_safe_mib,
            22 * GIB,
            2.4,
            0.8,
            false,
        )
        .expect("35B oversized MoE must produce explicit cache sizing");
        assert!(
            (8_192..=12_288).contains(&s35.moe_cache_mib),
            "35B moe_cache_mib={} outside safe 8192..=12288 MiB",
            s35.moe_cache_mib
        );
        assert_eq!(s35.moe_cache_cpu_share, 0.50);
        assert!(s35.headroom_mib >= 4_096);
        assert!(
            free_vram_mib.saturating_sub(s35.moe_cache_mib as u64 + s35.reserved_non_expert_mib)
                >= 4_096
        );

        // 74B MoE (~36.35 GiB weights)
        let s74 = compute_wddm_safe_local_moe_cache_sizing(
            "windows",
            total_vram_mib,
            free_vram_mib,
            wddm_safe_mib,
            36 * GIB + 375_809_638,
            3.8,
            0.9,
            false,
        )
        .expect("74B oversized MoE must produce explicit cache sizing");
        assert!(
            (8_192..=12_288).contains(&s74.moe_cache_mib),
            "74B moe_cache_mib={} outside safe 8192..=12288 MiB",
            s74.moe_cache_mib
        );
        assert_eq!(s74.moe_cache_cpu_share, 0.50);
        assert!(
            free_vram_mib.saturating_sub(s74.moe_cache_mib as u64 + s74.reserved_non_expert_mib)
                >= 4_096
        );

        // 122B MoE (~41.48 GiB weights, even with conservative/large dense estimate)
        let s122 = compute_wddm_safe_local_moe_cache_sizing(
            "windows",
            total_vram_mib,
            free_vram_mib,
            wddm_safe_mib,
            41 * GIB + 515_396_075,
            11.5,
            1.4,
            false,
        )
        .expect("122B oversized MoE must produce explicit cache sizing");
        assert!(
            (8_192..=12_288).contains(&s122.moe_cache_mib),
            "122B moe_cache_mib={} outside safe 8192..=12288 MiB (must never starve to 512)",
            s122.moe_cache_mib
        );
        assert_eq!(s122.moe_cache_cpu_share, 0.50);
        assert!(
            free_vram_mib.saturating_sub(s122.moe_cache_mib as u64 + s122.reserved_non_expert_mib)
                >= 4_096
        );

        // Model that fits comfortably inside safe VRAM must return None (full VRAM, no offload)
        let fits = compute_wddm_safe_local_moe_cache_sizing(
            "windows",
            total_vram_mib,
            free_vram_mib,
            wddm_safe_mib,
            8 * GIB,
            1.2,
            0.5,
            false,
        );
        assert!(fits.is_none(), "8 GiB model fitting in VRAM must not force CPU-MoE offload");
    }
}
