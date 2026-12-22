//! 3-Tier Magnitude NVMe MoE and Bandwidth-Adaptive FreeToken `q*` RAM+GPU MoE planner routes.

use std::path::Path;

use crate::*;

fn resolve_any_local_model_bytes(model_hint: &str) -> Option<u64> {
    let trimmed = model_hint.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = Path::new(trimmed);
    if let Ok(meta) = std::fs::metadata(p) {
        if meta.is_file() && meta.len() > 0 {
            return Some(meta.len());
        }
    }
    process_supervisor::resolve_model_bytes_cached(trimmed)
}

fn infer_explicit_draft_sidecar(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();
    let algo = if low.contains("dflash") {
        "DFlash".to_string()
    } else {
        "MTP".to_string()
    };
    Some((algo, trimmed.to_string()))
}

pub(crate) async fn three_tier_moe_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let peers = st.mesh_hub.registry.list_peers();
    let healthy_peers: Vec<_> = peers
        .iter()
        .filter(|p| p.last_tunnel_error.is_none())
        .collect();
    let healthy_peer_vram_gb: f64 = healthy_peers
        .iter()
        .map(|p| p.node.usable_vram_mib as f64 / 1024.0)
        .sum();
    let healthy_peer_bw: f64 = healthy_peers
        .iter()
        .map(|p| p.node.mem_bandwidth_gbps)
        .sum();

    let hub_tune = rustmesh_hw::synthesize_accelerator_tuning(
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let hub_bw_gbps = hub_tune.performance_estimate.mem_bandwidth_gbps.max(120.0);
    let is_hub_uma = hub_tune.supports_unified_memory_zero_copy;

    let live_vram_gb = (tel.free_vram_mib as f64 / 1024.0) + healthy_peer_vram_gb;
    let live_bw_gbps = hub_bw_gbps + healthy_peer_bw;

    let host_total_ram_gb = rustmesh_hw::detect_host_total_ram_mib() as f64 / 1024.0;
    let host_free_ram_gb = rustmesh_hw::detect_host_free_ram_mib() as f64 / 1024.0;
    let os_ram_reserve_gb = payload
        .get("host_ram_reserve_gb")
        .and_then(Value::as_f64)
        .map(|v| v.clamp(1.0, 64.0))
        .unwrap_or_else(|| {
            st.patrol
                .lock()
                .map(|p| p.thresholds.freetoken.host_ram_reserve_gb as f64)
                .unwrap_or(4.0)
        });
    let auto_ram_budget_gb = if is_hub_uma {
        0.0
    } else {
        let max_pct_budget = host_total_ram_gb * 0.70;
        let zero_swap_live_budget = (host_free_ram_gb - os_ram_reserve_gb).max(2.0);
        (max_pct_budget.min(zero_swap_live_budget) * 10.0).round() / 10.0
    };
    let shard_probe_path = st
        .mesh_hub
        .registry
        .shard_dir()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    let mag_port: u16 = payload
        .get("magnitude_port")
        .or_else(|| payload.get("port"))
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok())
        .unwrap_or_else(|| {
            std::env::var("RUSTMESH_MAGNITUDE_PORT")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(10_100)
        });
    let explicit_draft = payload
        .get("draft_model_path")
        .and_then(Value::as_str)
        .and_then(infer_explicit_draft_sidecar);

    let model_id = payload
        .get("model_id")
        .or_else(|| payload.get("model"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("local-three-tier-moe-profile")
        .to_string();
    let has_explicit_gb = payload.get("total_model_gb").is_some();
    let model_for_probe = model_id.clone();
    let (auto_nvme_free_gb, mag_bin, disk_bytes) = tokio::task::spawn_blocking(move || {
        let free_gb = rustmesh_hw::detect_free_disk_gb(&shard_probe_path).unwrap_or(0.0);
        let mb = process_supervisor::resolve_magnitude_binary_path_cached();
        let bytes = if !has_explicit_gb {
            resolve_any_local_model_bytes(&model_for_probe)
        } else {
            None
        };
        (free_gb, mb, bytes)
    })
    .await
    .unwrap_or((0.0, None, None));
    let mag_models = process_supervisor::probe_loopback_magnitude_server(&st.http_client, mag_port).await;

    let (inferred_gb, inferred_tot_b, inferred_act_b) = rustmesh_core::infer_moe_model_footprint(
        &model_id,
        disk_bytes,
        (249.0, 763.0, 16.0),
    );
    let spec_enabled = payload
        .get("speculative_drafter_enabled")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let req = rustmesh_core::ThreeTierMoeStreamingRequest {
        model_id: model_id.clone(),
        total_model_gb: payload
            .get("total_model_gb")
            .and_then(Value::as_f64)
            .unwrap_or(inferred_gb),
        active_params_b: payload
            .get("active_params_b")
            .and_then(Value::as_f64)
            .unwrap_or(inferred_act_b),
        total_params_b: payload
            .get("total_params_b")
            .and_then(Value::as_f64)
            .unwrap_or(inferred_tot_b),
        pooled_usable_vram_gb: payload
            .get("pooled_usable_vram_gb")
            .and_then(Value::as_f64)
            .unwrap_or(live_vram_gb),
        system_ram_budget_gb: payload
            .get("system_ram_budget_gb")
            .and_then(Value::as_f64)
            .unwrap_or(auto_ram_budget_gb),
        nvme_free_gb: payload
            .get("nvme_free_gb")
            .and_then(Value::as_f64)
            .unwrap_or(auto_nvme_free_gb),
        nvme_read_gbps: payload
            .get("nvme_read_gbps")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| {
                std::env::var("RUSTMESH_NVME_READ_GBPS")
                    .ok()
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(0.0)
            }),
        ram_bandwidth_gbps: payload
            .get("ram_bandwidth_gbps")
            .and_then(Value::as_f64)
            .unwrap_or(72.0),
        vram_bandwidth_gbps: payload
            .get("vram_bandwidth_gbps")
            .and_then(Value::as_f64)
            .unwrap_or(live_bw_gbps),
        speculative_drafter_enabled: spec_enabled,
        unified_memory_architecture: payload
            .get("unified_memory_architecture")
            .and_then(Value::as_bool)
            .unwrap_or(is_hub_uma),
    };
    let mut plan = rustmesh_core::plan_three_tier_moe_streaming(&req);
    let draft_note = if let Some((ref algo, ref dpath)) = explicit_draft {
        format!(
            " [Magnitude uses built-in predictive expert prefetch; external GGUF draft sidecar ({algo}: {dpath}) applies to FreeToken / llama-server; port :{mag_port}]"
        )
    } else {
        format!(
            " [Magnitude built-in predictive expert prefetch (external GGUF draft sidecars apply to FreeToken / llama-server); port :{mag_port}]"
        )
    };
    plan.rationale.push_str(&draft_note);

    Json(json!({
        "ok": true,
        "engine_attribution": "Magnitude (Apache-2.0, github.com/magnitudedev/magnitude) compatible 3-tier GPU+RAM+NVMe architecture",
        "prefetch_mode": "magnitude_builtin_predictive_expert_prefetch",
        "draft_sidecar_policy": "Magnitude uses built-in predictive expert prefetch; external GGUF draft sidecars apply to FreeToken and llama-server.",
        "detected_host_defaults": {
            "hub_gpu": tel.gpu_device_name,
            "hub_vram_bandwidth_gbps": hub_bw_gbps,
            "pooled_usable_vram_gb": (live_vram_gb * 10.0).round() / 10.0,
            "host_total_ram_gb": (host_total_ram_gb * 10.0).round() / 10.0,
            "host_free_ram_gb": (host_free_ram_gb * 10.0).round() / 10.0,
            "auto_ram_budget_gb": auto_ram_budget_gb,
            "auto_nvme_free_gb": auto_nvme_free_gb,
            "unified_memory_architecture": is_hub_uma,
            "resolved_on_disk_bytes": disk_bytes,
            "draft_sidecar": explicit_draft.as_ref().map(|(a, p)| json!({ "algo": a, "path": p })),
        },
        "magnitude_runtime": {
            "installed": mag_bin.is_some(),
            "loopback_port": mag_port,
            "loopback_alive": mag_models.is_some(),
            "loaded_models": mag_models.unwrap_or_default(),
        },
        "plan": plan.clone(),
        "message": plan.rationale,
    }))
}

pub(crate) async fn freetoken_moe_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let hub_tune = rustmesh_hw::synthesize_accelerator_tuning(
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let hub_bw_gbps = hub_tune.performance_estimate.mem_bandwidth_gbps;
    let is_uma = hub_tune.supports_unified_memory_zero_copy;

    let host_total_ram_mib = rustmesh_hw::detect_host_total_ram_mib();
    let host_free_ram_mib = rustmesh_hw::detect_host_free_ram_mib();
    let host_total_ram_gb = host_total_ram_mib as f64 / 1024.0;
    let host_free_ram_gb = host_free_ram_mib as f64 / 1024.0;
    let cpu_cores = rustmesh_hw::detect_logical_cpu_cores();
    let pcie_link = rustmesh_hw::sample_local_pcie_link();
    // Link negotiation reports a ceiling, never the pinned expert service rate.
    let profile = |field: &str, variable: &str| {
        payload.get(field).and_then(Value::as_f64)
            .or_else(|| std::env::var(variable).ok()?.trim().parse().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
    };
    let pinned = profile("pcie_dma_gbps", "RUSTMESH_FREETOKEN_PINNED_GBPS");
    let host = profile("ram_bandwidth_gbps", "RUSTMESH_FREETOKEN_HOST_EXPERT_GBPS");

    let shard_probe_path = st
        .mesh_hub
        .registry
        .shard_dir()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    let mut ft_cfg = st
        .patrol
        .lock()
        .map(|p| p.thresholds.freetoken.clone())
        .unwrap_or_default();
    let explicit_wsl_bridge = payload.get("wsl_bridge_enabled").and_then(Value::as_bool);
    let explicit_wsl_distro = payload
        .get("wsl_distro")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(wb_on) = explicit_wsl_bridge {
        ft_cfg.wsl_bridge_enabled = wb_on;
    }
    if let Some(ref wd) = explicit_wsl_distro {
        ft_cfg.wsl_distro = wd.clone();
    }
    let ft_port: u16 = payload
        .get("loopback_port")
        .or_else(|| payload.get("port"))
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok())
        .unwrap_or_else(|| {
            std::env::var("RUSTMESH_FREETOKEN_PORT")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(ft_cfg.loopback_port)
        });
    let ft_models = process_supervisor::probe_loopback_freetoken_server(&st.http_client, ft_port).await;

    let usable_vram_gb = tel.wddm_safe_allocatable_mib.min(tel.free_vram_mib) as f64 / 1024.0;
    let total_vram_gb = tel.total_vram_mib as f64 / 1024.0;
    let Some(model) = payload.get("model_id").or_else(|| payload.get("model"))
        .and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
        return Json(json!({"ok":false,"error":"Select a model before planning expert placement."}));
    };
    let resolved_model_id = model.to_owned();
    let integer = |name: &str| payload.get(name).and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok()).filter(|n| *n > 0);
    let max_context_tokens = integer("max_context_tokens").unwrap_or(131_072);
    let active_context_tokens = integer("active_context_tokens").unwrap_or(16_384);
    let kv_cache_dtype = payload.get("kv_cache_dtype").and_then(Value::as_str)
        .unwrap_or(&ft_cfg.kv_cache_dtype).to_ascii_lowercase();
    let kv_bits = match kv_cache_dtype.as_str() {
        "nvfp4" => 4, "fp8" => 8,
        _ => 16,
    };
    let explicit_draft = payload
        .get("draft_model_path")
        .and_then(Value::as_str)
        .and_then(infer_explicit_draft_sidecar);
    let want_sidecar = payload
        .get("auto_spec_sidecar")
        .and_then(Value::as_bool)
        .unwrap_or(ft_cfg.auto_spec_sidecar);
    let model_for_probe = resolved_model_id.clone();
    let wsl_bridge_for_probe = ft_cfg.wsl_bridge_enabled;
    let wsl_distro_for_probe = ft_cfg.wsl_distro.clone();
    let has_explicit_wsl_distro = explicit_wsl_distro.is_some();
    let probe =
        tokio::task::spawn_blocking(move || {
            let disk = rustmesh_hw::detect_free_disk_gb(&shard_probe_path).unwrap_or(0.0);
            let fb = process_supervisor::resolve_freetoken_binary_path();
            let wb = process_supervisor::resolve_wsl_binary_path_cached();
            let wr = if !wsl_bridge_for_probe {
                false
            } else if has_explicit_wsl_distro {
                process_supervisor::probe_wsl2_freetoken_cli_ready(
                    wb.as_deref(),
                    &wsl_distro_for_probe,
                )
            } else if process_supervisor::is_wsl2_freetoken_cli_cache_warm(&wsl_distro_for_probe) {
                process_supervisor::cached_wsl2_freetoken_cli_ready_for(wb.as_deref(), &wsl_distro_for_probe)
            } else {
                if wb.is_some() {
                    let wb_bg = wb.clone();
                    let dist_bg = wsl_distro_for_probe.clone();
                    std::thread::spawn(move || {
                        let _ = process_supervisor::probe_wsl2_freetoken_cli_ready(
                            wb_bg.as_deref(),
                            &dist_bg,
                        );
                    });
                }
                process_supervisor::cached_wsl2_freetoken_cli_ready_for(wb.as_deref(), &wsl_distro_for_probe)
            };
            let sc = if want_sidecar {
                process_supervisor::resolve_freetoken_spec_sidecar(&model_for_probe).filter(|(_, dpath)| {
                    if fb.is_some() || (wsl_bridge_for_probe && wr) {
                        return true;
                    }
                    !rustmesh_core::inspect_gguf_header_quick(Path::new(dpath))
                        .architecture
                        .as_deref()
                        .is_some_and(|a| a.to_ascii_lowercase().ends_with("_mtp_support"))
                })
            } else {
                None
            };
            let path = process_supervisor::resolve_gguf_model_path(&model_for_probe).ok();
            let has_ple = path.as_deref().map(Path::new).filter(|p| p.is_file())
                .is_some_and(|p| rustmesh_core::inspect_gguf_header_quick(p).has_per_layer_token_embd);
            let help = process_supervisor::RealProcessSupervisor::probe_freetoken_serve_help(
                fb.as_deref(), if wsl_bridge_for_probe && wr { wb.as_deref() } else { None },
                &wsl_distro_for_probe, None,
            );
            let geometry = path.as_deref().map(Path::new).filter(|p| p.is_file()).map(|p| {
                let size = rustmesh_core::total_gguf_model_bytes(p);
                rustmesh_core::wan_split_planner::inspect_moe_geometry(
                    p, active_context_tokens, max_context_tokens, kv_bits,
                ).map(|g| (g, size))
            });
            (disk, fb, wr, sc, geometry, help, has_ple)
        }).await;
    let Ok((auto_nvme_free_gb, ft_bin, wsl_ready, auto_sidecar, inspected, cli_help, has_per_layer_token_embd)) = probe else {
        return Json(json!({"ok":false,"error":"Model inspection failed. Check local storage and try again."}));
    };
    let (geometry, resolved_disk_bytes) = match inspected {
        Some(Ok((g, bytes))) => (Some(g), Some(bytes)),
        Some(Err(e)) => return Json(json!({"ok":false,"error":e})),
        None => (None, None),
    };
    let chosen_sidecar = explicit_draft.or(auto_sidecar);
    let positive = |name: &str| payload.get(name).and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0);
    let (total_model_gb, total_params_b, active_params_b, routed_experts_top_k, detected_layers) =
        if let Some(ref g) = geometry {
            (g.weights_gib, g.total_params_b, g.active_params_b, g.top_k, g.layers)
        } else if let (Some(weight), Some(total), Some(active), Some(top), Some(layers)) =
            (positive("total_model_gb"), positive("total_params_b"), positive("active_params_b"),
             integer("routed_experts_top_k"), integer("layers"))
        {
            if active > total {
                return Json(json!({"ok":false,"error":"Active parameters exceed total parameters."}));
            }
            (weight, total, active, top, layers)
        } else {
            return Json(json!({"ok":false,"error":"Choose a readable MoE GGUF or provide weight, total and active parameters, experts per token and layer count."}));
        };
    let req = rustmesh_core::FreeTokenAdaptiveMoeRequest {
        model_id: resolved_model_id,
        total_model_gb,
        total_params_b,
        active_params_b,
        routed_experts_top_k,
        usable_vram_gb: payload
            .get("usable_vram_gb")
            .and_then(Value::as_f64)
            .unwrap_or(usable_vram_gb),
        total_vram_gb: payload
            .get("total_vram_gb")
            .and_then(Value::as_f64)
            .unwrap_or(total_vram_gb),
        host_total_ram_gb: payload
            .get("host_total_ram_gb")
            .and_then(Value::as_f64)
            .unwrap_or(host_total_ram_gb),
        host_free_ram_gb: payload
            .get("host_free_ram_gb")
            .and_then(Value::as_f64)
            .unwrap_or(host_free_ram_gb),
        nvme_free_gb: payload
            .get("nvme_free_gb")
            .and_then(Value::as_f64)
            .unwrap_or(auto_nvme_free_gb),
        pcie_dma_gbps: pinned.unwrap_or_default(),
        ram_bandwidth_gbps: host.unwrap_or_default(),
        vram_bandwidth_gbps: payload
            .get("vram_bandwidth_gbps")
            .and_then(Value::as_f64)
            .unwrap_or(hub_bw_gbps),
        nvme_read_gbps: payload
            .get("nvme_read_gbps")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| {
                std::env::var("RUSTMESH_NVME_READ_GBPS")
                    .ok()
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(0.0)
            }),
        cpu_logical_cores: payload
            .get("cpu_logical_cores")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(cpu_cores),
        max_context_tokens,
        active_context_tokens,
        unified_memory_architecture: payload
            .get("unified_memory_architecture")
            .and_then(Value::as_bool)
            .unwrap_or(is_uma),
        loopback_port: ft_port,
        os_ram_reserve_gb_override: payload
            .get("host_ram_reserve_gb")
            .and_then(Value::as_f64)
            .or(Some(ft_cfg.host_ram_reserve_gb as f64)),
        memory_ratio_override: payload
            .get("memory_ratio")
            .and_then(Value::as_f64)
            .or(Some(ft_cfg.memory_ratio as f64)),
        kv_reserve_tokens: payload
            .get("kv_reserve_tokens")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(ft_cfg.kv_reserve_tokens),
        preferred_moe_strategy: payload
            .get("moe_strategy")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| Some(ft_cfg.default_moe_strategy.clone())),
        detected_spec_algo: chosen_sidecar.as_ref().map(|(a, _)| a.clone()),
        detected_spec_draft_model: chosen_sidecar.as_ref().map(|(_, p)| p.clone()),
        windows_or_wsl_host: cfg!(target_os = "windows"),
        host_embed_low_vram: payload
            .get("host_embed_low_vram")
            .or_else(|| payload.get("auto_host_embed_low_vram"))
            .and_then(Value::as_bool)
            .unwrap_or(ft_cfg.auto_host_embed_low_vram),
        release_stage: payload
            .get("release_stage")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| ft_cfg.release_stage.clone()),
        kv_cache_dtype,
        tp_size: payload
            .get("tp_size")
            .and_then(Value::as_u64)
            .map(|v| v as u8)
            .unwrap_or(ft_cfg.tp_size),
        cli_help,
        has_per_layer_token_embd,
        cuda_backend: hub_tune.recommended_backend == "cuda",
    };
    let plan = rustmesh_core::plan_freetoken_for_model(&req, geometry.as_ref());
    let cluster_plan = crate::routes_mesh::compute_live_cluster_pooled_moe_plan(
        &st,
        &req.model_id,
        req.total_model_gb,
        req.total_params_b,
        req.active_params_b,
        detected_layers,
        req.routed_experts_top_k,
        req.usable_vram_gb,
        req.vram_bandwidth_gbps,
        req.pcie_dma_gbps,
        req.host_total_ram_gb,
        req.host_free_ram_gb,
        req.ram_bandwidth_gbps,
        req.cpu_logical_cores,
        req.nvme_free_gb,
        req.active_context_tokens,
        req.os_ram_reserve_gb_override.unwrap_or(ft_cfg.host_ram_reserve_gb as f64),
        req.detected_spec_draft_model.clone(),
        geometry.as_ref(),
        req.unified_memory_architecture,
        true,
    );
    let is_ga = plan.experimental_stage.eq_ignore_ascii_case("ga");
    let mut response_plan = json!(&plan);
    let mut pooled = json!(&cluster_plan);
    let profiled = plan.q_star_split.combined_miss_bandwidth_gbps > 0.0;
    if !profiled {
        for key in ["q_star_split", "estimated_double_buffered_prefill_tps",
            "estimated_decode_tps", "estimated_agentic_multiturn_tps", "clean_gpu_estimated_decode_tps"] {
            response_plan[key] = Value::Null;
        }
    }
    // A host microprofile cannot measure a distributed WAN graph.
    if let Some(obj) = pooled.as_object_mut() {
        obj.remove("estimated_cluster_pooled_tps");
        obj.remove("cluster_speedup_vs_single_gpu_x");
        if !profiled {
            obj.insert("estimated_single_gpu_tps".into(), Value::Null);
        }
        if !cluster_plan.cpu_share_profiled {
            obj.insert("moe_cache_cpu_share".into(), Value::Null);
        }
    }
    Json(json!({
        "inspected_geometry": geometry,
        "sizing_source": if geometry.is_some() { "gguf" } else { "provided" },
        "expert_profile": { "pinned_gbps": pinned, "host_gbps": host, "split_estimated": profiled,
            "placement_mode": if profiled { "profiled" } else { "backend_adaptive" } },
        "ok": true,
        "experimental": !is_ga,
        "release_stage": plan.experimental_stage,
        "experimental_enabled": ft_cfg.experimental_enabled,
        "engine_attribution": "FreeToken (Apache-2.0, github.com/FlashML-org/FreeToken, arXiv:2608.16157) Bandwidth-Adaptive CPU-GPU Co-Execution",
        "live_host_telemetry": {
            "hub_gpu": tel.gpu_device_name,
            "total_vram_mib": tel.total_vram_mib,
            "free_vram_mib": tel.free_vram_mib,
            "wddm_safe_vram_mib": tel.wddm_safe_allocatable_mib,
            "hub_vram_bandwidth_gbps": Value::Null,
            "hub_vram_bandwidth_estimate_gbps": hub_bw_gbps,
            "pcie_link": pcie_link,
            "pcie_link_ceiling_gbps": pcie_link.map(|l| l.usable_dma_bandwidth_gbps),
            "host_total_ram_mib": host_total_ram_mib,
            "host_free_ram_mib": host_free_ram_mib,
            "host_total_ram_gb": (host_total_ram_gb * 10.0).round() / 10.0,
            "host_free_ram_gb": (host_free_ram_gb * 10.0).round() / 10.0,
            "cpu_logical_cores": cpu_cores,
            "nvme_free_gb": auto_nvme_free_gb,
            "unified_memory_architecture": is_uma,
            "resolved_on_disk_bytes": resolved_disk_bytes,
        },
        "freetoken_runtime": {
            "serve_help_verified": req.cli_help.is_some(),
            "launch_command_available": !plan.cli_command.is_empty(),
            "installed": ft_bin.is_some(),
            "wsl2_bridge_ready": cfg!(target_os = "windows") && ft_cfg.wsl_bridge_enabled && wsl_ready,
            "native_cross_os_qstar_fallback": ft_cfg.native_windows_qstar_fallback,
            "binary_path": ft_bin,
            "loopback_port": ft_port,
            "loopback_alive": ft_models.is_some(),
            "loaded_models": ft_models.unwrap_or_default(),
            "settings": ft_cfg,
        },
        "housing_configurations": rustmesh_core::list_moe_housing_configurations(),
        "cluster_pooled_vram_ram_plan": pooled,
        "plan": response_plan,
        "message": plan.rationale,
    }))
}
