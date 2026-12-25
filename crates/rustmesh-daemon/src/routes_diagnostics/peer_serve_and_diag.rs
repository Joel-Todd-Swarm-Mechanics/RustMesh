use std::path::Path;

use crate::*;
use rustmesh_core::friendly_node_display_name;

pub(crate) async fn peers_remote_serve_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let node_id = payload
        .get("node_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("");
    let model_file_name = payload
        .get("model_file_name")
        .or_else(|| payload.get("file_name"))
        .or_else(|| payload.get("model"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("");
    if node_id.is_empty() || model_file_name.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Both 'node_id' and 'model_file_name' (GGUF basename) are required.",
            })),
        );
    }
    if let Some(hub_path) = payload
        .get("hub_model_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    {
        let st_reg = st.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let p = Path::new(&hub_path);
            if let Some(parent) = p.parent().filter(|d| d.is_dir()) {
                v2_features::register_and_persist_model_dir(&st_reg, parent.to_path_buf());
            } else if p.is_dir() {
                v2_features::register_and_persist_model_dir(&st_reg, p.to_path_buf());
            }
        })
        .await;
    }
    // Enforce live peer thermal threshold + sticky Schmitt-trigger cooldown latch before remote-serving
    if let Some(target_peer) = st
        .mesh_hub
        .registry
        .list_peers()
        .into_iter()
        .find(|p| p.node.node_id == node_id || p.node.hostname.eq_ignore_ascii_case(node_id))
    {
        let (peer_latched, trip_c, res_c) = st
            .patrol
            .lock()
            .map(|mut p| {
                let th = p.thresholds.clone();
                let pol = rustmesh_core::resolve_device_training_policy(
                    &th,
                    &target_peer.node.node_id,
                    &target_peer.node.gpu_model,
                    target_peer.node.total_vram_or_uma_mib,
                    &target_peer.node.os_family,
                    false,
                );
                let trip = pol.thermal_pause_c.min(th.thermal_auto_yield_c);
                let res = pol.thermal_resume_c.min(th.thermal_resume_c);
                let latched = p.update_thermal_hysteresis_latch(
                    &target_peer.node.node_id,
                    target_peer.gpu_temp_c,
                    trip,
                    res,
                    now_epoch_s(),
                );
                (latched, trip, res)
            })
            .unwrap_or((false, 74, 64));
        if peer_latched || target_peer.gpu_temp_c >= trip_c {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "ok": false,
                    "node_id": target_peer.node.node_id,
                    "error": format!(
                        "THERMAL_COOLDOWN_BLOCK: Peer '{}' is at {}C (limit {}C, latched={}) and must cool <= {}C before loading models.",
                        target_peer.node.hostname, target_peer.gpu_temp_c, trip_c, peer_latched, res_c
                    ),
                    "peer_gpu_temp_c": target_peer.gpu_temp_c,
                    "thermal_cooldown_latched": peer_latched,
                    "thermal_resume_c": res_c,
                })),
            );
        }
    }
    let alias = payload
        .get("alias")
        .or_else(|| payload.get("served_model_alias"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(model_file_name)
        .to_string();
    let context_tokens = payload
        .get("context_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(8_192) as u32;
    let kv_cache_quant = payload
        .get("kv_cache_quant")
        .and_then(Value::as_str)
        .unwrap_or("q8_0")
        .to_string();
    let parallel_slots = payload
        .get("parallel_slots")
        .and_then(Value::as_u64)
        .unwrap_or(4) as u32;
    let default_peer_spec = if rustmesh_core::is_ultra_sparse_moe_arch("", model_file_name) {
        "none"
    } else {
        "ngram-mod,ngram-map-k4v"
    };
    let spec_type = payload
        .get("spec_type")
        .and_then(Value::as_str)
        .unwrap_or(default_peer_spec)
        .to_string();

    match st
        .mesh_hub
        .registry
        .remote_serve_model_on_peer(
            node_id,
            model_file_name.to_string(),
            alias,
            context_tokens,
            kv_cache_quant,
            parallel_slots,
            spec_type,
        )
        .await
    {
        Ok((served_model, tunnel_url, message)) => {
            let (verified, v_state, v_method, v_detail) = if let Some(ref base) = tunnel_url {
                let models_url = format!("{}/models", base.trim_end_matches('/'));
                match st
                    .http_client
                    .get(&models_url)
                    .timeout(Duration::from_secs(3))
                    .send()
                    .await
                {
                    Ok(resp) if resp.status().is_success() => {
                        let code = resp.status().as_u16();
                        match resp.json::<Value>().await {
                            Ok(val) => {
                                let ids: Vec<String> = val
                                    .get("data")
                                    .or_else(|| val.get("models"))
                                    .and_then(Value::as_array)
                                    .map(|arr| {
                                        arr.iter()
                                            .filter_map(|item| {
                                                item.get("id")
                                                    .or_else(|| item.get("name"))
                                                    .and_then(Value::as_str)
                                                    .map(str::trim)
                                                    .filter(|s| !s.is_empty())
                                                    .map(str::to_string)
                                            })
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                let served_trim = served_model.trim();
                                let served_base = rustmesh_core::cross_os_file_name(served_trim)
                                    .trim_end_matches(".gguf")
                                    .to_ascii_lowercase();
                                let exact_or_stem = !served_trim.is_empty()
                                    && ids.iter().any(|id| {
                                        id.eq_ignore_ascii_case(served_trim)
                                            || (!served_base.is_empty()
                                                && id.to_ascii_lowercase().contains(&served_base))
                                    });
                                if exact_or_stem || !ids.is_empty() {
                                    (
                                        true,
                                        "verified",
                                        "quic_openai_tunnel_get_models",
                                        format!(
                                            "Verified HTTP {code} from {models_url} over encrypted QUIC tunnel ({} model(s) exposed).",
                                            ids.len()
                                        ),
                                    )
                                } else {
                                    (
                                        false,
                                        "failed_postcondition",
                                        "quic_openai_tunnel_get_models",
                                        format!(
                                            "QUIC tunnel {models_url} returned HTTP {code} with empty models data[] (expected '{served_model}')."
                                        ),
                                    )
                                }
                            }
                            Err(err) => (
                                false,
                                "failed_postcondition",
                                "quic_openai_tunnel_get_models",
                                format!(
                                    "QUIC tunnel {models_url} returned HTTP {code} with invalid JSON: {err}"
                                ),
                            ),
                        }
                    }
                    Ok(resp) => (
                        false,
                        "failed_postcondition",
                        "quic_openai_tunnel_get_models",
                        format!(
                            "QUIC tunnel probe {models_url} returned HTTP {}.",
                            resp.status().as_u16()
                        ),
                    ),
                    Err(err) => (
                        false,
                        "failed_postcondition",
                        "quic_openai_tunnel_get_models",
                        format!("QUIC tunnel probe {models_url} failed within 3s: {err}"),
                    ),
                }
            } else {
                (
                    false,
                    "dispatched_pending",
                    "quic_control_ack_without_http_tunnel",
                    "Peer acknowledged remote serve command without an active HTTP OpenAI tunnel URL.".to_string(),
                )
            };
            let _ = st.ws_notify.send(());
            let postcondition_failed = v_state == "failed_postcondition";
            let http_status = if postcondition_failed {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::OK
            };
            let mut body = json!({
                "ok": !postcondition_failed,
                "node_id": node_id,
                "served_model": served_model,
                "encrypted_openai_tunnel_base_url": tunnel_url,
                "transport_mode": "quic_local_serve_zero_rpc_hops",
                "message": if postcondition_failed { v_detail.clone() } else { message },
                "verification": {
                    "verified": verified,
                    "state": v_state,
                    "method": v_method,
                    "detail": v_detail,
                    "verified_at_epoch_ms": crate::now_epoch_ms(),
                },
                "started_at_utc": utc_now(),
            });
            if postcondition_failed {
                if let Some(obj) = body.as_object_mut() {
                    obj.insert("error".to_string(), json!(v_detail));
                }
            }
            (http_status, Json(body))
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "ok": false,
                "node_id": node_id,
                "error": e,
                "verification": {
                    "verified": false,
                    "state": "failed_postcondition",
                    "method": "quic_remote_serve_rpc",
                    "verified_at_epoch_ms": crate::now_epoch_ms(),
                },
            })),
        ),
    }
}

pub(crate) async fn peers_remote_stop_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let node_id = payload
        .get("node_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("");
    if node_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "'node_id' is required.",
            })),
        );
    }
    match st.mesh_hub.registry.remote_stop_model_on_peer(node_id).await {
        Ok(message) => {
            let tunnel_cleared = st
                .mesh_hub
                .registry
                .list_peers()
                .into_iter()
                .find(|p| p.node.node_id == node_id)
                .is_none_or(|p| {
                    p.local_openai_tunnel_base_url.is_none() && p.node.warm_models.is_empty()
                });
            let _ = st.ws_notify.send(());
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "node_id": node_id,
                    "message": message,
                    "verification": {
                        "verified": tunnel_cleared,
                        "state": if tunnel_cleared { "verified" } else { "failed_postcondition" },
                        "method": "quic_peer_stop_ack_and_tunnel_teardown",
                        "verified_at_epoch_ms": crate::now_epoch_ms(),
                    },
                    "stopped_at_utc": utc_now(),
                })),
            )
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "ok": false,
                "node_id": node_id,
                "error": e,
                "verification": {
                    "verified": false,
                    "state": "failed_postcondition",
                    "method": "quic_peer_stop_ack_and_tunnel_teardown",
                    "verified_at_epoch_ms": crate::now_epoch_ms(),
                },
            })),
        ),
    }
}

pub(crate) async fn local_gguf_catalog_handler(State(st): State<DaemonState>) -> Json<Value> {
    let shard_dir = st.mesh_hub.registry.shard_dir();
    let registered_dirs: Vec<String> = st
        .mesh_hub
        .registry
        .shard_dirs()
        .into_iter()
        .map(|d| d.display().to_string())
        .collect();
    let st_scan = st.clone();
    let discovered = tokio::task::spawn_blocking(move || {
        crate::v2_features::discover_local_gguf_files(&st_scan)
    })
    .await
    .unwrap_or_default();

    let mut models: Vec<Value> = discovered
        .into_iter()
        .filter(|(name, _, size_bytes)| {
            *size_bytes >= 50 * 1024 * 1024
                && rustmesh_core::classify_gguf_model_role(name) == "primary"
        })
        .map(|(name, path, size_bytes)| {
            let size_gb =
                ((size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0;
            let parent = path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            json!({
                "file_name": name,
                "full_path": path.display().to_string(),
                "role": "primary",
                "size_gb": size_gb,
                "size_mib": size_bytes / (1024 * 1024),
                "folder": parent,
            })
        })
        .collect();
    models.sort_by(|a, b| {
        let sa = a["size_mib"].as_u64().unwrap_or(0);
        let sb = b["size_mib"].as_u64().unwrap_or(0);
        sa.cmp(&sb)
    });

    Json(json!({
        "ok": true,
        "shard_dir": shard_dir.map(|p| p.display().to_string()),
        "registered_dirs": registered_dirs,
        "total_models": models.len(),
        "models": models,
        "checked_at_utc": utc_now(),
    }))
}

/// Live cluster topology map, per-node resource contribution shares, QUIC transport counters,
/// memory-efficiency scoring, scalability assessment, and actionable bottleneck advisor (`v1.3.0`).
pub(crate) async fn cluster_diagnostics_handler(State(st): State<DaemonState>) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let hub_id = st.mesh_hub.identity.node_id.clone();
    // Compute Hub hardware metrics purely in-memory without invoking `local_workstation_mesh_node()`
    // (which scans PATH/WinGet/LOCALAPPDATA every 30s for `available_engines`, a field unused here).
    let hub_class = rustmesh_hw::classify_accelerator(
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let hub_est = rustmesh_hw::estimate_hardware_performance(
        hub_class,
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let hub_hostname = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "rustmesh-hub".to_string());
    let hub_os_family = std::env::consts::OS;
    let hub_arch = std::env::consts::ARCH;
    let hub_total_vram_mib = tel.total_vram_mib;
    let hub_usable_vram_mib = tel.free_vram_mib;
    let hub_fp16_tflops = hub_est.fp16_tflops;
    let hub_mem_bw_gbps = hub_est.mem_bandwidth_gbps;
    let peers = st.mesh_hub.registry.list_peers();

    let sup_vram_arc = Arc::clone(&st.supervisor);
    let own_hub_vram_mib = tokio::task::spawn_blocking(move || {
        sup_vram_arc
            .lock()
            .map(|s| s.active_local_estimated_vram_mib())
            .unwrap_or(0)
    })
    .await
    .unwrap_or(0);

    let (vq_map, radix_hit_ratio, radix_has_obs): (BTreeMap<String, (u64, f64, u64)>, f64, bool) = {
        let eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let map = eng
            .peer_orchestrator
            .peer_queues
            .iter()
            .map(|(k, v)| (k.clone(), (v.total_turns_observed, v.ema_decode_tok_s, v.total_prefix_hits)))
            .collect();
        (
            map,
            eng.radix_kv_tree.global_hit_ratio(),
            eng.radix_kv_tree.cached_block_count() > 0,
        )
    };
    let active_counts_by_node: BTreeMap<String, u64> = st
        .workloads
        .lock()
        .map(|w| {
            let mut counts: BTreeMap<String, u64> = BTreeMap::new();
            for entry in w.in_flight.values() {
                *counts.entry(entry.routed_node.clone()).or_insert(0) += 1;
            }
            counts
        })
        .unwrap_or_default();
    let sticky_hit_opt: Option<f64> = st.sticky_kv_slots.lock().ok().and_then(|s| {
        let tot = s.total_hits.saturating_add(s.total_misses);
        if tot > 0 {
            Some((s.total_hits as f64 / tot as f64).clamp(0.0, 1.0))
        } else {
            None
        }
    });
    let live_kv_hit_ratio: Option<f64> = match (
        if radix_has_obs { Some(radix_hit_ratio.clamp(0.0, 1.0)) } else { None },
        sticky_hit_opt,
    ) {
        (Some(r), Some(s)) => Some((r + s) * 0.5),
        (Some(r), None) => Some(r),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    };

    let healthy_peers: Vec<_> = peers.iter().filter(|p| p.last_tunnel_error.is_none()).collect();
    let total_vram_mib: u64 = hub_total_vram_mib
        + healthy_peers.iter().map(|p| p.node.total_vram_or_uma_mib).sum::<u64>();
    let usable_vram_mib: u64 = hub_usable_vram_mib
        + healthy_peers.iter().map(|p| p.node.usable_vram_mib).sum::<u64>();
    let total_tflops: f64 = hub_fp16_tflops
        + healthy_peers.iter().map(|p| p.node.fp16_tflops).sum::<f64>();
    let total_bw_gbps: f64 = hub_mem_bw_gbps
        + healthy_peers.iter().map(|p| p.node.mem_bandwidth_gbps).sum::<f64>();

    let pct = |num: f64, den: f64| -> f64 {
        if den <= 0.0 { 0.0 } else { ((num / den) * 1000.0).round() / 10.0 }
    };

    let hub_tune = rustmesh_hw::synthesize_accelerator_tuning(
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let hub_vram_guard_label = rustmesh_core::vram_guard_label_for_os(
        std::env::consts::OS,
        hub_tune.supports_unified_memory_zero_copy,
    );
    let hub_display = friendly_node_display_name(&hub_id, &hub_hostname);
    let mut topology_nodes: Vec<Value> = Vec::new();
    let (hub_turns, hub_tps, hub_hits) = vq_map.get(&hub_id).copied().unwrap_or((0, 0.0, 0));
    let hub_pcie_disp = {
        let lbl = st.hub_pcie_power.pcie_label_live(tel.live_pcie_gen, tel.live_pcie_width);
        if lbl == "n/a" && hub_os_family.eq_ignore_ascii_case("macos") {
            "Apple Metal UMA".to_string()
        } else {
            lbl
        }
    };
    let hub_pwr_disp = {
        let pwr = st.hub_pcie_power.power_label();
        if pwr == "n/a" && hub_os_family.eq_ignore_ascii_case("macos") {
            "Apple UMA SoC".to_string()
        } else {
            pwr
        }
    };
    topology_nodes.push(json!({
        "node_id": hub_id,
        "display_name": hub_display,
        "role": "hub",
        "hostname": hub_hostname,
        "os_family": hub_os_family,
        "arch": hub_arch,
        "gpu_model": tel.gpu_device_name,
        "vram_guard_label": hub_vram_guard_label,
        "remote_addr": st.configured_http_bind,
        "connection_route": "local_hub",
        "auth_verified": true,
        "healthy": true,
        "stale": false,
        "heartbeat_age_s": 0,
        "gpus": tel.local_gpus,
        "total_vram_mib": hub_total_vram_mib,
        "usable_vram_mib": hub_usable_vram_mib,
        "vram_share_pct": pct(hub_total_vram_mib as f64, total_vram_mib as f64),
        "tflops_share_pct": pct(hub_fp16_tflops, total_tflops),
        "bw_share_pct": pct(hub_mem_bw_gbps, total_bw_gbps),
        "fp16_tflops": hub_fp16_tflops,
        "mem_bandwidth_gbps": hub_mem_bw_gbps,
        "rtt_ms": 0.0,
        "link_gbps": 0.0,
        "gpu_sampled_at_epoch_ms": tel.sampled_at_epoch_ms,
        "gpu_sample_age_ms": crate::now_epoch_ms().saturating_sub(tel.sampled_at_epoch_ms),
        "gpu_temp_c": tel.gpu_temp_c,
        "gpu_power_w": tel.gpu_power_w,
        "gpu_util_pct": (tel.total_vram_mib > 0 && tel.gpu_util_pct <= 100
            && !tel.telemetry_source.starts_with("os_native_")).then_some(tel.gpu_util_pct),
        "pcie_link": hub_pcie_disp,
        "power_limit": hub_pwr_disp,
        "warm_models": tel.warm_residents,
        "wddm_spill_risk": tel.wddm_spill_risk,
        "external_heavy_load": tel.external_heavy_load,
        "external_vram_mib": tel.external_vram_mib,
        "turns_served": hub_turns,
        "active_requests": active_counts_by_node.get(&hub_id).copied().unwrap_or(0),
        "ema_decode_tok_s": (hub_tps * 10.0).round() / 10.0,
        "prefix_hits": hub_hits,
    }));

    let mut raw_advisories: Vec<(String, &'static str, Value)> = Vec::new();
    let pooled_headroom_ratio = if total_vram_mib > 0 {
        (usable_vram_mib as f64 / total_vram_mib as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let base_mem_score: f64 = if total_vram_mib == 0 {
        0.0
    } else if let Some(kv_hit) = live_kv_hit_ratio {
        pooled_headroom_ratio * 75.0 + kv_hit * 25.0
    } else {
        pooled_headroom_ratio * 100.0
    };
    let mut mem_pressure_penalty: f64 = 0.0;

    let hub_pcie_lbl = st
        .hub_pcie_power
        .pcie_label_live(tel.live_pcie_gen, tel.live_pcie_width);
    if st.hub_pcie_power.pcie_severely_degraded(tel.live_pcie_width) {
        mem_pressure_penalty += 15.0;
        raw_advisories.push((
            format!("live_pcie_drop:{}:{}", hub_id, tel.live_pcie_width.max(st.hub_pcie_power.pcie_width_cur)),
            "live_incident",
            json!({
                "node_id": hub_display,
                "category": "pcie",
                "severity": "BOTTLENECK",
                "title": format!("{} GPU PCIe lanes severely restricted or dropped: {}", hub_display, hub_pcie_lbl),
                "action": "Reseat GPU / PCIe riser in primary CPU-wired x16 slot and inspect PCIe replay counters."
            }),
        ));
    } else if st.hub_pcie_power.is_static_bifurcated() {
        raw_advisories.push((
            format!("static_pcie_lanes:{}:{}", hub_id, st.hub_pcie_power.pcie_width_cur),
            "hardware_tip",
            json!({
                "node_id": hub_display,
                "category": "pcie",
                "severity": "ADVISORY",
                "title": format!("{} static motherboard PCIe bifurcation at {} (zero stress/error degradation; shared with CPU M.2 NVMe slot)", hub_display, hub_pcie_lbl),
                "action": "Optional: move secondary M.2 NVMe from the CPU-shared Gen5 slot to a chipset M.2 slot if you want full Gen4 x16 (25.8 GB/s vs 12.9 GB/s) host-to-GPU DMA."
            }),
        ));
    }

    let hub_tel_valid = super::patrol::has_valid_hub_gpu_telemetry(
        tel.total_vram_mib,
        tel.gpu_temp_c,
        tel.free_vram_mib,
        tel.external_vram_mib,
    );
    if tel.wddm_spill_risk
        && hub_tel_valid
        && ((own_hub_vram_mib == 0 && (tel.external_vram_mib >= 2_048 || tel.free_vram_mib < 768))
            || tel.external_vram_mib >= 3_072
            || tel.free_vram_mib < 768)
    {
        mem_pressure_penalty += 25.0;
        raw_advisories.push((
            format!("live_wddm_ceiling:{hub_id}"),
            "live_incident",
            json!({
                "node_id": hub_display,
                "category": "memory",
                "severity": "BOTTLENECK",
                "title": format!("{} near {} ({} MiB external co-tenant VRAM)", hub_display, hub_vram_guard_label, tel.external_vram_mib),
                "action": "RustMesh automatically shifts inference to healthy cool peers so co-tenant workloads never thrash."
            }),
        ));
    } else if tel.external_heavy_load {
        mem_pressure_penalty += 10.0;
        raw_advisories.push((
            format!("live_external_gpu:{hub_id}"),
            "live_incident",
            json!({
                "node_id": hub_display,
                "category": "memory",
                "severity": "ADVISORY",
                "title": format!("GPU pressure on {} ({} MiB outside estimated worker allocation, {}W)", hub_display, tel.external_vram_mib, tel.gpu_power_w),
                "action": "Check running processes before attributing this device-wide load to another application."
            }),
        ));
    }

    if std::env::consts::OS == "windows" {
        raw_advisories.push((
            format!("static_wddm_headroom:{hub_id}"),
            "hardware_tip",
            json!({
                "node_id": hub_display,
                "category": "memory",
                "severity": "ADVISORY",
                "title": "Windows WDDM reserves ~2.5-3.5 GB VRAM headroom for desktop composition",
                "action": "RustMesh enforces automatic WDDM watermarks and quantized KV defaults (q8_0/q4_0) to prevent shared-RAM spillover."
            }),
        ));
    }

    for p in &peers {
        let is_healthy = p.last_tunnel_error.is_none();
        let (pturns, ptps, phits) = vq_map.get(&p.node.node_id).copied().unwrap_or((0, 0.0, 0));
        let route_str = if p.connection_route.is_empty() {
            "unknown".to_string()
        } else {
            p.connection_route.clone()
        };
        let pcie_str = if p.pcie_width_max > 0 {
            format!(
                "Gen{} x{} (max Gen{} x{})",
                p.pcie_gen_cur, p.pcie_width_cur, p.pcie_gen_max, p.pcie_width_max
            )
        } else if p.node.os_family.eq_ignore_ascii_case("macos") {
            "Apple Metal UMA".to_string()
        } else {
            "n/a".to_string()
        };
        let pwr_str = if p.gpu_power_limit_w > 0 && p.gpu_power_max_w > 0 {
            format!("{}W / {}W max", p.gpu_power_limit_w, p.gpu_power_max_w)
        } else if p.gpu_power_max_w > 0 {
            format!("Max {}W", p.gpu_power_max_w)
        } else if p.node.os_family.eq_ignore_ascii_case("macos") {
            "Apple UMA SoC".to_string()
        } else {
            "n/a".to_string()
        };
        let peer_display = friendly_node_display_name(&p.node.node_id, &p.node.hostname);
        let peer_tune = rustmesh_hw::synthesize_accelerator_tuning(
            &p.node.gpu_model,
            p.node.total_vram_or_uma_mib,
            &p.node.os_family,
        );
        let peer_vram_guard_label = rustmesh_core::vram_guard_label_for_os(
            &p.node.os_family,
            peer_tune.supports_unified_memory_zero_copy,
        );
        let sample_at = std::time::Instant::now();
        let tunnel = p.quic_meter.tunnel_sample(sample_at)
            .filter(|_| is_healthy && p.auth_verified && !p.stale);
        // Legacy node reports use zero for both an idle device and a missing
        // sensor. When live GPU sensors (temperature or power) confirm telemetry
        // is active on the peer, a 0% reading is a real measured idle GPU.
        let gpu_sensor_live = p.gpu_util_pct > 0 || p.gpu_temp_c > 0 || p.gpu_power_w > 0;
        let peer_util = (p.auth_verified
            && !p.stale
            && p.heartbeat_age_s < 5
            && p.gpu_util_pct <= 100
            && gpu_sensor_live)
            .then_some(p.gpu_util_pct);
        topology_nodes.push(json!({
            "node_id": p.node.node_id,
            "display_name": peer_display,
            "role": "peer",
            "hostname": p.node.hostname,
            "os_family": p.node.os_family,
            "arch": p.node.arch,
            "gpu_model": p.node.gpu_model,
            "vram_guard_label": peer_vram_guard_label,
            "remote_addr": p.remote_addr,
            "connection_route": route_str,
            "auth_verified": p.auth_verified,
            "healthy": is_healthy,
            "stale": p.stale,
            "heartbeat_age_s": p.heartbeat_age_s,
            "gpus": p.gpus,
            "last_tunnel_error": p.last_tunnel_error,
            "total_vram_mib": p.node.total_vram_or_uma_mib,
            "usable_vram_mib": p.node.usable_vram_mib,
            "vram_share_pct": if is_healthy { pct(p.node.total_vram_or_uma_mib as f64, total_vram_mib as f64) } else { 0.0 },
            "tflops_share_pct": if is_healthy { pct(p.node.fp16_tflops, total_tflops) } else { 0.0 },
            "bw_share_pct": if is_healthy { pct(p.node.mem_bandwidth_gbps, total_bw_gbps) } else { 0.0 },
            "fp16_tflops": p.node.fp16_tflops,
            "mem_bandwidth_gbps": p.node.mem_bandwidth_gbps,
            "rtt_ms": p.node.rtt_ms,
            "link_gbps": p.node.link_bandwidth_gbps,
            "gpu_temp_c": p.gpu_temp_c,
            "gpu_power_w": p.gpu_power_w,
            "gpu_util_pct": p.gpu_util_pct,
            "gpu_util_pct_observed": peer_util,
            "gpu_sample_scope": "peer heartbeat",
            "warm_models": p.node.warm_models,
            "pcie_link": pcie_str,
            "power_limit": pwr_str,
            "quic_cwnd_bytes": p.quic_cwnd_bytes,
            "quic_lost_packets": p.quic_lost_packets,
            "quic_non_probe_packets": p.quic_non_probe_packets,
            "packet_loss_ratio": p.packet_loss_ratio,
            "quic_rates": p.quic_rates,
            "quic_live_tx_rx_bytes_per_second": p.quic_meter.directional_bytes_per_second(sample_at)
                .filter(|_| is_healthy && p.auth_verified && !p.stale),
            "tunnel_tx_rx_bytes_per_second": tunnel.map(|s| s.0),
            "tunnel_tx_rx_bytes": tunnel.map(|s| s.1),
            "link_sample_interval_ms": tunnel.map(|s| s.2),
            "quic_send_window_bytes": p.quic_send_window_bytes,
            "quic_flow_bytes_per_second": p.quic_flow_bytes_per_second,
            "quic_congestion_events": p.quic_congestion_events,
            "quic_sent_bytes": p.quic_sent_bytes,
            "quic_recv_bytes": p.quic_recv_bytes,
            "rpc_tunnel": p.local_rpc_tunnel_endpoint,
            "openai_tunnel": p.local_openai_tunnel_base_url,
            "turns_served": pturns,
            "active_requests": p.active_requests.max(
                active_counts_by_node.get(&p.node.node_id).copied().unwrap_or(0) as u32
            ),
            "ema_decode_tok_s": (ptps * 10.0).round() / 10.0,
            "prefix_hits": phits,
        }));

        // Per-peer automated bottleneck checks (live incidents vs auto-aging hardware tips)
        if !is_healthy {
            mem_pressure_penalty += 10.0;
            raw_advisories.push((
                format!("live_tunnel_degraded:{}", p.node.node_id),
                "live_incident",
                json!({
                    "node_id": peer_display,
                    "category": "quic_transport",
                    "severity": "BOTTLENECK",
                    "title": format!("Node '{}' tunnel degraded: {}", peer_display, p.last_tunnel_error.as_deref().unwrap_or("unknown")),
                    "action": "Fleet Operator is automatically attempting encrypted QUIC loopback RPC recovery."
                }),
            ));
        }
        if p.node.total_vram_or_uma_mib > 0
            && p.node.usable_vram_mib.saturating_mul(10) < p.node.total_vram_or_uma_mib
        {
            mem_pressure_penalty += 8.0;
        }
        if p.node.link_bandwidth_gbps > 0.0
            && p.node.link_bandwidth_gbps <= 0.15
            && route_str != "tailscale_encrypted_wan"
            && route_str != "wan_public"
        {
            raw_advisories.push((
                format!("live_link_100m:{}", p.node.node_id),
                "live_incident",
                json!({
                    "node_id": peer_display,
                    "category": "network",
                    "severity": "BOTTLENECK",
                    "title": format!("Node '{}' negotiated 100 Mbps legacy Ethernet ({:.2} Gbps)", peer_display, p.node.link_bandwidth_gbps),
                    "action": "Use Cat 5e/6 (1 Gbps+) or 10GbE SFP+ / 25GbE SFP28 DAC for higher-throughput multi-node weight streaming."
                }),
            ));
        } else if p.node.link_bandwidth_gbps > 0.0 && p.node.link_bandwidth_gbps < 2.5 && route_str == "direct_ethernet" {
            raw_advisories.push((
                format!("static_link_1gbe:{}", p.node.node_id),
                "hardware_tip",
                json!({
                    "node_id": peer_display,
                    "category": "network",
                    "severity": "ADVISORY",
                    "title": format!("Node '{}' connected at 1 Gbps ({:.2} ms RTT): full local GPU speed; multi-node splits scale with link bandwidth", peer_display, p.node.rtt_ms),
                    "action": "10GbE SFP+ / 25GbE SFP28 DAC or Thunderbolt 5 RDMA increases raw cross-node weight and activation transfer bandwidth (end-to-end tok/s also depends on GPU compute and protocol overhead)."
                }),
            ));
        }
        let peer_gpu_lc = p.node.gpu_model.to_ascii_lowercase();
        let peer_is_mobile = peer_gpu_lc.contains("laptop")
            || peer_gpu_lc.contains("mobile")
            || peer_gpu_lc.contains("max-q");
        if !peer_is_mobile
            && p.pcie_width_max >= 16
            && p.pcie_width_cur > 0
            && p.pcie_width_cur < p.pcie_width_max
        {
            let is_severe = p.pcie_width_cur <= 4;
            raw_advisories.push((
                format!("static_pcie_lanes:{}:{}", p.node.node_id, p.pcie_width_cur),
                if is_severe { "live_incident" } else { "hardware_tip" },
                json!({
                    "node_id": peer_display,
                    "category": "pcie",
                    "severity": if is_severe { "BOTTLENECK" } else { "ADVISORY" },
                    "title": if is_severe {
                        format!("Node '{}' GPU PCIe lanes severely restricted: x{} vs x{} max", peer_display, p.pcie_width_cur, p.pcie_width_max)
                    } else {
                        format!("Node '{}' static motherboard PCIe x{} bifurcation (shared with CPU M.2 slot; max x{})", peer_display, p.pcie_width_cur, p.pcie_width_max)
                    },
                    "action": "Seat GPU in primary x16 CPU-wired slot or move CPU-shared M.2 NVMe to a chipset slot for full x16 bandwidth."
                }),
            ));
        }
        if p.node.os_family.eq_ignore_ascii_case("windows")
            && p.node.accelerator_vendor.eq_ignore_ascii_case("nvidia")
            && (peer_gpu_lc.contains("rtx 20")
                || peer_gpu_lc.contains("rtx 30")
                || peer_gpu_lc.contains("rtx 40"))
        {
            raw_advisories.push((
                format!("static_win_wddm_peer:{}", p.node.node_id),
                "hardware_tip",
                json!({
                    "node_id": peer_display,
                    "category": "compute",
                    "severity": "ADVISORY",
                    "title": format!("Node '{}' ({}) running Windows WDDM driver ({:.1} TFLOPS)", peer_display, p.node.gpu_model, p.node.fp16_tflops),
                    "action": "Linux nodes unlock lower VRAM overhead and optional open-source Tensor Core throughput extensions."
                }),
            ));
        }
        if p.quic_lost_packets > 25 {
            raw_advisories.push((
                format!("live_quic_loss:{}", p.node.node_id),
                "live_incident",
                json!({
                    "node_id": peer_display,
                    "category": "quic_transport",
                    "severity": "ADVISORY",
                    "title": format!("Peer '{}' observed {} lost QUIC UDP packets ({} congestion events)", peer_display, p.quic_lost_packets, p.quic_congestion_events),
                    "action": "Check Ethernet cable seating, Wi-Fi signal, or Tailscale direct P2P hole-punching (`tailscale status`)."
                }),
            ));
        }
        if p.gpu_temp_c >= 78 {
            mem_pressure_penalty += 5.0;
            raw_advisories.push((
                format!("live_thermal_hot:{}", p.node.node_id),
                "live_incident",
                json!({
                    "node_id": peer_display,
                    "category": "thermal",
                    "severity": "BOTTLENECK",
                    "title": format!("Peer '{}' running hot at {}°C (approaching 83°C throttle)", peer_display, p.gpu_temp_c),
                    "action": "Boost chassis airflow / GPU fan curve; Lyapunov thermal queue is already protecting this node."
                }),
            ));
        }
        if !p.auth_verified {
            raw_advisories.push((
                format!("live_unverified_peer:{}", p.node.node_id),
                "live_incident",
                json!({
                    "node_id": peer_display,
                    "category": "security",
                    "severity": "ADVISORY",
                    "title": format!("Peer '{}' connected with legacy client without mutual ticket presentation", peer_display),
                    "action": "Upgrade peer to enable full mutual Ed25519 ticket verification."
                }),
            ));
        }
    }

    let mem_score: i32 = (base_mem_score - mem_pressure_penalty)
        .round()
        .clamp(0.0, 100.0) as i32;
    let now_s = now_epoch_s();
    let mut bottlenecks: Vec<Value> = Vec::new();
    let mut archived_advisories: Vec<Value> = Vec::new();
    let dismissed_count: usize;
    {
        let mut patrol = st.patrol.lock().unwrap_or_else(|p| p.into_inner());
        for (adv_id, lifecycle, mut item) in raw_advisories {
            let (vis, first_seen) = patrol.classify_advisory_visibility(&adv_id, lifecycle, now_s);
            if let Some(obj) = item.as_object_mut() {
                obj.insert("advisory_id".to_string(), json!(adv_id));
                obj.insert("lifecycle".to_string(), json!(lifecycle));
                obj.insert("visibility".to_string(), json!(vis));
                obj.insert("first_seen_epoch_s".to_string(), json!(first_seen));
                obj.insert(
                    "age_hours".to_string(),
                    json!(((now_s.saturating_sub(first_seen) as f64) / 3600.0 * 10.0).round() / 10.0),
                );
            }
            if vis == "active" {
                bottlenecks.push(item);
            } else {
                archived_advisories.push(item);
            }
        }
        dismissed_count = patrol.advisory_dismissed.len();
    }

    Json(json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "emitted_at_epoch_ms": crate::now_epoch_ms(),
        "cluster_totals": {
            "total_nodes": topology_nodes.len(),
            "healthy_nodes": 1 + healthy_peers.len(),
            "total_vram_mib": total_vram_mib,
            "usable_vram_mib": usable_vram_mib,
            "total_fp16_tflops": (total_tflops * 10.0).round() / 10.0,
            "total_mem_bandwidth_gbps": (total_bw_gbps * 10.0).round() / 10.0,
            "memory_efficiency_score": mem_score.clamp(0, 100),
            "mutual_auth_enforced_for_remote_wan": true,
        },
        "topology_nodes": topology_nodes,
        "bottlenecks": bottlenecks,
        "archived_advisories": archived_advisories,
        "advisory_policy": {
            "live_incidents_auto_clear": true,
            "hardware_tip_age_off_hours": 24,
            "dismissed_count": dismissed_count,
            "archived_count": archived_advisories.len(),
        },
        "scaling_profile": {
            "current_topology": "hub_and_spoke_encrypted_quic_bbr",
            "local_serve_data_parallel_scale": "15-30 heterogeneous nodes (O(1) control overhead, <0.1ms Lyapunov/Preble/Helix routing)",
            "multi_node_pipeline_scale": "2-4 nodes optimal on 1-2.5GbE; 8-16+ nodes with 10/25GbE RoCEv2 RDMA or direct P2P ring",
            "next_scale_upgrades": [
                "P2P BitTorrent-style chunked BLAKE3 shard swarm (eliminates hub NIC fan-out when >4 nodes pull 40GB GGUFs)",
                "Direct Peer-to-Peer Ring Pipeline (Peer1 -> Peer2 -> Peer3 without bouncing activations through hub)",
                "Active-Standby Hub Failover (secondary GPU peer auto-promotes /v1 gateway if Primary Hub reboots)"
            ]
        },
        "checked_at_utc": utc_now(),
    }))
}

