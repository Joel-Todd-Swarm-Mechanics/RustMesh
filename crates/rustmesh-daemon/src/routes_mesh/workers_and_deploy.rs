//! RPC probing, worker spawn/stop, VRAM leases, 6-digit pairing, one-click deploy, and adaptive KV/RPC guards.

use super::engines_and_bootstrap::check_hub_gpu_spawn_guard;
use crate::*;
use rustmesh_core::wan_split_planner::{
    plan_model_split, stage_budget_gib, NodeSplitCandidate, SplitGoal, SplitPolicy, SplitWorkload,
    TrafficAwareSplitPlan, WORKER_VRAM_MARGIN_MIB,
};

fn is_allowed_rpc_probe_endpoint(ep: &str) -> bool {
    let trimmed = ep.trim();
    let Some((host, port_s)) = trimmed.rsplit_once(':') else {
        return false;
    };
    let Ok(port) = port_s.parse::<u16>() else {
        return false;
    };
    if port == 0 {
        return false;
    }
    let clean_host = host.trim_start_matches('[').trim_end_matches(']');
    if clean_host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match clean_host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(v4)) => {
            v4.is_loopback() || v4.is_private() || v4.is_link_local() || is_tailscale_cgnat_ip(v4)
        }
        Ok(std::net::IpAddr::V6(v6)) => {
            let seg0 = v6.segments()[0];
            v6.is_loopback() || (seg0 & 0xfe00) == 0xfc00 || (seg0 & 0xffc0) == 0xfe80
        }
        Err(_) => false,
    }
}

pub(crate) async fn rpc_probe_handler(Json(payload): Json<Value>) -> impl IntoResponse {
    let peers: Vec<String> = payload
        .get("peers")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::trim))
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    if peers.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Provide a non-empty 'peers' array of host:port endpoints (e.g. ['127.0.0.1:50052']).",
            })),
        );
    }
    if peers.len() > 16 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "TOO_MANY_RPC_PROBE_TARGETS: maximum 16 endpoints per probe request.",
            })),
        );
    }
    if let Some(bad) = peers.iter().find(|p| !is_allowed_rpc_probe_endpoint(p)) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "ok": false,
                "error": format!("FORBIDDEN_RPC_PROBE_TARGET: '{bad}' is outside loopback/private/Tailscale mesh IP space."),
            })),
        );
    }
    let timeout_ms = payload
        .get("timeout_ms")
        .and_then(Value::as_u64)
        .unwrap_or(1_500)
        .clamp(100, 5_000);
    let results = tokio::task::spawn_blocking(move || probe_rpc_peers(&peers, timeout_ms))
        .await
        .unwrap_or_default();
    let all_reachable = results.iter().all(|r| r.reachable);
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "all_reachable": all_reachable,
            "peers": results,
            "checked_at_utc": utc_now(),
        })),
    )
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
pub(crate) struct SplitPlanRequest {
    #[serde(default)]
    pub split_workload: SplitWorkload,
    #[serde(default, alias = "model")]
    pub model_path: Option<String>,
    #[serde(default)]
    pub model_size_gib: Option<f64>,
    #[serde(default)]
    pub context_tokens: Option<u32>,
    #[serde(default)]
    pub parallel_slots: Option<u32>,
    #[serde(default)]
    pub kv_bits: Option<u32>,
    #[serde(default)]
    pub split_policy: Option<String>,
}

/// Builds live traffic-aware split candidates from the Primary Hub's current telemetry/yield state
/// and every connected peer in `st.mesh_hub.registry.list_peers()`.
pub(crate) fn build_live_split_candidates(
    st: &DaemonState,
) -> Vec<rustmesh_core::wan_split_planner::NodeSplitCandidate> {
    let tel = st.telemetry_rx.borrow().clone();
    let hub_yielded = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
    let local_active_requests = st
        .engine
        .lock()
        .map(|e| e.ordered_chaos.active_in_flight as u32)
        .unwrap_or(0);
    let enrolled_peers = st.mesh_hub.registry.list_peers();
    let hub_id = st.mesh_hub.identity.node_id.clone();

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
                let is_apple = peer.node.accelerator_vendor.eq_ignore_ascii_case("apple")
                    || rustmesh_hw::is_apple_silicon_label(
                        &peer.node.gpu_model,
                        &peer.node.os_family,
                    );
                let peer_trip = if is_apple {
                    rustmesh_core::vendor_thermal_guard_ceiling_c(
                        &peer.node.accelerator_vendor,
                        &peer.node.gpu_model,
                        &peer.node.os_family,
                    )
                    .max(th.thermal_auto_yield_c)
                } else {
                    th.thermal_auto_yield_c
                };
                let peer_res = peer_trip.saturating_sub(6).max(th.thermal_resume_c);
                if p.update_thermal_hysteresis_latch(
                    &peer.node.node_id,
                    peer.gpu_temp_c,
                    peer_trip,
                    peer_res,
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

    let mut candidates = Vec::with_capacity(enrolled_peers.len() + 1);

    let local_node = local_workstation_mesh_node(&hub_id, &tel);
    let hub_display =
        rustmesh_core::friendly_node_display_name(&local_node.node_id, &local_node.hostname);
    let hub_safe_mib = if hub_yielded {
        0
    } else {
        tel.wddm_safe_allocatable_mib.min(tel.free_vram_mib)
    };
    let hub_healthy = !hub_yielded
        && !hub_thermal_latched
        && !tel.thermal_throttling
        && (tel.gpu_temp_c == 0 || tel.gpu_temp_c < op_thresh.thermal_auto_yield_c);

    let hub = NodeSplitCandidate {
        node_id: local_node.node_id,
        display_name: hub_display,
        is_hub: true,
        os_family: local_node.os_family,
        gpu_model: local_node.gpu_model,
        remote_addr: st.configured_http_bind.clone(),
        connection_route: "local_hub".to_string(),
        rpc_endpoint: None,
        safe_vram_gib: (hub_safe_mib as f64) / 1024.0,
        total_vram_gib: (tel.total_vram_mib as f64) / 1024.0,
        mem_bandwidth_gbps: local_node.mem_bandwidth_gbps,
        fp16_tflops: local_node.fp16_tflops,
        rtt_ms: 0.0,
        link_bandwidth_gbps: local_node.link_bandwidth_gbps,
        quic_rates: Default::default(),
        packet_loss_ratio: None,
        gpu_temp_c: tel.gpu_temp_c,
        gpu_util_pct: tel.gpu_util_pct.min(100) as u32,
        active_requests: local_active_requests,
        healthy: hub_healthy,
        stale: tel.sampled_at_epoch_ms == 0
            || crate::now_epoch_ms().saturating_sub(tel.sampled_at_epoch_ms) >= 12_000,
        has_tunnel_error: false,
    };
    if tel.local_gpus.len() < 2 || hub_yielded {
        candidates.push(hub);
    } else {
        // Keep physical device order. Sorting local cards by performance changes
        // the meaning of every tensor-split weight passed to the engine.
        let mut cards = tel.local_gpus.iter().collect::<Vec<_>>();
        cards.sort_by_key(|g| g.index);
        for card in cards {
            let class =
                rustmesh_hw::classify_accelerator(&card.name, card.total_vram_mib, &hub.os_family);
            let perf = rustmesh_hw::estimate_hardware_performance(
                class,
                &card.name,
                card.total_vram_mib,
                &hub.os_family,
            );
            let safe = card.wddm_safe_mib.min(card.free_vram_mib);
            candidates.push(NodeSplitCandidate {
                node_id: format!("{}-gpu{}", hub.node_id, card.index),
                display_name: format!("{} GPU {}", hub.display_name, card.index),
                gpu_model: card.name.clone(),
                safe_vram_gib: safe as f64 / 1024.0,
                total_vram_gib: card.total_vram_mib as f64 / 1024.0,
                mem_bandwidth_gbps: perf.mem_bandwidth_gbps,
                fp16_tflops: perf.fp16_tflops,
                gpu_temp_c: card.temperature_c,
                gpu_util_pct: card.utilization_gpu_pct,
                healthy: hub_healthy
                    && !card.thermal_throttling
                    && card.temperature_c < op_thresh.thermal_auto_yield_c,
                ..hub.clone()
            });
        }
    }

    let occupied = st
        .supervisor
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .occupied_rpc_endpoints();
    append_peer_candidates(
        &mut candidates,
        enrolled_peers,
        &occupied,
        &latched_peers,
        op_thresh.thermal_auto_yield_c,
    );
    candidates
}

fn append_peer_candidates(
    candidates: &mut Vec<NodeSplitCandidate>,
    peers: Vec<rustmesh_net::ConnectedPeerRecord>,
    occupied: &std::collections::BTreeSet<String>,
    latched_peers: &std::collections::BTreeSet<String>,
    thermal_limit: u32,
) {
    for peer in peers {
        let display_name =
            rustmesh_core::friendly_node_display_name(&peer.node.node_id, &peer.node.hostname);
        let (mem_bandwidth_gbps, fp16_tflops) =
            if peer.node.mem_bandwidth_gbps > 0.0 && peer.node.fp16_tflops > 0.0 {
                (peer.node.mem_bandwidth_gbps, peer.node.fp16_tflops)
            } else {
                let cls = rustmesh_hw::classify_accelerator(
                    &peer.node.gpu_model,
                    peer.node.total_vram_or_uma_mib,
                    &peer.node.os_family,
                );
                let est = rustmesh_hw::estimate_hardware_performance(
                    cls,
                    &peer.node.gpu_model,
                    peer.node.total_vram_or_uma_mib,
                    &peer.node.os_family,
                );
                (
                    if peer.node.mem_bandwidth_gbps > 0.0 {
                        peer.node.mem_bandwidth_gbps
                    } else {
                        est.mem_bandwidth_gbps
                    },
                    if peer.node.fp16_tflops > 0.0 {
                        peer.node.fp16_tflops
                    } else {
                        est.fp16_tflops
                    },
                )
            };
        let stale = peer.stale || peer.heartbeat_age_s >= rustmesh_core::PEER_HEARTBEAT_STALE_SECS;
        let has_tunnel_error = peer.last_rpc_tunnel_error.is_some()
            || (peer.last_tunnel_error.is_some() && peer.last_http_tunnel_error.is_none());
        let is_apple = peer.node.accelerator_vendor.eq_ignore_ascii_case("apple")
            || rustmesh_hw::is_apple_silicon_label(&peer.node.gpu_model, &peer.node.os_family);
        let peer_ceiling = if is_apple {
            rustmesh_core::vendor_thermal_guard_ceiling_c(
                &peer.node.accelerator_vendor,
                &peer.node.gpu_model,
                &peer.node.os_family,
            )
            .max(thermal_limit)
        } else {
            thermal_limit
        };
        let healthy = peer.auth_verified
            && !latched_peers.contains(&peer.node.node_id)
            && (peer.gpu_temp_c == 0 || peer.gpu_temp_c < peer_ceiling);
        let connection_route = if !peer.connection_route.trim().is_empty() {
            peer.connection_route.clone()
        } else {
            match peer.node.interconnect {
                InterconnectTier::WifiOrWanOverlay => "wan_overlay".to_string(),
                InterconnectTier::Thunderbolt5RdmaJaccl
                | InterconnectTier::WiredLan10GbE
                | InterconnectTier::WiredLan2_5GbE => "direct_lan".to_string(),
                _ => "home_lan".to_string(),
            }
        };

        // Until the engine enumerates the selected device, use the most
        // conservative physical-card allowance rather than aggregate VRAM.
        let safe_mib = peer
            .gpus
            .iter()
            .map(|gpu| {
                gpu.free_vram_mib
                    .min(gpu.wddm_safe_mib)
                    .min(gpu.total_vram_mib)
            })
            .min()
            .unwrap_or(0)
            .min(peer.node.usable_vram_mib);
        let cards_healthy = peer.gpus.iter().all(|gpu| {
            !gpu.thermal_throttling && (gpu.temperature_c == 0 || gpu.temperature_c < peer_ceiling)
        });
        candidates.push(NodeSplitCandidate {
            node_id: peer.node.node_id,
            display_name,
            is_hub: false,
            os_family: peer.node.os_family,
            gpu_model: peer.node.gpu_model,
            remote_addr: peer.remote_addr,
            connection_route,
            // A multi-GPU endpoint contributes one conservatively budgeted
            // device. Its actual RPC name is enumerated and pinned pre-launch.
            rpc_endpoint: peer.local_rpc_tunnel_endpoint.filter(|endpoint| {
                !peer.gpus.is_empty() && !occupied.contains(&endpoint.trim().to_ascii_lowercase())
            }),
            safe_vram_gib: safe_mib as f64 / 1024.0,
            total_vram_gib: (peer.node.total_vram_or_uma_mib as f64) / 1024.0,
            mem_bandwidth_gbps,
            fp16_tflops,
            rtt_ms: peer.node.rtt_ms,
            link_bandwidth_gbps: peer.node.link_bandwidth_gbps,
            quic_rates: peer.quic_rates,
            packet_loss_ratio: peer.packet_loss_ratio,
            gpu_temp_c: peer.gpu_temp_c,
            gpu_util_pct: peer.gpu_util_pct.min(100),
            active_requests: peer.active_requests,
            healthy: healthy && cards_healthy,
            stale,
            has_tunnel_error,
        });
    }
}

fn resolve_split_model(model: &str) -> (std::path::PathBuf, u64) {
    let path = std::path::PathBuf::from(
        process_supervisor::resolve_gguf_model_path(model).unwrap_or_else(|_| model.to_owned()),
    );
    let bytes = rustmesh_core::total_gguf_model_bytes(&path);
    (path, bytes)
}

pub(super) async fn compute_file_split(
    model: String,
    candidates: Vec<NodeSplitCandidate>,
    policy: SplitPolicy,
    work: SplitWorkload,
) -> Result<TrafficAwareSplitPlan, String> {
    tokio::task::spawn_blocking(move || {
        let (path, bytes) = resolve_split_model(&model);
        let size = bytes as f64 / 1_073_741_824.0;
        let mut plan = plan_model_split(&candidates, &path, size, policy, &work);
        let free_gib = rustmesh_core::wan_split_planner::cpu_budget_mib(
            rustmesh_hw::detect_host_free_ram_mib(),
            rustmesh_hw::detect_host_total_ram_mib(),
        ) as f64
            / 1024.0;
        plan.check_host_memory(free_gib);

        // Prefer full offload. Once the CPU is unavoidable, compare a
        // second feasible suffix before paying for WAN RPC on every token.
        // Explicit pool membership and throughput goals keep their solver.
        if plan.ok
            && plan.uses_wan_peers
            && plan.host_ram_spill_gib > 0.0
            && policy == SplitPolicy::AutoTrafficAware
            && !work.cooperative
            && matches!(work.goal, SplitGoal::Auto | SplitGoal::Interactive)
        {
            let mut near = plan_model_split(&candidates, &path, size, SplitPolicy::LanOnly, &work);
            near.check_host_memory(free_gib);
            if near.ok && !near.uses_wan_peers && split_still_fits(&near, &candidates) {
                near.policy = policy;
                near.rationale.push_str(
                    " CPU layers are required. The host budget allows a route without WAN calls.",
                );
                return near;
            }
        }
        plan
    })
    .await
    .map_err(|_| "Model layout worker failed".to_string())
}

impl SplitPlanRequest {
    pub(super) fn settings(&self) -> (SplitPolicy, SplitWorkload) {
        let mut work = self.split_workload.clone();
        work.context_tokens = self.context_tokens.unwrap_or(work.context_tokens);
        work.parallel_slots = self.parallel_slots.unwrap_or(work.parallel_slots);
        work.kv_bits = self.kv_bits.unwrap_or(work.kv_bits);
        work.normalise();
        let policy = SplitPolicy::from_str_lossy(self.split_policy.as_deref().unwrap_or_default());
        (policy, work)
    }
}

pub(super) fn local_only_header(headers: &HeaderMap) -> bool {
    crate::is_local_only_requested(headers)
}

pub(crate) async fn plan_split_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(req): Json<SplitPlanRequest>,
) -> impl IntoResponse {
    let (policy, work) = req.settings();
    let mut candidates = build_live_split_candidates(&st);
    if local_only_header(&headers) {
        candidates.retain(|c| !rustmesh_core::wan_split_planner::is_wan_candidate(c));
    }
    if let Some(model) = req.model_path.filter(|s| !s.trim().is_empty()) {
        return match compute_file_split(model, candidates, policy, work).await {
            Ok(plan) => (
                StatusCode::OK,
                Json(json!({"ok":plan.ok, "plan":plan, "checked_at_utc":utc_now()})),
            ),
            Err(error) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok":false,"error":error})),
            ),
        };
    }
    let Some(size) = req.model_size_gib.filter(|s| s.is_finite() && *s > 0.0) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok":false, "error":"Provide a local model_path or positive model_size_gib."
            })),
        );
    };
    let reserve = rustmesh_core::wan_split_planner::estimate_kv_and_graph_overhead_gib(
        size,
        work.context_tokens,
        work.parallel_slots,
        work.kv_bits,
    );
    let plan = rustmesh_core::wan_split_planner::plan_traffic_aware_split(
        &candidates,
        size,
        reserve,
        policy,
    );
    (
        StatusCode::OK,
        Json(json!({"ok":plan.ok, "estimate_only":true, "plan":plan, "checked_at_utc":utc_now()})),
    )
}

fn find_matching_draft_sidecar_in_watched_dirs(
    st: &DaemonState,
    model_hint: &str,
) -> Option<String> {
    let resolved = process_supervisor::resolve_gguf_model_path(model_hint)
        .ok()
        .unwrap_or_else(|| model_hint.trim().to_string());
    let target_name = rustmesh_core::cross_os_file_name(&resolved);
    if target_name.is_empty() {
        return None;
    }
    let mp = std::path::Path::new(&resolved);
    if let Some(parent) = mp.parent().filter(|p| p.is_dir()) {
        let sibs: Vec<String> = std::fs::read_dir(parent)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .collect();
        if let Some(matched) = rustmesh_core::auto_match_dflash2_drafter(target_name, &sibs) {
            return Some(parent.join(matched).display().to_string());
        }
    }
    let discovered = crate::v2_features::discover_local_gguf_files(st);
    let names: Vec<String> = discovered.iter().map(|(n, _, _)| n.clone()).collect();
    let matched_name = rustmesh_core::auto_match_dflash2_drafter(target_name, &names)?;
    discovered
        .into_iter()
        .find(|(n, _, _)| n == &matched_name)
        .map(|(_, path, _)| path.display().to_string())
}

fn split_still_fits(plan: &TrafficAwareSplitPlan, live: &[NodeSplitCandidate]) -> bool {
    if plan.layout.as_ref().is_none_or(|l| {
        (l.input_host_gib + plan.host_ram_spill_gib) * 1024.0
            > rustmesh_hw::detect_host_free_ram_mib() as f64
    }) {
        return false;
    }
    let mut hubs = plan.stages.iter().filter(|s| s.is_hub).peekable();
    if hubs.peek().is_some()
        && !hubs
            .map(|s| &s.node_id)
            .eq(live.iter().filter(|c| c.is_hub).map(|c| &c.node_id))
    {
        return false;
    }
    let mut pooled_gib = 0.0;
    for s in &plan.stages {
        let Some(current) = live.iter().find(|c| {
            c.is_hub == s.is_hub
                && c.node_id == s.node_id
                && c.healthy
                && !c.stale
                && !c.has_tunnel_error
                && c.rpc_endpoint.as_deref().map(str::trim) == s.rpc_endpoint.as_deref()
                && c.safe_vram_gib.is_finite()
                && stage_budget_gib(c.safe_vram_gib, plan.stages.len() == 1) >= s.assigned_gib
        }) else {
            return false;
        };
        pooled_gib += current.safe_vram_gib;
    }
    let required = (plan.required_vram_gib * 1024.0).ceil() as u64;
    !plan.stages.is_empty()
        && (pooled_gib * 1024.0) as u64 >= required.saturating_add(WORKER_VRAM_MARGIN_MIB)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpawnOrigin {
    Operator,
    Chat { allow_hub: bool },
}

pub(crate) struct WorkerLaunch {
    pub(crate) summary: process_supervisor::ManagedWorkerSummary,
    launch: process_supervisor::BuiltLaunchCommand,
    computed_split_plan: Option<TrafficAwareSplitPlan>,
    ready_timeout: u64,
    free_mib: u64,
    wan_amortization_active: bool,
}

// Admission and pre-launch validation use the same rules. A loopback
// tunnel alone does not establish the peer's identity, build or privacy.
fn spawn_candidates(
    st: &DaemonState,
    origin: SpawnOrigin,
    local_only: bool,
    remote_only: bool,
    build: Option<u64>,
) -> Vec<NodeSplitCandidate> {
    let mut candidates = build_live_split_candidates(st);
    let peers = st.mesh_hub.registry.list_peers();
    let chat = origin != SpawnOrigin::Operator;
    let hub_reserved = chat && {
        let tel = st.telemetry_rx.borrow().clone();
        // Settled residents already reduce free and WDDM-safe memory.
        // Pending loads and active generation can still grow before the next sample.
        tel.external_heavy_load
            || tel.wddm_spill_risk
            || st.supervisor.lock().map_or(true, |mut sup| {
                sup.list_workers().iter().any(|w| {
                    w.alive
                        && w.uses_local_hub_gpu
                        && (!w.ready
                            || w.live_requests_running != Some(0)
                            || w.live_requests_waiting != Some(0))
                })
            })
    };
    if remote_only || hub_reserved || matches!(origin, SpawnOrigin::Chat { allow_hub: false }) {
        candidates.retain(|c| !c.is_hub);
    }
    let in_use = if chat {
        let Ok(w) = st.workloads.lock() else {
            return Vec::new();
        };
        w.in_flight
            .values()
            .map(|r| r.routed_node.clone())
            .collect()
    } else {
        std::collections::HashSet::new()
    };
    filter_spawn_peers(&mut candidates, &peers, &in_use, chat, local_only, build);
    candidates
}

fn filter_spawn_peers(
    candidates: &mut Vec<NodeSplitCandidate>,
    peers: &[rustmesh_net::ConnectedPeerRecord],
    in_use: &std::collections::HashSet<String>,
    chat: bool,
    local_only: bool,
    build: Option<u64>,
) {
    candidates.retain(|c| {
        if c.is_hub {
            return true;
        }
        let Some(ep) = c.rpc_endpoint.as_deref() else {
            return false;
        };
        let Some(peer) = peers.iter().find(|p| {
            p.node.node_id == c.node_id && p.local_rpc_tunnel_endpoint.as_deref() == Some(ep)
        }) else {
            return false;
        };
        peer.auth_verified
            && !peer.stale
            && peer.last_rpc_tunnel_error.is_none()
            && (!local_only
                || (!rustmesh_core::wan_split_planner::is_wan_candidate(c)
                    && crate::routes_inference::peer_allowed_for_privacy(peer, true)))
            && (!chat
                || (build.is_some()
                    && peer.llama_cpp_build.is_some()
                    && peer.active_requests == 0
                    && c.active_requests == 0
                    && peer.node.warm_models.is_empty()
                    && peer.local_openai_tunnel_base_url.is_none()
                    && !in_use.contains(&c.node_id)))
            && check_rpc_peer_build_parity(build, &peer.node.hostname, peer.llama_cpp_build).is_ok()
    });
}

#[derive(Debug)]
pub(crate) struct ListedRpcDevice {
    pub name: String,
    pub description: String,
    pub total_mib: u64,
    pub free_mib: u64,
}

#[cfg(any(windows, test))]
pub(crate) fn parse_rpc_device_list(
    output: &str,
    endpoints: &[String],
) -> Result<Vec<ListedRpcDevice>, String> {
    let (_, rows) = output
        .split_once("Available devices:")
        .ok_or("Missing engine device list")?;
    let mut devices = Vec::new();
    let mut names = std::collections::HashSet::new();
    for line in rows.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let Some((name, rest)) = line.split_once(':') else {
            continue;
        };
        let Some((description, memory)) = rest.trim().rsplit_once(" (") else {
            if name.starts_with("RPC") {
                return Err("Invalid RPC device row".into());
            }
            continue;
        };
        let Some((total, free)) = memory
            .strip_suffix(" MiB free)")
            .and_then(|m| m.split_once(" MiB, "))
        else {
            return Err("Invalid engine device memory row".into());
        };
        let total_mib = total
            .parse::<u64>()
            .map_err(|_| "Invalid total device memory")?;
        let free_mib = free
            .parse::<u64>()
            .map_err(|_| "Invalid free device memory")?;
        if total_mib == 0 || free_mib > total_mib || !names.insert(name.to_owned()) {
            return Err("Invalid or duplicate engine device".into());
        }
        if let Some(index) = name.strip_prefix("RPC") {
            if index.is_empty()
                || !index.bytes().all(|n| n.is_ascii_digit())
                || !endpoints.iter().any(|ep| ep == description)
            {
                return Err("Engine returned an unexpected RPC device".into());
            }
        }
        devices.push(ListedRpcDevice {
            name: name.into(),
            description: description.into(),
            total_mib,
            free_mib,
        });
    }
    if endpoints.iter().any(|ep| {
        !devices
            .iter()
            .any(|d| d.name.starts_with("RPC") && &d.description == ep)
    }) {
        return Err("Engine omitted a requested RPC endpoint".into());
    }
    Ok(devices)
}

async fn enumerate_rpc_devices(
    st: &DaemonState,
    endpoints: &[String],
) -> Result<Vec<ListedRpcDevice>, String> {
    // The current Unix engine loads unconditional system config before CLI
    // options. Do not risk registering out-of-scope RPC peers during a probe.
    #[cfg(not(windows))]
    {
        let _ = (st, endpoints);
        Err("Isolated RPC enumeration is unavailable on this host".into())
    }
    #[cfg(windows)]
    {
        let guard = RealProcessSupervisor::reserve_rpc_probe(&st.supervisor, endpoints)?;
        let binary = tokio::task::spawn_blocking(|| {
            process_supervisor::resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server")
        })
        .await
        .ok()
        .flatten()
        .ok_or("llama-server unavailable for RPC enumeration")?;
        let endpoints = endpoints.to_vec();
        // This task retains both the child and reservation through cancellation
        // of the caller. The bounded child is reaped before releasing custody.
        tokio::spawn(async move {
            use std::os::windows::process::CommandExt;
            use tokio::io::AsyncReadExt;
            let _guard = guard;
            let mut command = std::process::Command::new(&binary);
            command
                .args(["--rpc", &endpoints.join(","), "--list-devices"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .creation_flags(0x0800_0000);
            // Upstream auto-loads system/user engine config before CLI. A
            // command-only environment prevents unrequested RPC registration.
            command
                .env_remove("APPDATA")
                .env_remove("PROGRAMDATA")
                .env_remove("GGML_RPC_SERVERS");
            for (key, _) in
                std::env::vars_os().filter(|(k, _)| k.to_string_lossy().starts_with("LLAMA_ARG_"))
            {
                command.env_remove(key);
            }
            // Match the worker's real device-order environment, including
            // vendor tuning that selects PCI bus order for CUDA devices.
            let hardware = rustmesh_hw::detect_best_local_accelerator();
            let tuning = rustmesh_hw::synthesize_accelerator_tuning(
                &hardware.0,
                hardware.1,
                std::env::consts::OS,
            );
            for (key, value) in &tuning.env_vars {
                command.env(key, value);
            }
            command.env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0");
            if let Some(parent) = std::path::Path::new(&binary).parent() {
                command.current_dir(parent);
                rustmesh_core::apply_engine_shared_lib_env(&mut command, parent);
            }
            let mut child = tokio::process::Command::from(command)
                .kill_on_drop(true)
                .spawn()
                .map_err(|_| "RPC device enumeration failed to start")?;
            let stdout = child.stdout.take().ok_or("Missing engine stdout")?;
            let stderr = child.stderr.take().ok_or("Missing engine stderr")?;
            let out = tokio::spawn(async move {
                let mut bytes = Vec::new();
                stdout
                    .take(65_537)
                    .read_to_end(&mut bytes)
                    .await
                    .map(|_| bytes)
            });
            let err = tokio::spawn(async move {
                let mut bytes = Vec::new();
                stderr
                    .take(65_537)
                    .read_to_end(&mut bytes)
                    .await
                    .map(|_| bytes)
            });
            let status = match tokio::time::timeout(Duration::from_secs(12), child.wait()).await {
                Ok(Ok(status)) => Ok(status),
                Ok(Err(_)) => {
                    let _ = child.kill().await;
                    Err("RPC enumeration wait failed")
                }
                Err(_) => {
                    let _ = child.kill().await;
                    Err("RPC enumeration timed out")
                }
            };
            let out = out
                .await
                .map_err(|_| "RPC stdout reader failed")?
                .map_err(|_| "RPC stdout read failed")?;
            let err = err
                .await
                .map_err(|_| "RPC stderr reader failed")?
                .map_err(|_| "RPC stderr read failed")?;
            if !status?.success() || out.len() > 65_536 || err.len() > 65_536 {
                return Err("RPC enumeration failed or exceeded its output limit".into());
            }
            let output = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out),
                String::from_utf8_lossy(&err)
            );
            parse_rpc_device_list(&output, &endpoints)
        })
        .await
        .map_err(|_| "RPC enumeration task failed".to_owned())?
    }
}

async fn pin_multigpu_rpc_devices(
    st: &DaemonState,
    req: &mut SpawnWorkerRequest,
    plan: &TrafficAwareSplitPlan,
) -> Result<(), String> {
    let peers = st.mesh_hub.registry.list_peers();
    if !plan.rpc_peers_ordered.iter().any(|ep| {
        peers
            .iter()
            .any(|p| p.local_rpc_tunnel_endpoint.as_deref() == Some(ep) && p.gpus.len() > 1)
    }) {
        return Ok(());
    }
    let devices = enumerate_rpc_devices(st, &plan.rpc_peers_ordered).await?;
    let mut selected = Vec::new();
    for stage in plan.stages.iter().filter(|s| !s.is_hub) {
        let endpoint = stage
            .rpc_endpoint
            .as_deref()
            .ok_or("Missing planned RPC endpoint")?;
        let peer = peers
            .iter()
            .find(|p| {
                p.node.node_id == stage.node_id
                    && p.local_rpc_tunnel_endpoint.as_deref() == Some(endpoint)
            })
            .ok_or("RPC session changed")?;
        let cards = devices
            .iter()
            .filter(|d| d.name.starts_with("RPC") && d.description == endpoint)
            .collect::<Vec<_>>();
        let first = cards.first().ok_or("RPC device missing")?;
        let safe = peer
            .gpus
            .iter()
            .map(|g| g.free_vram_mib.min(g.wddm_safe_mib))
            .min()
            .unwrap_or(0)
            .min(first.free_mib)
            .min(first.total_mib)
            .min(peer.node.usable_vram_mib);
        if cards.len() != peer.gpus.len()
            || !peer
                .gpus
                .iter()
                .any(|g| g.total_vram_mib == first.total_mib)
            || stage.assigned_gib > stage_budget_gib(safe as f64 / 1024.0, plan.stages.len() == 1)
        {
            return Err("RPC physical inventory or free memory changed".into());
        }
        selected.push(first.name.clone());
    }
    let local = devices
        .iter()
        .filter(|d| !d.name.starts_with("RPC"))
        .collect::<Vec<_>>();
    let hubs = plan.stages.iter().filter(|s| s.is_hub).collect::<Vec<_>>();
    if !hubs.is_empty() {
        let tel = st.telemetry_rx.borrow().clone();
        let mut cards = tel.local_gpus.iter().collect::<Vec<_>>();
        cards.sort_by_key(|g| g.index);
        if local.len() != hubs.len()
            || cards.len() != local.len()
            || cards
                .iter()
                .zip(&local)
                .any(|(g, d)| g.name != d.description || g.total_vram_mib != d.total_mib)
            || hubs.iter().zip(&local).any(|(s, d)| {
                // Equal model names and capacities do not distinguish two
                // physical cards. Honour the smallest matching OS allowance.
                let safe = cards
                    .iter()
                    .filter(|g| g.name == d.description && g.total_vram_mib == d.total_mib)
                    .map(|g| g.free_vram_mib.min(g.wddm_safe_mib))
                    .min()
                    .unwrap_or(0)
                    .min(d.free_mib);
                s.assigned_gib > stage_budget_gib(safe as f64 / 1024.0, false)
            })
            || [
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "GGML_VK_VISIBLE_DEVICES",
            ]
            .iter()
            .any(|key| std::env::var_os(key).is_some())
        {
            return Err(
                "Cannot validate local physical device order for a multi-GPU RPC peer".into(),
            );
        }
        selected.extend(local.into_iter().map(|d| d.name.clone()));
    }
    req.device = Some(selected.join(","));
    Ok(())
}

fn apply_wan_batches(
    req: &mut SpawnWorkerRequest,
    plan: &mut TrafficAwareSplitPlan,
    requested_chunk: Option<u32>,
) {
    req.wan_amortize = Some(true);
    let chunk = requested_chunk
        .unwrap_or(plan.wan_amortization.recommended_ubatch_size)
        .clamp(128, 2048);
    req.chunked_prefill_tokens = Some(chunk);
    plan.wan_amortization.recommended_ubatch_size = chunk;
    plan.wan_amortization.recommended_batch_size = 1024.max(chunk);
}
/// Verify the installed engine, including local builds without an upstream
/// version number. A replacement at the same path invalidates the result.
async fn supports_expert_cache() -> bool {
    type Stamp = (std::path::PathBuf, u64, std::time::SystemTime);
    static SUPPORT: tokio::sync::Mutex<Option<(Stamp, bool)>> = tokio::sync::Mutex::const_new(None);
    let Some(path) = tokio::task::spawn_blocking(|| {
        process_supervisor::resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server")
    })
    .await
    .ok()
    .flatten() else {
        return false;
    };
    let Ok(path) = tokio::fs::canonicalize(path).await else {
        return false;
    };
    let Ok(meta) = tokio::fs::metadata(&path).await else {
        return false;
    };
    let Ok(modified) = meta.modified() else {
        return false;
    };
    let stamp = (path, meta.len(), modified);
    let mut cached = SUPPORT.lock().await;
    if let Some((known, enabled)) = &*cached {
        if *known == stamp {
            return *enabled;
        }
    }
    let mut command = std::process::Command::new(&stamp.0);
    command.arg("--help").stdin(std::process::Stdio::null());
    if let Some(parent) = stamp.0.parent() {
        command.current_dir(parent);
        rustmesh_core::apply_engine_shared_lib_env(&mut command, parent);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let mut command = tokio::process::Command::from(command);
    let Ok(Ok(output)) = tokio::time::timeout(
        std::time::Duration::from_secs(12),
        command.kill_on_drop(true).output(),
    )
    .await
    else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let help = String::from_utf8_lossy(&output.stdout);
    let enabled = ["--cpu-moe", "--moe-cache-mib"].iter().all(|flag| {
        help.split_ascii_whitespace()
            .any(|item| item.trim_end_matches(',') == *flag)
    });
    *cached = Some((stamp, enabled));
    enabled
}

/// Latency-sensitive automatic chat may keep the dense path on the hub
/// and cache routed experts. Only consider this when the normal route
/// needs host blocks, WAN calls or cannot fit. Never override an explicit
/// split, required peer, selected sidecar, or a zero host allowance.
async fn cached_expert_alternative(
    model: &str,
    hubs: Vec<NodeSplitCandidate>,
    plan: &TrafficAwareSplitPlan,
    work: &SplitWorkload,
) -> Option<(TrafficAwareSplitPlan, SplitWorkload)> {
    let layout = plan.layout.as_ref()?;
    if hubs.len() != 1
        || layout.experts_used == 0
        || layout.experts_used >= layout.experts
        || work.max_host_layer_bytes == 0
        || work.cooperative
        || work.load_mtp
        || work.extra_device_bytes != 0
        || work.cpu_moe
        || work.n_cpu_moe > 0
        || work.moe_cache_mib != 0
        || plan.policy == SplitPolicy::IncludeWanPool
        || !matches!(work.goal, SplitGoal::Auto | SplitGoal::Interactive)
        || (plan.ok && layout.host_layers == 0 && !plan.uses_wan_peers)
        || rustmesh_hw::is_apple_silicon_label(&hubs[0].gpu_model, &hubs[0].os_family)
    {
        return None;
    }
    let mut trial = work.clone();
    trial.cpu_moe = true;
    let dense = compute_file_split(model.to_owned(), hubs.clone(), plan.policy, trial.clone())
        .await
        .ok()?;
    let measured = dense.layout.as_ref()?;
    if !dense.ok || measured.host_layers != 0 || measured.host_expert_gib <= 0.0 {
        return None;
    }
    let available = stage_budget_gib(hubs[0].safe_vram_gib, true) - dense.required_vram_gib;
    // Avoid thrashing if even one active set of expert slices cannot fit.
    let working_set =
        measured.host_expert_gib * measured.experts_used as f64 / measured.experts as f64;
    if available < working_set || !supports_expert_cache().await {
        return None;
    }
    trial.moe_cache_mib = (available.min(measured.host_expert_gib) * 1024.0).floor() as u32;
    if trial.moe_cache_mib == 0 {
        return None;
    }
    let mut chosen = compute_file_split(model.to_owned(), hubs, plan.policy, trial.clone())
        .await
        .ok()?;
    if !chosen.ok || chosen.layout.as_ref()?.host_layers != 0 {
        return None;
    }
    chosen.rationale.push_str(" Interactive chat keeps the dense layers on the hub and caches routed experts within the remaining device budget.");
    Some((chosen, trial))
}

// The operator's RPC request is an explicit requirement. An ordinary chat
// can instead use the existing CPU-only launcher if the entire model fits
// within both the user's layer allowance and the current host RAM budget.
async fn fit_chat_on_host(
    req: &mut SpawnWorkerRequest,
    plan: &TrafficAwareSplitPlan,
    work: &SplitWorkload,
    origin: SpawnOrigin,
) -> bool {
    use rustmesh_core::wan_split_planner::{cpu_budget_mib, plan_cpu_placement};
    if origin == SpawnOrigin::Operator
        || work.cooperative
        || work.max_host_layer_bytes == 0
        || plan.policy == SplitPolicy::IncludeWanPool
        || work.load_mtp
        || work.extra_device_bytes != 0
        || !matches!(req.spec_type.as_deref(), None | Some("none"))
        || req.draft_model_path.is_some()
        || req.control_vector_path.is_some()
        || req.mmproj_path.is_some()
        || req.device.is_some()
        || !req.rpc_peers.is_empty()
        || req.n_gpu_layers.is_some()
        || req.tensor_split.is_some()
        || !req.tensor_overrides.is_empty()
        || plan.layout.is_none()
    {
        return false;
    }
    // Preserve valid full offload and accelerated local/LAN routes. Only
    // latency-oriented chat may skip an otherwise valid mixed WAN route.
    if plan.ok
        && (!plan.uses_wan_peers
            || plan.host_ram_spill_gib <= 0.0
            || !matches!(work.goal, SplitGoal::Auto | SplitGoal::Interactive))
    {
        return false;
    }
    let kv = match work.kv_bits {
        4 => "q4_0",
        8 => "q8_0",
        _ => "f16",
    };
    let model = req.model.clone();
    let (context, slots, limit) = (
        work.context_tokens,
        work.parallel_slots,
        work.max_host_layer_bytes,
    );
    let fits = tokio::task::spawn_blocking(move || {
        let (path, _) = resolve_split_model(&model);
        plan_cpu_placement(&path, context, slots, kv).is_ok_and(|cpu| {
            cpu.host_layer_bytes <= limit
                && cpu
                    .check_budget(cpu_budget_mib(
                        rustmesh_hw::detect_host_free_ram_mib(),
                        rustmesh_hw::detect_host_total_ram_mib(),
                    ))
                    .is_ok()
        })
    })
    .await;
    if !matches!(fits, Ok(true)) {
        return false;
    }
    req.engine = "llama_server".into();
    req.n_gpu_layers = Some(0);
    req.device = Some("none".into());
    req.estimated_vram_mib = Some(0);
    req.parallel_slots = Some(slots);
    req.context_tokens = Some(context);
    req.kv_cache_quant = Some(kv.into());
    req.no_mmap = Some(false);
    req.split_workload = Some(work.clone());
    true
}

fn apply_split(
    req: &mut SpawnWorkerRequest,
    plan: &TrafficAwareSplitPlan,
    work: SplitWorkload,
    origin: SpawnOrigin,
) -> Result<bool, (StatusCode, Json<Value>)> {
    if !plan.ok
        || !plan.fits_in_selected_vram
        || plan.stages.is_empty()
        || (origin == SpawnOrigin::Operator && plan.rpc_peers_ordered.is_empty())
    {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({
                "ok":false, "error":plan.rationale, "plan":plan
            })),
        ));
    }
    if plan.layout.as_ref().is_some_and(|l| l.has_per_layer_input) {
        if req.auto_cpu_offload_ple == Some(false) {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json!({"ok":false,
                "error":"Automatic placement reserves per-layer embedding tables in host RAM. Use manual peers for GPU placement."})),
            ));
        }
        // Quick inspection may skip the tensor directory on large, sharded models.
        req.tensor_overrides
            .push(rustmesh_core::PLE_CPU_OFFLOAD_OVERRIDE.to_owned());
    }
    let positions = plan
        .layout
        .as_ref()
        .map_or(0, |l| (l.positions - l.host_layers) as i32);
    if req.n_gpu_layers.is_some_and(|n| n != 999 && n != positions) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"ok":false,
            "error":"GPU layer count conflicts with the computed split. Use max_host_layer_bytes for bounded CPU fallback."})),
        ));
    }
    req.n_gpu_layers = Some(if plan.host_ram_spill_gib > 0.0 {
        positions
    } else {
        positions.max(999)
    });
    if work.cpu_moe || work.n_cpu_moe > 0 {
        req.cpu_moe = Some(work.cpu_moe);
        req.n_cpu_moe = Some(work.n_cpu_moe);
        if work.moe_cache_mib > 0 {
            req.moe_cache_mib = Some(work.moe_cache_mib);
        }
        // The approved split reserves the routed experts on the host. An
        // automatic second cache would spend unreserved GPU memory.
        req.moe_cache_fit = Some(false);
    }
    req.context_tokens = Some(work.context_tokens);
    req.parallel_slots = Some(work.parallel_slots);
    if req.kv_cache_quant.is_none() {
        req.kv_cache_quant = Some(
            match work.kv_bits {
                4 => "q4_0",
                8 => "q8_0",
                _ => "f16",
            }
            .to_owned(),
        );
    }
    req.split_workload = Some(work);
    // Recompute all three together. A preview may have used an older peer order.
    req.rpc_peers = plan.rpc_peers_ordered.clone();
    if req.rpc_peers.is_empty() {
        req.engine = "llama_server".into();
    }
    req.tensor_split = Some(plan.rpc_first_tensor_split.clone());
    let is_pure_remote_rpc_device = !plan.stages.iter().any(|s| s.is_hub);
    if is_pure_remote_rpc_device {
        req.device = Some(
            (0..req.rpc_peers.len())
                .map(|i| format!("RPC{i}"))
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    req.estimated_vram_mib = Some(
        req.estimated_vram_mib
            .unwrap_or(0)
            .max((plan.required_vram_gib * 1024.0).ceil() as u64),
    );
    Ok(is_pure_remote_rpc_device)
}

pub(crate) async fn workers_spawn_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(req): Json<SpawnWorkerRequest>,
) -> impl IntoResponse {
    let WorkerLaunch {
        summary,
        launch,
        computed_split_plan,
        ready_timeout,
        free_mib,
        wan_amortization_active,
    } = match spawn_managed_worker(st, &headers, req, SpawnOrigin::Operator).await {
        Ok(worker) => worker,
        Err(response) => return response,
    };
    let verification = if summary.ready {
        json!({
            "verified": true,
            "state": "verified",
            "method": "loopback_http_health_and_process_alive",
            "port": summary.port,
            "verified_at_epoch_ms": now_epoch_ms(),
        })
    } else {
        json!({
            "verified": false,
            "state": "dispatched_pending",
            "method": "async_background_readiness_probe",
            "port": summary.port,
            "verified_at_epoch_ms": now_epoch_ms(),
        })
    };

    let mut resp_body = json!({
        "ok": true,
        "worker": summary,
        "verification": verification,
        "launch_spec": {
            "engine": launch.engine,
            "loopback_port": launch.loopback_port,
            "base_url": launch.base_url,
            "rpc_peers": launch.rpc_peers,
            "applied_optimisations": launch.applied_optimisations,
            "arg_count": launch.args.len(),
            "wan_amortization_active": wan_amortization_active,
            "ready_timeout_secs": ready_timeout,
        },
        "live_free_vram_mib_before_spawn": free_mib,
    });
    if let Some(ref plan) = computed_split_plan {
        if let Some(obj) = resp_body.as_object_mut() {
            obj.insert("split_plan".to_string(), json!(plan));
        }
    }
    (StatusCode::OK, Json(resp_body))
}

pub(crate) async fn spawn_managed_worker(
    st: DaemonState,
    headers: &HeaderMap,
    mut req: SpawnWorkerRequest,
    origin: SpawnOrigin,
) -> Result<WorkerLaunch, (StatusCode, Json<Value>)> {
    RealProcessSupervisor::normalise_native_request(&mut req).map_err(|error| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok":false,"error":error})),
        )
    })?;
    let native = RealEngineKind::from_str_lossy(&req.engine) == RealEngineKind::NativeRust;
    let tel = st.telemetry_rx.borrow().clone();
    let free_mib = tel.free_vram_mib;

    let requested_chunk = req.chunked_prefill_tokens;
    let kv_was_auto = req.kv_cache_quant.is_none()
        || req
            .kv_cache_quant
            .as_deref()
            .is_some_and(|s| s.trim().is_empty() || s.trim().eq_ignore_ascii_case("auto"));
    if !native
        && origin == SpawnOrigin::Operator
        && (req.chunked_prefill_tokens.is_none() || kv_was_auto)
    {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let plan = eng.plan_frontier_turn(
            "rustmesh_spawn",
            ProjectPriorityTier::Tier1ForegroundProject,
            "Plan optimal chunked prefill micro-batch and KV cache quantisation for local GPU worker.",
            false,
            free_mib,
            &[],
            None,
        );
        if req.chunked_prefill_tokens.is_none() {
            if let Some(chunk) = plan
                .pointer("/disaggregated_and_sarathi_plan/sarathi_prefill_chunk_tokens")
                .and_then(Value::as_u64)
            {
                req.chunked_prefill_tokens = Some(chunk as u32);
            }
        }
        if kv_was_auto {
            let engine_kind = RealEngineKind::from_str_lossy(&req.engine);
            let planned_kv = plan
                .pointer("/adaptive_speculative_and_kv_quant/kv_cache_dtype")
                .and_then(Value::as_str)
                .unwrap_or("q8_0");
            req.kv_cache_quant = Some(match engine_kind {
                RealEngineKind::WslSglang => "fp8_e5m2".to_string(),
                RealEngineKind::WslVllm => "fp8".to_string(),
                _ => planned_kv.to_string(),
            });
        }
    }

    let enrolled_peers = st.mesh_hub.registry.list_peers();
    // Probe Hub llama-server build off the Tokio worker thread so we can guard against
    // ggml-rpc ABI skew (>10 builds) AND stamp accurate engine builds in speculative micro-gates.
    let hub_llama_build: Option<u64> = if matches!(
        RealEngineKind::from_str_lossy(&req.engine),
        RealEngineKind::LlamaServer | RealEngineKind::LlamaServerRpc
    ) {
        tokio::task::spawn_blocking(|| {
            crate::process_supervisor::resolve_binary_path(
                "RUSTMESH_LLAMA_SERVER_BIN",
                "llama-server",
            )
            .and_then(|p| {
                rustmesh_core::probe_llama_binary_version(std::path::Path::new(&p)).build_number
            })
        })
        .await
        .ok()
        .flatten()
    } else {
        None
    };
    let model_for_size = req.model.clone();
    let model_bytes = tokio::task::spawn_blocking(move || {
        process_supervisor::resolve_gguf_model_path(&model_for_size)
            .ok()
            .map(|p| rustmesh_core::total_gguf_model_bytes(std::path::Path::new(&p)))
            .filter(|&b| b > 0)
            .unwrap_or_else(|| std::fs::metadata(&model_for_size).map(|m| m.len()).unwrap_or(0))
    })
    .await
    .unwrap_or(0);
    let model_mib = model_bytes / (1024 * 1024);

    // Remote-only RPC device execution (`device: "RPC0"` / `"RPC0,RPC1"` / `"none"`) allocates
    // weights on remote mesh GPUs rather than the local Hub's GPU, so check against targeted
    // remote peers' usable VRAM pool instead of blocking when the local Hub GPU is full.
    let mut is_pure_remote_rpc_device = req
        .device
        .as_deref()
        .map(|dev| {
            let parts: Vec<&str> = dev
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            !parts.is_empty()
                && parts.iter().all(|tok| {
                    let low = tok.to_ascii_lowercase();
                    low.starts_with("rpc") || low == "none"
                })
        })
        .unwrap_or(false);

    // Explicit peers without planning options retain the manual launch path.
    let local_only = local_only_header(headers);
    let mut computed_split_plan: Option<TrafficAwareSplitPlan> = None;
    if RealEngineKind::from_str_lossy(&req.engine) == RealEngineKind::LlamaServerRpc
        && (req.rpc_peers.is_empty() || req.split_policy.is_some() || req.split_workload.is_some())
    {
        if !req.tensor_overrides.is_empty()
            || req.moe_cache_fit == Some(true)
            || req.device.as_deref().is_some_and(|s| {
                !s.trim().is_empty()
                    && (!is_pure_remote_rpc_device || s.to_ascii_lowercase().contains("none"))
            })
        {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json!({"ok":false,
                "error":"Manual device order, tensor overrides or engine-managed cache fitting require explicit peers without split_policy or split_workload."})),
            ));
        }
        let candidates = spawn_candidates(
            &st,
            origin,
            local_only,
            is_pure_remote_rpc_device,
            hub_llama_build,
        );
        let mut work = req.split_workload.clone().unwrap_or_default();
        if (work.cpu_moe && req.cpu_moe == Some(false))
            || (work.n_cpu_moe > 0 && req.n_cpu_moe.is_some_and(|n| n != work.n_cpu_moe))
            || (work.moe_cache_mib > 0
                && req.moe_cache_mib.is_some_and(|n| n != work.moe_cache_mib))
        {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json!({"ok":false,"error":"Conflicting expert placement settings."})),
            ));
        }
        work.cpu_moe = req.cpu_moe.unwrap_or(work.cpu_moe);
        work.n_cpu_moe = req.n_cpu_moe.unwrap_or(work.n_cpu_moe);
        work.moe_cache_mib = req.moe_cache_mib.unwrap_or(work.moe_cache_mib);
        if work.moe_cache_mib == 0 && req.moe_cache_cpu_share.is_some_and(|share| share != 0.0) {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(
                    json!({"ok":false,"error":"A CPU cache-miss share needs an explicit GPU expert cache."}),
                ),
            ));
        }
        // The command builder also recognises MTP sidecars. Reserve embedded
        // prediction blocks conservatively for an explicit draft model.
        work.load_mtp = req.spec_type.as_deref().is_some_and(|spec| {
            spec.split(',')
                .any(|t| t.trim().eq_ignore_ascii_case("draft-mtp"))
        }) || req
            .draft_model_path
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        // A normal chat may use just one device. An explicit pooled
        // request keeps its existing cooperative-placement contract.
        work.cooperative |= origin == SpawnOrigin::Operator && !is_pure_remote_rpc_device;
        work.context_tokens = req.context_tokens.unwrap_or(work.context_tokens);
        work.parallel_slots = req.parallel_slots.unwrap_or(work.parallel_slots);
        if !kv_was_auto || req.split_workload.is_none() {
            let kv = process_supervisor::sanitize_llama_kv_type(
                req.kv_cache_quant.as_deref().unwrap_or("q8_0"),
            );
            work.kv_bits = match kv {
                "q4_0" => 4,
                "f16" => 16,
                _ => 8,
            };
            req.kv_cache_quant = Some(kv.to_owned());
        } else {
            // Use the requested workload precision when no explicit type
            // overrides it, independent of any earlier local-only preset.
            req.kv_cache_quant = None;
        }
        work.normalise();
        let projector = req
            .mmproj_path
            .as_deref()
            .filter(|_| req.no_mmproj_offload != Some(true));
        let sidecars: Vec<String> = [
            req.draft_model_path.as_deref(),
            projector,
            req.control_vector_path.as_deref(),
        ]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
        if !sidecars.is_empty() {
            let sidecar_bytes = tokio::task::spawn_blocking(move || {
                let mut total = 0u64;
                for sidecar in sidecars {
                    let (_, bytes) = resolve_split_model(&sidecar);
                    if bytes == 0 {
                        return Err("Cannot size the requested GPU sidecar.");
                    }
                    total = total.saturating_add(bytes);
                }
                Ok(total)
            })
            .await
            .unwrap_or(Err("Cannot size the requested GPU sidecar."));
            match sidecar_bytes {
                Ok(bytes) => {
                    work.extra_device_bytes = work.extra_device_bytes.saturating_add(bytes);
                }
                Err(error) => {
                    return Err((
                        StatusCode::BAD_REQUEST,
                        Json(json!({"ok":false, "error": error})),
                    ));
                }
            }
        }
        let policy = SplitPolicy::from_str_lossy(req.split_policy.as_deref().unwrap_or_default());
        let local_cache = if origin == (SpawnOrigin::Chat { allow_hub: true }) {
            candidates.iter().filter(|c| c.is_hub).cloned().collect()
        } else {
            Vec::new()
        };
        let mut plan =
            match compute_file_split(req.model.clone(), candidates, policy, work.clone()).await {
                Ok(p) => p,
                Err(error) => {
                    return Err((
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"ok":false,"error":error})),
                    ))
                }
            };
        if !local_cache.is_empty() {
            if let Some((alternative, placement)) =
                cached_expert_alternative(&req.model, local_cache, &plan, &work).await
            {
                plan = alternative;
                work = placement;
                req.no_mmap = Some(false);
            }
        }
        if fit_chat_on_host(&mut req, &plan, &work, origin).await {
            // CPU-only is a distinct launch mode, never an empty GPU split.
            is_pure_remote_rpc_device = false;
        } else {
            is_pure_remote_rpc_device = apply_split(&mut req, &plan, work, origin)?;
            computed_split_plan = Some(plan);
        }
    }

    if let Some(plan) = computed_split_plan.as_ref() {
        pin_multigpu_rpc_devices(&st, &mut req, plan)
            .await
            .map_err(|error| {
                (
                    StatusCode::CONFLICT,
                    Json(json!({"ok":false,"error":error})),
                )
            })?;
    }

    if RealEngineKind::from_str_lossy(&req.engine) == RealEngineKind::LlamaServerRpc {
        for endpoint in req
            .rpc_peers
            .iter()
            .map(|ep| ep.trim())
            .filter(|ep| !ep.is_empty())
        {
            let peer = enrolled_peers
                .iter()
                .find(|p| p.local_rpc_tunnel_endpoint.as_deref() == Some(endpoint));
            // Preserve explicit private RPC operator targets. Local-only
            // requests must establish locality through an authenticated peer.
            if peer.is_none() && !local_only && origin == SpawnOrigin::Operator {
                continue;
            }
            if peer.is_none_or(|p| {
                !p.auth_verified
                    || p.stale
                    || p.heartbeat_age_s >= rustmesh_core::PEER_HEARTBEAT_STALE_SECS
                    || p.last_rpc_tunnel_error.is_some()
                    || (local_only && !crate::routes_inference::peer_allowed_for_privacy(p, true))
            }) {
                return Err((
                    StatusCode::FORBIDDEN,
                    Json(json!({"ok":false,
                    "error":"RPC target is not an authenticated, fresh peer admitted by this privacy policy."})),
                ));
            }
        }
        for peer in &enrolled_peers {
            let targeted = peer
                .local_rpc_tunnel_endpoint
                .as_deref()
                .is_some_and(|ep| req.rpc_peers.iter().any(|rp| rp.trim() == ep));
            if targeted {
                if let Err(msg) = check_rpc_peer_build_parity(
                    hub_llama_build,
                    &peer.node.hostname,
                    peer.llama_cpp_build,
                ) {
                    return Err((
                        StatusCode::CONFLICT,
                        Json(json!({
                            "ok": false,
                            "error": msg,
                            "hub_llama_build": hub_llama_build,
                            "peer_node_id": peer.node.node_id,
                            "peer_llama_build": peer.llama_cpp_build,
                            "remediation": "Upgrade Hub and peer engines to matching llama.cpp builds via POST /v1/rustmesh/engines/upgrade or sync ggml-rpc-server binaries.",
                        })),
                    ));
                }
            }
        }
    }

    // Detect whether any selected RPC peer traverses a WAN link (`rtt_ms >= 15.0` or WAN/Tailscale
    // route) and activate DSD / Parallax WAN amortization unless explicitly disabled (`wan_amortize: false`).
    let any_wan_peer_selected = computed_split_plan
        .as_ref()
        .is_some_and(|p| p.uses_wan_peers)
        || req.rpc_peers.iter().any(|rp| {
            let clean = rp.trim();
            enrolled_peers.iter().any(|p| {
                let tunnel_match = p.local_rpc_tunnel_endpoint.as_deref() == Some(clean);
                let ip_match = clean
                    .rsplit_once(':')
                    .map(|(h, _)| p.remote_addr.starts_with(&format!("{h}:")))
                    .unwrap_or(false);
                if !(tunnel_match || ip_match) {
                    return false;
                }
                let route_low = p.connection_route.trim().to_ascii_lowercase();
                p.node.rtt_ms >= rustmesh_core::wan_split_planner::WAN_RTT_THRESHOLD_MS
                    || route_low.contains("wan")
                    || route_low.contains("tailscale")
                    || route_low.contains("relay")
                    || route_low.contains("derp")
                    || route_low.contains("internet")
                    || route_low.contains("public")
                    || route_low.contains("remote")
                    || route_low.contains("cloud")
            })
        });
    if local_only && any_wan_peer_selected {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({"ok":false, "error":"Local-only placement excludes WAN peers."})),
        ));
    }
    let wan_amortization_active = any_wan_peer_selected && req.wan_amortize.unwrap_or(true);
    if let Some(plan) = computed_split_plan
        .as_mut()
        .filter(|_| wan_amortization_active)
    {
        apply_wan_batches(&mut req, plan, requested_chunk);
    } else if wan_amortization_active {
        req.wan_amortize = Some(true);
        if kv_was_auto {
            req.kv_cache_quant = Some("q8_0".to_string());
        }
        req.parallel_slots.get_or_insert(4);
        req.chunked_prefill_tokens = Some(requested_chunk.unwrap_or(512).clamp(128, 2048));
        let has_explicit_draft = req
            .draft_model_path
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let spec_explicit_none = req
            .spec_type
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("none"));
        if !has_explicit_draft && !spec_explicit_none {
            let st_draft = st.clone();
            let model_draft = req.model.clone();
            let found = tokio::task::spawn_blocking(move || {
                find_matching_draft_sidecar_in_watched_dirs(&st_draft, &model_draft)
            })
            .await
            .ok()
            .flatten();
            if let Some(found_draft) = found {
                req.draft_model_path = Some(found_draft);
            }
        }
        if req
            .draft_model_path
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty())
            && req.speculative_draft_max.unwrap_or(0) < 6
        {
            req.speculative_draft_max = Some(6);
        }
    }
    // Strict Hub yield + thermal guard: refuse spawning ANY local GPU worker while Hub GPU is
    // yielded to external training, >= thermal_auto_yield_c, OR locked in thermal cooldown.
    let uses_local_gpu = !is_pure_remote_rpc_device && req.n_gpu_layers != Some(0);
    check_hub_gpu_spawn_guard(&st, uses_local_gpu)?;
    if is_pure_remote_rpc_device
        && req
            .target_gpu_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_none()
    {
        let resolved_peer_gpu = req
            .rpc_peers
            .iter()
            .find_map(|rp| {
                let clean_rp = rp.trim();
                enrolled_peers.iter().find_map(|peer| {
                    let tunnel_match = peer.local_rpc_tunnel_endpoint.as_deref() == Some(clean_rp);
                    let ip_match = clean_rp
                        .rsplit_once(':')
                        .map(|(h, _)| peer.remote_addr.starts_with(&format!("{h}:")))
                        .unwrap_or(false);
                    (tunnel_match || ip_match)
                        .then(|| peer.node.gpu_model.trim())
                        .filter(|g| !g.is_empty())
                        .map(str::to_string)
                })
            })
            .or_else(|| {
                (!req.rpc_peers.is_empty()).then_some(()).and_then(|_| {
                    enrolled_peers
                        .iter()
                        .find(|p| {
                            p.local_rpc_tunnel_endpoint.is_some()
                                && !p.node.gpu_model.trim().is_empty()
                        })
                        .map(|p| p.node.gpu_model.trim().to_string())
                })
            });
        if let Some(peer_gpu) = resolved_peer_gpu {
            req.target_gpu_model = Some(peer_gpu);
        }
    }
    let effective_gate_gpu = req
        .target_gpu_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&tel.gpu_device_name)
        .to_string();
    let targeted_remote_vram_mib: u64 = enrolled_peers
        .iter()
        .filter(|p| {
            p.local_rpc_tunnel_endpoint
                .as_deref()
                .is_some_and(|ep| req.rpc_peers.iter().any(|rp| rp.trim() == ep))
        })
        .map(|p| p.node.usable_vram_mib)
        .sum();
    let effective_free_mib = if req.native_cuda() {
        tel.wddm_safe_allocatable_mib.min(tel.free_vram_mib)
    } else if let Some(plan) = &computed_split_plan {
        (plan.pooled_selected_vram_gib * 1024.0) as u64
    } else if is_pure_remote_rpc_device && targeted_remote_vram_mib > 0 {
        targeted_remote_vram_mib
    } else if !req.rpc_peers.is_empty() && targeted_remote_vram_mib > 0 {
        tel.wddm_safe_allocatable_mib
            .saturating_add(targeted_remote_vram_mib)
    } else {
        tel.wddm_safe_allocatable_mib
    };
    if !native && req.estimated_vram_mib.unwrap_or(0) == 0 && uses_local_gpu && model_mib > 0 {
        let hub_cap = tel.wddm_safe_allocatable_mib.saturating_sub(1_280);
        let raw_share = if !req.rpc_peers.is_empty() && effective_free_mib > 0 {
            (model_mib.saturating_mul(tel.wddm_safe_allocatable_mib)) / effective_free_mib
        } else {
            model_mib
        };
        let auto_est = raw_share.saturating_add(768).min(hub_cap);
        if auto_est > 0 && auto_est.saturating_add(WORKER_VRAM_MARGIN_MIB) <= effective_free_mib {
            req.estimated_vram_mib = Some(auto_est);
        }
    }

    // Automatic RPC0-First Proportional `--tensor-split` Synthesis:
    // `llama-server --rpc <peer0,peer1>` orders device weights `[RPC0, RPC1, ..., Hub_CUDA0]`.
    // Leaving `tensor_split` unset makes `llama.cpp` divide layers 1:1 across heterogeneous GPUs
    // (e.g. 24 GB desktop + 8 GB laptop -> CUDA OOM). Weighting by WDDM-safe free VRAM fixes all mixed pools.
    if !req.rpc_peers.is_empty()
        && req
            .tensor_split
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_none()
    {
        let peer_vram_slices: Vec<u64> = req
            .rpc_peers
            .iter()
            .filter_map(|rp| {
                enrolled_peers.iter().find_map(|p| {
                    (p.local_rpc_tunnel_endpoint.as_deref() == Some(rp.trim()))
                        .then_some(p.node.usable_vram_mib)
                })
            })
            .collect();
        if peer_vram_slices.len() == req.rpc_peers.len() {
            let hub_gpu_slices = if !is_pure_remote_rpc_device && uses_local_gpu {
                extract_hub_gpu_usable_slices(&tel)
            } else {
                Vec::new()
            };
            if let Some(auto_split) =
                build_auto_rpc_first_tensor_split(&peer_vram_slices, &hub_gpu_slices)
            {
                req.tensor_split = Some(auto_split);
            }
        }
    }

    // Empirical tight-headroom KV guard: when the user did NOT explicitly override
    // `kv_cache_quant` (and WAN symmetric `q8_0` amortization is not active), keep high-speed
    // `q8_0` on comfortable headroom, and auto-switch to `q4_0` when model weights consume >= 78%
    // of `effective_free_mib`.
    if !native
        && kv_was_auto
        && !wan_amortization_active
        && computed_split_plan.is_none()
        && !(req.n_gpu_layers == Some(0) && req.split_workload.is_some())
    {
        let engine_kind = RealEngineKind::from_str_lossy(&req.engine);
        let current_kv = req.kv_cache_quant.as_deref().unwrap_or("q8_0");
        let adapted_kv = select_adaptive_kv_cache_quant_for_bytes(
            model_bytes,
            effective_free_mib,
            current_kv,
            engine_kind,
        );
        req.kv_cache_quant = Some(adapted_kv);
    }

    let wait_ready = req.wait_ready.unwrap_or(true);
    if origin == SpawnOrigin::Operator {
        if let Some(parent) = std::path::Path::new(req.model.trim())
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
    }
    let mut ready_timeout =
        super::engines_and_bootstrap::compute_adaptive_worker_ready_timeout_secs_for_bytes(
            model_bytes,
            req.rpc_peers.len(),
            req.ready_timeout_secs,
        );
    if req.ready_timeout_secs.is_none() {
        if let Some(ref plan) = computed_split_plan {
            ready_timeout = ready_timeout
                .max(plan.wan_amortization.adaptive_load_timeout_secs)
                .clamp(120, 1_800);
        } else if wan_amortization_active {
            let model_gib = (model_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            // Every route needs a known transmit rate. A fast LAN peer
            // cannot stand in for a WAN peer whose speed is unknown.
            let min_link = req.rpc_peers.iter().try_fold(f64::INFINITY, |slowest, rp| {
                let peer = enrolled_peers
                    .iter()
                    .find(|p| p.local_rpc_tunnel_endpoint.as_deref() == Some(rp.trim()))?;
                let (tx, _) = peer
                    .quic_rates
                    .directional_gbps(peer.node.link_bandwidth_gbps);
                (tx > 0.0).then_some(slowest.min(tx))
            });
            let wan_est = match min_link {
                Some(rate) if rate.is_finite() => {
                    let goodput_gib_s = rate / 8.589_934_592 * 0.72;
                    ((model_gib / goodput_gib_s * 1.35) + 60.0)
                        .ceil()
                        .clamp(180.0, 1_800.0) as u64
                }
                _ => 1_800,
            };
            ready_timeout = ready_timeout.max(wan_est).clamp(180, 1_800);
        }
    }

    // Validate targets before reservation. The supervisor performs one reachability
    // probe after claiming the endpoints and releasing its mutex.
    // Validate every endpoint against private/loopback/Tailscale mesh IP space and cap at 16 peers.
    if !req.rpc_peers.is_empty() {
        let non_empty_peers: Vec<String> = req
            .rpc_peers
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if non_empty_peers.len() > 16 {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "TOO_MANY_RPC_PROBE_TARGETS: maximum 16 RPC peers per worker spawn.",
                    "live_free_vram_mib": free_mib,
                })),
            ));
        }
        if let Some(bad) = non_empty_peers
            .iter()
            .find(|p| !is_allowed_rpc_probe_endpoint(p))
        {
            return Err((
                StatusCode::FORBIDDEN,
                Json(json!({
                    "ok": false,
                    "error": format!("FORBIDDEN_RPC_PROBE_TARGET: '{bad}' is outside loopback/private/Tailscale mesh IP space."),
                    "live_free_vram_mib": free_mib,
                })),
            ));
        }
    }

    if let Some(plan) = &computed_split_plan {
        let live = spawn_candidates(
            &st,
            origin,
            local_only,
            is_pure_remote_rpc_device,
            hub_llama_build,
        );
        if !split_still_fits(plan, &live) {
            return Err((
                StatusCode::CONFLICT,
                Json(json!({"ok":false,
                "error":"Split inventory, health or free memory changed during preflight. Replan before launch."})),
            ));
        }
    }
    // F1 Cluster Hot-Swap remote idle-peer reclaim: when launching a cooperative `llama_server_rpc`
    // split against specific enrolled peers, gracefully unload any *idle* (`active_requests == 0`)
    // warm local model holding `peer_gpu_reserved_for_idle_model` over encrypted QUIC so the peer
    // transitions cleanly back into cooperative RPC mode without ever interrupting active chats.
    if !req.rpc_peers.is_empty()
        && RealEngineKind::from_str_lossy(&req.engine) == RealEngineKind::LlamaServerRpc
    {
        let target_eps: std::collections::HashSet<String> = req
            .rpc_peers
            .iter()
            .map(|ep| ep.trim().to_ascii_lowercase())
            .filter(|ep| !ep.is_empty())
            .collect();
        let idle_warm_peer_ids: Vec<String> = st
            .mesh_hub
            .registry
            .list_peers()
            .into_iter()
            .filter(|p| {
                p.active_requests == 0
                    && (!p.node.warm_models.is_empty()
                        || crate::routes_diagnostics::is_intentional_rpc_reservation(
                            p.last_rpc_tunnel_error.as_deref(),
                        ))
                    && p.local_rpc_tunnel_endpoint
                        .as_ref()
                        .is_some_and(|ep| target_eps.contains(&ep.trim().to_ascii_lowercase()))
            })
            .map(|p| p.node.node_id)
            .collect();
        if !idle_warm_peer_ids.is_empty() {
            let mut reclaimed = 0usize;
            for pid in &idle_warm_peer_ids {
                if st
                    .mesh_hub
                    .registry
                    .remote_stop_model_on_peer(pid)
                    .await
                    .is_ok()
                {
                    reclaimed += 1;
                    rustmesh_core::record_flight_event(
                        "supervisor",
                        "remote_idle_peer_reclaimed_for_rpc",
                        "info",
                        json!({ "node_id": pid }),
                    );
                }
            }
            if reclaimed > 0 {
                // Allow remote GPU CUDA driver + loopback rpc-server lock to settle cleanly.
                tokio::time::sleep(Duration::from_millis(600)).await;
            }
        }
    }

    // Bounded transient loopback-RPC recovery: if a co-tenant workstation spike briefly exhausts
    // Windows ephemeral TCP ports (`WSAEADDRINUSE` / `10048`) causing `llama-server --rpc` to fail
    // connecting to our own healthy `127.0.0.1:<rpc_port>` tunnel within seconds of launch, retry
    // cleanly up to 2 times with progressive cooldown before returning HTTP 502.
    let spawn_started_at = Instant::now();
    let mut attempt = 0u8;
    let max_rpc_transient_retries: u8 =
        if wait_ready && RealEngineKind::from_str_lossy(&req.engine) == RealEngineKind::LlamaServerRpc {
            4
        } else {
            0
        };
    let (summary, launch, instance) = loop {
        let spawn_sup = Arc::clone(&st.supervisor);
        let req_for_spawn = req.clone();
        let spawn_result = tokio::task::spawn_blocking(move || {
            RealProcessSupervisor::spawn_worker_lock_minimized(
                &spawn_sup,
                &req_for_spawn,
                effective_free_mib,
            )
        })
        .await
        .unwrap_or_else(|e| Err(format!("spawn_blocking join error: {e}")));

        let (mut summary, launch, pending_guard) = match spawn_result {
            Ok(res) => res,
            Err(err) => {
                if attempt < max_rpc_transient_retries
                    && err.starts_with("RPC_PEER_UNREACHABLE")
                    && (err.contains("os error 10048")
                        || err.contains("AddrInUse")
                        || err.contains("ephemeral"))
                {
                    attempt += 1;
                    let wait_s = 5u64 * u64::from(attempt);
                    rustmesh_core::record_flight_event(
                        "supervisor",
                        "rpc_loopback_ephemeral_retry",
                        "warn",
                        json!({ "attempt": attempt, "cooldown_s": wait_s, "reason": err }),
                    );
                    tokio::time::sleep(Duration::from_secs(wait_s)).await;
                    continue;
                }
                let status = if err.starts_with("VRAM_SAFETY_BLOCK") {
                    StatusCode::INSUFFICIENT_STORAGE
                } else if err.starts_with("RPC_PEER_BUSY") || err.starts_with("HUB_GPU_BUSY") {
                    StatusCode::CONFLICT
                } else if err.starts_with("RPC_PEER_UNREACHABLE") {
                    StatusCode::BAD_GATEWAY
                } else {
                    StatusCode::BAD_REQUEST
                };
                return Err((
                    status,
                    Json(json!({
                        "ok": false,
                        "error": err,
                        "live_free_vram_mib": free_mib,
                    })),
                ));
            }
        };

        let instance = pending_guard.instance();

        if wait_ready {
            let ready_res = pending_guard.wait(&st.http_client, ready_timeout).await;

            match ready_res {
                Ok(()) => {
                    if !pending_guard.mark_ready_and_disarm(None) {
                        return Err((
                            StatusCode::CONFLICT,
                            Json(
                                json!({"ok": false, "error": "Worker exited or was replaced during startup."}),
                            ),
                        ));
                    }
                    summary.ready = true;
                    rustmesh_core::record_flight_event(
                        "supervisor",
                        "worker_spawn",
                        "info",
                        json!({
                            "worker_id": &summary.worker_id,
                            "engine": &summary.engine,
                            "alias": &summary.served_model_alias,
                            "rpc_peers": summary.rpc_peers.len(),
                            "ready_ms": spawn_started_at.elapsed().as_millis() as u64,
                        }),
                    );
                    break (summary, launch, instance);
                }
                Err(err) => {
                    // Stop unready worker off the Tokio thread so process kill never stalls timers!
                    pending_guard.abort_off_thread().await;
                    let is_transient_rpc_loopback = attempt < max_rpc_transient_retries
                        && err.contains("Failed to connect to 127.0.0.1:");
                    if is_transient_rpc_loopback {
                        attempt += 1;
                        let wait_s = 5u64 * u64::from(attempt);
                        if attempt == 2 && !req.rpc_peers.is_empty() {
                            let target_eps: std::collections::HashSet<String> = req
                                .rpc_peers
                                .iter()
                                .map(|ep| ep.trim().to_ascii_lowercase())
                                .collect();
                            let heal_ids: Vec<String> = st
                                .mesh_hub
                                .registry
                                .list_peers()
                                .into_iter()
                                .filter(|p| {
                                    p.active_requests == 0
                                        && p.node.warm_models.is_empty()
                                        && p.local_rpc_tunnel_endpoint.as_ref().is_some_and(|ep| {
                                            target_eps.contains(&ep.trim().to_ascii_lowercase())
                                        })
                                })
                                .map(|p| p.node.node_id)
                                .collect();
                            for pid in heal_ids {
                                let _ = st
                                    .mesh_hub
                                    .registry
                                    .execute_peer_safe_admin(
                                        &pid,
                                        rustmesh_net::SafeAdminAction::HealLoopbackRpc,
                                    )
                                    .await;
                            }
                        }
                        rustmesh_core::record_flight_event(
                            "supervisor",
                            "rpc_loopback_spawn_retry",
                            "warn",
                            json!({
                                "worker_id": summary.worker_id,
                                "attempt": attempt,
                                "cooldown_s": wait_s,
                            }),
                        );
                        tokio::time::sleep(Duration::from_secs(wait_s)).await;
                        continue;
                    }
                    let is_intentional_cancel = err.contains("stopped_by_operator_or_yield");
                    rustmesh_core::record_flight_event(
                        "supervisor",
                        if is_intentional_cancel {
                            "worker_spawn_cancelled"
                        } else {
                            "worker_spawn_failed"
                        },
                        if is_intentional_cancel { "info" } else { "error" },
                        json!({
                            "worker_id": &summary.worker_id,
                            "engine": &summary.engine,
                            "ready_ms": spawn_started_at.elapsed().as_millis() as u64,
                            "early_exit": !is_intentional_cancel
                                && (err.contains("exited before ready") || err.contains("exited prematurely")),
                            "error": &err,
                        }),
                    );
                    return Err((
                        if is_intentional_cancel {
                            StatusCode::CONFLICT
                        } else {
                            StatusCode::BAD_GATEWAY
                        },
                        Json(json!({
                            "ok": false,
                            "error": err,
                            "worker_id": summary.worker_id,
                            "port": summary.port,
                            "engine": summary.engine,
                            "verification": {
                                "verified": false,
                                "state": if is_intentional_cancel { "cancelled_by_operator_or_yield" } else { "failed_postcondition" },
                                "method": "loopback_http_health_and_process_alive",
                                "verified_at_epoch_ms": now_epoch_ms(),
                            },
                        })),
                    ));
                }
            }
        } else {
            // Asynchronous readiness probe (`wait_ready: false`): move `pending_guard` into a background
            // task so the worker becomes `ready: true` once `/health` responds, or stops cleanly on timeout!
            let bg_client = st.http_client.clone();
            let bg_ws = st.ws_notify.clone();
            let bg_wid = summary.worker_id.clone();
            let bg_port = summary.port;
            let bg_st_for_gate = st.clone();
            let bg_req_for_gate = req.clone();
            let bg_launch_for_gate = launch.clone();
            let bg_gpu_for_gate = effective_gate_gpu.clone();
            let bg_free_for_gate = effective_free_mib;
            let bg_build_for_gate = hub_llama_build;
            tokio::spawn(async move {
                // Release a failed launch before publishing the new worker list.
                let confirmed = match pending_guard.wait(&bg_client, ready_timeout).await {
                    Ok(()) => pending_guard.mark_ready_and_disarm(None),
                    Err(_) => {
                        pending_guard.abort_off_thread().await;
                        false
                    }
                };
                if confirmed {
                    spawn_post_ready_speculative_micro_gate(
                        &bg_st_for_gate,
                        &bg_req_for_gate,
                        &bg_launch_for_gate,
                        &bg_wid,
                        bg_port,
                        instance,
                        &bg_gpu_for_gate,
                        bg_free_for_gate,
                        bg_build_for_gate,
                    );
                }
                let _ = bg_ws.send(());
            });
            break (summary, launch, instance);
        }
    };

    {
        let mapped_backend = match launch.engine {
            RealEngineKind::NativeRust => ManagedInferenceBackend::RustMeshNative,
            RealEngineKind::LlamaServer
            | RealEngineKind::LlamaServerRpc
            | RealEngineKind::Betelgeuse
            | RealEngineKind::Strata
            | RealEngineKind::Tundra => ManagedInferenceBackend::LlamaCppRpcCluster,
            RealEngineKind::IkLlamaCpp => ManagedInferenceBackend::IkLlamaPascalDp4a,
            RealEngineKind::MistralRs => ManagedInferenceBackend::MistralRsNative,
            RealEngineKind::MlxJaccl => ManagedInferenceBackend::MlxJacclAppleSilicon,
            RealEngineKind::WslSglang
            | RealEngineKind::WslVllm
            | RealEngineKind::Magnitude
            | RealEngineKind::FreeToken => ManagedInferenceBackend::MagnitudeSeismic,
            RealEngineKind::WarpGrid => ManagedInferenceBackend::WarpGrid,
        };
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        eng.worker_supervisor.ensure_worker_slot(
            &summary.worker_id,
            mapped_backend,
            &effective_gate_gpu,
            &summary.served_model_alias,
            req.context_tokens.unwrap_or(8_192),
            summary.estimated_vram_mib,
            false,
            current_epoch_s(),
        );
    }

    if wait_ready && summary.ready {
        spawn_post_ready_speculative_micro_gate(
            &st,
            &req,
            &launch,
            &summary.worker_id,
            summary.port,
            instance,
            &effective_gate_gpu,
            effective_free_mib,
            hub_llama_build,
        );
    }
    let _ = st.ws_notify.send(());
    Ok(WorkerLaunch {
        summary,
        launch,
        computed_split_plan,
        ready_timeout,
        free_mib,
        wan_amortization_active,
    })
}

#[tokio::test]
#[ignore = "requires current enrolled peers, worker occupancy, a large installed GGUF and the real engine"]
async fn chat_load_from_live_inventory() -> Result<(), Box<dyn std::error::Error>> {
    use crate::v2_features::{chat_split_workload, chat_worker_request, jit_candidates};
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    let peers: Vec<rustmesh_net::ConnectedPeerRecord> =
        serde_json::from_str(&std::env::var("RUSTMESH_TEST_PEERS")?)?;
    let occupied: BTreeSet<String> =
        serde_json::from_str(&std::env::var("RUSTMESH_TEST_OCCUPIED")?)?;
    let latched = serde_json::from_str(&std::env::var("RUSTMESH_TEST_LATCHED")?)?;
    let active = serde_json::from_str(&std::env::var("RUSTMESH_TEST_ACTIVE")?)?;
    let limit = std::env::var("RUSTMESH_TEST_THERMAL_LIMIT")?.parse()?;
    let mut nodes = Vec::new();
    append_peer_candidates(&mut nodes, peers.clone(), &occupied, &latched, limit);
    let engine =
        process_supervisor::resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server")
            .ok_or("missing installed engine")?;
    let build =
        rustmesh_core::probe_llama_binary_version(std::path::Path::new(&engine)).build_number;
    let mut local = nodes.clone();
    filter_spawn_peers(&mut local, &peers, &active, true, true, build);
    filter_spawn_peers(&mut nodes, &peers, &active, true, false, build);
    assert!(!nodes.is_empty() && nodes.len() >= local.len());
    assert!(local
        .iter()
        .all(|n| !rustmesh_core::wan_split_planner::is_wan_candidate(n)));
    assert!(nodes.iter().all(|n| n
        .rpc_endpoint
        .as_ref()
        .is_some_and(|ep| !occupied.contains(&ep.to_ascii_lowercase()))));

    let path = PathBuf::from(std::env::var_os("RUSTMESH_TEST_GGUF").ok_or("missing file")?);
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("missing GGUF name")?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("missing GGUF stem")?;
    let bytes = rustmesh_core::total_gguf_model_bytes(&path);
    let files = vec![(name.to_owned(), path.clone(), bytes)];
    for query in [name, stem, "meshborne-auto"] {
        assert_eq!(jit_candidates(files.clone(), query).len(), 1);
    }
    let suffix = stem.char_indices().nth(1).ok_or("short GGUF stem")?.0;
    assert!(jit_candidates(files, &stem[suffix..]).is_empty());
    let prompt = std::env::var("RUSTMESH_TEST_PROMPT_TOKENS")?.parse()?;
    let output = std::env::var("RUSTMESH_TEST_OUTPUT_TOKENS")?.parse()?;
    for priority in [
        ProjectPriorityTier::Tier1ForegroundProject,
        ProjectPriorityTier::Tier2BackgroundBatch,
    ] {
        let work = chat_split_workload(prompt, output, priority).map_err(|e| e.1)?;
        assert!(work.context_tokens / work.parallel_slots >= prompt + output);
        let mut req = chat_worker_request(name, &path, stem, &work);
        let policy =
            SplitPolicy::from_str_lossy(&std::env::var("RUSTMESH_TEST_POLICY").unwrap_or_default());
        let mut plan =
            compute_file_split(req.model.clone(), nodes.clone(), policy, work.clone()).await?;
        if plan.uses_wan_peers {
            assert_ne!(policy, SplitPolicy::LanOnly);
            assert!(!split_still_fits(&plan, &local));
            apply_wan_batches(&mut req, &mut plan, None);
        } else {
            assert!(plan.stages.iter().all(|s| !s.is_wan));
        }
        let layout = plan
            .layout
            .as_ref()
            .ok_or("failed reading the GGUF tensor layout")?;
        assert!(layout.tensor_elements > 100_000_000_000);
        assert!(
            plan.ok && split_still_fits(&plan, &nodes),
            "{}",
            plan.rationale
        );
        assert_eq!(plan.policy, policy);
        let remote_only = apply_split(
            &mut req,
            &plan,
            work.clone(),
            SpawnOrigin::Chat { allow_hub: false },
        )
        .map_err(|_| "could not apply selected layout")?;
        assert!(remote_only && !plan.rpc_peers_ordered.is_empty());
        let port = RealProcessSupervisor::new().allocate_loopback_port(None)?;
        let launch = RealProcessSupervisor::build_launch_command_static(&req, port)?;
        let arg = |key: &str| {
            launch
                .args
                .windows(2)
                .find(|a| a[0] == key)
                .map(|a| a[1].as_str())
                .ok_or("launch flag absent")
        };
        assert!(!launch.uses_local_hub_gpu());
        assert_eq!(arg("--alias")?, stem);
        assert_eq!(arg("--ctx-size")?.parse::<u32>()?, work.context_tokens);
        assert_eq!(arg("--parallel")?.parse::<u32>()?, work.parallel_slots);
        assert_eq!(arg("--cache-type-k")?, arg("--cache-type-v")?);
        assert_eq!(
            arg("--cache-type-k")?,
            req.kv_cache_quant.as_deref().ok_or("no KV type")?
        );
        assert_eq!(arg("-fit")?, "off");
        assert_eq!(arg("--tensor-split")?, plan.rpc_first_tensor_split);
        assert!(arg("--rpc")? == plan.rpc_peers_ordered.join(","));
        assert_eq!(arg("--device")?.split(',').count(), plan.stages.len());
        let chunk = arg("--ubatch-size")?.parse::<u32>()?;
        if plan.uses_wan_peers {
            assert_eq!(chunk, plan.wan_amortization.recommended_ubatch_size);
        } else {
            assert_eq!(req.wan_amortize, None);
            assert!((128..=2048).contains(&chunk));
        }
        let order = plan
            .stages
            .iter()
            .map(|stage| peers.iter().position(|p| p.node.node_id == stage.node_id))
            .collect::<Option<Vec<_>>>()
            .ok_or("unregistered stage")?;
        // Numeric indices refer to this test's authenticated input. Never
        // include host identifiers, tunnel addresses or model paths.
        println!(
            "CHAT_PLAN {}",
            json!({
                "goal": work.goal, "order":order, "weights":arg("--tensor-split")?,
                "ngl":req.n_gpu_layers, "device":req.device, "ctx":work.context_tokens,
                "slots":work.parallel_slots, "chunk":chunk, "kv":req.kv_cache_quant,
                "host_gib":layout.input_host_gib+plan.host_ram_spill_gib, "wan_gib":layout.wan_weight_gib,
                "assigned_gib":plan.stages.iter().map(|s|s.assigned_gib).collect::<Vec<_>>(),
                "build":build, "wan_timeout_s":plan.wan_amortization.adaptive_load_timeout_secs,
                "pool_mib":(plan.pooled_selected_vram_gib * 1024.0) as u64,
                "required_mib":req.estimated_vram_mib,
            })
        );
        if layout.host_layers != 0 {
            assert_eq!(
                arg("--n-gpu-layers")?.parse::<usize>()?,
                layout.positions - layout.host_layers
            );
        }
        println!("build={build:?} {:?} elements={} admitted={}/{} local={} blocked={} slots={} ctx={} kv={} stages={} cpu_layers={} host_gib={:.3} wan_gib={:.3}",
            work.goal, layout.tensor_elements, nodes.len(), peers.len(), local.len(), occupied.len(),
            work.parallel_slots, work.context_tokens, arg("--cache-type-k")?, arg("--tensor-split")?,
            layout.host_layers, layout.input_host_gib + plan.host_ram_spill_gib, layout.wan_weight_gib);
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires a complete 100B+ local GGUF, suitable host memory and llama-server"]
async fn chat_uses_available_host_when_accelerators_excluded(
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::v2_features::{chat_split_workload, chat_worker_request};
    use rustmesh_core::wan_split_planner::plan_cpu_placement;

    let turns: Vec<Value> = serde_json::from_str(&std::env::var("RUSTMESH_TEST_CHAT_USAGE")?)?;
    let turn = turns.first().ok_or("missing recorded usage")?;
    let input = u32::try_from(turn["input_tokens"].as_u64().ok_or("missing prompt size")?)?;
    let output = u32::try_from(
        turn["body"]["max_tokens"]
            .as_u64()
            .ok_or("missing reply limit")?,
    )?;
    let path =
        std::path::PathBuf::from(std::env::var_os("RUSTMESH_TEST_GGUF").ok_or("missing model")?);
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("missing name")?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("missing alias")?;
    let mut work = chat_split_workload(input, output, ProjectPriorityTier::Tier1ForegroundProject)
        .map_err(|e| e.1)?;
    let cpu = plan_cpu_placement(&path, work.context_tokens, work.parallel_slots, "q8_0")?;
    let mut req = chat_worker_request(name, &path, stem, &work);
    let chat = SpawnOrigin::Chat { allow_hub: false };
    let plan = compute_file_split(
        req.model.clone(),
        Vec::new(),
        SplitPolicy::LanOnly,
        work.clone(),
    )
    .await?;
    let layout = plan.layout.as_ref().ok_or("missing model geometry")?;
    assert!(layout.tensor_elements > 100_000_000_000 && !plan.ok);
    work.max_host_layer_bytes = cpu.host_layer_bytes - 1;
    assert!(!fit_chat_on_host(&mut req, &plan, &work, chat).await);
    work.max_host_layer_bytes = cpu.host_layer_bytes;
    assert!(!fit_chat_on_host(&mut req, &plan, &work, SpawnOrigin::Operator).await);
    work.cooperative = true;
    assert!(!fit_chat_on_host(&mut req, &plan, &work, chat).await);
    work.cooperative = false;
    assert!(fit_chat_on_host(&mut req, &plan, &work, chat).await);
    let supervisor = Arc::new(Mutex::new(RealProcessSupervisor::new()));
    let started = Instant::now();
    let (summary, launch, pending) =
        RealProcessSupervisor::spawn_worker_lock_minimized(&supervisor, &req, 0)?;
    let has = |key: &str, value: &str| launch.args.windows(2).any(|p| p == [key, value]);
    assert!(!launch.uses_local_hub_gpu() && launch.rpc_peers.is_empty());
    assert!(has("--device", "none") && has("--n-gpu-layers", "0") && has("-fit", "off"));
    assert!(has("--cache-type-k", "q8_0") && has("--cache-type-v", "q8_0"));
    assert!(has("--ctx-size", &cpu.context_tokens.to_string()) && has("--parallel", "1"));
    let http = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    pending.wait(&http, 180).await?;
    assert!(pending.mark_ready_and_disarm(None));
    let route = supervisor
        .lock()
        .map_err(|_| "worker registry lock poisoned")?
        .peek_chat_route(stem, None, None, input + output, false)
        .ok_or("no route to ready CPU worker")?;
    let mut body = turn["body"].clone();
    body["model"] = json!(stem);
    let measured = crate::routes_inference::prompt_sizing::inspect(
        &supervisor,
        &route,
        Instant::now(),
        &body,
        input,
        Duration::from_secs(10),
    )
    .await;
    {
        let mut registry = supervisor
            .lock()
            .map_err(|_| "worker registry lock poisoned")?;
        registry.stop_worker(&summary.worker_id)?;
        assert!(registry.list_workers().is_empty());
    }
    let size = measured
        .map_err(|_| "template validation failed")?
        .ok_or("unknown slot")?;
    assert!(size.measured && size.input == input && size.fits(output));
    let topology = rustmesh_hw::detect_cpu_core_topology();
    println!(
        "HOST_ROUTE {}",
        json!({
            "elements":layout.tensor_elements,"host_gib":cpu.required_gib(),
            "blocks_bytes":cpu.host_layer_bytes,"slot":size.slot,"input":input,"reply":output,
            "logical":topology.logical_threads,"physical":topology.physical_cores,
            "recommended":topology.recommended_decode_threads(),"elapsed_ms":started.elapsed().as_millis(),
        })
    );
    Ok(())
}

pub(crate) async fn workers_stop_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let worker_id = payload
        .get("worker_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if worker_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "worker_id is required.",
            })),
        );
    }
    let sup_arc = Arc::clone(&st.supervisor);
    let wid_owned = worker_id.to_string();
    let (res, still_present) = tokio::task::spawn_blocking(move || {
        let mut sup = sup_arc.lock().unwrap_or_else(|p| p.into_inner());
        let r = sup.stop_worker(&wid_owned);
        let present = sup
            .list_workers()
            .into_iter()
            .any(|w| w.worker_id == wid_owned && w.alive);
        (r, present)
    })
    .await
    .unwrap_or_else(|e| (Err(format!("stop_worker task join error: {e}")), false));
    match res {
        Ok(stopped) => {
            // An explicit stop also releases the logical allocation. Keeping
            // it until the idle expiry makes a just-stopped model look busy.
            if !still_present {
                let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
                eng.worker_supervisor.remove_worker(worker_id);
            }
            let _ = st.ws_notify.send(());
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "stopped_worker": stopped,
                    "verification": {
                        "verified": !still_present,
                        "state": if !still_present { "verified" } else { "failed_postcondition" },
                        "method": "supervisor_process_reaped_and_unregistered",
                        "verified_at_epoch_ms": now_epoch_ms(),
                    },
                })),
            )
        }
        Err(err) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": err,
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

pub(crate) async fn acquire_lease_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let req = LeaseRequest {
        project_id: payload
            .get("project_id")
            .or_else(|| payload.get("project"))
            .and_then(Value::as_str)
            .unwrap_or("workstation_project")
            .to_string(),
        priority: ProjectPriorityTier::from_str_lossy(
            payload
                .get("priority_tier")
                .and_then(Value::as_str)
                .unwrap_or("tier1_foreground_project"),
        ),
        requested_model_weight_gb: payload
            .get("requested_model_weight_gb")
            .and_then(Value::as_f64)
            .or_else(|| {
                payload
                    .get("vram_mib")
                    .and_then(Value::as_f64)
                    .map(|mib| ((mib / 1024.0) * 100.0).round() / 100.0)
            })
            .unwrap_or(8.5),
        requested_context_tokens: payload
            .get("requested_context_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(8_192) as u32,
        allow_warm_resident_piggyback: payload
            .get("allow_warm_resident_piggyback")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        allow_lan_gpu_overflow: payload
            .get("allow_lan_gpu_overflow")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        ttl_seconds: payload
            .get("ttl_seconds")
            .and_then(Value::as_u64)
            .unwrap_or(120),
    };
    let yield_active = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
    let (divert_hub_training, hub_yield_temp_c, hub_thermal_latched, op_thresh) = st
        .patrol
        .lock()
        .map(|mut p| {
            let th = p.thresholds.clone();
            let latched = p.update_thermal_hysteresis_latch(
                &st.mesh_hub.identity.node_id,
                tel.gpu_temp_c,
                th.thermal_auto_yield_c,
                th.thermal_resume_c,
                now_epoch_s(),
            );
            (
                th.divert_training_from_hub,
                th.thermal_auto_yield_c,
                latched,
                th,
            )
        })
        .unwrap_or_else(|_| {
            (
                false,
                74,
                false,
                rustmesh_core::OperatorThresholds::default(),
            )
        });
    let pid_low = req.project_id.to_ascii_lowercase();
    let is_training_or_bg = matches!(req.priority, ProjectPriorityTier::Tier2BackgroundBatch)
        || pid_low.contains("train")
        || pid_low.contains("lora")
        || pid_low.contains("sft")
        || pid_low.contains("dpo")
        || pid_low.contains("rlvr")
        || pid_low.contains("forge");
    let force_divert_from_hub = is_training_or_bg
        && (divert_hub_training
            || yield_active
            || hub_thermal_latched
            || tel.gpu_temp_c >= hub_yield_temp_c);
    let effective_local_free_mib = if force_divert_from_hub {
        0
    } else {
        tel.free_vram_mib
    };
    let require_local_only = payload
        .get("require_local_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // Compute eligible peer and thermal hysteresis BEFORE acquiring `st.engine` (`P1-14` lock un-nesting!).
    let enrolled_peers = st.mesh_hub.registry.list_peers();
    let eligible_peer = enrolled_peers.iter().find(|peer| {
        if !peer.auth_verified || peer.last_tunnel_error.is_some() {
            return false;
        }
        if require_local_only
            && matches!(
                peer.node.interconnect,
                rustmesh_core::InterconnectTier::WifiOrWanOverlay
            )
        {
            return false;
        }
        if !is_training_or_bg {
            return true;
        }
        let pol = rustmesh_core::resolve_device_training_policy(
            &op_thresh,
            &peer.node.node_id,
            &peer.node.gpu_model,
            peer.node.total_vram_or_uma_mib,
            &peer.node.os_family,
            false,
        );
        let peer_trip = pol.thermal_pause_c.min(op_thresh.thermal_auto_yield_c);
        let peer_res = pol.thermal_resume_c.min(op_thresh.thermal_resume_c);
        let peer_latched = st
            .patrol
            .lock()
            .map(|mut p| {
                p.update_thermal_hysteresis_latch(
                    &peer.node.node_id,
                    peer.gpu_temp_c,
                    peer_trip,
                    peer_res,
                    now_epoch_s(),
                )
            })
            .unwrap_or(false);
        pol.allow_training && !peer_latched && peer.gpu_temp_c < peer_trip
    });
    let lan_peer_opt = eligible_peer.map(|first_peer| {
        (
            first_peer.node.node_id.as_str(),
            first_peer.node.usable_vram_mib,
            first_peer.node.mem_bandwidth_gbps,
        )
    });
    let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
    let grant = eng.lease_arbiter.acquire_lease_with_privacy(
        &req,
        effective_local_free_mib,
        !force_divert_from_hub && !tel.warm_residents.is_empty(),
        lan_peer_opt,
        require_local_only,
    );
    Json(json!({
        "ok": true,
        "diverted_from_hub": force_divert_from_hub,
        "grant": grant,
        "active_leases": eng.lease_arbiter.active_leases().len(),
    }))
}

pub(crate) async fn release_lease_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let lease_id = payload
        .get("lease_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
    let _ = eng.lease_arbiter.prune_expired_leases();
    let released = eng.lease_arbiter.release_lease(lease_id);
    Json(json!({
        "ok": released,
        "lease_id": lease_id,
        "active_leases": eng.lease_arbiter.active_leases().len(),
    }))
}

pub(crate) async fn plan_advanced_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let project_id = payload
        .get("project_id")
        .and_then(Value::as_str)
        .unwrap_or("interactive");
    let priority = ProjectPriorityTier::from_str_lossy(
        payload
            .get("priority_tier")
            .and_then(Value::as_str)
            .unwrap_or("tier0_realtime"),
    );
    let prompt = payload
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("Explain system status.");
    let strict_schema = payload
        .get("strict_schema_required")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let enrolled = st.mesh_hub.registry.enrolled_nodes();
    let lan_opt = enrolled.first().map(|first| {
        (
            first.node_id.as_str(),
            first.usable_vram_mib,
            first.fp16_tflops,
            first.mem_bandwidth_gbps,
            first.link_bandwidth_gbps,
            first.rtt_ms,
        )
    });

    let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
    Json(eng.plan_frontier_turn(
        project_id,
        priority,
        prompt,
        strict_schema,
        tel.free_vram_mib,
        &tel.warm_residents,
        lan_opt,
    ))
}

/// Extracts per-card OS-safe usable VRAM slices (MiB) across all local Hub GPUs in `tel.local_gpus`,
/// falling back cleanly to `[tel.wddm_safe_allocatable_mib]` when per-card telemetry is empty.
pub(crate) fn extract_hub_gpu_usable_slices(tel: &CachedWorkstationTelemetry) -> Vec<u64> {
    let per_card: Vec<u64> = tel
        .local_gpus
        .iter()
        .filter_map(|g| {
            let usable = if g.wddm_safe_mib > 0 {
                g.wddm_safe_mib
            } else {
                g.free_vram_mib
            };
            (usable > 0 || g.total_vram_mib > 0).then_some(usable)
        })
        .collect();
    if !per_card.is_empty() {
        per_card
    } else if tel.wddm_safe_allocatable_mib > 0 {
        vec![tel.wddm_safe_allocatable_mib]
    } else if tel.free_vram_mib > 0 {
        vec![tel.free_vram_mib]
    } else {
        Vec::new()
    }
}

/// Synthesizes an `RPC0`-first proportional `--tensor-split` string (`[RPC0..M, Hub_GPU0..K]`)
/// from each endpoint's and each local Hub GPU card's safe usable VRAM in MiB (reserving 1.2 GiB
/// RPC scratch per remote peer and 1.4 GiB display/scratch per local Hub GPU).
pub(crate) fn build_auto_rpc_first_tensor_split(
    peer_usable_mib: &[u64],
    hub_gpu_usable_mib: &[u64],
) -> Option<String> {
    if peer_usable_mib.is_empty() {
        return None;
    }
    let mut weights: Vec<String> = peer_usable_mib
        .iter()
        .map(|&mib| {
            let safe_gib = (mib.saturating_sub(1_200).max(1_024) as f64) / 1024.0;
            format!("{safe_gib:.1}")
        })
        .collect();
    for &hub_mib in hub_gpu_usable_mib {
        let safe_gib = (hub_mib.saturating_sub(1_400).max(1_024) as f64) / 1024.0;
        weights.push(format!("{safe_gib:.1}"));
    }
    (weights.len() >= 2).then(|| weights.join(","))
}

/// Guards against ggml-rpc ABI crashes when Hub `llama-server` and a peer's `ggml-rpc-server`
/// diverge beyond `MAX_TOLERATED_RPC_BUILD_SKEW` (10 builds).
pub(crate) fn check_rpc_peer_build_parity(
    hub_build: Option<u64>,
    peer_host: &str,
    peer_build: Option<u64>,
) -> Result<(), String> {
    let max_skew = rustmesh_core::engine_updater::MAX_TOLERATED_RPC_BUILD_SKEW;
    if let (Some(hb), Some(pb)) = (hub_build, peer_build) {
        if hb.abs_diff(pb) > max_skew {
            return Err(format!(
                "RPC ABI build skew: Hub llama-server is b{hb} while peer '{peer_host}' is b{pb} (max tolerated skew: {max_skew} builds)."
            ));
        }
    }
    Ok(())
}

// ============================================================================
// Speculative Speed & Parity Micro-Gate (Auto-Disable Negative Drafters)
// ============================================================================

fn active_spec_descriptor_from_args(args: &[String]) -> Option<String> {
    for (idx, a) in args.iter().enumerate() {
        if a == "--model-draft" {
            if let Some(d) = args.get(idx + 1) {
                let leaf = rustmesh_core::cross_os_file_name(d).to_ascii_lowercase();
                if !leaf.is_empty() {
                    return Some(format!("draft:{leaf}"));
                }
            }
        }
    }
    for (idx, a) in args.iter().enumerate() {
        if a == "--spec-type" {
            if let Some(st) = args.get(idx + 1) {
                let trimmed = st.trim();
                if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("none") {
                    return Some(format!("ngram:{trimmed}"));
                }
            }
        }
    }
    None
}

async fn run_24_token_spec_probe(
    http_client: &reqwest::Client,
    port: u16,
    model_alias: &str,
) -> Result<(f64, String, Option<u64>, Option<u64>), String> {
    let probe_nonce = &uuid::Uuid::new_v4().simple().to_string()[..8];
    let probe_prompt = format!(
        "[bench-nonce:{probe_nonce}] {}",
        rustmesh_core::SPEC_MICRO_GATE_CALIBRATION_PROMPT
    );
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let body = json!({
        "model": model_alias,
        "messages": [
            { "role": "user", "content": probe_prompt }
        ],
        "max_tokens": 24,
        "temperature": 0.0,
        "seed": 42,
        "stream": false,
        "cache_prompt": false,
    });
    let first_resp = http_client
        .post(&url)
        .timeout(Duration::from_secs(150))
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("probe HTTP error: {e}"))?;
    let resp = if matches!(first_resp.status().as_u16(), 400 | 422) {
        let _ = first_resp.bytes().await;
        let mut retry_body = body.clone();
        if let Some(obj) = retry_body.as_object_mut() {
            obj.remove("cache_prompt");
        }
        http_client
            .post(&url)
            .timeout(Duration::from_secs(150))
            .json(&retry_body)
            .send()
            .await
            .map_err(|e| format!("probe HTTP retry error: {e}"))?
    } else {
        first_resp
    };
    if !resp.status().is_success() {
        return Err(format!("probe returned HTTP {}", resp.status()));
    }
    let v: Value = resp
        .json()
        .await
        .map_err(|e| format!("probe JSON decode error: {e}"))?;
    let tok_s = v
        .pointer("/timings/predicted_per_second")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let text = v
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let offered = v.pointer("/timings/draft_n").and_then(Value::as_u64);
    let accepted = v
        .pointer("/timings/draft_n_accepted")
        .and_then(Value::as_u64);
    Ok((tok_s, text, accepted, offered))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_post_ready_speculative_micro_gate(
    st: &DaemonState,
    req: &SpawnWorkerRequest,
    launch: &process_supervisor::BuiltLaunchCommand,
    worker_id: &str,
    port: u16,
    instance: process_supervisor::WorkerInstance,
    default_gpu_name: &str,
    live_free_vram_mib: u64,
    known_llama_build: Option<u64>,
) {
    if !matches!(
        launch.engine,
        RealEngineKind::LlamaServer | RealEngineKind::LlamaServerRpc
    ) || req.skip_spec_micro_gate == Some(true)
        || req.force_speculative == Some(true)
    {
        return;
    }
    let Some(spec_desc) = active_spec_descriptor_from_args(&launch.args) else {
        return;
    };
    let gate_gpu = req
        .target_gpu_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_gpu_name)
        .to_string();
    let probed_build = known_llama_build.or_else(|| {
        rustmesh_core::probe_llama_binary_version(std::path::Path::new(&launch.program))
            .build_number
    });
    let cal_key = rustmesh_core::build_speculative_calibration_key(
        &gate_gpu,
        std::env::consts::OS,
        probed_build,
        &launch.resolved_model,
        &spec_desc,
    );
    let ledger_path = process_supervisor::speculative_calibration_ledger_path();
    let existing = rustmesh_core::SpeculativeCalibrationLedger::load_from_path(&ledger_path);
    if existing.entries.contains_key(&cal_key) {
        return;
    }

    let st_bg = st.clone();
    let req_bg = req.clone();
    let wid_bg = worker_id.to_string();
    let resolved_model_bg = launch.resolved_model.clone();
    let alias_bg = req
        .served_model_alias
        .clone()
        .unwrap_or_else(|| req.model.clone());

    tokio::spawn(async move {
        // Skip probing if real client requests have already started hitting this worker.
        let idle = || {
            st_bg
                .supervisor
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .idle_instance(&wid_bg, instance)
        };
        if !idle() {
            return;
        }
        let Ok((tok_s, _txt, Some(accepted), Some(offered))) =
            run_24_token_spec_probe(&st_bg.http_client, port, &alias_bg).await
        else {
            return;
        };
        if !idle() {
            return;
        }
        let Some(verdict) = rustmesh_core::evaluate_single_probe_speculative_health(
            &gate_gpu,
            std::env::consts::OS,
            probed_build,
            &resolved_model_bg,
            &spec_desc,
            tok_s,
            accepted,
            offered,
            current_epoch_s(),
        ) else {
            return;
        };
        let mut ledger = rustmesh_core::SpeculativeCalibrationLedger::load_from_path(&ledger_path);
        let admitted = verdict.admitted;
        ledger.record(verdict);
        let _ = ledger.save_atomic_to_path(&ledger_path);

        // Hot-respawn in plain mode (`--spec-type none`) if the drafter lost against hardware break-even
        // and the worker is still idle!
        if !admitted {
            let sup_stop = Arc::clone(&st_bg.supervisor);
            let wid_stop = wid_bg.clone();
            let stopped = tokio::task::spawn_blocking(move || {
                let mut sup = sup_stop.lock().unwrap_or_else(|p| p.into_inner());
                sup.idle_instance(&wid_stop, instance) && sup.stop_worker(&wid_stop).is_ok()
            })
            .await;
            if !matches!(stopped, Ok(true)) {
                return;
            }

            let mut fallback_req = req_bg;
            fallback_req.draft_model_path = None;
            fallback_req.spec_type = Some("none".to_string());
            fallback_req.port = Some(port);
            fallback_req.skip_spec_micro_gate = Some(true);

            let sup_respawn = Arc::clone(&st_bg.supervisor);
            if let Ok(Ok((_, _, guard))) = tokio::task::spawn_blocking(move || {
                RealProcessSupervisor::spawn_worker_lock_minimized(
                    &sup_respawn,
                    &fallback_req,
                    live_free_vram_mib,
                )
            })
            .await
            {
                if guard.wait(&st_bg.http_client, 45).await.is_ok() {
                    guard.mark_ready_and_disarm(None);
                }
                let _ = st_bg.ws_notify.send(());
            }
        }
    });
}

pub(crate) async fn workers_spec_gate_get_handler() -> Json<Value> {
    let path = process_supervisor::speculative_calibration_ledger_path();
    let ledger = rustmesh_core::SpeculativeCalibrationLedger::load_from_path(&path);
    let admitted_count = ledger.entries.values().filter(|v| v.admitted).count();
    let disabled_count = ledger.entries.values().filter(|v| !v.admitted).count();
    Json(json!({
        "ok": true,
        "ledger_path": path.display().to_string(),
        "min_required_speedup": rustmesh_core::DEFAULT_SPEC_MICRO_GATE_MIN_SPEEDUP,
        "entry_count": ledger.entries.len(),
        "admitted_count": admitted_count,
        "disabled_count": disabled_count,
        "entries": ledger.entries,
    }))
}

pub(crate) async fn workers_spec_gate_post_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let path = process_supervisor::speculative_calibration_ledger_path();
    let action = payload
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("evaluate_ab")
        .trim()
        .to_ascii_lowercase();

    match action.as_str() {
        "clear" => {
            let mut ledger = rustmesh_core::SpeculativeCalibrationLedger::load_from_path(&path);
            let removed = if let Some(key) = payload
                .get("calibration_key")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                usize::from(ledger.entries.remove(key).is_some())
            } else {
                let n = ledger.entries.len();
                ledger.entries.clear();
                n
            };
            ledger.updated_at_epoch_s = current_epoch_s();
            if let Err(e) = ledger.save_atomic_to_path(&path) {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "ok": false, "error": e })),
                );
            }
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "removed_entries": removed,
                    "remaining_entries": ledger.entries.len(),
                })),
            )
        }
        "probe_live_worker" => {
            let worker_id = payload
                .get("worker_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            let worker_opt = {
                let mut sup = st.supervisor.lock().unwrap_or_else(|p| p.into_inner());
                sup.list_workers()
                    .into_iter()
                    .find(|w| w.worker_id == worker_id && w.ready)
            };
            let Some(w) = worker_opt else {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({
                        "ok": false,
                        "error": format!("Ready worker '{worker_id}' not found."),
                    })),
                );
            };
            match run_24_token_spec_probe(&st.http_client, w.port, &w.served_model_alias).await {
                Ok((tok_s, txt, accepted, offered)) => {
                    let tel = st.telemetry_rx.borrow().clone();
                    let worker_gpu = payload
                        .get("gpu_model")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .or_else(|| {
                            if !w.uses_local_hub_gpu && !w.rpc_peers.is_empty() {
                                let peers = st.mesh_hub.registry.list_peers();
                                w.rpc_peers.iter().find_map(|rp| {
                                    let clean_rp = rp.trim();
                                    peers.iter().find_map(|p| {
                                        (p.local_rpc_tunnel_endpoint.as_deref() == Some(clean_rp))
                                            .then(|| p.node.gpu_model.trim())
                                            .filter(|g| !g.is_empty())
                                            .map(str::to_string)
                                    })
                                })
                            } else {
                                None
                            }
                        })
                        .unwrap_or_else(|| tel.gpu_device_name.clone());
                    let probed_build = match payload.get("engine_build").and_then(Value::as_u64) {
                        Some(b) => Some(b),
                        None => tokio::task::spawn_blocking(|| {
                            crate::process_supervisor::resolve_binary_path(
                                "RUSTMESH_LLAMA_SERVER_BIN",
                                "llama-server",
                            )
                            .and_then(|p| {
                                rustmesh_core::probe_llama_binary_version(std::path::Path::new(&p))
                                    .build_number
                            })
                        })
                        .await
                        .ok()
                        .flatten(),
                    };
                    let spec_desc = payload
                        .get("spec_descriptor")
                        .and_then(Value::as_str)
                        .unwrap_or("live_probe");
                    let verdict = match (accepted, offered) {
                        (Some(a), Some(o)) => {
                            rustmesh_core::evaluate_single_probe_speculative_health(
                                &worker_gpu,
                                std::env::consts::OS,
                                probed_build,
                                &w.resolved_model,
                                spec_desc,
                                tok_s,
                                a,
                                o,
                                current_epoch_s(),
                            )
                        }
                        _ => None,
                    };
                    if let Some(ref v) = verdict {
                        if payload
                            .get("persist")
                            .and_then(Value::as_bool)
                            .unwrap_or(true)
                        {
                            let mut ledger =
                                rustmesh_core::SpeculativeCalibrationLedger::load_from_path(&path);
                            ledger.record(v.clone());
                            let _ = ledger.save_atomic_to_path(&path);
                        }
                    }
                    (
                        StatusCode::OK,
                        Json(json!({
                            "ok": true,
                            "worker_id": w.worker_id,
                            "measured_tok_s": tok_s,
                            "accepted_tokens": accepted,
                            "offered_tokens": offered,
                            "sample_preview_len": txt.len(),
                            "verdict": verdict,
                        })),
                    )
                }
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "ok": false, "error": e })),
                ),
            }
        }
        _ => {
            let tel = st.telemetry_rx.borrow().clone();
            let gpu_model = payload
                .get("gpu_model")
                .and_then(Value::as_str)
                .unwrap_or(&tel.gpu_device_name);
            let os_family = payload
                .get("os_family")
                .and_then(Value::as_str)
                .unwrap_or(std::env::consts::OS);
            let engine_build = payload.get("engine_build").and_then(Value::as_u64);
            let model = payload.get("model").and_then(Value::as_str).unwrap_or("");
            let spec_descriptor = payload
                .get("spec_descriptor")
                .and_then(Value::as_str)
                .unwrap_or("");
            if model.trim().is_empty() || spec_descriptor.trim().is_empty() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": "'model' and 'spec_descriptor' are required for evaluate_ab.",
                    })),
                );
            }
            let plain_tok_s = payload
                .get("plain_tok_s")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let spec_tok_s = payload
                .get("spec_tok_s")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let plain_out = payload
                .get("plain_output")
                .and_then(Value::as_str)
                .unwrap_or("");
            let spec_out = payload
                .get("spec_output")
                .and_then(Value::as_str)
                .unwrap_or("");
            let accepted = payload.get("accepted_tokens").and_then(Value::as_u64);
            let offered = payload.get("offered_tokens").and_then(Value::as_u64);
            let min_ratio = payload
                .get("min_speedup_ratio")
                .and_then(Value::as_f64)
                .unwrap_or(rustmesh_core::DEFAULT_SPEC_MICRO_GATE_MIN_SPEEDUP);

            let verdict = rustmesh_core::evaluate_speculative_ab_micro_gate(
                gpu_model,
                os_family,
                engine_build,
                model,
                spec_descriptor,
                plain_tok_s,
                spec_tok_s,
                plain_out,
                spec_out,
                accepted,
                offered,
                min_ratio,
                current_epoch_s(),
            );
            if payload
                .get("persist")
                .and_then(Value::as_bool)
                .unwrap_or(true)
            {
                let mut ledger = rustmesh_core::SpeculativeCalibrationLedger::load_from_path(&path);
                ledger.record(verdict.clone());
                if let Err(e) = ledger.save_atomic_to_path(&path) {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "ok": false, "error": e, "verdict": verdict })),
                    );
                }
            }
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "verdict": verdict,
                })),
            )
        }
    }
}

/// `POST /v1/rustmesh/workers/pin`: Toggles a live managed worker between `PINNED` (`keep_warm=true`,
/// protected from idle reaping and automatic cluster hot-swap eviction) and `SWAPPABLE` (`keep_warm=false`).
pub(crate) async fn workers_pin_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let worker_id = payload
        .get("worker_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if worker_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "worker_id is required.",
            })),
        );
    }
    let keep_warm = payload
        .get("keep_warm")
        .or_else(|| payload.get("pinned"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let idle_ttl_secs = payload.get("idle_ttl_secs").and_then(Value::as_u64);
    let sup_arc = Arc::clone(&st.supervisor);
    let wid_owned = worker_id.to_string();
    let res = tokio::task::spawn_blocking(move || {
        let mut sup = sup_arc.lock().unwrap_or_else(|p| p.into_inner());
        sup.set_worker_pin(&wid_owned, keep_warm, idle_ttl_secs)
    })
    .await
    .unwrap_or_else(|e| Err(format!("set_worker_pin task join error: {e}")));

    match res {
        Ok(worker) => {
            crate::ws_stream::invalidate_ws_snapshot_cache();
            let _ = st.ws_notify.send(());
            let state_word = if worker.keep_warm { "pinned" } else { "swappable" };
            let msg = format!(
                "Worker '{}' ({}) is now {} (idle TTL: {}s).",
                worker.worker_id, worker.served_model_alias, state_word, worker.idle_ttl_secs
            );
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "worker": worker,
                    "message": msg,
                })),
            )
        }
        Err(err) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": err,
            })),
        ),
    }
}
