//! Observability, Prometheus `/metrics`, Cluster Diagnostics & Topology, Autonomous System Owner
//! Patrol, Peer Inventory/SafeAdmin, Swarm Planning & KV Auto-Tuning Routes.

use crate::*;
pub(crate) async fn metrics_handler(State(st): State<DaemonState>) -> impl IntoResponse {
    let tel = st.telemetry_rx.borrow().clone();
    let mut body = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let _ = eng.lease_arbiter.prune_expired_leases();
        eng.render_prometheus_metrics(tel.free_vram_mib)
    };
    let sup_metrics = Arc::clone(&st.supervisor);
    let os_workers = tokio::task::spawn_blocking(move || {
        let mut sup = sup_metrics.lock().unwrap_or_else(|p| p.into_inner());
        sup.list_workers()
    })
    .await
    .unwrap_or_default();
    let ready_count = os_workers.iter().filter(|w| w.ready).count();
    let total_os_reqs: u64 = os_workers.iter().map(|w| w.requests_served).sum();
    let quic_peers = st.mesh_hub.registry.list_peers();
    let quic_peer_count = quic_peers.len();
    let pooled_remote_healthy_mib: u64 = quic_peers
        .iter()
        .filter(|p| p.last_tunnel_error.is_none())
        .map(|p| p.node.usable_vram_mib)
        .sum();
    let pooled_total_healthy_mib = tel.free_vram_mib.saturating_add(pooled_remote_healthy_mib);
    let hub_total_ram_mib = rustmesh_hw::detect_host_total_ram_mib();
    let hub_free_ram_mib = rustmesh_hw::detect_host_free_ram_mib();
    let hub_tune = rustmesh_hw::synthesize_accelerator_tuning(
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let hub_moe_ram_mib = if hub_tune.supports_unified_memory_zero_copy {
        0
    } else {
        hub_free_ram_mib.saturating_sub(if hub_total_ram_mib >= 64 * 1024 { 4_608 } else { 3_072 })
    };
    let mut remote_total_ram_mib = 0u64;
    let mut remote_moe_ram_mib = 0u64;
    for p in quic_peers.iter().filter(|p| p.last_tunnel_error.is_none()) {
        if let Some(ref inv) = p.system_inventory {
            remote_total_ram_mib = remote_total_ram_mib.saturating_add(inv.total_ram_mib);
            let p_tune = rustmesh_hw::synthesize_accelerator_tuning(
                &p.node.gpu_model,
                p.node.total_vram_or_uma_mib,
                &p.node.os_family,
            );
            if !p_tune.supports_unified_memory_zero_copy {
                let res = if inv.total_ram_mib >= 64 * 1024 { 4_608 } else { 3_072 };
                remote_moe_ram_mib = remote_moe_ram_mib.saturating_add(inv.free_ram_mib.saturating_sub(res));
            }
        }
    }
    let cluster_total_ram_mib = hub_total_ram_mib.saturating_add(remote_total_ram_mib);
    let pooled_moe_ram_mib = hub_moe_ram_mib.saturating_add(remote_moe_ram_mib);
    let rt_sum = st.runtime_telemetry.summary_json();
    let stalls_total = rt_sum
        .get("event_loop_stalls_over_50ms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let rbac_denied = st
        .security
        .rbac_denied_total
        .load(std::sync::atomic::Ordering::Relaxed);
    let rate_limited = st
        .security
        .rate_limited_total
        .load(std::sync::atomic::Ordering::Relaxed);
    let audit_total = st
        .security
        .audit_entries_total
        .load(std::sync::atomic::Ordering::Relaxed);

    body.push_str(&format!(
        "\n# HELP rustmesh_managed_os_workers_active Live child OS inference worker processes supervised by rustmesh-daemon\n\
         # TYPE rustmesh_managed_os_workers_active gauge\n\
         rustmesh_managed_os_workers_active {}\n\
         # HELP rustmesh_managed_os_workers_ready Live ready child OS inference worker processes\n\
         # TYPE rustmesh_managed_os_workers_ready gauge\n\
         rustmesh_managed_os_workers_ready {}\n\
         # HELP rustmesh_managed_os_worker_requests_total Requests directly executed on RustMesh-managed OS inference workers\n\
         # TYPE rustmesh_managed_os_worker_requests_total counter\n\
         rustmesh_managed_os_worker_requests_total {}\n\
         # HELP rustmesh_enrolled_quic_peers Live encrypted QUIC TLS 1.3 mesh compute peers enrolled on this hub\n\
         # TYPE rustmesh_enrolled_quic_peers gauge\n\
         rustmesh_enrolled_quic_peers {}\n\
         # HELP rustmesh_pooled_healthy_vram_mib Total live free/usable VRAM pooled across local hub plus healthy QUIC peers\n\
         # TYPE rustmesh_pooled_healthy_vram_mib gauge\n\
         rustmesh_pooled_healthy_vram_mib {}\n\
         # HELP rustmesh_cluster_host_ram_total_mib Total physical Host RAM across local hub plus healthy QUIC peers\n\
         # TYPE rustmesh_cluster_host_ram_total_mib gauge\n\
         rustmesh_cluster_host_ram_total_mib {}\n\
         # HELP rustmesh_pooled_elastic_moe_ram_mib Unswapped UMA-safe Host RAM available for FreeToken q* and Magnitude Tier-2 MoE serving\n\
         # TYPE rustmesh_pooled_elastic_moe_ram_mib gauge\n\
         rustmesh_pooled_elastic_moe_ram_mib {}\n\
         # HELP rustmesh_local_gpu_wddm_spill_risk 1 when Windows WDDM physical VRAM watermark (>=85%) is active\n\
         # TYPE rustmesh_local_gpu_wddm_spill_risk gauge\n\
         rustmesh_local_gpu_wddm_spill_risk {}\n\
         # HELP rustmesh_local_gpu_external_vram_mib Unexplained external co-tenant VRAM usage detected via lock-free NVML\n\
         # TYPE rustmesh_local_gpu_external_vram_mib gauge\n\
         rustmesh_local_gpu_external_vram_mib {}\n\
         # HELP rustmesh_response_cache_hits_total Deterministic prompt response cache hits served in <1ms\n\
         # TYPE rustmesh_response_cache_hits_total counter\n\
         rustmesh_response_cache_hits_total {}\n\
         # HELP rustmesh_tokio_event_loop_stalls_total Cumulative Tokio event-loop scheduling lags exceeding 50ms\n\
         # TYPE rustmesh_tokio_event_loop_stalls_total counter\n\
         rustmesh_tokio_event_loop_stalls_total {}\n\
         # HELP rustmesh_rbac_denied_total Cumulative HTTP 401/403 authentication or insufficient-scope denials\n\
         # TYPE rustmesh_rbac_denied_total counter\n\
         rustmesh_rbac_denied_total {}\n\
         # HELP rustmesh_token_rate_limited_total Cumulative HTTP 429 per-token RPM quota rejections\n\
         # TYPE rustmesh_token_rate_limited_total counter\n\
         rustmesh_token_rate_limited_total {}\n\
         # HELP rustmesh_audit_chain_entries_total Cumulative BLAKE3 hash-chained audit.jsonl records\n\
         # TYPE rustmesh_audit_chain_entries_total counter\n\
         rustmesh_audit_chain_entries_total {}\n",
        os_workers.len(),
        ready_count,
        total_os_reqs,
        quic_peer_count,
        pooled_total_healthy_mib,
        cluster_total_ram_mib,
        pooled_moe_ram_mib,
        if tel.wddm_spill_risk { 1 } else { 0 },
        tel.external_vram_mib,
        st.response_cache
            .lock()
            .map(|c| c.hits)
            .unwrap_or(0),
        stalls_total,
        rbac_denied,
        rate_limited,
        audit_total,
    ));
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

pub(crate) async fn list_leases_handler(State(st): State<DaemonState>) -> Json<Value> {
    let leases = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let _ = eng.lease_arbiter.prune_expired_leases();
        eng.lease_arbiter.active_leases()
    };
    Json(json!({
        "ok": true,
        "active_lease_count": leases.len(),
        "active_leases": leases,
        "checked_at_utc": utc_now(),
    }))
}

/// Combines gateway-level active requests (`ordered_chaos.active_in_flight` and tracked
/// `LiveWorkloadTracker` entries) with active managed OS worker slots (`live_requests_running`),
/// taking the maximum so gateway-proxied requests are never double-counted yet active worker
/// generation never displays as `0 in flight`.
pub(crate) fn compute_effective_active_in_flight(
    ordered_chaos_in_flight: u64,
    workloads_active_count: u64,
    worker_requests_running: u64,
) -> u64 {
    ordered_chaos_in_flight
        .max(workloads_active_count)
        .max(worker_requests_running)
}

/// Non-blocking TTL-cached wrapper around `oob_recovery::secret_vault_status_json` so
/// `/v1/rustmesh/compute-state` and WS snapshots never run synchronous `std::fs::read_dir`
/// on a Tokio async worker thread.
fn cached_secret_vault_status_json(vault_dir: &std::path::Path) -> Value {
    struct CachedVaultStatus {
        captured_at: Option<Instant>,
        refreshing: bool,
        value: Value,
    }
    static VAULT_CACHE: std::sync::OnceLock<Mutex<std::collections::HashMap<PathBuf, CachedVaultStatus>>> =
        std::sync::OnceLock::new();
    let cache = VAULT_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    let key = vault_dir.to_path_buf();
    let default_val = json!({
        "backend": oob_recovery::active_secret_vault_backend_name(),
        "os_native_encryption": cfg!(any(target_os = "windows", target_os = "macos", target_os = "linux")),
        "sealed_entries_on_disk": 0,
    });
    let mut should_refresh = false;
    let current = {
        let mut map = cache.lock().unwrap_or_else(|p| p.into_inner());
        let entry = map.entry(key.clone()).or_insert_with(|| CachedVaultStatus {
            captured_at: None,
            refreshing: false,
            value: default_val,
        });
        let due = entry
            .captured_at
            .is_none_or(|ts| ts.elapsed() >= Duration::from_secs(5));
        if due && !entry.refreshing {
            entry.refreshing = true;
            should_refresh = true;
        }
        entry.value.clone()
    };
    if should_refresh {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let dir_bg = key.clone();
            handle.spawn(async move {
                let dir_scan = dir_bg.clone();
                let fresh = tokio::task::spawn_blocking(move || {
                    oob_recovery::secret_vault_status_json(&dir_scan)
                })
                .await
                .ok();
                let mut map = cache.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(entry) = map.get_mut(&dir_bg) {
                    if let Some(val) = fresh {
                        entry.value = val;
                    }
                    entry.captured_at = Some(Instant::now());
                    entry.refreshing = false;
                }
            });
        } else {
            let fresh = oob_recovery::secret_vault_status_json(&key);
            let mut map = cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = map.get_mut(&key) {
                entry.value = fresh.clone();
                entry.captured_at = Some(Instant::now());
                entry.refreshing = false;
            }
            return fresh;
        }
    }
    current
}

/// Non-blocking stale-while-revalidate cache for discovered local GGUF filenames so
/// `GET /v1/rustmesh/compute-state` and WebSocket snapshots NEVER stall waiting on
/// recursive filesystem scans or NTFS I/O spikes.
fn cached_discovered_gguf_names(st: &DaemonState) -> Vec<String> {
    struct CachedGgufNames {
        captured_at: Option<Instant>,
        refreshing: bool,
        names: Vec<String>,
    }
    static GGUF_NAMES_CACHE: std::sync::OnceLock<Mutex<CachedGgufNames>> =
        std::sync::OnceLock::new();
    let cache = GGUF_NAMES_CACHE.get_or_init(|| {
        Mutex::new(CachedGgufNames {
            captured_at: None,
            refreshing: false,
            names: Vec::new(),
        })
    });
    let mut should_refresh = false;
    let current = {
        let mut entry = cache.lock().unwrap_or_else(|p| p.into_inner());
        let due = entry
            .captured_at
            .is_none_or(|ts| ts.elapsed() >= Duration::from_secs(10));
        if due && !entry.refreshing {
            entry.refreshing = true;
            should_refresh = true;
        }
        entry.names.clone()
    };
    if should_refresh {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let scan_st = st.clone();
            handle.spawn(async move {
                let fresh = tokio::task::spawn_blocking(move || {
                    v2_features::discover_local_gguf_files(&scan_st)
                        .into_iter()
                        .map(|(name, _, _)| name)
                        .collect::<Vec<String>>()
                })
                .await
                .ok();
                let mut entry = cache.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(names) = fresh {
                    entry.names = names;
                }
                entry.captured_at = Some(Instant::now());
                entry.refreshing = false;
            });
        } else {
            let fresh: Vec<String> = v2_features::discover_local_gguf_files(st)
                .into_iter()
                .map(|(name, _, _)| name)
                .collect();
            let mut entry = cache.lock().unwrap_or_else(|p| p.into_inner());
            entry.names = fresh.clone();
            entry.captured_at = Some(Instant::now());
            entry.refreshing = false;
            return fresh;
        }
    }
    current
}

/// Non-blocking `try_lock()` snapshot of supervisor workers and occupied RPC endpoints so
/// `GET /v1/rustmesh/compute-state` never stalls behind an in-flight worker launch or teardown.
fn cached_supervisor_workers_snapshot(
    sup_arc: &Arc<Mutex<process_supervisor::RealProcessSupervisor>>,
) -> (
    Vec<process_supervisor::ManagedWorkerSummary>,
    std::collections::BTreeSet<String>,
) {
    type WorkerSnap = (
        Vec<process_supervisor::ManagedWorkerSummary>,
        std::collections::BTreeSet<String>,
    );
    static WORKER_SNAP_CACHE: std::sync::OnceLock<Mutex<std::collections::HashMap<usize, WorkerSnap>>> =
        std::sync::OnceLock::new();
    let cache = WORKER_SNAP_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    let key = Arc::as_ptr(sup_arc) as usize;
    if let Ok(mut sup) = sup_arc.try_lock() {
        let workers = sup.list_workers();
        let occupied = sup.occupied_rpc_endpoints();
        drop(sup);
        let snap = (workers.clone(), occupied.clone());
        let mut map = cache.lock().unwrap_or_else(|p| p.into_inner());
        if map.len() > 32 && !map.contains_key(&key) {
            map.clear();
        }
        map.insert(key, snap);
        return (workers, occupied);
    }
    cache
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&key)
        .cloned()
        .unwrap_or_default()
}

/// Live zero-mock summary of multimodal vision projector (`mmproj`) lifecycle & GPU VRAM usage.
pub(crate) fn build_vision_lifecycle_summary(
    managed_workers: &[process_supervisor::ManagedWorkerSummary],
    discovered_gguf_names: &[String],
) -> Value {
    let detected_mmproj_count = discovered_gguf_names
        .iter()
        .filter(|name| rustmesh_core::classify_gguf_model_role(name) == "vision_mmproj")
        .count();
    let active_vision: Vec<&process_supervisor::ManagedWorkerSummary> = managed_workers
        .iter()
        .filter(|w| w.alive && w.vision_mmproj_loaded)
        .collect();
    let active_vision_workers = active_vision.len();
    let retained_vision_vram_mib: u64 = active_vision
        .iter()
        .filter(|w| w.vision_lifecycle_mode == rustmesh_core::VisionLifecycleMode::PinnedGpu.as_str())
        .map(|w| w.vision_mmproj_vram_mib)
        .sum();
    let mode = if active_vision
        .iter()
        .any(|w| w.vision_lifecycle_mode == rustmesh_core::VisionLifecycleMode::PinnedGpu.as_str())
    {
        rustmesh_core::VisionLifecycleMode::PinnedGpu.as_str()
    } else if active_vision
        .iter()
        .any(|w| w.vision_lifecycle_mode == rustmesh_core::VisionLifecycleMode::CpuOffload.as_str())
    {
        rustmesh_core::VisionLifecycleMode::CpuOffload.as_str()
    } else {
        rustmesh_core::VisionLifecycleMode::OnDemandZeroVram.as_str()
    };
    json!({
        "mode": mode,
        "detected_mmproj_count": detected_mmproj_count,
        "active_vision_workers": active_vision_workers,
        "retained_vision_vram_mib": retained_vision_vram_mib,
    })
}

pub(crate) async fn global_compute_state_handler(State(st): State<DaemonState>) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let mut lan_peers = configured_lan_gpu_peers();
    let quic_peers = st.mesh_hub.registry.list_peers();
    for p in &quic_peers {
        if p.auth_verified && p.last_rpc_tunnel_error.is_none() {
            if let Some(ref ep) = p.local_rpc_tunnel_endpoint {
                if !lan_peers.contains(ep) {
                    lan_peers.push(ep.clone());
                }
            }
        }
    }
    let (managed_os_workers, occupied_rpc_endpoints) =
        cached_supervisor_workers_snapshot(&st.supervisor);
    let discovered_gguf_names = cached_discovered_gguf_names(&st);
    let vision_lifecycle = build_vision_lifecycle_summary(&managed_os_workers, &discovered_gguf_names);
    let (
        active_leases,
        completed_requests,
        ordered_chaos_in_flight,
        radix_hit_ratio,
        open_circuits,
        failovers,
        p50_ms,
        p95_ms,
    ) = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let _ = eng.lease_arbiter.prune_expired_leases();
        (
            eng.lease_arbiter.active_leases(),
            eng.completed_requests,
            eng.ordered_chaos.active_in_flight as u64,
            eng.radix_kv_tree.global_hit_ratio(),
            eng.circuit_breakers.open_count(now_epoch_s()),
            eng.peer_failovers_total,
            eng.latency_histogram.percentile_upper_bound_ms(0.50),
            eng.latency_histogram.percentile_upper_bound_ms(0.95),
        )
    };
    let worker_requests_running: u64 = managed_os_workers
        .iter()
        .filter(|w| w.alive)
        .map(|w| w.live_requests_running.unwrap_or(0))
        .sum();
    let mut live_workloads = st
        .workloads
        .lock()
        .map(|w| w.snapshot())
        .unwrap_or_else(|_| json!({"active_count": 0, "active_jobs": [], "recent_jobs": []}));
    let workloads_active_count = live_workloads
        .get("active_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let active_in_flight = compute_effective_active_in_flight(
        ordered_chaos_in_flight,
        workloads_active_count,
        worker_requests_running,
    );
    if let Some(obj) = live_workloads.as_object_mut() {
        obj.insert("active_count".to_string(), json!(active_in_flight));
        obj.insert(
            "gateway_in_flight".to_string(),
            json!(ordered_chaos_in_flight.max(workloads_active_count)),
        );
        obj.insert(
            "worker_requests_running".to_string(),
            json!(worker_requests_running),
        );
    }
    let min_bg_vram_mib = if tel.total_vram_mib > 0 {
        (tel.total_vram_mib / 2).clamp(4_096, 14_000)
    } else {
        8_192
    };
    let yield_snapshot = st
        .yield_state
        .lock()
        .map(|y| y.clone())
        .unwrap_or_default();
    let now_s = now_epoch_s();
    let (op_thresh, open_notifs, hub_thermal_latched, peer_thermal_latches) = st
        .patrol
        .lock()
        .map(|mut p| {
            let th = p.thresholds.clone();
            let hub_latched = p.update_thermal_hysteresis_latch(
                &st.mesh_hub.identity.node_id,
                tel.gpu_temp_c,
                th.thermal_auto_yield_c,
                th.thermal_resume_c,
                now_s,
            );
            let mut peer_map = std::collections::BTreeMap::new();
            for peer in &quic_peers {
                let pol = rustmesh_core::resolve_device_training_policy(
                    &th,
                    &peer.node.node_id,
                    &peer.node.gpu_model,
                    peer.node.total_vram_or_uma_mib,
                    &peer.node.os_family,
                    false,
                );
                let peer_trip = pol.thermal_pause_c.min(th.thermal_auto_yield_c);
                let peer_res = pol.thermal_resume_c.min(th.thermal_resume_c);
                let latched = p.update_thermal_hysteresis_latch(
                    &peer.node.node_id,
                    peer.gpu_temp_c,
                    peer_trip,
                    peer_res,
                    now_s,
                );
                peer_map.insert(peer.node.node_id.clone(), latched);
            }
            (th, p.open_notification_count(), hub_latched, peer_map)
        })
        .unwrap_or_else(|_| {
            (
                rustmesh_core::OperatorThresholds::default(),
                0,
                false,
                std::collections::BTreeMap::new(),
            )
        });
    let hub_thermal_block = hub_thermal_latched
        || tel.gpu_temp_c >= op_thresh.thermal_warn_c
        || tel.thermal_throttling;
    let divert_training =
        op_thresh.divert_training_from_hub || yield_snapshot.enabled || hub_thermal_block;
    let hub_training_blocked_reason: Option<String> = if op_thresh.divert_training_from_hub {
        Some("divert_training_from_hub_policy_active".to_string())
    } else if hub_thermal_latched {
        Some(format!(
            "hub_gpu_thermal_cooldown_latch({}C > {}C resume)",
            tel.gpu_temp_c, op_thresh.thermal_resume_c
        ))
    } else if hub_thermal_block {
        Some(format!(
            "hub_gpu_thermal_guard({}C >= {}C warn)",
            tel.gpu_temp_c, op_thresh.thermal_warn_c
        ))
    } else if yield_snapshot.enabled {
        Some(format!("hub_gpu_yielded({})", yield_snapshot.reason))
    } else {
        None
    };
    let effective_local_safe_allocatable_mib = if divert_training {
        0
    } else {
        tel.wddm_safe_allocatable_mib
    };
    let safe_for_background_training_now = !divert_training
        && !hub_thermal_latched
        && active_leases.is_empty()
        && tel.free_vram_mib >= min_bg_vram_mib
        && tel.gpu_util_pct < 35;
    let hub_training_policy = rustmesh_core::resolve_device_training_policy(
        &op_thresh,
        &st.mesh_hub.identity.node_id,
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
        true,
    );
    let mut per_device_training_policies = vec![json!({
        "node_id": st.mesh_hub.identity.node_id,
        "display_name": "Primary Hub",
        "role": "hub",
        "gpu_model": tel.gpu_device_name,
        "total_vram_mib": tel.total_vram_mib,
        "gpu_temp_c": tel.gpu_temp_c,
        "thermal_cooldown_latched": hub_thermal_latched,
        "training_allowed_now": hub_training_policy.allow_training && !divert_training && !hub_thermal_latched,
        "policy": hub_training_policy,
    })];
    for p in &quic_peers {
        let pol = rustmesh_core::resolve_device_training_policy(
            &op_thresh,
            &p.node.node_id,
            &p.node.gpu_model,
            p.node.total_vram_or_uma_mib,
            &p.node.os_family,
            false,
        );
        let peer_trip = pol.thermal_pause_c.min(op_thresh.thermal_auto_yield_c);
        let peer_latched = peer_thermal_latches.get(&p.node.node_id).copied().unwrap_or(false);
        per_device_training_policies.push(json!({
            "node_id": p.node.node_id,
            "display_name": rustmesh_core::friendly_node_display_name(&p.node.node_id, &p.node.hostname),
            "role": "peer",
            "gpu_model": p.node.gpu_model,
            "total_vram_mib": p.node.total_vram_or_uma_mib,
            "gpu_temp_c": p.gpu_temp_c,
            "thermal_cooldown_latched": peer_latched,
            "training_allowed_now": p.last_tunnel_error.is_none() && pol.allow_training && !peer_latched && p.gpu_temp_c < peer_trip,
            "policy": pol,
        }));
    }
    let recommended_training_peer = quic_peers
        .iter()
        .filter(|p| {
            let pol = rustmesh_core::resolve_device_training_policy(
                &op_thresh,
                &p.node.node_id,
                &p.node.gpu_model,
                p.node.total_vram_or_uma_mib,
                &p.node.os_family,
                false,
            );
            let peer_trip = pol.thermal_pause_c.min(op_thresh.thermal_auto_yield_c);
            let peer_latched = peer_thermal_latches.get(&p.node.node_id).copied().unwrap_or(false);
            p.last_tunnel_error.is_none()
                && pol.allow_training
                && !peer_latched
                && p.gpu_temp_c < peer_trip
        })
        .max_by_key(|p| p.node.usable_vram_mib)
        .map(|p| {
            json!({
                "node_id": p.node.node_id,
                "display_name": rustmesh_core::friendly_node_display_name(&p.node.node_id, &p.node.hostname),
                "gpu_model": p.node.gpu_model,
                "usable_vram_mib": p.node.usable_vram_mib,
                "gpu_temp_c": p.gpu_temp_c,
                "connection_route": p.connection_route,
            })
        });
    let healthy_quic_peers = quic_peers
        .iter()
        .filter(|p| p.last_tunnel_error.is_none())
        .count();
    let stale_quic_peers = quic_peers.iter().filter(|p| p.stale).count();
    let emitted_at_epoch_ms = crate::now_epoch_ms();
    let local_gpu_sample_age_ms = if tel.sampled_at_epoch_ms > 0 {
        Some(emitted_at_epoch_ms.saturating_sub(tel.sampled_at_epoch_ms))
    } else {
        None
    };
    let local_gpu_count = tel.local_gpus.len();
    let mut available_engines =
        crate::process_supervisor::RealProcessSupervisor::discover_available_engines_async().await;
    crate::process_supervisor::RealProcessSupervisor::describe_freetoken_route(
        &mut available_engines, &op_thresh.freetoken);
    let remote_healthy_vram_mib: u64 = quic_peers
        .iter()
        .filter(|p| p.last_tunnel_error.is_none())
        .map(|p| p.node.usable_vram_mib)
        .sum();
    let total_cluster_vram_mib: u64 = tel.total_vram_mib.saturating_add(
        quic_peers
            .iter()
            .filter(|p| p.last_tunnel_error.is_none())
            .map(|p| p.node.total_vram_or_uma_mib)
            .sum::<u64>(),
    );
    let total_pooled_healthy_vram_mib = tel.free_vram_mib.saturating_add(remote_healthy_vram_mib);

    // Compute UMA-safe pooled Elastic MoE Host RAM (Tier-2 RAM for FreeToken q*, Magnitude, and PLE offload;
    // excludes Unified Memory nodes where RAM is already counted inside `total_vram_or_uma_mib`).
    let hub_tune = rustmesh_hw::synthesize_accelerator_tuning(
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let hub_total_ram_mib = rustmesh_hw::detect_host_total_ram_mib();
    let hub_free_ram_mib = rustmesh_hw::detect_host_free_ram_mib();
    let hub_reserve_mib: u64 = if hub_total_ram_mib >= 64 * 1024 { 4_608 } else { 3_072 };
    let hub_elastic_moe_ram_mib = if hub_tune.supports_unified_memory_zero_copy {
        0
    } else {
        hub_free_ram_mib.saturating_sub(hub_reserve_mib)
    };
    let mut remote_total_ram_mib: u64 = 0;
    let mut remote_elastic_moe_ram_mib: u64 = 0;
    for p in quic_peers.iter().filter(|p| p.last_tunnel_error.is_none()) {
        let p_tune = rustmesh_hw::synthesize_accelerator_tuning(
            &p.node.gpu_model,
            p.node.total_vram_or_uma_mib,
            &p.node.os_family,
        );
        if let Some(ref inv) = p.system_inventory {
            remote_total_ram_mib = remote_total_ram_mib.saturating_add(inv.total_ram_mib);
            if !p_tune.supports_unified_memory_zero_copy {
                let p_res: u64 = if inv.total_ram_mib >= 64 * 1024 { 4_608 } else { 3_072 };
                remote_elastic_moe_ram_mib =
                    remote_elastic_moe_ram_mib.saturating_add(inv.free_ram_mib.saturating_sub(p_res));
            }
        }
    }
    let total_cluster_host_ram_mib = hub_total_ram_mib.saturating_add(remote_total_ram_mib);
    let pooled_elastic_moe_free_ram_mib =
        hub_elastic_moe_ram_mib.saturating_add(remote_elastic_moe_ram_mib);
    let hub_cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(8);

    let is_uma = hub_tune.supports_unified_memory_zero_copy;
    let vram_guard_label = rustmesh_core::vram_guard_label_for_os(std::env::consts::OS, is_uma);
    let zero_orphan_guard = rustmesh_hw::is_zero_orphan_guard_supported() || tel.win32_job_object_active;
    let local_gpus_snapshot = tel.local_gpus.clone();
    let local_gpu_json = json!({
        "device": tel.gpu_device_name,
        "name": tel.gpu_device_name,
        "os_family": std::env::consts::OS,
        "vram_guard_label": vram_guard_label,
        "total_mib": tel.total_vram_mib,
        "total_vram_mib": tel.total_vram_mib,
        "used_mib": tel.used_vram_mib,
        "free_mib": tel.free_vram_mib,
        "free_vram_mib": tel.free_vram_mib,
        "safe_allocatable_mib": effective_local_safe_allocatable_mib,
        "utilization_pct": tel.gpu_util_pct,
        "temperature_c": tel.gpu_temp_c,
        "power_draw_w": tel.gpu_power_w,
        "telemetry_source": tel.telemetry_source,
        "thermal_throttling": tel.thermal_throttling,
        "power_capped": tel.power_capped,
        "external_vram_mib": tel.external_vram_mib,
        "wddm_spill_risk": tel.wddm_spill_risk,
        "external_heavy_load": tel.external_heavy_load,
        "wddm_watermark_mib": tel.wddm_watermark_mib,
        "wddm_safe_allocatable_mib": tel.wddm_safe_allocatable_mib,
        "wddm_guard_reason": tel.wddm_guard_reason,
        "zero_orphan_process_guard": zero_orphan_guard,
        "win32_job_object_zero_orphan_guard": tel.win32_job_object_active,
        "cotenant_eviction_policy": "never_evict_external_residents",
        "gpus": tel.local_gpus,
        "gpu_count": local_gpu_count,
        "sample_age_ms": local_gpu_sample_age_ms,
    });

    let (rc_entries, rc_hits, rc_misses) = st
        .response_cache
        .lock()
        .map(|c| (c.entries.len(), c.hits, c.misses))
        .unwrap_or((0, 0, 0));

    Json(json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "hub_pubkey_hex": st.mesh_hub.identity.pubkey_hex,
        "os_family": std::env::consts::OS,
        "vram_guard_label": vram_guard_label,
        "zero_orphan_process_guard": zero_orphan_guard,
        "peer_stale_threshold_secs": rustmesh_core::PEER_HEARTBEAT_STALE_SECS,
        "emitted_at_epoch_ms": emitted_at_epoch_ms,
        "local_gpu_sample_age_ms": local_gpu_sample_age_ms,
        "uptime_seconds": st.started_at.elapsed().as_secs(),
        "service": "rustmesh-global-compute-broker",
        "available_engines": available_engines,
        "local_gpus": local_gpus_snapshot,
        "local_gpu_count": local_gpu_count,
        "local_host": {
            "cpu_logical_cores": hub_cpu_cores,
            "total_ram_mib": hub_total_ram_mib,
            "free_ram_mib": hub_free_ram_mib,
            "elastic_moe_safe_free_ram_mib": hub_elastic_moe_ram_mib,
        },
        "security_summary": {
            "rbac": st.security.status_json(),
            "alert_webhook": st.alert_webhook.status_json(),
            "oob_secret_vault": cached_secret_vault_status_json(
                &oob_recovery::default_oob_vault_dir(&st.oob_config_path),
            ),
        },
        "local_gpu": local_gpu_json,
        "response_cache": {
            "entries": rc_entries,
            "hits": rc_hits,
            "misses": rc_misses,
        },
        "yield_local_gpu": yield_snapshot,
        "divert_training_from_hub": op_thresh.divert_training_from_hub,
        "hub_training_blocked_reason": hub_training_blocked_reason,
        "recommended_training_peer": recommended_training_peer,
        "per_device_training_policies": per_device_training_policies,
        "thermal_thresholds_c": {
            "warn": op_thresh.thermal_warn_c,
            "auto_yield": op_thresh.thermal_auto_yield_c,
            "resume": op_thresh.thermal_resume_c,
            "critical": op_thresh.thermal_critical_c,
            "hub_cooldown_latched": hub_thermal_latched,
        },
        "active_in_flight": active_in_flight,
        "live_workloads": live_workloads,
        "sticky_kv": st.sticky_kv_slots.lock().map(|s| s.snapshot()).unwrap_or_else(|_| json!({})),
        "total_cluster_vram_mib": total_cluster_vram_mib,
        "total_pooled_healthy_vram_mib": total_pooled_healthy_vram_mib,
        "total_cluster_host_ram_mib": total_cluster_host_ram_mib,
        "pooled_elastic_moe_free_ram_mib": pooled_elastic_moe_free_ram_mib,
        "healthy_quic_peer_count": healthy_quic_peers,
        "stale_quic_peer_count": stale_quic_peers,
        "warm_vram_residents": tel.warm_residents,
        "catalog_on_disk_models": tel.on_disk_models,
        "connected_lan_gpu_peers": lan_peers,
        "enrolled_quic_mesh_peers": quic_peers,
        "lan_gpu_peer_connected": !lan_peers.is_empty(),
        "active_lease_count": active_leases.len(),
        "active_leases": active_leases,
        "managed_os_workers": managed_os_workers,
        "vision_lifecycle": vision_lifecycle,
        "managed_chat_pid_pin": true,
        "attached_endpoints": crate::attached_endpoints::snapshot(),
        "occupied_rpc_endpoints": occupied_rpc_endpoints,
        "completed_requests": completed_requests,
        "radix_kv_hit_ratio": (radix_hit_ratio * 10_000.0).round() / 10_000.0,
        "open_circuit_breakers": open_circuits,
        "peer_failovers_total": failovers,
        "latency_p50_ms": p50_ms,
        "latency_p95_ms": p95_ms,
        "open_notification_count": open_notifs,
        "safe_for_background_training_now": safe_for_background_training_now,
        "checked_at_utc": utc_now(),
    }))
}

fn catalog_endpoints_list() -> Vec<Value> {
    vec![
        json!({"category": "Inference Gateway", "method": "POST", "path": "/v1/chat/completions", "live_get": false, "description": "Unified OpenAI-compatible chat gateway (real SSE streaming, VTC/MLFQ/EDF/DRF scheduler, CRLF->LF normalisation, local-only fail-closed privacy, automatic Lyapunov+Preble feedback)"}),
        json!({"category": "Inference Gateway", "method": "POST", "path": "/v1/embeddings", "live_get": false, "description": "OpenAI-compatible local embeddings endpoint"}),
        json!({"category": "Inference Gateway", "method": "GET", "path": "/v1/models", "live_get": true, "description": "Live inventory of local warm models, managed RPC workers, QUIC peer models, and rustmesh-auto"}),
        json!({"category": "Inference Gateway", "method": "GET", "path": "/v1/rustmesh/models/local", "live_get": true, "description": "Discovered on-disk GGUF catalog available for instant local or QUIC peer remote-serve deployment"}),
        json!({"category": "Peer Orchestrator", "method": "POST", "path": "/v1/rustmesh/orchestrate", "live_get": false, "description": "Peer-reviewed Lyapunov DPP + Preble (ICLR '25) + Helix (ASPLOS '25) + Llumnix (OSDI '24) + Parallax/PRP placement engine"}),
        json!({"category": "Peer Orchestrator", "method": "GET", "path": "/v1/rustmesh/orchestrator/state", "live_get": true, "description": "Live per-peer Lyapunov virtual queues (SLO deficit, thermal, VRAM pressure) and Preble prefix-cache count"}),
        json!({"category": "Peer Orchestrator", "method": "POST", "path": "/v1/rustmesh/orchestrator/feedback", "live_get": false, "description": "Closed-loop latency, throughput, thermal, VRAM, and prefix telemetry ingestion"}),
        json!({"category": "Scheduler & Leases", "method": "GET", "path": "/v1/rustmesh/scheduler", "live_get": true, "description": "Ordered Chaos queue depth, AIMD concurrency limit, EDF rescues, and per-project VTC/DRF fairness ledgers"}),
        json!({"category": "Scheduler & Leases", "method": "GET", "path": "/v1/rustmesh/circuits", "live_get": true, "description": "Per-peer circuit breaker state and failover health"}),
        json!({"category": "Scheduler & Leases", "method": "GET", "path": "/v1/rustmesh/leases", "live_get": true, "description": "Active TTL-swept multi-project GPU VRAM leases"}),
        json!({"category": "Scheduler & Leases", "method": "POST", "path": "/v1/rustmesh/leases/acquire", "live_get": false, "description": "Acquire an explicit timed VRAM lease with co-tenant protection"}),
        json!({"category": "Scheduler & Leases", "method": "POST", "path": "/v1/rustmesh/leases/release", "live_get": false, "description": "Release a held GPU VRAM lease immediately"}),
        json!({"category": "QUIC Mesh & Planning", "method": "GET", "path": "/v1/rustmesh/mesh/peers", "live_get": true, "description": "Enrolled encrypted QUIC TLS 1.3 peers, live smoothed RTT, thermals, and localhost RPC/OpenAI tunnel ports"}),
        json!({"category": "QUIC Mesh & Planning", "method": "POST", "path": "/v1/rustmesh/peers/serve", "live_get": false, "description": "Command a peer over QUIC to pull (BLAKE3 verified) & serve a GGUF natively on its own GPU via encrypted OpenAI tunnel (3x-4x higher TPS than remote RPC!)"}),
        json!({"category": "QUIC Mesh & Planning", "method": "POST", "path": "/v1/rustmesh/peers/stop", "live_get": false, "description": "Stop a peer's remotely commanded native local llama-server over QUIC and release 100% of its VRAM"}),
        json!({"category": "QUIC Mesh & Planning", "method": "GET", "path": "/v1/rustmesh/mesh/ticket", "live_get": true, "description": "Mint an Ed25519-signed, TLS-certificate-pinned join ticket & copyable join command"}),
        json!({"category": "QUIC Mesh & Planning", "method": "POST", "path": "/v1/rustmesh/mesh/plan", "live_get": false, "description": "Halda heterogeneous multi-device layer placement across Windows, Linux, and Apple Silicon"}),
        json!({"category": "QUIC Mesh & Planning", "method": "POST", "path": "/v1/rustmesh/mesh/pipeline", "live_get": false, "description": "Parallax two-phase dynamic pipeline & prima.cpp PRP tensor-split planner"}),
        json!({"category": "QUIC Mesh & Planning", "method": "POST", "path": "/v1/rustmesh/mesh/split-research-plan", "live_get": false, "description": "2027 PipeSpec asymmetric speculative split + TAH-Quant Walsh-Hadamard activation compression planner"}),
        json!({"category": "QUIC Mesh & Planning", "method": "POST", "path": "/v1/rustmesh/smart-fit/plan", "live_get": false, "description": "Smart Fit estimates for local, remote, and tiered placement. Use plan/split for automatic cooperative admission."}),
        json!({"category": "QUIC Mesh & Planning", "method": "POST", "path": "/v1/rustmesh/plan/split", "live_get": false, "description": "File-backed cooperative LAN and WAN placement with workload objectives, per-device estimates and engine ordering"}),
        json!({"category": "QUIC Mesh & Planning", "method": "POST", "path": "/v1/rustmesh/moe-plan", "live_get": false, "description": "Hybrid CPU RAM + GPU VRAM MoE expert offload planner"}),
        json!({"category": "QUIC Mesh & Planning", "method": "POST", "path": "/v1/rustmesh/plan-advanced", "live_get": false, "description": "Full frontier turn planner (RouteLLM cascade, RadixKV, Sarathi chunked prefill, Leviathan speculative depth)"}),
        json!({"category": "Managed OS Workers", "method": "GET", "path": "/v1/rustmesh/workers", "live_get": true, "description": "Live supervised OS worker processes (PIDs, ports, keep_warm pin, RPC peers, idle timers)"}),
        json!({"category": "Managed OS Workers", "method": "POST", "path": "/v1/rustmesh/workers/spawn", "live_get": false, "description": "Spawn a managed native CUDA llama-server / llama_server_rpc / WSL SGLang / vLLM worker"}),
        json!({"category": "Managed OS Workers", "method": "POST", "path": "/v1/rustmesh/workers/stop", "live_get": false, "description": "Stop a managed worker cleanly and release pooled GPU VRAM"}),
        json!({"category": "Managed OS Workers", "method": "POST", "path": "/v1/rustmesh/workers/retire-idle", "live_get": false, "description": "Trigger immediate sweep of expired non-pinned idle workers"}),
        json!({"category": "Managed OS Workers", "method": "POST", "path": "/v1/rustmesh/rpc/probe", "live_get": false, "description": "Pre-flight TCP reachability & RTT probe for RPC endpoints"}),
        json!({"category": "Hardware & Engines", "method": "GET", "path": "/v1/rustmesh/compute-state", "live_get": true, "description": "Master cluster telemetry snapshot (local GPU, pooled VRAM, peers, leases, p50/p95 latency)"}),
        json!({"category": "Hardware & Engines", "method": "GET", "path": "/v1/rustmesh/engines", "live_get": true, "description": "Detected native CUDA/RPC/WSL2/Rust inference engine capabilities & build numbers"}),
        json!({"category": "Hardware & Engines", "method": "GET", "path": "/v1/rustmesh/engines/updates", "live_get": true, "description": "Compare installed llama.cpp build against latest GitHub Release & check GGUF architecture/PLE offload compatibility"}),
        json!({"category": "Hardware & Engines", "method": "POST", "path": "/v1/rustmesh/engines/upgrade", "live_get": false, "description": "Atomic SHA-256 verified llama.cpp upgrade for Hub + synchronized QUIC peer rollout with automatic rollback"}),
        json!({"category": "Hardware & Engines", "method": "GET", "path": "/v1/rustmesh/gpu-hacks", "live_get": true, "description": "2027 community low-level GPU acceleration & QuixiCore kernel profiles for hub & peers"}),
        json!({"category": "Hardware & Engines", "method": "GET", "path": "/v1/rustmesh/hardware/matrix", "live_get": true, "description": "Universal 13-family cross-vendor hardware support matrix (NVIDIA Pascal GTX 1080/1080 Ti -> Blackwell RTX 5090 + CMP, AMD RDNA 2-4/Strix Halo/CDNA 3-4, Intel Arc B580/A770, Apple Silicon) & active tuning env vars"}),
        json!({"category": "Hardware & Engines", "method": "GET", "path": "/v1/rustmesh/hardware/auto-tune", "live_get": true, "description": "Probes live GPU (or simulates ?gpu=...&vram_mib=...&os=...) and returns the exact auto-applied env vars, flags, community speed hacks & tiered MoE plan"}),
        json!({"category": "Hardware & Engines", "method": "GET", "path": "/v1/rustmesh/models/recommend", "live_get": true, "description": "Match the 12-model 2026-2027 frontier catalog to any GPU, VRAM, and host RAM pool (supports ?gpu=...&vram_mib=...&ram_mib=...)"}),
        json!({"category": "Hardware & Engines", "method": "GET", "path": "/v1/rustmesh/hardware-profiles", "live_get": true, "description": "2026/2027 budget unlocked GPU catalog ranked by HBM2/GDDR6X bandwidth per dollar"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/v1/rustmesh/ws", "live_get": false, "description": "Real-time WebSocket push telemetry for native Studio and tray (?scope=studio|tray)"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/v1/rustmesh/endpoints", "live_get": true, "description": "This live machine-readable API & endpoint catalog"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/v1/rustmesh/openapi.json", "live_get": true, "description": "OpenAPI 3.1.0 machine-readable schema for the RustMesh native orchestration & OpenAI-compatible gateway"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/v1/rustmesh/telemetry/flight-report", "live_get": true, "description": "Live structured black-box flight recorder weakness and performance report"}),
        json!({"category": "Observability & Roadmap", "method": "POST", "path": "/v1/rustmesh/telemetry/export-bundle", "live_get": false, "description": "Pull encrypted peer flight logs over QUIC and export a fleet-wide Markdown & JSON analysis bundle"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/v1/rustmesh/diagnostics", "live_get": true, "description": "Live cluster topology graph, per-node VRAM/TFLOPS/BW contribution %, QUIC packet stats, memory efficiency score & auto-aging bottleneck advisor"}),
        json!({"category": "Observability & Roadmap", "method": "POST", "path": "/v1/rustmesh/diagnostics/advisories/dismiss", "live_get": false, "description": "Acknowledge and archive static hardware/OS tips while keeping live transient incidents active"}),
        json!({"category": "Observability & Roadmap", "method": "POST", "path": "/v1/rustmesh/diagnostics/advisories/restore", "live_get": false, "description": "Restore all archived or aged-off static hardware tips back into the active view"}),
        json!({"category": "Autonomous Fleet Operator", "method": "GET", "path": "/v1/rustmesh/operator/oob-profiles", "live_get": true, "description": "List redacted out-of-band recovery profiles (SSH key, WinRM, Wake-on-LAN MAC) used by Fleet Health Monitor when an endpoint drops off QUIC"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/operator/oob-profiles", "live_get": false, "description": "Register or update an operator-authorised out-of-band recovery profile (SSH/WinRM/WOL) for automatic dropped-endpoint reconfiguration & rejoin"}),
        json!({"category": "Autonomous Fleet Operator", "method": "GET", "path": "/v1/rustmesh/patrol/state", "live_get": true, "description": "Live proactive Fleet Health Monitor status, routines, thresholds, notifications, optional Autonomous Diagnostics & event history"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/patrol/run", "live_get": false, "description": "Trigger an immediate proactive patrol, self-healing & optional Autonomous Diagnostics cycle"}),
        json!({"category": "Autonomous Fleet Operator", "method": "GET", "path": "/v1/rustmesh/operator/config", "live_get": true, "description": "Inspect live Fleet Health Monitor thresholds, patrol interval & optional Autonomous Diagnostics settings"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/operator/config", "live_get": false, "description": "Update proactive thresholds, patrol cadence, and optional Autonomous Diagnostics configuration"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/operator/advisor/test", "live_get": false, "description": "Run an immediate live health-check prompt through the configured Autonomous Diagnostics model"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/operator/advisor/prove", "live_get": false, "description": "Run the compiled-in 60-scenario Autonomous Diagnostics self-test suite across any local or peer model"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/operator/traces/clear", "live_get": false, "description": "Clear local scrubbed Autonomous Diagnostics trace history on disk"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/telemetry/export-anonymous", "live_get": false, "description": "Export an inspectable zero-PII anonymous telemetry bundle locally"}),
        json!({"category": "Autonomous Fleet Operator", "method": "GET", "path": "/v1/rustmesh/operator/notifications", "live_get": true, "description": "List proactive user escalations and higher-approval tickets raised by the Fleet Health Monitor"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/operator/notifications/resolve", "live_get": false, "description": "Approve (and execute) or dismiss a Fleet Health Monitor escalation or approval ticket"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/operator/chaos-gauntlet", "live_get": false, "description": "Run the 1,000-scenario deterministic chaos fault-injection verifier against the Fleet Health Monitor"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/operator/benchmark", "live_get": false, "description": "Run the 2,000-scenario / 15-family multi-step Goal-Chaining benchmark (Pass^3 repeatability)"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/operator/known-peers/forget", "live_get": false, "description": "Forget a permanently retired offline machine from Fleet Health Monitor dropout tracking"}),
        json!({"category": "Autonomous Fleet Operator", "method": "GET", "path": "/v1/rustmesh/patrol/training-export", "live_get": true, "description": "Export up to 10,000 structured SFT/DPO SysAdmin training trajectories to fine-tune a small fast Fleet Operator model"}),
        json!({"category": "Autonomous Fleet Operator", "method": "GET", "path": "/v1/rustmesh/peers/inventory", "live_get": true, "description": "Deep chassis/motherboard/BIOS/CPU/RAM/SSD/NIC/cached-shards inventory of all peers over encrypted QUIC (zero WinRM/SSH)"}),
        json!({"category": "Autonomous Fleet Operator", "method": "POST", "path": "/v1/rustmesh/peers/admin", "live_get": false, "description": "Execute a strictly allowlisted SafeAdminAction over encrypted QUIC"}),
        json!({"category": "Scaling & Memory", "method": "POST", "path": "/v1/rustmesh/swarm/plan", "live_get": false, "description": "Plan BitTorrent-style P2P BLAKE3 chunked GGUF shard swarm across Hub + peers holding cached shards"}),
        json!({"category": "Scaling & Memory", "method": "POST", "path": "/v1/rustmesh/kv/autotune", "live_get": false, "description": "Auto-tune KV-cache quantisation (f16 -> q8_0/q4_0), power-of-2 context bucket & dynamic GGUF quant"}),
        json!({"category": "Acceleration & Fleet", "method": "GET", "path": "/v1/rustmesh/yield", "live_get": true, "description": "Inspect Yield Local GPU mode (co-tenant ML training protection on Primary Hub)"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/yield", "live_get": false, "description": "Toggle 1-click Yield Local GPU mode: drains RustMesh local workers and steers 100% inference to remote peers"}),
        json!({"category": "Acceleration & Fleet", "method": "GET", "path": "/v1/rustmesh/kv/slots", "live_get": true, "description": "Sticky KV slot affinity table & OpenAI prompt_cache_key token savings"}),
        json!({"category": "Acceleration & Fleet", "method": "GET", "path": "/v1/rustmesh/horizon-kv/status", "live_get": true, "description": "Live HorizonKV O(1)-VRAM & Direct-IO NVMe L4 accelerator status and persisted cold-resume sessions"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/horizon-kv/plan", "live_get": false, "description": "Calculate exact Stock O(T) vs HorizonKV O(1) GPU VRAM & Direct-IO NVMe L4 footprint up to 1M+ context"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/horizon-kv/bench", "live_get": false, "description": "Run live Direct-IO NVMe L4 + CUDA PTX / Metal / SIMD QBox needle recall & cold-resume benchmark"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/horizon-kv/sessions/delete", "live_get": false, "description": "Delete a persisted HorizonKV cold-resume NVMe session cleanly"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/betelgeuse/plan", "live_get": false, "description": "Plan Betelgeuse BasinKV 512K host-backed NVFP4 KV cache, bounded-VRAM MoE expert cache & DFlash2 speedup"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/strata/plan", "live_get": false, "description": "Plan parallel hot-expert GPU + Host-RAM MoE execution with lossless MTP vs NVIDIA DFlash2 speculative drafting"}),
        json!({"category": "Acceleration & Fleet", "method": "GET", "path": "/v1/rustmesh/connect", "live_get": true, "description": "One-command explicit connection recipes for Codex CLI, OpenCode & Cursor"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/fleet/update", "live_get": false, "description": "Zero-WinRM Ed25519+BLAKE3 signed binary self-update streamed directly to peers over encrypted QUIC 11436"}),
        json!({"category": "Acceleration & Fleet", "method": "GET", "path": "/v1/rustmesh/app/updates", "live_get": true, "description": "Check latest published GitHub Release for RustMesh app updates with 15-minute cache and host OS/arch asset matching"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/app/updates/stage", "live_get": false, "description": "Download, strictly SHA-256 verify against SHA256SUMS.txt, Zip/Tar-Slip guard, and stage RustMesh app binaries for atomic restart apply"}),
        json!({"category": "Acceleration & Fleet", "method": "GET", "path": "/v1/rustmesh/models/catalog", "live_get": true, "description": "Curated 2026/2027 GGUF + DFlash2 drafter Model Hub catalog with live on-disk detection"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/models/pull", "live_get": false, "description": "Resumable background Hugging Face GGUF + DFlash2 pull with BLAKE3 verification"}),
        json!({"category": "Acceleration & Fleet", "method": "GET", "path": "/v1/rustmesh/models/pulls", "live_get": true, "description": "Live progress of background Hugging Face model downloads"}),
        json!({"category": "Acceleration & Fleet", "method": "GET", "path": "/v1/rustmesh/models/fleet", "live_get": true, "description": "Real-time cluster model matrix across Hub watched folders and peer QUIC caches"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/models/register-dir", "live_get": false, "description": "Watch an additional local or NAS GGUF directory for real-time discovery and QUIC shard sync"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/models/unregister-dir", "live_get": false, "description": "Stop watching a registered model directory without deleting files on disk"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/models/delete", "live_get": false, "description": "Delete a GGUF model on Hub, clear cached copies on peers, or prune orphaned peer cache files"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/models/sync", "live_get": false, "description": "Replicate a Hub GGUF model to one or all fitting peers over encrypted QUIC BBR + BLAKE3"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/models/sync/policy", "live_get": false, "description": "Toggle automatic background replication of VRAM-fit models when peers are idle"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/benchmark/run", "live_get": false, "description": "Run live cluster A/B speed & power efficiency benchmark (tok/s, TTFT, tok/Joule) across active nodes"}),
        json!({"category": "Acceleration & Fleet", "method": "GET", "path": "/v1/rustmesh/benchmark/last", "live_get": true, "description": "Retrieve latest cluster A/B benchmark results"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/disaggregated/plan", "live_get": false, "description": "Plan live DistServe 2-stage Prefill->Decode handoff across Primary Hub and GPU peers"}),
        json!({"category": "Acceleration & Fleet", "method": "POST", "path": "/v1/rustmesh/disaggregated/execute", "live_get": false, "description": "Execute live 2-stage DistServe Prefill->Decode across high-TFLOPS and high-bandwidth cluster GPUs"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/v1/rustmesh/roadmap", "live_get": true, "description": "Current hub telemetry, peer inventory and supervised worker observations. Performance gains require benchmark evidence."}),
        json!({"category": "Observability & Roadmap", "method": "POST", "path": "/mcp", "live_get": false, "description": "Streamable HTTP Model Context Protocol (MCP 2025-03-26) JSON-RPC 2.0 endpoint (supports ?read_only=1 and RBAC Bearer auth)"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/metrics", "live_get": true, "description": "Prometheus text exposition format (VRAM, pooled VRAM, latency histograms, scheduler, Lyapunov orchestrator)"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/health", "live_get": true, "description": "Daemon health & version check"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/livez", "live_get": true, "description": "Lightweight liveness probe"}),
        json!({"category": "Observability & Roadmap", "method": "GET", "path": "/readyz", "live_get": true, "description": "Lightweight readiness probe"}),
    ]
}

pub(crate) async fn endpoints_catalog_handler() -> Json<Value> {
    let endpoints = catalog_endpoints_list();
    Json(json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "base_url": RUSTMESH_DEFAULT_DAEMON_URL,
        "total_endpoints": endpoints.len(),
        "endpoints": endpoints,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) fn build_openapi_31_spec() -> Value {
    let mut paths = serde_json::Map::new();
    for ep in catalog_endpoints_list() {
        let Some(path) = ep.get("path").and_then(Value::as_str) else {
            continue;
        };
        let method = ep
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or("GET")
            .to_ascii_lowercase();
        let desc = ep
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("RustMesh API operation");
        let tag = ep
            .get("category")
            .and_then(Value::as_str)
            .unwrap_or("General");

        let mut op = serde_json::Map::new();
        op.insert("tags".to_string(), json!([tag]));
        op.insert("summary".to_string(), json!(desc));
        if method == "post" {
            op.insert(
                "requestBody".to_string(),
                json!({
                    "required": false,
                    "content": {
                        "application/json": {
                            "schema": { "type": "object" }
                        }
                    }
                }),
            );
        }
        op.insert(
            "responses".to_string(),
            json!({
                "200": {
                    "description": "Operation succeeded",
                    "content": {
                        "application/json": {
                            "schema": { "type": "object" }
                        }
                    }
                }
            }),
        );

        let entry = paths
            .entry(path.to_string())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        if let Some(obj) = entry.as_object_mut() {
            obj.insert(method, Value::Object(op));
        }
    }

    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "RustMesh Distributed GPU Compute & Orchestration API",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Local OpenAI-compatible inference gateway and native RustMesh cluster orchestration, placement, GPU lease, and telemetry API.",
            "license": {
                "name": "Apache-2.0",
                "identifier": "Apache-2.0"
            }
        },
        "servers": [
            {
                "url": RUSTMESH_DEFAULT_DAEMON_URL,
                "description": "Local RustMesh Hub"
            }
        ],
        "components": {
            "securitySchemes": {
                "bearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "Optional scoped RustMesh RBAC token when API authentication is enabled."
                }
            }
        },
        "paths": Value::Object(paths)
    })
}

pub(crate) async fn openapi_spec_handler() -> Json<Value> {
    Json(build_openapi_31_spec())
}

pub(crate) async fn roadmap_status_handler(State(st): State<DaemonState>) -> Json<Value> {
    let peers = st.mesh_hub.registry.list_peers();
    let telemetry = st.telemetry_rx.borrow().clone();
    let telemetry_fresh = telemetry.sampled_at_epoch_ms > 0
        && crate::now_epoch_ms().saturating_sub(telemetry.sampled_at_epoch_ms) < 12_000;
    let sup_rm = Arc::clone(&st.supervisor);
    let workers = tokio::task::spawn_blocking(move || {
        sup_rm
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .list_workers()
    })
    .await
    .unwrap_or_default();
    let healthy_peers = peers.iter().filter(|p| {
        p.auth_verified && !p.stale && p.last_tunnel_error.is_none()
            && p.last_rpc_tunnel_error.is_none()
    }).count();
    // This response describes current observations. Release notes and suggested
    // upgrades cannot establish measured acceleration on the running system.
    let software_observed = vec![
        json!({
            "id": "hub-telemetry", "title": "Hub telemetry",
            "impact": if telemetry.gpu_device_name.is_empty() {
                "No accelerator reported".to_string()
            } else {
                format!("{} reported by the hub", telemetry.gpu_device_name)
            },
            "status": if telemetry.gpu_device_name.is_empty() { "UNAVAILABLE" } else if telemetry_fresh { "REPORTED" } else { "STALE" },
            "version": env!("CARGO_PKG_VERSION"),
        }),
        json!({
            "id": "encrypted-peers", "title": "Enrolled mesh peers",
            "impact": format!("{healthy_peers} authenticated, fresh peers without reported tunnel errors out of {} enrolled", peers.len()),
            "status": "OBSERVED", "version": env!("CARGO_PKG_VERSION"),
        }),
        json!({
            "id": "managed-workers", "title": "Managed model workers",
            "impact": format!("{} ready out of {} supervised workers", workers.iter().filter(|w| w.ready).count(), workers.len()),
            "status": "OBSERVED", "version": env!("CARGO_PKG_VERSION"),
        }),
    ];
    let hardware_observed: Vec<Value> = peers.iter().map(|p| {
        let healthy = p.auth_verified && !p.stale && p.last_tunnel_error.is_none()
            && p.last_rpc_tunnel_error.is_none();
        json!({
            "id": p.node.node_id,
            "title": rustmesh_core::friendly_node_display_name(&p.node.node_id, &p.node.hostname),
            "expected_gain": "Performance gain has not been measured by this observation.",
            "hardware_requirement": p.node.gpu_model,
            "live_detected_state": format!("{} on {} with {} MiB advertised usable memory",
                p.node.gpu_model, p.node.os_family, p.node.usable_vram_mib),
            "link_bandwidth_gbps": (p.node.link_bandwidth_gbps > 0.0 && p.node.link_bandwidth_gbps.is_finite())
                .then_some(p.node.link_bandwidth_gbps),
            "rtt_ms": (p.node.rtt_ms > 0.0 && p.node.rtt_ms.is_finite()).then_some(p.node.rtt_ms),
            "status": if p.stale { "STALE" } else if healthy { "OBSERVED" } else { "DEGRADED" },
            "auto_detection_rule": "Current enrolled peer report. Memory fit and engine eligibility require model planning.",
        })
    }).collect();

    Json(json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "software_optimisations": software_observed,
        "optional_hardware_speedups": hardware_observed,
        "performance_verified": false,
        "checked_at_utc": utc_now(),
    }))
}

#[cfg(test)]
mod active_in_flight_tests {
    use super::*;

    #[test]
    fn effective_active_in_flight_tracks_gateway_and_worker_without_double_counting() {
        assert_eq!(compute_effective_active_in_flight(0, 0, 0), 0);
        assert_eq!(compute_effective_active_in_flight(1, 1, 1), 1);
        assert_eq!(compute_effective_active_in_flight(0, 1, 0), 1);
        assert_eq!(compute_effective_active_in_flight(0, 0, 2), 2);
        assert_eq!(compute_effective_active_in_flight(3, 2, 1), 3);
    }

    #[test]
    fn workload_activity_guard_increments_and_returns_to_zero_on_drop() {
        let workloads = Arc::new(Mutex::new(persistence::LiveWorkloadTracker::default()));
        let (ws_tx, mut ws_rx) = tokio::sync::broadcast::channel::<()>(8);
        {
            workloads.lock().unwrap().start(
                "req-live-1",
                "studio",
                "tier0_realtime",
                "local-model",
                "hub-local",
                true,
            );
            let _ = ws_tx.send(());
            let active_now = workloads
                .lock()
                .unwrap()
                .snapshot()
                .get("active_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            assert!(
                compute_effective_active_in_flight(0, active_now, 0) >= 1,
                "active_in_flight must be >= 1 while request guard is live"
            );
            assert!(ws_rx.try_recv().is_ok());

            struct DropCleanup {
                workloads: Arc<Mutex<persistence::LiveWorkloadTracker>>,
                ws_tx: tokio::sync::broadcast::Sender<()>,
            }
            impl Drop for DropCleanup {
                fn drop(&mut self) {
                    self.workloads.lock().unwrap().finish("req-live-1", 42, 12, "OK");
                    let _ = self.ws_tx.send(());
                }
            }
            let _guard = DropCleanup {
                workloads: Arc::clone(&workloads),
                ws_tx: ws_tx.clone(),
            };
        }
        let after_drop = workloads
            .lock()
            .unwrap()
            .snapshot()
            .get("active_count")
            .and_then(Value::as_u64)
            .unwrap_or(99);
        assert_eq!(compute_effective_active_in_flight(0, after_drop, 0), 0);
        assert!(ws_rx.try_recv().is_ok());
    }

    #[test]
    fn openapi_31_spec_is_valid_and_hides_excluded_vendor_listings() {
        let spec = build_openapi_31_spec();
        assert_eq!(spec["openapi"], "3.1.0");
        assert!(spec["paths"].get("/v1/chat/completions").is_some());
        assert!(spec["paths"].get("/v1/rustmesh/compute-state").is_some());
        assert!(spec["paths"].get("/v1/rustmesh/openapi.json").is_some());
        assert!(spec["paths"].get("/v1/rustmesh/app/updates").is_some());
        assert!(spec["paths"].get("/v1/rustmesh/app/updates/stage").is_some());
        assert!(spec["paths"].get("/v1/messages").is_none());
        let text = spec.to_string().to_ascii_lowercase();
        assert!(!text.contains("anthropic"));
        assert!(!text.contains("claude"));
    }

    #[test]
    fn vision_lifecycle_reports_zero_vram_when_idle_and_real_vram_when_gpu_pinned() {
        let files = vec![
            "Alpha4-26B-Q4_K_M.gguf".to_string(),
            "mmproj-Alpha4-26B-BF16.gguf".to_string(),
        ];
        // Zero active vision workers -> on_demand_zero_vram with 0 MiB retained VRAM
        let idle = build_vision_lifecycle_summary(&[], &files);
        assert_eq!(idle["mode"], json!("on_demand_zero_vram"));
        assert_eq!(idle["detected_mmproj_count"], json!(1));
        assert_eq!(idle["active_vision_workers"], json!(0));
        assert_eq!(idle["retained_vision_vram_mib"], json!(0));

        // Active CPU-offloaded vision worker -> still 0 MiB retained GPU VRAM
        let cpu_worker = process_supervisor::ManagedWorkerSummary {
            worker_id: "vision-ondemand-1".into(),
            context_tokens_per_slot: Some(8_192),
            engine: process_supervisor::RealEngineKind::LlamaServer,
            pid: 1234,
            port: 11440,
            base_url: "http://127.0.0.1:11440/v1".into(),
            served_model_alias: "Alpha4-26B".into(),
            resolved_model: "Alpha4-26B-Q4_K_M.gguf".into(),
            rpc_peers: Vec::new(),
            applied_optimisations: Vec::new(),
            estimated_vram_mib: 8_192,
            idle_ttl_secs: 45,
            keep_warm: false,
            idle_seconds: 0,
            uptime_seconds: 10,
            readiness_elapsed_ms: None,
            readiness_timeout_secs: None,
            ready: true,
            alive: true,
            requests_served: 1,
            win32_job_protected: true,
            uses_local_hub_gpu: true,
            vision_mmproj_loaded: true,
            vision_lifecycle_mode: "cpu_offload".into(),
            vision_mmproj_vram_mib: 0,
            metrics_age_ms: None,
            last_completion: None,
            recent_completions: None,
            live_prompt_tok_s: None,
            live_decode_tok_s: None,
            live_kv_cache_usage_pct: None,
            live_requests_running: None,
            live_requests_waiting: None,
            live_prefix_cache_hit_pct: None,
        };
        let cpu_lc = build_vision_lifecycle_summary(std::slice::from_ref(&cpu_worker), &files);
        assert_eq!(cpu_lc["mode"], json!("cpu_offload"));
        assert_eq!(cpu_lc["active_vision_workers"], json!(1));
        assert_eq!(cpu_lc["retained_vision_vram_mib"], json!(0));

        // Active GPU-pinned vision worker -> reports exact projector MiB
        let mut gpu_worker = cpu_worker;
        gpu_worker.vision_lifecycle_mode = "pinned_gpu".into();
        gpu_worker.vision_mmproj_vram_mib = 842;
        let gpu_lc = build_vision_lifecycle_summary(&[gpu_worker], &files);
        assert_eq!(gpu_lc["mode"], json!("pinned_gpu"));
        assert_eq!(gpu_lc["active_vision_workers"], json!(1));
        assert_eq!(gpu_lc["retained_vision_vram_mib"], json!(842));
    }
}

