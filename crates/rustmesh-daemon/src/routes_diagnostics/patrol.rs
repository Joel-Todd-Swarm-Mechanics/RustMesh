use crate::*;
use rustmesh_core::friendly_node_display_name;
use super::fixer_advisor::run_mesh_specialist_advisor_if_needed;

/// Auto-recovery and operator actions share the worker supervisor's endpoint
/// reservations. An RPC restart disconnects every layer already loaded there.
pub(super) async fn guarded_peer_admin(
    st: &DaemonState,
    node_id: &str,
    action: SafeAdminAction,
) -> Result<(bool, String, String, String, String), String> {
    if matches!(action, SafeAdminAction::HealLoopbackRpc) {
        let registry = st.mesh_hub.registry.clone();
        let node_id = node_id.to_owned();
        let (restart, session) = RealProcessSupervisor::reserve_rpc_restart_target(
            &st.supervisor, || registry.rpc_restart_target(&node_id),
        )?;
        // The bounded operation owns its reservation even if the HTTP/patrol
        // caller is cancelled after the peer has received the restart command.
        return tokio::spawn(async move {
            let _restart = restart;
            registry.execute_peer_safe_admin_for_session(&node_id, session, action).await
        }).await.map_err(|e| format!("RPC restart task failed: {e}"))?;
    }
    st.mesh_hub.registry.execute_peer_safe_admin(node_id, action).await
}

/// Persists `SystemOwnerPatrolEngine` atomically off the Tokio worker thread (zero mutex hold during disk I/O).
pub(super) async fn persist_patrol_state_async(st: &DaemonState, serialized: String) {
    let Some(rt_dir) = st.oob_config_path.parent().map(PathBuf::from) else {
        return;
    };
    let ep_path = rt_dir.join("system_owner_episodes.json");
    let _guard = st.persist_lock.lock().await;
    let _ = tokio::task::spawn_blocking(move || {
        let _ = std::fs::create_dir_all(&rt_dir);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = ep_path.with_extension(format!("json.{}.{}.tmp", std::process::id(), nanos));
        if std::fs::write(&tmp, serialized).is_ok() {
            let _ = std::fs::rename(&tmp, &ep_path);
        }
    })
    .await;
}

/// True ONLY when Hub GPU telemetry reports a real physical GPU with at least one non-zero
/// live reading (temperature, free VRAM, or external VRAM). Rejects `0°C / 0 MiB` sensor stalls
/// and timeout fallback snapshots before any WDDM spill or auto-yield decision can fire.
/// True when a peer's RPC tunnel error is an intentional GPU reservation for a warm/JIT local
/// OpenAI model rather than a crashed loopback `rpc-server`. Patrol must NOT fire
/// `heal_loopback_rpc` restart storms against intentionally reserved peers.
pub(crate) fn is_intentional_rpc_reservation(err: Option<&str>) -> bool {
    matches!(err.map(str::trim), Some("peer_gpu_reserved_for_idle_model"))
}

pub(crate) fn has_valid_hub_gpu_telemetry(
    total_vram_mib: u64,
    gpu_temp_c: u32,
    free_vram_mib: u64,
    external_vram_mib: u64,
) -> bool {
    total_vram_mib > 0 && (gpu_temp_c > 0 || free_vram_mib > 0 || external_vram_mib > 0)
}

/// True ONLY when Hub WDDM `>= 84%` physical VRAM usage requires autonomous operator intervention:
/// - valid non-zero GPU telemetry (`total_vram_mib > 0` and live temp/free/external reading > 0), AND
/// - `active_local_workers == 0` with real external pressure (`external_vram_mib >= 2_048` or `free_vram_mib < 768`),
/// - `has_retirable_idle` (an expired TTL worker can actually be swept by `retire_idle_workers`),
/// - `external_vram_mib >= 3_072` (`>= 3 GiB` external co-tenant competing alongside our worker), OR
/// - `free_vram_mib < 768` (`>= 97%` physical exhaustion).
///
/// Prevents RustMesh's own active `keep_warm` / `q*` large-MoE workers (`85-92%` VRAM) and
/// `0°C / 0 MiB` telemetry stalls from triggering false yields or red Sentinel Radar alarms!
pub(crate) fn is_actionable_hub_wddm_patrol_risk(
    tel_wddm_spill_risk: bool,
    active_local_workers: usize,
    has_retirable_idle: bool,
    external_vram_mib: u64,
    free_vram_mib: u64,
    total_vram_mib: u64,
    gpu_temp_c: u32,
) -> bool {
    tel_wddm_spill_risk
        && has_valid_hub_gpu_telemetry(total_vram_mib, gpu_temp_c, free_vram_mib, external_vram_mib)
        && ((active_local_workers == 0 && external_vram_mib >= 2_048)
            || has_retirable_idle
            || external_vram_mib >= 3_072
            || free_vram_mib < 768)
}

/// Grace window (seconds) after the last completed request on a peer during which
/// `flush_idle_local_serve` must defer below `thermal_critical_c` so multi-turn or batched
/// workloads are never assassinated during the brief gap between consecutive API turns.
pub(crate) const PEER_RECENT_SERVE_GRACE_SECS: u64 = 120;

pub(crate) fn should_defer_peer_thermal_flush(
    peer_active_now: u64,
    recent_activity_age_s: Option<u64>,
    peer_temp_c: u32,
    crit_c: u32,
) -> bool {
    if peer_temp_c >= crit_c {
        return false;
    }
    peer_active_now > 0
        || recent_activity_age_s.is_some_and(|age| age < PEER_RECENT_SERVE_GRACE_SECS)
}

/// Computes the dynamic external-VRAM ceiling (in MiB) above which `auto_resume_local_gpu`
/// keeps the Hub GPU yielded to protect an active external training/LLM co-tenant, while still
/// permitting normal desktop compositor VRAM (e.g. `~3.2 GiB` on a `24 GiB` Windows 11 desktop
/// with `> 20 GiB` free and `wddm_spill_risk=false`) to auto-resume cleanly after thermal cooldown.
pub(crate) fn external_cotenant_resume_ceiling_mib(total_vram_mib: u64, shield_pct: u8) -> u64 {
    if total_vram_mib == 0 {
        return 2_048;
    }
    let resume_pct = shield_pct.clamp(50, 95).saturating_sub(40).clamp(25, 35) as u64;
    total_vram_mib
        .saturating_mul(resume_pct)
        .checked_div(100)
        .unwrap_or(2_048)
        .max(2_048)
}

/// Validates whether `auto_yield_local_gpu` may actually activate yield and drain local Hub workers.
/// Returns `Ok(is_thermal)` when justified, or `Err(reason)` when telemetry is stalled/zero or
/// neither thermal nor external-VRAM/exhaustion thresholds are met.
pub(crate) fn should_execute_auto_yield_local_gpu(
    total_vram_mib: u64,
    gpu_temp_c: u32,
    free_vram_mib: u64,
    external_vram_mib: u64,
    yield_c: u32,
) -> Result<bool, String> {
    if !has_valid_hub_gpu_telemetry(total_vram_mib, gpu_temp_c, free_vram_mib, external_vram_mib) {
        return Err(format!(
            "Refused auto_yield_local_gpu: invalid or stalled Hub GPU telemetry ({} MiB total, {} MiB free, {} MiB external at {}°C); zero workers drained.",
            total_vram_mib, free_vram_mib, external_vram_mib, gpu_temp_c
        ));
    }
    let is_thermal = gpu_temp_c >= yield_c;
    let ext_ceiling = external_cotenant_resume_ceiling_mib(total_vram_mib, 75);
    if !is_thermal
        && external_vram_mib < ext_ceiling
        && (total_vram_mib == 0 || free_vram_mib >= 768)
    {
        return Err(format!(
            "Refused auto_yield_local_gpu: below thermal guard ({}°C < {}°C) with low external VRAM ({} MiB < {} MiB) and safe free VRAM ({} MiB >= 768 MiB); zero workers drained.",
            gpu_temp_c, yield_c, external_vram_mib, ext_ceiling, free_vram_mib
        ));
    }
    Ok(is_thermal)
}

/// Validates whether `auto_resume_local_gpu` may clear Yield Local GPU and re-admit the Hub GPU.
/// Refuses to resume while an active external co-tenant exceeds the GPU's dynamic VRAM ceiling
/// or `wddm_spill_risk` is active, preventing ping-pong flaps without deadlocking on normal
/// desktop compositor VRAM after thermal cooldown.
pub(crate) fn should_execute_auto_resume_local_gpu(
    gpu_temp_c: u32,
    resume_c: u32,
    external_vram_mib: u64,
    total_vram_mib: u64,
    shield_pct: u8,
    wddm_spill_risk: bool,
) -> Result<(), String> {
    let ext_ceiling = external_cotenant_resume_ceiling_mib(total_vram_mib, shield_pct);
    if wddm_spill_risk || external_vram_mib >= ext_ceiling {
        return Err(format!(
            "Deferred auto_resume_local_gpu: external co-tenant still occupies {} MiB VRAM (ceiling {} MiB, wddm_spill_risk={}); keeping Hub GPU yielded.",
            external_vram_mib, ext_ceiling, wddm_spill_risk
        ));
    }
    if gpu_temp_c > resume_c {
        return Err(format!(
            "Deferred auto_resume_local_gpu: Hub GPU still at {}°C (> {}°C resume threshold).",
            gpu_temp_c, resume_c
        ));
    }
    Ok(())
}

/// Evaluates Windows peer WDDM pressure without double-counting the 15% polite VRAM cap
/// (`usable_vram_mib` is ALREADY the remaining budget below the 85% polite watermark).
pub(crate) fn is_actionable_peer_wddm_patrol_risk(
    os_family: &str,
    active_requests: u32,
    usable_vram_mib: u64,
    total_vram_mib: u64,
) -> bool {
    os_family.eq_ignore_ascii_case("windows")
        && active_requests == 0
        && total_vram_mib > 0
        && usable_vram_mib > 0
        && (usable_vram_mib.saturating_mul(100) / total_vram_mib) <= 3
}

/// Flags peer PCIe degradation ONLY on severe `<= x4` physical lane restriction on desktop `>= x16`
/// cards under load (never on mobile `x8` dGPUs or static `x8` M.2 motherboard bifurcation).
pub(crate) fn is_peer_pcie_severely_degraded(
    gpu_model: &str,
    gpu_util_pct: u32,
    pcie_width_cur: u32,
    pcie_width_max: u32,
) -> bool {
    let lc = gpu_model.to_ascii_lowercase();
    let is_mobile = lc.contains("laptop") || lc.contains("mobile") || lc.contains("max-q");
    !is_mobile
        && gpu_util_pct >= 15
        && pcie_width_max >= 16
        && pcie_width_cur > 0
        && pcie_width_cur <= 4
}

/// Runs one full autonomous MAPE-K + Active Inference + Counterfactual Safety patrol cycle.
/// Serialized via `st.patrol_run_lock` so overlapping background ticks, config updates, and
/// manual patrol runs can NEVER double-execute OOB tools or corrupt delta counters.
pub(crate) async fn execute_patrol_cycle_async(st: &DaemonState) -> Value {
    let _patrol_guard = st.patrol_run_lock.lock().await;
    let tel = st.telemetry_rx.borrow().clone();
    let hub_id = st.mesh_hub.identity.node_id.clone();
    let peers = st.mesh_hub.registry.list_peers();
    let now_s = now_epoch_s();

    let has_active_leases = st
        .engine
        .lock()
        .map(|mut e| {
            let _ = e.lease_arbiter.prune_expired_leases();
            !e.lease_arbiter.active_leases().is_empty()
        })
        .unwrap_or(false);
    let sup_snapshot_arc = Arc::clone(&st.supervisor);
    let (active_local_workers, has_retirable_idle, recently_stopped_local) =
        tokio::task::spawn_blocking(move || {
            sup_snapshot_arc
                .lock()
                .map(|mut s| {
                    let cnt = s
                        .list_workers()
                        .into_iter()
                        .filter(|w| w.uses_local_hub_gpu)
                        .count();
                    let retirable = s.has_retirable_idle_workers(has_active_leases);
                    let recent_stop = s.recently_stopped_local_worker_within(Duration::from_secs(6));
                    (cnt, retirable, recent_stop)
                })
                .unwrap_or((0, false, false))
        })
        .await
        .unwrap_or((0, false, false));

    let post_stop_teardown_grace = recently_stopped_local && active_local_workers == 0;
    let valid_hub_gpu_tel = has_valid_hub_gpu_telemetry(
        tel.total_vram_mib,
        tel.gpu_temp_c,
        tel.free_vram_mib,
        tel.external_vram_mib,
    );
    let hub_wddm_risk = !post_stop_teardown_grace
        && is_actionable_hub_wddm_patrol_risk(
            tel.wddm_spill_risk,
            active_local_workers,
            has_retirable_idle,
            tel.external_vram_mib,
            tel.free_vram_mib,
            tel.total_vram_mib,
            tel.gpu_temp_c,
        );

    let shard_probe_path = st
        .mesh_hub
        .registry
        .shard_dir()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let (hub_disk_free_gb, hub_pcie_bw_gbps) = tokio::task::spawn_blocking(move || {
        let disk = rustmesh_hw::detect_free_disk_gb(&shard_probe_path);
        let pcie_bw = rustmesh_hw::sample_local_pcie_link()
            .map(|l| l.usable_dma_bandwidth_gbps)
            .unwrap_or(0.0);
        (disk, pcie_bw)
    })
    .await
    .unwrap_or((None, 0.0));
    let hub_local_bw_gbps = if hub_pcie_bw_gbps > 0.0 {
        hub_pcie_bw_gbps
    } else {
        let hub_tune = rustmesh_hw::synthesize_accelerator_tuning(
            &tel.gpu_device_name,
            tel.total_vram_mib,
            std::env::consts::OS,
        );
        if hub_tune.supports_unified_memory_zero_copy {
            hub_tune.performance_estimate.mem_bandwidth_gbps
        } else {
            0.0
        }
    };

    let mut observations = vec![EndpointPatrolObservation {
        node_id: hub_id.clone(),
        role: "hub".to_string(),
        os_family: std::env::consts::OS.to_string(),
        connection_route: "local_hub".to_string(),
        healthy: true,
        auth_verified: true,
        rtt_ms: 0.0,
        link_gbps: hub_local_bw_gbps,
        quic_lost_packets: 0,
        gpu_temp_c: tel.gpu_temp_c,
        usable_vram_mib: tel.free_vram_mib,
        total_vram_mib: tel.total_vram_mib,
        wddm_spill_risk: hub_wddm_risk,
        pcie_downgraded: tel.gpu_util_pct >= 15
            && st.hub_pcie_power.pcie_severely_degraded(tel.live_pcie_width),
        disk_free_gb: hub_disk_free_gb,
        has_deep_inventory: true,
        last_tunnel_error: None,
    }];

    let hub_active_by_node = st
        .workloads
        .lock()
        .map(|w| w.active_counts_by_node())
        .unwrap_or_default();

    for p in &peers {
        // Treat `0.0 GB` as truly disk-full whenever deep inventory was actually collected!
        let disk_free = p.system_inventory.as_ref().and_then(|i| {
            if i.collected_at_epoch_s > 0 || i.shard_cache_free_gb > 0.0 {
                Some(i.shard_cache_free_gb.max(0.0))
            } else {
                None
            }
        });
        let eff_peer_active = p
            .active_requests
            .max(hub_active_by_node.get(&p.node.node_id).copied().unwrap_or(0) as u32);
        let peer_wddm_risk = is_actionable_peer_wddm_patrol_risk(
            &p.node.os_family,
            eff_peer_active,
            p.node.usable_vram_mib,
            p.node.total_vram_or_uma_mib,
        );
        let actionable_rpc_err = p
            .last_rpc_tunnel_error
            .as_deref()
            .filter(|e| !is_intentional_rpc_reservation(Some(*e)))
            .map(str::to_string);
        let actionable_agg_err = p
            .last_tunnel_error
            .as_deref()
            .filter(|e| {
                p.last_http_tunnel_error.is_none() && !is_intentional_rpc_reservation(Some(*e))
            })
            .map(str::to_string);
        let peer_healthy = actionable_rpc_err.is_none()
            && (p.last_tunnel_error.is_none()
                || p.last_http_tunnel_error.is_some()
                || is_intentional_rpc_reservation(p.last_tunnel_error.as_deref()));
        observations.push(EndpointPatrolObservation {
            node_id: p.node.node_id.clone(),
            role: "peer".to_string(),
            os_family: p.node.os_family.clone(),
            connection_route: if p.connection_route.is_empty() {
                "unknown".to_string()
            } else {
                p.connection_route.clone()
            },
            healthy: peer_healthy,
            auth_verified: p.auth_verified,
            rtt_ms: p.node.rtt_ms,
            link_gbps: p.node.link_bandwidth_gbps,
            quic_lost_packets: p.quic_lost_packets,
            gpu_temp_c: p.gpu_temp_c,
            usable_vram_mib: p.node.usable_vram_mib,
            total_vram_mib: p.node.total_vram_or_uma_mib,
            wddm_spill_risk: peer_wddm_risk,
            pcie_downgraded: is_peer_pcie_severely_degraded(
                &p.node.gpu_model,
                p.gpu_util_pct,
                p.pcie_width_cur,
                p.pcie_width_max,
            ),
            disk_free_gb: disk_free,
            has_deep_inventory: p.system_inventory.is_some(),
            // Exclude HTTP-only failures and intentional `peer_gpu_reserved_for_idle_model`
            // reservations so patrol never enters a `heal_loopback_rpc` restart loop on a peer
            // cleanly serving a warm local OpenAI model over encrypted HTTP.
            last_tunnel_error: actionable_rpc_err.or(actionable_agg_err),
        });
    }

    // Auto-capture live peer MAC addresses from OS ARP cache (off-thread) for online peers
    // lacking a stored MAC so Wake-on-LAN and IP-drift rediscovery work out of the box.
    let mut peers_needing_mac: Vec<(String, String)> = Vec::new();
    {
        if let Ok(patrol) = st.patrol.lock() {
            for p in &peers {
                let has_mac = patrol
                    .known_peers
                    .get(&p.node.node_id)
                    .and_then(|kp| kp.last_known_mac.as_deref())
                    .is_some_and(|m| !m.trim().is_empty());
                if !has_mac {
                    if let Some(ip) = oob_recovery::extract_ip_from_remote_addr(&p.remote_addr) {
                        peers_needing_mac.push((p.node.node_id.clone(), ip));
                    }
                }
            }
        }
    }
    let discovered_macs: Vec<(String, Option<String>)> = if peers_needing_mac.is_empty() {
        Vec::new()
    } else {
        tokio::task::spawn_blocking(move || {
            peers_needing_mac
                .into_iter()
                .map(|(nid, ip)| {
                    let mac = oob_recovery::discover_peer_mac_by_ip(&ip);
                    (nid, mac)
                })
                .collect()
        })
        .await
        .unwrap_or_default()
    };

    let current_yield_on = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
    let healthy_remote_cnt = peers.iter().filter(|p| p.last_tunnel_error.is_none()).count();
    let hub_host = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "Primary-Hub".to_string());
    let (beliefs, planned_chains) = {
        let mut patrol = st.patrol.lock().unwrap_or_else(|p| p.into_inner());
        patrol.hub_yield_active = current_yield_on;
        let external_pct = tel
            .external_vram_mib
            .saturating_mul(100)
            .checked_div(tel.total_vram_mib)
            .unwrap_or(0) as u8;
        let shield_pct = patrol.thresholds.hub_vram_shield_pct.clamp(50, 95);
        // Only classify Hub VRAM pressure as external co-tenant training when live GPU telemetry
        // is valid and external (non-RustMesh) allocations themselves reach `shield_pct` (or
        // trigger actionable WDDM spill with zero local RustMesh workers and >= 2 GiB external VRAM).
        patrol.hub_external_training = !post_stop_teardown_grace
            && valid_hub_gpu_tel
            && ((tel.external_vram_mib >= 1_024 && external_pct >= shield_pct)
                || (hub_wddm_risk && active_local_workers == 0 && tel.external_vram_mib >= 2_048));
        patrol.healthy_remote_peer_count = healthy_remote_cnt;
        patrol.active_local_workers = active_local_workers;
        patrol.display_names.clear();
        patrol.gpu_models.clear();
        patrol
            .display_names
            .insert(hub_id.clone(), friendly_node_display_name(&hub_id, &hub_host));
        patrol
            .gpu_models
            .insert(hub_id.clone(), tel.gpu_device_name.clone());
        for p in &peers {
            patrol.display_names.insert(
                p.node.node_id.clone(),
                friendly_node_display_name(&p.node.node_id, &p.node.hostname),
            );
            patrol
                .gpu_models
                .insert(p.node.node_id.clone(), p.node.gpu_model.clone());
        }
        let b = patrol.evaluate_patrol_cycle(&observations, now_s);
        for p in &peers {
            let ip_hint = oob_recovery::extract_ip_from_remote_addr(&p.remote_addr);
            let mac_hint = discovered_macs
                .iter()
                .find(|(nid, _)| nid == &p.node.node_id)
                .and_then(|(_, m)| m.clone());
            patrol.record_peer_network_hint(&p.node.node_id, ip_hint, mac_hint);
        }
        let g = patrol.plan_goal_chains(&observations, &b, now_s);
        (b, g)
    };

    let auto_self_heal_on = st
        .patrol
        .lock()
        .map(|p| p.thresholds.auto_self_heal_enabled)
        .unwrap_or(true);

    let mut actions_executed: Vec<Value> = Vec::new();
    let mut deferred = std::collections::BTreeMap::new();
    for b in &beliefs {
        if !b.counterfactual_approved || b.recommended_action == "none" {
            continue;
        }
        if !auto_self_heal_on
            && b.recommended_action != "refresh_system_inventory"
            && b.recommended_action != "trigger_llm_dropout_fixer"
        {
            if let Ok(mut patrol) = st.patrol.lock() {
                patrol.raise_notification(
                    &b.node_id,
                    "APPROVAL_REQUIRED",
                    "manual_heal_approval",
                    &format!("Approve '{}' on '{}'", b.recommended_action, b.display_name),
                    &format!("Autonomous Self-Healing is turned off. Detected: {}", b.surprise_drivers.join(", ")),
                    &format!("Click Approve to run '{}' or enable Autonomous Self-Healing.", b.recommended_action),
                    Some(b.recommended_action.clone()),
                    true,
                    None,
                    now_s,
                );
            }
            continue;
        }
        let sig = if b.surprise_drivers.is_empty() {
            "nominal".to_string()
        } else {
            b.surprise_drivers.join("|")
        };
        let (outcome_ok, outcome_msg, after_fe) = match b.recommended_action.as_str() {
            "refresh_system_inventory" => {
                match st.mesh_hub.registry.query_peer_system_inventory(&b.node_id).await {
                    Ok(inv) => (
                        true,
                        format!(
                            "Synced deep inventory over QUIC: {} {} | {} | {:.1} GB cache free | {} cached shards",
                            inv.manufacturer,
                            inv.chassis_model,
                            inv.cpu_model,
                            inv.shard_cache_free_gb,
                            inv.cached_gguf_shards.len()
                        ),
                        (b.variational_free_energy - 0.8).max(0.0),
                    ),
                    Err(e) => (false, format!("Inventory sync failed: {e}"), b.variational_free_energy),
                }
            }
            "heal_loopback_rpc" => {
                match guarded_peer_admin(st, &b.node_id, SafeAdminAction::HealLoopbackRpc).await {
                    Err(reason) if reason.starts_with("RPC_PEER_BUSY") => {
                        deferred.insert(b.node_id.clone(), reason);
                        continue;
                    }
                    Ok((ok, _, msg, _, _)) => (
                        ok,
                        msg,
                        if ok { (b.variational_free_energy - 4.0).max(0.0) } else { b.variational_free_energy },
                    ),
                    Err(e) => (false, format!("RPC heal failed: {e}"), b.variational_free_energy),
                }
            }
            "prune_stale_shard_cache" => {
                match st
                    .mesh_hub
                    .registry
                    .execute_peer_safe_admin(
                        &b.node_id,
                        SafeAdminAction::PruneStaleShardCache { keep_recent: 2 },
                    )
                    .await
                {
                    Ok((ok, _, msg, _, _)) => (
                        ok,
                        msg,
                        if ok { (b.variational_free_energy - 2.0).max(0.0) } else { b.variational_free_energy },
                    ),
                    Err(e) => (false, format!("Cache prune failed: {e}"), b.variational_free_energy),
                }
            }
            "flush_idle_local_serve" => {
                // Never assassinate an actively serving peer worker mid-stream below critical overheat;
                // Lyapunov thermal steering routes new turns away while active generations complete cleanly.
                let peer_active_now = hub_active_by_node
                    .get(&b.node_id)
                    .copied()
                    .unwrap_or(0)
                    .max(
                        peers
                            .iter()
                            .find(|p| p.node.node_id == b.node_id)
                            .map(|p| p.active_requests as u64)
                            .unwrap_or(0),
                    );
                let peer_temp_c = peers
                    .iter()
                    .find(|p| p.node.node_id == b.node_id)
                    .map(|p| p.gpu_temp_c)
                    .unwrap_or(0);
                let crit_c = st
                    .patrol
                    .lock()
                    .map(|p| p.thresholds.thermal_critical_c)
                    .unwrap_or(80);
                let recent_age_s = st
                    .workloads
                    .lock()
                    .ok()
                    .and_then(|w| w.last_activity_age_secs(&b.node_id));
                if should_defer_peer_thermal_flush(peer_active_now, recent_age_s, peer_temp_c, crit_c)
                {
                    let reason_detail = if peer_active_now > 0 {
                        format!("{} active request(s)", peer_active_now)
                    } else {
                        format!(
                            "served a turn {}s ago (< {}s idle grace)",
                            recent_age_s.unwrap_or(0),
                            PEER_RECENT_SERVE_GRACE_SECS
                        )
                    };
                    deferred.insert(
                        b.node_id.clone(),
                        format!(
                            "PEER_SERVE_BUSY: '{}' {} at {}C (< critical {}C); deferring flush_idle_local_serve.",
                            b.node_id, reason_detail, peer_temp_c, crit_c
                        ),
                    );
                    continue;
                }
                match st
                    .mesh_hub
                    .registry
                    .execute_peer_safe_admin(&b.node_id, SafeAdminAction::FlushIdleLocalServe)
                    .await
                {
                    Ok((ok, _, msg, _, _)) => (
                        ok,
                        msg,
                        if ok { (b.variational_free_energy - 3.0).max(0.0) } else { b.variational_free_energy },
                    ),
                    Err(e) => (false, format!("Thermal flush failed: {e}"), b.variational_free_energy),
                }
            }
            "auto_yield_local_gpu" => {
                let (yield_c, resume_c) = st
                    .patrol
                    .lock()
                    .map(|p| (p.thresholds.thermal_auto_yield_c, p.thresholds.thermal_resume_c))
                    .unwrap_or((74, 64));
                match should_execute_auto_yield_local_gpu(
                    tel.total_vram_mib,
                    tel.gpu_temp_c,
                    tel.free_vram_mib,
                    tel.external_vram_mib,
                    yield_c,
                ) {
                    Err(refusal_msg) => (false, refusal_msg, b.variational_free_energy),
                    Ok(is_thermal) => {
                        if let Ok(mut y) = st.yield_state.lock() {
                            y.enabled = true;
                            y.reason = if is_thermal {
                                format!("autopilot_thermal_guard_{}C", tel.gpu_temp_c)
                            } else {
                                format!("autopilot_cotenant_vram_shield_{}MiB", tel.external_vram_mib)
                            };
                            y.enabled_at_utc = Some(utc_now());
                        }
                        // Drain RustMesh's OWN local-Hub-GPU workers off the Tokio worker thread
                        // (leaving pure remote-RPC workers intact!) and release the supervisor lock
                        // between each worker stop so control-plane readers never stall.
                        let sup_drain = Arc::clone(&st.supervisor);
                        let drained_ids: Vec<String> = tokio::task::spawn_blocking(move || {
                            let local_ids: Vec<String> = {
                                let mut sup = sup_drain.lock().unwrap_or_else(|p| p.into_inner());
                                sup.list_workers()
                                    .into_iter()
                                    .filter(|w| w.uses_local_hub_gpu)
                                    .map(|w| w.worker_id)
                                    .collect()
                            };
                            let mut stopped = Vec::new();
                            for wid in local_ids {
                                let ok = {
                                    let mut sup = sup_drain.lock().unwrap_or_else(|p| p.into_inner());
                                    sup.stop_worker(&wid).is_ok()
                                };
                                if ok {
                                    stopped.push(wid);
                                }
                            }
                            stopped
                        })
                        .await
                        .unwrap_or_default();
                        if !drained_ids.is_empty() {
                            if let Ok(mut eng) = st.engine.lock() {
                                for wid in &drained_ids {
                                    eng.worker_supervisor.remove_worker(wid);
                                }
                            }
                        }
                        if let Ok(mut p) = st.patrol.lock() {
                            p.hub_yield_active = true;
                            p.hub_auto_yielded_by_operator = true;
                        }
                        let drained_note = if drained_ids.is_empty() {
                            String::new()
                        } else {
                            format!(" Drained {} local Hub worker(s).", drained_ids.len())
                        };
                        (
                            true,
                            if is_thermal {
                                format!(
                                    "Autonomously activated Yield Local GPU at {}°C (>= {}°C): shifting RustMesh traffic to cool peers (auto-resumes <= {}°C).{drained_note}",
                                    tel.gpu_temp_c, yield_c, resume_c
                                )
                            } else {
                                format!(
                                    "Autonomously shielding Hub GPU ({} MiB external co-tenant VRAM active at {}°C): routing RustMesh pool traffic to peers.{drained_note}",
                                    tel.external_vram_mib, tel.gpu_temp_c
                                )
                            },
                            (b.variational_free_energy - 2.2).max(0.0),
                        )
                    }
                }
            }
            "auto_resume_local_gpu" => {
                let (resume_c, shield_pct) = st
                    .patrol
                    .lock()
                    .map(|p| (p.thresholds.thermal_resume_c, p.thresholds.hub_vram_shield_pct))
                    .unwrap_or((65, 75));
                match should_execute_auto_resume_local_gpu(
                    tel.gpu_temp_c,
                    resume_c,
                    tel.external_vram_mib,
                    tel.total_vram_mib,
                    shield_pct,
                    tel.wddm_spill_risk,
                ) {
                    Err(msg) => (false, msg, b.variational_free_energy),
                    Ok(()) => {
                        if let Ok(mut y) = st.yield_state.lock() {
                            y.enabled = false;
                            y.reason = format!("autopilot_cooled_resume_{}C", tel.gpu_temp_c);
                            y.enabled_at_utc = None;
                        }
                        if let Ok(mut p) = st.patrol.lock() {
                            p.hub_yield_active = false;
                            p.hub_auto_yielded_by_operator = false;
                        }
                        (
                            true,
                            format!("Hub cooled to {}°C with external VRAM clear: automatically resumed local Hub GPU in hybrid pool.", tel.gpu_temp_c),
                            0.0,
                        )
                    }
                }
            }
            "retire_idle_workers" => {
                let has_leases = st
                    .engine
                    .lock()
                    .map(|mut e| {
                        let _ = e.lease_arbiter.prune_expired_leases();
                        !e.lease_arbiter.active_leases().is_empty()
                    })
                    .unwrap_or(false);
                let sup_retire = Arc::clone(&st.supervisor);
                let retired_cnt = tokio::task::spawn_blocking(move || {
                    let mut sup = sup_retire.lock().unwrap_or_else(|p| p.into_inner());
                    sup.retire_idle_workers(has_leases).len()
                })
                .await
                .unwrap_or(0);
                if retired_cnt > 0 {
                    (
                        true,
                        format!("Swept {retired_cnt} expired RustMesh-owned worker(s); co-tenants untouched."),
                        (b.variational_free_energy - 1.2).max(0.0),
                    )
                } else if valid_hub_gpu_tel
                    && tel.external_vram_mib >= 3_072
                    && !current_yield_on
                    && healthy_remote_cnt > 0
                {
                    if let Ok(mut y) = st.yield_state.lock() {
                        y.enabled = true;
                        y.reason = "autopilot_cotenant_vram_pressure".to_string();
                        y.enabled_at_utc = Some(format!("epoch_{now_s}"));
                    }
                    if let Ok(mut p) = st.patrol.lock() {
                        p.hub_yield_active = true;
                        p.hub_auto_yielded_by_operator = true;
                    }
                    (
                        true,
                        format!(
                            "Active workers are pinned warm; yielded Hub GPU to {healthy_remote_cnt} healthy peer(s) while {} MiB external co-tenant VRAM is active.",
                            tel.external_vram_mib
                        ),
                        (b.variational_free_energy - 1.8).max(0.0),
                    )
                } else {
                    (
                        false,
                        "No expired RustMesh-owned workers to sweep (VRAM pressure is external co-tenant); zero phantom reward recorded.".to_string(),
                        b.variational_free_energy,
                    )
                }
            }
            "trigger_llm_dropout_fixer" => {
                // Handled immediately below by the active mesh-hosted LLM Fixer (`run_mesh_specialist_advisor_if_needed`)
                continue;
            }
            _ => (false, "Unsupported autonomous action".to_string(), b.variational_free_energy),
        };

        {
            let mut patrol = st.patrol.lock().unwrap_or_else(|p| p.into_inner());
            patrol.record_heal_outcome(&b.node_id, outcome_ok);
            patrol.record_inband_action_outcome(&b.node_id, &b.recommended_action, outcome_ok);
            patrol.record_episode(
                &b.node_id,
                &sig,
                &format!("active_inference_free_energy={:.2}", b.variational_free_energy),
                &b.recommended_action,
                &b.counterfactual_safety_verdict,
                b.variational_free_energy,
                after_fe,
                &outcome_msg,
                now_s,
            );
        }
        actions_executed.push(json!({
            "node_id": b.node_id,
            "action": b.recommended_action,
            "ok": outcome_ok,
            "message": outcome_msg,
            "before_free_energy": b.variational_free_energy,
            "after_free_energy": after_fe,
        }));
        rustmesh_core::record_flight_event(
            "sentinel",
            "patrol_action",
            if outcome_ok { "info" } else { "warn" },
            json!({
                "node_id": b.node_id,
                "action": b.recommended_action,
                "ok": outcome_ok,
                "before_free_energy": b.variational_free_energy,
                "after_free_energy": after_fe,
                "message": outcome_msg,
            }),
        );
    }

    // Execute follow-up verification steps in planned multi-step Goal Chains and record them!
    // NOTE: `RECOVER_DROPPED_OR_STALLED_ENDPOINT` stays `IN_PROGRESS` until `run_mesh_specialist_advisor_if_needed`
    // completes right below so dropout chains are NEVER prematurely marked COMPLETED/DEFERRED!
    for mut chain in planned_chains {
        if let Some(reason) = deferred.get(&chain.node_id) {
            chain.overall_status = "DEFERRED".into();
            for step in &mut chain.steps {
                if step.status == "PENDING" {
                    step.status = "DEFERRED".into();
                    step.detail = reason.clone();
                }
            }
            if let Ok(mut patrol) = st.patrol.lock() {
                patrol.record_goal_chain(chain);
            }
            continue;
        }
        if chain.goal_name == "RECOVER_DROPPED_OR_STALLED_ENDPOINT" {
            if let Ok(mut patrol) = st.patrol.lock() {
                patrol.record_goal_chain(chain);
            }
            continue;
        }
        let primary_ok = actions_executed
            .iter()
            .find(|a| a.get("node_id").and_then(Value::as_str) == Some(chain.node_id.as_str()))
            .and_then(|a| a.get("ok").and_then(Value::as_bool))
            .unwrap_or(false);
        if let Some(first) = chain.steps.first_mut() {
            if first.status == "PENDING" {
                first.status = if primary_ok { "COMPLETED" } else { "ESCALATED" }.to_string();
                first.detail = if primary_ok { "Executed safely".into() } else { "Failed primary step".into() };
            }
        }
        if primary_ok {
            for step in chain.steps.iter_mut().skip(1) {
                if step.status != "PENDING" {
                    continue;
                }
                match step.action.as_str() {
                    "verify_power_and_nic_hygiene" => {
                        match st.mesh_hub.registry.execute_peer_safe_admin(&chain.node_id, SafeAdminAction::VerifyPowerAndNicHygiene).await {
                            Ok((ok, _, msg, _, _)) => {
                                step.status = if ok { "VERIFIED" } else { "FAILED" }.to_string();
                                step.detail = msg;
                            }
                            Err(e) => {
                                step.status = "DEFERRED".to_string();
                                step.detail = format!("Deferred: {e}");
                            }
                        }
                    }
                    "refresh_system_inventory" => {
                        match st.mesh_hub.registry.query_peer_system_inventory(&chain.node_id).await {
                            Ok(inv) => {
                                step.status = "VERIFIED".to_string();
                                step.detail = format!("{:.1} GB free SSD verified", inv.shard_cache_free_gb);
                            }
                            Err(e) => {
                                step.status = "DEFERRED".to_string();
                                step.detail = format!("Deferred: {e}");
                            }
                        }
                    }
                    "verify_cool_peers_ready" | "elect_standby_leader" | "verify_hybrid_pool_capacity" => {
                        if healthy_remote_cnt > 0 {
                            step.status = "VERIFIED".to_string();
                            step.detail = format!("{} healthy remote peer(s) ready", healthy_remote_cnt);
                        } else {
                            step.status = "DEFERRED".to_string();
                            step.detail = "0 healthy remote peers available right now".to_string();
                        }
                    }
                    _ => {
                        step.status = "DEFERRED".to_string();
                        step.detail = format!("No automated postcondition verifier for '{}'", step.action);
                    }
                }
            }
            if chain.overall_status == "IN_PROGRESS" {
                chain.overall_status = "COMPLETED".to_string();
            }
        } else {
            chain.overall_status = "ESCALATED".to_string();
        }
        if let Ok(mut patrol) = st.patrol.lock() {
            patrol.record_goal_chain(chain);
        }
    }

    // R4: Proactive Fleet Monitor LLM Advisor & Autonomous OOB Self-Healer
    run_mesh_specialist_advisor_if_needed(st, &beliefs, now_s).await;

    if !actions_executed.is_empty() {
        st.alert_webhook.notify_background(
            &st.http_client,
            "sentinel.autonomous_action",
            &format!("patrol_actions_{}", actions_executed.len()),
            json!({
                "hub_node_id": st.mesh_hub.identity.node_id,
                "actions_executed": actions_executed,
            }),
        );
    }

    let standby = compute_live_standby_failover(st);
    let snap = {
        let mut patrol = st.patrol.lock().unwrap_or_else(|p| p.into_inner());
        // Advance only after all awaited work in this invocation has returned.
        // Cancellation before this point must not produce a completion event.
        patrol.completed_patrol_cycles = patrol.completed_patrol_cycles.saturating_add(1);
        patrol.status_snapshot()
    };
    let _ = st.ws_notify.send(());
    json!({
        "ok": true,
        "patrol": snap,
        "actions_executed_this_cycle": actions_executed,
        "standby_hub_failover": standby,
        "checked_at_utc": utc_now(),
    })
}

pub(crate) fn compute_live_standby_failover(st: &DaemonState) -> Value {
    let hub_id = st.mesh_hub.identity.node_id.clone();
    let peers = st.mesh_hub.registry.list_peers();
    let cands: Vec<StandbyHubCandidate> = peers
        .iter()
        .map(|p| StandbyHubCandidate {
            node_id: p.node.node_id.clone(),
            hostname: p.node.hostname.clone(),
            os_family: p.node.os_family.clone(),
            usable_vram_mib: p.node.usable_vram_mib,
            link_gbps: p.node.link_bandwidth_gbps,
            rtt_ms: p.node.rtt_ms,
            healthy: p.last_tunnel_error.is_none()
                || is_intentional_rpc_reservation(p.last_tunnel_error.as_deref()),
            auth_verified: p.auth_verified,
            auto_start_installed: p
                .system_inventory
                .as_ref()
                .map(|i| !i.auto_start_status.contains("NotInstalled"))
                .unwrap_or(false),
        })
        .collect();
    serde_json::to_value(evaluate_standby_hub_failover(&hub_id, &cands)).unwrap_or_else(|_| json!({}))
}

pub(crate) async fn patrol_state_handler(State(st): State<DaemonState>) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let st_scan = st.clone();
    let discovered = tokio::task::spawn_blocking(move || {
        crate::v2_features::discover_local_gguf_files(&st_scan)
    })
    .await
    .unwrap_or_default();
    let specialist_1p7b_installed = discovered.iter().any(|(name, _, _)| {
        let low = name.to_ascii_lowercase();
        low.contains("rustmesh-operator-small") || low.starts_with("rustmesh-operator-")
    });
    let first_local_primary = discovered
        .iter()
        .find(|(name, _, _)| rustmesh_core::classify_gguf_model_role(name) == "primary")
        .map(|(name, _, _)| name.clone());
    let snap = st
        .patrol
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .status_snapshot();
    let standby = compute_live_standby_failover(&st);
    let default_kv = plan_kv_quantisation_auto_tune(&KvAutoTuneRequest {
        model_name: tel
            .warm_residents
            .first()
            .cloned()
            .or(first_local_primary)
            .or_else(|| tel.on_disk_models.first().cloned())
            .unwrap_or_else(|| "rustmesh-auto".to_string()),
        model_weight_gb: 7.4,
        total_layers: 48,
        kv_heads: 8,
        head_dim: 256,
        available_vram_mib: tel.total_vram_mib,
        target_context_tokens: 16_384,
        target_parallel_slots: 4,
        current_kv_quant: "f16".to_string(),
    });
    Json(json!({
        "ok": true,
        "patrol": snap,
        "specialist_1p7b_installed": specialist_1p7b_installed,
        "standby_hub_failover": standby,
        "default_kv_autotune": default_kv,
        "checked_at_utc": utc_now(),
    }))
}

#[cfg(test)]
mod peer_flush_guard_tests {
    use super::*;

    #[test]
    fn defers_peer_thermal_flush_during_recent_turns_but_enforces_critical_and_idle_flush() {
        // Active in-flight below critical -> defer
        assert!(should_defer_peer_thermal_flush(1, None, 77, 80));
        // Momentarily 0 in-flight between back-to-back turns (3s ago) at 78C (< 80C) -> defer!
        assert!(should_defer_peer_thermal_flush(0, Some(3), 78, 80));
        // Still within 120s grace window -> defer!
        assert!(should_defer_peer_thermal_flush(0, Some(119), 76, 80));
        // Genuinely idle (>= 120s) and warm -> allow flush
        assert!(!should_defer_peer_thermal_flush(0, Some(120), 76, 80));
        assert!(!should_defer_peer_thermal_flush(0, None, 76, 80));
        // Critical overheat (>= 80C) -> ALWAYS allow flush immediately even if busy!
        assert!(!should_defer_peer_thermal_flush(2, Some(0), 80, 80));
        assert!(!should_defer_peer_thermal_flush(0, Some(1), 84, 80));
    }

    #[test]
    fn intentional_rpc_reservation_does_not_trigger_heal_loopback_rpc() {
        assert!(is_intentional_rpc_reservation(Some(
            "peer_gpu_reserved_for_idle_model"
        )));
        assert!(!is_intentional_rpc_reservation(Some(
            "local_rpc_connect_failed"
        )));
        assert!(!is_intentional_rpc_reservation(None));

        let mut engine = SystemOwnerPatrolEngine::default();
        let reserved_obs = EndpointPatrolObservation {
            node_id: "peer-warm-http".to_string(),
            role: "peer".to_string(),
            os_family: "windows".to_string(),
            connection_route: "direct_ethernet".to_string(),
            healthy: true,
            auth_verified: true,
            rtt_ms: 0.8,
            link_gbps: 1.0,
            quic_lost_packets: 0,
            gpu_temp_c: 44,
            usable_vram_mib: 6_273,
            total_vram_mib: 24_576,
            wddm_spill_risk: false,
            pcie_downgraded: false,
            disk_free_gb: Some(120.0),
            has_deep_inventory: true,
            last_tunnel_error: None,
        };
        let beliefs = engine.evaluate_patrol_cycle(&[reserved_obs], 1_798_500_000);
        assert_eq!(beliefs.len(), 1);
        assert_eq!(beliefs[0].recommended_action, "none");

        // Real crashed loopback RPC tunnel MUST still propose heal_loopback_rpc
        let fault_obs = EndpointPatrolObservation {
            node_id: "peer-dead-rpc".to_string(),
            role: "peer".to_string(),
            os_family: "windows".to_string(),
            connection_route: "direct_ethernet".to_string(),
            healthy: false,
            auth_verified: true,
            rtt_ms: 0.8,
            link_gbps: 1.0,
            quic_lost_packets: 0,
            gpu_temp_c: 40,
            usable_vram_mib: 20_000,
            total_vram_mib: 24_576,
            wddm_spill_risk: false,
            pcie_downgraded: false,
            disk_free_gb: Some(120.0),
            has_deep_inventory: true,
            last_tunnel_error: Some("local_rpc_connect_failed".to_string()),
        };
        let fault_beliefs = engine.evaluate_patrol_cycle(&[fault_obs], 1_798_500_020);
        assert_eq!(fault_beliefs.len(), 1);
        assert_eq!(fault_beliefs[0].recommended_action, "heal_loopback_rpc");
    }

    #[test]
    fn auto_resume_local_gpu_never_flaps_while_external_cotenant_holds_vram() {
        let mut engine = SystemOwnerPatrolEngine {
            hub_yield_active: true,
            hub_auto_yielded_by_operator: true,
            hub_external_training: false,
            healthy_remote_peer_count: 2,
            ..Default::default()
        };

        // Cool 44°C Hub GPU, but an external co-tenant still occupies 20.8 GiB (`wddm_spill_risk=true`)
        let busy_obs = EndpointPatrolObservation {
            node_id: "rmnode-hub".to_string(),
            role: "hub".to_string(),
            os_family: "windows".to_string(),
            connection_route: "local".to_string(),
            healthy: true,
            auth_verified: true,
            rtt_ms: 0.0,
            link_gbps: 1.0,
            quic_lost_packets: 0,
            gpu_temp_c: 44,
            usable_vram_mib: 1_500,
            total_vram_mib: 24_564,
            wddm_spill_risk: true,
            pcie_downgraded: false,
            disk_free_gb: Some(250.0),
            has_deep_inventory: true,
            last_tunnel_error: None,
        };
        let busy_beliefs = engine.evaluate_patrol_cycle(&[busy_obs], 1_798_560_000);
        assert_eq!(busy_beliefs[0].recommended_action, "none");
        assert!(should_execute_auto_resume_local_gpu(44, 65, 20_817, 24_564, 75, true).is_err());
        assert!(should_execute_auto_resume_local_gpu(44, 65, 20_817, 24_564, 75, false).is_err());
        // Active 9 GiB external model on 24 GiB GPU must still stay yielded (> 35% ceiling ~8,597 MiB)
        assert!(should_execute_auto_resume_local_gpu(44, 65, 8_846, 24_564, 75, false).is_err());

        // Normal Windows desktop compositor VRAM (~3.3 GiB on 24 GiB GPU, wddm_spill_risk=false)
        // MUST auto-resume cleanly once cooled <= resume_c instead of permanently deadlocking!
        assert!(should_execute_auto_resume_local_gpu(47, 64, 3_353, 24_564, 75, false).is_ok());

        // Once the external co-tenant exits (`wddm_spill_risk=false`, low external VRAM), resume cleanly!
        let clear_obs = EndpointPatrolObservation {
            node_id: "rmnode-hub".to_string(),
            role: "hub".to_string(),
            os_family: "windows".to_string(),
            connection_route: "local".to_string(),
            healthy: true,
            auth_verified: true,
            rtt_ms: 0.0,
            link_gbps: 1.0,
            quic_lost_packets: 0,
            gpu_temp_c: 44,
            usable_vram_mib: 20_500,
            total_vram_mib: 24_564,
            wddm_spill_risk: false,
            pcie_downgraded: false,
            disk_free_gb: Some(250.0),
            has_deep_inventory: true,
            last_tunnel_error: None,
        };
        let clear_beliefs = engine.evaluate_patrol_cycle(&[clear_obs], 1_798_560_060);
        assert_eq!(clear_beliefs[0].recommended_action, "auto_resume_local_gpu");
        assert!(should_execute_auto_resume_local_gpu(44, 65, 900, 24_564, 75, false).is_ok());
    }
}

