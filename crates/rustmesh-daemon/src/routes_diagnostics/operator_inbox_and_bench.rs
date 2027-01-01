use crate::*;
use super::fixer_llm_client::verify_peer_rejoined_within;

pub(crate) async fn operator_notifications_handler(State(st): State<DaemonState>) -> Json<Value> {
    let (open_cnt, list) = {
        let p = st.patrol.lock().unwrap_or_else(|e| e.into_inner());
        (p.open_notification_count(), p.notifications.iter().rev().cloned().collect::<Vec<_>>())
    };
    Json(json!({
        "ok": true,
        "open_count": open_cnt,
        "notifications": list,
    }))
}

pub(crate) async fn operator_notification_resolve_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Response {
    let id = payload.get("id").and_then(Value::as_str).unwrap_or("").trim();
    let approve = payload.get("approve").and_then(Value::as_bool).unwrap_or(false);
    if id.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "missing_notification_id"}))).into_response();
    }
    let resolved = {
        let mut p = st.patrol.lock().unwrap_or_else(|e| e.into_inner());
        p.resolve_notification(id, approve, now_epoch_s())
    };
    let Some(notif) = resolved else {
        return (StatusCode::NOT_FOUND, Json(json!({"ok": false, "error": "notification_not_found"}))).into_response();
    };

    let mut exec_msg = if approve {
        "Approved by operator.".to_string()
    } else {
        "Dismissed by operator.".to_string()
    };
    if approve {
        if let Some(act) = notif.proposed_action.as_deref() {
            match act {
                "yield_local_gpu" | "auto_yield_local_gpu" => {
                    if let Ok(mut y) = st.yield_state.lock() {
                        y.enabled = true;
                        y.reason = format!("operator_approved_{}", notif.id);
                        y.enabled_at_utc = Some(utc_now());
                    }
                    if let Ok(mut p) = st.patrol.lock() {
                        p.hub_yield_active = true;
                        p.hub_auto_yielded_by_operator = false;
                    }
                    let sup_arc = Arc::clone(&st.supervisor);
                    let drained: Vec<String> = tokio::task::spawn_blocking(move || {
                        if let Ok(mut sup) = sup_arc.lock() {
                            let ids: Vec<String> = sup
                                .list_workers()
                                .into_iter()
                                .filter(|w| w.uses_local_hub_gpu)
                                .map(|w| w.worker_id)
                                .collect();
                            let mut stopped = Vec::new();
                            for wid in ids {
                                if sup.stop_worker(&wid).is_ok() {
                                    stopped.push(wid);
                                }
                            }
                            stopped
                        } else {
                            Vec::new()
                        }
                    })
                    .await
                    .unwrap_or_default();
                    if let Ok(mut eng) = st.engine.lock() {
                        for wid in &drained {
                            eng.worker_supervisor.remove_worker(wid);
                        }
                    }
                    exec_msg = format!("Approved & activated Yield Local GPU mode (drained {} local worker(s)) to protect Primary Hub.", drained.len());
                }
                "auto_resume_local_gpu" | "resume_local_gpu" => {
                    if let Ok(mut y) = st.yield_state.lock() {
                        y.enabled = false;
                        y.reason = "operator_approved_resume".to_string();
                        y.enabled_at_utc = None;
                    }
                    if let Ok(mut p) = st.patrol.lock() {
                        p.hub_yield_active = false;
                        p.hub_auto_yielded_by_operator = false;
                    }
                    exec_msg = "Approved & resumed Primary Hub local GPU participation.".to_string();
                }
                "flush_idle_local_serve" => {
                    match st.mesh_hub.registry.execute_peer_safe_admin(&notif.node_id, SafeAdminAction::FlushIdleLocalServe).await {
                        Ok((_, _, m, _, _)) => exec_msg = format!("Approved & flushed idle peer model: {m}"),
                        Err(e) => exec_msg = format!("Approved, but flush reported: {e}"),
                    }
                }
                "retire_idle_workers" => {
                    let retired = st
                        .supervisor
                        .lock()
                        .map(|mut s| s.retire_idle_workers(false))
                        .unwrap_or_default();
                    exec_msg = format!("Approved & retired {} idle worker(s).", retired.len());
                }
                "heal_loopback_rpc" => {
                    match super::patrol::guarded_peer_admin(&st, &notif.node_id, SafeAdminAction::HealLoopbackRpc).await {
                        Ok((true, _, m, _, _)) => exec_msg = format!("Approved & executed HealLoopbackRpc: {m}"),
                        Ok((false, _, m, _, _)) => return (StatusCode::BAD_GATEWAY, Json(json!({"ok":false,"error":m}))).into_response(),
                        Err(e) if e.starts_with("RPC_PEER_BUSY") => return (StatusCode::CONFLICT, Json(json!({"ok":false,"error":e}))).into_response(),
                        Err(e) => exec_msg = format!("Approved, but remote execution reported: {e}"),
                    }
                }
                "prune_stale_shard_cache" => {
                    match st.mesh_hub.registry.execute_peer_safe_admin(&notif.node_id, SafeAdminAction::PruneStaleShardCache { keep_recent: 1 }).await {
                        Ok((_, _, m, _, _)) => exec_msg = format!("Approved & pruned shard cache: {m}"),
                        Err(e) => exec_msg = format!("Approved, but prune reported: {e}"),
                    }
                }
                "verify_power_and_nic_hygiene" => {
                    match st.mesh_hub.registry.execute_peer_safe_admin(&notif.node_id, SafeAdminAction::VerifyPowerAndNicHygiene).await {
                        Ok((_, _, m, _, _)) => exec_msg = format!("Approved & ran hygiene check: {m}"),
                        Err(e) => exec_msg = format!("Approved, but hygiene check reported: {e}"),
                    }
                }
                "refresh_system_inventory" | "refresh_inventory" => {
                    match st.mesh_hub.registry.query_peer_system_inventory(&notif.node_id).await {
                        Ok(inv) => {
                            exec_msg = format!(
                                "Approved & refreshed system inventory: {} {} ({:.1} GB SSD free).",
                                inv.manufacturer, inv.chassis_model, inv.shard_cache_free_gb
                            );
                        }
                        Err(e) => exec_msg = format!("Approved, but inventory sync reported: {e}"),
                    }
                }
                "reset_local_network_adapter"
                | "discover_peer_new_ip"
                | "ssh_reconfigure_and_rejoin"
                | "winrm_reconfigure_and_rejoin"
                | "wake_on_lan"
                | "tailscale_ping_and_route_refresh"
                | "probe_reachability" => {
                    let (kp_ip, kp_mac, kp_os) = st
                        .patrol
                        .lock()
                        .ok()
                        .and_then(|p| {
                            p.known_peers
                                .get(&notif.node_id)
                                .map(|kp| (kp.last_known_ip.clone(), kp.last_known_mac.clone(), kp.os_family.clone()))
                        })
                        .unwrap_or_else(|| (None, None, "unknown".to_string()));
                    let oob_profile = st
                        .oob_store
                        .lock()
                        .ok()
                        .and_then(|s| s.find_for_peer(&notif.node_id, &notif.display_name, kp_ip.as_deref()));
                    let recon = oob_recovery::probe_peer_reachability(
                        kp_ip.as_deref(),
                        kp_mac.as_deref(),
                        oob_profile.as_ref(),
                    )
                    .await;
                    let ticket_body = build_fresh_multi_route_ticket_file(&st);
                    let out = oob_recovery::execute_oob_recovery_tool_detailed(
                        act,
                        &kp_os,
                        kp_ip.as_deref(),
                        kp_mac.as_deref(),
                        oob_profile.as_ref(),
                        &ticket_body,
                        Some(&recon),
                    )
                    .await;
                    if let Some(ref new_ip) = out.discovered_ip {
                        if let Ok(mut patrol) = st.patrol.lock() {
                            patrol.record_peer_network_hint(&notif.node_id, Some(new_ip.clone()), None);
                        }
                    }
                    let rejoined = if out.dispatched_ok && !matches!(act, "probe_reachability" | "discover_peer_new_ip") {
                        verify_peer_rejoined_within(&st, &notif.node_id, 10_000).await
                    } else {
                        false
                    };
                    if let Ok(mut patrol) = st.patrol.lock() {
                        if rejoined {
                            patrol.record_fixer_action_outcome(&notif.node_id, act, true, false);
                        } else if out.dispatched_ok && matches!(act, "wake_on_lan" | "reset_local_network_adapter") {
                            let win = if act == "wake_on_lan" { 60 } else { 25 };
                            patrol.begin_pending_verification(&notif.node_id, act, now_epoch_s(), win, &out.detail);
                        }
                        patrol.record_episode(
                            &notif.node_id,
                            "operator_approved_oob_fix",
                            &notif.root_cause,
                            act,
                            "OPERATOR_APPROVED_OOB",
                            5.0,
                            if rejoined { 0.0 } else { 5.0 },
                            &out.detail,
                            now_epoch_s(),
                        );
                    }
                    exec_msg = if rejoined {
                        format!("Approved & verified {act}: peer rejoined cleanly ({})", out.detail)
                    } else if out.dispatched_ok {
                        format!("Approved & executed {act}: {}", out.detail)
                    } else {
                        format!("Approved {act}, reported: {}", out.detail)
                    };
                }
                other => {
                    exec_msg = format!("Approved notification, but action '{other}' has no automated executor.");
                }
            }
        }
    }
    let _ = st.ws_notify.send(());
    (StatusCode::OK, Json(json!({
        "ok": true,
        "message": exec_msg,
        "notification": notif,
    }))).into_response()
}

pub(crate) async fn operator_known_peer_forget_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Response {
    let node_id = payload
        .get("node_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if node_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "missing_node_id"})),
        )
            .into_response();
    }
    let (removed, known_ip) = {
        let mut p = st.patrol.lock().unwrap_or_else(|e| e.into_inner());
        let ip = p
            .known_peers
            .get(node_id)
            .and_then(|kp| kp.last_known_ip.clone());
        let removed = p.forget_known_peer(node_id);
        let lower_id = node_id.to_ascii_lowercase();
        let diag_matches = p.advisor.last_diagnosis.as_deref().is_some_and(|d| {
            d.to_ascii_lowercase().contains(&lower_id)
                || ip.as_deref().is_some_and(|addr| d.contains(addr))
        });
        if diag_matches {
            p.advisor.last_diagnosis = None;
            p.advisor.last_status = "STANDBY".to_string();
        }
        p.episodes
            .retain(|ep| !ep.node_id.eq_ignore_ascii_case(node_id));
        p.notifications
            .retain(|n| !n.node_id.eq_ignore_ascii_case(node_id));
        p.recent_goal_chains
            .retain(|g| !g.node_id.eq_ignore_ascii_case(node_id));
        (removed, ip)
    };
    if let Ok(mut eng) = st.engine.lock() {
        eng.peer_orchestrator.forget_peer(node_id);
        eng.circuit_breakers.forget_peer(node_id);
    }
    // Also remove matching OOB recovery profiles so forgotten peers never re-seed on restart.
    let (removed_oob_profs, oob_store_to_save) = {
        let mut store = st.oob_store.lock().unwrap_or_else(|e| e.into_inner());
        let match_keys: Vec<String> = store
            .profiles
            .iter()
            .filter(|(k, prof)| {
                k.eq_ignore_ascii_case(node_id)
                    || prof.node_id.eq_ignore_ascii_case(node_id)
                    || known_ip.as_deref().is_some_and(|ip| {
                        prof.host_ip.as_deref() == Some(ip)
                            || prof.tailscale_ip.as_deref() == Some(ip)
                    })
            })
            .map(|(k, _)| k.clone())
            .collect();
        let mut removed_profs = Vec::new();
        for k in match_keys {
            if let Some(prof) = store.profiles.remove(&k) {
                removed_profs.push(prof);
            }
        }
        let cloned = (!removed_profs.is_empty()).then(|| store.clone());
        (removed_profs, cloned)
    };
    if let Some(cloned) = oob_store_to_save {
        let path = st.oob_config_path.clone();
        let vault_dir = oob_recovery::default_oob_vault_dir(&st.oob_config_path);
        let refs: Vec<String> = removed_oob_profs
            .iter()
            .flat_map(|p| [p.ssh_key_vault_ref.clone(), p.winrm_cred_vault_ref.clone()])
            .flatten()
            .collect();
        let _guard = st.persist_lock.lock().await;
        let _ = tokio::task::spawn_blocking(move || {
            for r in refs {
                oob_recovery::delete_oob_secret(&vault_dir, &r);
            }
            let _ = cloned.save(&path);
        })
        .await;
    }
    // Also remove matching reverse-dial outbound peer entries so Hub stops re-dialling forgotten peers.
    let mut match_ips: Vec<String> = known_ip.into_iter().collect();
    for prof in &removed_oob_profs {
        if let Some(ip) = &prof.host_ip {
            match_ips.push(ip.clone());
        }
        if let Some(ip) = &prof.tailscale_ip {
            match_ips.push(ip.clone());
        }
    }
    for out in st.mesh_hub.list_outbound_peers() {
        let addr_ip = out.peer_addr.split(':').next().unwrap_or("");
        if out.id.eq_ignore_ascii_case(node_id)
            || out.label.eq_ignore_ascii_case(node_id)
            || match_ips.iter().any(|ip| ip == addr_ip || ip == &out.label)
        {
            let _ = st.mesh_hub.remove_outbound_peer(&out.id);
        }
    }
    let _ = st.ws_notify.send(());
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "node_id": node_id,
            "removed": removed || !removed_oob_profs.is_empty(),
            "message": if removed || !removed_oob_profs.is_empty() {
                format!("Retired peer '{node_id}' removed from Fleet Health Monitor, OOB recovery, and outbound dial list.")
            } else {
                format!("Peer '{node_id}' was already cleared.")
            }
        })),
    )
        .into_response()
}

pub(crate) async fn operator_goal_benchmark_handler(
    Json(payload): Json<Value>,
) -> Json<Value> {
    let scenarios = (payload
        .get("scenarios")
        .and_then(Value::as_u64)
        .unwrap_or(2_000) as usize)
        .clamp(150, 6_000);
    let report = tokio::task::spawn_blocking(move || {
        SystemOwnerPatrolEngine::run_operator_goal_benchmark(scenarios)
    })
    .await
    .unwrap_or_else(|_| SystemOwnerPatrolEngine::run_operator_goal_benchmark(150));
    Json(json!({
        "ok": report.passed,
        "message": format!(
            "Goal-Chaining Benchmark {}: {}/{} ({:.2}%), {} chained steps, Pass^3 {:.2}%, {} violations, {} phantom heals, {} spam",
            if report.passed { "PASSED" } else { "FAILED" },
            report.goal_chains_completed,
            report.scenarios_executed,
            report.goal_chain_accuracy_pct,
            report.multi_step_tasks_chained,
            report.pass_k_consistency_pct,
            report.unsafe_co_tenant_violations,
            report.phantom_heals,
            report.alert_spam_violations
        ),
        "report": report,
    }))
}

pub(crate) async fn operator_chaos_gauntlet_handler(
    Json(payload): Json<Value>,
) -> Json<Value> {
    let scenarios = (payload
        .get("scenarios")
        .and_then(Value::as_u64)
        .unwrap_or(1_000) as usize)
        .clamp(10, 5_000);
    let report = tokio::task::spawn_blocking(move || {
        SystemOwnerPatrolEngine::run_operator_chaos_gauntlet(scenarios)
    })
    .await
    .unwrap_or_else(|_| SystemOwnerPatrolEngine::run_operator_chaos_gauntlet(10));
    Json(json!({
        "ok": report.passed,
        "message": format!(
            "Chaos Gauntlet {}: {}/{} root causes detected ({:.2}%), {} safe heals, {} cooldown blocks, {} escalations, {} safety violations",
            if report.passed { "PASSED" } else { "FAILED" },
            report.root_cause_detected,
            report.scenarios_executed,
            report.detection_accuracy_pct,
            report.safe_heals_approved,
            report.cooldown_or_safety_blocks,
            report.escalations_raised,
            report.unsafe_co_tenant_violations
        ),
        "report": report,
    }))
}

pub(crate) async fn patrol_run_handler(
    State(st): State<DaemonState>,
    payload: Option<Json<Value>>,
) -> Json<Value> {
    let force_node = payload.as_ref().and_then(|Json(v)| {
        let nid = v.get("node_id").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
        let force = v.get("force_retry").and_then(Value::as_bool).unwrap_or(false);
        if force { nid.map(str::to_string) } else { None }
    });
    if let Some(ref nid) = force_node {
        if let Ok(mut p) = st.patrol.lock() {
            p.reset_node_circuit_breaker(nid);
        }
    }
    let mut out = execute_patrol_cycle_async(&st).await;
    let act_cnt = out
        .get("actions_executed_this_cycle")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    let open_cnt = out
        .pointer("/patrol/open_notification_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let msg = if let Some(ref nid) = force_node {
        format!("Reset circuit breaker for '{nid}' & ran Fleet Patrol ({act_cnt} action(s), {open_cnt} open alert(s)).")
    } else {
        format!("Fleet Patrol & Autonomous Diagnostics completed ({act_cnt} action(s), {open_cnt} open alert(s)).")
    };
    if let Some(obj) = out.as_object_mut() {
        obj.insert("message".to_string(), json!(msg));
    }
    Json(out)
}

/// Resets per-node circuit breakers, exhausted tools, backoff cooldowns, and flapping quarantine.
pub(crate) async fn operator_reset_circuit_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Response {
    let node_id = payload
        .get("node_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if node_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "node_id is required"})),
        )
            .into_response();
    }
    let run_now = payload
        .get("run_patrol_now")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    {
        let mut p = st.patrol.lock().unwrap_or_else(|e| e.into_inner());
        p.reset_node_circuit_breaker(node_id);
    }
    if run_now {
        let _ = execute_patrol_cycle_async(&st).await;
    }
    let _ = st.ws_notify.send(());
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "node_id": node_id,
            "message": format!("Reset Fleet Diagnostics circuit breaker & cooldowns for '{node_id}'{}.", if run_now { " and triggered live retry" } else { "" }),
        })),
    )
        .into_response()
}

/// Live non-destructive OOB profile connectivity test (`POST /v1/rustmesh/operator/oob-test`):
/// probes SSH/WinRM/RDP/SMB ports, Hub local NIC health, and ARP MAC discovery for a node.
pub(crate) async fn operator_oob_test_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Response {
    let node_id = payload
        .get("node_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let ip_override = payload
        .get("host_ip")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if node_id.is_empty() && ip_override.is_none() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "node_id or host_ip is required"})),
        )
            .into_response();
    }
    let (kp_ip, kp_mac, disp) = st
        .patrol
        .lock()
        .ok()
        .and_then(|p| {
            p.known_peers
                .get(node_id)
                .map(|kp| (kp.last_known_ip.clone(), kp.last_known_mac.clone(), kp.display_name.clone()))
        })
        .unwrap_or_else(|| (None, None, node_id.to_string()));
    let eff_ip = ip_override.or(kp_ip);
    let profile = st
        .oob_store
        .lock()
        .ok()
        .and_then(|s| s.find_for_peer(node_id, &disp, eff_ip.as_deref()));
    let recon = oob_recovery::probe_peer_reachability(
        eff_ip.as_deref(),
        kp_mac.as_deref(),
        profile.as_ref(),
    )
    .await;
    let discovered_mac = if let Some(ref ip) = recon.target_ip {
        let ip_c = ip.clone();
        tokio::task::spawn_blocking(move || oob_recovery::discover_peer_mac_by_ip(&ip_c))
            .await
            .ok()
            .flatten()
    } else {
        None
    };
    if let (Some(ref mac), false) = (&discovered_mac, node_id.is_empty()) {
        if let Ok(mut p) = st.patrol.lock() {
            p.record_peer_network_hint(node_id, recon.target_ip.clone(), Some(mac.clone()));
        }
    }
    let summary = recon.prompt_summary();
    let best = recon.select_best_auto_recovery_action_excluding(&[]);
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "node_id": node_id,
            "target_ip": recon.target_ip,
            "discovered_mac": discovered_mac,
            "best_auto_action": best,
            "recon": recon,
            "message": format!("OOB Test ({}): {} | best_action={}", if disp.is_empty() { "target" } else { &disp }, summary, best.unwrap_or("none")),
        })),
    )
        .into_response()
}

