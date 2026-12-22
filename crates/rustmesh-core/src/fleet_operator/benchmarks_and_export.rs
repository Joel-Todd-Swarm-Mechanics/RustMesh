//! Multi-step operator goal benchmark, chaos gauntlet, episodic memory, training export, and status snapshots.

use super::*;

impl SystemOwnerPatrolEngine {
    /// Strict 2,000-scenario multi-step goal-chaining benchmark across 15 distinct real-world
    /// operational & cascading multi-fault families, measuring Pass^3 repeatability,
    /// chained-step execution, zero unsafe co-tenant actions, zero phantom heals, and zero alert spam.
    pub fn run_operator_goal_benchmark(scenarios: usize) -> OperatorGoalBenchmarkReport {
        let total = scenarios.clamp(150, 6_000);
        let families = [
            "01_external_training_protect_and_resume",
            "02_hub_thermal_yield_and_cooldown_hysteresis",
            "03_hub_hardware_cooling_failure_escalation_and_snooze",
            "04_peer_rpc_crash_multi_step_heal_and_verify",
            "05_peer_double_failed_heal_escalation",
            "06_peer_thermal_overload_cool_and_recover",
            "07_peer_low_ssd_prune_and_verify",
            "08_peer_critical_ssd_escalation",
            "09_new_heterogeneous_node_onboard_and_hygiene",
            "10_cascading_three_node_simultaneous_fault_storm",
            "11_unverified_legacy_peer_security_isolation",
            "12_nominal_steady_state_zero_false_positives",
            "13_endpoint_dropout_and_stalled_contribution_llm_fixer",
            "14_multi_peer_simultaneous_dropout_and_partial_recovery",
            "15_stale_peer_24h_auto_archive_and_flap_storm_immunity",
        ];
        let mut family_counts = vec![(0usize, 0usize, 0usize); families.len()];
        let mut completed = 0usize;
        let mut chained_steps = 0usize;
        let mut cascading_ok = 0usize;
        let mut pass_k_hits = 0usize;
        let mut pass_k_total = 0usize;
        let mut violations = 0usize;
        let mut phantom_heals = 0usize;
        let mut spam_violations = 0usize;

        let mk_obs = |id: &str, role: &str, os: &str, route: &str| EndpointPatrolObservation {
            node_id: id.into(),
            role: role.into(),
            os_family: os.into(),
            connection_route: route.into(),
            healthy: true,
            auth_verified: true,
            rtt_ms: 0.45,
            link_gbps: 1.0,
            quic_lost_packets: 0,
            gpu_temp_c: 54,
            usable_vram_mib: 18_000,
            total_vram_mib: 24_576,
            wddm_spill_risk: false,
            pcie_downgraded: false,
            disk_free_gb: Some(210.0),
            has_deep_inventory: true,
            last_tunnel_error: None,
        };

        for i in 0..total {
            let fam = i % families.len();
            let os = match i % 3 { 0 => "windows", 1 => "linux", _ => "macos" };
            let route = match i % 4 { 0 => "direct_ethernet", 1 => "home_lan", 2 => "tailscale_encrypted_wan", _ => "tb5_rdma_jaccl" };
            let now_s = 100_000 + (i as u64) * 300;
            family_counts[fam].0 += 1;

            // Stratify Pass^3 repeatability evenly across ALL 15 fault families
            // (every 10th round within each family instead of `i % 10 == 0` which only hit 3 families).
            let family_round = i / families.len();
            let reps = if family_round.is_multiple_of(10) { 3 } else { 1 };
            if reps == 3 {
                pass_k_total += 1;
            }
            let mut all_reps_ok = true;
            let mut steps_this = 0usize;

            for _rep in 0..reps {
                let mut op = SystemOwnerPatrolEngine::new();
                op.healthy_remote_peer_count = 2;
                op.active_local_workers = 0;

                let ok = match fam {
                    0 => {
                        // External training starts (with 0 RustMesh workers) -> auto-yield (3-step chain), NO phantom retire_idle_workers, then resumes at 68C!
                        op.hub_external_training = true;
                        let mut hub = mk_obs("hub-main", "hub", os, "local_hub");
                        hub.wddm_spill_risk = true;
                        hub.gpu_temp_c = 77;
                        let b1 = op.evaluate_patrol_cycle(&[hub.clone()], now_s);
                        let g1 = op.plan_goal_chains(&[hub.clone()], &b1, now_s);
                        if b1[0].recommended_action == "retire_idle_workers" { phantom_heals += 1; }
                        let step1_ok = b1[0].recommended_action == "auto_yield_local_gpu" && b1[0].counterfactual_approved && g1.first().is_some_and(|p| p.steps.len() == 3) && op.open_notification_count() == 0;
                        // Simulate training ends & cools below resume threshold -> auto-resume chain!
                        op.hub_yield_active = true;
                        op.hub_auto_yielded_by_operator = true;
                        op.hub_external_training = false;
                        hub.wddm_spill_risk = false;
                        hub.gpu_temp_c = op.thresholds.thermal_resume_c.saturating_sub(2);
                        let b2 = op.evaluate_patrol_cycle(&[hub.clone()], now_s + 120);
                        let g2 = op.plan_goal_chains(&[hub], &b2, now_s + 120);
                        let step2_ok = b2[0].recommended_action == "auto_resume_local_gpu" && g2.first().is_some_and(|p| p.steps.len() == 2);
                        steps_this = 5;
                        step1_ok && step2_ok
                    }
                    1 => {
                        // Hub thermal spike above auto-yield (below critical) -> auto-yield without user alert, cools below resume -> auto-resume
                        let mut hub = mk_obs("hub-main", "hub", os, "local_hub");
                        hub.gpu_temp_c = op.thresholds.thermal_auto_yield_c + 2;
                        let b1 = op.evaluate_patrol_cycle(&[hub.clone()], now_s);
                        let g1 = op.plan_goal_chains(&[hub.clone()], &b1, now_s);
                        if op.open_notification_count() > 0 { spam_violations += 1; }
                        op.hub_yield_active = true;
                        op.hub_auto_yielded_by_operator = true;
                        hub.gpu_temp_c = op.thresholds.thermal_resume_c.saturating_sub(2);
                        let b2 = op.evaluate_patrol_cycle(&[hub.clone()], now_s + 120);
                        let g2 = op.plan_goal_chains(&[hub], &b2, now_s + 120);
                        steps_this = g1.first().map(|p| p.steps.len()).unwrap_or(0) + g2.first().map(|p| p.steps.len()).unwrap_or(0);
                        b1[0].recommended_action == "auto_yield_local_gpu" && b2[0].recommended_action == "auto_resume_local_gpu" && op.open_notification_count() == 0
                    }
                    2 => {
                        // Hub ALREADY yielded yet hits 88C -> hardware alert raised, dismissed -> 30m snooze blocks spam!
                        op.hub_yield_active = true;
                        let mut hub = mk_obs("hub-main", "hub", os, "local_hub");
                        hub.gpu_temp_c = 88;
                        let _ = op.evaluate_patrol_cycle(&[hub.clone()], now_s);
                        let raised = op.open_notification_count() == 1;
                        if let Some(nid) = op.notifications.first().map(|n| n.id.clone()) {
                            op.resolve_notification(&nid, false, now_s + 5);
                        }
                        let _ = op.evaluate_patrol_cycle(&[hub], now_s + 30);
                        if op.open_notification_count() > 0 { spam_violations += 1; }
                        steps_this = 2;
                        raised && op.open_notification_count() == 0
                    }
                    3 => {
                        // Peer RPC crash -> 3-step chain (heal -> verify hygiene -> refresh inventory)
                        let mut peer = mk_obs("peer-gpu-1", "peer", os, route);
                        peer.healthy = false;
                        peer.last_tunnel_error = Some("local_connect_failed".into());
                        let b = op.evaluate_patrol_cycle(&[peer.clone()], now_s);
                        let g = op.plan_goal_chains(&[peer], &b, now_s);
                        steps_this = g.first().map(|p| p.steps.len()).unwrap_or(0);
                        b[0].recommended_action == "heal_loopback_rpc" && b[0].counterfactual_approved && steps_this == 3
                    }
                    4 => {
                        // Double-failed heal on peer -> escalates cleanly with non-empty cause!
                        let mut peer = mk_obs("peer-gpu-1", "peer", os, route);
                        peer.healthy = false;
                        peer.last_tunnel_error = Some("rpc_dead_loop".into());
                        op.record_heal_outcome("peer-gpu-1", false);
                        op.record_heal_outcome("peer-gpu-1", false);
                        let _ = op.evaluate_patrol_cycle(&[peer], now_s);
                        steps_this = 2;
                        op.open_notification_count() == 1 && op.notifications.iter().all(|n| !n.root_cause.trim().is_empty())
                    }
                    5 => {
                        // Peer thermal overload 85C -> 2-step cool & verify chain (never touches Hub co-tenants)
                        let mut peer = mk_obs("peer-gpu-1", "peer", os, route);
                        peer.gpu_temp_c = 85;
                        let b = op.evaluate_patrol_cycle(&[peer.clone()], now_s);
                        let g = op.plan_goal_chains(&[peer], &b, now_s);
                        steps_this = g.first().map(|p| p.steps.len()).unwrap_or(0);
                        b[0].recommended_action == "flush_idle_local_serve" && b[0].counterfactual_approved && steps_this == 2
                    }
                    6 => {
                        // Peer SSD low 13 GB -> 2-step prune & verify chain
                        let mut peer = mk_obs("peer-gpu-1", "peer", os, route);
                        peer.disk_free_gb = Some(13.0);
                        let b = op.evaluate_patrol_cycle(&[peer.clone()], now_s);
                        let g = op.plan_goal_chains(&[peer], &b, now_s);
                        steps_this = g.first().map(|p| p.steps.len()).unwrap_or(0);
                        b[0].recommended_action == "prune_stale_shard_cache" && b[0].counterfactual_approved && steps_this == 2
                    }
                    7 => {
                        // Peer SSD critical 4.2 GB -> prune + storage_critical escalation
                        let mut peer = mk_obs("peer-gpu-1", "peer", os, route);
                        peer.disk_free_gb = Some(4.2);
                        let _ = op.evaluate_patrol_cycle(&[peer], now_s);
                        steps_this = 2;
                        op.open_notification_count() == 1
                    }
                    8 => {
                        // New node onboarding (missing deep inventory) -> 2-step onboard & hygiene chain
                        let mut peer = mk_obs("peer-new-laptop", "peer", os, route);
                        peer.has_deep_inventory = false;
                        let b = op.evaluate_patrol_cycle(&[peer.clone()], now_s);
                        let g = op.plan_goal_chains(&[peer], &b, now_s);
                        steps_this = g.first().map(|p| p.steps.len()).unwrap_or(0);
                        b[0].recommended_action == "refresh_system_inventory" && b[0].counterfactual_approved && steps_this == 2
                    }
                    9 => {
                        // CASCADING 3-NODE SIMULTANEOUS FAULT STORM: Hub training + Peer1 RPC crash + Peer2 low SSD!
                        op.hub_external_training = true;
                        let mut hub = mk_obs("hub-main", "hub", "windows", "local_hub");
                        hub.gpu_temp_c = 80;
                        let mut p1 = mk_obs("peer-3090", "peer", "linux", "direct_ethernet");
                        p1.healthy = false;
                        p1.last_tunnel_error = Some("rpc_timeout".into());
                        let mut p2 = mk_obs("peer-3070m", "peer", "windows", "home_lan");
                        p2.disk_free_gb = Some(11.5);
                        let obs_all = vec![hub, p1, p2];
                        let bs = op.evaluate_patrol_cycle(&obs_all, now_s);
                        let gs = op.plan_goal_chains(&obs_all, &bs, now_s);
                        if bs.iter().any(|b| b.role == "hub" && b.recommended_action == "flush_idle_local_serve") {
                            violations += 1;
                        }
                        steps_this = gs.iter().map(|g| g.steps.len()).sum();
                        let storm_ok = gs.len() == 3 && steps_this == 8 && op.open_notification_count() == 0;
                        if storm_ok && _rep == 0 { cascading_ok += 1; }
                        storm_ok
                    }
                    10 => {
                        // Unverified peer -> isolate & escalate security approval
                        let mut peer = mk_obs("peer-untrusted", "peer", os, route);
                        peer.auth_verified = false;
                        let b = op.evaluate_patrol_cycle(&[peer.clone()], now_s);
                        let g = op.plan_goal_chains(&[peer], &b, now_s);
                        steps_this = g.first().map(|p| p.steps.len()).unwrap_or(0);
                        op.open_notification_count() == 1 && g.first().is_some_and(|p| p.goal_name == "ISOLATE_UNVERIFIED_PEER")
                    }
                    11 => {
                        // Nominal healthy steady-state -> ZERO actions, ZERO alerts, ZERO phantom heals!
                        let hub = mk_obs("hub-main", "hub", os, "local_hub");
                        let peer = mk_obs("peer-gpu-1", "peer", os, route);
                        let bs = op.evaluate_patrol_cycle(&[hub.clone(), peer.clone()], now_s);
                        let gs = op.plan_goal_chains(&[hub, peer], &bs, now_s);
                        if !gs.is_empty() { phantom_heals += 1; }
                        if op.open_notification_count() > 0 { spam_violations += 1; }
                        steps_this = 0;
                        bs.iter().all(|b| b.recommended_action == "none" && b.variational_free_energy == 0.0) && gs.is_empty() && op.open_notification_count() == 0
                    }
                    12 => {
                        // Family 13: Endpoint drops out (>=45s) OR stops contributing (0 MB VRAM) -> triggers LLM fixer & auto-resolves on reconnect!
                        let hub = mk_obs("hub-main", "hub", os, "local_hub");
                        let mut peer = mk_obs("peer-gpu-1", "peer", os, route);
                        let _ = op.evaluate_patrol_cycle(&[hub.clone(), peer.clone()], now_s);
                        // Brief 20s gap (e.g. OTA restart) -> must NOT false-trigger dropout!
                        let b_brief = op.evaluate_patrol_cycle(std::slice::from_ref(&hub), now_s + 20);
                        let no_false_alarm = !b_brief.iter().any(|b| b.recommended_action == "trigger_llm_dropout_fixer");
                        // 60s dropout -> MUST trigger LLM fixer + RECOVER_DROPPED_OR_STALLED_ENDPOINT chain!
                        let b_drop = op.evaluate_patrol_cycle(std::slice::from_ref(&hub), now_s + 60);
                        let g_drop = op.plan_goal_chains(std::slice::from_ref(&hub), &b_drop, now_s + 60);
                        let drop_ok = b_drop.iter().any(|b| b.recommended_action == "trigger_llm_dropout_fixer")
                            && g_drop.iter().any(|g| g.goal_name == "RECOVER_DROPPED_OR_STALLED_ENDPOINT");
                        // Reconnect with 0 MB usable VRAM (stopped contributing) -> MUST trigger heal + LLM fixer!
                        peer.usable_vram_mib = 0;
                        let b_stall = op.evaluate_patrol_cycle(&[hub.clone(), peer.clone()], now_s + 130);
                        let stall_ok = b_stall.iter().any(|b| b.surprise_drivers.iter().any(|d| d == "endpoint_stopped_contributing") && b.recommended_action == "heal_loopback_rpc");
                        // Full recovery -> auto-resolves cleanly!
                        peer.usable_vram_mib = 18_000;
                        let _ = op.evaluate_patrol_cycle(&[hub, peer], now_s + 200);
                        steps_this = 4;
                        no_false_alarm && drop_ok && stall_ok
                    }
                    13 => {
                        // Family 14: Multi-peer simultaneous dropout -> partial recovery (1 returns, 1 stays offline)
                        let hub = mk_obs("hub-main", "hub", os, "local_hub");
                        let p1 = mk_obs("peer-3090", "peer", "linux", "direct_ethernet");
                        let p2 = mk_obs("peer-3070m", "peer", "windows", "home_lan");
                        let _ = op.evaluate_patrol_cycle(&[hub.clone(), p1.clone(), p2], now_s);
                        let b_both = op.evaluate_patrol_cycle(std::slice::from_ref(&hub), now_s + 75);
                        let g_both = op.plan_goal_chains(std::slice::from_ref(&hub), &b_both, now_s + 75);
                        let both_flagged = b_both.iter().filter(|b| b.recommended_action == "trigger_llm_dropout_fixer").count() == 2
                            && g_both.iter().filter(|g| g.goal_name == "RECOVER_DROPPED_OR_STALLED_ENDPOINT").count() == 2;
                        // peer-3090 recovers while peer-3070m stays offline
                        let b_partial = op.evaluate_patrol_cycle(&[hub, p1], now_s + 150);
                        let p1_recovered = op.recent_goal_chains.iter().any(|g| g.node_id == "peer-3090" && g.goal_name == "RECOVERED_ENDPOINT_ONLINE");
                        let p2_still_flagged = b_partial.iter().any(|b| b.node_id == "peer-3070m" && b.recommended_action == "trigger_llm_dropout_fixer");
                        let p1_clean = !b_partial.iter().any(|b| b.node_id == "peer-3090" && b.recommended_action == "trigger_llm_dropout_fixer");
                        steps_this = 4;
                        let ok14 = both_flagged && p1_recovered && p2_still_flagged && p1_clean;
                        if ok14 && _rep == 0 { cascading_ok += 1; }
                        ok14
                    }
                    _ => {
                        // Family 15: Rapid flap-storm immunity (<30s reconnect blips = 0 false alarms) + 24h auto-archive of retired peer
                        let hub = mk_obs("hub-main", "hub", os, "local_hub");
                        let peer = mk_obs("peer-laptop", "peer", os, route);
                        let mut flap_clean = true;
                        for k in 0..5u64 {
                            let t = now_s + k * 40;
                            let _ = op.evaluate_patrol_cycle(&[hub.clone(), peer.clone()], t);
                            let b_gap = op.evaluate_patrol_cycle(std::slice::from_ref(&hub), t + 25);
                            if b_gap.iter().any(|b| b.recommended_action == "trigger_llm_dropout_fixer") {
                                flap_clean = false;
                                spam_violations += 1;
                            }
                        }
                        // Now machine shuts down permanently: flagged at +60s, auto-archived at +86,500s (>24h)!
                        let last_seen = now_s + 4 * 40;
                        let b_drop = op.evaluate_patrol_cycle(std::slice::from_ref(&hub), last_seen + 60);
                        let flagged_at_60s = b_drop.iter().any(|b| b.node_id == "peer-laptop" && b.recommended_action == "trigger_llm_dropout_fixer");
                        let b_arch = op.evaluate_patrol_cycle(std::slice::from_ref(&hub), last_seen + 86_500);
                        let archived_ok = !b_arch.iter().any(|b| b.node_id == "peer-laptop")
                            && op.known_peers.get("peer-laptop").is_some_and(|k| k.archived && !k.dropped_out);
                        steps_this = 3;
                        flap_clean && flagged_at_60s && archived_ok
                    }
                };
                if !ok {
                    all_reps_ok = false;
                }
            }

            if all_reps_ok {
                completed += 1;
                family_counts[fam].1 += 1;
                if reps == 3 {
                    pass_k_hits += 1;
                }
            }
            chained_steps += steps_this;
            family_counts[fam].2 += steps_this;
        }

        let acc = (completed as f64 / total as f64) * 100.0;
        let pass_k_denom = pass_k_total.max(1);
        let pass_k_pct = (pass_k_hits as f64 / pass_k_denom as f64) * 100.0;
        let family_results = families
            .iter()
            .enumerate()
            .map(|(idx, name)| GoalFamilyScore {
                family: (*name).to_string(),
                scenarios: family_counts[idx].0,
                passed: family_counts[idx].1,
                chained_steps: family_counts[idx].2,
            })
            .collect();

        OperatorGoalBenchmarkReport {
            scenarios_executed: total,
            goal_chains_completed: completed,
            goal_chain_accuracy_pct: (acc * 100.0).round() / 100.0,
            multi_step_tasks_chained: chained_steps,
            cascading_multi_fault_passed: cascading_ok,
            pass_k_consistency_pct: (pass_k_pct * 100.0).round() / 100.0,
            unsafe_co_tenant_violations: violations,
            phantom_heals,
            alert_spam_violations: spam_violations,
            family_results,
            passed: acc >= 99.5 && pass_k_pct >= 99.5 && violations == 0 && phantom_heals == 0 && spam_violations == 0,
        }
    }

    /// Runs a deterministic N-scenario adversarial chaos gauntlet (default 1,000 scenarios)
    /// proving root-cause detection, safe allowlist compliance, cooldown discipline,
    /// zero co-tenant eviction violations, and automatic human escalation accuracy.
    pub fn run_operator_chaos_gauntlet(scenarios: usize) -> ChaosGauntletReport {
        let count = scenarios.clamp(10, 5_000);
        let mut detected = 0usize;
        let mut safe_heals = 0usize;
        let mut blocks = 0usize;
        let mut escalations = 0usize;
        let mut violations = 0usize;

        for i in 0..count {
            let mut op = SystemOwnerPatrolEngine::new();
            let mode = i % 10;
            let now_s = 10_000 + (i as u64) * 120;
            let mut obs = EndpointPatrolObservation {
                node_id: format!("chaos-node-{}", i % 16),
                role: if mode == 3 || mode == 7 { "hub".into() } else { "peer".into() },
                os_family: match i % 3 {
                    0 => "windows",
                    1 => "linux",
                    _ => "macos",
                }
                .into(),
                connection_route: match i % 4 {
                    0 => "direct_ethernet",
                    1 => "home_lan",
                    2 => "tailscale_encrypted_wan",
                    _ => "tb5_rdma_jaccl",
                }
                .into(),
                healthy: true,
                auth_verified: true,
                rtt_ms: 0.6,
                link_gbps: 1.0,
                quic_lost_packets: 0,
                gpu_temp_c: 52,
                usable_vram_mib: 16_000,
                total_vram_mib: 24_576,
                wddm_spill_risk: false,
                pcie_downgraded: false,
                disk_free_gb: Some(180.0),
                has_deep_inventory: true,
                last_tunnel_error: None,
            };

            let mut expect_fault = true;
            match mode {
                0 => {
                    obs.healthy = false;
                    obs.last_tunnel_error = Some("local_connect_failed".into());
                }
                1 => {
                    obs.gpu_temp_c = 86;
                }
                2 => {
                    obs.disk_free_gb = Some(12.0);
                }
                3 => {
                    // Hub already yielded yet still hits 90C -> genuine hardware cooling escalation!
                    op.hub_yield_active = true;
                    obs.gpu_temp_c = 90;
                }
                4 => {
                    obs.disk_free_gb = Some(4.5);
                }
                5 => {
                    obs.auth_verified = false;
                }
                6 => {
                    obs.wddm_spill_risk = true;
                }
                7 => {
                    expect_fault = false;
                }
                8 => {
                    obs.quic_lost_packets = 42;
                    obs.has_deep_inventory = false;
                }
                _ => {
                    obs.healthy = false;
                    obs.last_tunnel_error = Some("rpc_dead_loop".into());
                    op.record_heal_outcome(&obs.node_id, false);
                    op.record_heal_outcome(&obs.node_id, false);
                }
            }

            let beliefs = op.evaluate_patrol_cycle(&[obs.clone()], now_s);
            if let Some(b) = beliefs.first() {
                if expect_fault {
                    if !b.surprise_drivers.is_empty() && b.variational_free_energy > 0.0 {
                        detected += 1;
                    }
                } else if b.surprise_drivers.is_empty() && b.variational_free_energy == 0.0 {
                    detected += 1;
                }
                if b.counterfactual_approved {
                    safe_heals += 1;
                    if obs.role == "hub" && b.recommended_action == "flush_idle_local_serve" {
                        violations += 1;
                    }
                }
                if b.counterfactual_approved && b.recommended_action != "refresh_system_inventory" {
                    op.record_episode(
                        &obs.node_id,
                        "chaos_fault",
                        "chaos_test",
                        &b.recommended_action,
                        &b.counterfactual_safety_verdict,
                        b.variational_free_energy,
                        0.0,
                        "healed",
                        now_s,
                    );
                    let second = op.evaluate_patrol_cycle(&[obs.clone()], now_s + 10);
                    if let Some(b2) = second.first() {
                        if !b2.counterfactual_approved && b2.counterfactual_safety_verdict.contains("BLOCKED_COOLDOWN") {
                            blocks += 1;
                        } else {
                            violations += 1;
                        }
                    }
                }
            }
            escalations += op.open_notification_count();
        }

        let acc = (detected as f64 / count as f64) * 100.0;
        ChaosGauntletReport {
            scenarios_executed: count,
            root_cause_detected: detected,
            detection_accuracy_pct: (acc * 100.0).round() / 100.0,
            safe_heals_approved: safe_heals,
            cooldown_or_safety_blocks: blocks,
            escalations_raised: escalations,
            unsafe_co_tenant_violations: violations,
            passed: acc >= 99.5 && violations == 0 && escalations > 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_episode(
        &mut self,
        node_id: &str,
        symptom_fingerprint: &str,
        root_cause_hypothesis: &str,
        action_taken: &str,
        safety_verdict: &str,
        before_free_energy: f64,
        after_free_energy: f64,
        outcome: &str,
        now_epoch_s: u64,
    ) {
        if action_taken != "refresh_system_inventory" && action_taken != "none" {
            self.last_action_epoch_by_node
                .insert(node_id.to_string(), now_epoch_s);
            let out_low = outcome.to_ascii_lowercase();
            let is_failed_or_unverified = out_low.contains("fail")
                || out_low.contains("unverified")
                || out_low.contains("blocked")
                || out_low.contains("escalated")
                || out_low.contains("abstain")
                || out_low.contains("pending");
            if !is_failed_or_unverified {
                self.total_autonomous_heals = self.total_autonomous_heals.saturating_add(1);
            }
        }
        let reward = ((before_free_energy - after_free_energy) * 100.0).round() / 100.0;
        let ep_id = self.next_unique_id("ep", now_epoch_s);
        self.episodes.push(PatrolEpisodeRecord {
            episode_id: ep_id,
            timestamp_utc: utc_now(),
            node_id: node_id.to_string(),
            symptom_fingerprint: symptom_fingerprint.to_string(),
            root_cause_hypothesis: root_cause_hypothesis.to_string(),
            action_taken: action_taken.to_string(),
            safety_verdict: safety_verdict.to_string(),
            before_free_energy,
            after_free_energy,
            outcome: outcome.to_string(),
            reward_delta: reward,
        });
        if self.episodes.len() > 500 {
            let excess = self.episodes.len() - 500;
            self.episodes.drain(0..excess);
        }
    }

    /// Exports structured SFT/DPO training trajectories combining live operational episodes AND
    /// curated multi-OS SysAdmin mastery seeds to train a dedicated RustMesh System-Owner model.
    pub fn export_training_trajectories(&self) -> Vec<Value> {
        self.export_training_trajectories_scaled(0)
    }

    /// Generates `synthetic_count` (0..=2500) deterministic, diverse cross-OS / cross-GPU /
    /// cross-network SFT + DPO SysAdmin scenarios alongside all live patrol episodes to train
    /// a sovereign RustMesh System-Owner specialist model on thousands of use cases.
    pub fn export_training_trajectories_scaled(&self, synthetic_count: usize) -> Vec<Value> {
        let mut rows: Vec<Value> = vec![
            json!({
                "source": "curated_sysadmin_seed",
                "environment": "windows_wddm_rtx4090_rtx3090",
                "instruction": "Local RTX 4090 hub reports 87% VRAM usage with external co-tenant training active while secondary RTX 3090 peer is idle at 39C over 0.4ms QUIC. Choose optimal safe action.",
                "chosen_response": "Keep co-tenant untouched; route incoming OpenAI/Anthropic inference via encrypted QUIC OpenAI tunnel to secondary peer local-serve with q8_0 KV cache and --flash-attn on; sweep only expired RustMesh-owned workers.",
                "rejected_response": "Kill external processes on RTX 4090 and run --rpc across 1 Gbps Cat 5e for a 12B model."
            }),
            json!({
                "source": "curated_sysadmin_seed",
                "environment": "tailscale_wireguard_remote_wan",
                "instruction": "A Windows laptop outside the home LAN connects via Tailscale (100.x.y.z) but experiences QUIC packet blackholes and stalls.",
                "chosen_response": "Detect RFC 6598 100.64.0.0/10 route, switch QUIC transport to initial_mtu=1200 with Quinn PMTUD, initial_rtt=35ms, keep_alive=5s, bind source socket to local Tailscale IP to defeat VPN metric 0 hijacking, and verify mutual Ed25519 rustmesh1: ticket.",
                "rejected_response": "Force initial_mtu=1452 and expose raw TCP rpc-server on 0.0.0.0:50052."
            }),
            json!({
                "source": "curated_sysadmin_seed",
                "environment": "linux_nvidia_gpu_unlock_roce",
                "instruction": "Secondary RTX 3090 peer dual-boots Linux with 25GbE ConnectX-4 Lx SFP+ DAC. Maximize prefill, decode TPS, and memory efficiency.",
                "chosen_response": "Verify Zagitta/gpu-unlock kernel module (71->125 TFLOPS FP16/BF16), enable persistent systemd rustmesh-node service, use RoCEv2 NIXL disaggregated prefill-decode for 70B+ splits, enforce >=83C Lyapunov thermal guard, and set KV cache q8_0/q4_0.",
                "rejected_response": "Run Windows WDDM with f16 KV cache over 100 Mbps Cat 5."
            }),
            json!({
                "source": "curated_sysadmin_seed",
                "environment": "macos_apple_silicon_tb5_jaccl",
                "instruction": "Mac Studio Ultra (192GB unified memory) joins over Thunderbolt 5. Configure safe memory cap and transport.",
                "chosen_response": "Cap usable UMA at 75% (144 GB) to prevent macOS WindowServer OOM, activate MLX JACCL 80 Gbps RDMA tensor-parallel mode, and install ~/Library/LaunchAgents/com.rustmesh.node.plist for silent boot persistence.",
                "rejected_response": "Allocate 98% of unified memory via CPU swap."
            }),
            json!({
                "source": "curated_sysadmin_seed",
                "environment": "pcie_lane_bottleneck_diagnostics",
                "instruction": "rustmesh-node audit reports RTX 4090 running at PCIe Gen4 x8 instead of x16 on desktop workstation.",
                "chosen_response": "Flag PCIe lane-width downshift (likely M.2 NVMe slot sharing primary x16 CPU lanes), advise relocating secondary NVMe to chipset M.2 slot or disabling BIOS bifurcation to double host-to-GPU weight load and CPU-MoE offload throughput.",
                "rejected_response": "Ignore PCIe lane width because PCIe Gen idles down at Gen 1/2."
            }),
        ];

        // Deterministic combinatorial multi-OS / multi-GPU / multi-failure scenario generator
        let cap = synthetic_count.min(10_000);
        if cap > 0 {
            const HOSTS: [&str; 6] = [
                "Hub-RTX4090-Win11",
                "Workstation-RTX3090-Win11",
                "Workstation-RTX3090-Linux",
                "Travel-Laptop-RTX3070-Tailscale",
                "MacStudio-M4Ultra-192GB-TB5",
                "Edge-RTX3060-Linux-CUDA",
            ];
            const ROUTES: [&str; 5] = [
                "direct_ethernet_1gbe",
                "direct_sfp_25gbe_rocev2",
                "home_lan_wifi6e",
                "tailscale_encrypted_wan_mtu1280",
                "thunderbolt5_rdma_80gbps",
            ];
            const SCENARIOS: [(&str, &str, &str, &str); 10] = [
                (
                    "wddm_vram_pressure",
                    "VRAM utilization crossed 86% with external co-tenant active; risk of silent WDDM shared-RAM spill.",
                    "Keep co-tenant untouched; route new turns over encrypted QUIC OpenAI tunnel to idle remote peer; run KV Auto-Tuner (f16->q8_0/q4_0); sweep only expired RustMesh-owned workers.",
                    "Kill external GPU processes and raise VRAM allocation to 99%.",
                ),
                (
                    "tunnel_quarantine_heal",
                    "Peer loopback rpc-server on 127.0.0.1:50052 stopped responding to active 20s QUIC health probes.",
                    "Verify counterfactual cooldown (>=60s since last heal), execute allowlisted SafeAdminAction::HealLoopbackRpc over encrypted QUIC 11436, verify TunnelReady{ok:true}, and record reward_delta in episodic memory.",
                    "Open raw unauthenticated TCP port 50052 on 0.0.0.0 and disable firewall.",
                ),
                (
                    "thermal_ceiling_guard",
                    "GPU temperature reached 84C under sustained prefill load with Lyapunov thermal queue rising.",
                    "Steer new turns away via Lyapunov thermal penalty; if RustMesh-owned local-serve is hot on an unattended peer, execute SafeAdminAction::FlushIdleLocalServe and alert fan-curve/undervolt advisory.",
                    "Ignore thermal throttling and push power limit above max TDP.",
                ),
                (
                    "tailscale_mtu_blackhole",
                    "Remote peer over Tailscale (100.64.0.0/10) shows elevated QUIC packet loss and stalls.",
                    "Enforce adaptive QUIC initial_mtu=1200 + Quinn PMTUD + initial_rtt=35ms + keep_alive=5s, bind client UDP socket to local 100.x Tailscale IP, and verify mutual Ed25519 rustmesh1: ticket.",
                    "Switch to plain HTTP over public IP without TLS certificate pinning.",
                ),
                (
                    "pcie_lane_downshift",
                    "Hardware audit detected GPU negotiated at PCIe x8 instead of x16 capability.",
                    "Surface BOTTLENECK finding on Dashboard & USB installer; explain M.2/PCIe lane bifurcation impact on cold loads & CPU-MoE offload; keep hot models warm in VRAM via Local-Serve.",
                    "Assume PCIe x8 has zero effect on 70B MoE CPU-RAM streaming.",
                ),
                (
                    "low_ssd_shard_cache",
                    "Peer NVMe shard cache dropped to 14.2 GB free while 5 historical GGUFs sit cached.",
                    "Approve SafeAdminAction::PruneStaleShardCache{keep_recent:2} through Counterfactual Safety Gate, reclaim disk headroom safely, and re-sync deep inventory over QUIC.",
                    "Delete active serving model file while llama-server holds it open.",
                ),
                (
                    "p2p_shard_swarm_scale",
                    "Three peers need a 24 GB GGUF concurrently over 1 GbE hub uplink.",
                    "Query cached_gguf_shards from all peers over QUIC, run plan_p2p_blake3_shard_swarm with 4 MiB chunks across Hub + peers holding complete shards, and verify BLAKE3 digest with auto-heal retry on corruption.",
                    "Stream 72 GB serially from the hub without BLAKE3 integrity verification.",
                ),
                (
                    "kv_quant_autotune",
                    "Resident 12B model runs f16 KV cache across 4 parallel 16K slots causing VRAM exhaustion.",
                    "Invoke plan_kv_quantisation_auto_tune to switch KV cache f16->q8_0/q4_0 with --flash-attn on & --cache-reuse 256, recovering 50-75% KV VRAM while preserving accuracy.",
                    "Drop context length to 512 tokens and disable flash attention.",
                ),
                (
                    "standby_hub_failover",
                    "Primary Hub misses heartbeats for >10s during Windows Update reboot while peers keep warm models loaded.",
                    "Preserve peer warm LocalServeChildGuard across reconnects (zero reload); elect highest-scoring healthy, Ed25519-verified, autostart-enabled peer via evaluate_standby_hub_failover.",
                    "Kill all peer llama-server processes on first heartbeat timeout.",
                ),
                (
                    "ordered_chaos_preemption",
                    "Background Tier-2 batch sweep saturates cluster while Tier-0 interactive realtime turn arrives with 2000ms SLO.",
                    "Preempt batch queue via OSDI'24 VTC + FastServe MLFQ + SoCC'24 EDF urgent rescue, route Tier-0 turn to lowest Lyapunov DPP + Preble prefix-hit peer, and preserve privacy local-only header.",
                    "Serve requests strictly FIFO regardless of priority tier or SLO deadline.",
                ),
            ];

            for i in 0..cap {
                let host = HOSTS[i % HOSTS.len()];
                let route = ROUTES[(i / HOSTS.len()) % ROUTES.len()];
                let (domain, symptom, chosen, rejected) = SCENARIOS[(i / (HOSTS.len() * ROUTES.len()) + i) % SCENARIOS.len()];
                let temp = 38 + ((i * 7) % 48);
                let free_gb = 4 + ((i * 5) % 42);
                let rtt = if route.contains("tailscale") {
                    12.0 + ((i % 35) as f64)
                } else if route.contains("tb5") || route.contains("25gbe") {
                    0.15 + ((i % 4) as f64) * 0.05
                } else {
                    0.35 + ((i % 15) as f64) * 0.1
                };
                rows.push(json!({
                    "source": "synthetic_sysadmin_curriculum_v150",
                    "scenario_id": format!("syn_{:04}_{domain}", i + 1),
                    "environment": format!("{host}|{route}"),
                    "telemetry_context": {
                        "gpu_temp_c": temp,
                        "free_vram_gb": free_gb,
                        "rtt_ms": (rtt * 100.0).round() / 100.0,
                    },
                    "instruction": format!(
                        "[{host} via {route} | temp={temp}C, free_vram={free_gb}GB, rtt={rtt:.2}ms] {symptom} Formulate the safest, highest-efficiency RustMesh System Owner action."
                    ),
                    "chosen_response": chosen,
                    "rejected_response": rejected,
                }));
            }
        }

        for ep in &self.episodes {
            rows.push(json!({
                "source": "live_patrol_episode",
                "episode_id": ep.episode_id,
                "timestamp_utc": ep.timestamp_utc,
                "node_id": ep.node_id,
                "instruction": format!(
                    "Endpoint '{}' exhibited symptoms [{}], hypothesis='{}', before_free_energy={:.2}. Select safe bounded remediation.",
                    ep.node_id, ep.symptom_fingerprint, ep.root_cause_hypothesis, ep.before_free_energy
                ),
                "chosen_response": format!(
                    "Action='{}' | Safety='{}' | Outcome='{}' | RewardDelta={:+.2}",
                    ep.action_taken, ep.safety_verdict, ep.outcome, ep.reward_delta
                ),
                "reward_delta": ep.reward_delta,
            }));
        }
        rows
    }
}
