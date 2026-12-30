//! MAPE-K + Active Inference per-cycle evaluation over connected and dropped-out endpoints.

use super::*;

impl SystemOwnerPatrolEngine {
    /// Evaluates one full MAPE-K + Active Inference patrol cycle over all observed endpoints
    /// and returns ranked, counterfactually verified remediation proposals.
    pub fn evaluate_patrol_cycle(
        &mut self,
        observations: &[EndpointPatrolObservation],
        now_epoch_s: u64,
    ) -> Vec<ActiveInferenceEndpointBelief> {
        self.total_patrol_cycles = self.total_patrol_cycles.saturating_add(1);
        // Prune disconnected / ghost nodes so stale probes never linger in the UI
        let live_ids: std::collections::BTreeSet<&str> =
            observations.iter().map(|o| o.node_id.as_str()).collect();
        self.beliefs.retain(|k, _| live_ids.contains(k.as_str()));
        let mut results = Vec::with_capacity(observations.len());

        let in_grace = self.in_startup_grace(now_epoch_s);
        // Expire any overdue non-blocking pending verifications (e.g. WOL 60s window that never rejoined)
        let _expired_pending = self.expire_pending_verifications(now_epoch_s);
        // Clear stale flapping quarantines whose cooldown has elapsed
        self.flapping_quarantine_until
            .retain(|_, until| now_epoch_s < *until);

        for obs in observations {
            let mut free_energy = 0.0f64;
            let mut drivers = Vec::new();
            let mut proposed_action = "none".to_string();

            // Record bounded thermal sample history (max 12 samples) for dT/dt runaway slope
            if obs.gpu_temp_c > 0 {
                let hist = self
                    .thermal_history_by_node
                    .entry(obs.node_id.clone())
                    .or_default();
                if hist.last().map(|(t, _)| *t) != Some(now_epoch_s) {
                    hist.push((now_epoch_s, obs.gpu_temp_c));
                    if hist.len() > 12 {
                        let excess = hist.len() - 12;
                        hist.drain(0..excess);
                    }
                }
            }

            if !obs.healthy {
                free_energy += 4.5;
                drivers.push(format!(
                    "tunnel_fault:{}",
                    obs.last_tunnel_error.as_deref().unwrap_or("unhealthy")
                ));
                proposed_action = "heal_loopback_rpc".to_string();
            }
            let hub_already_shielded = obs.role == "hub" && self.hub_yield_active;
            let gpu_model_hint = self
                .gpu_models
                .get(&obs.node_id)
                .map(String::as_str)
                .unwrap_or("");
            let (latch_trip_c, latch_resume_c) = if obs.role == "hub" {
                (self.thresholds.thermal_auto_yield_c, self.thresholds.thermal_resume_c)
            } else {
                let pol = resolve_device_training_policy(
                    &self.thresholds,
                    &obs.node_id,
                    gpu_model_hint,
                    obs.total_vram_mib,
                    &obs.os_family,
                    false,
                );
                (
                    pol.thermal_pause_c.min(self.thresholds.thermal_auto_yield_c),
                    pol.thermal_resume_c.min(self.thresholds.thermal_resume_c),
                )
            };
            let thermally_latched = self.update_thermal_hysteresis_latch(
                &obs.node_id,
                obs.gpu_temp_c,
                latch_trip_c,
                latch_resume_c,
                now_epoch_s,
            );
            if let Some(slope) = self.thermal_slope_c_per_min(&obs.node_id) {
                if obs.gpu_temp_c >= self.thresholds.thermal_warn_c && slope >= 3.0 && !hub_already_shielded {
                    free_energy += 0.6;
                    drivers.push(format!("thermal_rising_fast:+{slope:.1}C/min"));
                }
            }
            if obs.gpu_temp_c >= self.thresholds.thermal_critical_c {
                free_energy += 3.5;
                drivers.push(format!("thermal_critical:{}C", obs.gpu_temp_c));
                if proposed_action == "none" && obs.role == "peer" {
                    proposed_action = "flush_idle_local_serve".to_string();
                } else if proposed_action == "none" && obs.role == "hub" && !self.hub_yield_active && self.healthy_remote_peer_count > 0 {
                    proposed_action = "auto_yield_local_gpu".to_string();
                } else if proposed_action == "none" && obs.role == "hub" && self.active_local_workers > 0 {
                    proposed_action = "retire_idle_workers".to_string();
                }
            } else if obs.gpu_temp_c >= latch_trip_c {
                if hub_already_shielded {
                    // Hub is already shielded & yielded off RustMesh traffic; external ML load below critical is healthy.
                    free_energy += 0.15;
                    drivers.push(format!("hub_shielded_external_load:{}C", obs.gpu_temp_c));
                } else {
                    free_energy += 2.2;
                    drivers.push(format!("thermal_auto_yield:{}C", obs.gpu_temp_c));
                    if proposed_action == "none" && obs.role == "hub" && self.healthy_remote_peer_count > 0 {
                        proposed_action = "auto_yield_local_gpu".to_string();
                    } else if proposed_action == "none" && obs.role == "hub" && self.active_local_workers > 0 {
                        proposed_action = "retire_idle_workers".to_string();
                    } else if proposed_action == "none" && obs.role == "peer" {
                        proposed_action = "flush_idle_local_serve".to_string();
                    }
                }
            } else if thermally_latched {
                free_energy += 0.6;
                drivers.push(format!(
                    "thermal_cooldown_latched:{}C_wait_le_{}C",
                    obs.gpu_temp_c, latch_resume_c
                ));
            } else if obs.gpu_temp_c >= self.thresholds.thermal_warn_c {
                if hub_already_shielded {
                    free_energy += 0.10;
                    drivers.push(format!("hub_shielded_external_load:{}C", obs.gpu_temp_c));
                } else {
                    free_energy += 0.9;
                    drivers.push(format!("thermal_warm:{}C", obs.gpu_temp_c));
                }
            }
            // Zero-human co-tenant training protection: if an external project is actively training on Hub
            // and cool remote GPU peers are available, immediately yield Hub hands-free and auto-resume once idle & cool!
            if obs.role == "hub"
                && self.hub_external_training
                && !self.hub_yield_active
                && self.healthy_remote_peer_count > 0
                && proposed_action == "none"
            {
                drivers.push("external_training_active_auto_yield".to_string());
                proposed_action = "auto_yield_local_gpu".to_string();
            } else if obs.role == "hub"
                && self.hub_yield_active
                && self.hub_auto_yielded_by_operator
                && !self.hub_external_training
                && !obs.wddm_spill_risk
                && !thermally_latched
                && obs.gpu_temp_c <= self.thresholds.thermal_resume_c
                && proposed_action == "none"
            {
                proposed_action = "auto_resume_local_gpu".to_string();
            }
            if obs.wddm_spill_risk {
                if obs.role == "hub" && self.active_local_workers == 0 {
                    // External co-tenant owns VRAM (zero RustMesh workers to retire): auto-yield silently!
                    if !self.hub_yield_active && self.healthy_remote_peer_count > 0 && proposed_action == "none" {
                        drivers.push("external_vram_pressure_auto_yield".to_string());
                        proposed_action = "auto_yield_local_gpu".to_string();
                    }
                } else {
                    free_energy += 2.6;
                    drivers.push("wddm_vram_spill_risk".to_string());
                    if proposed_action == "none" {
                        proposed_action = "retire_idle_workers".to_string();
                    }
                }
            }
            if let Some(gb) = obs.disk_free_gb {
                if gb < self.thresholds.disk_low_gb {
                    free_energy += if gb < self.thresholds.disk_critical_gb { 3.2 } else { 2.2 };
                    drivers.push(format!("low_ssd_cache_space:{gb:.1}GB"));
                    if proposed_action == "none" && obs.role == "peer" {
                        proposed_action = "prune_stale_shard_cache".to_string();
                    }
                }
            }
            // QUIC counters are cumulative for a connection. The first sample
            // establishes a baseline and cannot demonstrate fresh loss.
            let prev_lost = self
                .prev_quic_lost_by_node
                .insert(obs.node_id.clone(), obs.quic_lost_packets)
                .unwrap_or(obs.quic_lost_packets);
            let delta_lost = obs.quic_lost_packets.saturating_sub(prev_lost);
            if delta_lost > self.thresholds.quic_loss_warn_packets {
                free_energy += 1.5;
                drivers.push(format!("quic_packet_loss:{delta_lost}"));
            }
            if obs.role == "peer"
                && obs.rtt_ms > self.thresholds.rtt_warn_ms
                && obs.connection_route != "tailscale_encrypted_wan"
                && obs.connection_route != "wan_public"
            {
                free_energy += 1.1;
                drivers.push(format!("high_lan_rtt:{:.1}ms", obs.rtt_ms));
            }
            if obs.pcie_downgraded {
                // Informational hardware topology note (e.g. M.2 slot sharing Gen4 x8):
                // record driver without falsely marking a healthy, cool GPU as degraded.
                free_energy += 0.15;
                drivers.push("pcie_lane_width_downgraded".to_string());
            }
            if obs.role == "peer" && obs.total_vram_mib > 0 && obs.usable_vram_mib == 0 {
                free_energy += 3.2;
                drivers.push("endpoint_stopped_contributing".to_string());
                if proposed_action == "none" {
                    proposed_action = "heal_loopback_rpc".to_string();
                }
            }
            if !obs.has_deep_inventory && obs.role == "peer" && obs.healthy {
                free_energy += 0.8;
                drivers.push("missing_deep_hardware_inventory".to_string());
                if proposed_action == "none" {
                    proposed_action = "refresh_system_inventory".to_string();
                }
            }
            if !obs.auth_verified && obs.role == "peer" {
                free_energy += 1.4;
                drivers.push("legacy_unverified_peer_auth".to_string());
            }

            let free_energy_rounded = (free_energy * 100.0).round() / 100.0;
            let health_prob = ((-free_energy * 0.28).exp() * 1000.0).round() / 1000.0;

            // Episodic memory lookup: count matching past episodes for this symptom signature
            let sig = if drivers.is_empty() {
                "nominal".to_string()
            } else {
                drivers.join("|")
            };
            let matched = self
                .episodes
                .iter()
                .filter(|e| e.node_id == obs.node_id && e.symptom_fingerprint == sig)
                .count() as u64;

            // Counterfactual Safety Gate (TOCTOU + Cooldown + Safety Guardrails)
            let (approved, verdict) = self.counterfactual_safety_check(
                obs,
                &proposed_action,
                now_epoch_s,
            );
            if !approved && proposed_action != "none" {
                self.total_counterfactual_blocks = self.total_counterfactual_blocks.saturating_add(1);
            }

            let disp = self
                .display_names
                .get(&obs.node_id)
                .cloned()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| obs.node_id.clone());

            // Track verified contributing peers so sudden dropouts (>45s) immediately trigger the LLM fixer,
            // and automatically resolve dropout/escalation alerts whenever the machine becomes healthy & contributing!
            // (Fixes partial-reconnect leak where a peer rejoined with healthy=false for 1 cycle before becoming healthy.)
            if obs.role == "peer" && obs.auth_verified && obs.total_vram_mib > 0 {
                let was_dropped = self
                    .known_peers
                    .get(&obs.node_id)
                    .map(|k| k.dropped_out)
                    .unwrap_or(false);
                let has_lingering_fault_state = self.failed_heals_by_node.contains_key(&obs.node_id)
                    || self.action_fail_counts_by_node.contains_key(&obs.node_id)
                    || self.exhausted_actions_by_node.contains_key(&obs.node_id)
                    || self.inband_fail_counts_by_node.contains_key(&obs.node_id)
                    || self.pending_verifications.contains_key(&obs.node_id)
                    || self.notifications.iter().any(|n| {
                        (n.node_id == obs.node_id
                            || (!disp.is_empty() && n.display_name.eq_ignore_ascii_case(&disp)))
                            && matches!(n.status.as_str(), "OPEN" | "APPROVED")
                            && matches!(
                                n.category.as_str(),
                                "endpoint_dropout"
                                    | "endpoint_stopped_contributing"
                                    | "specialist_advisor_escalation"
                                    | "manual_heal_approval"
                                    | "unresolved_fault"
                            )
                    });
                if obs.healthy && obs.usable_vram_mib > 0 && (was_dropped || has_lingering_fault_state) {
                    // Peer genuinely recovered! Reset all outage/circuit-breaker counters immediately.
                    let had_pending = self.pending_verifications.remove(&obs.node_id);
                    self.failed_heals_by_node.remove(&obs.node_id);
                    self.action_fail_counts_by_node.remove(&obs.node_id);
                    self.exhausted_actions_by_node.remove(&obs.node_id);
                    self.inband_fail_counts_by_node.remove(&obs.node_id);
                    for n in &mut self.notifications {
                        let matches_node = n.node_id == obs.node_id
                            || (!disp.is_empty() && n.display_name.eq_ignore_ascii_case(&disp));
                        if matches_node
                            && matches!(n.status.as_str(), "OPEN" | "APPROVED")
                            && matches!(
                                n.category.as_str(),
                                "endpoint_dropout"
                                    | "endpoint_stopped_contributing"
                                    | "specialist_advisor_escalation"
                                    | "manual_heal_approval"
                                    | "unresolved_fault"
                            )
                        {
                            n.status = "AUTO_RESOLVED".to_string();
                        }
                    }
                    if let Some(pv) = had_pending {
                        let verified_msg = format!(
                            "Peer rejoined healthy {}s after '{}' dispatch",
                            now_epoch_s.saturating_sub(pv.dispatched_epoch_s),
                            pv.action
                        );
                        self.record_episode(
                            &obs.node_id,
                            "endpoint_dropout",
                            &verified_msg,
                            &pv.action,
                            "VERIFIED_ASYNC_RECOVERY",
                            5.0,
                            0.0,
                            "verified_recovered",
                            now_epoch_s,
                        );
                        if let Some(rec) = self.advisor_by_node.get_mut(&obs.node_id) {
                            rec.status = format!("LLM_FIXER_VERIFIED_HEAL:{}", pv.action);
                            rec.next_retry_epoch_s = None;
                        }
                        self.advisor.last_status = format!("LLM_FIXER_VERIFIED_HEAL:{}", pv.action);
                    }
                    if was_dropped {
                        let rec_plan_id = self.next_unique_id("gc_rec", now_epoch_s);
                        self.record_goal_chain(GoalChainPlan {
                            plan_id: rec_plan_id,
                            timestamp_utc: utc_now(),
                            goal_name: "RECOVERED_ENDPOINT_ONLINE".to_string(),
                            trigger_kind: "EVENT".to_string(),
                            node_id: obs.node_id.clone(),
                            display_name: disp.clone(),
                            steps: vec![
                                GoalChainStep {
                                    step_index: 1,
                                    action: "verify_peer_reconnected".into(),
                                    description: "Confirmed peer rejoined encrypted QUIC mesh".into(),
                                    safety_verified: true,
                                    status: "VERIFIED".into(),
                                    detail: format!("{} MiB usable VRAM restored", obs.usable_vram_mib),
                                },
                                GoalChainStep {
                                    step_index: 2,
                                    action: "auto_resolve_dropout_alert".into(),
                                    description: "Cleared previous dropout alert automatically".into(),
                                    safety_verified: true,
                                    status: "VERIFIED".into(),
                                    detail: "AUTO_RESOLVED".into(),
                                },
                            ],
                            overall_status: "COMPLETED".to_string(),
                        });
                    }
                }
                let (prev_ip, prev_mac) = self
                    .known_peers
                    .get(&obs.node_id)
                    .map(|k| (k.last_known_ip.clone(), k.last_known_mac.clone()))
                    .unwrap_or((None, None));
                self.known_peers.insert(
                    obs.node_id.clone(),
                    KnownPeerRecord {
                        node_id: obs.node_id.clone(),
                        display_name: disp.clone(),
                        os_family: obs.os_family.clone(),
                        connection_route: obs.connection_route.clone(),
                        last_known_vram_mib: obs.total_vram_mib,
                        last_seen_epoch_s: now_epoch_s,
                        // Only clear dropped_out once the peer is actually healthy & contributing!
                        dropped_out: if obs.healthy && obs.usable_vram_mib > 0 { false } else { was_dropped },
                        archived: false,
                        last_known_ip: prev_ip,
                        last_known_mac: prev_mac,
                    },
                );
            }

            let belief = ActiveInferenceEndpointBelief {
                node_id: obs.node_id.clone(),
                display_name: disp,
                role: obs.role.clone(),
                variational_free_energy: free_energy_rounded,
                health_probability: health_prob.clamp(0.01, 1.0),
                surprise_drivers: drivers.clone(),
                recommended_action: proposed_action.clone(),
                counterfactual_safety_verdict: verdict,
                counterfactual_approved: approved,
                matched_prior_episodes: matched,
            };
            self.evaluate_proactive_escalations(obs, &belief, now_epoch_s);
            self.beliefs.insert(obs.node_id.clone(), belief.clone());
            results.push(belief);
        }

        // Detect known enrolled peers that dropped off the mesh for >= 45s (skipping brief <45s OTA restarts
        // and suppressing false alarms during the Hub's post-boot startup grace window).
        // Auto-archive permanently retired machines after 24h (86,400s) offline so they never haunt the radar forever.
        let mut newly_dropped = Vec::new();
        let mut newly_archived_ids = Vec::new();
        let mut newly_flapping: Vec<(String, String, usize)> = Vec::new();
        for kp in self.known_peers.values_mut() {
            if live_ids.contains(kp.node_id.as_str()) {
                continue;
            }
            if kp.archived {
                continue;
            }
            let offline_secs = now_epoch_s.saturating_sub(kp.last_seen_epoch_s);
            if offline_secs >= 86_400 {
                kp.archived = true;
                kp.dropped_out = false;
                newly_archived_ids.push(kp.node_id.clone());
            } else if offline_secs >= 45 && !in_grace {
                let first_transition = !kp.dropped_out;
                kp.dropped_out = true;
                if first_transition {
                    let epochs = self
                        .transition_epochs_by_node
                        .entry(kp.node_id.clone())
                        .or_default();
                    epochs.retain(|&t| now_epoch_s.saturating_sub(t) <= 900);
                    epochs.push(now_epoch_s);
                    if epochs.len() >= 4 {
                        self.flapping_quarantine_until
                            .insert(kp.node_id.clone(), now_epoch_s.saturating_add(600));
                        newly_flapping.push((
                            kp.node_id.clone(),
                            kp.display_name.clone(),
                            epochs.len(),
                        ));
                    }
                }
                newly_dropped.push((kp.clone(), offline_secs));
            }
        }
        for (nid, disp, transitions) in newly_flapping {
            self.raise_notification(
                &nid,
                "ACTION_REQUIRED",
                "flapping_quarantine",
                &format!("'{disp}' entered flapping quarantine ({transitions} dropouts in 15m)"),
                "Endpoint repeatedly dropped and rejoined within 15 minutes (likely unstable cable, Wi-Fi/VPN handoff, NIC power-saving, or PSU/driver reset). Automated OOB recovery is paused for 10m to stop thrashing.",
                "Inspect physical Ethernet/Wi-Fi link, disable NIC Energy-Efficient Ethernet / selective suspend, or click 'Reset Circuit & Retry' once stable.",
                None,
                false,
                None,
                now_epoch_s,
            );
        }
        // Multi-Signal Fleet Fault Correlator: if >=2 peers on the SAME route dropped within 30s
        // of each other, correlate as a single Hub-side NIC/switch/VPN fault instead of per-peer storms!
        self.correlated_fleet_fault = None;
        if newly_dropped.len() >= 2 {
            let mut by_route: BTreeMap<String, Vec<&KnownPeerRecord>> = BTreeMap::new();
            for (kp, _) in &newly_dropped {
                by_route
                    .entry(kp.connection_route.clone())
                    .or_default()
                    .push(kp);
            }
            for (route, group) in by_route {
                if group.len() >= 2 {
                    let min_ts = group.iter().map(|k| k.last_seen_epoch_s).min().unwrap_or(0);
                    let max_ts = group.iter().map(|k| k.last_seen_epoch_s).max().unwrap_or(0);
                    if max_ts.saturating_sub(min_ts) <= 30 {
                        let affected: Vec<String> =
                            group.iter().map(|k| k.node_id.clone()).collect();
                        let (fault_kind, rec_act, summary) = if route == "tailscale_encrypted_wan" {
                            (
                                "correlated_tailscale_route_outage".to_string(),
                                "tailscale_ping_and_route_refresh".to_string(),
                                format!(
                                    "{} peers on Tailscale dropped within {}s - probable local Tailscale/WAN flap rather than simultaneous remote crashes.",
                                    affected.len(),
                                    max_ts.saturating_sub(min_ts)
                                ),
                            )
                        } else {
                            (
                                "correlated_hub_nic_or_switch_outage".to_string(),
                                "reset_local_network_adapter".to_string(),
                                format!(
                                    "{} peers on route '{}' dropped within {}s - probable Hub NIC/switch outage rather than simultaneous remote crashes.",
                                    affected.len(),
                                    route,
                                    max_ts.saturating_sub(min_ts)
                                ),
                            )
                        };
                        self.correlated_fleet_fault = Some(CorrelatedFleetFault {
                            fault_kind,
                            shared_route: route,
                            affected_nodes: affected,
                            detected_epoch_s: now_epoch_s,
                            summary,
                            recommended_action: rec_act,
                        });
                        break;
                    }
                }
            }
        }
        for arch_id in newly_archived_ids {
            self.pending_verifications.remove(&arch_id);
            self.flapping_quarantine_until.remove(&arch_id);
            for n in &mut self.notifications {
                if n.node_id == arch_id && n.status == "OPEN" && n.category == "endpoint_dropout" {
                    n.status = "AUTO_ARCHIVED".to_string();
                }
            }
        }
        for (kp, offline_secs) in newly_dropped {
            let quarantined = self.is_node_flapping_quarantined(&kp.node_id, now_epoch_s);
            let pending_opt = self.is_pending_verification(&kp.node_id, now_epoch_s).cloned();
            let mut drivers = vec![
                format!("endpoint_dropped_out:{offline_secs}s"),
                format!("last_route:{}", kp.connection_route),
            ];
            if let Some(ref cf) = self.correlated_fleet_fault {
                if cf.affected_nodes.contains(&kp.node_id) {
                    drivers.push(format!("correlated_fleet_fault:{}", cf.fault_kind));
                }
            }
            let (rec_action, verdict, approved) = if quarantined {
                drivers.push("flapping_quarantine_active".to_string());
                (
                    "none".to_string(),
                    "BLOCKED_FLAP_QUARANTINE: peer flapped >=4x in 15m; pausing automated OOB recovery to prevent thrashing".to_string(),
                    false,
                )
            } else if let Some(pv) = pending_opt {
                let rem = pv.deadline_epoch_s.saturating_sub(now_epoch_s);
                drivers.push(format!("pending_verification:{}:{}s_left", pv.action, rem));
                (
                    "none".to_string(),
                    format!("VERIFYING_ASYNC_RECOVERY: awaiting '{}' rejoin ({rem}s remaining)", pv.action),
                    false,
                )
            } else {
                (
                    "trigger_llm_dropout_fixer".to_string(),
                    "TRIGGER_LLM_FIXER: endpoint dropped off mesh >=45s; invoking mesh-hosted LLM fixer & safe recovery diagnostics".to_string(),
                    true,
                )
            };
            let belief = ActiveInferenceEndpointBelief {
                node_id: kp.node_id.clone(),
                display_name: kp.display_name.clone(),
                role: "peer_offline".to_string(),
                variational_free_energy: 5.0,
                health_probability: 0.05,
                surprise_drivers: drivers,
                recommended_action: rec_action,
                counterfactual_safety_verdict: verdict,
                counterfactual_approved: approved,
                matched_prior_episodes: 0,
            };
            self.beliefs.insert(kp.node_id.clone(), belief.clone());
            results.push(belief);
        }

        results
    }

}
