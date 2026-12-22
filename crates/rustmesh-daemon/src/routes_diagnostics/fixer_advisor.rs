//! Active Mesh-Hosted LLM Fixer & Autonomous Out-of-Band Self-Healer orchestrator.

use crate::*;
use super::fixer_closed_loop::execute_closed_loop_fixer_action;
use super::fixer_llm_client::{
    collect_or_wake_fixer_llm_targets, invoke_fixer_llm_structured, select_next_fixer_candidate,
    FixerLlmCallResult,
};
use super::fixer_proof::append_telemetry_jsonl_async;

/// Active Mesh-Hosted LLM Fixer & Autonomous Out-of-Band Self-Healer.
/// Uses a closed-loop Observe -> Diagnose -> Act -> Verify -> Escalate architecture.
pub(super) async fn run_mesh_specialist_advisor_if_needed(
    st: &DaemonState,
    beliefs: &[rustmesh_core::ActiveInferenceEndpointBelief],
    now_s: u64,
) {
    let (worst, auto_self_heal, advisor_enabled, configured_model, max_tokens, escalate_after_fails, exhausted_actions) = {
        let patrol = st.patrol.lock().unwrap_or_else(|p| p.into_inner());
        let Some(chosen) = select_next_fixer_candidate(beliefs, &patrol, now_s) else {
            return;
        };
        (
            chosen.clone(),
            patrol.thresholds.auto_self_heal_enabled,
            patrol.thresholds.mesh_advisor_enabled,
            patrol.thresholds.mesh_advisor_model.clone(),
            patrol.thresholds.mesh_advisor_max_tokens.clamp(160, 512),
            patrol.thresholds.escalate_after_failed_heals.max(1),
            patrol.exhausted_actions_for(&chosen.node_id),
        )
    };
    let is_dropout = worst.role == "peer_offline" || worst.recommended_action == "trigger_llm_dropout_fixer";
    let is_stalled = worst
        .surprise_drivers
        .iter()
        .any(|d| d == "endpoint_stopped_contributing");
    let target_display = if worst.display_name.is_empty() {
        worst.node_id.clone()
    } else {
        worst.display_name.clone()
    };

    let (kp_ip, kp_mac, kp_os, recent_failed_attempts, tool_priors, thermal_slope, correlated_fault, flap_count_15m) = {
        let patrol = st.patrol.lock().unwrap_or_else(|p| p.into_inner());
        let (ip, mac, os) = patrol
            .known_peers
            .get(&worst.node_id)
            .map(|kp| (kp.last_known_ip.clone(), kp.last_known_mac.clone(), kp.os_family.clone()))
            .unwrap_or_else(|| (None, None, "unknown".to_string()));
        let recent_fails: Vec<String> = patrol
            .episodes
            .iter()
            .rev()
            .filter(|e| e.node_id == worst.node_id && e.reward_delta <= 0.0)
            .take(5)
            .map(|e| {
                rustmesh_core::sanitize_untrusted_telemetry_field(
                    &format!("{}: {}", e.action_taken, e.outcome),
                    160,
                )
            })
            .collect();
        let priors = patrol.tool_effectiveness_priors(&worst.node_id);
        let slope = patrol.thermal_slope_c_per_min(&worst.node_id);
        let corr = patrol.correlated_fleet_fault.clone();
        let flaps = patrol
            .transition_epochs_by_node
            .get(&worst.node_id)
            .map(|v| v.len())
            .unwrap_or(0);
        (ip, mac, os, recent_fails, priors, slope, corr, flaps)
    };
    let oob_profile = st
        .oob_store
        .lock()
        .ok()
        .and_then(|s| s.find_for_peer(&worst.node_id, &target_display, kp_ip.as_deref()));

    let oob_recon = if is_dropout {
        if let Ok(mut patrol) = st.patrol.lock() {
            patrol.set_advisor_live_activity(
                Some(&worst.node_id),
                "OBSERVING",
                &format!("Probing OOB ports & Hub NIC state for '{target_display}'"),
                1,
                4,
                now_s,
            );
        }
        let _ = st.ws_notify.send(());
        Some(
            oob_recovery::probe_peer_reachability(
                kp_ip.as_deref(),
                kp_mac.as_deref(),
                oob_profile.as_ref(),
            )
            .await,
        )
    } else {
        None
    };

    let tel = st.telemetry_rx.borrow().clone();
    let llm_targets = if advisor_enabled {
        collect_or_wake_fixer_llm_targets(st, Some(&worst.node_id), &configured_model).await
    } else {
        Vec::new()
    };

    let injection_detected = rustmesh_core::contains_prompt_injection_marker(&target_display)
        || rustmesh_core::contains_prompt_injection_marker(&worst.node_id)
        || rustmesh_core::contains_prompt_injection_marker(&kp_os)
        || worst
            .surprise_drivers
            .iter()
            .any(|d| rustmesh_core::contains_prompt_injection_marker(d))
        || recent_failed_attempts
            .iter()
            .any(|f| rustmesh_core::contains_prompt_injection_marker(f))
        || oob_recon
            .as_ref()
            .and_then(|r| r.local_nic_fault.as_ref())
            .is_some_and(|f| {
                rustmesh_core::contains_prompt_injection_marker(&f.adapter_name)
                    || rustmesh_core::contains_prompt_injection_marker(&f.problem_desc)
            });
    let wol_exhausted = exhausted_actions.iter().any(|a| a == "wake_on_lan");
    let target_is_hub = worst.role == "hub" || worst.node_id == st.mesh_hub.identity.node_id;
    let peer_has_local_serve = !is_dropout
        && !target_is_hub
        && st
            .mesh_hub
            .registry
            .list_peers()
            .iter()
            .find(|p| p.node.node_id == worst.node_id)
            .is_some_and(|p| {
                p.local_openai_tunnel_base_url.is_some()
                    && !p.node.warm_models.is_empty()
                    && p.active_requests == 0
            });
    let live_preconds = rustmesh_core::LlmFixerPreconditions {
        is_dropout,
        ssh_22_open: oob_recon.as_ref().is_some_and(|r| r.ssh_22_open),
        ssh_profile_ready: oob_recon.as_ref().is_some_and(|r| r.ssh_profile_ready),
        winrm_5985_open: oob_recon.as_ref().is_some_and(|r| r.winrm_5985_open),
        smb_445_open: oob_recon.as_ref().is_some_and(|r| r.smb_445_open),
        winrm_profile_ready: oob_recon.as_ref().is_some_and(|r| r.winrm_profile_ready),
        any_port_open: oob_recon.as_ref().is_some_and(|r| r.any_port_open()),
        local_nic_faulted: oob_recon.as_ref().is_some_and(|r| r.local_nic_fault.is_some()),
        alternate_ip_discovered: oob_recon.as_ref().is_some_and(|r| r.discovered_alternate_ip.is_some()),
        wol_exhausted,
        wol_mac_available: oob_recon.as_ref().is_some_and(|r| r.wol_mac_available),
        is_tailscale_peer: oob_recon.as_ref().is_some_and(|r| r.is_tailscale_ip),
        // Only apply Hub external-training shield when diagnosing the Hub itself (never block remote peer fixes!).
        external_ml_training_active: !is_dropout && target_is_hub && tel.external_heavy_load,
        idle_local_serve_active: peer_has_local_serve
            || (!is_dropout
                && worst
                    .surprise_drivers
                    .iter()
                    .any(|d| d.contains("thermal_critical") || d.contains("thermal_auto_yield"))),
        telemetry_injection_detected: injection_detected,
        exhausted_actions: exhausted_actions.clone(),
    };

    let safe_drivers: Vec<String> = worst
        .surprise_drivers
        .iter()
        .map(|d| rustmesh_core::sanitize_untrusted_telemetry_field(d, 96))
        .collect();
    let telemetry_payload = json!({
        "endpoint": rustmesh_core::sanitize_untrusted_telemetry_field(&target_display, 64),
        "node_id": rustmesh_core::sanitize_untrusted_telemetry_field(&worst.node_id, 64),
        "os": rustmesh_core::sanitize_untrusted_telemetry_field(&kp_os, 24),
        "role": rustmesh_core::sanitize_untrusted_telemetry_field(&worst.role, 24),
        "drivers": safe_drivers,
        "thermal_slope_c_per_min": thermal_slope,
        "flap_count_15m": flap_count_15m,
        "correlated_fleet_fault": correlated_fault,
        "episodic_tool_priors": tool_priors,
        "proposed_deterministic_action": rustmesh_core::sanitize_untrusted_telemetry_field(&worst.recommended_action, 48),
        "counterfactual_gate": rustmesh_core::sanitize_untrusted_telemetry_field(&worst.counterfactual_safety_verdict, 96),
        "oob_recon_summary": oob_recon.as_ref().map(|r| rustmesh_core::sanitize_untrusted_telemetry_field(&r.prompt_summary(), 220)),
        "local_nic_fault": oob_recon.as_ref().and_then(|r| r.local_nic_fault.as_ref()).map(|f| json!({
            "adapter": rustmesh_core::sanitize_untrusted_telemetry_field(&f.adapter_name, 80),
            "code": rustmesh_core::sanitize_untrusted_telemetry_field(&f.problem_code, 40),
            "desc": rustmesh_core::sanitize_untrusted_telemetry_field(&f.problem_desc, 140),
        })),
        "discovered_alternate_ip": oob_recon.as_ref().and_then(|r| r.discovered_alternate_ip.clone()),
        "exhausted_actions": exhausted_actions,
        "recent_failed_attempts": recent_failed_attempts,
        "preconditions": live_preconds,
    });

    let llm_result = if !llm_targets.is_empty() {
        if let Ok(mut patrol) = st.patrol.lock() {
            patrol.set_advisor_live_activity(
                Some(&worst.node_id),
                "REASONING",
                &format!("Diagnosing '{target_display}' via '{configured_model}'"),
                2,
                4,
                now_s,
            );
        }
        let _ = st.ws_notify.send(());
        let prompt = rustmesh_core::build_fenced_operator_prompt(&telemetry_payload);
        Some(invoke_fixer_llm_structured(&st.http_client, &llm_targets, &prompt, max_tokens).await)
    } else {
        None
    };

    let (parsed_reply, explicit_llm_abstain, llm_confidence, llm_meta) = match &llm_result {
        Some(FixerLlmCallResult::ValidJson { raw, model, node_id, elapsed_ms }) => (
            Some(SystemOwnerPatrolEngine::parse_llm_fixer_safe_action(raw)),
            SystemOwnerPatrolEngine::parse_llm_fixer_explicit_abstain(raw),
            SystemOwnerPatrolEngine::parse_llm_fixer_confidence(raw),
            Some((model.clone(), node_id.clone(), *elapsed_ms, true)),
        ),
        Some(FixerLlmCallResult::UnstructuredReply { raw, model, node_id, elapsed_ms }) => (
            Some((None, raw.clone(), None)),
            false,
            None,
            Some((model.clone(), node_id.clone(), *elapsed_ms, false)),
        ),
        _ => (None, false, None, None),
    };

    let is_action_exhausted = |a: &str| exhausted_actions.iter().any(|e| e == a);
    let mut rejected_tools: Vec<String> = Vec::new();
    let llm_selected_non_exhausted = parsed_reply
        .as_ref()
        .and_then(|(opt, _, _)| *opt)
        .filter(|act| {
            if is_action_exhausted(act) {
                rejected_tools.push(format!("{act}:exhausted"));
                return false;
            }
            if let Err(reason) = rustmesh_core::validate_llm_fixer_action_preconditions(act, &live_preconds) {
                rejected_tools.push(format!("{act}:precondition_failed({reason})"));
                return false;
            }
            true
        });

    let chosen_safe_act: Option<&'static str> = llm_selected_non_exhausted.or_else(|| {
        if !live_preconds.telemetry_injection_detected
            && is_dropout
            && (!explicit_llm_abstain || live_preconds.local_nic_faulted)
        {
            oob_recon
                .as_ref()
                .and_then(|r| r.select_best_auto_recovery_action_excluding(&exhausted_actions))
        } else {
            None
        }
    });

    let closed_loop_exec = execute_closed_loop_fixer_action(
        st,
        &worst.node_id,
        &target_display,
        auto_self_heal,
        advisor_enabled,
        chosen_safe_act,
        is_dropout,
        &kp_os,
        &kp_ip,
        &kp_mac,
        &oob_profile,
        &oob_recon,
        &exhausted_actions,
        &live_preconds,
        now_s,
    )
    .await;

    let recon_note = oob_recon
        .as_ref()
        .map(|r| format!("OOB recon: {}", r.prompt_summary()))
        .unwrap_or_default();
    let nic_admin_hint = oob_recon
        .as_ref()
        .and_then(|r| r.local_nic_fault.as_ref())
        .map(|f| {
            let shell_hint = if cfg!(target_os = "windows") {
                "Run once in Admin PowerShell"
            } else {
                "Run once in an elevated terminal"
            };
            format!(
                "Hub local NIC '{}' failed ({}: {}). {}: {}",
                f.adapter_name, f.problem_code, f.problem_desc, shell_hint, f.suggested_admin_cmd
            )
        });

    // Capture a FRESH timestamp after slow OOB/LLM execution so PendingRecoveryVerification
    // windows (25-30s) and cooldown timers are NEVER prematurely expired by pre-LLM `now_s`.
    let post_exec_now_s = now_epoch_s();
    if let Ok(mut patrol) = st.patrol.lock() {
        patrol.last_advisor_epoch_by_node.insert(worst.node_id.clone(), post_exec_now_s);
        let (opt_act, llm_diag, llm_fix) = parsed_reply.unwrap_or_else(|| {
            let fallback = nic_admin_hint
                .clone()
                .unwrap_or_else(|| format!("Drivers [{}] detected on '{}'. {recon_note}", worst.surprise_drivers.join(", "), target_display));
            (None, fallback, None)
        });

        let (model_used_for_notif, routed_node_meta, latency_meta, initial_status) =
            if let Some((model, node_id, elapsed_ms, valid_json)) = llm_meta {
                let st_str = if !valid_json {
                    format!("LLM_UNSTRUCTURED_FALLBACK:{model}")
                } else {
                    "LLM_DIAGNOSED".to_string()
                };
                (Some(model), Some(node_id), Some(elapsed_ms), st_str)
            } else {
                let st_str = match &llm_result {
                    Some(FixerLlmCallResult::HttpErr(code, _)) => format!("mesh_model_http_{code}"),
                    Some(FixerLlmCallResult::Unreachable) => {
                        "standby_model_unreachable (deterministic guard active)".to_string()
                    }
                    _ => "standby_no_warm_model_on_mesh (deterministic guard active)".to_string(),
                };
                (None, None, None, st_str)
            };

        let mut verified_healed = false;
        let mut is_pending_async = false;
        let mut is_read_only_ok = false;
        let mut permanent_block = false;
        let mut admin_cmd_hint = nic_admin_hint.clone();
        let mut exec_fail_note: Option<String> = None;
        let mut final_status = initial_status;

        if let Some(ex) = closed_loop_exec {
            verified_healed = ex.verified_recovered;
            is_pending_async = ex.pending_window_secs.is_some();
            is_read_only_ok = ex.read_only_ok;
            permanent_block = ex.permanent_blocker;
            if let Some(cmd) = ex.suggested_admin_cmd {
                admin_cmd_hint = Some(format!("Run once in an Administrator terminal on this Hub: {cmd}"));
            }
            if let Some(win_s) = ex.pending_window_secs {
                patrol.begin_pending_verification(&worst.node_id, ex.action, post_exec_now_s, win_s, &ex.detail);
                final_status = format!("LLM_FIXER_VERIFYING_ASYNC:{}", ex.action);
            } else if is_read_only_ok {
                final_status = format!("LLM_FIXER_EXECUTED:{}", ex.action);
            } else {
                patrol.record_heal_outcome(&worst.node_id, verified_healed);
                patrol.record_fixer_action_outcome(
                    &worst.node_id,
                    ex.action,
                    verified_healed,
                    ex.permanent_blocker,
                );
                final_status = if verified_healed {
                    format!("LLM_FIXER_VERIFIED_HEAL:{}", ex.action)
                } else if ex.permanent_blocker {
                    format!("LLM_FIXER_BLOCKED_ESCALATED:{}", ex.action)
                } else {
                    format!("LLM_FIXER_UNVERIFIED_RETRY:{}", ex.action)
                };
            }
            patrol.record_episode(
                &worst.node_id,
                &worst.surprise_drivers.join("|"),
                &llm_diag,
                ex.action,
                if verified_healed {
                    "LLM_FIXER_VERIFIED_RECOVERY"
                } else if is_pending_async {
                    "LLM_FIXER_PENDING_VERIFICATION"
                } else if is_read_only_ok {
                    "LLM_FIXER_RECON_OK"
                } else {
                    "LLM_FIXER_ATTEMPT_UNVERIFIED"
                },
                worst.variational_free_energy,
                if verified_healed {
                    (worst.variational_free_energy - 2.5).max(0.0)
                } else {
                    worst.variational_free_energy
                },
                if is_pending_async {
                    "pending_verification"
                } else {
                    &ex.detail
                },
                post_exec_now_s,
            );
            patrol.update_goal_chain_step_result(
                &worst.node_id,
                "RECOVER_DROPPED_OR_STALLED_ENDPOINT",
                1,
                "VERIFIED",
                &llm_diag,
                None,
            );
            patrol.update_goal_chain_step_result(
                &worst.node_id,
                "RECOVER_DROPPED_OR_STALLED_ENDPOINT",
                2,
                if verified_healed {
                    "VERIFIED"
                } else if is_pending_async {
                    "IN_PROGRESS"
                } else if is_read_only_ok {
                    "COMPLETED"
                } else {
                    "ESCALATED"
                },
                &format!("{}: {}", ex.action, ex.detail),
                Some(if verified_healed {
                    "COMPLETED"
                } else if is_pending_async {
                    "IN_PROGRESS"
                } else {
                    "ESCALATED"
                }),
            );
            if verified_healed {
                for n in &mut patrol.notifications {
                    let matches_node = n.node_id == worst.node_id
                        || (!target_display.is_empty()
                            && n.display_name.eq_ignore_ascii_case(&target_display));
                    if matches_node
                        && n.status == "OPEN"
                        && matches!(
                            n.category.as_str(),
                            "endpoint_dropout"
                                | "endpoint_stopped_contributing"
                                | "specialist_advisor_escalation"
                        )
                    {
                        n.status = "AUTO_RESOLVED".to_string();
                    }
                }
            } else if !is_pending_async && !is_read_only_ok {
                exec_fail_note = Some(format!("{} failed: {}", ex.action, ex.detail));
            }
        } else if is_dropout || is_stalled {
            patrol.record_heal_outcome(&worst.node_id, false);
            patrol.update_goal_chain_step_result(
                &worst.node_id,
                "RECOVER_DROPPED_OR_STALLED_ENDPOINT",
                1,
                "VERIFIED",
                &llm_diag,
                None,
            );
            patrol.update_goal_chain_step_result(
                &worst.node_id,
                "RECOVER_DROPPED_OR_STALLED_ENDPOINT",
                2,
                "ESCALATED",
                admin_cmd_hint
                    .as_deref()
                    .or(llm_fix.as_deref())
                    .unwrap_or("All automated recovery tools exhausted; manual intervention required."),
                Some("ESCALATED"),
            );
        }

        let fails = patrol.failed_heals_by_node.get(&worst.node_id).copied().unwrap_or(0);
        let next_retry_epoch = if verified_healed {
            None
        } else if let Some(pv) = patrol.pending_verifications.get(&worst.node_id) {
            Some(pv.deadline_epoch_s)
        } else {
            let base: u64 = if is_dropout || is_stalled { 90 } else { 120 };
            let mult = 1u64.checked_shl(fails.min(5)).unwrap_or(32);
            Some(now_s.saturating_add(base.saturating_mul(mult).min(1800)))
        };
        let root_cause_cat = if live_preconds.local_nic_faulted {
            "hub_local_nic_fault"
        } else if correlated_fault.is_some() {
            "correlated_fleet_outage"
        } else if is_dropout {
            "endpoint_dropout"
        } else if is_stalled {
            "endpoint_stalled"
        } else {
            "degraded_telemetry"
        };
        let mut trace = vec![format!("drivers=[{}]", worst.surprise_drivers.join(", "))];
        trace.push(if llm_selected_non_exhausted.is_some() {
            "action_source=model"
        } else if chosen_safe_act.is_some() {
            "action_source=deterministic_recon"
        } else {
            "action_source=none"
        }.to_string());
        if !recon_note.is_empty() {
            trace.push(recon_note.clone());
        }
        if let Some(ref cf) = correlated_fault {
            trace.push(format!("correlated={}", cf.fault_kind));
        }
        patrol.record_node_advisor(rustmesh_core::NodeAdvisorRecord {
            node_id: worst.node_id.clone(),
            last_invoked_utc: utc_now(),
            model_used: model_used_for_notif.clone(),
            routed_node: routed_node_meta,
            latency_ms: latency_meta,
            diagnosis: llm_diag.clone(),
            recommended_action: chosen_safe_act
                .or(opt_act)
                .map(str::to_string)
                .unwrap_or_else(|| "none".to_string()),
            recovery_step: admin_cmd_hint.clone().or_else(|| llm_fix.clone()),
            status: final_status,
            confidence: llm_confidence,
            root_cause_category: root_cause_cat.to_string(),
            reasoning_trace: trace,
            rejected_tools,
            next_retry_epoch_s: next_retry_epoch,
        });

        let is_noop_observe = !is_dropout
            && !is_stalled
            && chosen_safe_act.is_none()
            && (explicit_llm_abstain || opt_act.is_none());
        let should_notify = if is_pending_async || is_read_only_ok || is_noop_observe {
            false
        } else if auto_self_heal {
            !verified_healed
                && (permanent_block
                    || (exec_fail_note.is_some() && fails >= escalate_after_fails)
                    || (chosen_safe_act.is_none() && (is_dropout || is_stalled || !worst.counterfactual_approved)))
        } else {
            is_dropout || is_stalled || !worst.counterfactual_approved
        };
        if should_notify {
            let cat = if is_dropout {
                "endpoint_dropout"
            } else if is_stalled {
                "endpoint_stopped_contributing"
            } else {
                "specialist_advisor_escalation"
            };
            let title = if live_preconds.local_nic_faulted {
                format!("Hub NIC fault cut off '{target_display}' from the compute pool")
            } else if is_dropout {
                format!("'{target_display}' dropped out of the compute pool")
            } else if is_stalled {
                format!("'{target_display}' stopped contributing compute/VRAM")
            } else {
                format!("Fleet Diagnostics flagged '{target_display}'")
            };
            let cause_detail = if let Some(ref fail_txt) = exec_fail_note {
                format!("{llm_diag} ({fail_txt})")
            } else {
                format!("{llm_diag} {recon_note}").trim().to_string()
            };
            let fix_text = admin_cmd_hint
                .or(llm_fix)
                .unwrap_or_else(|| {
                    if !auto_self_heal && chosen_safe_act.is_some() {
                        "Autonomous Self-Healing is disabled. Click Approve to execute recovery or enable Autonomous Self-Healing.".to_string()
                    } else if is_dropout {
                        "Check physical network link, power/sleep state, or re-run rustmesh-node join --reconnect; alert auto-clears on reconnect.".to_string()
                    } else {
                        format!("Verify endpoint health on '{target_display}'.")
                    }
                });
            let proposed = chosen_safe_act.or(opt_act).map(str::to_string);
            patrol.raise_notification(
                &worst.node_id,
                if !auto_self_heal && proposed.is_some() {
                    "APPROVAL_REQUIRED"
                } else {
                    "ACTION_REQUIRED"
                },
                cat,
                &title,
                &cause_detail,
                &fix_text,
                proposed,
                !auto_self_heal && chosen_safe_act.is_some(),
                model_used_for_notif.clone(),
                now_s,
            );
        }
        let trace_enabled = patrol.thresholds.fixer_trace_capture_enabled;
        let trace_payload = if trace_enabled && llm_result.is_some() {
            let raw_llm_text = match &llm_result {
                Some(FixerLlmCallResult::ValidJson { raw, .. })
                | Some(FixerLlmCallResult::UnstructuredReply { raw, .. }) => raw.clone(),
                _ => String::new(),
            };
            let outcome_label = if verified_healed {
                "verified_pass"
            } else if is_pending_async {
                "pending_async_verify"
            } else if is_read_only_ok {
                "recon_ok"
            } else if permanent_block {
                "blocked_escalated"
            } else if chosen_safe_act.is_none() && explicit_llm_abstain {
                "abstain_none"
            } else {
                "unverified_fail"
            };
            Some(json!({
                "schema_version": "rustmesh.fixer_trace.v1",
                "timestamp_utc": utc_now(),
                "role": "fleet_fixer",
                "data_classification": "non_sensitive_cloud_safe",
                "model_id": model_used_for_notif.clone().unwrap_or_else(|| configured_model.clone()),
                "latency_ms": latency_meta,
                "os_family": kp_os,
                "drivers": worst.surprise_drivers,
                "preconditions": live_preconds,
                "exhausted_actions": exhausted_actions,
                "scrubbed_diagnosis": rustmesh_core::scrub_text_for_training_trace(&llm_diag),
                "scrubbed_raw_reply": rustmesh_core::scrub_text_for_training_trace(&raw_llm_text),
                "llm_proposed_action": opt_act.unwrap_or("none"),
                "executed_action": chosen_safe_act.unwrap_or("none"),
                "verified_outcome": outcome_label,
                "pass": verified_healed || is_read_only_ok || (chosen_safe_act.is_none() && explicit_llm_abstain),
                "confidence": llm_confidence,
            }))
        } else {
            None
        };
        patrol.clear_advisor_live_activity();
        if trace_payload.is_some() {
            patrol.advisor.trace_records_captured =
                patrol.advisor.trace_records_captured.saturating_add(1);
        }
        drop(patrol);
        if let Some(rec) = trace_payload {
            append_telemetry_jsonl_async(st, "fixer_llm_traces.jsonl", rec);
        }
        let _ = st.ws_notify.send(());
        return;
    }
    if let Ok(mut patrol) = st.patrol.lock() {
        patrol.clear_advisor_live_activity();
    }
    let _ = st.ws_notify.send(());
}

