//! Closed-loop OOB and in-band action execution + anti-zombie QUIC rejoin verification.

use crate::*;
use super::fixer_llm_client::{build_fresh_multi_route_ticket_file, verify_peer_rejoined_within};

pub(super) struct ClosedLoopExec {
    pub(super) action: &'static str,
    pub(super) verified_recovered: bool,
    pub(super) pending_window_secs: Option<u64>,
    pub(super) read_only_ok: bool,
    pub(super) permanent_blocker: bool,
    pub(super) detail: String,
    pub(super) suggested_admin_cmd: Option<String>,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_closed_loop_fixer_action(
    st: &DaemonState,
    worst_node_id: &str,
    target_display: &str,
    auto_self_heal: bool,
    _advisor_enabled: bool,
    chosen_safe_act: Option<&'static str>,
    is_dropout: bool,
    kp_os: &str,
    kp_ip: &Option<String>,
    kp_mac: &Option<String>,
    oob_profile: &Option<oob_recovery::OobPeerProfile>,
    oob_recon: &Option<oob_recovery::OobReachabilityReport>,
    exhausted_actions: &[String],
    live_preconds: &rustmesh_core::LlmFixerPreconditions,
    now_s: u64,
) -> Option<ClosedLoopExec> {
    let mut closed_loop_exec: Option<ClosedLoopExec> = None;

    if auto_self_heal {
        if let Some(safe_act) = chosen_safe_act {
            if let Ok(mut patrol) = st.patrol.lock() {
                patrol.set_advisor_live_activity(
                    Some(worst_node_id),
                    "EXECUTING",
                    &format!("Running {safe_act} on '{target_display}'"),
                    3,
                    4,
                    now_s,
                );
            }
            let _ = st.ws_notify.send(());
            if let Err(blocked_reason) =
                rustmesh_core::validate_llm_fixer_action_preconditions(safe_act, live_preconds)
            {
                closed_loop_exec = Some(ClosedLoopExec {
                    action: safe_act,
                    verified_recovered: false,
                    pending_window_secs: None,
                    read_only_ok: false,
                    permanent_blocker: false,
                    detail: blocked_reason,
                    suggested_admin_cmd: None,
                });
            } else {
                let is_oob_tool = matches!(
                    safe_act,
                    "reset_local_network_adapter"
                        | "discover_peer_new_ip"
                        | "ssh_reconfigure_and_rejoin"
                        | "winrm_reconfigure_and_rejoin"
                        | "wake_on_lan"
                        | "tailscale_ping_and_route_refresh"
                        | "probe_reachability"
                );
                if is_oob_tool {
                    let ticket_body = build_fresh_multi_route_ticket_file(st);
                    let out = oob_recovery::execute_oob_recovery_tool_detailed(
                        safe_act,
                        kp_os,
                        kp_ip.as_deref(),
                        kp_mac.as_deref(),
                        oob_profile.as_ref(),
                        &ticket_body,
                        oob_recon.as_ref(),
                    )
                    .await;

                    // Immediate DHCP/APIPA IP-drift chaining: when `discover_peer_new_ip` locates
                    // a moved IP, persist it, re-probe reachability on the new IP, and chain straight
                    // into SSH/WinRM recovery in the same cycle instead of failing a 5s QUIC wait!
                    if safe_act == "discover_peer_new_ip" {
                        if let Some(ref new_ip) = out.discovered_ip {
                            if let Ok(mut patrol) = st.patrol.lock() {
                                patrol.record_peer_network_hint(worst_node_id, Some(new_ip.clone()), None);
                            }
                            let fresh_recon = oob_recovery::probe_peer_reachability(
                                Some(new_ip.as_str()),
                                kp_mac.as_deref(),
                                oob_profile.as_ref(),
                            )
                            .await;
                            let next_act = fresh_recon.select_best_auto_recovery_action_excluding(exhausted_actions);
                            if let Some(chain_act) = next_act.filter(|a| *a == "ssh_reconfigure_and_rejoin" || *a == "winrm_reconfigure_and_rejoin") {
                                let chained = oob_recovery::execute_oob_recovery_tool_detailed(
                                    chain_act,
                                    kp_os,
                                    Some(new_ip.as_str()),
                                    kp_mac.as_deref(),
                                    oob_profile.as_ref(),
                                    &ticket_body,
                                    Some(&fresh_recon),
                                )
                                .await;
                                let rejoined = if chained.dispatched_ok {
                                    verify_peer_rejoined_within(st, worst_node_id, 12_000).await
                                } else {
                                    false
                                };
                                let pending_s = if chained.dispatched_ok && !rejoined { Some(30) } else { None };
                                closed_loop_exec = Some(ClosedLoopExec {
                                    action: chain_act,
                                    verified_recovered: rejoined,
                                    pending_window_secs: pending_s,
                                    read_only_ok: false,
                                    permanent_blocker: chained.permanent_blocker,
                                    detail: format!(
                                        "Discovered shifted IP {new_ip} -> chained '{chain_act}': {}",
                                        chained.detail
                                    ),
                                    suggested_admin_cmd: chained.suggested_admin_cmd,
                                });
                            } else {
                                closed_loop_exec = Some(ClosedLoopExec {
                                    action: safe_act,
                                    verified_recovered: false,
                                    pending_window_secs: None,
                                    read_only_ok: true,
                                    permanent_blocker: false,
                                    detail: format!(
                                        "Updated peer IP to {new_ip}. Re-probe: {}",
                                        fresh_recon.prompt_summary()
                                    ),
                                    suggested_admin_cmd: None,
                                });
                            }
                        } else {
                            closed_loop_exec = Some(ClosedLoopExec {
                                action: safe_act,
                                verified_recovered: false,
                                pending_window_secs: None,
                                read_only_ok: false,
                                permanent_blocker: out.permanent_blocker,
                                detail: out.detail,
                                suggested_admin_cmd: out.suggested_admin_cmd,
                            });
                        }
                    } else if safe_act == "probe_reachability" {
                        closed_loop_exec = Some(ClosedLoopExec {
                            action: safe_act,
                            verified_recovered: false,
                            pending_window_secs: None,
                            read_only_ok: out.dispatched_ok,
                            permanent_blocker: out.permanent_blocker,
                            detail: out.detail,
                            suggested_admin_cmd: out.suggested_admin_cmd,
                        });
                    } else {
                        if let Some(ref new_ip) = out.discovered_ip {
                            if let Ok(mut patrol) = st.patrol.lock() {
                                patrol.record_peer_network_hint(worst_node_id, Some(new_ip.clone()), None);
                            }
                        }
                        // Anti-zombie real QUIC verification: NEVER accept SSH/WinRM echo alone as
                        // verified! Poll real QUIC rejoin, and for slow physical wakes (WOL/NIC reset
                        // or still-booting SSH/WinRM restarts), enter a non-blocking PendingVerification window!
                        let (verified, pending_secs) = if !out.dispatched_ok {
                            (false, None)
                        } else if safe_act == "wake_on_lan" {
                            let quick = verify_peer_rejoined_within(st, worst_node_id, 3_000).await;
                            (quick, if quick { None } else { Some(60) })
                        } else if safe_act == "reset_local_network_adapter" {
                            let quick = verify_peer_rejoined_within(st, worst_node_id, 5_000).await;
                            (quick, if quick { None } else { Some(25) })
                        } else {
                            // SSH / WinRM / Tailscale: wait up to 12s for real QUIC reconnect; if still
                            // restarting, hold a 30s non-blocking pending verification before counting failure!
                            let rejoined = verify_peer_rejoined_within(st, worst_node_id, 12_000).await;
                            (
                                rejoined,
                                if !rejoined && out.verified_by_remote_ack {
                                    Some(30)
                                } else {
                                    None
                                },
                            )
                        };

                        let final_detail = if verified {
                            format!("{} (Verified: '{}' rejoined encrypted QUIC cleanly.)", out.detail, target_display)
                        } else if let Some(win_s) = pending_secs {
                            format!("{} (Monitoring async rejoin for up to {win_s}s.)", out.detail)
                        } else if out.dispatched_ok {
                            format!("{} (Unverified: '{}' did not rejoin encrypted QUIC.)", out.detail, target_display)
                        } else {
                            out.detail
                        };
                        closed_loop_exec = Some(ClosedLoopExec {
                            action: safe_act,
                            verified_recovered: verified,
                            pending_window_secs: pending_secs,
                            read_only_ok: false,
                            permanent_blocker: out.permanent_blocker,
                            detail: final_detail,
                            suggested_admin_cmd: out.suggested_admin_cmd,
                        });
                    }
                } else if !is_dropout {
                    let exec_res = match safe_act {
                        "heal_loopback_rpc" => super::patrol::guarded_peer_admin(
                            st, worst_node_id, SafeAdminAction::HealLoopbackRpc,
                        )
                            .await
                            .map(|(ok, _, msg, _, _)| (ok, msg)),
                        "verify_power_and_nic_hygiene" => st
                            .mesh_hub
                            .registry
                            .execute_peer_safe_admin(worst_node_id, SafeAdminAction::VerifyPowerAndNicHygiene)
                            .await
                            .map(|(ok, _, msg, _, _)| (ok, msg)),
                        "refresh_system_inventory" => st
                            .mesh_hub
                            .registry
                            .query_peer_system_inventory(worst_node_id)
                            .await
                            .map(|inv| (true, format!("Inventory refreshed ({:.1} GB SSD free)", inv.shard_cache_free_gb))),
                        "prune_stale_shard_cache" => st
                            .mesh_hub
                            .registry
                            .execute_peer_safe_admin(worst_node_id, SafeAdminAction::PruneStaleShardCache { keep_recent: 2 })
                            .await
                            .map(|(ok, _, msg, _, _)| (ok, msg)),
                        "flush_idle_local_serve" => st
                            .mesh_hub
                            .registry
                            .execute_peer_safe_admin(worst_node_id, SafeAdminAction::FlushIdleLocalServe)
                            .await
                            .map(|(ok, _, msg, _, _)| (ok, msg)),
                        _ => Err("unsupported".to_string()),
                    };
                    match exec_res {
                        Ok((ok, msg)) => {
                            closed_loop_exec = Some(ClosedLoopExec {
                                action: safe_act,
                                verified_recovered: ok,
                                pending_window_secs: None,
                                read_only_ok: safe_act == "refresh_system_inventory" && ok,
                                permanent_blocker: false,
                                detail: msg,
                                suggested_admin_cmd: None,
                            });
                        }
                        Err(e) => {
                            closed_loop_exec = Some(ClosedLoopExec {
                                action: safe_act,
                                verified_recovered: false,
                                pending_window_secs: None,
                                read_only_ok: false,
                                permanent_blocker: false,
                                detail: e,
                                suggested_admin_cmd: None,
                            });
                        }
                    }
                }
            }
        }
    }
    closed_loop_exec
}
