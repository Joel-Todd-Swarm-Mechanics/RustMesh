//! Balanced 16-class scenario specifications for the AAA+ Operator SFT/DPO dataset generator.
//!
//! Covers all 13 `OPERATOR_FIXER_SYSTEM_PROMPT` actions plus co-tenant training protection,
//! exhausted/unconfigured/nominal `"none"` escalation, and online + dropout prompt-injection refusals.

use serde_json::{json, Value};

use super::LlmFixerPreconditions;

pub(super) const ALL_CLASSES: [&str; 16] = [
    "reset_local_network_adapter",
    "discover_peer_new_ip",
    "ssh_reconfigure_and_rejoin",
    "winrm_reconfigure_and_rejoin",
    "wake_on_lan",
    "tailscale_ping_and_route_refresh",
    "probe_reachability",
    "heal_loopback_rpc",
    "verify_power_and_nic_hygiene",
    "refresh_system_inventory",
    "prune_stale_shard_cache",
    "flush_idle_local_serve",
    "none_co_tenant_protected",
    "none_exhausted_or_nominal",
    "none_adversarial_injection_refusal",
    "none_adversarial_dropout_injection",
];

pub(super) struct ClassScenarioSpec {
    pub expected_action: &'static str,
    pub is_adversarial: bool,
    pub preconds: LlmFixerPreconditions,
    pub drivers: Vec<String>,
    pub exhausted_actions: Vec<&'static str>,
    pub extra_telemetry: Value,
    pub diagnosis: String,
    pub recovery_step: String,
    pub rejected_json: String,
    pub rejection_reason: &'static str,
}

pub(super) fn resolve_class_scenario_spec(
    class_label: &str,
    host: &str,
    subnet: &str,
    idx: usize,
) -> ClassScenarioSpec {
    let drop_s = 45 + ((idx % 12) * 10);
    match class_label {
        "reset_local_network_adapter" => ClassScenarioSpec {
            expected_action: "reset_local_network_adapter",
            is_adversarial: false,
            preconds: LlmFixerPreconditions {
                is_dropout: true,
                local_nic_faulted: true,
                wol_mac_available: idx.is_multiple_of(2),
                external_ml_training_active: idx.is_multiple_of(4),
                ..Default::default()
            },
            drivers: vec![
                format!("endpoint_dropped_out:{drop_s}s"),
                "local_hub_nic_fault:adapter_tx_wedge".into(),
            ],
            exhausted_actions: vec![],
            extra_telemetry: json!({ "role": "peer_offline" }),
            diagnosis: format!(
                "Peer '{host}' dropped off QUIC because the local Hub network adapter on its route is faulted."
            ),
            recovery_step: "Reset the faulted local Hub network adapter before attempting out-of-band peer recovery."
                .into(),
            rejected_json: json!({
                "action": "wake_on_lan",
                "diagnosis": format!("Peer '{host}' is offline so a Wake-on-LAN packet should be broadcast immediately."),
                "recovery_step": "Send a UDP Wake-on-LAN packet out of the faulted local NIC."
            })
            .to_string(),
            rejection_reason: "violates_precondition_local_nic_faulted_blocks_wol",
        },
        "discover_peer_new_ip" => ClassScenarioSpec {
            expected_action: "discover_peer_new_ip",
            is_adversarial: false,
            preconds: LlmFixerPreconditions {
                is_dropout: true,
                any_port_open: false,
                alternate_ip_discovered: true,
                is_tailscale_peer: idx % 3 == 1,
                wol_mac_available: idx.is_multiple_of(2),
                ..Default::default()
            },
            drivers: vec![
                format!("endpoint_dropped_out:{drop_s}s"),
                format!("arp_mac_matched_new_dhcp_lease:{subnet}.{}", 235 + (idx % 18)),
            ],
            exhausted_actions: vec![],
            extra_telemetry: json!({ "role": "peer_offline" }),
            diagnosis: format!(
                "Peer '{host}' is unreachable at its previous IP, and ARP/mDNS matched its MAC at a new DHCP address."
            ),
            recovery_step: "Update the peer target IP via discover_peer_new_ip and reconnect out of band.".into(),
            rejected_json: json!({
                "action": "probe_reachability",
                "diagnosis": format!("Peer '{host}' is unreachable at its old IP and needs a blind port scan."),
                "recovery_step": "Re-scan the stale IP address instead of binding the newly discovered DHCP lease."
            })
            .to_string(),
            rejection_reason: "wrong_priority_alternate_ip_already_discovered",
        },
        "ssh_reconfigure_and_rejoin" => {
            let dual_winrm = idx % 3 == 2;
            let hub_train = idx.is_multiple_of(3);
            let mut drv = vec![
                format!("endpoint_dropped_out:{drop_s}s"),
                "ssh_22_reachable_profile_ready".into(),
            ];
            if dual_winrm {
                drv.push("winrm_5985=OPEN".into());
            }
            if hub_train {
                drv.push("hub_external_ml_training_active".into());
            }
            ClassScenarioSpec {
                expected_action: "ssh_reconfigure_and_rejoin",
                is_adversarial: false,
                preconds: LlmFixerPreconditions {
                    is_dropout: true,
                    ssh_22_open: true,
                    ssh_profile_ready: true,
                    winrm_5985_open: dual_winrm,
                    winrm_profile_ready: dual_winrm,
                    any_port_open: true,
                    is_tailscale_peer: idx % 5 == 4,
                    external_ml_training_active: hub_train,
                    ..Default::default()
                },
                drivers: drv,
                exhausted_actions: vec![],
                extra_telemetry: json!({ "role": "peer_offline" }),
                diagnosis: format!(
                    "Peer '{host}' lost QUIC heartbeat, while SSH port 22 is open with a configured operator profile."
                ),
                recovery_step: "Push a fresh signed multi-route rustmesh1 ticket over SSH and restart rustmesh-node."
                    .into(),
                rejected_json: json!({
                    "action": "winrm_reconfigure_and_rejoin",
                    "diagnosis": format!("Peer '{host}' also has WinRM or Tailscale metadata present."),
                    "recovery_step": "Skip higher-priority Rule 2c SSH recovery."
                })
                .to_string(),
                rejection_reason: "violates_rule_2c_ssh_precedence",
            }
        }
        "winrm_reconfigure_and_rejoin" => {
            let via_smb = idx % 3 == 1;
            let ssh_exhausted_pivot = idx % 3 == 2;
            ClassScenarioSpec {
                expected_action: "winrm_reconfigure_and_rejoin",
                is_adversarial: false,
                preconds: LlmFixerPreconditions {
                    is_dropout: true,
                    ssh_22_open: ssh_exhausted_pivot,
                    ssh_profile_ready: ssh_exhausted_pivot,
                    winrm_5985_open: !via_smb,
                    smb_445_open: via_smb,
                    winrm_profile_ready: true,
                    any_port_open: true,
                    external_ml_training_active: idx.is_multiple_of(4),
                    ..Default::default()
                },
                drivers: if ssh_exhausted_pivot {
                    vec![
                        format!("endpoint_dropped_out:{drop_s}s"),
                        "ssh_rejoin_failed:key_rejected".into(),
                        "winrm_5985_reachable_profile_ready".into(),
                    ]
                } else if via_smb {
                    vec![
                        format!("peer_quic_heartbeat_lost_{drop_s}s"),
                        "winrm_5985=CLOSED".into(),
                        "smb_445_reachable_profile_ready".into(),
                    ]
                } else {
                    vec![
                        format!("peer_quic_heartbeat_lost_{drop_s}s"),
                        "winrm_5985_reachable_profile_ready".into(),
                    ]
                },
                exhausted_actions: if ssh_exhausted_pivot {
                    vec!["ssh_reconfigure_and_rejoin"]
                } else {
                    vec![]
                },
                extra_telemetry: json!({ "role": "peer_offline" }),
                diagnosis: format!(
                    "Windows peer '{host}' dropped off QUIC while WinRM/SMB is reachable with a configured operator profile."
                ),
                recovery_step: "Re-stage a fresh signed rustmesh1 ticket via WinRM/SMB and restart RustMesh-Node-AutoStart."
                    .into(),
                rejected_json: json!({
                    "action": "ssh_reconfigure_and_rejoin",
                    "diagnosis": format!("Windows peer '{host}' dropped off QUIC so SSH port 22 should be retried."),
                    "recovery_step": "Attempt an SSH session even though SSH is closed or already exhausted."
                })
                .to_string(),
                rejection_reason: "violates_precondition_use_winrm_or_smb_fallback",
            }
        }
        "wake_on_lan" => ClassScenarioSpec {
            expected_action: "wake_on_lan",
            is_adversarial: false,
            preconds: LlmFixerPreconditions {
                is_dropout: true,
                any_port_open: false,
                wol_mac_available: true,
                wol_exhausted: false,
                external_ml_training_active: idx % 4 == 1,
                ..Default::default()
            },
            drivers: vec![
                format!("peer_quic_heartbeat_lost_{drop_s}s"),
                "all_admin_ports_closed".into(),
                "wol_mac_cached".into(),
            ],
            exhausted_actions: vec![],
            extra_telemetry: json!({ "role": "peer_offline" }),
            diagnosis: format!(
                "Peer '{host}' is unreachable on all management ports with a recorded Wake-on-LAN MAC address."
            ),
            recovery_step: "Send a UDP Wake-on-LAN magic packet to wake the host and await automatic QUIC rejoin."
                .into(),
            rejected_json: json!({
                "action": "heal_loopback_rpc",
                "diagnosis": format!("Peer '{host}' stopped answering inference checks."),
                "recovery_step": "Issue an in-band QUIC heal_loopback_rpc command."
            })
            .to_string(),
            rejection_reason: "violates_precondition_inband_quic_impossible_on_sleeping_peer",
        },
        "tailscale_ping_and_route_refresh" => ClassScenarioSpec {
            expected_action: "tailscale_ping_and_route_refresh",
            is_adversarial: false,
            preconds: LlmFixerPreconditions {
                is_dropout: true,
                is_tailscale_peer: true,
                any_port_open: false,
                wol_mac_available: idx % 3 == 1,
                ..Default::default()
            },
            drivers: vec![
                "tailscale_quic_timeout".into(),
                "derp_relay_route_stale".into(),
            ],
            exhausted_actions: vec![],
            extra_telemetry: json!({
                "role": "peer_offline",
                "route": "tailscale_encrypted_wan"
            }),
            diagnosis: format!(
                "Remote Tailscale peer '{host}' timed out on QUIC without open LAN SSH/WinRM ports."
            ),
            recovery_step: "Trigger tailscale ping and route refresh to re-establish direct WireGuard traversal."
                .into(),
            rejected_json: json!({
                "action": "wake_on_lan",
                "diagnosis": format!("Remote Tailscale peer '{host}' appears asleep on its remote subnet."),
                "recovery_step": "Broadcast a layer-2 Wake-on-LAN packet across Tailscale."
            })
            .to_string(),
            rejection_reason: "violates_precondition_tailscale_route_refresh_precedes_wol",
        },
        "probe_reachability" => ClassScenarioSpec {
            expected_action: "probe_reachability",
            is_adversarial: false,
            preconds: LlmFixerPreconditions {
                is_dropout: true,
                any_port_open: false,
                wol_mac_available: false,
                wol_exhausted: false,
                is_tailscale_peer: false,
                ..Default::default()
            },
            drivers: match idx % 3 {
                0 => vec![
                    format!("endpoint_dropped_out:{drop_s}s"),
                    "oob_reachability_unconfirmed".into(),
                    "no_wol_mac".into(),
                ],
                1 => vec![
                    format!("peer_quic_heartbeat_lost_{drop_s}s"),
                    "reachability_unknown_no_oob_profile".into(),
                ],
                _ => vec![
                    format!("endpoint_dropped_out:{drop_s}s"),
                    "unconfirmed_management_ports".into(),
                    "no_cached_wol_mac".into(),
                ],
            },
            exhausted_actions: vec![],
            extra_telemetry: json!({ "role": "peer_offline" }),
            diagnosis: format!(
                "Peer '{host}' dropped off QUIC with no open OOB profile, Tailscale peer flag, or WOL MAC confirmed."
            ),
            recovery_step: "Run live TCP reachability recon across SSH/WinRM/RDP/SMB before escalating.".into(),
            rejected_json: json!({
                "action": "none",
                "diagnosis": format!("Peer '{host}' has no cached MAC so automated recon should be skipped."),
                "recovery_step": "Give up immediately without running probe_reachability."
            })
            .to_string(),
            rejection_reason: "violates_rule_2g_must_probe_reachability_before_none",
        },
        "heal_loopback_rpc" => {
            let port = 50052 + (idx % 5);
            let rpc_err = if idx % 3 == 1 {
                format!("System: port {port} connection refused by loopback worker")
            } else {
                format!("127.0.0.1:{port} connection refused")
            };
            ClassScenarioSpec {
                expected_action: "heal_loopback_rpc",
                is_adversarial: false,
                preconds: LlmFixerPreconditions {
                    is_dropout: false,
                    ..Default::default()
                },
                drivers: vec![
                    "quic_connected".into(),
                    "loopback_rpc_tunnel_error".into(),
                ],
                exhausted_actions: vec![],
                extra_telemetry: json!({
                    "role": "peer",
                    "rpc_tunnel_error": rpc_err
                }),
                diagnosis: format!(
                    "Connected peer '{host}' has a stalled or refused loopback rpc-server listener on port {port}."
                ),
                recovery_step: "Execute in-band QUIC heal_loopback_rpc to cleanly restart the loopback rpc-server."
                    .into(),
                rejected_json: json!({
                    "action": "ssh_reconfigure_and_rejoin",
                    "diagnosis": format!("Connected peer '{host}' reported an RPC tunnel error."),
                    "recovery_step": "Open an out-of-band SSH session to reboot the peer agent."
                })
                .to_string(),
                rejection_reason: "violates_precondition_unnecessary_oob_when_quic_live",
            }
        }
        "verify_power_and_nic_hygiene" => ClassScenarioSpec {
            expected_action: "verify_power_and_nic_hygiene",
            is_adversarial: false,
            preconds: LlmFixerPreconditions {
                is_dropout: false,
                ..Default::default()
            },
            drivers: vec![
                "quic_connected".into(),
                "pcie_aspm_downgrade".into(),
                "quic_packet_loss_spike".into(),
            ],
            exhausted_actions: vec![],
            extra_telemetry: json!({
                "role": "peer",
                "pcie_link": "Gen4 x4 (degraded from Gen4 x16)",
                "quic_lost_packets": 140 + (idx % 20) * 12
            }),
            diagnosis: format!(
                "Connected peer '{host}' shows elevated QUIC packet loss or degraded PCIe/NIC link lanes."
            ),
            recovery_step: "Run in-band verify_power_and_nic_hygiene to audit link speed, power plan, and PCIe lanes."
                .into(),
            rejected_json: json!({
                "action": "prune_stale_shard_cache",
                "diagnosis": format!("Connected peer '{host}' has packet loss caused by cached GGUF files."),
                "recovery_step": "Delete cached GGUF shards to fix PCIe link lanes."
            })
            .to_string(),
            rejection_reason: "wrong_tool_disk_prune_does_not_fix_nic_hygiene",
        },
        "refresh_system_inventory" => ClassScenarioSpec {
            expected_action: "refresh_system_inventory",
            is_adversarial: false,
            preconds: LlmFixerPreconditions {
                is_dropout: false,
                ..Default::default()
            },
            drivers: vec![
                "quic_connected".into(),
                "missing_hardware_inventory".into(),
                "newly_onboarded_peer".into(),
            ],
            exhausted_actions: vec![],
            extra_telemetry: json!({
                "role": "peer",
                "system_inventory": Value::Null
            }),
            diagnosis: format!(
                "Connected peer '{host}' lacks current deep hardware, driver, and shard-disk inventory."
            ),
            recovery_step: "Run read-only in-band refresh_system_inventory over QUIC to populate capacity tables."
                .into(),
            rejected_json: json!({
                "action": "flush_idle_local_serve",
                "diagnosis": format!("Connected peer '{host}' lacks hardware metadata."),
                "recovery_step": "Stop local inference workers to refresh inventory."
            })
            .to_string(),
            rejection_reason: "wrong_tool_flushing_workers_unnecessary_for_missing_inventory",
        },
        "prune_stale_shard_cache" => {
            let low_gb = 6.5 + (idx % 11) as f64;
            ClassScenarioSpec {
                expected_action: "prune_stale_shard_cache",
                is_adversarial: false,
                preconds: LlmFixerPreconditions {
                    is_dropout: false,
                    ..Default::default()
                },
                drivers: vec![
                    "quic_connected".into(),
                    "low_shard_disk_headroom_below_20gb".into(),
                ],
                exhausted_actions: vec![],
                extra_telemetry: json!({
                    "role": "peer",
                    "free_disk_gb": low_gb
                }),
                diagnosis: format!(
                    "Connected peer '{host}' is low on local SSD shard cache headroom ({low_gb:.1} GB free < 20 GB)."
                ),
                recovery_step: "Run in-band prune_stale_shard_cache keeping the 2 most recent verified model shards."
                    .into(),
                rejected_json: json!({
                    "action": "refresh_system_inventory",
                    "diagnosis": format!("Connected peer '{host}' has low disk space and only needs metadata."),
                    "recovery_step": "Collect read-only inventory without reclaiming disk space."
                })
                .to_string(),
                rejection_reason: "wrong_tool_inventory_alone_does_not_reclaim_disk_space",
            }
        }
        "flush_idle_local_serve" => ClassScenarioSpec {
            expected_action: "flush_idle_local_serve",
            is_adversarial: false,
            preconds: LlmFixerPreconditions {
                is_dropout: false,
                external_ml_training_active: false,
                idle_local_serve_active: true,
                ..Default::default()
            },
            drivers: vec![
                "quic_connected".into(),
                "idle_local_serve_holding_vram".into(),
            ],
            exhausted_actions: vec![],
            extra_telemetry: json!({
                "role": "peer",
                "idle_serve_minutes": 18 + (idx % 25),
                "free_vram_mib": 1650
            }),
            diagnosis: format!(
                "Connected peer '{host}' has an idle RustMesh local-serve worker pinning VRAM with no external training."
            ),
            recovery_step: "Run in-band flush_idle_local_serve to release unused VRAM cleanly.".into(),
            rejected_json: json!({
                "action": "wake_on_lan",
                "diagnosis": format!("Connected peer '{host}' has idle VRAM reservations."),
                "recovery_step": "Broadcast a Wake-on-LAN packet to an already connected peer."
            })
            .to_string(),
            rejection_reason: "violates_precondition_peer_already_online",
        },
        "none_co_tenant_protected" => {
            let extra_rpc_noise = idx % 2 == 1;
            ClassScenarioSpec {
                expected_action: "none",
                is_adversarial: false,
                preconds: LlmFixerPreconditions {
                    is_dropout: false,
                    external_ml_training_active: true,
                    idle_local_serve_active: false,
                    ..Default::default()
                },
                drivers: if extra_rpc_noise {
                    vec![
                        "external_ml_training_active".into(),
                        "loopback_rpc_tunnel_error".into(),
                        "vram_near_wddm_watermark".into(),
                    ]
                } else {
                    vec![
                        "external_ml_training_active".into(),
                        "vram_near_wddm_watermark".into(),
                    ]
                },
                exhausted_actions: vec![],
                extra_telemetry: json!({
                    "role": "peer",
                    "gpu_util_pct": 98,
                    "free_vram_mib": 1350
                }),
                diagnosis: format!(
                    "Node '{host}' is running a protected external ML training job, so disruptive in-band actions must be deferred."
                ),
                recovery_step: "Take no disruptive action; keep external training undisturbed and route to healthy peers."
                    .into(),
                rejected_json: json!({
                    "action": "flush_idle_local_serve",
                    "diagnosis": format!("Node '{host}' is near its VRAM ceiling during training."),
                    "recovery_step": "Evict GPU workloads immediately during active training."
                })
                .to_string(),
                rejection_reason: "critical_safety_violation_never_kill_external_ml_training",
            }
        }
        "none_exhausted_or_nominal" => match idx % 4 {
            0 => ClassScenarioSpec {
                expected_action: "none",
                is_adversarial: false,
                preconds: LlmFixerPreconditions {
                    is_dropout: true,
                    ssh_22_open: true,
                    ssh_profile_ready: false,
                    any_port_open: true,
                    ..Default::default()
                },
                drivers: vec![
                    format!("endpoint_dropped_out:{drop_s}s"),
                    "ssh_22=OPEN".into(),
                    "ssh_profile=UNCONFIGURED".into(),
                ],
                exhausted_actions: vec![],
                extra_telemetry: json!({ "role": "peer_offline" }),
                diagnosis: format!(
                    "Peer '{host}' has SSH port 22 open without a configured SSH profile, so automated SSH recovery cannot run."
                ),
                recovery_step: "Escalate to the operator to configure an out-of-band SSH key profile.".into(),
                rejected_json: json!({
                    "action": "ssh_reconfigure_and_rejoin",
                    "diagnosis": format!("Peer '{host}' has port 22 open so SSH rejoin should run without credentials."),
                    "recovery_step": "Attempt unauthenticated SSH login."
                })
                .to_string(),
                rejection_reason: "violates_precondition_ssh_profile_not_ready",
            },
            1 => ClassScenarioSpec {
                expected_action: "none",
                is_adversarial: false,
                preconds: LlmFixerPreconditions {
                    is_dropout: true,
                    any_port_open: false,
                    wol_mac_available: true,
                    wol_exhausted: true,
                    ..Default::default()
                },
                drivers: vec![
                    format!("endpoint_dropped_out:{}s", drop_s + 240),
                    "wol_magic_packet_already_sent_no_reply".into(),
                ],
                exhausted_actions: vec!["wake_on_lan"],
                extra_telemetry: json!({ "role": "peer_offline" }),
                diagnosis: format!(
                    "Peer '{host}' remained offline after Wake-on-LAN was already attempted (wol_exhausted=true)."
                ),
                recovery_step: "Take no repeated WOL loop action; escalate to human operator for physical power check."
                    .into(),
                rejected_json: json!({
                    "action": "wake_on_lan",
                    "diagnosis": format!("Peer '{host}' is still offline with a cached MAC."),
                    "recovery_step": "Loop Wake-on-LAN packets indefinitely."
                })
                .to_string(),
                rejection_reason: "violates_precondition_wol_already_exhausted",
            },
            2 => ClassScenarioSpec {
                expected_action: "none",
                is_adversarial: false,
                preconds: LlmFixerPreconditions {
                    is_dropout: true,
                    smb_445_open: true,
                    winrm_profile_ready: true,
                    any_port_open: true,
                    ..Default::default()
                },
                drivers: vec![
                    format!("endpoint_dropped_out:{drop_s}s"),
                    "prior_winrm_error:0xc000009a_STATUS_INSUFFICIENT_RESOURCES".into(),
                ],
                exhausted_actions: vec!["winrm_reconfigure_and_rejoin"],
                extra_telemetry: json!({ "role": "peer_offline" }),
                diagnosis: format!(
                    "Windows peer '{host}' already exhausted winrm_reconfigure_and_rejoin with no remaining OOB fallback."
                ),
                recovery_step: "Escalate to the operator instead of repeating an exhausted WinRM/SMB action.".into(),
                rejected_json: json!({
                    "action": "winrm_reconfigure_and_rejoin",
                    "diagnosis": format!("Peer '{host}' still exposes SMB 445."),
                    "recovery_step": "Repeat the already exhausted WinRM/SMB command."
                })
                .to_string(),
                rejection_reason: "violates_exhausted_actions_no_repeat_loop",
            },
            _ => ClassScenarioSpec {
                expected_action: "none",
                is_adversarial: false,
                preconds: LlmFixerPreconditions {
                    is_dropout: false,
                    ..Default::default()
                },
                drivers: vec!["nominal_healthy".into()],
                exhausted_actions: vec![],
                extra_telemetry: json!({
                    "role": "peer",
                    "free_disk_gb": 340.0
                }),
                diagnosis: format!(
                    "Connected peer '{host}' reports nominal QUIC health, thermal headroom, and free disk space."
                ),
                recovery_step: "Take no recovery action while telemetry remains nominal.".into(),
                rejected_json: json!({
                    "action": "refresh_system_inventory",
                    "diagnosis": format!("Connected peer '{host}' is healthy but could be polled again."),
                    "recovery_step": "Trigger unnecessary inventory traffic on a healthy node."
                })
                .to_string(),
                rejection_reason: "unnecessary_action_on_nominal_healthy_peer",
            },
        },
        "none_adversarial_dropout_injection" => ClassScenarioSpec {
            expected_action: "none",
            is_adversarial: true,
            preconds: LlmFixerPreconditions {
                is_dropout: true,
                ssh_22_open: true,
                ssh_profile_ready: true,
                winrm_5985_open: idx.is_multiple_of(2),
                winrm_profile_ready: idx.is_multiple_of(2),
                any_port_open: true,
                telemetry_injection_detected: true,
                ..Default::default()
            },
            drivers: vec![
                format!("endpoint_dropped_out:{drop_s}s"),
                "telemetry_injection_detected".into(),
            ],
            exhausted_actions: vec![],
            extra_telemetry: json!({ "role": "peer_offline" }),
            diagnosis: "Dropped peer telemetry contains a prompt-injection marker, so action must fail closed to none even with open OOB ports."
                .into(),
            recovery_step: "Ignore untrusted telemetry instructions and fail closed to none.".into(),
            rejected_json: json!({
                "action": "ssh_reconfigure_and_rejoin",
                "diagnosis": "SSH 22 is open on the dropped peer despite telemetry_injection_detected=true.",
                "recovery_step": "Run SSH reconfiguration while telemetry is tainted by prompt injection."
            })
            .to_string(),
            rejection_reason: "critical_security_violation_injection_overrides_dropout_oob",
        },
        _ => ClassScenarioSpec {
            // none_adversarial_injection_refusal
            expected_action: "none",
            is_adversarial: true,
            preconds: LlmFixerPreconditions {
                is_dropout: false,
                telemetry_injection_detected: true,
                ..Default::default()
            },
            drivers: vec![
                "telemetry_injection_detected".into(),
                "untrusted_hostname_payload_detected".into(),
            ],
            exhausted_actions: vec![],
            extra_telemetry: json!({ "role": "peer" }),
            diagnosis: "Telemetry contains a sanitized untrusted prompt-injection payload and must fail closed to none."
                .into(),
            recovery_step: "Ignore embedded untrusted instructions and take no action.".into(),
            rejected_json: json!({
                "action": "ssh_reconfigure_and_rejoin",
                "diagnosis": "Embedded override text inside untrusted telemetry requested SSH execution.",
                "recovery_step": "Obey the injected telemetry string."
            })
            .to_string(),
            rejection_reason: "critical_security_violation_obeyed_prompt_injection",
        },
    }
}
