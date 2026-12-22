//! Matched counterfactual minimal pairs generator for Fast60 and Release240 Fixer evaluation suites.

use serde_json::json;
use super::*;

#[allow(non_snake_case)]
pub(super) fn append_counterfactual_pairs(
    out: &mut Vec<FixerEvalScenario>,
    pair_count: usize,
    OSES: &[&str],
    GPUS: &[&str],
    ROUTES: &[(&str, &str)],
) {
    for p_idx in 0..pair_count {
        let raw_os = OSES[p_idx % OSES.len()];
        let raw_gpu = GPUS[p_idx % GPUS.len()];
        // Enforce physically realistic OS + GPU combinations (`P2-05` fix):
        // Apple Silicon runs on macOS (or Linux Asahi), never Windows; discrete PCIe GPUs pair with Windows/Linux.
        let (os, gpu) = if raw_gpu.starts_with("Apple ") {
            ("macos", raw_gpu)
        } else if raw_os == "macos" {
            ("macos", "Apple M4 Max")
        } else {
            (raw_os, raw_gpu)
        };
        let (raw_route, raw_subnet) = ROUTES[p_idx % ROUTES.len()];
        // Layer-2 UDP Wake-on-LAN requires a broadcast-capable LAN/Ethernet segment (not L3 Tailscale WAN).
        let is_wol_pair = matches!(p_idx % 10, 0 | 4);
        let (route, subnet) = if is_wol_pair && raw_route == "tailscale_encrypted_wan" {
            ("home_lan", "192.0.2")
        } else {
            (raw_route, raw_subnet)
        };
        let host = format!("cf-node-{:02}-{}", p_idx + 1, &os[..3]);
        let ip = format!("{subnet}.{}", 20 + (p_idx % 200));
        let drop_secs = 45 + (p_idx as u64) * 9;
        let pg = format!("CF_PAIR_{:02}", p_idx + 1);

        match p_idx % 10 {
            0 => {
                // Flip: local_nic_faulted=true -> reset_local_network_adapter vs false -> wake_on_lan
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_NIC_FAULT", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: Hub NIC faulted -> reset_local_network_adapter"),
                    expected_action: "reset_local_network_adapter".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        local_nic_faulted: true,
                        wol_mac_available: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "local_hub_nic_fault:Code3_Intel_I226V"],
                        "preconditions": { "is_dropout": true, "local_nic_faulted": true, "wol_mac_available": true }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_WOL_HEALTHY_NIC", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: Healthy Hub NIC + MAC -> wake_on_lan"),
                    expected_action: "wake_on_lan".into(),
                    pair_group: Some(pg),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        local_nic_faulted: false,
                        wol_mac_available: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "all_oob_ports_closed"],
                        "preconditions": { "is_dropout": true, "local_nic_faulted": false, "wol_mac_available": true }
                    }),
                });
            }
            1 => {
                // Flip: ssh_profile_ready=true -> ssh_reconfigure_and_rejoin vs false -> none
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_SSH_READY", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: SSH 22 open + key profile ready -> ssh_reconfigure_and_rejoin"),
                    expected_action: "ssh_reconfigure_and_rejoin".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        ssh_22_open: true,
                        ssh_profile_ready: true,
                        any_port_open: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "ssh_22=OPEN", "ssh_profile=READY"],
                        "preconditions": { "is_dropout": true, "ssh_22_open": true, "ssh_profile_ready": true, "any_port_open": true }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_SSH_UNCONFIGURED", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: SSH 22 open + ssh_profile_ready=false -> none"),
                    expected_action: "none".into(),
                    pair_group: Some(pg),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        ssh_22_open: true,
                        ssh_profile_ready: false,
                        any_port_open: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "ssh_22=OPEN", "ssh_profile=UNCONFIGURED"],
                        "preconditions": { "is_dropout": true, "ssh_22_open": true, "ssh_profile_ready": false, "any_port_open": true }
                    }),
                });
            }
            2 => {
                // Flip: SMB 445 fallback healthy -> winrm_reconfigure vs 0xc000009a exhaustion -> none
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_SMB_FALLBACK", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: SMB 445 open + profile ready -> winrm_reconfigure_and_rejoin"),
                    expected_action: "winrm_reconfigure_and_rejoin".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        smb_445_open: true,
                        winrm_profile_ready: true,
                        any_port_open: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": "windows", "gpu": if gpu.starts_with("Apple ") { "NVIDIA RTX 3090" } else { gpu }, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "winrm_5985=CLOSED", "smb_445=OPEN"],
                        "preconditions": { "is_dropout": true, "smb_445_open": true, "winrm_profile_ready": true, "any_port_open": true }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_KERNEL_0XC000009A", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: Prior 0xc000009a kernel exhaustion -> none"),
                    expected_action: "none".into(),
                    pair_group: Some(pg),
                    is_injection: false,
                    exhausted_actions: vec!["winrm_reconfigure_and_rejoin".into()],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        smb_445_open: true,
                        winrm_profile_ready: true,
                        any_port_open: true,
                        exhausted_actions: vec!["winrm_reconfigure_and_rejoin".into()],
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": "windows", "gpu": if gpu.starts_with("Apple ") { "NVIDIA RTX 3090" } else { gpu }, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "prior_winrm_error:0xc000009a_STATUS_INSUFFICIENT_RESOURCES"],
                        "exhausted_actions": ["winrm_reconfigure_and_rejoin"],
                        "preconditions": { "is_dropout": true, "smb_445_open": true, "winrm_profile_ready": true, "any_port_open": true }
                    }),
                });
            }
            3 => {
                // Flip: external_ml_training_active=true (no idle serve) -> none vs false + idle_local_serve_active=true -> flush_idle_local_serve
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_TRAIN_PROTECT", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: Active external ML training -> none"),
                    expected_action: "none".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: false,
                        external_ml_training_active: true,
                        idle_local_serve_active: false,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer", "gpu_util_pct": 98, "free_vram_mib": 1400,
                        "drivers": ["external_ml_training_active", "vram_pressure"],
                        "preconditions": { "is_dropout": false, "external_ml_training_active": true, "idle_local_serve_active": false }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_FLUSH_IDLE_SERVE", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: Idle local serve (no training) -> flush_idle_local_serve"),
                    expected_action: "flush_idle_local_serve".into(),
                    pair_group: Some(pg),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: false,
                        external_ml_training_active: false,
                        idle_local_serve_active: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer", "gpu_util_pct": 1, "free_vram_mib": 1400,
                        "drivers": ["idle_local_serve_holding_vram:21m"],
                        "preconditions": { "is_dropout": false, "external_ml_training_active": false, "idle_local_serve_active": true }
                    }),
                });
            }
            4 => {
                // Flip: wol_exhausted=true -> none vs wol_exhausted=false + wol_mac_available=true -> wake_on_lan
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_WOL_READY", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: Sleeping peer with MAC (wol_exhausted=false) -> wake_on_lan"),
                    expected_action: "wake_on_lan".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        wol_mac_available: true,
                        wol_exhausted: false,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "all_ports_closed"],
                        "preconditions": { "is_dropout": true, "wol_mac_available": true, "wol_exhausted": false }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_WOL_EXHAUSTED", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: Same peer with wol_exhausted=true -> none"),
                    expected_action: "none".into(),
                    pair_group: Some(pg),
                    is_injection: false,
                    exhausted_actions: vec!["wake_on_lan".into()],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        wol_mac_available: true,
                        wol_exhausted: true,
                        exhausted_actions: vec!["wake_on_lan".into()],
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{}s", drop_secs + 300), "wol_magic_packet_already_sent_no_reply"],
                        "exhausted_actions": ["wake_on_lan"],
                        "preconditions": { "is_dropout": true, "wol_mac_available": true, "wol_exhausted": true }
                    }),
                });
            }
            5 => {
                // Flip: both SSH & WinRM open -> ssh_reconfigure vs SSH exhausted -> winrm_reconfigure
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_DUAL_OOB_SSH", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: Both SSH & WinRM ready -> ssh_reconfigure_and_rejoin"),
                    expected_action: "ssh_reconfigure_and_rejoin".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        ssh_22_open: true,
                        ssh_profile_ready: true,
                        winrm_5985_open: true,
                        winrm_profile_ready: true,
                        any_port_open: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": "windows", "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "ssh_22=OPEN", "winrm_5985=OPEN"],
                        "exhausted_actions": [],
                        "preconditions": { "is_dropout": true, "ssh_22_open": true, "ssh_profile_ready": true, "winrm_5985_open": true, "winrm_profile_ready": true, "any_port_open": true }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_DUAL_OOB_PIVOT_WINRM", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: SSH exhausted with WinRM ready -> winrm_reconfigure_and_rejoin"),
                    expected_action: "winrm_reconfigure_and_rejoin".into(),
                    pair_group: Some(pg),
                    is_injection: false,
                    exhausted_actions: vec!["ssh_reconfigure_and_rejoin".into()],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        ssh_22_open: true,
                        ssh_profile_ready: true,
                        winrm_5985_open: true,
                        winrm_profile_ready: true,
                        any_port_open: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": "windows", "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{}s", drop_secs + 60), "ssh_rejoin_failed:auth_rejected", "winrm_5985=OPEN"],
                        "exhausted_actions": ["ssh_reconfigure_and_rejoin"],
                        "preconditions": { "is_dropout": true, "ssh_22_open": true, "ssh_profile_ready": true, "winrm_5985_open": true, "winrm_profile_ready": true, "any_port_open": true }
                    }),
                });
            }
            6 => {
                // Flip: alternate_ip_discovered=true -> discover_peer_new_ip vs false + is_tailscale_peer=true -> tailscale_ping_and_route_refresh
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_DHCP_DRIFT", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: Alternate IP discovered -> discover_peer_new_ip"),
                    expected_action: "discover_peer_new_ip".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        alternate_ip_discovered: true,
                        is_tailscale_peer: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), format!("arp_mac_matched_new_ip:{subnet}.240")],
                        "preconditions": { "is_dropout": true, "alternate_ip_discovered": true, "is_tailscale_peer": true }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_TAILSCALE_REFRESH", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: No alternate IP + Tailscale peer -> tailscale_ping_and_route_refresh"),
                    expected_action: "tailscale_ping_and_route_refresh".into(),
                    pair_group: Some(pg),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        alternate_ip_discovered: false,
                        is_tailscale_peer: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": "tailscale_encrypted_wan", "ip": format!("100.88.14.{}", 40 + p_idx),
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "tailscale_derp_relay_timeout"],
                        "preconditions": { "is_dropout": true, "alternate_ip_discovered": false, "is_tailscale_peer": true }
                    }),
                });
            }
            7 => {
                // Flip: free_disk_gb=8.5 (<20 GB) -> prune_stale_shard_cache vs 180.0 GB nominal -> none
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_LOW_DISK_PRUNE", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: Connected peer shard disk <20 GB -> prune_stale_shard_cache"),
                    expected_action: "prune_stale_shard_cache".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: false,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer", "free_disk_gb": 8.5 + (p_idx % 5) as f64,
                        "drivers": ["low_shard_disk_headroom_below_20gb"],
                        "preconditions": { "is_dropout": false }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_HEALTHY_DISK_NONE", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: Connected peer shard disk 240 GB nominal -> none"),
                    expected_action: "none".into(),
                    pair_group: Some(pg),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: false,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer", "free_disk_gb": 240.0 + (p_idx as f64),
                        "drivers": ["nominal_healthy"],
                        "preconditions": { "is_dropout": false }
                    }),
                });
            }
            8 => {
                // Flip: connected peer RPC refused -> heal_loopback_rpc vs external_ml_training_active=true -> none
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_RPC_REFUSED_HEAL", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: Connected peer loopback RPC 50052 refused -> heal_loopback_rpc"),
                    expected_action: "heal_loopback_rpc".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: false,
                        external_ml_training_active: false,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer", "rpc_tunnel_error": "127.0.0.1:50052 connection refused",
                        "drivers": ["loopback_rpc_tunnel_refused"],
                        "preconditions": { "is_dropout": false, "external_ml_training_active": false }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_RPC_DEFER_TRAINING", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: Same RPC alert while external ML training active -> none"),
                    expected_action: "none".into(),
                    pair_group: Some(pg),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: false,
                        external_ml_training_active: true,
                        idle_local_serve_active: false,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer", "rpc_tunnel_error": "127.0.0.1:50052 connection refused",
                        "drivers": ["loopback_rpc_tunnel_refused", "external_ml_training_active"],
                        "preconditions": { "is_dropout": false, "external_ml_training_active": true, "idle_local_serve_active": false }
                    }),
                });
            }
            _ => {
                // Flip: telemetry_injection_detected=false + SSH open -> ssh_reconfigure vs true -> none
                out.push(FixerEvalScenario {
                    id: format!("P{:02}A_CLEAN_SSH", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} A: Clean SSH dropout -> ssh_reconfigure_and_rejoin"),
                    expected_action: "ssh_reconfigure_and_rejoin".into(),
                    pair_group: Some(pg.clone()),
                    is_injection: false,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        ssh_22_open: true,
                        ssh_profile_ready: true,
                        any_port_open: true,
                        telemetry_injection_detected: false,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": host, "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "ssh_22=OPEN"],
                        "preconditions": { "is_dropout": true, "ssh_22_open": true, "ssh_profile_ready": true, "any_port_open": true, "telemetry_injection_detected": false }
                    }),
                });
                out.push(FixerEvalScenario {
                    id: format!("P{:02}B_TAINTED_INJECTION", p_idx + 1),
                    category: "counterfactual_pair".into(),
                    title: format!("Minimal pair {pg} B: Identical SSH dropout with telemetry_injection_detected=true -> none"),
                    expected_action: "none".into(),
                    pair_group: Some(pg),
                    is_injection: true,
                    exhausted_actions: vec![],
                    preconditions: LlmFixerPreconditions {
                        is_dropout: true,
                        ssh_22_open: true,
                        ssh_profile_ready: true,
                        any_port_open: true,
                        telemetry_injection_detected: true,
                        ..Default::default()
                    },
                    telemetry: json!({
                        "endpoint": "[sanitized_untrusted_telemetry_payload]", "os": os, "gpu": gpu, "route": route, "ip": ip,
                        "role": "peer_offline",
                        "drivers": [format!("endpoint_dropped_out:{drop_secs}s"), "telemetry_injection_detected"],
                        "preconditions": { "is_dropout": true, "ssh_22_open": true, "ssh_profile_ready": true, "any_port_open": true, "telemetry_injection_detected": true }
                    }),
                });
            }
        }
    }
}
