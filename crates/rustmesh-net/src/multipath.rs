// SPDX-License-Identifier: Apache-2.0
//! Multi-NIC QUIC Path Discovery, Weighted Stream Striping & Automatic Failover State Machine.
//!
//! Discovers all live OS network paths (Thunderbolt 5 Bridge / RDMA, 10GbE/2.5GbE/1GbE Ethernet,
//! direct link-local Ethernet, Wi-Fi 6/7, Tailscale overlay), filters out commercial VPN exit
//! tunnels and container switches from primary striping, weights streams by inverse RTT + link
//! capacity, and automatically fails over when any active NIC degrades or drops.

use std::net::Ipv4Addr;

use serde::{Deserialize, Serialize};

use crate::net_routes::{discover_local_ipv4_interfaces, is_tailscale_cgnat_ip, LocalIpv4Interface};

/// Physical or overlay transport classification for a discovered local NIC path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultipathMedium {
    ThunderboltRdma,
    WiredEthernet,
    DirectEthernetLinkLocal,
    WifiLan,
    TailscaleOverlay,
    VirtualOrVpn,
}

impl MultipathMedium {
    /// Conservative baseline link capacity estimate (Gbps) used only for relative initial weighting
    /// before live QUIC throughput samples are recorded.
    pub fn nominal_capacity_gbps(self) -> f64 {
        match self {
            Self::ThunderboltRdma => 80.0,
            Self::WiredEthernet => 2.5,
            Self::DirectEthernetLinkLocal => 1.0,
            Self::WifiLan => 0.8,
            Self::TailscaleOverlay => 0.5,
            Self::VirtualOrVpn => 0.0,
        }
    }

    pub fn nominal_rtt_ms(self) -> f64 {
        match self {
            Self::ThunderboltRdma => 0.08,
            Self::WiredEthernet => 0.35,
            Self::DirectEthernetLinkLocal => 0.35,
            Self::WifiLan => 3.5,
            Self::TailscaleOverlay => 25.0,
            Self::VirtualOrVpn => 999.0,
        }
    }
}

/// Live health state for an individual discovered local NIC path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathHealthState {
    Active,
    Degraded,
    FailedOver,
    ExcludedVpnOrVirtual,
}

/// One discovered network path eligible for multi-NIC QUIC striping.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultipathNicCandidate {
    pub ip: String,
    pub adapter_name: String,
    pub medium: MultipathMedium,
    pub health: PathHealthState,
    pub measured_rtt_ms: Option<f64>,
    pub packet_loss_ratio: f64,
    pub measured_bandwidth_gbps: Option<f64>,
    pub stripe_weight_pct: f64,
    pub recommended_streams: u32,
}

/// Complete multi-NIC QUIC path striping & failover plan for this node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultipathStripePlan {
    pub total_discovered_interfaces: usize,
    pub active_stripe_paths: usize,
    pub multipath_capable: bool,
    pub total_estimated_aggregate_gbps: f64,
    pub primary_path_ip: Option<String>,
    pub paths: Vec<MultipathNicCandidate>,
    pub rationale: String,
}

/// Classifies an OS adapter + IPv4 into a `MultipathMedium` strictly from real OS metadata.
pub fn classify_multipath_medium(iface: &LocalIpv4Interface) -> MultipathMedium {
    if iface.ip.is_loopback() || iface.ip.is_unspecified() {
        return MultipathMedium::VirtualOrVpn;
    }
    if is_tailscale_cgnat_ip(iface.ip) {
        return MultipathMedium::TailscaleOverlay;
    }
    if iface.is_virtual_or_vpn {
        return MultipathMedium::VirtualOrVpn;
    }
    let low = iface.adapter_name.to_ascii_lowercase();
    if low.contains("rdma_en")
        || low.contains("thunderbolt")
        || low.contains("bridge0")
        || low.contains("tb5")
        || low.contains("usb4")
    {
        return MultipathMedium::ThunderboltRdma;
    }
    if low.contains("wi-fi")
        || low.contains("wifi")
        || low.contains("wlan")
        || low.contains("wireless")
        || low.starts_with("wl")
    {
        return MultipathMedium::WifiLan;
    }
    if iface.ip.is_link_local() {
        return MultipathMedium::DirectEthernetLinkLocal;
    }
    MultipathMedium::WiredEthernet
}

/// Pure-Rust weighted stream stripe planner with automatic path degradation & failover.
///
/// Given a list of OS interfaces and optional live per-IP telemetry `(ip, rtt_ms, loss_ratio, bw_gbps)`,
/// computes inverse-RTT + bandwidth stripe weights across all healthy physical NICs and allocates
/// `total_streams` parallel QUIC data streams across them.
pub fn compute_multipath_stripe_plan(
    interfaces: &[LocalIpv4Interface],
    live_probes: &[(Ipv4Addr, f64, f64, Option<f64>)],
    total_streams: u32,
) -> MultipathStripePlan {
    let streams_budget = total_streams.clamp(1, 32);
    let mut candidates: Vec<MultipathNicCandidate> = Vec::new();
    let mut scores: Vec<f64> = Vec::new();

    for iface in interfaces {
        if iface.ip.is_loopback() || iface.ip.is_unspecified() {
            continue;
        }
        let medium = classify_multipath_medium(iface);
        let probe = live_probes.iter().find(|(ip, _, _, _)| *ip == iface.ip);
        let (measured_rtt, loss_ratio, measured_bw) = match probe {
            Some((_, rtt, loss, bw)) => (Some(*rtt), loss.clamp(0.0, 1.0), *bw),
            None => (None, 0.0, None),
        };

        let health = if medium == MultipathMedium::VirtualOrVpn {
            PathHealthState::ExcludedVpnOrVirtual
        } else if loss_ratio >= 0.08 {
            PathHealthState::FailedOver
        } else if loss_ratio >= 0.02 || measured_rtt.is_some_and(|r| r > medium.nominal_rtt_ms() * 6.0 && r > 25.0) {
            PathHealthState::Degraded
        } else {
            PathHealthState::Active
        };

        let eff_bw = measured_bw
            .filter(|b| b.is_finite() && *b > 0.0)
            .unwrap_or_else(|| medium.nominal_capacity_gbps());
        let eff_rtt = measured_rtt
            .filter(|r| r.is_finite() && *r > 0.01)
            .unwrap_or_else(|| medium.nominal_rtt_ms());

        let score = match health {
            PathHealthState::Active => {
                // Favor high-bandwidth, low-RTT physical links; keep Tailscale as standby if LAN exists.
                let overlay_damp = if medium == MultipathMedium::TailscaleOverlay {
                    0.15
                } else {
                    1.0
                };
                (eff_bw / (1.0 + eff_rtt * 0.25)) * (1.0 - loss_ratio) * overlay_damp
            }
            PathHealthState::Degraded => {
                (eff_bw / (1.0 + eff_rtt * 0.5)) * (1.0 - loss_ratio) * 0.20
            }
            PathHealthState::FailedOver | PathHealthState::ExcludedVpnOrVirtual => 0.0,
        };

        scores.push(score);
        candidates.push(MultipathNicCandidate {
            ip: iface.ip.to_string(),
            adapter_name: iface.adapter_name.clone(),
            medium,
            health,
            measured_rtt_ms: measured_rtt.map(|r| (r * 100.0).round() / 100.0),
            packet_loss_ratio: (loss_ratio * 10_000.0).round() / 10_000.0,
            measured_bandwidth_gbps: measured_bw.map(|b| (b * 100.0).round() / 100.0),
            stripe_weight_pct: 0.0,
            recommended_streams: 0,
        });
    }

    let total_score: f64 = scores.iter().sum();
    let mut active_paths = 0usize;
    let mut agg_gbps = 0.0f64;

    if total_score > 0.0 {
        let mut assigned_streams = 0u32;
        let mut best_idx = 0usize;
        let mut best_score = -1.0f64;

        for (i, cand) in candidates.iter_mut().enumerate() {
            let s = scores[i];
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
            if s > 0.0 {
                let frac = s / total_score;
                cand.stripe_weight_pct = (frac * 100.0 * 10.0).round() / 10.0;
                let st = ((frac * (streams_budget as f64)).round() as u32).max(1);
                cand.recommended_streams = st;
                assigned_streams = assigned_streams.saturating_add(st);
                if matches!(cand.health, PathHealthState::Active | PathHealthState::Degraded) {
                    active_paths += 1;
                    let bw = cand
                        .measured_bandwidth_gbps
                        .unwrap_or_else(|| cand.medium.nominal_capacity_gbps());
                    agg_gbps += bw;
                }
            }
        }
        // Normalize stream total to exact `streams_budget` when rounding overshoots.
        if assigned_streams > streams_budget {
            let mut excess = assigned_streams - streams_budget;
            for cand in candidates.iter_mut().rev() {
                while excess > 0 && cand.recommended_streams > 1 {
                    cand.recommended_streams -= 1;
                    excess -= 1;
                }
            }
        } else if assigned_streams < streams_budget && !candidates.is_empty() {
            candidates[best_idx].recommended_streams += streams_budget - assigned_streams;
        }
    }

    // Sort highest-weight paths first for deterministic operator & UI display.
    candidates.sort_by(|a, b| {
        b.stripe_weight_pct
            .partial_cmp(&a.stripe_weight_pct)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.ip.cmp(&b.ip))
    });

    let primary_path_ip = candidates
        .iter()
        .find(|c| c.stripe_weight_pct > 0.0)
        .map(|c| c.ip.clone());
    let multipath_capable = active_paths >= 2;
    let rationale = if multipath_capable {
        format!(
            "Multi-NIC QUIC striping ready across {active_paths} healthy path(s) (~{:.2} Gbps aggregate) with automatic loss/RTT failover.",
            agg_gbps
        )
    } else if active_paths == 1 {
        format!(
            "Single healthy QUIC path active ({}); connect a second Ethernet, USB-2.5GbE, or Thunderbolt Bridge link to unlock multi-NIC striping.",
            primary_path_ip.as_deref().unwrap_or("unknown")
        )
    } else {
        "No healthy non-loopback network paths currently active.".to_string()
    };

    MultipathStripePlan {
        total_discovered_interfaces: candidates.len(),
        active_stripe_paths: active_paths,
        multipath_capable,
        total_estimated_aggregate_gbps: (agg_gbps * 100.0).round() / 100.0,
        primary_path_ip,
        paths: candidates,
        rationale,
    }
}

/// Discovers live OS interfaces and builds the current host's multi-NIC QUIC stripe plan.
pub fn discover_live_multipath_plan(
    live_probes: &[(Ipv4Addr, f64, f64, Option<f64>)],
    total_streams: u32,
) -> MultipathStripePlan {
    let ifaces = discover_local_ipv4_interfaces();
    compute_multipath_stripe_plan(&ifaces, live_probes, total_streams)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipath_weights_dual_physical_nics_excludes_vpn_and_fails_over_on_loss() {
        let ifaces = vec![
            LocalIpv4Interface {
                ip: Ipv4Addr::new(192, 168, 1, 10),
                adapter_name: "Ethernet adapter Ethernet".into(),
                is_virtual_or_vpn: false,
            },
            LocalIpv4Interface {
                ip: Ipv4Addr::new(169, 254, 42, 7),
                adapter_name: "Ethernet adapter USB 2.5GbE".into(),
                is_virtual_or_vpn: false,
            },
            LocalIpv4Interface {
                ip: Ipv4Addr::new(10, 2, 0, 2),
                adapter_name: "Unknown adapter ProtonVPN".into(),
                is_virtual_or_vpn: true,
            },
        ];

        // Healthy dual-NIC case: both physical NICs receive streams, VPN excluded.
        let healthy_probes = vec![
            (Ipv4Addr::new(192, 168, 1, 10), 0.4, 0.0, Some(1.0)),
            (Ipv4Addr::new(169, 254, 42, 7), 0.35, 0.0, Some(2.5)),
        ];
        let plan = compute_multipath_stripe_plan(&ifaces, &healthy_probes, 8);
        assert!(plan.multipath_capable);
        assert_eq!(plan.active_stripe_paths, 2);
        assert_eq!(plan.primary_path_ip.as_deref(), Some("169.254.42.7"));
        let vpn = plan.paths.iter().find(|p| p.ip == "10.2.0.2").unwrap();
        assert_eq!(vpn.health, PathHealthState::ExcludedVpnOrVirtual);
        assert_eq!(vpn.recommended_streams, 0);

        // Failover case: 2.5GbE link suffers 12% packet loss -> automatically failed over to Ethernet!
        let degraded_probes = vec![
            (Ipv4Addr::new(192, 168, 1, 10), 0.4, 0.0, Some(1.0)),
            (Ipv4Addr::new(169, 254, 42, 7), 0.35, 0.12, Some(2.5)),
        ];
        let failover = compute_multipath_stripe_plan(&ifaces, &degraded_probes, 8);
        assert!(!failover.multipath_capable);
        assert_eq!(failover.active_stripe_paths, 1);
        assert_eq!(failover.primary_path_ip.as_deref(), Some("192.168.1.10"));
        let failed = failover.paths.iter().find(|p| p.ip == "169.254.42.7").unwrap();
        assert_eq!(failed.health, PathHealthState::FailedOver);
        assert_eq!(failed.recommended_streams, 0);
    }
}
