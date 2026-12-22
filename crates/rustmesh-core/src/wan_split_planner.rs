//! Traffic-Aware Heterogeneous LAN + WAN Cooperative Split Planner (`wan_split_planner.rs`).
//!
//! File-backed requests use model geometry and discrete engine boundaries.
//! Size-only requests provide a preliminary estimate for the model browser.

pub(crate) mod gguf;
#[cfg(test)]
mod model_tests;
mod profile;
mod search;
pub use profile::{
    cpu_budget_mib, inspect_moe_geometry, plan_cpu_placement, plan_model_split,
    plan_model_split_with_bounds, CpuPlacement, LayoutSummary, MoeGeometry, SplitGoal,
    SplitMemoryBounds, SplitWorkload,
};

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use serde::{Deserialize, Serialize};

/// Maximum fraction of a node's reported safe VRAM that the planner may assign (`90%`),
/// preserving 10% headroom for unmodelled allocations. Runtime allocation can still fail.
pub const SAFE_VRAM_UTILIZATION_RATIO: f64 = 0.90;

/// Minimum free memory left by the managed process supervisor across the
/// selected pool. A single GPU must supply the entire margin itself.
pub const WORKER_VRAM_MARGIN_MIB: u64 = 1_024;

pub fn stage_budget_gib(safe_gib: f64, single_device: bool) -> f64 {
    let budget = safe_gib * SAFE_VRAM_UTILIZATION_RATIO;
    if single_device {
        let free_mib = (safe_gib * 1024.0).floor() as u64;
        budget.min(free_mib.saturating_sub(WORKER_VRAM_MARGIN_MIB) as f64 / 1024.0)
    } else {
        budget
    }
}

/// Minimum safe VRAM (GiB) required for a node to be eligible for layer placement.
pub const MIN_ELIGIBLE_SAFE_VRAM_GIB: f64 = 0.5;

/// RTT threshold (ms) at or above which a non-hub peer is classified as WAN.
pub const WAN_RTT_THRESHOLD_MS: f64 = 15.0;

/// RTT threshold (ms) below which a wired non-hub peer is classified as direct LAN.
pub const DIRECT_LAN_RTT_THRESHOLD_MS: f64 = 1.5;

/// Weight damping factor applied to WAN peers when the selected pool has surplus safe VRAM,
/// allowing fast local GPUs to carry the heavier share while keeping WAN peers active.
pub const WAN_SURPLUS_WEIGHT_DAMPING: f64 = 0.70;

/// Minimum non-zero layer assignment floor (GiB) for selected WAN peers when bounded by
/// node safe VRAM cap and fair share.
pub const MIN_WAN_STAGE_ASSIGNMENT_GIB: f64 = 1.2;

/// Composite score weights summing to `1.00`.
const WEIGHT_VRAM: f64 = 0.30;
const WEIGHT_BANDWIDTH: f64 = 0.28;
const WEIGHT_COMPUTE: f64 = 0.15;
const WEIGHT_NETWORK_LOCALITY: f64 = 0.17;
const WEIGHT_HEALTH_THERMAL: f64 = 0.10;

/// Policy governing whether WAN peers may participate in cooperative model splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitPolicy {
    /// Prefer local and LAN for the automatic goal. Explicit workload goals
    /// may use any eligible peer unless the caller requires LAN-only.
    #[default]
    AutoTrafficAware,
    /// Strictly exclude WAN peers; use local Hub and LAN peers only.
    LanOnly,
    /// Explicitly include Hub + eligible LAN + eligible WAN peers for full-fleet pooling
    /// or WAN+LAN validation even when a smaller model would fit locally.
    IncludeWanPool,
}

impl SplitPolicy {
    #[inline]
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "lan_only" | "lan" | "local_only" | "local_lan" => Self::LanOnly,
            "include_wan_pool" | "include_wan" | "wan_pool" | "wan" | "full_fleet" | "all_peers" => {
                Self::IncludeWanPool
            }
            _ => Self::AutoTrafficAware,
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AutoTrafficAware => "auto_traffic_aware",
            Self::LanOnly => "lan_only",
            Self::IncludeWanPool => "include_wan_pool",
        }
    }
}

/// Last fresh bulk QUIC activity in bits/s as seen from the hub. This is
/// attained wire traffic (including overhead), not a capacity measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct QuicRates {
    pub tx_bps: Option<u64>,
    pub rx_bps: Option<u64>,
}

impl QuicRates {
    /// Use an observed bulk window as a conservative scheduling input. Do
    /// not treat the receive direction as evidence about the transmit path.
    pub fn directional_gbps(self, nominal: f64) -> (f64, f64) {
        let ceiling = sanitize_non_neg(nominal);
        let rate = |sample: Option<u64>| match sample {
            Some(bps) if bps > 0 => {
                let observed = bps as f64 / 1e9;
                if ceiling > 0.0 { observed.min(ceiling) } else { observed }
            }
            _ => ceiling,
        };
        (rate(self.tx_bps), rate(self.rx_bps))
    }
}

/// Live telemetry and network state for a single candidate node in the fleet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeSplitCandidate {
    pub node_id: String,
    pub display_name: String,
    pub is_hub: bool,
    pub os_family: String,
    pub gpu_model: String,
    pub remote_addr: String,
    pub connection_route: String,
    pub rpc_endpoint: Option<String>,
    pub safe_vram_gib: f64,
    pub total_vram_gib: f64,
    pub mem_bandwidth_gbps: f64,
    pub fp16_tflops: f64,
    pub rtt_ms: f64,
    pub link_bandwidth_gbps: f64,
    #[serde(default)]
    pub quic_rates: QuicRates,
    pub packet_loss_ratio: Option<f64>,
    pub gpu_temp_c: u32,
    pub gpu_util_pct: u32,
    pub active_requests: u32,
    pub healthy: bool,
    pub stale: bool,
    pub has_tunnel_error: bool,
}

/// Fleet-normalized multi-factor suitability score and eligibility assessment for a candidate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeSplitScore {
    pub node_id: String,
    pub display_name: String,
    pub locality_group: String,
    pub is_wan: bool,
    pub composite_score: f64,
    pub vram_score: f64,
    pub bandwidth_score: f64,
    pub compute_score: f64,
    pub network_locality_score: f64,
    pub health_thermal_score: f64,
    pub eligible: bool,
    pub exclusion_reason: Option<String>,
}

/// One ordered pipeline stage in the planned `llama-server --rpc` + `--tensor-split` layout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedSplitStage {
    pub stage_index: usize,
    pub node_id: String,
    pub display_name: String,
    pub locality_group: String,
    pub is_hub: bool,
    pub is_wan: bool,
    pub rpc_endpoint: Option<String>,
    pub assigned_gib: f64,
    pub tensor_split_weight: f64,
    pub share_pct: f64,
    pub composite_score: f64,
    pub rtt_ms: f64,
    pub mem_bandwidth_gbps: f64,
}

/// DSD / Parallax WAN latency amortization and cold-transfer configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WanAmortizationSpec {
    pub active: bool,
    pub wan_peer_count: usize,
    pub cross_wan_cuts: usize,
    pub max_wan_rtt_ms: f64,
    pub recommended_draft_max: u32,
    pub recommended_parallel_slots: u32,
    pub recommended_batch_size: u32,
    pub recommended_ubatch_size: u32,
    pub recommended_kv_quant: String,
    pub adaptive_load_timeout_secs: u64,
    pub strategy_summary: String,
}

/// Cooperative placement, resource estimates and WAN recommendations.
/// Legacy speed fields remain readable but are omitted without measured rates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrafficAwareSplitPlan {
    /// None for a preliminary capacity estimate or unreadable model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<LayoutSummary>,
    pub ok: bool,
    pub policy: SplitPolicy,
    pub model_total_gib: f64,
    pub kv_and_graph_overhead_gib: f64,
    pub required_vram_gib: f64,
    pub pooled_selected_vram_gib: f64,
    pub fits_in_selected_vram: bool,
    pub host_ram_spill_gib: f64,
    pub uses_wan_peers: bool,
    pub rpc_peers_ordered: Vec<String>,
    pub rpc_first_tensor_split: String,
    pub stages: Vec<PlannedSplitStage>,
    pub all_node_scores: Vec<NodeSplitScore>,
    pub wan_amortization: WanAmortizationSpec,
    #[serde(default, skip_serializing_if = "unavailable")]
    pub predicted_single_raw_tok_s: f64,
    #[serde(default, skip_serializing_if = "unavailable")]
    pub predicted_single_spec_tok_s: f64,
    #[serde(default, skip_serializing_if = "unavailable")]
    pub predicted_batched_4x_tok_s: f64,
    #[serde(default, skip_serializing_if = "unavailable")]
    pub predicted_prefill_tok_s: f64,
    pub rationale: String,
}

fn unavailable(value: &f64) -> bool {
    *value <= 0.0
}

#[inline]
fn sanitize_non_neg(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

#[inline]
fn round1(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 10.0).round() / 10.0
}

#[inline]
fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 100.0).round() / 100.0
}

#[inline]
fn floor2(v: f64) -> f64 {
    if !v.is_finite() || v <= 0.0 {
        return 0.0;
    }
    (v * 100.0).floor() / 100.0
}

#[inline]
fn clean_rpc_endpoint(raw: &Option<String>) -> Option<String> {
    raw.as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Extracts an IPv4 `/24` subnet string (`"<a.b.c.0/24>"`) from a peer `remote_addr`
/// (accepting `ip:port`, bare `ip`, bracketed IPv4-mapped IPv6 `[::ffff:a.b.c.d]:port`,
/// or `scheme://ip:port/path`). Returns `None` for loopback, unspecified, or non-IPv4 inputs.
pub fn extract_ipv4_slash24_prefix(remote_addr: &str) -> Option<String> {
    let mut trimmed = remote_addr.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((_, after_scheme)) = trimmed.split_once("://") {
        trimmed = after_scheme;
    }
    if let Some((before_path, _)) = trimmed.split_once('/') {
        trimmed = before_path;
    }

    let ip: IpAddr = if let Ok(sa) = trimmed.parse::<SocketAddr>() {
        sa.ip()
    } else if let Ok(addr) = trimmed.parse::<IpAddr>() {
        addr
    } else if let Some(stripped) = trimmed.strip_prefix('[') {
        let host = stripped.split(']').next().unwrap_or(stripped);
        host.parse::<IpAddr>().ok()?
    } else if let Some((host, _port)) = trimmed.rsplit_once(':') {
        host.parse::<IpAddr>().ok()?
    } else {
        return None;
    };

    let v4: Ipv4Addr = match ip {
        IpAddr::V4(v4) => v4,
        IpAddr::V6(v6) => match v6.segments() {
            [0, 0, 0, 0, 0, 0xffff, hi, lo] => Ipv4Addr::new(
                (hi >> 8) as u8,
                (hi & 0xff) as u8,
                (lo >> 8) as u8,
                (lo & 0xff) as u8,
            ),
            _ => return None,
        },
    };
    if v4.is_loopback() || v4.is_unspecified() {
        return None;
    }
    let [a, b, c, _] = v4.octets();
    Some(format!("{a}.{b}.{c}.0/24"))
}

/// Returns `true` when a non-hub candidate traverses a WAN or overlay route (`rtt_ms >= 15.0`
/// or WAN / Tailscale / relay connection route label).
pub fn is_wan_candidate(candidate: &NodeSplitCandidate) -> bool {
    !candidate.is_hub && is_wan_link(&candidate.connection_route, candidate.rtt_ms)
}

pub fn is_known_local_route(route: &str) -> bool {
    let route = route.trim().to_ascii_lowercase();
    ["direct_ethernet", "direct_lan", "home_lan", "wired_lan", "thunderbolt", "rdma"]
        .iter()
        .any(|label| route.contains(label))
}

/// An explicit overlay route is authoritative even when latency is unavailable.
pub fn is_wan_link(route: &str, rtt_ms: f64) -> bool {
    let rtt = sanitize_non_neg(rtt_ms);
    if rtt >= WAN_RTT_THRESHOLD_MS {
        return true;
    }
    let route = route.trim().to_ascii_lowercase();
    route.contains("wan")
        || route.contains("tailscale")
        || route.contains("relay")
        || route.contains("derp")
        || route.contains("internet")
        || route.contains("public")
        || route.contains("remote")
        || route.contains("cloud")
}

/// Classifies a candidate into its HexGen / Helix network locality group and WAN flag:
/// - Hub -> `("local_hub", false)`
/// - Direct Ethernet / RDMA / Thunderbolt or `rtt_ms < 1.5` (non-WAN) -> `("direct_lan", false)`
/// - Home LAN or `rtt_ms < 15.0` (non-WAN) -> `("home_lan", false)`
/// - WAN (`rtt_ms >= 15.0` or WAN/Tailscale route) -> `("wan_cluster:<a.b.c.0/24>", true)` or
///   `("wan_remote", true)` when no routable IPv4 prefix is present.
pub fn classify_locality_group(candidate: &NodeSplitCandidate) -> (String, bool) {
    if candidate.is_hub {
        return ("local_hub".to_string(), false);
    }
    if is_wan_candidate(candidate) {
        if let Some(prefix) = extract_ipv4_slash24_prefix(&candidate.remote_addr) {
            return (format!("wan_cluster:{prefix}"), true);
        }
        return ("wan_remote".to_string(), true);
    }
    let route = candidate.connection_route.trim().to_ascii_lowercase();
    let rtt = sanitize_non_neg(candidate.rtt_ms);
    if route.contains("direct_ethernet")
        || route.contains("direct_lan")
        || route.contains("thunderbolt")
        || route.contains("rdma")
        || (rtt > 0.0 && rtt < DIRECT_LAN_RTT_THRESHOLD_MS)
    {
        ("direct_lan".to_string(), false)
    } else {
        ("home_lan".to_string(), false)
    }
}

/// Evaluates eligibility for a candidate, returning `Ok(())` or a plain-English exclusion reason.
fn check_candidate_eligibility(candidate: &NodeSplitCandidate) -> Result<(), String> {
    let mut reasons: Vec<&'static str> = Vec::new();
    if !candidate.healthy {
        reasons.push("node unhealthy");
    }
    if candidate.stale {
        reasons.push("heartbeat stale");
    }
    if !candidate.is_hub && sanitize_non_neg(candidate.rtt_ms) == 0.0
        && !is_wan_candidate(candidate) && !is_known_local_route(&candidate.connection_route)
    {
        reasons.push("link route and RTT unavailable");
    }
    if candidate.has_tunnel_error {
        reasons.push("RPC tunnel error");
    }
    if sanitize_non_neg(candidate.safe_vram_gib) < MIN_ELIGIBLE_SAFE_VRAM_GIB {
        reasons.push("safe VRAM below 0.50 GiB minimum");
    }
    if !candidate.is_hub && clean_rpc_endpoint(&candidate.rpc_endpoint).is_none() {
        reasons.push("missing RPC tunnel endpoint");
    }
    if reasons.is_empty() {
        Ok(())
    } else {
        Err(reasons.join("; "))
    }
}

/// Scores every candidate node dynamically against the live fleet maxima (zero hardcoded GPU
/// constants). Returned scores are sorted deterministically with eligible nodes first, then
/// `composite_score` descending.
pub fn score_split_candidates(candidates: &[NodeSplitCandidate]) -> Vec<NodeSplitScore> {
    if candidates.is_empty() {
        return Vec::new();
    }

    let eligibilities: Vec<Result<(), String>> = candidates
        .iter()
        .map(check_candidate_eligibility)
        .collect();

    let any_eligible = eligibilities.iter().any(Result::is_ok);

    let mut fleet_max_vram: f64 = 0.0;
    let mut fleet_max_bw: f64 = 0.0;
    let mut fleet_max_tflops: f64 = 0.0;

    for (cand, elig) in candidates.iter().zip(eligibilities.iter()) {
        if any_eligible && elig.is_err() {
            continue;
        }
        fleet_max_vram = fleet_max_vram.max(sanitize_non_neg(cand.safe_vram_gib));
        fleet_max_bw = fleet_max_bw.max(sanitize_non_neg(cand.mem_bandwidth_gbps));
        fleet_max_tflops = fleet_max_tflops.max(sanitize_non_neg(cand.fp16_tflops));
    }

    let vram_denom = fleet_max_vram.max(1e-6);
    let bw_denom = fleet_max_bw.max(1e-6);

    let mut scored: Vec<(NodeSplitScore, f64)> = candidates
        .iter()
        .zip(eligibilities)
        .map(|(cand, elig)| {
            let (locality_group, is_wan) = classify_locality_group(cand);
            let safe_vram = sanitize_non_neg(cand.safe_vram_gib);
            let mem_bw = sanitize_non_neg(cand.mem_bandwidth_gbps);
            let tflops = sanitize_non_neg(cand.fp16_tflops);
            let rtt_ms = sanitize_non_neg(cand.rtt_ms);
            let (tx, rx) = cand.quic_rates.directional_gbps(cand.link_bandwidth_gbps);
            let link_gbps = tx.min(rx);
            let loss = sanitize_non_neg(cand.packet_loss_ratio.unwrap_or_default()).clamp(0.0, 0.5);

            let vram_score = ((safe_vram / vram_denom).clamp(0.0, 1.0)) * 100.0;
            let bandwidth_score = ((mem_bw / bw_denom).clamp(0.0, 1.0)) * 100.0;
            let compute_score = if fleet_max_tflops > 1e-6 {
                ((tflops / fleet_max_tflops).clamp(0.0, 1.0)) * 100.0
            } else {
                50.0
            };

            let network_locality_score = if cand.is_hub {
                100.0
            } else {
                let rtt_factor = 1.0 / (1.0 + (rtt_ms / 25.0).powf(1.2));
                let link_factor = (link_gbps.max(0.05) / 1.0).clamp(0.15, 1.25) / 1.25;
                let loss_penalty = 1.0 - loss;
                ((0.65 * rtt_factor + 0.35 * link_factor) * loss_penalty).clamp(0.0, 1.0) * 100.0
            };

            let thermal_factor = if cand.gpu_temp_c == 0 {
                // Sensor unavailable: neutral-high factor without fabricating 0C readings.
                0.95
            } else if cand.gpu_temp_c < 80 {
                1.0
            } else {
                (1.0 - ((cand.gpu_temp_c - 75) as f64 / 25.0)).clamp(0.15, 0.90)
            };
            let util_factor =
                (1.0 - (cand.gpu_util_pct.min(100) as f64 / 100.0) * 0.65).clamp(0.35, 1.0);
            let queue_factor = 1.0 / (1.0 + (cand.active_requests as f64) * 0.35);
            let health_thermal_score =
                (0.45 * thermal_factor + 0.35 * util_factor + 0.20 * queue_factor).clamp(0.0, 1.0)
                    * 100.0;

            let (eligible, exclusion_reason, composite_score) = match elig {
                Ok(()) => {
                    let comp = (WEIGHT_VRAM * vram_score
                        + WEIGHT_BANDWIDTH * bandwidth_score
                        + WEIGHT_COMPUTE * compute_score
                        + WEIGHT_NETWORK_LOCALITY * network_locality_score
                        + WEIGHT_HEALTH_THERMAL * health_thermal_score)
                        .clamp(0.0, 100.0);
                    (true, None, comp)
                }
                Err(reason) => (false, Some(reason), 0.0),
            };

            (
                NodeSplitScore {
                    node_id: cand.node_id.clone(),
                    display_name: cand.display_name.clone(),
                    locality_group,
                    is_wan,
                    composite_score: round2(composite_score),
                    vram_score: round2(vram_score),
                    bandwidth_score: round2(bandwidth_score),
                    compute_score: round2(compute_score),
                    network_locality_score: round2(network_locality_score),
                    health_thermal_score: round2(health_thermal_score),
                    eligible,
                    exclusion_reason,
                },
                safe_vram,
            )
        })
        .collect();

    scored.sort_by(|(a, a_vram), (b, b_vram)| {
        b.eligible
            .cmp(&a.eligible)
            .then_with(|| b.composite_score.total_cmp(&a.composite_score))
            .then_with(|| b_vram.total_cmp(a_vram))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    scored.into_iter().map(|(s, _)| s).collect()
}

/// Computes safe-VRAM-capped proportional GiB assignments for ordered stages.
///
/// Desired share is proportional to `mem_bandwidth_gbps.max(40.0)^0.65 * safe_vram_gib^0.35`,
/// damped by `0.70` for WAN peers when surplus VRAM headroom exists while preserving a
/// non-zero minimum layer floor (`>= 1.2 GiB`, bounded by node cap and fair share) for
/// selected WAN nodes. Iterative water-filling guarantees every node's assigned GiB is
/// strictly `<= safe_vram_gib * 0.90` so zero GPUs ever OOM.
pub fn compute_constrained_tensor_split(
    ordered_stages: &[(&NodeSplitCandidate, bool)],
    required_vram_gib: f64,
) -> Vec<f64> {
    let n = ordered_stages.len();
    if n == 0 {
        return Vec::new();
    }

    let req = sanitize_non_neg(required_vram_gib);
    let caps: Vec<f64> = ordered_stages
        .iter()
        .map(|(cand, _)| floor2(sanitize_non_neg(cand.safe_vram_gib) * SAFE_VRAM_UTILIZATION_RATIO))
        .collect();
    let total_cap: f64 = caps.iter().sum();

    if req <= 0.0 || total_cap <= 0.0 {
        return vec![0.0; n];
    }

    // Tight or overflowing pool: saturate every GPU strictly at its 90% safe VRAM cap.
    if req >= total_cap - 1e-6 {
        return caps;
    }

    let target_total = req;
    let has_surplus = total_cap > target_total;
    let fair_share = target_total / (n as f64);

    let desires: Vec<f64> = ordered_stages
        .iter()
        .map(|(cand, is_wan)| {
            let bw = sanitize_non_neg(cand.mem_bandwidth_gbps).max(40.0);
            let vram = sanitize_non_neg(cand.safe_vram_gib).max(MIN_ELIGIBLE_SAFE_VRAM_GIB);
            let mut desire = bw.powf(0.65) * vram.powf(0.35);
            if *is_wan && has_surplus {
                desire *= WAN_SURPLUS_WEIGHT_DAMPING;
            }
            desire.max(1e-6)
        })
        .collect();

    let floors: Vec<f64> = ordered_stages
        .iter()
        .enumerate()
        .map(|(idx, (_, is_wan))| {
            if *is_wan {
                MIN_WAN_STAGE_ASSIGNMENT_GIB.min(caps[idx]).min(fair_share)
            } else {
                0.0
            }
        })
        .collect();

    let mut locked: Vec<Option<f64>> = vec![None; n];
    let mut assigned = vec![0.0; n];

    for _ in 0..(n + 2) {
        let locked_sum: f64 = locked.iter().filter_map(|v| *v).sum();
        let remaining = (target_total - locked_sum).max(0.0);
        let free_desire_sum: f64 = desires
            .iter()
            .enumerate()
            .filter(|(i, _)| locked[*i].is_none())
            .map(|(_, &d)| d)
            .sum();

        if free_desire_sum <= 1e-12 || remaining <= 1e-12 {
            for (slot, lock_val) in assigned.iter_mut().zip(locked.iter()) {
                *slot = lock_val.unwrap_or(0.0);
            }
            break;
        }

        let mut upper_violators: Vec<usize> = Vec::new();
        let mut lower_violators: Vec<usize> = Vec::new();
        for i in 0..n {
            if let Some(v) = locked[i] {
                assigned[i] = v;
            } else {
                let provisional = remaining * (desires[i] / free_desire_sum);
                assigned[i] = provisional;
                if provisional > caps[i] + 1e-9 {
                    upper_violators.push(i);
                } else if provisional < floors[i] - 1e-9 {
                    lower_violators.push(i);
                }
            }
        }

        if !upper_violators.is_empty() {
            // Lock cap violators first: redistributing excess lifts remaining nodes naturally.
            for idx in upper_violators {
                locked[idx] = Some(caps[idx]);
                assigned[idx] = caps[idx];
            }
        } else if !lower_violators.is_empty() {
            for idx in lower_violators {
                locked[idx] = Some(floors[idx]);
                assigned[idx] = floors[idx];
            }
        } else {
            break;
        }
    }

    // Round cleanly to 2 decimals while strictly never exceeding any node's 90% safe cap.
    for (slot, &cap) in assigned.iter_mut().zip(caps.iter()) {
        *slot = round2(*slot).min(cap).max(0.0);
    }
    assigned
}

/// Counts cross-WAN locality cluster transitions across ordered stages.
///
/// Co-located WAN nodes sharing the same `wan_cluster:<a.b.c.0/24>` group placed contiguously
/// count as a single cross-WAN cluster transition (`cross_wan_cuts == 1`), whereas distinct
/// WAN clusters or non-contiguous fragmentation increment the cut count.
fn count_cross_wan_cuts(stages: &[PlannedSplitStage]) -> usize {
    if stages.is_empty() {
        return 0;
    }
    let has_non_wan = stages.iter().any(|s| !s.is_wan);
    let mut cuts = 0usize;
    if stages[0].is_wan && has_non_wan {
        cuts += 1;
    }
    for pair in stages.windows(2) {
        let prev = &pair[0];
        let next = &pair[1];
        if next.is_wan && next.locality_group != prev.locality_group {
            cuts += 1;
        }
    }
    cuts
}

/// Convenience helper to estimate KV cache + compute graph overhead in GiB when a caller
/// only knows model footprint, context window, parallel slots, and KV quantization bits.
pub fn estimate_kv_and_graph_overhead_gib(
    model_total_gib: f64,
    context_tokens: u32,
    parallel_slots: u32,
    kv_bits: u32,
) -> f64 {
    let model_gib = sanitize_non_neg(model_total_gib);
    let ctx = context_tokens.clamp(1_024, 4_194_304) as f64;
    let slots = parallel_slots.clamp(1, 32) as f64;
    let bits = kv_bits.clamp(4, 16) as f64;

    // In llama-server, `--ctx-size` is the total unified KV buffer shared across `--parallel`
    // slots (each additional slot adds modest batch/attention scratch, not a full KV duplicate).
    let kv_bytes_per_tok_per_gib = 8_192.0 * (bits / 8.0);
    let kv_gib = (model_gib.max(1.0) * kv_bytes_per_tok_per_gib * ctx) / 1_073_741_824.0;
    let slot_scratch_gib = ((slots - 1.0).max(0.0)) * 0.12;
    let graph_and_scratch_gib = (0.45 + model_gib * 0.045 + slot_scratch_gib).clamp(0.5, 4.8);
    round2((kv_gib + graph_and_scratch_gib).max(0.5))
}

#[derive(Clone, Copy)]
struct ScoredEntry<'a> {
    candidate: &'a NodeSplitCandidate,
    score: &'a NodeSplitScore,
}

impl<'a> ScoredEntry<'a> {
    #[inline]
    fn usable_vram_gib(&self) -> f64 {
        sanitize_non_neg(self.candidate.safe_vram_gib) * SAFE_VRAM_UTILIZATION_RATIO
    }
}

/// Builds a complete traffic-aware cooperative LAN + WAN split plan for the given fleet,
/// model size, KV/graph overhead, and split policy.
pub fn plan_traffic_aware_split(
    candidates: &[NodeSplitCandidate],
    model_total_gib: f64,
    kv_and_graph_overhead_gib: f64,
    policy: SplitPolicy,
) -> TrafficAwareSplitPlan {
    let model_gib = round2(sanitize_non_neg(model_total_gib));
    let overhead_gib = round2(sanitize_non_neg(kv_and_graph_overhead_gib));
    let required_vram_gib = round2(model_gib + overhead_gib);

    let all_node_scores = score_split_candidates(candidates);
    if model_gib <= 0.0 {
        let mut empty = build_empty_plan(policy, model_gib, 0.0, 0.0, all_node_scores);
        empty.rationale = "A verified model size is required for a placement estimate.".into();
        return empty;
    }

    let candidate_by_id: BTreeMap<&str, &NodeSplitCandidate> = candidates
        .iter()
        .map(|c| (c.node_id.as_str(), c))
        .collect();

    let mut hub_entries: Vec<ScoredEntry<'_>> = Vec::new();
    let mut lan_entries: Vec<ScoredEntry<'_>> = Vec::new();
    let mut wan_entries: Vec<ScoredEntry<'_>> = Vec::new();

    for score in &all_node_scores {
        if !score.eligible {
            continue;
        }
        let Some(&cand) = candidate_by_id.get(score.node_id.as_str()) else {
            continue;
        };
        let entry = ScoredEntry {
            candidate: cand,
            score,
        };
        if cand.is_hub {
            hub_entries.push(entry);
        } else if score.is_wan {
            wan_entries.push(entry);
        } else {
            lan_entries.push(entry);
        }
    }

    // Group WAN candidates by locality_group and rank clusters by aggregate composite score.
    let ranked_wan_clusters = rank_wan_clusters(&wan_entries);

    // 1. Subset selection under the requested policy.
    let mut selected: Vec<ScoredEntry<'_>> = Vec::new();
    match policy {
        SplitPolicy::LanOnly => {
            let mut acc_usable = 0.0;
            for entry in &hub_entries {
                selected.push(*entry);
                acc_usable += entry.usable_vram_gib();
            }
            if acc_usable + 1e-6 < required_vram_gib {
                for entry in &lan_entries {
                    selected.push(*entry);
                    acc_usable += entry.usable_vram_gib();
                    if acc_usable + 1e-6 >= required_vram_gib {
                        break;
                    }
                }
            }
        }
        SplitPolicy::AutoTrafficAware => {
            let local_lan_usable: f64 = hub_entries
                .iter()
                .chain(lan_entries.iter())
                .map(ScoredEntry::usable_vram_gib)
                .sum();

            if local_lan_usable + 1e-6 >= required_vram_gib {
                // Minimal highest-scoring Local + LAN subset that safely fits with >= 10% margin.
                let mut acc_usable = 0.0;
                for entry in &hub_entries {
                    selected.push(*entry);
                    acc_usable += entry.usable_vram_gib();
                }
                if acc_usable + 1e-6 < required_vram_gib {
                    for entry in &lan_entries {
                        selected.push(*entry);
                        acc_usable += entry.usable_vram_gib();
                        if acc_usable + 1e-6 >= required_vram_gib {
                            break;
                        }
                    }
                }
            } else {
                // Local + LAN cannot fit: include all eligible Hub + LAN, then expand into
                // highest-scoring WAN locality clusters first until model fits or fleet exhausted.
                let mut acc_usable = 0.0;
                for entry in hub_entries.iter().chain(lan_entries.iter()) {
                    selected.push(*entry);
                    acc_usable += entry.usable_vram_gib();
                }
                'wan_expand: for (_group_name, group_members) in &ranked_wan_clusters {
                    for entry in group_members {
                        selected.push(*entry);
                        acc_usable += entry.usable_vram_gib();
                        if acc_usable + 1e-6 >= required_vram_gib {
                            break 'wan_expand;
                        }
                    }
                }
            }
        }
        SplitPolicy::IncludeWanPool => {
            // Explicitly pool Hub + all eligible LAN + all eligible WAN peers (grouped by cluster).
            selected.extend(hub_entries.iter().copied());
            selected.extend(lan_entries.iter().copied());
            for (_group_name, group_members) in &ranked_wan_clusters {
                selected.extend(group_members.iter().copied());
            }
        }
    }

    if selected.is_empty() {
        return build_empty_plan(
            policy,
            model_gib,
            overhead_gib,
            required_vram_gib,
            all_node_scores,
        );
    }

    // 2. Contiguous locality ordering (HexGen / Helix cut-edge minimization):
    //    [direct_lan (BW desc)] -> [home_lan (BW desc)] ->
    //    [wan_cluster groups (group aggregate score desc, within group BW desc)] ->
    //    [local_hub LAST to match `llama-server --rpc` + `--tensor-split`].
    let ordered_entries = order_stages_contiguously(selected);

    // 3. Safe-VRAM-capped proportional weights via water-filling.
    let stage_inputs: Vec<(&NodeSplitCandidate, bool)> = ordered_entries
        .iter()
        .map(|e| (e.candidate, e.score.is_wan))
        .collect();
    let assigned_gibs = compute_constrained_tensor_split(&stage_inputs, required_vram_gib);

    let total_assigned_gib: f64 = assigned_gibs.iter().sum();
    let pooled_selected_vram_gib = round2(
        ordered_entries
            .iter()
            .map(|e| sanitize_non_neg(e.candidate.safe_vram_gib))
            .sum(),
    );
    let effective_safe_budget_gib: f64 = ordered_entries
        .iter()
        .map(|e| floor2(sanitize_non_neg(e.candidate.safe_vram_gib) * SAFE_VRAM_UTILIZATION_RATIO))
        .sum();
    let fits_in_selected_vram = effective_safe_budget_gib + 1e-6 >= required_vram_gib;
    let host_ram_spill_gib = if fits_in_selected_vram {
        0.0
    } else {
        round2((required_vram_gib - effective_safe_budget_gib).max(0.0))
    };

    let mut stages: Vec<PlannedSplitStage> = Vec::with_capacity(ordered_entries.len());
    let mut rpc_peers_ordered: Vec<String> = Vec::new();
    let mut split_weight_tokens: Vec<String> = Vec::with_capacity(ordered_entries.len());

    for (idx, (entry, &assigned_gib)) in ordered_entries
        .iter()
        .zip(assigned_gibs.iter())
        .enumerate()
    {
        let weight = if assigned_gib > 0.0 {
            round1(assigned_gib).max(0.1)
        } else {
            0.0
        };
        let share_pct = if total_assigned_gib > 1e-9 {
            round1((assigned_gib / total_assigned_gib) * 100.0)
        } else {
            0.0
        };
        let rpc_ep = if entry.candidate.is_hub {
            None
        } else {
            clean_rpc_endpoint(&entry.candidate.rpc_endpoint)
        };
        if let Some(ref ep) = rpc_ep {
            rpc_peers_ordered.push(ep.clone());
        }
        split_weight_tokens.push(format!("{weight:.1}"));

        stages.push(PlannedSplitStage {
            stage_index: idx,
            node_id: entry.candidate.node_id.clone(),
            display_name: entry.candidate.display_name.clone(),
            locality_group: entry.score.locality_group.clone(),
            is_hub: entry.candidate.is_hub,
            is_wan: entry.score.is_wan,
            rpc_endpoint: rpc_ep,
            assigned_gib,
            tensor_split_weight: weight,
            share_pct,
            composite_score: entry.score.composite_score,
            rtt_ms: round2(sanitize_non_neg(entry.candidate.rtt_ms)),
            mem_bandwidth_gbps: round1(sanitize_non_neg(entry.candidate.mem_bandwidth_gbps)),
        });
    }

    let rpc_first_tensor_split = split_weight_tokens.join(",");
    let uses_wan_peers = stages.iter().any(|s| s.is_wan);

    // 4. DSD / Parallax WAN amortization specification + adaptive cold transfer timeout.
    let wan_amortization = build_wan_amortization_spec(&ordered_entries, &stages);

    let rationale = format!(
        "Size-only estimate for {}. {:.1} GiB required across {} stages with {:.1} GiB of safe memory. Verify the model layout before launch.",
        policy.as_str(), required_vram_gib, stages.len(), pooled_selected_vram_gib,
    );

    TrafficAwareSplitPlan {
        layout: None,
        ok: true,
        policy,
        model_total_gib: model_gib,
        kv_and_graph_overhead_gib: overhead_gib,
        required_vram_gib,
        pooled_selected_vram_gib,
        fits_in_selected_vram,
        host_ram_spill_gib,
        uses_wan_peers,
        rpc_peers_ordered,
        rpc_first_tensor_split,
        stages,
        all_node_scores,
        wan_amortization,
        predicted_single_raw_tok_s: 0.0,
        predicted_single_spec_tok_s: 0.0,
        predicted_batched_4x_tok_s: 0.0,
        predicted_prefill_tok_s: 0.0,
        rationale,
    }
}

/// Groups WAN entries by `locality_group` and ranks clusters by aggregate composite score desc,
/// then aggregate safe VRAM desc, then lowest average RTT asc, then group name asc.
fn rank_wan_clusters<'a>(entries: &[ScoredEntry<'a>]) -> Vec<(String, Vec<ScoredEntry<'a>>)> {
    let mut by_group: BTreeMap<String, Vec<ScoredEntry<'a>>> = BTreeMap::new();
    for &entry in entries {
        by_group
            .entry(entry.score.locality_group.clone())
            .or_default()
            .push(entry);
    }

    let mut groups: Vec<(String, Vec<ScoredEntry<'a>>, f64, f64, f64)> = by_group
        .into_iter()
        .map(|(name, mut members)| {
            members.sort_by(|a, b| {
                b.score
                    .composite_score
                    .total_cmp(&a.score.composite_score)
                    .then_with(|| {
                        sanitize_non_neg(b.candidate.mem_bandwidth_gbps)
                            .total_cmp(&sanitize_non_neg(a.candidate.mem_bandwidth_gbps))
                    })
                    .then_with(|| a.candidate.node_id.cmp(&b.candidate.node_id))
            });
            let agg_score: f64 = members.iter().map(|m| m.score.composite_score).sum();
            let agg_vram: f64 = members
                .iter()
                .map(|m| sanitize_non_neg(m.candidate.safe_vram_gib))
                .sum();
            let avg_rtt: f64 = if members.is_empty() {
                0.0
            } else {
                members
                    .iter()
                    .map(|m| sanitize_non_neg(m.candidate.rtt_ms))
                    .sum::<f64>()
                    / (members.len() as f64)
            };
            (name, members, agg_score, agg_vram, avg_rtt)
        })
        .collect();

    groups.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| b.3.total_cmp(&a.3))
            .then_with(|| a.4.total_cmp(&b.4))
            .then_with(|| a.0.cmp(&b.0))
    });

    groups.into_iter().map(|(name, members, _, _, _)| (name, members)).collect()
}

/// Orders selected stages in contiguous locality order matching `llama-server --rpc`:
/// `[direct_lan (BW desc)] -> [home_lan (BW desc)] -> [wan_clusters (agg score desc, BW desc)] -> [local_hub LAST]`.
fn order_stages_contiguously<'a>(selected: Vec<ScoredEntry<'a>>) -> Vec<ScoredEntry<'a>> {
    let mut direct_lan: Vec<ScoredEntry<'a>> = Vec::new();
    let mut home_lan: Vec<ScoredEntry<'a>> = Vec::new();
    let mut wan_raw: Vec<ScoredEntry<'a>> = Vec::new();
    let mut hubs: Vec<ScoredEntry<'a>> = Vec::new();

    for entry in selected {
        if entry.candidate.is_hub {
            hubs.push(entry);
        } else if entry.score.is_wan {
            wan_raw.push(entry);
        } else if entry.score.locality_group == "direct_lan" {
            direct_lan.push(entry);
        } else {
            home_lan.push(entry);
        }
    }

    fn cmp_bw_desc(a: &ScoredEntry<'_>, b: &ScoredEntry<'_>) -> std::cmp::Ordering {
        sanitize_non_neg(b.candidate.mem_bandwidth_gbps)
            .total_cmp(&sanitize_non_neg(a.candidate.mem_bandwidth_gbps))
            .then_with(|| b.score.composite_score.total_cmp(&a.score.composite_score))
            .then_with(|| a.candidate.node_id.cmp(&b.candidate.node_id))
    }

    direct_lan.sort_by(cmp_bw_desc);
    home_lan.sort_by(cmp_bw_desc);
    hubs.sort_by(cmp_bw_desc);

    let mut ordered: Vec<ScoredEntry<'a>> =
        Vec::with_capacity(direct_lan.len() + home_lan.len() + wan_raw.len() + hubs.len());
    ordered.extend(direct_lan);
    ordered.extend(home_lan);

    for (_group_name, mut members) in rank_wan_clusters(&wan_raw) {
        members.sort_by(cmp_bw_desc);
        ordered.extend(members);
    }

    ordered.extend(hubs);
    ordered
}

fn build_wan_amortization_spec(
    ordered_entries: &[ScoredEntry<'_>],
    stages: &[PlannedSplitStage],
) -> WanAmortizationSpec {
    let wan_peer_count = stages.iter().filter(|s| s.is_wan).count();
    let active = wan_peer_count > 0;
    let cross_wan_cuts = count_cross_wan_cuts(stages);
    let max_wan_rtt_ms = round2(
        stages
            .iter()
            .filter(|s| s.is_wan)
            .map(|s| s.rtt_ms)
            .fold(0.0_f64, f64::max),
    );

    let recommended_draft_max = if !active {
        0
    } else if max_wan_rtt_ms >= 80.0 {
        6
    } else {
        4
    };
    let recommended_parallel_slots = 4;
    let recommended_batch_size = if active { 1024 } else { 512 };
    let recommended_ubatch_size = if active { 512 } else { 256 };
    let recommended_kv_quant = "q8_0".to_string();

    // Adaptive cold-transfer timeout based on actual assigned GiB and measured link bandwidth.
    // 1 GiB = 8.589934592 gigabits; apply protocol efficiency (0.72 WAN, 0.80 LAN) and loss.
    let mut transfer_secs: f64 = 0.0;
    for (entry, stage) in ordered_entries.iter().zip(stages.iter()) {
        if stage.is_hub || stage.assigned_gib <= 0.0 {
            continue;
        }
        let link_gbps = entry.candidate.quic_rates
            .directional_gbps(entry.candidate.link_bandwidth_gbps).0;
        if link_gbps == 0.0 {
            transfer_secs = f64::INFINITY;
            break;
        }
        let loss = sanitize_non_neg(entry.candidate.packet_loss_ratio.unwrap_or_default()).clamp(0.0, 0.5);
        let proto_eff = if stage.is_wan { 0.72 } else { 0.80 };
        let goodput_gib_s = ((link_gbps / 8.589_934_592) * proto_eff * (1.0 - loss)).max(0.002);
        transfer_secs += stage.assigned_gib / goodput_gib_s;
    }
    let adaptive_load_timeout_secs = ((transfer_secs * 1.35) + 60.0)
        .ceil()
        .clamp(180.0, 1800.0) as u64;

    let strategy_summary = if active {
        format!(
            "DSD/Parallax WAN amortization active across {wan_peer_count} WAN peer(s) ({cross_wan_cuts} cross-WAN cluster cut(s), max RTT {max_wan_rtt_ms:.1} ms): draft-max={recommended_draft_max}, parallel-slots={recommended_parallel_slots}, batch={recommended_batch_size}/{recommended_ubatch_size}, symmetric KV={recommended_kv_quant}, cold-load budget={adaptive_load_timeout_secs}s."
        )
    } else {
        format!(
            "Pure Local/LAN execution (0 WAN peers, 0 cross-WAN cuts): standard batch={recommended_batch_size}/{recommended_ubatch_size}, parallel-slots={recommended_parallel_slots}, symmetric KV={recommended_kv_quant}, load budget={adaptive_load_timeout_secs}s."
        )
    };

    WanAmortizationSpec {
        active,
        wan_peer_count,
        cross_wan_cuts,
        max_wan_rtt_ms,
        recommended_draft_max,
        recommended_parallel_slots,
        recommended_batch_size,
        recommended_ubatch_size,
        recommended_kv_quant,
        adaptive_load_timeout_secs,
        strategy_summary,
    }
}


fn build_empty_plan(
    policy: SplitPolicy,
    model_gib: f64,
    overhead_gib: f64,
    required_vram_gib: f64,
    all_node_scores: Vec<NodeSplitScore>,
) -> TrafficAwareSplitPlan {
    TrafficAwareSplitPlan {
        layout: None,
        ok: false,
        policy,
        model_total_gib: model_gib,
        kv_and_graph_overhead_gib: overhead_gib,
        required_vram_gib,
        pooled_selected_vram_gib: 0.0,
        fits_in_selected_vram: false,
        host_ram_spill_gib: required_vram_gib,
        uses_wan_peers: false,
        rpc_peers_ordered: Vec::new(),
        rpc_first_tensor_split: String::new(),
        stages: Vec::new(),
        all_node_scores,
        wan_amortization: WanAmortizationSpec {
            active: false,
            wan_peer_count: 0,
            cross_wan_cuts: 0,
            max_wan_rtt_ms: 0.0,
            recommended_draft_max: 0,
            recommended_parallel_slots: 4,
            recommended_batch_size: 512,
            recommended_ubatch_size: 256,
            recommended_kv_quant: "q8_0".to_string(),
            adaptive_load_timeout_secs: 180,
            strategy_summary: "No eligible GPU nodes available for cooperative split.".to_string(),
        },
        predicted_single_raw_tok_s: 0.0,
        predicted_single_spec_tok_s: 0.0,
        predicted_batched_4x_tok_s: 0.0,
        predicted_prefill_tok_s: 0.0,
        rationale: format!(
            "Policy '{}' found 0 eligible nodes for {:.1} GiB model ({:.1} GiB required).",
            policy.as_str(),
            model_gib,
            required_vram_gib
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn five_node_heterogeneous_fleet() -> Vec<NodeSplitCandidate> {
        vec![
            NodeSplitCandidate {
                node_id: "hub-rtx4090".to_string(),
                display_name: "Hub RTX 4090".to_string(),
                is_hub: true,
                os_family: "windows".to_string(),
                gpu_model: "NVIDIA GeForce RTX 4090".to_string(),
                remote_addr: "127.0.0.1:11435".to_string(),
                connection_route: "local_hub".to_string(),
                rpc_endpoint: None,
                safe_vram_gib: 20.5,
                total_vram_gib: 24.0,
                mem_bandwidth_gbps: 1008.0,
                fp16_tflops: 82.6,
                rtt_ms: 0.0,
                link_bandwidth_gbps: 64.0,
                quic_rates: QuicRates::default(),
                packet_loss_ratio: Some(0.0),
                gpu_temp_c: 52,
                gpu_util_pct: 5,
                active_requests: 0,
                healthy: true,
                stale: false,
                has_tunnel_error: false,
            },
            NodeSplitCandidate {
                node_id: "lan-rtx3090".to_string(),
                display_name: "Direct LAN RTX 3090".to_string(),
                is_hub: false,
                os_family: "linux".to_string(),
                gpu_model: "NVIDIA GeForce RTX 3090".to_string(),
                remote_addr: "10.10.0.2:50052".to_string(),
                connection_route: "direct_ethernet".to_string(),
                rpc_endpoint: Some("127.0.0.1:50052".to_string()),
                safe_vram_gib: 20.5,
                total_vram_gib: 24.0,
                mem_bandwidth_gbps: 936.0,
                fp16_tflops: 71.0,
                rtt_ms: 0.4,
                link_bandwidth_gbps: 2.5,
                quic_rates: QuicRates::default(),
                packet_loss_ratio: Some(0.0),
                gpu_temp_c: 55,
                gpu_util_pct: 8,
                active_requests: 0,
                healthy: true,
                stale: false,
                has_tunnel_error: false,
            },
            NodeSplitCandidate {
                node_id: "lan-rtx3070m".to_string(),
                display_name: "Home LAN RTX 3070M".to_string(),
                is_hub: false,
                os_family: "windows".to_string(),
                gpu_model: "NVIDIA GeForce RTX 3070 Laptop GPU".to_string(),
                remote_addr: "192.168.1.44:50053".to_string(),
                connection_route: "home_lan".to_string(),
                rpc_endpoint: Some("127.0.0.1:50053".to_string()),
                safe_vram_gib: 6.5,
                total_vram_gib: 8.0,
                mem_bandwidth_gbps: 448.0,
                fp16_tflops: 31.0,
                rtt_ms: 2.1,
                link_bandwidth_gbps: 1.0,
                quic_rates: QuicRates::default(),
                packet_loss_ratio: Some(0.0),
                gpu_temp_c: 61,
                gpu_util_pct: 10,
                active_requests: 0,
                healthy: true,
                stale: false,
                has_tunnel_error: false,
            },
            NodeSplitCandidate {
                node_id: "wan-node-a".to_string(),
                display_name: "Remote WAN Node A".to_string(),
                is_hub: false,
                os_family: "macos".to_string(),
                gpu_model: "Apple M4".to_string(),
                remote_addr: "198.51.100.10:50054".to_string(),
                connection_route: "wan_public".to_string(),
                rpc_endpoint: Some("127.0.0.1:50054".to_string()),
                safe_vram_gib: 18.0,
                total_vram_gib: 24.0,
                mem_bandwidth_gbps: 120.0,
                fp16_tflops: 8.5,
                rtt_ms: 175.0,
                link_bandwidth_gbps: 0.5,
                quic_rates: QuicRates::default(),
                packet_loss_ratio: Some(0.002),
                gpu_temp_c: 58,
                gpu_util_pct: 4,
                active_requests: 0,
                healthy: true,
                stale: false,
                has_tunnel_error: false,
            },
            NodeSplitCandidate {
                node_id: "wan-node-b".to_string(),
                display_name: "Remote WAN Node B".to_string(),
                is_hub: false,
                os_family: "macos".to_string(),
                gpu_model: "Apple M6 Max".to_string(),
                remote_addr: "198.51.100.11:50055".to_string(),
                connection_route: "tailscale_encrypted_wan".to_string(),
                rpc_endpoint: Some("127.0.0.1:50055".to_string()),
                safe_vram_gib: 18.0,
                total_vram_gib: 24.0,
                mem_bandwidth_gbps: 400.0,
                fp16_tflops: 28.0,
                rtt_ms: 178.0,
                link_bandwidth_gbps: 0.5,
                quic_rates: QuicRates::default(),
                packet_loss_ratio: Some(0.003),
                gpu_temp_c: 54,
                gpu_util_pct: 6,
                active_requests: 0,
                healthy: true,
                stale: false,
                has_tunnel_error: false,
            },
        ]
    }

    #[test]
    fn small_15gb_model_auto_stays_on_lan_with_optimal_score_order() {
        let fleet = five_node_heterogeneous_fleet();
        // 15.0 GiB model + 4.0 GiB KV/graph = 19.0 GiB required (> 18.45 GiB hub cap, fits Hub + 3090).
        let plan = plan_traffic_aware_split(&fleet, 15.0, 4.0, SplitPolicy::AutoTrafficAware);

        assert!(plan.ok);
        assert!(plan.fits_in_selected_vram);
        assert_eq!(plan.host_ram_spill_gib, 0.0);
        assert!(!plan.uses_wan_peers);
        assert!(!plan.wan_amortization.active);
        assert_eq!(plan.wan_amortization.wan_peer_count, 0);
        assert_eq!(plan.wan_amortization.cross_wan_cuts, 0);
        assert_eq!(plan.wan_amortization.recommended_draft_max, 0);
        assert_eq!(plan.wan_amortization.recommended_kv_quant, "q8_0");

        // Must select RTX 3090 (RPC first) + RTX 4090 (Hub last), avoiding 3070M and both WAN Macs.
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[0].node_id, "lan-rtx3090");
        assert_eq!(plan.stages[1].node_id, "hub-rtx4090");
        assert!(plan.stages[1].is_hub);
        assert_eq!(plan.rpc_peers_ordered, vec!["127.0.0.1:50052".to_string()]);
        assert_eq!(plan.rpc_first_tensor_split.split(',').count(), 2);

        // Verify composite score ordering across all 5 fleet candidates.
        assert_eq!(plan.all_node_scores.len(), 5);
        assert_eq!(plan.all_node_scores[0].node_id, "hub-rtx4090");
        assert_eq!(plan.all_node_scores[1].node_id, "lan-rtx3090");
        assert!(plan.all_node_scores[0].composite_score > plan.all_node_scores[1].composite_score);
        let node_b_score = plan
            .all_node_scores
            .iter()
            .find(|s| s.node_id == "wan-node-b")
            .unwrap();
        let node_a_score = plan
            .all_node_scores
            .iter()
            .find(|s| s.node_id == "wan-node-a")
            .unwrap();
        assert!(node_b_score.composite_score > node_a_score.composite_score);

        // Check the estimated budget on each device.
        for stage in &plan.stages {
            let cand = fleet.iter().find(|c| c.node_id == stage.node_id).unwrap();
            assert!(
                stage.assigned_gib <= cand.safe_vram_gib * SAFE_VRAM_UTILIZATION_RATIO + 1e-6,
                "stage {} exceeded 90% safe VRAM cap",
                stage.node_id
            );
        }
    }

    #[test]
    fn giant_55gb_frontier_model_auto_expands_into_clustered_wan_peers() {
        let fleet = five_node_heterogeneous_fleet();
        // 55.0 GiB model + 5.0 GiB KV/graph = 60.0 GiB required.
        // Local + LAN usable = 0.90 * (20.5 + 20.5 + 6.5) = 42.75 GiB -> needs 17.25 GiB more ->
        // one 18.0 GiB peer gives 16.20 GiB usable (58.95 < 60.0), so both WAN peers are pulled in!
        let plan = plan_traffic_aware_split(&fleet, 55.0, 5.0, SplitPolicy::AutoTrafficAware);

        assert!(plan.ok);
        assert!(plan.fits_in_selected_vram);
        assert_eq!(plan.host_ram_spill_gib, 0.0);
        assert!(plan.uses_wan_peers);
        assert_eq!(plan.stages.len(), 5);

        // Verify exact contiguous HexGen / Helix ordering:
        // direct_lan (3090) -> home_lan (3070M) -> wan_cluster:198.51.100.0/24 (Node B then Node A by BW desc) -> hub (4090).
        let ids: Vec<&str> = plan.stages.iter().map(|s| s.node_id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "lan-rtx3090",
                "lan-rtx3070m",
                "wan-node-b",
                "wan-node-a",
                "hub-rtx4090"
            ]
        );
        assert_eq!(plan.stages[2].locality_group, "wan_cluster:198.51.100.0/24");
        assert_eq!(plan.stages[3].locality_group, "wan_cluster:198.51.100.0/24");
        assert_eq!(plan.rpc_peers_ordered.len(), 4);
        assert_eq!(plan.rpc_first_tensor_split.split(',').count(), 5);

        // Single contiguous WAN cluster transition + full DSD / Parallax WAN amortization.
        assert!(plan.wan_amortization.active);
        assert_eq!(plan.wan_amortization.wan_peer_count, 2);
        assert_eq!(plan.wan_amortization.cross_wan_cuts, 1);
        assert_eq!(plan.wan_amortization.recommended_draft_max, 6);
        assert_eq!(plan.wan_amortization.recommended_parallel_slots, 4);
        assert_eq!(plan.wan_amortization.recommended_batch_size, 1024);
        assert_eq!(plan.wan_amortization.recommended_ubatch_size, 512);
        assert_eq!(plan.wan_amortization.recommended_kv_quant, "q8_0");
        assert!(
            (180..=1800).contains(&plan.wan_amortization.adaptive_load_timeout_secs),
            "adaptive timeout out of clamped range: {}",
            plan.wan_amortization.adaptive_load_timeout_secs
        );

        // Check the estimated budget on each device.
        let mut total_assigned = 0.0;
        for stage in &plan.stages {
            let cand = fleet.iter().find(|c| c.node_id == stage.node_id).unwrap();
            assert!(
                stage.assigned_gib <= cand.safe_vram_gib * SAFE_VRAM_UTILIZATION_RATIO + 1e-6,
                "stage {} assigned {:.2} GiB > 90% cap {:.2} GiB",
                stage.node_id,
                stage.assigned_gib,
                cand.safe_vram_gib * SAFE_VRAM_UTILIZATION_RATIO
            );
            assert!(stage.assigned_gib > 0.0);
            total_assigned += stage.assigned_gib;
        }
        assert!((total_assigned - 60.0).abs() <= 0.15);

        // Faster WAN Node B carries more layers than slower WAN Node A.
        assert!(plan.stages[2].assigned_gib > plan.stages[3].assigned_gib);

        // File size and network RTT do not establish a measured speculation gain.
        let json = serde_json::to_value(&plan).unwrap();
        assert!(json.as_object().unwrap().keys().all(|k| !k.starts_with("predicted_")));
    }

    #[test]
    fn include_wan_pool_on_15gb_model_pools_all_wan_peers_with_balanced_weights() {
        let fleet = five_node_heterogeneous_fleet();
        let plan = plan_traffic_aware_split(&fleet, 15.0, 2.5, SplitPolicy::IncludeWanPool);

        assert!(plan.ok);
        assert!(plan.fits_in_selected_vram);
        assert!(plan.uses_wan_peers);
        assert_eq!(plan.stages.len(), 5);
        assert_eq!(plan.wan_amortization.wan_peer_count, 2);
        assert_eq!(plan.wan_amortization.cross_wan_cuts, 1);
        assert_eq!(plan.wan_amortization.recommended_draft_max, 6);

        // Every WAN peer gets genuine non-zero layers >= 1.2 GiB while fast local GPUs carry heavier shares.
        let hub_stage = plan.stages.iter().find(|s| s.node_id == "hub-rtx4090").unwrap();
        let lan3090 = plan.stages.iter().find(|s| s.node_id == "lan-rtx3090").unwrap();
        let node_b_stage = plan.stages.iter().find(|s| s.node_id == "wan-node-b").unwrap();
        let node_a_stage = plan.stages.iter().find(|s| s.node_id == "wan-node-a").unwrap();

        assert!(node_b_stage.assigned_gib >= MIN_WAN_STAGE_ASSIGNMENT_GIB - 1e-6);
        assert!(node_a_stage.assigned_gib >= MIN_WAN_STAGE_ASSIGNMENT_GIB - 1e-6);
        assert!(hub_stage.assigned_gib > node_b_stage.assigned_gib);
        assert!(lan3090.assigned_gib > node_a_stage.assigned_gib);
        assert!(!plan.rationale.contains("tok/s"));
    }

    #[test]
    fn unhealthy_stale_and_tunnel_error_peers_are_strictly_excluded() {
        let mut fleet = five_node_heterogeneous_fleet();
        fleet[1].healthy = false; // RTX 3090 unhealthy
        fleet[2].stale = true; // RTX 3070M stale
        fleet[3].has_tunnel_error = true; // WAN Node A tunnel error

        let plan = plan_traffic_aware_split(&fleet, 30.0, 4.0, SplitPolicy::IncludeWanPool);

        assert!(plan.ok);
        let selected_ids: Vec<&str> = plan.stages.iter().map(|s| s.node_id.as_str()).collect();
        assert_eq!(selected_ids, vec!["wan-node-b", "hub-rtx4090"]);

        for (id, expected_substr) in [
            ("lan-rtx3090", "unhealthy"),
            ("lan-rtx3070m", "stale"),
            ("wan-node-a", "tunnel"),
        ] {
            let score = plan
                .all_node_scores
                .iter()
                .find(|s| s.node_id == id)
                .unwrap();
            assert!(!score.eligible);
            assert_eq!(score.composite_score, 0.0);
            let reason = score.exclusion_reason.as_deref().unwrap_or("");
            assert!(
                reason.to_ascii_lowercase().contains(expected_substr),
                "expected '{expected_substr}' in exclusion reason for {id}, got '{reason}'"
            );
        }
    }

    #[test]
    fn lan_only_policy_excludes_wan_and_reports_honest_host_ram_spill() {
        let fleet = five_node_heterogeneous_fleet();
        // 55 + 5 = 60 GiB required, Local + LAN usable = 42.75 GiB -> 17.25 GiB host RAM spill.
        let plan = plan_traffic_aware_split(&fleet, 55.0, 5.0, SplitPolicy::LanOnly);

        assert!(plan.ok);
        assert!(!plan.uses_wan_peers);
        assert!(!plan.fits_in_selected_vram);
        assert!((plan.host_ram_spill_gib - 17.25).abs() <= 0.1);
        assert_eq!(plan.stages.len(), 3);
        assert!(plan.stages.iter().all(|s| !s.is_wan));
    }

    #[test]
    fn multiple_distinct_wan_clusters_increment_cross_wan_cuts_and_extract_mapped_ipv6() {
        assert_eq!(
            extract_ipv4_slash24_prefix("[::ffff:198.51.100.42]:50052").as_deref(),
            Some("198.51.100.0/24")
        );
        assert_eq!(extract_ipv4_slash24_prefix("127.0.0.1:50052"), None);

        let mut fleet = five_node_heterogeneous_fleet();
        // Move WAN Node A to a separate RFC 5737 WAN /24 subnet.
        fleet[3].remote_addr = "203.0.113.25:50054".to_string();

        let plan = plan_traffic_aware_split(&fleet, 55.0, 5.0, SplitPolicy::AutoTrafficAware);
        assert!(plan.ok);
        assert_eq!(plan.wan_amortization.wan_peer_count, 2);
        assert_eq!(plan.wan_amortization.cross_wan_cuts, 2);
    }

    #[test]
    fn thermal_throttling_and_active_contention_reduce_health_score() {
        let mut fleet = five_node_heterogeneous_fleet();
        let baseline = score_split_candidates(&fleet);
        let base_3090 = baseline
            .iter()
            .find(|s| s.node_id == "lan-rtx3090")
            .unwrap()
            .health_thermal_score;

        fleet[1].gpu_temp_c = 88;
        fleet[1].gpu_util_pct = 92;
        fleet[1].active_requests = 4;
        let hot = score_split_candidates(&fleet);
        let hot_3090 = hot
            .iter()
            .find(|s| s.node_id == "lan-rtx3090")
            .unwrap()
            .health_thermal_score;

        assert!(hot_3090 < base_3090 - 25.0);
    }
}
