//! Deterministic pre-launch Smart Fit placement & memory-budget explainability planner
//! for `rustmesh-studio`.

use std::collections::BTreeMap;

use rustmesh_core::wan_split_planner::{
    is_wan_candidate, plan_model_split, plan_traffic_aware_split, NodeSplitCandidate, SplitGoal,
    SplitPolicy, SplitWorkload,
    MIN_ELIGIBLE_SAFE_VRAM_GIB, SAFE_VRAM_UTILIZATION_RATIO,
};
use serde_json::Value;

use crate::LoadTargetScope;

#[derive(Debug, Clone)]
pub struct PlannedDeviceSlice {
    #[allow(dead_code)]
    pub node_id: String,
    pub display_name: String,
    pub gpu_label: String,
    pub assigned_gib: f64,
    pub share_pct: u32,
    pub is_remote: bool,
}

#[derive(Debug, Clone)]
pub struct ModeCandidateVerdict {
    #[allow(dead_code)]
    pub mode_id: &'static str,
    pub label: &'static str,
    pub accepted: bool,
    pub selected: bool,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct SmartFitExecutionPlan {
    pub resolved_engine_id: &'static str,
    pub engine_badge: String,
    pub target_summary: String,
    pub target_devices: Vec<PlannedDeviceSlice>,
    pub rpc_first_tensor_split: String,
    pub device_override: Option<String>,
    pub safe_vram_guard_label: &'static str,
    pub weights_gib: f64,
    pub kv_cache_gib: f64,
    pub runtime_reserve_gib: f64,
    #[allow(dead_code)]
    pub total_vram_needed_gib: f64,
    pub wddm_safe_vram_ceiling_gib: f64,
    pub raw_free_vram_gib: f64,
    pub host_ram_spill_gib: f64,
    #[allow(dead_code)]
    pub host_ram_safe_ceiling_gib: f64,
    pub nvme_stream_gib: f64,
    pub resolved_kv_quant: &'static str,
    pub context_tokens: u32,
    pub why_chosen: String,
    pub cross_scope_suggestion: Option<String>,
    pub mode_alternatives: Vec<ModeCandidateVerdict>,
    pub blocking_error: Option<String>,
    pub peer_has_synced_model: bool,
    pub uses_wan_peers: bool,
    pub wan_peer_count: usize,
    pub split_rpc_endpoints: Vec<String>,
    pub wan_amortization_note: Option<String>,
    pub node_score_summary: Vec<(String, f64, bool)>,
    pub split_workload: Option<SplitWorkload>,
}

pub(crate) const SPLIT_MODES: [(&str, &str, SplitGoal); 5] = [
    ("pooled_rpc", "Auto", SplitGoal::Auto),
    ("rpc_capacity", "Memory headroom", SplitGoal::Capacity),
    ("rpc_interactive", "Interactive", SplitGoal::Interactive),
    ("rpc_prefill", "Prompt processing", SplitGoal::Prefill),
    ("rpc_throughput", "Throughput", SplitGoal::Throughput),
];

pub(crate) fn cooperative_workload(context_tokens: u32, kv_quant: &str, mode: &str) -> SplitWorkload {
    let goal = SPLIT_MODES.iter().find(|(id, _, _)| *id == mode)
        .map_or(SplitGoal::Auto, |entry| entry.2);
    SplitWorkload {
        context_tokens,
        parallel_slots: match goal {
            SplitGoal::Interactive | SplitGoal::Prefill => 1,
            _ => SplitWorkload::default().parallel_slots,
        },
        kv_bits: match kv_quant {
            "q4_0" => 4,
            "f16" | "bf16" => 16,
            _ => 8,
        },
        goal,
        cooperative: true,
        ..SplitWorkload::default()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PeerFitSummary {
    pub node_id: String,
    pub display_name: String,
    pub gpu_label: String,
    pub os_family: String,
    pub is_uma: bool,
    pub safe_vram_gib: f64,
    pub total_vram_gib: f64,
    pub mem_bandwidth_gbps: f64,
    pub fp16_tflops: f64,
    pub remote_addr: String,
    pub connection_route: String,
    pub rpc_endpoint: Option<String>,
    pub rpc_reserved: bool,
    pub openai_endpoint: Option<String>,
    pub rtt_ms: f64,
    pub link_bandwidth_gbps: f64,
    pub quic_rates: rustmesh_core::QuicRates,
    pub packet_loss_ratio: Option<f64>,
    pub gpu_temp_c: u32,
    pub gpu_util_pct: u32,
    pub active_requests: u32,
    pub healthy: bool,
    pub has_tunnel_error: bool,
    pub http_error: bool,
    pub stale: bool,
    pub heartbeat_age_s: Option<u64>,
    pub warm_models: Vec<String>,
    pub cached_shards: Vec<String>,
}

impl PeerFitSummary {
    pub fn rtt_label(&self) -> String {
        if !self.stale && self.rtt_ms > 0.0 {
            format!("RTT {:.2} ms", self.rtt_ms)
        } else {
            "RTT unavailable".into()
        }
    }

    fn rpc_available(&self) -> bool {
        self.healthy && !self.stale && !self.has_tunnel_error && !self.rpc_reserved
            && self.rpc_endpoint.is_some()
            && self.safe_vram_gib >= rustmesh_core::wan_split_planner::MIN_ELIGIBLE_SAFE_VRAM_GIB
    }

    pub fn is_lan_rpc_eligible(&self) -> bool {
        self.rpc_available()
            && !rustmesh_core::wan_split_planner::is_wan_link(&self.connection_route, self.rtt_ms)
            && (self.rtt_ms > 0.0
                || rustmesh_core::wan_split_planner::is_known_local_route(&self.connection_route))
    }

    pub fn is_wan_rpc_eligible(&self) -> bool {
        self.rpc_available()
            && rustmesh_core::wan_split_planner::is_wan_link(&self.connection_route, self.rtt_ms)
    }

    pub fn is_cooperative_rpc_eligible(&self) -> bool {
        self.is_lan_rpc_eligible() || self.is_wan_rpc_eligible()
    }

    pub fn remote_serving(&self) -> bool {
        self.healthy && !self.stale && !self.http_error
            && self.openai_endpoint.is_some() && !self.warm_models.is_empty()
    }
}

pub(crate) fn compute_peer_staleness(peer: &Value) -> (bool, Option<u64>) {
    let explicit_stale = peer.get("stale").and_then(Value::as_bool);
    let age_s = peer
        .get("heartbeat_age_s")
        .or_else(|| peer.get("heartbeat_age_secs"))
        .and_then(Value::as_u64)
        .or_else(|| {
            let hb = peer
                .get("last_heartbeat_epoch_s")
                .or_else(|| peer.pointer("/node/last_seen_epoch_s"))
                .and_then(Value::as_u64)?;
            if hb < 1_700_000_000 {
                return None;
            }
            let now_s = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?
                .as_secs();
            Some(now_s.saturating_sub(hb))
        });
    let is_stale =
        explicit_stale.unwrap_or(age_s.is_none()) || age_s.is_some_and(|a| a > rustmesh_core::PEER_HEARTBEAT_STALE_SECS);
    (is_stale, age_s)
}

fn infer_uma_flag(explicit: Option<bool>, os_family: &str, gpu_label: &str) -> bool {
    if let Some(flag) = explicit {
        return flag;
    }
    let os_low = os_family.trim().to_ascii_lowercase();
    let gpu_low = gpu_label.trim().to_ascii_lowercase();
    os_low == "macos"
        || os_low == "darwin"
        || gpu_low.contains("apple")
        || gpu_low.contains("uma")
        || gpu_low.contains("unified")
}

pub(crate) fn extract_hub_vram_guard_label(compute_state: &Value, hub_gpu_label: &str) -> &'static str {
    let hub_os = compute_state
        .get("os_family")
        .or_else(|| compute_state.pointer("/local_host/os_family"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(std::env::consts::OS);
    let explicit_uma = compute_state
        .pointer("/local_gpu/is_uma")
        .or_else(|| compute_state.pointer("/local_gpu/unified_memory"))
        .and_then(Value::as_bool);
    let is_uma = infer_uma_flag(explicit_uma, hub_os, hub_gpu_label);
    rustmesh_core::vram_guard_label_for_os(hub_os, is_uma)
}

pub(crate) fn placement_peers(peers: &Value, compute: &Value) -> Vec<PeerFitSummary> {
    // Older hubs report workers but do not expose pending reservations.
    // Never treat a worker as free just because readiness is still pending.
    let occupied = compute["occupied_rpc_endpoints"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(
            compute["managed_os_workers"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|w| w["rpc_peers"].as_array())
                .flatten(),
        )
        .filter_map(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .collect::<std::collections::BTreeSet<_>>();
    let mut rows = extract_peer_fit_summaries(peers);
    for row in &mut rows {
        row.rpc_reserved = row.rpc_endpoint.as_deref()
            .is_some_and(|s| occupied.contains(&s.to_ascii_lowercase()));
    }
    rows
}

pub(crate) fn extract_peer_fit_summaries(peers: &Value) -> Vec<PeerFitSummary> {
    let Some(arr) = peers
        .get("peers")
        .or_else(|| peers.get("enrolled_quic_mesh_peers"))
        .and_then(Value::as_array)
        .or_else(|| peers.as_array())
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for p in arr {
        let nid = p
            .pointer("/node/node_id")
            .or_else(|| p.get("node_id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if nid.is_empty() {
            continue;
        }
        let host = p
            .pointer("/node/hostname")
            .or_else(|| p.get("hostname"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let display_name = p
            .get("display_name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                if nid.starts_with("rmnode-") && !host.is_empty() {
                    host.to_string()
                } else if !host.is_empty() && !nid.eq_ignore_ascii_case(host) {
                    format!("{nid} ({host})")
                } else {
                    nid.to_string()
                }
            });
        let gpu_label = p
            .pointer("/node/gpu_model")
            .or_else(|| p.get("gpu_model"))
            .and_then(Value::as_str)
            .unwrap_or("GPU")
            .to_string();
        let os_family = p
            .pointer("/node/os_family")
            .or_else(|| p.get("os_family"))
            .or_else(|| p.pointer("/system_inventory/os_family"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("unknown"))
            .map(str::to_string)
            .unwrap_or_else(|| "unknown".to_owned());
        let explicit_uma = p
            .pointer("/node/is_uma")
            .or_else(|| p.get("is_uma"))
            .or_else(|| p.pointer("/node/unified_memory"))
            .and_then(Value::as_bool);
        let is_uma = infer_uma_flag(explicit_uma, &os_family, &gpu_label);
        let safe_mib = p
            .pointer("/node/wddm_safe_mib")
            .or_else(|| p.get("wddm_safe_mib"))
            .or_else(|| p.pointer("/node/safe_allocatable_mib"))
            .or_else(|| p.get("safe_allocatable_mib"))
            .or_else(|| p.pointer("/node/wddm_safe_allocatable_mib"))
            .or_else(|| p.get("wddm_safe_allocatable_mib"))
            .or_else(|| p.pointer("/node/usable_vram_mib"))
            .or_else(|| p.get("usable_vram_mib"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let cards = p.get("gpus").and_then(Value::as_array);
        // With one GPU the node's reported safe budget belongs to that card.
        // Earlier peers send only the index in the GPU list. A missing field
        // must not erase the node budget, but an explicit zero still wins.
        let safe_mib = cards.filter(|a| !a.is_empty()).map_or(0.0, |a| {
            let absent = if a.len() == 1 { safe_mib } else { 0.0 };
            a.iter().map(|g| ["free_vram_mib", "wddm_safe_mib", "total_vram_mib"].iter()
                .map(|key| g.get(*key).map_or(absent, |v| v.as_f64().unwrap_or(0.0)))
                .fold(safe_mib, f64::min)).fold(safe_mib, f64::min)
        });
        let total_mib = p
            .pointer("/node/total_vram_or_uma_mib")
            .or_else(|| p.get("total_vram_mib"))
            .and_then(Value::as_f64)
            .unwrap_or(safe_mib)
            .max(safe_mib);
        let rpc_endpoint = p
            .get("rpc_endpoint")
            .or_else(|| p.get("local_rpc_tunnel_endpoint"))
            .or_else(|| p.get("rpc_tunnel"))
            .filter(|_| cards.is_some_and(|a| !a.is_empty()))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let openai_endpoint = p
            .get("openai_endpoint")
            .or_else(|| p.get("local_openai_tunnel_base_url"))
            .or_else(|| p.get("openai_tunnel"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let rtt_ms = p
            .pointer("/node/rtt_ms")
            .or_else(|| p.get("rtt_ms"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let mem_bandwidth_gbps = p
            .pointer("/node/mem_bandwidth_gbps")
            .or_else(|| p.get("mem_bandwidth_gbps"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let fp16_tflops = p
            .pointer("/node/fp16_tflops")
            .or_else(|| p.get("fp16_tflops"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let remote_addr = p
            .get("remote_addr")
            .or_else(|| p.pointer("/node/remote_addr"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let connection_route = p
            .get("connection_route")
            .or_else(|| p.pointer("/node/connection_route"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let link_bandwidth_gbps = p
            .pointer("/node/link_bandwidth_gbps")
            .or_else(|| p.get("link_bandwidth_gbps"))
            .or_else(|| p.get("link_gbps"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let quic_rates = p.get("quic_rates")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let packet_loss_ratio = p
            .get("packet_loss_ratio")
            .or_else(|| p.pointer("/node/packet_loss_ratio"))
            .and_then(Value::as_f64)
            .filter(|r| (0.0..=1.0).contains(r));
        let gpu_temp_c = p
            .get("gpu_temp_c")
            .or_else(|| p.pointer("/node/gpu_temp_c"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let gpu_util_pct = p
            .get("gpu_util_pct")
            .or_else(|| p.pointer("/node/gpu_util_pct"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let active_requests = p
            .get("active_requests")
            .or_else(|| p.pointer("/node/active_requests"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let failed = |key: &str| p.get(key)
            .is_some_and(|v| !v.is_null() && v.as_str().is_none_or(|s| !s.trim().is_empty()));
        let http_error = failed("last_http_tunnel_error");
        let has_tunnel_error = failed("last_rpc_tunnel_error")
            || (failed("last_tunnel_error") && !http_error);
        let healthy = p.get("healthy").and_then(Value::as_bool).unwrap_or(true)
            && p.get("auth_verified").and_then(Value::as_bool) == Some(true);
        let (stale, heartbeat_age_s) = compute_peer_staleness(p);
        let warm_models = p
            .pointer("/node/warm_models")
            .or_else(|| p.get("warm_models"))
            .and_then(Value::as_array)
            .map(|w| {
                w.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let cached_shards = p
            .pointer("/system_inventory/cached_gguf_shards")
            .and_then(Value::as_array)
            .map(|c| {
                c.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        out.push(PeerFitSummary {
            node_id: nid.to_string(),
            display_name,
            gpu_label,
            os_family,
            is_uma,
            safe_vram_gib: safe_mib / 1024.0,
            total_vram_gib: round2(total_mib / 1024.0),
            mem_bandwidth_gbps,
            fp16_tflops,
            remote_addr,
            connection_route,
            rpc_endpoint,
            rpc_reserved: false,
            openai_endpoint,
            rtt_ms,
            link_bandwidth_gbps,
            quic_rates,
            packet_loss_ratio,
            gpu_temp_c,
            gpu_util_pct,
            active_requests,
            healthy,
            has_tunnel_error,
            http_error,
            stale,
            heartbeat_age_s,
            warm_models,
            cached_shards,
        });
    }
    let label_inputs: Vec<(String, String, String)> = out
        .iter()
        .map(|p| (p.node_id.clone(), p.display_name.clone(), p.gpu_label.clone()))
        .collect();
    let disambiguated = crate::theme::disambiguate_peer_labels(&label_inputs);
    for (peer, label) in out.iter_mut().zip(disambiguated) {
        if !label.trim().is_empty() {
            peer.display_name = label;
        }
    }
    out
}

pub(crate) fn check_peer_has_model(
    model_path: &str,
    peer: &PeerFitSummary,
    fleet_models: &Value,
) -> bool {
    let trimmed = model_path.trim();
    if trimmed.is_empty() {
        return false;
    }
    let leaf = rustmesh_core::cross_os_file_name(trimmed);
    let leaf_low = leaf.to_ascii_lowercase();
    let stem_low = leaf_low.trim_end_matches(".gguf");

    if peer
        .cached_shards
        .iter()
        .any(|s| rustmesh_core::cross_os_file_name(s).eq_ignore_ascii_case(leaf))
    {
        return true;
    }
    if peer.warm_models.iter().any(|w| {
        let wl = rustmesh_core::cross_os_file_name(w).to_ascii_lowercase();
        wl == leaf_low || wl == stem_low
    }) {
        return true;
    }
    if let Some(models) = fleet_models.get("models").and_then(Value::as_array) {
        for m in models {
            let fnm = m.get("file_name").and_then(Value::as_str).unwrap_or("");
            let fp = m.get("full_path").and_then(Value::as_str).unwrap_or("");
            let fnm_leaf = rustmesh_core::cross_os_file_name(fnm);
            let fp_leaf = rustmesh_core::cross_os_file_name(fp);
            if fnm_leaf.eq_ignore_ascii_case(leaf)
                || fp_leaf.eq_ignore_ascii_case(leaf)
                || (!fp.is_empty() && fp.eq_ignore_ascii_case(trimmed))
            {
                if let Some(pstates) = m.get("peer_states").and_then(Value::as_array) {
                    for ps in pstates {
                        let pnid = ps
                            .get("node_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim();
                        let pdisp = ps
                            .get("display_name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim();
                        let st = ps.get("status").and_then(Value::as_str).unwrap_or("");
                        let peer_matches = if !pnid.is_empty() {
                            pnid.eq_ignore_ascii_case(&peer.node_id)
                        } else {
                            !pdisp.is_empty() && pdisp.eq_ignore_ascii_case(&peer.display_name)
                        };
                        if peer_matches && st == "synced" {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn hub_sample_fresh(state: &Value) -> bool {
    state.get("local_gpu_sample_age_ms")
        .or_else(|| state.pointer("/local_gpu/sample_age_ms"))
        .and_then(Value::as_u64).is_some_and(|age| age < 12_000)
}

pub(crate) fn hub_gpu_available(state: &Value) -> bool {
    let fresh = hub_sample_fresh(state);
    let limit = state.pointer("/thermal_thresholds_c/auto_yield").and_then(Value::as_u64);
    let temperature = state.pointer("/local_gpu/temperature_c").and_then(Value::as_u64);
    fresh
        && state.pointer("/local_gpu/thermal_throttling").and_then(Value::as_bool) != Some(true)
        && state.pointer("/thermal_thresholds_c/hub_cooldown_latched").and_then(Value::as_bool) != Some(true)
        && temperature.zip(limit).is_none_or(|(current, max)| current < max)
}

pub(crate) fn extract_hub_memory_ceilings_gib(compute_state: &Value) -> (f64, f64, f64, bool) {
    let yield_on = compute_state
        .pointer("/yield_local_gpu/enabled")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let hub_os = compute_state
        .get("os_family")
        .or_else(|| compute_state.pointer("/local_host/os_family"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let hub_gpu = compute_state
        .pointer("/local_gpu/device")
        .or_else(|| compute_state.pointer("/local_gpu/name"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let explicit_uma = compute_state
        .pointer("/local_gpu/is_uma")
        .or_else(|| compute_state.pointer("/local_gpu/unified_memory"))
        .and_then(Value::as_bool);
    let hub_is_uma = infer_uma_flag(explicit_uma, hub_os, hub_gpu);

    // Never fabricate fallback VRAM when Hub is offline or telemetry is absent.
    let raw_free_mib = compute_state
        .pointer("/local_gpu/free_mib")
        .or_else(|| compute_state.pointer("/local_gpu/free_vram_mib"))
        .or_else(|| {
            compute_state
                .get("local_gpus")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(|g| g.get("free_vram_mib").or_else(|| g.get("free_mib")))
        })
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .max(0.0);
    // A reported zero is a binding ceiling. In particular, never turn a
    // device under memory pressure into an eligible one by estimating from
    // raw free memory. For a single card respect both live telemetry sources.
    let ceiling = |g: &Value| {
        ["wddm_safe_mib", "safe_allocatable_mib", "wddm_safe_allocatable_mib"]
            .iter()
            .filter_map(|key| g.get(*key).and_then(Value::as_f64))
            .reduce(f64::min)
    };
    let primary = compute_state.get("local_gpu").and_then(ceiling);
    let cards = compute_state.get("local_gpus").and_then(Value::as_array);
    let device = cards
        .filter(|cards| cards.len() == 1 || primary.is_none())
        .and_then(|cards| cards.first())
        .and_then(ceiling);
    let wddm_safe_mib = if yield_on {
        0.0
    } else {
        primary.into_iter().chain(device).reduce(f64::min).unwrap_or(0.0).max(0.0)
    };
    // On macOS Apple Silicon UMA (`elastic_moe_safe_free_ram_mib == 0` or `hub_is_uma`),
    // NEVER double-count unified memory as separate Host RAM, and never fabricate 32 GiB when offline!
    let explicit_elastic_ram = compute_state
        .pointer("/local_host/elastic_moe_safe_free_ram_mib")
        .and_then(Value::as_f64);
    let host_ram_safe_mib = if let Some(v) = explicit_elastic_ram {
        v.max(0.0)
    } else if hub_is_uma {
        0.0
    } else {
        compute_state
            .pointer("/local_host/free_ram_mib")
            .and_then(Value::as_f64)
            .map(|v| (v - 4_608.0).max(0.0))
            .unwrap_or(0.0)
    };
    (
        round2(wddm_safe_mib / 1024.0),
        round2(raw_free_mib / 1024.0),
        round2(host_ram_safe_mib / 1024.0),
        yield_on,
    )
}

struct HubGpuCardInfo {
    gpu_idx: usize,
    name: String,
    safe_vram_gib: f64,
    total_vram_gib: f64,
    mem_bandwidth_gbps: f64,
    fp16_tflops: f64,
    gpu_temp_c: u32,
    gpu_util_pct: u32,
}

/// Extracts per-card local Hub GPUs from `compute_state["local_gpus"]` (or
/// `compute_state["local_gpu"]["gpus"]`), falling back to a single Hub GPU entry when
/// `local_gpus` has 0-1 entries.
fn extract_hub_gpu_cards(
    compute_state: &Value,
    fallback_safe_gib: f64,
    fallback_label: &str,
    hub_yielded: bool,
) -> Vec<HubGpuCardInfo> {
    if hub_yielded {
        return Vec::new();
    }
    let fallback_bw = compute_state
        .pointer("/local_gpu/mem_bandwidth_gbps")
        .or_else(|| compute_state.pointer("/host_hardware/mem_bandwidth_gbps"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let fallback_tflops = compute_state
        .pointer("/local_gpu/fp16_tflops")
        .or_else(|| compute_state.pointer("/host_hardware/fp16_tflops"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let fallback_temp = compute_state
        .pointer("/local_gpu/temperature_c")
        .or_else(|| compute_state.pointer("/gpu_vram/temperature_c"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let fallback_util = compute_state
        .pointer("/local_gpu/util_pct")
        .or_else(|| compute_state.pointer("/local_gpu/utilization_gpu_pct"))
        .or_else(|| compute_state.pointer("/gpu_vram/utilization_pct"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let fallback_total_gib = compute_state
        .pointer("/local_gpu/total_mib")
        .or_else(|| compute_state.pointer("/local_gpu/total_vram_mib"))
        .or_else(|| compute_state.pointer("/gpu_vram/total_mib"))
        .and_then(Value::as_f64)
        .map(|m| round2(m / 1024.0))
        .unwrap_or(fallback_safe_gib)
        .max(fallback_safe_gib);

    let gpu_arr = compute_state
        .get("local_gpus")
        .and_then(Value::as_array)
        .filter(|a| a.len() >= 2)
        .or_else(|| {
            compute_state
                .pointer("/local_gpu/gpus")
                .and_then(Value::as_array)
                .filter(|a| a.len() >= 2)
        });
    if let Some(arr) = gpu_arr {
        let mut cards = Vec::with_capacity(arr.len());
        for (idx, g) in arr.iter().enumerate() {
            let gpu_idx = g
                .get("index")
                .or_else(|| g.get("gpu_index"))
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(idx);
            let name = g
                .get("name")
                .or_else(|| g.get("device"))
                .or_else(|| g.get("gpu_model"))
                .or_else(|| g.get("model"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(fallback_label)
                .to_string();
            let free_mib = g
                .get("free_vram_mib")
                .or_else(|| g.get("free_mib"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let safe_mib = g
                .get("wddm_safe_mib")
                .or_else(|| g.get("safe_allocatable_mib"))
                .or_else(|| g.get("wddm_safe_allocatable_mib"))
                .or_else(|| g.get("usable_vram_mib"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                .max(0.0);
            let safe_gib = if g.get("thermal_throttling").and_then(Value::as_bool) == Some(true) {
                0.0
            } else if g.get("free_vram_mib").or_else(|| g.get("free_mib")).is_some() {
                safe_mib.min(free_mib)
            } else {
                safe_mib
            } / 1024.0;
            let total_gib = g
                .get("total_vram_mib")
                .or_else(|| g.get("total_mib"))
                .and_then(Value::as_f64)
                .map(|m| round2(m / 1024.0))
                .unwrap_or(safe_gib)
                .max(safe_gib);
            cards.push(HubGpuCardInfo {
                gpu_idx,
                name,
                safe_vram_gib: safe_gib,
                total_vram_gib: total_gib,
                mem_bandwidth_gbps: g
                    .get("mem_bandwidth_gbps")
                    .and_then(Value::as_f64)
                    .unwrap_or(fallback_bw),
                fp16_tflops: g
                    .get("fp16_tflops")
                    .and_then(Value::as_f64)
                    .unwrap_or(fallback_tflops),
                gpu_temp_c: g
                    .get("temperature_c")
                    .or_else(|| g.get("gpu_temp_c"))
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(fallback_temp),
                gpu_util_pct: g
                    .get("utilization_gpu_pct")
                    .or_else(|| g.get("util_pct"))
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(fallback_util),
            });
        }
        cards.sort_by_key(|c| c.gpu_idx);
        if cards.iter().any(|c| c.safe_vram_gib > 0.25) {
            return cards;
        }
    }
    if fallback_safe_gib > 0.25 {
        vec![HubGpuCardInfo {
            gpu_idx: 0,
            name: fallback_label.to_string(),
            safe_vram_gib: fallback_safe_gib,
            total_vram_gib: fallback_total_gib,
            mem_bandwidth_gbps: fallback_bw,
            fp16_tflops: fallback_tflops,
            gpu_temp_c: fallback_temp,
            gpu_util_pct: fallback_util,
        }]
    } else {
        Vec::new()
    }
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

pub(crate) fn resolve_model_bytes(model_path: &str, file_bytes: u64, fleet_models: &Value) -> u64 {
    if file_bytes > 0 {
        return file_bytes;
    }
    let trimmed = model_path.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let Some(entries) = fleet_models.get("models").and_then(Value::as_array) else {
        return 0;
    };
    let leaf = rustmesh_core::cross_os_file_name(trimmed);
    let size = |m: &Value| {
        m.get("size_bytes").and_then(Value::as_u64).filter(|v| *v > 0)
            .or_else(|| m.get("size_gb").and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| (v * 1_073_741_824.0) as u64))
            .unwrap_or(0)
    };
    // A unique full path beats an earlier entry with the same basename.
    if let Some(entry) = entries.iter().find(|m| m["full_path"].as_str() == Some(trimmed)) {
        return size(entry);
    }
    let mut matches = entries.iter().filter(|m| {
        ["full_path", "file_name"].into_iter().filter_map(|key| m[key].as_str())
            .any(|s| rustmesh_core::cross_os_file_name(s).eq_ignore_ascii_case(leaf))
    });
    match (matches.next(), matches.next()) {
        (Some(m), None) => size(m),
        _ => 0,
    }
}

fn estimate_kv_cache_gib(weights_gib: f64, context_tokens: u32, kv_quant: &str) -> f64 {
    let ctx_scale = (context_tokens.max(1_024) as f64) / 16_384.0;
    let base_16k_q8_gib = if weights_gib <= 0.01 {
        return 0.0;
    } else {
        0.38 + (weights_gib * 0.055).clamp(0.18, 2.80)
    };
    let dtype_mult = match kv_quant.trim().to_ascii_lowercase().as_str() {
        "f16" | "bf16" => 2.0,
        "q4_0" | "iq4_nl" | "nvfp4" => 0.54,
        _ => 1.0,
    };
    round2(base_16k_q8_gib * ctx_scale * dtype_mult)
}

fn resolve_kv_quant_for_ceiling(
    kv_quant_pref: &str,
    weights_gib: f64,
    context_tokens: u32,
    safe_vram_ceiling_gib: f64,
) -> (&'static str, f64, bool) {
    let pref = kv_quant_pref.trim().to_ascii_lowercase();
    let explicit = match pref.as_str() {
        "q8_0" => Some("q8_0"),
        "q4_0" => Some("q4_0"),
        "fp8" => Some("fp8"),
        "nvfp4" => Some("nvfp4"),
        "f16" => Some("f16"),
        "bf16" => Some("bf16"),
        _ => None,
    };
    if let Some(q) = explicit {
        return (q, estimate_kv_cache_gib(weights_gib, context_tokens, q), false);
    }
    let q8_kv = estimate_kv_cache_gib(weights_gib, context_tokens, "q8_0");
    let occupancy = if safe_vram_ceiling_gib > 0.1 {
        (weights_gib + q8_kv) / safe_vram_ceiling_gib
    } else {
        1.0
    };
    if weights_gib > 0.05 && occupancy >= 0.78 {
        let q4_kv = estimate_kv_cache_gib(weights_gib, context_tokens, "q4_0");
        ("q4_0", q4_kv, true)
    } else {
        ("q8_0", q8_kv, false)
    }
}

fn hub_cpu_plan(
    path: &str,
    local: bool,
    context: u32,
    preference: &str,
    compute: &Value,
) -> SmartFitExecutionPlan {
    use rustmesh_core::wan_split_planner::{cpu_budget_mib, plan_cpu_placement};
    let free = compute.pointer("/local_host/free_ram_mib").and_then(Value::as_u64);
    let total = compute.pointer("/local_host/total_ram_mib").and_then(Value::as_u64);
    let budget = free.zip(total).map(|(f, t)| cpu_budget_mib(f, t));
    let quant = match preference {
        "q4_0" => "q4_0",
        "f16" => "f16",
        _ => "q8_0",
    };
    let inspected = if !local || !path.to_ascii_lowercase().ends_with(".gguf") {
        Err("Select an accessible GGUF on this hub to check the RAM needed.".into())
    } else if !matches!(preference, "auto" | "q8_0" | "q4_0" | "f16") {
        Err("Choose Auto, Q8, Q4 or F16 for the CPU cache.".into())
    } else {
        plan_cpu_placement(std::path::Path::new(path), context, 1, quant)
    };
    let blocking_error = match (&inspected, budget) {
        (Err(e), _) => Some(e.clone()),
        (Ok(cpu), Some(limit)) => cpu.check_budget(limit).err(),
        _ => Some("Current free and total system RAM readings are required.".into()),
    };
    let cpu = inspected.ok();
    let target_devices = cpu.as_ref().map(|c| PlannedDeviceSlice {
        node_id: compute["hub_node_id"].as_str().unwrap_or_default().to_owned(),
        display_name: "Hub CPU".into(),
        gpu_label: "System memory".into(),
        assigned_gib: c.required_gib(),
        share_pct: 100,
        is_remote: false,
    }).into_iter().collect();
    SmartFitExecutionPlan {
        resolved_engine_id: "llama_server",
        engine_badge: "llama.cpp · CPU only".into(),
        target_summary: "This hub · CPU".into(),
        target_devices,
        rpc_first_tensor_split: String::new(),
        device_override: Some("none".into()),
        safe_vram_guard_label: "System RAM",
        weights_gib: cpu.as_ref().map_or(0.0, |c| c.weights_gib),
        kv_cache_gib: cpu.as_ref().map_or(0.0, |c| c.state_gib),
        runtime_reserve_gib: cpu.as_ref().map_or(0.0, |c| c.reserve_gib),
        total_vram_needed_gib: 0.0,
        wddm_safe_vram_ceiling_gib: 0.0,
        raw_free_vram_gib: 0.0,
        host_ram_spill_gib: 0.0,
        host_ram_safe_ceiling_gib: budget.unwrap_or_default() as f64 / 1024.0,
        nvme_stream_gib: 0.0,
        resolved_kv_quant: quant,
        context_tokens: cpu.as_ref().map_or(context, |c| c.context_tokens),
        why_chosen: "One sequence on the hub CPU. No GPU allocation or network transfer. Compare this with a split when the model fits in system RAM.".into(),
        cross_scope_suggestion: None,
        mode_alternatives: vec![],
        blocking_error,
        peer_has_synced_model: false,
        uses_wan_peers: false,
        wan_peer_count: 0,
        split_rpc_endpoints: vec![],
        wan_amortization_note: None,
        node_score_summary: vec![],
        split_workload: None,
    }
}

fn hub_native_cpu_plan(path: &str, local: bool, context: u32, compute: &Value) -> SmartFitExecutionPlan {
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};
    type Inspection = (String, u32, Instant, Result<u64, String>);
    static INSPECTION: OnceLock<Mutex<Option<Inspection>>> = OnceLock::new();
    // Reuse the CPU plan's live RAM budget, without invoking the llama.cpp inspector.
    let mut plan = hub_cpu_plan(path, false, context, "auto", compute);
    plan.resolved_engine_id = "rustmesh_native";
    plan.engine_badge = "Rust CPU".into();
    plan.resolved_kv_quant = "f32";
    plan.context_tokens = context;
    plan.why_chosen = "Opt-in Rust CPU decoder: one greedy sequence with F32 KV. Supports standard dense Llama GGUF with GPT2-BPE and a compatible ChatML vocabulary. Resident RAM includes weights, KV and scratch; compatibility is checked again when loading.".into();
    let inspected = if !local || !path.to_ascii_lowercase().ends_with(".gguf") {
        Err("Select an accessible GGUF on this hub to check native RAM and compatibility.".into())
    } else {
        let cached = INSPECTION.get_or_init(|| Mutex::new(None));
        match cached.lock() {
            Ok(mut entry) => {
                if let Some((_, _, _, result)) = entry.as_ref()
                    .filter(|(p, c, at, _)| p == path && *c == context && at.elapsed() < Duration::from_secs(3)) {
                    result.clone()
                } else {
                    let result = rustmesh_core::native::resident_bytes(std::path::Path::new(path), context as usize);
                    *entry = Some((path.into(), context, Instant::now(), result.clone()));
                    result
                }
            }
            Err(_) => Err("Native RAM inspection is unavailable.".into()),
        }
    };
    plan.blocking_error = match inspected {
        Err(error) => Some(error),
        Ok(bytes) => {
            plan.weights_gib = bytes as f64 / 1_073_741_824.0;
            plan.target_devices = vec![PlannedDeviceSlice {
                node_id: compute["hub_node_id"].as_str().unwrap_or_default().into(),
                display_name: "Hub CPU".into(), gpu_label: "System memory".into(),
                assigned_gib: plan.weights_gib, share_pct: 100, is_remote: false,
            }];
            if plan.host_ram_safe_ceiling_gib <= 0.0 {
                Some("Current free and total system RAM readings are required.".into())
            } else if plan.weights_gib > plan.host_ram_safe_ceiling_gib {
                Some(format!("Native resident RAM requires {:.2} GiB; the safe RAM budget is {:.2} GiB.",
                    plan.weights_gib, plan.host_ram_safe_ceiling_gib))
            } else { None }
        }
    };
    plan
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn build_smart_fit_execution_plan(
    model_path: &str,
    file_bytes: u64,
    scope: &LoadTargetScope,
    engine_mode: &str,
    context_tokens: u32,
    kv_quant_pref: &str,
    compute_state: &Value,
    peers: &Value,
    fleet_models: &Value,
    include_wan_rpc: bool,
) -> SmartFitExecutionPlan {
    build_smart_fit_execution_plan_with_workload(
        model_path, file_bytes, scope, engine_mode, context_tokens, kv_quant_pref,
        compute_state, peers, fleet_models, include_wan_rpc, None, true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_smart_fit_execution_plan_with_workload(
    model_path: &str,
    file_bytes: u64,
    scope: &LoadTargetScope,
    engine_mode: &str,
    context_tokens: u32,
    kv_quant_pref: &str,
    compute_state: &Value,
    peers: &Value,
    fleet_models: &Value,
    include_wan_rpc: bool,
    requested_workload: Option<&SplitWorkload>,
    probe_local_file: bool,
) -> SmartFitExecutionPlan {
    if matches!(scope, LoadTargetScope::LocalHubOnly) && engine_mode == "rustmesh_native" {
        return hub_native_cpu_plan(model_path, probe_local_file, context_tokens, compute_state);
    }
    if matches!(scope, LoadTargetScope::LocalHubOnly) && engine_mode == "local_cpu" {
        return hub_cpu_plan(model_path, probe_local_file, context_tokens, kv_quant_pref, compute_state);
    }
    let effective_bytes = resolve_model_bytes(model_path, file_bytes, fleet_models);
    let weights_gib = if effective_bytes > 0 {
        round2(effective_bytes as f64 / 1_073_741_824.0)
    } else {
        0.0
    };
    let is_ftw = model_path.trim().to_ascii_lowercase().ends_with(".ftw");
    let file_leaf = rustmesh_core::cross_os_file_name(model_path.trim());

    let (hub_safe_gib, hub_raw_free_gib, host_ram_safe_gib, hub_yielded) =
        extract_hub_memory_ceilings_gib(compute_state);
    let hub_stale = !hub_sample_fresh(compute_state);
    let thermal_limit = compute_state.pointer("/thermal_thresholds_c/auto_yield").and_then(Value::as_u64);
    let thermal_ok = |temp: u64| thermal_limit.is_none_or(|limit| temp < limit);
    let hub_usable = hub_gpu_available(compute_state);
    let hub_safe_gib = if hub_usable { hub_safe_gib } else { 0.0 };
    let hub_gpu_label = compute_state
        .pointer("/local_gpu/device")
        .or_else(|| compute_state.pointer("/local_gpu/name"))
        .or_else(|| {
            compute_state
                .get("local_gpus")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(|g| g.get("name").or_else(|| g.get("device")))
        })
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Local Hub GPU")
        .to_string();
    let hub_os_family = compute_state
        .get("os_family")
        .or_else(|| compute_state.pointer("/local_host/os_family"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(std::env::consts::OS)
        .to_string();
    let hub_active_requests = compute_state
        .pointer("/live_workloads/active_count")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let hub_guard_label = extract_hub_vram_guard_label(compute_state, &hub_gpu_label);
    let hub_node_id = peers
        .get("hub_node_id")
        .and_then(Value::as_str)
        .unwrap_or("primary-hub")
        .to_string();

    let hub_cards = extract_hub_gpu_cards(compute_state, hub_safe_gib, &hub_gpu_label, hub_yielded);
    let coop_hub_safe_gib = if hub_yielded {
        0.0
    } else if hub_cards.len() >= 2 {
        round2(hub_cards.iter().map(|c| c.safe_vram_gib).sum::<f64>())
    } else {
        hub_safe_gib
    };

    let all_peers = placement_peers(peers, compute_state);
    let eligible_rpc_peers: Vec<&PeerFitSummary> = all_peers
        .iter()
        .filter(|p| p.is_cooperative_rpc_eligible())
        .collect();
    let coop_peers_safe_gib: f64 = eligible_rpc_peers.iter().map(|p| p.safe_vram_gib).sum();
    let pooled_coop_safe_gib = round2(coop_hub_safe_gib + coop_peers_safe_gib);

    // Pre-compute local vs pooled mode candidate feasibility for transparent side-by-side comparison
    let (local_kv_q, local_kv_gib, local_kv_tightened) =
        resolve_kv_quant_for_ceiling(kv_quant_pref, weights_gib, context_tokens, hub_safe_gib);
    let local_total_gib = round2(weights_gib + local_kv_gib);

    let (pool_kv_q, pool_kv_gib, _) = resolve_kv_quant_for_ceiling(
        kv_quant_pref,
        weights_gib,
        context_tokens,
        pooled_coop_safe_gib,
    );
    let pool_total_gib = round2(weights_gib + pool_kv_gib);

    let min_coop_rpc_peers = if hub_yielded { 2 } else { 1 };
    let fits_local_pure_vram = !is_ftw
        && !hub_yielded && hub_usable && hub_safe_gib > local_kv_gib
        && weights_gib > 0.0 && local_total_gib <= hub_safe_gib;
    let fits_coop_pure_vram = !is_ftw
        && eligible_rpc_peers.len() >= min_coop_rpc_peers
        && weights_gib > 0.0 && pool_total_gib <= pooled_coop_safe_gib;
    let fits_freetoken_hybrid = !hub_yielded && hub_usable && hub_safe_gib >= 1.0
        && weights_gib > 0.0 && local_total_gib <= round2(hub_safe_gib + host_ram_safe_gib);

    match scope {
        LoadTargetScope::LocalHubOnly => {
            let requested = engine_mode.trim();
            let chosen_mode = match requested {
                "local_gpu" => "local_gpu",
                "freetoken_qstar" => "freetoken_qstar",
                "magnitude_3tier" => "magnitude_3tier",
                // Even if legacy "pooled_rpc" was left selected, LocalHubOnly NEVER spills onto remote peers!
                _ => {
                    if is_ftw {
                        "freetoken_qstar"
                    } else if fits_local_pure_vram {
                        "local_gpu"
                    } else if fits_freetoken_hybrid {
                        "freetoken_qstar"
                    } else {
                        "magnitude_3tier"
                    }
                }
            };

            let cross_scope_suggestion =
                if !fits_local_pure_vram && fits_coop_pure_vram && weights_gib > 0.05 {
                    Some(format!(
                        "Fits in pure pooled VRAM ({pool_total_gib:.1} / {pooled_coop_safe_gib:.1} GiB) across Hub + {} Peer(s) -> Switch to Cooperative Mesh Split",
                        eligible_rpc_peers.len()
                    ))
                } else {
                    None
                };

            let kv_spills_to_host_ram = chosen_mode == "freetoken_qstar" && hub_safe_gib <= local_kv_gib;
            let mut host_ram_spill_gib = 0.0;
            let mut nvme_stream_gib = 0.0;
            let mut blocking_error = if effective_bytes == 0 {
                Some("Select a model with a verified size before launching.".to_string())
            } else if !hub_usable {
                Some("Fresh GPU telemetry and thermal clearance are required on the hub.".to_owned())
            } else if hub_safe_gib <= local_kv_gib && !kv_spills_to_host_ram {
                Some(format!("The hub has {hub_safe_gib:.2} GiB available. The {local_kv_gib:.2} GiB cache leaves no room for GPU weights."))
            } else {
                None
            };

            let (resolved_engine_id, engine_badge, why_chosen) = match chosen_mode {
                "freetoken_qstar" => {
                    let hot_vram = if kv_spills_to_host_ram {
                        (hub_safe_gib - 0.5).max(0.0).min(weights_gib)
                    } else {
                        (hub_safe_gib - local_kv_gib).max(0.0).min(weights_gib)
                    };
                    host_ram_spill_gib = if kv_spills_to_host_ram {
                        round2(local_kv_gib + (weights_gib - hot_vram).max(0.0))
                    } else {
                        round2((weights_gib - hot_vram).max(0.0))
                    };
                    if hub_yielded {
                        blocking_error = Some(
                            "Primary Hub GPU is currently in Yield mode. Disable Yield or pick Single Remote Machine."
                                .to_string(),
                        );
                    } else if host_ram_spill_gib > host_ram_safe_gib {
                        blocking_error = Some(format!(
                            "Model weights + KV ({local_total_gib:.2} GiB) exceed Hub {hub_guard_label} + safe Host RAM ({:.2} GiB). Switch Placement to Magnitude 3-Tier NVMe or reduce context.",
                            hub_safe_gib + host_ram_safe_gib
                        ));
                    }
                    let why = if kv_spills_to_host_ram {
                        format!(
                            "Giant KV cache ({local_kv_gib:.2} GiB at {}K context) exceeds single-Hub {hub_guard_label} ({hub_safe_gib:.2} GiB); keeping {hot_vram:.2} GiB of weights hot on GPU and spilling KV cache to unswapped Host RAM ({host_ram_spill_gib:.2} / {host_ram_safe_gib:.1} GiB safe RAM; slower on deep context reads, 0 remote peers).",
                            context_tokens / 1024
                        )
                    } else if requested == "freetoken_qstar" {
                        format!(
                            "Explicit GPU+RAM Hybrid on Primary Hub (FreeToken q*): {hot_vram:.2} GiB hot layers/experts + {local_kv_gib:.2} GiB {local_kv_q} KV in {hub_guard_label} ({hub_safe_gib:.2} GiB ceiling) + {host_ram_spill_gib:.2} GiB in unswapped Host RAM ({host_ram_safe_gib:.1} GiB safe ceiling; 0 remote peers)."
                        )
                    } else {
                        format!(
                            "Exceeds single-Hub {hub_guard_label} ({weights_gib:.2} GiB weights + {local_kv_gib:.2} GiB {local_kv_q} KV = {local_total_gib:.2} GiB > {hub_safe_gib:.2} GiB ceiling); keeping execution strictly on This Machine via FreeToken q* ({hot_vram:.2} GiB hot GPU cache + {host_ram_spill_gib:.2} GiB unswapped Host RAM)."
                        )
                    };
                    (
                        "freetoken_qstar",
                        if kv_spills_to_host_ram {
                            "GPU + Host RAM KV (FreeToken q*)".to_string()
                        } else {
                            "FreeToken q* (Local GPU + Host RAM)".to_string()
                        },
                        why,
                    )
                }
                "magnitude_3tier" => {
                    let hot_vram = (hub_safe_gib - local_kv_gib).max(0.0).min(weights_gib);
                    let rem_after_vram = (weights_gib - hot_vram).max(0.0);
                    host_ram_spill_gib = round2(rem_after_vram.min(host_ram_safe_gib));
                    nvme_stream_gib = round2((rem_after_vram - host_ram_spill_gib).max(0.0));
                    if hub_yielded {
                        blocking_error = Some(
                            "Primary Hub GPU is currently in Yield mode. Disable Yield or pick Single Remote Machine."
                                .to_string(),
                        );
                    }
                    let why = format!(
                        "3-Tier Direct-IO on Primary Hub: {hot_vram:.2} GiB GPU VRAM + {host_ram_spill_gib:.2} GiB unswapped Host RAM + {nvme_stream_gib:.2} GiB Direct-IO NVMe stream ({local_kv_gib:.2} GiB {local_kv_q} KV; 0 remote peers)."
                    );
                    (
                        "magnitude_3tier",
                        "Magnitude 3-Tier (Local GPU + RAM + NVMe)".to_string(),
                        why,
                    )
                }
                _ => {
                    if hub_yielded {
                        blocking_error = Some(
                            "Primary Hub GPU is currently yielded to co-tenant workloads. Resume Hub GPU or choose Single Remote Machine."
                                .to_string(),
                        );
                    } else if weights_gib > 0.05 && local_total_gib > hub_safe_gib + 0.05 {
                        let deficit = round2((local_total_gib - hub_safe_gib).max(0.01));
                        blocking_error = Some(format!(
                            "Pure Local GPU mode needs {local_total_gib:.2} GiB ({weights_gib:.2} GiB weights + {local_kv_gib:.2} GiB KV), exceeding Hub {hub_guard_label} ({hub_safe_gib:.2} GiB) by {deficit:.2} GiB. Switch Placement to Auto / FreeToken q* or choose Cooperative Mesh Split."
                        ));
                    }
                    let kv_note = if local_kv_tightened {
                        format!("{local_kv_q} KV (auto-tightened >=78% VRAM)")
                    } else {
                        format!("{local_kv_q} KV")
                    };
                    let why = if weights_gib <= 0.05 {
                        format!(
                            "Pinned strictly to Primary Hub ({hub_gpu_label}, {hub_safe_gib:.2} GiB {hub_guard_label} ceiling, {kv_note} @ {}K context; never loads on remote peers).",
                            context_tokens / 1024
                        )
                    } else if local_total_gib <= hub_safe_gib + 0.05 {
                        format!(
                            "Fits 100% inside Primary Hub {hub_guard_label}: {weights_gib:.2} GiB weights + {local_kv_gib:.2} GiB {kv_note} = {local_total_gib:.2} GiB <= {hub_safe_gib:.2} GiB safe ceiling (0 GiB RAM/NVMe spill, 0 remote peers)."
                        )
                    } else {
                        let deficit = round2((local_total_gib - hub_safe_gib).max(0.01));
                        format!(
                            "Manual Pure Local GPU override: {weights_gib:.2} GiB weights + {local_kv_gib:.2} GiB {kv_note} = {local_total_gib:.2} GiB exceeds {hub_guard_label} ceiling ({hub_safe_gib:.2} GiB) by {deficit:.2} GiB."
                        )
                    };
                    (
                        "llama_server",
                        "llama-server (Primary Hub GPU)".to_string(),
                        why,
                    )
                }
            };

            let assigned_vram = if chosen_mode == "llama_server" || chosen_mode == "local_gpu" {
                local_total_gib
            } else {
                local_total_gib.min(hub_safe_gib)
            };

            let mode_alternatives = build_mode_verdicts(
                chosen_mode,
                weights_gib,
                local_kv_gib,
                local_kv_q,
                local_total_gib,
                hub_safe_gib,
                hub_guard_label,
                hub_yielded,
                host_ram_safe_gib,
                nvme_stream_gib,
                fits_local_pure_vram,
                fits_coop_pure_vram,
                fits_freetoken_hybrid,
                eligible_rpc_peers.len(),
                pooled_coop_safe_gib,
                pool_total_gib,
                true,
            );

            SmartFitExecutionPlan {
                resolved_engine_id,
                engine_badge,
                target_summary: format!("Hub ({hub_gpu_label})"),
                target_devices: vec![PlannedDeviceSlice {
                    node_id: hub_node_id,
                    display_name: "Primary Hub".to_string(),
                    gpu_label: hub_gpu_label,
                    assigned_gib: round2(assigned_vram),
                    share_pct: 100,
                    is_remote: false,
                }],
                rpc_first_tensor_split: String::new(),
                device_override: None,
                safe_vram_guard_label: hub_guard_label,
                weights_gib,
                kv_cache_gib: local_kv_gib,
                runtime_reserve_gib: 0.0,
                total_vram_needed_gib: local_total_gib,
                wddm_safe_vram_ceiling_gib: hub_safe_gib,
                raw_free_vram_gib: hub_raw_free_gib,
                host_ram_spill_gib,
                host_ram_safe_ceiling_gib: host_ram_safe_gib,
                nvme_stream_gib,
                resolved_kv_quant: local_kv_q,
                context_tokens,
                why_chosen,
                cross_scope_suggestion,
                mode_alternatives,
                blocking_error,
                peer_has_synced_model: true,
                uses_wan_peers: false,
                wan_peer_count: 0,
                split_rpc_endpoints: Vec::new(),
                wan_amortization_note: None,
                node_score_summary: Vec::new(),
                split_workload: None,
            }
        }

        LoadTargetScope::RemotePeer(target_nid) => {
            let matched_peer = all_peers.iter().find(|p| {
                p.node_id.eq_ignore_ascii_case(target_nid)
                    || p.display_name.eq_ignore_ascii_case(target_nid)
            });

            if let Some(peer) = matched_peer {
                let peer_guard_label =
                    rustmesh_core::vram_guard_label_for_os(&peer.os_family, peer.is_uma);
                let (p_kv_q, p_kv_gib, p_kv_tight) = resolve_kv_quant_for_ceiling(
                    kv_quant_pref,
                    weights_gib,
                    context_tokens,
                    peer.safe_vram_gib,
                );
                let p_total_gib = round2(weights_gib + p_kv_gib);
                let synced = if model_path.trim().is_empty() {
                    false
                } else {
                    check_peer_has_model(model_path, peer, fleet_models)
                };

                let blocking_error = if effective_bytes == 0 {
                    Some("Remote placement requires a verified model size.".to_string())
                } else if !peer.healthy {
                    Some("The remote peer needs a healthy authenticated connection.".into())
                } else if peer.http_error {
                    Some(format!(
                        "Remote peer '{}' reported a failed HTTP tunnel.",
                        peer.display_name
                    ))
                } else if peer.stale {
                    Some(format!(
                        "Remote peer '{}' has no current heartbeat. Wait for fresh QUIC heartbeat before launching.",
                        peer.display_name
                    ))
                } else if !model_path.trim().is_empty() && !synced {
                    Some(format!(
                        "Model '{file_leaf}' is not synced to '{}' yet. Click 'Sync Model to {} First' below.",
                        peer.display_name, peer.display_name
                    ))
                } else if peer.safe_vram_gib <= p_kv_gib || p_total_gib > peer.safe_vram_gib {
                    let deficit = round2((p_total_gib - peer.safe_vram_gib).max(0.01));
                    Some(format!(
                        "Needs {p_total_gib:.2} GiB ({weights_gib:.2} GiB weights + {p_kv_gib:.2} GiB {p_kv_q} KV), exceeding {}'s {peer_guard_label} ({:.2} GiB) by {deficit:.2} GiB.",
                        peer.display_name, peer.safe_vram_gib
                    ))
                } else {
                    None
                };

                let kv_note = if p_kv_tight {
                    format!("{p_kv_q} KV (auto-tightened >=78% VRAM)")
                } else {
                    format!("{p_kv_q} KV")
                };
                let why_chosen = if weights_gib <= 0.05 {
                    format!(
                        "Dedicated remote execution on '{}' ({}, {:.2} GiB {peer_guard_label}, {}, {kv_note}; 0 Hub GPU VRAM used).",
                        peer.display_name, peer.gpu_label, peer.safe_vram_gib, peer.rtt_label()
                    )
                } else {
                    format!(
                        "100% remote GPU execution on '{}' ({}): {weights_gib:.2} GiB weights + {p_kv_gib:.2} GiB {kv_note} = {p_total_gib:.2} GiB vs {:.2} GiB {peer_guard_label} (QUIC OpenAI tunnel, 0 per-token LAN RPC hops, 0 Hub VRAM used).",
                        peer.display_name, peer.gpu_label, peer.safe_vram_gib
                    )
                };

                let mode_alternatives = vec![
                    ModeCandidateVerdict {
                        mode_id: "remote_peer_quic",
                        label: "Single Remote Peer (QUIC OpenAI Tunnel)",
                        accepted: blocking_error.is_none(),
                        selected: true,
                        reason: if let Some(ref err) = blocking_error {
                            err.clone()
                        } else {
                            format!(
                                "Selected: runs natively on '{}' ({:.2} GiB {peer_guard_label}, {}) with zero Hub GPU footprint.",
                                peer.display_name, peer.safe_vram_gib, peer.rtt_label()
                            )
                        },
                    },
                    ModeCandidateVerdict {
                        mode_id: "local_gpu",
                        label: "Local Hub Pure VRAM (llama-server)",
                        accepted: fits_local_pure_vram,
                        selected: false,
                        reason: format!(
                            "Not selected because 'Single Remote Machine' is active (Primary Hub {hub_guard_label} ceiling: {hub_safe_gib:.2} GiB)."
                        ),
                    },
                    ModeCandidateVerdict {
                        mode_id: "pooled_rpc",
                        label: "Cooperative Mesh RPC Split (Hub + Peers)",
                        accepted: fits_coop_pure_vram,
                        selected: false,
                        reason: format!(
                            "Pooled safe VRAM across {} eligible LAN/WAN RPC peer(s){}: {pooled_coop_safe_gib:.2} GiB.",
                            eligible_rpc_peers.len(),
                            if hub_yielded { " (Hub Yielded)" } else { " + Hub" }
                        ),
                    },
                ];

                SmartFitExecutionPlan {
                    resolved_engine_id: "remote_peer_quic",
                    engine_badge: "Remote llama-server (QUIC Tunnel)".to_string(),
                    target_summary: format!("Remote: {} ({})", peer.display_name, peer.gpu_label),
                    target_devices: vec![PlannedDeviceSlice {
                        node_id: peer.node_id.clone(),
                        display_name: peer.display_name.clone(),
                        gpu_label: peer.gpu_label.clone(),
                        assigned_gib: p_total_gib,
                        share_pct: 100,
                        is_remote: true,
                    }],
                    rpc_first_tensor_split: String::new(),
                    device_override: None,
                    safe_vram_guard_label: peer_guard_label,
                    weights_gib,
                    kv_cache_gib: p_kv_gib,
                    runtime_reserve_gib: 0.0,
                    total_vram_needed_gib: p_total_gib,
                    wddm_safe_vram_ceiling_gib: peer.safe_vram_gib,
                    raw_free_vram_gib: peer.total_vram_gib,
                    host_ram_spill_gib: 0.0,
                    host_ram_safe_ceiling_gib: 0.0,
                    nvme_stream_gib: 0.0,
                    resolved_kv_quant: p_kv_q,
                    context_tokens,
                    why_chosen,
                    cross_scope_suggestion: None,
                    mode_alternatives,
                    blocking_error,
                    peer_has_synced_model: synced,
                    uses_wan_peers: false,
                    wan_peer_count: 0,
                    split_rpc_endpoints: Vec::new(),
                    wan_amortization_note: None,
                    node_score_summary: Vec::new(),
                    split_workload: None,
                }
            } else {
                SmartFitExecutionPlan {
                    resolved_engine_id: "remote_peer_quic",
                    engine_badge: "Remote llama-server (QUIC Tunnel)".to_string(),
                    target_summary: "Remote Machine (None Selected)".to_string(),
                    target_devices: Vec::new(),
                    rpc_first_tensor_split: String::new(),
                    device_override: None,
                    safe_vram_guard_label: hub_guard_label,
                    weights_gib,
                    kv_cache_gib: local_kv_gib,
                    runtime_reserve_gib: 0.0,
                    total_vram_needed_gib: local_total_gib,
                    wddm_safe_vram_ceiling_gib: 0.0,
                    raw_free_vram_gib: 0.0,
                    host_ram_spill_gib: 0.0,
                    host_ram_safe_ceiling_gib: 0.0,
                    nvme_stream_gib: 0.0,
                    resolved_kv_quant: local_kv_q,
                    context_tokens,
                    why_chosen: "Choose an enrolled online remote peer above to evaluate remote VRAM fit and model cache status.".to_string(),
                    cross_scope_suggestion: None,
                    mode_alternatives: Vec::new(),
                    blocking_error: Some(
                        "No online remote peer selected. Enrol a node in Deploy Node Agents or switch to This Machine (Primary Hub).".to_string(),
                    ),
                    peer_has_synced_model: false,
                    uses_wan_peers: false,
                    wan_peer_count: 0,
                    split_rpc_endpoints: Vec::new(),
                    wan_amortization_note: None,
                    node_score_summary: Vec::new(),
                    split_workload: None,
                }
            }
        }

        LoadTargetScope::CooperativeMesh => {
            // Share model-aware placement and workload settings with daemon admission.
            let mut all_candidates: Vec<NodeSplitCandidate> =
                Vec::with_capacity(hub_cards.len() + all_peers.len());
            let mut gpu_label_by_id: BTreeMap<String, String> = BTreeMap::new();

            if !hub_yielded {
                let multi_hub = hub_cards.len() >= 2;
                for card in &hub_cards {
                    let cid = if multi_hub {
                        format!("{hub_node_id}-gpu{}", card.gpu_idx)
                    } else {
                        hub_node_id.clone()
                    };
                    let disp = if multi_hub {
                        format!("Primary Hub (GPU {})", card.gpu_idx)
                    } else {
                        "Primary Hub".to_string()
                    };
                    gpu_label_by_id.insert(cid.clone(), card.name.clone());
                    all_candidates.push(NodeSplitCandidate {
                        node_id: cid,
                        display_name: disp,
                        is_hub: true,
                        os_family: hub_os_family.clone(),
                        gpu_model: card.name.clone(),
                        remote_addr: "127.0.0.1".to_string(),
                        connection_route: "local_hub".to_string(),
                        rpc_endpoint: None,
                        safe_vram_gib: card.safe_vram_gib,
                        total_vram_gib: card.total_vram_gib,
                        mem_bandwidth_gbps: card.mem_bandwidth_gbps,
                        fp16_tflops: card.fp16_tflops,
                        rtt_ms: 0.0,
                        link_bandwidth_gbps: 0.0,
                        quic_rates: Default::default(),
                        packet_loss_ratio: None,
                        gpu_temp_c: card.gpu_temp_c,
                        gpu_util_pct: card.gpu_util_pct,
                        active_requests: hub_active_requests,
                        healthy: hub_usable && thermal_ok(u64::from(card.gpu_temp_c)),
                        stale: hub_stale,
                        has_tunnel_error: false,
                    });
                }
            }

            for p in &all_peers {
                gpu_label_by_id.insert(p.node_id.clone(), p.gpu_label.clone());
                all_candidates.push(NodeSplitCandidate {
                    node_id: p.node_id.clone(),
                    display_name: p.display_name.clone(),
                    is_hub: false,
                    os_family: p.os_family.clone(),
                    gpu_model: p.gpu_label.clone(),
                    remote_addr: p.remote_addr.clone(),
                    connection_route: p.connection_route.clone(),
                    rpc_endpoint: if p.rpc_reserved { None } else { p.rpc_endpoint.clone() },
                    safe_vram_gib: p.safe_vram_gib,
                    total_vram_gib: p.total_vram_gib,
                    mem_bandwidth_gbps: p.mem_bandwidth_gbps,
                    fp16_tflops: p.fp16_tflops,
                    rtt_ms: p.rtt_ms,
                    link_bandwidth_gbps: p.link_bandwidth_gbps,
                    quic_rates: p.quic_rates,
                    packet_loss_ratio: p.packet_loss_ratio,
                    gpu_temp_c: p.gpu_temp_c,
                    gpu_util_pct: p.gpu_util_pct,
                    active_requests: p.active_requests,
                    healthy: p.healthy,
                    stale: p.stale,
                    has_tunnel_error: p.has_tunnel_error,
                });
            }

            let policy = if include_wan_rpc {
                SplitPolicy::IncludeWanPool
            } else {
                SplitPolicy::AutoTrafficAware
            };
            let graph_scratch_gib = if weights_gib > 0.05 {
                round2((0.45 + weights_gib * 0.045).clamp(0.5, 4.5))
            } else {
                0.0
            };
            let plan_model_gib = weights_gib;
            let plan_overhead_gib = round2(pool_kv_gib + graph_scratch_gib);

            let mut split_workload = requested_workload.cloned().unwrap_or_else(|| {
                cooperative_workload(context_tokens, pool_kv_q, engine_mode)
            });
            split_workload.context_tokens = context_tokens;
            split_workload.kv_bits = cooperative_workload(context_tokens, pool_kv_q, engine_mode).kv_bits;
            split_workload.cooperative = true;
            split_workload.normalise();
            let model_path = std::path::Path::new(model_path);
            let local_layout = probe_local_file && model_path.is_file();
            let mut split_plan = if local_layout {
                plan_model_split(
                    &all_candidates,
                    model_path,
                    plan_model_gib,
                    policy,
                    &split_workload,
                )
            } else {
                // A size-only inventory preview remains available before a local artefact exists.
                plan_traffic_aware_split(
                    &all_candidates,
                    plan_model_gib,
                    plan_overhead_gib,
                    policy,
                )
            };
            if let Some(free_mib) = compute_state.pointer("/local_host/free_ram_mib").and_then(Value::as_f64) {
                split_plan.check_host_memory(free_mib / 1024.0);
            }
            let has_model_layout = split_plan.layout.is_some();
            let full_fleet_scores = split_plan.all_node_scores.clone();

            // When the user explicitly chose Cooperative Mesh Split with AutoTrafficAware
            // (`include_wan_rpc == false`) and Local Hub (or 1 yielded peer) alone fits the
            // model, pool Hub + eligible LAN peers through the same planner without pulling in
            // WAN peers unnecessarily.
            let mut wan_only_awaiting_opt_in = false;
            if !local_layout
                && !include_wan_rpc
                && !split_plan.uses_wan_peers
                && split_plan.rpc_peers_ordered.len() < min_coop_rpc_peers
            {
                let lan_only_candidates: Vec<NodeSplitCandidate> = all_candidates
                    .iter()
                    .filter(|c| c.is_hub || !is_wan_candidate(c))
                    .cloned()
                    .collect();
                let eligible_lan_rpc_count = lan_only_candidates
                    .iter()
                    .filter(|c| {
                        !c.is_hub
                            && c.healthy
                            && !c.stale
                            && !c.has_tunnel_error
                            && c.rpc_endpoint
                                .as_deref()
                                .is_some_and(|s| !s.trim().is_empty())
                            && c.safe_vram_gib >= MIN_ELIGIBLE_SAFE_VRAM_GIB
                    })
                    .count();
                if eligible_lan_rpc_count >= min_coop_rpc_peers {
                    split_plan = plan_traffic_aware_split(
                        &lan_only_candidates,
                        plan_model_gib,
                        plan_overhead_gib,
                        SplitPolicy::IncludeWanPool,
                    );
                } else if eligible_rpc_peers.len() >= min_coop_rpc_peers {
                    wan_only_awaiting_opt_in = true;
                }
            }

            let slices: Vec<PlannedDeviceSlice> = split_plan
                .stages
                .iter()
                .map(|st| {
                    let gpu_label = gpu_label_by_id
                        .get(&st.node_id)
                        .cloned()
                        .unwrap_or_else(|| "GPU".to_string());
                    let assigned = if has_model_layout || weights_gib > 0.05 {
                        round2(st.assigned_gib)
                    } else {
                        0.0
                    };
                    PlannedDeviceSlice {
                        node_id: st.node_id.clone(),
                        display_name: st.display_name.clone(),
                        gpu_label,
                        assigned_gib: assigned,
                        share_pct: st.share_pct.round().clamp(0.0, 100.0) as u32,
                        is_remote: !st.is_hub,
                    }
                })
                .collect();

            let rpc_first_tensor_split = split_plan.rpc_first_tensor_split.clone();
            let split_rpc_endpoints = split_plan.rpc_peers_ordered.clone();
            let selected_peer_n = split_rpc_endpoints.len();
            let uses_wan_peers = split_plan.uses_wan_peers;
            let wan_peer_count = split_plan.wan_amortization.wan_peer_count;

            let wan_amortization_note = if split_plan.uses_wan_peers {
                let wa = &split_plan.wan_amortization;
                let delay = if wa.max_wan_rtt_ms.is_finite() && wa.max_wan_rtt_ms > 0.0 {
                    format!("reported maximum RTT {:.2} ms", wa.max_wan_rtt_ms)
                } else {
                    "RTT unavailable".to_owned()
                };
                Some(format!("{} WAN connections · {delay}. Batching and speculation require runtime validation.", wa.wan_peer_count))
            } else {
                None
            };

            let node_score_summary: Vec<(String, f64, bool)> = full_fleet_scores
                .iter()
                .filter(|s| s.eligible)
                .map(|s| (s.display_name.clone(), s.composite_score, s.is_wan))
                .collect();

            let peer_only = hub_yielded
                || (has_model_layout && split_plan.ok && slices.iter().all(|s| s.is_remote));
            let device_override = if peer_only {
                (!split_rpc_endpoints.is_empty()).then(|| {
                    (0..selected_peer_n)
                        .map(|i| format!("RPC{i}"))
                        .collect::<Vec<_>>()
                        .join(",")
                })
            } else {
                None
            };

            let engine_badge = if peer_only && !hub_yielded {
                let routes = if uses_wan_peers {
                    format!(" · {wan_peer_count} WAN")
                } else {
                    String::new()
                };
                format!("llama-server --rpc ({selected_peer_n} remote GPUs{routes} · local GPU excluded)")
            } else if hub_yielded {
                if uses_wan_peers {
                    format!(
                        "llama-server --rpc ({selected_peer_n} Remote Peer{} · {wan_peer_count} WAN · Hub Yielded)",
                        if selected_peer_n == 1 { "" } else { "s" }
                    )
                } else {
                    format!(
                        "llama-server --rpc ({selected_peer_n} Remote Peer{} · Hub Yielded)",
                        if selected_peer_n == 1 { "" } else { "s" }
                    )
                }
            } else if uses_wan_peers {
                format!(
                    "llama-server --rpc (Hub + {selected_peer_n} Peer{} · {wan_peer_count} WAN)",
                    if selected_peer_n == 1 { "" } else { "s" }
                )
            } else {
                format!(
                    "llama-server --rpc (Hub + {selected_peer_n} Peer{})",
                    if selected_peer_n == 1 { "" } else { "s" }
                )
            };

            let stale_limit = rustmesh_core::PEER_HEARTBEAT_STALE_SECS;
            let mut cross_scope_suggestion = None;
            let blocking_error = if is_ftw {
                cross_scope_suggestion =
                    Some("Switch to This Machine + FreeToken q*".to_string());
                Some(
                    "'.ftw' bundles require FreeToken q* execution on Primary Hub rather than ggml-rpc splitting."
                        .to_string(),
                )
            } else if hub_yielded && eligible_rpc_peers.len() < 2 {
                if let Some(only_peer) = eligible_rpc_peers.first() {
                    cross_scope_suggestion = Some(format!(
                        "Switch to Single Remote Machine ({})",
                        only_peer.display_name
                    ));
                    Some(format!(
                        "Primary Hub GPU is yielded and only 1 eligible RPC peer ('{}') is ready. Cooperative Mesh Split with Hub Yielded requires >= 2 eligible RPC peers -- switch to Single Remote Machine to run 100% on '{}'.",
                        only_peer.display_name, only_peer.display_name
                    ))
                } else {
                    let excluded = all_peers.len();
                    Some(if excluded > 0 {
                        format!(
                            "Primary Hub GPU is yielded and 0 of {excluded} peer(s) qualify for cooperative RPC splitting (requires >= 2 peers with active RPC tunnel, zero tunnel errors, safe VRAM >= 0.50 GiB, and heartbeat <= {stale_limit}s)."
                        )
                    } else {
                        "Primary Hub GPU is yielded and no remote RPC peers are enrolled yet. Connect >= 2 RPC peers or resume Hub GPU.".to_string()
                    })
                }
            } else if eligible_rpc_peers.is_empty() {
                let excluded = all_peers.len();
                Some(if excluded > 0 {
                    format!(
                        "0 of {excluded} peer(s) qualify for cooperative RPC splitting (requires active RPC tunnel, zero tunnel errors, safe VRAM >= 0.50 GiB, and heartbeat <= {stale_limit}s)."
                    )
                } else {
                    "No remote RPC peers are enrolled yet. Connect an RPC peer or switch to This Machine (Primary Hub).".to_string()
                })
            } else if !split_plan.ok {
                Some(split_plan.rationale.clone())
            } else if wan_only_awaiting_opt_in && weights_gib > 0.05 {
                cross_scope_suggestion = Some("Switch to This Machine (Primary Hub)".to_string());
                Some(
                    "Model fits on Primary Hub and 0 LAN RPC peers are available. Enable 'Include WAN Peers' above to split across WAN peers, or switch to This Machine (Primary Hub)."
                        .to_string(),
                )
            } else if !split_plan.fits_in_selected_vram && has_model_layout {
                Some(split_plan.rationale.clone())
            } else if weights_gib > 0.05 && !split_plan.fits_in_selected_vram {
                let deficit = round2(split_plan.host_ram_spill_gib);
                if !hub_yielded {
                    cross_scope_suggestion =
                        Some("Switch to Local Hub + FreeToken q*".to_string());
                }
                let safe_cap_gib =
                    round2(split_plan.pooled_selected_vram_gib * SAFE_VRAM_UTILIZATION_RATIO);
                Some(format!(
                    "Pooled safe VRAM deficit of {deficit:.2} GiB: needs {:.2} GiB ({weights_gib:.2} GiB weights + {plan_overhead_gib:.2} GiB {pool_kv_q} KV/graph), exceeding 90%-capped pooled safe VRAM ({safe_cap_gib:.2} GiB across {:.2} GiB pool). Cooperative Mesh never silently spills to Host RAM.",
                    split_plan.required_vram_gib, split_plan.pooled_selected_vram_gib
                ))
            } else {
                None
            };

            let why_chosen = if hub_yielded && eligible_rpc_peers.len() < 2 {
                "Hub GPU is yielded; waiting for at least 2 healthy LAN/WAN remote RPC peers to form a remote-only cooperative split.".to_string()
            } else if eligible_rpc_peers.is_empty() {
                "Waiting for at least 1 healthy LAN/WAN RPC tunnel peer to form a traffic-aware cooperative tensor/layer split.".to_string()
            } else {
                split_plan.rationale.clone()
            };

            let selected_pool_safe_gib = if split_plan.pooled_selected_vram_gib > 0.05 {
                split_plan.pooled_selected_vram_gib
            } else {
                pooled_coop_safe_gib
            };

            let (gpu_weights_gib, kv_state_gib, runtime_reserve_gib) = split_plan
                .layout
                .as_ref()
                .map(|layout| {
                    (
                        layout.weights_gib,
                        layout.kv_and_state_gib,
                        (split_plan.kv_and_graph_overhead_gib - layout.kv_and_state_gib).max(0.0),
                    )
                })
                .unwrap_or((weights_gib, pool_kv_gib, graph_scratch_gib));

            let mut mode_alternatives = build_mode_verdicts(
                "pooled_rpc",
                weights_gib,
                pool_kv_gib,
                pool_kv_q,
                local_total_gib,
                hub_safe_gib,
                hub_guard_label,
                hub_yielded,
                host_ram_safe_gib,
                0.0,
                fits_local_pure_vram,
                fits_coop_pure_vram,
                fits_freetoken_hybrid,
                eligible_rpc_peers.len(),
                selected_pool_safe_gib,
                split_plan.required_vram_gib,
                false,
            );
            if local_layout {
                if let Some(mode) = mode_alternatives.iter_mut().find(|m| m.mode_id == "pooled_rpc") {
                    mode.accepted = split_plan.ok && split_plan.fits_in_selected_vram;
                    mode.reason.clone_from(&split_plan.rationale);
                }
            }

            SmartFitExecutionPlan {
                resolved_engine_id: "llama_server_rpc",
                engine_badge,
                target_summary: format!("Cooperative Mesh ({} GPUs)", slices.len()),
                target_devices: slices,
                rpc_first_tensor_split,
                device_override,
                safe_vram_guard_label: hub_guard_label,
                // The allocation bar deducts the host portion before drawing GPU weights.
                weights_gib: gpu_weights_gib + split_plan.host_ram_spill_gib,
                kv_cache_gib: kv_state_gib,
                runtime_reserve_gib,
                total_vram_needed_gib: if has_model_layout || weights_gib > 0.05 {
                    split_plan.required_vram_gib
                } else {
                    pool_total_gib
                },
                wddm_safe_vram_ceiling_gib: selected_pool_safe_gib,
                raw_free_vram_gib: round2(
                    if peer_only { 0.0 } else { hub_raw_free_gib } + coop_peers_safe_gib,
                ),
                host_ram_spill_gib: split_plan.host_ram_spill_gib,
                host_ram_safe_ceiling_gib: host_ram_safe_gib,
                nvme_stream_gib: 0.0,
                resolved_kv_quant: pool_kv_q,
                context_tokens,
                why_chosen,
                cross_scope_suggestion,
                mode_alternatives,
                blocking_error,
                peer_has_synced_model: true,
                uses_wan_peers,
                wan_peer_count,
                split_rpc_endpoints,
                wan_amortization_note,
                node_score_summary,
                split_workload: Some(split_workload),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_mode_verdicts(
    selected_mode: &str,
    weights_gib: f64,
    kv_gib: f64,
    kv_q: &str,
    local_total_gib: f64,
    hub_safe_gib: f64,
    hub_guard_label: &str,
    hub_yielded: bool,
    host_ram_safe_gib: f64,
    nvme_stream_gib: f64,
    fits_local_pure_vram: bool,
    fits_coop_pure_vram: bool,
    fits_freetoken_hybrid: bool,
    eligible_rpc_count: usize,
    pooled_coop_safe_gib: f64,
    pool_total_gib: f64,
    local_scope_locked: bool,
) -> Vec<ModeCandidateVerdict> {
    let local_sel = selected_mode == "local_gpu" || selected_mode == "llama_server";
    let pool_sel = selected_mode == "pooled_rpc" || selected_mode == "llama_server_rpc";
    let ft_sel = selected_mode == "freetoken_qstar";
    let mag_sel = selected_mode == "magnitude_3tier";
    let stale_limit = rustmesh_core::PEER_HEARTBEAT_STALE_SECS;

    let local_reason = if hub_yielded {
        "Rejected: Primary Hub GPU is currently yielded to co-tenant workloads.".to_string()
    } else if fits_local_pure_vram {
        format!(
            "Fits 100% in Primary Hub {hub_guard_label} ({local_total_gib:.2} GiB <= {hub_safe_gib:.2} GiB ceiling; lowest latency)."
        )
    } else {
        let def = round2((local_total_gib - hub_safe_gib).max(0.0));
        format!(
            "Rejected for pure Hub VRAM: needs {local_total_gib:.2} GiB ({weights_gib:.2} GiB + {kv_gib:.2} GiB {kv_q} KV), exceeding {hub_safe_gib:.2} GiB {hub_guard_label} ceiling by {def:.2} GiB."
        )
    };

    let pool_reason = if eligible_rpc_count == 0 {
        format!(
            "Rejected: 0 eligible LAN/WAN RPC peers (active tunnel, safe VRAM >= 0.50 GiB, fresh <={stale_limit}s heartbeat)."
        )
    } else if hub_yielded && eligible_rpc_count < 2 {
        "Rejected: Hub is yielded and only 1 RPC peer is ready (use Single Remote Machine or >= 2 RPC peers)."
            .to_string()
    } else if fits_coop_pure_vram {
        let topo_lbl = if hub_yielded {
            format!("{eligible_rpc_count} remote RPC peers (Hub Yielded)")
        } else {
            format!("Hub + {eligible_rpc_count} LAN/WAN RPC peer(s)")
        };
        if local_scope_locked && !pool_sel {
            format!(
                "Eligible ({pool_total_gib:.2} / {pooled_coop_safe_gib:.2} GiB across {topo_lbl}), kept opt-in because 'This Machine (Primary Hub)' is selected."
            )
        } else {
            format!(
                "Fits in pure pooled VRAM ({pool_total_gib:.2} / {pooled_coop_safe_gib:.2} GiB) across {topo_lbl}."
            )
        }
    } else {
        let def = round2((pool_total_gib - pooled_coop_safe_gib).max(0.0));
        format!(
            "Rejected: exceeds pooled safe VRAM ({pooled_coop_safe_gib:.2} GiB) by {def:.2} GiB across {eligible_rpc_count} RPC peer(s)."
        )
    };

    let ft_reason = if hub_yielded {
        "Rejected: Primary Hub GPU is currently yielded.".to_string()
    } else if fits_freetoken_hybrid {
        format!(
            "Fits in Hub GPU ({hub_safe_gib:.1} GiB {hub_guard_label}) + unswapped DDR Host RAM ({host_ram_safe_gib:.1} GiB safe) via closed-form q* co-execution."
        )
    } else {
        format!(
            "Rejected: weights ({weights_gib:.2} GiB) exceed combined Hub {hub_guard_label} + safe Host RAM ({:.2} GiB).",
            hub_safe_gib + host_ram_safe_gib
        )
    };

    let mag_reason = if hub_yielded {
        "Unavailable while Primary Hub GPU is yielded.".to_string()
    } else if hub_safe_gib <= kv_gib {
        "Insufficient confirmed GPU memory for the cache and weights.".to_string()
    } else if mag_sel {
        format!(
            "Selected: streams {nvme_stream_gib:.2} GiB remaining weights from NVMe."
        )
    } else if fits_local_pure_vram || fits_freetoken_hybrid {
        "Available fallback, but pure VRAM / Host RAM execution avoids NVMe I/O latency."
            .to_string()
    } else {
        "Eligible for ultra-large MoEs exceeding GPU VRAM + Host RAM via Direct-IO NVMe streaming."
            .to_string()
    };

    vec![
        ModeCandidateVerdict {
            mode_id: "local_gpu",
            label: "Local Hub Pure VRAM (llama-server)",
            accepted: fits_local_pure_vram,
            selected: local_sel,
            reason: local_reason,
        },
        ModeCandidateVerdict {
            mode_id: "pooled_rpc",
            label: "Cooperative Mesh RPC Split (Hub + Peers)",
            accepted: fits_coop_pure_vram,
            selected: pool_sel,
            reason: pool_reason,
        },
        ModeCandidateVerdict {
            mode_id: "freetoken_qstar",
            label: "FreeToken q* Hybrid (Local GPU + Host RAM)",
            accepted: fits_freetoken_hybrid,
            selected: ft_sel,
            reason: ft_reason,
        },
        ModeCandidateVerdict {
            mode_id: "magnitude_3tier",
            label: "Magnitude 3-Tier Direct-IO NVMe",
            accepted: !hub_yielded && weights_gib > 0.0 && hub_safe_gib > kv_gib,
            selected: mag_sel,
            reason: mag_reason,
        },
    ]
}
