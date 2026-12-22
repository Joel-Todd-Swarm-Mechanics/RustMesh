//! Peer circuit breakers, hedging budgets, multi-objective KV/load/thermal routing, MoE hybrid offload & latency histograms.

use super::*;

// ============================================================================
// 8. ENTERPRISE ROUTING (SGL-ROUTER / LLM-D / MOONCAKE / PINGORA / KTRANSFORMERS)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CircuitState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerCircuitStatus {
    pub node_id: String,
    pub state: CircuitState,
    pub consecutive_failures: u32,
    pub total_failures: u64,
    pub total_successes: u64,
    pub opened_until_epoch_s: u64,
}

/// Cloudflare `Pingora` / `TensorZero`-inspired per-peer circuit breaker.
/// Trips open after 3 consecutive errors for a 30s cooldown, probes HalfOpen automatically,
/// and never lets a dead LAN peer stall the request path.
#[derive(Debug, Default, Clone)]
pub struct PeerCircuitRegistry {
    peers: BTreeMap<String, PeerCircuitStatus>,
    failure_threshold: u32,
    cooldown_secs: u64,
}

impl PeerCircuitRegistry {
    pub fn new(failure_threshold: u32, cooldown_secs: u64) -> Self {
        Self {
            peers: BTreeMap::new(),
            failure_threshold: failure_threshold.max(1),
            cooldown_secs: cooldown_secs.max(5),
        }
    }

    pub fn is_admitted(&self, node_id: &str, now_epoch_s: u64) -> bool {
        match self.peers.get(node_id) {
            None => true,
            Some(st) => match st.state {
                CircuitState::Closed | CircuitState::HalfOpen => true,
                CircuitState::Open => now_epoch_s >= st.opened_until_epoch_s,
            },
        }
    }

    pub fn effective_state(&self, node_id: &str, now_epoch_s: u64) -> CircuitState {
        match self.peers.get(node_id) {
            None => CircuitState::Closed,
            Some(st) => {
                if st.state == CircuitState::Open && now_epoch_s >= st.opened_until_epoch_s {
                    CircuitState::HalfOpen
                } else {
                    st.state
                }
            }
        }
    }

    pub fn forget_peer(&mut self, node_id: &str) {
        self.peers.remove(node_id);
    }

    fn cap_peer_entries(&mut self, incoming_id: &str) {
        if !self.peers.contains_key(incoming_id) && self.peers.len() >= 256 {
            let evict = self
                .peers
                .iter()
                .find(|(_, st)| st.state == CircuitState::Closed)
                .map(|(k, _)| k.clone())
                .or_else(|| self.peers.keys().next().cloned());
            if let Some(id) = evict {
                self.peers.remove(&id);
            }
        }
    }

    pub fn record_success(&mut self, node_id: &str) {
        self.cap_peer_entries(node_id);
        let entry = self
            .peers
            .entry(node_id.to_string())
            .or_insert_with(|| PeerCircuitStatus {
                node_id: node_id.to_string(),
                state: CircuitState::Closed,
                consecutive_failures: 0,
                total_failures: 0,
                total_successes: 0,
                opened_until_epoch_s: 0,
            });
        entry.consecutive_failures = 0;
        entry.total_successes = entry.total_successes.saturating_add(1);
        entry.state = CircuitState::Closed;
        entry.opened_until_epoch_s = 0;
    }

    pub fn record_failure(&mut self, node_id: &str, now_epoch_s: u64) -> CircuitState {
        self.cap_peer_entries(node_id);
        let entry = self
            .peers
            .entry(node_id.to_string())
            .or_insert_with(|| PeerCircuitStatus {
                node_id: node_id.to_string(),
                state: CircuitState::Closed,
                consecutive_failures: 0,
                total_failures: 0,
                total_successes: 0,
                opened_until_epoch_s: 0,
            });
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        entry.total_failures = entry.total_failures.saturating_add(1);
        if entry.consecutive_failures >= self.failure_threshold {
            entry.state = CircuitState::Open;
            entry.opened_until_epoch_s = now_epoch_s.saturating_add(self.cooldown_secs);
        }
        entry.state
    }

    pub fn open_count(&self, now_epoch_s: u64) -> usize {
        self.peers
            .values()
            .filter(|s| s.state == CircuitState::Open && now_epoch_s < s.opened_until_epoch_s)
            .count()
    }

    pub fn snapshot(&self, now_epoch_s: u64) -> Vec<PeerCircuitStatus> {
        self.peers
            .values()
            .map(|s| {
                let mut cloned = s.clone();
                cloned.state = self.effective_state(&s.node_id, now_epoch_s);
                cloned
            })
            .collect()
    }
}

/// Token-bucket adaptive hedge controller (`TensorZero` / `Pingora` pattern) that caps speculative
/// duplicate dispatches to <= 5% of total traffic so slowdowns never cause a load-doubling spiral.
#[derive(Debug, Clone)]
pub struct HedgeBudgetController {
    tokens: f64,
    max_tokens: f64,
    refill_per_request: f64,
    hedges_granted: u64,
    hedges_denied: u64,
}

impl Default for HedgeBudgetController {
    fn default() -> Self {
        Self::new(5.0, 0.05)
    }
}

impl HedgeBudgetController {
    pub fn new(max_tokens: f64, refill_per_request: f64) -> Self {
        Self {
            tokens: max_tokens.min(2.0),
            max_tokens: max_tokens.max(1.0),
            refill_per_request: refill_per_request.clamp(0.01, 0.25),
            hedges_granted: 0,
            hedges_denied: 0,
        }
    }

    pub fn observe_request(&mut self) {
        self.tokens = (self.tokens + self.refill_per_request).min(self.max_tokens);
    }

    pub fn try_acquire_hedge(&mut self) -> bool {
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            self.hedges_granted = self.hedges_granted.saturating_add(1);
            true
        } else {
            self.hedges_denied = self.hedges_denied.saturating_add(1);
            false
        }
    }

    pub fn stats(&self) -> (u64, u64, f64) {
        (self.hedges_granted, self.hedges_denied, (self.tokens * 100.0).round() / 100.0)
    }
}

/// Candidate inference endpoint scored by the Multi-Objective KV/Load/Thermal/Tensor Router
/// (`sgl-router` + `llm-d` + `Mooncake` + FP16 Tensor Core prefill acceleration model).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiObjectiveRouteCandidate {
    pub node_id: String,
    pub base_url: String,
    pub holds_model_warm: bool,
    pub prefix_hit_ratio: f64,
    pub active_in_flight_requests: u32,
    pub gpu_temp_c: u32,
    pub gpu_util_pct: u32,
    pub rtt_ms: f64,
    pub mem_bandwidth_gbps: f64,
    #[serde(default)]
    pub fp16_tflops: f64,
    #[serde(default)]
    pub fp16_tensor_unlocked: bool,
    /// Closed-loop measured decode throughput EWMA (`tok/s`) from `UnifiedPeerComputeOrchestrator`
    /// (`0.0` when no turns have been observed yet -> uses static hardware bandwidth only).
    #[serde(default)]
    pub observed_ewma_tok_s: f64,
    /// Time-decayed Lyapunov SLO-deficit virtual queue (`ms`) accumulated from recent latency misses.
    #[serde(default)]
    pub lyapunov_slo_deficit_ms: f64,
    /// Time-decayed Lyapunov thermal + VRAM pressure virtual queue score.
    #[serde(default)]
    pub lyapunov_pressure_score: f64,
    pub circuit_admitted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiObjectiveRouteVerdict {
    pub chosen_node_id: String,
    pub chosen_base_url: String,
    pub cost_score: f64,
    pub thermal_spill_triggered: bool,
    pub kv_cache_affinity_used: bool,
    #[serde(default)]
    pub lyapunov_dpp_applied: bool,
    pub ordered_failover_chain: Vec<String>,
    pub rationale: String,
}

/// Scores every admitted candidate using the `sgl-router` / `llm-d` / `Mooncake` multi-objective
/// cost function: `RemainingPrefill + QueueLoad + ThermalThrottlePenalty + NetworkHopCost`.
/// Automatically sheds load off hot GPUs (`>= 74C`) onto cooler LAN peers!
pub fn select_best_kv_load_thermal_peer(
    candidates: &[MultiObjectiveRouteCandidate],
    prompt_tokens: u32,
    priority: ProjectPriorityTier,
) -> Option<MultiObjectiveRouteVerdict> {
    let empty = std::collections::BTreeSet::new();
    select_best_kv_load_thermal_peer_with_limits(candidates, prompt_tokens, priority, 74, 70, &empty)
}

/// Multi-objective KV + load + thermal peer router enforcing live operator thermal limits
/// (`thermal_hot_c`, `thermal_warn_c`) and sticky Schmitt-trigger `latched_nodes` so a GPU in
/// thermal cooldown never receives routed work over cool peers until it cools `<= thermal_resume_c`.
pub fn select_best_kv_load_thermal_peer_with_limits(
    candidates: &[MultiObjectiveRouteCandidate],
    prompt_tokens: u32,
    priority: ProjectPriorityTier,
    thermal_hot_c: u32,
    thermal_warn_c: u32,
    latched_nodes: &std::collections::BTreeSet<String>,
) -> Option<MultiObjectiveRouteVerdict> {
    let mut scored: Vec<(&MultiObjectiveRouteCandidate, f64, bool, bool)> = candidates
        .iter()
        .filter(|c| c.circuit_admitted)
        .map(|c| {
            let uncached_tokens = (prompt_tokens.max(32) as f64) * (1.0 - c.prefix_hit_ratio.clamp(0.0, 0.99));
            // Higher-bandwidth GPUs drain decode faster; unlocked FP16/BF16 Tensor Cores (up to 2x TFLOPS)
            // cut long-prompt prefill latency by 25-55% when uncached_tokens >= 512!
            let bw_norm = (1_008.0 / c.mem_bandwidth_gbps.max(64.0)).clamp(0.5, 4.0);
            let prefill_tensor_factor = if uncached_tokens >= 512.0 && c.fp16_tflops > 0.0 {
                let effective_tflops = if c.fp16_tensor_unlocked {
                    (c.fp16_tflops * 1.15).max(120.0)
                } else {
                    c.fp16_tflops
                };
                // Baseline RTX 4090 stock FP16 Tensor ~165 TFLOPS -> unlocked 329 TFLOPS gives ~0.68x prefill cost!
                (165.0 / effective_tflops.max(20.0)).clamp(0.55, 2.2)
            } else {
                bw_norm
            };
            let prefill_cost = (uncached_tokens * 0.25) * (0.5 * bw_norm + 0.5 * prefill_tensor_factor);
            let cold_model_penalty = if c.holds_model_warm { 0.0 } else { 450.0 };
            // sgl-router anti-hotspotting queue penalty
            let queue_cost = (c.active_in_flight_requests as f64) * 220.0 + (c.gpu_util_pct as f64) * 1.5;
            // Strict thermal guard + sticky cooldown latch: once >= thermal_hot_c OR latched,
            // heavily shed work to cool peers until cooled <= thermal_resume_c.
            let is_latched = latched_nodes.contains(&c.node_id);
            let thermal_hot = is_latched || c.gpu_temp_c >= thermal_hot_c;
            let thermal_penalty = if thermal_hot {
                match priority {
                    ProjectPriorityTier::Tier0Realtime => 240.0,
                    ProjectPriorityTier::Tier1ForegroundProject => 1_500.0,
                    ProjectPriorityTier::Tier2BackgroundBatch => 3_000.0,
                }
            } else if c.gpu_temp_c >= thermal_warn_c {
                120.0
            } else {
                0.0
            };
            let hop_cost = c.rtt_ms.max(0.0) * 18.0;
            // Closed-loop Lyapunov Drift-Plus-Penalty (empirical slowdown + SLO deficit + pressure):
            // Automatically shifts traffic off silently throttled/PCIe-starved GPUs based on real measured tok/s!
            let empirical_slowdown_cost = if c.observed_ewma_tok_s.is_finite() && c.observed_ewma_tok_s > 0.1 {
                (((60.0 / c.observed_ewma_tok_s.clamp(4.0, 240.0)) - 1.0).max(0.0) * 180.0).min(600.0)
            } else {
                0.0
            };
            let slo_deficit_cost = if c.lyapunov_slo_deficit_ms.is_finite() {
                (c.lyapunov_slo_deficit_ms.max(0.0) * 0.06).min(600.0)
            } else {
                0.0
            };
            let pressure_cost = if c.lyapunov_pressure_score.is_finite() {
                c.lyapunov_pressure_score.clamp(0.0, 400.0)
            } else {
                0.0
            };
            let lyapunov_cost = empirical_slowdown_cost + slo_deficit_cost + pressure_cost;
            let total = prefill_cost
                + cold_model_penalty
                + queue_cost
                + thermal_penalty
                + hop_cost
                + lyapunov_cost;
            (c, (total * 100.0).round() / 100.0, thermal_hot, lyapunov_cost > 0.5)
        })
        .collect();

    if scored.is_empty() {
        return None;
    }
    // Hard thermal partition (`P1-05`): non-latched cool peers (`thermal_hot == false`) ALWAYS sort
    // strictly ahead of thermally tripped/latched GPUs (`thermal_hot == true`), even for Tier-0
    // realtime requests with warm model or KV hits, falling back to hot GPUs only when zero cool peers exist!
    scored.sort_by(|a, b| {
        a.2.cmp(&b.2)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.0.node_id.cmp(&b.0.node_id))
    });
    let (best, best_score, best_hot, _) = scored[0];
    let any_other_hot = scored.iter().skip(1).any(|(_, _, hot, _)| *hot);
    let any_lyapunov_active = scored.iter().any(|(_, _, _, lyap)| *lyap);
    let ordered_failover_chain = scored.iter().map(|(c, _, _, _)| c.node_id.clone()).collect();
    Some(MultiObjectiveRouteVerdict {
        chosen_node_id: best.node_id.clone(),
        chosen_base_url: best.base_url.clone(),
        cost_score: best_score,
        thermal_spill_triggered: !best_hot && any_other_hot,
        kv_cache_affinity_used: best.prefix_hit_ratio >= 0.25,
        lyapunov_dpp_applied: any_lyapunov_active,
        ordered_failover_chain,
        rationale: format!(
            "Multi-objective Lyapunov router selected '{}' (score={best_score:.1}, warm={}, kv_hit={:.0}%, queue={}, temp={}C, rtt={:.2}ms, obs_tok_s={:.1}, slo_q={:.0}ms).",
            best.node_id,
            best.holds_model_warm,
            best.prefix_hit_ratio * 100.0,
            best.active_in_flight_requests,
            best.gpu_temp_c,
            best.rtt_ms,
            best.observed_ewma_tok_s,
            best.lyapunov_slo_deficit_ms
        ),
    })
}

/// `KTransformers` + `ik_llama.cpp` + `SGLang HiCache` Hybrid System RAM + GPU MoE Placement Plan.
/// Unlocks 100B–671B Sparse MoE models on a 24 GB GPU + 192 GB DDR5 workstation!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeHybridCpuGpuPlan {
    pub contract: String,
    pub model_id: String,
    pub feasible: bool,
    pub total_model_gb: f64,
    pub active_params_ratio: f64,
    pub vram_pinned_gb: f64,
    pub dram_offloaded_experts_gb: f64,
    pub recommended_n_cpu_moe_layers: u32,
    pub ik_llama_override_tensor_flag: String,
    pub kv_cache_tier_policy: String,
    pub estimated_decode_tok_s: f64,
    pub recommended_engine: String,
    pub rationale: String,
}

#[allow(clippy::too_many_arguments)]
pub fn plan_moe_hybrid_cpu_gpu_offload(
    model_id: &str,
    total_model_gb: f64,
    total_layers: u32,
    active_params_ratio: f64,
    available_vram_gb: f64,
    available_system_ram_gb: f64,
    system_ddr_bandwidth_gbps: f64,
    context_tokens: u32,
) -> MoeHybridCpuGpuPlan {
    let layers = total_layers.max(1);
    let ratio = active_params_ratio.clamp(0.03, 1.0);
    // Attention + MLA + shared experts + TurboQuant/q4_0 KV cache must stay pinned in GPU VRAM
    // (never clamp `attention_plus_shared_gb` down to `available_vram_gb`, which would falsely
    // mark oversized models feasible on tiny GPUs!).
    let kv_gb = ((context_tokens.max(4_096) as f64) * 0.000055).max(0.5);
    let attention_plus_shared_gb = (total_model_gb * 0.14).clamp(2.5, 48.0);
    let min_vram_needed = attention_plus_shared_gb + kv_gb + 1.0;

    let total_mem_gb = available_vram_gb + (available_system_ram_gb * 0.85);
    if total_model_gb + kv_gb > total_mem_gb || available_vram_gb < min_vram_needed {
        return MoeHybridCpuGpuPlan {
            contract: "rustmesh.moe_hybrid_ram_gpu_plan.v1".to_string(),
            model_id: model_id.to_string(),
            feasible: false,
            total_model_gb,
            active_params_ratio: ratio,
            vram_pinned_gb: 0.0,
            dram_offloaded_experts_gb: 0.0,
            recommended_n_cpu_moe_layers: layers,
            ik_llama_override_tensor_flag: String::new(),
            kv_cache_tier_policy: "infeasible_use_tighter_quant_ud_q2_k_xl_or_iq3_ks".to_string(),
            estimated_decode_tok_s: 0.0,
            recommended_engine: "ik_llama_cpp".to_string(),
            rationale: format!(
                "Model '{model_id}' ({total_model_gb:.1} GB + {kv_gb:.1} GB KV) exceeds combined safe VRAM+RAM ({total_mem_gb:.1} GB)."
            ),
        };
    }

    let usable_vram_for_weights = (available_vram_gb - kv_gb - 1.5).max(1.0);
    let vram_pinned_gb = total_model_gb.min(usable_vram_for_weights);
    let dram_offload_gb = (total_model_gb - vram_pinned_gb).max(0.0);
    let offload_frac = (dram_offload_gb / total_model_gb.max(0.1)).clamp(0.0, 1.0);
    let n_cpu_moe = ((layers as f64) * offload_frac).ceil() as u32;
    let ot_flag = if n_cpu_moe == 0 {
        "none_all_layers_fit_in_vram".to_string()
    } else {
        format!("-ot \"blk\\.([0-9]+)\\.ffn_.*_exps\\.=CPU\" --n-cpu-moe {n_cpu_moe}")
    };

    // Active bytes read per token from DDR5 vs VRAM (sparse MoE only reads `active_params_ratio` of experts!)
    let active_dram_gb = dram_offload_gb * ratio;
    let active_vram_gb = vram_pinned_gb * (ratio.max(0.18));
    let dram_time_s = active_dram_gb / (system_ddr_bandwidth_gbps.max(30.0) * 0.72);
    let vram_time_s = active_vram_gb / 760.0;
    let est_tok_s = (1.0 / (dram_time_s + vram_time_s).max(0.005)).min(180.0);

    let kv_policy = if context_tokens >= 32_768 {
        "hicache_L1_vram_q4_0_or_turboquant_L2_dram_spill_L3_nvme".to_string()
    } else {
        "L1_vram_f8_e4m3_or_q4_0_zero_dram_spill".to_string()
    };

    MoeHybridCpuGpuPlan {
        contract: "rustmesh.moe_hybrid_ram_gpu_plan.v1".to_string(),
        model_id: model_id.to_string(),
        feasible: true,
        total_model_gb,
        active_params_ratio: ratio,
        vram_pinned_gb: (vram_pinned_gb * 10.0).round() / 10.0,
        dram_offloaded_experts_gb: (dram_offload_gb * 10.0).round() / 10.0,
        recommended_n_cpu_moe_layers: n_cpu_moe,
        ik_llama_override_tensor_flag: ot_flag,
        kv_cache_tier_policy: kv_policy,
        estimated_decode_tok_s: (est_tok_s * 10.0).round() / 10.0,
        recommended_engine: if dram_offload_gb > 0.0 {
            "ik_llama_cpp_or_ktransformers".to_string()
        } else {
            "llama_server_or_mistral_rs".to_string()
        },
        rationale: format!(
            "Pins {:.1} GB (attention+MLA+KV+hot experts) on GPU and offloads {:.1} GB cold routed MoE experts to {:.0} GB system RAM (--n-cpu-moe {n_cpu_moe}); active DDR5 read {:.2} GB/tok -> ~{:.1} tok/s.",
            vram_pinned_gb, dram_offload_gb, available_system_ram_gb, active_dram_gb, est_tok_s
        ),
    }
}

/// Prometheus-native latency histogram tracking p50/p95/p99 request duration in milliseconds.
pub const LATENCY_BUCKET_BOUNDS_MS: [f64; 10] = [
    15.0, 50.0, 100.0, 250.0, 500.0, 1_000.0, 2_500.0, 5_000.0, 10_000.0, 30_000.0,
];

const LATENCY_EMPIRICAL_WINDOW_CAP: usize = 512;

#[derive(Debug, Clone)]
pub struct LatencyHistogram {
    buckets: [u64; 10],
    count: u64,
    sum_ms: f64,
    samples_ms: std::collections::VecDeque<u64>,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl LatencyHistogram {
    pub fn new() -> Self {
        Self {
            buckets: [0; 10],
            count: 0,
            sum_ms: 0.0,
            samples_ms: std::collections::VecDeque::with_capacity(LATENCY_EMPIRICAL_WINDOW_CAP),
        }
    }

    pub fn observe_ms(&mut self, duration_ms: f64) {
        let d = if duration_ms.is_finite() {
            duration_ms.max(0.0)
        } else {
            0.0
        };
        self.count = self.count.saturating_add(1);
        self.sum_ms += d;
        for (i, &bound) in LATENCY_BUCKET_BOUNDS_MS.iter().enumerate() {
            if d <= bound {
                self.buckets[i] = self.buckets[i].saturating_add(1);
            }
        }
        if self.samples_ms.len() >= LATENCY_EMPIRICAL_WINDOW_CAP {
            self.samples_ms.pop_front();
        }
        self.samples_ms.push_back(d.round() as u64);
    }

    pub fn percentile_upper_bound_ms(&self, q: f64) -> f64 {
        if self.samples_ms.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<u64> = self.samples_ms.iter().copied().collect();
        sorted.sort_unstable();
        let rank = ((sorted.len() as f64) * q.clamp(0.0, 1.0)).ceil() as usize;
        let idx = rank.saturating_sub(1).min(sorted.len() - 1);
        sorted[idx] as f64
    }

    pub fn render_prometheus(&self, metric_name: &str) -> String {
        let mut out = format!(
            "# HELP {metric_name} Request latency histogram in milliseconds.\n\
             # TYPE {metric_name} histogram\n"
        );
        for (i, &bound) in LATENCY_BUCKET_BOUNDS_MS.iter().enumerate() {
            out.push_str(&format!(
                "{metric_name}_bucket{{le=\"{bound:.0}\"}} {}\n",
                self.buckets[i]
            ));
        }
        out.push_str(&format!(
            "{metric_name}_bucket{{le=\"+Inf\"}} {}\n\
             {metric_name}_sum {:.2}\n\
             {metric_name}_count {}\n",
            self.count, self.sum_ms, self.count
        ));
        out
    }
}

