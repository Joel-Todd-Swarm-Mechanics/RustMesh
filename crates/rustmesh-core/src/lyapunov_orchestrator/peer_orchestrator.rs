//! Unified Lyapunov DPP + Preble + Helix + Llumnix closed-loop peer compute orchestrator.

use super::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerLyapunovVirtualQueues {
    pub node_id: String,
    pub slo_deficit_queue_ms: f64,
    pub thermal_queue_c: f64,
    pub vram_pressure_queue_pct: f64,
    pub ema_decode_tok_s: f64,
    pub ema_turn_ms: f64,
    pub total_turns_observed: u64,
    pub total_prefix_hits: u64,
    #[serde(default)]
    pub last_updated_epoch_s: u64,
}

impl PeerLyapunovVirtualQueues {
    pub fn new(node_id: impl Into<String>) -> Self {
        Self {
            node_id: node_id.into(),
            slo_deficit_queue_ms: 0.0,
            thermal_queue_c: 0.0,
            vram_pressure_queue_pct: 0.0,
            ema_decode_tok_s: 0.0,
            ema_turn_ms: 0.0,
            total_turns_observed: 0,
            total_prefix_hits: 0,
            last_updated_epoch_s: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerOrchestrationRequest {
    pub project_id: String,
    pub model_name: String,
    pub total_model_vram_mib: u64,
    pub total_layers: u32,
    pub estimated_prompt_tokens: u32,
    pub estimated_output_tokens: u32,
    pub slo_budget_ms: u64,
    pub priority: ProjectPriorityTier,
    pub prompt_prefix: String,
    pub coding_or_agentic_workload: bool,
    pub require_local_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerLyapunovScoreBreakdown {
    pub node_id: String,
    pub hostname: String,
    pub gpu_model: String,
    pub eligible: bool,
    pub exclusion_reason: Option<String>,
    pub lyapunov_dpp_objective: f64,
    pub drift_term: f64,
    pub penalty_term: f64,
    pub preble_prefix_hit: bool,
    pub preble_saved_prefill_ms: f64,
    pub helix_max_flow_tok_s: f64,
    pub slo_deficit_queue_ms: f64,
    pub thermal_queue_c: f64,
    pub vram_pressure_queue_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlumnixMigrationAdvice {
    pub recommended: bool,
    pub from_node_id: String,
    pub to_node_id: String,
    pub trigger_reason: String,
    pub estimated_p99_reduction_ms: f64,
    pub recommended_kv_transport: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedPeerOrchestrationDecision {
    pub contract: String,
    pub algorithms: Vec<String>,
    pub lyapunov_control_v: f64,
    pub project_id: String,
    pub model_name: String,
    pub feasible: bool,
    pub selected_primary_node_id: Option<String>,
    pub selected_execution_mode: String,
    pub helix_cluster_max_flow_tok_s: f64,
    pub preble_prefix_hash_hex: String,
    pub pipeline_plan: ParallaxDynamicPipelinePlan,
    pub llumnix_migration_advice: Option<LlumnixMigrationAdvice>,
    pub peer_scores: Vec<PeerLyapunovScoreBreakdown>,
    pub rationale: String,
}

/// Hashes up to 64 KiB of normalized (`\r\n` -> `\n`) prompt prefix via BLAKE3 with zero heap
/// allocations, preventing 512-byte system-header collisions across distinct agent/tool contexts.
pub(crate) fn fnv1a_64_prefix_hash(text: &str) -> u64 {
    let bytes = text.as_bytes();
    let limit = bytes.len().min(65_536);
    let mut hasher = blake3::Hasher::new();
    let mut i = 0usize;
    while i < limit {
        if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
            hasher.update(b"\n");
            i += 2;
        } else {
            let start = i;
            i += 1;
            while i < limit && bytes[i] != b'\r' {
                i += 1;
            }
            hasher.update(&bytes[start..i]);
        }
    }
    let digest = hasher.finalize();
    let b = digest.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[derive(Debug, Clone)]
pub struct UnifiedPeerComputeOrchestrator {
    pub control_v: f64,
    pub peer_queues: BTreeMap<String, PeerLyapunovVirtualQueues>,
    peer_thermal_ceilings_c: BTreeMap<String, u32>,
    pub preble_prefix_peers: BTreeMap<u64, Vec<String>>,
    preble_prefix_lru: BTreeMap<u64, u64>,
    prefix_clock: u64,
    pub total_orchestrations: u64,
    pub total_llumnix_migrations_advised: u64,
}

impl Default for UnifiedPeerComputeOrchestrator {
    fn default() -> Self {
        Self::new()
    }
}

impl UnifiedPeerComputeOrchestrator {
    pub fn new() -> Self {
        Self {
            control_v: 12.0,
            peer_queues: BTreeMap::new(),
            peer_thermal_ceilings_c: BTreeMap::new(),
            preble_prefix_peers: BTreeMap::new(),
            preble_prefix_lru: BTreeMap::new(),
            prefix_clock: 0,
            total_orchestrations: u64::default(),
            total_llumnix_migrations_advised: u64::default(),
        }
    }

    /// Removes all virtual-queue and Preble prefix-affinity state for a forgotten peer (`P2-01`).
    pub fn forget_peer(&mut self, node_id: &str) {
        self.peer_queues.remove(node_id);
        self.peer_thermal_ceilings_c.remove(node_id);
        self.preble_prefix_peers.retain(|h, peers| {
            peers.retain(|id| id != node_id);
            let keep = !peers.is_empty();
            if !keep {
                self.preble_prefix_lru.remove(h);
            }
            keep
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_turn_feedback(
        &mut self,
        node_id: &str,
        observed_latency_ms: f64,
        slo_budget_ms: u64,
        observed_tok_s: f64,
        gpu_temp_c: u32,
        vram_util_pct: f64,
        prompt_prefix: Option<&str>,
    ) {
        let now_s = Utc::now().timestamp().max(0) as u64;
        if !self.peer_queues.contains_key(node_id) && self.peer_queues.len() >= 256 {
            if let Some(evict_id) = self
                .peer_queues
                .iter()
                .min_by_key(|(_, v)| v.last_updated_epoch_s)
                .map(|(k, _)| k.clone())
            {
                self.peer_queues.remove(&evict_id);
            }
        }
        let q = self
            .peer_queues
            .entry(node_id.to_string())
            .or_insert_with(|| PeerLyapunovVirtualQueues::new(node_id));

        // Apply idle-time exponential decay (90s half-life) before canonical Lindley queue update
        // Q(t+1) = max(Q_decayed(t) + arrival - service_budget, 0).
        let idle_secs = if q.last_updated_epoch_s > 0 && now_s > q.last_updated_epoch_s {
            (now_s - q.last_updated_epoch_s) as f64
        } else {
            0.0
        };
        let idle_decay = 0.5f64.powf(idle_secs / 90.0);

        let slo_excess = observed_latency_ms - (slo_budget_ms as f64);
        q.slo_deficit_queue_ms =
            (q.slo_deficit_queue_ms * idle_decay + slo_excess).clamp(0.0, 60_000.0);

        let ceiling_c = self
            .peer_thermal_ceilings_c
            .get(node_id)
            .copied()
            .unwrap_or_else(|| {
                if rustmesh_hw::is_apple_silicon_label(node_id, "") {
                    88
                } else {
                    74
                }
            });
        let soft_baseline_c = (ceiling_c.saturating_sub(6)) as f64;
        let temp_excess = (gpu_temp_c as f64) - soft_baseline_c;
        q.thermal_queue_c = (q.thermal_queue_c * idle_decay + temp_excess).clamp(0.0, 200.0);

        let vram_excess = vram_util_pct - 85.0;
        q.vram_pressure_queue_pct =
            (q.vram_pressure_queue_pct * idle_decay + vram_excess).clamp(0.0, 500.0);

        if observed_tok_s > 0.1 {
            if q.total_turns_observed == 0 || q.ema_decode_tok_s <= 0.0 {
                q.ema_decode_tok_s = observed_tok_s;
            } else {
                q.ema_decode_tok_s = 0.75 * q.ema_decode_tok_s + 0.25 * observed_tok_s;
            }
        }
        if observed_latency_ms > 0.1 {
            if q.total_turns_observed == 0 || q.ema_turn_ms <= 0.0 {
                q.ema_turn_ms = observed_latency_ms;
            } else {
                q.ema_turn_ms = 0.75 * q.ema_turn_ms + 0.25 * observed_latency_ms;
            }
        }
        q.total_turns_observed = q.total_turns_observed.saturating_add(1);
        q.last_updated_epoch_s = now_s;

        if let Some(pref) = prompt_prefix.filter(|s| s.trim().len() >= 16) {
            let h = fnv1a_64_prefix_hash(pref);
            self.prefix_clock = self.prefix_clock.saturating_add(1);
            self.preble_prefix_lru.insert(h, self.prefix_clock);
            let entry = self.preble_prefix_peers.entry(h).or_default();
            if entry.iter().any(|id| id == node_id) {
                q.total_prefix_hits = q.total_prefix_hits.saturating_add(1);
            } else {
                entry.push(node_id.to_string());
                if entry.len() > 4 {
                    entry.remove(0);
                }
            }
            if self.preble_prefix_peers.len() > 2_048 {
                let lru_key = self
                    .preble_prefix_lru
                    .iter()
                    .min_by_key(|(_, &seq)| seq)
                    .map(|(&k, _)| k)
                    .or_else(|| self.preble_prefix_peers.keys().next().copied());
                if let Some(evict_key) = lru_key {
                    self.preble_prefix_peers.remove(&evict_key);
                    self.preble_prefix_lru.remove(&evict_key);
                }
            }
        }
    }

    /// Returns time-decayed closed-loop Lyapunov routing signals `(observed_ewma_tok_s,
    /// slo_deficit_ms, pressure_score)` for `node_id`. Virtual queues decay exponentially
    /// with a 90-second half-life while idle so transiently degraded GPUs naturally recover
    /// without permanent starvation.
    pub fn peer_lyapunov_signals(&self, node_id: &str, now_epoch_s: u64) -> (f64, f64, f64) {
        let Some(q) = self.peer_queues.get(node_id) else {
            return (0.0, 0.0, 0.0);
        };
        if q.total_turns_observed == 0 {
            return (0.0, 0.0, 0.0);
        }
        let idle_secs = if q.last_updated_epoch_s > 0 && now_epoch_s > q.last_updated_epoch_s {
            (now_epoch_s - q.last_updated_epoch_s) as f64
        } else {
            0.0
        };
        // 90s exponential half-life so transient thermal/PCIe/SLO blips heal cleanly
        let decay = 0.5f64.powf(idle_secs / 90.0);
        let slo_q = (q.slo_deficit_queue_ms * decay).max(0.0);
        let pressure_q =
            ((q.thermal_queue_c * 3.0 + q.vram_pressure_queue_pct * 0.6) * decay).max(0.0);
        let eff_tok_s = if q.ema_decode_tok_s.is_finite() && q.ema_decode_tok_s > 0.1 {
            q.ema_decode_tok_s
        } else {
            0.0
        };
        (eff_tok_s, slo_q, pressure_q)
    }

    fn helix_single_peer_flow_tok_s(
        c: &ParallaxNodeRuntimeState,
        model_vram_mib: u64,
        prompt_tokens: u32,
        output_tokens: u32,
    ) -> f64 {
        let model_gb = (model_vram_mib as f64 / 1024.0).max(0.5);
        let bw_tok_s = (c.node.mem_bandwidth_gbps / (model_gb * 0.85)).clamp(2.0, 450.0);
        let eff_tflops =
            c.node.fp16_tflops.max(5.0) * if c.fp16_tensor_unlocked { 1.85 } else { 1.0 };
        let prefill_tok_s = (eff_tflops * 45.0 / model_gb.sqrt()).clamp(50.0, 25_000.0);
        let prefill_s = (prompt_tokens as f64) / prefill_tok_s;
        let decode_s = (output_tokens.max(1) as f64) / bw_tok_s;
        // Single-peer streaming charges request/TTFT network setup (~1.5x RTT) once per turn,
        // NOT once per output token!
        let net_s = if c.node.rtt_ms <= 0.15 {
            0.0
        } else {
            (c.node.rtt_ms / 1_000.0) * 1.5
        };
        let concurrency_div = 1.0 + (c.active_requests as f64) * 0.55;
        let total_s = (prefill_s + decode_s + net_s).max(0.001);
        ((output_tokens.max(1) as f64) / total_s) / concurrency_div
    }

    pub fn orchestrate(
        &mut self,
        req: &PeerOrchestrationRequest,
        candidates: &[ParallaxNodeRuntimeState],
    ) -> UnifiedPeerOrchestrationDecision {
        self.total_orchestrations = self.total_orchestrations.saturating_add(1);

        let prefix_hash = if req.prompt_prefix.trim().len() >= 16 {
            fnv1a_64_prefix_hash(&req.prompt_prefix)
        } else {
            0
        };
        let warm_prefix_peers: Vec<String> = if prefix_hash != 0 {
            self.preble_prefix_peers
                .get(&prefix_hash)
                .cloned()
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let pipeline_plan = plan_parallax_dynamic_pipeline(
            &ParallaxPipelineRequest {
                model_name: req.model_name.clone(),
                total_model_vram_mib: req.total_model_vram_mib,
                total_layers: req.total_layers,
                estimated_prompt_tokens: req.estimated_prompt_tokens,
                coding_or_agentic_workload: req.coding_or_agentic_workload,
                require_local_only: req.require_local_only,
            },
            candidates,
        );

        let priority_mult = match req.priority {
            ProjectPriorityTier::Tier0Realtime => 1.8,
            ProjectPriorityTier::Tier1ForegroundProject => 1.2,
            ProjectPriorityTier::Tier2BackgroundBatch => 0.7,
        };

        let mut scores: Vec<PeerLyapunovScoreBreakdown> = Vec::with_capacity(candidates.len());
        let mut healthy_scores: Vec<(String, f64, f64, u32, u32, bool)> = Vec::new();
        let now_s = Utc::now().timestamp().max(0) as u64;
        let min_solo_vram_mib = req.total_model_vram_mib.saturating_add(1_024);

        for c in candidates {
            let thermal_limit_c = crate::vendor_thermal_guard_ceiling_c(
                &c.node.accelerator_vendor,
                &c.node.gpu_model,
                &c.node.os_family,
            );
            if self.peer_thermal_ceilings_c.len() < 256
                || self.peer_thermal_ceilings_c.contains_key(&c.node.node_id)
            {
                self.peer_thermal_ceilings_c
                    .insert(c.node.node_id.clone(), thermal_limit_c);
            }
            let (_, decayed_slo_q, decayed_pressure_q) =
                self.peer_lyapunov_signals(&c.node.node_id, now_s);
            let vq = self
                .peer_queues
                .get(&c.node.node_id)
                .cloned()
                .unwrap_or_else(|| PeerLyapunovVirtualQueues::new(&c.node.node_id));

            let exclusion = if c.node.accelerator_vendor.eq_ignore_ascii_case("cpu") {
                Some("cpu_only_no_gpu_vram".to_string())
            } else if !c.node.encrypted_tunnel_ready
                && !matches!(
                    c.node.interconnect,
                    crate::InterconnectTier::SameHostNvlinkOrBar1P2p
                )
            {
                Some("unauthenticated_or_unencrypted_tunnel".to_string())
            } else if req.require_local_only
                && matches!(
                    c.node.interconnect,
                    crate::InterconnectTier::WifiOrWanOverlay
                )
            {
                Some("privacy_local_only_blocks_wan_overlay".to_string())
            } else if !c.rpc_healthy {
                Some("rpc_quarantined".to_string())
            } else if c.gpu_temp_c >= thermal_limit_c {
                Some(format!("thermal_guard_{}C", c.gpu_temp_c))
            } else if c.node.usable_vram_mib < 2_048 {
                Some(format!("low_vram_{}MiB", c.node.usable_vram_mib))
            } else if pipeline_plan.execution_strategy == "single_warm_gpu"
                && c.node.usable_vram_mib < min_solo_vram_mib
            {
                Some(format!(
                    "insufficient_single_gpu_vram_{}MiB_need_{}MiB",
                    c.node.usable_vram_mib, min_solo_vram_mib
                ))
            } else {
                None
            };

            let flow_tok_s = Self::helix_single_peer_flow_tok_s(
                c,
                req.total_model_vram_mib,
                req.estimated_prompt_tokens,
                req.estimated_output_tokens,
            );
            let preble_hit = warm_prefix_peers.iter().any(|id| id == &c.node.node_id);
            let est_prefill_ms = (req.estimated_prompt_tokens as f64)
                / (c.node.fp16_tflops.max(10.0) * 0.045).max(1.0);
            let preble_saved_ms = if preble_hit { est_prefill_ms * 0.72 } else { 0.0 };

            let vram_util_after = if c.node.total_vram_or_uma_mib > 0 {
                let used = c.node.total_vram_or_uma_mib.saturating_sub(c.node.usable_vram_mib);
                (((used + req.total_model_vram_mib) as f64)
                    / (c.node.total_vram_or_uma_mib as f64))
                    * 100.0
            } else {
                80.0
            };

            let soft_temp_c = (thermal_limit_c.saturating_sub(9)) as f64;
            let drift_term = (c.active_requests as f64) * 35.0 * priority_mult
                + decayed_slo_q * 0.04 * priority_mult
                + decayed_pressure_q * 1.5
                + ((c.gpu_temp_c as f64) - soft_temp_c).max(0.0) * 3.0
                + (vram_util_after - 85.0).max(0.0) * 6.0;

            let est_turn_ms =
                ((req.estimated_output_tokens.max(1) as f64) / flow_tok_s.max(0.5)) * 1_000.0;
            let net_penalty =
                c.node.rtt_ms * 8.0 + if c.node.link_bandwidth_gbps < 1.0 { 40.0 } else { 0.0 };
            let fits_solo = c.node.usable_vram_mib >= min_solo_vram_mib;
            let fits_solo_penalty = if fits_solo { 0.0 } else { 250.0 };
            let raw_penalty = (est_turn_ms * 0.08 + net_penalty + fits_solo_penalty
                - preble_saved_ms * 0.25)
                .max(0.0);
            let penalty_term = (self.control_v / 10.0) * raw_penalty;
            let total_obj = ((drift_term + penalty_term) * 100.0).round() / 100.0;

            let eligible = exclusion.is_none();
            if eligible {
                healthy_scores.push((
                    c.node.node_id.clone(),
                    total_obj,
                    flow_tok_s,
                    c.gpu_temp_c,
                    c.active_requests,
                    fits_solo,
                ));
            }

            scores.push(PeerLyapunovScoreBreakdown {
                node_id: c.node.node_id.clone(),
                hostname: c.node.hostname.clone(),
                gpu_model: c.node.gpu_model.clone(),
                eligible,
                exclusion_reason: exclusion,
                lyapunov_dpp_objective: total_obj,
                drift_term: (drift_term * 100.0).round() / 100.0,
                penalty_term: (penalty_term * 100.0).round() / 100.0,
                preble_prefix_hit: preble_hit,
                preble_saved_prefill_ms: (preble_saved_ms * 10.0).round() / 10.0,
                helix_max_flow_tok_s: (flow_tok_s * 10.0).round() / 10.0,
                slo_deficit_queue_ms: (vq.slo_deficit_queue_ms * 10.0).round() / 10.0,
                thermal_queue_c: (vq.thermal_queue_c * 10.0).round() / 10.0,
                vram_pressure_queue_pct: (vq.vram_pressure_queue_pct * 10.0).round() / 10.0,
            });
        }

        scores.sort_by(|a, b| {
            b.eligible.cmp(&a.eligible).then_with(|| {
                a.lyapunov_dpp_objective
                    .partial_cmp(&b.lyapunov_dpp_objective)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });
        healthy_scores.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let llumnix_advice = if let Some(best) = healthy_scores.first() {
            // Priority 1: If any RPC-healthy peer just tripped its vendor thermal guard while still
            // holding active requests, immediately emit Llumnix thermal evacuation advice to the coolest peer!
            if let Some(hot_evac) = candidates
                .iter()
                .filter(|c| {
                    let lim = crate::vendor_thermal_guard_ceiling_c(
                        &c.node.accelerator_vendor,
                        &c.node.gpu_model,
                        &c.node.os_family,
                    );
                    c.rpc_healthy
                        && c.node.node_id != best.0
                        && c.gpu_temp_c >= lim
                        && (c.active_requests > 0 || c.gpu_temp_c.saturating_sub(best.3) >= 18)
                })
                .max_by_key(|c| (c.gpu_temp_c, c.active_requests))
            {
                self.total_llumnix_migrations_advised =
                    self.total_llumnix_migrations_advised.saturating_add(1);
                Some(LlumnixMigrationAdvice {
                    recommended: true,
                    from_node_id: hot_evac.node.node_id.clone(),
                    to_node_id: best.0.clone(),
                    trigger_reason: format!(
                        "thermal_imbalance({}C_vs_{}C)_evacuate_hot_gpu",
                        hot_evac.gpu_temp_c, best.3
                    ),
                    estimated_p99_reduction_ms: 420.0,
                    recommended_kv_transport: pipeline_plan.kv_transfer_transport.clone(),
                })
            } else if healthy_scores.len() >= 2 {
                let worst = &healthy_scores[healthy_scores.len() - 1];
                let load_skew = worst.4.saturating_sub(best.4);
                let temp_skew = worst.3.saturating_sub(best.3);
                let obj_gap = worst.1 - best.1;
                if (load_skew >= 2 || temp_skew >= 18) && obj_gap >= 60.0 {
                    self.total_llumnix_migrations_advised =
                        self.total_llumnix_migrations_advised.saturating_add(1);
                    let reason = if temp_skew >= 18 {
                        format!(
                            "thermal_imbalance({}C_vs_{}C)_prevent_boost_throttle",
                            worst.3, best.3
                        )
                    } else {
                        format!(
                            "queue_skew({}_vs_{}_in_flight)_cut_p99_tail",
                            worst.4, best.4
                        )
                    };
                    Some(LlumnixMigrationAdvice {
                        recommended: true,
                        from_node_id: worst.0.clone(),
                        to_node_id: best.0.clone(),
                        trigger_reason: reason,
                        estimated_p99_reduction_ms: ((obj_gap * 3.5).clamp(40.0, 2_500.0) * 10.0)
                            .round()
                            / 10.0,
                        recommended_kv_transport: pipeline_plan.kv_transfer_transport.clone(),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let cluster_max_flow = if pipeline_plan.execution_strategy == "piped_ring_parallel_prp" {
            // Helix (ASPLOS 2025) max-flow bottleneck across the ACTUAL pipeline stages and
            // inter-stage network links (never reading unrelated `healthy_scores` prefix entries).
            let min_stage_flow = pipeline_plan
                .stages
                .iter()
                .map(|stage| {
                    let stage_compute = healthy_scores
                        .iter()
                        .find(|h| h.0 == stage.node_id)
                        .map(|h| h.2)
                        .unwrap_or_else(|| {
                            let stage_gb = (stage.estimated_vram_mib as f64 / 1024.0).max(0.5);
                            (stage.effective_bandwidth_gbps / (stage_gb * 0.85)).clamp(2.0, 450.0)
                        });
                    let link_cap = candidates
                        .iter()
                        .find(|c| c.node.node_id == stage.node_id)
                        .map(|c| {
                            if matches!(
                                c.node.interconnect,
                                crate::InterconnectTier::SameHostNvlinkOrBar1P2p
                            ) {
                                10_000.0
                            } else {
                                // ~32 KB activation + RTT framing per stage hop
                                let wire_ms =
                                    c.node.rtt_ms.max(0.1) + (0.25 / c.node.link_bandwidth_gbps.max(0.05));
                                (1_000.0 / wire_ms).clamp(2.0, 5_000.0)
                            }
                        })
                        .unwrap_or(500.0);
                    stage_compute.min(link_cap)
                })
                .fold(f64::INFINITY, f64::min);
            if min_stage_flow.is_finite() {
                let bubble_factor =
                    (1.0 - pipeline_plan.estimated_prp_bubble_pct / 100.0).clamp(0.4, 1.0);
                ((min_stage_flow * bubble_factor) * 10.0).round() / 10.0
            } else {
                0.0
            }
        } else {
            healthy_scores
                .iter()
                .find(|h| pipeline_plan.execution_strategy != "single_warm_gpu" || h.5)
                .map(|h| (h.2 * 10.0).round() / 10.0)
                .unwrap_or(0.0)
        };

        let selected_primary = if !pipeline_plan.feasible {
            None
        } else if pipeline_plan.execution_strategy == "single_warm_gpu" {
            healthy_scores
                .iter()
                .find(|h| h.5)
                .map(|h| h.0.clone())
                .or_else(|| pipeline_plan.stages.first().map(|s| s.node_id.clone()))
        } else {
            pipeline_plan.stages.first().map(|s| s.node_id.clone())
        };

        let rationale = match (&selected_primary, pipeline_plan.feasible) {
            (Some(primary), true) => format!(
                "Lyapunov-DPP (V={:.1}) + Preble + Helix selected '{}' via '{}' (max_flow={:.1} tok/s, speculator='{}', prefix_hit={}).",
                self.control_v,
                primary,
                pipeline_plan.execution_strategy,
                cluster_max_flow,
                pipeline_plan.recommended_speculator,
                scores
                    .iter()
                    .find(|s| s.node_id == *primary)
                    .map(|s| s.preble_prefix_hit)
                    .unwrap_or(false)
            ),
            _ => pipeline_plan.rationale.clone(),
        };

        UnifiedPeerOrchestrationDecision {
            contract: "rustmesh.unified_peer_orchestrator.v1".into(),
            algorithms: vec![
                "Lyapunov_Drift_Plus_Penalty_EDPP_2025".into(),
                "Preble_ICLR_2025_Distributed_Prefix_Routing".into(),
                "Helix_ASPLOS_2025_MaxFlow_Heterogeneous_Capacity".into(),
                "Llumnix_OSDI_2024_Live_KV_Migration_Trigger".into(),
                "Parallax_and_prima_cpp_PRP_Dynamic_Pipeline".into(),
                "OSDI_2024_VTC_FastServe_MLFQ_EDF_DRF_AIMD".into(),
            ],
            lyapunov_control_v: self.control_v,
            project_id: req.project_id.clone(),
            model_name: req.model_name.clone(),
            feasible: pipeline_plan.feasible,
            selected_primary_node_id: selected_primary,
            selected_execution_mode: pipeline_plan.execution_strategy.clone(),
            helix_cluster_max_flow_tok_s: cluster_max_flow,
            preble_prefix_hash_hex: format!("{prefix_hash:016x}"),
            pipeline_plan,
            llumnix_migration_advice: llumnix_advice,
            peer_scores: scores,
            rationale,
        }
    }

    pub fn preble_warm_peers_for_prefix(&self, prompt_prefix: &str) -> Vec<String> {
        if prompt_prefix.trim().len() < 16 {
            return Vec::new();
        }
        let h = fnv1a_64_prefix_hash(prompt_prefix);
        self.preble_prefix_peers.get(&h).cloned().unwrap_or_default()
    }

    pub fn should_disable_speculation_for_node(&self, node_id: &str, observed_alpha: f64) -> bool {
        if observed_alpha < 0.55 {
            return true;
        }
        self.peer_queues
            .get(node_id)
            .map(|q| q.slo_deficit_queue_ms > 1_500.0 && q.ema_decode_tok_s < 20.0)
            .unwrap_or(false)
    }

    pub fn restore_peer_queues(&mut self, queues: Vec<PeerLyapunovVirtualQueues>, total_orch: u64, total_mig: u64) {
        for q in queues {
            self.peer_queues.insert(q.node_id.clone(), q);
        }
        self.total_orchestrations = self.total_orchestrations.max(total_orch);
        self.total_llumnix_migrations_advised = self.total_llumnix_migrations_advised.max(total_mig);
    }

    pub fn state_snapshot(&self) -> Value {
        json!({
            "contract": "rustmesh.unified_peer_orchestrator.v1",
            "lyapunov_control_v": self.control_v,
            "total_orchestrations": self.total_orchestrations,
            "total_llumnix_migrations_advised": self.total_llumnix_migrations_advised,
            "preble_cached_prefix_entries": self.preble_prefix_peers.len(),
            "peer_virtual_queues": self.peer_queues.values().collect::<Vec<_>>(),
        })
    }
}

