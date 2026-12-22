//! SGLang RadixAttention shared-prefix KV tree, DistServe/Sarathi chunked prefill & Leviathan gamma* optimizer.

use super::*;

// ============================================================================
// 2. SGLANG RADIXATTENTION SHARED-PREFIX KV CACHE TREE (Zheng et al., NeurIPS 2024)
// ============================================================================

const RADIX_CHARS_PER_BLOCK: usize = 64; // ~16 tokens per deterministic KV block

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RadixKvBlockEntry {
    pub block_chain_hash: u64,
    pub parent_hash: Option<u64>,
    pub child_count: u32,
    pub worker_node_id: String,
    pub block_depth: usize,
    pub hit_count: u64,
    pub gdsf_key: f64,
    pub last_access_tick: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadixPrefixMatchVerdict {
    pub total_estimated_tokens: usize,
    pub matched_prefix_tokens: usize,
    pub prefix_hit_ratio: f64,
    pub affinity_worker_node_id: String,
    pub estimated_ttft_speedup_x: f64,
    pub kv_vram_saved_mib: f64,
    pub total_tree_cached_blocks: usize,
}

/// Compressed block-chain Radix Prefix KV Directory with **Cherkasova (1998) `GDSF`** eviction.
/// Routes multi-turn agent requests to the node holding the warmest KV prefix.
/// the worker node already holding the longest shared system/tool/context KV prefix!
#[derive(Debug, Clone)]
pub struct RadixKvPrefixTree {
    max_blocks: usize,
    clock_tick: u64,
    virtual_aging_clock: f64,
    total_lookups: u64,
    total_matched_tokens: u64,
    total_requested_tokens: u64,
    blocks: BTreeMap<u64, RadixKvBlockEntry>,
}

impl Default for RadixKvPrefixTree {
    fn default() -> Self {
        Self::new(8_192)
    }
}

impl RadixKvPrefixTree {
    #[inline]
    pub fn new(max_blocks: usize) -> Self {
        Self {
            max_blocks: max_blocks.max(64),
            clock_tick: 0,
            virtual_aging_clock: 0.0,
            total_lookups: 0,
            total_matched_tokens: 0,
            total_requested_tokens: 0,
            blocks: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn global_hit_ratio(&self) -> f64 {
        if self.total_requested_tokens == 0 {
            0.0
        } else {
            (self.total_matched_tokens as f64) / (self.total_requested_tokens as f64)
        }
    }

    #[inline]
    pub fn cached_block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Computes chained 64-bit FNV-1a hashes across 16-token (`64`-byte) prefix blocks so block `k`
    /// uniquely commits to `(model_family, 0x00, token_sequence[0..=k])`.
    fn chain_block_hashes(model_family: &str, prompt_text: &str) -> Vec<u64> {
        let bytes = prompt_text.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut rolling: u64 = 0xcbf29ce484222325;
        for &b in model_family.as_bytes() {
            rolling ^= b as u64;
            rolling = rolling.wrapping_mul(0x100000001b3);
        }
        // Explicit NUL delimiter prevents ("ab", "cd") and ("a", "bcd") prefix collisions.
        rolling ^= 0u64;
        rolling = rolling.wrapping_mul(0x100000001b3);
        let mut out = Vec::with_capacity(bytes.len().div_ceil(RADIX_CHARS_PER_BLOCK));
        for chunk in bytes.chunks(RADIX_CHARS_PER_BLOCK) {
            for &b in chunk {
                rolling ^= b as u64;
                rolling = rolling.wrapping_mul(0x100000001b3);
            }
            out.push(rolling);
        }
        out
    }

    /// Performs `O(|prefix|)` longest-prefix match and inserts new KV prefix blocks on the chosen node,
    /// evicting cold leaf blocks (`child_count == 0`) via **Cherkasova (1998) `GDSF`**
    /// (`H_i = L + F_i / C_i`, updated strictly on insert/hit!) when capacity is full.
    pub fn match_and_record_prefix(
        &mut self,
        model_family: &str,
        prompt_text: &str,
        default_worker_node: &str,
    ) -> RadixPrefixMatchVerdict {
        self.clock_tick = self.clock_tick.saturating_add(1);
        self.total_lookups = self.total_lookups.saturating_add(1);

        let hashes = Self::chain_block_hashes(model_family, prompt_text);
        let total_tokens = prompt_text.len().div_ceil(4).max(1);
        let mut matched_blocks = 0usize;
        let mut affinity_node = default_worker_node.to_string();

        for h in &hashes {
            if let Some(entry) = self.blocks.get_mut(h) {
                entry.hit_count = entry.hit_count.saturating_add(1);
                entry.last_access_tick = self.clock_tick;
                let depth_cost = (entry.block_depth + 1) as f64;
                entry.gdsf_key =
                    self.virtual_aging_clock + (entry.hit_count as f64) / depth_cost;
                matched_blocks += 1;
                affinity_node = entry.worker_node_id.clone();
            } else {
                break;
            }
        }

        let matched_tokens = if hashes.is_empty() || matched_blocks == 0 {
            0
        } else if matched_blocks >= hashes.len() {
            total_tokens
        } else {
            (matched_blocks * RADIX_CHARS_PER_BLOCK)
                .div_ceil(4)
                .min(total_tokens)
        };
        self.total_matched_tokens = self.total_matched_tokens.saturating_add(matched_tokens as u64);
        self.total_requested_tokens = self.total_requested_tokens.saturating_add(total_tokens as u64);

        // Insert missing suffix blocks onto the affinity worker node
        for (depth, &h) in hashes.iter().enumerate().skip(matched_blocks) {
            let parent_hash = if depth > 0 { Some(hashes[depth - 1]) } else { None };
            if self.blocks.len() >= self.max_blocks {
                // Evict LEAF block (`child_count == 0`) with lowest stored GDSF priority key H_i
                // so interior prefix blocks with live descendants are never orphaned!
                let leaf_victim = self
                    .blocks
                    .iter()
                    .filter(|(&k, v)| v.child_count == 0 && Some(k) != parent_hash)
                    .min_by(|a, b| {
                        a.1.gdsf_key
                            .partial_cmp(&b.1.gdsf_key)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| b.1.block_depth.cmp(&a.1.block_depth))
                    })
                    .map(|(&k, v)| (k, v.gdsf_key, v.parent_hash))
                    .or_else(|| {
                        self.blocks
                            .iter()
                            .filter(|(&k, _)| Some(k) != parent_hash)
                            .min_by(|a, b| {
                                b.1.block_depth.cmp(&a.1.block_depth).then_with(|| {
                                    a.1.gdsf_key
                                        .partial_cmp(&b.1.gdsf_key)
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                })
                            })
                            .map(|(&k, v)| (k, v.gdsf_key, v.parent_hash))
                    });
                if let Some((evict_key, evict_score, victim_parent)) = leaf_victim {
                    self.virtual_aging_clock = self.virtual_aging_clock.max(evict_score);
                    self.blocks.remove(&evict_key);
                    if let Some(p_key) = victim_parent {
                        if let Some(parent_entry) = self.blocks.get_mut(&p_key) {
                            parent_entry.child_count = parent_entry.child_count.saturating_sub(1);
                        }
                    }
                }
            }
            if let Some(p_key) = parent_hash {
                if let Some(parent_entry) = self.blocks.get_mut(&p_key) {
                    parent_entry.child_count = parent_entry.child_count.saturating_add(1);
                }
            }
            let depth_cost = (depth + 1) as f64;
            let init_gdsf = self.virtual_aging_clock + (1.0 / depth_cost);
            self.blocks.insert(
                h,
                RadixKvBlockEntry {
                    block_chain_hash: h,
                    parent_hash,
                    child_count: 0,
                    worker_node_id: affinity_node.clone(),
                    block_depth: depth,
                    hit_count: 1,
                    gdsf_key: init_gdsf,
                    last_access_tick: self.clock_tick,
                },
            );
        }

        let hit_ratio = (matched_tokens as f64) / (total_tokens as f64);
        // Amdahl speedup on prefill TTFT (capped realistically at 8.0x due to final-token attention)
        let ttft_speedup = (1.0 / (1.0 - 0.875 * hit_ratio)).clamp(1.0, 8.0);
        // ~0.125 MiB KV memory saved per cached token on a 27B–35B GQA model
        let saved_mib = (matched_tokens as f64) * 0.125;

        RadixPrefixMatchVerdict {
            total_estimated_tokens: total_tokens,
            matched_prefix_tokens: matched_tokens,
            prefix_hit_ratio: (hit_ratio * 10_000.0).round() / 10_000.0,
            affinity_worker_node_id: affinity_node,
            estimated_ttft_speedup_x: (ttft_speedup * 100.0).round() / 100.0,
            kv_vram_saved_mib: (saved_mib * 100.0).round() / 100.0,
            total_tree_cached_blocks: self.blocks.len(),
        }
    }
}

// ============================================================================
// 3. DISTSERVE DISAGGREGATED PREFILL/DECODE + SARATHI CHUNKED PREFILL GOVERNOR
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionTopologyMode {
    /// Model fits on 1 GPU and prompt prefill will not violate Tier-0 ITL SLO.
    SingleGpuColocated,
    /// Long prefill runs on a secondary LAN GPU and streams
    /// quantized `FP8` KV blocks to the primary GPU so interactive decode stays 100% stall-free.
    DisaggregatedPrefillSecondaryDecodePrimary,
    /// Single model exceeds any single GPU's VRAM: cooperative layer/tensor split across machines
    /// (`RustMesh` mandatory V1 cross-machine execution capability).
    CooperativeCrossMachineModelSplit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisaggregatedAndChunkedPlan {
    pub topology_mode: ExecutionTopologyMode,
    pub prefill_node_id: String,
    pub decode_node_id: String,
    pub sarathi_prefill_chunk_tokens: u32,
    pub estimated_prefill_ttft_ms: f64,
    pub estimated_kv_transfer_ms: f64,
    pub estimated_decode_itl_ms: f64,
    pub tier0_itl_slo_25ms_preserved: bool,
    pub rationale: String,
}

/// Plans **DistServe (`Zhong et al., OSDI 2024`)** Prefill/Decode disaggregation, **Cooperative
/// Cross-Machine Split**, and **Sarathi-Serve (`Agrawal et al., OSDI 2024`)** dynamic chunked prefill.
pub fn plan_disaggregated_prefill_decode_and_sarathi(
    model_weight_gb: f64,
    uncached_prompt_tokens: u32,
    local_free_vram_mib: u64,
    local_fp16_tflops: f64,
    local_bw_gbps: f64,
    secondary_node: Option<(&str, u64, f64, f64, f64, f64)>, // (id, free_mib, tflops, bw_gbps, link_gbps, rtt_ms)
    tier0_decode_active_on_local: bool,
) -> DisaggregatedAndChunkedPlan {
    let weight_mib = (model_weight_gb.max(0.5) * 1_024.0).round() as u64;
    let approx_params_b = (model_weight_gb * 1.75).max(1.0); // Q4_K_M ~ 0.57 GB / B params

    let decode_itl_local_ms = ((model_weight_gb / (local_bw_gbps.max(100.0) * 0.78)) * 1_000.0)
        .clamp(2.5, 250.0);

    // Sarathi-Serve (Agrawal et al., OSDI 2024) stall-free piggybacked chunk budget:
    // Decode_ITL + Time_chunk <= 25 ms Tier-0 TBT SLO when interactive decode is active!
    let chunk_budget_ms = if tier0_decode_active_on_local {
        (25.0 - decode_itl_local_ms).clamp(2.0, 14.0)
    } else {
        14.0
    };
    let max_chunk_f = (((chunk_budget_ms / 1_000.0) * local_fp16_tflops.max(10.0) * 1_000.0)
        / (2.0 * approx_params_b))
        .clamp(128.0, 2_048.0);
    let sarathi_chunk = ((max_chunk_f as u32) / 64).max(2) * 64;
    let actual_chunk_ms = ((2.0 * approx_params_b * (sarathi_chunk as f64))
        / (local_fp16_tflops.max(10.0) * 1_000.0))
        * 1_000.0;

    if let Some((sec_id, sec_free_mib, sec_tflops, sec_bw_gbps, link_gbps, rtt_ms)) = secondary_node
    {
        // Case A: Model does NOT fit on local GPU alone, but fits across Local + Secondary over fast wired LAN!
        if weight_mib + 1_024 > local_free_vram_mib
            && (local_free_vram_mib + sec_free_mib) >= weight_mib + 2_048
            && rtt_ms <= 5.0
            && link_gbps >= 1.0
        {
            let eff_bw = local_bw_gbps.min(sec_bw_gbps) * 0.74;
            // ~16 KiB FP16 activation hidden state per token across `link_gbps`
            let act_wire_decode_ms = (0.016 * 8.0) / link_gbps.max(0.1);
            let split_itl_ms = ((model_weight_gb / eff_bw.max(80.0)) * 1_000.0)
                + (2.0 * rtt_ms)
                + act_wire_decode_ms;
            let prefill_act_wire_ms =
                ((uncached_prompt_tokens as f64) * 0.012 * 8.0) / link_gbps.max(0.1);
            let split_ttft_ms = ((2.0 * approx_params_b * (uncached_prompt_tokens as f64))
                / ((local_fp16_tflops + sec_tflops).max(20.0) * 1_000.0))
                * 1_000.0
                + 4.0 * rtt_ms
                + prefill_act_wire_ms;
            return DisaggregatedAndChunkedPlan {
                topology_mode: ExecutionTopologyMode::CooperativeCrossMachineModelSplit,
                prefill_node_id: format!("primary_hub+{}", sec_id),
                decode_node_id: format!("primary_hub+{}", sec_id),
                sarathi_prefill_chunk_tokens: sarathi_chunk,
                estimated_prefill_ttft_ms: (split_ttft_ms * 100.0).round() / 100.0,
                estimated_kv_transfer_ms: (2.0 * rtt_ms * 100.0).round() / 100.0,
                estimated_decode_itl_ms: (split_itl_ms * 100.0).round() / 100.0,
                tier0_itl_slo_25ms_preserved: split_itl_ms <= 25.0,
                rationale: format!(
                    "Model ({model_weight_gb:.1} GB) exceeds single-node free VRAM; cooperatively shards layers across primary_hub + {sec_id} over {rtt_ms:.2} ms wired LAN."
                ),
            };
        }

        // Case B: DistServe P/D Disaggregation: Tier-0 decode is active on the primary hub AND a large
        // (>2,048 uncached tokens) prompt arrives while secondary GPU has capacity & >=2.5 Gbps LAN!
        if tier0_decode_active_on_local
            && uncached_prompt_tokens >= 2_048
            && sec_free_mib >= weight_mib + 1_024
            && rtt_ms <= 2.5
            && link_gbps >= 2.5
        {
            // FP8 KV payload ~ 0.065 MiB / token on GQA 9B-27B
            let kv_megabits = (uncached_prompt_tokens as f64) * 0.065 * 8.0;
            let kv_xfer_ms = ((kv_megabits / (link_gbps * 1_000.0)) * 1_000.0) + rtt_ms;
            let sec_prefill_ms = ((2.0 * approx_params_b * (uncached_prompt_tokens as f64))
                / (sec_tflops.max(15.0) * 1_000.0))
                * 1_000.0;
            return DisaggregatedAndChunkedPlan {
                topology_mode: ExecutionTopologyMode::DisaggregatedPrefillSecondaryDecodePrimary,
                prefill_node_id: sec_id.to_string(),
                decode_node_id: "primary_hub".to_string(),
                sarathi_prefill_chunk_tokens: sarathi_chunk,
                estimated_prefill_ttft_ms: ((sec_prefill_ms + kv_xfer_ms) * 100.0).round() / 100.0,
                estimated_kv_transfer_ms: (kv_xfer_ms * 100.0).round() / 100.0,
                estimated_decode_itl_ms: (decode_itl_local_ms * 100.0).round() / 100.0,
                tier0_itl_slo_25ms_preserved: decode_itl_local_ms <= 25.0,
                rationale: format!(
                    "DistServe P/D Disaggregation: offloads {uncached_prompt_tokens}-token prefill to {sec_id} and transfers FP8 KV cache in {kv_xfer_ms:.1} ms so Primary Hub Tier-0 decode experiences 0.0 ms prefill interference."
                ),
            };
        }
    }

    let local_prefill_ms = ((2.0 * approx_params_b * (uncached_prompt_tokens as f64))
        / (local_fp16_tflops.max(20.0) * 1_000.0))
        * 1_000.0;
    let colocated_itl_ms = if tier0_decode_active_on_local && uncached_prompt_tokens > 0 {
        decode_itl_local_ms + actual_chunk_ms
    } else {
        decode_itl_local_ms
    };
    DisaggregatedAndChunkedPlan {
        topology_mode: ExecutionTopologyMode::SingleGpuColocated,
        prefill_node_id: "primary_hub".to_string(),
        decode_node_id: "primary_hub".to_string(),
        sarathi_prefill_chunk_tokens: sarathi_chunk,
        estimated_prefill_ttft_ms: (local_prefill_ms * 100.0).round() / 100.0,
        estimated_kv_transfer_ms: 0.0,
        estimated_decode_itl_ms: (colocated_itl_ms * 100.0).round() / 100.0,
        tier0_itl_slo_25ms_preserved: colocated_itl_ms <= 25.0,
        rationale: format!(
            "Co-located single-GPU execution with Sarathi-Serve {sarathi_chunk}-token stall-free prefill chunks preserving <=25 ms Tier-0 ITL."
        ),
    }
}

// ============================================================================
// 4. LEVIATHAN ADAPTIVE SPECULATIVE CONTROLLER & KV ERROR-BOUND QUANTIZER
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativeAndKvQuantSpec {
    pub optimal_draft_tokens_gamma: u8,
    pub expected_leviathan_speedup_x: f64,
    pub eagle3_tree_depth: u8,
    pub eagle3_branching_factor: u8,
    pub eagle3_total_verify_nodes: u8,
    pub expected_eagle3_tree_speedup_x: f64,
    pub speculation_enabled: bool,
    pub kv_cache_dtype: String,
    pub estimated_perplexity_delta: f64,
    pub kv_memory_reduction_ratio: f64,
}

/// Solves both the **Leviathan, Kalman & Matias (ICML 2023)** linear chain equation and the
/// **EAGLE-2 / EAGLE-3 (Li et al., NeurIPS 2024 / 2025)** dynamic context-aware draft-tree
/// geometry `(D in 1..6, k in 1..4, verify_nodes <= 32)` under parallel Tensor-Core verification,
/// disabling speculation automatically ($\gamma^* = 0$) whenever low acceptance $\hat{\alpha}$ would degrade speed!
pub fn optimize_speculative_gamma_and_kv_quant(
    rolling_acceptance_alpha: f64,
    draft_to_target_cost_ratio_c: f64,
    context_tokens: u32,
    precision_sensitive_math_or_code: bool,
) -> SpeculativeAndKvQuantSpec {
    let alpha = rolling_acceptance_alpha.clamp(0.01, 0.99);
    let c = draft_to_target_cost_ratio_c.clamp(0.01, 0.95);

    let mut best_gamma: u8 = 0;
    let mut best_speedup: f64 = 1.0;
    for gamma in 1u8..=8u8 {
        let g = gamma as f64;
        let expected_tokens = (1.0 - alpha.powf(g + 1.0)) / (1.0 - alpha);
        let wall_cost = (g * c) + 1.0;
        let speedup = expected_tokens / wall_cost;
        if speedup > best_speedup + 0.03 {
            best_speedup = speedup;
            best_gamma = gamma;
        }
    }

    // EAGLE-3 feature-level draft tree: k candidates per depth increase layer survival
    // P(accept >= 1 of k) = 1 - (1 - alpha_branch)^k while parallel Tensor-Core attention verifies <= 32 nodes in 1 weight read!
    let mut best_d: u8 = 0;
    let mut best_k: u8 = 1;
    let mut best_nodes: u8 = 1;
    let mut best_tree_speedup: f64 = best_speedup;
    if best_gamma > 0 {
        for d in 2u8..=6u8 {
            for k in 2u8..=4u8 {
                let total_nodes = 1u32 + (d as u32) * (k as u32);
                if total_nodes > 32 {
                    continue;
                }
                // EAGLE-2 / EAGLE-3 pruned beam tree of size `1 + d * k <= 32` (not an exponential k^d tree!):
                // Depth 1 expands `k` children off the verified root without replacement; deeper levels
                // expand `k` total candidates across the top-`m` (`m = min(k, 2)`) scored draft beams,
                // so a deeper level only survives if the accepted parent was among the expanded beams
                // AND one of its `k / m` children matches.
                let p1 = (alpha * 0.92).clamp(0.01, 0.97);
                // Top-k distinct tokens without replacement: sum of decaying top-rank mass bounded by 0.985
                let root_survival = (1.0 - (1.0 - p1).powf(1.0 + (k.saturating_sub(1) as f64) * 0.55))
                    .clamp(p1, 0.985);
                let expanded_beams = (k.min(2)) as f64;
                let children_per_beam = (k as f64) / expanded_beams;
                let parent_in_beam_prob = (expanded_beams / (k as f64)).sqrt().clamp(0.5, 1.0);
                let deeper_branch_p = (alpha * 0.86).clamp(0.01, 0.95);
                let deeper_survival = parent_in_beam_prob
                    * (1.0
                        - (1.0 - deeper_branch_p)
                            .powf(1.0 + (children_per_beam - 1.0).max(0.0) * 0.55));
                let mut expected_accept = 1.0;
                let mut surv_prod = 1.0;
                for level in 1..=d {
                    surv_prod *= if level == 1 {
                        root_survival
                    } else {
                        deeper_survival
                    };
                    expected_accept += surv_prod;
                }
                let eagle_head_cost = (d as f64) * (c * 0.65) + 1.04;
                let tree_speedup = expected_accept / eagle_head_cost;
                if tree_speedup > best_tree_speedup + 0.05 {
                    best_tree_speedup = tree_speedup;
                    best_d = d;
                    best_k = k;
                    best_nodes = total_nodes as u8;
                }
            }
        }
    }

    let (kv_dtype, ppl_delta, mem_ratio) = if context_tokens <= 8_192 && precision_sensitive_math_or_code {
        ("fp16".to_string(), 0.0000, 1.0)
    } else if context_tokens <= 49_152 || precision_sensitive_math_or_code {
        ("q8_0_fp8_e4m3".to_string(), 0.0018, 0.50)
    } else {
        ("q4_0_grouped".to_string(), 0.0046, 0.25)
    };

    SpeculativeAndKvQuantSpec {
        optimal_draft_tokens_gamma: best_gamma,
        expected_leviathan_speedup_x: (best_speedup * 100.0).round() / 100.0,
        eagle3_tree_depth: best_d,
        eagle3_branching_factor: best_k,
        eagle3_total_verify_nodes: best_nodes,
        expected_eagle3_tree_speedup_x: (best_tree_speedup * 100.0).round() / 100.0,
        speculation_enabled: best_gamma > 0,
        kv_cache_dtype: kv_dtype,
        estimated_perplexity_delta: ppl_delta,
        kv_memory_reduction_ratio: mem_ratio,
    }
}


