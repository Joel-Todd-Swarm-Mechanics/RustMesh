//! Parallax two-phase dynamic pipeline planner and unified Lyapunov DPP +
//! Preble + Helix + Llumnix + Ordered Chaos peer compute orchestrator.

use std::collections::BTreeMap;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{EnrolledMeshNode, ProjectPriorityTier};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallaxNodeRuntimeState {
    pub node: EnrolledMeshNode,
    pub gpu_temp_c: u32,
    pub active_requests: u32,
    pub rpc_healthy: bool,
    pub fp16_tensor_unlocked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallaxPipelineRequest {
    pub model_name: String,
    pub total_model_vram_mib: u64,
    pub total_layers: u32,
    pub estimated_prompt_tokens: u32,
    pub coding_or_agentic_workload: bool,
    pub require_local_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallaxPipelineStage {
    pub stage_index: u32,
    pub node_id: String,
    pub hostname: String,
    pub gpu_model: String,
    pub role: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub assigned_layers: u32,
    pub estimated_vram_mib: u64,
    pub effective_bandwidth_gbps: f64,
    pub tensor_split_weight: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallaxDynamicPipelinePlan {
    pub contract: String,
    pub model_name: String,
    pub feasible: bool,
    pub execution_strategy: String,
    pub kv_transfer_transport: String,
    pub recommended_speculator: String,
    pub lf_normalisation_required: bool,
    pub keep_warm_recommended: bool,
    pub total_pooled_healthy_vram_mib: u64,
    pub estimated_prp_bubble_pct: f64,
    pub recommended_tensor_split_arg: String,
    pub excluded_nodes: Vec<String>,
    pub stages: Vec<ParallaxPipelineStage>,
    pub rationale: String,
}

/// Two-phase heterogeneous pipeline planner combining:
/// 1. `OpenCPIL/prima.cpp` Piped-Ring Parallelism (`PRP`) & Halda bandwidth/VRAM-balanced sharding.
/// 2. `GradientHQ/parallax` request-time dynamic pipeline selection (routing around hot `>=83C`,
///    quarantined, or saturated GPUs without reloading weights).
/// 3. `NVIDIA NIXL` / `LMCache` KV-transfer transport classification & zero-VRAM `ngram-mod/k4v`
///    speculative decoding selection.
pub fn plan_parallax_dynamic_pipeline(
    req: &ParallaxPipelineRequest,
    candidates: &[ParallaxNodeRuntimeState],
) -> ParallaxDynamicPipelinePlan {
    let mut healthy: Vec<&ParallaxNodeRuntimeState> = Vec::new();
    let mut excluded: Vec<String> = Vec::new();

    for c in candidates {
        if c.node.accelerator_vendor.eq_ignore_ascii_case("cpu") {
            excluded.push(format!("{}(cpu_only_no_gpu_vram)", c.node.node_id));
            continue;
        }
        if !c.node.encrypted_tunnel_ready
            && !matches!(
                c.node.interconnect,
                crate::InterconnectTier::SameHostNvlinkOrBar1P2p
            )
        {
            excluded.push(format!("{}(unauthenticated_or_unencrypted_tunnel)", c.node.node_id));
            continue;
        }
        if req.require_local_only
            && matches!(
                c.node.interconnect,
                crate::InterconnectTier::WifiOrWanOverlay
            )
        {
            excluded.push(format!(
                "{}(privacy_local_only_blocks_wan_overlay)",
                c.node.node_id
            ));
            continue;
        }
        if !c.rpc_healthy {
            excluded.push(format!("{}(rpc_quarantined)", c.node.node_id));
            continue;
        }
        let thermal_limit_c = crate::vendor_thermal_guard_ceiling_c(
            &c.node.accelerator_vendor,
            &c.node.gpu_model,
            &c.node.os_family,
        );
        if c.gpu_temp_c >= thermal_limit_c {
            excluded.push(format!("{}(thermal_guard_{}C)", c.node.node_id, c.gpu_temp_c));
            continue;
        }
        if c.node.usable_vram_mib < 2_048 {
            excluded.push(format!("{}(low_vram_{}MiB)", c.node.node_id, c.node.usable_vram_mib));
            continue;
        }
        healthy.push(c);
    }

    // Score each healthy node by throughput potential discounted by live queue depth & RTT
    let score_node = |c: &ParallaxNodeRuntimeState| -> f64 {
        let bw = c.node.mem_bandwidth_gbps.max(50.0);
        let tflops = c.node.fp16_tflops.max(5.0) * if c.fp16_tensor_unlocked { 1.85 } else { 1.0 };
        let queue_penalty = 1.0 + (c.active_requests as f64) * 0.45;
        let rtt_penalty = 1.0 + (c.node.rtt_ms.max(0.05) / 10.0);
        (bw * 0.65 + tflops * 2.5) / (queue_penalty * rtt_penalty)
    };
    healthy.sort_by(|a, b| {
        score_node(b)
            .partial_cmp(&score_node(a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let total_pooled_vram: u64 = healthy.iter().map(|c| c.node.usable_vram_mib).sum();
    let recommended_speculator = if req.coding_or_agentic_workload {
        "ngram_mod_k4v_zero_vram".to_string()
    } else if healthy.iter().any(|c| c.node.os_family == "linux") {
        "suffix_decoding_vllm_or_dflash2".to_string()
    } else {
        "ngram_mod_k4v_zero_vram".to_string()
    };

    // Determine fastest verified inter-node KV transport (never claim RoCEv2 RDMA
    // purely from link speed without negotiated RDMA capability).
    let kv_transfer_transport = if healthy.len() <= 1 {
        "local_vram_zero_copy".to_string()
    } else if healthy
        .iter()
        .all(|c| crate::has_verified_tb5_rdma_jaccl_link(&c.node))
    {
        "tb5_rdma_jaccl_nixl".to_string()
    } else if healthy.iter().all(|c| c.node.supports_bar1_p2p) {
        "bar1_p2p_dma_direct".to_string()
    } else if healthy.iter().all(|c| c.node.link_bandwidth_gbps >= 10.0) {
        "quic_bbr_high_speed_lan_10gbe_plus".to_string()
    } else {
        "quic_bbr_lan_encrypted_rpc".to_string()
    };

    if healthy.is_empty() || total_pooled_vram < req.total_model_vram_mib {
        return ParallaxDynamicPipelinePlan {
            contract: "rustmesh.parallax_prp_pipeline.v1".into(),
            model_name: req.model_name.clone(),
            feasible: false,
            execution_strategy: "insufficient_healthy_vram_pool".into(),
            kv_transfer_transport,
            recommended_speculator,
            lf_normalisation_required: true,
            keep_warm_recommended: true,
            total_pooled_healthy_vram_mib: total_pooled_vram,
            estimated_prp_bubble_pct: 100.0,
            recommended_tensor_split_arg: String::new(),
            excluded_nodes: excluded,
            stages: Vec::new(),
            rationale: format!(
                "Model '{}' requires {} MiB VRAM but healthy non-throttled pool offers {} MiB (consider Unsloth Dynamic 2.0 / EXL3 4bpw or MoE RAM+GPU offload).",
                req.model_name, req.total_model_vram_mib, total_pooled_vram
            ),
        };
    }

    // Fast Path A: Single warm GPU fits cleanly without cross-node pipeline overhead
    if let Some(best_single) = healthy
        .iter()
        .find(|c| c.node.usable_vram_mib >= req.total_model_vram_mib + 1_024)
    {
        // Disaggregated Prefill -> Decode if prompt is very long (>=4096 tok) AND a separate
        // high-TFLOPS prefill GPU actually fits the full model over a low-RTT (`<= 5.0 ms`),
        // high-bandwidth (`>= 2.5 Gbps`) interconnect.
        if req.estimated_prompt_tokens >= 4_096 && healthy.len() >= 2 {
            let min_pd_vram = req.total_model_vram_mib.saturating_add(1_024);
            let fast_pd_eligible = |c: &&ParallaxNodeRuntimeState| -> bool {
                c.node.usable_vram_mib >= min_pd_vram
                    && c.node.rtt_ms.is_finite()
                    && c.node.rtt_ms <= 5.0
                    && c.node.link_bandwidth_gbps.is_finite()
                    && c.node.link_bandwidth_gbps >= 2.5
            };
            let prefill_opt = healthy
                .iter()
                .copied()
                .filter(fast_pd_eligible)
                .max_by(|a, b| {
                    let fa = a.node.fp16_tflops * if a.fp16_tensor_unlocked { 2.0 } else { 1.0 };
                    let fb = b.node.fp16_tflops * if b.fp16_tensor_unlocked { 2.0 } else { 1.0 };
                    fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal)
                });
            let decode_node = prefill_opt.and_then(|prefill_node| {
                healthy
                    .iter()
                    .copied()
                    .filter(|c| c.node.node_id != prefill_node.node.node_id)
                    .filter(fast_pd_eligible)
                    .max_by(|a, b| {
                        a.node
                            .mem_bandwidth_gbps
                            .partial_cmp(&b.node.mem_bandwidth_gbps)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|dec| (prefill_node, dec))
            });
            if let Some((prefill_node, dec)) = decode_node {
                let stages = vec![
                    ParallaxPipelineStage {
                        stage_index: 0,
                        node_id: prefill_node.node.node_id.clone(),
                        hostname: prefill_node.node.hostname.clone(),
                        gpu_model: prefill_node.node.gpu_model.clone(),
                        role: "disaggregated_prefill_compute".into(),
                        layer_start: 0,
                        layer_end: req.total_layers.saturating_sub(1),
                        assigned_layers: req.total_layers,
                        estimated_vram_mib: req.total_model_vram_mib,
                        effective_bandwidth_gbps: prefill_node.node.mem_bandwidth_gbps,
                        tensor_split_weight: 50,
                    },
                    ParallaxPipelineStage {
                        stage_index: 1,
                        node_id: dec.node.node_id.clone(),
                        hostname: dec.node.hostname.clone(),
                        gpu_model: dec.node.gpu_model.clone(),
                        role: "disaggregated_decode_bandwidth".into(),
                        layer_start: 0,
                        layer_end: req.total_layers.saturating_sub(1),
                        assigned_layers: req.total_layers,
                        estimated_vram_mib: req.total_model_vram_mib,
                        effective_bandwidth_gbps: dec.node.mem_bandwidth_gbps,
                        tensor_split_weight: 50,
                    },
                ];
                return ParallaxDynamicPipelinePlan {
                    contract: "rustmesh.parallax_prp_pipeline.v1".into(),
                    model_name: req.model_name.clone(),
                    feasible: true,
                    execution_strategy: "disaggregated_prefill_decode_nixl".into(),
                    kv_transfer_transport,
                    recommended_speculator,
                    lf_normalisation_required: true,
                    keep_warm_recommended: true,
                    total_pooled_healthy_vram_mib: total_pooled_vram,
                    estimated_prp_bubble_pct: 4.5,
                    recommended_tensor_split_arg: String::new(),
                    excluded_nodes: excluded,
                    stages,
                    rationale: format!(
                        "Long prompt ({} tokens): Parallax disaggregated Prefill onto '{}' ({:.1} TFLOPS) and Decode onto '{}' ({:.1} GB/s) for stall-free Tier-0 ITL.",
                        req.estimated_prompt_tokens,
                        prefill_node.node.hostname,
                        prefill_node.node.fp16_tflops,
                        dec.node.hostname,
                        dec.node.mem_bandwidth_gbps
                    ),
                };
            }
        }

        let stage = ParallaxPipelineStage {
            stage_index: 0,
            node_id: best_single.node.node_id.clone(),
            hostname: best_single.node.hostname.clone(),
            gpu_model: best_single.node.gpu_model.clone(),
            role: "single_warm_gpu_full_model".into(),
            layer_start: 0,
            layer_end: req.total_layers.saturating_sub(1),
            assigned_layers: req.total_layers,
            estimated_vram_mib: req.total_model_vram_mib,
            effective_bandwidth_gbps: best_single.node.mem_bandwidth_gbps,
            tensor_split_weight: 100,
        };
        return ParallaxDynamicPipelinePlan {
            contract: "rustmesh.parallax_prp_pipeline.v1".into(),
            model_name: req.model_name.clone(),
            feasible: true,
            execution_strategy: "single_warm_gpu".into(),
            kv_transfer_transport: "local_vram_zero_copy".into(),
            recommended_speculator,
            lf_normalisation_required: true,
            keep_warm_recommended: best_single.node.link_bandwidth_gbps <= 2.5,
            total_pooled_healthy_vram_mib: total_pooled_vram,
            estimated_prp_bubble_pct: 0.0,
            recommended_tensor_split_arg: "100".into(),
            excluded_nodes: excluded,
            stages: vec![stage],
            rationale: format!(
                "Parallax selected single healthy GPU '{}' ({}, {} MiB free, {:.1} GB/s): zero cross-node pipeline bubble.",
                best_single.node.hostname,
                best_single.node.gpu_model,
                best_single.node.usable_vram_mib,
                best_single.node.mem_bandwidth_gbps
            ),
        };
    }

    // Multi-GPU Path B: `prima.cpp` Piped-Ring Parallelism (PRP) with VRAM+bandwidth-weighted layer slices.
    // Enforce `rtt_ms < 15.0 && interconnect != WifiOrWanOverlay` so high-RTT WAN / Wi-Fi peers
    // never enter a synchronous per-token pipeline ring!
    let mut selected: Vec<&ParallaxNodeRuntimeState> = Vec::new();
    let mut accum_vram = 0u64;
    for c in &healthy {
        if !c.node.rtt_ms.is_finite()
            || c.node.rtt_ms >= 15.0
            || matches!(
                c.node.interconnect,
                crate::InterconnectTier::WifiOrWanOverlay
            )
        {
            excluded.push(format!(
                "{}(wan_or_wifi_rtt_{:.1}ms_blocks_prp_ring)",
                c.node.node_id, c.node.rtt_ms
            ));
            continue;
        }
        selected.push(*c);
        accum_vram = accum_vram.saturating_add(c.node.usable_vram_mib);
        if accum_vram >= req.total_model_vram_mib + 1_024 {
            break;
        }
    }
    if selected.len() < 2 || accum_vram < req.total_model_vram_mib {
        return ParallaxDynamicPipelinePlan {
            contract: "rustmesh.parallax_prp_pipeline.v1".into(),
            model_name: req.model_name.clone(),
            feasible: false,
            execution_strategy: "insufficient_low_rtt_wired_vram_pool".into(),
            kv_transfer_transport,
            recommended_speculator,
            lf_normalisation_required: true,
            keep_warm_recommended: true,
            total_pooled_healthy_vram_mib: accum_vram,
            estimated_prp_bubble_pct: 100.0,
            recommended_tensor_split_arg: String::new(),
            excluded_nodes: excluded,
            stages: Vec::new(),
            rationale: format!(
                "Model '{}' requires {} MiB across low-RTT wired LAN GPUs (<15ms, non-Wi-Fi/WAN), but eligible wired pool offers {} MiB (WAN/Wi-Fi nodes cannot run synchronous token-by-token PRP layer rings).",
                req.model_name, req.total_model_vram_mib, accum_vram
            ),
        };
    }

    // Weighted allocation proportional to usable VRAM * sqrt(mem_bandwidth),
    // strictly bounded by EVERY stage's physical usable_vram_mib (including the final stage!).
    // If any stage would overflow, spill layers are redistributed to stages with spare VRAM headroom,
    // or the plan is rejected with feasible=false when no valid fit exists.
    let total_layers = req.total_layers.max(1);
    let weights: Vec<f64> = selected
        .iter()
        .map(|c| {
            (c.node.usable_vram_mib as f64) * (c.node.mem_bandwidth_gbps.max(100.0).sqrt() / 30.0)
        })
        .collect();
    let total_w: f64 = weights.iter().sum::<f64>().max(1.0);
    let max_layers_per_stage: Vec<u32> = selected
        .iter()
        .map(|c| {
            (((c.node.usable_vram_mib as f64) / (req.total_model_vram_mib.max(1) as f64))
                * (total_layers as f64))
                .floor() as u32
        })
        .collect();
    let max_feasible_layers: u32 = max_layers_per_stage.iter().copied().sum();
    if max_feasible_layers < total_layers || max_layers_per_stage.contains(&0) {
        return ParallaxDynamicPipelinePlan {
            contract: "rustmesh.parallax_prp_pipeline.v1".into(),
            model_name: req.model_name.clone(),
            feasible: false,
            execution_strategy: "insufficient_per_stage_vram_fit".into(),
            kv_transfer_transport,
            recommended_speculator,
            lf_normalisation_required: true,
            keep_warm_recommended: true,
            total_pooled_healthy_vram_mib: total_pooled_vram,
            estimated_prp_bubble_pct: 100.0,
            recommended_tensor_split_arg: String::new(),
            excluded_nodes: excluded,
            stages: Vec::new(),
            rationale: format!(
                "Model '{}' ({} layers, {} MiB) cannot fit across selected stages without overflowing per-device VRAM (max_feasible_layers={} < {}).",
                req.model_name, total_layers, req.total_model_vram_mib, max_feasible_layers, total_layers
            ),
        };
    }

    let mut stage_layers: Vec<u32> = vec![1; selected.len()];
    let mut assigned_total: u32 = selected.len() as u32;
    let remaining_to_place = total_layers.saturating_sub(assigned_total);
    for idx in 0..selected.len() {
        let ideal_total = ((weights[idx] / total_w) * (total_layers as f64)).round() as u32;
        let extra = ideal_total
            .saturating_sub(1)
            .min(max_layers_per_stage[idx].saturating_sub(1))
            .min(remaining_to_place.saturating_sub(assigned_total.saturating_sub(selected.len() as u32)));
        stage_layers[idx] += extra;
        assigned_total += extra;
    }
    // Deterministically redistribute any remaining layers to stages with spare VRAM headroom
    // (preferring highest bandwidth/weight stages that still have room).
    while assigned_total < total_layers {
        let mut best_room_idx: Option<usize> = None;
        let mut best_room_w = -1.0_f64;
        for idx in 0..selected.len() {
            if stage_layers[idx] < max_layers_per_stage[idx] && weights[idx] > best_room_w {
                best_room_w = weights[idx];
                best_room_idx = Some(idx);
            }
        }
        let Some(idx) = best_room_idx else {
            break;
        };
        stage_layers[idx] += 1;
        assigned_total += 1;
    }

    let mut stages = Vec::with_capacity(selected.len());
    let mut split_ratios = Vec::with_capacity(selected.len());
    let mut cursor_layer = 0u32;

    for (idx, c) in selected.iter().enumerate() {
        let assigned = stage_layers[idx];
        let layer_end = cursor_layer.saturating_add(assigned).saturating_sub(1);
        let est_vram = ((req.total_model_vram_mib as f64)
            * (assigned as f64 / total_layers as f64))
            .round() as u64;
        let ratio = ((assigned as f64 / total_layers as f64) * 100.0).round().max(1.0) as u32;
        split_ratios.push(ratio.to_string());
        stages.push(ParallaxPipelineStage {
            stage_index: idx as u32,
            node_id: c.node.node_id.clone(),
            hostname: c.node.hostname.clone(),
            gpu_model: c.node.gpu_model.clone(),
            role: if idx == 0 {
                "prp_ring_entry_embeddings_and_early_layers".into()
            } else if idx + 1 == selected.len() {
                "prp_ring_exit_late_layers_and_lm_head".into()
            } else {
                "prp_ring_middle_stage".into()
            },
            layer_start: cursor_layer,
            layer_end,
            assigned_layers: assigned,
            estimated_vram_mib: est_vram,
            effective_bandwidth_gbps: c.node.mem_bandwidth_gbps,
            tensor_split_weight: ratio,
        });
        cursor_layer = cursor_layer.saturating_add(assigned);
    }

    let max_rtt = selected
        .iter()
        .map(|c| c.node.rtt_ms)
        .fold(0.5_f64, f64::max);
    let est_bubble = ((selected.len().saturating_sub(1) as f64) * (2.5 + max_rtt * 1.2)).min(35.0);

    ParallaxDynamicPipelinePlan {
        contract: "rustmesh.parallax_prp_pipeline.v1".into(),
        model_name: req.model_name.clone(),
        feasible: true,
        execution_strategy: "piped_ring_parallel_prp".into(),
        kv_transfer_transport,
        recommended_speculator,
        lf_normalisation_required: true,
        keep_warm_recommended: true,
        total_pooled_healthy_vram_mib: total_pooled_vram,
        estimated_prp_bubble_pct: (est_bubble * 10.0).round() / 10.0,
        recommended_tensor_split_arg: split_ratios.join(","),
        excluded_nodes: excluded,
        stages,
        rationale: format!(
            "prima.cpp PRP + Parallax split '{}' ({} layers, {} MiB) across {} healthy GPUs with VRAM/bandwidth-weighted ratios [{}] (keep_warm + rpc-server -c cache recommended).",
            req.model_name,
            total_layers,
            req.total_model_vram_mib,
            selected.len(),
            split_ratios.join(",")
        ),
    }
}

// ============================================================================
// 14. UNIFIED PEER-REVIEWED PEER COMPUTE & INFERENCE ORCHESTRATOR (v0.6.0)
//     Combines:
//     - Lyapunov Drift-Plus-Penalty (Neely; BLIS / llm-d EDPP 2025-2026)
//       for provably O(1/V)-optimal cost/throughput under bounded queue,
//       SLO-deficit, thermal (<83C), and VRAM-pressure virtual queues.
//     - Preble (ICLR 2025, Srivatsa et al.) distributed E2E prefix-cache-aware
//       routing balancing KV reuse vs load/eviction pressure across peers.
//     - Helix (ASPLOS 2025, Mei et al.) max-flow bottleneck capacity estimation
//       over heterogeneous GPU compute & network link graphs.
//     - Llumnix (OSDI 2024, Sun et al.) live request / KV-state migration &
//       defragmentation trigger to eliminate tail latency and thermal stragglers.
// ============================================================================


mod peer_orchestrator;
pub use peer_orchestrator::*;
