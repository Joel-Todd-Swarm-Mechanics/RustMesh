//! Heterogeneous multi-device mesh placement, circuit breakers, hedging budgets,
//! multi-objective routing, MoE hybrid CPU/GPU offload, and latency histograms.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{recommend_community_gpu_hacks, CommunityGpuAccelProfile, ProjectPriorityTier};

// ============================================================================
// 7. 2027 HALDA / HELIX HETEROGENEOUS MULTI-DEVICE MESH TOPOLOGY PLANNER
// ============================================================================

/// Measured physical/overlay interconnect class between mesh nodes.
/// Drives physics-honest parallelism selection (never forces Tensor Parallelism over Wi-Fi!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterconnectTier {
    SameHostNvlinkOrBar1P2p,
    Thunderbolt5RdmaJaccl,
    RoceV2OrInfiniBand,
    WiredLan10GbE,
    WiredLan2_5GbE,
    WiredLan1GbE,
    WifiOrWanOverlay,
}

impl InterconnectTier {
    #[inline]
    pub fn classify(rtt_ms: f64, bandwidth_gbps: f64, is_rdma: bool, is_same_host: bool, is_tb5_mac: bool) -> Self {
        if is_same_host {
            Self::SameHostNvlinkOrBar1P2p
        } else if is_tb5_mac && is_rdma && rtt_ms <= 0.15 {
            Self::Thunderbolt5RdmaJaccl
        } else if is_rdma && bandwidth_gbps >= 20.0 && rtt_ms <= 0.15 {
            Self::RoceV2OrInfiniBand
        } else if bandwidth_gbps >= 8.0 && rtt_ms <= 1.0 {
            Self::WiredLan10GbE
        } else if bandwidth_gbps >= 2.0 && rtt_ms <= 1.5 {
            Self::WiredLan2_5GbE
        } else if bandwidth_gbps >= 0.8 && rtt_ms <= 2.5 {
            Self::WiredLan1GbE
        } else {
            Self::WifiOrWanOverlay
        }
    }

    #[inline]
    pub fn supports_tensor_parallel(self) -> bool {
        matches!(
            self,
            Self::SameHostNvlinkOrBar1P2p | Self::Thunderbolt5RdmaJaccl | Self::RoceV2OrInfiniBand
        )
    }

    #[inline]
    pub fn supports_pipeline_layer_split(self) -> bool {
        !matches!(self, Self::WifiOrWanOverlay)
    }
}

/// Live hardware & link telemetry advertised by an enrolled `rustmesh-node` peer over `iroh-gossip` / mDNS.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrolledMeshNode {
    pub node_id: String,
    pub hostname: String,
    pub os_family: String,         // "windows" | "linux" | "macos"
    pub arch: String,              // "x86_64" | "aarch64"
    pub accelerator_vendor: String,// "nvidia" | "apple" | "amd" | "intel" | "webgpu" | "cpu"
    pub gpu_model: String,
    pub total_vram_or_uma_mib: u64,
    pub usable_vram_mib: u64,
    pub mem_bandwidth_gbps: f64,
    pub fp16_tflops: f64,
    pub interconnect: InterconnectTier,
    pub rtt_ms: f64,
    pub link_bandwidth_gbps: f64,
    pub supports_bar1_p2p: bool,
    pub supports_tb5_rdma_jaccl: bool,
    pub available_engines: Vec<String>,
    pub warm_models: Vec<String>,
    pub encrypted_tunnel_ready: bool,
    pub polite_vram_cap_pct: u8,
    pub last_seen_epoch_s: u64,
}

/// Anti-spoof verification for Apple Silicon Thunderbolt 5 RDMA (`JACCL`) collectives:
/// requires BOTH the capability flag AND a measured `Thunderbolt5RdmaJaccl` link (`<= 0.25 ms`
/// RTT, `>= 20 Gbps`) so Ethernet/Wi-Fi/WAN peers with TB5 ports never trigger multi-node JACCL.
#[inline]
pub fn has_verified_tb5_rdma_jaccl_link(node: &EnrolledMeshNode) -> bool {
    node.supports_tb5_rdma_jaccl
        && node.interconnect == InterconnectTier::Thunderbolt5RdmaJaccl
        && node.rtt_ms.is_finite()
        && node.rtt_ms >= 0.0
        && node.rtt_ms <= 0.25
        && node.link_bandwidth_gbps.is_finite()
        && node.link_bandwidth_gbps >= 20.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshParallelismMode {
    SingleNodeLocal,
    WarmPeerDirectRoute,
    SameHostTensorParallel,
    Thunderbolt5RdmaJacclTensorParallel,
    RoceV2TensorParallel,
    WiredLanPipelineLayerSplit,
    DisaggregatedPrefillDecode,
    SpeculativeEdgeDraftAndVerify,
    FunctionalOffloadOnly,
    InfeasibleNeedsMoreMemory,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeLayerAssignment {
    pub node_id: String,
    pub gpu_model: String,
    pub role: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub assigned_layers: u32,
    pub allocated_vram_mib: u64,
    pub tensor_split_weight: u32,
    pub accel_profile: CommunityGpuAccelProfile,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeterogeneousMeshPlan {
    pub contract: String,
    pub model_id: String,
    pub parallelism_mode: MeshParallelismMode,
    pub local_only_enforced: bool,
    pub total_model_plus_kv_mib: u64,
    pub combined_selected_vram_mib: u64,
    pub assignments: Vec<NodeLayerAssignment>,
    pub edge_or_draft_nodes: Vec<String>,
    pub llama_rpc_tensor_split_arg: Option<String>,
    pub recommended_backend: String,
    pub estimated_decode_tok_s: f64,
    pub rationale: String,
}

/// Deterministic **Halda (`Prima.cpp`) + Helix + Mesh-LLM 3-Tier** Heterogeneous Mesh Placement Solver.
/// Automatically combines Windows RTX GPUs, Linux RTX/P40 servers, and macOS Apple Silicon Macs
/// (including Thunderbolt 5 RDMA JACCL Tensor Parallelism) while keeping Wi-Fi/edge devices out of
/// latency-sensitive tensor collectives.
pub fn plan_heterogeneous_mesh_placement(
    model_id: &str,
    model_weight_gb: f64,
    total_layers: u32,
    context_tokens: u32,
    nodes: &[EnrolledMeshNode],
    require_local_only: bool,
) -> HeterogeneousMeshPlan {
    let layers = total_layers.max(1);
    let weight_mib = (model_weight_gb.max(0.5) * 1_024.0).round() as u64;
    // TurboQuant / FP8 KV estimate (~48 KiB/token compressed vs 96 KiB/token FP16)
    let kv_mib = ((context_tokens.max(1_024) as u64) * 56) / 1_024;
    let overhead_mib = 768u64;
    let total_needed_mib = weight_mib + kv_mib + overhead_mib;

    let mut edge_nodes: Vec<String> = nodes
        .iter()
        .filter(|n| !n.interconnect.supports_pipeline_layer_split())
        .map(|n| n.node_id.clone())
        .collect();

    // Zero-trust & privacy filter (`P0-01`, `P0-10`, `P1-04`):
    // - Reject CPU-only nodes without GPU/UMA acceleration
    // - Require `encrypted_tunnel_ready` on every remote node
    // - When `require_local_only` is true, reject `WifiOrWanOverlay` (Tailscale/WAN) endpoints!
    let eligible_nodes: Vec<&EnrolledMeshNode> = nodes
        .iter()
        .filter(|n| {
            if n.accelerator_vendor.eq_ignore_ascii_case("cpu") {
                return false;
            }
            let is_same_host = n.interconnect == InterconnectTier::SameHostNvlinkOrBar1P2p;
            if !is_same_host && !n.encrypted_tunnel_ready {
                return false;
            }
            if require_local_only && n.interconnect == InterconnectTier::WifiOrWanOverlay {
                return false;
            }
            true
        })
        .collect();

    // Tier 1: Warm peer already holding the exact model (zero load penalty)
    if let Some(warm) = eligible_nodes
        .iter()
        .copied()
        .filter(|n| n.warm_models.iter().any(|m| m.eq_ignore_ascii_case(model_id)))
        .max_by(|a, b| a.mem_bandwidth_gbps.total_cmp(&b.mem_bandwidth_gbps))
    {
        let est_tok_s = ((warm.mem_bandwidth_gbps * 0.78) / model_weight_gb.max(1.0)) * 1.35;
        let is_local = warm.interconnect == InterconnectTier::SameHostNvlinkOrBar1P2p || warm.rtt_ms <= 0.1;
        return HeterogeneousMeshPlan {
            contract: "rustmesh.heterogeneous_mesh_plan.v2027".to_string(),
            model_id: model_id.to_string(),
            parallelism_mode: if is_local {
                MeshParallelismMode::SingleNodeLocal
            } else {
                MeshParallelismMode::WarmPeerDirectRoute
            },
            local_only_enforced: require_local_only,
            total_model_plus_kv_mib: total_needed_mib,
            combined_selected_vram_mib: warm.usable_vram_mib,
            assignments: vec![NodeLayerAssignment {
                node_id: warm.node_id.clone(),
                gpu_model: warm.gpu_model.clone(),
                role: "full_warm_resident".to_string(),
                layer_start: 0,
                layer_end: layers - 1,
                assigned_layers: layers,
                allocated_vram_mib: total_needed_mib.min(warm.usable_vram_mib),
                tensor_split_weight: 100,
                accel_profile: recommend_community_gpu_hacks(
                    &warm.gpu_model,
                    &warm.os_family,
                    warm.supports_bar1_p2p,
                    false,
                ),
            }],
            edge_or_draft_nodes: edge_nodes,
            llama_rpc_tensor_split_arg: None,
            recommended_backend: "warm_peer_direct".to_string(),
            estimated_decode_tok_s: (est_tok_s * 10.0).round() / 10.0,
            rationale: format!(
                "Tier-1 Mesh-LLM rule: '{}' already holds '{}' warm in VRAM/UMA ({:.1} GB/s).",
                warm.node_id, model_id, warm.mem_bandwidth_gbps
            ),
        };
    }

    // Tier 2: Single-node fit (pick highest memory-bandwidth node for max tok/s)
    if let Some(best_single) = eligible_nodes
        .iter()
        .copied()
        .filter(|n| n.usable_vram_mib >= total_needed_mib)
        .max_by(|a, b| a.mem_bandwidth_gbps.total_cmp(&b.mem_bandwidth_gbps))
    {
        let est_tok_s = ((best_single.mem_bandwidth_gbps * 0.78) / model_weight_gb.max(1.0)) * 1.30;
        let profile = recommend_community_gpu_hacks(
            &best_single.gpu_model,
            &best_single.os_family,
            best_single.supports_bar1_p2p,
            false,
        );
        let is_local = best_single.interconnect == InterconnectTier::SameHostNvlinkOrBar1P2p
            || best_single.rtt_ms <= 0.1;
        return HeterogeneousMeshPlan {
            contract: "rustmesh.heterogeneous_mesh_plan.v2027".to_string(),
            model_id: model_id.to_string(),
            parallelism_mode: if is_local {
                MeshParallelismMode::SingleNodeLocal
            } else {
                MeshParallelismMode::WarmPeerDirectRoute
            },
            local_only_enforced: require_local_only,
            total_model_plus_kv_mib: total_needed_mib,
            combined_selected_vram_mib: best_single.usable_vram_mib,
            assignments: vec![NodeLayerAssignment {
                node_id: best_single.node_id.clone(),
                gpu_model: best_single.gpu_model.clone(),
                role: "full_single_node".to_string(),
                layer_start: 0,
                layer_end: layers - 1,
                assigned_layers: layers,
                allocated_vram_mib: total_needed_mib,
                tensor_split_weight: 100,
                accel_profile: profile.clone(),
            }],
            edge_or_draft_nodes: edge_nodes,
            llama_rpc_tensor_split_arg: None,
            recommended_backend: profile.primary_rust_or_lowlevel_engine,
            estimated_decode_tok_s: (est_tok_s * 10.0).round() / 10.0,
            rationale: format!(
                "Single-node fit on '{}' ({} MiB usable >= {} MiB needed, {:.1} GB/s) avoids cross-network hop latency.",
                best_single.node_id, best_single.usable_vram_mib, total_needed_mib, best_single.mem_bandwidth_gbps
            ),
        };
    }

    // Tier 3A: Apple Silicon Thunderbolt 5 RDMA JACCL Tensor Parallelism (<50us Mac cluster)
    // Symmetric Tensor Parallelism shards tensors evenly across N ranks, requiring
    // `N * min(usable_vram_mib) >= total_needed_mib` so the smallest rank never OOMs!
    let tb5_macs: Vec<&EnrolledMeshNode> = eligible_nodes
        .iter()
        .copied()
        .filter(|n| {
            n.os_family.eq_ignore_ascii_case("macos")
                && has_verified_tb5_rdma_jaccl_link(n)
                && n.usable_vram_mib >= 4_096
        })
        .collect();
    let tb5_vram: u64 = tb5_macs.iter().map(|n| n.usable_vram_mib).sum();
    let tb5_min_vram: u64 = tb5_macs
        .iter()
        .map(|n| n.usable_vram_mib)
        .min()
        .unwrap_or(0);
    let tb5_symmetric_cap = tb5_min_vram.saturating_mul(tb5_macs.len() as u64);
    if tb5_macs.len() >= 2 && tb5_symmetric_cap >= total_needed_mib {
        let total_bw: f64 = tb5_macs.iter().map(|n| n.mem_bandwidth_gbps).sum();
        let est_tok_s = ((total_bw * 0.72) / model_weight_gb.max(1.0)) * 1.15;
        let per_node_mib = total_needed_mib / tb5_macs.len() as u64;
        let assignments = tb5_macs
            .iter()
            .map(|n| NodeLayerAssignment {
                node_id: n.node_id.clone(),
                gpu_model: n.gpu_model.clone(),
                role: "tb5_jaccl_tensor_parallel_shard".to_string(),
                layer_start: 0,
                layer_end: layers - 1,
                assigned_layers: layers,
                allocated_vram_mib: per_node_mib.min(n.usable_vram_mib),
                tensor_split_weight: ((n.usable_vram_mib / 1_024).max(1)) as u32,
                accel_profile: recommend_community_gpu_hacks(&n.gpu_model, &n.os_family, false, true),
            })
            .collect();
        return HeterogeneousMeshPlan {
            contract: "rustmesh.heterogeneous_mesh_plan.v2027".to_string(),
            model_id: model_id.to_string(),
            parallelism_mode: MeshParallelismMode::Thunderbolt5RdmaJacclTensorParallel,
            local_only_enforced: require_local_only,
            total_model_plus_kv_mib: total_needed_mib,
            combined_selected_vram_mib: tb5_vram,
            assignments,
            edge_or_draft_nodes: edge_nodes,
            llama_rpc_tensor_split_arg: None,
            recommended_backend: "mlx_jaccl_apple_silicon".to_string(),
            estimated_decode_tok_s: (est_tok_s * 10.0).round() / 10.0,
            rationale: format!(
                "Thunderbolt 5 RDMA JACCL Tensor Parallelism across {} Apple Silicon nodes ({} MiB combined UMA, <50us collective latency).",
                tb5_macs.len(),
                tb5_vram
            ),
        };
    }

    // Tier 3B: Same-Host NVLink / BAR1 P2P DMA Tensor Parallelism
    // Symmetric Tensor Parallelism requires `N * min(usable_vram_mib) >= total_needed_mib`.
    let same_host: Vec<&EnrolledMeshNode> = eligible_nodes
        .iter()
        .copied()
        .filter(|n| n.interconnect == InterconnectTier::SameHostNvlinkOrBar1P2p && n.usable_vram_mib >= 4_096)
        .collect();
    let same_host_vram: u64 = same_host.iter().map(|n| n.usable_vram_mib).sum();
    let same_host_min: u64 = same_host
        .iter()
        .map(|n| n.usable_vram_mib)
        .min()
        .unwrap_or(0);
    let same_host_symmetric_cap = same_host_min.saturating_mul(same_host.len() as u64);
    if same_host.len() >= 2 && same_host_symmetric_cap >= total_needed_mib {
        let total_bw: f64 = same_host.iter().map(|n| n.mem_bandwidth_gbps).sum();
        let p2p_bonus = if same_host.iter().all(|n| n.supports_bar1_p2p) { 0.80 } else { 0.64 };
        let est_tok_s = (total_bw * p2p_bonus) / model_weight_gb.max(1.0);
        let assignments = same_host
            .iter()
            .map(|n| NodeLayerAssignment {
                node_id: n.node_id.clone(),
                gpu_model: n.gpu_model.clone(),
                role: "same_host_tp_shard".to_string(),
                layer_start: 0,
                layer_end: layers - 1,
                assigned_layers: layers,
                allocated_vram_mib: (total_needed_mib / same_host.len() as u64).min(n.usable_vram_mib),
                tensor_split_weight: ((n.usable_vram_mib / 1_024).max(1)) as u32,
                accel_profile: recommend_community_gpu_hacks(&n.gpu_model, &n.os_family, n.supports_bar1_p2p, false),
            })
            .collect();
        return HeterogeneousMeshPlan {
            contract: "rustmesh.heterogeneous_mesh_plan.v2027".to_string(),
            model_id: model_id.to_string(),
            parallelism_mode: MeshParallelismMode::SameHostTensorParallel,
            local_only_enforced: require_local_only,
            total_model_plus_kv_mib: total_needed_mib,
            combined_selected_vram_mib: same_host_vram,
            assignments,
            edge_or_draft_nodes: edge_nodes,
            llama_rpc_tensor_split_arg: None,
            recommended_backend: "mistral_rs_native_nccl_tp".to_string(),
            estimated_decode_tok_s: (est_tok_s * 10.0).round() / 10.0,
            rationale: format!(
                "Same-host Tensor Parallelism across {} GPUs ({} MiB combined VRAM; BAR1 P2P DMA={}).",
                same_host.len(),
                same_host_vram,
                same_host.iter().all(|n| n.supports_bar1_p2p)
            ),
        };
    }

    // Tier 3C: Wired-LAN Heterogeneous Pipeline / Layer Split (Halda weighted allocator)
    // Order by lowest RTT first, then highest bandwidth so stage 0 sits on the fastest local GPU.
    let mut wired: Vec<&EnrolledMeshNode> = eligible_nodes
        .iter()
        .copied()
        .filter(|n| n.interconnect.supports_pipeline_layer_split() && n.usable_vram_mib >= 2_048)
        .collect();
    wired.sort_by(|a, b| {
        a.rtt_ms
            .total_cmp(&b.rtt_ms)
            .then_with(|| b.mem_bandwidth_gbps.total_cmp(&a.mem_bandwidth_gbps))
    });

    // Greedily pick the minimum number of wired nodes needed to fit the model (minimising network hops!)
    let mut selected: Vec<&EnrolledMeshNode> = Vec::new();
    let mut pooled_vram = 0u64;
    for node in wired {
        selected.push(node);
        pooled_vram = pooled_vram.saturating_add(node.usable_vram_mib);
        if pooled_vram >= total_needed_mib {
            break;
        }
    }

    if selected.len() >= 2 && pooled_vram >= total_needed_mib {
        // Allocate layers proportionally, then validate and redistribute any overflow
        // across stages with spare VRAM headroom instead of silently clipping allocated_vram_mib.
        let max_layers_per_node: Vec<u32> = selected
            .iter()
            .map(|n| {
                (((n.usable_vram_mib as f64) / (total_needed_mib.max(1) as f64)) * (layers as f64))
                    .floor() as u32
            })
            .collect();
        let mut layer_counts: Vec<u32> = vec![0; selected.len()];
        let mut assigned_sum = 0u32;
        for (idx, n) in selected.iter().enumerate() {
            let cap = max_layers_per_node[idx];
            let frac = (n.usable_vram_mib as f64) / (pooled_vram.max(1) as f64);
            let ideal = ((layers as f64) * frac).round() as u32;
            let take = ideal.min(cap).min(layers.saturating_sub(assigned_sum));
            layer_counts[idx] = take;
            assigned_sum = assigned_sum.saturating_add(take);
        }
        // Distribute remaining layers strictly to stages with spare VRAM capacity.
        while assigned_sum < layers {
            let mut progressed = false;
            for idx in 0..selected.len() {
                if assigned_sum >= layers {
                    break;
                }
                if layer_counts[idx] < max_layers_per_node[idx] {
                    layer_counts[idx] += 1;
                    assigned_sum += 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        if assigned_sum == layers && layer_counts.iter().all(|&c| c > 0) {
            let mut assignments = Vec::new();
            let mut split_parts = Vec::new();
            let mut cursor = 0u32;
            let mut total_hop_ms = 0.0f64;
            // Sequential pipeline stages sum stage execution times -> stage-weighted HARMONIC mean bandwidth!
            let mut inv_weighted_bw = 0.0f64;

            for (idx, n) in selected.iter().enumerate() {
                let share = layer_counts[idx];
                let start = cursor;
                let end = cursor.saturating_add(share.saturating_sub(1)).min(layers - 1);
                cursor = cursor.saturating_add(share);
                let layer_frac = share as f64 / layers as f64;
                let alloc_mib = ((total_needed_mib as f64) * layer_frac).round() as u64;
                let weight_layers = share.max(1);
                split_parts.push(weight_layers.to_string());
                if idx > 0 {
                    total_hop_ms += n.rtt_ms.max(0.15);
                }
                inv_weighted_bw += layer_frac / n.mem_bandwidth_gbps.max(25.0);

                assignments.push(NodeLayerAssignment {
                    node_id: n.node_id.clone(),
                    gpu_model: n.gpu_model.clone(),
                    role: if idx == 0 {
                        "pipeline_head_stage0".to_string()
                    } else {
                        format!("pipeline_remote_stage{idx}_encrypted_quic_rpc")
                    },
                    layer_start: start,
                    layer_end: end,
                    assigned_layers: share,
                    allocated_vram_mib: alloc_mib,
                    tensor_split_weight: weight_layers,
                    accel_profile: recommend_community_gpu_hacks(
                        &n.gpu_model,
                        &n.os_family,
                        n.supports_bar1_p2p,
                        has_verified_tb5_rdma_jaccl_link(n),
                    ),
                });
            }

            // `llama.cpp --rpc` enumerates remote `RPC0..N` devices BEFORE local `CUDA0`,
            // so emit `--tensor-split` in `[RPC0..N, CUDA0]` order matching `ggml-rpc` device indices!
            let mut rpc_first_split: Vec<String> = if split_parts.len() > 1 {
                split_parts[1..].to_vec()
            } else {
                Vec::new()
            };
            if let Some(hub_part) = split_parts.first() {
                rpc_first_split.push(hub_part.clone());
            }
            let harmonic_bw = if inv_weighted_bw > 1e-9 {
                1.0 / inv_weighted_bw
            } else {
                100.0
            };
            // TPOT = compute_ms + hop_ms
            let compute_ms_per_tok =
                (model_weight_gb.max(1.0) / (harmonic_bw * 0.72).max(10.0)) * 1_000.0;
            let est_tok_s = 1_000.0 / (compute_ms_per_tok + total_hop_ms * 1.4).max(1.0);
            let split_arg = rpc_first_split.join(",");

        return HeterogeneousMeshPlan {
            contract: "rustmesh.heterogeneous_mesh_plan.v2027".to_string(),
            model_id: model_id.to_string(),
            parallelism_mode: MeshParallelismMode::WiredLanPipelineLayerSplit,
            local_only_enforced: require_local_only,
            total_model_plus_kv_mib: total_needed_mib,
            combined_selected_vram_mib: pooled_vram,
            assignments,
            edge_or_draft_nodes: edge_nodes,
            llama_rpc_tensor_split_arg: Some(split_arg.clone()),
            recommended_backend: "llama_server_rpc_over_iroh_quic".to_string(),
            estimated_decode_tok_s: (est_tok_s * 10.0).round() / 10.0,
            rationale: format!(
                "Halda wired-LAN pipeline split across {} heterogeneous nodes ({} MiB pooled >= {} MiB needed, tensor_split={}, added hop RTT={:.2}ms). Wi-Fi/edge peers reserved for draft/functional offload.",
                selected.len(),
                pooled_vram,
                total_needed_mib,
                split_arg,
                total_hop_ms
            ),
        };
        }
    }

    // Infeasible for single-model split; keep Wi-Fi/edge nodes transparently visible.
    edge_nodes.sort();
    HeterogeneousMeshPlan {
        contract: "rustmesh.heterogeneous_mesh_plan.v2027".to_string(),
        model_id: model_id.to_string(),
        parallelism_mode: MeshParallelismMode::InfeasibleNeedsMoreMemory,
        local_only_enforced: require_local_only,
        total_model_plus_kv_mib: total_needed_mib,
        combined_selected_vram_mib: pooled_vram,
        assignments: Vec::new(),
        edge_or_draft_nodes: edge_nodes,
        llama_rpc_tensor_split_arg: None,
        recommended_backend: if require_local_only {
            "blocked_local_only_insufficient_vram".to_string()
        } else {
            "direct_vault_cloud_or_add_wired_node".to_string()
        },
        estimated_decode_tok_s: 0.0,
        rationale: format!(
            "Model '{}' needs {} MiB (weights+KV+overhead), but wired LAN pool only has {} MiB free. Enrol another wired GPU/Mac node via `rustmesh-node join <ticket>` or select a tighter quant (IQ4_KSS / EXL3 / TurboQuant).",
            model_id, total_needed_mib, pooled_vram
        ),
    }
}


mod routing_and_moe;
pub use routing_and_moe::*;
