//! Unified Multi-Endpoint Cluster Pooled-VRAM + Hub 192 GB RAM + 3-Tier NVMe MoE Planner
//! and Complete 6-Configuration LLM Housing Catalog (`cluster_moe_pool.rs`).
//!
//! Combines:
//! 1. **All Healthy Cluster Endpoint GPUs' VRAM** over encrypted QUIC `ggml-rpc` loopback tunnels
//!    (`--rpc 127.0.0.1:<p1>,... --tensor-split w0,w1,...`),
//! 2. **Hub Workstation System RAM (e.g. 64-192+ GB DDR5)** via native `--cpu-moe` / `--n-cpu-moe`
//!    with distributed GPU expert LRU cache (`--moe-cache-mib <MiB>`) and closed-form FreeToken
//!    `q*` miss co-execution (`--moe-cache-cpu-share <1 - r*>`),
//! 3. **Lossless High-TPS Accelerators** (`draft-dflash2` / `draft-dspark` / `draft-mtp` speculative
//!    sidecars or zero-VRAM `ngram-mod` speculation, FlashAttention `-fa on`, quantized `-ctk/-ctv q8_0/q4_0`,
//!    and `--load-mode none` zero Windows standby-page thrashing),
//! 4. **Read-Only Direct-IO NVMe Tier-3 Spill** (`Magnitude` / mmap Engram lookup) when frontier
//!    ultra-sparse MoE models (`200 GB - 1.5+ TB`)
//!    exceed combined Cluster VRAM + Hub Free RAM.

use super::*;

/// Describes one of RustMesh's 6 production LLM housing configurations so users and UIs can pick
/// or inspect every supported deployment topology without guesswork.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeHousingConfigurationSpec {
    pub id: String,
    pub title: String,
    pub engine_flag: String,
    pub target_model_scale: String,
    pub memory_placement: String,
    pub paired_speedups: Vec<String>,
}

/// Dynamically infers `(total_model_gb, total_params_b, active_params_b)` from:
/// (1) exact on-disk file/bundle bytes when present, and
/// (2) generic `<N>B` / `<N>T` / `A<M>B` parameter counts plus GGUF quantization heuristics
/// (zero static model brand-slug tables).
pub fn infer_moe_model_footprint(
    model_id: &str,
    on_disk_bytes: Option<u64>,
    fallback: (f64, f64, f64),
) -> (f64, f64, f64) {
    let low = model_id.trim().to_ascii_lowercase();
    if low.is_empty() {
        return fallback;
    }

    // Dynamic `<N>b` / `<N>t` and `-a<M>b` token extraction without hardcoded brand lists
    let mut parsed_total_b: Option<f64> = None;
    let mut parsed_active_b: Option<f64> = None;
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric() && c != '.') {
        if let Some(num_s) = tok.strip_prefix_or_none_a_b() {
            if let Ok(v) = num_s.parse::<f64>() {
                if (0.25..=512.0).contains(&v) {
                    parsed_active_b = Some(v);
                }
            }
        } else if let Some(num_s) = tok.strip_suffix('b') {
            if let Ok(v) = num_s.parse::<f64>() {
                if (0.5..=10_000.0).contains(&v) && parsed_total_b.is_none_or(|cur| v > cur) {
                    parsed_total_b = Some(v);
                }
            }
        } else if let Some(num_s) = tok.strip_suffix('t') {
            if let Ok(v) = num_s.parse::<f64>() {
                if (1.0..=10.0).contains(&v) {
                    parsed_total_b = Some(v * 1000.0);
                }
            }
        }
    }

    let disk_gb = on_disk_bytes
        .filter(|&b| b > 50_000_000)
        .map(|b| ((b as f64 / 1_073_741_824.0) * 100.0).round() / 100.0);

    let quant_gb_per_b = if low.contains("iq1") || low.contains("q1_") {
        0.22
    } else if low.contains("iq2") || low.contains("q2_") || low.contains("q2k") {
        0.34
    } else if low.contains("iq3") || low.contains("q3_") || low.contains("q3k") {
        0.45
    } else if low.contains("ud-q4") || low.contains("q4_k_xl") || low.contains("q4_k_l") {
        0.62
    } else if low.contains("mxfp4") || low.contains("iq4") || low.contains("q4_") || low.contains("q4k") {
        0.56
    } else if low.contains("q5_") || low.contains("q5k") {
        0.68
    } else if low.contains("q6_") || low.contains("q6k") {
        0.81
    } else if low.contains("q8_") || low.contains("fp8") {
        1.05
    } else if low.contains("bf16") || low.contains("fp16") || low.contains("f16") {
        2.00
    } else {
        0.56
    };

    match (disk_gb, parsed_total_b) {
        (Some(gb), Some(tot_b)) => {
            let act_b = parsed_active_b.unwrap_or_else(|| (tot_b * 0.12).clamp(1.5, tot_b));
            (gb, tot_b, act_b.min(tot_b))
        }
        (Some(gb), None) => {
            let est_tot_b = (gb / quant_gb_per_b).clamp(1.0, 10_000.0);
            let act_b = parsed_active_b.unwrap_or_else(|| (est_tot_b * 0.14).clamp(1.5, est_tot_b));
            (gb, (est_tot_b * 10.0).round() / 10.0, (act_b * 10.0).round() / 10.0)
        }
        (None, Some(tot_b)) => {
            let est_gb = (tot_b * quant_gb_per_b).clamp(1.0, 4_096.0);
            let act_b = parsed_active_b.unwrap_or_else(|| (tot_b * 0.12).clamp(1.5, tot_b));
            ((est_gb * 10.0).round() / 10.0, tot_b, act_b.min(tot_b))
        }
        (None, None) => fallback,
    }
}

trait ActiveParamTokenExt {
    fn strip_prefix_or_none_a_b(&self) -> Option<&str>;
}
impl ActiveParamTokenExt for str {
    fn strip_prefix_or_none_a_b(&self) -> Option<&str> {
        self.strip_prefix('a')?.strip_suffix('b')
    }
}

/// Returns all 6 supported LLM housing modes across FreeToken `q*`, Cluster Pooled-VRAM + Hub RAM,
/// and Magnitude 3-Tier Direct-IO NVMe.
pub fn list_moe_housing_configurations() -> Vec<MoeHousingConfigurationSpec> {
    vec![
        MoeHousingConfigurationSpec {
            id: "fused_vram_or_uma".into(),
            title: "1. Fused All-VRAM / Unified Memory (Zero PCIe Traffic)".into(),
            engine_flag: "ft serve --moe-strategy fused".into(),
            target_model_scale: "7B-35B on 24-32 GB GPU, or 70B-284B on 128-512 GB Apple Silicon / Strix Halo UMA".into(),
            memory_placement: "100% dense attention, KV cache, and routed experts wired in GPU VRAM or Unified Memory".into(),
            paired_speedups: vec![
                "mtp_or_dflash2_or_dspark_speculative".into(),
                "fp8_or_nvfp4_kv_cache".into(),
                "local_multi_gpu_tp_size".into(),
            ],
        },
        MoeHousingConfigurationSpec {
            id: "freetoken_qstar_hybrid".into(),
            title: "2. FreeToken q* Bandwidth-Adaptive RAM + GPU Co-Execution".into(),
            engine_flag: "ft serve --moe-strategy hybrid --moe-cache-auto --moe-prefill-hit-d2d".into(),
            target_model_scale: "35B-284B MoE on 12-24 GB GPU + 64-192 GB DDR5 RAM (0 GB SSD I/O)".into(),
            memory_placement: "Dense attention + elastic KV + hot LRU experts in VRAM; remaining experts in unswapped RAM; misses split closed-form r* over PCIe DMA and (1-r*) on multi-core CPU SIMD".into(),
            paired_speedups: vec![
                "q_star_pcie_plus_cpu_simd_coexecution".into(),
                "elastic_kv_reclaims_unused_context_vram_for_experts".into(),
                "cuda13_moe_prefill_hit_d2d".into(),
                "dflash2_dspark_mtp_speculative".into(),
            ],
        },
        MoeHousingConfigurationSpec {
            id: "freetoken_lru_pcie_offload".into(),
            title: "3. Global LRU GPU Expert Cache + Async PCIe Stream".into(),
            engine_flag: "ft serve --moe-strategy offload --moe-cache-auto".into(),
            target_model_scale: "35B-140B MoE on PCIe Gen4/Gen5 x16 workstations when CPU cores are busy with builds/IDEs".into(),
            memory_placement: "Hot routed experts cached in GPU VRAM; cold misses streamed asynchronously over PCIe DMA without taxing host CPU threads".into(),
            paired_speedups: vec![
                "double_buffered_async_pcie_dma".into(),
                "fp8_indexer_and_kv_compression".into(),
            ],
        },
        MoeHousingConfigurationSpec {
            id: "freetoken_cpu_experts_low_vram".into(),
            title: "4. Tiny-GPU Attention + Host RAM CPU Experts & Embeddings".into(),
            engine_flag: "ft serve --moe-strategy cpu --embed-weights host".into(),
            target_model_scale: "26B-122B MoE on 6-12 GB laptop/edge GPUs with 32-128 GB RAM".into(),
            memory_placement: "Dense attention + KV on 6-12 GB GPU; token/PLE embedding tables and 100% of routed experts in host RAM".into(),
            paired_speedups: vec![
                "host_ram_embedding_table_offload".into(),
                "avx2_avx512_neon_quantized_expert_gemv".into(),
            ],
        },
        MoeHousingConfigurationSpec {
            id: "cluster_pooled_vram_plus_hub_ram".into(),
            title: "5. Multi-Endpoint Pooled Cluster VRAM + Hub 192 GB RAM (Zero-Weight-Traffic QUIC RPC)".into(),
            engine_flag: "llama-server --rpc <wired-quic-peers> --tensor-split <w> -ngl 999 [--n-cpu-moe <N>]".into(),
            target_model_scale: "35B-284B+ MoE pooling wired LAN/TB5/10GbE GPUs' VRAM + Hub 64-192 GB RAM (zero WSL2 required on Windows/Linux/macOS)".into(),
            memory_placement: "Static layer & expert partition across all wired mesh GPUs via encrypted QUIC RPC (only ~16 KB activations cross the network; 0 dynamic weight uploads) + overflow MoE layers pinned in Hub DDR5 RAM".into(),
            paired_speedups: vec![
                "encrypted_quic_rpc_multi_machine_vram_pool".into(),
                "zero_network_weight_upload_static_n_cpu_moe".into(),
                "low_rtt_wired_peer_affinity_filter".into(),
                "dflash2_or_zero_vram_ngram_mod_speculative".into(),
                "load_mode_none_zero_windows_standby_thrash".into(),
            ],
        },
        MoeHousingConfigurationSpec {
            id: "three_tier_vram_ram_nvme_direct_io".into(),
            title: "6. 3-Tier Pooled VRAM + 192 GB RAM + Read-Only Direct-IO NVMe (Magnitude)".into(),
            engine_flag: "magnitude serve (Tier-1 Pooled VRAM + Tier-2 Unswapped RAM + Tier-3 Uncached Read-Only NVMe)".into(),
            target_model_scale: "200 GB - 1.5+ TB Ultra-Sparse Frontier MoEs (500B-2.8T total / 16B-104B active)".into(),
            memory_placement: "Attention + hottest experts in GPU VRAM; warm experts in 192 GB RAM; cold experts & O(1) Engram tables streamed read-only from Gen4/Gen5 NVMe with zero flash wear".into(),
            paired_speedups: vec![
                "zero_wear_readonly_direct_uncached_nvme_io".into(),
                "predictive_layer_ahead_expert_prefetch".into(),
                "flexing_idle_kv_and_dspark_speculative".into(),
            ],
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterEndpointVramSlice {
    pub node_id: String,
    pub gpu_model: String,
    pub usable_vram_gb: f64,
    pub mem_bandwidth_gbps: f64,
    /// Loopback encrypted QUIC tunnel `127.0.0.1:<port>` (`None` for the local Hub GPU).
    pub rpc_tunnel_endpoint: Option<String>,
    pub rtt_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterPooledMoeRequest {
    pub model_id: String,
    pub total_model_gb: f64,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub total_layers: u32,
    pub routed_experts_top_k: u32,
    pub hub_usable_vram_gb: f64,
    pub hub_vram_bandwidth_gbps: f64,
    pub hub_pcie_dma_gbps: f64,
    pub hub_total_ram_gb: f64,
    pub hub_free_ram_gb: f64,
    pub hub_ram_bandwidth_gbps: f64,
    pub hub_cpu_logical_cores: u32,
    pub hub_nvme_free_gb: f64,
    pub hub_nvme_read_gbps: f64,
    pub context_tokens: u32,
    pub os_ram_reserve_gb: f64,
    pub peers: Vec<ClusterEndpointVramSlice>,
    pub detected_draft_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterPooledMoePlan {
    pub model_id: String,
    pub feasible: bool,
    pub housing_mode: String,
    pub endpoint_count: usize,
    pub pooled_usable_vram_gb: f64,
    pub hub_safe_ram_budget_gb: f64,
    pub tier1_pooled_vram_allocated_gb: f64,
    pub tier2_hub_ram_experts_gb: f64,
    pub tier3_nvme_direct_io_gb: f64,
    pub distributed_moe_cache_mib: u32,
    pub moe_cache_cpu_share: f64,
    #[serde(default)]
    pub cpu_share_profiled: bool,
    pub n_cpu_moe_layers: u32,
    #[serde(default)]
    pub tail_cpu_moe_override: Option<String>,
    pub use_full_cpu_moe_with_gpu_cache: bool,
    /// True when single-host Sparse MoE fits in the high-hit ClassLRU regime (`b13435+`
    /// `-fit off --cpu-moe --moe-cache-fit -fitt <fit_target_mib>`), auto-sizing `--moe-cache-mib`
    /// to exact post-KV/post-draft free GPU VRAM (`~4.2x` decode speedup over plain `-cmoe`).
    #[serde(default)]
    pub use_moe_cache_fit: bool,
    /// Per-device OS compositor/co-tenant safety margin in MiB passed via `-fitt` (`--fit-target`).
    #[serde(default)]
    pub fit_target_mib: u32,
    pub rpc_endpoints: Vec<String>,
    pub tensor_split: String,
    pub kv_cache_quant: String,
    pub speculative_accelerator: String,
    pub estimated_single_gpu_tps: f64,
    pub estimated_cluster_pooled_tps: f64,
    pub cluster_speedup_vs_single_gpu_x: f64,
    pub native_launch_command: String,
    pub rationale: String,
}

/// Returns the OS-safe `-fitt` (`--fit-target`) GPU free-VRAM margin in MiB for `llama-server`
/// `--moe-cache-fit` (`b13435+`): `2048` MiB on Windows WDDM / macOS and `1536` MiB on Linux DRM.
pub fn os_default_moe_cache_fit_target_mib(os_family: &str) -> u32 {
    if os_family.trim().eq_ignore_ascii_case("linux") {
        1_536
    } else {
        2_048
    }
}

/// Builds a zero-ping-pong tail-layer tensor override (`blk\.(45|46|47|48)\.ffn_.*_exps\.=CPU`)
/// so when `--rpc` peers hold lower layers `0..K`, CPU-offloaded MoE experts live strictly on the
/// Hub's local `CUDA0` tail layers `(total_layers - tail_layers)..total_layers` (`0` Ethernet hops!).
pub fn build_tail_cpu_moe_override_regex(total_layers: u32, tail_layers: u32) -> Option<String> {
    if total_layers == 0 || tail_layers == 0 {
        return None;
    }
    let clamped = tail_layers.min(total_layers);
    let start = total_layers.saturating_sub(clamped);
    let indices: Vec<String> = (start..total_layers).map(|i| i.to_string()).collect();
    Some(format!(r"blk\.({})\.ffn_.*_exps\.=CPU", indices.join("|")))
}

/// Plans optimal multi-endpoint **Pooled Cluster VRAM + Hub 192 GB RAM (+ Tier-3 NVMe)** execution,
/// combining encrypted QUIC `ggml-rpc` endpoint GPUs with native `--cpu-moe` / `--n-cpu-moe`,
/// distributed `--moe-cache-mib`, closed-form FreeToken `q*` `--moe-cache-cpu-share`, and lossless
/// speculative acceleration (`DFlash2` / `DSpark` / `MTP` or zero-VRAM `ngram-mod`).
pub fn plan_cluster_pooled_vram_ram_moe(req: &ClusterPooledMoeRequest) -> ClusterPooledMoePlan {
    plan_cluster_pooled_moe_for_model(req, None, None)
}

/// File-backed preview and launch use the same decoder, expert and state sizes.
/// A hardware report of unified memory takes precedence over inference from link rates.
pub fn plan_cluster_pooled_moe_for_model(
    req: &ClusterPooledMoeRequest,
    geometry: Option<&crate::wan_split_planner::MoeGeometry>,
    unified_memory: Option<bool>,
) -> ClusterPooledMoePlan {
    let total_gb = sanitize_finite_f64(req.total_model_gb, 0.5, 4_096.0, 35.0);
    let total_params = sanitize_finite_f64(req.total_params_b, 0.5, 4_096.0, 35.0);
    let active_params = sanitize_finite_f64(req.active_params_b, 0.25, total_params, 3.5);
    let layers = geometry.map_or_else(|| req.total_layers.clamp(8, 256), |g| g.layers);
    let top_k = geometry.map_or_else(|| req.routed_experts_top_k.clamp(1, 64), |g| g.top_k);
    let ctx = req.context_tokens.clamp(2_048, 4_194_304);

    let hub_vram = sanitize_finite_f64(req.hub_usable_vram_gb, 0.0, 1_024.0, 18.0);
    let hub_bw = sanitize_finite_f64(req.hub_vram_bandwidth_gbps, 50.0, 16_384.0, 1_008.0);
    let hub_ram_bw = sanitize_finite_f64(req.hub_ram_bandwidth_gbps, 8.0, 16_384.0, 64.0);
    let hub_pcie_bw = sanitize_finite_f64(req.hub_pcie_dma_gbps, 0.5, 16_384.0, 25.0);
    let hub_total_ram = sanitize_finite_f64(req.hub_total_ram_gb, 4.0, 8_192.0, 64.0);
    let hub_free_ram = sanitize_finite_f64(req.hub_free_ram_gb, 0.0, hub_total_ram, hub_total_ram * 0.5);
    let os_reserve = sanitize_finite_f64(req.os_ram_reserve_gb, 1.0, 64.0, 4.5);
    // Unified Memory Guard (Apple Silicon M1-M9 & AMD Strix Halo/Point UMA): when DMA/bus >= 120 GB/s
    // or VRAM & RAM share the same unified bandwidth pool, never double-count UMA as a second host-RAM tier!
    let is_single_pool_uma = unified_memory.unwrap_or(hub_pcie_bw >= 120.0
        || ((hub_bw - hub_ram_bw).abs() <= 2.0 && hub_vram >= hub_total_ram * 0.40));
    let safe_hub_ram = if is_single_pool_uma {
        0.0
    } else {
        (hub_free_ram - os_reserve).max(0.0)
    };
    let nvme_free = sanitize_finite_f64(req.hub_nvme_free_gb, 0.0, 65_536.0, 100.0);
    let nvme_bw = sanitize_finite_f64(req.hub_nvme_read_gbps, 0.5, 64.0, 6.8);

    let all_healthy_peers: Vec<&ClusterEndpointVramSlice> = req
        .peers
        .iter()
        .filter(|p| p.usable_vram_gb >= 1.5 && p.rpc_tunnel_endpoint.as_deref().is_some_and(|s| !s.is_empty()))
        .collect();

    // Quantized KV sizing (`q8_0` below 64K, `q4_0` at >= 64K context)
    let kv_quant = if ctx >= 65_536 { "q4_0" } else { "q8_0" };
    let kv_bytes_per_1k = if kv_quant == "q4_0" { 0.013 } else { 0.022 };
    let width_scale = (active_params / 8.0).sqrt().clamp(0.55, 2.5);
    let kv_vram_gb = ((ctx as f64 / 1024.0) * kv_bytes_per_1k * width_scale).clamp(0.3, 18.0);
    let dense_attention_gb = if total_params >= 180.0 {
        (active_params * 0.42)
            .clamp(4.5, 11.5)
            .min(total_gb * 0.16)
    } else {
        (total_gb * 0.055)
            .clamp(1.4, ((active_params / total_params) * total_gb * 0.70).clamp(1.8, 12.0))
            .min(total_gb * 0.38)
    };
    let dense_attention_gb = geometry.map_or(dense_attention_gb, |g| g.dense_gib);
    let kv_vram_gb = geometry.map_or(kv_vram_gb, |g| {
        if g.unknown_state_blocks == 0 { g.live_state_gib } else { g.live_state_gib.max(kv_vram_gb) }
    });
    // Reserve ~1.9 GB for global token_embd/output.weight + per-GPU CUDA/RPC graph buffers so
    // neither Windows GPU crosses the 85% WDDM shared-RAM cliff (`51.18 tok/s` vs `5.12 tok/s`).
    let scratch_gb = 1.90;
    let min_vram_needed = dense_attention_gb + kv_vram_gb + scratch_gb;

    // Prefer low-RTT wired peers (rtt_ms <= 3.5 ms) over Wi-Fi peers, and NEVER pull >15 ms WAN peers
    // into synchronous token-by-token `--rpc` pooling when local `(hub_vram + safe_hub_ram) >= total_gb`
    // (or `<= 15 ms` LAN peers already satisfy VRAM + RAM capacity).
    let peer_rtt = |p: &ClusterEndpointVramSlice| -> f64 {
        sanitize_finite_f64(p.rtt_ms, 0.01, 2_000.0, 1.0)
    };
    let wired_peers: Vec<&ClusterEndpointVramSlice> = all_healthy_peers
        .iter()
        .copied()
        .filter(|p| peer_rtt(p) <= 3.5)
        .collect();
    let lan_peers_le_15ms: Vec<&ClusterEndpointVramSlice> = all_healthy_peers
        .iter()
        .copied()
        .filter(|p| peer_rtt(p) <= 15.0)
        .collect();
    let wired_vram_sum: f64 = wired_peers
        .iter()
        .map(|p| sanitize_finite_f64(p.usable_vram_gb, 0.0, 1_024.0, 0.0))
        .sum();
    let lan_vram_sum: f64 = lan_peers_le_15ms
        .iter()
        .map(|p| sanitize_finite_f64(p.usable_vram_gb, 0.0, 1_024.0, 0.0))
        .sum();
    let local_fits_vram_plus_ram =
        hub_vram >= min_vram_needed && (hub_vram + safe_hub_ram) >= total_gb;
    let healthy_peers: Vec<&ClusterEndpointVramSlice> = if !wired_peers.is_empty()
        && wired_peers.len() < all_healthy_peers.len()
        && (hub_vram + wired_vram_sum) >= min_vram_needed
        && (hub_vram + wired_vram_sum + safe_hub_ram) >= total_gb
    {
        wired_peers
    } else if local_fits_vram_plus_ram
        || ((hub_vram + lan_vram_sum) >= min_vram_needed
            && (hub_vram + lan_vram_sum + safe_hub_ram) >= total_gb)
    {
        lan_peers_le_15ms
    } else {
        all_healthy_peers
    };

    let peer_vram_sum: f64 = healthy_peers
        .iter()
        .map(|p| sanitize_finite_f64(p.usable_vram_gb, 0.0, 1_024.0, 0.0))
        .sum();
    let pooled_vram_gb = hub_vram + peer_vram_sum;
    let endpoint_count = 1 + healthy_peers.len();
    let multi_node_rpc = !healthy_peers.is_empty();

    let vram_for_experts = (pooled_vram_gb - min_vram_needed).max(0.0);
    let total_expert_gb = (total_gb - dense_attention_gb).max(0.0);
    let vram_expert_gb = vram_for_experts.min(total_expert_gb);
    let rem_after_pooled_vram = (total_expert_gb - vram_expert_gb).max(0.0);
    let ram_expert_gb = safe_hub_ram.min(rem_after_pooled_vram);
    let nvme_spill_gb = (rem_after_pooled_vram - ram_expert_gb).max(0.0);

    let feasible = pooled_vram_gb >= min_vram_needed && nvme_free >= nvme_spill_gb;

    // Closed-form q* CPU co-execution share `F* = 1 - r*` for `--moe-cache-cpu-share`
    let hit_ratio = if total_expert_gb <= 0.01 || rem_after_pooled_vram <= 0.01 {
        1.0
    } else {
        let frac = (vram_expert_gb / total_expert_gb).clamp(0.0, 1.0);
        (0.26 + 0.72 * frac.powf(0.45)).clamp(0.26, 0.98)
    };
    let misses = if hit_ratio >= 0.995 {
        0
    } else {
        (((1.0 - hit_ratio) * top_k as f64).ceil() as u32).clamp(1, top_k)
    };
    let q_star = solve_q_star_bandwidth_split(
        misses,
        req.hub_pcie_dma_gbps,
        req.hub_ram_bandwidth_gbps,
        hub_bw,
        req.hub_cpu_logical_cores,
        is_single_pool_uma,
    );
    let measured_split = q_star.combined_miss_bandwidth_gbps > 0.0;
    let cpu_share = if !measured_split {
        0.0
    } else {
        ((1.0 - q_star.pcie_fill_ratio).clamp(0.0, 1.0) * 100.0).round() / 100.0
    };

    let full_vram_fit = rem_after_pooled_vram <= 0.05;
    // Golden Multi-Node Rule: Never enable dynamic `--moe-cache-mib` per-token weight uploads
    // when `--rpc` peers are attached over Ethernet/Wi-Fi. Use dynamic `q*` LRU expert caching
    // strictly on single-host local PCIe DMA (`!multi_node_rpc`), and static `--n-cpu-moe <N>`
    // (zero network weight traffic during decode; ~16 KB activation vectors only) across `--rpc`.
    let distributed_cache_mib = if full_vram_fit || multi_node_rpc {
        0
    } else {
        ((vram_expert_gb * 1024.0 * 0.94).floor().clamp(512.0, 262_144.0)) as u32
    };
    let offload_layer_frac = if total_expert_gb <= 0.01 {
        0.0
    } else {
        (rem_after_pooled_vram / total_expert_gb).clamp(0.0, 1.0)
    };
    let n_cpu_moe_layers = if full_vram_fit {
        0
    } else {
        ((layers as f64 * offload_layer_frac).ceil() as u32).clamp(1, layers)
    };
    let use_full_cpu_moe = !full_vram_fit && !multi_node_rpc && distributed_cache_mib >= 1_024;
    // Two-Regime ClassLRU (`--moe-cache-fit`) vs Bandwidth-Saturated `q*` Co-Execution Law:
    // - Regime 1 (`cache_coverage >= 0.22 && total_gb < 68.0`, e.g. 26B-95B Sparse MoEs on 16-48 GB GPUs):
    //   use `llama-server` (`b13435+`) `-fit off --cpu-moe --moe-cache-fit -fitt <margin>` with
    //   `effective_cpu_share = 0.0` so 100% of ClassLRU misses stream into GPU VRAM (`~4.2x` speedup).
    // - Regime 2 (`cache_coverage < 0.22 || total_gb >= 68.0`, e.g. 120B-284B+ ultra-giant MoEs):
    //   keep explicit WDDM-clamped `--moe-cache-mib` + `q*` `--moe-cache-cpu-share` so CPU SIMD and
    //   PCIe DMA co-execute misses in parallel without hitting dense MLA+Engram WDDM cliffs.
    let expert_cache_coverage = if total_expert_gb > 0.1 {
        (vram_expert_gb / total_expert_gb).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let use_moe_cache_fit = use_full_cpu_moe && expert_cache_coverage >= 0.22 && total_gb < 68.0;
    let fit_target_mib = if use_moe_cache_fit {
        os_default_moe_cache_fit_target_mib(std::env::consts::OS)
    } else {
        0
    };
    let effective_cpu_share = if multi_node_rpc || use_moe_cache_fit {
        0.0
    } else {
        cpu_share
    };

    // CRITICAL `llama.cpp` `--rpc` Ordering & WDDM Headroom Law: front layers `0..K` map to `RPC0..`
    // FIRST and tail layers map to Hub `CUDA0` LAST; size peer weights by WDDM-safe front-layer capacity,
    // strictly clamping cumulative `peer_assigned_layers` so multi-peer sums NEVER exceed `layers`
    // and Hub `-ot` CPU-MoE layers NEVER collide with remote `RPC0..N` front layers (`P1-04`)!
    let full_layer_gb = (total_gb / layers.max(1) as f64).max(0.20);
    let front_layer_cost_gb = if total_params >= 180.0 {
        full_layer_gb * 1.14
    } else {
        full_layer_gb * 1.03
    };
    let hub_can_host_cuda_tail = hub_vram >= 2.6;
    let max_peer_total_layers = if hub_can_host_cuda_tail {
        layers.saturating_sub(4).max(1)
    } else {
        layers
    };
    let mut rpc_endpoints = Vec::with_capacity(healthy_peers.len());
    let mut split_weights = Vec::with_capacity(endpoint_count);
    let mut peer_assigned_layers = 0u32;
    for (p_idx, p) in healthy_peers.iter().enumerate() {
        if let Some(ref ep) = p.rpc_tunnel_endpoint {
            if !full_vram_fit {
                let remaining_peers_after = healthy_peers.len().saturating_sub(p_idx + 1) as u32;
                let max_here = max_peer_total_layers
                    .saturating_sub(peer_assigned_layers)
                    .saturating_sub(remaining_peers_after);
                if max_here == 0 {
                    continue;
                }
                let safe_peer_budget = (p.usable_vram_gb - 1.6).max(1.0);
                let peer_layers = ((safe_peer_budget / front_layer_cost_gb).floor() as u32)
                    .clamp(1, max_here);
                rpc_endpoints.push(ep.clone());
                peer_assigned_layers = peer_assigned_layers.saturating_add(peer_layers);
                split_weights.push(format!("{peer_layers}"));
            } else {
                rpc_endpoints.push(ep.clone());
                split_weights.push(format!("{:.1}", p.usable_vram_gb.max(1.0)));
            }
        }
    }
    let hub_layers = if !full_vram_fit && !rpc_endpoints.is_empty() {
        let hl = if hub_can_host_cuda_tail {
            layers.saturating_sub(peer_assigned_layers).max(1)
        } else {
            layers.saturating_sub(peer_assigned_layers)
        };
        split_weights.push(format!("{hl}"));
        hl
    } else {
        let hub_split_weight = (hub_vram + (ram_expert_gb * 0.55).min(hub_vram * 0.35)).max(1.0);
        split_weights.push(format!("{hub_split_weight:.1}"));
        layers
    };
    let effective_tail_cpu_moe_layers = if multi_node_rpc && !rpc_endpoints.is_empty() && !full_vram_fit {
        // Reserve Hub CUDA0 headroom for global `token_embd`, LM `output.weight`, KV cache,
        // and CUDA graph scratch so Hub tail layers never overflow Windows WDDM (`23.2 GiB` spill).
        let hub_fixed_overhead_gb = (kv_vram_gb + scratch_gb + 1.50).min(hub_vram * 0.65);
        let hub_weight_budget_gb = (hub_vram - hub_fixed_overhead_gb).max(0.0);
        let hub_gpu_layer_cap = ((hub_weight_budget_gb / full_layer_gb).floor() as u32).min(hub_layers);
        let min_tail_for_hub_wddm = hub_layers.saturating_sub(hub_gpu_layer_cap);
        n_cpu_moe_layers.max(min_tail_for_hub_wddm).min(hub_layers)
    } else if multi_node_rpc && !rpc_endpoints.is_empty() {
        n_cpu_moe_layers.min(hub_layers)
    } else {
        n_cpu_moe_layers
    };
    let n_cpu_moe_layers = effective_tail_cpu_moe_layers;
    let tail_cpu_moe_override = if multi_node_rpc && !rpc_endpoints.is_empty() && n_cpu_moe_layers > 0 {
        build_tail_cpu_moe_override_regex(layers, n_cpu_moe_layers)
    } else {
        None
    };
    let tensor_split = if rpc_endpoints.is_empty() {
        String::new()
    } else {
        split_weights.join(",")
    };

    // Speculative speedup selection (MoE-honest: never force ngram on sparse MoEs where random
    // expert wakeups hurt decode -4% to -37%; only apply draft speculation when a real drafter exists).
    let (spec_label, spec_cli, spec_mult) = if let Some(ref draft) = req
        .detected_draft_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let dl = draft.to_ascii_lowercase();
        let st = if dl.contains("dflash2") {
            "draft-dflash2"
        } else if dl.contains("dflash") {
            "draft-dflash"
        } else if dl.contains("dspark") {
            "draft-dspark"
        } else if dl.contains("mtp") {
            "draft-mtp"
        } else {
            "draft-simple"
        };
        let q_draft = if draft.contains(' ') && !draft.starts_with('"') {
            format!("\"{draft}\"")
        } else {
            draft.to_string()
        };
        (
            format!("{st} ({draft})"),
            format!("--spec-type {st} -md {q_draft} --spec-draft-n-max 10"),
            if rpc_endpoints.is_empty() { 1.52 } else { 1.38 },
        )
    } else {
        (
            "moe_auto_none (avoids extra expert wakeups)".to_string(),
            String::new(),
            1.0,
        )
    };

    // Compare single-GPU TPS vs Cluster Pooled-VRAM + Hub RAM TPS
    let single_req = FreeTokenAdaptiveMoeRequest {
        model_id: req.model_id.clone(),
        total_model_gb: total_gb,
        total_params_b: total_params,
        active_params_b: active_params,
        routed_experts_top_k: top_k,
        usable_vram_gb: hub_vram,
        total_vram_gb: (hub_vram / 0.82).max(hub_vram + 2.0),
        host_total_ram_gb: hub_total_ram,
        host_free_ram_gb: hub_free_ram,
        nvme_free_gb: nvme_free,
        pcie_dma_gbps: req.hub_pcie_dma_gbps,
        ram_bandwidth_gbps: req.hub_ram_bandwidth_gbps,
        vram_bandwidth_gbps: hub_bw,
        nvme_read_gbps: nvme_bw,
        cpu_logical_cores: req.hub_cpu_logical_cores,
        max_context_tokens: ctx,
        active_context_tokens: ctx.min(16_384),
        unified_memory_architecture: is_single_pool_uma,
        ..Default::default()
    };
    let single_plan = plan_freetoken_for_model(&single_req, geometry);
    let single_tps = single_plan.estimated_decode_tps;

    // Pooled VRAM effective bandwidth + network activation hop cost (~0.35-0.9 ms per RPC hop)
    let eff_vram_bw = if healthy_peers.is_empty() {
        hub_bw
    } else {
        let weighted_bw: f64 = hub_bw * hub_vram
            + healthy_peers
                .iter()
                .map(|p| sanitize_finite_f64(p.mem_bandwidth_gbps, 100.0, 8_192.0, 600.0) * p.usable_vram_gb)
                .sum::<f64>();
        (weighted_bw / pooled_vram_gb.max(1.0)).max(250.0)
    };
    let avg_bytes_per_param = total_gb / total_params;
    let active_ws_gb = (active_params * avg_bytes_per_param).max(1.2);
    let ram_share = if rem_after_pooled_vram <= 0.01 {
        0.0
    } else {
        (ram_expert_gb / rem_after_pooled_vram).clamp(0.0, 1.0)
    };
    let nvme_share = (1.0 - ram_share).max(0.0);
    let rpc_hop_secs: f64 = healthy_peers
        .iter()
        .map(|p| {
            let rtt = sanitize_finite_f64(p.rtt_ms, 0.1, 2_000.0, 1.0).clamp(0.1, 2_000.0);
            let mult = if rtt > 15.0 { 2.0 } else { 0.85 };
            (rtt / 1_000.0) * mult
        })
        .sum();
    // Single-host PCIe uses `--cpu-moe --moe-cache-mib` across all layers; multi-node `--rpc` uses
    // static front-GPU + tail-CPU-MoE (`0` Ethernet weight traffic).
    let step_secs = if multi_node_rpc && !full_vram_fit {
        let gpu_layer_frac = (layers.saturating_sub(n_cpu_moe_layers) as f64 / layers.max(1) as f64)
            .clamp(0.05, 1.0);
        let cpu_tail_frac = (1.0 - gpu_layer_frac).max(0.0);
        let dense_all_layers_gb = (dense_attention_gb * 0.45).min(active_ws_gb * 0.35);
        let routed_active_gb = (active_ws_gb - dense_all_layers_gb).max(0.4);
        let t_vram_static = (dense_all_layers_gb + routed_active_gb * gpu_layer_frac) / (eff_vram_bw * 0.76);
        let cpu_simd_bw = (req.hub_ram_bandwidth_gbps.clamp(16.0, 1_024.0) * 0.74).max(12.0);
        let t_cpu_tail = (routed_active_gb * cpu_tail_frac * ram_share) / cpu_simd_bw;
        let t_nvme_tail = (routed_active_gb * cpu_tail_frac * nvme_share) / (nvme_bw * 0.85);
        t_vram_static + t_cpu_tail + t_nvme_tail + rpc_hop_secs
    } else {
        let dense_plus_hit =
            dense_attention_gb * 0.55 + (active_ws_gb - dense_attention_gb * 0.55).max(0.4) * hit_ratio;
        let missed_gb = (active_ws_gb - dense_attention_gb * 0.55).max(0.4) * (1.0 - hit_ratio);
        let t_vram = dense_plus_hit / (eff_vram_bw * 0.76);
        let t_ram = ((missed_gb * ram_share) / q_star.combined_miss_bandwidth_gbps.max(4.0)) * 0.68;
        let t_nvme = ((missed_gb * nvme_share) / (nvme_bw * 0.85)) * 0.72;
        t_vram.max(t_ram) + (t_vram.min(t_ram) * 0.22) + t_nvme + rpc_hop_secs
    };
    let cluster_tps = if feasible {
        ((1.0 / step_secs.max(0.0020)) * spec_mult).clamp(1.0, 380.0)
    } else {
        0.0
    };
    let speedup_vs_single = if single_tps > 0.1 && cluster_tps > 0.1 {
        ((cluster_tps / single_tps) * 100.0).round() / 100.0
    } else if cluster_tps > 0.1 {
        9.99
    } else {
        1.0
    };

    let housing_mode = if !feasible {
        "insufficient_cluster_vram_or_nvme"
    } else if nvme_spill_gb > 0.5 {
        "three_tier_pooled_vram_plus_hub_ram_plus_direct_io_nvme"
    } else if full_vram_fit && !rpc_endpoints.is_empty() {
        "pooled_multi_endpoint_all_vram_rpc"
    } else if full_vram_fit {
        "single_gpu_all_vram_fused"
    } else if !rpc_endpoints.is_empty() {
        "cluster_pooled_vram_plus_hub_ram_qstar"
    } else {
        "hub_ram_plus_gpu_native_qstar"
    };

    let coexec_threads = ((req.hub_cpu_logical_cores.saturating_mul(5)) / 8).clamp(4, 64);
    let q_model = if req.model_id.contains(' ') && !req.model_id.starts_with('"') {
        format!("\"{}\"", req.model_id)
    } else {
        req.model_id.clone()
    };
    let load_mode_flag = if is_single_pool_uma || (total_gb >= 45.0 && !full_vram_fit) {
        ""
    } else {
        " --load-mode none"
    };
    let mut cmd_parts = vec![format!(
        "llama-server --host 127.0.0.1 --port 1919 -m {q_model} -c {ctx} -ngl 999 -fa on -ctk {kv_quant} -ctv {kv_quant}{load_mode_flag} -t {coexec_threads}"
    )];
    if !rpc_endpoints.is_empty() {
        cmd_parts.push(format!(
            "--rpc {} --split-mode layer -fit off --tensor-split {tensor_split}",
            rpc_endpoints.join(",")
        ));
    }
    if use_moe_cache_fit {
        cmd_parts.push(format!(
            "-fit off --cpu-moe --moe-cache-fit -fitt {fit_target_mib}"
        ));
    } else if use_full_cpu_moe {
        cmd_parts.push(format!("-fit off --cpu-moe --moe-cache-mib {distributed_cache_mib}"));
        if measured_split {
            cmd_parts.push(format!("--moe-cache-cpu-share {effective_cpu_share:.2}"));
        }
    } else if let Some(ref tail_ot) = tail_cpu_moe_override {
        cmd_parts.push(format!("-ot \"{tail_ot}\""));
    } else if n_cpu_moe_layers > 0 {
        cmd_parts.push(format!("--n-cpu-moe {n_cpu_moe_layers}"));
    }
    if !spec_cli.is_empty() {
        cmd_parts.push(spec_cli);
    }
    let native_launch_command = cmd_parts.join(" ");

    let tier1_alloc = (dense_attention_gb + kv_vram_gb + vram_expert_gb).min(pooled_vram_gb);
    let rationale = if !feasible {
        format!("The plan needs {min_vram_needed:.1} GiB of accelerator memory and {nvme_spill_gb:.1} GiB of disk capacity. Available capacity is {pooled_vram_gb:.1} GiB and {nvme_free:.1} GiB respectively.")
    } else {
        let placement = if multi_node_rpc {
            "Static expert placement over RPC".to_owned()
        } else if full_vram_fit {
            "All model weights fit the accelerator budget".to_owned()
        } else if use_full_cpu_moe && !use_moe_cache_fit && measured_split {
            format!("Profiled CPU share for cache misses is {:.0}%", effective_cpu_share * 100.0)
        } else if use_full_cpu_moe {
            "The backend selects the expert cache split".to_owned()
        } else {
            format!("{n_cpu_moe_layers} layers use host experts")
        };
        let tip = if multi_node_rpc && measured_split && single_tps > cluster_tps * 1.15 {
            " Tip: Single-Hub FreeToken q* may be faster for this profile. Compare both placements under load."
        } else {
            ""
        };
        format!("Estimated placement across {endpoint_count} endpoints uses {tier1_alloc:.1} GiB of accelerator memory, {ram_expert_gb:.1} GiB of host RAM and {nvme_spill_gb:.1} GiB of disk spill. {placement}.{tip}")
    };

    ClusterPooledMoePlan {
        model_id: req.model_id.clone(),
        feasible,
        housing_mode: housing_mode.to_string(),
        endpoint_count,
        pooled_usable_vram_gb: (pooled_vram_gb * 10.0).round() / 10.0,
        hub_safe_ram_budget_gb: (safe_hub_ram * 10.0).round() / 10.0,
        tier1_pooled_vram_allocated_gb: (tier1_alloc * 10.0).round() / 10.0,
        tier2_hub_ram_experts_gb: (ram_expert_gb * 10.0).round() / 10.0,
        tier3_nvme_direct_io_gb: (nvme_spill_gb * 10.0).round() / 10.0,
        distributed_moe_cache_mib: distributed_cache_mib,
        moe_cache_cpu_share: effective_cpu_share,
        cpu_share_profiled: measured_split && use_full_cpu_moe && !use_moe_cache_fit,
        n_cpu_moe_layers,
        tail_cpu_moe_override,
        use_full_cpu_moe_with_gpu_cache: use_full_cpu_moe,
        use_moe_cache_fit,
        fit_target_mib,
        rpc_endpoints,
        tensor_split,
        kv_cache_quant: kv_quant.to_string(),
        speculative_accelerator: spec_label,
        estimated_single_gpu_tps: (single_tps * 10.0).round() / 10.0,
        estimated_cluster_pooled_tps: (cluster_tps * 10.0).round() / 10.0,
        cluster_speedup_vs_single_gpu_x: speedup_vs_single,
        native_launch_command,
        rationale,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepseek_v4_flash_284b_calibrates_wddm_safe_cache_mmap_and_8_35_rpc_split() {
        let single = plan_cluster_pooled_vram_ram_moe(&ClusterPooledMoeRequest {
            model_id: "Huihui-DeepSeek-V4-Flash-BF16-abliterated-ds4-Q2.gguf".into(),
            total_model_gb: 80.76,
            total_params_b: 284.0,
            active_params_b: 21.0,
            total_layers: 43,
            routed_experts_top_k: 6,
            hub_usable_vram_gb: 21.2,
            hub_vram_bandwidth_gbps: 1_008.0,
            hub_pcie_dma_gbps: 12.88,
            hub_total_ram_gb: 191.7,
            hub_free_ram_gb: 118.0,
            hub_ram_bandwidth_gbps: 58.0,
            hub_cpu_logical_cores: 32,
            hub_nvme_free_gb: 438.0,
            hub_nvme_read_gbps: 6.8,
            context_tokens: 8_192,
            os_ram_reserve_gb: 4.5,
            peers: Vec::new(),
            detected_draft_model: None,
        });
        assert!(single.feasible);
        assert!(single.use_full_cpu_moe_with_gpu_cache);
        // Must leave >= 10 GiB for dense MLA+DSA+Shared-Expert+Engram+KV so cache never hits 15 GiB WDDM cliff
        assert!(
            (8_000..=11_600).contains(&single.distributed_moe_cache_mib),
            "unexpected 284B cache size: {} MiB",
            single.distributed_moe_cache_mib
        );
        assert!(
            !single.native_launch_command.contains("--load-mode none"),
            ">=45 GB CPU-MoE models must use mmap for 18.7s load instead of 173.6s VirtualAlloc commit"
        );
        assert!(single.native_launch_command.contains("-t 20"));

        let pooled = plan_cluster_pooled_vram_ram_moe(&ClusterPooledMoeRequest {
            model_id: "Huihui-DeepSeek-V4-Flash-BF16-abliterated-ds4-Q2.gguf".into(),
            total_model_gb: 80.76,
            total_params_b: 284.0,
            active_params_b: 21.0,
            total_layers: 43,
            routed_experts_top_k: 6,
            hub_usable_vram_gb: 21.2,
            hub_vram_bandwidth_gbps: 1_008.0,
            hub_pcie_dma_gbps: 12.88,
            hub_total_ram_gb: 191.7,
            hub_free_ram_gb: 118.0,
            hub_ram_bandwidth_gbps: 58.0,
            hub_cpu_logical_cores: 32,
            hub_nvme_free_gb: 438.0,
            hub_nvme_read_gbps: 6.8,
            context_tokens: 8_192,
            os_ram_reserve_gb: 4.5,
            peers: vec![ClusterEndpointVramSlice {
                node_id: "peer-3090".into(),
                gpu_model: "NVIDIA GeForce RTX 3090".into(),
                usable_vram_gb: 20.4,
                mem_bandwidth_gbps: 936.2,
                rpc_tunnel_endpoint: Some("127.0.0.1:56071".into()),
                rtt_ms: 0.56,
            }],
            detected_draft_model: None,
        });
        assert!(pooled.feasible);
        assert_eq!(pooled.tensor_split, "8,35");
        assert!(pooled.estimated_single_gpu_tps > pooled.estimated_cluster_pooled_tps);
        assert!(pooled.rationale.contains("Tip: Single-Hub FreeToken q*"));
        assert!(
            !single.use_moe_cache_fit,
            "284B ultra-giant MoE keeps explicit WDDM-clamped cache + q* co-execution"
        );
    }

    #[test]
    fn sparse_35b_moe_on_16gb_gpu_selects_moe_cache_fit_regime_and_pairs_mtp_sidecars() {
        // 1. 35B-A3B Sparse MoE (~21.4 GiB) on a 16 GB GPU (14.2 GiB usable) -> Regime 1 (`--moe-cache-fit`)
        let plan_35b = plan_cluster_pooled_vram_ram_moe(&ClusterPooledMoeRequest {
            model_id: "sparse-35b-a3b-q4_k_m.gguf".into(),
            total_model_gb: 21.4,
            total_params_b: 35.0,
            active_params_b: 3.0,
            total_layers: 40,
            routed_experts_top_k: 8,
            hub_usable_vram_gb: 14.2,
            hub_vram_bandwidth_gbps: 448.0,
            hub_pcie_dma_gbps: 24.1,
            hub_total_ram_gb: 64.0,
            hub_free_ram_gb: 48.0,
            hub_ram_bandwidth_gbps: 68.0,
            hub_cpu_logical_cores: 16,
            hub_nvme_free_gb: 200.0,
            hub_nvme_read_gbps: 6.8,
            context_tokens: 16_384,
            os_ram_reserve_gb: 4.5,
            peers: Vec::new(),
            detected_draft_model: Some("mtp-sparse-35b-a3b-q4_0.gguf".into()),
        });
        assert!(plan_35b.feasible);
        assert!(plan_35b.use_full_cpu_moe_with_gpu_cache);
        assert!(plan_35b.use_moe_cache_fit);
        assert!(plan_35b.fit_target_mib >= 1_536);
        assert_eq!(plan_35b.moe_cache_cpu_share, 0.0);
        assert!(plan_35b
            .native_launch_command
            .contains("-fit off --cpu-moe --moe-cache-fit -fitt"));

        // 2. Hyphenated `mtp-*` sidecar discovery (e.g. `mtp-gemma-4-26B-A4B-it.gguf` -> `Gemma4-26B-A4B-QAT.gguf`)
        let sibs = vec![
            "mmproj-Gemma4-26B-A4B-BF16.gguf".to_string(),
            "mtp-gemma-4-26B-A4B-it.gguf".to_string(),
            "mtp-gemma-4-12B-it.gguf".to_string(),
        ];
        assert_eq!(
            crate::auto_match_dflash2_drafter("Gemma4-26B-A4B-QAT-Balanced-Q4_K_M.gguf", &sibs),
            Some("mtp-gemma-4-26B-A4B-it.gguf".to_string())
        );
        // DFlash2 outranks MTP when both exist for the same model family
        let sibs_both = vec![
            "mtp-qwen4-35b-a3b-q4_0.gguf".to_string(),
            "Qwen4-35B-A3B-DFlash2-MXFP4.gguf".to_string(),
        ];
        assert_eq!(
            crate::auto_match_dflash2_drafter("Qwen4-35B-A3B-Q4_K_M.gguf", &sibs_both),
            Some("Qwen4-35B-A3B-DFlash2-MXFP4.gguf".to_string())
        );
    }
}
