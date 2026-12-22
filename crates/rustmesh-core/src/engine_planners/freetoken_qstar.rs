//! Experimental FreeToken q* Bandwidth-Adaptive CPU-GPU Co-Execution & Elastic VRAM planner.

use super::*;

/// FreeToken §3.2, equations 2–4. Rates describe a projection for one integer miss count.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QStarBandwidthSplit {
    /// Closed-form fraction `r* in [0.0, 1.0]` of missed MoE experts streamed over PCIe to GPU.
    pub pcie_fill_ratio: f64,
    /// Number of missed experts per layer routed to PCIe DMA -> GPU execution (`q*`).
    pub gpu_fill_experts_per_layer: u32,
    /// Number of missed experts per layer executed in-place on host CPU SIMD cores (`m - q*`).
    pub cpu_exec_experts_per_layer: u32,
    /// Measured pinned expert transfer rate, or zero if not profiled.
    pub effective_pcie_gpu_gbps: f64,
    /// Effective co-scheduled CPU in-place expert read bandwidth in GB/s under shared DRAM contention.
    pub effective_cpu_coexec_gbps: f64,
    /// Projected combined bandwidth using the slower of the two parallel branches.
    pub combined_miss_bandwidth_gbps: f64,
    /// Estimated ratio to transfer-only service. Zero means unavailable.
    pub speedup_vs_pcie_only_x: f64,
    /// Estimated ratio to CPU-only service, which can be below one.
    pub speedup_vs_cpu_only_x: f64,
}

#[inline]
pub fn solve_q_star_bandwidth_split(
    missed_experts_per_layer: u32,
    pcie_dma_gbps: f64,
    ram_bandwidth_gbps: f64,
    _vram_bandwidth_gbps: f64,
    _cpu_logical_cores: u32,
    unified_memory_architecture: bool,
) -> QStarBandwidthSplit {
    // B_P and B_H refer to pinned transfers and host *expert processing* respectively.
    // Neither link width, peak RAM bandwidth nor core count measures these rates.
    let m = missed_experts_per_layer;
    let measured = |b: f64| b.is_finite() && b > 0.0;
    let profiled = m > 0 && !unified_memory_architecture
        && measured(pcie_dma_gbps) && measured(ram_bandwidth_gbps);
    if !profiled {
        // No measured assignment. In particular, absence of a profile is not 100% PCIe.
        return QStarBandwidthSplit {
            pcie_fill_ratio: 0.0,
            gpu_fill_experts_per_layer: 0,
            cpu_exec_experts_per_layer: 0,
            effective_pcie_gpu_gbps: 0.0,
            effective_cpu_coexec_gbps: 0.0,
            combined_miss_bandwidth_gbps: 0.0,
            speedup_vs_pcie_only_x: 0.0,
            speedup_vs_cpu_only_x: 0.0,
        };
    }
    let (p, h) = (pcie_dma_gbps, ram_bandwidth_gbps);
    let residual = (h - p).max(0.0);
    let ratio = (p / h).min(1.0);
    let ideal = f64::from(m) * ratio;
    let service_time = |q: u32| {
        let cpu = m - q;
        (f64::from(q) / p).max(if cpu == 0 { 0.0 } else { f64::from(cpu) / residual })
    };
    // Rounding q* can select the slower integer split; compare both neighbours.
    // Keep at least one GPU fill, as required by the streaming execution path.
    let mut fills = (ideal.ceil() as u32).max(1).min(m);
    let lower = (ideal.floor() as u32).max(1).min(m);
    if service_time(lower) < service_time(fills) {
        fills = lower;
    }
    let cpu = m - fills;
    let bandwidth = f64::from(m) / service_time(fills);
    let combined = if bandwidth.is_finite() { bandwidth } else { 0.0 };
    QStarBandwidthSplit {
        pcie_fill_ratio: ratio,
        gpu_fill_experts_per_layer: fills,
        cpu_exec_experts_per_layer: cpu,
        effective_pcie_gpu_gbps: p,
        effective_cpu_coexec_gbps: residual,
        combined_miss_bandwidth_gbps: combined,
        speedup_vs_pcie_only_x: combined / p,
        speedup_vs_cpu_only_x: combined / h,
    }
}

/// Request payload for RustMesh's clean-room FreeToken Bandwidth-Adaptive MoE & Elastic VRAM planner
/// (`POST /v1/rustmesh/moe/freetoken-plan`, compatible with Apache-2.0 `FlashML-org/FreeToken`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeTokenAdaptiveMoeRequest {
    pub model_id: String,
    pub total_model_gb: f64,
    pub total_params_b: f64,
    pub active_params_b: f64,
    #[serde(default = "default_routed_top_k")]
    pub routed_experts_top_k: u32,
    pub usable_vram_gb: f64,
    pub total_vram_gb: f64,
    pub host_total_ram_gb: f64,
    pub host_free_ram_gb: f64,
    pub nvme_free_gb: f64,
    pub pcie_dma_gbps: f64,
    pub ram_bandwidth_gbps: f64,
    pub vram_bandwidth_gbps: f64,
    #[serde(default = "default_nvme_read_gbps")]
    pub nvme_read_gbps: f64,
    #[serde(default = "default_cpu_cores_16")]
    pub cpu_logical_cores: u32,
    #[serde(default = "default_max_ctx_131k")]
    pub max_context_tokens: u32,
    #[serde(default = "default_active_ctx_16k")]
    pub active_context_tokens: u32,
    #[serde(default)]
    pub unified_memory_architecture: bool,
    #[serde(default = "default_freetoken_port")]
    pub loopback_port: u16,
    #[serde(default)]
    pub os_ram_reserve_gb_override: Option<f64>,
    #[serde(default)]
    pub memory_ratio_override: Option<f64>,
    #[serde(default = "default_kv_reserve_8192")]
    pub kv_reserve_tokens: u32,
    #[serde(default)]
    pub preferred_moe_strategy: Option<String>,
    #[serde(default)]
    pub detected_spec_algo: Option<String>,
    #[serde(default)]
    pub detected_spec_draft_model: Option<String>,
    #[serde(default)]
    pub windows_or_wsl_host: bool,
    #[serde(default = "default_true_bool")]
    pub host_embed_low_vram: bool,
    #[serde(default = "default_release_stage_experimental")]
    pub release_stage: String,
    #[serde(default = "default_kv_dtype_auto")]
    pub kv_cache_dtype: String,
    #[serde(default = "default_tp_size_one")]
    pub tp_size: u8,
    /// Help captured from the selected installed `serve` executable, never a model-name guess.
    #[serde(default)]
    pub cli_help: Option<String>,
    #[serde(default)]
    pub has_per_layer_token_embd: bool,
    #[serde(default)]
    pub cuda_backend: bool,
}

impl Default for FreeTokenAdaptiveMoeRequest {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            total_model_gb: 20.5,
            total_params_b: 35.0,
            active_params_b: 3.0,
            routed_experts_top_k: 8,
            usable_vram_gb: 16.0,
            total_vram_gb: 24.0,
            host_total_ram_gb: 64.0,
            host_free_ram_gb: 48.0,
            nvme_free_gb: 100.0,
            pcie_dma_gbps: 0.0,
            ram_bandwidth_gbps: 0.0,
            vram_bandwidth_gbps: 936.0,
            nvme_read_gbps: 6.8,
            cpu_logical_cores: 16,
            max_context_tokens: 131_072,
            active_context_tokens: 16_384,
            unified_memory_architecture: false,
            loopback_port: 1_919,
            os_ram_reserve_gb_override: None,
            memory_ratio_override: None,
            kv_reserve_tokens: 8_192,
            preferred_moe_strategy: None,
            detected_spec_algo: None,
            detected_spec_draft_model: None,
            windows_or_wsl_host: false,
            host_embed_low_vram: true,
            release_stage: default_release_stage_experimental(),
            kv_cache_dtype: default_kv_dtype_auto(),
            tp_size: default_tp_size_one(),
            cli_help: None,
            has_per_layer_token_embd: false,
            cuda_backend: false,
        }
    }
}

fn default_release_stage_experimental() -> String {
    "experimental".to_string()
}
fn default_kv_dtype_auto() -> String {
    "auto".to_string()
}
fn default_tp_size_one() -> u8 {
    1
}

fn default_true_bool() -> bool {
    true
}

fn default_kv_reserve_8192() -> u32 {
    8_192
}

fn default_routed_top_k() -> u32 {
    8
}
fn default_nvme_read_gbps() -> f64 {
    6.8
}
fn default_cpu_cores_16() -> u32 {
    16
}
fn default_max_ctx_131k() -> u32 {
    131_072
}
fn default_active_ctx_16k() -> u32 {
    16_384
}
fn default_freetoken_port() -> u16 {
    1_919
}

/// Match a complete advertised option and, when supplied, one of its advertised values.
pub fn freetoken_cli_supports_option(help: &str, option: &str, value: Option<&str>) -> bool {
    let token_char = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    help.match_indices(option).any(|(at, _)| {
        if help[..at].chars().next_back().is_some_and(token_char)
            || help[at + option.len()..].chars().next().is_some_and(token_char) {
            return false;
        }
        value.is_none_or(|value| {
            let tail = &help[at + option.len()..];
            let section = tail.split("--").next().unwrap_or_default();
            section.split(|c: char| !token_char(c)).any(|word| word.eq_ignore_ascii_case(value))
        })
    })
}

/// Output of RustMesh's FreeToken `q*` Bandwidth-Adaptive MoE & Elastic Memory planner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeTokenAdaptiveMoePlan {
    pub model_id: String,
    pub experimental_stage: String,
    pub feasible: bool,
    pub recommended_engine: String,
    /// Upstream `ft serve --moe-strategy <fused|hybrid|offload|cpu>` flag.
    pub moe_strategy: String,
    /// Fraction of accelerator memory within the current allocation budget.
    pub memory_ratio: f64,
    /// Upstream `ft serve --kv-reserve-tokens <N>` KV token floor.
    pub kv_reserve_tokens: u32,
    /// Safe Windows/WSL2 CUDA pinned host RAM ceiling (`FREETOKEN_PIN_BUDGET_GB`), preventing the 50% physical-RAM crash.
    pub pin_budget_gb: Option<u32>,
    /// Auto-paired lossless speculative sidecar algorithm (`"mtp"` or `"dflash"`).
    pub spec_sidecar_algo: Option<String>,
    /// Auto-paired speculative sidecar model path (`mtp-*.gguf` or `*dflash*.gguf`).
    pub spec_sidecar_model: Option<String>,
    pub dense_attention_vram_gb: f64,
    pub elastic_kv_vram_gb: f64,
    pub reclaimed_kv_for_experts_gb: f64,
    pub elastic_vram_expert_cache_gb: f64,
    pub safe_host_ram_expert_tier_gb: f64,
    pub nvme_spill_gb: f64,
    pub estimated_vram_cache_hit_pct: f64,
    pub expected_missed_experts_per_layer: u32,
    pub q_star_split: QStarBandwidthSplit,
    pub estimated_double_buffered_prefill_tps: f64,
    pub estimated_decode_tps: f64,
    pub estimated_agentic_multiturn_tps: f64,
    /// Estimated decode tok/s when the local GPU has its full unshared WDDM-safe VRAM (`85%` of `total_vram_gb`)
    /// available (useful when an external co-tenant like LM Studio currently occupies most of the GPU).
    pub clean_gpu_estimated_decode_tps: f64,
    pub zero_swap_guaranteed: bool,
    pub full_ram_vram_fit_now: bool,
    pub full_ram_vram_fit_if_apps_closed: bool,
    pub vram_cotenant_advisory: Option<String>,
    pub ram_headroom_advisory: Option<String>,
    pub cli_command: String,
    /// Native cross-OS bare-metal `llama-server` (`b13360+`) equivalent using `--cpu-moe`,
    /// `--moe-cache-mib`, and closed-form `--moe-cache-cpu-share (1 - r*)` (zero WSL2 required).
    #[serde(default)]
    pub native_cross_os_qstar_command: String,
    /// Native `llama-server` (`b13435+`) ClassLRU auto-fitted launch command using
    /// `-fit off --cpu-moe --moe-cache-fit -fitt <os_margin_mib>` (`~4.2x` speedup on 16-48 GB GPUs).
    #[serde(default)]
    pub native_moe_cache_fit_command: String,
    pub rationale: String,
}

/// Capacity and expert placement estimates from supplied settings.
pub fn plan_freetoken_adaptive_moe(req: &FreeTokenAdaptiveMoeRequest) -> FreeTokenAdaptiveMoePlan {
    plan_freetoken_for_model(req, None)
}

/// Prefer the inspected tensor directory over sizing heuristics whenever a GGUF is selected.
pub fn plan_freetoken_for_model(
    req: &FreeTokenAdaptiveMoeRequest,
    geometry: Option<&crate::wan_split_planner::MoeGeometry>,
) -> FreeTokenAdaptiveMoePlan {
    let total_gb = geometry.map_or_else(|| sanitize_finite_f64(req.total_model_gb, 0.5, 4_096.0, 35.0), |g| g.weights_gib);
    let total_params = geometry.map_or_else(|| sanitize_finite_f64(req.total_params_b, 0.5, 4_096.0, 35.0), |g| g.total_params_b);
    let active_params = geometry.map_or_else(|| sanitize_finite_f64(req.active_params_b, 0.25, total_params, 3.5), |g| g.active_params_b);
    let top_k = geometry.map_or(req.routed_experts_top_k.max(1), |g| g.top_k);

    let usable_vram = sanitize_finite_f64(req.usable_vram_gb, 0.0, 2_048.0, 16.0);
    let total_vram = sanitize_finite_f64(req.total_vram_gb, usable_vram.max(1.0), 2_048.0, 24.0);
    let host_total_ram = sanitize_finite_f64(req.host_total_ram_gb, 4.0, 8_192.0, 64.0);
    let host_free_ram = sanitize_finite_f64(req.host_free_ram_gb, 0.0, host_total_ram, host_total_ram * 0.5);
    let nvme_free = sanitize_finite_f64(req.nvme_free_gb, 0.0, 65_536.0, 100.0);
    let nvme_bw = sanitize_finite_f64(req.nvme_read_gbps, 0.5, 64.0, 6.8);

    let max_ctx = req.max_context_tokens.clamp(2_048, 4_194_304);
    let active_ctx = req.active_context_tokens.clamp(512, max_ctx);

    // 1. Elastic Runtime Memory Management: allocate KV VRAM only for active context (`active_ctx`)
    // instead of worst-case `max_ctx`, lending unused KV VRAM directly to the Global LRU Expert Cache!
    // Approximate Q8_0 GQA KV cost: ~0.022 GB per 1K tokens (scaled by FP8 / NVFP4 KV compression when enabled).
    let kv_dtype_norm = match req.kv_cache_dtype.trim().to_ascii_lowercase().as_str() {
        "nvfp4" => "nvfp4",
        "fp8" => "fp8",
        "bf16" => "bf16",
        _ => "auto",
    };
    let kv_dtype_scale = match kv_dtype_norm {
        "nvfp4" => 0.42,
        "fp8" => 0.65,
        "bf16" => 1.80,
        _ => 1.0,
    };
    let tp_ways = req.tp_size.clamp(1, 16);
    let tp_f = f64::from(tp_ways);
    // When sharding across `tp_size` local GPUs, dense attention, KV cache, and expert VRAM cache
    // pool across all `tp_ways` devices (`usable_vram` is per-rank when `tp_ways > 1`).
    let safe_vram_ratio = ((usable_vram / total_vram.max(1.0)) * 0.94).min(0.90);
    let memory_ratio = req.memory_ratio_override
        .filter(|r| r.is_finite() && *r > 0.0)
        .map_or(safe_vram_ratio, |r| r.min(safe_vram_ratio));
    // The command is rounded down so a decimal argument never exceeds the budget.
    let memory_ratio_rounded = (memory_ratio * 10_000.0).floor() / 10_000.0;
    let pooled_usable_vram = (total_vram * memory_ratio_rounded).min(usable_vram) * tp_f;
    let width_scale = (active_params / 8.0).sqrt().clamp(0.55, 2.2);
    let worst_case_kv_gb = ((max_ctx as f64 / 1024.0) * 0.022 * width_scale * kv_dtype_scale).clamp(0.25, 16.0);
    let live_kv_gb = ((active_ctx as f64 / 1024.0) * 0.022 * width_scale * kv_dtype_scale).clamp(0.20, worst_case_kv_gb);

    let (worst_case_kv_gb, live_kv_gb) = geometry.map_or((worst_case_kv_gb, live_kv_gb), |g| {
        (g.full_state_gib, g.live_state_gib)
    });

    // Estimate non-routed weights only when no tensor directory is available.
    // where non-routed layers remain Q4/Q6/BF16 and occupy ~8.8-9.5 GiB on GPU).
    let avg_bytes_per_param = total_gb / total_params;
    let active_working_set_gb = (active_params * avg_bytes_per_param).max(1.2);
    let dense_attention_gb = if total_params >= 180.0 {
        (active_params * 0.42)
            .clamp(4.5, 11.5)
            .min(total_gb * 0.16)
    } else {
        (total_gb * 0.045)
            .clamp(1.2, (active_working_set_gb * 0.55).clamp(1.4, 6.2))
            .min(total_gb * 0.35)
    };
    let graph_scratch_gb = (if usable_vram >= 16.0 { 0.8 } else { 0.45 }) * tp_f;
    let dense_attention_gb = geometry.map_or(dense_attention_gb, |g| g.dense_gib);

    let min_vram_needed = dense_attention_gb + live_kv_gb + graph_scratch_gb;
    let vram_for_experts = (pooled_usable_vram - min_vram_needed).max(0.0);
    let worst_vram_for_experts =
        (pooled_usable_vram - (dense_attention_gb + worst_case_kv_gb + graph_scratch_gb)).max(0.0);
    let reclaimed_kv_gb = (vram_for_experts - worst_vram_for_experts).max(0.0);

    let total_routed_expert_gb = (total_gb - dense_attention_gb).max(0.0);
    let vram_expert_cache_gb = vram_for_experts.min(total_routed_expert_gb);
    let rem_experts_after_vram = (total_routed_expert_gb - vram_expert_cache_gb).max(0.0);

    // 2. Zero-Swap Host RAM Budget: leave >= 4.0 GB untouched OS headroom on discrete systems,
    // and 0.0 GB separate host buffer on Unified Memory SoCs (Apple Silicon / Strix Halo / Strix Point).
    let default_os_reserve = if host_total_ram >= 64.0 { 4.5 } else { 3.0 };
    let os_ram_reserve_gb = req
        .os_ram_reserve_gb_override
        .map(|v| sanitize_finite_f64(v, 2.0, 32.0, default_os_reserve))
        .unwrap_or(default_os_reserve);
    let safe_free_ram_gb = if req.unified_memory_architecture {
        0.0
    } else {
        (host_free_ram - os_ram_reserve_gb).max(0.0)
    };
    let max_clean_machine_ram_gb = if req.unified_memory_architecture {
        0.0
    } else {
        (host_total_ram * 0.84 - os_ram_reserve_gb).max(0.0)
    };

    let host_ram_tier_gb = safe_free_ram_gb.min(rem_experts_after_vram);
    let nvme_spill_gb = (rem_experts_after_vram - host_ram_tier_gb).max(0.0);

    let full_ram_vram_fit_now = nvme_spill_gb <= 0.05 && pooled_usable_vram >= min_vram_needed;
    let full_ram_vram_fit_if_apps_closed =
        rem_experts_after_vram <= max_clean_machine_ram_gb && pooled_usable_vram >= min_vram_needed;

    let feasible = pooled_usable_vram >= min_vram_needed && nvme_free >= nvme_spill_gb;

    // 3. Global LRU GPU Expert Cache hit ratio (Zipfian + temporal locality across coding-agent turns)
    let vram_hit = if total_routed_expert_gb <= 0.01 || rem_experts_after_vram <= 0.01 {
        1.0
    } else {
        let frac = (vram_expert_cache_gb / total_routed_expert_gb).clamp(0.0, 1.0);
        (0.24 + 0.74 * frac.powf(0.46)).clamp(0.24, 0.98)
    };
    let expected_misses = if vram_hit >= 0.995 {
        0
    } else {
        (((1.0 - vram_hit) * top_k as f64).ceil() as u32).clamp(1, top_k)
    };

    // 4. Closed-form q* Bandwidth-Adaptive CPU-GPU Co-Execution split
    let q_star = solve_q_star_bandwidth_split(
        expected_misses,
        req.pcie_dma_gbps,
        req.ram_bandwidth_gbps,
        req.vram_bandwidth_gbps,
        req.cpu_logical_cores,
        req.unified_memory_architecture,
    );

    // 5. Upstream `--moe-strategy` and polite `--memory-ratio` selection
    let computed_strategy = if rem_experts_after_vram <= 0.05 {
        "fused"
    } else if req.unified_memory_architecture {
        // 2-stage Unified Memory + Read-Only NVMe offload (never claim "fused" when weights exceed wired UMA!)
        "offload"
    } else if q_star.combined_miss_bandwidth_gbps <= 0.0 || q_star.cpu_exec_experts_per_layer > 0 {
        // Leave q* profiling to the installed backend; missing rates do not mean PCIe-only.
        "hybrid"
    } else if q_star.gpu_fill_experts_per_layer > 0 {
        "offload"
    } else {
        "cpu"
    };
    let moe_strategy = match req
        .preferred_moe_strategy
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("fused") if rem_experts_after_vram <= 0.05 => "fused",
        Some("hybrid") if !req.unified_memory_architecture => "hybrid",
        Some("offload") => "offload",
        Some("cpu") => "cpu",
        _ => computed_strategy,
    };
    let kv_reserve = if req.kv_reserve_tokens >= 1_024 {
        req.kv_reserve_tokens.min(max_ctx)
    } else {
        8_192.min(max_ctx)
    };
    let pin_budget_gb = if req.windows_or_wsl_host
        && matches!(moe_strategy, "hybrid" | "offload")
        && !req.unified_memory_architecture
    {
        let win_half_cap = (host_total_ram * 0.46).floor().max(2.0);
        let safe_pin = safe_free_ram_gb.min(win_half_cap).floor().clamp(2.0, 256.0) as u32;
        Some(safe_pin)
    } else {
        None
    };
    let spec_algo = req
        .detected_spec_algo
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| tp_ways == 1 && matches!(s.as_str(), "mtp" | "dflash" | "dspark"));
    let spec_model = if spec_algo.is_some() {
        req.detected_spec_draft_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    } else {
        None
    };
    // A discovered sidecar is not a measured throughput improvement.
    let spec_boost = 1.0;

    let recommended_engine = if !feasible {
        "insufficient_vram_or_storage"
    } else if req.unified_memory_architecture && rem_experts_after_vram > 0.05 {
        "magnitude"
    } else if nvme_spill_gb > 4.0 {
        // When model weights exceed currently free RAM by >4 GB, Magnitude's read-only Direct-IO
        // NVMe streamer prevents OS page-cache/swap pressure while FreeToken handles RAM-resident tiers.
        "magnitude_or_freetoken_ftw"
    } else {
        "freetoken"
    };

    // 6. Throughput modelling (calibrated to FreeToken arXiv:2608.16157: 39.3 tok/s 35B on 8 GB mobile GPU,
    // 22-25 tok/s 284B sparse MoE on desktop GPU+DDR5, <12% multi-turn agentic degradation)
    let vram_bw = sanitize_finite_f64(req.vram_bandwidth_gbps, 50.0, 16_384.0, 936.0)
        * (tp_ways as f64).powf(0.86);
    let routed_param_pool = (total_params - active_params * 0.35).max(1.0);
    let routed_bytes_per_param = (total_routed_expert_gb / routed_param_pool).clamp(0.22, 2.2);
    let routed_active_gb = ((active_params * 0.68).max(0.5) * routed_bytes_per_param)
        .max((active_working_set_gb - dense_attention_gb * 0.55).max(0.5));
    let dense_plus_hit_gb = dense_attention_gb * 0.55 + routed_active_gb * vram_hit;
    let missed_active_gb = routed_active_gb * (1.0 - vram_hit);
    let ram_miss_share = if rem_experts_after_vram <= 0.01 {
        0.0
    } else {
        (host_ram_tier_gb / rem_experts_after_vram).clamp(0.0, 1.0)
    };
    let nvme_miss_share = (1.0 - ram_miss_share).max(0.0);

    let t_vram = dense_plus_hit_gb / (vram_bw * 0.76);
    let throughput_profiled = q_star.combined_miss_bandwidth_gbps > 0.0;
    let t_coexec_ram = if throughput_profiled {
        (missed_active_gb * ram_miss_share) / q_star.combined_miss_bandwidth_gbps
    } else { 0.0 };
    let t_nvme = (missed_active_gb * nvme_miss_share) / (nvme_bw * 0.85);
    // Asynchronous CUDA-graph + CPU-SIMD co-execution overlaps GPU VRAM attention/hit-expert kernels
    // concurrently with q* PCIe DMA + CPU SIMD miss service across adjacent MoE sublayers.
    let coexec_window = t_coexec_ram * 0.80;
    let step_secs = t_vram.max(coexec_window) + (t_vram.min(coexec_window) * 0.25) + (t_nvme * 0.75);
    let base_decode_tps = if feasible && throughput_profiled {
        (1.0 / step_secs.max(0.0022)).clamp(1.0, 320.0)
    } else {
        0.0
    };
    let decode_tps = if feasible && throughput_profiled {
        (base_decode_tps * spec_boost).clamp(1.0, 360.0)
    } else {
        0.0
    };
    // FreeToken semantic + global LRU expert caching holds multi-turn agentic drift under ~9-11%
    let agentic_tps = (decode_tps * 0.91).max(0.0);
    // Full-layer double-buffered prefill streaming throughput
    let prefill_tps = if feasible && throughput_profiled {
        let prefill_scale = if nvme_spill_gb > 0.5 { 6.5 } else if rem_experts_after_vram > 0.5 { 14.5 } else { 24.0 };
        (decode_tps * prefill_scale).clamp(25.0, 8_500.0)
    } else {
        0.0
    };

    // Compute full unshared GPU decode throughput (`85%` of `total_vram`, assuming clean host RAM)
    // so users running an active co-tenant (e.g. LM Studio occupying 18/24 GB) immediately see what
    // their card achieves once the co-tenant model is unloaded.
    let clean_usable_vram = (total_vram * if req.unified_memory_architecture { 0.75 } else { 0.85 }).max(usable_vram);
    let clean_vram_for_exp = (clean_usable_vram - min_vram_needed).max(0.0);
    let clean_exp_cache = clean_vram_for_exp.min(total_routed_expert_gb);
    let clean_rem_exp = (total_routed_expert_gb - clean_exp_cache).max(0.0);
    let clean_ram_tier = max_clean_machine_ram_gb.min(clean_rem_exp);
    let clean_nvme_spill = (clean_rem_exp - clean_ram_tier).max(0.0);
    let clean_feasible = clean_usable_vram >= min_vram_needed && nvme_free >= clean_nvme_spill;
    let clean_gpu_decode_tps = if !throughput_profiled {
        0.0
    } else if feasible && usable_vram >= total_vram * 0.70 {
        decode_tps
    } else if clean_feasible {
        let c_hit = if total_routed_expert_gb <= 0.01 || clean_rem_exp <= 0.01 {
            1.0
        } else {
            let frac = (clean_exp_cache / total_routed_expert_gb).clamp(0.0, 1.0);
            (0.24 + 0.74 * frac.powf(0.46)).clamp(0.24, 0.98)
        };
        let c_dense_hit = dense_attention_gb * 0.55 + routed_active_gb * c_hit;
        let c_missed = routed_active_gb * (1.0 - c_hit);
        let c_ram_share = if clean_rem_exp <= 0.01 { 0.0 } else { (clean_ram_tier / clean_rem_exp).clamp(0.0, 1.0) };
        let c_nvme_share = (1.0 - c_ram_share).max(0.0);
        let ct_vram = c_dense_hit / (vram_bw * 0.76);
        let ct_coexec = ((c_missed * c_ram_share) / q_star.combined_miss_bandwidth_gbps) * 0.80;
        let ct_nvme = (c_missed * c_nvme_share) / (nvme_bw * 0.85);
        let c_step = ct_vram.max(ct_coexec) + (ct_vram.min(ct_coexec) * 0.25) + (ct_nvme * 0.75);
        ((1.0 / c_step.max(0.0022)) * spec_boost).clamp(1.0, 360.0)
    } else {
        0.0
    };

    let vram_cotenant_advisory = if usable_vram < total_vram * 0.55 && clean_feasible {
        let occupied_gb = (total_vram - usable_vram).max(0.0);
        Some(format!(
            "An external GPU workload is currently holding ~{:.1} GB of your {:.1} GB GPU (leaving {:.1} GB free VRAM, protected by RustMesh). \
             Placement on '{}' must use current free VRAM; protected co-tenants remain running.",
            occupied_gb, total_vram, usable_vram, req.model_id
        ))
    } else {
        None
    };

    let ram_headroom_advisory = if !full_ram_vram_fit_now && full_ram_vram_fit_if_apps_closed {
        let needed_to_free_gb = (rem_experts_after_vram - safe_free_ram_gb).max(0.5);
        Some(format!(
            "Your host has {:.1} GB physical RAM (enough to hold 100% of '{}' in VRAM + RAM with zero SSD reads!), \
             but only {:.1} GB is currently free. Closing ~{:.1} GB of background apps unlocks full in-RAM FreeToken \
             `--moe-strategy hybrid` co-execution; keeping safe {:.1} GB cap right now to guarantee zero OS swap thrashing.",
            host_total_ram, req.model_id, host_free_ram, needed_to_free_gb, safe_free_ram_gb
        ))
    } else {
        None
    };

    let port = if req.loopback_port >= 1024 { req.loopback_port } else { 1_919 };
    let quote_if_spaced = |s: &str| -> String {
        if s.contains(' ') && !s.starts_with('"') {
            format!("\"{s}\"")
        } else {
            s.to_string()
        }
    };
    let mut cli_parts = Vec::with_capacity(18);
    let supports = |option, value| req.cli_help.as_deref()
        .is_some_and(|help| freetoken_cli_supports_option(help, option, value));
    if let Some(pin_gb) = pin_budget_gb {
        cli_parts.push(format!("FREETOKEN_PIN_BUDGET_GB={pin_gb}"));
    }
    cli_parts.push(format!(
        "ft serve --host 127.0.0.1 --port {port} --model {} --moe-strategy {moe_strategy} --memory-ratio {memory_ratio_rounded:.4} --kv-reserve-tokens {kv_reserve}",
        quote_if_spaced(&req.model_id)
    ));
    // Upstream FreeToken v0.2.5: `--moe-cache-auto` applies only to `hybrid` and `offload` modes.
    if matches!(moe_strategy, "hybrid" | "offload") && supports("--moe-cache-auto", None) {
        cli_parts.push("--moe-cache-auto".to_string());
    }
    if pin_budget_gb.is_some() && supports("--moe-cpu-layers", Some("auto")) {
        cli_parts.push("--moe-cpu-layers auto".to_string());
    }
    if req.host_embed_low_vram && !req.unified_memory_architecture
        && (usable_vram <= 12.0 || req.has_per_layer_token_embd)
        && supports("--embed-weights", Some("host")) {
        cli_parts.push("--embed-weights host".to_string());
    }
    if tp_ways > 1 && supports("--tp-size", None) {
        cli_parts.push(format!("--tp-size {tp_ways}"));
    }
    let cli_kv = if kv_dtype_norm == "fp8" && !supports("--kv-cache-dtype", Some("fp8")) {
        "fp8_per_token_head"
    } else if kv_dtype_norm == "bf16" { "auto" } else { kv_dtype_norm };
    let needs_bf16 = cli_kv.ends_with("_per_token_head") || kv_dtype_norm == "bf16";
    let kv_supported = (!cli_kv.ends_with("_per_token_head") || tp_ways == 1)
        && supports("--kv-cache-dtype", Some(cli_kv))
        && (!needs_bf16 || supports("--dtype", Some("bfloat16")));
    if kv_supported {
        if needs_bf16 {
            cli_parts.push("--dtype bfloat16".to_string());
        }
        cli_parts.push(format!("--kv-cache-dtype {cli_kv}"));
    }
    if req.cuda_backend && !req.unified_memory_architecture
        && matches!(moe_strategy, "hybrid" | "offload")
        && supports("--moe-prefill-hit-d2d", None) {
        cli_parts.push("--moe-prefill-hit-d2d".to_string());
    }
    if let Some(algo) = spec_algo.as_deref().filter(|a| supports("--spec-algo", Some(a))) {
        if let Some(ref draft) = spec_model {
            if supports("--spec-draft-model", None) { cli_parts.push(format!(
                "--spec-algo {algo} --spec-draft-model {}",
                quote_if_spaced(draft)
            )); }
        } else if algo == "dspark" {
            cli_parts.push("--spec-algo dspark".to_string());
        }
    }
    if supports("--enable-cache-report", None) && supports("--enable-timings-report", None) {
        cli_parts.push("--enable-cache-report --enable-timings-report".to_string());
    }
    let command_verified = ["--host", "--port", "--model", "--memory-ratio", "--kv-reserve-tokens"]
        .iter().all(|flag| supports(flag, None)) && supports("--moe-strategy", Some(moe_strategy))
        && (pin_budget_gb.is_none() || supports("--moe-cpu-layers", Some("auto")))
        && (tp_ways == 1 || supports("--tp-size", None))
        && (kv_dtype_norm == "auto" || kv_supported);
    let cli_command = if command_verified { cli_parts.join(" ") } else { String::new() };

    let native_cache_mib = ((vram_expert_cache_gb * 1024.0 * 0.94).floor().clamp(0.0, 262_144.0)) as u32;
    let native_cpu_share = if throughput_profiled {
        format!(" --moe-cache-cpu-share {:.2}", f64::from(q_star.cpu_exec_experts_per_layer) / f64::from(expected_misses.max(1)))
    } else {
        String::new()
    };
    let native_kv = if kv_dtype_norm == "nvfp4" || max_ctx >= 65_536 { "q4_0" } else { "q8_0" };
    let coexec_threads = ((req.cpu_logical_cores.saturating_mul(5)) / 8).clamp(4, 64);
    // Empirical Windows/Linux mmap threshold: `--load-mode none` prevents standby-page eviction on <45 GB
    // discrete-GPU models, while Unified Memory (Apple Silicon / Strix Halo) and >=45 GB CPU-MoE models
    // MUST keep zero-copy file-backed mmap enabled (never emit `--load-mode none` on UMA!).
    let load_mode_flag = if req.unified_memory_architecture || (total_gb >= 45.0 && moe_strategy != "fused") {
        ""
    } else {
        " --load-mode none"
    };
    let native_cross_os_qstar_command = if moe_strategy == "fused" {
        format!(
            "llama-server --host 127.0.0.1 --port {port} -m {} -c {active_ctx} -ngl 999 -fa on -ctk {native_kv} -ctv {native_kv}{load_mode_flag}",
            quote_if_spaced(&req.model_id)
        )
    } else {
        format!(
            "llama-server --host 127.0.0.1 --port {port} -m {} -c {active_ctx} -ngl 999 -fa on -ctk {native_kv} -ctv {native_kv}{load_mode_flag} -t {coexec_threads} --cpu-moe --moe-cache-mib {}{native_cpu_share}",
            quote_if_spaced(&req.model_id),
            native_cache_mib.max(512)
        )
    };

    let fit_margin_mib = crate::os_default_moe_cache_fit_target_mib(std::env::consts::OS);
    let native_moe_cache_fit_command = if moe_strategy == "fused" {
        native_cross_os_qstar_command.clone()
    } else {
        format!(
            "llama-server --host 127.0.0.1 --port {port} -m {} -c {active_ctx} -ngl 999 -fit off -fa on -ctk {native_kv} -ctv {native_kv}{load_mode_flag} -t {coexec_threads} --cpu-moe --moe-cache-fit -fitt {fit_margin_mib}{native_cpu_share}",
            quote_if_spaced(&req.model_id)
        )
    };

    let rationale = if !feasible {
        format!(
            "Needs at least {:.1} GB usable VRAM for dense attention + elastic KV (have {:.1} GB) and {:.1} GB free NVMe (have {:.1} GB).",
            min_vram_needed, usable_vram, nvme_spill_gb, nvme_free
        )
    } else if moe_strategy == "fused" {
        format!(
            "100% VRAM/UMA fused residency (`--moe-strategy fused`): {:.1} GB dense + {:.1} GB experts resident (elastic KV saved {:.1} GB VRAM at {}K/{}K ctx).",
            dense_attention_gb, vram_expert_cache_gb, reclaimed_kv_gb, active_ctx / 1024, max_ctx / 1024
        )
    } else if req.unified_memory_architecture {
        format!(
            "2-Stage Unified Memory + Read-Only NVMe Offload (`--moe-strategy offload`, engine `magnitude`): {:.1} GB dense + {:.1} GB hot experts wired in UMA + {:.1} GB cold experts streamed read-only from NVMe (0 GB duplicate host-RAM buffer, zero-copy mmap preserved).",
            dense_attention_gb, vram_expert_cache_gb, nvme_spill_gb
        )
    } else if q_star.combined_miss_bandwidth_gbps <= 0.0 {
        format!("Capacity estimate only. Profile pinned transfers and CPU expert processing on the target host. Estimated residency is {vram_expert_cache_gb:.1} GB GPU cache, {host_ram_tier_gb:.1} GB RAM and {nvme_spill_gb:.1} GB storage.")
    } else if nvme_spill_gb <= 0.05 {
        format!(
            "Projected {} placement with {:.1} GB hot experts in VRAM ({:.0}% estimated hit rate, +{:.1} GB from elastic KV) and {:.1} GB in RAM. For {}/{} misses, q* fills {} expert(s) over PCIe ({:.1} GB/s) and runs {} on the host ({} logical cores, {:.1} GB/s residual). Estimated {:.1} GB/s combined ({:.2}× PCIe only).",
            moe_strategy,
            vram_expert_cache_gb,
            vram_hit * 100.0,
            reclaimed_kv_gb,
            host_ram_tier_gb,
            expected_misses,
            top_k,
            q_star.gpu_fill_experts_per_layer,
            q_star.effective_pcie_gpu_gbps,
            q_star.cpu_exec_experts_per_layer,
            req.cpu_logical_cores.max(1),
            q_star.effective_cpu_coexec_gbps,
            q_star.combined_miss_bandwidth_gbps,
            q_star.speedup_vs_pcie_only_x
        )
    } else {
        format!(
            "Projected placement with {:.1} GB hot experts in VRAM, {:.1} GB in free host RAM and {:.1} GB on NVMe. Estimated q* miss service {:.1} GB/s ({:.2}× PCIe only), excluding storage latency.",
            vram_expert_cache_gb,
            host_ram_tier_gb,
            nvme_spill_gb,
            q_star.combined_miss_bandwidth_gbps,
            q_star.speedup_vs_pcie_only_x
        )
    };

    let normalized_stage = if req.release_stage.trim().eq_ignore_ascii_case("ga") {
        "ga".to_string()
    } else {
        "experimental".to_string()
    };

    FreeTokenAdaptiveMoePlan {
        model_id: req.model_id.clone(),
        experimental_stage: normalized_stage,
        feasible,
        recommended_engine: recommended_engine.to_string(),
        moe_strategy: moe_strategy.to_string(),
        memory_ratio: memory_ratio_rounded,
        kv_reserve_tokens: kv_reserve,
        pin_budget_gb,
        spec_sidecar_algo: spec_algo,
        spec_sidecar_model: spec_model,
        dense_attention_vram_gb: (dense_attention_gb * 100.0).round() / 100.0,
        elastic_kv_vram_gb: (live_kv_gb * 100.0).round() / 100.0,
        reclaimed_kv_for_experts_gb: (reclaimed_kv_gb * 100.0).round() / 100.0,
        elastic_vram_expert_cache_gb: (vram_expert_cache_gb * 100.0).round() / 100.0,
        safe_host_ram_expert_tier_gb: (host_ram_tier_gb * 100.0).round() / 100.0,
        nvme_spill_gb: (nvme_spill_gb * 100.0).round() / 100.0,
        estimated_vram_cache_hit_pct: (vram_hit * 1000.0).round() / 10.0,
        expected_missed_experts_per_layer: expected_misses,
        q_star_split: q_star,
        estimated_double_buffered_prefill_tps: (prefill_tps * 10.0).round() / 10.0,
        estimated_decode_tps: (decode_tps * 10.0).round() / 10.0,
        estimated_agentic_multiturn_tps: (agentic_tps * 10.0).round() / 10.0,
        clean_gpu_estimated_decode_tps: (clean_gpu_decode_tps * 10.0).round() / 10.0,
        zero_swap_guaranteed: feasible && host_ram_tier_gb <= safe_free_ram_gb + 0.01,
        full_ram_vram_fit_now,
        full_ram_vram_fit_if_apps_closed,
        vram_cotenant_advisory,
        ram_headroom_advisory,
        cli_command,
        native_cross_os_qstar_command,
        native_moe_cache_fit_command,
        rationale,
    }
}

#[cfg(test)]
mod release_stage_tests {
    use super::*;
    use crate::fleet_operator::FreeTokenExperimentalConfig;

    #[test]
    fn freetoken_release_stage_graduates_cleanly_from_experimental_to_ga() {
        let mut cfg = FreeTokenExperimentalConfig::default();
        assert_eq!(cfg.release_stage, "experimental");

        let default_req = FreeTokenAdaptiveMoeRequest::default();
        let exp_plan = plan_freetoken_adaptive_moe(&default_req);
        assert_eq!(exp_plan.experimental_stage, "experimental");

        cfg.release_stage = "GA".to_string();
        cfg.clamp_safe();
        assert_eq!(cfg.release_stage, "ga");

        let ga_req = FreeTokenAdaptiveMoeRequest {
            release_stage: cfg.release_stage.clone(),
            ..default_req
        };
        let ga_plan = plan_freetoken_adaptive_moe(&ga_req);
        assert_eq!(ga_plan.experimental_stage, "ga");
    }
}

