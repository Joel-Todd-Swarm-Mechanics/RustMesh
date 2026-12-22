//! Strata tiered MoE parallel & drafting planner, registry mirror allowlist, and agent connect recipes.

use super::*;

/// Lossless speculative drafting mode selected cleanly per GPU architecture, bus width & workload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftingStackMode {
    /// NVIDIA Compute >= 7.5 and Intel Arc (Xe/Xe2 Battlemage) block-diffusion drafter
    /// (DFlash2 / Sagittarius-A compatible sidecar).
    /// Saves ~800 MiB VRAM vs full auxiliary draft and delivers peak speed on coding/JSON/tool-use.
    DFlash2Nvidia,
    /// Strata v0.2.36 full 512-expert Multi-Token Prediction (`DMTP-5`, depths `1..=6`) for 22+ GiB cards.
    Dmtp5Full512,
    /// Strata v0.2.36 memory-efficient Fast Partial-MTP (`-1.11 GiB` VRAM Hot-64 MXFP4 + 2-bit proxy head,
    /// paired with 4/5-gram `LOOK` on Intel Arc SYCL and `k=2` default on Apple Silicon Metal 4).
    FastPartialMtp,
    /// Built-in lossless Multi-Token Prediction (automatic default across Apple Silicon M1-M5,
    /// AMD RDNA/Strix Halo, Intel Arc, and narrow-bus NVIDIA).
    MtpNative,
    /// Zero-VRAM prompt n-gram speculation for tight 8 GB mobile cards when expert coverage >= 40%.
    NgramModZeroVram,
    /// Strata v0.2.36 low-coverage guard: automatically disables speculative drafting on <= 10.5 GB GPUs
    /// (`RTX 3070`, `RTX 4060`) when GPU expert coverage is below 40% with CPU experts active, preserving
    /// faster plain decode (`40.2 tok/s` at `128K` context with zero SSD reads).
    PlainAutoLowCoverage,
}

impl DraftingStackMode {
    pub fn as_cli_flag(self) -> &'static str {
        match self {
            Self::DFlash2Nvidia => "dflash2",
            Self::Dmtp5Full512 => "dmtp-5",
            Self::FastPartialMtp => "partial-mtp",
            Self::MtpNative => "mtp",
            Self::NgramModZeroVram => "ngram-mod",
            Self::PlainAutoLowCoverage => "none",
        }
    }
}

/// Clean-room pure-Rust 4-Tier Dynamic Expert GPU + CPU + Async Promotion + Pageable-RAM MoE & Drafting Plan
/// aligned with Strata v0.2.36 (MIT, Control 0.1.87, `strata-nemochonk` 0.1.87) unified main engine:
/// supports NVIDIA, AMD (10-arch HIP: Radeon AI PRO R9700 & RX 9000 RDNA 4, RX 7900/7800/7600 & Strix Halo/Point RDNA 3/3.5,
/// RX 6000 RDNA 2), Intel Arc (SYCL Wave 2 Battlemage B70/B65/B60 & Alchemist), and Apple Silicon (Metal 4 M1-M5 Max/Ultra),
/// native `S8_K`/`S4_K`/`S3_K`/`MXFP4` + Unsloth GGUF / K-quant / `.strata` tiers, `DMTP-5` & Fast Partial-MTP,
/// `< 40%` 8 GB plain-decode auto-guard, Smart `--vision-mode auto`, and elastic `128K -> 256K -> 512K -> 1M` context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TieredMoeParallelPlan {
    pub model_name: String,
    pub gpu_model: String,
    pub target_vendor: String,
    pub unified_main_engine: bool,
    #[serde(default)]
    pub strata_engine_version: String,
    pub recommended_engine_route: String,
    pub recommended_quant_tier: String,
    pub supported_k_quant_builds: Vec<String>,
    pub drafting_mode: DraftingStackMode,
    pub drafting_cli_flag: String,
    #[serde(default)]
    pub mtp_draft_steps: u8,
    #[serde(default)]
    pub dflash2_draft_window_tokens: Option<u8>,
    #[serde(default)]
    pub amd_draft_consistency_warning: Option<String>,
    #[serde(default)]
    pub loop_2_steps_enabled: bool,
    #[serde(default)]
    pub kv_grow_enabled: bool,
    #[serde(default)]
    pub kv_grow_rationale: String,
    #[serde(default)]
    pub windows_display_headroom_mib: Option<u64>,
    #[serde(default)]
    pub elastic_max_context_tokens: u32,
    #[serde(default)]
    pub vision_mode: String,
    #[serde(default)]
    pub pageable_ram_overflow_enabled: bool,
    #[serde(default)]
    pub async_expert_promotion: bool,
    #[serde(default)]
    pub gpu_expert_coverage_ratio: f64,
    #[serde(default)]
    pub low_coverage_drafting_disabled: bool,
    #[serde(default)]
    pub recommended_env_vars: BTreeMap<String, String>,
    pub vram_saved_vs_full_draft_mib: u32,
    pub context_tokens: u32,
    pub kv_cache_reserve_mib: u64,
    pub bf16_word_table: bool,
    pub bf16_kl_reduction_est_pct: f64,
    pub supports_multimodal_vision: bool,
    pub hot_expert_vram_mib: u64,
    pub ram_cold_expert_mib: u64,
    pub nvme_spill_mib: u64,
    pub parallel_cpu_gpu_overlap: bool,
    pub estimated_decode_tok_s: f64,
    pub estimated_16k_prefill_secs: f64,
    pub recommended_cli_flags: Vec<String>,
    pub rationale: String,
}

#[allow(clippy::too_many_arguments)]
pub fn plan_tiered_moe_parallel_and_drafting(
    model_name: &str,
    model_weight_gb: f64,
    gpu_model: &str,
    usable_vram_mib: u64,
    host_ram_mib: u64,
    gpu_mem_bandwidth_gbps: f64,
    coding_or_json_workload: bool,
    explicit_drafting: Option<&str>,
) -> TieredMoeParallelPlan {
    plan_tiered_moe_parallel_and_drafting_v2(
        model_name,
        model_weight_gb,
        gpu_model,
        usable_vram_mib,
        host_ram_mib,
        gpu_mem_bandwidth_gbps,
        coding_or_json_workload,
        explicit_drafting,
        131_072,
        None,
        None,
    )
}

/// Extended Strata v0.2.34-aligned planner with explicit context length (e.g. 128K native),
/// K-quant build selection (`Q3_K_XXS`, `Q3_K_XL`, `Q4_K_S`, `Q4_K_M`), and BF16 word table policy.
#[allow(clippy::too_many_arguments)]
pub fn plan_tiered_moe_parallel_and_drafting_v2(
    model_name: &str,
    model_weight_gb: f64,
    gpu_model: &str,
    usable_vram_mib: u64,
    host_ram_mib: u64,
    gpu_mem_bandwidth_gbps: f64,
    coding_or_json_workload: bool,
    explicit_drafting: Option<&str>,
    context_tokens: u32,
    quant_build_override: Option<&str>,
    explicit_bf16_word_table: Option<bool>,
) -> TieredMoeParallelPlan {
    plan_tiered_moe_parallel_and_drafting_v3(
        model_name,
        model_weight_gb,
        gpu_model,
        usable_vram_mib,
        host_ram_mib,
        gpu_mem_bandwidth_gbps,
        coding_or_json_workload,
        explicit_drafting,
        context_tokens,
        quant_build_override,
        explicit_bf16_word_table,
        std::env::consts::OS,
    )
}

/// Full OS-aware Strata v0.2.34 planner supporting Windows vs Linux AMD `--kv-grow` safety,
/// AMD Radeon 890M/880M (`gfx1150` Strix Point `hip-strixpoint` + `STRATA_PP890_MOE`),
/// restored AMD `.strata` `Loop (2 steps)`, Windows `>= 28 GB` `1,280 MiB` display headroom,
/// RDNA 4 Windows WMMA prefill, RX 7900 XT HIP decode-attention scorer removal, and Arc Pro B70 `--batch N`.
#[allow(clippy::too_many_arguments)]
pub fn plan_tiered_moe_parallel_and_drafting_v3(
    model_name: &str,
    model_weight_gb: f64,
    gpu_model: &str,
    usable_vram_mib: u64,
    host_ram_mib: u64,
    gpu_mem_bandwidth_gbps: f64,
    coding_or_json_workload: bool,
    explicit_drafting: Option<&str>,
    context_tokens: u32,
    quant_build_override: Option<&str>,
    explicit_bf16_word_table: Option<bool>,
    os_family: &str,
) -> TieredMoeParallelPlan {
    let low_gpu = gpu_model.to_ascii_lowercase();
    let is_windows = os_family.eq_ignore_ascii_case("windows");
    let is_linux = os_family.eq_ignore_ascii_case("linux");
    let is_apple = rustmesh_hw::is_apple_silicon_label(gpu_model, os_family);
    let is_amd = low_gpu.contains("radeon")
        || low_gpu.contains("amd")
        || low_gpu.contains("instinct")
        || low_gpu.contains("strix")
        || low_gpu.contains("r9700")
        || low_gpu.contains("8060s")
        || low_gpu.contains("8050s")
        || low_gpu.contains("890m")
        || low_gpu.contains("880m")
        || low_gpu.contains("gfx120")
        || low_gpu.contains("gfx1151")
        || low_gpu.contains("gfx1150")
        || low_gpu.contains("gfx110")
        || low_gpu.contains("gfx103");
    let is_amd_rdna4 = is_amd
        && (low_gpu.contains("r9700")
            || low_gpu.contains("9070")
            || low_gpu.contains("9060")
            || low_gpu.contains("rx 90")
            || low_gpu.contains("gfx120")
            || low_gpu.contains("rdna 4")
            || low_gpu.contains("rdna4"));
    let is_amd_strix_point = is_amd
        && (low_gpu.contains("890m")
            || low_gpu.contains("880m")
            || low_gpu.contains("strix point")
            || low_gpu.contains("gfx1150"));
    let is_amd_strix_halo = is_amd
        && !is_amd_strix_point
        && (low_gpu.contains("strix halo")
            || low_gpu.contains("8060s")
            || low_gpu.contains("8050s")
            || low_gpu.contains("ryzen ai max")
            || low_gpu.contains("gfx1151"));
    let is_amd_rdna3 = is_amd
        && !is_amd_rdna4
        && (is_amd_strix_halo
            || is_amd_strix_point
            || low_gpu.contains("7900")
            || low_gpu.contains("7800")
            || low_gpu.contains("7700")
            || low_gpu.contains("7600")
            || low_gpu.contains("w7900")
            || low_gpu.contains("gfx110")
            || low_gpu.contains("rdna 3")
            || low_gpu.contains("rdna3"));
    let is_amd_rdna2 = is_amd
        && !is_amd_rdna4
        && !is_amd_rdna3
        && (low_gpu.contains("6950")
            || low_gpu.contains("6900")
            || low_gpu.contains("6800")
            || low_gpu.contains("6750")
            || low_gpu.contains("6700")
            || low_gpu.contains("6650")
            || low_gpu.contains("6600")
            || low_gpu.contains("w6800")
            || low_gpu.contains("rx 60")
            || low_gpu.contains("gfx103")
            || low_gpu.contains("rdna 2")
            || low_gpu.contains("rdna2"));
    let is_r9700_ultra = is_amd_rdna4 && low_gpu.contains("r9700") && low_gpu.contains("ultra");
    let is_intel_arc = !is_apple
        && !is_amd
        && (low_gpu.contains("intel")
            || low_gpu.contains("arc ")
            || low_gpu.contains("arc pro")
            || low_gpu.contains("b580")
            || low_gpu.contains("b570")
            || low_gpu.contains("b60")
            || low_gpu.contains("b65")
            || low_gpu.contains("b70")
            || low_gpu.contains("a770")
            || low_gpu.contains("a750")
            || low_gpu.contains("battlemage")
            || low_gpu.contains("alchemist"));
    let is_nvidia = !is_apple
        && !is_amd
        && !is_intel_arc
        && (low_gpu.contains("rtx")
            || low_gpu.contains("nvidia")
            || low_gpu.contains("geforce")
            || low_gpu.contains("tesla"));
    let is_narrow_bus_nvidia =
        low_gpu.contains("4060") || low_gpu.contains("3050") || low_gpu.contains("4050");
    let is_mobile_8gb =
        usable_vram_mib <= 7_200 || low_gpu.contains("laptop") || low_gpu.contains("mobile");
    let target_vendor = if is_nvidia {
        "nvidia"
    } else if is_intel_arc {
        "intel_arc"
    } else if is_amd {
        "amd"
    } else if is_apple {
        "apple_silicon"
    } else {
        "generic"
    };
    // Strata v0.2.36: DFlash2, DMTP-5 (512-expert depth 1..=6), and Fast Partial-MTP (-1.11 GiB VRAM).
    let amd_dflash2_capable = is_amd_rdna4 || is_amd_rdna3 || is_amd_rdna2;
    let supports_dflash2 = is_nvidia || is_intel_arc || amd_dflash2_capable;
    let low_model = model_name.to_ascii_lowercase();
    let is_nemochonk_family = low_model.contains("nemochonk")
        || (model_weight_gb >= 32.0
            && (low_model.contains("95b") || low_model.contains("s8_k") || low_model.contains("s4_k")));

    // 1. Choose optimal K-quant / native S-quant build tier (unified across all 4 vendors)
    let recommended_quant_tier = if let Some(q) = quant_build_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        q.to_string()
    } else if is_nemochonk_family {
        if (!is_apple && usable_vram_mib >= 28_000) || (is_apple && usable_vram_mib >= 48_000) {
            "Ultra (S8_K / S4_K / MXFP4)".to_string()
        } else {
            "Compact (S8_K / S4_K / S3_K)".to_string()
        }
    } else if (!is_apple && usable_vram_mib >= 28_000) || (is_apple && usable_vram_mib >= 48_000) {
        "Ultra (Q4_K_M / Q6_K / UD-Q5_K_XL)".to_string()
    } else if usable_vram_mib >= 16_000 {
        "Balanced (Q4_K_S / UD-IQ4_XS)".to_string()
    } else if usable_vram_mib >= 10_500 {
        "Standard (Q3_K_XL / IQ4_XS)".to_string()
    } else {
        "Compact (Q3_K_XXS / GSQ-RCO IQ3_XXS)".to_string()
    };

    // 2. Full-precision BF16 word table policy (Strata v0.2.32 empirical KL measurements):
    //    - On Q4_K_S: lowers KL divergence by ~5.3% on NVIDIA and ~1.6% on AMD -> auto-enable.
    //    - On Q3_K_XXS: marginally worsens KL (+0.5-0.9%) -> auto-off unless explicitly requested.
    //    - On Apple Silicon Metal: neutral measured gain -> opt-in only.
    let q_low = recommended_quant_tier.to_ascii_lowercase();
    let is_q4_k_s = q_low.contains("q4_k_s");
    let is_q3_xxs = q_low.contains("q3_k_xxs") || q_low.contains("iq3_xxs");
    let bf16_word_table = match explicit_bf16_word_table {
        Some(v) => v,
        None => is_q4_k_s && !is_q3_xxs && (is_nvidia || is_amd),
    };
    let bf16_kl_reduction_est_pct = if !bf16_word_table {
        0.0
    } else if is_q4_k_s && is_nvidia {
        5.3
    } else if is_q4_k_s && is_amd {
        1.6
    } else if is_q4_k_s && is_intel_arc {
        2.5
    } else {
        0.0
    };

    // 3. Elastic Context Ceiling (`128K -> 256K -> 512K -> 1M`, Strata v0.2.36) & KV reserve:
    //    - >= 28 GB discrete GPUs or high-RAM UMA (Apple M-series / Strix Halo / DGX Spark): 1M (1,048,576)
    //    - 12-24 GB discrete GPUs (RTX 4090, RTX 3090, RTX 5080, RX 7900 XT, RX 6700 XT): 512K (524,288)
    //    - 8 GB discrete GPUs (RTX 3070, RTX 4060): 128K (131,072) with zero SSD reads!
    let is_uma_soc = is_apple || is_amd_strix_halo || is_amd_strix_point;
    let elastic_max_context_tokens: u32 = if usable_vram_mib >= 28_000
        || (is_uma_soc && host_ram_mib >= 48_000)
        || low_gpu.contains("gb10")
        || low_gpu.contains("dgx spark")
    {
        1_048_576
    } else if usable_vram_mib >= 10_500 {
        524_288
    } else {
        131_072
    };
    let ctx = context_tokens.clamp(4_096, elastic_max_context_tokens);
    let base_kv_mib: u64 = if usable_vram_mib >= 20_000 {
        2_048
    } else if usable_vram_mib >= 10_500 {
        1_280
    } else {
        896
    };
    // CUDA VMM elastic KV / demand-zero Metal KV scales smoothly without over-reserving upfront VRAM
    let ctx_kv_mib = ((u64::from(ctx) / 1_024) * 10).min(usable_vram_mib / 3);
    let bf16_table_overhead_mib: u64 = if bf16_word_table { 320 } else { 0 };
    let kv_cache_reserve_mib = base_kv_mib.max(ctx_kv_mib) + bf16_table_overhead_mib;

    // 4. Partition weights across 4-Tier Dynamic Expert Engine:
    //    Tier 1: Hot experts in GPU VRAM
    //    Tier 2: Concurrent AVX-512/AVX2/AVX1 CPU missed-expert execution + async RAM->VRAM promotion
    //    Tier 3: Auto-sized pageable RAM overflow when Windows WDDM / Linux TTM pinned RAM caps fill
    //    Tier 4: Read-only NVMe fallback (only if host RAM is genuinely exhausted)
    let windows_display_headroom_mib = if is_windows && !is_apple {
        Some(1_280)
    } else {
        None
    };
    let display_deduct_mib = if is_windows && !is_apple && usable_vram_mib >= 28_000 {
        1_280
    } else {
        0
    };
    let total_weight_mib = (model_weight_gb.max(2.0) * 1_024.0).round() as u64;
    let vram_for_weights = usable_vram_mib
        .saturating_sub(display_deduct_mib)
        .saturating_sub(kv_cache_reserve_mib);
    let hot_expert_vram_mib = total_weight_mib.min(vram_for_weights);
    let remaining_after_vram = total_weight_mib.saturating_sub(hot_expert_vram_mib);
    let safe_ram_budget = if is_uma_soc {
        // Unified Memory SoC: `usable_vram_mib` already bounds the safe wired UMA pool; never
        // allocate an extra CPU-RAM cold expert tier out of the remaining OS reserve!
        0
    } else {
        // Strata v0.2.36 pageable RAM overflow allows up to 82% of host RAM without pinned-memory cliffs
        (host_ram_mib * 82) / 100
    };
    let ram_cold_expert_mib = remaining_after_vram.min(safe_ram_budget);
    let nvme_spill_mib = remaining_after_vram.saturating_sub(ram_cold_expert_mib);
    let gpu_expert_coverage_ratio =
        (hot_expert_vram_mib as f64 / total_weight_mib.max(1) as f64).clamp(0.0, 1.0);

    // Parallel CPU+GPU overlap + async RAM->VRAM hot-expert promotion engage whenever cold experts live in RAM
    let parallel_cpu_gpu_overlap = ram_cold_expert_mib > 0 && hot_expert_vram_mib >= 1_536;
    let pageable_ram_overflow_enabled = ram_cold_expert_mib > 0 && !is_uma_soc;
    let async_expert_promotion = parallel_cpu_gpu_overlap;

    // 5. Smart Vision Mode (`--vision-mode auto`, Strata v0.2.36):
    //    - Discrete GPUs < 22 GiB: CPU vision (`0.00 GiB` VRAM) protects expert pool on 8-20 GB cards
    //    - Discrete GPUs >= 22 GiB or non-Apple UMA (`Strix Halo` / `DGX Spark`): GPU vision (`1.75 GiB` VRAM)
    //    - Apple Silicon Metal: returns clean HTTP 400 on images in v0.2.36 without impacting text health
    let supports_multimodal_vision = !is_apple;
    let vision_mode = if is_apple {
        "unsupported_metal".to_string()
    } else if is_uma_soc || usable_vram_mib >= 21_500 {
        "auto (gpu)".to_string()
    } else {
        "auto (cpu_0mib_vram)".to_string()
    };

    // 6. Choose optimal lossless drafting stack (including Strata v0.2.36 DMTP-5, Fast Partial-MTP,
    //    and automatic < 40% expert-coverage plain-decode guard on 8-10 GB cards).
    let low_vram_low_coverage_guard = usable_vram_mib <= 10_500
        && ram_cold_expert_mib > 0
        && gpu_expert_coverage_ratio < 0.40;
    let mut low_coverage_drafting_disabled = false;
    let drafting_mode = match explicit_drafting.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("dflash2") if supports_dflash2 => DraftingStackMode::DFlash2Nvidia,
        Some("dmtp-5") | Some("dmtp5") => DraftingStackMode::Dmtp5Full512,
        Some("partial-mtp") | Some("fast-partial-mtp") => DraftingStackMode::FastPartialMtp,
        Some("mtp") | Some("auto") => DraftingStackMode::MtpNative,
        Some("ngram") | Some("ngram-mod") => DraftingStackMode::NgramModZeroVram,
        Some("none") | Some("off") | Some("plain") => DraftingStackMode::PlainAutoLowCoverage,
        _ => {
            if low_vram_low_coverage_guard {
                low_coverage_drafting_disabled = true;
                DraftingStackMode::PlainAutoLowCoverage
            } else if is_nemochonk_family {
                if !is_apple && !is_intel_arc && usable_vram_mib >= 21_500 {
                    DraftingStackMode::Dmtp5Full512
                } else {
                    DraftingStackMode::FastPartialMtp
                }
            } else if is_mobile_8gb && usable_vram_mib < 5_800 {
                DraftingStackMode::NgramModZeroVram
            } else if is_nvidia
                && !is_narrow_bus_nvidia
                && (coding_or_json_workload || gpu_mem_bandwidth_gbps >= 360.0)
            {
                DraftingStackMode::DFlash2Nvidia
            } else if is_intel_arc && coding_or_json_workload && usable_vram_mib >= 10_000 {
                // Strata v0.2.36: DFlash2 + SYCL Wave 2 parallel multi-chat (--batch N) speedup on Intel Arc Pro B70
                DraftingStackMode::DFlash2Nvidia
            } else if amd_dflash2_capable && coding_or_json_workload && usable_vram_mib >= 10_000 {
                // Strata v0.2.36: DFlash2 on AMD RDNA4 (R9700/RX 9000), RDNA3/3.5 (RX 7900/7800/7600/Strix), & RDNA2
                DraftingStackMode::DFlash2Nvidia
            } else {
                // Apple Silicon M5 Max, prose AMD/narrow-bus NVIDIA excel with auto MTP
                DraftingStackMode::MtpNative
            }
        }
    };

    // Strata v0.2.36: DMTP-5 supports depth up to 5-6 on 22+ GiB cards; Fast Partial-MTP defaults k=2 on Metal and 4 on Arc/HIP/CUDA.
    let mtp_draft_steps: u8 = match drafting_mode {
        DraftingStackMode::Dmtp5Full512 => 5,
        DraftingStackMode::FastPartialMtp if is_apple => 2,
        DraftingStackMode::FastPartialMtp => 4,
        DraftingStackMode::PlainAutoLowCoverage => 0,
        _ if is_amd_rdna4 || is_amd_rdna3 || is_nvidia || is_intel_arc => 4,
        _ => 3,
    };
    let dflash2_draft_window_tokens: Option<u8> = if drafting_mode == DraftingStackMode::DFlash2Nvidia {
        if is_amd_rdna2 || is_amd_strix_halo || is_amd_strix_point {
            Some(12)
        } else {
            Some(16)
        }
    } else {
        None
    };

    let vram_saved_vs_full_draft_mib = match drafting_mode {
        DraftingStackMode::DFlash2Nvidia => 800,
        DraftingStackMode::Dmtp5Full512 => 512,
        DraftingStackMode::FastPartialMtp => 1_136,
        DraftingStackMode::MtpNative => 1_024,
        DraftingStackMode::NgramModZeroVram => 1_200,
        DraftingStackMode::PlainAutoLowCoverage => 1_280,
    };

    // Unified main engine route across NVIDIA, AMD (.strata Compact/Balanced/Ultra + --batch N),
    // Intel Arc, and Apple Silicon with zero-download in-place migration.
    let recommended_engine_route = if is_amd_strix_point {
        "strata_main_hip_strixpoint_engine"
    } else if nvme_spill_mib == 0
        && (hot_expert_vram_mib == total_weight_mib || parallel_cpu_gpu_overlap)
    {
        "strata_main_parallel_hot_expert_engine"
    } else {
        "strata_tiered_vram_ram_nvme_streamer"
    };

    // Strata v0.2.34: Loop (2 steps) restored on AMD RDNA 2/3/3.5/4 .strata tiers, NVIDIA, & Apple Silicon.
    let loop_2_steps_enabled = is_nvidia || is_apple || amd_dflash2_capable;
    // Strata v0.2.34: OS-aware AMD --kv-grow (Windows AMD enabled; Linux AMD keeps upfront KV due to RX 7900 XT 5/30 fault).
    let kv_grow_enabled = is_amd && is_windows;
    let kv_grow_rationale = if kv_grow_enabled {
        "Windows AMD: --kv-grow enabled (R9700 4-chat 66-67 -> 104-108 tok/s; Radeon 890M +6-12% writing)."
            .to_string()
    } else if is_amd && is_linux {
        "Linux AMD: upfront KV allocation kept (--kv-grow disabled to prevent Linux RX 7900 XT 5/30 startup fault)."
            .to_string()
    } else {
        "Upfront KV allocation (default for non-AMD accelerators).".to_string()
    };
    let mut recommended_env_vars = BTreeMap::new();
    recommended_env_vars.insert("STRATA_SOURCE".to_string(), "auto".to_string());
    if is_amd_strix_point {
        recommended_env_vars.insert("STRATA_PP890_MOE".to_string(), "1".to_string());
    }

    // Estimate realistic decode tok/s & 16K prefill latency (s)
    let gpu_resident_frac = gpu_expert_coverage_ratio.clamp(0.15, 1.0);
    let active_gb_per_tok = (model_weight_gb * 0.095).max(1.4); // MoE ~3B/35B to 7B/95B active ratio
    let base_gpu_tps = (gpu_mem_bandwidth_gbps.max(180.0) * 0.72) / active_gb_per_tok;
    let overlap_factor = if gpu_resident_frac >= 0.99 {
        1.0
    } else if parallel_cpu_gpu_overlap {
        (0.45 + 0.55 * gpu_resident_frac).min(0.95)
    } else {
        0.30 * gpu_resident_frac
    };
    let draft_mult = match drafting_mode {
        DraftingStackMode::DFlash2Nvidia if coding_or_json_workload => 2.15,
        DraftingStackMode::DFlash2Nvidia => 1.25,
        DraftingStackMode::Dmtp5Full512 if coding_or_json_workload => 1.82,
        DraftingStackMode::Dmtp5Full512 => 1.54,
        DraftingStackMode::FastPartialMtp if coding_or_json_workload => 1.48,
        DraftingStackMode::FastPartialMtp => 1.28,
        DraftingStackMode::MtpNative => 1.12,
        DraftingStackMode::NgramModZeroVram if coding_or_json_workload => 1.35,
        DraftingStackMode::NgramModZeroVram => 1.05,
        DraftingStackMode::PlainAutoLowCoverage => 1.0,
    };
    let est_tps = (base_gpu_tps * overlap_factor * draft_mult).clamp(18.0, 620.0);
    let est_16k_prefill_s = (16_384.0 / (gpu_mem_bandwidth_gbps.max(200.0) * 6.5)).clamp(1.2, 24.0);

    let mut flags = vec![
        format!("--ctx-size {ctx}"),
        format!("--vram-expert-budget-mib {hot_expert_vram_mib}"),
        format!("--drafting {}", drafting_mode.as_cli_flag()),
        "--batch 4".to_string(),
        "--parallel 4".to_string(),
    ];
    if supports_multimodal_vision {
        flags.push("--vision-mode auto".to_string());
    }
    if kv_grow_enabled {
        flags.push("--kv-grow".to_string());
    }
    if loop_2_steps_enabled {
        flags.push("--loop 2".to_string());
    }
    if let Some(win) = dflash2_draft_window_tokens {
        flags.push(format!("--dflash2-window {win}"));
    } else if matches!(
        drafting_mode,
        DraftingStackMode::MtpNative
            | DraftingStackMode::Dmtp5Full512
            | DraftingStackMode::FastPartialMtp
    ) {
        flags.push(format!("--mtp-steps {mtp_draft_steps}"));
    }
    if bf16_word_table {
        flags.push("--word-table-bf16".to_string());
    }
    if parallel_cpu_gpu_overlap {
        flags.push("--parallel-hot-experts".to_string());
    }
    if ram_cold_expert_mib > 0 {
        flags.push(format!("--ram-expert-budget-mib {ram_cold_expert_mib}"));
    }

    // Strata v0.2.36 consistency note: RX 7900 XT, RX 6700 XT, and Strix Halo matched across
    // 1.2K/4K/16K tests, while R9700 Ultra recorded 1 discrepancy at 16K with Draft Layer enabled.
    let draft_layer_active = !matches!(
        drafting_mode,
        DraftingStackMode::NgramModZeroVram | DraftingStackMode::PlainAutoLowCoverage
    );
    let amd_draft_consistency_warning = if is_r9700_ultra && ctx >= 16_384 && draft_layer_active {
        Some(
            "Strata v0.2.36 advisory: R9700 Ultra recorded 1 output discrepancy at 16K context with Draft Layer enabled; verify deterministic evals or disable draft layers when strict bit-for-bit parity is required."
                .to_string(),
        )
    } else if is_amd && ctx >= 16_384 && draft_layer_active {
        Some(
            "AMD Draft Layer parity verified on RX 7900 XT, RX 6700 XT, and Strix Halo (1.2K-16K), but bit-identical output is not yet guaranteed across every AMD configuration at >=16K context."
                .to_string(),
        )
    } else {
        None
    };

    let bf16_note = if bf16_word_table {
        format!(" + BF16 word table (est. -{bf16_kl_reduction_est_pct:.1}% KL)")
    } else {
        String::new()
    };
    let low_cov_note = if low_coverage_drafting_disabled {
        format!(
            " | <40% GPU expert coverage ({:.0}%): auto-disabled speculative drafting to preserve fast plain 128K zero-SSD path",
            gpu_expert_coverage_ratio * 100.0
        )
    } else {
        String::new()
    };
    let v0236_hw_note = if is_amd_strix_point {
        " | Strix Point hip-strixpoint WMMA prefill (x2.12-2.29) + STRATA_PP890_MOE + 128K UMA guidance"
    } else if is_amd_rdna4 && is_windows {
        " | RDNA 4 Windows default WMMA prefill (+19-35%, 2,554-3,175 tok/s prompt, 177-199 tok/s decode) + --kv-grow + 1,280 MiB display headroom + 1M elastic context"
    } else if is_amd_rdna3 && !is_amd_strix_halo {
        " | RDNA 3 10-arch HIP decode-attention scorer removal (+17-29% RX 7900 XT writing) + upfront Linux KV safety"
    } else if is_intel_arc {
        " | Intel Arc Pro B70 SYCL Wave 2 (7.73x Linux Level Zero V2, 0 spills, 1M context, DMTP-5+LOOK) + --batch N multi-chat"
    } else {
        ""
    };
    let cpu_coexec_desc = if is_apple {
        "Apple AMX/NEON"
    } else {
        "AVX-512/AVX2/AVX1 + async promotion + pageable RAM overflow"
    };
    let rationale = if parallel_cpu_gpu_overlap {
        format!(
            "Unified main Strata v0.2.36 4-tier engine ({target_vendor}): pins {:.1} GB hot experts + {:.1} GB KV ({}K/{}K max elastic ctx) in VRAM while executing {:.1} GB cold experts on CPU ({cpu_coexec_desc}, {}) with {} drafting{} (saves ~{} MiB VRAM vs full draft) & vision={vision_mode}{low_cov_note}{v0236_hw_note}.",
            hot_expert_vram_mib as f64 / 1024.0,
            kv_cache_reserve_mib as f64 / 1024.0,
            ctx / 1024,
            elastic_max_context_tokens / 1024,
            ram_cold_expert_mib as f64 / 1024.0,
            recommended_quant_tier,
            drafting_mode.as_cli_flag(),
            bf16_note,
            vram_saved_vs_full_draft_mib
        )
    } else if is_apple {
        format!(
            "Unified main Strata v0.2.36 Metal 4 + Apple AMX/NEON engine ({target_vendor}): UMA-resident MoE ({:.1} GB wired weights + {:.1} GB KV at {}K/{}K max elastic ctx, 0 MiB OS-reserve encroachment, {}) with {} lossless drafting{} (saves ~{} MiB UMA vs full draft) & vision={vision_mode}{low_cov_note}{v0236_hw_note}.",
            hot_expert_vram_mib as f64 / 1024.0,
            kv_cache_reserve_mib as f64 / 1024.0,
            ctx / 1024,
            elastic_max_context_tokens / 1024,
            recommended_quant_tier,
            drafting_mode.as_cli_flag(),
            bf16_note,
            vram_saved_vs_full_draft_mib
        )
    } else {
        format!(
            "Unified main Strata v0.2.36 engine ({target_vendor}): full VRAM/UMA-resident MoE ({:.1} GB weights + {:.1} GB KV at {}K/{}K max elastic ctx, {}) with {} lossless drafting{} (saves ~{} MiB VRAM vs full draft) & vision={vision_mode}{low_cov_note}{v0236_hw_note}.",
            hot_expert_vram_mib as f64 / 1024.0,
            kv_cache_reserve_mib as f64 / 1024.0,
            ctx / 1024,
            elastic_max_context_tokens / 1024,
            recommended_quant_tier,
            drafting_mode.as_cli_flag(),
            bf16_note,
            vram_saved_vs_full_draft_mib
        )
    };

    TieredMoeParallelPlan {
        model_name: model_name.to_string(),
        gpu_model: gpu_model.to_string(),
        target_vendor: target_vendor.to_string(),
        unified_main_engine: true,
        strata_engine_version: "v0.2.36".to_string(),
        recommended_engine_route: recommended_engine_route.to_string(),
        recommended_quant_tier,
        supported_k_quant_builds: vec![
            "Q3_K_XXS".into(),
            "Q3_K_XL".into(),
            "Q4_K_S / GSQ-RCO-Q4_K_S".into(),
            "Q4_K_M / UD-IQ4_XS".into(),
            "GSQ-RCO-IQ3_S".into(),
            "S8_K / S4_K / S3_K / MXFP4".into(),
            ".strata / Unsloth GGUF".into(),
        ],
        drafting_mode,
        drafting_cli_flag: drafting_mode.as_cli_flag().to_string(),
        mtp_draft_steps,
        dflash2_draft_window_tokens,
        amd_draft_consistency_warning,
        loop_2_steps_enabled,
        kv_grow_enabled,
        kv_grow_rationale,
        windows_display_headroom_mib,
        elastic_max_context_tokens,
        vision_mode,
        pageable_ram_overflow_enabled,
        async_expert_promotion,
        gpu_expert_coverage_ratio: (gpu_expert_coverage_ratio * 1000.0).round() / 1000.0,
        low_coverage_drafting_disabled,
        recommended_env_vars,
        vram_saved_vs_full_draft_mib,
        context_tokens: ctx,
        kv_cache_reserve_mib,
        bf16_word_table,
        bf16_kl_reduction_est_pct,
        supports_multimodal_vision,
        hot_expert_vram_mib,
        ram_cold_expert_mib,
        nvme_spill_mib,
        parallel_cpu_gpu_overlap,
        estimated_decode_tok_s: (est_tps * 10.0).round() / 10.0,
        estimated_16k_prefill_secs: (est_16k_prefill_s * 100.0).round() / 100.0,
        recommended_cli_flags: flags,
        rationale,
    }
}

/// Verified model registry mirror (global Hugging Face or regional ModelScope fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRegistryMirror {
    HuggingFace,
    ModelScope,
}

/// Converts a Hugging Face repo + filename into a verified HTTPS URL on either Hugging Face or ModelScope.
pub fn resolve_model_mirror_url(hf_repo: &str, file_name: &str, mirror: ModelRegistryMirror) -> String {
    let repo = hf_repo.trim().trim_matches('/');
    let file = file_name.trim().trim_start_matches('/');
    match mirror {
        ModelRegistryMirror::HuggingFace => {
            format!("https://huggingface.co/{repo}/resolve/main/{file}")
        }
        ModelRegistryMirror::ModelScope => {
            format!("https://modelscope.cn/models/{repo}/resolve/master/{file}")
        }
    }
}

fn percent_decode_lossy(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Strict SSRF fail-closed allowlist for model downloads (HTTPS only, Hugging Face or ModelScope,
/// zero embedded credentials, zero raw or percent-encoded path traversal `%2e%2e` / `%2f`).
pub fn is_allowed_model_pull_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f)
        || trimmed.contains('@')
        || trimmed.contains("..")
        || trimmed.contains('\\')
    {
        return false;
    }
    // Iteratively percent-decode twice to catch single- and double-encoded `%2e%2e` / `%5c` / `%40`.
    let decoded1 = percent_decode_lossy(trimmed);
    let decoded2 = percent_decode_lossy(&decoded1);
    for candidate in [&decoded1, &decoded2] {
        if candidate.contains('@')
            || candidate.contains("..")
            || candidate.contains('\\')
            || candidate.bytes().any(|b| b < 0x20 || b == 0x7f)
        {
            return false;
        }
    }
    let Some(rest) = trimmed.strip_prefix("https://") else {
        return false;
    };
    let Some((authority, path)) = rest.split_once('/') else {
        return false;
    };
    if path.trim().is_empty() {
        return false;
    }
    matches!(
        authority.to_ascii_lowercase().as_str(),
        "huggingface.co" | "hf.co" | "modelscope.cn" | "www.modelscope.cn"
    )
}

/// One-command local coding agent connection recipe (inspired by `strata connect`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConnectRecipe {
    pub tool_id: String,
    pub display_name: String,
    pub protocol: String,
    pub endpoint_url: String,
    pub default_model: String,
    pub config_file_hint: String,
    pub env_vars: BTreeMap<String, String>,
    pub config_snippet: String,
    pub quick_run_command: String,
}

/// Generates explicit, zero-silent-config connection recipes wiring Claude Code, Codex CLI,
/// OpenCode, and Cursor straight into RustMesh's pooled local gateway (`http://127.0.0.1:11435`).
pub fn build_agent_connect_recipes(base_url: &str, default_model: &str) -> Vec<AgentConnectRecipe> {
    let clean_base = base_url.trim().trim_end_matches('/').trim_end_matches("/v1");
    let oai_v1 = format!("{clean_base}/v1");
    let mdl = if default_model.trim().is_empty() {
        "rustmesh-auto"
    } else {
        default_model.trim()
    };

    let mut claude_env = BTreeMap::new();
    claude_env.insert("ANTHROPIC_BASE_URL".into(), clean_base.to_string());
    claude_env.insert("ANTHROPIC_AUTH_TOKEN".into(), "rustmesh-local".into());
    claude_env.insert("ANTHROPIC_MODEL".into(), mdl.to_string());
    claude_env.insert("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".into(), "1".into());
    claude_env.insert("DISABLE_TELEMETRY".into(), "1".into());
    claude_env.insert("DISABLE_ERROR_REPORTING".into(), "1".into());
    let claude_json = serde_json::to_string_pretty(&json!({
        "env": {
            "ANTHROPIC_BASE_URL": clean_base,
            "ANTHROPIC_AUTH_TOKEN": "rustmesh-local",
            "ANTHROPIC_MODEL": mdl,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1"
        }
    }))
    .unwrap_or_default();

    let mut codex_env = BTreeMap::new();
    codex_env.insert("OPENAI_BASE_URL".into(), oai_v1.clone());
    codex_env.insert("OPENAI_API_KEY".into(), "rustmesh-local".into());
    let codex_toml = format!(
        "model_provider = \"rustmesh\"\nmodel = \"{mdl}\"\n\n[model_providers.rustmesh]\nname = \"RustMesh Local GPU Pool\"\nbase_url = \"{oai_v1}\"\nenv_key = \"OPENAI_API_KEY\"\nwire_api = \"chat\"\n"
    );

    let mut opencode_env = BTreeMap::new();
    opencode_env.insert("OPENAI_BASE_URL".into(), oai_v1.clone());
    opencode_env.insert("OPENAI_API_KEY".into(), "rustmesh-local".into());
    let opencode_json = serde_json::to_string_pretty(&json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "rustmesh": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "RustMesh Local GPU Pool",
                "options": {
                    "baseURL": oai_v1,
                    "apiKey": "rustmesh-local"
                },
                "models": {
                    mdl: { "name": format!("RustMesh Pooled ({mdl})") }
                }
            }
        },
        "model": format!("rustmesh/{mdl}")
    }))
    .unwrap_or_default();

    let mut cursor_env = BTreeMap::new();
    cursor_env.insert("OPENAI_BASE_URL".into(), oai_v1.clone());
    cursor_env.insert("OPENAI_API_KEY".into(), "rustmesh-local".into());
    let cursor_json = serde_json::to_string_pretty(&json!({
        "openai.baseUrl": oai_v1,
        "openai.apiKey": "rustmesh-local",
        "openai.model": mdl
    }))
    .unwrap_or_default();

    vec![
        AgentConnectRecipe {
            tool_id: "codex".into(),
            display_name: "Codex CLI".into(),
            protocol: "OpenAI Chat Completions (/v1/chat/completions)".into(),
            endpoint_url: oai_v1.clone(),
            default_model: mdl.into(),
            config_file_hint: "~/.codex/config.toml".into(),
            env_vars: codex_env,
            config_snippet: codex_toml,
            quick_run_command: format!("OPENAI_BASE_URL={oai_v1} OPENAI_API_KEY=rustmesh-local codex --model {mdl}"),
        },
        AgentConnectRecipe {
            tool_id: "opencode".into(),
            display_name: "OpenCode".into(),
            protocol: "OpenAI-Compatible Provider (/v1)".into(),
            endpoint_url: oai_v1.clone(),
            default_model: mdl.into(),
            config_file_hint: "~/.config/opencode/opencode.json".into(),
            env_vars: opencode_env,
            config_snippet: opencode_json,
            quick_run_command: format!("opencode --model rustmesh/{mdl}"),
        },
        AgentConnectRecipe {
            tool_id: "cursor".into(),
            display_name: "Cursor / Continue / Cline / Aider".into(),
            protocol: "OpenAI-Compatible API (/v1)".into(),
            endpoint_url: oai_v1.clone(),
            default_model: mdl.into(),
            config_file_hint: "OpenAI Base URL Override".into(),
            env_vars: cursor_env,
            config_snippet: cursor_json,
            quick_run_command: format!("OPENAI_BASE_URL={oai_v1} OPENAI_API_KEY=rustmesh-local aider --model openai/{mdl}"),
        },
        AgentConnectRecipe {
            tool_id: "claude-code".into(),
            display_name: "Local /v1/messages Client (Telemetry Off)".into(),
            protocol: "Local Messages Shim (/v1/messages, zero Anthropic cloud traffic)".into(),
            endpoint_url: format!("{clean_base}/v1/messages"),
            default_model: mdl.into(),
            config_file_hint: "~/.claude/settings.json".into(),
            env_vars: claude_env,
            config_snippet: claude_json,
            quick_run_command: format!("ANTHROPIC_BASE_URL={clean_base} ANTHROPIC_AUTH_TOKEN=rustmesh-local CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_TELEMETRY=1 claude --model {mdl}"),
        },
    ]
}

