//! GPU & SoC accelerator classification (AcceleratorClass) and live-verification tiering.

use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceleratorClass {
    NvidiaBlackwellSm120,
    NvidiaAdaSm89,
    NvidiaAmpereDesktopSm86,
    NvidiaAmpereMobile8Gb,
    NvidiaCmpCompute,
    NvidiaPascalOrTuring,
    AmdRdna4Gfx12,
    AmdStrixHaloUmaGfx1151,
    AmdStrixPointUmaGfx1150,
    AmdRdna3Gfx11,
    AmdRdna2Gfx1030,
    AmdCdna4Gfx950,
    AmdCdna3Gfx942,
    AmdLegacyRocmOrVulkan,
    IntelArcXe,
    AppleSiliconUma,
    GenericCpuOrVulkan,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriverFirmwareRecommendation {
    pub primary_driver_stack: String,
    pub kernel_or_firmware_params: Vec<String>,
    pub optional_alpha_or_external_note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwarePerformanceEstimate {
    pub mem_bandwidth_gbps: f64,
    pub fp16_tflops: f64,
    pub est_decode_tok_s_8b_q4: f64,
    pub est_decode_tok_s_32b_moe_q4: f64,
    pub est_prefill_tok_s_short: f64,
    pub unlock_potential_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcceleratorTuningPack {
    pub class: AcceleratorClass,
    pub gpu_model: String,
    pub os_family: String,
    pub verification_status: String,
    pub recommended_backend: String,
    pub recommended_driver_firmware: DriverFirmwareRecommendation,
    pub performance_estimate: HardwarePerformanceEstimate,
    pub recommended_kv_quant: String,
    pub recommended_ubatch_tokens: u32,
    pub recommended_batch_tokens: u32,
    pub max_safe_vram_pct: u8,
    pub soft_thermal_throttle_c: u32,
    pub hard_thermal_shed_c: u32,
    pub supports_native_nvfp4: bool,
    pub supports_native_fp8: bool,
    pub supports_unified_memory_zero_copy: bool,
    pub is_mobile_or_tgp_constrained: bool,
    pub env_vars: BTreeMap<String, String>,
    pub recommended_llama_flags: Vec<String>,
    pub community_speed_hacks: Vec<String>,
    pub advisories: Vec<String>,
}

/// Exact alphanumeric token helper preventing substring collisions such as
/// `"P40"` vs `"Quadro P400"/"P4000"` or `"A100"/"A10"` vs `"RTX A1000"`.
#[inline]
pub(crate) fn has_model_token(low: &str, token: &str) -> bool {
    low.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == token)
}

/// Returns `true` when `gpu_model` contains a standalone Apple Silicon `M1`..`M9` (`m1`..`m9`)
/// alphanumeric token while excluding discrete NVIDIA/AMD/Intel labels such as `"Tesla M40"`,
/// `"Tesla M60"`, `"Tesla M10"`, or `"Tesla M6"`.
#[inline]
pub fn has_apple_m_series_token(gpu_model: &str) -> bool {
    let low = gpu_model.to_ascii_lowercase();
    if low.contains("nvidia")
        || low.contains("tesla")
        || low.contains("geforce")
        || low.contains("quadro")
        || low.contains("amd")
        || low.contains("radeon")
        || low.contains("intel")
    {
        return false;
    }
    low.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
        w.len() == 2
            && w.starts_with('m')
            && w.as_bytes()[1].is_ascii_digit()
            && w != "m0"
    })
}

/// Unified Apple Silicon (`M1`–`M9` / `Apple` / Apple Silicon macOS) detector shared across
/// `rustmesh-hw` and `rustmesh-core`. Rejects discrete/x86 NVIDIA, AMD, and Intel GPU labels
/// even when `os_family` is `"macos"`.
#[inline]
pub fn is_apple_silicon_label(gpu_model: &str, os_family: &str) -> bool {
    let low = gpu_model.to_ascii_lowercase();
    let is_explicit_non_apple_gpu = low.contains("nvidia")
        || low.contains("geforce")
        || low.contains("rtx")
        || low.contains("gtx")
        || low.contains("tesla")
        || low.contains("quadro")
        || low.contains("titan")
        || low.contains("cmp ")
        || low.contains("blackwell")
        || low.contains("hopper")
        || low.contains("ampere")
        || low.contains("pascal")
        || low.contains("turing")
        || low.contains("volta")
        || has_model_token(&low, "h100")
        || has_model_token(&low, "h200")
        || has_model_token(&low, "a100")
        || has_model_token(&low, "b200")
        || has_model_token(&low, "b300")
        || has_model_token(&low, "l40s")
        || has_model_token(&low, "l40")
        || has_model_token(&low, "l4")
        || has_model_token(&low, "v100")
        || has_model_token(&low, "p100")
        || has_model_token(&low, "p40")
        || low.contains("intel")
        || low.contains("arc ")
        || low.contains("arc pro")
        || low.contains("battlemage")
        || low.contains("alchemist")
        || low.contains("radeon")
        || low.contains("amd")
        || low.contains("instinct")
        || low.contains("rocm")
        || low.contains("strix")
        || low.contains("r9700")
        || low.contains("gfx")
        || low.contains("x86_64")
        || low.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
            w == "m0"
                || (w.len() >= 3
                    && w.starts_with('m')
                    && w.as_bytes()[1..].iter().all(u8::is_ascii_digit))
        });
    if is_explicit_non_apple_gpu {
        return false;
    }
    has_apple_m_series_token(&low)
        || low.contains("apple")
        || ((os_family.eq_ignore_ascii_case("macos") || os_family.eq_ignore_ascii_case("darwin"))
            && !low.contains("intel")
            && !low.contains("radeon")
            && !low.contains("amd"))
}

/// Classifies any GPU model string + VRAM + OS into its exact hardware tuning class.
pub fn classify_accelerator(
    gpu_model: &str,
    total_vram_mib: u64,
    os_family: &str,
) -> AcceleratorClass {
    let low = gpu_model.to_ascii_lowercase();
    let is_mobile = low.contains("laptop")
        || low.contains("mobile")
        || low.contains("max-q")
        || low.contains("notebook");

    if is_apple_silicon_label(gpu_model, os_family) {
        return AcceleratorClass::AppleSiliconUma;
    }

    // NVIDIA RTX 5000 Blackwell (SM120 / GB20x) + RTX PRO 6000/5000/4500/4000 Blackwell + B200 / Rubin GR100
    if low.contains("5090")
        || low.contains("5080")
        || low.contains("5070")
        || low.contains("5060")
        || low.contains("5050")
        || low.contains("blackwell")
        || ((low.contains("pro 6000")
            || low.contains("pro 5000")
            || low.contains("pro 4500")
            || low.contains("pro 4000"))
            && (low.contains("blackwell") || total_vram_mib >= 24_000))
        || has_model_token(&low, "b300")
        || has_model_token(&low, "b200")
        || has_model_token(&low, "b100")
        || low.contains("gb200")
        || low.contains("gb300")
        || low.contains("gr100")
        || low.contains("rubin")
    {
        return AcceleratorClass::NvidiaBlackwellSm120;
    }

    // AMD Leading Chips (CDNA 4, CDNA 3, Strix Halo UMA, RDNA 4, RDNA 3)
    if low.contains("mi355") || low.contains("mi350") || low.contains("gfx950") {
        return AcceleratorClass::AmdCdna4Gfx950;
    }
    if low.contains("mi325") || low.contains("mi300") || low.contains("gfx942") {
        return AcceleratorClass::AmdCdna3Gfx942;
    }
    if low.contains("8060s")
        || low.contains("8050s")
        || low.contains("ryzen ai max")
        || low.contains("strix halo")
        || low.contains("gfx1151")
    {
        return AcceleratorClass::AmdStrixHaloUmaGfx1151;
    }
    if low.contains("890m")
        || low.contains("880m")
        || low.contains("strix point")
        || low.contains("gfx1150")
    {
        return AcceleratorClass::AmdStrixPointUmaGfx1150;
    }
    if low.contains("r9700")
        || low.contains("9070")
        || low.contains("9060")
        || low.contains("gfx120")
        || low.contains("rdna 4")
    {
        return AcceleratorClass::AmdRdna4Gfx12;
    }
    if low.contains("7900")
        || low.contains("w7900")
        || low.contains("7800")
        || low.contains("7700")
        || low.contains("7600")
        || low.contains("gfx110")
        || low.contains("rdna 3")
    {
        return AcceleratorClass::AmdRdna3Gfx11;
    }
    if low.contains("6950")
        || low.contains("6900")
        || low.contains("6800")
        || low.contains("6750")
        || low.contains("6700")
        || low.contains("6650")
        || low.contains("6600")
        || low.contains("w6800")
        || low.contains("gfx103")
        || low.contains("rdna 2")
    {
        return AcceleratorClass::AmdRdna2Gfx1030;
    }
    if low.contains("amd") || low.contains("radeon") || low.contains("instinct") || low.contains("rocm") {
        return AcceleratorClass::AmdLegacyRocmOrVulkan;
    }

    // Intel Arc (Battlemage B70 / B65 / B60 / B60 Dual / B580 / B570 & Alchemist A770 / A750 / A580)
    if low.contains("intel")
        && (low.contains("arc")
            || low.contains("b70")
            || low.contains("b65")
            || low.contains("b60")
            || low.contains("b580")
            || low.contains("b570")
            || low.contains("a770")
            || low.contains("a750")
            || low.contains("a580"))
        || low.contains("arc b580")
        || low.contains("arc b570")
        || low.contains("arc pro b")
        || low.contains("arc a770")
        || low.contains("arc a750")
    {
        return AcceleratorClass::IntelArcXe;
    }

    // NVIDIA Ada (RTX 4000 / L40S / L4 / RTX 6000 Ada) & Hopper (H100 / H200 / GH200, native FP8 + FA)
    let is_l4_word = low
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w == "l4" || w == "h100" || w == "h200" || w == "gh200" || w == "h800" || w == "h20");
    if low.contains("4090")
        || low.contains("4080")
        || low.contains("4070")
        || low.contains("4060")
        || low.contains("l40")
        || is_l4_word
        || low.contains("hopper")
        || low.contains("ada")
    {
        return AcceleratorClass::NvidiaAdaSm89;
    }

    // NVIDIA RTX 3070 / 3060 / 3080 Mobile / Laptop 8 GB Ampere (dedicated enhanced mobile profile!)
    if (low.contains("3070") && (is_mobile || total_vram_mib <= 8_400))
        || (low.contains("3060") && is_mobile)
        || (low.contains("3080") && is_mobile && total_vram_mib <= 8_400)
    {
        return AcceleratorClass::NvidiaAmpereMobile8Gb;
    }

    // NVIDIA CMP Mining & Headless Compute Cards (CMP 100-210 Volta 16GB HBM2, CMP 170HX Ampere 8GB HBM2e,
    // CMP 90HX / 70HX / 50HX / 40HX / 30HX, P102-100 Pascal 10GB GDDR5X)
    if low.contains("cmp ")
        || low.contains("100-210")
        || low.contains("170hx")
        || low.contains("90hx")
        || low.contains("70hx")
        || low.contains("50hx")
        || low.contains("40hx")
        || low.contains("30hx")
        || low.contains("p102-100")
        || low.contains("p104-100")
        || low.contains("p106-100")
    {
        return AcceleratorClass::NvidiaCmpCompute;
    }

    // NVIDIA Ampere Desktop & Workstation (RTX 3090 / 3080 / 3070 / 3060 12GB / A6000 / A5000 / A4000 / A100)
    // Use exact tokens for `a100`/`a40`/`a30`/`a10`/`a10g` so mobile `"RTX A1000"` (`4/6 GB`) never collides!
    if (is_mobile && low.contains("a1000")) || (low.contains("a1000") && total_vram_mib <= 8_400) {
        return AcceleratorClass::NvidiaAmpereMobile8Gb;
    }
    if low.contains("3090")
        || low.contains("3080")
        || low.contains("3070")
        || low.contains("3060")
        || low.contains("a6000")
        || low.contains("a5000")
        || low.contains("a4500")
        || low.contains("a4000")
        || has_model_token(&low, "a100")
        || has_model_token(&low, "a800")
        || has_model_token(&low, "a40")
        || has_model_token(&low, "a30")
        || has_model_token(&low, "a16")
        || has_model_token(&low, "a10")
        || has_model_token(&low, "a10g")
        || low.contains("ampere")
    {
        return AcceleratorClass::NvidiaAmpereDesktopSm86;
    }

    // NVIDIA Turing (RTX 2080 Ti 11/22GB, 2080, 2070, 2060, GTX 1660, Tesla T4)
    // + Volta (V100) + Pascal (GTX 1080 Ti, GTX 1080, GTX 1070, GTX 1060, Titan Xp, Tesla P40, Quadro P4000/P400, Tesla P100)
    if low.contains("2080")
        || low.contains("2070")
        || low.contains("2060")
        || low.contains("1660")
        || low.contains("1650")
        || low.contains("1080")
        || low.contains("1070")
        || low.contains("1060")
        || low.contains("titan x")
        || low.contains("titan xp")
        || low.contains("titan v")
        || low.contains("tesla t4")
        || low.contains("tesla p4")
        || low.contains("tesla p6")
        || has_model_token(&low, "p40")
        || has_model_token(&low, "p4000")
        || has_model_token(&low, "p400")
        || has_model_token(&low, "p100")
        || has_model_token(&low, "v100")
        || low.contains("turing")
        || low.contains("pascal")
        || low.contains("volta")
    {
        return AcceleratorClass::NvidiaPascalOrTuring;
    }

    AcceleratorClass::GenericCpuOrVulkan
}

/// Honestly distinguishes physically verified hardware from community-verification targets.
pub fn assess_verification_status(gpu_model: &str, os_family: &str) -> String {
    let low = gpu_model.to_ascii_lowercase();
    let is_windows = os_family.eq_ignore_ascii_case("windows");
    let is_linux = os_family.eq_ignore_ascii_case("linux");
    let is_macos = os_family.eq_ignore_ascii_case("macos");
    let is_mobile = low.contains("laptop") || low.contains("mobile") || low.contains("max-q");
    let is_apple_untested_tier =
        low.contains("pro") || low.contains("max") || low.contains("ultra");
    let verified_windows = is_windows
        && (low.contains("4090")
            || low.contains("3090")
            || (low.contains("3070") && is_mobile));
    let verified_linux = is_linux
        && (low.contains("b300")
            || low.contains("pro 6000")
            || low.contains("pro 4500")
            || low.contains("5090")
            || low.contains("h200")
            || low.contains("h100")
            || low.contains("l40s")
            || low
                .split(|c: char| !c.is_alphanumeric())
                .any(|tok| tok == "l4")
            || low.contains("a6000")
            || has_model_token(&low, "a100")
            || has_model_token(&low, "v100")
            || low.contains("tesla t4")
            || (low.contains("tesla p4") && !has_model_token(&low, "p40")));
    let verified_macos = is_macos
        && low.contains("apple")
        && !is_apple_untested_tier
        && (has_model_token(&low, "m4") || has_model_token(&low, "m6"));
    if verified_windows || verified_linux || verified_macos {
        "LIVE_VERIFIED".to_string()
    } else {
        "COMMUNITY_VERIFICATION_WELCOME".to_string()
    }
}
