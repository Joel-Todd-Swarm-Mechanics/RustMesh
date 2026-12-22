//! Physics-calibrated hardware throughput estimation and driver/firmware stack recommendations.

use super::*;

/// Generation-aware Apple Silicon `M1`..`M6`+ (`m1`..`m9`) × `{Base, Pro, Max, Ultra}`
/// memory bandwidth (GB/s) and FP16/BF16 GPU compute (TFLOPS) lookup table.
pub fn estimate_apple_silicon_bw_and_tflops(gpu_model: &str) -> (f64, f64) {
    let low = gpu_model.to_ascii_lowercase();
    let gen_num: u8 = low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .find_map(|w| {
            if w.len() == 2 && w.starts_with('m') && w.as_bytes()[1].is_ascii_digit() && w != "m0" {
                Some(w.as_bytes()[1] - b'0')
            } else {
                None
            }
        })
        .unwrap_or(4);
    let is_ultra = has_model_token(&low, "ultra");
    let is_max = !is_ultra && has_model_token(&low, "max");
    let is_pro = !is_ultra && !is_max && has_model_token(&low, "pro");

    match (gen_num, is_ultra, is_max, is_pro) {
        // Ultra tier
        (1, true, _, _) => (800.0, 20.8),
        (2, true, _, _) => (800.0, 27.2),
        (3, true, _, _) => (819.2, 32.8),
        (4, true, _, _) => (1_092.0, 65.2),
        (5, true, _, _) => (1_152.0, 76.0),
        (_, true, _, _) => (1_228.8, 88.0),
        // Max tier
        (1, false, true, _) => (400.0, 10.4),
        (2, false, true, _) => (400.0, 13.6),
        (3, false, true, _) => (400.0, 16.4),
        (4, false, true, _) => (546.0, 32.6),
        (5, false, true, _) => (576.0, 38.0),
        (_, false, true, _) => (614.4, 44.0),
        // Pro tier
        (1, false, false, true) => (200.0, 5.2),
        (2, false, false, true) => (200.0, 6.8),
        (3, false, false, true) => (150.0, 7.4),
        (4, false, false, true) => (273.0, 16.5),
        (5, false, false, true) => (307.2, 20.0),
        (_, false, false, true) => (358.4, 24.0),
        // Base tier
        (1, false, false, false) => (68.25, 2.6),
        (2, false, false, false) => (100.0, 3.6),
        (3, false, false, false) => (100.0, 4.1),
        (4, false, false, false) => (120.0, 4.6),
        (5, false, false, false) => (153.6, 6.2),
        (_, false, false, false) => (179.2, 7.8),
    }
}

/// Estimates physical memory bandwidth (GB/s), FP16 TFLOPS, and roofline decode/prefill tok/s.
pub fn estimate_hardware_performance(
    class: AcceleratorClass,
    gpu_model: &str,
    total_vram_mib: u64,
    os_family: &str,
) -> HardwarePerformanceEstimate {
    let low = gpu_model.to_ascii_lowercase();
    let is_linux = os_family.eq_ignore_ascii_case("linux");
    let is_mobile = low.contains("laptop")
        || low.contains("mobile")
        || low.contains("max-q")
        || low.contains("notebook");

    let (bw, tflops, has_tensor_accel, unlock_note): (f64, f64, bool, String) = match class {
        AcceleratorClass::NvidiaBlackwellSm120 => {
            let (b, t) = if has_model_token(&low, "b300") || low.contains("gb300") {
                (8_000.0, 2_500.0)
            } else if has_model_token(&low, "b200") || low.contains("gb200") || has_model_token(&low, "b100") {
                (8_000.0, 2_250.0)
            } else if low.contains("pro 6000") {
                (1_792.0, 252.0)
            } else if low.contains("5090") && is_mobile {
                // RTX 5090 Laptop GPU (GB203 24 GB GDDR7 256-bit @ 896 GB/s)
                (896.0, 105.0)
            } else if low.contains("5090") {
                (1_792.0, 209.5)
            } else if low.contains("5080") && is_mobile {
                (896.0, 76.0)
            } else if low.contains("5080") {
                (960.0, 112.6)
            } else if low.contains("5070 ti") && is_mobile {
                (672.0, 58.0)
            } else if low.contains("5070 ti") {
                (896.0, 87.9)
            } else if low.contains("pro 5000") || low.contains("pro 4500") || low.contains("pro 4000") {
                (672.0, 88.0)
            } else if low.contains("5070") && is_mobile {
                (448.0, 38.0)
            } else if low.contains("5070") {
                (672.0, 61.7)
            } else {
                (448.0, 47.4)
            };
            (
                b,
                t,
                true,
                "Native Blackwell SM120 NVFP4 Tensor Cores run full rate out of the box (do not apply legacy RTX 20/30/40 gpu-unlock).".to_string(),
            )
        }
        AcceleratorClass::NvidiaAdaSm89 => {
            let is_hopper = has_model_token(&low, "h100")
                || has_model_token(&low, "h200")
                || low.contains("gh200")
                || has_model_token(&low, "h800")
                || low.contains("hopper");
            let is_l4_only = has_model_token(&low, "l4");
            let (b, t) = if has_model_token(&low, "h200") {
                (4_800.0, 989.0)
            } else if has_model_token(&low, "h100") && (low.contains("sxm") || low.contains("gh200")) {
                (3_350.0, 989.0)
            } else if has_model_token(&low, "h100") && low.contains("nvl") {
                (3_900.0, 835.0)
            } else if is_hopper {
                (2_039.0, 756.0)
            } else if low.contains("4090") && is_mobile {
                // RTX 4090 Laptop GPU (AD103 16 GB GDDR6 256-bit @ 576 GB/s)
                (576.0, 66.0)
            } else if low.contains("4090") {
                (1_008.0, 165.2)
            } else if low.contains("4080") && is_mobile {
                (432.0, 48.0)
            } else if low.contains("4080") {
                (716.8, 97.4)
            } else if low.contains("4070 ti") {
                (672.0, 88.2)
            } else if low.contains("4070") && is_mobile {
                (256.0, 29.5)
            } else if low.contains("4070") {
                (504.0, 58.3)
            } else if low.contains("4060") {
                (288.0, 30.2)
            } else if is_l4_only {
                (300.0, 121.0)
            } else {
                (864.0, 181.0)
            };
            let note = if is_hopper {
                "Native Hopper SM90 FP8 Transformer Engine + HBM3 runs full rate out of the box (do not apply consumer RTX gpu-unlock).".to_string()
            } else if is_linux {
                "Linux nvdriver (unlock_ada_tensor=1 / unlock_tensor_fp32_acc=1) or GPL-2.0 gpu-unlock doubles FP16/BF16 Tensor prefill (+25-55% real prefill) + dyn_bar1_p2p=1 multi-GPU P2P.".to_string()
            } else {
                "Dual-booting Linux unlocks full FP16/BF16 Tensor Core rate via nvdriver (unlock_ada_tensor=1 / unlock_tensor_fp32_acc=1) or gpu-unlock (+25-55% prefill) and reclaims ~2.5-3.5 GB WDDM VRAM.".to_string()
            };
            (b, t, true, note)
        }
        AcceleratorClass::NvidiaAmpereDesktopSm86 => {
            let (b, t) = if has_model_token(&low, "a100") || has_model_token(&low, "a800") {
                (1_555.0, 312.0)
            } else if low.contains("3090") {
                (936.2, 71.0)
            } else if low.contains("3080") {
                (760.0, 59.6)
            } else if low.contains("a6000") || low.contains("a5000") {
                (768.0, 77.4)
            } else if low.contains("3070") {
                (448.0, 40.6)
            } else if low.contains("3060") {
                (360.0, 25.4)
            } else {
                (448.0, 40.0)
            };
            let note = if has_model_token(&low, "a100") || has_model_token(&low, "a800") {
                "Linux nvdriver supports ga100_hbm_ndiv / ga100_hbm_ndiv_map HBM2e clock tuning, disable_ecc=1, and nvidia_rs_peermem RDMA P2P.".to_string()
            } else if is_linux {
                "Linux nvdriver (unlock_ada_tensor=1 / unlock_tensor_fp32_acc=1) or GPL-2.0 gpu-unlock unlocks up to 2x Ampere FP16/BF16 Tensor prefill (+30-65%) + dyn_bar1_p2p=1 BAR1 P2P.".to_string()
            } else {
                "Dual-booting Linux unlocks full Ampere FP16/BF16 Tensor rate via nvdriver (unlock_ada_tensor=1 / unlock_tensor_fp32_acc=1) or gpu-unlock (+30-65% prefill).".to_string()
            };
            (b, t, true, note)
        }
        AcceleratorClass::NvidiaAmpereMobile8Gb => {
            let (b, t) = if low.contains("3070") {
                (448.0, 31.8)
            } else if low.contains("3060") {
                (336.0, 21.8)
            } else {
                (448.0, 35.0)
            };
            (
                b,
                t,
                true,
                "8 GB Mobile WDDM 78% watermark + -b 512 -ub 512 avoids shared-RAM cliff; Linux nvdriver (unlock_tensor_fp32_acc=1) doubles SM86 FP16 Tensor prefill.".to_string(),
            )
        }
        AcceleratorClass::NvidiaCmpCompute => {
            let (b, t, tensor, note) = if low.contains("100-210") {
                (
                    900.0,
                    112.0,
                    true,
                    "Linux nvdriver unlocks headless CMP 100-210 16 GB HBM2 compute + v100_hbm_ndiv=82 pushes HBM2 bandwidth to ~1,041.7 GB/s (+26.8% BW, no VBIOS flash).".to_string(),
                )
            } else if low.contains("170hx") {
                (
                    1_493.0,
                    290.0,
                    true,
                    "Linux nvdriver unlocks CMP 170HX GA100 8 GB HBM2e compute + ga100_hbm_ndiv tuning (keep models resident to bypass PCIe Gen1 x4 cold-load cap).".to_string(),
                )
            } else if low.contains("90hx") {
                (
                    760.0,
                    59.6,
                    true,
                    "Linux nvdriver unlocks CMP 90HX GA102 compute + unlock_tensor_fp32_acc=1 for full Ampere FP16 Tensor prefill.".to_string(),
                )
            } else if low.contains("70hx") {
                (
                    448.0,
                    40.6,
                    true,
                    "Linux nvdriver unlocks CMP 70HX GA104 compute + unlock_tensor_fp32_acc=1 for full Ampere FP16 Tensor prefill.".to_string(),
                )
            } else if low.contains("50hx") || low.contains("40hx") || low.contains("30hx") {
                (
                    448.0,
                    32.0,
                    true,
                    "Linux nvdriver unlocks Turing CMP 50HX/40HX/30HX compute + unlock_ada_tensor=1 + dyn_bar1_p2p=1.".to_string(),
                )
            } else {
                // P102-100 / P104-100 / P106-100 Pascal mining cards
                (
                    400.0,
                    11.5,
                    false,
                    "Linux nvdriver unlocks P102-100 10 GB GDDR5X compute + gddr5x_timing_profile + CUDA 12.x DP4A MMQ.".to_string(),
                )
            };
            (b, t, tensor, note)
        }
        AcceleratorClass::AmdCdna4Gfx950 => (
            8_000.0,
            2_500.0,
            true,
            "Native CDNA 4 FP4/FP6 MFMA + VLLM_ROCM_USE_AITER=1 + hipBLASLt.".to_string(),
        ),
        AcceleratorClass::AmdCdna3Gfx942 => {
            let b = if low.contains("mi325") { 6_000.0 } else { 5_300.0 };
            (
                b,
                1_307.0,
                true,
                "Native CDNA 3 FP8 MFMA + VLLM_ROCM_USE_AITER=1 + hipBLASLt.".to_string(),
            )
        }
        AcceleratorClass::AmdStrixHaloUmaGfx1151 => (
            256.0,
            59.4,
            true,
            "Linux amdgpu.gttsize + ttm.pages_limit unlocks 96-112 GB UMA; Strata v0.2.35 restores Loop (2 steps) on .strata tiers (x2.12 prompts, +24-52% long-context writing) + ROCm 7.2+ hipBLASLt/rocWMMA.".to_string(),
        ),
        AcceleratorClass::AmdStrixPointUmaGfx1150 => {
            let (b, t) = if low.contains("880m") {
                (112.0, 11.2)
            } else {
                (120.0, 14.8)
            };
            (
                b,
                t,
                true,
                "AMD Radeon 890M/880M (gfx1150 Strix Point): Strata v0.2.35 hip-strixpoint with default iGPU WMMA prefill (x2.12-2.29), STRATA_PP890_MOE i-quant MoE prompt kernels, Windows --kv-grow (+6-12% writing), and 128K context UMA guidance.".to_string(),
            )
        }
        AcceleratorClass::AmdRdna4Gfx12 => {
            let (b, t) = if low.contains("r9700") || low.contains("9070 xt") {
                (640.0, 194.0)
            } else if low.contains("9070") {
                (640.0, 144.0)
            } else {
                (320.0, 102.0)
            };
            let note = if low.contains("r9700") {
                "Radeon AI PRO R9700 (32 GB RDNA 4): Strata v0.2.35 Windows default WMMA prefill (+19-35%, 2,554-3,175 tok/s prompt, 177-199 tok/s decode), Windows --kv-grow 4-chat (104-108 tok/s vs 66-67), 1,280 MiB Windows display headroom (+1,280 MiB reclaimed for experts), Loop (2 steps) on .strata, and DFlash2/4-token MTP."
            } else {
                "ROCm 7.x hipBLASLt + RADV_PERFTEST=coopmat + Strata v0.2.35 unified main engine (WMMA prefill, Loop 2-step on .strata, DFlash2 & 4-token MTP) + Linux amdgpu.ppfeaturemask=0xffffffff (+8-14% decode)."
            };
            (b, t, true, note.to_string())
        }
        AcceleratorClass::AmdRdna3Gfx11 => {
            let (b, t) = if low.contains("7900 xtx") || low.contains("w7900") {
                (960.0, 122.8)
            } else if low.contains("7900 xt") {
                (800.0, 103.0)
            } else {
                (624.0, 74.6)
            };
            (
                b,
                t,
                true,
                "ROCm hipBLASLt + GGML_HIP_GRAPHS=1 + Strata v0.2.35 HIP decode-attention scorer removal (+17-29% RX 7900 XT writing) & Loop (2 steps) on .strata; Linux keeps upfront KV (avoids 5/30 --kv-grow fault).".to_string(),
            )
        }
        AcceleratorClass::AmdRdna2Gfx1030 => {
            let (b, t) = if low.contains("6950") || low.contains("6900") || low.contains("6800") || low.contains("w6800") {
                (512.0, 41.0)
            } else {
                (384.0, 26.0)
            };
            (
                b,
                t,
                false,
                "Linux HSA_OVERRIDE_GFX_VERSION=10.3.0 unlocks native ROCm HIP; Windows uses zero-config Vulkan RADV CoopMat.".to_string(),
            )
        }
        AcceleratorClass::IntelArcXe => {
            let (b, t) = if low.contains("b70") {
                // Arc Pro B70 (32 GB, 32 Xe cores, 367 INT8 TOPS, 608 GB/s, PCIe 5.0 x16)
                (608.0, 91.8)
            } else if low.contains("b65") {
                // Arc Pro B65 (32 GB, 20 Xe cores, 197 INT8 TOPS, 608 GB/s, PCIe 5.0 x16)
                (608.0, 49.3)
            } else if low.contains("b60") && low.contains("dual") {
                // MAXSUN Arc Pro B60 Dual (2x24 GB = 48 GB, 456 GB/s per GPU die, 394 INT8 TOPS combined)
                (456.0, 98.5)
            } else if low.contains("b60") {
                // Arc Pro B60 (24 GB, 20 Xe cores, 197 INT8 TOPS, 456 GB/s, PCIe 5.0 x8)
                (456.0, 49.3)
            } else if low.contains("a770") {
                (560.0, 39.0)
            } else if low.contains("a750") {
                (512.0, 34.0)
            } else if low.contains("b580") {
                (456.0, 48.0)
            } else {
                (380.0, 40.0)
            };
            let note = if low.contains("b70") {
                "Intel Arc Pro B70 (32 GB @ 608 GB/s, 367 INT8 TOPS): BIOS ReBAR mandatory (+30-50%) + SYCL Level-Zero immediate commandlists + Strata v0.2.35 unified main engine parallel multi-chat (--batch N) speedup + DFlash2 & vision."
            } else if low.contains("b65") {
                "Intel Arc Pro B65 (32 GB @ 608 GB/s, 197 INT8 TOPS): ideal multi-GPU VRAM capacity card (3x B65 = 96 GB); BIOS ReBAR mandatory + SYCL Level-Zero immediate commandlists."
            } else if low.contains("b60") && low.contains("dual") {
                "Intel Arc Pro B60 Dual (2x24 GB @ 456 GB/s per die): requires motherboard PCIe x8/x8 bifurcation support; verify slot bifurcation before multi-card deployment."
            } else {
                "Enable BIOS Resizable BAR (+30-50% throughput) + Intel oneAPI SYCL Level-Zero immediate commandlists + Strata unified main engine (DFlash2 drafting & multimodal image understanding)."
            };
            (b, t, true, note.to_string())
        }
        AcceleratorClass::AppleSiliconUma => {
            let (b, t) = estimate_apple_silicon_bw_and_tflops(gpu_model);
            (
                b,
                t,
                true,
                "sysctl iogpu.wired_limit_mb + 75% wired UMA guard + Thunderbolt 5 RDMA JACCL (<50us TP) on M4/M5/M6+ Max & Ultra.".to_string(),
            )
        }
        AcceleratorClass::NvidiaPascalOrTuring => {
            if has_model_token(&low, "v100") {
                (
                    900.0,
                    125.0,
                    true,
                    "Linux nvdriver v100_hbm_ndiv=82 (or per-BDF v100_hbm_ndiv_map) + v100_p0_gpc_ndiv unlocks 1,041.7 GB/s HBM2 (+26.8% BW, +12.3% llama.cpp pp512, zero VBIOS flash).".to_string(),
                )
            } else if has_model_token(&low, "p100") {
                (
                    732.0,
                    21.2,
                    false,
                    "Tesla P100 SM60 uses native 2x FP16 cuBLAS (no DP4A) + Linux nvdriver p100_hbm_ndiv=62 (837 MHz, +22% BW / +7% tok/s).".to_string(),
                )
            } else if has_model_token(&low, "p40") {
                (
                    346.0,
                    11.8,
                    false,
                    "Stock R580 + CUDA 12.x DP4A MMQ (346 GB/s GDDR5; disable ECC for 24 GiB).".to_string(),
                )
            } else if has_model_token(&low, "p4000") {
                (
                    243.0,
                    5.3,
                    false,
                    "Quadro P4000 8 GB Pascal GP104 GDDR5: pin CUDA 12.x + GGML_CUDA_FORCE_MMQ=1 + Q4_0 KV.".to_string(),
                )
            } else if has_model_token(&low, "p400") {
                (
                    32.0,
                    0.6,
                    false,
                    "Quadro P400 2 GB Pascal GP107 GDDR5: display/tiny-embedding card only (insufficient VRAM for LLM layers).".to_string(),
                )
            } else if low.contains("tesla p4") || low.contains("tesla p6") {
                (
                    192.0,
                    5.5,
                    false,
                    "75 W Pascal SM61 GP104 (192 GB/s GDDR5): pin CUDA 12.x + GGML_CUDA_FORCE_MMQ=1 + Q4_0 KV.".to_string(),
                )
            } else if low.contains("1080 ti") || low.contains("titan xp") {
                (
                    484.0,
                    11.3,
                    false,
                    "CUDA 12.0-12.4 DP4A MMQ or Vulkan fastpath + Linux nvdriver gddr5x_timing_profile (skip CUDA 13 which dropped sm_61).".to_string(),
                )
            } else if low.contains("1080") {
                (
                    320.0,
                    8.9,
                    false,
                    "CUDA 12.0-12.4 DP4A MMQ or Vulkan fastpath + Linux nvdriver gddr5x_timing_profile (best as 4B-9B/draft node).".to_string(),
                )
            } else if low.contains("2080") {
                (
                    616.0,
                    107.6,
                    true,
                    "Turing SM75 Tensor Cores + DFlash2 support; Linux nvdriver (unlock_tensor_fp32_acc=1) or gpu-unlock unlocks full FP16 Tensor rate.".to_string(),
                )
            } else if low.contains("2070") || low.contains("2060") || low.contains("t4") {
                (
                    384.0,
                    65.0,
                    true,
                    "Turing SM75 Tensor Cores + GGML_CUDA_GRAPHS=1 + Linux nvdriver unlock_tensor_fp32_acc=1.".to_string(),
                )
            } else {
                (
                    288.0,
                    10.0,
                    false,
                    "CUDA 12.x DP4A MMQ or Vulkan CoopMat fallback + Q4_0 KV compression.".to_string(),
                )
            }
        }
        AcceleratorClass::AmdLegacyRocmOrVulkan | AcceleratorClass::GenericCpuOrVulkan => (
            if total_vram_mib >= 16_000 { 256.0 } else { 96.0 },
            if is_mobile { 6.0 } else { 10.0 },
            false,
            "Portable Vulkan CoopMat or ik_llama.cpp repacked CPU+GPU fallback.".to_string(),
        ),
    };

    // Physics-based roofline estimate:
    // - 8B Q4 (~5.0 GB active weights per token) at ~74% effective BW (or 62% on Pascal/legacy)
    // - 32B-35B sparse MoE Q4 (~3.2 GB active params/token) at ~72% BW if >= 19 GiB VRAM, else ~44% with hot-expert CPU/RAM overlap
    let eff_8b = if has_tensor_accel { 0.74 } else { 0.62 };
    let mut est_8b = (bw * eff_8b / 5.0).clamp(8.0, 420.0);
    if total_vram_mib < 5_800 {
        est_8b *= 0.45;
    }
    let eff_moe = if total_vram_mib >= 19_000 {
        if has_tensor_accel { 0.72 } else { 0.58 }
    } else if total_vram_mib >= 9_000 {
        0.46
    } else {
        0.30
    };
    let est_moe = (bw * eff_moe / 3.2).clamp(10.0, 520.0);
    let est_prefill = (tflops * if has_tensor_accel { 16.0 } else { 9.5 }).clamp(40.0, 18_000.0);

    HardwarePerformanceEstimate {
        mem_bandwidth_gbps: (bw * 100.0).round() / 100.0,
        fp16_tflops: (tflops * 100.0).round() / 100.0,
        est_decode_tok_s_8b_q4: (est_8b * 10.0).round() / 10.0,
        est_decode_tok_s_32b_moe_q4: (est_moe * 10.0).round() / 10.0,
        est_prefill_tok_s_short: (est_prefill * 10.0).round() / 10.0,
        unlock_potential_note: unlock_note,
    }
}

/// Matches every GPU + OS pair to the optimal driver and firmware tuning stack.
/// Never bundles external kernel drivers or proprietary GSP firmware (100% Apache-2.0 clean).
pub fn recommend_driver_firmware(
    class: AcceleratorClass,
    gpu_model: &str,
    _total_vram_mib: u64,
    os_family: &str,
) -> DriverFirmwareRecommendation {
    let low = gpu_model.to_ascii_lowercase();
    let is_linux = os_family.eq_ignore_ascii_case("linux");
    let is_windows = os_family.eq_ignore_ascii_case("windows");

    match class {
        AcceleratorClass::NvidiaBlackwellSm120 => {
            if is_linux {
                DriverFirmwareRecommendation {
                    primary_driver_stack: "NVIDIA Open Kernel Modules (R580+ / CUDA 12.8+ SM120) or optional MIT nvdriver (nvidia_rs.ko, x86_64 & ARM64 PCIe)".into(),
                    kernel_or_firmware_params: vec![
                        "nvidia_rs: dyn_bar1_p2p=1 enable_resizable_bar=1 (sets RMDynBar1P2PEnable=1; +10.4-12.2% tensor-split prefill on 2x 5060 Ti with 16 GiB BAR1)".into(),
                        "nvidia_rs: force_p2p=0x11 (or 0x211 for PCIe P2P Atomics) + nvidia_rs_peermem (GPUDirect RDMA)".into(),
                    ],
                    optional_alpha_or_external_note: Some(
                        "Blackwell runs full Tensor rate natively; do NOT load legacy gpu-unlock. Optional MIT nvdriver (github.com/nvdriver/nvdriver, also targeting Rubin GR100) is external and never bundled.".into(),
                    ),
                }
            } else {
                DriverFirmwareRecommendation {
                    primary_driver_stack: "NVIDIA Studio/Game Ready R580+ WDDM + CUDA 12.8+ SM120 (recommended daily driver)".into(),
                    kernel_or_firmware_params: vec![
                        "Enable Hardware-Accelerated GPU Scheduling (HAGS) & Resizable BAR in BIOS".into(),
                    ],
                    optional_alpha_or_external_note: if low.contains("5090") {
                        Some("Experimental watch: nvdriver-windows v0.2.0 Alpha (github.com/nvdriver/nvdriver-windows) has early RTX 5090 GB202 compute bring-up, but requires Windows Test Signing + Secure Boot OFF; keep stock R580+ WDDM for daily stability.".into())
                    } else {
                        Some("Experimental nvdriver-windows is early alpha (RTX 5090 only today); use stock NVIDIA R580+ WDDM on Windows.".into())
                    },
                }
            }
        }
        AcceleratorClass::NvidiaAdaSm89 | AcceleratorClass::NvidiaAmpereDesktopSm86 | AcceleratorClass::NvidiaAmpereMobile8Gb => {
            if is_linux {
                let mut params = vec![
                    "nvidia_rs: unlock_ada_tensor=1 (alias unlock_tensor_fp32_acc=1; optional MIT nvdriver FP16/BF16 Tensor unlock)".into(),
                    "nvidia_rs: dyn_bar1_p2p=1 enable_resizable_bar=1 force_p2p=0x211 + nvidia_rs_peermem (BAR1 P2P, Atomics & RDMA)".into(),
                ];
                if has_model_token(&low, "a100") || has_model_token(&low, "a800") {
                    params.push("nvidia_rs: ga100_hbm_ndiv=<val> (or ga100_hbm_ndiv_map) + disable_ecc=1 (optional A100 HBM2e tuning & zero-reboot ECC toggle)".into());
                }
                DriverFirmwareRecommendation {
                    primary_driver_stack: "NVIDIA Open Kernel Modules (R570+) + optional MIT nvdriver (nvidia_rs.ko) or GPL-2.0 gpu-unlock".into(),
                    kernel_or_firmware_params: params,
                    optional_alpha_or_external_note: Some(
                        "External MIT nvdriver (github.com/nvdriver/nvdriver) integrates FP16/BF16 Tensor unlock and BAR1 P2P without flashing VBIOS; test with a systemd deadman rollback timer on headless boxes.".into(),
                    ),
                }
            } else {
                DriverFirmwareRecommendation {
                    primary_driver_stack: "NVIDIA Studio/Game Ready R570+ WDDM + CUDA 12.6/12.8".into(),
                    kernel_or_firmware_params: vec![
                        "Enable Resizable BAR (Above 4G Decoding) in BIOS".into(),
                        "Keep WDDM watermark active (85% desktop / 78% 8 GB mobile)".into(),
                    ],
                    optional_alpha_or_external_note: Some(
                        "Tensor unlock & BAR1 P2P are Linux-only (skip random Windows unlock installers). Dual-boot Linux to enable nvdriver (unlock_tensor_fp32_acc=1) or GPL-2.0 gpu-unlock (+25-65% prefill).".into(),
                    ),
                }
            }
        }
        AcceleratorClass::NvidiaCmpCompute => {
            let mut params = vec![
                "nvidia_rs (MIT nvdriver): headless CMP compute unlock (no display/VBIOS mod required)".into(),
                "dyn_bar1_p2p=1 enable_resizable_bar=1 force_p2p=0x11 + nvidia_rs_peermem (multi-GPU P2P)".into(),
            ];
            if low.contains("100-210") {
                params.push("v100_hbm_ndiv=82 (or per-BDF v100_hbm_ndiv_map; unlocks ~1,041.7 GB/s HBM2 on Volta GV100) + v100_p0_gpc_ndiv".into());
            } else if low.contains("170hx") {
                params.push("ga100_hbm_ndiv=<val> (or ga100_hbm_ndiv_map) + disable_ecc=1 (GA100 HBM2e control)".into());
            } else if low.contains("p102-100") || low.contains("p104-100") {
                params.push("gddr5x_timing_profile=<profile> (or gddr5x_timing_map; Pascal GP102/GP104 GDDR5X strap tuning)".into());
            } else {
                params.push("unlock_ada_tensor=1 (alias unlock_tensor_fp32_acc=1; full FP16/BF16 Tensor rate on Turing/Ampere CMP HX)".into());
            }
            DriverFirmwareRecommendation {
                primary_driver_stack: if is_linux {
                    "Linux MIT nvdriver (nvidia_rs.ko) + CUDA 12.x (recommended for headless CMP compute cards)".into()
                } else {
                    "Linux MIT nvdriver strongly recommended (Windows WDDM restricts most CMP mining cards without custom INF)".into()
                },
                kernel_or_firmware_params: params,
                optional_alpha_or_external_note: Some(
                    "External MIT nvdriver (github.com/nvdriver/nvdriver) enables direct headless compute on CMP 100-210, 170HX, 90HX, 70HX, 50HX, 40HX, 30HX & P102-100 without flashing VBIOS.".into(),
                ),
            }
        }
        AcceleratorClass::NvidiaPascalOrTuring => {
            if is_linux {
                let mut params = vec!["Pin CUDA 12.0-12.4 runtime (CUDA 13+ dropped Pascal sm_60/sm_61)".into()];
                if has_model_token(&low, "v100") {
                    params.push("nvidia_rs: v100_hbm_ndiv=82 (or v100_hbm_ndiv_map; 1,041.7 GB/s HBM2, +26.8% BW) + v100_p0_gpc_ndiv + disable_ecc=1".into());
                } else if has_model_token(&low, "p100") {
                    params.push("nvidia_rs: p100_hbm_ndiv=62 (or p100_hbm_ndiv_map; 837 MHz HBM2, +22% BW / +7% tok/s) + disable_ecc=1".into());
                } else if has_model_token(&low, "p40") {
                    // Tesla P40 uses 24 GB GDDR5 (NOT GDDR5X!); keep stock R580 for production and disable ECC for full 24 GiB.
                    params.push("Stock R580 driver recommended for Tesla P40 24 GB GDDR5 (`nvidia-smi -e 0` + reboot to reclaim ~1.5 GiB ECC VRAM; avoid gddr5x_timing_profile)".into());
                } else if low.contains("1080") || low.contains("titan x") {
                    params.push("nvidia_rs: gddr5x_timing_profile=<profile> + dyn_bar1_p2p=1 (GP102/GP104 GDDR5X tuning & BAR1 P2P)".into());
                } else if low.contains("2080") || low.contains("2070") || low.contains("2060") {
                    params.push("nvidia_rs: unlock_ada_tensor=1 (alias unlock_tensor_fp32_acc=1; Turing RTX 20-series FP16 Tensor unlock)".into());
                }
                DriverFirmwareRecommendation {
                    primary_driver_stack: "NVIDIA R550-R570 Linux Driver + CUDA 12.4 (or optional MIT nvdriver nvidia_rs.ko for HBM2/GDDR5X/P2P unlocks)".into(),
                    kernel_or_firmware_params: params,
                    optional_alpha_or_external_note: Some(
                        "External MIT nvdriver (github.com/nvdriver/nvdriver) restores Pascal/Volta HBM2/GDDR5X tuning and BAR1 P2P. Always arm a systemd deadman rollback timer when testing kernel modules remotely.".into(),
                    ),
                }
            } else {
                DriverFirmwareRecommendation {
                    primary_driver_stack: "NVIDIA R560-R570 WDDM + CUDA 12.4 or Vulkan llama-server (Vulkan often beats CUDA on GTX 1080/1080 Ti)".into(),
                    kernel_or_firmware_params: vec![
                        "Pin CUDA 12.0-12.4 binaries or select Vulkan backend (avoid CUDA 13+ on Pascal)".into(),
                    ],
                    optional_alpha_or_external_note: Some(
                        "Dual-boot Linux with MIT nvdriver (nvidia_rs.ko) to unlock V100/P100 HBM2 clocks, GP102/GP104 GDDR5X timing profiles, or RTX 20-series Tensor unlocks.".into(),
                    ),
                }
            }
        }
        AcceleratorClass::AmdStrixHaloUmaGfx1151 => DriverFirmwareRecommendation {
            primary_driver_stack: if is_linux {
                "Linux 6.14+ amdgpu + ROCm 7.2+ (hipBLASLt + rocWMMA)".into()
            } else {
                "AMD Adrenalin + ROCm/HIP (with --kv-grow) or Vulkan CoopMat llama-server".into()
            },
            kernel_or_firmware_params: vec![
                "amdgpu.gttsize=114688 ttm.pages_limit=29360128 (unlocks up to 112 GB UMA on 128 GB Linux systems)".into(),
            ],
            optional_alpha_or_external_note: None,
        },
        AcceleratorClass::AmdStrixPointUmaGfx1150 => DriverFirmwareRecommendation {
            primary_driver_stack: if is_linux {
                "Linux 6.12+ amdgpu + ROCm 7.2+ hip-strixpoint (gfx1150) + upfront KV allocation".into()
            } else {
                "AMD Adrenalin + ROCm/HIP hip-strixpoint (gfx1150) with default iGPU WMMA prefill & --kv-grow".into()
            },
            kernel_or_firmware_params: if is_linux {
                vec![
                    "amdgpu.gttsize / ttm.pages_limit: reserve 16-32 GB UMA for 128K context on 32-64 GB Strix Point laptops".into(),
                    "Keep upfront KV allocation on Linux AMD (omit --kv-grow to avoid Linux AMD startup faults)".into(),
                ]
            } else {
                vec![
                    "Allocate 16-32 GB UMA in BIOS/Adrenalin on 32-64 GB Strix Point systems for 128K context".into(),
                    "Enable STRATA_PP890_MOE=1 and --kv-grow on Windows (+6-12% Radeon 890M writing speedup)".into(),
                ]
            },
            optional_alpha_or_external_note: None,
        },
        AcceleratorClass::AmdRdna4Gfx12 | AcceleratorClass::AmdRdna3Gfx11 | AcceleratorClass::AmdRdna2Gfx1030 => {
            let mut params = Vec::new();
            if is_linux {
                params.push("amdgpu.ppfeaturemask=0xffffffff (unlocks OverDrive memory-clock & undervolt tuning)".into());
                if matches!(class, AcceleratorClass::AmdRdna2Gfx1030) {
                    params.push("HSA_OVERRIDE_GFX_VERSION=10.3.0 (auto-injected by RustMesh for ROCm HIP)".into());
                }
            } else {
                params.push("Enable Above 4G Decoding / Smart Access Memory (SAM) in BIOS".into());
            }
            DriverFirmwareRecommendation {
                primary_driver_stack: if is_linux {
                    "Linux amdgpu + ROCm 7.x HIP (hipBLASLt) or Mesa RADV Vulkan CoopMat".into()
                } else {
                    "AMD Adrenalin + Vulkan CoopMat llama-server (zero-ROCm plug-and-play on Windows)".into()
                },
                kernel_or_firmware_params: params,
                optional_alpha_or_external_note: None,
            }
        }
        AcceleratorClass::AmdCdna4Gfx950 | AcceleratorClass::AmdCdna3Gfx942 => DriverFirmwareRecommendation {
            primary_driver_stack: "Linux amdgpu-dkms + ROCm 7.x + AITER kernels".into(),
            kernel_or_firmware_params: vec![
                "VLLM_ROCM_USE_AITER=1 + ROCBLAS_USE_HIPBLASLT=1".into(),
            ],
            optional_alpha_or_external_note: None,
        },
        AcceleratorClass::IntelArcXe => DriverFirmwareRecommendation {
            primary_driver_stack: if is_linux {
                "Linux 6.8+ kernel `xe` driver + Intel oneAPI Level-Zero SYCL runtime (or Vulkan)".into()
            } else {
                "Intel Arc Graphics Driver + oneAPI Level-Zero SYCL (or Vulkan llama-server)".into()
            },
            kernel_or_firmware_params: vec![
                "BIOS Resizable BAR (ReBAR / Above 4G Decoding) MUST be enabled (+30-50% throughput)".into(),
            ],
            optional_alpha_or_external_note: None,
        },
        AcceleratorClass::AppleSiliconUma => DriverFirmwareRecommendation {
            primary_driver_stack: "macOS Metal 3.2+ + MLX / llama.cpp Metal SIMD-group".into(),
            kernel_or_firmware_params: vec![
                "sudo sysctl iogpu.wired_limit_mb=<75%_of_RAM_MiB> (raises wired GPU memory ceiling)".into(),
                "Thunderbolt 5 RDMA (JACCL) when linking multiple M4/M5 Max or Ultra Macs".into(),
            ],
            optional_alpha_or_external_note: None,
        },
        AcceleratorClass::AmdLegacyRocmOrVulkan | AcceleratorClass::GenericCpuOrVulkan => DriverFirmwareRecommendation {
            primary_driver_stack: if is_windows {
                "Vulkan 1.3 ICD or AVX2/AVX-512 CPU (ik_llama.cpp repacked quants)".into()
            } else {
                "Mesa Vulkan 1.3 or AVX2/AVX-512/NEON CPU (ik_llama.cpp repacked quants)".into()
            },
            kernel_or_firmware_params: vec![],
            optional_alpha_or_external_note: None,
        },
    }
}

