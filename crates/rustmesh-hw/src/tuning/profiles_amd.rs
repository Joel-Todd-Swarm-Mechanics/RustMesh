//! AMD RDNA 2/3/4, Strix Halo/Point UMA, and Instinct CDNA 3/4 tuning synthesis.

use std::collections::BTreeMap;
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn synthesize_amd_tuning(
    class: AcceleratorClass,
    gpu_model: &str,
    total_vram_mib: u64,
    os_family: &str,
    is_windows: bool,
    is_linux: bool,
    verification_status: String,
    recommended_driver_firmware: DriverFirmwareRecommendation,
    performance_estimate: HardwarePerformanceEstimate,
    mut env_vars: BTreeMap<String, String>,
) -> Option<AcceleratorTuningPack> {
    let pack = match class {
        AcceleratorClass::AmdStrixHaloUmaGfx1151 => {
            env_vars.insert("ROCBLAS_USE_HIPBLASLT".into(), "1".into());
            env_vars.insert("GGML_HIP_UMA".into(), "1".into());
            env_vars.insert("GGML_HIP_ROCWMMA_FATTN".into(), "1".into());
            env_vars.insert("GGML_HIP_GRAPHS".into(), "1".into());
            env_vars.insert("GPU_MAX_HW_QUEUES".into(), "8".into());
            env_vars.insert("HIP_FORCE_DEV_KERNARG".into(), "1".into());
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: "rocm7_hipblaslt_rocwmma_uma".into(),
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: "q8_0".into(),
                recommended_ubatch_tokens: 512,
                recommended_batch_tokens: 2048,
                max_safe_vram_pct: 75,
                soft_thermal_throttle_c: 82,
                hard_thermal_shed_c: 90,
                supports_native_nvfp4: false,
                supports_native_fp8: false,
                supports_unified_memory_zero_copy: true,
                is_mobile_or_tgp_constrained: true,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    "q8_0".into(),
                    "--cache-type-v".into(),
                    "q8_0".into(),
                    "--spec-type".into(),
                    "ngram-mod,ngram-map-k4v".into(),
                ],
                community_speed_hacks: vec![
                    "Strix Halo Golden Stack: ROCm 7.2+ + ROCBLAS_USE_HIPBLASLT=1 + GGML_HIP_ROCWMMA_FATTN=1 (beats Vulkan on long prefill)".into(),
                    "Unified Memory Zero-Copy (GGML_HIP_UMA=1): holds 70B-120B sparse MoE models on a single 96-128 GB APU".into(),
                    "Strata v0.2.35 unified main engine restores Loop (2 steps) on AMD .strata tiers (x2.12 prompts and +24-52% long-context writing on Strix Halo) alongside DFlash2, 4-token MTP, --batch N parallel chats, and vision".into(),
                    if is_windows {
                        "Windows AMD dynamic KV growth (--kv-grow) enabled by default on Strata v0.2.35 for higher multi-chat throughput".into()
                    } else {
                        "Linux AMD keeps upfront KV allocation (omits --kv-grow to avoid Linux AMD startup faults)".into()
                    },
                    "Linux kernel boot param amdgpu.gttsize + ttm.pages_limit unlocks up to 96-112 GB GPU-addressable LPDDR5X-8000".into(),
                    "75% UMA wired-memory safety guard prevents OS swap storms".into(),
                ],
                advisories: vec![
                    "On Windows without ROCm 7.2+, RustMesh automatically falls back to Vulkan llama-server with cooperative matrix shaders.".into(),
                    "Loop (2 steps) applies to AMD .strata tiers in Strata v0.2.35; keep non-.strata GGUF looped transformers disabled until upstream GGUF AMD kernels land.".into(),
                ],
            }
        }

        AcceleratorClass::AmdStrixPointUmaGfx1150 => {
            env_vars.insert("ROCBLAS_USE_HIPBLASLT".into(), "1".into());
            env_vars.insert("GGML_HIP_UMA".into(), "1".into());
            env_vars.insert("GGML_HIP_ROCWMMA_FATTN".into(), "1".into());
            env_vars.insert("GGML_HIP_GRAPHS".into(), "1".into());
            env_vars.insert("STRATA_PP890_MOE".into(), "1".into());
            env_vars.insert("GPU_MAX_HW_QUEUES".into(), "8".into());
            env_vars.insert("HIP_FORCE_DEV_KERNARG".into(), "1".into());
            let kv = if total_vram_mib >= 16_000 { "q8_0" } else { "q4_0" };
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: "hip-strixpoint".into(),
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: kv.into(),
                recommended_ubatch_tokens: 512,
                recommended_batch_tokens: 1024,
                max_safe_vram_pct: 75,
                soft_thermal_throttle_c: 82,
                hard_thermal_shed_c: 90,
                supports_native_nvfp4: false,
                supports_native_fp8: false,
                supports_unified_memory_zero_copy: true,
                is_mobile_or_tgp_constrained: true,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    kv.into(),
                    "--cache-type-v".into(),
                    kv.into(),
                    "--spec-type".into(),
                    "ngram-mod,ngram-map-k4v".into(),
                ],
                community_speed_hacks: vec![
                    "AMD Radeon 890M / 880M (gfx1150 Strix Point UMA): Strata v0.2.35 hip-strixpoint backend with default iGPU WMMA prefill (x2.12-2.29 prompt speedup)".into(),
                    "New i-quant MoE prompt kernels enabled (STRATA_PP890_MOE=1) + Loop (2 steps) on .strata tiers on unified main strata engine".into(),
                    if is_windows {
                        "Windows AMD dynamic KV growth (--kv-grow) delivers +6-12% writing speedup on Radeon 890M while preserving 128K context headroom".into()
                    } else {
                        "Linux AMD keeps upfront KV allocation (omits --kv-grow to avoid Linux AMD startup faults)".into()
                    },
                    "75% UMA wired-memory safety guard prevents laptop OS swap storms at 128K context".into(),
                ],
                advisories: vec![
                    "128K context guidance (Strix Point 890M/880M): allocate at least 16-32 GB UMA (on 32-64 GB systems) and prefer Q4_0/Q8_0 KV with Compact/Standard .strata tiers.".into(),
                    if is_windows {
                        "Windows Radeon 890M/880M: use --kv-grow with Strata v0.2.35 hip-strixpoint for +6-12% writing throughput.".into()
                    } else {
                        "Linux Radeon 890M/880M: keep upfront KV allocation (do not enable --kv-grow on Linux AMD).".into()
                    },
                ],
            }
        }

        AcceleratorClass::AmdRdna4Gfx12 => {
            env_vars.insert("ROCBLAS_USE_HIPBLASLT".into(), "1".into());
            env_vars.insert("GGML_HIP_ROCWMMA_FATTN".into(), "1".into());
            env_vars.insert("GGML_HIP_GRAPHS".into(), "1".into());
            env_vars.insert("AMD_VULKAN_ICD".into(), "RADV".into());
            env_vars.insert("RADV_PERFTEST".into(), "coopmat".into());
            env_vars.insert("GPU_MAX_HW_QUEUES".into(), "8".into());
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: if is_linux {
                    "rocm7_hip_or_radv_vulkan_coopmat".into()
                } else {
                    "vulkan_coopmat_or_hip_rdna4".into()
                },
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: "q8_0".into(),
                recommended_ubatch_tokens: 512,
                recommended_batch_tokens: 2048,
                max_safe_vram_pct: if is_windows { 85 } else { 90 },
                soft_thermal_throttle_c: 82,
                hard_thermal_shed_c: 90,
                supports_native_nvfp4: false,
                supports_native_fp8: true,
                supports_unified_memory_zero_copy: false,
                is_mobile_or_tgp_constrained: false,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    "q8_0".into(),
                    "--cache-type-v".into(),
                    "q8_0".into(),
                    "--spec-type".into(),
                    "ngram-mod,ngram-map-k4v".into(),
                    "--no-mmap".into(),
                ],
                community_speed_hacks: vec![
                    "RDNA 4 (Radeon AI PRO R9700 32 GB / RX 9070 XT / 9070 / 9060 XT) native FP8/INT8/INT4 WMMA AI Accelerators".into(),
                    "Strata v0.2.35 unified main engine: Windows R9700 default WMMA prefill (+19-35%, 2,554-3,175 tok/s prompt, 177-199 tok/s decode), Loop (2 steps) on .strata tiers, DFlash2, 4-token MTP, and --batch N multi-chat".into(),
                    if is_windows {
                        "Windows AMD dynamic KV growth (--kv-grow): R9700 4-chat throughput jumps from 66-67 -> 104-108 tok/s; >= 28 GB cards reserve 1,280 MiB display headroom (reclaiming +1,280 MiB for MoE experts)".into()
                    } else {
                        "Linux AMD keeps upfront KV allocation (omits --kv-grow to avoid Linux AMD startup faults)".into()
                    },
                    "RADV Vulkan cooperative-matrix fastpath (RADV_PERFTEST=coopmat) avoids unoptimised FP32 container fallbacks".into(),
                    "ROCm 7.x hipBLASLt + rocWMMA FlashAttention enabled automatically when HIP runtime is detected".into(),
                    "Linux amdgpu.ppfeaturemask=0xffffffff unlocks undervolt/memory-clock tuning for +8-14% decode bandwidth".into(),
                ],
                advisories: {
                    let mut adv = vec![
                        "If a containerised vLLM build falls back to FP32 dequant on gfx1201, prefer native llama-server (Vulkan or ROCm 7.x HIP).".into(),
                        if total_vram_mib >= 28_672 && is_windows {
                            "Windows >= 28 GB VRAM display headroom (Strata v0.2.35): reserves 1,280 MiB instead of legacy 2,560 MiB, reclaiming 1,280 MiB (~512 extra MoE expert slots) automatically.".into()
                        } else {
                            "Windows RX 9070 XT (16 GB): active display reservation (1,280 MiB vs 512 MiB Linux) trims ~300 GPU-resident MoE expert slots; headless compute peers reclaim this budget automatically.".into()
                        },
                        "Strata v0.2.35 restores Loop (2 steps) on AMD RDNA 4 .strata tiers; non-.strata GGUF looped transformers remain disabled until upstream AMD GGUF kernels land.".into(),
                    ];
                    if gpu_model.to_ascii_lowercase().contains("r9700") {
                        adv.push("Strata note: if bit-identical deterministic output is required at 16K+ context on R9700 Ultra, compare against drafting off.".into());
                    }
                    adv
                },
            }
        }

        AcceleratorClass::AmdRdna3Gfx11 => {
            env_vars.insert("ROCBLAS_USE_HIPBLASLT".into(), "1".into());
            env_vars.insert("GGML_HIP_ROCWMMA_FATTN".into(), "1".into());
            env_vars.insert("GGML_HIP_GRAPHS".into(), "1".into());
            env_vars.insert("RADV_PERFTEST".into(), "coopmat".into());
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: if is_linux { "rocm_hipblaslt_rdna3".into() } else { "vulkan_or_hip_rdna3".into() },
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: "q8_0".into(),
                recommended_ubatch_tokens: 512,
                recommended_batch_tokens: 2048,
                max_safe_vram_pct: if is_windows { 85 } else { 90 },
                soft_thermal_throttle_c: 84,
                hard_thermal_shed_c: 92,
                supports_native_nvfp4: false,
                supports_native_fp8: false,
                supports_unified_memory_zero_copy: false,
                is_mobile_or_tgp_constrained: false,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    "q8_0".into(),
                    "--cache-type-v".into(),
                    "q8_0".into(),
                    "--spec-type".into(),
                    "ngram-mod,ngram-map-k4v".into(),
                    "--no-mmap".into(),
                ],
                community_speed_hacks: vec![
                    "RDNA 3 (RX 7900 XTX 24 GB @ 960 GB/s / 7900 XT / PRO W7900 48 GB) hipBLASLt + rocWMMA FlashAttention".into(),
                    "Strata v0.2.36 10-arch HIP & 4-tier MoE engine: HIP decode-attention scorer removal (+17-29% RX 7900 XT writing), RX 7800 XT (gfx1101) & RX 7600 XT (gfx1102) support, Loop (2 steps) on .strata tiers, DFlash2, DMTP-5 / 4-token MTP, 512K elastic context, and --batch N multi-chat".into(),
                    if is_windows {
                        "Windows AMD dynamic KV growth (--kv-grow) + 64-slab WDDM TDR-safe HIP expert seeding enabled by default on Strata v0.2.36".into()
                    } else {
                        "Linux AMD keeps upfront KV allocation and caps auto pinned RAM to 85% of AMDGPU ttm.pages_limit (Strata v0.2.36)".into()
                    },
                    "HIP Graph capture (GGML_HIP_GRAPHS=1) cuts CPU dispatch latency".into(),
                    "Vulkan coopmat fallback works zero-config on Windows without full ROCm SDK".into(),
                ],
                advisories: vec![
                    if is_linux {
                        "Linux AMD KV guard (Strata v0.2.35): keep upfront KV allocation (do not enable --kv-grow on Linux RX 7900 XT where 5/30 starts faulted).".into()
                    } else {
                        "Windows RDNA 3: Strata v0.2.35 enables --kv-grow and Loop (2 steps) on .strata tiers; keep non-.strata GGUF --loop off.".into()
                    },
                ],
            }
        }

        AcceleratorClass::AmdRdna2Gfx1030 => {
            env_vars.insert("HSA_OVERRIDE_GFX_VERSION".into(), "10.3.0".into());
            env_vars.insert("AMD_VULKAN_ICD".into(), "RADV".into());
            env_vars.insert("RADV_PERFTEST".into(), "coopmat".into());
            env_vars.insert("GGML_HIP_GRAPHS".into(), "1".into());
            env_vars.insert("GPU_MAX_HW_QUEUES".into(), "8".into());
            let kv = if total_vram_mib >= 15_000 { "q8_0" } else { "q4_0" };
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: if is_linux {
                    "rocm_gfx1030_override_or_radv_vulkan".into()
                } else {
                    "vulkan_coopmat_rdna2".into()
                },
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: kv.into(),
                recommended_ubatch_tokens: 512,
                recommended_batch_tokens: 1024,
                max_safe_vram_pct: if is_windows { 82 } else { 88 },
                soft_thermal_throttle_c: 82,
                hard_thermal_shed_c: 90,
                supports_native_nvfp4: false,
                supports_native_fp8: false,
                supports_unified_memory_zero_copy: false,
                is_mobile_or_tgp_constrained: false,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    kv.into(),
                    "--cache-type-v".into(),
                    kv.into(),
                    "--spec-type".into(),
                    "ngram-mod,ngram-map-k4v".into(),
                    "--no-mmap".into(),
                ],
                community_speed_hacks: vec![
                    "RDNA 2 (RX 6800/6800 XT/6900 XT 16 GB @ 512 GB/s, RX 6700 XT 12 GB): HSA_OVERRIDE_GFX_VERSION=10.3.0 unlocks native ROCm HIP on Linux".into(),
                    "Strata v0.2.36 unified main engine unlocks Loop (2 steps) on AMD .strata tiers, zero-spill fdot2 + opt-in NCX_R2_SDOT4=1 grouped prefill, DFlash2 (12-tok window), 512K elastic context, --batch N parallel chats, and CPU-guarded Smart Vision on RX 6000".into(),
                    if is_windows {
                        "Windows AMD dynamic KV growth (--kv-grow) enabled by default on Strata v0.2.36".into()
                    } else {
                        "Linux AMD keeps upfront KV allocation (omits --kv-grow for startup stability)".into()
                    },
                    "Zero-tinker Windows Vulkan CoopMat fastpath (RADV_PERFTEST=coopmat) avoids fragile Windows ROCm drivers".into(),
                    "Linux amdgpu.ppfeaturemask=0xffffffff + MorePowerTool / CoreCtrl memory-clock + undervolt boosts GDDR6 decode +8-12%".into(),
                ],
                advisories: vec![
                    if is_windows {
                        "Windows RDNA 2 tip: prefer RustMesh's Vulkan llama-server backend for plug-and-play speed, or dual-boot Linux with HSA_OVERRIDE_GFX_VERSION=10.3.0 for ROCm.".into()
                    } else {
                        "Linux RDNA 2 tip: HSA_OVERRIDE_GFX_VERSION=10.3.0 is injected automatically so RX 6700/6800/6900 cards run cleanly on ROCm 6/7.".into()
                    },
                ],
            }
        }
        AcceleratorClass::AmdCdna4Gfx950 | AcceleratorClass::AmdCdna3Gfx942 => {
            let is_cdna4 = matches!(class, AcceleratorClass::AmdCdna4Gfx950);
            env_vars.insert("ROCBLAS_USE_HIPBLASLT".into(), "1".into());
            env_vars.insert("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL".into(), "1".into());
            env_vars.insert("VLLM_ROCM_USE_AITER".into(), "1".into());
            env_vars.insert("GPU_MAX_HW_QUEUES".into(), "8".into());
            env_vars.insert("GGML_HIP_MMQ_MFMA".into(), "1".into());
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: if is_cdna4 { "rocm7_aiter_cdna4_fp4".into() } else { "rocm_aiter_cdna3_fp8".into() },
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: "fp8_e5m2".into(),
                recommended_ubatch_tokens: 2048,
                recommended_batch_tokens: 4096,
                max_safe_vram_pct: 94,
                soft_thermal_throttle_c: 85,
                hard_thermal_shed_c: 92,
                supports_native_nvfp4: is_cdna4,
                supports_native_fp8: true,
                supports_unified_memory_zero_copy: false,
                is_mobile_or_tgp_constrained: false,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--ubatch-size".into(),
                    "2048".into(),
                    "--no-mmap".into(),
                ],
                community_speed_hacks: vec![
                    if is_cdna4 {
                        "AMD CDNA 4 (MI350X/MI355X 288 GB HBM3e @ 8 TB/s) native FP4/FP6 MFMA + AITER kernels".into()
                    } else {
                        "AMD CDNA 3 (MI300X/MI325X 192-256 GB HBM3e @ 5.3-6 TB/s) AITER + Composable Kernel FlashAttention".into()
                    },
                    "VLLM_ROCM_USE_AITER=1 + hipBLASLt unlocks data-centre grouped MoE GEMM".into(),
                ],
                advisories: vec![],
            }
        }

        _ => return None,
    };
    Some(pack)
}
