//! NVIDIA Blackwell/Ada/Ampere/CMP/Pascal, Intel Arc Xe, Apple Silicon UMA, and Strata policy helpers.

use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};
use super::*;
use super::profiles_amd::synthesize_amd_tuning;

/// Synthesizes concrete runtime environment variables, VRAM watermarks, thermal caps,
/// matched driver/firmware stacks, physics-based tok/s estimates, and community speed-hack CLI flags.
pub fn synthesize_accelerator_tuning(
    gpu_model: &str,
    total_vram_mib: u64,
    os_family: &str,
) -> AcceleratorTuningPack {
    let class = classify_accelerator(gpu_model, total_vram_mib, os_family);
    let is_windows = os_family.eq_ignore_ascii_case("windows");
    let is_linux = os_family.eq_ignore_ascii_case("linux");
    let verification_status = assess_verification_status(gpu_model, os_family);
    let recommended_driver_firmware = recommend_driver_firmware(class, gpu_model, total_vram_mib, os_family);
    let performance_estimate = estimate_hardware_performance(class, gpu_model, total_vram_mib, os_family);
    let mut env_vars = BTreeMap::new();

    if let Some(amd_pack) = synthesize_amd_tuning(
        class,
        gpu_model,
        total_vram_mib,
        os_family,
        is_windows,
        is_linux,
        verification_status.clone(),
        recommended_driver_firmware.clone(),
        performance_estimate.clone(),
        env_vars.clone(),
    ) {
        return amd_pack;
    }
    match class {
        AcceleratorClass::NvidiaBlackwellSm120 => {
            let low_bw = gpu_model.to_ascii_lowercase();
            let is_mobile_bw = low_bw.contains("laptop")
                || low_bw.contains("mobile")
                || low_bw.contains("max-q")
                || low_bw.contains("notebook");
            env_vars.insert("GGML_CUDA_ENABLE_UNIFIED_MEMORY".into(), "0".into());
            env_vars.insert("GGML_CUDA_GRAPHS".into(), "1".into());
            env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
            env_vars.insert("GGML_CUDA_PEER_MAX_BATCH_SIZE".into(), "128".into());
            env_vars.insert("FLASHINFER_ENABLE_FP4".into(), "1".into());
            env_vars.insert("CUDA_DEVICE_MAX_CONNECTIONS".into(), "8".into());
            if is_mobile_bw {
                env_vars.insert("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into());
            }
            let safe_vram_pct = if is_mobile_bw && is_windows {
                if total_vram_mib <= 9_000 { 78 } else { 82 }
            } else if is_windows {
                86
            } else {
                92
            };
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: "cuda_sm120_nvfp4_flashinfer".into(),
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: if is_mobile_bw && total_vram_mib <= 9_000 {
                    "q4_0".into()
                } else {
                    "q8_0".into()
                },
                recommended_ubatch_tokens: if is_mobile_bw { 512 } else { 1024 },
                recommended_batch_tokens: if is_mobile_bw && total_vram_mib <= 9_000 {
                    512
                } else {
                    2048
                },
                max_safe_vram_pct: safe_vram_pct,
                soft_thermal_throttle_c: if is_mobile_bw { 78 } else { 80 },
                hard_thermal_shed_c: if is_mobile_bw { 84 } else { 86 },
                supports_native_nvfp4: true,
                supports_native_fp8: true,
                supports_unified_memory_zero_copy: false,
                is_mobile_or_tgp_constrained: is_mobile_bw,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    "q8_0".into(),
                    "--cache-type-v".into(),
                    "q8_0".into(),
                    "--ubatch-size".into(),
                    "1024".into(),
                    "--batch-size".into(),
                    "2048".into(),
                    "--spec-type".into(),
                    "ngram-mod,ngram-map-k4v".into(),
                    "--no-mmap".into(),
                ],
                community_speed_hacks: vec![
                    "Blackwell SM120 native NVFP4 (E2M1) Tensor Cores (2x-3.5x vs FP16)".into(),
                    "CUDA Graphs enabled (GGML_CUDA_GRAPHS=1) for zero WDDM kernel-launch jitter".into(),
                    "Hybrid FP8/Q8_0 attention KV + NVFP4/UD-IQ4_XS weights (avoids packed NVFP4 prefill unpack stall)".into(),
                    "GDDR7 1.79 TB/s (RTX 5090) + PCIe 5.0 x16 + FlashAttention-3 / CUTLASS 4.x SM120".into(),
                    "Prefer MXFP4_MOE quants on sparse MoEs (empirically +5-7% decode, +18-24% prefill, -378 MiB VRAM vs UD-Q4_K_M on Blackwell & Ampere); MoE-aware auto-spec disables ngram on ultra-sparse MoEs while keeping +26.5-36.8% peak speedup on dense models".into(),
                ],
                advisories: vec![
                    "Blackwell SM120 is NOT affected by the RTX 20/30/40 half-rate FP16 lock: do NOT run legacy gpu-unlock on RTX 5000.".into(),
                    "Requires CUDA 12.8+ / R580+ driver and SM120-compiled llama.cpp / FlashInfer cubins.".into(),
                ],
            }
        }

        AcceleratorClass::NvidiaAmpereMobile8Gb => {
            env_vars.insert("GGML_CUDA_ENABLE_UNIFIED_MEMORY".into(), "0".into());
            env_vars.insert("GGML_CUDA_GRAPHS".into(), "1".into());
            env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
            env_vars.insert("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into());
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: "cuda_sm86_mobile_8gb_guarded".into(),
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: "q4_0".into(),
                recommended_ubatch_tokens: 512,
                recommended_batch_tokens: 512,
                max_safe_vram_pct: if is_windows { 78 } else { 86 },
                soft_thermal_throttle_c: 78,
                hard_thermal_shed_c: 84,
                supports_native_nvfp4: false,
                supports_native_fp8: false,
                supports_unified_memory_zero_copy: false,
                is_mobile_or_tgp_constrained: true,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    "q4_0".into(),
                    "--cache-type-v".into(),
                    "q4_0".into(),
                    "--batch-size".into(),
                    "512".into(),
                    "--ubatch-size".into(),
                    "512".into(),
                    "--ctx-size".into(),
                    "8192".into(),
                    "--spec-type".into(),
                    "ngram-mod,ngram-map-k4v".into(),
                    "--no-mmap".into(),
                ],
                community_speed_hacks: vec![
                    "8 GB Mobile WDDM Anti-Spill Guard: caps compute buffers (-b 512 -ub 512, saving ~1.5 GB vs -b 4096)".into(),
                    "Q4_0 KV Cache + FlashAttention (-fa on -ctk q4_0 -ctv q4_0) quadruples usable context inside 8 GB GDDR6".into(),
                    "BasinKV Host-Backed NVFP4 KV + MoE hot-expert cache lets 8 GB laptops assist larger MoE models without PCIe cliff".into(),
                    "Optimus dGPU pinning (CUDA_DEVICE_ORDER=PCI_BUS_ID) avoids accidental iGPU fallback".into(),
                    "Dynamic Boost thermal guard (78C soft / 84C hard) preserves P0 boost clocks during long turns".into(),
                    if is_linux {
                        "Linux Ampere SM86 gpu-unlock eligible: unlocks 31.8 -> 63.6 TFLOPS FP16/BF16 prefill (no VBIOS flash)".into()
                    } else {
                        "Dual-boot Linux enables GPL-2.0 gpu-unlock (2x Ampere SM86 Tensor prefill) + eliminates Windows WDDM VRAM overhead".into()
                    },
                ],
                advisories: vec![
                    "Keep local models <= 6.2 GB (4B-9B Q4 class) or use as a pooled RPC/draft helper so Windows WDDM never spills to system RAM.".into(),
                    "Pin --threads to physical performance cores (e.g. 6-8) to prevent hyperthread CUDA sync bubbles.".into(),
                ],
            }
        }

        AcceleratorClass::IntelArcXe => {
            env_vars.insert("ONEAPI_DEVICE_SELECTOR".into(), "level_zero:gpu".into());
            env_vars.insert("ZES_ENABLE_SYSMAN".into(), "1".into());
            env_vars.insert("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS".into(), "1".into());
            env_vars.insert("SYCL_CACHE_PERSISTENT".into(), "1".into());
            env_vars.insert("GGML_SYCL_F16".into(), "1".into());
            let kv = if total_vram_mib >= 12_000 { "q8_0" } else { "q4_0" };
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: "sycl_xmx_or_vulkan_intel_arc".into(),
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
                is_mobile_or_tgp_constrained: total_vram_mib <= 8_400,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    kv.into(),
                    "--cache-type-v".into(),
                    kv.into(),
                    "--threads".into(),
                    "8".into(),
                    "--threads-batch".into(),
                    "16".into(),
                    "--spec-type".into(),
                    "ngram-mod,ngram-map-k4v".into(),
                    "--no-mmap".into(),
                ],
                community_speed_hacks: vec![
                    "Intel Arc Pro Workstation & Desktop (B70 32 GB @ 608 GB/s 367 INT8 TOPS, B65 32 GB @ 608 GB/s 197 INT8 TOPS, B60 24 GB @ 456 GB/s, B580 12 GB, A770 16 GB): SYCL Level-Zero immediate commandlists + XMX matrix acceleration".into(),
                    "Multi-GPU Intel nodes (e.g. 3x Arc Pro B65 = 96 GB) enumerate all discrete cards automatically via xpu-smi / Linux /sys/class/drm / Windows CIM for full aggregate VRAM scheduling".into(),
                    "Strata v0.2.36 SYCL Wave 2 unlocks 7.73x faster Linux Level Zero V2 (83.3 tok/s Compact / 58.6 tok/s at 1M context on Arc Pro B70, 0 spills across 220 kernels), Fast Partial-MTP (DMTP-5+LOOK), DFlash2 (~150 tok/s Q3_K_XL), --batch N multi-chat, and Smart Vision Mode".into(),
                    "Thread isolation hack (--threads 8 --threads-batch 16) prevents CPU oversubscription stalls during GPU decode".into(),
                    "Use SYCL for highest decode TPS & MoE offloading (-n-cpu-moe); switch to Vulkan backend if long-context prefill TTFT bottlenecks".into(),
                    "Prefer Q3_K_XL / Q4_K_S / IQ4_NL / UD-IQ4_XS weights + Q8_0/Q4_0 KV cache (avoids Arc Q8_0 weight kernel regression)".into(),
                ],
                advisories: {
                    let low_gpu = gpu_model.to_ascii_lowercase();
                    let mut adv = vec![
                        "CRITICAL Intel Arc prerequisite: Resizable BAR (ReBAR / Above 4G Decoding) MUST be enabled in BIOS: disabling ReBAR slashes Arc inference throughput by 30-50%!".into(),
                        if is_linux {
                            "Linux Intel Arc tip: use the modern kernel `xe` driver (Linux 6.8+) + matching Intel oneAPI Level-Zero runtime.".into()
                        } else {
                            "Windows Intel Arc tip: keep Arc graphics driver and Intel oneAPI runtime aligned, or use Vulkan llama-server for zero-SDK plug-and-play.".into()
                        },
                    ];
                    if low_gpu.contains("b60") && low_gpu.contains("dual") {
                        adv.push("Arc Pro B60 Dual (2x24 GB) hardware note: requires verified motherboard PCIe x8/x8 bifurcation on every populated slot before multi-card purchase.".into());
                    }
                    adv
                },
            }
        }

        AcceleratorClass::NvidiaAdaSm89 | AcceleratorClass::NvidiaAmpereDesktopSm86 => {
            let is_ada = matches!(class, AcceleratorClass::NvidiaAdaSm89);
            let low = gpu_model.to_ascii_lowercase();
            let is_mobile_ada = low.contains("laptop")
                || low.contains("mobile")
                || low.contains("max-q")
                || low.contains("notebook");
            env_vars.insert("GGML_CUDA_ENABLE_UNIFIED_MEMORY".into(), "0".into());
            env_vars.insert("GGML_CUDA_GRAPHS".into(), "1".into());
            env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
            env_vars.insert("GGML_CUDA_PEER_MAX_BATCH_SIZE".into(), "128".into());
            if is_mobile_ada {
                env_vars.insert("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into());
            }
            let safe_vram_pct = if is_mobile_ada && is_windows {
                if total_vram_mib <= 9_000 { 78 } else { 82 }
            } else if is_windows {
                85
            } else {
                92
            };
            let kv_q = if is_mobile_ada && total_vram_mib <= 9_000 {
                "q4_0"
            } else {
                "q8_0"
            };
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: if has_model_token(&low, "h100")
                    || has_model_token(&low, "h200")
                    || low.contains("gh200")
                    || low.contains("hopper")
                {
                    "cuda_sm90_hopper_fp8_hbm3".into()
                } else if is_ada {
                    "cuda_sm89_ada_fp8_mmq".into()
                } else if has_model_token(&low, "a100") || has_model_token(&low, "a800") {
                    "cuda_sm80_ampere_hbm2e".into()
                } else {
                    "cuda_sm86_ampere_mmq".into()
                },
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: kv_q.into(),
                recommended_ubatch_tokens: 512,
                recommended_batch_tokens: if is_mobile_ada && total_vram_mib <= 9_000 {
                    512
                } else {
                    2048
                },
                max_safe_vram_pct: safe_vram_pct,
                soft_thermal_throttle_c: if is_mobile_ada { 78 } else { 80 },
                hard_thermal_shed_c: if is_mobile_ada { 84 } else { 85 },
                supports_native_nvfp4: false,
                supports_native_fp8: is_ada,
                supports_unified_memory_zero_copy: false,
                is_mobile_or_tgp_constrained: is_mobile_ada,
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
                    "CUDA Graphs (GGML_CUDA_GRAPHS=1) + MMQ (GGML_CUDA_FORCE_MMQ=1) + FlashAttention-2".into(),
                    "Zero-VRAM speculative decoding (ngram-mod,ngram-map-k4v) + auto DFlash2/Sagittarius-A pairing".into(),
                    "BasinKV 512K host-backed NVFP4 KV cache + Betelgeuse bounded MoE expert cache".into(),
                    "ik_llama.cpp Split-Mode Graph tensor parallelism for multi-GPU rigs".into(),
                    "Linux optional external GPL-2.0 gpu-unlock (+25-55% FP16/BF16 prefill) & open-gpu-kernel-modules BAR1 P2P".into(),
                ],
                advisories: vec![],
            }
        }

        AcceleratorClass::NvidiaCmpCompute => {
            let low = gpu_model.to_ascii_lowercase();
            let is_100_210 = low.contains("100-210");
            let is_170hx = low.contains("170hx");
            let is_p102 = low.contains("p102-100") || low.contains("p104-100") || low.contains("p106-100");
            env_vars.insert("GGML_CUDA_ENABLE_UNIFIED_MEMORY".into(), "0".into());
            env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
            env_vars.insert("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into());
            if !is_p102 {
                env_vars.insert("GGML_CUDA_GRAPHS".into(), "1".into());
            }
            let kv = if total_vram_mib >= 15_000 { "q8_0" } else { "q4_0" };
            let mut hacks = vec![
                "Headless NVIDIA CMP compute profile (no video outputs, high bandwidth-per-dollar homelab pool node)".into(),
                "Keep models resident (--no-mmap) to bypass narrow PCIe x1/x4 mining-card cold-load lanes".into(),
            ];
            if is_100_210 {
                hacks.push("CMP 100-210 (Volta GV100 16 GB HBM2): Linux MIT nvdriver unlocks headless compute + v100_hbm_ndiv=82 pushes bandwidth to ~1,041.7 GB/s (+26.8%)".into());
            } else if is_170hx {
                hacks.push("CMP 170HX (Ampere GA100 8 GB HBM2e @ 1,493 GB/s): Linux MIT nvdriver unlocks compute + ga100_hbm_ndiv HBM2e clock tuning".into());
            } else if is_p102 {
                hacks.push("P102-100 (Pascal GP102 10 GB GDDR5X): Linux MIT nvdriver + gddr5x_timing_profile + CUDA 12.x DP4A MMQ".into());
            } else {
                hacks.push("CMP 90HX/70HX/50HX/40HX/30HX: Linux MIT nvdriver unlocks compute + unlock_tensor_fp32_acc=1 + RMDynBar1P2PEnable=1".into());
            }
            let mut advisories = vec![
                "Community Verification Welcome: headless CMP mining cards are profiled from silicon specs & nvdriver documentation and await live multi-node community benchmarks.".into(),
            ];
            if !is_linux {
                advisories.push("Linux strongly recommended for CMP cards: MIT nvdriver (nvidia_rs.ko) unlocks compute cleanly without unsigned Windows INF hacks.".into());
            }
            if is_100_210 || is_p102 {
                advisories.push("Pin CUDA 12.0-12.4 runtime for Volta/Pascal CMP cards (CUDA 13+ dropped sm_61/sm_70).".into());
            }
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: if is_100_210 {
                    "cuda12_nvdriver_volta_cmp100_hbm2".into()
                } else if is_170hx {
                    "cuda_nvdriver_ga100_cmp170hx_hbm2e".into()
                } else if is_p102 {
                    "cuda12_nvdriver_pascal_p102_dp4a".into()
                } else {
                    "cuda_nvdriver_cmp_hx_mmq".into()
                },
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: kv.into(),
                recommended_ubatch_tokens: 512,
                recommended_batch_tokens: if total_vram_mib >= 15_000 { 1024 } else { 512 },
                max_safe_vram_pct: if is_linux { 90 } else { 82 },
                soft_thermal_throttle_c: 80,
                hard_thermal_shed_c: 86,
                supports_native_nvfp4: false,
                supports_native_fp8: false,
                supports_unified_memory_zero_copy: false,
                is_mobile_or_tgp_constrained: total_vram_mib <= 10_500,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    kv.into(),
                    "--cache-type-v".into(),
                    kv.into(),
                    "--no-mmap".into(),
                ],
                community_speed_hacks: hacks,
                advisories,
            }
        }

        AcceleratorClass::AppleSiliconUma => {
            env_vars.insert("GGML_METAL_TENSOR_DISABLE".into(), "0".into());
            env_vars.insert("MLX_METAL_FAST_SYNCH".into(), "1".into());
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: "metal_uma_or_mlx_jaccl".into(),
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: "q8_0".into(),
                recommended_ubatch_tokens: 512,
                recommended_batch_tokens: 1024,
                max_safe_vram_pct: 75,
                soft_thermal_throttle_c: 85,
                hard_thermal_shed_c: 95,
                supports_native_nvfp4: false,
                supports_native_fp8: false,
                supports_unified_memory_zero_copy: true,
                is_mobile_or_tgp_constrained: false,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    "q8_0".into(),
                    "--cache-type-v".into(),
                    "q8_0".into(),
                ],
                community_speed_hacks: vec![
                    "Metal SIMD-group FlashAttention + 75% wired UMA safety guard (128K native context validated on M5 Max 128 GB)".into(),
                    "Strata v0.2.36 unified Metal 4 engine runs all ISTA-DASLab K-quant + S8_K/S4_K builds up to 1M elastic context (demand-zero KV, Fast Partial-MTP k=2, M3 Max 48 GB chunked loader fix) and --batch N multi-chat".into(),
                    "Thunderbolt 5 RDMA JACCL (<50us TP) when paired with M4/M5 Max/Ultra peers".into(),
                ],
                advisories: vec![],
            }
        }

        _ => {
            let low = gpu_model.to_ascii_lowercase();
            let is_p40 = has_model_token(&low, "p40");
            let is_p4_or_p6 = (low.contains("tesla p4") && !is_p40) || low.contains("tesla p6");
            let is_p100 = has_model_token(&low, "p100");
            let is_v100 = has_model_token(&low, "v100");
            let is_gtx1080_family = low.contains("1080") || low.contains("1070") || low.contains("1060") || low.contains("titan x");
            let is_turing_rtx = low.contains("2080") || low.contains("2070") || low.contains("2060") || low.contains("tesla t4");
            let is_turing_gtx16 = low.contains("1660") || low.contains("1650");
            let is_22gb_mod = low.contains("2080") && total_vram_mib >= 20_000;

            let mut hacks = Vec::new();
            let mut advisories = Vec::new();
            let mut kv_q = "q4_0";
            let mut ubatch = 256u32;
            let mut batch = 512u32;
            let mut safe_pct = 80u8;
            let mut backend = "vulkan_or_cpu_repack";

            if matches!(class, AcceleratorClass::NvidiaPascalOrTuring) {
                env_vars.insert("GGML_CUDA_ENABLE_UNIFIED_MEMORY".into(), "0".into());
                env_vars.insert("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into());

                if is_gtx1080_family {
                    // GTX 1080 (8 GB GDDR5X @ 320 GB/s) / GTX 1080 Ti (11 GB @ 484 GB/s): Pascal SM61
                    env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
                    backend = "cuda12_dp4a_mmq_or_vulkan_pascal";
                    kv_q = "q4_0";
                    ubatch = 256;
                    batch = 512;
                    safe_pct = if total_vram_mib <= 8_400 && is_windows { 78 } else { 82 };
                    hacks.push("Pascal SM61 DP4A MMQ forced (GGML_CUDA_FORCE_MMQ=1): bypasses Pascal's crippled 1:64 native FP16 throughput".into());
                    hacks.push("CUDA 12.0-12.4 pinned runtime OR Vulkan backend (Vulkan frequently beats CUDA 1.1x-1.5x on GTX 1080/1080 Ti by skipping legacy driver overhead)".into());
                    hacks.push("ik_llama.cpp DP4A --repack-quants + FlashAttention (-fa on -ctk q4_0 -ctv q4_0) maximizes GDDR5X bandwidth & 16K-32K context fit".into());
                    hacks.push("MoE CPU-RAM cache split (-cmoe / --moe-cache-cpu-share) pushes GTX 1080 Ti MoE decode from ~21 to ~49 tok/s without thrashing".into());
                    advisories.push("CRITICAL Pascal CUDA 13 Cliff: NVIDIA CUDA 13+ dropped sm_61 support: keep CUDA 12.0-12.4 builds or use RustMesh's Vulkan llama-server/rpc-server binary!".into());
                    if total_vram_mib <= 8_400 {
                        advisories.push("GTX 1080 8 GB note: ideal as a dedicated 4B-9B side-worker (small chat, embeddings, draft) or overflow pool node; avoid dragging a fast 24 GB split across slow 1 GbE unless VRAM capacity is strictly required.".into());
                    }
                } else if is_p100 {
                    // Tesla P100 (16 GB HBM2 @ 732 GB/s): SM60 HAS 2x native FP16, NO DP4A!
                    env_vars.insert("GGML_CUDA_FORCE_CUBLAS".into(), "1".into());
                    backend = "cuda12_sm60_hbm2_fp16";
                    kv_q = "q8_0";
                    ubatch = 512;
                    batch = 1024;
                    safe_pct = 88;
                    hacks.push("Tesla P100 SM60 HBM2 (732 GB/s): uses native 2x FP16 cuBLAS (SM60 lacks DP4A: do NOT force DP4A MMQ!)".into());
                    hacks.push("CUDA 12.x toolkit pin required (CUDA 13+ dropped Pascal sm_60)".into());
                } else if is_p40 {
                    env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
                    backend = "ik_llama_dp4a_or_cuda12";
                    kv_q = "q4_0";
                    ubatch = 256;
                    batch = 512;
                    safe_pct = 88;
                    hacks.push("Pascal SM61 DP4A MMQ forced (GGML_CUDA_FORCE_MMQ=1) + Q4_0 KV + conservative 512/256 batching (24 GB budget capacity peer)".into());
                    hacks.push("Stock R580 driver + pinned CUDA 12.0-12.4 sm_61 build (or Strata v0.2.36 4x DP4A Pascal prefill / Vulkan fallback); disable ECC via `nvidia-smi -e 0` + reboot to reclaim ~1.5 GiB (22.5 -> 24 GiB)".into());
                    if is_linux {
                        advisories.push("Tesla P40 Linux note: stay on stock R580 NVIDIA driver for production; Dec 2026 dual-P40 nvdriver reports measured ~7 tok/s vs ~43 tok/s stock due to open P40 memory-clock issue #1186.".into());
                    }
                    advisories.push("CUDA 12.x pin required: CUDA 13+ dropped Pascal sm_61 (RustMesh auto-updater blocks CUDA 13 on P40). Prefer independent local-serve peer mode if Hub upgrades to newer builds.".into());
                    advisories.push("Passive datacenter shroud check: P40 aftermarket blower fans do not report RPM to NVML; verify cooling duct airflow and keep RustMesh thermal latch active.".into());
                } else if is_p4_or_p6 {
                    env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
                    backend = "cuda12_sm61_pascal_dp4a_mmq";
                    kv_q = "q4_0";
                    ubatch = 256;
                    batch = 512;
                    safe_pct = 86;
                    hacks.push("Pascal SM61 (Tesla P4/P6 GP104) DP4A MMQ forced (GGML_CUDA_FORCE_MMQ=1) + Q4_0 KV + 512/256 batching".into());
                    hacks.push("75 W low-profile datacenter card: disable ECC (`nvidia-smi -e 0` + reboot) if host allows to reclaim ~512 MiB VRAM".into());
                    advisories.push("CUDA 12.x pin required: CUDA 13+ dropped Pascal sm_61 (RustMesh auto-updater blocks CUDA 13 on Tesla P4/P6).".into());
                } else if is_v100 {
                    backend = "cuda12_sm70_volta_fp16_tensor";
                    kv_q = "q8_0";
                    ubatch = 512;
                    batch = 2048;
                    safe_pct = 88;
                    hacks.push("Volta SM70 FP16 Tensor Cores (900 GB/s HBM2; avoid BF16 fallback; Strata v0.2.36 FP16 Tensor prefill + DMTP-5 reaches 125.1 tok/s on 95B MoE) + CUDA 12.x pin".into());
                    if is_linux {
                        hacks.push("Linux optional nvdriver / v100-llm-kit HBM2 1107 MHz V100S clock unlock (+26% BW) + NVLink P2P".into());
                        hacks.push("Recommended systemd deadman-timer auto-rollback guard for remote Linux GPU nodes".into());
                    }
                } else if is_turing_rtx {
                    env_vars.insert("GGML_CUDA_GRAPHS".into(), "1".into());
                    env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
                    backend = "cuda_sm75_turing_tensor_mmq";
                    kv_q = if is_22gb_mod || total_vram_mib >= 15_000 { "q8_0" } else { "q4_0" };
                    ubatch = 512;
                    batch = 1024;
                    safe_pct = if is_22gb_mod { 88 } else if is_windows { 82 } else { 88 };
                    hacks.push("Turing SM75 Tensor Cores + GGML_CUDA_GRAPHS=1 + DFlash2-compatible (Compute >= 7.5)".into());
                    if is_22gb_mod {
                        hacks.push("22 GB VRAM-modded RTX 2080 Ti detected (616 GB/s GDDR6): enables full 24B-35B Q4 models at Q8_0 KV!".into());
                    }
                    if is_linux && !low.contains("t4") {
                        hacks.push("Linux optional GPL-2.0 gpu-unlock eligible for RTX 20-series Turing FP16 Tensor Cores".into());
                    }
                } else if is_turing_gtx16 {
                    env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
                    backend = "cuda_sm75_gtx16_mmq_no_tensor";
                    kv_q = "q4_0";
                    safe_pct = if is_windows { 78 } else { 84 };
                    hacks.push("GTX 16-series (no Tensor Cores): GGML_CUDA_FORCE_MMQ=1 + Q4_0 KV + -b 512 -ub 256 anti-spill guard".into());
                } else {
                    env_vars.insert("GGML_CUDA_FORCE_MMQ".into(), "1".into());
                    backend = "ik_llama_dp4a_or_cuda12";
                    hacks.push("ik_llama.cpp DP4A --repack-quants + Q4_0 KV compression".into());
                }
            } else {
                hacks.push("Portable Vulkan CoopMat / ik_llama.cpp repacked CPU+GPU fallback + Q4_0 KV compression".into());
            }
            AcceleratorTuningPack {
                class,
                gpu_model: gpu_model.into(),
                os_family: os_family.into(),
                verification_status,
                recommended_backend: backend.into(),
                recommended_driver_firmware,
                performance_estimate,
                recommended_kv_quant: kv_q.into(),
                recommended_ubatch_tokens: ubatch,
                recommended_batch_tokens: batch,
                max_safe_vram_pct: safe_pct,
                soft_thermal_throttle_c: 80,
                hard_thermal_shed_c: 86,
                supports_native_nvfp4: false,
                supports_native_fp8: false,
                supports_unified_memory_zero_copy: false,
                is_mobile_or_tgp_constrained: total_vram_mib <= 8_400,
                env_vars,
                recommended_llama_flags: vec![
                    "-fa".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    kv_q.into(),
                    "--cache-type-v".into(),
                    kv_q.into(),
                    "--batch-size".into(),
                    batch.to_string(),
                    "--ubatch-size".into(),
                    ubatch.to_string(),
                    "--no-mmap".into(),
                ],
                community_speed_hacks: hacks,
                advisories,
            }
        }
    }
}

/// Returns whether OS-aware dynamic KV growth (`--kv-grow`) should be enabled for AMD Strata
/// workloads (Strata v0.2.35 policy):
/// - **Windows AMD**: enabled (`R9700` 4-chat jumps `66-67` -> `104-108 tok/s`; `890M` `+6-12%` writing).
/// - **Linux AMD**: disabled (keeps upfront KV allocation; `RX 7900 XT` faulted in 5/30 starts with `--kv-grow`).
pub fn should_enable_amd_kv_grow(class: AcceleratorClass, os_family: &str) -> bool {
    let is_windows = os_family.eq_ignore_ascii_case("windows");
    let is_amd = matches!(
        class,
        AcceleratorClass::AmdRdna4Gfx12
            | AcceleratorClass::AmdStrixHaloUmaGfx1151
            | AcceleratorClass::AmdStrixPointUmaGfx1150
            | AcceleratorClass::AmdRdna3Gfx11
            | AcceleratorClass::AmdRdna2Gfx1030
            | AcceleratorClass::AmdCdna4Gfx950
            | AcceleratorClass::AmdCdna3Gfx942
            | AcceleratorClass::AmdLegacyRocmOrVulkan
    );
    is_amd && is_windows
}

/// Returns the Windows display-VRAM headroom policy in MiB (Strata v0.2.35):
/// - Headless (`!display_active`): `128 MiB`.
/// - Active Windows display (including `>= 28 GB` / `>= 28,672 MiB` cards such as R9700 32 GB,
///   RTX 5090 32 GB, and RTX PRO 4500 32 GB): `1,280 MiB` (down from legacy `2,560 MiB`,
///   reclaiming `1,280 MiB` for extra MoE expert slots).
/// - Active Linux/macOS display: `512 MiB`.
pub fn windows_display_headroom_mib(
    os_family: &str,
    display_active: bool,
    _total_vram_mib: u64,
) -> u64 {
    if !display_active {
        128
    } else if os_family.eq_ignore_ascii_case("windows") {
        1_280
    } else {
        512
    }
}

/// Computes display-VRAM headroom reclamation for MoE expert caches, OS-aware AMD `--kv-grow`,
/// and vendor-gated Looped-Transformer (`Loop (2 steps)`) eligibility (Strata v0.2.35 policy).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadlessMoECacheBudget {
    pub display_headroom_mib: u64,
    pub reclaimed_for_experts_mib: u64,
    pub est_extra_expert_slots: u32,
    pub supports_looped_transformers: bool,
    pub supports_strata_loop_2_steps: bool,
    pub supports_non_strata_gguf_loop: bool,
    pub looped_transformers_note: String,
    pub enable_kv_grow: bool,
    pub kv_grow_note: String,
}

pub fn compute_headless_moe_and_loop_policy(
    class: AcceleratorClass,
    os_family: &str,
    display_active: bool,
) -> HeadlessMoECacheBudget {
    compute_headless_moe_and_loop_policy_for_vram(class, os_family, display_active, 16_384)
}

pub fn compute_headless_moe_and_loop_policy_for_vram(
    class: AcceleratorClass,
    os_family: &str,
    display_active: bool,
    total_vram_mib: u64,
) -> HeadlessMoECacheBudget {
    let is_windows = os_family.eq_ignore_ascii_case("windows");
    let is_linux = os_family.eq_ignore_ascii_case("linux");
    let is_high_vram_28gb_plus = total_vram_mib >= 28_672;
    let display_headroom_mib =
        windows_display_headroom_mib(os_family, display_active, total_vram_mib);
    // Strata v0.2.35: on Windows >= 28 GB cards (R9700 32 GB, RTX 5090 32 GB, RTX PRO 4500 32 GB),
    // reserving 1,280 MiB instead of legacy 2,560 MiB reclaims 1,280 MiB even with display active.
    let reclaimed_for_experts_mib = if !display_active && is_windows {
        1_280u64.saturating_sub(display_headroom_mib)
    } else if !display_active {
        512u64.saturating_sub(display_headroom_mib)
    } else if is_windows && is_high_vram_28gb_plus {
        2_560u64.saturating_sub(display_headroom_mib)
    } else {
        0
    };
    // ~2.5 MiB average quantized expert slot footprint (matches ~512 slots per 1,280 MiB reclaimed)
    let est_extra_expert_slots = ((reclaimed_for_experts_mib as f64) / 2.5).round() as u32;

    let (
        supports_looped_transformers,
        supports_strata_loop_2_steps,
        supports_non_strata_gguf_loop,
        looped_transformers_note,
    ) = match class {
        AcceleratorClass::NvidiaBlackwellSm120
        | AcceleratorClass::NvidiaAdaSm89
        | AcceleratorClass::NvidiaAmpereDesktopSm86
        | AcceleratorClass::NvidiaAmpereMobile8Gb
        | AcceleratorClass::AppleSiliconUma => (
            true,
            true,
            true,
            "CUDA sm_80+ / Apple Silicon Metal supports Looped-Transformer (Loop 2 steps) test-time compute on both .strata and GGUF tiers."
                .to_string(),
        ),
        AcceleratorClass::AmdRdna4Gfx12
        | AcceleratorClass::AmdStrixHaloUmaGfx1151
        | AcceleratorClass::AmdStrixPointUmaGfx1150
        | AcceleratorClass::AmdRdna3Gfx11
        | AcceleratorClass::AmdRdna2Gfx1030 => (
            true,
            true,
            false,
            "Strata v0.2.35 restores Loop (2 steps) on AMD RDNA 2/3/3.5/4 .strata tiers (x2.12 prompts and +24-52% long-context writing on Strix Halo); non-.strata GGUF looped transformers remain disabled on AMD."
                .to_string(),
        ),
        AcceleratorClass::AmdCdna4Gfx950
        | AcceleratorClass::AmdCdna3Gfx942
        | AcceleratorClass::AmdLegacyRocmOrVulkan => (
            false,
            false,
            false,
            "Disabled on AMD CDNA/legacy until native Looped-Transformer kernels are verified."
                .to_string(),
        ),
        _ => (
            false,
            false,
            false,
            "Disabled on this accelerator class until native Looped-Transformer kernels are verified."
                .to_string(),
        ),
    };

    let enable_kv_grow = should_enable_amd_kv_grow(class, os_family);
    let is_amd = matches!(
        class,
        AcceleratorClass::AmdRdna4Gfx12
            | AcceleratorClass::AmdStrixHaloUmaGfx1151
            | AcceleratorClass::AmdStrixPointUmaGfx1150
            | AcceleratorClass::AmdRdna3Gfx11
            | AcceleratorClass::AmdRdna2Gfx1030
            | AcceleratorClass::AmdCdna4Gfx950
            | AcceleratorClass::AmdCdna3Gfx942
            | AcceleratorClass::AmdLegacyRocmOrVulkan
    );
    let kv_grow_note = if enable_kv_grow {
        "Windows AMD: --kv-grow enabled (Strata v0.2.35: R9700 4-chat 66-67 -> 104-108 tok/s; Radeon 890M +6-12% writing)."
            .to_string()
    } else if is_amd && is_linux {
        "Linux AMD: upfront KV allocation kept (--kv-grow disabled because RX 7900 XT faulted in 5/30 starts on Linux)."
            .to_string()
    } else {
        "Upfront KV allocation (default for non-AMD accelerators).".to_string()
    };

    HeadlessMoECacheBudget {
        display_headroom_mib,
        reclaimed_for_experts_mib,
        est_extra_expert_slots,
        supports_looped_transformers,
        supports_strata_loop_2_steps,
        supports_non_strata_gguf_loop,
        looped_transformers_note,
        enable_kv_grow,
        kv_grow_note,
    }
}
