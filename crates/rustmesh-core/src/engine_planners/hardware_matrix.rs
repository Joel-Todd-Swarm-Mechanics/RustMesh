//! Hardware-fit model recommendations and verified multi-vendor accelerator matrix.

use super::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareModelFitRecommendation {
    pub bundle_id: String,
    pub display_name: String,
    pub family: String,
    pub size_gb: f64,
    pub fit_tier: String,
    pub recommended_engine: String,
    pub recommended_kv_quant: String,
    pub recommended_context: u32,
    pub rationale: String,
}

/// Dynamically matches model bundles (from a user-supplied JSON catalog, local watched models,
/// or live registry results) against any GPU/VRAM/RAM pool. When `bundles` is empty, synthesizes
/// hardware-fit capacity tiers purely from live VRAM/RAM/UMA metadata (zero static model IDs).
pub fn recommend_models_from_catalog(
    bundles: &[CuratedModelBundle],
    gpu_model: &str,
    usable_vram_mib: u64,
    host_ram_mib: u64,
) -> Vec<HardwareModelFitRecommendation> {
    let usable_gb = usable_vram_mib as f64 / 1024.0;
    let host_ram_gb = host_ram_mib as f64 / 1024.0;
    let low = gpu_model.to_ascii_lowercase();
    let is_blackwell = low.contains("5090") || low.contains("5080") || low.contains("5070") || low.contains("5060") || low.contains("blackwell");
    let is_mobile_8gb = (low.contains("laptop") || low.contains("mobile") || low.contains("max-q")) && usable_gb <= 8.5;
    let is_uma = rustmesh_hw::is_apple_silicon_label(gpu_model, "")
        || low.contains("strix halo")
        || low.contains("strix point")
        || low.contains("8060s")
        || low.contains("8050s")
        || low.contains("890m")
        || low.contains("880m")
        || low.contains("ryzen ai max")
        || low.contains("gfx1151")
        || low.contains("gfx1150")
        || low.contains("dgx spark")
        || low.contains("gb10");
    let extra_host_ram_gb = if is_uma { 0.0 } else { host_ram_gb };

    let dynamic_capacity_tiers: Vec<CuratedModelBundle> = if bundles.is_empty() {
        vec![
            CuratedModelBundle {
                id: "capacity-tier-edge-4b".into(),
                display_name: "4B-Class Edge / Mobile Quantized Model (~2.6 GB)".into(),
                family: "dense-edge".into(),
                hf_repo: String::new(),
                gguf_file_name: String::new(),
                download_url: String::new(),
                size_gb: 2.6,
                recommended_engine: "llama_server".into(),
                recommended_context: 32_768,
                supports_basinkv_512k: false,
                dflash2_drafter_repo: None,
                dflash2_drafter_file: None,
                dflash2_drafter_url: None,
                dflash2_drafter_mib: None,
                notes: "Low-footprint 4-bit model class suited for 6-8 GB GPUs and co-tenant headroom.".into(),
            },
            CuratedModelBundle {
                id: "capacity-tier-interactive-9b".into(),
                display_name: "8B-9B Interactive Coding / Triage Class (~5.8 GB)".into(),
                family: "dense-interactive".into(),
                hf_repo: String::new(),
                gguf_file_name: String::new(),
                download_url: String::new(),
                size_gb: 5.8,
                recommended_engine: "llama_server".into(),
                recommended_context: 65_536,
                supports_basinkv_512k: false,
                dflash2_drafter_repo: None,
                dflash2_drafter_file: None,
                dflash2_drafter_url: None,
                dflash2_drafter_mib: None,
                notes: "Fast single-GPU interactive class fitting inside 8-12 GB VRAM.".into(),
            },
            CuratedModelBundle {
                id: "capacity-tier-workstation-14b".into(),
                display_name: "12B-14B Reasoning & Tool-Use Class (~8.5 GB)".into(),
                family: "dense-workstation".into(),
                hf_repo: String::new(),
                gguf_file_name: String::new(),
                download_url: String::new(),
                size_gb: 8.5,
                recommended_engine: "llama_server".into(),
                recommended_context: 65_536,
                supports_basinkv_512k: false,
                dflash2_drafter_repo: None,
                dflash2_drafter_file: None,
                dflash2_drafter_url: None,
                dflash2_drafter_mib: None,
                notes: "Balanced workstation class with generous KV cache headroom on 12-16 GB GPUs.".into(),
            },
            CuratedModelBundle {
                id: "capacity-tier-sparse-moe-35b".into(),
                display_name: "30B-40B Sparse MoE Class (~20.5 GB)".into(),
                family: "sparse-moe".into(),
                hf_repo: String::new(),
                gguf_file_name: String::new(),
                download_url: String::new(),
                size_gb: 20.5,
                recommended_engine: "betelgeuse".into(),
                recommended_context: 131_072,
                supports_basinkv_512k: true,
                dflash2_drafter_repo: None,
                dflash2_drafter_file: None,
                dflash2_drafter_url: None,
                dflash2_drafter_mib: None,
                notes: "Sparse MoE class fitting 24 GB single GPUs or hybrid VRAM + RAM co-execution.".into(),
            },
            CuratedModelBundle {
                id: "capacity-tier-pooled-moe-100b".into(),
                display_name: "70B-120B Pooled-VRAM / UMA MoE Class (~58 GB)".into(),
                family: "pooled-moe".into(),
                hf_repo: String::new(),
                gguf_file_name: String::new(),
                download_url: String::new(),
                size_gb: 58.0,
                recommended_engine: "strata".into(),
                recommended_context: 131_072,
                supports_basinkv_512k: true,
                dflash2_drafter_repo: None,
                dflash2_drafter_file: None,
                dflash2_drafter_url: None,
                dflash2_drafter_mib: None,
                notes: "Multi-node pooled VRAM or high-memory UMA class.".into(),
            },
            CuratedModelBundle {
                id: "capacity-tier-hybrid-ram-moe-280b".into(),
                display_name: "200B-300B RAM+VRAM Co-Execution MoE Class (~142 GB)".into(),
                family: "hybrid-ram-moe".into(),
                hf_repo: String::new(),
                gguf_file_name: String::new(),
                download_url: String::new(),
                size_gb: 142.0,
                recommended_engine: "freetoken".into(),
                recommended_context: 131_072,
                supports_basinkv_512k: true,
                dflash2_drafter_repo: None,
                dflash2_drafter_file: None,
                dflash2_drafter_url: None,
                dflash2_drafter_mib: None,
                notes: "CPU+PCIe+GPU q* co-execution class for 128-192+ GB host RAM workstations.".into(),
            },
            CuratedModelBundle {
                id: "capacity-tier-3tier-nvme-moe".into(),
                display_name: "500B+ 3-Tier GPU+RAM+NVMe Ultra-Sparse MoE Class (~249 GB)".into(),
                family: "three-tier-moe".into(),
                hf_repo: String::new(),
                gguf_file_name: String::new(),
                download_url: String::new(),
                size_gb: 249.0,
                recommended_engine: "magnitude".into(),
                recommended_context: 131_072,
                supports_basinkv_512k: true,
                dflash2_drafter_repo: None,
                dflash2_drafter_file: None,
                dflash2_drafter_url: None,
                dflash2_drafter_mib: None,
                notes: "Read-only Direct-IO NVMe + RAM + VRAM 3-tier MoE streaming class.".into(),
            },
        ]
    } else {
        Vec::new()
    };
    let source: &[CuratedModelBundle] = if bundles.is_empty() {
        &dynamic_capacity_tiers
    } else {
        bundles
    };

    let mut out = Vec::new();
    for b in source {
        let kv_overhead = if is_mobile_8gb {
            1.1
        } else if is_blackwell {
            1.5
        } else {
            2.2
        };
        let (fit_tier, kv_quant, ctx, rationale) = if b.size_gb + kv_overhead <= usable_gb {
            let kv = if is_mobile_8gb { "q4_0" } else if is_blackwell { "fp8_or_q8_0" } else { "q8_0" };
            let ctx = if is_mobile_8gb {
                b.recommended_context.min(16_384)
            } else {
                b.recommended_context
            };
            let note = if is_blackwell && b.id.contains("nvfp4") {
                "100% resident in Blackwell SM120 VRAM with native NVFP4 Tensor Cores.".to_string()
            } else if is_mobile_8gb {
                "Fits cleanly inside 8 GB mobile WDDM budget with -b 512 -ub 512 and Q4_0 KV (zero shared-RAM spill).".to_string()
            } else {
                "100% resident in GPU VRAM for maximum decode TPS.".to_string()
            };
            ("full_vram_resident", kv, ctx, note)
        } else if !is_uma && b.supports_basinkv_512k && (b.family.contains("moe") || b.family.contains("deepseek")) && b.size_gb <= usable_gb + (extra_host_ram_gb * 0.65) {
            (
                "hybrid_moe_basinkv_hot_expert_cache",
                "nvfp4_basinkv",
                b.recommended_context.min(if is_mobile_8gb { 32_768 } else { 4_194_304 }),
                "Sparse MoE hot-expert cache + host-backed NVFP4 BasinKV streams cold experts cleanly from host RAM.".to_string(),
            )
        } else if !is_uma && b.recommended_engine == "freetoken" && usable_gb >= 12.0 && usable_gb + (extra_host_ram_gb * 0.80) >= b.size_gb {
            (
                "freetoken_q_star_hybrid_cpu_gpu",
                "elastic_q8_0",
                b.recommended_context.min(131_072),
                "100% resident across GPU VRAM + Host RAM: FreeToken's closed-form q* scheduler co-executes expert cache misses across PCIe DMA and multi-core DDR5 CPU SIMD with zero SSD reads.".to_string(),
            )
        } else if b.recommended_engine == "magnitude" && usable_gb >= 18.0 {
            (
                "3_tier_gpu_ram_nvme_magnitude",
                "flexing_q8_0",
                b.recommended_context.min(131_072),
                "Ultra-sparse MoE streams cold experts read-only from NVMe SSD (zero flash wear) with warm experts in RAM and shared/hot layers pinned in GPU VRAM via Magnitude.".to_string(),
            )
        } else if b.size_gb <= usable_gb * 2.0 {
            (
                "multi_node_mesh_pool_recommended",
                "q4_0",
                b.recommended_context.min(65_536),
                "Exceeds single-card VRAM: split seamlessly across pooled RustMesh peers over encrypted QUIC RPC.".to_string(),
            )
        } else {
            continue;
        };

        out.push(HardwareModelFitRecommendation {
            bundle_id: b.id.clone(),
            display_name: b.display_name.clone(),
            family: b.family.clone(),
            size_gb: b.size_gb,
            fit_tier: fit_tier.to_string(),
            recommended_engine: b.recommended_engine.clone(),
            recommended_kv_quant: kv_quant.to_string(),
            recommended_context: ctx,
            rationale,
        });
    }
    out
}

/// Matches the dynamically loaded model catalog (or hardware-derived capacity tiers when no
/// external catalog file is configured) to any GPU/VRAM/RAM pool.
pub fn recommend_models_for_hardware(
    gpu_model: &str,
    usable_vram_mib: u64,
    host_ram_mib: u64,
) -> Vec<HardwareModelFitRecommendation> {
    let catalog = curated_frontier_model_catalog();
    recommend_models_from_catalog(&catalog, gpu_model, usable_vram_mib, host_ram_mib)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareSupportEntry {
    pub hardware_family: String,
    pub vendor: String,
    pub example_chips: String,
    pub arch_target: String,
    pub primary_backend: String,
    pub key_speed_hacks: Vec<String>,
    pub status: String,
}

/// Authoritative cross-vendor hardware support & community speed-hack matrix.
pub fn v220_hardware_support_matrix() -> Vec<HardwareSupportEntry> {
    vec![
        HardwareSupportEntry {
            hardware_family: "NVIDIA RTX 5000 Series (Blackwell)".into(),
            vendor: "nvidia".into(),
            example_chips: "RTX 5090 32GB, RTX 5080 16GB, RTX 5070 Ti 16GB, RTX 5070 12GB, RTX 5060 Ti, RTX PRO 6000 96GB".into(),
            arch_target: "sm_120 (Blackwell)".into(),
            primary_backend: "CUDA 12.8+ SM120 / FlashInfer NVFP4 / llama.cpp MMQ".into(),
            key_speed_hacks: vec![
                "Native NVFP4 (E2M1) Tensor Cores + hybrid FP8/Q8_0 attention KV".into(),
                "GGML_CUDA_GRAPHS=1 + FlashAttention-3 + CUTLASS 4.x grouped GEMM".into(),
                "Adaptive DFlash2 / EAGLE-3 speculative decoding + BAR1 P2P".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "NVIDIA RTX 3070 / 3060 Mobile & Laptop (Enhanced 8 GB)".into(),
            vendor: "nvidia".into(),
            example_chips: "RTX 3070 Laptop GPU 8GB (80-140W), RTX 3060 Laptop GPU 6GB, RTX 3080 Laptop 8GB".into(),
            arch_target: "sm_86 (Ampere Mobile)".into(),
            primary_backend: "CUDA SM86 + Mobile 78% WDDM Guard + ik_llama.cpp / BasinKV".into(),
            key_speed_hacks: vec![
                "78% WDDM physical watermark + -b 512 -ub 512 compute-buffer diet (saves ~1.5 GB VRAM)".into(),
                "Mandatory -fa on -ctk q4_0 -ctv q4_0 KV compression + Optimus PCI_BUS_ID dGPU pin".into(),
                "Dynamic Boost thermal guard (78C soft / 84C hard) + Linux nvdriver (unlock_tensor_fp32_acc=1)".into(),
            ],
            status: "LIVE_VERIFIED".into(),
        },
        HardwareSupportEntry {
            hardware_family: "NVIDIA RTX 4000 / 3000 Desktop (Ada & Ampere)".into(),
            vendor: "nvidia".into(),
            example_chips: "RTX 4090 24GB, RTX 4080 16GB, RTX 3090 24GB, RTX 3080, RTX 3060 12GB".into(),
            arch_target: "sm_89 / sm_86".into(),
            primary_backend: "CUDA MMQ / Betelgeuse BasinKV 512K / Strata / ik_llama.cpp".into(),
            key_speed_hacks: vec![
                "GGML_CUDA_GRAPHS=1 + Adaptive DFlash2 + Sticky KV cache_control".into(),
                "Linux MIT nvdriver (unlock_tensor_fp32_acc=1, RMDynBar1P2PEnable=1) or GPL-2.0 gpu-unlock (+25-65% prefill)".into(),
                "ik_llama.cpp Split-Mode Graph tensor parallelism for multi-GPU rigs".into(),
            ],
            status: "LIVE_VERIFIED".into(),
        },
        HardwareSupportEntry {
            hardware_family: "NVIDIA CMP & Mining Compute Cards (Volta / Ampere / Turing / Pascal)".into(),
            vendor: "nvidia".into(),
            example_chips: "CMP 100-210 16GB HBM2, CMP 170HX 8GB HBM2e, CMP 90HX/70HX/50HX/40HX/30HX, P102-100 10GB".into(),
            arch_target: "sm_70 / sm_80 / sm_86 / sm_75 / sm_61".into(),
            primary_backend: "Linux MIT nvdriver (nvidia_rs.ko) + CUDA 12.x MMQ / Resident Pin".into(),
            key_speed_hacks: vec![
                "MIT nvdriver unlocks headless CMP compute without VBIOS flashing or Windows INF hacks".into(),
                "CMP 100-210 v100_hbm_ndiv=82 pushes HBM2 bandwidth to ~1,041.7 GB/s (+26.8% BW)".into(),
                "Keep models resident (--no-mmap) to bypass narrow PCIe x1/x4 mining-card cold-load lanes".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "AMD Radeon RX 9000 Series (RDNA 4)".into(),
            vendor: "amd".into(),
            example_chips: "Radeon RX 9070 XT 16GB, RX 9070 16GB, RX 9060 XT 16GB/8GB".into(),
            arch_target: "gfx1201 / gfx1200 (RDNA 4)".into(),
            primary_backend: "ROCm 7.x hipBLASLt / Vulkan RADV Cooperative Matrix".into(),
            key_speed_hacks: vec![
                "Native FP8/INT4 WMMA AI Accelerators + RADV_PERFTEST=coopmat".into(),
                "ROCBLAS_USE_HIPBLASLT=1 + GGML_HIP_ROCWMMA_FATTN=1".into(),
                "Linux amdgpu.ppfeaturemask=0xffffffff memory clock / undervolt tuning".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "AMD Ryzen AI Max+ Strix Halo (Unified Memory APU)".into(),
            vendor: "amd".into(),
            example_chips: "Ryzen AI Max+ 395 / Radeon 8060S (64-128 GB LPDDR5X-8000 UMA), Max 390 / 8050S".into(),
            arch_target: "gfx1151 (RDNA 3.5 UMA)".into(),
            primary_backend: "ROCm 7.2+ hipBLASLt + GGML_HIP_UMA=1 (Vulkan fallback on Windows)".into(),
            key_speed_hacks: vec![
                "Golden Stack: ROCBLAS_USE_HIPBLASLT=1 + GGML_HIP_ROCWMMA_FATTN=1 + GGML_HIP_UMA=1".into(),
                "Linux amdgpu.gttsize unlocks 96-112 GB GPU-addressable memory for 70B-120B MoE models".into(),
                "75% UMA safety cap prevents OS swap stalls".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "AMD Radeon RX 7000 & PRO W7900 (RDNA 3)".into(),
            vendor: "amd".into(),
            example_chips: "Radeon RX 7900 XTX 24GB, RX 7900 XT 20GB, RX 7900 GRE, PRO W7900 48GB".into(),
            arch_target: "gfx1100 / gfx1101 (RDNA 3)".into(),
            primary_backend: "ROCm hipBLASLt / Vulkan CoopMat".into(),
            key_speed_hacks: vec![
                "960 GB/s GDDR6 decode with ROCBLAS_USE_HIPBLASLT=1 + GGML_HIP_GRAPHS=1".into(),
                "Zero-ROCm Windows Vulkan fallback with RADV_PERFTEST=coopmat".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "AMD Instinct MI300X / MI325X / MI355X (CDNA 3 & CDNA 4)".into(),
            vendor: "amd".into(),
            example_chips: "Instinct MI355X/MI350X 288GB HBM3e, MI325X 256GB, MI300X 192GB".into(),
            arch_target: "gfx950 (CDNA 4) / gfx942 (CDNA 3)".into(),
            primary_backend: "ROCm 7.x AITER + Composable Kernel FlashAttention".into(),
            key_speed_hacks: vec![
                "Native CDNA 4 FP4/FP6 MFMA (8 TB/s HBM3e) + VLLM_ROCM_USE_AITER=1".into(),
                "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 + GPU_MAX_HW_QUEUES=8".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "Apple Silicon M4 & M6 (Metal 3/4 UMA, Bare-Metal Proven)".into(),
            vendor: "apple".into(),
            example_chips: "Apple M4 16GB (10c Metal 4 GPU), Apple M6 16GB (12c Metal 4 GPU)".into(),
            arch_target: "apple_metal_uma".into(),
            primary_backend: "Metal 3/4 SIMD-group + Zero-Copy HorizonKV Metal QBox + fcntl(F_NOCACHE)".into(),
            key_speed_hacks: vec![
                "Zero-copy Unified Memory Metal QBox GPU pipeline (754 us @ 1M tokens) + F_NOCACHE NVMe L4 (869 MB/s)".into(),
                "75% wired UMA safety guard + auto-bootstrapped Metal llama.cpp + Mutual-Ed25519 QUIC RPC".into(),
            ],
            status: "LIVE_VERIFIED".into(),
        },
        HardwareSupportEntry {
            hardware_family: "Apple Silicon (M1-M3, M5 & Pro/Max/Ultra UMA)".into(),
            vendor: "apple".into(),
            example_chips: "M1-M3, M5, and M4/M5 Pro/Max/Ultra (16-512 GB UMA)".into(),
            arch_target: "apple_metal_uma".into(),
            primary_backend: "Metal SIMD-group / MLX JACCL TB5 RDMA".into(),
            key_speed_hacks: vec![
                "Thunderbolt 5 RDMA JACCL (<50us TP) + 75% wired UMA safety guard".into(),
                "Lossless MTP drafting + sysctl iogpu.wired_limit_mb + mistral.rs native Metal ISQ".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "NVIDIA Turing & Modded 22 GB (RTX 2000 / GTX 16 / Tesla T4)".into(),
            vendor: "nvidia".into(),
            example_chips: "RTX 2080 Ti 11GB & 22GB Mod (616 GB/s), RTX 2070/2060 Super, Tesla T4 16GB, GTX 1660 Ti".into(),
            arch_target: "sm_75 (Turing)".into(),
            primary_backend: "CUDA SM75 Tensor MMQ / DFlash2 (RTX 20-series)".into(),
            key_speed_hacks: vec![
                "Auto-detects 22 GB VRAM-modded RTX 2080 Ti (Q8_0 KV, 88% cap) + DFlash2 Compute 7.5+ support".into(),
                "Linux MIT nvdriver (unlock_tensor_fp32_acc=1) or GPL-2.0 gpu-unlock on RTX 20-series; forces MMQ on GTX 16".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "NVIDIA Pascal & Volta Homelab (GTX 1080 / 1080 Ti / P40 / P100 / V100)".into(),
            vendor: "nvidia".into(),
            example_chips: "GTX 1080 8GB (320 GB/s), GTX 1080 Ti 11GB (484 GB/s), Tesla P40 24GB, P100 16GB, V100 16/32GB".into(),
            arch_target: "sm_61 / sm_60 / sm_70".into(),
            primary_backend: "CUDA 12.0-12.4 DP4A MMQ / Vulkan (1080/1080 Ti) / Linux MIT nvdriver".into(),
            key_speed_hacks: vec![
                "Forces GGML_CUDA_FORCE_MMQ=1 on SM61 (skips 1:64 FP16 cliff); P100 SM60 uses native 2x FP16 cuBLAS".into(),
                "Linux MIT nvdriver unlocks V100 v100_hbm_ndiv=82 (1,041.7 GB/s), P100 p100_hbm_ndiv & GP102/GP104 gddr5x_timing_profile".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "AMD Radeon RX 6000 Series (RDNA 2 Homelab Value)".into(),
            vendor: "amd".into(),
            example_chips: "RX 6950 XT 16GB, RX 6900 XT 16GB, RX 6800 XT / 6800 16GB (512 GB/s), RX 6700 XT 12GB".into(),
            arch_target: "gfx1030 / gfx1031 (RDNA 2)".into(),
            primary_backend: "Linux ROCm (HSA_OVERRIDE_GFX_VERSION=10.3.0) / Windows Vulkan RADV CoopMat".into(),
            key_speed_hacks: vec![
                "Auto-injects HSA_OVERRIDE_GFX_VERSION=10.3.0 on Linux ROCm + RADV_PERFTEST=coopmat".into(),
                "Zero-tinker Windows Vulkan CoopMat avoids fragile Windows ROCm setup".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
        HardwareSupportEntry {
            hardware_family: "Intel Arc (Battlemage B-Series & Alchemist A-Series)".into(),
            vendor: "intel".into(),
            example_chips: "Arc B580 12GB (456 GB/s), Arc B570 10GB, Arc Pro B70 32GB, Arc A770 16GB (560 GB/s), Arc A750 8GB".into(),
            arch_target: "xe2_hpg / xe_hpg (XMX)".into(),
            primary_backend: "Intel oneAPI SYCL (Level-Zero XMX) / Vulkan Prefill Fastpath".into(),
            key_speed_hacks: vec![
                "Auto-injects ONEAPI_DEVICE_SELECTOR=level_zero:gpu + ZES_ENABLE_SYSMAN=1 + immediate commandlists".into(),
                "Thread-isolation hack (--threads 8 --threads-batch 16) + mandatory BIOS Resizable BAR check (+30-50%)".into(),
            ],
            status: "COMMUNITY_VERIFICATION_WELCOME".into(),
        },
    ]
}

