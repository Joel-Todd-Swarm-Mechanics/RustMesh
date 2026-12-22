//! Hardware capability profiles for unlocked, workstation, and datacenter GPUs.
//!
//! Zero static USD market prices or vendor model lists are compiled into Rust source; optional
//! live pricing may be hydrated dynamically at runtime from `RUSTMESH_GPU_PRICE_FEED_PATH`.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetUnlockedGpuProfile {
    pub hardware_name: String,
    pub unlocked_vram_gb: u32,
    pub mem_bandwidth_gbps: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_price_low: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_price_high: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_price_per_gb_vram: Option<f64>,
    pub unlock_method: String,
    pub recommended_os: String,
    pub best_role: String,
    pub key_caveat: String,
}

#[derive(Debug, Deserialize)]
struct LiveGpuPriceEntry {
    low: Option<u32>,
    high: Option<u32>,
}

fn load_optional_live_gpu_prices() -> BTreeMap<String, LiveGpuPriceEntry> {
    let Ok(path_raw) = std::env::var("RUSTMESH_GPU_PRICE_FEED_PATH") else {
        return BTreeMap::new();
    };
    let trimmed = path_raw.trim();
    if trimmed.is_empty() {
        return BTreeMap::new();
    }
    let Ok(text) = std::fs::read_to_string(Path::new(trimmed)) else {
        return BTreeMap::new();
    };
    serde_json::from_str::<BTreeMap<String, LiveGpuPriceEntry>>(&text).unwrap_or_default()
}

/// Hardware-capability profiles for unlocked, UMA, and datacenter GPUs ranked by physical VRAM
/// capacity & memory bandwidth (optional live pricing hydrated dynamically if configured).
pub fn budget_unlocked_gpu_catalog() -> Vec<BudgetUnlockedGpuProfile> {
    let live_prices = load_optional_live_gpu_prices();
    let mut profiles = vec![
        BudgetUnlockedGpuProfile {
            hardware_name: "AMD Instinct MI50 32GB (Vega 20 gfx906)".into(),
            unlocked_vram_gb: 32,
            mem_bandwidth_gbps: 1024.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "Native 32GB HBM2 (no VBIOS mod); Linux ROCm 6.0.x or Vulkan".into(),
            recommended_os: "linux".into(),
            best_role: "32GB/64GB 1 TB/s HBM2 decode pool".into(),
            key_caveat: "Requires server blower shroud + pinned ROCm 6.0.x for gfx906".into(),
        },
        BudgetUnlockedGpuProfile {
            hardware_name: "AMD Instinct MI100 32GB (CDNA 1 gfx908)".into(),
            unlocked_vram_gb: 32,
            mem_bandwidth_gbps: 1228.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "Native CDNA 1 Matrix Cores + 32GB HBM2 via ROCm".into(),
            recommended_os: "linux".into(),
            best_role: "Zero-hack Linux ROCm 32GB inference & vLLM node".into(),
            key_caveat: "Passive server card requiring ducted fan cooling".into(),
        },
        BudgetUnlockedGpuProfile {
            hardware_name: "NVIDIA CMP 170HX (GA100 / A100 silicon)".into(),
            unlocked_vram_gb: 64,
            mem_bandwidth_gbps: 1555.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "cmpunlocker firmware OTP bypass (40-64GB) or hw glitch (80GB + 126 SMs)".into(),
            recommended_os: "linux".into(),
            best_role: "Single-card 70B+ & 131K-262K context A100-tier decode node".into(),
            key_caveat: "Passive cooler, PCIe x4 cold-load limit (keep models warm!)".into(),
        },
        BudgetUnlockedGpuProfile {
            hardware_name: "Modded RTX 3080 20GB / RTX 2080 Ti 22GB".into(),
            unlocked_vram_gb: 20,
            mem_bandwidth_gbps: 760.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "2GB GDDR6/6X chip swap + Linux boot gpu-unlock / turing-unlock (2x FP16/BF16)".into(),
            recommended_os: "linux".into(),
            best_role: "CUDA/EXL3-native 20-22GB worker with doubled prefill math".into(),
            key_caveat: "Avoid random third-party VBIOS flashes that break ReBAR/P2P".into(),
        },
        BudgetUnlockedGpuProfile {
            hardware_name: "NVIDIA CMP 50HX / 90HX / 100HX".into(),
            unlocked_vram_gb: 16,
            mem_bandwidth_gbps: 616.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "FEAT_OVR + GSP Falcon compute unlock / clean-room Rust nvdriver".into(),
            recommended_os: "linux".into(),
            best_role: "Warm-pinned helper worker".into(),
            key_caveat: "PCIe Gen1/2 x4 slows cold loads; keep resident with keep_warm=true".into(),
        },
        BudgetUnlockedGpuProfile {
            hardware_name: "AMD Ryzen AI Max+ 395 Strix Halo 128GB UMA (Radeon 8060S gfx1151)".into(),
            unlocked_vram_gb: 96,
            mem_bandwidth_gbps: 256.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "Linux amdgpu.gttsize + ROCm 7.2+ ROCBLAS_USE_HIPBLASLT=1 + GGML_HIP_UMA=1 (96-112GB GPU-addressable)".into(),
            recommended_os: "linux".into(),
            best_role: "Compact silent single-node 70B-120B sparse MoE host".into(),
            key_caveat: "256 GB/s LPDDR5X favours sparse MoE models (3B-17B active) over dense 70B".into(),
        },
        BudgetUnlockedGpuProfile {
            hardware_name: "AMD Radeon RX 9070 XT 16GB (RDNA 4 gfx1201)".into(),
            unlocked_vram_gb: 16,
            mem_bandwidth_gbps: 640.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "Native FP8/INT4 WMMA + Vulkan RADV_PERFTEST=coopmat or ROCm 7.x hipBLASLt".into(),
            recommended_os: "linux".into(),
            best_role: "High-efficiency 16GB RDNA 4 workstation/peer for 24B-35B quantized models".into(),
            key_caveat: "Prefer llama-server Vulkan/ROCm 7.x over older vLLM containers that lack gfx1201 FP8 kernels".into(),
        },
        BudgetUnlockedGpuProfile {
            hardware_name: "AMD Radeon RX 7900 XTX 24GB (RDNA 3 gfx1100)".into(),
            unlocked_vram_gb: 24,
            mem_bandwidth_gbps: 960.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "ROCm hipBLASLt + GGML_HIP_GRAPHS=1 + rocWMMA FlashAttention (24GB @ 960 GB/s)".into(),
            recommended_os: "linux".into(),
            best_role: "24GB high-bandwidth AMD decode peer".into(),
            key_caveat: "Pair with Linux amdgpu.ppfeaturemask=0xffffffff for memory clock / undervolt gains".into(),
        },
        BudgetUnlockedGpuProfile {
            hardware_name: "NVIDIA GeForce RTX 5090 32GB (Blackwell SM120 NVFP4)".into(),
            unlocked_vram_gb: 32,
            mem_bandwidth_gbps: 1792.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "Native SM120 NVFP4 Tensor Cores + FlashInfer/CUTLASS + CUDA Graphs (no gpu-unlock needed)".into(),
            recommended_os: "linux".into(),
            best_role: "Flagship single-card NVFP4 decode & long-context prefill hub (1.79 TB/s GDDR7)".into(),
            key_caveat: "Requires CUDA 12.8+ / R580+ driver and SM120-built kernels".into(),
        },
        BudgetUnlockedGpuProfile {
            hardware_name: "NVIDIA Tesla V100 32GB (Volta sm_70)".into(),
            unlocked_vram_gb: 32,
            mem_bandwidth_gbps: 1134.0,
            live_price_low: None,
            live_price_high: None,
            live_price_per_gb_vram: None,
            unlock_method: "v100-llm-kit V100S clock boost (+26% HBM2) + NVLink P2P".into(),
            recommended_os: "linux".into(),
            best_role: "32GB HBM2 FP16 inference node".into(),
            key_caveat: "Must pin CUDA 12.x (CUDA 13 dropped sm_70); no native BF16".into(),
        },
    ];
    if !live_prices.is_empty() {
        for p in &mut profiles {
            if let Some(entry) = live_prices.get(&p.hardware_name) {
                p.live_price_low = entry.low;
                p.live_price_high = entry.high;
                if let (Some(lo), Some(hi)) = (entry.low, entry.high) {
                    if p.unlocked_vram_gb > 0 {
                        let mid = f64::from(lo.saturating_add(hi)) / 2.0;
                        p.live_price_per_gb_vram = Some((mid / f64::from(p.unlocked_vram_gb) * 10.0).round() / 10.0);
                    }
                }
            }
        }
    }
    profiles
}
