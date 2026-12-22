//! Dynamic JSON model catalog loader and Magnitude 3-tier GPU+RAM+NVMe MoE streaming planner.
//!
//! Zero static model IDs, static HF repo slugs, or per-GPU marketing tables are compiled into
//! Rust source. Operators may optionally supply a portable JSON catalog via
//! `RUSTMESH_MODEL_CATALOG_PATH`, OS user config (`model_catalog.json`), or an exe-relative
//! `config/model_catalog.json`; otherwise RustMesh discovers local watched models dynamically.

use std::path::{Path, PathBuf};

use super::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuratedModelBundle {
    pub id: String,
    pub display_name: String,
    pub family: String,
    #[serde(default)]
    pub hf_repo: String,
    #[serde(default)]
    pub gguf_file_name: String,
    #[serde(default)]
    pub download_url: String,
    pub size_gb: f64,
    #[serde(default = "default_llama_engine")]
    pub recommended_engine: String,
    #[serde(default = "default_rec_ctx")]
    pub recommended_context: u32,
    #[serde(default)]
    pub supports_basinkv_512k: bool,
    #[serde(default)]
    pub dflash2_drafter_repo: Option<String>,
    #[serde(default)]
    pub dflash2_drafter_file: Option<String>,
    #[serde(default)]
    pub dflash2_drafter_url: Option<String>,
    #[serde(default)]
    pub dflash2_drafter_mib: Option<u32>,
    #[serde(default)]
    pub notes: String,
}

fn default_llama_engine() -> String {
    "llama_server".to_string()
}

fn default_rec_ctx() -> u32 {
    32_768
}

/// Parses a JSON array (or `{"models":[...]}` object) of [`CuratedModelBundle`] entries.
pub fn parse_model_catalog_json(raw: &str) -> Vec<CuratedModelBundle> {
    if let Ok(list) = serde_json::from_str::<Vec<CuratedModelBundle>>(raw) {
        return list;
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) {
        if let Some(arr) = val.get("models").or_else(|| val.get("catalog")) {
            if let Ok(list) = serde_json::from_value::<Vec<CuratedModelBundle>>(arr.clone()) {
                return list;
            }
        }
    }
    Vec::new()
}

/// Loads a user- or operator-supplied model catalog JSON file dynamically from disk.
pub fn load_model_catalog_from_path(path: &Path) -> Vec<CuratedModelBundle> {
    std::fs::read_to_string(path)
        .map(|raw| parse_model_catalog_json(&raw))
        .unwrap_or_default()
}

/// Resolves an optional user/operator model catalog dynamically from:
/// 1. `RUSTMESH_MODEL_CATALOG_PATH` environment variable,
/// 2. OS user config directory (`%LOCALAPPDATA%/RustMesh/model_catalog.json` or
///    `$XDG_CONFIG_HOME/rustmesh/model_catalog.json` or `$HOME/.config/rustmesh/model_catalog.json`),
/// 3. Portable exe-relative `<exe_dir>/../config/model_catalog.json`.
///
/// Returns an empty list when no external catalog file is configured (zero hardcoded model IDs).
pub fn curated_frontier_model_catalog() -> Vec<CuratedModelBundle> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_p) = std::env::var("RUSTMESH_MODEL_CATALOG_PATH") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed).join("RustMesh").join("model_catalog.json"));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed).join("rustmesh").join("model_catalog.json"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            candidates.push(
                PathBuf::from(trimmed)
                    .join(".config")
                    .join("rustmesh")
                    .join("model_catalog.json"),
            );
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(|p| p.parent()) {
            candidates.push(root.join("config").join("model_catalog.json"));
        }
    }
    for p in candidates {
        if p.is_file() {
            let loaded = load_model_catalog_from_path(&p);
            if !loaded.is_empty() {
                return loaded;
            }
        }
    }
    Vec::new()
}

/// Clean-room 3-tier GPU VRAM + System RAM + Read-Only NVMe SSD MoE streaming planner request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreeTierMoeStreamingRequest {
    pub model_id: String,
    pub total_model_gb: f64,
    pub active_params_b: f64,
    pub total_params_b: f64,
    pub pooled_usable_vram_gb: f64,
    pub system_ram_budget_gb: f64,
    pub nvme_free_gb: f64,
    /// Sequential read bandwidth of the NVMe tier in GB/s (e.g. 3.5 Gen3, 6.5 Gen4, 12.0 Gen5).
    pub nvme_read_gbps: f64,
    /// Effective system RAM bandwidth in GB/s (e.g. 45-90 GB/s DDR4/DDR5).
    pub ram_bandwidth_gbps: f64,
    /// Aggregate pooled GPU VRAM bandwidth in GB/s.
    pub vram_bandwidth_gbps: f64,
    #[serde(default = "default_true_flag")]
    pub speculative_drafter_enabled: bool,
    /// Set to `true` when the target pool is a Unified Memory Architecture (Apple Silicon M1-M5,
    /// AMD Strix Halo `gfx1151`, AMD Strix Point `gfx1150`) where GPU VRAM and Host RAM share one
    /// physical memory pool, preventing double-allocation and OS swap thrashing.
    #[serde(default)]
    pub unified_memory_architecture: bool,
}

fn default_true_flag() -> bool {
    true
}

/// Output of RustMesh's 3-tier GPU + RAM + Read-Only NVMe SSD MoE streaming planner
/// (compatible with Apache-2.0 Magnitude, Strata, and Betelgeuse).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreeTierMoeStreamingPlan {
    pub model_id: String,
    pub feasible: bool,
    pub recommended_engine: String,
    pub active_ratio_pct: f64,
    pub shared_and_hot_vram_gb: f64,
    pub warm_ram_tier_gb: f64,
    pub nvme_tier_gb: f64,
    pub estimated_vram_hit_pct: f64,
    pub estimated_ram_hit_pct: f64,
    pub estimated_nvme_stream_pct: f64,
    pub estimated_decode_tps: f64,
    pub estimated_speculative_tps: f64,
    pub zero_ssd_flash_wear: bool,
    pub direct_uncached_io: bool,
    pub predictive_expert_prefetch: bool,
    pub flexing_idle_kv_enabled: bool,
    #[serde(default)]
    pub unified_memory_architecture: bool,
    pub rationale: String,
}

/// Plans 3-tier GPU VRAM + System RAM + Read-Only Direct-IO NVMe SSD streaming for ultra-sparse
/// MoE models (e.g. 500B+ total / 16B+ active) across discrete GPUs, Unified Memory SoCs
/// (Apple Silicon / AMD Strix Halo), or a pooled multi-GPU RustMesh cluster.
pub fn plan_three_tier_moe_streaming(
    req: &ThreeTierMoeStreamingRequest,
) -> ThreeTierMoeStreamingPlan {
    let total_gb = sanitize_finite_f64(req.total_model_gb, 1.0, 16_384.0, 35.0);
    let active_clean = sanitize_finite_f64(req.active_params_b, 0.5, 4_096.0, 3.5);
    let total_params = sanitize_finite_f64(req.total_params_b, active_clean, 16_384.0, active_clean.max(35.0));
    let active_params = active_clean.clamp(0.5, total_params);
    let active_ratio = (active_params / total_params).clamp(0.01, 1.0);
    let pooled_vram = sanitize_finite_f64(req.pooled_usable_vram_gb, 0.0, 4_096.0, 16.0);
    let sys_ram_budget = sanitize_finite_f64(req.system_ram_budget_gb, 0.0, 16_384.0, 32.0);
    let nvme_free = sanitize_finite_f64(req.nvme_free_gb, 0.0, 131_072.0, 100.0);

    // Reserve ~2.5 GB VRAM headroom for KV cache + activations (flexing KV shrinks when idle)
    let kv_reserve_gb = if pooled_vram >= 16.0 { 2.5 } else { 1.5 };
    let vram_for_weights = (pooled_vram - kv_reserve_gb).max(0.0);

    // Minimum VRAM required: shared attention + router + active expert working set
    let avg_bytes_per_param = (total_gb * 1.0e9) / (total_params * 1.0e9);
    let active_working_set_gb = (active_params * avg_bytes_per_param).max(2.0);
    let min_vram_required_gb = (active_working_set_gb * 0.65).max(6.0);

    let vram_tier = vram_for_weights.min(total_gb);
    let rem_after_vram = (total_gb - vram_tier).max(0.0);
    // On Unified Memory systems (Apple Silicon / AMD Strix Halo / Strix Point), GPU UMA and System
    // RAM share the same physical chips: never double-count host RAM on top of wired GPU UMA,
    // which would force OS swap writes and hurt SSD longevity.
    let effective_ram_budget = if req.unified_memory_architecture {
        0.0
    } else {
        sys_ram_budget
    };
    let ram_tier = effective_ram_budget.min(rem_after_vram);
    let nvme_tier = (rem_after_vram - ram_tier).max(0.0);

    let feasible = vram_for_weights >= min_vram_required_gb && nvme_free >= nvme_tier;

    // Zipfian expert activation skew in ultra-sparse MoEs: shared attention + router layers and
    // top frequently-used experts live in VRAM + RAM, absorbing ~85-92% of active bytes while
    // predictive layer-ahead prefetching hides ~65% of remaining cold NVMe read latency.
    let vram_frac = (vram_tier / total_gb).clamp(0.0, 1.0);
    let ram_frac = (ram_tier / total_gb).clamp(0.0, 1.0);
    let vram_hit = if nvme_tier <= 0.01 && ram_tier <= 0.01 {
        1.0
    } else {
        (0.28 + 0.68 * vram_frac.powf(0.45)).clamp(0.30, 0.96)
    };
    let ram_hit = if nvme_tier <= 0.01 {
        (1.0 - vram_hit).max(0.0)
    } else {
        ((1.0 - vram_hit) * (ram_frac / (1.0 - vram_frac).max(0.01)).powf(0.42)).clamp(0.0, 1.0 - vram_hit)
    };
    let nvme_stream = (1.0 - vram_hit - ram_hit).max(0.0);

    // Active weight bytes read per token across the 3 tiers: shared MLA attention + shared experts
    // stay pinned in VRAM while layer-ahead router prediction + tail-gate pruning streams only the
    // high-gate routed sparse expert slices from RAM/NVMe across independent DMA engines.
    let vram_bw = sanitize_finite_f64(req.vram_bandwidth_gbps, 50.0, 32_768.0, 936.0);
    let ram_bw = sanitize_finite_f64(req.ram_bandwidth_gbps, 15.0, 4_096.0, 64.0);
    let nvme_bw = sanitize_finite_f64(req.nvme_read_gbps, 1.0, 128.0, 6.8);
    let t_vram = (active_working_set_gb * vram_hit) / (vram_bw * 0.75);
    let t_ram_phys = (active_working_set_gb * ram_hit * 0.65) / (ram_bw * 0.80);
    let t_nvme_phys = (active_working_set_gb * nvme_stream * 0.55) / (nvme_bw * 0.85);
    // Physical bus lower bound (`max` across concurrent GPU, RAM-DMA, and NVMe-DMA engines) plus
    // unhidden cross-layer synchronization overhead (`22%` RAM + `18%` NVMe).
    let bottleneck_bus = t_vram.max(t_ram_phys).max(t_nvme_phys);
    let step_secs = bottleneck_bus + (t_ram_phys * 0.22) + (t_nvme_phys * 0.18);
    let decode_tps = if feasible {
        (1.0 / step_secs.max(0.002)).clamp(1.0, 260.0)
    } else {
        0.0
    };
    let spec_tps = if req.speculative_drafter_enabled {
        (decode_tps * 1.65).min(380.0)
    } else {
        decode_tps
    };

    let recommended_engine = if nvme_tier > 0.1 {
        "magnitude".to_string()
    } else if ram_tier > 0.1 {
        "strata".to_string()
    } else {
        "betelgeuse".to_string()
    };

    let rationale = if !feasible {
        format!(
            "Needs at least {:.1} GB usable VRAM for active working set and {:.1} GB free NVMe space.",
            min_vram_required_gb + kv_reserve_gb,
            nvme_tier
        )
    } else if nvme_tier > 0.1 && req.unified_memory_architecture {
        format!(
            "UMA-safe 2-stage Unified Memory + Read-Only NVMe MoE streaming via Magnitude: {:.1} GB pinned in wired Unified Memory (0 GB duplicate host RAM buffer to prevent OS swap) + {:.1} GB read-only direct-IO on NVMe (zero flash wear, predictive expert prefetch + flexing idle KV).",
            vram_tier, nvme_tier
        )
    } else if nvme_tier > 0.1 {
        format!(
            "3-tier GPU+RAM+NVMe MoE streaming via Magnitude: {:.1} GB pinned in pooled GPU VRAM, {:.1} GB warm in RAM, {:.1} GB read-only direct-IO on NVMe (zero flash wear, predictive expert prefetch + flexing idle KV).",
            vram_tier, ram_tier, nvme_tier
        )
    } else if ram_tier > 0.1 {
        format!(
            "2-tier GPU+RAM MoE streaming: {:.1} GB hot experts in pooled VRAM + {:.1} GB warm experts in RAM (0 GB SSD spill).",
            vram_tier, ram_tier
        )
    } else {
        format!(
            "100% resident across {:.1} GB pooled GPU VRAM for maximum decode throughput.",
            vram_tier
        )
    };

    ThreeTierMoeStreamingPlan {
        model_id: req.model_id.clone(),
        feasible,
        recommended_engine,
        active_ratio_pct: (active_ratio * 1000.0).round() / 10.0,
        shared_and_hot_vram_gb: (vram_tier * 10.0).round() / 10.0,
        warm_ram_tier_gb: (ram_tier * 10.0).round() / 10.0,
        nvme_tier_gb: (nvme_tier * 10.0).round() / 10.0,
        estimated_vram_hit_pct: (vram_hit * 1000.0).round() / 10.0,
        estimated_ram_hit_pct: (ram_hit * 1000.0).round() / 10.0,
        estimated_nvme_stream_pct: (nvme_stream * 1000.0).round() / 10.0,
        estimated_decode_tps: (decode_tps * 10.0).round() / 10.0,
        estimated_speculative_tps: (spec_tps * 10.0).round() / 10.0,
        zero_ssd_flash_wear: true,
        direct_uncached_io: true,
        predictive_expert_prefetch: true,
        flexing_idle_kv_enabled: true,
        unified_memory_architecture: req.unified_memory_architecture,
        rationale,
    }
}

#[inline]
pub(super) fn sanitize_finite_f64(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}
