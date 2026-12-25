//! Ordered Chaos multi-project priority & queue engine (VTC, MLFQ, EDF, DRF, AIMD) and Tensor Core unlock model.

use super::*;

// ============================================================================
// 9. ORDERED CHAOS: PEER-REVIEWED MULTI-PROJECT PRIORITY & QUEUE ENGINE (v0.4.0)
//    OSDI '24 VTC + FastServe Skip-Join MLFQ + SoCC '24 QLM/EDF + NSDI '11 DRF
//    + Vegas/AIMD Adaptive Concurrency + Clean-Room Tensor Core Unlock Model
// ============================================================================

/// Clean-room Apache-2.0 Tensor Core FP16/BF16 throughput model.
/// Models Linux nodes where an external boot-time Tensor Core unlocker (e.g. GPL-2.0
/// `Zagitta/gpu-unlock`, kept strictly external with zero GPL code in RustMesh) has lifted
/// GeForce RTX 20/30/40 half-rate FP16/BF16/TF32 FP32-accumulate limits (up to ~2x prefill GEMM).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorCoreUnlockAssessment {
    pub gpu_model: String,
    pub os_family: String,
    pub stock_fp16_tensor_tflops: f64,
    pub effective_fp16_tensor_tflops: f64,
    pub fp16_tensor_unlocked: bool,
    pub linux_external_unlock_eligible: bool,
    pub support_tier: String,
    pub expected_prefill_speedup_pct: u32,
    pub safety_advisory: String,
}

pub fn assess_tensor_core_unlock(
    gpu_model: &str,
    os_family: &str,
    fp16_tensor_unlocked: bool,
) -> TensorCoreUnlockAssessment {
    let low = gpu_model.to_ascii_lowercase();
    let is_linux = os_family.eq_ignore_ascii_case("linux");
    let is_mobile = low.contains("laptop") || low.contains("mobile") || low.contains("max-q");
    let (stock_tflops, unlocked_tflops, eligible, tier) =
        if rustmesh_hw::is_apple_silicon_label(gpu_model, os_family) {
            let (_, apple_tflops) = rustmesh_hw::estimate_apple_silicon_bw_and_tflops(gpu_model);
            (apple_tflops, apple_tflops, false, "apple_silicon_metal_uma_native")
        } else if low.contains("pro 6000") && low.contains("blackwell") {
        (252.0, 252.0, false, "native_blackwell_sm120_nvfp4_no_lock")
    } else if low.contains("5090") {
        (209.5, 209.5, false, "native_blackwell_sm120_nvfp4_no_lock")
    } else if low.contains("5080") {
        (112.6, 112.6, false, "native_blackwell_sm120_nvfp4_no_lock")
    } else if low.contains("5070 ti") {
        (87.9, 87.9, false, "native_blackwell_sm120_nvfp4_no_lock")
    } else if low.contains("5070") {
        (61.7, 61.7, false, "native_blackwell_sm120_nvfp4_no_lock")
    } else if low.contains("5060") {
        (47.4, 47.4, false, "native_blackwell_sm120_nvfp4_no_lock")
    } else if low.contains("4090") {
        (165.2, 329.0, is_linux, "experimental_rtx40_ada_linux_only")
    } else if low.contains("4080") {
        (97.5, 195.0, is_linux, "experimental_rtx40_ada_linux_only")
    } else if low.contains("4070 ti") {
        (88.2, 176.0, is_linux, "experimental_rtx40_ada_linux_only")
    } else if low.contains("3090") {
        (71.0, 142.0, is_linux, "stable_rtx30_ampere_linux_only")
    } else if low.contains("3080") {
        (59.5, 119.0, is_linux, "stable_rtx30_ampere_linux_only")
    } else if low.contains("3070") && is_mobile {
        (31.8, 63.6, is_linux, "stable_rtx30_mobile_ampere_linux_only")
    } else if low.contains("3070") {
        (40.6, 81.2, is_linux, "stable_rtx30_ampere_linux_only")
    } else if low.contains("3060") && is_mobile {
        (21.8, 43.6, is_linux, "stable_rtx30_mobile_ampere_linux_only")
    } else if low.contains("3060") {
        (25.4, 50.8, is_linux, "stable_rtx30_ampere_linux_only")
    } else if low.contains("2080") {
        (26.9, 53.8, is_linux, "experimental_rtx20_turing_linux_only")
    } else if low.contains("mi355") || low.contains("mi350") {
        (2_500.0, 2_500.0, false, "amd_cdna4_native_unlocked")
    } else if low.contains("mi300") || low.contains("mi325") {
        (1_307.0, 1_307.0, false, "amd_cdna3_native_unlocked")
    } else if low.contains("r9700") || low.contains("9070 xt") {
        (194.0, 194.0, false, "amd_rdna4_native_fp8_wmma")
    } else if low.contains("9070") {
        (144.0, 144.0, false, "amd_rdna4_native_fp8_wmma")
    } else if low.contains("8060s") || low.contains("ryzen ai max") || low.contains("strix halo") {
        (59.4, 59.4, false, "amd_strix_halo_uma_hipblaslt")
    } else if low.contains("7900 xtx") || low.contains("w7900") {
        (122.8, 122.8, false, "amd_rdna3_native_wmma")
    } else {
        (40.0, 40.0, false, "not_applicable")
    };
    let effective = if fp16_tensor_unlocked && unlocked_tflops > stock_tflops {
        unlocked_tflops
    } else {
        stock_tflops
    };
    let speedup = if unlocked_tflops > stock_tflops { 45 } else { 0 };
    let advisory = if tier == "native_blackwell_sm120_nvfp4_no_lock" {
        "RTX 5000 Blackwell SM120 uses native NVFP4/FP8 Tensor Cores (no legacy half-rate cap). Use CUDA 12.8+, FlashInfer/CUTLASS NVFP4, and GGML_CUDA_GRAPHS=1 instead of gpu-unlock.".to_string()
    } else if tier == "apple_silicon_metal_uma_native" {
        "Apple Silicon Metal UMA runs native FP16/BF16 SIMD-group matrix kernels at full rate (no GeForce Tensor lock; configure sysctl iogpu.wired_limit_mb when larger wired UMA headroom is needed).".to_string()
    } else if tier.starts_with("amd_") {
        "AMD accelerators have no GeForce Tensor throttle. Unlock peak throughput with ROCBLAS_USE_HIPBLASLT=1, GGML_HIP_ROCWMMA_FATTN=1, RADV_PERFTEST=coopmat, and amdgpu.gttsize (Strix Halo UMA).".to_string()
    } else if !is_linux && (low.contains("3090") || low.contains("4090") || low.contains("3070")) {
        "External Linux initramfs unlock (GPL-2.0 Zagitta/gpu-unlock) does not run on Windows; boot Linux on dedicated Ampere/Ada GPU nodes (including RTX 3090 & RTX 3070 Mobile) for +25-55% FP16/BF16 prefill with thermal guard active.".to_string()
    } else if fp16_tensor_unlocked {
        "Full-rate FP16/BF16 Tensor Core mode ACTIVE: RustMesh steers heavy long-prompt prefill bursts to this GPU while enforcing thermal shedding.".to_string()
    } else if eligible {
        "Eligible Linux GeForce node: optional external GPL-2.0 early-boot unlocker (Secure Boot off) can unlock ~2x FP16/BF16 Tensor TFLOPS for prefill/training.".to_string()
    } else {
        "No external GeForce Tensor Core unlock applicable on this accelerator.".to_string()
    };
    TensorCoreUnlockAssessment {
        gpu_model: gpu_model.to_string(),
        os_family: os_family.to_string(),
        stock_fp16_tensor_tflops: stock_tflops,
        effective_fp16_tensor_tflops: effective,
        fp16_tensor_unlocked,
        linux_external_unlock_eligible: eligible,
        support_tier: tier.to_string(),
        expected_prefill_speedup_pct: speedup,
        safety_advisory: advisory,
    }
}

/// FastServe (OSDI '24 / NSDI '26) Skip-Join Multi-Level Feedback Queue quantum classification.
/// Short interactive turns skip straight to Q0 to eliminate Head-of-Line (HoL) blocking behind long docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipJoinMlfqLevel {
    Q0InteractiveTiny,
    Q1ShortTurn,
    Q2MediumTurn,
    Q3LongContextOrBatch,
}

impl SkipJoinMlfqLevel {
    pub fn classify(estimated_total_tokens: u32) -> Self {
        if estimated_total_tokens <= 512 {
            Self::Q0InteractiveTiny
        } else if estimated_total_tokens <= 2_048 {
            Self::Q1ShortTurn
        } else if estimated_total_tokens <= 8_192 {
            Self::Q2MediumTurn
        } else {
            Self::Q3LongContextOrBatch
        }
    }

    pub fn penalty_score(self) -> f64 {
        match self {
            Self::Q0InteractiveTiny => 0.0,
            Self::Q1ShortTurn => 250.0,
            Self::Q2MediumTurn => 650.0,
            Self::Q3LongContextOrBatch => 1_250.0,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q0InteractiveTiny => "Q0_interactive_tiny",
            Self::Q1ShortTurn => "Q1_short_turn",
            Self::Q2MediumTurn => "Q2_medium_turn",
            Self::Q3LongContextOrBatch => "Q3_long_context_or_batch",
        }
    }
}

/// Resolves enterprise default priority tier & TTFT/turn SLO (ms) for hosted projects
/// so every project gets optimal scheduling automatically even with minimal headers.
pub fn resolve_project_default_policy(project_id: &str) -> (ProjectPriorityTier, u64) {
    let low = project_id.trim().to_ascii_lowercase();
    if low == "realtime"
        || low.starts_with("realtime-")
        || low.starts_with("realtime_")
        || low == "interactive"
        || low == "voice"
    {
        (ProjectPriorityTier::Tier0Realtime, 1_500)
    } else if low.contains("batch")
        || low.contains("synthetic")
        || low.contains("backfill")
        || low.contains("index")
        || low.contains("train")
    {
        (ProjectPriorityTier::Tier2BackgroundBatch, 30_000)
    } else {
        (ProjectPriorityTier::Tier1ForegroundProject, 5_000)
    }
}

/// Per-project fairness & multi-resource accounting combining:
/// - **VTC (OSDI '24):** weighted virtual token counter with work-conserving counter lifting
/// - **DRF (NSDI '11):** dominant resource share across concurrency slots, VRAM MiB, and KV tokens
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectFairnessLedger {
    pub project_id: String,
    pub priority_weight: f64,
    pub virtual_tokens_consumed: f64,
    #[serde(default)]
    pub active_tier_slots: [u32; 3],
    #[serde(default)]
    pub virtual_tokens_by_tier: [f64; 3],
    pub active_slots: u32,
    pub active_vram_mib: u64,
    pub active_kv_tokens: u64,
    pub dominant_resource_share: f64,
    pub total_admitted: u64,
    pub total_completed: u64,
    pub total_slo_met: u64,
    pub total_slo_breached: u64,
    pub total_queue_wait_ms: u64,
}

impl ProjectFairnessLedger {
    fn new(project_id: &str, tier: ProjectPriorityTier) -> Self {
        Self {
            project_id: project_id.to_string(),
            priority_weight: tier_vtc_weight(tier),
            virtual_tokens_consumed: 0.0,
            active_tier_slots: [0; 3],
            virtual_tokens_by_tier: [0.0; 3],
            active_slots: 0,
            active_vram_mib: 0,
            active_kv_tokens: 0,
            dominant_resource_share: 0.0,
            total_admitted: 0,
            total_completed: 0,
            total_slo_met: 0,
            total_slo_breached: 0,
            total_queue_wait_ms: 0,
        }
    }
}

pub(super) fn tier_slot_index(tier: ProjectPriorityTier) -> usize {
    match tier {
        ProjectPriorityTier::Tier0Realtime => 0,
        ProjectPriorityTier::Tier1ForegroundProject => 1,
        ProjectPriorityTier::Tier2BackgroundBatch => 2,
    }
}

pub(super) fn tier_vtc_weight(tier: ProjectPriorityTier) -> f64 {
    match tier {
        ProjectPriorityTier::Tier0Realtime => 4.0,
        ProjectPriorityTier::Tier1ForegroundProject => 2.0,
        ProjectPriorityTier::Tier2BackgroundBatch => 1.0,
    }
}

/// Little's Law / Vegas / AIMD Adaptive Concurrency Controller.
/// Prevents GPU thrashing and OOM spirals under sudden multi-project bursts while staying work-conserving.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AimdConcurrencyController {
    pub current_limit: usize,
    pub min_limit: usize,
    pub max_limit: usize,
    pub ema_turn_ms: f64,
    pub baseline_turn_ms: f64,
    pub scale_ups: u64,
    pub scale_downs: u64,
}

impl Default for AimdConcurrencyController {
    fn default() -> Self {
        Self::new(6, 2, 16)
    }
}

impl AimdConcurrencyController {
    pub fn new(initial: usize, min_limit: usize, max_limit: usize) -> Self {
        let lo = min_limit.max(1);
        let hi = max_limit.max(lo);
        Self {
            current_limit: initial.clamp(lo, hi),
            min_limit: lo,
            max_limit: hi,
            ema_turn_ms: 0.0,
            baseline_turn_ms: 0.0,
            scale_ups: 0,
            scale_downs: 0,
        }
    }

    /// Scales the AIMD concurrency floor and ceiling dynamically with the live count of healthy
    /// online GPUs so heavy models on one GPU (e.g. a 30B on Hub) can never collapse global
    /// concurrency and starve idle peer GPUs serving fast models concurrently.
    pub fn sync_cluster_gpu_capacity(&mut self, healthy_gpu_count: usize) {
        if self.max_limit == 1 && healthy_gpu_count <= 1 {
            return;
        }
        let gpus = healthy_gpu_count.max(1);
        let target_min = gpus.saturating_mul(2).clamp(2, 64);
        let target_max = gpus.saturating_mul(8).clamp(16, 256);
        self.min_limit = target_min;
        self.max_limit = target_max.max(target_min);
        if self.current_limit < self.min_limit {
            self.current_limit = self.min_limit;
        } else if self.current_limit > self.max_limit {
            self.current_limit = self.max_limit;
        }
    }

    /// Updates concurrency limit after a completed turn based on observed latency, GPU thermals, and VRAM headroom.
    /// `Some(0)` (zero free VRAM!) triggers immediate multiplicative backoff rather than being confused with unknown VRAM.
    pub fn observe_completion_opt(
        &mut self,
        turn_ms: f64,
        had_queue_pressure: bool,
        gpu_temp_c: u32,
        free_vram_mib: Option<u64>,
    ) -> usize {
        let d = turn_ms.max(1.0);
        if self.baseline_turn_ms <= 0.0 {
            self.baseline_turn_ms = d.max(25.0);
            self.ema_turn_ms = d;
        } else {
            // Only let real inference latencies (>= 25 ms) update the baseline, and use a smooth
            // downward blend so mixing fast 2B peer turns with slow 30B Hub turns on a heterogeneous
            // cluster never snaps `baseline_turn_ms` down and falsely triggers latency backoff.
            if d >= 25.0 {
                if d < self.baseline_turn_ms {
                    self.baseline_turn_ms =
                        ((self.baseline_turn_ms * 0.90) + (d * 0.10)).max(25.0);
                } else {
                    self.baseline_turn_ms = (self.baseline_turn_ms * 1.005).min(d).max(25.0);
                }
            }
            self.ema_turn_ms = (self.ema_turn_ms * 0.85) + (d * 0.15);
        }

        let thermal_stress = gpu_temp_c >= 74;
        let vram_stress = matches!(free_vram_mib, Some(free) if free < 1_536);
        let latency_spike =
            had_queue_pressure && self.ema_turn_ms > (self.baseline_turn_ms * 3.5).max(1_000.0);

        if thermal_stress || vram_stress || latency_spike {
            let next = (((self.current_limit as f64) * 0.75).floor() as usize).max(self.min_limit);
            if next < self.current_limit {
                self.current_limit = next;
                self.scale_downs = self.scale_downs.saturating_add(1);
            }
        } else if had_queue_pressure
            && gpu_temp_c <= 64
            && free_vram_mib.is_none_or(|free| free >= 2_048)
        {
            let next = (self.current_limit + 1).min(self.max_limit);
            if next > self.current_limit {
                self.current_limit = next;
                self.scale_ups = self.scale_ups.saturating_add(1);
            }
        }
        self.current_limit
    }

    pub fn observe_completion(
        &mut self,
        turn_ms: f64,
        had_queue_pressure: bool,
        gpu_temp_c: u32,
        free_vram_mib: u64,
    ) -> usize {
        self.observe_completion_opt(turn_ms, had_queue_pressure, gpu_temp_c, Some(free_vram_mib))
    }
}


mod ordered_chaos;
pub use ordered_chaos::*;
