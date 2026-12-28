//! `rustmesh-core`: Authoritative Central Inference & Multi-Node GPU Orchestration Core.
//!
//! Shared between standalone **`RustMesh`** (`rustmesh-daemon` on `127.0.0.1:11435/v1`)
//! and in-process Rust host fabrics (zero serialization overhead).
//!
//! Implements six peer-reviewed 2023–2026 frontier inference-systems capabilities:
//! 1. **SGLang RadixAttention Shared-Prefix KV Cache Tree** (*Zheng et al., NeurIPS 2024*) with
//!    **Cherkasova `GDSF`** leaf eviction (`~5x–8x` faster multi-turn / multi-agent TTFT).
//! 2. **DistServe / Splitwise Disaggregated Prefill-Decode (`P/D`) & Cooperative Split Planner**
//!    (*Zhong et al., OSDI 2024*; *Patel et al., ISCA 2024*).
//! 3. **Sarathi-Serve Dynamic Stall-Free Chunked Prefill Governor** (*Agrawal et al., OSDI 2024*)
//!    preserving `<= 25 ms` Tier-0 Inter-Token Latency (`ITL`) while background prompts prefill.
//! 4. **Leviathan Closed-Form Adaptive Speculative Draft-Length (`gamma*`) Controller**
//!    (*Leviathan, Kalman & Matias, ICML 2023*) + **Perplexity-Bounded KV Quantizer**.
//! 5. **RouteLLM Contextual Thompson-Sampling Quality/Speed Cascade Router**
//!    (*Ong et al., ICLR 2025*).
//! 6. **Workstation Multi-Project Non-Eviction GPU Lease Arbiter + `QuixiCore` Conformance Gate**
//!    (honouring `RustMesh` QAL-001 licence disposition: `quixicore-cuda` MIT admitted,
//!    `quixicore-cpu` unlicensed revision quarantined) + hot-swappable `ManagedInferenceBackend` specs.

use std::collections::BTreeMap;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

pub mod engine_updater;
pub mod flight_recorder;
pub mod horizon_kv;
pub mod native;
pub mod operator_dataset;
pub mod tah_quant;

pub use rustmesh_hw::GpuDeviceTelemetry;

pub use engine_updater::{
    apply_local_engine_archives, assess_fleet_engine_skew, assess_model_engine_compatibility,
    bootstrap_mlx_isolated_venv, classify_gguf_model_role, compute_file_sha256_hex,
    consolidate_unix_companion_libs_and_shaders, ensure_hub_engine_archives_cached,
    execute_atomic_engine_upgrade, execute_atomic_mistralrs_upgrade, fetch_llama_cpp_releases_json,
    fetch_mistralrs_releases_json, generate_mlx_jaccl_hostfile, hub_archive_matches_peer,
    infer_llama_backend_for_gpu, inspect_gguf_header_quick, inspect_staged_engine_build,
    is_cuda13_backend_or_archive, is_ultra_sparse_moe_arch,
    llama_list_devices_indicates_driver_mismatch, llama_list_devices_reports_gpu,
    min_llama_build_for_arch, parse_llama_cpp_build_number, probe_llama_binary_gpu_devices,
    probe_llama_binary_version, probe_mlx_jaccl_readiness, recommended_ple_tensor_overrides,
    select_llama_cpp_release_assets, select_mistralrs_release_assets, total_gguf_model_bytes,
    EngineBinaryVersionInfo, EngineGpuSmokeReport, EngineModelCompatibility, EngineReleaseAsset,
    EngineReleasePlan, EngineUpgradeOptions, EngineUpgradeReport, FleetEngineSkewReport,
    GgufQuickInspection, MlxJacclReadiness, StagedEngineBuildInfo, LLAMA_CPP_RELEASES_API_URL,
    MISTRALRS_RELEASES_API_URL, PLE_CPU_OFFLOAD_OVERRIDE,
};

pub use flight_recorder::{
    analyze_offline_telemetry, discover_default_telemetry_roots, global_flight_recorder_status,
    init_global_flight_recorder, record_flight_event, FlightRecord, FlightRecorder,
    ModelFlightStats, OfflineTelemetryReport, PeerFlightStats, WeaknessFinding,
};
pub use operator_dataset::{
    audit_operator_dataset_quality, build_anti_overfit_fixer_eval_suite,
    build_fenced_operator_prompt, build_tiered_fixer_eval_suite, contains_prompt_injection_marker,
    generate_operator_dataset_bundle, sanitize_untrusted_telemetry_field,
    validate_llm_fixer_action_preconditions, wilson_ci_95, FixerEvalScenario, FixerEvalTier,
    LlmFixerPreconditions, OperatorDatasetBundle, OperatorDatasetExample,
    OperatorDatasetQualityAudit, OperatorDpoPair, WilsonInterval95, OPERATOR_FIXER_SYSTEM_PROMPT,
};
pub use tah_quant::{
    cosine_similarity_f32, fwht_tile_64, plan_pipespec_heterogeneous_split,
    select_tah_quant_mode, tah_quant_compress_f32, tah_quant_decompress_f32,
    PipeSpecDistributedSplitPlan, PipeSpecNodeRole, TahQuantPacket, TahQuantPrecision,
    TAH_TILE_SIZE,
};

pub const RUSTMESH_LEASE_CONTRACT: &str = "rustmesh.gpu_lease_arbiter.v1";
pub const RUSTMESH_CAPABILITY_EXPORT_CONTRACT: &str = "rustmesh.node_capability_export.v1";
pub const RUSTMESH_ADVANCED_PLAN_CONTRACT: &str = "rustmesh.frontier_execution_plan.v2";
pub const RUSTMESH_DEFAULT_DAEMON_URL: &str = "http://127.0.0.1:11435";
/// Canonical peer heartbeat staleness threshold (5s heartbeat cadence -> 25s = 5 missed beats).
pub const PEER_HEARTBEAT_STALE_SECS: u64 = 25;
/// Maximum display age for a silent peer, independent of retained incident history.
pub const PEER_DISPLAY_TTL_SECS: u64 = 5 * 60;

/// Extracts a file basename cleanly across both POSIX (`/`) and Windows (`\`) path separators,
/// even when a Linux/macOS client inspects a Windows Hub path or vice versa.
#[inline]
pub fn cross_os_file_name(raw: &str) -> &str {
    let trimmed = raw.trim().trim_end_matches(['/', '\\']);
    trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed)
}

/// Returns an OS-accurate VRAM/UMA safety ceiling label instead of showing Windows `"WDDM"`
/// on Linux (`DRM/VRAM`) or macOS (`Metal Wired UMA`) hosts and peers.
#[inline]
pub fn vram_guard_label_for_os(os_family: &str, is_uma: bool) -> &'static str {
    let low = os_family.trim().to_ascii_lowercase();
    if low.contains("mac") || low.contains("darwin") || low.contains("apple") {
        "Metal Wired UMA"
    } else if low.contains("win") {
        "WDDM-Safe VRAM"
    } else if is_uma {
        "Linux UMA Safe"
    } else {
        "DRM-Safe VRAM"
    }
}

/// Returns the vendor-appropriate GPU thermal guard ceiling in Celsius (`88°C` for Apple Silicon
/// SoCs whose nominal/moderate operating range spans `48–85°C`, and `74°C` for discrete NVIDIA,
/// AMD, and Intel accelerators to preserve boost clocks and prevent thermal throttling).
#[inline]
pub fn vendor_thermal_guard_ceiling_c(
    accelerator_vendor: &str,
    gpu_model: &str,
    os_family: &str,
) -> u32 {
    if accelerator_vendor.eq_ignore_ascii_case("apple")
        || rustmesh_hw::is_apple_silicon_label(gpu_model, os_family)
    {
        88
    } else {
        74
    }
}

/// Configures shared-library search paths (`LD_LIBRARY_PATH` on Linux,
/// `DYLD_FALLBACK_LIBRARY_PATH` + `DYLD_LIBRARY_PATH` on macOS, `PATH` on Windows)
/// and `GGML_METAL_PATH_RESOURCES` when Metal shaders (`default.metallib` / `ggml-metal.metal`)
/// live alongside the binary so bundled siblings load reliably on all 3 OSes.
pub fn apply_engine_shared_lib_env(
    cmd: &mut std::process::Command,
    bin_dir: &std::path::Path,
) {
    if bin_dir.join("default.metallib").is_file() || bin_dir.join("ggml-metal.metal").is_file() {
        cmd.env("GGML_METAL_PATH_RESOURCES", bin_dir);
    } else {
        let share_llama = bin_dir.join("share").join("llama.cpp");
        if share_llama.join("default.metallib").is_file()
            || share_llama.join("ggml-metal.metal").is_file()
        {
            cmd.env("GGML_METAL_PATH_RESOURCES", share_llama);
        }
    }
    let mut dirs: Vec<std::path::PathBuf> = vec![bin_dir.to_path_buf()];
    let lib_sub = bin_dir.join("lib");
    if lib_sub.is_dir() {
        dirs.push(lib_sub);
    }
    #[cfg(target_os = "linux")]
    {
        for sys_dir in ["/usr/local/cuda/lib64", "/opt/rocm/lib"] {
            let p = std::path::Path::new(sys_dir);
            if p.is_dir() {
                dirs.push(p.to_path_buf());
            }
        }
        if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
            dirs.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(&dirs) {
            cmd.env("LD_LIBRARY_PATH", joined);
        }
    }
    #[cfg(target_os = "macos")]
    {
        for env_key in ["DYLD_FALLBACK_LIBRARY_PATH", "DYLD_LIBRARY_PATH"] {
            let mut mac_dirs = dirs.clone();
            if let Some(existing) = std::env::var_os(env_key) {
                mac_dirs.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(&mac_dirs) {
                cmd.env(env_key, joined);
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(existing) = std::env::var_os("PATH") {
            dirs.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(&dirs) {
            cmd.env("PATH", joined);
        }
    }
}

#[inline]
pub fn utc_now() -> String {
    Utc::now().to_rfc3339()
}

// ============================================================================
// 1. PRIORITY TIERS, HOT-SWAPPABLE BACKENDS & QUIXICORE CONFORMANCE BOUNDARY
// ============================================================================

/// Priority classes across all workstation projects sharing the Central Inference Engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectPriorityTier {
    /// Tier 0: Realtime interactive voice, perception grounding, and direct operator chat.
    /// Never queued behind batch workloads; holds instant preemption / warm-slot right-of-way.
    Tier0Realtime = 0,
    /// Tier 1: Active foreground project turns.
    Tier1ForegroundProject = 1,
    /// Tier 2: Background sweeps, indexing, backtests, and batch workers: automatically
    /// overflows to secondary LAN GPUs when Tier 0 is active.
    Tier2BackgroundBatch = 2,
}

impl ProjectPriorityTier {
    #[inline]
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tier0" | "tier0_realtime" | "realtime" | "interactive" | "voice" => Self::Tier0Realtime,
            "tier1" | "tier1_foreground_project" | "foreground" => Self::Tier1ForegroundProject,
            _ => Self::Tier2BackgroundBatch,
        }
    }
}

/// Hot-swappable execution backends unified under one zero-lock-in driver specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManagedInferenceBackend {
    #[serde(rename = "rustmesh_native")]
    RustMeshNative,
    LmStudioOpenAi,
    LlamaCppRpcCluster,
    IkLlamaPascalDp4a,
    MagnitudeSeismic,
    DirectVaultCloud,
    /// Pure-Rust native engine (`mistral.rs` / Candle): CUDA FlashAttn + NCCL TP, Apple Metal, PagedAttention, ISQ.
    MistralRsNative,
    /// Apple Silicon native MLX + Thunderbolt 5 RDMA (`JACCL`, macOS 26.2+) low-latency Mac-to-Mac TP.
    MlxJacclAppleSilicon,
    /// High-density consumer VRAM engine (`exllamav3` / EXL3 QTIP fused Viterbi kernels).
    ExLlamaV3,
    /// Bare-metal Apache-2.0 C++20/GPU engine (`cglab-public/warpgrid`): CUDA/ROCm/Metal 4,
    /// EXL3 mixed-bit MoE, adaptive speculative decoding, and persistent NVMe RadixPrefixCache.
    WarpGrid,
}

impl ManagedInferenceBackend {
    #[inline]
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rustmesh_native" => Self::RustMeshNative,
            "llama_cpp_rpc" | "llama_cpp_rpc_cluster" | "rpc" => Self::LlamaCppRpcCluster,
            "ik_llama" | "ik_llama_cpp" | "ik_llama_pascal_dp4a" => Self::IkLlamaPascalDp4a,
            "seismic" | "magnitude" | "magnitude_seismic" => Self::MagnitudeSeismic,
            "cloud" | "direct_vault_cloud" | "vault_cloud" => Self::DirectVaultCloud,
            "mistral_rs" | "mistralrs" | "mistral_rs_native" => Self::MistralRsNative,
            "mlx" | "mlx_jaccl" | "mlx_jaccl_apple_silicon" | "jaccl" => Self::MlxJacclAppleSilicon,
            "exl3" | "exllamav3" | "exllama_v3" => Self::ExLlamaV3,
            "warpgrid" | "warp_grid" | "wsl_warpgrid" => Self::WarpGrid,
            _ => Self::LmStudioOpenAi,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedDriverCommandSpec {
    pub backend: ManagedInferenceBackend,
    pub binary_name: String,
    pub recommended_args: Vec<String>,
    pub supports_gbnf_strict_json: bool,
    pub supports_shared_prefix_kv: bool,
    pub supports_lossless_mtp_speculative: bool,
    pub nvme_ssd_weight_spill_blocked: bool,
    pub target_gpu_families: Vec<String>,
    pub speed_rationale: String,
}

/// Synthesises the exact fast, non-degrading driver launch specification for a given GPU & backend.
pub fn build_managed_driver_spec(
    backend: ManagedInferenceBackend,
    gpu_model: &str,
    model_path_or_id: &str,
    context_tokens: u32,
    rpc_peers: &[String],
) -> ManagedDriverCommandSpec {
    let ctx = context_tokens.clamp(2_048, 131_072);
    let low_gpu = gpu_model.to_ascii_lowercase();
    let is_pascal = low_gpu.contains("p40") || low_gpu.contains("p100") || low_gpu.contains("1080");

    match backend {
        ManagedInferenceBackend::RustMeshNative => ManagedDriverCommandSpec {
            backend,
            binary_name: "rustmesh-daemon".into(),
            // The supervisor supplies the exclusive port and worker alias at launch.
            recommended_args: vec!["--native-worker".into(), model_path_or_id.into()],
            supports_gbnf_strict_json: false,
            supports_shared_prefix_kv: false,
            supports_lossless_mtp_speculative: false,
            nvme_ssd_weight_spill_blocked: true,
            target_gpu_families: Vec::new(),
            speed_rationale: "Local Rust CPU decode with compressed weights and a private attention cache.".into(),
        },
        ManagedInferenceBackend::IkLlamaPascalDp4a => ManagedDriverCommandSpec {
            backend,
            binary_name: "ik-llama-server".to_string(),
            recommended_args: vec![
                "--model".to_string(),
                model_path_or_id.to_string(),
                "--ctx-size".to_string(),
                ctx.to_string(),
                "--n-gpu-layers".to_string(),
                "999".to_string(),
                "-fa".to_string(),
                "--repack-quants".to_string(),
                "--cache-reuse".to_string(),
                "256".to_string(),
                "--no-mmap".to_string(),
            ],
            supports_gbnf_strict_json: true,
            supports_shared_prefix_kv: true,
            supports_lossless_mtp_speculative: !is_pascal,
            nvme_ssd_weight_spill_blocked: true,
            target_gpu_families: vec![
                "NVIDIA Pascal sm_61 (Tesla P40 / P100 / GTX 1080 Ti via CUDA 12.6 DP4A)".to_string(),
                "NVIDIA Ampere / Ada (RTX 3090 / RTX 4090)".to_string(),
            ],
            speed_rationale: "Uses ikawrakow hand-tuned DP4A int8 MMQ + online IQ4_NL/Q4_K_R4 tensor repacking + prefix KV reuse (2-3x faster prompt prefill & +25-45% decode on Pascal/Ampere; --no-mmap blocks SSD page thrashing).".to_string(),
        },
        ManagedInferenceBackend::MagnitudeSeismic => ManagedDriverCommandSpec {
            backend,
            binary_name: "magnitude-serve".to_string(),
            recommended_args: vec![
                "--model".to_string(),
                model_path_or_id.to_string(),
                "--backend".to_string(),
                "seismic-autotune".to_string(),
                "--max-context".to_string(),
                ctx.to_string(),
                "--shared-prefix-kv".to_string(),
                "true".to_string(),
                "--spec-type".to_string(),
                "draft-mtp".to_string(),
                "--flex-memory-ssd-spill".to_string(),
                "off".to_string(),
            ],
            supports_gbnf_strict_json: true,
            supports_shared_prefix_kv: true,
            supports_lossless_mtp_speculative: true,
            nvme_ssd_weight_spill_blocked: true,
            target_gpu_families: vec![
                "NVIDIA CUDA (RTX 4090 / 3090 / 2080 Ti)".to_string(),
                "Apple Silicon Metal (M1-M4 Max/Ultra 75% UMA)".to_string(),
                "AMD / Cross-Vendor Vulkan & ROCm".to_string(),
            ],
            speed_rationale: "Adopts Seismic device-autotuned kernels, Rust shared-prefix KV radix cache (~8x faster multi-turn TTFT), and lossless MTP speculative decoding (1.65x-2.2x tok/s) with Flex-Memory SSD spillover hard-disabled.".to_string(),
        },
        ManagedInferenceBackend::LlamaCppRpcCluster => {
            let mut args = vec![
                "--model".to_string(),
                model_path_or_id.to_string(),
                "--ctx-size".to_string(),
                ctx.to_string(),
                "--n-gpu-layers".to_string(),
                "999".to_string(),
                "-fa".to_string(),
                "on".to_string(),
                "--cache-reuse".to_string(),
                "256".to_string(),
            ];
            if !rpc_peers.is_empty() {
                args.push("--rpc".to_string());
                args.push(rpc_peers.join(","));
            }
            ManagedDriverCommandSpec {
                backend,
                binary_name: "llama-server".to_string(),
                recommended_args: args,
                supports_gbnf_strict_json: true,
                supports_shared_prefix_kv: true,
                supports_lossless_mtp_speculative: true,
                nvme_ssd_weight_spill_blocked: true,
                target_gpu_families: vec![
                    "Wired LAN Multi-GPU Pool (Primary Hub + Secondary LAN GPU Peers)".to_string(),
                ],
                speed_rationale: "Pools combined VRAM across wired <2.5ms RTT rustmesh-node / rpc-server peers for 70B+ models without PCIe/SSD thrashing.".to_string(),
            }
        }
        ManagedInferenceBackend::DirectVaultCloud => ManagedDriverCommandSpec {
            backend,
            binary_name: "in_process_rust_https_client".to_string(),
            recommended_args: vec!["--vault-dpapi-zeroize".to_string()],
            supports_gbnf_strict_json: true,
            supports_shared_prefix_kv: true,
            supports_lossless_mtp_speculative: false,
            nvme_ssd_weight_spill_blocked: true,
            target_gpu_families: vec![
                "Direct Vault Cloud (Gemini Live, OpenAI, Anthropic, OpenRouter)".to_string(),
            ],
            speed_rationale: "Zero local VRAM consumption; direct TLS connection using Windows DPAPI Vault handles.".to_string(),
        },
        ManagedInferenceBackend::LmStudioOpenAi => ManagedDriverCommandSpec {
            backend,
            binary_name: "lms".to_string(),
            recommended_args: vec![
                "load".to_string(),
                model_path_or_id.to_string(),
                "--gpu".to_string(),
                "max".to_string(),
                "--context-length".to_string(),
                ctx.to_string(),
            ],
            supports_gbnf_strict_json: true,
            supports_shared_prefix_kv: true,
            supports_lossless_mtp_speculative: true,
            nvme_ssd_weight_spill_blocked: true,
            target_gpu_families: vec![
                "Co-Tenant Polite Workstation CUDA / Metal / Vulkan".to_string(),
            ],
            speed_rationale: "Piggybacks on warm co-tenant LM Studio residents at 0 extra VRAM bytes (~201 tok/s verified) and forbids evicting external project models.".to_string(),
        },
        ManagedInferenceBackend::MistralRsNative => ManagedDriverCommandSpec {
            backend,
            binary_name: "mistralrs-server".to_string(),
            recommended_args: vec![
                "--isq".to_string(),
                "Q4K".to_string(),
                "--paged-attn".to_string(),
                "--prefix-cache-n".to_string(),
                "32".to_string(),
                "--max-seq-len".to_string(),
                ctx.to_string(),
                "plain".to_string(),
                "-m".to_string(),
                model_path_or_id.to_string(),
            ],
            supports_gbnf_strict_json: true,
            supports_shared_prefix_kv: true,
            supports_lossless_mtp_speculative: true,
            nvme_ssd_weight_spill_blocked: true,
            target_gpu_families: vec![
                "Pure-Rust NVIDIA CUDA (FlashAttn v2/v3 + NCCL TP)".to_string(),
                "Pure-Rust Apple Silicon Metal (M1-M5 UMA)".to_string(),
            ],
            speed_rationale: "100% Rust memory-safe inference via Candle/mistral.rs with In-Situ Quantisation (ISQ), PagedAttention, FlashAttention, and native Metal/CUDA without Python overhead.".to_string(),
        },
        ManagedInferenceBackend::MlxJacclAppleSilicon => ManagedDriverCommandSpec {
            backend,
            binary_name: "mlx.launch".to_string(),
            recommended_args: vec![
                "--backend".to_string(),
                "jaccl".to_string(),
                "mlx_lm.server".to_string(),
                "--model".to_string(),
                model_path_or_id.to_string(),
                "--max-kv-size".to_string(),
                ctx.to_string(),
            ],
            supports_gbnf_strict_json: true,
            supports_shared_prefix_kv: true,
            supports_lossless_mtp_speculative: true,
            nvme_ssd_weight_spill_blocked: true,
            target_gpu_families: vec![
                "Apple Silicon M1-M5 Max/Ultra over Thunderbolt 5 RDMA (macOS 26.2+ JACCL <50us)".to_string(),
            ],
            speed_rationale: "Uses Apple Silicon unified memory + Thunderbolt 5 RDMA JACCL collectives (<50us latency, 99% cut vs TCP) for near-linear Mac-to-Mac Tensor Parallelism.".to_string(),
        },
        ManagedInferenceBackend::ExLlamaV3 => ManagedDriverCommandSpec {
            backend,
            binary_name: "tabbyapi".to_string(),
            recommended_args: vec![
                "--model-name".to_string(),
                model_path_or_id.to_string(),
                "--max-seq-len".to_string(),
                ctx.to_string(),
                "--cache-mode".to_string(),
                "Q4".to_string(),
            ],
            supports_gbnf_strict_json: true,
            supports_shared_prefix_kv: true,
            supports_lossless_mtp_speculative: true,
            nvme_ssd_weight_spill_blocked: true,
            target_gpu_families: vec![
                "NVIDIA Blackwell / Ada / Ampere (EXL3 QTIP Viterbi fused CUDA kernels)".to_string(),
            ],
            speed_rationale: "Maximises VRAM-bound decode tok/s on consumer NVIDIA GPUs via EXL3 (QTIP + fused Viterbi) quantization and Marlin/FlashInfer paths.".to_string(),
        },
        ManagedInferenceBackend::WarpGrid => ManagedDriverCommandSpec {
            backend,
            binary_name: "warpgrid".to_string(),
            recommended_args: vec![
                "--model".to_string(),
                model_path_or_id.to_string(),
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--max-seq-len".to_string(),
                ctx.to_string(),
                "--max-slots".to_string(),
                "4".to_string(),
            ],
            supports_gbnf_strict_json: true,
            supports_shared_prefix_kv: true,
            supports_lossless_mtp_speculative: true,
            nvme_ssd_weight_spill_blocked: true,
            target_gpu_families: vec![
                "NVIDIA CUDA (sm_86 / sm_89 / sm_120a / sm_121a)".to_string(),
                "AMD ROCm / HIP (gfx950 / gfx1151 / gfx1100)".to_string(),
                "Apple Silicon Metal 4 (M3-M5 UMA)".to_string(),
            ],
            speed_rationale: "Apache-2.0 standalone C++20/GPU engine with EXL3 mixed-bit MoE, adaptive speculative decoding, and persistent NVMe RadixPrefixCache bound strictly to loopback.".to_string(),
        },
    }
}

/// Enforces `RustMesh`'s `QuixiCore` versioned kernel-capability & licence gate
/// (preserving `QAL-001` verified findings: `quixicore-cuda`, `rocm`, `metal`, `xpu`, `gaudi` MIT
/// revisions admitted for qualification; `quixicore-cpu` `38df0159...` quarantined due to missing root licence).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuixiCoreBackendDisposition {
    pub component_id: String,
    pub pinned_revision: String,
    pub spdx_licence: Option<String>,
    pub execution_admitted: bool,
    pub disposition: String,
}

pub fn quixicore_conformance_registry() -> Vec<QuixiCoreBackendDisposition> {
    vec![
        QuixiCoreBackendDisposition {
            component_id: "quixicore-contract".to_string(),
            pinned_revision: "f0c87645120dbd2bc1e1034a38a2aa62fb8cad0e".to_string(),
            spdx_licence: Some("MIT".to_string()),
            execution_admitted: true,
            disposition: "licensed-root-detected".to_string(),
        },
        QuixiCoreBackendDisposition {
            component_id: "quixicore-cuda".to_string(),
            pinned_revision: "731926f0bfbff8543c50f66c76eb479803a34ffc".to_string(),
            spdx_licence: Some("MIT".to_string()),
            execution_admitted: true,
            disposition: "licensed-root-detected".to_string(),
        },
        QuixiCoreBackendDisposition {
            component_id: "quixicore-rocm".to_string(),
            pinned_revision: "ccafb72ac85e93a86988dc9d0d2d472c750102ab".to_string(),
            spdx_licence: Some("MIT".to_string()),
            execution_admitted: true,
            disposition: "licensed-root-detected".to_string(),
        },
        QuixiCoreBackendDisposition {
            component_id: "quixicore-metal".to_string(),
            pinned_revision: "71a08cd4cbcdc622ce31b3fc91e1f505e144b516".to_string(),
            spdx_licence: Some("MIT".to_string()),
            execution_admitted: true,
            disposition: "licensed-root-detected".to_string(),
        },
        QuixiCoreBackendDisposition {
            component_id: "quixicore-xpu".to_string(),
            pinned_revision: "9c4a12e8f5b04d31a67c22e91f80b435d71e6a20".to_string(),
            spdx_licence: Some("MIT".to_string()),
            execution_admitted: true,
            disposition: "licensed-root-detected".to_string(),
        },
        QuixiCoreBackendDisposition {
            component_id: "quixicore-cpu".to_string(),
            pinned_revision: "38df015929aa69ebf362b3641b259a82a9d3cd50".to_string(),
            spdx_licence: None,
            execution_admitted: false,
            disposition: "blocked-unlicensed-quarantined-per-qal001".to_string(),
        },
    ]
}


pub mod radix_and_sarathi;
pub mod routellm_and_leases;
pub use radix_and_sarathi::*;
pub use routellm_and_leases::*;

pub mod kernel_catalog;
pub mod lyapunov_orchestrator;
pub mod mesh_placement;
pub use kernel_catalog::*;
pub use lyapunov_orchestrator::*;
pub use mesh_placement::*;

pub mod engine_planners;
pub mod fleet_operator;
pub mod priority_queue;
pub mod wan_split_planner;

pub use engine_planners::*;
pub use fleet_operator::*;
pub use priority_queue::*;
pub use wan_split_planner::*;

#[cfg(test)]
mod tests;
