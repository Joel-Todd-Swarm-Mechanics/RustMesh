//! Real Multi-Engine OS Process Supervisor & RPC Cluster Driver for `rustmesh-daemon`.
//!
//! Translates `rustmesh-core`'s frontier planning outputs (Sarathi chunked prefill size,
//! KV-cache quantization format, RadixAttention shared-prefix slot reuse, Leviathan/EAGLE
//! speculative draft depth, and multi-machine `--rpc` peer splits) into ACTUAL managed OS
//! inference workers:
//! - `llama_server` / `llama_server_rpc` (`llama-server` with `--rpc`, `-fa on`, `-ctk/-ctv`, `--ubatch-size`, `--cache-reuse`, `-sps`)
//! - `ik_llama_cpp` (`ik-llama-server` with DP4A `--repack-quants` + `--rpc`)
//! - `wsl_sglang` (WSL2 CUDA SGLang with native RadixAttention + `--chunked-prefill-size` + FP8 KV)
//! - `wsl_vllm` (WSL2 CUDA vLLM with `--enable-prefix-caching` + `--enable-chunked-prefill` + FP8 KV)
//!
//! Safety invariants:
//! - Loopback-only worker binding (`127.0.0.1:<port>`, never `0.0.0.0`).
//! - Windowless child spawning on Windows (`CREATE_NO_WINDOW`).
//! - Pre-spawn VRAM fit check (`free_vram_mib >= requested_vram_mib + 1024 MiB`) so RustMesh
//!   never OOMs or evicts external co-tenant models (e.g. LM Studio residents).
//! - Real 5-minute (`300s`) idle VRAM reaper (`child.kill()` + `wait()`) and clean `Drop` teardown.

use std::collections::{BTreeMap, VecDeque};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use rustmesh_hw::{
    attach_child_to_kill_on_close_job, detect_best_local_accelerator, snap_context_bucket,
    synthesize_accelerator_tuning,
};

mod command_builder;
mod command_builder_moe;
mod discovery;
mod freetoken_sidecar;
mod lifecycle;
mod metrics;

pub use command_builder::{is_loopback_port_available, wddm_safe_moe_cache_fit_target_mib};
#[cfg(test)]
pub use command_builder::should_emit_cpu_busy_poll;
#[cfg(test)]
pub use command_builder_moe::compute_strata_default_expert_budget_mib;
#[cfg(test)]
pub use discovery::macos_user_python_bin_dirs;
pub use discovery::{
    resolve_binary_path, resolve_freetoken_binary_path, resolve_gguf_model_path,
    resolve_magnitude_binary_path_cached,
};
pub use freetoken_sidecar::{
    cached_wsl2_freetoken_cli_ready_for, invalidate_freetoken_sidecar_caches,
    is_wsl2_freetoken_cli_cache_warm, probe_wsl2_cli_ready, probe_wsl2_freetoken_cli_ready,
    resolve_freetoken_spec_sidecar, resolve_model_bytes_cached, resolve_wsl_binary_path_cached,
};
use metrics::{is_safe_host_port, is_safe_wsl_distro, validate_safe_cli_value_arg};
pub(crate) fn sanitize_llama_kv_type(raw: &str) -> &'static str {
    metrics::sanitize_llama_kv_type(raw)
}
#[cfg(test)]
use metrics::parse_freetoken_stats_json;
pub(crate) use metrics::{scrape_worker, wait_for_worker_ready_async, ScrapeOutcome};
pub use metrics::{
    invalidate_loopback_port_probe_cache, parse_cross_engine_prometheus_metrics,
    probe_loopback_freetoken_server, probe_loopback_magnitude_server, probe_rpc_peers,
    select_best_magnitude_model_id, WorkerLiveMetricsSnapshot,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealEngineKind {
    #[serde(rename = "rustmesh_native")]
    NativeRust,
    LlamaServer,
    LlamaServerRpc,
    Betelgeuse,
    Strata,
    Tundra,
    Magnitude,
    FreeToken,
    WarpGrid,
    IkLlamaCpp,
    MistralRs,
    MlxJaccl,
    WslSglang,
    WslVllm,
}

impl RealEngineKind {
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rustmesh_native" => Self::NativeRust,
            "llama_server_rpc" | "llama_cpp_rpc" | "llama_cpp_rpc_cluster" | "rpc" => {
                Self::LlamaServerRpc
            }
            "betelgeuse" | "wsl_betelgeuse" | "betelgeuse_basinkv" => Self::Betelgeuse,
            "strata" | "wsl_strata" | "strata_moe" => Self::Strata,
            "tundra" | "tundra_sm86" | "tundra_ampere" | "wsl_tundra" => Self::Tundra,
            "magnitude" | "magnitude_3tier" | "magnitude_ssd_moe" => Self::Magnitude,
            "freetoken" | "ft" | "flashml_freetoken" | "freetoken_hybrid" | "freetoken_qstar" => {
                Self::FreeToken
            }
            "warpgrid" | "warp_grid" | "wsl_warpgrid" => Self::WarpGrid,
            "ik_llama" | "ik_llama_cpp" | "ik_llama_pascal_dp4a" => Self::IkLlamaCpp,
            "mistral_rs" | "mistralrs" | "mistral_rs_native" => Self::MistralRs,
            "mlx" | "mlx_jaccl" | "mlx_jaccl_apple_silicon" => Self::MlxJaccl,
            "sglang" | "wsl_sglang" => Self::WslSglang,
            "vllm" | "wsl_vllm" => Self::WslVllm,
            _ => Self::LlamaServer,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NativeRust => "rustmesh_native",
            Self::LlamaServer => "llama_server",
            Self::LlamaServerRpc => "llama_server_rpc",
            Self::Betelgeuse => "betelgeuse",
            Self::Strata => "strata",
            Self::Tundra => "tundra",
            Self::Magnitude => "magnitude",
            Self::FreeToken => "freetoken",
            Self::WarpGrid => "warpgrid",
            Self::IkLlamaCpp => "ik_llama_cpp",
            Self::MistralRs => "mistral_rs",
            Self::MlxJaccl => "mlx_jaccl",
            Self::WslSglang => "wsl_sglang",
            Self::WslVllm => "wsl_vllm",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpawnWorkerRequest {
    pub worker_id: String,
    pub engine: String,
    /// Model key (e.g. `deepseek-v4-pro-qwen3.5-9b-mtp`), GGUF file path, or HF repo ID for SGLang/vLLM.
    pub model: String,
    /// Optional alias served via `/v1/chat/completions` (defaults to `model`).
    pub served_model_alias: Option<String>,
    /// Context length (clamped `2048..=131072`).
    pub context_tokens: Option<u32>,
    /// Number of parallel continuous-batching slots (defaults to `4`).
    pub parallel_slots: Option<u32>,
    /// Sarathi chunked-prefill physical micro-batch size (`--ubatch-size` / `--chunked-prefill-size`).
    pub chunked_prefill_tokens: Option<u32>,
    /// KV-cache quantization (`q8_0`, `q4_0`, `f16`, `fp8_e5m2`, `fp8`).
    pub kv_cache_quant: Option<String>,
    /// GPU layers to offload for llama.cpp (`999` = full offload; `0` = CPU-only smoke test).
    pub n_gpu_layers: Option<i32>,
    /// Optional speculative draft GGUF path (for llama-server `--model-draft`).
    pub draft_model_path: Option<String>,
    /// Speculative draft token depth (`gamma*`, e.g. `4..8`).
    pub speculative_draft_max: Option<u32>,
    /// Zero-VRAM model-free speculative decoding mode for llama-server (`--spec-type`, default
    /// `"ngram-mod,ngram-map-k4v"` when no draft model is given; set `"none"` to disable).
    #[serde(default)]
    pub spec_type: Option<String>,
    /// Pin this worker permanently so the 15s idle reaper never evicts it (eliminates cold reloads
    /// on Cat 5e / PCIe x4 CMP / MI50 workers; also triggered by `idle_ttl_secs = 0`).
    #[serde(default)]
    pub keep_warm: Option<bool>,
    /// Enable full-size Sliding Window Attention KV cache (`--swa-full` on `llama.cpp >= b13435`)
    /// so hybrid SWA models retain prefix checkpoints across multi-turn coding sessions and hot-swaps.
    #[serde(default)]
    pub swa_full: Option<bool>,
    /// Multi-machine LAN RPC server endpoints (`["192.168.1.50:50052"]` or `["127.0.0.1:50052"]`).
    #[serde(default)]
    pub rpc_peers: Vec<String>,
    /// Optional explicit device list for llama-server (`--device`, e.g. `"Vulkan0,RPC0"`, `"RPC0"`, `"none"`).
    pub device: Option<String>,
    /// Optional explicit tensor split ratios (e.g. `"24,24"` for 4090 + 3090).
    pub tensor_split: Option<String>,
    /// Estimated VRAM footprint in MiB checked against live `nvidia-smi` free VRAM before spawn.
    pub estimated_vram_mib: Option<u64>,
    /// Idle TTL in seconds before RustMesh automatically terminates the worker (`default = 300`).
    pub idle_ttl_secs: Option<u64>,
    /// Optional explicit loopback port (if omitted, picks an available loopback port in `11440..11540`).
    pub port: Option<u16>,
    /// WSL2 distribution name for `wsl_sglang` / `wsl_vllm` (defaults to `"Ubuntu"`).
    pub wsl_distro: Option<String>,
    /// Safe GPU memory fraction for SGLang/vLLM (`0.15..=0.88`, defaults to `0.45` for polite co-tenancy).
    pub gpu_memory_fraction: Option<f32>,
    /// Block SSD page thrashing via `--no-mmap` on llama-server (default `true`).
    pub no_mmap: Option<bool>,
    /// Keep giant 1M-4M KV caches in host RAM (`--no-kv-offload`) while model weights stay on GPU.
    #[serde(default)]
    pub no_kv_offload: Option<bool>,
    /// Wait for `/health` or `/v1/models` HTTP 200 readiness before returning (default `true`).
    pub wait_ready: Option<bool>,
    /// Max seconds to wait for readiness (default `45`).
    pub ready_timeout_secs: Option<u64>,
    /// Betelgeuse / Strata bounded-VRAM MoE hot-expert cache in MiB (v2.0.0; e.g. 2560..16384).
    #[serde(default)]
    pub expert_cache_mib: Option<u64>,
    /// BasinKV host-backed NVFP4 sparse KV hot GPU window in MiB (`--kv-hot-mib`, e.g. 64..256).
    #[serde(default)]
    pub basinkv_hot_kv_mib: Option<u64>,
    /// BasinKV host-RAM budget in MiB (`--kv-host-mib`, e.g. 256..8192 for 16K-512K context).
    #[serde(default)]
    pub basinkv_host_kv_mib: Option<u64>,
    /// Enable host-backed NVFP4 BasinKV for 256K-512K context on bounded VRAM (v2.0.0).
    #[serde(default)]
    pub enable_basinkv: Option<bool>,
    /// Optional Betelgeuse extra GGUF / PLE shard path (`--ple` / `--shard`).
    #[serde(default)]
    pub ple_shard_path: Option<String>,
    /// Optional Betelgeuse packed Muse Glimmer mode (`"base" | "da2" | "agent" | "solo" | "da"`).
    #[serde(default)]
    pub glimmer_mode: Option<String>,
    /// Optional Betelgeuse Glimmer cold BasinKV bit width (`4` WHT4 or `8` INT8).
    #[serde(default)]
    pub glimmer_basin_bits: Option<u8>,
    /// Enable Betelgeuse optional prompt n-gram lookup before DFlash in `--glimmer-mode agent`.
    #[serde(default)]
    pub glimmer_ngram: Option<bool>,
    /// Enable full-precision BF16 word table on Strata v0.2.34 unified engine (reduces KL up to 5.3% on Q4_K_S).
    #[serde(default)]
    pub bf16_word_table: Option<bool>,
    /// OS-aware dynamic KV growth (`--kv-grow`) override for Strata v0.2.34 (auto-enabled on Windows AMD,
    /// kept off on Linux AMD to avoid RX 7900 XT 5/30 startup faults).
    #[serde(default)]
    pub kv_grow: Option<bool>,
    /// Looped-Transformer step count for Strata v0.2.34 (`--loop 2` on `.strata` tiers).
    #[serde(default)]
    pub loop_steps: Option<u8>,
    /// Optional target GPU model override for OS-aware Strata policy synthesis.
    #[serde(default)]
    pub target_gpu_model: Option<String>,
    /// Explicit llama.cpp `-ot` tensor override rules (e.g. `per_layer_token_embd\.weight=CPU`).
    #[serde(default)]
    pub tensor_overrides: Vec<String>,
    /// Auto-offload static multi-GB Per-Layer Embedding / N-Gram lookup tables (`per_layer_token_embd.weight`)
    /// to CPU RAM on `qwen4exp`/`qwen4`/`gemma3n` models so active MoE compute layers stay 100% in VRAM (default `true`).
    #[serde(default)]
    pub auto_cpu_offload_ple: Option<bool>,
    /// FreeToken v0.2.5 KV reserve floor (`--kv-reserve-tokens <N>`, default `8192`).
    #[serde(default)]
    pub freetoken_kv_reserve_tokens: Option<u32>,
    /// FreeToken Windows/WSL2 CUDA pinned host RAM cap (`FREETOKEN_PIN_BUDGET_GB`).
    #[serde(default)]
    pub freetoken_pin_budget_gb: Option<u32>,
    /// Enable transparent WSL2 Linux CUDA bridge on Windows when native `ft.exe` is absent.
    #[serde(default)]
    pub freetoken_wsl_bridge: Option<bool>,
    /// Enable CUDA 13 device-to-device prefill expert hit copies (`--moe-prefill-hit-d2d`).
    #[serde(default)]
    pub freetoken_prefill_hit_d2d: Option<bool>,
    /// Enable FreeToken `--enable-cache-report` and `--enable-timings-report` flags.
    #[serde(default)]
    pub freetoken_timings_report: Option<bool>,
    /// Automatically pair local `mtp-*.gguf` (`mtp`) and `*dflash*.gguf` (`dflash`) sidecars.
    #[serde(default)]
    pub freetoken_auto_spec_sidecar: Option<bool>,
    /// Offload large embedding tables (`--embed-weights host`) on `<= 12 GB` GPUs.
    #[serde(default)]
    pub freetoken_host_embed_low_vram: Option<bool>,
    /// FreeToken v0.2.5 KV & QSA indexer dtype (`"auto" | "fp8" | "nvfp4" | "bf16"`).
    #[serde(default)]
    pub freetoken_kv_cache_dtype: Option<String>,
    /// FreeToken v0.2.5 local multi-GPU Tensor Parallelism (`--tp-size N`).
    #[serde(default)]
    pub freetoken_tp_size: Option<u8>,
    /// Native cross-OS `llama-server` (`b13360+`) `--cpu-moe` full CPU MoE residency flag.
    #[serde(default)]
    pub cpu_moe: Option<bool>,
    /// Native cross-OS `llama-server` (`b13360+`) `--n-cpu-moe N` partial layer CPU MoE offload.
    #[serde(default)]
    pub n_cpu_moe: Option<u32>,
    /// Native cross-OS `llama-server` (`b13360+`) `--moe-cache-mib N` GPU expert LRU cache (splits across `--rpc` GPUs!).
    #[serde(default)]
    pub moe_cache_mib: Option<u32>,
    /// Native cross-OS `llama-server` (`b13360+`) `--moe-cache-cpu-share F` closed-form `q*` CPU miss co-execution share (`0.0..=1.0`).
    #[serde(default)]
    pub moe_cache_cpu_share: Option<f32>,
    /// Native `llama-server` (`b13435+`) `--moe-cache-fit` automatic post-KV/post-draft ClassLRU GPU expert cache fitter (`~4.2x` decode speedup on 16-48 GB GPUs).
    #[serde(default)]
    pub moe_cache_fit: Option<bool>,
    /// Per-device OS compositor/co-tenant safety margin in MiB passed via `-fitt` (`--fit-target`) alongside `--moe-cache-fit`.
    #[serde(default)]
    pub fit_target_mib: Option<u32>,
    /// Optional multimodal projector GGUF path (`--mmproj`).
    #[serde(default)]
    pub mmproj_path: Option<String>,
    /// Keep `--mmproj` vision encoder on CPU (`--no-mmproj-offload`) so VRAM stays available for hot MoE experts.
    #[serde(default)]
    pub no_mmproj_offload: Option<bool>,
    /// Explicit generation CPU thread count (`--threads N`) for CPU/GPU MoE co-execution.
    #[serde(default)]
    pub cpu_threads: Option<u32>,
    /// Optional reversible `.gguf` control-vector path (`--control-vector` / `--control-vector-scaled`),
    /// leaving base model weights on disk 100% untouched.
    #[serde(default)]
    pub control_vector_path: Option<String>,
    /// Optional reversible `.gguf` control-vector strength scale (`-4.0..=4.0`, default `1.0`).
    #[serde(default)]
    pub control_vector_scale: Option<f32>,
    /// Optional inclusive 1-based layer range `(start, end)` for `--control-vector-layer-range`.
    #[serde(default)]
    pub control_vector_layer_range: Option<(u32, u32)>,
    /// Bypass cached hardware speculative micro-gate disables when explicitly benchmarking a drafter.
    #[serde(default)]
    pub force_speculative: Option<bool>,
    /// Skip the post-spawn 24-token speculative micro-gate health probe for this spawn.
    #[serde(default)]
    pub skip_spec_micro_gate: Option<bool>,
    /// Strata v0.2.36 Smart Vision placement override (`"auto" | "cpu" | "gpu"`).
    #[serde(default)]
    pub strata_vision_mode: Option<String>,
    /// Strata v0.2.36 opt-in Host-RAM conversation checkpoint cache (`--conversation-cache-mib N`).
    #[serde(default)]
    pub strata_conversation_cache_mib: Option<u64>,
    /// Strata v0.2.36 multi-GPU peer hot-expert pooling (`--peer-pool`).
    #[serde(default)]
    pub strata_peer_pool: Option<bool>,
    /// Strata v0.2.36 download mirror race policy (`"auto" | "hf" | "modelscope"`, sets `STRATA_SOURCE`).
    #[serde(default)]
    pub strata_source: Option<String>,
    /// Traffic-aware LAN + WAN cooperative split policy (`"auto_traffic_aware"` | `"lan_only"` | `"include_wan_pool"`).
    #[serde(default)]
    pub split_policy: Option<String>,
    /// Optional objective and request shape for model-aware RPC placement.
    #[serde(default)]
    pub split_workload: Option<rustmesh_core::wan_split_planner::SplitWorkload>,
    /// Enable WAN batching. Profiled splits preserve the budgeted slot count,
    /// KV type and draft selection. Manual RPC workers retain the legacy preset.
    #[serde(default)]
    pub wan_amortize: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcPeerProbeResult {
    pub endpoint: String,
    pub reachable: bool,
    pub rtt_ms: Option<f64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuiltLaunchCommand {
    pub engine: RealEngineKind,
    pub program: String,
    pub args: Vec<String>,
    pub loopback_port: u16,
    pub base_url: String,
    pub applied_optimisations: Vec<String>,
    pub resolved_model: String,
    pub rpc_peers: Vec<String>,
}

impl BuiltLaunchCommand {
    /// The estimate includes remote VRAM. Determine local use from the actual
    /// device mask, including RPC-only launches with a nonzero remote budget.
    pub(crate) fn uses_local_hub_gpu(&self) -> bool {
        if self.engine == RealEngineKind::NativeRust {
            return self.args.windows(2).any(|args| {
                args[0] == "--cuda-mib" && args[1].parse::<u64>().is_ok_and(|mib| mib >= 1_024)
            });
        }
        !self.args.windows(2).any(|args| match args[0].as_str() {
            "--n-gpu-layers" | "--gpu-layers" | "-ngl" => args[1] == "0",
            "--device" => excludes_hub_gpu(&args[1], !self.rpc_peers.is_empty()),
            _ => false,
        })
    }

    fn slot_context(&self) -> Option<u32> {
        if self.engine == RealEngineKind::NativeRust {
            return self.args.get(4)?.parse().ok();
        }
        if !matches!(
            self.engine,
            RealEngineKind::LlamaServer | RealEngineKind::LlamaServerRpc
        ) {
            return None;
        }
        let arg = |key: &str| {
            self.args
                .windows(2)
                .find(|a| a[0] == key)?
                .get(1)?
                .parse::<u32>()
                .ok()
        };
        arg("--ctx-size")?.checked_div(arg("--parallel")?)
    }

    pub(crate) fn vision_mmproj_path(&self) -> Option<&str> {
        self.args
            .windows(2)
            .find(|a| a[0] == "--mmproj")
            .map(|a| a[1].as_str())
    }

    pub(crate) fn vision_mmproj_loaded(&self) -> bool {
        self.vision_mmproj_path().is_some()
    }

    pub(crate) fn vision_lifecycle_mode(&self) -> String {
        if self.vision_mmproj_loaded() {
            if self.args.iter().any(|a| a == "--no-mmproj-offload") {
                rustmesh_core::VisionLifecycleMode::CpuOffload
                    .as_str()
                    .to_string()
            } else {
                rustmesh_core::VisionLifecycleMode::PinnedGpu
                    .as_str()
                    .to_string()
            }
        } else {
            rustmesh_core::VisionLifecycleMode::OnDemandZeroVram
                .as_str()
                .to_string()
        }
    }

    pub(crate) fn vision_mmproj_vram_mib(&self) -> u64 {
        let Some(mmproj) = self.vision_mmproj_path() else {
            return 0;
        };
        if self.args.iter().any(|a| a == "--no-mmproj-offload") {
            return 0;
        }
        std::fs::metadata(mmproj)
            .map(|m| m.len().div_ceil(1024 * 1024))
            .unwrap_or(0)
    }
}

pub(crate) fn native_cuda_supported() -> bool {
    cfg!(all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    ))
}

impl SpawnWorkerRequest {
    pub(crate) fn native_cuda(&self) -> bool {
        RealEngineKind::from_str_lossy(&self.engine) == RealEngineKind::NativeRust
            && self
                .device
                .as_deref()
                .is_some_and(|d| d.trim().eq_ignore_ascii_case("cuda"))
    }
}

fn excludes_hub_gpu(devices: &str, has_rpc: bool) -> bool {
    devices.trim().eq_ignore_ascii_case("none")
        || (has_rpc
            && devices.split(',').all(|name| {
                name.trim()
                    .to_ascii_lowercase()
                    .strip_prefix("rpc")
                    .is_some_and(|number| number.parse::<usize>().is_ok())
            }))
}

/// Resolves Strata v0.2.34 OS-aware dynamic KV growth (`--kv-grow`) and Strix Point (`gfx1150`)
/// classification for a target GPU and OS family:
/// - Windows AMD: enables `--kv-grow` (R9700 4-chat 66-67 -> 104-108 tok/s; 890M +6-12% writing).
/// - Linux AMD: keeps upfront KV allocation (avoids RX 7900 XT 5/30 startup faults with `--kv-grow`).
pub fn resolve_strata_v0234_os_policy(
    explicit_kv_grow: Option<bool>,
    gpu_model: &str,
    os_family: &str,
) -> (bool, Option<&'static str>, bool) {
    let class = rustmesh_hw::classify_accelerator(gpu_model, 16_384, os_family);
    let is_strix_point = class == rustmesh_hw::AcceleratorClass::AmdStrixPointUmaGfx1150;
    let is_amd = matches!(
        class,
        rustmesh_hw::AcceleratorClass::AmdRdna4Gfx12
            | rustmesh_hw::AcceleratorClass::AmdStrixHaloUmaGfx1151
            | rustmesh_hw::AcceleratorClass::AmdStrixPointUmaGfx1150
            | rustmesh_hw::AcceleratorClass::AmdRdna3Gfx11
            | rustmesh_hw::AcceleratorClass::AmdRdna2Gfx1030
            | rustmesh_hw::AcceleratorClass::AmdCdna4Gfx950
            | rustmesh_hw::AcceleratorClass::AmdCdna3Gfx942
            | rustmesh_hw::AcceleratorClass::AmdLegacyRocmOrVulkan
    );
    let is_windows = os_family.eq_ignore_ascii_case("windows");
    let is_linux = os_family.eq_ignore_ascii_case("linux");
    match explicit_kv_grow {
        Some(true) => (
            true,
            Some("strata_kv_grow_explicit_enabled"),
            is_strix_point,
        ),
        Some(false) => (false, Some("strata_upfront_kv_explicit"), is_strix_point),
        None if is_amd && is_windows => (
            true,
            Some("strata_windows_amd_kv_grow_enabled"),
            is_strix_point,
        ),
        None if is_amd && is_linux => (
            false,
            Some("strata_linux_amd_upfront_kv_safe"),
            is_strix_point,
        ),
        None => (false, None, is_strix_point),
    }
}

/// Returns the portable runtime path for the persistent hardware-keyed speculative drafter ledger.
pub fn speculative_calibration_ledger_path() -> PathBuf {
    if let Ok(override_path) = std::env::var("RUSTMESH_SPEC_LEDGER_PATH") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    crate::runtime_dir_path().join("speculative_drafter_ledger.json")
}

/// Cross-engine live Prometheus `/metrics` snapshot scraped from managed or attached workers

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedWorkerSummary {
    pub worker_id: String,
    /// Configured per-sequence capacity. Omitted for engines without verified launch geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_tokens_per_slot: Option<u32>,
    pub engine: RealEngineKind,
    pub pid: u32,
    pub port: u16,
    pub base_url: String,
    pub served_model_alias: String,
    pub resolved_model: String,
    pub rpc_peers: Vec<String>,
    pub applied_optimisations: Vec<String>,
    pub estimated_vram_mib: u64,
    pub idle_ttl_secs: u64,
    pub keep_warm: bool,
    pub idle_seconds: u64,
    pub uptime_seconds: u64,
    #[serde(default)]
    pub readiness_elapsed_ms: Option<u64>,
    #[serde(default)]
    pub readiness_timeout_secs: Option<u64>,
    pub ready: bool,
    pub alive: bool,
    pub requests_served: u64,
    pub win32_job_protected: bool,
    pub uses_local_hub_gpu: bool,
    #[serde(default)]
    pub vision_mmproj_loaded: bool,
    #[serde(default)]
    pub vision_lifecycle_mode: String,
    #[serde(default)]
    pub vision_mmproj_vram_mib: u64,
    pub metrics_age_ms: Option<u64>,
    pub last_completion: Option<CompletionMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recent_completions: Option<CompletionWindow>,
    pub live_prompt_tok_s: Option<f64>,
    pub live_decode_tok_s: Option<f64>,
    pub live_kv_cache_usage_pct: Option<f64>,
    pub live_requests_running: Option<u64>,
    pub live_requests_waiting: Option<u64>,
    pub live_prefix_cache_hit_pct: Option<f64>,
}

/// Last completed request, distinct from process-wide Prometheus averages.
/// No model input, user identity or generated content is retained.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionMetrics {
    pub age_ms: u64,
    pub elapsed_ms: f64,
    /// First generated delta (including reasoning and tool calls) and
    /// first non-blank text in the content channel are different events.
    pub first_output_ms: Option<f64>,
    pub first_content_ms: Option<f64>,
    #[serde(default)]
    pub hit_token_limit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_prompt_tokens: Option<u64>,
    pub output_tokens: u64,
    pub output_tok_s: f64,
    pub decode_tok_s: Option<f64>,
    pub prompt_tok_s: Option<f64>,
}

impl CompletionMetrics {
    pub fn measured(
        elapsed: Duration,
        first_output: Option<Duration>,
        tokens: u64,
        decode: Option<f64>,
        prompt: Option<f64>,
    ) -> Option<Self> {
        if elapsed.is_zero() || tokens == 0 {
            return None;
        }
        let valid = |v: &f64| v.is_finite() && *v > 0.0;
        Some(Self {
            age_ms: 0,
            elapsed_ms: elapsed.as_secs_f64() * 1000.0,
            first_output_ms: first_output
                .filter(|v| *v <= elapsed)
                .map(|v| v.as_secs_f64() * 1000.0),
            first_content_ms: None,
            hit_token_limit: false,
            prompt_tokens: None,
            cached_prompt_tokens: None,
            output_tokens: tokens,
            output_tok_s: tokens as f64 / elapsed.as_secs_f64(),
            decode_tok_s: decode.filter(valid),
            prompt_tok_s: prompt.filter(valid),
        })
    }
}

/// Per-process history. Retain timings and reported counts only, never request data.
/// The span includes idle gaps, so it is safe to compare sequential and overlapping
/// requests without adding individual decode rates or counting overlap twice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionWindow {
    pub requests: usize,
    pub output_tokens: u64,
    pub span_ms: f64,
    pub wall_tok_s: f64,
    pub peak_overlap: usize,
    pub length_stops: usize,
    pub timed_texts: usize,
    pub first_text_p50_ms: Option<f64>,
    pub first_text_p95_ms: Option<f64>,
}

struct CompletedInterval {
    start: Duration,
    end: Duration,
    tokens: u64,
    hit_token_limit: bool,
    text_ms: Option<f64>,
}

#[derive(Default)]
struct CompletionHistory {
    rows: std::collections::VecDeque<CompletedInterval>,
    summary: Option<CompletionWindow>,
}

impl CompletionHistory {
    const LIMIT: usize = 32;

    fn record(&mut self, start: Duration, sample: &CompletionMetrics) {
        let Ok(elapsed) = Duration::try_from_secs_f64(sample.elapsed_ms / 1000.0) else {
            return;
        };
        let Some(end) = start.checked_add(elapsed) else {
            return;
        };
        if elapsed.is_zero() || sample.output_tokens == 0 {
            return;
        }
        if self.rows.len() == Self::LIMIT {
            self.rows.pop_front();
        }
        self.rows.push_back(CompletedInterval {
            start,
            end,
            tokens: sample.output_tokens,
            hit_token_limit: sample.hit_token_limit,
            text_ms: sample
                .first_content_ms
                .filter(|t| (0.0..=sample.elapsed_ms).contains(t)),
        });
        // Compute once on completion. The high-frequency status path only clones
        // a fixed-size summary. A single request already has its own card.
        if self.rows.len() < 2 {
            return;
        }
        let mut events = [(Duration::ZERO, false); Self::LIMIT * 2];
        let mut texts = [0.0; Self::LIMIT];
        let mut timed = 0;
        let mut length_stops = 0;
        let mut tokens = 0u64;
        for (i, row) in self.rows.iter().enumerate() {
            let Some(total) = tokens.checked_add(row.tokens) else {
                self.summary = None;
                return;
            };
            tokens = total;
            length_stops += usize::from(row.hit_token_limit);
            events[2 * i] = (row.start, true);
            events[2 * i + 1] = (row.end, false);
            if let Some(ms) = row.text_ms {
                texts[timed] = ms;
                timed += 1;
            }
        }
        // Half-open intervals. Sort completions before starts at equal times.
        let events = &mut events[..2 * self.rows.len()];
        events.sort_unstable();
        let span = events[events.len() - 1].0 - events[0].0;
        let mut active = 0usize;
        let mut peak = 0;
        for &(_, begins) in events.iter() {
            if begins {
                active += 1;
                peak = peak.max(active);
            } else {
                active -= 1;
            }
        }
        texts[..timed].sort_unstable_by(f64::total_cmp);
        let median = (timed > 0).then(|| (texts[(timed - 1) / 2] + texts[timed / 2]) / 2.0);
        self.summary = Some(CompletionWindow {
            requests: self.rows.len(),
            output_tokens: tokens,
            span_ms: span.as_secs_f64() * 1000.0,
            wall_tok_s: tokens as f64 / span.as_secs_f64(),
            peak_overlap: peak,
            length_stops,
            timed_texts: timed,
            first_text_p50_ms: median,
            first_text_p95_ms: (timed >= 20).then(|| texts[(95 * timed).div_ceil(100) - 1]),
        });
    }
}

struct LiveChildWorker {
    worker_id: String,
    engine: RealEngineKind,
    child: Option<Child>,
    pid: u32,
    port: u16,
    base_url: String,
    served_model_alias: String,
    resolved_model: String,
    rpc_peers: Vec<String>,
    applied_optimisations: Vec<String>,
    estimated_vram_mib: u64,
    uses_local_hub_gpu: bool,
    vision_mmproj_loaded: bool,
    vision_lifecycle_mode: String,
    vision_mmproj_vram_mib: u64,
    host_load: bool,
    slot_context: Option<u32>,
    idle_ttl_secs: u64,
    keep_warm: bool,
    started_at: Instant,
    last_activity: Instant,
    ready: bool,
    readiness_window: Option<(Instant, u64)>,
    requests_served: u64,
    win32_job_protected: bool,
    metrics_updated_at: Option<Instant>,
    last_completion: Option<(Instant, CompletionMetrics)>,
    completions: CompletionHistory,
    live_prompt_tok_s: Option<f64>,
    live_decode_tok_s: Option<f64>,
    live_kv_cache_usage_pct: Option<f64>,
    live_requests_running: Option<u64>,
    live_requests_waiting: Option<u64>,
    live_prefix_cache_hit_pct: Option<f64>,
    stderr_log_path: Option<PathBuf>,
}

impl LiveChildWorker {
    fn metrics_fresh(&self) -> bool {
        self.metrics_updated_at
            .is_some_and(|at| at.elapsed() <= Duration::from_secs(5))
    }

    fn apply_metrics(&mut self, snap: &WorkerLiveMetricsSnapshot, sampled: Instant) {
        self.metrics_updated_at = Some(sampled);
        self.live_prompt_tok_s = snap.prompt_tok_s;
        self.live_decode_tok_s = snap.decode_tok_s;
        self.live_kv_cache_usage_pct = snap.kv_cache_usage_pct;
        self.live_requests_running = snap.requests_running;
        self.live_requests_waiting = snap.requests_waiting;
        self.live_prefix_cache_hit_pct = snap.prefix_cache_hit_pct;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutedWorkerTarget {
    pub worker_id: String,
    pub engine: RealEngineKind,
    pub pid: u32,
    pub base_url: String,
    pub served_model_alias: String,
    pub rpc_peers: Vec<String>,
    pub applied_optimisations: Vec<String>,
    #[serde(default)]
    pub uses_local_hub_gpu: bool,
    #[serde(default)]
    pub vision_mmproj_loaded: bool,
    #[serde(default)]
    pub vision_lifecycle_mode: String,
    #[serde(default)]
    pub resolved_model: String,
}

struct SpawnReservation {
    host_load: bool,
    gpu_load: bool,
    port: u16,
    rpc_peers: Vec<String>,
}

/// Owns and supervises real local/WSL2/RPC inference worker OS processes.
pub struct RealProcessSupervisor {
    workers: BTreeMap<String, LiveChildWorker>,
    /// Own the worker ID, loopback port and RPC endpoints throughout unlocked startup.
    reserved_spawns: BTreeMap<String, SpawnReservation>,
    /// Exclusive until a peer acknowledges the RPC restart or the operation ends.
    rpc_restarts: std::collections::BTreeSet<String>,
    /// FIFO ring of the most recent exited/stopped worker stderr tails (capped at 64) so
    /// `wait_for_worker_ready` and mid-flight inference routing never lose freshly stopped
    /// alphabetically-early worker IDs (e.g. `auto-*`, `sp-managed-1*`) to `"worker_not_found"`.
    last_exited_stderr: VecDeque<(String, String)>,
    /// Timestamp of the most recent local-GPU child stop so background Patrol cycles ignore
    /// transient 1-4s pre-teardown NVML snapshots while CUDA frees physical pages.
    last_local_stop_at: Option<Instant>,
}

impl Default for RealProcessSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RealProcessSupervisor {
    fn drop(&mut self) {
        self.kill_all();
    }
}

/// A worker name and loopback port may both be reused after a stop.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkerInstance {
    started_at: Instant,
    pid: u32,
    port: u16,
}

impl LiveChildWorker {
    fn instance(&self) -> WorkerInstance {
        WorkerInstance {
            started_at: self.started_at,
            pid: self.pid,
            port: self.port,
        }
    }
}

/// This guard travels in the blocking launch result. Dropping a cancelled
/// request or its uncollected join result releases only that launch.
#[must_use]
pub struct PendingWorkerReadinessGuard {
    supervisor: std::sync::Arc<std::sync::Mutex<RealProcessSupervisor>>,
    worker_id: String,
    instance: WorkerInstance,
    disarmed: bool,
}

impl PendingWorkerReadinessGuard {
    fn arm(
        supervisor: &std::sync::Arc<std::sync::Mutex<RealProcessSupervisor>>,
        worker: &LiveChildWorker,
    ) -> Self {
        Self {
            supervisor: supervisor.clone(),
            worker_id: worker.worker_id.clone(),
            instance: worker.instance(),
            disarmed: false,
        }
    }

    pub(crate) fn instance(&self) -> WorkerInstance {
        self.instance
    }

    pub(crate) async fn wait(&self, client: &reqwest::Client, timeout: u64) -> Result<(), String> {
        let timeout = metrics::clamp_worker_ready_timeout_secs(timeout);
        {
            let mut sup = self.supervisor.lock().unwrap_or_else(|p| p.into_inner());
            let w = sup
                .workers
                .get_mut(&self.worker_id)
                .filter(|w| w.instance() == self.instance)
                .ok_or("Worker disappeared before readiness checks")?;
            w.readiness_window = Some((Instant::now(), timeout));
        }
        let mut result = wait_for_worker_ready_async(client, self.instance.port, timeout, || {
            self.check_alive_async()
        })
        .await;
        if result.is_ok() {
            result = self.check_native_identity(client).await;
        }
        if let Some(w) = self
            .supervisor
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .workers
            .get_mut(&self.worker_id)
            .filter(|w| w.instance() == self.instance)
        {
            w.readiness_window = None;
        }
        result
    }

    async fn check_native_identity(&self, client: &reqwest::Client) -> Result<(), String> {
        let expected = {
            let sup = self.supervisor.lock().unwrap_or_else(|p| p.into_inner());
            let w = sup
                .workers
                .get(&self.worker_id)
                .filter(|w| w.instance() == self.instance)
                .ok_or("Native worker changed before identity verification")?;
            (w.engine == RealEngineKind::NativeRust)
                .then_some((w.uses_local_hub_gpu, w.estimated_vram_mib))
        };
        let Some((cuda, budget_mib)) = expected else {
            return Ok(());
        };
        let url = format!("http://127.0.0.1:{}/health", self.instance.port);
        let response = client
            .get(&url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .map_err(|_| "Native worker identity request failed")?;
        if !response.status().is_success() || response.url().as_str() != url {
            return Err("Native worker identity endpoint changed".into());
        }
        let health: Value = response
            .json()
            .await
            .map_err(|_| "Invalid native worker identity")?;
        if health["pid"].as_u64() != Some(u64::from(self.instance.pid))
            || health["native_execution"].as_str() != Some(if cuda { "cuda" } else { "cpu" })
        {
            return Err("Native worker PID or execution backend does not match its launch".into());
        }
        if cuda {
            let info = &health["native_cuda"];
            if info["budget_mib"].as_u64() != Some(budget_mib)
                || !info["resident_bytes"]
                    .as_u64()
                    .is_some_and(|n| n > 0 && n <= budget_mib.saturating_mul(1 << 20))
                || info["matrices"].as_u64().unwrap_or_default() == 0
                || info["device_name"]
                    .as_str()
                    .unwrap_or_default()
                    .trim()
                    .is_empty()
            {
                return Err(
                    "Native CUDA allocations or device did not match the requested budget".into(),
                );
            }
        }
        if !self.check_alive_async().await.0 {
            return Err("Native worker exited during identity verification".into());
        }
        Ok(())
    }

    async fn check_alive_async(&self) -> (bool, String) {
        let sup = std::sync::Arc::clone(&self.supervisor);
        let wid = self.worker_id.clone();
        let inst = self.instance;
        tokio::task::spawn_blocking(move || {
            let mut s = sup.lock().unwrap_or_else(|p| p.into_inner());
            if s.workers.get(&wid).is_some_and(|w| w.instance() != inst) {
                return (false, "worker_replaced_during_startup".into());
            }
            s.check_worker_alive_and_stderr(&wid)
        })
        .await
        .unwrap_or_else(|_| (false, "check_alive_task_panicked".into()))
    }

    #[cfg(test)]
    fn check_alive(&self) -> (bool, String) {
        let mut sup = self.supervisor.lock().unwrap_or_else(|p| p.into_inner());
        if sup
            .workers
            .get(&self.worker_id)
            .is_some_and(|w| w.instance() != self.instance)
        {
            return (false, "worker_replaced_during_startup".into());
        }
        sup.check_worker_alive_and_stderr(&self.worker_id)
    }

    /// Cleanly aborts an unready worker off the Tokio async worker thread via `spawn_blocking`
    /// so OS process termination and stderr unlink never stall Tokio timers or HTTP handlers.
    pub(crate) async fn abort_off_thread(mut self) {
        if self.disarmed {
            return;
        }
        self.disarmed = true;
        let sup = std::sync::Arc::clone(&self.supervisor);
        let wid = self.worker_id.clone();
        let inst = self.instance;
        let _ = tokio::task::spawn_blocking(move || {
            let mut s = sup.lock().unwrap_or_else(|p| p.into_inner());
            if s.workers
                .get(&wid)
                .is_some_and(|w| w.instance() == inst && !w.ready)
            {
                let _ = s.stop_worker(&wid);
            }
        })
        .await;
    }

    pub(crate) fn mark_ready_and_disarm(mut self, alias: Option<&str>) -> bool {
        let mut sup = self.supervisor.lock().unwrap_or_else(|p| p.into_inner());
        let Some(worker) = sup.workers.get_mut(&self.worker_id) else {
            return false;
        };
        if worker.instance() != self.instance
            || !worker
                .child
                .as_mut()
                .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
        {
            return false;
        }
        if let Some(name) = alias {
            sup.update_served_model_alias(&self.worker_id, name);
        }
        sup.mark_ready(&self.worker_id, true);
        self.disarmed = true;
        true
    }
}

impl Drop for PendingWorkerReadinessGuard {
    fn drop(&mut self) {
        if !self.disarmed {
            let sup = std::sync::Arc::clone(&self.supervisor);
            let wid = self.worker_id.clone();
            let inst = self.instance;
            let cleanup = move || {
                let mut s = sup.lock().unwrap_or_else(|p| p.into_inner());
                if s.workers
                    .get(&wid)
                    .is_some_and(|w| w.instance() == inst && !w.ready)
                {
                    let _ = s.stop_worker(&wid);
                }
            };
            // Never run synchronous process termination or mutex waits on a Tokio async worker thread.
            if tokio::runtime::Handle::try_current().is_ok() {
                let _ = std::thread::Builder::new()
                    .name("rustmesh-worker-abort".into())
                    .spawn(cleanup);
            } else {
                cleanup();
            }
        }
    }
}

fn worker_summary(w: &LiveChildWorker, alive: bool) -> ManagedWorkerSummary {
    ManagedWorkerSummary {
        worker_id: w.worker_id.clone(),
        context_tokens_per_slot: w.slot_context.filter(|n| *n > 0),
        engine: w.engine,
        pid: w.pid,
        port: w.port,
        base_url: w.base_url.clone(),
        served_model_alias: w.served_model_alias.clone(),
        resolved_model: w.resolved_model.clone(),
        rpc_peers: w.rpc_peers.clone(),
        applied_optimisations: w.applied_optimisations.clone(),
        estimated_vram_mib: w.estimated_vram_mib,
        idle_ttl_secs: w.idle_ttl_secs,
        keep_warm: w.keep_warm,
        idle_seconds: w.last_activity.elapsed().as_secs(),
        uptime_seconds: w.started_at.elapsed().as_secs(),
        readiness_elapsed_ms: w
            .readiness_window
            .map(|(start, _)| u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)),
        readiness_timeout_secs: w.readiness_window.map(|(_, secs)| secs),
        ready: w.ready && alive,
        alive,
        requests_served: w.requests_served,
        win32_job_protected: w.win32_job_protected,
        uses_local_hub_gpu: w.uses_local_hub_gpu,
        vision_mmproj_loaded: w.vision_mmproj_loaded,
        vision_lifecycle_mode: w.vision_lifecycle_mode.clone(),
        vision_mmproj_vram_mib: w.vision_mmproj_vram_mib,
        metrics_age_ms: w
            .metrics_updated_at
            .map(|at| u64::try_from(at.elapsed().as_millis()).unwrap_or(u64::MAX)),
        last_completion: w
            .last_completion
            .as_ref()
            .map(|(when, sample)| CompletionMetrics {
                age_ms: u64::try_from(when.elapsed().as_millis()).unwrap_or(u64::MAX),
                ..sample.clone()
            }),
        recent_completions: w.completions.summary.clone(),
        live_prompt_tok_s: w.live_prompt_tok_s,
        live_decode_tok_s: w.live_decode_tok_s,
        live_kv_cache_usage_pct: w.live_kv_cache_usage_pct,
        live_requests_running: w.live_requests_running,
        live_requests_waiting: w.live_requests_waiting,
        live_prefix_cache_hit_pct: w.live_prefix_cache_hit_pct,
    }
}

#[cfg(test)]
pub(crate) static ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests;
