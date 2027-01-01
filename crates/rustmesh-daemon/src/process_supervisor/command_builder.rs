//! Loopback port allocation and multi-engine CLI launch specification synthesis.

use std::net::{SocketAddr, TcpStream};

use super::command_builder_moe::windows_path_to_wsl;
use super::*;

/// Fast loopback active-listener probe + bindability check (guards against BSD/macOS `SO_REUSEADDR`
/// allowing `127.0.0.1:<port>` bind while another daemon already listens on `0.0.0.0:<port>`).
/// Uses a tight 5ms loopback timeout (local SYN-ACK completes in <0.2ms) so port probing never
/// stalls the supervisor lock on Windows when scanning unused ports.
pub fn is_loopback_port_available(port: u16) -> bool {
    if port < 1024 {
        return false;
    }
    TcpStream::connect_timeout(
        &SocketAddr::from(([127, 0, 0, 1], port)),
        Duration::from_millis(5),
    )
    .is_err()
        && TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// Enables unified KV cache (`--kv-unified` + `--cache-reuse 0`) consistently on `llama.cpp >= b13435`
/// for all slot counts (`parallel >= 1`) so cross-slot prompt sharing is never disabled and workers
/// never emit `prompt sharing between slots is disabled: it needs --kv-unified`.
pub(crate) fn should_enable_kv_unified(parallel: u32, probed_build: Option<u64>) -> bool {
    parallel >= 1 && probed_build.unwrap_or(13_525) >= 13_435
}

/// Enables full-size Sliding Window Attention KV cache (`--swa-full`) on `llama.cpp >= b13435`
/// so hybrid SWA models retain full prefix checkpoints across multi-turn coding sessions and
/// cluster hot-swaps instead of forcing redundant prompt reprocessing.
///
/// Automatically guards against VRAM explosions on ultra-long contexts (`ctx > 32,768` or
/// `--no-kv-offload`): expanding 25+ SWA layers from a ~1.5K window to 131K–262K inflates KV
/// buffers by 40x–170x and can exhaust a 24 GiB GPU. Explicit caller overrides (`Some(true)` /
/// `Some(false)`) are always honoured.
pub(crate) fn should_enable_swa_full(
    probed_build: Option<u64>,
    swa_full_override: Option<bool>,
    ctx_tokens: u32,
    no_kv_offload: bool,
) -> bool {
    swa_full_override.unwrap_or_else(|| {
        probed_build.unwrap_or(13_525) >= 13_435 && !no_kv_offload && ctx_tokens <= 32_768
    })
}

/// Filters `--spec-type` tokens when NO `--model-draft` (`ctx_other`) is paired.
/// Permits strictly model-free n-gram speculative drafters and rejects all `draft-*` modes
/// (`draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-eagle3`, `draft-mtp`, `draft-simple`)
/// so `llama-server` never logs `dflash requires ctx_other to be set`.
pub(crate) fn filter_model_free_spec_tokens(raw_spec: &str) -> Vec<&str> {
    raw_spec
        .split(',')
        .map(str::trim)
        .filter(|tok| {
            matches!(
                *tok,
                "ngram-mod" | "ngram-map-k4v" | "ngram-map-k" | "ngram-simple" | "ngram-cache"
            )
        })
        .collect()
}

/// Real-silicon Apple Silicon Metal FlashAttention law (`llama.cpp b13559` on `Apple M6` Metal 4):
/// Mismatched KV cache types (`type_k != type_v`, e.g. `f16/q8_0` = `6.34 tok/s`, `q8_0/f16` = `9.38 tok/s`)
/// trigger a `2.6x-4.0x` Metal decode fallback cliff versus symmetric types (`q8_0/q8_0` = `24.50 tok/s`,
/// `q4_0/q4_0` = `24.70 tok/s`, `f16/f16` = `25.40 tok/s`). Enforce `k == v` on Apple Metal.
pub fn enforce_symmetric_metal_kv_quant<'a>(
    is_apple_metal: bool,
    k: &'a str,
    v: &'a str,
) -> (&'a str, &'a str) {
    if is_apple_metal && !k.eq_ignore_ascii_case(v) {
        (k, k)
    } else {
        (k, v)
    }
}

/// Decides whether `--poll 100` busy-spin CPU thread polling may be emitted for `llama-server`:
/// suppressed on macOS (wastes unified thermal/power budget alongside Metal) and whenever
/// `has_cpu_coexec` was triggered solely by static `per_layer_token_embd` overrides.
pub fn should_emit_cpu_busy_poll(
    is_macos: bool,
    clean_peers_empty: bool,
    req: &SpawnWorkerRequest,
) -> bool {
    if !clean_peers_empty || is_macos {
        return false;
    }
    !(req.cpu_moe != Some(true)
        && req.n_cpu_moe.unwrap_or(0) == 0
        && req.cpu_threads.filter(|&t| t >= 1).is_none())
}

/// Returns an OS- and WDDM-safe `-fitt` (`--fit-target`) free-VRAM headroom target in MiB
/// when `--moe-cache-fit` is explicitly requested on `llama-server`. On Windows WDDM, reserves
/// at least 4,096 MiB on >=16 GiB GPUs (or 25% of VRAM on smaller cards) so `llama-server`
/// never crosses the WDDM physical watermark into shared system RAM.
pub fn wddm_safe_moe_cache_fit_target_mib(
    os_family: &str,
    total_vram_mib: u64,
    free_vram_mib: u64,
) -> u32 {
    if os_family.trim().eq_ignore_ascii_case("windows") {
        let desired: u64 = if total_vram_mib >= 16_384 {
            (total_vram_mib / 6).max(4_096)
        } else if total_vram_mib > 0 {
            (total_vram_mib / 4).clamp(2_048, 4_096)
        } else {
            4_096
        };
        let bounded = if free_vram_mib > 4_096 {
            desired.min(free_vram_mib.saturating_sub(2_048))
        } else {
            desired
        };
        bounded.clamp(2_048, 32_768) as u32
    } else {
        rustmesh_core::os_default_moe_cache_fit_target_mib(os_family)
    }
}

#[test]
fn kv_unified_and_model_free_spec_token_guards() {
    // Both single-slot (e.g. Glimmer/compact) and multi-slot workers on b13435+ must enable --kv-unified
    assert!(should_enable_kv_unified(1, Some(13_435)));
    assert!(should_enable_kv_unified(1, Some(13_563)));
    assert!(should_enable_kv_unified(4, Some(13_563)));
    assert!(should_enable_kv_unified(1, None));
    assert!(!should_enable_kv_unified(4, Some(13_360)));
    assert!(!should_enable_kv_unified(0, Some(13_563)));

    // Full-size SWA KV retention (--swa-full) auto-enables on b13435+ for bounded contexts
    // (<= 32K, GPU-resident KV) so 131K-262K hybrid SWA workers never explode VRAM, while
    // always honouring explicit caller overrides.
    assert!(should_enable_swa_full(Some(13_435), None, 8_192, false));
    assert!(should_enable_swa_full(Some(13_721), None, 32_768, false));
    assert!(should_enable_swa_full(None, None, 16_384, false));
    assert!(!should_enable_swa_full(Some(13_721), None, 65_536, false));
    assert!(!should_enable_swa_full(Some(13_721), None, 262_144, false));
    assert!(!should_enable_swa_full(Some(13_721), None, 16_384, true));
    assert!(!should_enable_swa_full(Some(13_360), None, 8_192, false));
    assert!(!should_enable_swa_full(Some(13_721), Some(false), 8_192, false));
    assert!(should_enable_swa_full(Some(13_360), Some(true), 262_144, false));

    // Without --model-draft (ctx_other), draft-* spec modes MUST be stripped while n-gram modes pass
    assert!(filter_model_free_spec_tokens("draft-dflash").is_empty());
    assert!(filter_model_free_spec_tokens("draft-dflash2,draft-mtp,draft-eagle3,draft-simple").is_empty());
    assert_eq!(
        filter_model_free_spec_tokens("draft-dflash,ngram-mod,ngram-map-k4v"),
        vec!["ngram-mod", "ngram-map-k4v"]
    );
}

#[test]
fn wddm_safe_fit_target_reserves_at_least_4gib_on_windows_24gb_gpu() {
    let win_24g = wddm_safe_moe_cache_fit_target_mib("windows", 24_564, 20_480);
    assert!(win_24g >= 4_096, "expected >= 4096 MiB on Windows 24GB GPU, got {win_24g}");
    let win_32g = wddm_safe_moe_cache_fit_target_mib("windows", 32_768, 28_000);
    assert!(win_32g >= 4_096, "expected >= 4096 MiB on Windows 32GB GPU, got {win_32g}");
    let win_8g = wddm_safe_moe_cache_fit_target_mib("windows", 8_192, 6_500);
    assert!((2_048..=4_096).contains(&win_8g));
    assert_eq!(wddm_safe_moe_cache_fit_target_mib("linux", 24_564, 22_000), 1_536);
}

// A caller may request more decode threads than the automatic prefill
// limit on a many-core machine. Limit the heuristic before applying the
// caller's minimum so no input can produce a reversed clamp interval.
fn batch_threads(cpu: &rustmesh_hw::CpuCoreTopology, decode: u32) -> u32 {
    cpu.recommended_batch_threads()
        .max((decode.saturating_mul(3) / 2).min(64))
        .max(decode)
}

#[test]
fn prefill_covers_every_supported_decode_count() {
    let cpu = rustmesh_hw::detect_cpu_core_topology();
    for decode in 1..=256 {
        let batch = batch_threads(&cpu, decode);
        assert!((decode..=decode.max(64)).contains(&batch));
        assert!(batch >= cpu.recommended_batch_threads());
    }
}

#[test]
fn native_launch_admission_preserves_cpu_and_explicit_cuda() -> Result<(), String> {
    let native = || SpawnWorkerRequest {
        engine: "rustmesh_native".into(),
        ..Default::default()
    };
    let mut req = native();
    RealProcessSupervisor::normalise_native_request(&mut req)?;
    assert_eq!(
        (req.n_gpu_layers, req.parallel_slots, req.estimated_vram_mib),
        (Some(0), Some(1), Some(0))
    );
    assert_eq!(req.device.as_deref(), Some("none"));
    assert_eq!(req.spec_type.as_deref(), Some("none"));
    let mut cuda = SpawnWorkerRequest {
        device: Some("cuda".into()),
        estimated_vram_mib: Some(2_048),
        ..native()
    };
    if native_cuda_supported() {
        RealProcessSupervisor::normalise_native_request(&mut cuda)?;
        RealProcessSupervisor::normalise_native_request(&mut cuda)?;
        assert!(cuda.native_cuda());
        assert_eq!(cuda.n_gpu_layers, None);
        assert_eq!(cuda.estimated_vram_mib, Some(2_048));
    } else {
        assert!(RealProcessSupervisor::normalise_native_request(&mut cuda).is_err());
    }
    for rejected in [
        SpawnWorkerRequest {
            moe_cache_cpu_share: Some(0.5),
            ..native()
        },
        SpawnWorkerRequest {
            freetoken_tp_size: Some(2),
            ..native()
        },
        SpawnWorkerRequest {
            n_gpu_layers: Some(1),
            ..native()
        },
        SpawnWorkerRequest {
            device: Some("GPU0".into()),
            ..native()
        },
        SpawnWorkerRequest {
            rpc_peers: vec!["localhost:12345".into()],
            ..native()
        },
        SpawnWorkerRequest {
            parallel_slots: Some(2),
            ..native()
        },
        SpawnWorkerRequest {
            spec_type: Some("ngram".into()),
            ..native()
        },
        SpawnWorkerRequest {
            context_tokens: Some(0),
            ..native()
        },
        SpawnWorkerRequest {
            cpu_threads: Some(0),
            ..native()
        },
        SpawnWorkerRequest {
            device: Some("cuda".into()),
            ..native()
        },
        SpawnWorkerRequest {
            device: Some("cuda".into()),
            estimated_vram_mib: Some(1_023),
            ..native()
        },
        SpawnWorkerRequest {
            device: Some("cuda".into()),
            estimated_vram_mib: Some(2_048),
            n_gpu_layers: Some(0),
            ..native()
        },
    ] {
        assert!(RealProcessSupervisor::normalise_native_request(&mut rejected.clone()).is_err());
    }
    let mut legacy = SpawnWorkerRequest::default();
    RealProcessSupervisor::normalise_native_request(&mut legacy)?;
    assert_eq!(legacy.parallel_slots, None);
    assert_eq!(
        RealEngineKind::from_str_lossy(""),
        RealEngineKind::LlamaServer
    );
    Ok(())
}

impl RealProcessSupervisor {
    /// CPU is the native default. CUDA requires an explicit allocation budget.
    pub(crate) fn normalise_native_request(req: &mut SpawnWorkerRequest) -> Result<(), String> {
        if RealEngineKind::from_str_lossy(&req.engine) != RealEngineKind::NativeRust {
            return Ok(());
        }
        let cuda = req.native_cuda();
        if cuda
            && (!native_cuda_supported()
                || req.n_gpu_layers.is_some()
                || !req
                    .estimated_vram_mib
                    .is_some_and(|n| (1_024..=u64::MAX / (1 << 20)).contains(&n)))
        {
            return Err("Native CUDA requires a supported Windows/Linux x86-64 host, device=cuda and estimated_vram_mib >= 1024, without n_gpu_layers.".into());
        }
        if req.moe_cache_mib.is_some_and(|v| v != 0)
            || req.moe_cache_fit == Some(true)
            || req.moe_cache_cpu_share.is_some()
            || req.cpu_moe == Some(true)
            || req.n_cpu_moe.is_some_and(|v| v != 0)
            || req.freetoken_tp_size.is_some_and(|v| v != 1)
        {
            return Err("Native expert placement does not accept engine-specific MoE cache, CPU layer or tensor parallel overrides.".into());
        }
        if !req.rpc_peers.is_empty()
            || (!cuda && req.n_gpu_layers.is_some_and(|n| n != 0))
            || (!cuda
                && req
                    .device
                    .as_deref()
                    .is_some_and(|d| !d.trim().eq_ignore_ascii_case("none")))
            || req.parallel_slots.is_some_and(|n| n != 1)
            || (!cuda && req.estimated_vram_mib.is_some_and(|n| n != 0))
            || req.tensor_split.is_some()
            || !req.tensor_overrides.is_empty()
            || req.draft_model_path.is_some()
            || req.mmproj_path.is_some()
            || req.control_vector_path.is_some()
            || req
                .spec_type
                .as_deref()
                .is_some_and(|s| !s.trim().eq_ignore_ascii_case("none"))
            || req.speculative_draft_max.is_some_and(|n| n != 0)
            || req.split_workload.as_ref().is_some_and(|w| w.cooperative)
            || req.chunked_prefill_tokens.is_some()
            || req.wan_amortize == Some(true)
            || req
                .kv_cache_quant
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_some_and(|s| {
                    !matches!(
                        s.to_ascii_lowercase().as_str(),
                        "auto" | "f32" | "q8_0" | "q8" | "horizon_l4" | "hkv" | "horizon"
                    )
                })
        {
            return Err("rustmesh_native supports one greedy slot with f32, q8_0, or horizon_l4 KV, without RPC, chunked-prefill, draft, projector or control-vector options.".into());
        }
        if req.context_tokens == Some(0) || req.cpu_threads == Some(0) {
            return Err("Native context and thread count must be positive.".into());
        }
        req.n_gpu_layers = if cuda { None } else { Some(0) };
        req.device = Some(if cuda { "cuda" } else { "none" }.into());
        req.parallel_slots = Some(1);
        if !cuda {
            req.estimated_vram_mib = Some(0);
        }
        req.spec_type = Some("none".into());
        let resolved_kv = req
            .kv_cache_quant
            .as_deref()
            .and_then(|s| rustmesh_core::native::KvCacheQuant::parse(s).ok())
            .unwrap_or_default()
            .as_str()
            .to_string();
        req.kv_cache_quant = Some(resolved_kv);
        Ok(())
    }

    fn build_native_launch(
        req: &SpawnWorkerRequest,
        port: u16,
    ) -> Result<BuiltLaunchCommand, String> {
        let mut req = req.clone();
        Self::normalise_native_request(&mut req)?;
        let model = resolve_gguf_model_path(&req.model)?;
        let alias = req
            .served_model_alias
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&req.model);
        validate_safe_cli_value_arg("model", &model)?;
        validate_safe_cli_value_arg("served_model_alias", alias)?;
        let program = std::env::current_exe()
            .map_err(|e| format!("Could not resolve native worker executable: {e}"))?;
        if !program.is_file() || port < 1024 {
            return Err(
                "Native worker requires a valid current executable and unprivileged loopback port."
                    .into(),
            );
        }
        let context = req.context_tokens.unwrap_or(8_192);
        let available = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let threads = req
            .cpu_threads
            .unwrap_or_else(|| rustmesh_hw::detect_cpu_core_topology().recommended_decode_threads())
            .clamp(1, u32::try_from(available).unwrap_or(u32::MAX));
        let mut args = vec![
            "--native-worker".into(),
            model.clone(),
            alias.into(),
            port.to_string(),
            context.to_string(),
            threads.to_string(),
        ];
        let kv_quant_str = req.kv_cache_quant.as_deref().unwrap_or("f32");
        let mut applied = vec![
            "greedy_sampling=on".into(),
            "parallel_slots=1".into(),
            format!("kv_cache_type={kv_quant_str}"),
            format!("cpu_threads={threads}"),
        ];
        if kv_quant_str != "f32" {
            args.extend(["--kv-quant".into(), kv_quant_str.to_string()]);
        }
        if req.native_cuda() {
            let mib = req.estimated_vram_mib.ok_or("Missing native CUDA budget")?;
            args.extend(["--cuda-mib".into(), mib.to_string()]);
            applied.extend([
                "rustmesh_native_cuda=on".into(),
                format!("cuda_budget_mib={mib}"),
            ]);
        } else {
            applied.push("rustmesh_native_cpu=on".into());
        }
        Ok(BuiltLaunchCommand {
            engine: RealEngineKind::NativeRust,
            program: program.to_string_lossy().into_owned(),
            args,
            loopback_port: port,
            base_url: format!("http://127.0.0.1:{port}/v1"),
            applied_optimisations: applied,
            resolved_model: model,
            rpc_peers: Vec::new(),
        })
    }

    /// Allocates an unused loopback TCP port in `11440..11540` (or validates explicit port).
    pub fn allocate_loopback_port(&self, requested: Option<u16>) -> Result<u16, String> {
        if let Some(p) = requested {
            if p < 1024 {
                return Err(format!("Refusing privileged port {p}; choose >= 1024."));
            }
            if self.workers.values().any(|w| w.port == p)
                || self.reserved_spawns.values().any(|slot| slot.port == p)
            {
                return Err(format!(
                    "Port {p} is already owned by an active RustMesh worker."
                ));
            }
            if TcpStream::connect_timeout(
                &SocketAddr::from(([127, 0, 0, 1], p)),
                Duration::from_millis(5),
            )
            .is_ok()
            {
                return Err(format!(
                    "Requested loopback port 127.0.0.1:{p} is unavailable: an active listener is already bound."
                ));
            }
            TcpListener::bind(("127.0.0.1", p)).map_err(|e| {
                format!("Requested loopback port 127.0.0.1:{p} is unavailable: {e}")
            })?;
            return Ok(p);
        }
        // Round-robin across `11440..11540` instead of always picking `11440` first so newly
        // spawned workers never immediately collide with stale HTTP/1.1 keep-alive sockets left
        // behind by a recently stopped worker on the same loopback port.
        static NEXT_PORT_OFFSET: std::sync::atomic::AtomicU16 =
            std::sync::atomic::AtomicU16::new(0);
        const PORT_SPAN: u16 = 100;
        let start = NEXT_PORT_OFFSET.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % PORT_SPAN;
        for step in 0..PORT_SPAN {
            let port = 11440u16 + ((start + step) % PORT_SPAN);
            if self.workers.values().any(|w| w.port == port)
                || self.reserved_spawns.values().any(|slot| slot.port == port)
            {
                continue;
            }
            if is_loopback_port_available(port) {
                return Ok(port);
            }
        }
        Err("No free loopback worker ports in 11440..11540.".to_string())
    }

    /// Synthesises the exact real CLI invocation for the selected engine & frontier parameters.
    #[cfg(test)]
    pub fn build_launch_command(
        &self,
        req: &SpawnWorkerRequest,
        port: u16,
    ) -> Result<BuiltLaunchCommand, String> {
        Self::build_launch_command_static(req, port)
    }

    /// Lock-free CLI launch synthesis so worker spawns never hold `st.supervisor` during binary/GGUF checks.
    #[cfg(test)]
    pub fn build_launch_command_static(
        req: &SpawnWorkerRequest,
        port: u16,
    ) -> Result<BuiltLaunchCommand, String> {
        Self::build_launch_command_with_free_vram(req, port, None)
    }

    pub fn build_launch_command_with_free_vram(
        req: &SpawnWorkerRequest,
        port: u16,
        live_free_vram_mib: Option<u64>,
    ) -> Result<BuiltLaunchCommand, String> {
        let engine = RealEngineKind::from_str_lossy(&req.engine);
        if engine == RealEngineKind::NativeRust {
            return Self::build_native_launch(req, port);
        }
        let (hw_gpu, hw_vram_mib) = detect_best_local_accelerator();
        let hw_tuning = synthesize_accelerator_tuning(&hw_gpu, hw_vram_mib, std::env::consts::OS);
        let free_vram_mib = live_free_vram_mib.unwrap_or_else(|| {
            if hw_tuning.supports_unified_memory_zero_copy {
                let cap_mib =
                    (hw_vram_mib.saturating_mul(hw_tuning.max_safe_vram_pct as u64)) / 100;
                let free_ram = rustmesh_hw::detect_host_free_ram_mib();
                let used_ram = hw_vram_mib.saturating_sub(free_ram);
                cap_mib.saturating_sub(used_ram).min(free_ram)
            } else {
                hw_vram_mib
            }
        });
        // A model-aware split already budgeted its slots and sidecars. Keep the
        // legacy WAN preset for explicitly targeted, unprofiled workers only.
        let profiled = engine == RealEngineKind::LlamaServerRpc && req.split_workload.is_some();
        let wan_batching = req.wan_amortize == Some(true);
        let wan_amortization_active = wan_batching && !profiled;
        let raw_ctx = req.context_tokens.unwrap_or(8_192).clamp(2_048, 4_194_304);
        let ctx = snap_context_bucket(raw_ctx);
        let parallel = req.parallel_slots.unwrap_or(4).clamp(1, 16);
        let default_chunk = if wan_amortization_active {
            512
        } else {
            hw_tuning.recommended_ubatch_tokens
        };
        let ubatch = req
            .chunked_prefill_tokens
            .unwrap_or(default_chunk)
            .clamp(128, 2_048);
        let batch_size = if wan_batching {
            1_024.max(ubatch)
        } else {
            ubatch.max(hw_tuning.recommended_batch_tokens)
        };
        let ngl = req.n_gpu_layers.unwrap_or(999);
        let no_mmap = req
            .no_mmap
            .unwrap_or(!hw_tuning.supports_unified_memory_zero_copy);
        let alias = req
            .served_model_alias
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&req.model)
            .to_string();
        validate_safe_cli_value_arg("model", &req.model)?;
        validate_safe_cli_value_arg("served_model_alias", &alias)?;
        if let Some(draft) = req
            .draft_model_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            validate_safe_cli_value_arg("draft_model_path", draft)?;
        }
        if let Some(mmproj) = req
            .mmproj_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            validate_safe_cli_value_arg("mmproj_path", mmproj)?;
        }
        if let Some(cvec) = req
            .control_vector_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            validate_safe_cli_value_arg("control_vector_path", cvec)?;
        }
        let mut applied = vec![format!(
            "auto_hw_probe={} ({} env vars)",
            hw_tuning.recommended_backend,
            hw_tuning.env_vars.len()
        )];

        // Enforce strict loopback host:port format on RPC peers (reject shell metacharacters)
        let mut clean_peers = Vec::new();
        for peer in &req.rpc_peers {
            let trimmed = peer.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !is_safe_host_port(trimmed) {
                return Err(format!(
                    "Invalid RPC peer endpoint '{trimmed}' (expected host:port)."
                ));
            }
            clean_peers.push(trimmed.to_string());
        }

        match engine {
            RealEngineKind::LlamaServer | RealEngineKind::LlamaServerRpc => {
                if engine == RealEngineKind::LlamaServerRpc && clean_peers.is_empty() {
                    return Err(
                        "Engine 'llama_server_rpc' requires at least one rpc_peers entry (e.g. 192.168.1.50:50052)."
                            .to_string(),
                    );
                }
                let bin = resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server")
                    .ok_or_else(|| {
                        "llama-server binary not found on PATH or RUSTMESH_LLAMA_SERVER_BIN"
                            .to_string()
                    })?;
                let resolved_model = resolve_gguf_model_path(&req.model)?;
                let kv_raw = req
                    .kv_cache_quant
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
                let kv = if wan_amortization_active && kv_raw.is_none() {
                    "q8_0"
                } else {
                    sanitize_llama_kv_type(kv_raw.unwrap_or(&hw_tuning.recommended_kv_quant))
                };
                let (kv_k, kv_v) = enforce_symmetric_metal_kv_quant(
                    wan_amortization_active
                        || hw_tuning.class == rustmesh_hw::AcceleratorClass::AppleSiliconUma
                        || cfg!(target_os = "macos"),
                    kv,
                    kv,
                );
                // Unified KV (`--kv-unified` + `--cache-reuse 0`) on `llama.cpp >= b13435` unlocks
                // cross-slot shared-prefix reuse (+59.6% 4-slot burst speedup / 6.5x faster shared
                // prefill) and avoids `prompt sharing between slots is disabled: it needs --kv-unified`
                // on both single-slot and multi-slot workers.
                let probed_build =
                    rustmesh_core::probe_llama_binary_version(Path::new(&bin)).build_number;
                let use_kv_unified = should_enable_kv_unified(parallel, probed_build);
                let use_swa_full = should_enable_swa_full(
                    probed_build,
                    req.swa_full,
                    ctx,
                    req.no_kv_offload == Some(true),
                );
                let kv_slots_dir = crate::runtime_dir_path().join("kv_slots");
                let _ = std::fs::create_dir_all(&kv_slots_dir);
                let mut args = vec![
                    "--host".into(),
                    "127.0.0.1".into(),
                    "--port".into(),
                    port.to_string(),
                    "--model".into(),
                    resolved_model.clone(),
                    "--alias".into(),
                    alias.clone(),
                    "--ctx-size".into(),
                    ctx.to_string(),
                    "--n-gpu-layers".into(),
                    ngl.to_string(),
                    "--parallel".into(),
                    parallel.to_string(),
                    "--cont-batching".into(),
                    "--flash-attn".into(),
                    "on".into(),
                    "--cache-type-k".into(),
                    kv_k.to_string(),
                    "--cache-type-v".into(),
                    kv_v.to_string(),
                    "--ubatch-size".into(),
                    ubatch.to_string(),
                    "--batch-size".into(),
                    batch_size.to_string(),
                    "--cache-reuse".into(),
                    if use_kv_unified { "0" } else { "256" }.into(),
                    "--slot-save-path".into(),
                    kv_slots_dir.display().to_string(),
                    "--jinja".into(),
                    "--metrics".into(),
                ];
                if use_kv_unified || parallel > 1 {
                    args.push("--slot-prompt-similarity".into());
                    args.push("0.5".into());
                }
                if use_kv_unified {
                    args.push("--kv-unified".into());
                }
                if use_swa_full {
                    args.push("--swa-full".into());
                    applied.push("swa_full_slot_retention=on".into());
                }
                applied.push(format!("sarathi_chunked_prefill_ubatch={ubatch}"));
                applied.push(format!("flash_attn=on,kv_quant={kv}"));
                applied.push(format!(
                    "radix_shared_prefix_slots={parallel},kv_unified={use_kv_unified},cache_reuse={}",
                    if use_kv_unified { 0 } else { 256 }
                ));
                applied.push("jinja_tool_templates=on,prometheus_metrics=on".into());
                if req.no_kv_offload == Some(true) {
                    args.push("--no-kv-offload".into());
                    applied.push("host_ram_kv_offload=on".into());
                }
                if wan_amortization_active {
                    applied.push(format!(
                        "wan_dsd_amortization=batch{batch_size}_ub{ubatch}_slots{parallel}_kv_{kv}"
                    ));
                } else if wan_batching {
                    applied.push(format!(
                        "wan_batch={batch_size},ubatch={ubatch},slots={parallel},kv={kv}"
                    ));
                }
                if no_mmap {
                    if probed_build.is_some_and(|b| b >= 12_000) {
                        args.push("--load-mode".into());
                        args.push("none".into());
                        applied.push("load_mode_none_ssd_spill_guard=on".into());
                    } else {
                        args.push("--no-mmap".into());
                        applied.push("no_mmap_ssd_spill_guard=on".into());
                    }
                } else if hw_tuning.supports_unified_memory_zero_copy {
                    applied.push("unified_memory_zero_copy_mmap=on".into());
                }
                if !clean_peers.is_empty() {
                    args.push("--rpc".into());
                    args.push(clean_peers.join(","));
                    args.push("--split-mode".into());
                    args.push("layer".into());
                    applied.push(format!(
                        "lan_rpc_layer_split_peers={}",
                        clean_peers.join(",")
                    ));
                }
                // Local-only plans must also preserve the model-aware layer
                // boundary and context instead of allowing automatic refitting.
                if !clean_peers.is_empty()
                    || (req.split_workload.is_some() && (req.tensor_split.is_some() || ngl == 0))
                {
                    args.push("-fit".into());
                    args.push("off".into());
                }
                if let Some(dev) = req
                    .device
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    if !dev
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, ',' | '_' | '-' | ':'))
                    {
                        return Err(format!("Invalid device list '{dev}'."));
                    }
                    args.push("--device".into());
                    args.push(dev.to_string());
                    applied.push(format!("explicit_device={dev}"));
                }
                if let Some(split) = req
                    .tensor_split
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    if !split
                        .chars()
                        .all(|c| c.is_ascii_digit() || c == ',' || c == '.')
                    {
                        return Err(format!("Invalid tensor_split '{split}'."));
                    }
                    args.push("--tensor-split".into());
                    args.push(split.to_string());
                    applied.push(format!("tensor_split={split}"));
                }
                let cpu_topo = rustmesh_hw::detect_cpu_core_topology();
                let has_cpu_coexec = req.cpu_threads.filter(|&t| t >= 1).is_some()
                    || req.cpu_moe == Some(true)
                    || req.n_cpu_moe.filter(|&n| n >= 1).is_some()
                    || req
                        .tensor_overrides
                        .iter()
                        .any(|o| o.to_ascii_uppercase().contains("=CPU"));
                if has_cpu_coexec {
                    let clamped_t = req
                        .cpu_threads
                        .filter(|&t| t >= 1)
                        .unwrap_or_else(|| cpu_topo.recommended_decode_threads())
                        .clamp(1, 256);
                    let batch_t = batch_threads(&cpu_topo, clamped_t);
                    args.push("--threads".into());
                    args.push(clamped_t.to_string());
                    args.push("--threads-batch".into());
                    args.push(batch_t.to_string());
                    // Never emit `--prio 2` (`HIGH_PRIORITY_CLASS` on Windows / elevated nice):
                    // `llama-server --prio 2` self-elevates above `rustmesh-daemon` (`AboveNormal`),
                    // letting 24-thread prefill/model-load bursts preempt Tokio control-plane &
                    // QUIC encryption timer threads. Keep child workers at `NORMAL_PRIORITY_CLASS`.
                    // Empirical Hybrid P+E Core & QUIC RPC Law:
                    // - Local-only CPU-MoE (`clean_peers.is_empty()`): pinning decode to P-core range
                    //   with `--poll 100` lifts 284B prefill +40.7% (26.7 -> 37.6 tok/s) & peak decode to 24.3 tok/s.
                    // - Multi-node QUIC `--rpc` (`!clean_peers.is_empty()`): omit `--poll 100` and `--cpu-range`
                    //   so the local Tokio QUIC encryption tunnel thread is never CPU-starved during tensor transfer.
                    if clean_peers.is_empty() {
                        if let Some(cr) = cpu_topo
                            .recommended_pcore_cpu_range()
                            .filter(|_| clamped_t <= cpu_topo.performance_cores)
                        {
                            args.push("--cpu-range".into());
                            args.push(cr);
                        }
                        if should_emit_cpu_busy_poll(
                            cfg!(target_os = "macos"),
                            clean_peers.is_empty(),
                            req,
                        ) {
                            args.push("--poll".into());
                            args.push("100".into());
                        }
                    }
                    applied.push(format!(
                        "cpu_coexec_threads={clamped_t},batch_threads={batch_t},hybrid_pcores={}",
                        cpu_topo.performance_cores
                    ));
                } else if cfg!(target_os = "macos") && cpu_topo.performance_cores > 0 {
                    // Upstream llama.cpp reads only `hw.perflevel0.physicalcpu`, under-threading
                    // 3-tier Apple Silicon (e.g. M6: 2 Super + 4 Performance = 6 P-cores) to 2 threads.
                    let perf_t = cpu_topo.performance_cores.clamp(1, 128);
                    args.push("--threads".into());
                    args.push(perf_t.to_string());
                    applied.push(format!("apple_silicon_perf_threads={perf_t}"));
                }
                let uses_local_cpu_moe = clean_peers.is_empty()
                    && (req.cpu_moe == Some(true)
                        || req.moe_cache_fit == Some(true)
                        || req.n_cpu_moe.filter(|&n| n >= 1).is_some());
                if uses_local_cpu_moe {
                    // Disable generic dense `--fit` so `-ngl 999` keeps 100% of dense attention & KV
                    // layers in GPU VRAM while `-cmoe` / `--moe-cache-fit` manages MoE expert caching.
                    args.push("-fit".into());
                    args.push("off".into());
                }
                if req.n_cpu_moe.is_some_and(|n| n > i32::MAX as u32)
                    || req.moe_cache_mib.is_some_and(|n| n > i32::MAX as u32)
                    || req
                        .moe_cache_cpu_share
                        .is_some_and(|s| !(0.0..=1.0).contains(&s))
                    || (req.cpu_moe == Some(true) && req.n_cpu_moe.unwrap_or_default() > 0)
                {
                    return Err(
                        "Invalid CPU expert placement, cache size or cache-miss share.".into(),
                    );
                }
                if req.cpu_moe == Some(true) {
                    args.push("--cpu-moe".into());
                    applied.push("native_qstar_cpu_moe=all".into());
                } else if let Some(ncm) = req.n_cpu_moe.filter(|&n| n >= 1) {
                    args.push("--n-cpu-moe".into());
                    args.push(ncm.to_string());
                    applied.push(format!("native_n_cpu_moe_layers={ncm}"));
                }
                let supports_moe_cache_fit = probed_build.unwrap_or(13_525) >= 13_435;
                let auto_moe_cache_fit = clean_peers.is_empty()
                    && supports_moe_cache_fit
                    && (req.moe_cache_fit == Some(true)
                        || (req.cpu_moe == Some(true)
                            && req.moe_cache_mib.is_none()
                            && req.moe_cache_fit != Some(false)));
                if auto_moe_cache_fit {
                    let fitt = req
                        .fit_target_mib
                        .unwrap_or_else(|| {
                            wddm_safe_moe_cache_fit_target_mib(
                                std::env::consts::OS,
                                hw_vram_mib,
                                free_vram_mib,
                            )
                        })
                        .clamp(512, 32_768);
                    args.push("--moe-cache-fit".into());
                    args.push("-fitt".into());
                    args.push(fitt.to_string());
                    applied.push(format!("native_moe_cache_fit=on,fit_target_mib={fitt}"));
                } else if let Some(cache_mib) = req.moe_cache_mib.filter(|&m| m > 0) {
                    args.push("--moe-cache-mib".into());
                    args.push(cache_mib.to_string());
                    applied.push(format!("distributed_gpu_moe_cache_mib={cache_mib}"));
                }
                if let Some(share) = req.moe_cache_cpu_share {
                    args.push("--moe-cache-cpu-share".into());
                    args.push(share.to_string());
                    applied.push(format!("qstar_moe_cache_cpu_share={share}"));
                }
                if let Some(mmproj) = req
                    .mmproj_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let resolved_mmproj = resolve_gguf_model_path(mmproj)?;
                    args.push("--mmproj".into());
                    args.push(resolved_mmproj);
                    let keep_mmproj_on_cpu = req
                        .no_mmproj_offload
                        .unwrap_or(uses_local_cpu_moe && hw_vram_mib <= 34_000);
                    if keep_mmproj_on_cpu {
                        args.push("--no-mmproj-offload".into());
                        applied.push("mmproj_cpu_offload=preserve_moe_cache_vram".into());
                    } else {
                        applied.push("mmproj_vision_pinned_gpu=on".into());
                    }
                }
                if let Some(cvec) = req
                    .control_vector_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let resolved_cvec = resolve_gguf_model_path(cvec)?;
                    let scale = req
                        .control_vector_scale
                        .filter(|s| s.is_finite())
                        .unwrap_or(1.0)
                        .clamp(-4.0, 4.0);
                    if (scale - 1.0).abs() <= 1e-4 {
                        args.push("--control-vector".into());
                        args.push(resolved_cvec);
                    } else {
                        args.push("--control-vector-scaled".into());
                        args.push(format!("{resolved_cvec}:{scale:.3}"));
                    }
                    if let Some((lo, hi)) = req.control_vector_layer_range {
                        let start = lo.min(hi).clamp(1, 512);
                        let end = lo.max(hi).clamp(start, 512);
                        args.push("--control-vector-layer-range".into());
                        args.push(start.to_string());
                        args.push(end.to_string());
                        applied.push(format!(
                            "reversible_control_vector_scale={scale:.2},layers={start}..{end}"
                        ));
                    } else {
                        applied.push(format!("reversible_control_vector_scale={scale:.2}"));
                    }
                }
                // Automatic GGUF architecture check + static PLE/N-Gram CPU offload guard:
                // Keeps 10.7 GB `per_layer_token_embd.weight` lookup tables in fast host RAM so
                // 100% of real MoE compute layers stay on GPU VRAM (prevents 9 tok/s VRAM spillover).
                let compat = rustmesh_core::assess_model_engine_compatibility(
                    &req.model,
                    Some(Path::new(&resolved_model)),
                    probed_build,
                );
                if compat.needs_upgrade && probed_build.is_some() {
                    applied.push(format!(
                        "warning_engine_upgrade_needed=b{}<b{}_for_{}",
                        probed_build.unwrap_or(0),
                        compat.min_required_build,
                        compat.architecture
                    ));
                }
                let mut effective_overrides: Vec<String> = Vec::new();
                if req.auto_cpu_offload_ple.unwrap_or(true) {
                    for ov in &compat.recommended_tensor_overrides {
                        if !effective_overrides.contains(ov) {
                            effective_overrides.push(ov.clone());
                        }
                    }
                }
                for ov in &req.tensor_overrides {
                    let clean = ov.trim();
                    if clean.is_empty() {
                        continue;
                    }
                    let valid = clean.contains('=')
                        && clean.chars().all(|c| {
                            c.is_ascii_alphanumeric()
                                || matches!(
                                    c,
                                    '.' | '_'
                                        | '-'
                                        | '\\'
                                        | '='
                                        | ':'
                                        | '^'
                                        | '$'
                                        | '+'
                                        | '*'
                                        | '('
                                        | ')'
                                        | '|'
                                )
                        });
                    if !valid {
                        return Err(format!("Invalid tensor override '{clean}'."));
                    }
                    if !effective_overrides.iter().any(|x| x == clean) {
                        effective_overrides.push(clean.to_string());
                    }
                }
                for ov in effective_overrides {
                    args.push("-ot".into());
                    args.push(ov.clone());
                    applied.push(format!("tensor_override={ov}"));
                }
                // DFlash2 block-diffusion auto-pairing (explicit draft_model_path OR auto-discovered sibling,
                // skipped on profiled splits, multi-host `--rpc` splits, explicit
                // `spec_type="none"`, and NVFP4 drafters on pre-Blackwell GPUs)
                let spec_explicit_none = req
                    .spec_type
                    .as_deref()
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("none"));
                let is_blackwell_fp4 = hw_gpu.to_ascii_lowercase().contains("5090")
                    || hw_gpu.to_ascii_lowercase().contains("5080")
                    || hw_gpu.to_ascii_lowercase().contains("5070")
                    || hw_gpu.to_ascii_lowercase().contains("pro 6000")
                    || hw_gpu.to_ascii_lowercase().contains("pro 4500")
                    || hw_gpu.to_ascii_lowercase().contains("b200")
                    || hw_gpu.to_ascii_lowercase().contains("b300");
                let auto_draft_path: Option<String> = if (clean_peers.is_empty()
                    || wan_amortization_active)
                    && req.split_workload.is_none()
                    && !spec_explicit_none
                    && req
                        .draft_model_path
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .is_none()
                {
                    let mp = Path::new(&resolved_model);
                    if let (Some(parent), Some(fname)) =
                        (mp.parent(), mp.file_name().and_then(|n| n.to_str()))
                    {
                        let sibs: Vec<String> = std::fs::read_dir(parent)
                            .ok()
                            .into_iter()
                            .flatten()
                            .flatten()
                            .filter_map(|e| e.file_name().to_str().map(str::to_string))
                            .filter(|n| {
                                is_blackwell_fp4 || !n.to_ascii_lowercase().contains("nvfp4")
                            })
                            .collect();
                        rustmesh_core::auto_match_dflash2_drafter(fname, &sibs)
                            .map(|d| parent.join(d).display().to_string())
                    } else {
                        None
                    }
                } else {
                    None
                };

                let effective_draft = req
                    .draft_model_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or(auto_draft_path);

                let spec_ledger = if req.force_speculative == Some(true) {
                    None
                } else {
                    Some(rustmesh_core::SpeculativeCalibrationLedger::load_from_path(
                        &speculative_calibration_ledger_path(),
                    ))
                };
                let gate_gpu = req
                    .target_gpu_model
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&hw_gpu);

                if let Some(draft) = effective_draft {
                    let resolved_draft = resolve_gguf_model_path(&draft)?;
                    let draft_insp =
                        rustmesh_core::inspect_gguf_header_quick(Path::new(&resolved_draft));
                    let header_pair_check = rustmesh_core::verify_draft_pair_headers(
                        Path::new(&resolved_model),
                        Path::new(&resolved_draft),
                    );
                    let fork_only_arch = draft_insp
                        .architecture
                        .as_deref()
                        .filter(|a| a.to_ascii_lowercase().ends_with("_mtp_support"));
                    let draft_leaf_for_key =
                        rustmesh_core::cross_os_file_name(&resolved_draft).to_ascii_lowercase();
                    let draft_cal_key = rustmesh_core::build_speculative_calibration_key(
                        gate_gpu,
                        std::env::consts::OS,
                        probed_build,
                        &resolved_model,
                        &format!("draft:{draft_leaf_for_key}"),
                    );
                    let cached_disable = spec_ledger
                        .as_ref()
                        .and_then(|l| l.lookup_disabled_reason(&draft_cal_key));
                    if let Some(reason) = cached_disable {
                        args.push("--spec-type".into());
                        args.push("none".into());
                        applied.push(format!("auto_disabled_negative_drafter={reason}"));
                    } else if let Err(vocab_err) = header_pair_check {
                        args.push("--spec-type".into());
                        args.push("none".into());
                        applied.push(format!("skipped_incompatible_draft_header={vocab_err}"));
                    } else if let Some(unsupported_arch) = fork_only_arch {
                        args.push("--spec-type".into());
                        args.push("none".into());
                        applied.push(format!(
                            "skipped_fork_only_draft_arch={unsupported_arch}_for_upstream_llama_cpp"
                        ));
                    } else {
                        let dl = resolved_draft.to_ascii_lowercase();
                        let explicit_spec = req.spec_type.as_deref().map(str::trim);
                        let supports_dflash = probed_build.unwrap_or(13_525) >= 13_435;
                        let supports_v2 = probed_build.unwrap_or(13_525) >= 13_450;
                        let is_eagle3 = dl.contains("eagle3.1")
                            || dl.contains("eagle-3.1")
                            || dl.contains("eagle3")
                            || dl.contains("eagle-3")
                            || explicit_spec == Some("draft-eagle3");
                        let is_dflash2 = !is_eagle3
                            && supports_v2
                            && (dl.contains("dflash2")
                                || dl.contains("dflash-2")
                                || explicit_spec == Some("draft-dflash2"));
                        let is_dflash1 = !is_eagle3
                            && !is_dflash2
                            && (dl.contains("dflash")
                                || dl.contains("sagittarius")
                                || explicit_spec == Some("draft-dflash")
                                || explicit_spec == Some("draft-dflash2"));
                        let is_dspark =
                            dl.contains("dspark") || explicit_spec == Some("draft-dspark");
                        let is_mtp = dl.contains("mtp") || explicit_spec == Some("draft-mtp");
                        if (is_dflash2 || is_dflash1) && !supports_dflash {
                            args.push("--spec-type".into());
                            args.push("none".into());
                            applied.push(
                                "skipped_dflash_unsupported_llama_build=on".into(),
                            );
                        } else {
                            let draft_leaf =
                                rustmesh_core::cross_os_file_name(&resolved_draft).to_ascii_lowercase();
                            let is_two_head_mtp2 = is_mtp
                                && (draft_leaf.starts_with("mtp-")
                                    || draft_leaf.starts_with("mtp_")
                                    || dl.contains("mtp-2")
                                    || dl.contains("mtp2"));
                            let default_gamma = if is_eagle3 {
                                6
                            } else if is_dflash2 || is_dflash1 || is_dspark {
                                7
                            } else if is_two_head_mtp2 {
                                2
                            } else if is_mtp {
                                4
                            } else {
                                5
                            };
                            let gamma = req
                                .speculative_draft_max
                                .map(|g| if wan_amortization_active { g.max(6) } else { g })
                                .unwrap_or_else(|| {
                                    if wan_amortization_active && !is_two_head_mtp2 {
                                        default_gamma.max(6)
                                    } else {
                                        default_gamma
                                    }
                                })
                                .clamp(1, 16);
                            args.push("--model-draft".into());
                            args.push(resolved_draft);
                            if !clean_peers.is_empty() && hw_tuning.recommended_backend == "cuda" {
                                args.push("--spec-draft-device".into());
                                args.push("CUDA0".into());
                            }
                            if is_eagle3 {
                                args.push("--spec-type".into());
                                args.push("draft-eagle3".into());
                                args.push("--spec-draft-p-min".into());
                                args.push("0.45".into());
                                applied.push(format!("header_verified_eagle3_speculative_n_max={gamma}"));
                            } else if is_dflash2 {
                                args.push("--spec-type".into());
                                args.push("draft-dflash2".into());
                                applied.push(format!("adaptive_dflash2_block_diffusion_n_max={gamma}"));
                            } else if is_dflash1 {
                                args.push("--spec-type".into());
                                args.push("draft-dflash".into());
                                applied.push(format!("adaptive_dflash_block_diffusion_n_max={gamma}"));
                            } else if is_dspark {
                                args.push("--spec-type".into());
                                args.push("draft-dspark".into());
                                applied.push(format!("native_dspark_speculative_n_max={gamma}"));
                            } else if is_mtp {
                                args.push("--spec-type".into());
                                args.push("draft-mtp".into());
                                if probed_build.unwrap_or(13_525) >= 13_435 {
                                    args.push("--spec-draft-ngl".into());
                                    args.push("all".into());
                                    args.push("--spec-draft-n-ubatch".into());
                                    args.push("64".into());
                                }
                                applied.push(format!("native_mtp_speculative_n_max={gamma}"));
                            } else {
                                applied.push(format!("leviathan_speculative_gamma={gamma}"));
                            }
                            args.push("--spec-draft-n-max".into());
                            args.push(gamma.to_string());
                        }
                    }
                } else {
                    // Empirical MoE-aware zero-VRAM speculative default:
                    // - Dense models: `ngram-mod,ngram-map-k4v` boosts peak decode +26.5% to +36.8%.
                    // - Ultra-sparse MoE models (`gemma4`, `qwen4exp`, `deepseek41`, `llama4`):
                    //   verifying k draft tokens activates extra expert subsets and hurts decode
                    //   (-4.1% to -10.1% on Blackwell & Ampere), so default to `"none"` unless the
                    //   caller explicitly sets `spec_type` or supplies a real MTP/DFlash2 draft model.
                    let is_sparse_moe =
                        rustmesh_core::is_ultra_sparse_moe_arch(&compat.architecture, &req.model);
                    let default_spec = if is_sparse_moe {
                        "none"
                    } else {
                        "ngram-mod,ngram-map-k4v"
                    };
                    let raw_spec = req
                        .spec_type
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(default_spec);
                    if is_sparse_moe && raw_spec.eq_ignore_ascii_case("none") {
                        applied.push("moe_aware_auto_spec=none".into());
                    }
                    if !raw_spec.eq_ignore_ascii_case("none") {
                        let valid_tokens = filter_model_free_spec_tokens(raw_spec);
                        if valid_tokens.is_empty() {
                            args.push("--spec-type".into());
                            args.push("none".into());
                            applied.push("skipped_model_draft_spec_without_draft_model=on".into());
                        } else {
                            let joined = valid_tokens.join(",");
                            let ngram_cal_key = rustmesh_core::build_speculative_calibration_key(
                                gate_gpu,
                                std::env::consts::OS,
                                probed_build,
                                &resolved_model,
                                &format!("ngram:{joined}"),
                            );
                            if let Some(reason) = spec_ledger
                                .as_ref()
                                .and_then(|l| l.lookup_disabled_reason(&ngram_cal_key))
                            {
                                args.push("--spec-type".into());
                                args.push("none".into());
                                applied.push(format!("auto_disabled_negative_drafter={reason}"));
                            } else {
                                args.push("--spec-type".into());
                                args.push(joined.clone());
                                if valid_tokens.contains(&"ngram-mod") {
                                    args.push("--spec-ngram-mod-n-match".into());
                                    args.push("24".into());
                                    args.push("--spec-ngram-mod-n-min".into());
                                    args.push("48".into());
                                    args.push("--spec-ngram-mod-n-max".into());
                                    args.push("64".into());
                                }
                                applied.push(format!("zero_vram_spec_type={joined}"));
                            }
                        }
                    }
                }
                Ok(BuiltLaunchCommand {
                    engine,
                    program: bin,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    applied_optimisations: applied,
                    resolved_model,
                    rpc_peers: clean_peers,
                })
            }
            RealEngineKind::IkLlamaCpp => {
                let bin = resolve_binary_path("RUSTMESH_IK_LLAMA_BIN", "ik-llama-server")
                    .ok_or_else(|| {
                        "ik-llama-server binary not found on PATH or RUSTMESH_IK_LLAMA_BIN"
                            .to_string()
                    })?;
                let resolved_model = resolve_gguf_model_path(&req.model)?;
                let mut args = vec![
                    "--host".into(),
                    "127.0.0.1".into(),
                    "--port".into(),
                    port.to_string(),
                    "--model".into(),
                    resolved_model.clone(),
                    "--alias".into(),
                    alias.clone(),
                    "--ctx-size".into(),
                    ctx.to_string(),
                    "--n-gpu-layers".into(),
                    ngl.to_string(),
                    "-fa".into(),
                    "--repack-quants".into(),
                    "--ubatch-size".into(),
                    ubatch.to_string(),
                    "--cache-reuse".into(),
                    "256".into(),
                ];
                if no_mmap {
                    args.push("--no-mmap".into());
                    applied.push("no_mmap_ssd_spill_guard=on".into());
                } else if hw_tuning.supports_unified_memory_zero_copy {
                    applied.push("unified_memory_zero_copy_mmap=on".into());
                }
                applied.push("ik_llama_dp4a_repack_quants=on".into());
                applied.push(format!("sarathi_ubatch={ubatch}"));
                if !clean_peers.is_empty() {
                    args.push("--rpc".into());
                    args.push(clean_peers.join(","));
                    applied.push(format!(
                        "lan_rpc_layer_split_peers={}",
                        clean_peers.join(",")
                    ));
                }
                Ok(BuiltLaunchCommand {
                    engine,
                    program: bin,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    applied_optimisations: applied,
                    resolved_model,
                    rpc_peers: clean_peers,
                })
            }
            RealEngineKind::WslSglang => {
                let kv = match req
                    .kv_cache_quant
                    .as_deref()
                    .unwrap_or("auto")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "fp8" | "fp8_e5m2" | "fp8_kv" | "q8_0_fp8_e4m3" => "fp8_e5m2",
                    "q8_0" | "q8" if hw_tuning.supports_native_fp8 => "fp8_e5m2",
                    _ => "auto",
                };
                let mem_frac = req.gpu_memory_fraction.unwrap_or(0.45).clamp(0.15, 0.88);
                let (program, args) = if cfg!(target_os = "windows") {
                    let bin = resolve_binary_path("RUSTMESH_WSL_BIN", "wsl")
                        .ok_or_else(|| "wsl executable not found on PATH".to_string())?;
                    let distro = req.wsl_distro.as_deref().unwrap_or("Ubuntu").trim();
                    if !is_safe_wsl_distro(distro) {
                        return Err(format!("Invalid WSL2 distro name '{distro}'."));
                    }
                    let wsl_model = windows_path_to_wsl(&req.model);
                    (
                        bin,
                        vec![
                            "-d".into(),
                            distro.to_string(),
                            "--".into(),
                            "python3".into(),
                            "-m".into(),
                            "sglang.launch_server".into(),
                            "--host".into(),
                            "127.0.0.1".into(),
                            "--port".into(),
                            port.to_string(),
                            "--model-path".into(),
                            wsl_model,
                            "--context-length".into(),
                            ctx.to_string(),
                            "--chunked-prefill-size".into(),
                            ubatch.to_string(),
                            "--kv-cache-dtype".into(),
                            kv.to_string(),
                            "--mem-fraction-static".into(),
                            format!("{mem_frac:.2}"),
                        ],
                    )
                } else {
                    let py = resolve_binary_path("RUSTMESH_PYTHON_BIN", "python3")
                        .unwrap_or_else(|| "python3".to_string());
                    (
                        py,
                        vec![
                            "-m".into(),
                            "sglang.launch_server".into(),
                            "--host".into(),
                            "127.0.0.1".into(),
                            "--port".into(),
                            port.to_string(),
                            "--model-path".into(),
                            req.model.clone(),
                            "--context-length".into(),
                            ctx.to_string(),
                            "--chunked-prefill-size".into(),
                            ubatch.to_string(),
                            "--kv-cache-dtype".into(),
                            kv.to_string(),
                            "--mem-fraction-static".into(),
                            format!("{mem_frac:.2}"),
                        ],
                    )
                };
                applied.push("sglang_native_radix_attention=on".into());
                applied.push(format!("sglang_chunked_prefill={ubatch},kv_dtype={kv}"));
                applied.push(format!("cotenant_mem_fraction={mem_frac:.2}"));
                Ok(BuiltLaunchCommand {
                    engine,
                    program,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    applied_optimisations: applied,
                    resolved_model: req.model.clone(),
                    rpc_peers: clean_peers,
                })
            }
            RealEngineKind::MistralRs => {
                let bin = resolve_binary_path("RUSTMESH_MISTRALRS_BIN", "mistralrs-server")
                    .ok_or_else(|| {
                        "mistralrs-server binary not found on PATH or RUSTMESH_MISTRALRS_BIN"
                            .to_string()
                    })?;
                let trimmed_model = req.model.trim();
                let resolved_local_gguf = resolve_gguf_model_path(trimmed_model).ok();
                let is_gguf = trimmed_model.to_ascii_lowercase().ends_with(".gguf")
                    || resolved_local_gguf.is_some();
                let resolved_model_str = if is_gguf {
                    resolved_local_gguf.unwrap_or_else(|| req.model.clone())
                } else {
                    req.model.clone()
                };
                let mut args = vec![
                    "--port".into(),
                    port.to_string(),
                    "--serve-ip".into(),
                    "127.0.0.1".into(),
                    "--paged-attn".into(),
                    "--prefix-cache-n".into(),
                    "32".into(),
                    "--max-seq-len".into(),
                    ctx.to_string(),
                ];
                if is_gguf {
                    args.push("gguf".into());
                    args.push("-f".into());
                    args.push(resolved_model_str.clone());
                    applied.push("pure_rust_mistralrs_gguf=on".into());
                } else {
                    let isq_mode = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                        "AFQ4"
                    } else {
                        "Q4K"
                    };
                    args.push("--isq".into());
                    args.push(isq_mode.into());
                    args.push("plain".into());
                    args.push("-m".into());
                    args.push(req.model.clone());
                    applied.push(format!("pure_rust_mistralrs_isq={isq_mode}"));
                }
                applied.push("paged_attention_and_prefix_cache=on".into());
                Ok(BuiltLaunchCommand {
                    engine,
                    program: bin,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    applied_optimisations: applied,
                    resolved_model: resolved_model_str,
                    rpc_peers: clean_peers,
                })
            }
            RealEngineKind::MlxJaccl => {
                if clean_peers.is_empty() {
                    let bin = resolve_binary_path("RUSTMESH_MLX_SERVER_BIN", "mlx_lm.server")
                        .ok_or_else(|| {
                            "mlx_lm.server binary not found on PATH, ~/Library/Python/*/bin, or RUSTMESH_MLX_SERVER_BIN (macOS Apple Silicon required)"
                                .to_string()
                        })?;
                    let args = vec![
                        "--host".into(),
                        "127.0.0.1".into(),
                        "--port".into(),
                        port.to_string(),
                        "--model".into(),
                        req.model.clone(),
                    ];
                    applied.push("apple_silicon_mlx_lm_server_direct=on".into());
                    Ok(BuiltLaunchCommand {
                        engine,
                        program: bin,
                        args,
                        loopback_port: port,
                        base_url: format!("http://127.0.0.1:{port}/v1"),
                        applied_optimisations: applied,
                        resolved_model: req.model.clone(),
                        rpc_peers: clean_peers,
                    })
                } else {
                    let bin = resolve_binary_path("RUSTMESH_MLX_LAUNCH_BIN", "mlx.launch")
                        .ok_or_else(|| {
                            "mlx.launch binary not found on PATH, ~/Library/Python/*/bin, or RUSTMESH_MLX_LAUNCH_BIN (macOS Apple Silicon required)"
                                .to_string()
                        })?;
                    let srv_bin = resolve_binary_path("RUSTMESH_MLX_SERVER_BIN", "mlx_lm.server")
                        .unwrap_or_else(|| "mlx_lm.server".to_string());
                    let rt_dir = crate::runtime_dir_path();
                    let _ = std::fs::create_dir_all(&rt_dir);
                    let hostfile_path = rt_dir.join(format!("mlx_jaccl_hostfile_{port}.json"));
                    let mut host_entries = vec![json!({
                        "ssh": "127.0.0.1",
                        "ips": ["127.0.0.1"],
                    })];
                    for p in &clean_peers {
                        let host_only = p
                            .rsplit_once(':')
                            .map(|(h, _)| h)
                            .unwrap_or(p.as_str())
                            .trim_start_matches('[')
                            .trim_end_matches(']');
                        if !host_only.is_empty() {
                            host_entries.push(json!({
                                "ssh": host_only,
                                "ips": [host_only],
                            }));
                        }
                    }
                    let serialized = serde_json::to_string_pretty(&host_entries)
                        .map_err(|e| format!("Failed serializing MLX JACCL hostfile: {e}"))?;
                    std::fs::write(&hostfile_path, serialized).map_err(|e| {
                        format!(
                            "Failed writing MLX JACCL hostfile '{}': {e}",
                            hostfile_path.display()
                        )
                    })?;
                    let args = vec![
                        "--backend".into(),
                        "jaccl".into(),
                        "--hostfile".into(),
                        hostfile_path.to_string_lossy().to_string(),
                        srv_bin,
                        "--host".into(),
                        "127.0.0.1".into(),
                        "--port".into(),
                        port.to_string(),
                        "--model".into(),
                        req.model.clone(),
                    ];
                    applied.push("apple_silicon_mlx_jaccl_tb5_rdma=on".into());
                    Ok(BuiltLaunchCommand {
                        engine,
                        program: bin,
                        args,
                        loopback_port: port,
                        base_url: format!("http://127.0.0.1:{port}/v1"),
                        applied_optimisations: applied,
                        resolved_model: req.model.clone(),
                        rpc_peers: clean_peers,
                    })
                }
            }
            RealEngineKind::WslVllm => {
                let kv = match req
                    .kv_cache_quant
                    .as_deref()
                    .unwrap_or("auto")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "fp8" | "fp8_e5m2" | "fp8_kv" | "q8_0_fp8_e4m3" => "fp8",
                    "q8_0" | "q8" if hw_tuning.supports_native_fp8 => "fp8",
                    _ => "auto",
                };
                let mem_frac = req.gpu_memory_fraction.unwrap_or(0.45).clamp(0.15, 0.88);
                let (program, args) = if cfg!(target_os = "windows") {
                    let bin = resolve_binary_path("RUSTMESH_WSL_BIN", "wsl")
                        .ok_or_else(|| "wsl executable not found on PATH".to_string())?;
                    let distro = req.wsl_distro.as_deref().unwrap_or("Ubuntu").trim();
                    if !is_safe_wsl_distro(distro) {
                        return Err(format!("Invalid WSL2 distro name '{distro}'."));
                    }
                    let wsl_model = windows_path_to_wsl(&req.model);
                    (
                        bin,
                        vec![
                            "-d".into(),
                            distro.to_string(),
                            "--".into(),
                            "python3".into(),
                            "-m".into(),
                            "vllm.entrypoints.openai.api_server".into(),
                            "--host".into(),
                            "127.0.0.1".into(),
                            "--port".into(),
                            port.to_string(),
                            "--model".into(),
                            wsl_model,
                            "--max-model-len".into(),
                            ctx.to_string(),
                            "--enable-prefix-caching".into(),
                            "--enable-chunked-prefill".into(),
                            "--max-num-batched-tokens".into(),
                            ubatch.to_string(),
                            "--kv-cache-dtype".into(),
                            kv.to_string(),
                            "--gpu-memory-utilization".into(),
                            format!("{mem_frac:.2}"),
                        ],
                    )
                } else {
                    let py = resolve_binary_path("RUSTMESH_PYTHON_BIN", "python3")
                        .unwrap_or_else(|| "python3".to_string());
                    (
                        py,
                        vec![
                            "-m".into(),
                            "vllm.entrypoints.openai.api_server".into(),
                            "--host".into(),
                            "127.0.0.1".into(),
                            "--port".into(),
                            port.to_string(),
                            "--model".into(),
                            req.model.clone(),
                            "--max-model-len".into(),
                            ctx.to_string(),
                            "--enable-prefix-caching".into(),
                            "--enable-chunked-prefill".into(),
                            "--max-num-batched-tokens".into(),
                            ubatch.to_string(),
                            "--kv-cache-dtype".into(),
                            kv.to_string(),
                            "--gpu-memory-utilization".into(),
                            format!("{mem_frac:.2}"),
                        ],
                    )
                };
                applied.push("vllm_automatic_prefix_caching=on".into());
                applied.push(format!("vllm_chunked_prefill={ubatch},kv_dtype={kv}"));
                applied.push(format!("cotenant_gpu_mem_util={mem_frac:.2}"));
                Ok(BuiltLaunchCommand {
                    engine,
                    program,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    applied_optimisations: applied,
                    resolved_model: req.model.clone(),
                    rpc_peers: clean_peers,
                })
            }
            _ => Self::build_moe_engine_launch_command(
                engine,
                req,
                port,
                ctx,
                parallel,
                &alias,
                hw_vram_mib,
                free_vram_mib,
                &hw_tuning,
                clean_peers,
                applied,
                Self::probe_freetoken_serve_help,
            ),
        }
    }
}
