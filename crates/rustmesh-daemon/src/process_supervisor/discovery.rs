//! Single-flight async engine discovery, binary path lookup, and GGUF model path resolution.

use super::*;

#[test]
fn freetoken_availability_distinguishes_fallback_from_cli() {
    let choose = RealProcessSupervisor::freetoken_backend;
    assert_eq!(choose(true, false, false, true), Some("llama_server"));
    assert_eq!(choose(true, false, true, true), Some("wsl_freetoken"));
    assert_eq!(choose(true, true, true, true), Some("freetoken"));
    assert_eq!(choose(true, false, false, false), None);
    assert_eq!(choose(false, true, true, true), None);
}

impl RealProcessSupervisor {
    /// The FreeToken controller accepts more than one backend. Keep the old
    /// route-availability contract without advertising llama-server as an FT
    /// installation or asserting that a particular kernel has run.
    pub(crate) fn describe_freetoken_route(
        engines: &mut Value,
        config: &rustmesh_core::FreeTokenExperimentalConfig,
    ) {
        let fallback = config.native_windows_qstar_fallback
            && engines
                .pointer("/llama_server/available")
                .and_then(Value::as_bool)
                == Some(true);
        let Some(ft) = engines.get_mut("freetoken").filter(|v| v.is_object()) else {
            return;
        };
        let native = ft.get("native_binary").and_then(Value::as_bool) == Some(true);
        let wsl = config.wsl_bridge_enabled
            && super::freetoken_sidecar::selected_ft_cli_detected(&config.wsl_distro);
        let route = Self::freetoken_backend(config.experimental_enabled, native, wsl, fallback);
        ft["available"] = json!(route.is_some());
        ft["launch_available"] = json!(route.is_some());
        ft["default_backend"] = json!(route);
        ft["integration_enabled"] = json!(config.experimental_enabled);
        ft["cli_available"] = json!(native || wsl);
        ft["wsl2_cuda_bridge_ready"] = json!(wsl);
        ft["llama_fallback_available"] = json!(fallback);
        ft["release_stage"] = json!(config.release_stage);
        ft["experimental"] = json!(config.release_stage != "ga");
    }

    pub(crate) fn freetoken_backend(
        enabled: bool,
        native: bool,
        wsl: bool,
        fallback: bool,
    ) -> Option<&'static str> {
        if !enabled {
            None
        } else if native {
            Some("freetoken")
        } else if wsl {
            Some("wsl_freetoken")
        } else if fallback {
            Some("llama_server")
        } else {
            None
        }
    }

    pub fn new() -> Self {
        Self {
            workers: BTreeMap::new(),
            reserved_spawns: BTreeMap::new(),
            rpc_restarts: Default::default(),
            last_exited_stderr: VecDeque::new(),
            last_local_stop_at: None,
        }
    }

    /// Stale-while-revalidate async engine discovery (300s TTL, single-flight background refresh).
    pub async fn discover_available_engines_async() -> Value {
        Self::discover_available_engines_with_cache(
            Self::engine_discovery_cache(),
            Self::engine_discovery_refresh_flag(),
            Duration::from_secs(300),
            Self::discover_available_engines,
        )
        .await
    }

    fn engine_discovery_cold_lock() -> &'static tokio::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
    }

    pub(super) async fn discover_available_engines_with_cache(
        cache: &'static std::sync::Mutex<Option<(Instant, Value)>>,
        flag: &'static std::sync::atomic::AtomicBool,
        ttl: Duration,
        probe: fn() -> Value,
    ) -> Value {
        let now = Instant::now();
        let mut stale_fallback: Option<Value> = None;
        if let Ok(guard) = cache.lock() {
            if let Some((ts, val)) = guard.as_ref() {
                if now.saturating_duration_since(*ts) < ttl {
                    return val.clone();
                }
                stale_fallback = Some(val.clone());
            }
        }
        if let Some(prev) = stale_fallback {
            Self::spawn_engine_discovery_refresh_with(cache, flag, probe);
            return prev;
        }
        let _cold_guard = Self::engine_discovery_cold_lock().lock().await;
        if let Ok(guard) = cache.lock() {
            if let Some((_, val)) = guard.as_ref() {
                return val.clone();
            }
        }
        Self::spawn_engine_discovery_refresh_with(cache, flag, probe);
        // Never stall cold `/healthz` or Studio startup calls for >150ms waiting on subprocess probes.
        let wait_deadline = Instant::now() + Duration::from_millis(120);
        while Instant::now() < wait_deadline {
            if let Ok(guard) = cache.lock() {
                if let Some((_, val)) = guard.as_ref() {
                    return val.clone();
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // If subprocess version probing is still warming up CUDA DLLs, immediately return and
        // short-cache a zero-subprocess filesystem discovery snapshot off the Tokio worker thread
        // so callers NEVER stall or cascade; the in-flight background probe overwrites this entry.
        let fast = tokio::task::spawn_blocking(Self::discover_available_engines_fast)
            .await
            .unwrap_or_else(|_| json!({}));
        if let Ok(mut guard) = cache.lock() {
            if guard.is_none() {
                let short_ts = Instant::now()
                    .checked_sub(ttl.saturating_sub(Duration::from_secs(5)))
                    .unwrap_or_else(Instant::now);
                *guard = Some((short_ts, fast.clone()));
            }
        }
        fast
    }

    fn engine_discovery_refresh_flag() -> &'static std::sync::atomic::AtomicBool {
        static IN_FLIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        &IN_FLIGHT
    }

    fn spawn_engine_discovery_refresh_with(
        cache: &'static std::sync::Mutex<Option<(Instant, Value)>>,
        flag: &'static std::sync::atomic::AtomicBool,
        probe: fn() -> Value,
    ) {
        if flag
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }
        struct ResetFlag(&'static std::sync::atomic::AtomicBool);
        impl Drop for ResetFlag {
            fn drop(&mut self) {
                self.0.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            flag.store(false, std::sync::atomic::Ordering::Release);
            return;
        };
        handle.spawn(async move {
            let _guard = ResetFlag(flag);
            let fresh =
                tokio::time::timeout(Duration::from_secs(15), tokio::task::spawn_blocking(probe))
                    .await
                    .ok()
                    .and_then(|r| r.ok());
            if let Some(val) = fresh {
                if let Ok(mut guard) = cache.lock() {
                    *guard = Some((Instant::now(), val));
                }
            }
        });
    }

    fn engine_discovery_cache() -> &'static std::sync::Mutex<Option<(Instant, Value)>> {
        static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<(Instant, Value)>>> =
            std::sync::OnceLock::new();
        CACHE.get_or_init(|| std::sync::Mutex::new(None))
    }

    /// Invalidates the cached engine discovery snapshot after an engine upgrade and triggers
    /// an asynchronous background re-warm when running inside a Tokio runtime.
    pub fn invalidate_engine_discovery_cache() {
        if let Ok(mut guard) = Self::engine_discovery_cache().lock() {
            *guard = None;
        }
        invalidate_binary_path_caches();
        Self::spawn_engine_discovery_refresh_with(
            Self::engine_discovery_cache(),
            Self::engine_discovery_refresh_flag(),
            Self::discover_available_engines,
        );
    }

    /// Zero-subprocess `<2ms` filesystem-only engine discovery fallback used if CUDA DLL version
    /// probing is still warming up on cold start.
    pub fn discover_available_engines_fast() -> Value {
        let llama_bin = resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server");
        let betelgeuse_bin = resolve_binary_path("RUSTMESH_BETELGEUSE_BIN", "betelgeuse");
        let strata_bin = resolve_binary_path("RUSTMESH_STRATA_BIN", "strata");
        let tundra_bin = resolve_binary_path("RUSTMESH_TUNDRA_BIN", "tundra");
        let magnitude_bin = resolve_binary_path("RUSTMESH_MAGNITUDE_BIN", "magnitude");
        let freetoken_bin = resolve_freetoken_binary_path();
        let warpgrid_bin = resolve_binary_path("RUSTMESH_WARPGRID_BIN", "warpgrid");
        let rpc_bin = resolve_binary_path("RUSTMESH_RPC_SERVER_BIN", "rpc-server");
        let ik_bin = resolve_binary_path("RUSTMESH_IK_LLAMA_BIN", "ik-llama-server");
        let mistral_bin = resolve_binary_path("RUSTMESH_MISTRALRS_BIN", "mistralrs-server");
        let vllm_rs_bin = resolve_binary_path("RUSTMESH_VLLM_RS_BIN", "vllm-rs");
        let mlx_bin = resolve_binary_path("RUSTMESH_MLX_SERVER_BIN", "mlx_lm.server")
            .or_else(|| resolve_binary_path("RUSTMESH_MLX_LAUNCH_BIN", "mlx.launch"));
        let (
            wsl_ready,
            wsl_ft_ready,
            wsl_betelgeuse_ready,
            wsl_strata_ready,
            wsl_tundra_ready,
            wsl_warpgrid_ready,
        ) = if cfg!(target_os = "windows") {
            let wsl_bin = super::freetoken_sidecar::resolve_wsl_binary_path_cached();
            (
                super::freetoken_sidecar::cached_wsl2_distro_ready(wsl_bin.as_deref()),
                super::freetoken_sidecar::cached_wsl2_freetoken_cli_ready(wsl_bin.as_deref()),
                super::freetoken_sidecar::cached_wsl2_cli_ready(
                    wsl_bin.as_deref(),
                    "Ubuntu",
                    "betelgeuse",
                ),
                super::freetoken_sidecar::cached_wsl2_cli_ready(
                    wsl_bin.as_deref(),
                    "Ubuntu",
                    "strata",
                ),
                super::freetoken_sidecar::cached_wsl2_cli_ready(
                    wsl_bin.as_deref(),
                    "Ubuntu",
                    "tundra",
                ),
                super::freetoken_sidecar::cached_wsl2_cli_ready(
                    wsl_bin.as_deref(),
                    "Ubuntu",
                    "warpgrid",
                ),
            )
        } else {
            (false, false, false, false, false, false)
        };
        Self::format_discovered_engines_json(
            llama_bin.is_some(),
            None,
            None,
            magnitude_bin.is_some(),
            freetoken_bin.is_some(),
            betelgeuse_bin.is_some(),
            strata_bin.is_some(),
            None,
            tundra_bin.is_some(),
            None,
            warpgrid_bin.is_some(),
            None,
            rpc_bin.is_some(),
            None,
            ik_bin.is_some(),
            mistral_bin.is_some(),
            vllm_rs_bin.is_some(),
            mlx_bin.is_some(),
            wsl_ready,
            wsl_ft_ready,
            wsl_betelgeuse_ready,
            wsl_strata_ready,
            wsl_tundra_ready,
            wsl_warpgrid_ready,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn format_discovered_engines_json(
        llama_avail: bool,
        llama_build: Option<u64>,
        llama_version_line: Option<&str>,
        magnitude_avail: bool,
        freetoken_avail: bool,
        betelgeuse_avail: bool,
        strata_avail: bool,
        strata_version: Option<&str>,
        tundra_avail: bool,
        tundra_version: Option<&str>,
        warpgrid_avail: bool,
        warpgrid_version: Option<&str>,
        rpc_avail: bool,
        rpc_build: Option<u64>,
        ik_avail: bool,
        mistral_avail: bool,
        vllm_rs_avail: bool,
        mlx_avail: bool,
        wsl_avail: bool,
        wsl_ft_avail: bool,
        wsl_betelgeuse_avail: bool,
        wsl_strata_avail: bool,
        wsl_tundra_avail: bool,
        wsl_warpgrid_avail: bool,
    ) -> Value {
        json!({
            "rustmesh_native": {
                "available": true,
                "built_in": true,
                "experimental": true,
                "execution": "cpu",
                "default_execution": "cpu",
                "cuda_opt_in_supported": native_cuda_supported(),
                "cuda_runtime_verified": null,
                "kv_cache": "f32",
                "sampling": "greedy",
                "supports_rpc_multi_machine_split": false,
                "parallel_slots": 1,
                "formats": ["f32", "f16", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0",
                    "iq1_s", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s"],
                "architecture": "Dense Llama or hybrid Qwen 3.5 MoE with byte BPE and ChatML"
            },
            "llama_server": {
                "available": llama_avail,
                "build_number": llama_build,
                "version_line": llama_version_line,
                "supports_rpc_multi_machine_split": llama_avail,
                "supports_flash_attn_and_kv_quant": llama_avail,
                "supports_sarathi_ubatch_chunked_prefill": llama_avail,
                "supports_shared_prefix_slot_reuse": llama_avail,
                "supports_zero_vram_ngram_speculation": llama_avail,
                "supports_dflash2_block_diffusion_auto_pair": llama_avail,
                "supports_auto_ple_cpu_offload": true,
            },
            "magnitude": {
                "available": magnitude_avail,
                "license": "Apache-2.0",
                "default_port": 10100,
                "openai_base_path": "/inference/v1",
                "supports_three_tier_gpu_ram_nvme_streaming": true,
                "supports_predictive_expert_prefetch": true,
                "supports_per_chip_kernel_autotuning": true,
                "supports_flexing_idle_kv": true,
                "zero_ssd_flash_wear": null,
            },
            "freetoken": {
                "available": freetoken_avail || wsl_ft_avail,
                "native_binary": freetoken_avail,
                "wsl2_cuda_bridge_ready": wsl_ft_avail,
                "native_cross_os_qstar_kernel_ready": null,
                "llama_fallback_available": llama_avail,
                "experimental": true,
                "release_stage": "experimental",
                "license": "Apache-2.0",
                "default_port": 1919,
                "openai_base_path": "/v1",
                "supports_q_star_bandwidth_adaptive_coexec": true,
                "supports_elastic_kv_expert_vram": true,
                "supports_mtp_and_dflash_sidecars": true,
                "supports_ftw_and_gguf": true,
            },
            "betelgeuse": {
                "available": betelgeuse_avail || wsl_betelgeuse_avail,
                "native_binary": betelgeuse_avail,
                "wsl2_cuda_bridge_ready": wsl_betelgeuse_avail,
                "supports_basinkv_nvfp4_512k": true,
                "supports_moe_bounded_vram_expert_cache": true,
                "supports_dflash2_mxfp4_sagittarius": true,
            },
            "strata": {
                "available": strata_avail || wsl_strata_avail,
                "native_binary": strata_avail,
                "wsl2_cuda_bridge_ready": wsl_strata_avail,
                "engine_version_target": strata_version.unwrap_or("v0.2.42"),
                "installed_version": strata_version,
                "unified_main_engine": true,
                "supports_4tier_dynamic_expert_engine": true,
                "supports_tiered_vram_ram_nvme_moe": true,
                "supports_all_four_k_quant_builds": true,
                "supports_s4k_s3k_mxfp4_s8k": true,
                "supports_bf16_word_table": true,
                "supports_dflash2_nvidia_and_intel_arc": true,
                "supports_dmtp5_and_fast_partial_mtp": true,
                "supports_auto_mtp_all_vendors": true,
                "supports_intel_arc_vision": true,
                "supports_smart_vision_mode": true,
                "supports_apple_m5_max_metal": true,
                "supports_128k_native_context": true,
                "supports_elastic_1m_context": true,
                "supports_8gb_128k_zero_ssd": true,
            },
            "tundra": {
                "available": tundra_avail || wsl_tundra_avail,
                "native_binary": tundra_avail,
                "wsl2_cuda_bridge_ready": wsl_tundra_avail,
                "installed_version": tundra_version,
                "license": "MIT",
                "target_architecture": "nvidia_ampere_sm86_sm80",
                "default_port": 8080,
                "openai_base_path": "/v1",
                "supports_kv_type_select": true,
                "supported_kv_types": ["auto", "fp16", "bf16", "fp8", "q8", "q4"],
                "supports_three_tier_offload": true,
                "supports_multi_gpu_tp_ep": true,
                "supports_specdec_dflash2_mtp": true,
                "supports_runtime_cvec": true,
                "security_policy": "loopback_only_over_encrypted_quic_tunnel",
            },
            "warpgrid": {
                "available": warpgrid_avail || wsl_warpgrid_avail,
                "native_binary": warpgrid_avail,
                "wsl2_cuda_bridge_ready": wsl_warpgrid_avail,
                "installed_version": warpgrid_version,
                "license": "Apache-2.0",
                "default_port": 8888,
                "openai_base_path": "/v1",
                "supports_exl3_mixed_bit_moe": true,
                "supports_adaptive_speculative_decoding": true,
                "supports_nvme_radix_prefix_cache": true,
                "warplink_exposed_on_lan": false,
                "security_policy": "loopback_only_over_encrypted_quic_tunnel",
            },
            "rpc_server": {
                "available": rpc_avail,
                "build_number": rpc_build,
                "default_port": 50052,
                "security_policy": "loopback_only_over_encrypted_quic_tunnel",
            },
            "ik_llama_cpp": {
                "available": ik_avail,
                "supports_pascal_dp4a_repack": ik_avail,
            },
            "mistral_rs": {
                "available": mistral_avail,
                "pure_rust_candle_cuda_metal_isq": true,
            },
            "vllm_rs": {
                "available": vllm_rs_avail,
                "pure_rust_paged_attention_continuous_batching": true,
            },
            "mlx_jaccl": {
                "available": mlx_avail,
                "apple_silicon_tb5_rdma_tp": true,
            },
            "wsl2_cuda_bridge": {
                "available": wsl_avail,
                "supported_engines": ["betelgeuse", "freetoken", "strata", "tundra", "warpgrid", "wsl_sglang", "wsl_vllm"],
            }
        })
    }

    /// Probes host availability of programmable inference binaries without hardcoding user paths.
    pub fn discover_available_engines() -> Value {
        let llama_bin = resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server");
        let betelgeuse_bin = resolve_binary_path("RUSTMESH_BETELGEUSE_BIN", "betelgeuse");
        let strata_bin = resolve_binary_path("RUSTMESH_STRATA_BIN", "strata");
        let tundra_bin = resolve_binary_path("RUSTMESH_TUNDRA_BIN", "tundra");
        let magnitude_bin = resolve_binary_path("RUSTMESH_MAGNITUDE_BIN", "magnitude");
        let freetoken_bin = resolve_freetoken_binary_path();
        let warpgrid_bin = resolve_binary_path("RUSTMESH_WARPGRID_BIN", "warpgrid");
        let rpc_bin = resolve_binary_path("RUSTMESH_RPC_SERVER_BIN", "rpc-server");
        let ik_bin = resolve_binary_path("RUSTMESH_IK_LLAMA_BIN", "ik-llama-server");
        let mistral_bin = resolve_binary_path("RUSTMESH_MISTRALRS_BIN", "mistralrs-server");
        let vllm_rs_bin = resolve_binary_path("RUSTMESH_VLLM_RS_BIN", "vllm-rs");
        let mlx_bin = resolve_binary_path("RUSTMESH_MLX_SERVER_BIN", "mlx_lm.server")
            .or_else(|| resolve_binary_path("RUSTMESH_MLX_LAUNCH_BIN", "mlx.launch"));
        let (
            wsl_ready,
            wsl_ft_ready,
            wsl_betelgeuse_ready,
            wsl_strata_ready,
            wsl_tundra_ready,
            wsl_warpgrid_ready,
        ) = if cfg!(target_os = "windows") {
            let wsl_bin = super::freetoken_sidecar::resolve_wsl_binary_path_cached();
            (
                super::freetoken_sidecar::probe_wsl2_distro_ready(wsl_bin.as_deref()),
                super::freetoken_sidecar::probe_wsl2_freetoken_cli_ready(
                    wsl_bin.as_deref(),
                    "Ubuntu",
                ),
                super::freetoken_sidecar::probe_wsl2_cli_ready(
                    wsl_bin.as_deref(),
                    "Ubuntu",
                    "betelgeuse",
                ),
                super::freetoken_sidecar::probe_wsl2_cli_ready(
                    wsl_bin.as_deref(),
                    "Ubuntu",
                    "strata",
                ),
                super::freetoken_sidecar::probe_wsl2_cli_ready(
                    wsl_bin.as_deref(),
                    "Ubuntu",
                    "tundra",
                ),
                super::freetoken_sidecar::probe_wsl2_cli_ready(
                    wsl_bin.as_deref(),
                    "Ubuntu",
                    "warpgrid",
                ),
            )
        } else {
            (false, false, false, false, false, false)
        };
        let strata_ver = strata_bin
            .as_deref()
            .and_then(|p| probe_cli_semver_tag(Path::new(p)));
        let tundra_ver = tundra_bin
            .as_deref()
            .and_then(|p| probe_cli_semver_tag(Path::new(p)));
        let warpgrid_ver = warpgrid_bin
            .as_deref()
            .and_then(|p| probe_cli_semver_tag(Path::new(p)));
        let llama_ver = llama_bin
            .as_deref()
            .map(|p| rustmesh_core::probe_llama_binary_version(Path::new(p)));
        let rpc_build = rpc_bin.as_deref().and_then(|rp| {
            let rp_parent = Path::new(rp).parent();
            let lp_parent = llama_bin.as_deref().and_then(|lp| Path::new(lp).parent());
            if rp_parent.is_some() && rp_parent == lp_parent {
                llama_ver.as_ref().and_then(|v| v.build_number)
            } else {
                rustmesh_core::probe_llama_binary_version(Path::new(rp)).build_number
            }
        });
        Self::format_discovered_engines_json(
            llama_bin.is_some(),
            llama_ver.as_ref().and_then(|v| v.build_number),
            llama_ver.as_ref().map(|v| v.raw_version_line.as_str()),
            magnitude_bin.is_some(),
            freetoken_bin.is_some(),
            betelgeuse_bin.is_some(),
            strata_bin.is_some(),
            strata_ver.as_deref(),
            tundra_bin.is_some(),
            tundra_ver.as_deref(),
            warpgrid_bin.is_some(),
            warpgrid_ver.as_deref(),
            rpc_bin.is_some(),
            rpc_build,
            ik_bin.is_some(),
            mistral_bin.is_some(),
            vllm_rs_bin.is_some(),
            mlx_bin.is_some(),
            wsl_ready,
            wsl_ft_ready,
            wsl_betelgeuse_ready,
            wsl_strata_ready,
            wsl_tundra_ready,
            wsl_warpgrid_ready,
        )
    }
}

/// Extracts a normalized `vX.Y.Z` semantic version tag from `<bin> --version` output
/// with a bounded 2-second windowless timeout.
fn probe_cli_semver_tag(bin: &Path) -> Option<String> {
    let mut cmd = Command::new(bin);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().ok()?;
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let out = child.wait_with_output().ok()?;
    let combined = format!(
        "{} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    parse_semver_tag_from_text(&combined)
}

pub(super) fn parse_semver_tag_from_text(text: &str) -> Option<String> {
    for raw_tok in text.split_whitespace() {
        let cleaned = raw_tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.');
        let without_v = cleaned.strip_prefix('v').or_else(|| cleaned.strip_prefix('V')).unwrap_or(cleaned);
        let mut parts = without_v.split('.');
        let (Some(maj), Some(min), Some(pat)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if !maj.is_empty()
            && !min.is_empty()
            && !pat.is_empty()
            && maj.chars().all(|c| c.is_ascii_digit())
            && min.chars().all(|c| c.is_ascii_digit())
            && pat.chars().all(|c| c.is_ascii_digit())
        {
            return Some(format!("v{maj}.{min}.{pat}"));
        }
    }
    None
}

/// (llama.cpp b13360+) before falling back to legacy `rpc-server`.
pub fn resolve_binary_path(env_override: &str, default_name: &str) -> Option<String> {
    if let Ok(custom) = std::env::var(env_override) {
        let trimmed = custom.trim();
        if !trimmed.is_empty() && Path::new(trimmed).is_file() {
            return Some(trimmed.to_string());
        }
    }
    // On Linux, `/usr/bin/wsl` can exist from `wsmancli` (WS-Management), NOT Windows WSL2!
    // Never probe `"wsl"` on PATH on non-Windows hosts; only explicit `RUSTMESH_WSL_BIN` is allowed.
    if default_name == "wsl" && !cfg!(target_os = "windows") {
        return None;
    }
    let names: &[&str] = if default_name == "rpc-server" {
        &["ggml-rpc-server", "rpc-server"]
    } else if default_name == "freetoken" {
        &["freetoken", "ft"]
    } else if default_name == "betelgeuse" {
        &["bel-server", "betelgeuse"]
    } else {
        &[default_name]
    };
    if matches!(
        default_name,
        "llama-server" | "rpc-server" | "warpgrid" | "strata" | "betelgeuse"
    ) {
        let mut search_roots: Vec<PathBuf> = Vec::new();
        if let Ok(self_exe) = std::env::current_exe() {
            if let Some(dir) = self_exe.parent() {
                search_roots.push(dir.to_path_buf());
            }
        }
        for env_key in [
            "RUSTMESH_INSTALL_DIR",
            "RUSTMESH_DATA_DIR",
            "RUSTMESH_NODE_DIR",
        ] {
            if let Ok(val) = std::env::var(env_key) {
                let p = PathBuf::from(val.trim());
                if !p.as_os_str().is_empty() {
                    search_roots.push(p.join("engine"));
                    search_roots.push(p.join("bin"));
                    search_roots.push(p);
                }
            }
        }
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let rm = PathBuf::from(local_app).join("RustMesh");
            search_roots.push(rm.join("engine"));
            search_roots.push(rm.join("bin"));
            search_roots.push(rm.join("node"));
        }
        if let Ok(xdg_data) = std::env::var("XDG_DATA_HOME") {
            let xdg = xdg_data.trim();
            if !xdg.is_empty() {
                let rm = PathBuf::from(xdg).join("rustmesh");
                search_roots.push(rm.join("engine"));
                search_roots.push(rm.join("bin"));
                search_roots.push(rm);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let h = PathBuf::from(home.trim());
            if !h.as_os_str().is_empty() {
                let xdg_default = h.join(".local").join("share").join("rustmesh");
                search_roots.push(xdg_default.join("engine"));
                search_roots.push(xdg_default.join("bin"));
                search_roots.push(xdg_default);
                let mac_support = h
                    .join("Library")
                    .join("Application Support")
                    .join("RustMesh");
                search_roots.push(mac_support.join("engine"));
                search_roots.push(mac_support.join("bin"));
                search_roots.push(mac_support);
                search_roots.push(h.join(".local").join("bin"));
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            search_roots.push(PathBuf::from("/opt/homebrew/bin"));
            search_roots.push(PathBuf::from("/usr/local/bin"));
        }
        for dir in search_roots {
            for sub in ["cuda", "engine", "", "bin", "vulkan", "strata", "betelgeuse", "warpgrid"] {
                let base = if sub.is_empty() {
                    dir.clone()
                } else {
                    dir.join(sub)
                };
                for name in names {
                    #[cfg(target_os = "windows")]
                    {
                        let exe = base.join(format!("{name}.exe"));
                        if exe.is_file() {
                            return Some(exe.to_string_lossy().to_string());
                        }
                    }
                    let cand = base.join(name);
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
            }
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in names {
                #[cfg(target_os = "windows")]
                {
                    let exe = dir.join(format!("{name}.exe"));
                    if exe.is_file() {
                        return Some(exe.to_string_lossy().to_string());
                    }
                }
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate.to_string_lossy().to_string());
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if matches!(default_name, "llama-server" | "rpc-server") {
            if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
                let pkg_root = PathBuf::from(&local_app)
                    .join("Microsoft")
                    .join("WinGet")
                    .join("Packages");
                if let Ok(entries) = std::fs::read_dir(pkg_root) {
                    for entry in entries.flatten() {
                        let fname = entry.file_name().to_string_lossy().to_ascii_lowercase();
                        if fname.starts_with("ggml.llamacpp") {
                            for name in names {
                                let exe = entry.path().join(format!("{name}.exe"));
                                if exe.is_file() {
                                    return Some(exe.to_string_lossy().to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
        if default_name == "warpgrid" {
            if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
                for cand in [
                    PathBuf::from(&local_app)
                        .join("Programs")
                        .join("WarpGrid")
                        .join("warpgrid.exe"),
                    PathBuf::from(&local_app)
                        .join("WarpGrid")
                        .join("warpgrid.exe"),
                ] {
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
            }
            if let Ok(profile) = std::env::var("USERPROFILE") {
                let cand = PathBuf::from(profile)
                    .join(".local")
                    .join("bin")
                    .join("warpgrid.exe");
                if cand.is_file() {
                    return Some(cand.to_string_lossy().to_string());
                }
            }
        }
        if default_name == "strata" {
            if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
                for cand in [
                    PathBuf::from(&local_app)
                        .join("Programs")
                        .join("Strata")
                        .join("strata.exe"),
                    PathBuf::from(&local_app)
                        .join("Programs")
                        .join("Strata")
                        .join("bin")
                        .join("strata.exe"),
                    PathBuf::from(&local_app)
                        .join("Strata")
                        .join("strata.exe"),
                ] {
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
            }
            if let Ok(profile) = std::env::var("USERPROFILE") {
                let cand = PathBuf::from(profile)
                    .join(".local")
                    .join("bin")
                    .join("strata.exe");
                if cand.is_file() {
                    return Some(cand.to_string_lossy().to_string());
                }
            }
        }
        if default_name == "betelgeuse" {
            if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
                for cand in [
                    PathBuf::from(&local_app)
                        .join("Programs")
                        .join("Betelgeuse")
                        .join("bin")
                        .join("bel-server.exe"),
                    PathBuf::from(&local_app)
                        .join("Programs")
                        .join("Betelgeuse")
                        .join("bin")
                        .join("betelgeuse.exe"),
                    PathBuf::from(&local_app)
                        .join("Betelgeuse")
                        .join("bin")
                        .join("bel-server.exe"),
                ] {
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
            }
        }
        if default_name == "magnitude" {
            if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
                for cand in [
                    PathBuf::from(&local_app)
                        .join("Programs")
                        .join("Magnitude CLI")
                        .join("magnitude.exe"),
                    PathBuf::from(&local_app)
                        .join("Programs")
                        .join("Magnitude")
                        .join("magnitude.exe"),
                    PathBuf::from(&local_app)
                        .join("Magnitude")
                        .join("magnitude.exe"),
                ] {
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
            }
            if let Ok(profile) = std::env::var("USERPROFILE") {
                let mag_root = PathBuf::from(profile).join(".magnitude");
                let cand = mag_root.join("bin").join("magnitude.exe");
                if cand.is_file() {
                    return Some(cand.to_string_lossy().to_string());
                }
                if let Ok(vers) = std::fs::read_dir(mag_root.join("cli")) {
                    if let Some(best) = vers
                        .flatten()
                        .map(|e| e.path().join("magnitude.exe"))
                        .filter(|p| p.is_file())
                        .max()
                    {
                        return Some(best.to_string_lossy().to_string());
                    }
                }
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let mut unix_dirs: Vec<PathBuf> = Vec::new();
        if let Ok(xdg_data) = std::env::var("XDG_DATA_HOME") {
            let xdg = xdg_data.trim();
            if !xdg.is_empty() {
                let rm = PathBuf::from(xdg).join("rustmesh");
                unix_dirs.push(rm.join("engine"));
                unix_dirs.push(rm.join("bin"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let h = PathBuf::from(home.trim());
            if !h.as_os_str().is_empty() {
                let xdg_default = h.join(".local").join("share").join("rustmesh");
                unix_dirs.push(xdg_default.join("engine"));
                unix_dirs.push(xdg_default.join("bin"));
                let mac_support = h
                    .join("Library")
                    .join("Application Support")
                    .join("RustMesh");
                unix_dirs.push(mac_support.join("engine"));
                unix_dirs.push(mac_support.join("bin"));
                unix_dirs.push(h.join(".local").join("bin"));
                #[cfg(target_os = "macos")]
                if matches!(
                    default_name,
                    "freetoken" | "ft" | "mlx.launch" | "mlx_lm.server"
                ) {
                    unix_dirs.extend(macos_user_python_bin_dirs(&h));
                }
            }
        }
        unix_dirs.push(PathBuf::from("/opt/homebrew/bin"));
        unix_dirs.push(PathBuf::from("/usr/local/bin"));
        for dir in unix_dirs {
            for name in names {
                let cand = dir.join(name);
                if cand.is_file() {
                    return Some(cand.to_string_lossy().to_string());
                }
            }
        }
        if default_name == "warpgrid" {
            if let Ok(home) = std::env::var("HOME") {
                let h = PathBuf::from(home.trim());
                for cand in [
                    h.join(".local")
                        .join("opt")
                        .join("warpgrid")
                        .join("bin")
                        .join("warpgrid"),
                    h.join(".local").join("bin").join("warpgrid"),
                ] {
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
            }
        }
        if default_name == "strata" {
            if let Ok(home) = std::env::var("HOME") {
                let h = PathBuf::from(home.trim());
                for cand in [
                    h.join(".local")
                        .join("opt")
                        .join("strata")
                        .join("bin")
                        .join("strata"),
                    h.join(".local")
                        .join("opt")
                        .join("strata")
                        .join("strata"),
                    h.join(".local").join("bin").join("strata"),
                ] {
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
            }
        }
        if default_name == "betelgeuse" {
            if let Ok(home) = std::env::var("HOME") {
                let h = PathBuf::from(home.trim());
                for cand in [
                    h.join(".local")
                        .join("opt")
                        .join("betelgeuse")
                        .join("bin")
                        .join("bel-server"),
                    h.join(".local")
                        .join("opt")
                        .join("betelgeuse")
                        .join("bin")
                        .join("betelgeuse"),
                    h.join(".local").join("bin").join("bel-server"),
                    h.join(".local").join("bin").join("betelgeuse"),
                ] {
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
            }
        }
        if default_name == "magnitude" {
            if let Ok(home) = std::env::var("HOME") {
                for cand in [
                    PathBuf::from(&home)
                        .join(".magnitude")
                        .join("bin")
                        .join("magnitude"),
                    PathBuf::from(&home)
                        .join(".local")
                        .join("bin")
                        .join("magnitude"),
                ] {
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
                if let Ok(vers) =
                    std::fs::read_dir(PathBuf::from(&home).join(".magnitude").join("cli"))
                {
                    if let Some(best) = vers
                        .flatten()
                        .map(|e| e.path().join("magnitude"))
                        .filter(|p| p.is_file())
                        .max()
                    {
                        return Some(best.to_string_lossy().to_string());
                    }
                }
            }
            for cand in ["/usr/local/bin/magnitude", "/opt/homebrew/bin/magnitude"] {
                if Path::new(cand).is_file() {
                    return Some(cand.to_string());
                }
            }
        }
    }
    None
}

/// Resolves Apache-2.0 `FlashML-org/FreeToken` CLI (`freetoken` or `ft`) across `RUSTMESH_FREETOKEN_BIN`,
/// `PATH`, `uv tool` bin dirs (`~/.local/bin`), Python user Scripts, and standard OS install roots.
/// Uses a 60-second in-memory cache (invalidated automatically when `RUSTMESH_FREETOKEN_BIN` changes
/// or `invalidate_engine_discovery_cache()` is called) so HTTP status/plan routes execute in `<1 us`
/// without scanning 40+ `PATH` directories on Tokio worker threads.
type BinPathCacheSlot = Option<(Instant, Option<String>, Option<String>)>;

fn freetoken_bin_cache() -> &'static std::sync::Mutex<BinPathCacheSlot> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<BinPathCacheSlot>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(None))
}

fn magnitude_bin_cache() -> &'static std::sync::Mutex<BinPathCacheSlot> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<BinPathCacheSlot>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(None))
}

pub fn invalidate_binary_path_caches() {
    if let Ok(mut g) = freetoken_bin_cache().lock() {
        *g = None;
    }
    if let Ok(mut g) = magnitude_bin_cache().lock() {
        *g = None;
    }
    super::freetoken_sidecar::invalidate_freetoken_sidecar_caches();
}

pub fn resolve_magnitude_binary_path_cached() -> Option<String> {
    let env_val = std::env::var("RUSTMESH_MAGNITUDE_BIN").ok();
    if let Ok(guard) = magnitude_bin_cache().lock() {
        if let Some((ts, cached_env, cached_path)) = guard.as_ref() {
            if ts.elapsed() < Duration::from_secs(60) && *cached_env == env_val {
                return cached_path.clone();
            }
        }
    }
    let resolved = resolve_binary_path("RUSTMESH_MAGNITUDE_BIN", "magnitude");
    if let Ok(mut guard) = magnitude_bin_cache().lock() {
        *guard = Some((Instant::now(), env_val, resolved.clone()));
    }
    resolved
}

pub fn resolve_freetoken_binary_path() -> Option<String> {
    let env_val = std::env::var("RUSTMESH_FREETOKEN_BIN").ok();
    if let Ok(guard) = freetoken_bin_cache().lock() {
        if let Some((ts, cached_env, cached_path)) = guard.as_ref() {
            if ts.elapsed() < Duration::from_secs(60) && *cached_env == env_val {
                return cached_path.clone();
            }
        }
    }
    let resolved = resolve_freetoken_binary_path_uncached();
    if let Ok(mut guard) = freetoken_bin_cache().lock() {
        *guard = Some((Instant::now(), env_val, resolved.clone()));
    }
    resolved
}

fn resolve_freetoken_binary_path_uncached() -> Option<String> {
    // Single-pass scan for `["freetoken", "ft"]` across RUSTMESH_FREETOKEN_BIN and PATH.
    if let Some(p) = resolve_binary_path("RUSTMESH_FREETOKEN_BIN", "freetoken") {
        return Some(p);
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let home = PathBuf::from(profile);
            for cand in [
                home.join(".local").join("bin").join("freetoken.exe"),
                home.join(".local").join("bin").join("ft.exe"),
            ] {
                if cand.is_file() {
                    return Some(cand.to_string_lossy().to_string());
                }
            }
        }
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let la = PathBuf::from(local_app);
            for cand in [
                la.join("Programs").join("FreeToken").join("freetoken.exe"),
                la.join("Programs").join("FreeToken").join("ft.exe"),
                la.join("Programs").join("FreeToken Desktop").join("ft.exe"),
                la.join("Programs")
                    .join("FreeToken Desktop")
                    .join("freetoken.exe"),
                la.join("Programs").join("FlashML").join("ft.exe"),
                la.join("FreeToken").join("ft.exe"),
            ] {
                if cand.is_file() {
                    return Some(cand.to_string_lossy().to_string());
                }
            }
        }
        if let Ok(prog_files) = std::env::var("ProgramFiles") {
            let pf = PathBuf::from(prog_files);
            for cand in [
                pf.join("FreeToken").join("ft.exe"),
                pf.join("FreeToken").join("freetoken.exe"),
                pf.join("FreeToken Desktop").join("ft.exe"),
            ] {
                if cand.is_file() {
                    return Some(cand.to_string_lossy().to_string());
                }
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            let py_root = PathBuf::from(appdata).join("Python");
            if let Ok(entries) = std::fs::read_dir(py_root) {
                for ent in entries.flatten() {
                    let scripts = ent.path().join("Scripts");
                    for exe in ["freetoken.exe", "ft.exe"] {
                        let cand = scripts.join(exe);
                        if cand.is_file() {
                            return Some(cand.to_string_lossy().to_string());
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let h = PathBuf::from(home);
            for cand in [
                h.join(".local").join("bin").join("freetoken"),
                h.join(".local").join("bin").join("ft"),
            ] {
                if cand.is_file() {
                    return Some(cand.to_string_lossy().to_string());
                }
            }
            #[cfg(target_os = "macos")]
            for py_bin in macos_user_python_bin_dirs(&h) {
                for name in ["freetoken", "ft"] {
                    let cand = py_bin.join(name);
                    if cand.is_file() {
                        return Some(cand.to_string_lossy().to_string());
                    }
                }
            }
        }
        for cand in [
            "/usr/local/bin/freetoken",
            "/usr/local/bin/ft",
            "/opt/homebrew/bin/freetoken",
            "/opt/homebrew/bin/ft",
        ] {
            if Path::new(cand).is_file() {
                return Some(cand.to_string());
            }
        }
    }
    None
}

/// Enumerates `$HOME/Library/Python/*/bin` user script directories on macOS (sorted newest-first)
/// so `pip install --user` installs of `freetoken`, `ft`, `mlx.launch`, and `mlx_lm.server` are
/// discovered automatically without requiring manual shell `PATH` edits.
#[cfg(any(target_os = "macos", test))]
pub fn macos_user_python_bin_dirs(home: &Path) -> Vec<PathBuf> {
    let py_root = home.join("Library").join("Python");
    let Ok(entries) = std::fs::read_dir(py_root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path().join("bin"))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.reverse();
    dirs
}

/// Resolves an explicit `.gguf` file path OR searches `RUSTMESH_MODEL_CACHE` / `lms ls --json`.
pub fn resolve_gguf_model_path(model_or_path: &str) -> Result<String, String> {
    let trimmed = model_or_path.trim();
    if trimmed.is_empty() {
        return Err("Model path or model key must not be empty.".to_string());
    }
    let direct = Path::new(trimmed);
    if direct.is_file() {
        return Ok(direct.to_string_lossy().to_string());
    }
    // Check configured model & shard directories + bounded depth-2 basename search (zero hardcoded paths)
    for root in candidate_lmstudio_model_roots() {
        let joined = root.join(trimmed);
        if joined.is_file() {
            return Ok(joined.to_string_lossy().to_string());
        }
    }
    let want_gguf = if trimmed.to_ascii_lowercase().ends_with(".gguf") {
        trimmed.to_ascii_lowercase()
    } else {
        format!("{}.gguf", trimmed.to_ascii_lowercase())
    };
    fn find_gguf_bounded(
        dir: &Path,
        depth: u8,
        target: &str,
        prefix_mode: bool,
    ) -> Option<PathBuf> {
        let entries = std::fs::read_dir(dir).ok()?;
        let mut subs = Vec::new();
        for ent in entries.flatten() {
            let p = ent.path();
            if p.is_file() {
                let fl = ent.file_name().to_string_lossy().to_ascii_lowercase();
                let hit = if prefix_mode {
                    fl.ends_with(".gguf")
                        && fl.starts_with(target)
                        && rustmesh_core::classify_gguf_model_role(&fl) == "primary"
                } else {
                    fl == target
                };
                if hit {
                    return Some(p);
                }
            } else if depth > 0 && p.is_dir() {
                subs.push(p);
            }
        }
        for sub in subs {
            if let Some(hit) = find_gguf_bounded(&sub, depth - 1, target, prefix_mode) {
                return Some(hit);
            }
        }
        None
    }
    let roots = candidate_lmstudio_model_roots();
    for root in &roots {
        if let Some(found) = find_gguf_bounded(root, 3, &want_gguf, false) {
            return Ok(found.to_string_lossy().to_string());
        }
    }
    let stem_prefix = trimmed.trim_end_matches(".gguf").to_ascii_lowercase();
    if stem_prefix.len() >= 6 {
        for root in &roots {
            if let Some(found) = find_gguf_bounded(root, 3, &stem_prefix, true) {
                return Ok(found.to_string_lossy().to_string());
            }
        }
    }
    // Try resolving LM Studio model key via `lms ls --json` + configured models root
    if let Some(lms_bin) = resolve_binary_path("RUSTMESH_LMS_BIN", "lms") {
        let mut cmd = Command::new(lms_bin);
        cmd.args(["ls", "--json"]);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                if let Ok(entries) = serde_json::from_slice::<Vec<Value>>(&out.stdout) {
                    if let Some(rel) = entries.iter().find_map(|e| {
                        let key = e.get("modelKey").and_then(Value::as_str).unwrap_or("");
                        let idx = e
                            .get("indexedModelIdentifier")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if key.eq_ignore_ascii_case(trimmed) || idx.eq_ignore_ascii_case(trimmed) {
                            e.get("path").and_then(Value::as_str).map(str::to_string)
                        } else {
                            None
                        }
                    }) {
                        if Path::new(&rel).is_file() {
                            return Ok(rel);
                        }
                        for root in candidate_lmstudio_model_roots() {
                            let full = root.join(&rel);
                            if full.is_file() {
                                return Ok(full.to_string_lossy().to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    Err(format!(
        "Could not locate local GGUF file for '{trimmed}'. Supply an absolute .gguf path or set RUSTMESH_MODEL_CACHE."
    ))
}

pub(super) fn candidate_lmstudio_model_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for env_key in ["RUSTMESH_SHARD_DIR", "RUSTMESH_MODEL_CACHE"] {
        if let Ok(custom) = std::env::var(env_key) {
            if !custom.trim().is_empty() {
                roots.push(PathBuf::from(custom.trim()));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent_root) = exe.parent().and_then(|p| p.parent()) {
            let sib_models = parent_root.join("models");
            if sib_models.is_dir() {
                roots.push(sib_models);
            }
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let home_path = PathBuf::from(home);
        // Check LM Studio settings.json dynamically (both ~/.cache/lm-studio and ~/.lmstudio)
        for settings in [
            home_path
                .join(".cache")
                .join("lm-studio")
                .join("settings.json"),
            home_path.join(".lmstudio").join("settings.json"),
        ] {
            if let Ok(raw) = std::fs::read_to_string(&settings) {
                if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                    if let Some(dir) = val
                        .get("downloadsFolder")
                        .or_else(|| val.pointer("/models/directory"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        roots.push(PathBuf::from(dir));
                    }
                }
            }
        }
        roots.push(home_path.join(".cache").join("lm-studio").join("models"));
        roots.push(home_path.join(".lmstudio").join("models"));
    }
    roots
}
