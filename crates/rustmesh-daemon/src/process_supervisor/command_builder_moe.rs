//! Launch specification builders for Betelgeuse, Strata, Magnitude, and FreeToken MoE runtimes.

use super::*;

/// Normalizes a KV cache dtype string into Tundra v0.2.0's canonical `--kv-type` allowlist
/// (`auto`, `fp16`, `bf16`, `fp8`, `q8`, `q4`).
pub(crate) fn sanitize_tundra_kv_type(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok("auto"),
        "fp16" | "f16" => Ok("fp16"),
        "bf16" => Ok("bf16"),
        "fp8" | "fp8_e4m3" | "f8_e4m3" | "e4m3" | "fp8_kv" | "q8_0_fp8_e4m3" => Ok("fp8"),
        "q8" | "q8_0" | "int8" => Ok("q8"),
        "q4" | "q4_0" | "int4" => Ok("q4"),
        other => Err(format!(
            "Invalid Tundra --kv-type '{other}' (expected auto, fp16, bf16, fp8, q8, or q4)."
        )),
    }
}

/// Computes Strata's `--vram-expert-budget-mib`, clamping the implicit default to
/// `(free_vram_mib.saturating_sub(1536)).max(1024)` on 8-16 GB Macs / low-headroom hosts
/// (`0 < free_vram_mib < 10_240`) so wired Metal/VRAM allocations never starve the OS.
pub fn compute_strata_default_expert_budget_mib(
    explicit: Option<u64>,
    free_vram_mib: u64,
) -> u64 {
    let default_budget = if free_vram_mib > 0 && free_vram_mib < 10_240 {
        free_vram_mib.saturating_sub(1_536).max(1_024)
    } else {
        8_192
    };
    explicit.unwrap_or(default_budget).clamp(1_024, 196_608)
}

impl RealProcessSupervisor {
    /// Bounded, cached capability discovery used only by planning and launch construction.
    /// Capture to a temporary file so verbose help cannot deadlock a full stdout pipe.
    pub(crate) fn probe_freetoken_serve_help(
        native: Option<&str>, wsl: Option<&str>, distro: &str, wsl_cli: Option<&str>,
    ) -> Option<String> {
        use std::io::{Read, Seek};
        use std::sync::{Mutex, OnceLock};
        type HelpCache = BTreeMap<String, (Instant, Option<String>)>;
        static CACHE: OnceLock<Mutex<HelpCache>> = OnceLock::new();
        let (program, mut args) = if let Some(bin) = native {
            (bin, Vec::<String>::new())
        } else {
            if !is_safe_wsl_distro(distro) { return None; }
            let cli = wsl_cli.map(str::to_owned).or_else(||
                super::freetoken_sidecar::resolve_wsl2_freetoken_cli(wsl, distro))?;
            (wsl?, vec!["-d".into(), distro.into(), "--".into(), cli])
        };
        args.extend(["serve".into(), "--help".into()]);
        let stamp = std::fs::metadata(program).ok().and_then(|m| m.modified().ok());
        let key = format!("{program:?}:{stamp:?}:{args:?}");
        let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some((_, help)) = guard.get(&key).filter(|(at, _)| at.elapsed() < Duration::from_secs(60)) {
                return help.clone();
            }
        }
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
        let path = std::env::temp_dir().join(format!("rustmesh-freetoken-help-{}-{nonce}.tmp", std::process::id()));
        let result = (|| {
            let mut capture = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path).ok()?;
            let mut cmd = Command::new(program);
            cmd.args(&args).stdin(Stdio::null()).stdout(capture.try_clone().ok()?).stderr(Stdio::null());
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000);
            }
            let mut child = cmd.spawn().ok()?;
            let start = Instant::now();
            let success = loop {
                match child.try_wait() {
                    Ok(Some(status)) => break status.success(),
                    Ok(None) if start.elapsed() < Duration::from_millis(2_500)
                        && capture.metadata().is_ok_and(|m| m.len() <= 262_144) => {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    _ => { let _ = child.kill(); break false; }
                }
            };
            // Every branch reaps its exact child before returning or reading the capture.
            let _ = child.wait();
            drop(child);
            if !success { return None; }
            capture.rewind().ok()?;
            let mut help = String::new();
            capture.take(262_144).read_to_string(&mut help).ok()?;
            help.contains("--model").then_some(help)
        })();
        let _ = std::fs::remove_file(&path);
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 32 { guard.clear(); }
            guard.insert(key, (Instant::now(), result.clone()));
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_moe_engine_launch_command(
        engine: RealEngineKind,
        req: &SpawnWorkerRequest,
        port: u16,
        ctx: u32,
        parallel: u32,
        alias: &str,
        hw_vram_mib: u64,
        free_vram_mib: u64,
        hw_tuning: &rustmesh_hw::AcceleratorTuningPack,
        clean_peers: Vec<String>,
        mut applied: Vec<String>,
        serve_options: impl FnOnce(Option<&str>, Option<&str>, &str, Option<&str>) -> Option<String>,
    ) -> Result<BuiltLaunchCommand, String> {
        match engine {

            RealEngineKind::Betelgeuse => {
                // Betelgeuse v0.10.1+ (Betelgeuse-AI/Betelgeuse, MIT License; BasinKV Apache-2.0):
                // Direct `bel-server` invocation (or `betelgeuse -dev` passthrough if only the
                // wrapper CLI is installed, with transparent WSL2 fallback on Windows).
                // Supports:
                //   1. Bounded-VRAM MoE hot-expert cache (`--moe-cache-mib`, `--moe-cache-cpu-share`, `--cpu-moe`/`--n-cpu-moe`)
                //   2. Host-backed NVFP4 BasinKV (`-ctk nvfp4 -ctv nvfp4 --kv-host-mib N --kv-hot-mib N`) up to 512K ctx
                //   3. Adaptive DFlash2 (`--spec-type draft-dflash2 -md <draft> -ngld 99 --spec-draft-n-max N --spec-draft-adaptive`)
                //   4. Packed Muse Glimmer 1.5 (`--glimmer-mode`, `--glimmer-draft`/`--glimmer-solo`, `--glimmer-basin`, `--glimmer-ngram`)
                //   5. Reversible `.gguf` control vectors (`--control-vector` / `--control-vector-scaled FNAME:SCALE`)
                //   6. Split PLE companion shards (`--ple <shard2>`)
                let resolved_model = resolve_gguf_model_path(&req.model).unwrap_or_else(|_| req.model.clone());
                let model_lower = resolved_model.to_ascii_lowercase();
                let requested_glimmer = req
                    .glimmer_mode
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_ascii_lowercase)
                    .or_else(|| {
                        if model_lower.contains("fq4-g256") || model_lower.contains("fq4_g256") {
                            Some(
                                if req
                                    .draft_model_path
                                    .as_deref()
                                    .map(str::trim)
                                    .is_some_and(|s| !s.is_empty())
                                {
                                    "agent".to_string()
                                } else {
                                    "base".to_string()
                                },
                            )
                        } else {
                            None
                        }
                    });
                if let Some(ref gmode) = requested_glimmer {
                    if !matches!(gmode.as_str(), "base" | "da2" | "da" | "agent" | "solo") {
                        return Err(format!(
                            "Invalid Betelgeuse --glimmer-mode '{gmode}' (expected base, da2, da, agent, or solo)."
                        ));
                    }
                }

                let bel_ctx = req
                    .context_tokens
                    .map(|c| c.clamp(2_048, 1_056_768))
                    .unwrap_or(ctx);
                let mut inner_args = vec![
                    "-m".into(),
                    resolved_model.clone(),
                    "--host".into(),
                    "127.0.0.1".into(),
                    "--port".into(),
                    port.to_string(),
                    "-c".into(),
                    bel_ctx.to_string(),
                    "--parallel".into(),
                    if requested_glimmer.is_some() {
                        "1".to_string()
                    } else {
                        parallel.to_string()
                    },
                    "-a".into(),
                    alias.to_string(),
                    "--fit".into(),
                    "off".into(),
                ];

                // Optional explicit or auto-detected 2-shard PLE companion (`--ple`)
                let explicit_ple = req
                    .ple_shard_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let auto_ple = if explicit_ple.is_none() && resolved_model.ends_with("-00001-of-00002.gguf") {
                    let cand = resolved_model.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf");
                    Path::new(&cand).is_file().then_some(cand)
                } else {
                    None
                };
                if let Some(ple_path) = explicit_ple.or(auto_ple) {
                    validate_safe_cli_value_arg("ple_shard_path", &ple_path)?;
                    inner_args.push("--ple".into());
                    inner_args.push(ple_path);
                    applied.push("betelgeuse_ple_shard=on".into());
                }

                if let Some(ref gmode) = requested_glimmer {
                    inner_args.push("--glimmer-mode".into());
                    inner_args.push(gmode.clone());
                    applied.push(format!("betelgeuse_glimmer_mode={gmode}"));
                    if let Some(draft) = req.draft_model_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                        validate_safe_cli_value_arg("draft_model_path", draft)?;
                        if gmode == "solo" {
                            inner_args.push("--glimmer-solo".into());
                            inner_args.push(draft.to_string());
                            applied.push("betelgeuse_glimmer_solospec=on".into());
                        } else if gmode != "base" {
                            inner_args.push("--glimmer-draft".into());
                            inner_args.push(draft.to_string());
                            applied.push("betelgeuse_glimmer_dflash2=on".into());
                        }
                    }
                    if let Some(bits) = req.glimmer_basin_bits {
                        let valid_bits = if bits <= 4 && gmode != "agent" { 4 } else { 8 };
                        inner_args.push("--glimmer-basin".into());
                        inner_args.push(valid_bits.to_string());
                        applied.push(format!("betelgeuse_glimmer_basin_bits={valid_bits}"));
                    }
                    if gmode == "agent" && req.glimmer_ngram == Some(true) {
                        inner_args.push("--glimmer-ngram".into());
                        applied.push("betelgeuse_glimmer_ngram=on".into());
                    }
                } else {
                    let ngl = req.n_gpu_layers.unwrap_or(99);
                    inner_args.push("-ngl".into());
                    inner_args.push(ngl.to_string());
                    inner_args.push("-fa".into());
                    inner_args.push("on".into());
                    let use_basinkv = req.enable_basinkv.unwrap_or(bel_ctx >= 65_536);
                    let hot_kv = req.basinkv_hot_kv_mib.unwrap_or(96).clamp(16, 1_024);
                    let default_host_kv: u64 = if bel_ctx >= 262_144 {
                        3_072
                    } else if bel_ctx >= 65_536 {
                        1_024
                    } else {
                        256
                    };
                    let host_kv = req
                        .basinkv_host_kv_mib
                        .unwrap_or(default_host_kv)
                        .clamp(128, 32_768);
                    if use_basinkv {
                        inner_args.push("-ctk".into());
                        inner_args.push("nvfp4".into());
                        inner_args.push("-ctv".into());
                        inner_args.push("nvfp4".into());
                        inner_args.push("--kv-host-mib".into());
                        inner_args.push(host_kv.to_string());
                        inner_args.push("--kv-hot-mib".into());
                        inner_args.push(hot_kv.to_string());
                        applied.push(format!(
                            "basinkv_host_backed_nvfp4=on,kv_host_mib={host_kv},kv_hot_mib={hot_kv},ctx={bel_ctx}"
                        ));
                    } else if let Some(ref kv_q) = req.kv_cache_quant {
                        let q_norm = match kv_q.trim().to_ascii_lowercase().as_str() {
                            "" | "auto" => None,
                            "q8_0_fp8_e4m3" => Some(if hw_tuning.supports_native_fp8 {
                                "f8_e4m3"
                            } else {
                                "q8_0"
                            }),
                            "fp8" | "fp8_e4m3" | "f8_e4m3" | "fp8_kv" => Some("f8_e4m3"),
                            "q8" | "q8_0" => Some("q8_0"),
                            "q4" | "q4_0" | "int4" => Some("q4_0"),
                            "q4_1" => Some("q4_1"),
                            "iq4_nl" => Some("iq4_nl"),
                            "q5_0" => Some("q5_0"),
                            "q5_1" => Some("q5_1"),
                            "nvfp4" => Some("nvfp4"),
                            "f16" | "fp16" => Some("f16"),
                            "bf16" => Some("bf16"),
                            "f32" | "fp32" => Some("f32"),
                            _ => Some("q8_0"),
                        };
                        if let Some(q) = q_norm {
                            inner_args.push("-ctk".into());
                            inner_args.push(q.to_string());
                            inner_args.push("-ctv".into());
                            inner_args.push(q.to_string());
                            applied.push(format!("betelgeuse_kv_cache_type={q}"));
                        }
                    }

                    if req.cpu_moe == Some(true) {
                        inner_args.push("--cpu-moe".into());
                        applied.push("betelgeuse_cpu_moe=all".into());
                    } else if let Some(n_cmoe) = req.n_cpu_moe {
                        inner_args.push("--n-cpu-moe".into());
                        inner_args.push(n_cmoe.to_string());
                        applied.push(format!("betelgeuse_n_cpu_moe={n_cmoe}"));
                    }
                    let requested_cache = req
                        .moe_cache_mib
                        .map(u64::from)
                        .or(req.expert_cache_mib);
                    if let Some(cache_mib) = requested_cache {
                        let clamped = cache_mib.clamp(512, 20_480);
                        inner_args.push("--moe-cache-mib".into());
                        inner_args.push(clamped.to_string());
                        applied.push(format!("betelgeuse_moe_cache_mib={clamped}"));
                    }
                    if let Some(share) = req.moe_cache_cpu_share {
                        if share.is_finite() {
                            let clamped = share.clamp(0.0, 1.0);
                            inner_args.push("--moe-cache-cpu-share".into());
                            inner_args.push(format!("{clamped:.2}"));
                            applied.push(format!("betelgeuse_moe_cache_cpu_share={clamped:.2}"));
                        }
                    }
                    if let Some(draft) = req.draft_model_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                        validate_safe_cli_value_arg("draft_model_path", draft)?;
                        let gamma = req.speculative_draft_max.unwrap_or(7).clamp(1, 16);
                        inner_args.push("--spec-type".into());
                        inner_args.push("draft-dflash2".into());
                        inner_args.push("-md".into());
                        inner_args.push(draft.to_string());
                        inner_args.push("-ngld".into());
                        inner_args.push("99".into());
                        inner_args.push("--spec-draft-n-max".into());
                        inner_args.push(gamma.to_string());
                        inner_args.push("--spec-draft-adaptive".into());
                        applied.push(format!("betelgeuse_adaptive_dflash2_n_max={gamma}"));
                    }
                }

                // Forward reversible `.gguf` control vectors (`--control-vector` / `--control-vector-scaled FNAME:SCALE`)
                if let Some(cvec) = req
                    .control_vector_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    validate_safe_cli_value_arg("control_vector_path", cvec)?;
                    let resolved_cvec = resolve_gguf_model_path(cvec).unwrap_or_else(|_| cvec.to_string());
                    let scale = req
                        .control_vector_scale
                        .filter(|s| s.is_finite())
                        .unwrap_or(1.0)
                        .clamp(-4.0, 4.0);
                    if (scale - 1.0).abs() <= 1e-4 {
                        inner_args.push("--control-vector".into());
                        inner_args.push(resolved_cvec);
                    } else {
                        inner_args.push("--control-vector-scaled".into());
                        inner_args.push(format!("{resolved_cvec}:{scale:.3}"));
                    }
                    if let Some((lo, hi)) = req.control_vector_layer_range {
                        let start = lo.min(hi).clamp(1, 512);
                        let end = lo.max(hi).clamp(start, 512);
                        inner_args.push("--control-vector-layer-range".into());
                        inner_args.push(start.to_string());
                        inner_args.push(end.to_string());
                        applied.push(format!(
                            "reversible_control_vector_scale={scale:.2},layers={start}..{end}"
                        ));
                    } else {
                        applied.push(format!("reversible_control_vector_scale={scale:.2}"));
                    }
                }

                let (program, args) = if let Some(native_bin) =
                    resolve_binary_path("RUSTMESH_BETELGEUSE_BIN", "betelgeuse")
                {
                    let is_wrapper = Path::new(&native_bin)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case("betelgeuse"));
                    let mut final_args = Vec::with_capacity(inner_args.len() + 1);
                    if is_wrapper {
                        final_args.push("-dev".into());
                    }
                    final_args.extend(inner_args);
                    (native_bin, final_args)
                } else if cfg!(target_os = "windows") {
                    let wsl = resolve_binary_path("RUSTMESH_WSL_BIN", "wsl").ok_or_else(|| {
                        "Neither native 'bel-server'/'betelgeuse' nor 'wsl' bridge found on PATH.".to_string()
                    })?;
                    let distro = req.wsl_distro.as_deref().unwrap_or("Ubuntu").trim();
                    if !is_safe_wsl_distro(distro) {
                        return Err(format!("Invalid WSL2 distro name '{distro}'."));
                    }
                    let mut wsl_args = vec![
                        "-d".into(),
                        distro.to_string(),
                        "--".into(),
                        "bel-server".into(),
                    ];
                    wsl_args.extend(inner_args);
                    applied.push(format!("wsl2_cuda_bridge_distro={distro}"));
                    (wsl, wsl_args)
                } else {
                    return Err(
                        "Native 'bel-server' / 'betelgeuse' binary not found on PATH, official install dir, or RUSTMESH_BETELGEUSE_BIN."
                            .to_string(),
                    );
                };
                Ok(BuiltLaunchCommand {
                    engine,
                    program,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    applied_optimisations: applied,
                    resolved_model,
                    rpc_peers: clean_peers,
                })
            }
            RealEngineKind::Strata => {
                // Strata v0.2.36 (MIT, Control 0.1.87, strata-nemochonk 0.1.87):
                // 4-tier dynamic expert engine, DMTP-5 & Fast Partial-MTP, elastic 128K-1M context,
                // 8 GB 128K zero-SSD auto-plain guard, Smart `--vision-mode`, and `--conversation-cache-mib`.
                let strata_ctx = req
                    .context_tokens
                    .map(|c| c.clamp(2_048, 1_048_576))
                    .unwrap_or(ctx);
                let expert_cache =
                    compute_strata_default_expert_budget_mib(req.expert_cache_mib, free_vram_mib);
                let raw_drafting = req
                    .spec_type
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("auto");
                let drafting = match raw_drafting.to_ascii_lowercase().as_str() {
                    "auto" => "auto",
                    "dflash2" => "dflash2",
                    "dflash" => "dflash",
                    "dmtp-5" => "dmtp-5",
                    "dmtp5" => "dmtp5",
                    "partial-mtp" => "partial-mtp",
                    "fast-partial-mtp" => "fast-partial-mtp",
                    "mtp" => "mtp",
                    "ngram" => "ngram",
                    "ngram-mod" => "ngram-mod",
                    "none" => "none",
                    "off" => "off",
                    "plain" => "plain",
                    _ => {
                        return Err(format!(
                            "Invalid Strata --drafting mode '{raw_drafting}' (not in allowlist)."
                        ));
                    }
                };
                let detected_gpu = req
                    .target_gpu_model
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| rustmesh_hw::detect_best_local_accelerator().0);
                let (kv_grow_on, kv_grow_tag, is_strix_point) = resolve_strata_v0234_os_policy(
                    req.kv_grow,
                    &detected_gpu,
                    std::env::consts::OS,
                );
                let mut inner_args = vec![
                    "serve".into(),
                    "--host".into(),
                    "127.0.0.1".into(),
                    "--port".into(),
                    port.to_string(),
                    "--model".into(),
                    req.model.clone(),
                    "--ctx-size".into(),
                    strata_ctx.to_string(),
                    "--vram-expert-budget-mib".into(),
                    expert_cache.to_string(),
                    "--batch".into(),
                    parallel.to_string(),
                    "--parallel".into(),
                    parallel.to_string(),
                    "--drafting".into(),
                    drafting.to_string(),
                ];
                let is_apple_metal = std::env::consts::OS.eq_ignore_ascii_case("macos")
                    || detected_gpu.to_ascii_lowercase().contains("apple");
                if !is_apple_metal {
                    let vmode = match req
                        .strata_vision_mode
                        .as_deref()
                        .map(|s| s.trim().to_ascii_lowercase())
                        .as_deref()
                    {
                        Some("cpu") => Some("cpu"),
                        Some("gpu") => Some("gpu"),
                        Some("off" | "none") => None,
                        _ => Some("auto"),
                    };
                    if let Some(vm) = vmode {
                        inner_args.push("--vision-mode".into());
                        inner_args.push(vm.to_string());
                        applied.push(format!("strata_smart_vision_mode={vm}"));
                    }
                }
                if let Some(conv_mib) = req.strata_conversation_cache_mib.filter(|&m| m >= 64) {
                    let clamped_conv = conv_mib.clamp(64, 262_144);
                    inner_args.push("--conversation-cache-mib".into());
                    inner_args.push(clamped_conv.to_string());
                    applied.push(format!("strata_host_ram_conversation_cache_mib={clamped_conv}"));
                }
                if req.strata_peer_pool == Some(true) {
                    inner_args.push("--peer-pool".into());
                    applied.push("strata_multi_gpu_peer_expert_pool=on".into());
                }
                if kv_grow_on {
                    inner_args.push("--kv-grow".into());
                }
                if let Some(tag) = kv_grow_tag {
                    applied.push(tag.to_string());
                }
                let model_is_strata_tier = req.model.to_ascii_lowercase().ends_with(".strata");
                let eff_loop_steps = req.loop_steps.or(if model_is_strata_tier { Some(2) } else { None });
                if let Some(steps) = eff_loop_steps.filter(|&s| s >= 2) {
                    inner_args.push("--loop".into());
                    inner_args.push(steps.to_string());
                    applied.push(format!("strata_loop_steps={steps}"));
                }
                if is_strix_point {
                    applied.push("strata_strixpoint_pp890_moe_wmma".to_string());
                }
                if let Some(draft) = req.draft_model_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    inner_args.push("--draft-model".into());
                    inner_args.push(draft.to_string());
                }
                if req.bf16_word_table == Some(true) {
                    inner_args.push("--word-table-bf16".into());
                    applied.push("strata_bf16_word_table_enabled".to_string());
                }
                applied.push("strata_unified_main_engine_v0234".to_string());
                applied.push("strata_4tier_dynamic_expert_engine_v0236".to_string());
                applied.push(format!("strata_tiered_vram_ram_nvme_moe_budget={expert_cache}MiB"));
                applied.push(format!("strata_lossless_drafting={drafting},batch_slots={parallel}"));
                let (program, args) = if let Some(native_bin) =
                    resolve_binary_path("RUSTMESH_STRATA_BIN", "strata")
                {
                    (native_bin, inner_args)
                } else if cfg!(target_os = "windows") {
                    let wsl = resolve_binary_path("RUSTMESH_WSL_BIN", "wsl").ok_or_else(|| {
                        "Neither native 'strata' nor 'wsl' bridge found on PATH.".to_string()
                    })?;
                    let distro = req.wsl_distro.as_deref().unwrap_or("Ubuntu").trim();
                    if !is_safe_wsl_distro(distro) {
                        return Err(format!("Invalid WSL2 distro name '{distro}'."));
                    }
                    let mut wsl_args = vec![
                        "-d".into(),
                        distro.to_string(),
                        "--".into(),
                        "strata".into(),
                    ];
                    wsl_args.extend(inner_args);
                    applied.push(format!("wsl2_cuda_bridge_distro={distro}"));
                    (wsl, wsl_args)
                } else {
                    return Err(
                        "Native 'strata' binary not found on PATH or RUSTMESH_STRATA_BIN."
                            .to_string(),
                    );
                };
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
            RealEngineKind::Tundra => {
                // Tundra v0.2.0+ (MIT License, alesha-pro/Tundra):
                // Ampere-first (`sm_86`/`sm_80`) CUDA 12.8 out-of-process inference supervisor.
                // Pure-Rust CLI builder translating unified modular flags (`--kv-type`, `--max-context`,
                // `--offload`, `--specdec`, `--tp`, `--cvec`) strictly on loopback `127.0.0.1:<port>`.
                if !clean_peers.is_empty() {
                    return Err(
                        "Tundra runs local single-host single/multi-GPU Ampere inference and does not consume llama.cpp RPC endpoints."
                            .into(),
                    );
                }
                let tundra_ctx = req
                    .context_tokens
                    .map(|c| c.clamp(2_048, 1_048_576))
                    .unwrap_or(ctx);
                let kv_type = sanitize_tundra_kv_type(
                    req.kv_cache_quant.as_deref().unwrap_or("auto"),
                )?;
                let raw_spec = req
                    .spec_type
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("auto");
                let specdec = match raw_spec.to_ascii_lowercase().as_str() {
                    "auto" => "auto",
                    "dflash2" | "draft-dflash2" | "dflash" => "dflash2",
                    "dfly" | "dfly2.1" => "dfly",
                    "dspark" | "draft-dspark" => "dspark",
                    "mtp" | "draft-mtp" => "mtp",
                    "off" | "none" => "off",
                    _ => {
                        return Err(format!(
                            "Invalid Tundra --specdec mode '{raw_spec}' (expected auto, dflash2, dfly, dspark, mtp, or off)."
                        ));
                    }
                };
                let offload = if req.cpu_moe == Some(true) || req.n_cpu_moe.unwrap_or(0) > 0 {
                    "ram"
                } else {
                    "vram"
                };

                let resolved_model =
                    resolve_gguf_model_path(&req.model).unwrap_or_else(|_| req.model.clone());
                let is_config_json = resolved_model.to_ascii_lowercase().ends_with(".json");

                let build_args_for_target = |model_arg: String, cvec_arg: Option<String>| -> Vec<String> {
                    let mut v = vec![
                        "serve".into(),
                        "--host".into(),
                        "127.0.0.1".into(),
                        "--port".into(),
                        port.to_string(),
                    ];
                    if is_config_json {
                        v.push("--config".into());
                        v.push(model_arg);
                    } else {
                        v.push("--model".into());
                        v.push(model_arg);
                    }
                    v.push("--max-context".into());
                    v.push(tundra_ctx.to_string());
                    v.push("--parallel".into());
                    v.push(parallel.to_string());
                    v.push("--kv-type".into());
                    v.push(kv_type.to_string());
                    v.push("--offload".into());
                    v.push(offload.to_string());
                    v.push("--specdec".into());
                    v.push(specdec.to_string());
                    if let Some(tp) = req.freetoken_tp_size.filter(|&t| matches!(t, 1 | 2 | 4)) {
                        if tp > 1 {
                            v.push("--tp".into());
                            v.push(tp.to_string());
                        }
                    }
                    if let Some(cvec_val) = cvec_arg {
                        v.push("--cvec".into());
                        v.push(cvec_val);
                        if let Some((lo, hi)) = req.control_vector_layer_range {
                            let start = lo.min(hi).clamp(1, 512);
                            let end = lo.max(hi).clamp(start, 512);
                            v.push("--cvec-layers".into());
                            v.push(format!("{start}:{end}"));
                        }
                    }
                    v
                };

                let cvec_spec = req
                    .control_vector_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|p| {
                        let resolved = resolve_gguf_model_path(p).unwrap_or_else(|_| p.to_string());
                        let scale = req
                            .control_vector_scale
                            .filter(|s| s.is_finite())
                            .unwrap_or(1.0)
                            .clamp(-4.0, 4.0);
                        (resolved, scale)
                    });
                if let Some((ref cp, _)) = cvec_spec {
                    validate_safe_cli_value_arg("control_vector_path", cp)?;
                }

                applied.push("tundra_mit_ampere_sm86_sm80_engine=on".into());
                applied.push(format!("tundra_kv_type={kv_type},offload={offload},specdec={specdec},ctx={tundra_ctx}"));
                if let Some((_, scale)) = cvec_spec {
                    applied.push(format!("tundra_runtime_cvec_scale={scale:.2}"));
                }

                let (program, args) = if let Some(native_bin) =
                    resolve_binary_path("RUSTMESH_TUNDRA_BIN", "tundra")
                {
                    let cvec_arg = cvec_spec
                        .as_ref()
                        .map(|(p, scale)| format!("{p}:{scale:.3}"));
                    (
                        native_bin,
                        build_args_for_target(resolved_model.clone(), cvec_arg),
                    )
                } else if cfg!(target_os = "windows") {
                    let wsl = resolve_binary_path("RUSTMESH_WSL_BIN", "wsl").ok_or_else(|| {
                        "Neither native 'tundra' nor 'wsl' bridge found on PATH or RUSTMESH_TUNDRA_BIN."
                            .to_string()
                    })?;
                    let distro = req.wsl_distro.as_deref().unwrap_or("Ubuntu").trim();
                    if !is_safe_wsl_distro(distro) {
                        return Err(format!("Invalid WSL2 distro name '{distro}'."));
                    }
                    let wsl_model = windows_path_to_wsl(&resolved_model);
                    let wsl_cvec = cvec_spec
                        .as_ref()
                        .map(|(p, scale)| format!("{}:{scale:.3}", windows_path_to_wsl(p)));
                    let mut wsl_args = vec![
                        "-d".into(),
                        distro.to_string(),
                        "--".into(),
                        "tundra".into(),
                    ];
                    wsl_args.extend(build_args_for_target(wsl_model, wsl_cvec));
                    applied.push(format!("wsl2_cuda_bridge_distro={distro}"));
                    (wsl, wsl_args)
                } else {
                    return Err(
                        "Native 'tundra' binary not found on PATH or RUSTMESH_TUNDRA_BIN."
                            .to_string(),
                    );
                };

                Ok(BuiltLaunchCommand {
                    engine,
                    program,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    applied_optimisations: applied,
                    resolved_model,
                    rpc_peers: clean_peers,
                })
            }
            RealEngineKind::Magnitude => {
                // Magnitude (Apache-2.0, github.com/magnitudedev/magnitude):
                // Cross-platform 3-tier GPU VRAM + System RAM + Read-Only Direct-IO NVMe SSD MoE
                // engine with predictive expert prefetch, per-chip kernel autotuning, and flexing KV.
                // Serves loopback OpenAI API at http://127.0.0.1:<MAGNITUDE_PORT>/inference/v1.
                let program = resolve_binary_path("RUSTMESH_MAGNITUDE_BIN", "magnitude")
                    .unwrap_or_else(|| "magnitude".to_string());
                let args = vec!["serve".into()];
                applied.push("magnitude_apache2_three_tier_gpu_ram_nvme_moe".to_string());
                applied.push("magnitude_direct_uncached_readonly_nvme_zero_wear".to_string());
                applied.push("magnitude_predictive_expert_prefetch_and_flexing_kv".to_string());
                applied.push(format!("magnitude_port={port},ctx={ctx},parallel_slots={parallel}"));
                Ok(BuiltLaunchCommand {
                    engine,
                    program,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/inference/v1"),
                    applied_optimisations: applied,
                    resolved_model: req.model.clone(),
                    rpc_peers: clean_peers,
                })
            }
            RealEngineKind::FreeToken => {
                // FreeToken v0.2.5 (Apache-2.0, github.com/FlashML-org/FreeToken, arXiv:2608.16157):
                // Experimental edge-native MoE serving with closed-form `q*` Bandwidth-Adaptive CPU-GPU
                // co-execution, elastic KV/expert VRAM management, MTP/DFlash sidecars, and `.ftw`/`.gguf`.
                // The native CLI or the configured WSL distribution must provide FreeToken.
                if !clean_peers.is_empty() {
                    return Err("FreeToken does not consume llama.cpp RPC endpoints. Use a supported mesh engine for this split.".into());
                }
                let native_bin = resolve_freetoken_binary_path();
                let allow_wsl = req.freetoken_wsl_bridge.unwrap_or(true);
                let use_wsl = native_bin.is_none() && cfg!(target_os = "windows") && allow_wsl;
                let wsl_bin = if use_wsl {
                    let wsl = resolve_binary_path("RUSTMESH_WSL_BIN", "wsl").ok_or_else(|| {
                        "Neither native FreeToken ('freetoken'/'ft') nor 'wsl' bridge found on PATH.".to_string()
                    })?;
                    if !super::freetoken_sidecar::probe_wsl2_distro_ready(Some(wsl.as_str())) {
                        return Err(
                            "Native FreeToken ('freetoken'/'ft') not found, and no WSL2 Linux distribution is installed (run 'wsl --install -d Ubuntu-24.04' or set RUSTMESH_FREETOKEN_BIN)."
                                .to_string(),
                        );
                    }
                    Some(wsl)
                } else {
                    None
                };
                if native_bin.is_none() && wsl_bin.is_none() {
                    return Err(
                        "FreeToken CLI ('freetoken' or 'ft') not found on PATH or RUSTMESH_FREETOKEN_BIN"
                            .to_string(),
                    );
                }

                let wsl_cli = if let Some(wsl) = wsl_bin.as_deref() {
                    let distro = req.wsl_distro.as_deref().unwrap_or("Ubuntu").trim();
                    Some(super::freetoken_sidecar::resolve_wsl2_freetoken_cli(Some(wsl), distro)
                        .ok_or("FreeToken CLI not verified in the selected WSL distribution.")?)
                } else { None };
                let cli_help = serve_options(
                    native_bin.as_deref(), wsl_bin.as_deref(),
                    req.wsl_distro.as_deref().unwrap_or("Ubuntu").trim(), wsl_cli.as_deref(),
                ).ok_or("Cannot verify installed FreeToken serve options; check the selected executable.")?;
                let supports = |option: &str, value: Option<&str>| rustmesh_core::freetoken_cli_supports_option(&cli_help, option, value);
                let tp = req.freetoken_tp_size.unwrap_or(1);
                if !(1..=16).contains(&tp) {
                    return Err("FreeToken tensor parallel size must be between 1 and 16.".into());
                }
                let strategy_raw = req
                    .spec_type
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("auto");
                let resolved_local_model = resolve_freetoken_model_or_bundle(&req.model);
                let model_bytes = estimate_model_or_bundle_bytes(&resolved_local_model);
                if req.gpu_memory_fraction.is_some_and(|v| !v.is_finite()) {
                    return Err("FreeToken memory ratio must be finite.".into());
                }
                // CPU experts still need room for attention and KV. Pass the
                // actual budget to the backend even on a busy accelerator.
                let available_ratio = (free_vram_mib as f32 / hw_vram_mib.max(1) as f32).min(0.90);
                let requested = req.gpu_memory_fraction.unwrap_or(available_ratio * 0.94);
                let ratio_units = (requested.min(available_ratio) * 10_000.0).floor() as u32;
                let mem_ratio = ratio_units as f32 / 10_000.0;
                let ratio_arg = if ratio_units.is_multiple_of(100) {
                    format!("{mem_ratio:.2}")
                } else {
                    format!("{mem_ratio:.4}")
                };
                if mem_ratio <= 0.0 || hw_vram_mib == 0 {
                    return Err("No unreserved accelerator memory for FreeToken attention and KV.".into());
                }
                // Upstream `ft serve --moe-strategy` accepts `fused|hybrid|offload|cpu`; map
                // RustMesh's `"auto"` setting to `"fused"` only when weights fit comfortably
                // inside the GPU's memory-ratio budget, otherwise `"hybrid"` (`q*` co-execution).
                let is_uma_host = hw_tuning.supports_unified_memory_zero_copy;
                let fits_vram = model_bytes > 0
                    && (model_bytes as f64 / (1024.0 * 1024.0))
                        <= (hw_vram_mib as f64 * (mem_ratio as f64) * 0.85);
                let moe_strategy = match strategy_raw.to_ascii_lowercase().as_str() {
                    "fused" if fits_vram => "fused",
                    "fused" => return Err("FreeToken fused weights exceed current unreserved VRAM.".into()),
                    "offload" => "offload",
                    "cpu" => "cpu",
                    "auto" if fits_vram => "fused",
                    "auto" if is_uma_host => "offload",
                    "auto" | "hybrid" => "hybrid",
                    _ => return Err("Unsupported FreeToken expert placement strategy.".into()),
                };
                let kv_reserve = req
                    .freetoken_kv_reserve_tokens
                    .unwrap_or(8_192)
                    .clamp(1_024, ctx.max(1_024));
                let max_prefill = req
                    .chunked_prefill_tokens
                    .unwrap_or(8_192)
                    .clamp(512, 65_536);

                let model_arg = if use_wsl {
                    windows_path_to_wsl(&resolved_local_model)
                } else {
                    resolved_local_model.clone()
                };

                let mut inner_args = vec![
                    "serve".into(),
                    "--host".into(),
                    "127.0.0.1".into(),
                    "--port".into(),
                    port.to_string(),
                    "--model".into(),
                    model_arg,
                    "--served-model-name".into(),
                    alias.to_string(),
                    "--moe-strategy".into(),
                    moe_strategy.to_string(),
                    "--memory-ratio".into(),
                    ratio_arg.clone(),
                    "--kv-reserve-tokens".into(),
                    kv_reserve.to_string(),
                    "--max-running-requests".into(),
                    parallel.to_string(),
                    "--max-prefill-length".into(),
                    max_prefill.to_string(),
                    "--max-seq-len-override".into(),
                    ctx.to_string(),
                ];
                for flag in inner_args.iter().filter(|arg| arg.starts_with("--")) {
                    if !supports(flag, None) { return Err(format!("Installed FreeToken does not advertise {flag}.")); }
                }
                if !supports("--moe-strategy", Some(moe_strategy)) {
                    return Err(format!("Installed FreeToken does not advertise strategy {moe_strategy}."));
                }

                // Upstream FreeToken v0.2.5: `--moe-cache-auto` applies only to `hybrid` and `offload`.
                if matches!(moe_strategy, "hybrid" | "offload") && supports("--moe-cache-auto", None) {
                    inner_args.push("--moe-cache-auto".into());
                }

                // Windows & WSL2 cap CUDA pinned host RAM to 50% of physical RAM; `--moe-cpu-layers auto`
                // prevents `cudaHostAlloc` crashes on large MoEs (>50% RAM).
                let is_win_or_wsl = cfg!(target_os = "windows") || use_wsl;
                if is_win_or_wsl && matches!(moe_strategy, "hybrid" | "offload") {
                    if !supports("--moe-cpu-layers", Some("auto")) {
                        return Err("Installed FreeToken lacks the required Windows pinned-RAM guard.".into());
                    }
                    inner_args.push("--moe-cpu-layers".into());
                    inner_args.push("auto".into());
                    applied.push("freetoken_windows_wsl_pinned_ram_guard=auto".to_string());
                }

                // Model-agnostic low-VRAM (`<= 12 GB`) or PLE-header embedding table offload to pinned host RAM
                // (never on UMA hosts where CPU and GPU share the same physical LPDDR memory pool).
                let has_ple_header = Path::new(&resolved_local_model).is_file()
                    && rustmesh_core::inspect_gguf_header_quick(Path::new(&resolved_local_model))
                        .has_per_layer_token_embd;
                if !is_uma_host
                    && req.freetoken_host_embed_low_vram.unwrap_or(true)
                    && (has_ple_header || free_vram_mib <= 12 * 1024)
                    && supports("--embed-weights", Some("host"))
                {
                    inner_args.push("--embed-weights".into());
                    inner_args.push("host".into());
                    applied.push("freetoken_low_vram_host_embed=host".to_string());
                }

                // CUDA 13 device-to-device prefill expert hit copies on hybrid/offload (CUDA discrete GPUs only)
                if !is_uma_host
                    && hw_tuning.recommended_backend == "cuda"
                    && req.freetoken_prefill_hit_d2d.unwrap_or(true)
                    && matches!(moe_strategy, "hybrid" | "offload")
                    && supports("--moe-prefill-hit-d2d", None)
                {
                    inner_args.push("--moe-prefill-hit-d2d".into());
                    applied.push("freetoken_moe_prefill_hit_d2d=on".to_string());
                }

                // Lossless MTP (`mtp`), DFlash (`dflash`), and DSpark (`dspark`) sidecar pairing
                if tp > 1 && req.draft_model_path.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                    return Err("FreeToken speculative decoding requires tensor parallel size 1.".into());
                }
                let sidecar = if let Some(explicit_draft) = req
                    .draft_model_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let dl = explicit_draft.to_ascii_lowercase();
                    let algo = if dl.contains("dflash") {
                        "dflash"
                    } else if dl.contains("dspark") {
                        "dspark"
                    } else {
                        "mtp"
                    };
                    Some((algo.to_string(), explicit_draft.to_string()))
                } else if tp == 1 && req.freetoken_auto_spec_sidecar.unwrap_or(true) {
                    resolve_freetoken_spec_sidecar(&resolved_local_model)
                } else {
                    None
                };
                let sidecar = sidecar.filter(|(algo, path)| req.draft_model_path.is_some()
                    || (supports("--spec-algo", Some(algo))
                        && (path.is_empty() || supports("--spec-draft-model", None))));
                if let Some((algo, draft_path)) = sidecar {
                    if !supports("--spec-algo", Some(&algo))
                        || (!draft_path.is_empty() && !supports("--spec-draft-model", None)) {
                        return Err("Installed FreeToken does not advertise the selected speculative sidecar options.".into());
                    }
                    inner_args.push("--spec-algo".into());
                    inner_args.push(algo.clone());
                    if !draft_path.is_empty() {
                        let draft_arg = if use_wsl {
                            windows_path_to_wsl(&draft_path)
                        } else {
                            draft_path
                        };
                        inner_args.push("--spec-draft-model".into());
                        inner_args.push(draft_arg);
                    }
                    applied.push(format!("freetoken_spec_sidecar={algo}"));
                }

                if tp > 1 {
                    if !supports("--tp-size", None) { return Err("Installed FreeToken lacks tensor parallel launch support.".into()); }
                    inner_args.extend(["--tp-size".into(), tp.to_string()]);
                    applied.push(format!("freetoken_tp_size={tp}"));
                }
                if let Some(raw) = req.freetoken_kv_cache_dtype.as_deref() {
                    let requested = raw.trim().to_ascii_lowercase();
                    let dtype = match requested.as_str() {
                        "fp8" if supports("--kv-cache-dtype", Some("fp8")) => "fp8",
                        "fp8" => "fp8_per_token_head",
                        "bf16" | "bfloat16" | "auto" => "auto",
                        "nvfp4" | "fp8_per_token_head" | "int8_per_token_head"
                        | "fp8_ds_mla" | "nvfp4_ds_mla" => requested.as_str(),
                        _ => return Err("Unsupported FreeToken KV cache format.".into()),
                    };
                    if !supports("--kv-cache-dtype", Some(dtype)) {
                        return Err(format!("Installed FreeToken does not advertise KV format {dtype}."));
                    }
                    let per_head = dtype.ends_with("_per_token_head");
                    if per_head && tp > 1 {
                        return Err("FreeToken per-token KV formats require tensor parallel size 1.".into());
                    }
                    if per_head || matches!(requested.as_str(), "bf16" | "bfloat16") {
                        if !supports("--dtype", Some("bfloat16")) {
                            return Err("Installed FreeToken does not advertise required BF16 compute precision.".into());
                        }
                        inner_args.extend(["--dtype".into(), "bfloat16".into()]);
                    }
                    inner_args.extend(["--kv-cache-dtype".into(), dtype.into()]);
                    applied.push(format!("freetoken_kv_cache_dtype={dtype}"));
                }
                // Preserve engine-selected indexer and recurrent-state precision.

                if req.freetoken_timings_report.unwrap_or(true)
                    && supports("--enable-cache-report", None) && supports("--enable-timings-report", None) {
                    inner_args.push("--enable-cache-report".into());
                    inner_args.push("--enable-timings-report".into());
                    applied.push("freetoken_elastic_kv_expert_vram_and_timings_report=on".to_string());
                }

                if let Some(dev) = req.device.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    if !supports("--gpu", None) { return Err("Installed FreeToken lacks explicit GPU selection.".into()); }
                    if !dev
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, ',' | '_' | '-' | ':'))
                    {
                        return Err(format!("Invalid FreeToken --gpu selector '{dev}'."));
                    }
                    inner_args.push("--gpu".into());
                    inner_args.push(dev.to_string());
                    applied.push(format!("freetoken_explicit_gpu={dev}"));
                }

                applied.push("freetoken_experimental_apache2_q_star_bandwidth_adaptive_moe".to_string());
                applied.push(format!(
                    "freetoken_moe_strategy={moe_strategy},memory_ratio={ratio_arg},kv_reserve={kv_reserve}"
                ));

                let (program, args) = if let Some(bin) = native_bin {
                    (bin, inner_args)
                } else {
                    let wsl = wsl_bin
                        .ok_or_else(|| "wsl executable not found on PATH".to_string())?;
                    let distro = req.wsl_distro.as_deref().unwrap_or("Ubuntu").trim();
                    if !is_safe_wsl_distro(distro) {
                        return Err(format!("Invalid WSL2 distro name '{distro}'."));
                    }
                    let mut wsl_args = vec![
                        "-d".into(),
                        distro.to_string(),
                        "--".into(),
                        wsl_cli.ok_or("FreeToken CLI was not resolved for this WSL launch.")?,
                    ];
                    wsl_args.extend(inner_args);
                    applied.push(format!("wsl2_cuda_bridge_distro={distro}"));
                    (wsl, wsl_args)
                };

                Ok(BuiltLaunchCommand {
                    engine,
                    program,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    applied_optimisations: applied,
                    resolved_model: resolved_local_model,
                    rpc_peers: clean_peers,
                })
            }
            RealEngineKind::WarpGrid => {
                // WarpGrid (Apache-2.0, github.com/cglab-public/warpgrid):
                // Standalone C++20/GPU engine (CUDA/ROCm/Metal 4) with EXL3 mixed-bit MoE,
                // adaptive DFlash2/N-gram speculative decoding, and persistent NVMe RadixPrefixCache.
                // Security policy: bind strictly to `--host 127.0.0.1 --port <port>` behind RustMesh;
                // NEVER pass `--warplink-*`, `--discover`, `--seed-serve`, `--tp-master`, or `0.0.0.0`.
                if !clean_peers.is_empty() {
                    return Err("WarpGrid runs strictly on loopback behind RustMesh and does not consume llama.cpp RPC endpoints or expose WarpLink on LAN.".into());
                }
                let raw_model = req.model.trim();
                let resolved_model = if Path::new(raw_model).exists() {
                    raw_model.to_string()
                } else {
                    resolve_gguf_model_path(raw_model).unwrap_or_else(|_| raw_model.to_string())
                };
                validate_safe_cli_value_arg("model", &resolved_model)?;

                let native_bin = resolve_binary_path("RUSTMESH_WARPGRID_BIN", "warpgrid");
                let use_wsl = native_bin.is_none() && cfg!(target_os = "windows");
                let model_arg = if use_wsl {
                    windows_path_to_wsl(&resolved_model)
                } else {
                    resolved_model.clone()
                };

                let wg_ctx = req
                    .context_tokens
                    .map(|c| c.clamp(2_048, 1_048_576))
                    .unwrap_or(ctx);
                let wg_slots = parallel.clamp(1, 64);
                let wg_chunk = req
                    .chunked_prefill_tokens
                    .unwrap_or(if free_vram_mib > 0 && free_vram_mib < 16_384 {
                        512
                    } else {
                        4_096
                    })
                    .clamp(256, 16_384);

                let mut inner_args = vec![
                    "--model".into(),
                    model_arg,
                    "--host".into(),
                    "127.0.0.1".into(),
                    "--port".into(),
                    port.to_string(),
                    "--served-model-name".into(),
                    alias.to_string(),
                    "--max-seq-len".into(),
                    wg_ctx.to_string(),
                    "--max-slots".into(),
                    wg_slots.to_string(),
                    "--max-chunk".into(),
                    wg_chunk.to_string(),
                ];

                if let Some(kv_q) = req.kv_cache_quant.as_deref().map(str::trim) {
                    match kv_q.to_ascii_lowercase().as_str() {
                        "int4" | "q4_0" | "q4" | "kv_int4" => {
                            inner_args.push("--kv-int4".into());
                            applied.push("warpgrid_kv_int4_sealkv=on".into());
                        }
                        "q8_0" | "q8" | "kv_q8" => {
                            inner_args.push("--kv-q8".into());
                            applied.push("warpgrid_kv_q8=on".into());
                        }
                        _ => {}
                    }
                }

                if let Some(budget_mib) = req.moe_cache_mib.map(u64::from).or(req.expert_cache_mib) {
                    let clamped_mib = budget_mib.clamp(1_024, 196_608);
                    let budget_gib = (clamped_mib as f64) / 1024.0;
                    inner_args.push("--vram-budget".into());
                    inner_args.push(format!("{budget_gib:.2}"));
                    applied.push(format!("warpgrid_vram_budget_gib={budget_gib:.2}"));
                }

                if let Some(ple) = req
                    .ple_shard_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    validate_safe_cli_value_arg("ple_shard_path", ple)?;
                    let ple_arg = if use_wsl {
                        windows_path_to_wsl(ple)
                    } else {
                        ple.to_string()
                    };
                    inner_args.push("--ple".into());
                    inner_args.push(ple_arg);
                    applied.push("warpgrid_engram_ple=on".into());
                }

                if let Some(draft) = req
                    .draft_model_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    validate_safe_cli_value_arg("draft_model_path", draft)?;
                    let draft_arg = if use_wsl {
                        windows_path_to_wsl(draft)
                    } else {
                        draft.to_string()
                    };
                    let dl = draft.to_ascii_lowercase();
                    let draft_flag = if dl.ends_with(".gguf") {
                        "--draft-model"
                    } else if dl.contains("dspark") {
                        "--dspark"
                    } else {
                        "--dflash2"
                    };
                    let draft_k = req.speculative_draft_max.unwrap_or(6).clamp(1, 7);
                    inner_args.push(draft_flag.into());
                    inner_args.push(draft_arg);
                    inner_args.push("--draft-k".into());
                    inner_args.push(draft_k.to_string());
                    applied.push(format!("warpgrid_speculative={draft_flag},draft_k={draft_k}"));
                } else if let Some(spec) = req
                    .spec_type
                    .as_deref()
                    .map(|s| s.trim().to_ascii_lowercase())
                {
                    if matches!(spec.as_str(), "ngram" | "spec-ngram" | "ngram-mod") {
                        inner_args.push("--spec-ngram".into());
                        if let Some(k) = req.speculative_draft_max {
                            let clamped_k = k.clamp(1, 7);
                            inner_args.push("--draft-k".into());
                            inner_args.push(clamped_k.to_string());
                        }
                        applied.push("warpgrid_spec_ngram=on".into());
                    }
                }

                if let Some(threads) = req.cpu_threads.filter(|&t| t >= 1) {
                    let clamped_t = threads.clamp(1, 256);
                    inner_args.push("--cpu-threads".into());
                    inner_args.push(clamped_t.to_string());
                }

                // Defense-in-depth: guarantee WarpGrid never receives LAN-exposing WarpLink or bind flags.
                let forbidden_flag = inner_args.iter().any(|a| {
                    let low = a.to_ascii_lowercase();
                    low.starts_with("--warplink")
                        || low == "--discover"
                        || low == "--seed-serve"
                        || low == "--tp-master"
                        || low == "0.0.0.0"
                });
                if forbidden_flag {
                    return Err(
                        "SECURITY_POLICY_BLOCK: WarpGrid LAN/WarpLink/0.0.0.0 arguments are forbidden; loopback-only execution required."
                            .into(),
                    );
                }

                applied.push("warpgrid_apache2_standalone_cpp20_gpu_engine".into());
                applied.push("warpgrid_exl3_mixed_bit_moe_and_nvme_radix_cache".into());
                applied.push("warpgrid_loopback_only_no_warplink_lan_exposure".into());

                let (program, args) = if let Some(bin) = native_bin {
                    (bin, inner_args)
                } else if cfg!(target_os = "windows") {
                    let wsl = resolve_binary_path("RUSTMESH_WSL_BIN", "wsl").ok_or_else(|| {
                        "Neither native 'warpgrid' nor 'wsl' bridge found on PATH or RUSTMESH_WARPGRID_BIN.".to_string()
                    })?;
                    let distro = req.wsl_distro.as_deref().unwrap_or("Ubuntu").trim();
                    if !is_safe_wsl_distro(distro) {
                        return Err(format!("Invalid WSL2 distro name '{distro}'."));
                    }
                    let wsl_cli = super::freetoken_sidecar::cached_wsl2_cli_path(
                        Some(wsl.as_str()),
                        distro,
                        "warpgrid",
                    )
                    .or_else(|| {
                        super::freetoken_sidecar::resolve_wsl2_cli_path(
                            Some(wsl.as_str()),
                            distro,
                            "warpgrid",
                        )
                    })
                    .unwrap_or_else(|| "warpgrid".to_string());
                    let mut wsl_args = vec![
                        "-d".into(),
                        distro.to_string(),
                        "--".into(),
                        wsl_cli,
                    ];
                    wsl_args.extend(inner_args);
                    applied.push(format!("wsl2_cuda_bridge_distro={distro}"));
                    (wsl, wsl_args)
                } else {
                    return Err(
                        "Native 'warpgrid' binary not found on PATH, local engine dir, or RUSTMESH_WARPGRID_BIN."
                            .to_string(),
                    );
                };

                Ok(BuiltLaunchCommand {
                    engine,
                    program,
                    args,
                    loopback_port: port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    applied_optimisations: applied,
                    resolved_model,
                    rpc_peers: clean_peers,
                })
            }
            _ => Err(format!("Unsupported MoE engine delegation: {engine:?}")),
        }
    }
}

/// Converts a Windows drive path (`E:\models\a.gguf`) to a WSL2 mount path (`/mnt/e/models/a.gguf`).
pub(super) fn windows_path_to_wsl(raw: &str) -> String {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && (bytes[2] == b'\\' || bytes[2] == b'/') {
        let drive = (bytes[0] as char).to_ascii_lowercase();
        let rest = s[3..].replace('\\', "/");
        format!("/mnt/{drive}/{rest}")
    } else {
        s.to_string()
    }
}

/// Resolves `.gguf` files, `.ftw` FreeToken bundle directories/files, or HuggingFace repo IDs.
fn resolve_freetoken_model_or_bundle(model_hint: &str) -> String {
    let trimmed = model_hint.trim();
    let p = Path::new(trimmed);
    if p.exists() {
        return p.display().to_string();
    }
    if let Ok(gguf) = resolve_gguf_model_path(trimmed) {
        return gguf;
    }
    if trimmed.to_ascii_lowercase().ends_with(".ftw") {
        for root in discovery::candidate_lmstudio_model_roots() {
            let cand = root.join(trimmed);
            if cand.exists() {
                return cand.display().to_string();
            }
        }
    }
    trimmed.to_string()
}

fn estimate_model_or_bundle_bytes(resolved: &str) -> u64 {
    let p = Path::new(resolved);
    if let Ok(meta) = std::fs::metadata(p) {
        if meta.is_file() {
            return meta.len();
        }
        if meta.is_dir() {
            return std::fs::read_dir(p)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                .sum();
        }
    }
    0
}
