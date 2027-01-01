use super::{ENV_TEST_LOCK, *};

#[test]
#[ignore = "requires actual concurrent gateway timing and usage records in RUSTMESH_TEST_COMPLETIONS"]
fn concurrent_completions_from_gateway() {
    let mut rows: Vec<Value> =
        serde_json::from_str(&std::env::var("RUSTMESH_TEST_COMPLETIONS").unwrap()).unwrap();
    assert!(rows.len() >= 2);
    let start = |r: &Value| r["start_offset_ms"].as_f64().unwrap() / 1000.0;
    let end = |r: &Value| start(r) + r["elapsed_s"].as_f64().unwrap();
    rows.sort_by(|a, b| end(a).total_cmp(&end(b)));
    let mut history = CompletionHistory::default();
    for r in &rows {
        assert_eq!(r["done"], true);
        let tokens = r["usage"]["completion_tokens"].as_u64().unwrap();
        assert_eq!(r["timings"]["predicted_n"], tokens);
        let mut sample = CompletionMetrics::measured(
            Duration::from_secs_f64(r["elapsed_s"].as_f64().unwrap()),
            r["first_delta_ms"]
                .as_f64()
                .map(|t| Duration::from_secs_f64(t / 1000.0)),
            tokens,
            r["timings"]["predicted_per_second"].as_f64(),
            r["timings"]["prompt_per_second"].as_f64(),
        )
        .unwrap();
        sample.first_content_ms = r["first_content_ms"].as_f64();
        sample.hit_token_limit = r["finish"] == "length";
        history.record(Duration::from_secs_f64(start(r)), &sample);
    }
    let recent = &rows[rows.len().saturating_sub(CompletionHistory::LIMIT)..];
    let peak = recent
        .iter()
        .map(|s| {
            recent
                .iter()
                .filter(|r| start(r) <= start(s) && start(s) < end(r))
                .count()
        })
        .max()
        .unwrap();
    let begin = recent.iter().map(start).min_by(f64::total_cmp).unwrap();
    let span = end(recent.last().unwrap()) - begin;
    let count: u64 = recent
        .iter()
        .map(|r| r["usage"]["completion_tokens"].as_u64().unwrap())
        .sum();
    let summary = history.summary.unwrap();
    assert!(peak > 1);
    assert_eq!(summary.peak_overlap, peak);
    assert_eq!(
        summary.length_stops,
        recent.iter().filter(|r| r["finish"] == "length").count()
    );
    assert_eq!(summary.requests, recent.len());
    assert_eq!(summary.output_tokens, count);
    assert!((summary.span_ms - span * 1000.0).abs() < 0.00001);
    assert!((summary.wall_tok_s - count as f64 / span).abs() < 0.00001);
    println!(
        "COMPLETION_WINDOW {}",
        serde_json::to_string(&summary).unwrap()
    );
}

#[tokio::test]
#[ignore = "requires a real RUSTMESH_TEST_GGUF and installed llama-server"]
async fn cancelled_launch_and_reused_worker_id() {
    use std::sync::{Arc, Mutex};

    let model = std::env::var("RUSTMESH_TEST_GGUF").expect("real model required");
    assert!(Path::new(&model).is_file());
    let supervisor = Arc::new(Mutex::new(RealProcessSupervisor::new()));
    let req = SpawnWorkerRequest {
        worker_id: uuid::Uuid::new_v4().simple().to_string(),
        engine: RealEngineKind::LlamaServer.as_str().into(),
        model,
        n_gpu_layers: Some(0),
        device: Some("none".into()),
        no_mmap: Some(false),
        context_tokens: Some(4096),
        parallel_slots: Some(1),
        kv_cache_quant: Some("q8_0".into()),
        spec_type: Some("none".into()),
        skip_spec_micro_gate: Some(true),
        keep_warm: Some(true),
        ..Default::default()
    };
    let id = &req.worker_id;
    let log = || {
        supervisor.lock().unwrap().workers[id]
            .stderr_log_path
            .clone()
            .unwrap()
    };

    // Abandon a blocking launch while it is still running. Its output will
    // never be polled, so only ownership of the result can reclaim the child.
    let (published, ready) = tokio::sync::oneshot::channel();
    let (release, resume) = std::sync::mpsc::channel();
    let sup = supervisor.clone();
    let request = req.clone();
    let launch = tokio::task::spawn_blocking(move || {
        let result = RealProcessSupervisor::spawn_worker_lock_minimized(&sup, &request, 0)
            .expect("launch failed");
        published.send(()).unwrap();
        resume.recv_timeout(Duration::from_secs(5)).unwrap();
        result
    });
    ready.await.unwrap();
    let first = log();
    assert!(first.is_file());
    drop(launch);
    release.send(()).unwrap();
    let wait_for_cleanup = |paths: Vec<PathBuf>| async move {
        tokio::time::timeout(Duration::from_secs(5), async {
            while paths.iter().any(|p| p.exists()) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("reaper did not finish");
    };
    wait_for_cleanup(vec![first]).await;
    assert!(supervisor.lock().unwrap().workers.is_empty());

    // A late readiness result cannot update or stop a different instance.
    let start = || {
        RealProcessSupervisor::spawn_worker_lock_minimized(&supervisor, &req, 0)
            .expect("launch failed")
            .2
    };
    let obsolete = start();
    let old_log = log();
    let before_replacement = Instant::now();
    supervisor.lock().unwrap().stop_worker(id).unwrap();
    let replacement = start();
    let new_log = log();
    assert_ne!(old_log, new_log);
    assert!(!obsolete.check_alive().0);
    assert!(!obsolete.mark_ready_and_disarm(None));
    assert!(replacement.check_alive().0);
    assert!(!supervisor.lock().unwrap().workers[id].ready);
    let http = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    let started = Instant::now();
    {
        let wait = replacement.wait(&http, 180);
        tokio::pin!(wait);
        tokio::select! {
            biased;
            _ = &mut wait => panic!("worker readiness probe did not enter pending state"),
            _ = tokio::task::yield_now() => {}
        }
        {
            let mut sup = supervisor.lock().unwrap();
            let row = sup
                .list_workers()
                .pop()
                .expect("worker exited during startup");
            assert!(!row.uses_local_hub_gpu && !row.ready);
            assert_eq!(row.readiness_timeout_secs, Some(180));
            assert!(row.readiness_elapsed_ms.is_some());
            assert!(sup.peek_route(&req.model, Some(id), None).is_none());
        }
        assert!(
            wait.await.is_ok(),
            "CPU worker failed the real readiness probe"
        );
    }
    assert!(replacement.mark_ready_and_disarm(None));
    // A recorded chat includes the real sampling settings, template
    // options and gateway usage. Never print the request or token IDs.
    let observed = if let Ok(raw) = std::env::var("RUSTMESH_TEST_CHAT_USAGE") {
        let turns: Vec<Value> = serde_json::from_str(&raw).expect("invalid usage records");
        let route = supervisor
            .lock()
            .unwrap()
            .peek_route(&req.model, Some(id), None)
            .unwrap();
        let mut observed = Vec::new();
        for turn in turns {
            let mut body = turn["body"].clone();
            body["model"] = json!(route.served_model_alias);
            let expected = turn["input_tokens"].as_u64().expect("missing usage");
            let estimate = crate::v2_features::estimate_payload_prompt_tokens(&body).max(32);
            let start = Instant::now();
            let sized = crate::routes_inference::prompt_sizing::inspect(
                &supervisor,
                &route,
                started,
                &body,
                estimate,
                Duration::from_secs(10),
            )
            .await;
            observed.push((expected, estimate, sized, start.elapsed()));
        }
        Some(observed)
    } else {
        None
    };
    {
        let mut sup = supervisor.lock().unwrap();
        let row = sup.list_workers().pop().unwrap();
        assert!(row.ready && row.readiness_elapsed_ms.is_none());
        let route = sup.peek_route(&req.model, Some(id), None).unwrap();
        assert_eq!(route.pid, row.pid);
        assert!(!sup.route_still_current(&route, before_replacement));
        assert!(sup.route_still_current(&route, started));
        let context = req.context_tokens.unwrap() / req.parallel_slots.unwrap();
        assert!(sup
            .peek_route_for_context(&req.model, Some(id), None, context)
            .is_some());
        assert!(sup
            .resolve_route_if(&req.model, Some(id), None, context + 1, |_| true)
            .is_none());
        assert!(sup
            .resolve_route_if(&req.model, Some(id), None, context, |_| false)
            .is_none());
        assert!(!sup.confirm_chat_route(&route, before_replacement, None, context, true));
        assert!(!sup.confirm_chat_route(&route, started, None, context + 1, true));
        assert_eq!(sup.list_workers()[0].requests_served, row.requests_served);
        assert!(sup.confirm_chat_route(&route, started, None, context, false));
        assert_eq!(
            sup.list_workers()[0].requests_served,
            row.requests_served + 1
        );
        sup.stop_worker(id).unwrap();
        assert!(!sup.route_still_current(&route, started));
    }
    if let Some(observed) = observed {
        assert!(!observed.is_empty());
        for (expected, estimate, r, time) in observed {
            println!(
                "template input={expected} estimated={estimate} measured={r:?} micros={}",
                time.as_micros()
            );
            let usage = r
                .expect("worker probe failed")
                .expect("missing managed slot");
            assert!(usage.measured);
            assert_eq!(u64::from(usage.input), expected);
            let remaining = usage.slot - usage.input;
            assert!(usage.fits(remaining));
            assert!(!usage.fits(remaining + 1));
            assert!(!usage.fits(u32::MAX));
            let res = usage.too_long(remaining + 1, id);
            assert_eq!(res.status().as_u16(), 422);
            assert_eq!(res.headers()["x-rustmesh-input-source"], "worker-tokenizer");
            assert_eq!(
                res.headers()["x-rustmesh-input-tokens"],
                expected.to_string()
            );
            let bytes = axum::body::to_bytes(res.into_body(), 4096).await.unwrap();
            let problem: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(problem["error"]["remaining_tokens"], remaining);
            println!("CONTEXT_ERROR {}", problem["error"]);
        }
    }
    println!(
        "CPU worker ready and routed in {} ms",
        started.elapsed().as_millis()
    );
    wait_for_cleanup(vec![old_log, new_log]).await;
    let supervisor = supervisor.lock().unwrap();
    assert!(supervisor.workers.is_empty() && supervisor.reserved_spawns.is_empty());
}

fn sample_req(engine: &str, model: &str) -> SpawnWorkerRequest {
    SpawnWorkerRequest {
        worker_id: "test-w1".into(),
        engine: engine.into(),
        model: model.into(),
        served_model_alias: Some("test-alias".into()),
        context_tokens: Some(8_192),
        parallel_slots: Some(4),
        chunked_prefill_tokens: Some(384),
        kv_cache_quant: Some("q8_0".into()),
        n_gpu_layers: Some(999),
        draft_model_path: None,
        speculative_draft_max: Some(5),
        spec_type: None,
        keep_warm: None,
        rpc_peers: vec![],
        device: None,
        tensor_split: None,
        estimated_vram_mib: Some(6_000),
        idle_ttl_secs: Some(300),
        port: None,
        wsl_distro: Some("Ubuntu".into()),
        gpu_memory_fraction: Some(0.45),
        no_mmap: Some(true),
        wait_ready: Some(false),
        ready_timeout_secs: Some(15),
        expert_cache_mib: None,
        basinkv_hot_kv_mib: None,
        enable_basinkv: None,
        bf16_word_table: None,
        kv_grow: None,
        loop_steps: None,
        target_gpu_model: None,
        tensor_overrides: vec![],
        auto_cpu_offload_ple: Some(true),
        ..Default::default()
    }
}

#[test]
fn v200_builds_betelgeuse_basinkv_512k_strata_and_dflash2_commands() {
    // Hold the same guard as tests changing engine overrides. Discovery
    // and launch must see the same process environment on every platform.
    let _env_guard = ENV_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let sup = RealProcessSupervisor::new();
    let wsl_bridge_ok =
        cfg!(target_os = "windows") && resolve_binary_path("RUSTMESH_WSL_BIN", "wsl").is_some();
    if wsl_bridge_ok || resolve_binary_path("RUSTMESH_BETELGEUSE_BIN", "betelgeuse").is_some() {
        let mut b_req = sample_req("betelgeuse", "unsloth/Qwen4-35B-A3B-GGUF");
        b_req.context_tokens = Some(524_288);
        b_req.expert_cache_mib = Some(14_336);
        b_req.basinkv_host_kv_mib = Some(3_072);
        b_req.basinkv_hot_kv_mib = Some(128);
        b_req.enable_basinkv = Some(true);
        b_req.draft_model_path = Some("Qwen4-35B-A3B-DFlash2-MXFP4.gguf".into());
        b_req.speculative_draft_max = Some(7);
        let spec = sup
            .build_launch_command(&b_req, 11448)
            .expect("betelgeuse spec");
        assert!(spec.args.contains(&"524288".to_string()));
        assert!(spec.args.windows(2).any(|w| w == ["-ctk", "nvfp4"]));
        assert!(spec.args.windows(2).any(|w| w == ["-ctv", "nvfp4"]));
        assert!(spec.args.windows(2).any(|w| w == ["--kv-host-mib", "3072"]));
        assert!(spec.args.windows(2).any(|w| w == ["--kv-hot-mib", "128"]));
        assert!(spec.args.windows(2).any(|w| w == ["--moe-cache-mib", "14336"]));
        assert!(spec.args.windows(2).any(|w| w == ["--spec-type", "draft-dflash2"]));
        assert!(spec.args.windows(2).any(|w| w == ["--spec-draft-n-max", "7"]));

        // Betelgeuse v0.10.1 packed Muse-Glimmer-1.5 mode + reversible control vector
        let mut g_req = sample_req("betelgeuse", "Muse-Glimmer-1.5-30B-FQ4-G256.gguf");
        g_req.context_tokens = Some(262_144);
        g_req.glimmer_mode = Some("agent".into());
        g_req.draft_model_path = Some("Muse-Glimmer-DFlash-mix.gguf".into());
        g_req.glimmer_ngram = Some(true);
        g_req.control_vector_path = Some("Muse-Glimmer-1.5-30B-refusal-direction.gguf".into());
        g_req.control_vector_scale = Some(0.85);
        let g_spec = sup
            .build_launch_command(&g_req, 11450)
            .expect("betelgeuse glimmer spec");
        assert!(g_spec.args.windows(2).any(|w| w == ["--glimmer-mode", "agent"]));
        assert!(g_spec.args.windows(2).any(|w| w == ["--glimmer-draft", "Muse-Glimmer-DFlash-mix.gguf"]));
        assert!(g_spec.args.contains(&"--glimmer-ngram".to_string()));
        assert!(g_spec.args.windows(2).any(|w| w[0] == "--control-vector-scaled" && w[1].ends_with(":0.850")));
    }
    if wsl_bridge_ok || resolve_binary_path("RUSTMESH_STRATA_BIN", "strata").is_some() {
        let mut s_req = sample_req("strata", "unsloth/DeepSeek-V4-Lite.strata");
        s_req.expert_cache_mib = Some(12_288);
        s_req.bf16_word_table = Some(true);
        s_req.target_gpu_model = Some("AMD Radeon 890M (gfx1150)".into());
        let s_spec = sup
            .build_launch_command(&s_req, 11449)
            .expect("strata spec");
        assert!(s_spec
            .args
            .contains(&"--vram-expert-budget-mib".to_string()));
        assert!(s_spec.args.contains(&"12288".to_string()));
        assert!(s_spec.args.contains(&"--word-table-bf16".to_string()));
        assert!(s_spec.args.contains(&"--batch".to_string()));
        assert!(s_spec.args.contains(&"--loop".to_string()));
        assert!(s_spec
            .applied_optimisations
            .iter()
            .any(|o| o == "strata_unified_main_engine_v0234"));
        assert!(s_spec
            .applied_optimisations
            .iter()
            .any(|o| o == "strata_strixpoint_pp890_moe_wmma"));
        if cfg!(target_os = "windows") {
            assert!(s_spec.args.contains(&"--kv-grow".to_string()));
        } else {
            assert!(!s_spec.args.contains(&"--kv-grow".to_string()));
        }
    }
    // OS-aware Strata v0.2.34 --kv-grow policy unit verification (Windows AMD ON, Linux AMD OFF)
    let (win_r9700_kv, win_tag, win_sp) =
        resolve_strata_v0234_os_policy(None, "AMD Radeon AI PRO R9700", "windows");
    assert!(win_r9700_kv);
    assert_eq!(win_tag, Some("strata_windows_amd_kv_grow_enabled"));
    assert!(!win_sp);

    let (lin_7900_kv, lin_tag, _) =
        resolve_strata_v0234_os_policy(None, "AMD Radeon RX 7900 XT", "linux");
    assert!(!lin_7900_kv);
    assert_eq!(lin_tag, Some("strata_linux_amd_upfront_kv_safe"));

    let (win_890m_kv, _, is_890m_sp) =
        resolve_strata_v0234_os_policy(None, "AMD Radeon 890M Graphics", "windows");
    assert!(win_890m_kv);
    assert!(is_890m_sp);

    let (nv_kv, nv_tag, _) =
        resolve_strata_v0234_os_policy(None, "NVIDIA GeForce RTX 5090", "windows");
    assert!(!nv_kv);
    assert_eq!(nv_tag, None);
    // DFlash2 auto-pairing on llama_server when sibling DFlash2 GGUF exists
    // (ENV_TEST_LOCK is already held at function entry; use a controlled stub binary so tests
    // are never skewed by an ancient WinGet build)
    {
        let dir = std::env::temp_dir().join(format!(
            "rustmesh_dflash2_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let stub_bin = dir.join(if cfg!(target_os = "windows") {
            "llama-server.exe"
        } else {
            "llama-server"
        });
        std::fs::write(&stub_bin, b"").unwrap();
        let prev_bin = std::env::var_os("RUSTMESH_LLAMA_SERVER_BIN");
        std::env::set_var("RUSTMESH_LLAMA_SERVER_BIN", &stub_bin);

        let target = dir.join("Qwen4-35B-A3B-UD-IQ4_XS.gguf");
        let draft = dir.join("Qwen4-35B-A3B-DFlash2-MXFP4.gguf");
        std::fs::write(&target, b"GGUF").unwrap();
        std::fs::write(&draft, b"GGUF").unwrap();
        let req = sample_req("llama_server", &target.to_string_lossy());
        let spec = sup
            .build_launch_command(&req, 11450)
            .expect("dflash2 auto-pair spec");
        if let Some(prev) = prev_bin {
            std::env::set_var("RUSTMESH_LLAMA_SERVER_BIN", prev);
        } else {
            std::env::remove_var("RUSTMESH_LLAMA_SERVER_BIN");
        }
        assert!(
            spec.args.contains(&"draft-dflash2".to_string())
                || spec.args.contains(&"draft-dflash".to_string())
        );
        assert!(spec.args.contains(&"--model-draft".to_string()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn builds_real_wsl_sglang_and_vllm_commands_with_radix_and_fp8_kv() {
    let sup = RealProcessSupervisor::new();
    if resolve_binary_path("RUSTMESH_WSL_BIN", "wsl").is_some() {
        let mut sg_req = sample_req("wsl_sglang", "Qwen/Qwen3-8B");
        sg_req.kv_cache_quant = Some("fp8".to_string());
        let sg = sup
            .build_launch_command(&sg_req, 11441)
            .expect("sglang launch spec");
        assert!(sg.args.contains(&"sglang.launch_server".to_string()));
        assert!(sg.args.contains(&"--chunked-prefill-size".to_string()));
        assert!(sg.args.contains(&"384".to_string()));
        assert!(sg.args.contains(&"fp8_e5m2".to_string()));
        assert!(sg.args.contains(&"127.0.0.1".to_string()));

        let mut vl_req = sample_req("wsl_vllm", "Qwen/Qwen3-8B");
        vl_req.kv_cache_quant = Some("fp8".to_string());
        let vl = sup
            .build_launch_command(&vl_req, 11442)
            .expect("vllm launch spec");
        assert!(vl.args.contains(&"--enable-prefix-caching".to_string()));
        assert!(vl.args.contains(&"--enable-chunked-prefill".to_string()));
        assert!(vl.args.contains(&"fp8".to_string()));
    }
}

#[test]
fn builds_real_llama_server_rpc_command_and_blocks_missing_peers_or_vram_overflow() {
    let mut sup = RealProcessSupervisor::new();
    let tmp = std::env::temp_dir().join("rustmesh_unit_dummy.gguf");
    std::fs::write(&tmp, b"GGUF").unwrap();
    let model_path = tmp.to_string_lossy().to_string();

    if resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server").is_some() {
        // Missing peers fails closed for llama_server_rpc
        let bad = sample_req("llama_server_rpc", &model_path);
        assert!(sup.build_launch_command(&bad, 11445).is_err());

        // Valid RPC peers synthesise real --rpc, -fa on, -ctk q8_0, --ubatch-size 384, --cache-reuse
        let mut ok_req = sample_req("llama_server_rpc", &model_path);
        ok_req.rpc_peers = vec!["127.0.0.1:50052".into(), "192.168.1.50:50052".into()];
        ok_req.tensor_split = Some("24,24".into());
        let spec = sup.build_launch_command(&ok_req, 11445).expect("rpc spec");
        assert!(spec.uses_local_hub_gpu());
        let mut remote = ok_req.clone();
        remote.device = Some("RPC0,RPC1".into());
        remote.wan_amortize = Some(true);
        remote.parallel_slots = Some(1);
        remote.chunked_prefill_tokens = Some(256);
        let remote = sup
            .build_launch_command(&remote, 11445)
            .expect("remote mask");
        assert!(!remote.uses_local_hub_gpu());
        assert!(remote
            .args
            .windows(2)
            .any(|pair| pair == ["--parallel", "1"]));
        assert!(remote
            .args
            .windows(2)
            .any(|pair| pair == ["--ubatch-size", "256"]));
        assert!(spec.args.contains(&"--rpc".to_string()));
        assert!(spec
            .args
            .contains(&"127.0.0.1:50052,192.168.1.50:50052".to_string()));
        assert!(spec.args.contains(&"--ubatch-size".to_string()));
        assert!(spec.args.contains(&"384".to_string()));
        assert!(spec.args.contains(&"--flash-attn".to_string()));
        assert!(spec.args.contains(&"--cache-type-k".to_string()));
        assert!(spec.args.contains(&"--tensor-split".to_string()));
        assert!(
            spec.args.contains(&"--no-mmap".to_string())
                || (spec.args.contains(&"--load-mode".to_string())
                    && spec.args.contains(&"none".to_string())),
            "must emit --load-mode none (b12000+) or --no-mmap (legacy)"
        );

        // Co-tenant VRAM safety guard refuses spawn when free VRAM < est + 1024 MiB
        let err = sup.spawn_worker(&ok_req, 4_000).unwrap_err();
        assert!(err.contains("VRAM_SAFETY_BLOCK"), "unexpected err: {err}");
    }
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn rpc_probe_detects_live_loopback_listener_and_dead_port() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let live_addr = listener.local_addr().unwrap().to_string();
    let results = probe_rpc_peers(&[live_addr.clone(), "127.0.0.1:1".to_string()], 400);
    assert_eq!(results.len(), 2);
    assert!(
        results[0].reachable,
        "loopback listener must probe reachable"
    );
    assert!(results[0].rtt_ms.is_some());
    assert!(!results[1].reachable, "closed port must probe unreachable");
    drop(listener);
}

#[tokio::test]
async fn engine_discovery_stale_while_revalidate_returns_immediately() {
    static TEST_CACHE: std::sync::OnceLock<std::sync::Mutex<Option<(Instant, Value)>>> =
        std::sync::OnceLock::new();
    static TEST_FLAG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static PROBE_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    fn slow_probe() -> Value {
        PROBE_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(120));
        json!({ "fresh_probe": true })
    }

    let cache = TEST_CACHE.get_or_init(|| std::sync::Mutex::new(None));
    let short_ttl = Duration::from_millis(25);
    let stale_ts = Instant::now();
    tokio::time::sleep(Duration::from_millis(45)).await;
    let sentinel = json!({ "sentinel_stale": true });
    *cache.lock().unwrap() = Some((stale_ts, sentinel.clone()));

    let started = Instant::now();
    let got1 = RealProcessSupervisor::discover_available_engines_with_cache(
        cache,
        &TEST_FLAG,
        short_ttl,
        slow_probe,
    )
    .await;
    let got2 = RealProcessSupervisor::discover_available_engines_with_cache(
        cache,
        &TEST_FLAG,
        short_ttl,
        slow_probe,
    )
    .await;
    let elapsed_ms = started.elapsed().as_millis();
    assert_eq!(
        got1, sentinel,
        "stale cache entry must be returned immediately"
    );
    assert_eq!(
        got2, sentinel,
        "concurrent stale caller must also return immediately"
    );
    assert!(
        elapsed_ms < 50,
        "stale-while-revalidate must not block caller on 120ms probe (took {elapsed_ms}ms)"
    );

    let poll_deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < poll_deadline {
        if PROBE_CALLS.load(std::sync::atomic::Ordering::SeqCst) >= 1
            && !TEST_FLAG.load(std::sync::atomic::Ordering::Acquire)
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let refreshed = RealProcessSupervisor::discover_available_engines_with_cache(
        cache,
        &TEST_FLAG,
        Duration::from_secs(300),
        slow_probe,
    )
    .await;
    assert_eq!(refreshed, json!({ "fresh_probe": true }));
    assert_eq!(
        PROBE_CALLS.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "single-flight refresh must invoke probe exactly once"
    );
}

#[test]
fn apple_metal_symmetric_kv_quant_guard_prevents_asymmetric_cliff() {
    use crate::process_supervisor::command_builder::enforce_symmetric_metal_kv_quant;
    assert_eq!(
        enforce_symmetric_metal_kv_quant(true, "f16", "q8_0"),
        ("f16", "f16")
    );
    assert_eq!(
        enforce_symmetric_metal_kv_quant(true, "q8_0", "f16"),
        ("q8_0", "q8_0")
    );
    assert_eq!(
        enforce_symmetric_metal_kv_quant(true, "q8_0", "q8_0"),
        ("q8_0", "q8_0")
    );
    assert_eq!(
        enforce_symmetric_metal_kv_quant(false, "f16", "q8_0"),
        ("f16", "q8_0")
    );
}

#[test]
fn freetoken_command_builder_enforces_loopback_and_sanitizes_flags() {
    let _env_guard = ENV_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    assert_eq!(
        RealEngineKind::from_str_lossy("freetoken"),
        RealEngineKind::FreeToken
    );
    assert_eq!(
        RealEngineKind::from_str_lossy("ft"),
        RealEngineKind::FreeToken
    );
    assert_eq!(RealEngineKind::FreeToken.as_str(), "freetoken");

    // Test the argument contract independently of executable discovery.
    // No subprocess is launched and this is not a backend qualification.
    let prior = std::env::var_os("RUSTMESH_FREETOKEN_BIN");
    std::env::set_var("RUSTMESH_FREETOKEN_BIN", std::env::current_exe().unwrap());
    let tuning = synthesize_accelerator_tuning("", 16_384, std::env::consts::OS);
    let build = |req: &SpawnWorkerRequest, port| {
        RealProcessSupervisor::build_moe_engine_launch_command(
            RealEngineKind::FreeToken,
            req,
            port,
            8192,
            4,
            "worker",
            16_384,
            16_384,
            &tuning,
            Vec::new(),
            Vec::new(),
            |_, _, _, _| {
                Some(concat!(
                    "--host --port --model --served-model-name --moe-strategy fused hybrid offload cpu ",
                    "--memory-ratio --kv-reserve-tokens --max-running-requests --max-prefill-length ",
                    "--max-seq-len-override --moe-cache-auto --moe-cpu-layers auto --spec-algo mtp ",
                    "--spec-draft-model --enable-cache-report --enable-timings-report --gpu"
                ).into())
            },
        )
    };
    let mut req = sample_req("freetoken", "unresolved.gguf");
    req.spec_type = Some("hybrid".into());
    req.gpu_memory_fraction = Some(0.80);

    let built = build(&req, 11_488).expect("valid freetoken command");
    assert_eq!(built.engine, RealEngineKind::FreeToken);
    assert_eq!(built.base_url, "http://127.0.0.1:11488/v1");
    assert!(built.args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
    assert!(built.args.windows(2).any(|w| w == ["--port", "11488"]));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--moe-strategy", "hybrid"]));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--memory-ratio", "0.80"]));
    assert!(built.args.iter().any(|a| a == "--moe-cache-auto"));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--kv-reserve-tokens", "8192"]));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--max-running-requests", "4"]));
    assert!(built.args.iter().any(|a| a == "--enable-cache-report"));
    assert!(built.args.iter().any(|a| a == "--enable-timings-report"));
    if cfg!(target_os = "windows") {
        assert!(built
            .args
            .windows(2)
            .any(|w| w == ["--moe-cpu-layers", "auto"]));
    }

    // Fused mode must omit `--moe-cache-auto` and `--moe-cpu-layers` per upstream FreeToken v0.2.5 CLI rules
    let mut fused_req = req.clone();
    fused_req.spec_type = Some("fused".into());
    assert!(
        build(&fused_req, 11_489).is_err(),
        "unverified weights cannot claim GPU fit"
    );

    // `cpu` strategy omits `--moe-cache-auto` and `--moe-cpu-layers`; `offload` includes `--moe-cache-auto`
    let mut cpu_req = req.clone();
    cpu_req.spec_type = Some("cpu".into());
    let built_cpu = build(&cpu_req, 11_490).expect("cpu freetoken command");
    assert!(built_cpu
        .args
        .windows(2)
        .any(|w| w == ["--moe-strategy", "cpu"]));
    assert!(!built_cpu.args.iter().any(|a| a == "--moe-cache-auto"));
    assert!(!built_cpu.args.iter().any(|a| a == "--moe-cpu-layers"));

    let mut offload_req = req.clone();
    offload_req.spec_type = Some("offload".into());
    let built_offload = build(&offload_req, 11_491).expect("offload freetoken command");
    assert!(built_offload
        .args
        .windows(2)
        .any(|w| w == ["--moe-strategy", "offload"]));
    assert!(built_offload.args.iter().any(|a| a == "--moe-cache-auto"));

    // Studio default `"auto"` must never pass literal `--moe-strategy auto` to `ft serve`:
    // maps to `"fused"` for small VRAM-fit local files and `"hybrid"` for unverified/large MoEs.
    let mut auto_large = req.clone();
    auto_large.spec_type = Some("auto".into());
    let built_auto_large = build(&auto_large, 11_492).expect("auto large freetoken command");
    assert!(!built_auto_large
        .args
        .windows(2)
        .any(|w| w == ["--moe-strategy", "auto"]));
    let expected_unbound_auto = if tuning.supports_unified_memory_zero_copy {
        "offload"
    } else {
        "hybrid"
    };
    assert!(built_auto_large
        .args
        .windows(2)
        .any(|w| w == ["--moe-strategy", expected_unbound_auto]));

    // `.ftw` bundle directory + small local model `"auto" -> "fused"` + MTP/DFlash sidecar auto-pairing
    let ft_dir = std::env::temp_dir().join(format!("rustmesh_ft_var_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ft_dir);
    std::fs::create_dir_all(&ft_dir).unwrap();
    let small_ftw = ft_dir.join("Qwen4-35B-A3B.ftw");
    std::fs::create_dir_all(&small_ftw).unwrap();
    std::fs::write(small_ftw.join("weights.bin"), vec![0u8; 4096]).unwrap();
    let mtp_sidecar = ft_dir.join("mtp-qwen4-35b-a3b.gguf");
    std::fs::write(&mtp_sidecar, b"GGUF").unwrap();
    let unrelated_sidecar = ft_dir.join("dflash-glm-5.gguf");
    std::fs::write(&unrelated_sidecar, b"GGUF").unwrap();

    let mut auto_small = sample_req("freetoken", &small_ftw.to_string_lossy());
    auto_small.spec_type = Some("auto".into());
    let built_auto_small = build(&auto_small, 11_493).expect("auto small .ftw command");
    fused_req.model = auto_small.model.clone();
    let built_fused = build(&fused_req, 11_489).expect("fused mode for a measured fit");
    assert!(!built_fused.args.iter().any(|a| a == "--moe-cache-auto"));
    assert!(!built_fused.args.iter().any(|a| a == "--moe-cpu-layers"));
    assert!(built_auto_small
        .args
        .windows(2)
        .any(|w| w == ["--moe-strategy", "fused"]));
    assert!(built_auto_small
        .args
        .windows(2)
        .any(|w| w == ["--spec-algo", "mtp"]));
    assert!(
        !built_auto_small.args.iter().any(|a| a.contains("glm-5")),
        "cross-family sidecar must never be paired"
    );
    let _ = std::fs::remove_dir_all(&ft_dir);

    // Verify FreeToken /v1/stats JSON telemetry parser
    let stats_snap = parse_freetoken_stats_json(
        r#"{"running_requests":3,"waiting_requests":1,"kv_usage_ratio":0.425,"expert_cache_hit_rate":0.884,"decode_tps":39.4}"#,
    );
    assert_eq!(stats_snap.requests_running, Some(3));
    assert_eq!(stats_snap.requests_waiting, Some(1));
    assert_eq!(stats_snap.kv_cache_usage_pct, Some(42.5));
    assert_eq!(stats_snap.prefix_cache_hit_pct, Some(88.4));
    assert_eq!(stats_snap.decode_tok_s, Some(39.4));

    // Reject shell metacharacters in --gpu selector
    req.device = Some("0; rm -rf /".into());
    assert!(build(&req, 11_488).is_err());

    std::env::remove_var("RUSTMESH_FREETOKEN_BIN");
    if let Some(value) = prior {
        std::env::set_var("RUSTMESH_FREETOKEN_BIN", value);
    }
    assert!(!is_safe_wsl_distro("Ubuntu; whoami"));
}

#[test]
fn test_spawn_worker_lock_minimized_releases_reservation_on_failure() {
    let sup_mutex = std::sync::Arc::new(std::sync::Mutex::new(RealProcessSupervisor::new()));
    let mut req = sample_req("llama_server", "/nonexistent/missing-model-12345.gguf");
    req.worker_id = "lock-min-test".into();
    req.estimated_vram_mib = Some(1_024);
    let socket = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
    req.rpc_peers = vec![socket.local_addr().unwrap().to_string()];
    {
        let mut sup = sup_mutex.lock().unwrap();
        sup.reserve_spawn_slot(&req, 8_192).unwrap();
        let mut contender = req.clone();
        contender.worker_id.push_str("-second");
        contender.rpc_peers[0].push(' ');
        let conflict = sup.reserve_spawn_slot(&contender, 8_192).unwrap_err();
        assert!(conflict.starts_with("RPC_PEER_BUSY"));
        assert_eq!(sup.reserved_spawns.len(), 1);
    }
    let endpoint = &req.rpc_peers[0];
    assert!(RealProcessSupervisor::reserve_rpc_restart(&sup_mutex, endpoint).is_err());
    sup_mutex
        .lock()
        .unwrap()
        .reserved_spawns
        .remove(&req.worker_id);
    let restart = RealProcessSupervisor::reserve_rpc_restart(&sup_mutex, endpoint).unwrap();
    assert!(RealProcessSupervisor::reserve_rpc_restart(&sup_mutex, endpoint).is_err());
    assert!(sup_mutex
        .lock()
        .unwrap()
        .reserve_spawn_slot(&req, 8_192)
        .unwrap_err()
        .starts_with("RPC_PEER_BUSY"));
    drop(restart);
    assert!(sup_mutex
        .lock()
        .unwrap()
        .occupied_rpc_endpoints()
        .is_empty());

    // First call fails outside the lock when resolving missing model path,
    // and must clean up `reserved_spawns` so a retry with the same worker_id isn't blocked.
    let err1 = RealProcessSupervisor::spawn_worker_lock_minimized(&sup_mutex, &req, 8_192)
        .err()
        .expect("missing model should fail");
    assert!(
        !err1.contains("already running"),
        "unexpected error: {err1}"
    );

    let err2 = RealProcessSupervisor::spawn_worker_lock_minimized(&sup_mutex, &req, 8_192)
        .err()
        .expect("missing model should fail");
    assert!(sup_mutex
        .lock()
        .unwrap()
        .occupied_rpc_endpoints()
        .is_empty());
    assert!(
        !err2.contains("already running"),
        "reservation leaked across failed spawn: {err2}"
    );
}

#[test]
fn native_cuda_reserves_ram_and_gpu_and_releases_failed_starts() {
    if !native_cuda_supported() {
        return;
    }
    let sup = std::sync::Arc::new(std::sync::Mutex::new(RealProcessSupervisor::new()));
    let req = SpawnWorkerRequest {
        worker_id: "native-cuda-reservation".into(),
        engine: "rustmesh_native".into(),
        model: "missing-native-weight-file.gguf".into(),
        device: Some("cuda".into()),
        estimated_vram_mib: Some(2_048),
        ..Default::default()
    };
    {
        let mut locked = sup.lock().unwrap();
        let error = locked.reserve_spawn_slot(&req, 2_047).unwrap_err();
        assert!(error.starts_with("VRAM_SAFETY_BLOCK"));
        assert!(locked.reserved_spawns.is_empty());
        locked.reserve_spawn_slot(&req, 8_192).unwrap();
        let reservation = locked.reserved_spawns.get(&req.worker_id).unwrap();
        assert!(reservation.host_load && reservation.gpu_load);
        let cpu = SpawnWorkerRequest {
            worker_id: "native-cpu-contender".into(),
            engine: "rustmesh_native".into(),
            ..Default::default()
        };
        assert!(locked.reserve_spawn_slot(&cpu, 8_192).is_err());
        let gpu = SpawnWorkerRequest {
            worker_id: "gpu-contender".into(),
            engine: "llama_server".into(),
            estimated_vram_mib: Some(1_024),
            ..Default::default()
        };
        assert!(locked
            .reserve_spawn_slot(&gpu, 8_192)
            .unwrap_err()
            .starts_with("HUB_GPU_BUSY"));
        locked.reserved_spawns.remove(&req.worker_id);
    }
    assert!(RealProcessSupervisor::spawn_worker_lock_minimized(&sup, &req, 8_192).is_err());
    assert!(sup.lock().unwrap().reserved_spawns.is_empty());
    let slot = sup.lock().unwrap().reserve_spawn_slot(&req, 8_192).unwrap();
    sup.lock().unwrap().reserved_spawns.remove(&slot.0);
}

#[test]
fn test_wsl_list_output_distinguishes_inbox_stub_from_real_distro() {
    let to_utf16le =
        |s: &str| -> Vec<u8> { s.encode_utf16().flat_map(|u| u.to_le_bytes()).collect() };
    let stub_banner = to_utf16le(
            "Windows Subsystem for Linux has no installed distributions.\r\nUse 'wsl.exe --list --online' to list available distributions.\r\nError code: Wsl/WSL_E_DEFAULT_DISTRO_NOT_FOUND\r\n",
        );
    assert!(!super::freetoken_sidecar::wsl_list_output_has_installed_distro(&stub_banner));
    assert!(!super::freetoken_sidecar::wsl_list_output_has_installed_distro(b""));

    let real_utf16 = to_utf16le("Ubuntu-24.04\r\n");
    assert!(super::freetoken_sidecar::wsl_list_output_has_installed_distro(&real_utf16));
    assert!(super::freetoken_sidecar::wsl_list_output_has_installed_distro(b"Ubuntu\n"));
}

#[test]
fn test_moe_cache_fit_mtp2_auto_pairing_mmproj_guard_and_chonk_interop() {
    let _env_guard = ENV_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let tmp_dir = std::env::temp_dir().join(format!("rustmesh_moefit_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let fake_llama = tmp_dir.join(if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    });
    std::fs::write(&fake_llama, b"fake").unwrap();

    let target_gguf = tmp_dir.join("Gemma4-26B-A4B-Q4_K_M.gguf");
    let mtp_gguf = tmp_dir.join("mtp-gemma-4-26B-A4B-it.gguf");
    let mmproj_gguf = tmp_dir.join("mmproj-Gemma4-26B-A4B-BF16.gguf");
    for f in [&target_gguf, &mtp_gguf, &mmproj_gguf] {
        std::fs::write(f, b"GGUF\x03\x00\x00\x00").unwrap();
    }

    std::env::set_var("RUSTMESH_LLAMA_SERVER_BIN", &fake_llama);
    let sup = RealProcessSupervisor::new();
    let mut req = sample_req("llama_server", &target_gguf.to_string_lossy());
    req.speculative_draft_max = None;
    req.cpu_moe = Some(true);
    req.mmproj_path = Some(mmproj_gguf.to_string_lossy().to_string());

    let built = sup
        .build_launch_command(&req, 11_495)
        .expect("llama_server --moe-cache-fit + auto mtp-2 + mmproj guard");
    assert!(built.args.windows(2).any(|w| w == ["-fit", "off"]));
    assert!(built.args.iter().any(|a| a == "--cpu-moe"));
    assert!(built.args.iter().any(|a| a == "--moe-cache-fit"));
    assert!(built.args.iter().any(|a| a == "-fitt"));
    assert!(!built.args.iter().any(|a| a == "--moe-cache-mib"));
    // Auto-matched `mtp-gemma-4-26B-A4B-it.gguf` with 2-head MTP-2 flags (`--spec-draft-ngl all --spec-draft-n-ubatch 64 -n-max 2`)
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--spec-type", "draft-mtp"]));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--spec-draft-ngl", "all"]));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--spec-draft-n-ubatch", "64"]));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--spec-draft-n-max", "2"]));
    assert!(built.args.iter().any(|a| a == "--mmproj"));

    // Verify out-of-process MIT chonk.cpp binary detection & parity-safe default env vars
    assert!(super::lifecycle::is_chonk_cpp_binary_path(
        "/opt/chonk.cpp/bin/llama-server"
    ));
    assert!(!super::lifecycle::is_chonk_cpp_binary_path(
        "/usr/local/bin/llama-server"
    ));
    let env_safe = super::lifecycle::chonk_cpp_interop_env_vars(false);
    assert!(env_safe.contains(&("LLAMA_MOE_CACHE_BORROW", "1")));
    assert!(env_safe.contains(&("LLAMA_CHONK_MOE_PREFETCH", "0")));
    let env_prefetch = super::lifecycle::chonk_cpp_interop_env_vars(true);
    assert!(env_prefetch.contains(&("LLAMA_CHONK_MOE_PREFETCH", "1")));

    std::env::remove_var("RUSTMESH_LLAMA_SERVER_BIN");
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_strata_v0236_control_vector_and_negative_drafter_micro_gate_auto_disable() {
    let _env_guard = ENV_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let tmp_dir =
        std::env::temp_dir().join(format!("rustmesh_v0236_cvec_gate_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let fake_llama = tmp_dir.join(if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    });
    let fake_strata = tmp_dir.join(if cfg!(target_os = "windows") {
        "strata.exe"
    } else {
        "strata"
    });
    std::fs::write(&fake_llama, b"fake").unwrap();
    std::fs::write(&fake_strata, b"fake").unwrap();

    let target_gguf = tmp_dir.join("Muse-Model-30B-Q4_K_M.gguf");
    let draft_gguf = tmp_dir.join("dflash2-Muse-Model-30B.gguf");
    let cvec_gguf = tmp_dir.join("refusal-direction.gguf");
    for f in [&target_gguf, &draft_gguf, &cvec_gguf] {
        std::fs::write(f, b"GGUF\x03\x00\x00\x00").unwrap();
    }
    let ledger_file = tmp_dir.join("spec_ledger.json");

    std::env::set_var("RUSTMESH_LLAMA_SERVER_BIN", &fake_llama);
    std::env::set_var("RUSTMESH_STRATA_BIN", &fake_strata);
    std::env::set_var("RUSTMESH_SPEC_LEDGER_PATH", &ledger_file);

    let sup = RealProcessSupervisor::new();

    // 1. Strata v0.2.36: 1M context, Smart `--vision-mode auto`, `--conversation-cache-mib`, `--peer-pool`
    let mut s_req = sample_req("strata", "NemoChonk-Nano-95B-A7B-Compact.strata");
    s_req.context_tokens = Some(1_048_576);
    s_req.target_gpu_model = Some("NVIDIA GeForce RTX 4090".into());
    s_req.strata_conversation_cache_mib = Some(4_096);
    s_req.strata_peer_pool = Some(true);
    let s_built = sup
        .build_launch_command(&s_req, 11_496)
        .expect("strata v0.2.36 command");
    assert!(s_built
        .args
        .windows(2)
        .any(|w| w == ["--ctx-size", "1048576"]));
    if !cfg!(target_os = "macos") {
        assert!(s_built
            .args
            .windows(2)
            .any(|w| w == ["--vision-mode", "auto"]));
    }
    assert!(s_built
        .args
        .windows(2)
        .any(|w| w == ["--conversation-cache-mib", "4096"]));
    assert!(s_built.args.iter().any(|a| a == "--peer-pool"));
    assert!(s_built
        .applied_optimisations
        .iter()
        .any(|o| o == "strata_4tier_dynamic_expert_engine_v0236"));

    // 2. Reversible `.gguf` control-vector flags (`--control-vector` at 1.0, `--control-vector-scaled` != 1.0)
    let mut cv_req = sample_req("llama_server", &target_gguf.to_string_lossy());
    cv_req.target_gpu_model = Some("Intel Arc Pro B60".into());
    cv_req.control_vector_path = Some(cvec_gguf.to_string_lossy().to_string());
    cv_req.control_vector_scale = Some(1.0);
    cv_req.control_vector_layer_range = Some((1, 51));
    let cv_built = sup
        .build_launch_command(&cv_req, 11_497)
        .expect("llama_server control vector 1.0");
    assert!(cv_built.args.iter().any(|a| a == "--control-vector"));
    assert!(cv_built
        .args
        .windows(3)
        .any(|w| w == ["--control-vector-layer-range", "1", "51"]));

    cv_req.control_vector_scale = Some(0.75);
    let cv_scaled = sup
        .build_launch_command(&cv_req, 11_497)
        .expect("llama_server control vector scaled");
    assert!(cv_scaled
        .args
        .windows(2)
        .any(|w| w[0] == "--control-vector-scaled" && w[1].ends_with(":0.750")));

    // 3. Negative-drafter auto-disable micro-gate via persistent SpeculativeCalibrationLedger:
    //    Before calibration, auto-discovered `dflash2-Muse-Model-30B.gguf` is attached.
    assert!(cv_built.args.iter().any(|a| a == "--model-draft"));

    //    Record a `< 1.03x` negative speedup verdict (0.815x on Arc Pro B60) into the ledger.
    let neg_verdict = rustmesh_core::evaluate_speculative_ab_micro_gate(
        "Intel Arc Pro B60",
        std::env::consts::OS,
        None,
        &target_gguf.to_string_lossy(),
        "draft:dflash2-muse-model-30b.gguf",
        4.62,
        3.77,
        "exact",
        "exact",
        Some(22),
        Some(96),
        rustmesh_core::DEFAULT_SPEC_MICRO_GATE_MIN_SPEEDUP,
        1_797_800_100,
    );
    assert!(!neg_verdict.admitted);
    let mut ledger = rustmesh_core::SpeculativeCalibrationLedger::default();
    ledger.record(neg_verdict);
    ledger.save_atomic_to_path(&ledger_file).unwrap();

    //    Subsequent spawn on that `(GPU, OS, build, model, drafter)` MUST auto-disable the negative drafter!
    let gated_built = sup
        .build_launch_command(&cv_req, 11_498)
        .expect("gated llama_server command");
    assert!(!gated_built.args.iter().any(|a| a == "--model-draft"));
    assert!(gated_built
        .args
        .windows(2)
        .any(|w| w == ["--spec-type", "none"]));
    assert!(gated_built
        .applied_optimisations
        .iter()
        .any(|o| o.starts_with("auto_disabled_negative_drafter=")));

    //    Explicit `force_speculative = Some(true)` bypasses the cached disable cleanly for benchmarking.
    let mut forced_req = cv_req.clone();
    forced_req.force_speculative = Some(true);
    let forced_built = sup
        .build_launch_command(&forced_req, 11_499)
        .expect("forced speculative command");
    assert!(forced_built.args.iter().any(|a| a == "--model-draft"));

    std::env::remove_var("RUSTMESH_SPEC_LEDGER_PATH");
    std::env::remove_var("RUSTMESH_STRATA_BIN");
    std::env::remove_var("RUSTMESH_LLAMA_SERVER_BIN");
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_host_ram_kv_offload_emits_no_kv_offload_for_million_token_context() {
    let _env_guard = ENV_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let tmp_dir = std::env::temp_dir().join(format!("rustmesh_kvoffload_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let fake_llama = tmp_dir.join(if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    });
    let target_gguf = tmp_dir.join("longctx-9b-1m.gguf");
    std::fs::write(&fake_llama, b"fake").unwrap();
    std::fs::write(&target_gguf, b"GGUF\x03\x00\x00\x00").unwrap();
    std::env::set_var("RUSTMESH_LLAMA_SERVER_BIN", &fake_llama);

    let mut req = sample_req("llama_server", &target_gguf.display().to_string());
    req.context_tokens = Some(1_048_576);
    req.no_kv_offload = Some(true);
    let built = RealProcessSupervisor::build_launch_command_static(&req, 11_488)
        .expect("1M context host-RAM KV command");
    assert!(built.args.windows(2).any(|w| w == ["--ctx-size", "1048576"]));
    assert!(built.args.iter().any(|a| a == "--no-kv-offload"));
    assert!(built
        .applied_optimisations
        .iter()
        .any(|o| o == "host_ram_kv_offload=on"));

    std::env::remove_var("RUSTMESH_LLAMA_SERVER_BIN");
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn warpgrid_alias_parsing_loopback_command_builder_no_warplink_and_wsl2_path_translation() {
    let _env_guard = ENV_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    // 1. Alias parsing across both `RealEngineKind` and `ManagedInferenceBackend`
    for alias in ["warpgrid", "warp_grid", "wsl_warpgrid", " WarpGrid "] {
        assert_eq!(RealEngineKind::from_str_lossy(alias), RealEngineKind::WarpGrid);
        assert_eq!(
            rustmesh_core::ManagedInferenceBackend::from_str_lossy(alias),
            rustmesh_core::ManagedInferenceBackend::WarpGrid
        );
    }
    assert_eq!(RealEngineKind::WarpGrid.as_str(), "warpgrid");

    // 2. Discovery JSON contract (Apache-2.0, loopback-only, EXL3/spec/NVMe flags, Strata v0.2.42)
    let discovered = RealProcessSupervisor::format_discovered_engines_json(
        true,
        Some(13_709),
        Some("version: 13709"),
        false,
        false,
        false,
        false,
        None,
        true,
        Some("v0.2.0"),
        false,
        Some("v0.11.1"),
        true,
        Some(13_709),
        false,
        false,
        false,
        false,
        true,
        false,
        false,
        false,
        false,
        true,
    );
    assert_eq!(discovered["tundra"]["available"], json!(true));
    assert_eq!(discovered["tundra"]["license"], json!("MIT"));
    assert_eq!(discovered["tundra"]["installed_version"], json!("v0.2.0"));
    assert_eq!(discovered["tundra"]["supports_kv_type_select"], json!(true));
    assert_eq!(discovered["warpgrid"]["available"], json!(true));
    assert_eq!(discovered["warpgrid"]["native_binary"], json!(false));
    assert_eq!(discovered["warpgrid"]["wsl2_cuda_bridge_ready"], json!(true));
    assert_eq!(discovered["warpgrid"]["license"], json!("Apache-2.0"));
    assert_eq!(discovered["warpgrid"]["supports_exl3_mixed_bit_moe"], json!(true));
    assert_eq!(
        discovered["warpgrid"]["supports_adaptive_speculative_decoding"],
        json!(true)
    );
    assert_eq!(
        discovered["warpgrid"]["supports_nvme_radix_prefix_cache"],
        json!(true)
    );
    assert_eq!(discovered["warpgrid"]["warplink_exposed_on_lan"], json!(false));
    assert!(discovered["wsl2_cuda_bridge"]["supported_engines"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "warpgrid"));
    assert_eq!(discovered["strata"]["engine_version_target"], json!("v0.2.42"));

    let discovered_live_strata = RealProcessSupervisor::format_discovered_engines_json(
        false,
        None,
        None,
        false,
        false,
        false,
        true,
        Some("v0.2.43"),
        false,
        None,
        true,
        None,
        false,
        None,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
    );
    assert_eq!(
        discovered_live_strata["strata"]["engine_version_target"],
        json!("v0.2.43")
    );
    assert_eq!(
        super::discovery::parse_semver_tag_from_text("strata 0.2.42 (cuda)"),
        Some("v0.2.42".to_string())
    );

    // 3. Native WarpGrid command builder: strict `--host 127.0.0.1 --port <port>`, zero WarpLink flags
    let tmp_dir = std::env::temp_dir().join(format!("rustmesh_wg_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let fake_wg = tmp_dir.join(if cfg!(target_os = "windows") {
        "warpgrid.exe"
    } else {
        "warpgrid"
    });
    let model_dir = tmp_dir.join("model-exl3-snapshot");
    let draft_dir = tmp_dir.join("dflash2-draft");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::create_dir_all(&draft_dir).unwrap();
    std::fs::write(&fake_wg, b"fake").unwrap();

    let prior_wg = std::env::var_os("RUSTMESH_WARPGRID_BIN");
    let prior_wsl = std::env::var_os("RUSTMESH_WSL_BIN");
    std::env::set_var("RUSTMESH_WARPGRID_BIN", &fake_wg);

    let sup = RealProcessSupervisor::new();
    let mut req = sample_req("warpgrid", &model_dir.to_string_lossy());
    req.context_tokens = Some(131_072);
    req.parallel_slots = Some(4);
    req.chunked_prefill_tokens = Some(4_096);
    req.kv_cache_quant = Some("int4".into());
    req.draft_model_path = Some(draft_dir.to_string_lossy().to_string());
    req.speculative_draft_max = Some(7);
    req.expert_cache_mib = Some(16_384);

    let built = sup
        .build_launch_command(&req, 11_499)
        .expect("native warpgrid command");
    assert_eq!(built.engine, RealEngineKind::WarpGrid);
    assert_eq!(built.loopback_port, 11_499);
    assert_eq!(built.base_url, "http://127.0.0.1:11499/v1");
    assert!(built.args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
    assert!(built.args.windows(2).any(|w| w == ["--port", "11499"]));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--served-model-name", "test-alias"]));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--max-seq-len", "131072"]));
    assert!(built.args.windows(2).any(|w| w == ["--max-slots", "4"]));
    assert!(built.args.windows(2).any(|w| w == ["--max-chunk", "4096"]));
    assert!(built.args.iter().any(|a| a == "--kv-int4"));
    assert!(built.args.windows(2).any(|w| w[0] == "--dflash2"));
    assert!(built.args.windows(2).any(|w| w == ["--draft-k", "7"]));
    assert!(built
        .args
        .windows(2)
        .any(|w| w == ["--vram-budget", "16.00"]));
    for arg in &built.args {
        let low = arg.to_ascii_lowercase();
        assert!(!low.starts_with("--warplink"), "forbidden warplink flag: {arg}");
        assert_ne!(low, "--discover", "forbidden --discover flag");
        assert_ne!(low, "--seed-serve", "forbidden --seed-serve flag");
        assert_ne!(low, "--tp-master", "forbidden --tp-master flag");
        assert_ne!(low, "0.0.0.0", "forbidden wildcard bind");
    }

    // Reject RPC peer exposure on WarpGrid
    let mut rpc_req = req.clone();
    rpc_req.rpc_peers = vec!["127.0.0.1:50052".into()];
    assert!(sup.build_launch_command(&rpc_req, 11_500).is_err());

    // 4. WSL2 path translation check (all OSes) + Windows WSL2 bridge invocation check
    let synthetic_win_path = format!("{}:\\models\\exl3-snapshot", 'D');
    assert_eq!(
        super::command_builder_moe::windows_path_to_wsl(&synthetic_win_path),
        "/mnt/d/models/exl3-snapshot"
    );
    #[cfg(target_os = "windows")]
    {
        std::env::remove_var("RUSTMESH_WARPGRID_BIN");
        let fake_wsl = tmp_dir.join("wsl.exe");
        std::fs::write(&fake_wsl, b"fake").unwrap();
        std::env::set_var("RUSTMESH_WSL_BIN", &fake_wsl);

        let wsl_built = sup
            .build_launch_command(&req, 11_501)
            .expect("wsl2 warpgrid command");
        assert_eq!(wsl_built.program, fake_wsl.to_string_lossy());
        assert!(wsl_built.args.starts_with(&[
            "-d".to_string(),
            "Ubuntu".to_string(),
            "--".to_string(),
        ]));
        assert!(wsl_built
            .args
            .windows(2)
            .any(|w| w == ["--host", "127.0.0.1"]));
        assert!(wsl_built.args.windows(2).any(|w| w == ["--port", "11501"]));
        let model_idx = wsl_built
            .args
            .iter()
            .position(|a| a == "--model")
            .expect("--model flag");
        assert!(
            wsl_built.args[model_idx + 1].starts_with("/mnt/"),
            "expected WSL /mnt/ translated path, got {}",
            wsl_built.args[model_idx + 1]
        );
        let draft_idx = wsl_built
            .args
            .iter()
            .position(|a| a == "--dflash2")
            .expect("--dflash2 flag");
        assert!(
            wsl_built.args[draft_idx + 1].starts_with("/mnt/"),
            "expected WSL /mnt/ translated draft path, got {}",
            wsl_built.args[draft_idx + 1]
        );
        assert!(wsl_built
            .args
            .iter()
            .all(|a| !a.to_ascii_lowercase().starts_with("--warplink")
                && a != "--discover"
                && a != "--seed-serve"
                && a != "--tp-master"
                && a != "0.0.0.0"));
    }

    std::env::remove_var("RUSTMESH_WARPGRID_BIN");
    if let Some(v) = prior_wg {
        std::env::set_var("RUSTMESH_WARPGRID_BIN", v);
    }
    std::env::remove_var("RUSTMESH_WSL_BIN");
    if let Some(v) = prior_wsl {
        std::env::set_var("RUSTMESH_WSL_BIN", v);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn tundra_v020_ampere_command_builder_kv_type_offload_cvec_and_guards() {
    let _env_guard = ENV_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for alias in ["tundra", "tundra_sm86", "tundra_ampere", "wsl_tundra"] {
        assert_eq!(RealEngineKind::from_str_lossy(alias), RealEngineKind::Tundra);
    }
    assert_eq!(RealEngineKind::Tundra.as_str(), "tundra");

    let tmp_dir = std::env::temp_dir().join(format!("rustmesh_tundra_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let fake_tundra = tmp_dir.join(if cfg!(target_os = "windows") {
        "tundra.exe"
    } else {
        "tundra"
    });
    let model_gguf = tmp_dir.join("sample-ampere.gguf");
    let cvec_gguf = tmp_dir.join("sample-cvec.gguf");
    std::fs::write(&fake_tundra, b"fake").unwrap();
    std::fs::write(&model_gguf, b"GGUF\x03\x00\x00\x00").unwrap();
    std::fs::write(&cvec_gguf, b"GGUF\x03\x00\x00\x00").unwrap();

    let prior = std::env::var_os("RUSTMESH_TUNDRA_BIN");
    std::env::set_var("RUSTMESH_TUNDRA_BIN", &fake_tundra);

    let sup = RealProcessSupervisor::new();
    let mut req = sample_req("tundra", &model_gguf.to_string_lossy());
    req.context_tokens = Some(131_072);
    req.kv_cache_quant = Some("q4_0".into());
    req.cpu_moe = Some(true);
    req.spec_type = Some("dflash2".into());
    req.freetoken_tp_size = Some(2);
    req.control_vector_path = Some(cvec_gguf.to_string_lossy().to_string());
    req.control_vector_scale = Some(0.85);
    req.control_vector_layer_range = Some((1, 39));

    let built = sup
        .build_launch_command(&req, 11_512)
        .expect("native tundra command");
    assert_eq!(built.engine, RealEngineKind::Tundra);
    assert_eq!(built.base_url, "http://127.0.0.1:11512/v1");
    assert_eq!(built.args[0], "serve");
    assert!(built.args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
    assert!(built.args.windows(2).any(|w| w == ["--port", "11512"]));
    assert!(built.args.windows(2).any(|w| w == ["--kv-type", "q4"]));
    assert!(built.args.windows(2).any(|w| w == ["--offload", "ram"]));
    assert!(built.args.windows(2).any(|w| w == ["--specdec", "dflash2"]));
    assert!(built.args.windows(2).any(|w| w == ["--tp", "2"]));
    assert!(built.args.windows(2).any(|w| w == ["--cvec-layers", "1:39"]));

    // Reject invalid kv_type and RPC peer endpoints cleanly
    let mut bad_kv = req.clone();
    bad_kv.kv_cache_quant = Some("bogus_kv".into());
    assert!(sup.build_launch_command(&bad_kv, 11_513).is_err());

    let mut bad_rpc = req.clone();
    bad_rpc.rpc_peers = vec!["127.0.0.1:50052".into()];
    assert!(sup.build_launch_command(&bad_rpc, 11_514).is_err());

    std::env::remove_var("RUSTMESH_TUNDRA_BIN");
    if let Some(v) = prior {
        std::env::set_var("RUSTMESH_TUNDRA_BIN", v);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn worker_pin_toggle_and_swappable_idle_policy_guards() {
    let mut sup = RealProcessSupervisor::new();
    let attached = sup
        .attach_external_http_worker(
            "ext-llama",
            RealEngineKind::LlamaServer,
            11_590,
            "Sample-Model-A",
            4_096,
        )
        .expect("attach external worker");
    assert!(attached.ready);

    // Pin worker: keep_warm=true, idle_ttl_secs=0
    let pinned = sup
        .set_worker_pin("ext-llama", true, None)
        .expect("pin worker");
    assert!(pinned.keep_warm);
    assert_eq!(pinned.idle_ttl_secs, 0);

    // Unpin worker with custom TTL clamped to [30, 86400]
    let unpinned = sup
        .set_worker_pin("ext-llama", false, Some(10))
        .expect("unpin worker");
    assert!(!unpinned.keep_warm);
    assert_eq!(unpinned.idle_ttl_secs, 30);

    // Unknown worker returns clear error
    assert!(sup.set_worker_pin("does-not-exist", true, None).is_err());

    // Attached external worker (child == None) is NEVER returned by swappable local eviction
    assert!(sup.list_swappable_idle_local_workers("", true).is_empty());

    // Verify policy guard on LiveChildWorker fields directly (pin, active requests, exclude alias)
    let w_ref = sup.workers.get_mut("ext-llama").expect("worker present");
    w_ref.uses_local_hub_gpu = true;
    w_ref.keep_warm = false;
    w_ref.live_requests_running = Some(0);
    w_ref.live_requests_waiting = Some(0);
    assert!(lifecycle::is_swappable_idle_local_policy_match(w_ref, "", false));
    assert!(
        !lifecycle::is_swappable_idle_local_policy_match(w_ref, "sample-model-a", false),
        "must exclude incoming model alias"
    );

    w_ref.keep_warm = true;
    assert!(
        !lifecycle::is_swappable_idle_local_policy_match(w_ref, "", false),
        "pinned worker must be protected from automatic eviction"
    );
    assert!(
        lifecycle::is_swappable_idle_local_policy_match(w_ref, "", true),
        "explicit include_pinned override allows operator hot-swap eviction"
    );

    w_ref.keep_warm = false;
    w_ref.live_requests_running = Some(1);
    assert!(
        !lifecycle::is_swappable_idle_local_policy_match(w_ref, "", true),
        "active in-flight worker must NEVER be evicted"
    );
}

#[test]
fn cpu_coexec_command_never_emits_high_priority_flag() {
    let _guard = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let uid = uuid::Uuid::new_v4().simple();
    let model_path = std::env::temp_dir().join(format!("prio_guard_unit_{uid}.gguf"));
    let fake_bin = std::env::temp_dir().join(format!(
        "prio_guard_llama_{uid}{}",
        if cfg!(windows) { ".exe" } else { "" }
    ));
    std::fs::write(&model_path, b"GGUF\x03\x00\x00\x00").expect("write dummy gguf");
    std::fs::write(&fake_bin, b"dummy").expect("write dummy llama-server");
    let prior_bin = std::env::var_os("RUSTMESH_LLAMA_SERVER_BIN");
    std::env::set_var("RUSTMESH_LLAMA_SERVER_BIN", &fake_bin);
    let req = SpawnWorkerRequest {
        worker_id: "prio-guard-test".into(),
        engine: RealEngineKind::LlamaServerRpc.as_str().into(),
        model: model_path.to_string_lossy().to_string(),
        context_tokens: Some(8192),
        parallel_slots: Some(1),
        cpu_threads: Some(8),
        rpc_peers: vec!["127.0.0.1:60052".into()],
        ..Default::default()
    };
    let sup = RealProcessSupervisor::new();
    let built = sup.build_launch_command(&req, 20_000);
    if let Some(v) = prior_bin {
        std::env::set_var("RUSTMESH_LLAMA_SERVER_BIN", v);
    } else {
        std::env::remove_var("RUSTMESH_LLAMA_SERVER_BIN");
    }
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&fake_bin);
    let built = built.expect("build rpc launch command");
    assert!(
        !built.args.iter().any(|a| a == "--prio"),
        "inference workers must never self-elevate via --prio above rustmesh-daemon: {:?}",
        built.args
    );
}

#[test]
fn loopback_port_allocator_advances_round_robin_past_stale_pool_ports() {
    let sup = RealProcessSupervisor::new();
    let p1 = sup.allocate_loopback_port(None).expect("allocate port 1");
    let p2 = sup.allocate_loopback_port(None).expect("allocate port 2");
    assert_ne!(
        p1, p2,
        "consecutive spawns must advance round-robin instead of immediately colliding on stale keep-alive port {p1}"
    );
    assert!((11440..11540).contains(&p1));
    assert!((11440..11540).contains(&p2));
}

#[test]
fn last_exited_stderr_uses_fifo_eviction_not_alphabetical_keys() {
    let mut sup = RealProcessSupervisor::new();
    for i in 0..24 {
        sup.record_exited_stderr(
            format!("sp-managed-99999-{i:02}"),
            "stopped_by_operator_or_yield".to_string(),
        );
    }
    // Alphabetically-earlier worker IDs stopped recently MUST NOT be evicted immediately
    // when subsequent alphabetically-later IDs are stopped!
    sup.record_exited_stderr(
        "auto-396e5e13e69d2a754ee8".to_string(),
        "stopped_by_operator_or_yield".to_string(),
    );
    sup.record_exited_stderr(
        "sp-managed-103444-3".to_string(),
        "stopped_by_operator_or_yield".to_string(),
    );
    for i in 24..40 {
        sup.record_exited_stderr(
            format!("sp-managed-99999-{i:02}"),
            "stopped_by_operator_or_yield".to_string(),
        );
    }
    assert!(sup.was_stopped_by_operator_or_yield("auto-396e5e13e69d2a754ee8"));
    assert!(sup.was_stopped_by_operator_or_yield("sp-managed-103444-3"));
    let (alive, tail) = sup.check_worker_alive_and_stderr("sp-managed-103444-3");
    assert!(!alive);
    assert_eq!(tail, "stopped_by_operator_or_yield");
}
