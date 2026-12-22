use super::*;
use rustmesh_net::{MeshJoinTicket, MeshQuicPeerClient};

async fn spawn_wan_split_test_daemon() -> (SocketAddr, reqwest::Client, Arc<MeshQuicHub>) {
    let hub_id = MeshNodeIdentity::generate();
    let hub = Arc::new(
        MeshQuicHub::bind("127.0.0.1:0".parse().unwrap(), hub_id, "wan-split-test-cluster")
            .unwrap(),
    );
    let card = synthesize_fallback_gpu_card(
        "Discrete Hub GPU 24GB",
        24_576,
        3_584,
        20_992,
        20_992,
        52,
        45,
        8,
        4,
        16,
        false,
    );
    let tel = CachedWorkstationTelemetry {
        gpu_device_name: "Discrete Hub GPU 24GB".to_string(),
        total_vram_mib: 24_576,
        used_vram_mib: 3_584,
        free_vram_mib: 20_992,
        gpu_util_pct: 8,
        gpu_temp_c: 52,
        gpu_power_w: 45,
        wddm_safe_allocatable_mib: 20_992,
        local_gpus: vec![card],
        ..CachedWorkstationTelemetry::default()
    };
    let (_tx, rx) = watch::channel(tel);
    tokio::spawn(async move {
        let _keep = _tx;
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(16);
    let test_rt_dir = std::env::temp_dir().join(format!(
        "rustmesh_wan_split_rt_{}_{}",
        std::process::id(),
        Uuid::new_v4().simple()
    ));
    let _ = std::fs::create_dir_all(&test_rt_dir);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = DaemonState {
        engine: Arc::new(Mutex::new(RustMeshFrontierEngine::new())),
        patrol: Arc::new(Mutex::new(SystemOwnerPatrolEngine::new())),
        supervisor: Arc::new(Mutex::new(RealProcessSupervisor::new())),
        mesh_hub: Arc::clone(&hub),
        telemetry_rx: rx,
        ws_notify,
        hub_pcie_power: Arc::new(HubPciePowerSnapshot::default()),
        queue_waiters: Arc::new(Mutex::new(BTreeMap::new())),
        response_cache: Arc::new(Mutex::new(DeterministicResponseCache::default())),
        sticky_kv_slots: Arc::new(Mutex::new(StickyKvSlotTable::new(4))),
        yield_state: Arc::new(Mutex::new(LocalGpuYieldState::default())),
        workloads: Arc::new(Mutex::new(persistence::LiveWorkloadTracker::default())),
        pull_jobs: Arc::new(Mutex::new(BTreeMap::new())),
        model_sync: Arc::new(Mutex::new(v2_features::ClusterModelSyncState::default())),
        last_benchmark: Arc::new(Mutex::new(None)),
        oob_store: Arc::new(Mutex::new(oob_recovery::OobRecoveryStore::default())),
        oob_config_path: test_rt_dir.join("rustmesh_wan_split_oob.json"),
        patrol_run_lock: Arc::new(tokio::sync::Mutex::new(())),
        persist_lock: Arc::new(tokio::sync::Mutex::new(())),
        runtime_telemetry: runtime_telemetry::RuntimeTelemetry::new(),
        engine_bootstrap: Arc::new(Mutex::new(EngineBootstrapStatus::default())),
        security: rbac_and_audit::EnterpriseSecurityManager::new(&test_rt_dir, None),
        alert_webhook: trace_and_webhooks::AlertWebhookSink::new(&test_rt_dir),
        http_client: reqwest::Client::new(),
        configured_http_bind: addr.to_string(),
        upstream_openai_base: "http://127.0.0.1:1/v1".to_string(),
        api_key: None,
        started_at: Instant::now(),
    };
    let app = build_router(state);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, reqwest::Client::new(), hub)
}

#[tokio::test]
async fn plan_split_endpoint_returns_traffic_aware_scores_and_wan_amortization() {
    let (addr, client, _hub) = spawn_wan_split_test_daemon().await;

    let t_resp: Value = client
        .get(format!("http://{addr}/v1/rustmesh/mesh/ticket"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ticket =
        MeshJoinTicket::decode_and_verify(t_resp["ticket"].as_str().unwrap(), now_epoch_s())
            .unwrap();

    // Enroll a wired LAN peer (0.4 ms RTT, 20.0 GiB safe VRAM)
    let lan_client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    let lan_node = EnrolledMeshNode {
        node_id: "rmnode-lan-wired".into(),
        hostname: "lan-server.local".into(),
        os_family: "linux".into(),
        arch: "x86_64".into(),
        accelerator_vendor: "nvidia".into(),
        gpu_model: "Discrete Server GPU 24GB".into(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 20_480,
        mem_bandwidth_gbps: 936.0,
        fp16_tflops: 71.0,
        interconnect: InterconnectTier::WiredLan2_5GbE,
        rtt_ms: 0.4,
        link_bandwidth_gbps: 2.5,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into(), "llama_server_rpc".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };
    let _ = lan_client.register_node(lan_node, Some(50052)).await.unwrap();

    // Enroll a high-RTT WAN peer (175.0 ms RTT, 18.0 GiB safe UMA)
    let wan_client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    let wan_node = EnrolledMeshNode {
        node_id: "rmnode-wan-mac".into(),
        hostname: "remote-mac.local".into(),
        os_family: "macos".into(),
        arch: "aarch64".into(),
        accelerator_vendor: "apple".into(),
        gpu_model: "Unified Memory Accelerator 24GB".into(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 18_432,
        mem_bandwidth_gbps: 400.0,
        fp16_tflops: 28.0,
        interconnect: InterconnectTier::WifiOrWanOverlay,
        rtt_ms: 175.0,
        link_bandwidth_gbps: 0.5,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 75,
        last_seen_epoch_s: now_epoch_s(),
    };
    let _ = wan_client.register_node(wan_node, Some(50054)).await.unwrap();

    // 1. Missing model_path and model_size_gib returns 400 Bad Request
    let bad = client
        .post(format!("http://{addr}/v1/rustmesh/plan/split"))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

    // A file-backed request cannot silently fall back to the supplied size.
    let rejected: Value = client.post(format!("http://{addr}/v1/rustmesh/plan/split"))
        .json(&json!({
            "model_path": std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
            "model_size_gib": 1,
            "split_workload": {"goal":"capacity","cooperative":true}
        })).send().await.unwrap().json().await.unwrap();
    assert_eq!(rejected["ok"], json!(false));
    assert!(rejected["plan"]["stages"].as_array().unwrap().is_empty());

    // When explicitly supplied, exercise real model headers through this
    // isolated loopback handler, without starting an inference worker.
    if let Some(paths) = std::env::var_os("RUSTMESH_TEST_GGUF") {
        for path in std::env::split_paths(&paths) {
            let reply: Value = client.post(format!("http://{addr}/v1/rustmesh/plan/split"))
                .json(&json!({
                    "model_path":path,
                    "split_workload":{"goal":"interactive","parallel_slots":1,"cooperative":true}
                })).send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
            let plan = &reply["plan"];
            assert!(reply["checked_at_utc"].is_string());
            assert_eq!(plan["layout"]["goal"], "interactive");
            assert_eq!(plan["layout"]["workload"]["parallel_slots"], 1);
            assert!(plan.get("predicted_single_spec_tok_s").is_none());
            if plan["ok"] == true {
                assert!(plan["stages"].as_array().unwrap().len() >= 2);
                assert_eq!(plan["wan_amortization"]["recommended_parallel_slots"], 1);
                assert_eq!(plan["wan_amortization"]["recommended_draft_max"], 0);
            }
        }
    }

    // 2. AutoTrafficAware with a 16 GiB model stays strictly on Hub + LAN (0 WAN peers)
    let small_resp: Value = client
        .post(format!("http://{addr}/v1/rustmesh/plan/split"))
        .json(&json!({
            "model_size_gib": 16.0,
            "context_tokens": 8192,
            "kv_bits": 8,
            "split_policy": "auto_traffic_aware"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(small_resp["ok"], json!(true));
    let small_plan = &small_resp["plan"];
    assert_eq!(small_plan["ok"], json!(true));
    assert_eq!(small_plan["policy"], json!("auto_traffic_aware"));
    assert_eq!(small_plan["uses_wan_peers"], json!(false));
    assert_eq!(small_plan["wan_amortization"]["active"], json!(false));
    let scores = small_plan["all_node_scores"].as_array().unwrap();
    assert_eq!(scores.len(), 3);
    assert!(scores.iter().all(|s| s["eligible"] == json!(true)));
    assert!(scores[0]["composite_score"].as_f64().unwrap() > 0.0);

    // 3. AutoTrafficAware with a 44 GiB model expands automatically into the WAN peer with full DSD amortization
    let giant_resp: Value = client
        .post(format!("http://{addr}/v1/rustmesh/plan/split"))
        .json(&json!({
            "model_size_gib": 44.0,
            "context_tokens": 8192,
            "kv_bits": 8,
            "split_policy": "auto_traffic_aware"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(giant_resp["ok"], json!(true));
    let giant_plan = &giant_resp["plan"];
    assert_eq!(giant_plan["ok"], json!(true));
    assert_eq!(giant_plan["uses_wan_peers"], json!(true));
    assert_eq!(giant_plan["fits_in_selected_vram"], json!(true));
    assert_eq!(giant_plan["wan_amortization"]["active"], json!(true));
    assert_eq!(giant_plan["wan_amortization"]["wan_peer_count"], json!(1));
    assert_eq!(giant_plan["wan_amortization"]["recommended_batch_size"], json!(1024));
    assert_eq!(giant_plan["wan_amortization"]["recommended_ubatch_size"], json!(512));
    assert_eq!(giant_plan["wan_amortization"]["recommended_parallel_slots"], json!(4));
    assert_eq!(giant_plan["wan_amortization"]["recommended_draft_max"], json!(6));
    assert_eq!(giant_plan["wan_amortization"]["recommended_kv_quant"], json!("q8_0"));
    let load_timeout = giant_plan["wan_amortization"]["adaptive_load_timeout_secs"]
        .as_u64()
        .unwrap();
    assert!((180..=1_800).contains(&load_timeout));
    assert_eq!(giant_plan["rpc_peers_ordered"].as_array().unwrap().len(), 2);
    assert_eq!(
        giant_plan["rpc_first_tensor_split"]
            .as_str()
            .unwrap()
            .split(',')
            .count(),
        3
    );

    // 4. LanOnly strictly excludes WAN peer even for a 44 GiB model
    let lan_only: Value = client
        .post(format!("http://{addr}/v1/rustmesh/plan/split"))
        .json(&json!({
            "model_size_gib": 44.0,
            "split_policy": "lan_only"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(lan_only["ok"], json!(true));
    assert_eq!(lan_only["plan"]["uses_wan_peers"], json!(false));

    // 5. Yielding local Hub GPU zeroes Hub safe VRAM and marks Hub ineligible while peers remain eligible
    let _ = client
        .post(format!("http://{addr}/v1/rustmesh/yield"))
        .json(&json!({ "enabled": true, "reason": "wan_split_test_yield" }))
        .send()
        .await
        .unwrap();
    let yielded_resp: Value = client
        .post(format!("http://{addr}/v1/rustmesh/plan/split"))
        .json(&json!({
            "model_size_gib": 14.0,
            "split_policy": "include_wan_pool"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(yielded_resp["ok"], json!(true));
    let yielded_stages = yielded_resp["plan"]["stages"].as_array().unwrap();
    assert_eq!(yielded_stages.len(), 2);
    assert!(yielded_stages.iter().all(|s| s["is_hub"] == json!(false)));

    lan_client.close();
    wan_client.close();
}

#[test]
fn command_builder_emits_wan_dsd_amortization_batch_ubatch_and_draft_max_6() {
    let _env_guard = crate::process_supervisor::ENV_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tmp_dir = std::env::temp_dir().join(format!(
        "rustmesh_wan_amort_cmd_test_{}_{}",
        std::process::id(),
        Uuid::new_v4().simple()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let fake_llama = tmp_dir.join(if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    });
    std::fs::write(&fake_llama, b"fake").unwrap();

    let target_gguf = tmp_dir.join("Test-Dense-30B-Q4_K_M.gguf");
    let draft_gguf = tmp_dir.join("Test-Dense-0.5B-Draft.gguf");
    let ledger_file = tmp_dir.join("spec_ledger.json");
    std::fs::write(&target_gguf, b"GGUF\x03\x00\x00\x00").unwrap();
    std::fs::write(&draft_gguf, b"GGUF\x03\x00\x00\x00").unwrap();

    std::env::set_var("RUSTMESH_LLAMA_SERVER_BIN", &fake_llama);
    std::env::set_var("RUSTMESH_SPEC_LEDGER_PATH", &ledger_file);

    // 1. Explicit draft + WAN amortization active:
    //    emits --batch-size 1024, --ubatch-size 256, --parallel 2, symmetric q8_0 KV,
    //    --spec-draft-n-max 6, and wan_dsd_amortization optimisation tag.
    let req = SpawnWorkerRequest {
        worker_id: "wan-dsd-test".into(),
        engine: "llama_server_rpc".into(),
        model: target_gguf.to_string_lossy().to_string(),
        served_model_alias: Some("test-dense-30b".into()),
        context_tokens: Some(8_192),
        parallel_slots: Some(2),
        chunked_prefill_tokens: Some(256),
        kv_cache_quant: Some("auto".into()),
        n_gpu_layers: Some(999),
        draft_model_path: Some(draft_gguf.to_string_lossy().to_string()),
        speculative_draft_max: None,
        rpc_peers: vec!["127.0.0.1:50054".into()],
        tensor_split: Some("16.0,18.0".into()),
        wan_amortize: Some(true),
        ..Default::default()
    };
    let built = RealProcessSupervisor::build_launch_command_with_free_vram(&req, 11_501, Some(20_480))
        .expect("wan amortized rpc launch spec");
    assert!(built.args.windows(2).any(|w| w == ["--batch-size", "1024"]));
    assert!(built.args.windows(2).any(|w| w == ["--ubatch-size", "256"]));
    assert!(built.args.windows(2).any(|w| w == ["--parallel", "2"]));
    assert!(built.args.windows(2).any(|w| w == ["--cache-type-k", "q8_0"]));
    assert!(built.args.windows(2).any(|w| w == ["--cache-type-v", "q8_0"]));
    assert!(built.args.iter().any(|a| a == "--model-draft"));
    assert!(built.args.windows(2).any(|w| w == ["--spec-draft-n-max", "6"]));
    assert!(built
        .applied_optimisations
        .iter()
        .any(|o| o == "wan_dsd_amortization=batch1024_ub256_slots2_kv_q8_0"));

    // 2. Sibling auto-discovery also activates on RPC splits when wan_amortize is enabled
    let sib_dir = tmp_dir.join("sib_auto");
    std::fs::create_dir_all(&sib_dir).unwrap();
    let sib_target = sib_dir.join("Muse-Model-30B-Q4_K_M.gguf");
    let sib_draft = sib_dir.join("dflash2-Muse-Model-30B.gguf");
    std::fs::write(&sib_target, b"GGUF\x03\x00\x00\x00").unwrap();
    std::fs::write(&sib_draft, b"GGUF\x03\x00\x00\x00").unwrap();
    let sib_req = SpawnWorkerRequest {
        worker_id: "wan-dsd-sib".into(),
        engine: "llama_server_rpc".into(),
        model: sib_target.to_string_lossy().to_string(),
        rpc_peers: vec!["127.0.0.1:50054".into()],
        wan_amortize: Some(true),
        ..Default::default()
    };
    let sib_built =
        RealProcessSupervisor::build_launch_command_with_free_vram(&sib_req, 11_502, Some(20_480))
            .expect("wan rpc sibling auto-draft launch spec");
    assert!(sib_built.args.iter().any(|a| a == "--model-draft"));
    assert!(sib_built.args.windows(2).any(|w| w == ["--batch-size", "1024"]));
    assert!(sib_built.args.windows(2).any(|w| w == ["--ubatch-size", "512"]));
    assert!(sib_built.args.windows(2).any(|w| w == ["--parallel", "4"]));
    assert!(sib_built.applied_optimisations.iter()
        .any(|o| o == "wan_dsd_amortization=batch1024_ub512_slots4_kv_q8_0"));

    // 3. Explicit wan_amortize = Some(false) preserves caller ubatch and omits WAN DSD tag
    let mut plain_req = req.clone();
    plain_req.wan_amortize = Some(false);
    plain_req.draft_model_path = None;
    let plain_built =
        RealProcessSupervisor::build_launch_command_with_free_vram(&plain_req, 11_503, Some(20_480))
            .expect("plain rpc launch spec");
    assert!(plain_built.args.windows(2).any(|w| w == ["--ubatch-size", "256"]));
    assert!(!plain_built
        .applied_optimisations
        .iter()
        .any(|o| o.starts_with("wan_dsd_amortization=")));

    // A profiled WAN request must preserve the slot budget, KV precision
    // and tensor order without adding an unbudgeted sibling drafter.
    let mut profiled = sib_req;
    profiled.split_workload = Some(rustmesh_core::wan_split_planner::SplitWorkload {
        parallel_slots: 1, kv_bits: 4, cooperative: true, ..Default::default()
    });
    profiled.parallel_slots = Some(1);
    profiled.kv_cache_quant = Some("q4_0".into());
    profiled.tensor_split = Some("7,12".into());
    let command = RealProcessSupervisor::build_launch_command_with_free_vram(
        &profiled, 11_502, Some(20_480),
    ).unwrap();
    for option in [["--parallel", "1"], ["--cache-type-k", "q4_0"], ["--cache-type-v", "q4_0"],
        ["--tensor-split", "7,12"], ["--split-mode", "layer"], ["-fit", "off"]] {
        assert!(command.args.windows(2).any(|pair| pair == option));
    }
    assert!(!command.args.iter().any(|arg| arg == "--model-draft"));

    std::env::remove_var("RUSTMESH_SPEC_LEDGER_PATH");
    std::env::remove_var("RUSTMESH_LLAMA_SERVER_BIN");
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
