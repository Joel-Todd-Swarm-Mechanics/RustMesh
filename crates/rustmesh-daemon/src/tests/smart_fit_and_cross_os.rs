use super::*;
use rustmesh_net::{MeshJoinTicket, MeshQuicPeerClient};

async fn spawn_multi_gpu_test_daemon() -> (SocketAddr, reqwest::Client, Arc<MeshQuicHub>) {
    let hub_id = MeshNodeIdentity::generate();
    let hub = Arc::new(
        MeshQuicHub::bind("127.0.0.1:0".parse().unwrap(), hub_id, "smart-fit-test-cluster")
            .unwrap(),
    );
    let gpu0 = synthesize_fallback_gpu_card(
        "Discrete Accelerator Card 0",
        16_384,
        2_048,
        14_336,
        13_500,
        46,
        35,
        5,
        4,
        16,
        false,
    );
    let mut gpu1 = synthesize_fallback_gpu_card(
        "Discrete Accelerator Card 1",
        12_288,
        1_024,
        11_264,
        10_200,
        44,
        28,
        3,
        4,
        8,
        false,
    );
    gpu1.index = 1;

    let tel = CachedWorkstationTelemetry {
        gpu_device_name: "Discrete Accelerator Card 0".to_string(),
        total_vram_mib: 28_672,
        used_vram_mib: 3_072,
        free_vram_mib: 25_600,
        wddm_safe_allocatable_mib: 23_700,
        local_gpus: vec![gpu0, gpu1],
        ..CachedWorkstationTelemetry::default()
    };
    let (_tx, rx) = watch::channel(tel);
    tokio::spawn(async move {
        let _keep = _tx;
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(16);
    let test_rt_dir = std::env::temp_dir().join(format!(
        "rustmesh_sf_rt_{}_{}",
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
        oob_config_path: test_rt_dir.join("rustmesh_sf_oob.json"),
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
async fn smart_fit_plan_defaults_to_local_hub_and_enforces_over_allocation_and_yield_guards() {
    let (addr, client, _hub) = spawn_multi_gpu_test_daemon().await;

    // 1. Omitted target_scope defaults strictly to `local_hub_only` ("This Machine (Primary Hub)")
    let fit_ok: Value = client
        .post(format!("http://{addr}/v1/rustmesh/smart-fit/plan"))
        .json(&json!({
            "model": "local-8b-q4_k_m.gguf",
            "model_size_gib": 5.2,
            "context_tokens": 16384
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fit_ok["ok"], json!(true));
    assert_eq!(fit_ok["target_scope"], json!("local_hub_only"));
    assert_eq!(fit_ok["where_label"], json!("This Machine (Primary Hub)"));
    assert_eq!(fit_ok["resolved_engine_id"], json!("llama_server"));
    assert!(fit_ok["blocking_error"].is_null());
    assert_eq!(fit_ok["target_devices"].as_array().unwrap().len(), 2);
    assert_eq!(fit_ok["mode_alternatives"].as_array().unwrap().len(), 4);

    // 2. Explicit `local_gpu` placement blocks unsafe VRAM over-allocation (> 23.14 GiB safe ceiling)
    let over_alloc: Value = client
        .post(format!("http://{addr}/v1/rustmesh/smart-fit/plan"))
        .json(&json!({
            "model": "local-48b-dense-q4_k_m.gguf",
            "model_size_gib": 28.0,
            "target_scope": "local_hub_only",
            "placement_mode": "local_gpu",
            "context_tokens": 16384
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(over_alloc["ok"], json!(false));
    assert!(over_alloc["blocking_error"]
        .as_str()
        .unwrap_or("")
        .contains("VRAM_OVER_ALLOCATION_BLOCK"));

    // 3. Yielding Primary Hub GPU blocks `local_hub_only` placement immediately
    let _ = client
        .post(format!("http://{addr}/v1/rustmesh/yield"))
        .json(&json!({ "enabled": true, "reason": "unit_test_training" }))
        .send()
        .await
        .unwrap();
    let yielded: Value = client
        .post(format!("http://{addr}/v1/rustmesh/smart-fit/plan"))
        .json(&json!({
            "model": "local-8b-q4_k_m.gguf",
            "model_size_gib": 5.2,
            "target_scope": "local_hub_only"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(yielded["ok"], json!(false));
    assert!(yielded["blocking_error"]
        .as_str()
        .unwrap_or("")
        .contains("HUB_GPU_YIELDED"));
}

#[tokio::test]
async fn smart_fit_plan_cooperative_mesh_filters_high_rtt_and_emits_rpc_first_multi_gpu_split() {
    let (addr, client, _hub) = spawn_multi_gpu_test_daemon().await;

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

    // Enroll Peer A: <15ms wired peer (`rtt_ms: 1.1`, `usable_vram_mib: 20_400`, RPC enabled)
    let wired_client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    let wired_node = EnrolledMeshNode {
        node_id: "rmnode-wired-linux".into(),
        hostname: "wired-gpu-box.local".into(),
        os_family: "linux".into(),
        arch: "x86_64".into(),
        accelerator_vendor: "nvidia".into(),
        gpu_model: "Discrete Server GPU 24GB".into(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 20_400,
        mem_bandwidth_gbps: 936.0,
        fp16_tflops: 82.0,
        interconnect: InterconnectTier::WiredLan2_5GbE,
        rtt_ms: 1.1,
        link_bandwidth_gbps: 2.5,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into(), "llama_server_rpc".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };
    let _ = wired_client
        .register_node(wired_node, Some(50052))
        .await
        .unwrap();

    // Enroll Peer B: >=15ms WAN peer (`rtt_ms: 28.5`, `usable_vram_mib: 16_000`, RPC enabled)
    let wan_client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    let wan_node = EnrolledMeshNode {
        node_id: "rmnode-wan-mac".into(),
        hostname: "remote-studio.local".into(),
        os_family: "macos".into(),
        arch: "aarch64".into(),
        accelerator_vendor: "apple".into(),
        gpu_model: "Unified Memory Accelerator 24GB".into(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 16_000,
        mem_bandwidth_gbps: 400.0,
        fp16_tflops: 28.0,
        interconnect: InterconnectTier::WifiOrWanOverlay,
        rtt_ms: 28.5,
        link_bandwidth_gbps: 0.5,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 75,
        last_seen_epoch_s: now_epoch_s(),
    };
    let _ = wan_client
        .register_node(wan_node, Some(50053))
        .await
        .unwrap();

    // Cooperative mesh must include ONLY `rmnode-wired-linux` (<15ms) and exclude `rmnode-wan-mac` (>=15ms),
    // emitting RPC-first `[RPC0, Hub_GPU0, Hub_GPU1]` proportional weights!
    let mesh_plan: Value = client
        .post(format!("http://{addr}/v1/rustmesh/smart-fit/plan"))
        .json(&json!({
            "model": "local-50b-q4_k_m.gguf",
            "model_size_gib": 31.0,
            "target_scope": "cooperative_mesh",
            "context_tokens": 16384
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mesh_plan["ok"], json!(true));
    assert_eq!(mesh_plan["resolved_engine_id"], json!("llama_server_rpc"));
    assert_eq!(mesh_plan["eligible_rpc_peers"].as_array().unwrap().len(), 1);
    assert_eq!(
        mesh_plan["eligible_rpc_peers"][0]["node_id"],
        json!("rmnode-wired-linux")
    );
    assert_eq!(mesh_plan["excluded_rpc_peers"].as_array().unwrap().len(), 1);
    assert_eq!(
        mesh_plan["excluded_rpc_peers"][0]["node_id"],
        json!("rmnode-wan-mac")
    );
    assert_eq!(
        mesh_plan["excluded_rpc_peers"][0]["reason_code"],
        json!("rtt_over_15ms")
    );
    assert_eq!(mesh_plan["rpc_first_tensor_split"], json!("18.8,11.8,8.6"));
    let slots: Vec<&str> = mesh_plan["target_devices"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|d| d["slot"].as_str())
        .collect();
    assert_eq!(slots, vec!["RPC0", "Hub_GPU0", "Hub_GPU1"]);

    // Remote whole-model serve on the 28.5ms macOS peer succeeds when fitting its 15.63 GiB ceiling
    // and fails strict over-allocation when exceeding it.
    let remote_fit: Value = client
        .post(format!("http://{addr}/v1/rustmesh/smart-fit/plan"))
        .json(&json!({
            "model": "local-14b-q4_k_m.gguf",
            "model_size_gib": 8.5,
            "target_scope": "remote_peer",
            "peer_node_id": "rmnode-wan-mac",
            "context_tokens": 16384
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(remote_fit["ok"], json!(true));
    assert_eq!(
        remote_fit["resolved_engine_id"],
        json!("quic_peer_llama_server")
    );
    let mac_guard = remote_fit["vram_guard_label"]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();
    assert!(
        mac_guard.contains("metal") || mac_guard.contains("uma") || mac_guard.contains("unified"),
        "unexpected macOS guard label: {mac_guard}"
    );

    let remote_over: Value = client
        .post(format!("http://{addr}/v1/rustmesh/smart-fit/plan"))
        .json(&json!({
            "model": "local-32b-q4_k_m.gguf",
            "model_size_gib": 20.0,
            "target_scope": "remote_peer",
            "peer_node_id": "rmnode-wan-mac"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(remote_over["ok"], json!(false));
    assert!(remote_over["blocking_error"]
        .as_str()
        .unwrap_or("")
        .contains("VRAM_OVER_ALLOCATION_BLOCK"));

    // Verify `/v1/rustmesh/hardware/matrix` multi-GPU per-card fields + dynamic host RAM
    let hw_mat: Value = client
        .get(format!("http://{addr}/v1/rustmesh/hardware/matrix"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hw_mat["ok"], json!(true));
    assert!(hw_mat["host_ram_mib"].as_u64().unwrap_or(0) > 0);
    assert_eq!(hw_mat["active_hub_gpus"].as_array().unwrap().len(), 2);
    assert_eq!(hw_mat["active_peer_gpus"].as_array().unwrap().len(), 2);

    // Verify `/v1/rustmesh/compute-state` cross-OS guard fields
    let cs: Value = client
        .get(format!("http://{addr}/v1/rustmesh/compute-state"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cs["os_family"], json!(std::env::consts::OS));
    assert!(cs["vram_guard_label"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(cs["zero_orphan_process_guard"].is_boolean());
    assert_eq!(
        cs["peer_stale_threshold_secs"],
        json!(rustmesh_core::PEER_HEARTBEAT_STALE_SECS)
    );

    wired_client.close();
    wan_client.close();
}

#[tokio::test]
async fn unix_pair_join_script_prepends_local_bin_path_and_passes_install_autostart() {
    let (addr, client) = spawn_test_daemon().await;
    let pair: Value = client
        .post(format!("http://{addr}/v1/rustmesh/mesh/pair-code"))
        .json(&json!({
            "target_os": "linux",
            "install_autostart": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let code = pair["code"].as_str().unwrap();
    let sh = client
        .get(format!("http://{addr}/join/{code}.sh"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sh.contains("export PATH=\"$HOME/.local/bin:$PATH\""));
    assert!(sh.contains("/Applications/Tailscale.app/Contents/MacOS"));
    assert!(sh.contains("/v1/rustmesh/releases/${RM_OS}/${RM_ARCH}/rustmesh-node"));
    assert!(sh.contains("xattr -dr com.apple.quarantine"));
    assert!(sh.contains("codesign --force --sign -"));
    assert!(sh.contains("--install-autostart"));
}

#[test]
fn macos_uma_16gb_m4_telemetry_runtime_dir_and_python_discovery_avoid_double_subtraction() {
    let m4_card = rustmesh_hw::GpuDeviceTelemetry {
        index: 0,
        name: "Apple M4".to_string(),
        vendor: "apple".to_string(),
        architecture: "apple_silicon_uma".to_string(),
        total_vram_mib: 16_384,
        used_vram_mib: 3_200,
        free_vram_mib: 12_288,
        wddm_safe_mib: 9_088,
        temperature_c: 44,
        power_draw_w: 18,
        power_limit_w: 0,
        utilization_gpu_pct: 12,
        utilization_mem_pct: 19,
        pcie_gen: 0,
        pcie_width: 0,
        driver_version: String::new(),
        thermal_throttling: false,
    };
    let tel = crate::build_apple_uma_workstation_telemetry(
        vec![m4_card],
        1_024,
        85,
        1_700_000_000_000,
        vec!["local-model".to_string()],
        Vec::new(),
    )
    .expect("Apple UMA telemetry must build");
    assert_eq!(tel.total_vram_mib, 16_384);
    assert_eq!(tel.used_vram_mib, 3_200, "must never fabricate 25% fake used_mib");
    assert_eq!(tel.free_vram_mib, 12_288);
    assert_eq!(
        tel.wddm_safe_allocatable_mib, 9_088,
        "must preserve g.wddm_safe_mib without double-subtracting used_mib"
    );
    assert_eq!(tel.gpu_temp_c, 44);
    assert_eq!(tel.gpu_util_pct, 12);
    assert_eq!(tel.gpu_power_w, 18);
    assert_eq!(tel.telemetry_source, "apple_metal_uma");

    // macOS runtime_dir_path precedes Homebrew XDG_DATA_HOME while honoring RUSTMESH_RUNTIME_DIR first
    let mac_rt = crate::resolve_runtime_dir_for_env(
        true,
        None,
        None,
        Some("/opt/homebrew/share"),
        Some("/var/tmp/mac_acct"),
    );
    assert_eq!(
        mac_rt,
        PathBuf::from("/var/tmp/mac_acct")
            .join("Library")
            .join("Application Support")
            .join("RustMesh")
            .join("runtime")
    );
    let override_rt = crate::resolve_runtime_dir_for_env(
        true,
        Some("/var/tmp/custom_rt"),
        None,
        Some("/opt/homebrew/share"),
        Some("/var/tmp/mac_acct"),
    );
    assert_eq!(override_rt, PathBuf::from("/var/tmp/custom_rt"));

    // $HOME/Library/Python/*/bin user script discovery (sorted newest-first)
    let fake_home = std::env::temp_dir().join(format!(
        "rm_mac_py_test_{}_{}",
        std::process::id(),
        Uuid::new_v4().simple()
    ));
    let py311 = fake_home.join("Library").join("Python").join("3.11").join("bin");
    let py312 = fake_home.join("Library").join("Python").join("3.12").join("bin");
    std::fs::create_dir_all(&py311).unwrap();
    std::fs::create_dir_all(&py312).unwrap();
    let bins = process_supervisor::macos_user_python_bin_dirs(&fake_home);
    assert_eq!(bins, vec![py312, py311]);
    let _ = std::fs::remove_dir_all(&fake_home);
}

#[test]
fn bsd_active_listener_probe_strata_low_vram_clamp_and_cpu_poll_suppression_work() {
    // Active wildcard 0.0.0.0 listener must be detected as unavailable on 127.0.0.1
    let wildcard = std::net::TcpListener::bind("0.0.0.0:0").unwrap();
    let busy_port = wildcard.local_addr().unwrap().port();
    assert!(
        !process_supervisor::is_loopback_port_available(busy_port),
        "active 0.0.0.0 listener must block loopback port reuse"
    );
    let sup = RealProcessSupervisor::new();
    assert!(sup.allocate_loopback_port(Some(busy_port)).is_err());
    drop(wildcard);

    // Strata default expert VRAM budget clamps on 8-16 GB Macs (< 10_240 MiB free)
    assert_eq!(
        process_supervisor::compute_strata_default_expert_budget_mib(None, 8_704),
        7_168
    );
    assert_eq!(
        process_supervisor::compute_strata_default_expert_budget_mib(None, 2_048),
        1_024
    );
    assert_eq!(
        process_supervisor::compute_strata_default_expert_budget_mib(None, 20_480),
        8_192
    );
    assert_eq!(
        process_supervisor::compute_strata_default_expert_budget_mib(Some(4_096), 8_704),
        4_096
    );

    // `--poll 100` suppressed on macOS and on PLE-only static tensor overrides
    let ple_only = SpawnWorkerRequest {
        tensor_overrides: vec!["per_layer_token_embd\\.weight=CPU".into()],
        ..Default::default()
    };
    assert!(!process_supervisor::should_emit_cpu_busy_poll(false, true, &ple_only));
    let cpu_moe_req = SpawnWorkerRequest {
        cpu_moe: Some(true),
        ..Default::default()
    };
    assert!(process_supervisor::should_emit_cpu_busy_poll(false, true, &cpu_moe_req));
    assert!(!process_supervisor::should_emit_cpu_busy_poll(true, true, &cpu_moe_req));
    assert!(!process_supervisor::should_emit_cpu_busy_poll(false, false, &cpu_moe_req));
}

#[tokio::test]
async fn hub_static_release_binary_route_enforces_allowlist_and_resolves_staged_binaries() {
    let (addr, client, _hub) =
        spawn_test_daemon_opts("http://127.0.0.1:1/v1".to_string(), Some("strict-rbac-key".into()))
            .await;

    // Disallowed OS or arch fails closed (400) even without auth header (public bootstrap route)
    let bad_os = client
        .get(format!("http://{addr}/v1/rustmesh/releases/freebsd/aarch64/rustmesh-node"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_os.status(), StatusCode::BAD_REQUEST);

    let bad_arch = client
        .get(format!("http://{addr}/v1/rustmesh/releases/macos/mips64/rustmesh-node"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_arch.status(), StatusCode::BAD_REQUEST);

    // Staged directory helper resolves macos/aarch64 and rejects path traversal tokens
    let tmp_rel = std::env::temp_dir().join(format!(
        "rm_rel_test_{}_{}",
        std::process::id(),
        Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&tmp_rel).unwrap();
    let staged = tmp_rel.join("rustmesh-node-macos-aarch64");
    std::fs::write(&staged, b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01mock-macho").unwrap();
    assert_eq!(
        crate::routes_mesh::resolve_hub_cached_release_binary_in_dirs(
            "macos",
            "aarch64",
            "rustmesh-node",
            std::slice::from_ref(&tmp_rel),
        ),
        Some(staged)
    );
    assert!(
        crate::routes_mesh::resolve_hub_cached_release_binary_in_dirs(
            "../macos",
            "aarch64",
            "rustmesh-node",
            std::slice::from_ref(&tmp_rel),
        )
        .is_none()
    );
    let _ = std::fs::remove_dir_all(&tmp_rel);
}
