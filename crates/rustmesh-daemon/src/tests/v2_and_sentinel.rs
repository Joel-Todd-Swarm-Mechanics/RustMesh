use super::*;
use crate::*;

#[test]
fn rpc_device_enumeration_preserves_observed_indices_and_rejects_bad_memory() {
    let endpoints = vec!["loopback-a:1".to_string(), "loopback-b:2".to_string()];
    let rows = "Available devices:\nRPC0: loopback-a:1 (24000 MiB, 22000 MiB free)\nRPC1: loopback-a:1 (12000 MiB, 10000 MiB free)\nRPC2: loopback-b:2 (8000 MiB, 6000 MiB free)\nCUDA0: local-card (24000 MiB, 21000 MiB free)";
    let parsed = crate::routes_mesh::parse_rpc_device_list(rows, &endpoints).unwrap();
    assert_eq!(parsed.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["RPC0", "RPC1", "RPC2", "CUDA0"]);
    assert_eq!(parsed[1].description, endpoints[0]);
    assert_eq!(parsed[2].free_mib, 6000);
    for malformed in [
        rows.replace("8000 MiB, 6000", "8000 MiB, 9000"),
        rows.replace("RPC2:", "RPC0:"),
        rows.replace("loopback-b:2", "unexpected:3"),
        rows.replace("Available devices:", ""),
        rows.replace("RPC1: loopback-a:1 (12000 MiB, 10000 MiB free)", "RPC1: malformed"),
    ] {
        assert!(crate::routes_mesh::parse_rpc_device_list(&malformed, &endpoints).is_err());
    }
}

#[test]
fn jit_candidates_keep_exact_dotted_names_without_substring_ranking() {
    let name = format!("{}.primary.v1.gguf", Uuid::new_v4().simple());
    let stem = name.trim_end_matches(".gguf");
    let files = vec![(name.clone(), std::path::PathBuf::from(&name), 2048)];
    assert_eq!(v2_features::jit_candidates(files.clone(), stem).len(), 1);
    assert!(v2_features::jit_candidates(files, "primary").is_empty());
    let work = v2_features::chat_split_workload(8192, 2048, ProjectPriorityTier::Tier2BackgroundBatch).unwrap();
    let req = v2_features::chat_worker_request(&name, std::path::Path::new(&name), stem, &work);
    assert_ne!(req.skip_spec_micro_gate, Some(true));
    assert!(work.context_tokens / work.parallel_slots >= 10240);
}

#[tokio::test]
async fn v200_yield_sticky_kv_catalog_betelgeuse_disaggregated_and_pull_validation_work() {
    let (addr, client) = spawn_test_daemon().await;

    // 1. Yield Local GPU toggle ON -> OFF
    let y_on: Value = client
        .post(format!("http://{addr}/v1/rustmesh/yield"))
        .json(&json!({"enabled": true, "reason": "local_ml_training"}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(y_on["ok"], json!(true));
    assert_eq!(y_on["yield_local_gpu"]["enabled"], json!(true));

    let y_off: Value = client
        .post(format!("http://{addr}/v1/rustmesh/yield"))
        .json(&json!({"enabled": false}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(y_off["yield_local_gpu"]["enabled"], json!(false));

    // 2. Dynamic Model Hub Catalog (populated from local models or optional external JSON catalog; zero hardcoded defaults)
    let cat: Value = client
        .get(format!("http://{addr}/v1/rustmesh/models/catalog"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(cat["ok"], json!(true));
    assert!(cat["catalog"].is_array());

    // 3. Pull SSRF & path-traversal fail-closed protection
    let bad_url = client
        .post(format!("http://{addr}/v1/rustmesh/models/pull"))
        .json(&json!({"file_name": "evil.gguf", "url": "http://169.254.169.254/latest/meta-data"}))
        .send().await.unwrap();
    assert_eq!(bad_url.status(), StatusCode::BAD_REQUEST);

    // 4. Betelgeuse BasinKV 512K planner
    let bp: Value = client
        .post(format!("http://{addr}/v1/rustmesh/betelgeuse/plan"))
        .json(&json!({"model_name": "Qwen4-35B-A3B-UD-IQ4_XS.gguf", "usable_vram_mib": 22000, "target_context_tokens": 524288}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(bp["ok"], json!(true));
    assert_eq!(bp["betelgeuse_plan"]["basinkv_enabled"], json!(true));
    assert_eq!(bp["betelgeuse_plan"]["dflash2_enabled"], json!(true));

    // 5. Sticky KV slots & Disaggregated Prefill-Decode plan & Benchmark last
    let kv: Value = client
        .get(format!("http://{addr}/v1/rustmesh/kv/slots"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(kv["ok"], json!(true));

    let dis: Value = client
        .post(format!("http://{addr}/v1/rustmesh/disaggregated/plan"))
        .json(&json!({"prompt_tokens": 32768}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(dis["ok"], json!(true));
    assert_eq!(dis["disaggregated_plan"]["feasible"], json!(true));

    let eps: Value = client
        .get(format!("http://{addr}/v1/rustmesh/endpoints"))
        .send().await.unwrap().json().await.unwrap();
    assert!(eps["total_endpoints"].as_u64().unwrap() >= 57);

    // 6. v2.2.0 Hardware Support Matrix & Model Fit Recommendations (RTX 5090, 3070 Mobile, AMD RX 9070 XT & Strix Halo)
    let mat: Value = client
        .get(format!("http://{addr}/v1/rustmesh/hardware/matrix"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(mat["ok"], json!(true));
    assert!(mat["supported_hardware_matrix"].as_array().unwrap().len() >= 8);

    let rec5090: Value = client
        .get(format!("http://{addr}/v1/rustmesh/models/recommend?gpu=RTX+5090&vram_mib=31000&ram_mib=65536"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(rec5090["tuning_pack"]["supports_native_nvfp4"], json!(true));
    assert!(rec5090["recommended_models_count"].as_u64().unwrap() >= 6);

    let rec3070m: Value = client
        .get(format!("http://{addr}/v1/rustmesh/models/recommend?gpu=RTX+3070+Laptop+GPU&vram_mib=6400&ram_mib=32768&os=windows"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(rec3070m["tuning_pack"]["is_mobile_or_tgp_constrained"], json!(true));
    assert_eq!(rec3070m["tuning_pack"]["recommended_kv_quant"], json!("q4_0"));
    assert_eq!(rec3070m["tuning_pack"]["max_safe_vram_pct"], json!(78));

    let rec_amd: Value = client
        .get(format!("http://{addr}/v1/rustmesh/models/recommend?gpu=AMD+Radeon+8060S+Strix+Halo&vram_mib=98304&ram_mib=131072&os=linux"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(rec_amd["tuning_pack"]["supports_unified_memory_zero_copy"], json!(true));
    assert_eq!(rec_amd["tuning_pack"]["env_vars"]["ROCBLAS_USE_HIPBLASLT"], json!("1"));
    assert_eq!(rec_amd["tuning_pack"]["env_vars"]["GGML_HIP_UMA"], json!("1"));
}

#[tokio::test]
async fn v240_full_studio_gui_contract_proactive_operator_and_1000_scenario_chaos_gauntlet_work() {
    let (addr, client) = spawn_test_daemon().await;

    // 1. Verify EVERY single GET endpoint polled by RustMesh Studio returns HTTP 200 OK
    for path in [
        "/v1/rustmesh/compute-state",
        "/v1/rustmesh/diagnostics",
        "/v1/rustmesh/mesh/peers",
        "/v1/rustmesh/workers",
        "/v1/rustmesh/engines",
        "/v1/rustmesh/mesh/ticket",
        "/v1/rustmesh/patrol/state",
        "/v1/rustmesh/peers/inventory",
        "/v1/rustmesh/models/catalog",
        "/v1/rustmesh/models/pulls",
        "/v1/rustmesh/models/local",
        "/v1/models",
        "/v1/rustmesh/operator/config",
        "/v1/rustmesh/operator/notifications",
        "/v1/rustmesh/benchmark/last",
        "/v1/rustmesh/kv/slots",
        "/v1/rustmesh/hardware/matrix",
    ] {
        let r = client.get(format!("http://{addr}{path}")).send().await.unwrap();
        assert_eq!(r.status(), StatusCode::OK, "Studio GET route failed: {path}");
    }

    // 2. Verify Studio POST button endpoints (Sweep Idle Workers, Patrol Run, Betelgeuse Plan, Yield)
    for (path, body) in [
        ("/v1/rustmesh/workers/retire-idle", json!({})),
        ("/v1/rustmesh/patrol/run", json!({})),
        ("/v1/rustmesh/betelgeuse/plan", json!({"model_name": "Qwen4-35B-A3B-UD-IQ4_XS.gguf", "model_weight_gb": 20.5, "usable_vram_mib": 22000, "target_context_tokens": 524288, "dflash2_available": true})),
        ("/v1/rustmesh/yield", json!({"enabled": true, "reason": "gui_contract_test"})),
        ("/v1/rustmesh/yield", json!({"enabled": false, "reason": "gui_contract_reset"})),
    ] {
        let r = client.post(format!("http://{addr}{path}")).json(&body).send().await.unwrap();
        assert_eq!(r.status(), StatusCode::OK, "Studio POST route failed: {path}");
    }

    // 3. Live Autonomous Fleet Operator threshold update
    let cfg: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/config"))
        .json(&json!({
            "patrol_interval_secs": 12,
            "thermal_warn_c": 82,
            "thermal_auto_yield_c": 85,
            "thermal_resume_c": 75,
            "thermal_critical_c": 89,
            "disk_low_gb": 25.0,
            "mesh_advisor_enabled": true,
            "mesh_advisor_model": "gemma-4-e4b"
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(cfg["ok"], json!(true));
    assert_eq!(cfg["thresholds"]["patrol_interval_secs"], json!(12));
    assert_eq!(cfg["thresholds"]["mesh_advisor_model"], json!("gemma-4-e4b"));

    // 4. Live 1,000-scenario Chaos Gauntlet verification via HTTP API
    let chaos: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/chaos-gauntlet"))
        .json(&json!({"scenarios": 1000}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(chaos["ok"], json!(true));
    assert_eq!(chaos["report"]["scenarios_executed"], json!(1000));
    assert_eq!(chaos["report"]["unsafe_co_tenant_violations"], json!(0));
    assert!(chaos["report"]["detection_accuracy_pct"].as_f64().unwrap() >= 99.5);
    assert!(chaos["report"]["escalations_raised"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn v310_orbital_sentinel_dropout_and_stall_llm_fixer_end_to_end() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Real Axum mock local LLM endpoint verifying fast non-thinking JSON fixer contract
    let llm_calls = Arc::new(AtomicUsize::new(0));
    let llm_calls_srv = Arc::clone(&llm_calls);
    let llm_app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let calls = Arc::clone(&llm_calls_srv);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                assert_eq!(body["chat_template_kwargs"]["enable_thinking"], json!(false));
                assert_eq!(body["reasoning_effort"], json!("none"));
                let user_txt = body
                    .pointer("/messages/1/content")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let content = if user_txt.contains("peer_offline") || user_txt.contains("endpoint_dropped_out") {
                    r#"{"action":"none","diagnosis":"Peer dropped encrypted QUIC heartbeat on home LAN.","recovery_step":"Check power/sleep state or Ethernet cable."}"#
                } else {
                    r#"{"action":"heal_loopback_rpc","diagnosis":"Peer VRAM contribution stalled at 0 MiB.","recovery_step":"Restart loopback rpc-server over QUIC."}"#
                };
                Json(json!({
                    "id": "chatcmpl-fixer-e2e",
                    "model": "qwen4-4b-operator",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 48, "completion_tokens": 24}
                }))
            }
        }),
    );
    let llm_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llm_addr = llm_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(llm_listener, llm_app).await;
    });

    // 2. Boot real DaemonState with a warm small model ready for the Orbital Sentinel LLM Fixer
    let hub = Arc::new(
        MeshQuicHub::bind(
            "127.0.0.1:0".parse().unwrap(),
            MeshNodeIdentity::generate(),
            "orbital-e2e-test",
        )
        .unwrap(),
    );
    let init_tel = CachedWorkstationTelemetry {
        warm_residents: vec!["qwen4-4b-operator".to_string()],
        ..Default::default()
    };
    let (_tx, rx) = watch::channel(init_tel);
    tokio::spawn(async move {
        let _keep = _tx;
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    let patrol_arc = Arc::new(Mutex::new(SystemOwnerPatrolEngine::new()));
    let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(16);
    let state = DaemonState {
        engine: Arc::new(Mutex::new(RustMeshFrontierEngine::new())),
        patrol: Arc::clone(&patrol_arc),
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
        oob_config_path: std::env::temp_dir().join("rustmesh_test_oob.json"),
        patrol_run_lock: Arc::new(tokio::sync::Mutex::new(())),
        persist_lock: Arc::new(tokio::sync::Mutex::new(())),
        runtime_telemetry: runtime_telemetry::RuntimeTelemetry::new(),
        engine_bootstrap: Arc::new(Mutex::new(EngineBootstrapStatus::default())),
        security: rbac_and_audit::EnterpriseSecurityManager::new(
            &std::env::temp_dir().join(format!("rm_t_v2_{}", Uuid::new_v4().simple())),
            None,
        ),
        alert_webhook: trace_and_webhooks::AlertWebhookSink::new(
            &std::env::temp_dir().join(format!("rm_t_v2_wh_{}", Uuid::new_v4().simple())),
        ),
        http_client: reqwest::Client::new(),
        configured_http_bind: "127.0.0.1:11435".to_string(),
        upstream_openai_base: format!("http://{llm_addr}/v1"),
        api_key: None,
        started_at: Instant::now(),
    };
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = reqwest::Client::new();
    // Verify optional AI Fixer LLM defaults OFF, then explicitly opt in for this E2E test.
    let init_cfg: Value = client
        .get(format!("http://{addr}/v1/rustmesh/operator/config"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(init_cfg["thresholds"]["mesh_advisor_enabled"], json!(false));
    let opt_in: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/config"))
        .json(&json!({ "mesh_advisor_enabled": true, "mesh_advisor_model": "qwen4-4b-operator", "fixer_trace_capture_enabled": true }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(opt_in["ok"], json!(true));

    // 3. Enroll real encrypted QUIC peer
    let mk_peer_node = |usable_vram: u64| EnrolledMeshNode {
        node_id: "peer-e2e-3090".to_string(),
        hostname: "PEER-3090-E2E".to_string(),
        os_family: "linux".to_string(),
        arch: "x86_64".to_string(),
        accelerator_vendor: "nvidia".to_string(),
        gpu_model: "NVIDIA GeForce RTX 3090".to_string(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: usable_vram,
        mem_bandwidth_gbps: 936.2,
        fp16_tflops: 125.0,
        interconnect: InterconnectTier::WiredLan1GbE,
        rtt_ms: 0.4,
        link_bandwidth_gbps: 1.0,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };

    let tkt = hub.issue_join_ticket(None, 300);
    let peer1 = MeshQuicPeerClient::connect_with_ticket(&tkt).await.unwrap();
    peer1.spawn_full_peer_responder(None, Arc::new(Mutex::new(None)), None);
    peer1
        .register_node_full(mk_peer_node(20_000), None, None, 40, 50, 5)
        .await
        .unwrap();

    // Initial patrol learns the contributing peer with 0 alerts
    let r_init: Value = client
        .post(format!("http://{addr}/v1/rustmesh/patrol/run"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(r_init["ok"], json!(true));
    assert_eq!(r_init["patrol"]["open_notification_count"], json!(0));

    // 4. Simulate sudden endpoint dropout (>=45s): close QUIC peer + backdate last_seen_epoch_s by 120s
    peer1.close();
    tokio::time::sleep(Duration::from_millis(80)).await;
    {
        let mut p = patrol_arc.lock().unwrap();
        if let Some(kp) = p.known_peers.get_mut("peer-e2e-3090") {
            kp.last_seen_epoch_s = kp.last_seen_epoch_s.saturating_sub(120);
        }
    }
    let r_drop: Value = client
        .post(format!("http://{addr}/v1/rustmesh/patrol/run"))
        .send().await.unwrap().json().await.unwrap();
    assert!(llm_calls.load(Ordering::SeqCst) >= 1, "LLM fixer must be called on dropout");
    assert_eq!(r_drop["patrol"]["open_notification_count"], json!(1));
    assert_eq!(r_drop["patrol"]["dropped_out_peers"].as_array().unwrap().len(), 1);
    let notif = &r_drop["patrol"]["notifications"][0];
    assert_eq!(notif["category"], json!("endpoint_dropout"));
    assert!(notif["root_cause"].as_str().unwrap().contains("QUIC heartbeat"));
    let chains = r_drop["patrol"]["recent_goal_chains"].as_array().unwrap();
    let drop_chain = chains
        .iter()
        .find(|c| c["goal_name"] == "RECOVER_DROPPED_OR_STALLED_ENDPOINT")
        .expect("dropout goal chain must exist");
    assert_eq!(drop_chain["steps"][0]["status"], json!("VERIFIED"));

    // 5. Peer reconnects but with 0 MiB usable VRAM (stalled contribution!) -> LLM fixer executes HealLoopbackRpc over QUIC
    let peer2 = MeshQuicPeerClient::connect_with_ticket(&tkt).await.unwrap();
    peer2.spawn_full_peer_responder(None, Arc::new(Mutex::new(None)), None);
    peer2
        .register_node_full(mk_peer_node(0), None, None, 41, 45, 0)
        .await
        .unwrap();
    {
        let mut p = patrol_arc.lock().unwrap();
        p.last_advisor_epoch_by_node.remove("peer-e2e-3090");
    }
    let r_stall: Value = client
        .post(format!("http://{addr}/v1/rustmesh/patrol/run"))
        .send().await.unwrap().json().await.unwrap();
    assert!(llm_calls.load(Ordering::SeqCst) >= 2, "LLM fixer must run again on 0-VRAM stall");
    let adv_status = r_stall["patrol"]["advisor"]["last_status"].as_str().unwrap();
    assert!(
        adv_status.contains("heal_loopback_rpc"),
        "Expected LLM fixer to attempt heal_loopback_rpc over QUIC, got: {adv_status}"
    );

    // 6. Peer recovers full 20,000 MiB VRAM -> auto-resolves dropout/stall alerts & logs RECOVERED_ENDPOINT_ONLINE
    {
        let mut p = patrol_arc.lock().unwrap();
        if let Some(kp) = p.known_peers.get_mut("peer-e2e-3090") {
            kp.dropped_out = true;
        }
    }
    peer2
        .register_node_full(mk_peer_node(20_000), None, None, 41, 55, 10)
        .await
        .unwrap();
    let r_rec: Value = client
        .post(format!("http://{addr}/v1/rustmesh/patrol/run"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(r_rec["patrol"]["open_notification_count"], json!(0));
    assert_eq!(r_rec["patrol"]["dropped_out_peers"].as_array().unwrap().len(), 0);
    assert!(r_rec["patrol"]["recent_goal_chains"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["goal_name"] == "RECOVERED_ENDPOINT_ONLINE"));

    // 7. Forget known peer endpoint works cleanly
    let f_resp: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/known-peers/forget"))
        .json(&json!({"node_id": "peer-e2e-3090"}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(f_resp["ok"], json!(true));
    assert_eq!(f_resp["removed"], json!(true));

    peer2.close();
}

#[tokio::test]
async fn v320_strata_cleanroom_swallowed_thinking_rescue_modelscope_and_connect_e2e() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Mock Qwen4 upstream that swallows its response after `</think>` on turn 1,
    //    then emits clean continuation on turn 2!
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);
    let mock_qwen4 = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let h = Arc::clone(&hits_srv);
            async move {
                let n = h.fetch_add(1, Ordering::SeqCst);
                let think_off = !body
                    .pointer("/chat_template_kwargs/enable_thinking")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let content = if think_off {
                    "42 (rescued via continuation)"
                } else if n == 0 {
                    "<think>Computing 6 * 7 = 42.\nFinal answer: 42</think>\n   "
                } else {
                    "<think>Anthropic check.\nResult: RustMesh active.</think>"
                };
                Json(json!({
                    "id": format!("chatcmpl-qwen4-{n}"),
                    "model": "qwen4-35b-a3b",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": { "role": "assistant", "content": content }
                    }],
                    "usage": { "prompt_tokens": 32, "completion_tokens": 24 }
                }))
            }
        }),
    );
    let up_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, mock_qwen4).await;
    });

    let (addr, client, _hub) =
        spawn_test_daemon_with_upstream(format!("http://{up_addr}/v1")).await;

    // 2. OpenAI `/v1/chat/completions`: swallowed Qwen4 output MUST NEVER return empty!
    let r_oai = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "What is 6*7?"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_oai.status(), StatusCode::OK);
    let rescue_hdr = r_oai
        .headers()
        .get("x-rustmesh-thinking-rescue")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert!(rescue_hdr == "rescued" || rescue_hdr == "continuation", "got '{rescue_hdr}'");
    let v_oai: Value = r_oai.json().await.unwrap();
    let ans = v_oai["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!ans.trim().is_empty(), "Swallowed Qwen4 content must be rescued!");
    assert!(ans.contains("42"), "Expected rescued answer containing 42, got: {ans}");

    // 3. Anthropic `/v1/messages` with `thinking: enabled`: preserves thinking block + non-empty text block!
    let r_anth = client
        .post(format!("http://{addr}/v1/messages"))
        .json(&json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 256,
            "thinking": { "type": "enabled", "budget_tokens": 1024 },
            "messages": [{"role": "user", "content": "Status?"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_anth.status(), StatusCode::OK);
    let v_anth: Value = r_anth.json().await.unwrap();
    let blocks = v_anth["content"].as_array().unwrap();
    assert!(blocks.iter().any(|b| b["type"] == "thinking"));
    assert!(blocks.iter().any(|b| b["type"] == "text" && !b["text"].as_str().unwrap_or("").trim().is_empty()));

    // 4. `POST /v1/rustmesh/strata/plan` returns parallel hot-expert GPU+RAM + DFlash2/MTP plan
    let sp: Value = client
        .post(format!("http://{addr}/v1/rustmesh/strata/plan"))
        .json(&json!({
            "model_name": "Qwen4-35B-A3B",
            "model_weight_gb": 20.5,
            "gpu_model": "NVIDIA GeForce RTX 3060",
            "usable_vram_mib": 10800,
            "host_ram_mib": 32768,
            "gpu_mem_bandwidth_gbps": 360.0,
            "coding_or_json_workload": true
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(sp["ok"], json!(true));
    assert_eq!(sp["strata_plan"]["strata_engine_version"], json!("v0.2.36"));
    assert_eq!(sp["strata_plan"]["parallel_cpu_gpu_overlap"], json!(true));
    assert_eq!(sp["strata_plan"]["drafting_cli_flag"], json!("dflash2"));

    // 4b. `POST /v1/rustmesh/workers/spec-gate` & `GET /v1/rustmesh/workers/spec-gate`
    let sg_neg: Value = client
        .post(format!("http://{addr}/v1/rustmesh/workers/spec-gate"))
        .json(&json!({
            "action": "evaluate_ab",
            "persist": false,
            "gpu_model": "Intel Arc Pro B60",
            "os_family": "linux",
            "engine_build": 13525,
            "model": "test-moe-35b.gguf",
            "spec_descriptor": "draft:dflash2.gguf",
            "plain_tok_s": 4.62,
            "spec_tok_s": 3.77,
            "plain_output": "token_stream_exact",
            "spec_output": "token_stream_exact"
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(sg_neg["ok"], json!(true));
    assert_eq!(sg_neg["verdict"]["admitted"], json!(false));

    let sg_get: Value = client
        .get(format!("http://{addr}/v1/rustmesh/workers/spec-gate"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(sg_get["ok"], json!(true));

    // 5. `GET /v1/rustmesh/connect` returns Codex, OpenCode & Cursor recipes
    let conn: Value = client
        .get(format!("http://{addr}/v1/rustmesh/connect"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(conn["ok"], json!(true));
    let recipes = conn["recipes"].as_array().unwrap();
    assert_eq!(recipes.len(), 3);
    assert!(recipes.iter().all(|r| r["tool_id"] != "claude-code"));

    // 6. ModelScope SSRF guard still blocks evil/metadata URLs cleanly
    let bad_ms = client
        .post(format!("http://{addr}/v1/rustmesh/models/pull"))
        .json(&json!({"file_name": "evil.gguf", "url": "https://modelscope.cn@169.254.169.254/a.gguf"}))
        .send().await.unwrap();
    assert_eq!(bad_ms.status(), StatusCode::BAD_REQUEST);

    // 7. Universal auto-tune endpoint covers GTX 1080 (Pascal), Intel Arc B580 & AMD RX 6800 XT (RDNA 2)
    let t1080: Value = client
        .get(format!("http://{addr}/v1/rustmesh/hardware/auto-tune?gpu=NVIDIA+GeForce+GTX+1080&vram_mib=8192&os=windows"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(t1080["ok"], json!(true));
    assert_eq!(t1080["auto_applied_on_spawn"], json!(true));
    assert_eq!(t1080["tuning_pack"]["env_vars"]["GGML_CUDA_FORCE_MMQ"], json!("1"));
    assert_eq!(t1080["tuning_pack"]["recommended_kv_quant"], json!("q4_0"));

    let tarc: Value = client
        .get(format!("http://{addr}/v1/rustmesh/hardware/auto-tune?gpu=Intel+Arc+B580&vram_mib=12288&os=windows"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(tarc["tuning_pack"]["env_vars"]["ONEAPI_DEVICE_SELECTOR"], json!("level_zero:gpu"));

    let t6800: Value = client
        .get(format!("http://{addr}/v1/rustmesh/hardware/auto-tune?gpu=AMD+Radeon+RX+6800+XT&vram_mib=16384&os=linux"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(t6800["tuning_pack"]["env_vars"]["HSA_OVERRIDE_GFX_VERSION"], json!("10.3.0"));

    // 8. Real-time watched folders, multi-shard GGUF deletion, outside-folder 403 guard & trace clear
    let tmp_watch_a = std::env::temp_dir().join(format!("rm_watch_a_{}", Uuid::new_v4().simple()));
    let tmp_watch_b = std::env::temp_dir().join(format!("rm_watch_b_{}", Uuid::new_v4().simple()));
    let tmp_outside = std::env::temp_dir().join(format!("rm_outside_{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp_watch_a).unwrap();
    std::fs::create_dir_all(&tmp_watch_b).unwrap();
    std::fs::create_dir_all(&tmp_outside).unwrap();
    let shard1 = tmp_watch_a.join("TestShard-00001-of-00002.gguf");
    let shard2 = tmp_watch_a.join("TestShard-00002-of-00002.gguf");
    let model_b = tmp_watch_b.join("SecondFolderModel.gguf");
    let outside_gguf = tmp_outside.join("DoNotDelete.gguf");
    std::fs::write(&shard1, vec![b'G'; 4096]).unwrap();
    std::fs::write(&shard2, vec![b'G'; 4096]).unwrap();
    std::fs::write(&model_b, vec![b'G'; 2048]).unwrap();
    std::fs::write(&outside_gguf, vec![b'G'; 2048]).unwrap();

    for d in [&tmp_watch_a, &tmp_watch_b] {
        let reg: Value = client
            .post(format!("http://{addr}/v1/rustmesh/models/register-dir"))
            .json(&json!({ "dir": d.display().to_string() }))
            .send().await.unwrap().json().await.unwrap();
        assert_eq!(reg["ok"], json!(true));
    }

    // Outside-watched-dirs deletion MUST fail closed with 403 Forbidden
    let outside_del = client
        .post(format!("http://{addr}/v1/rustmesh/models/delete"))
        .json(&json!({
            "file_name": "DoNotDelete.gguf",
            "full_path": outside_gguf.display().to_string(),
            "scope": "hub"
        }))
        .send().await.unwrap();
    assert_eq!(outside_del.status(), StatusCode::FORBIDDEN);
    assert!(outside_gguf.is_file());

    // Multi-shard deletion inside watched folder removes BOTH shards immediately
    let shard_del: Value = client
        .post(format!("http://{addr}/v1/rustmesh/models/delete"))
        .json(&json!({
            "file_name": "TestShard-00001-of-00002.gguf",
            "full_path": shard1.display().to_string(),
            "scope": "hub"
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(shard_del["ok"], json!(true));
    assert_eq!(shard_del["hub_removed_files"], json!(2));
    assert!(!shard1.exists() && !shard2.exists());

    // Unwatching tmp_watch_b removes SecondFolderModel.gguf from fleet matrix without deleting disk file
    let unreg: Value = client
        .post(format!("http://{addr}/v1/rustmesh/models/unregister-dir"))
        .json(&json!({ "dir": tmp_watch_b.display().to_string() }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(unreg["ok"], json!(true));
    assert!(model_b.is_file());
    let fleet_after: Value = client
        .get(format!("http://{addr}/v1/rustmesh/models/fleet"))
        .send().await.unwrap().json().await.unwrap();
    let has_b = fleet_after["models"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["file_name"] == json!("SecondFolderModel.gguf"));
    assert!(!has_b, "Unwatched folder models must vanish immediately without refresh");

    // Clear traces endpoint resets trace_records_captured cleanly
    let clr: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/traces/clear"))
        .json(&json!({}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(clr["ok"], json!(true));

    let _ = std::fs::remove_dir_all(&tmp_watch_a);
    let _ = std::fs::remove_dir_all(&tmp_watch_b);
    let _ = std::fs::remove_dir_all(&tmp_outside);
}

#[tokio::test]
async fn v250_horizon_kv_status_plan_live_direct_io_bench_delete_and_ws_stream_work() {
    use futures_util::StreamExt;
    let (addr, client) = spawn_test_daemon().await;

    // 1. Live HorizonKV status
    let st_val: Value = client
        .get(format!("http://{addr}/v1/rustmesh/horizon-kv/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st_val["ok"], json!(true));
    assert_eq!(st_val["enabled"], json!(true));
    assert_eq!(st_val["accelerator"]["cuda_ptx_embedded"], json!(true));
    assert_eq!(st_val["accelerator"]["metal_msl_embedded"], json!(true));

    // 2. Analytical 1M context VRAM/NVMe planner
    let plan_val: Value = client
        .post(format!("http://{addr}/v1/rustmesh/horizon-kv/plan"))
        .json(&json!({
            "context_tokens": 1_048_576,
            "full_attn_layers": 10,
            "kv_heads": 4,
            "head_dim": 128,
            "hot_ring_tokens": 512,
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(plan_val["ok"], json!(true));
    assert!(plan_val["plan"]["vram_compression_ratio_x"].as_f64().unwrap() > 300.0);
    assert_eq!(plan_val["plan"]["persistent_host_l4_ram_bytes"], json!(0));

    // 3. Live Direct-IO NVMe + CUDA PTX / SIMD recall + cold-resume benchmark
    let sid = format!("daemon-hkv-test-{}", Uuid::new_v4().simple());
    let bench_val: Value = client
        .post(format!("http://{addr}/v1/rustmesh/horizon-kv/bench"))
        .json(&json!({
            "session_id": sid,
            "tokens": 2048,
            "head_dim": 128,
            "block_size": 16,
            "needles": 6,
            "direct_io": true,
            "prefer_gpu": true,
            "keep_session": true,
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bench_val["ok"], json!(true));
    assert_eq!(bench_val["receipt"]["needles_recalled"], json!(6));
    assert_eq!(bench_val["receipt"]["soundness_violations"], json!(0));

    // 4. WebSocket snapshot automatically streams live `horizon_kv` telemetry
    let ws_url = format!("ws://{addr}/v1/rustmesh/ws?scope=studio");
    let (mut ws, _) = tokio_tungstenite::connect_async(&ws_url).await.unwrap();
    let frame = ws.next().await.unwrap().unwrap().into_text().unwrap();
    let parsed: Value = serde_json::from_str(&frame).unwrap();
    assert_eq!(parsed["horizon_kv"]["ok"], json!(true));
    let _ = ws.close(None).await;

    // 5. Reject path traversal & cleanly delete persisted session
    let bad_del: Value = client
        .post(format!("http://{addr}/v1/rustmesh/horizon-kv/sessions/delete"))
        .json(&json!({ "session_id": "../escape" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bad_del["ok"], json!(false));

    let good_del: Value = client
        .post(format!("http://{addr}/v1/rustmesh/horizon-kv/sessions/delete"))
        .json(&json!({ "session_id": sid }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(good_del["ok"], json!(true));
    assert_eq!(good_del["deleted"], json!(true));
}


