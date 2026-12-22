use super::*;
use crate::*;

#[tokio::test]
async fn ordered_chaos_live_async_priority_queue_preempts_batch_for_realtime_and_enforces_fairness() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Track exact execution order reaching the upstream GPU!
    let dispatch_order = Arc::new(Mutex::new(Vec::<String>::new()));
    let seq = Arc::new(AtomicUsize::new(0));
    let order_clone = Arc::clone(&dispatch_order);
    let seq_clone = Arc::clone(&seq);

    let slow_gpu = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let order = Arc::clone(&order_clone);
            let s = Arc::clone(&seq_clone);
            async move {
                let tag = body
                    .pointer("/messages/0/content")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                let n = s.fetch_add(1, Ordering::SeqCst);
                order.lock().unwrap().push(tag.clone());
                // First holder takes 180ms so the next two turns queue up together!
                let delay_ms = if n == 0 { 180 } else { 30 };
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                Json(json!({
                    "id": format!("chatcmpl-oc-{n}"),
                    "model": "mock-gpu",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": tag}}],
                    "usage": {"prompt_tokens": 64, "completion_tokens": 16}
                }))
            }
        }),
    );
    let gpu_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gpu_addr = gpu_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(gpu_listener, slow_gpu).await;
    });

    // Boot daemon with AIMD concurrency limit = 1 to force deterministic queueing contention!
    let hub = Arc::new(
        MeshQuicHub::bind(
            "127.0.0.1:0".parse().unwrap(),
            MeshNodeIdentity::generate(),
            "ordered-chaos-test",
        )
        .unwrap(),
    );
    let (_tx, rx) = watch::channel(CachedWorkstationTelemetry::default());
    tokio::spawn(async move {
        let _keep = _tx;
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    let mut engine_val = RustMeshFrontierEngine::new();
    engine_val.ordered_chaos.aimd = rustmesh_core::AimdConcurrencyController::new(1, 1, 1);
    let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(16);
    let state = DaemonState {
        engine: Arc::new(Mutex::new(engine_val)),
        patrol: Arc::new(Mutex::new(SystemOwnerPatrolEngine::new())),
        supervisor: Arc::new(Mutex::new(RealProcessSupervisor::new())),
        mesh_hub: hub,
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
            &std::env::temp_dir().join(format!("rm_t_rc_{}", Uuid::new_v4().simple())),
            None,
        ),
        alert_webhook: trace_and_webhooks::AlertWebhookSink::new(
            &std::env::temp_dir().join(format!("rm_t_rc_wh_{}", Uuid::new_v4().simple())),
        ),
        http_client: reqwest::Client::new(),
        configured_http_bind: "127.0.0.1:11435".to_string(),
        upstream_openai_base: format!("http://{gpu_addr}/v1"),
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

    // 1. Fire blocker turn to occupy the single GPU slot
    let c0 = client.clone();
    let h0 = tokio::spawn(async move {
        c0.post(format!("http://{addr}/v1/chat/completions"))
            .header("x-rustmesh-project", "app-foreground")
            .json(&json!({"model":"mock-gpu","messages":[{"role":"user","content":"HOLDER"}]}))
            .send()
            .await
            .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(25)).await;

    // 2. Enqueue huge Tier-2 batch turn FIRST, then tiny Tier-0 realtime turn 20ms LATER!
    let c_batch = client.clone();
    let h_batch = tokio::spawn(async move {
        c_batch
            .post(format!("http://{addr}/v1/chat/completions"))
            .header("x-rustmesh-project", "batch-indexer")
            .json(&json!({
                "model": "mock-gpu",
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": format!("BATCH_BIG {}", "word ".repeat(3000))}]
            }))
            .send()
            .await
            .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(20)).await;

    let c_rt = client.clone();
    let h_rt = tokio::spawn(async move {
        c_rt
            .post(format!("http://{addr}/v1/chat/completions"))
            .header("x-rustmesh-project", "realtime")
            .header("x-rustmesh-priority", "tier0_realtime")
            .header("x-rustmesh-slo-ms", "1500")
            .json(&json!({
                "model": "mock-gpu",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "TIER0_REALTIME"}]
            }))
            .send()
            .await
            .unwrap()
    });

    let (r0, r_batch, r_rt) = tokio::join!(h0, h_batch, h_rt);
    let r0 = r0.unwrap();
    let r_batch = r_batch.unwrap();
    let r_rt = r_rt.unwrap();
    assert_eq!(r0.status(), StatusCode::OK);
    assert_eq!(r_batch.status(), StatusCode::OK);
    assert_eq!(r_rt.status(), StatusCode::OK);
    assert_eq!(
        r_rt
            .headers()
            .get("x-rustmesh-mlfq-level")
            .and_then(|v| v.to_str().ok()),
        Some("Q0_interactive_tiny")
    );

    // 3. PROVE Tier-0 realtime jumped ahead of the earlier-arrived Tier-2 batch job!
    let order = dispatch_order.lock().unwrap().clone();
    assert_eq!(order.len(), 3);
    assert_eq!(order[0], "HOLDER");
    assert_eq!(order[1], "TIER0_REALTIME", "Expected Tier-0 realtime to jump ahead of Tier-2 batch! order={order:?}");
    assert!(order[2].starts_with("BATCH_BIG"));

    // 4. Verify live /v1/rustmesh/scheduler telemetry reports all 3 projects' VTC/DRF ledgers
    let sched: Value = client
        .get(format!("http://{addr}/v1/rustmesh/scheduler"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sched["ok"], json!(true));
    assert_eq!(sched["scheduler"]["total_dispatched"], json!(3));
    assert_eq!(sched["scheduler"]["active_in_flight"], json!(0));
    assert_eq!(
        sched["scheduler"]["project_fairness_ledgers"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
}

#[tokio::test]
async fn v050_parallax_pipeline_hardware_profiles_and_crlf_lf_normalisation_work() {
    let mut msg = json!({
        "messages": [
            {"role": "system", "content": "line1\r\nline2\r\n"},
            {"role": "user", "content": [{"type": "text", "text": "a\r\nb"}]}
        ]
    });
    let changed = normalize_payload_crlf_to_lf(&mut msg);
    assert_eq!(changed, 2);
    assert_eq!(msg["messages"][0]["content"], json!("line1\nline2\n"));
    assert_eq!(msg["messages"][1]["content"][0]["text"], json!("a\nb"));

    let (addr, client) = spawn_test_daemon().await;

    let hw: Value = client
        .get(format!("http://{addr}/v1/rustmesh/hardware-profiles"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hw["ok"], json!(true));
    assert!(hw["budget_unlocked_gpu_catalog_2026"].as_array().unwrap().len() >= 5);

    let pipe: Value = client
        .post(format!("http://{addr}/v1/rustmesh/mesh/pipeline"))
        .json(&json!({
            "model_name": "gemma-4-12b-it-qat",
            "total_model_vram_mib": 4000,
            "total_layers": 42,
            "estimated_prompt_tokens": 512,
            "coding_or_agentic_workload": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(pipe["ok"], json!(true));
    assert_eq!(pipe["pipeline"]["feasible"], json!(true));
    assert_eq!(pipe["pipeline"]["recommended_speculator"], json!("ngram_mod_k4v_zero_vram"));
    assert_eq!(pipe["pipeline"]["lf_normalisation_required"], json!(true));

    let research_split: Value = client
        .post(format!("http://{addr}/v1/rustmesh/mesh/split-research-plan"))
        .json(&json!({
            "model_id": "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q3_K_XL",
            "model_weight_gb": 36.35,
            "active_params_b": 9.0,
            "total_layers": 64,
            "context_tokens": 16384,
            "has_dflash_drafter": true,
            "include_local_hub": false,
            "extra_nodes": [
                {
                    "node": {
                        "node_id": "node-hub-a",
                        "hostname": "HOST-A",
                        "os_family": "windows",
                        "arch": "x86_64",
                        "accelerator_vendor": "nvidia",
                        "gpu_model": "RTX 4090",
                        "total_vram_or_uma_mib": 24576,
                        "usable_vram_mib": 21000,
                        "mem_bandwidth_gbps": 1008.0,
                        "fp16_tflops": 165.0,
                        "interconnect": "same_host_nvlink_or_bar1_p2p",
                        "rtt_ms": 0.05,
                        "link_bandwidth_gbps": 100.0,
                        "supports_bar1_p2p": false,
                        "supports_tb5_rdma_jaccl": false,
                        "available_engines": ["llama_server_rpc"],
                        "warm_models": [],
                        "encrypted_tunnel_ready": true,
                        "polite_vram_cap_pct": 85,
                        "last_seen_epoch_s": 1800000000
                    },
                    "gpu_temp_c": 52,
                    "active_requests": 0,
                    "rpc_healthy": true,
                    "fp16_tensor_unlocked": false
                },
                {
                    "node": {
                        "node_id": "node-worker-b",
                        "hostname": "HOST-B",
                        "os_family": "windows",
                        "arch": "x86_64",
                        "accelerator_vendor": "nvidia",
                        "gpu_model": "RTX 3090",
                        "total_vram_or_uma_mib": 24576,
                        "usable_vram_mib": 20400,
                        "mem_bandwidth_gbps": 936.2,
                        "fp16_tflops": 71.0,
                        "interconnect": "wired_lan1_gb_e",
                        "rtt_ms": 0.58,
                        "link_bandwidth_gbps": 1.0,
                        "supports_bar1_p2p": false,
                        "supports_tb5_rdma_jaccl": false,
                        "available_engines": ["rpc_server"],
                        "warm_models": [],
                        "encrypted_tunnel_ready": true,
                        "polite_vram_cap_pct": 85,
                        "last_seen_epoch_s": 1800000000
                    },
                    "gpu_temp_c": 48,
                    "active_requests": 0,
                    "rpc_healthy": true,
                    "fp16_tensor_unlocked": false
                }
            ]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(research_split["ok"], json!(true));
    assert_eq!(research_split["plan"]["feasible"], json!(true));
    assert_eq!(
        research_split["plan"]["strategy"],
        json!("pipespec_wired_split_plus_asymmetric_draft")
    );
    assert_eq!(research_split["plan"]["tah_quant_mode"], json!("int8_tile"));

    let eng_upd: Value = client
        .get(format!("http://{addr}/v1/rustmesh/engines/updates?offline=1"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(eng_upd["ok"], json!(true));
    assert!(eng_upd["hub_engine_dir"].is_string());
    assert!(eng_upd["hub_backend"].is_string());
}

#[tokio::test]
async fn v060_unified_peer_orchestrator_lyapunov_preble_helix_llumnix_works() {
    let (addr, client) = spawn_test_daemon().await;

    let fb: Value = client
        .post(format!("http://{addr}/v1/rustmesh/orchestrator/feedback"))
        .json(&json!({
            "node_id": "peer-rtx3090-test",
            "observed_latency_ms": 620.0,
            "slo_budget_ms": 2000,
            "observed_tok_s": 94.5,
            "gpu_temp_c": 52,
            "vram_util_pct": 42.0,
            "prompt_prefix": "You are a deterministic local workstation copilot."
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fb["ok"], json!(true));
    assert_eq!(fb["orchestrator"]["preble_cached_prefix_entries"], json!(1));

    let dec: Value = client
        .post(format!("http://{addr}/v1/rustmesh/orchestrate"))
        .header("x-rustmesh-project", "realtime")
        .header("x-rustmesh-priority", "tier0_realtime")
        .json(&json!({
            "model_name": "gemma-4-12b-it-qat",
            "total_model_vram_mib": 4000,
            "total_layers": 42,
            "estimated_prompt_tokens": 1024,
            "estimated_output_tokens": 256,
            "prompt_prefix": "You are a deterministic local workstation copilot.",
            "coding_or_agentic_workload": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(dec["ok"], json!(true));
    assert_eq!(dec["decision"]["feasible"], json!(true));
    assert_eq!(
        dec["decision"]["contract"],
        json!("rustmesh.unified_peer_orchestrator.v1")
    );
    assert!(dec["decision"]["helix_cluster_max_flow_tok_s"].as_f64().unwrap() > 1.0);

    let st: Value = client
        .get(format!("http://{addr}/v1/rustmesh/orchestrator/state"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st["ok"], json!(true));
    assert_eq!(st["orchestrator"]["total_orchestrations"], json!(1));
}

#[tokio::test]
async fn v070_endpoints_catalog_and_live_hardware_roadmap_work() {
    let (addr, client) = spawn_test_daemon().await;

    let eps: Value = client
        .get(format!("http://{addr}/v1/rustmesh/endpoints"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(eps["ok"], json!(true));
    assert!(eps["total_endpoints"].as_u64().unwrap() >= 30);

    let rm: Value = client
        .get(format!("http://{addr}/v1/rustmesh/roadmap"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rm["ok"], json!(true));
    let hw = rm["optional_hardware_speedups"].as_array().unwrap();
    assert!(hw.is_empty(), "No peers were enrolled on this hub");
    assert_eq!(rm["performance_verified"], false);
    let observed = rm["software_optimisations"].as_array().unwrap();
    for id in ["hub-telemetry", "encrypted-peers", "managed-workers"] {
        let item = observed.iter().find(|v| v["id"] == id).unwrap();
        assert!(matches!(item["status"].as_str(),
            Some("OBSERVED" | "REPORTED" | "STALE" | "UNAVAILABLE")));
    }
}

#[tokio::test]
async fn v100_nvml_wddm_guard_and_remote_peer_serve_routes_work() {
    // 1. Verify WDDM 85% watermark + unexplained-VRAM co-tenant protection math (immune to Windows PID hiding!)
    let guard_busy = assess_wddm_vram_guard(24_564, 13_000, 11_000, 38, 205, 0);
    assert!(guard_busy.external_heavy_load);
    assert_eq!(guard_busy.external_vram_mib, 13_000);
    assert!(!guard_busy.wddm_spill_risk);
    assert!(guard_busy.safe_allocatable_mib <= 7_900);

    let guard_spill = assess_wddm_vram_guard(24_564, 21_500, 2_500, 80, 310, 0);
    assert!(guard_spill.wddm_spill_risk);

    // Verify deterministic <1ms prompt cache round-trip
    let mut cache = DeterministicResponseCache::default();
    let sample_payload = json!({"messages": [{"role": "user", "content": "ping"}], "temperature": 0.0});
    let k = DeterministicResponseCache::compute_key("worker-gpu-local", &sample_payload);
    assert!(cache.get(&k).is_none());
    cache.insert(k.clone(), json!({"choices": []}), "worker-gpu-1".to_string());
    let hit = cache.get(&k);
    assert!(hit.is_some());
    assert_eq!(cache.hits, 1);

    assert_eq!(rustmesh_hw::snap_context_bucket(6_000), 8_192);
    assert_eq!(rustmesh_hw::snap_context_bucket(16_384), 16_384);

    let snap = process_supervisor::parse_cross_engine_prometheus_metrics(
        "# HELP test\nllamacpp:prompt_tokens_seconds 1420.55\nllamacpp:predicted_tokens_seconds 124.83\n",
    );
    assert_eq!(snap.prompt_tok_s, Some(1420.55));
    assert_eq!(snap.decode_tok_s, Some(124.83));

    // 2. Verify live daemon exposes WDDM guard fields, local GGUF catalog & 37 endpoints
    let (addr, client) = spawn_test_daemon().await;
    let cs: Value = client
        .get(format!("http://{addr}/v1/rustmesh/compute-state"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cs["ok"], json!(true));
    assert!(cs["local_gpu"]["wddm_watermark_mib"].as_u64().unwrap() > 15_000);

    let eps: Value = client
        .get(format!("http://{addr}/v1/rustmesh/endpoints"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(eps["total_endpoints"].as_u64().unwrap() >= 37);

    let loc: Value = client
        .get(format!("http://{addr}/v1/rustmesh/models/local"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(loc["ok"], json!(true));

    // 3. Verify /v1/rustmesh/peers/serve validates missing fields cleanly (400)
    let bad = client
        .post(format!("http://{addr}/v1/rustmesh/peers/serve"))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn v120_tailscale_tickets_and_anthropic_embeddings_peer_failover_work() {
    // Mock remote peer OpenAI server supporting both /v1/chat/completions and /v1/embeddings
    let peer_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id": "chatcmpl-ts-peer",
                    "model": "remote-ts-qwen",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "REMOTE_ANTHROPIC_OK"}}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 5}
                }))
            }),
        )
        .route(
            "/v1/embeddings",
            post(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.42, 0.84]}]
                }))
            }),
        );
    let peer_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let peer_oai_port = peer_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(peer_listener, peer_app).await;
    });

    // Boot daemon with DEAD local upstream (127.0.0.1:1) to prove peer failover on BOTH
    // /v1/messages (Anthropic) AND /v1/embeddings!
    let (addr, client, hub) =
        spawn_test_daemon_with_upstream("http://127.0.0.1:1/v1".to_string()).await;

    // 1. Verify multi-route ticket endpoint returns multi_route_ticket_file + all_route_tickets
    let tkt_resp: Value = client
        .get(format!("http://{addr}/v1/rustmesh/mesh/ticket?addr=100.64.10.1:11436"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(tkt_resp["ok"], json!(true));
    assert_eq!(tkt_resp["tailscale_quic_addr"], json!("100.64.10.1:11436"));
    assert!(tkt_resp["tailscale_ticket"]
        .as_str()
        .unwrap()
        .starts_with("rustmesh1:"));
    assert!(tkt_resp["multi_route_ticket_file"]
        .as_str()
        .unwrap()
        .contains("100.64.10.1:11436"));

    // 2. Enroll mock peer over encrypted QUIC TLS 1.3 with OpenAI tunnel
    let live_tkt = hub.issue_join_ticket(None, 300);
    let peer_client = MeshQuicPeerClient::connect_with_ticket(&live_tkt).await.unwrap();
    peer_client.spawn_full_peer_responder(
        None,
        Arc::new(Mutex::new(Some(peer_oai_port))),
        None,
    );
    let peer_node = EnrolledMeshNode {
        node_id: "remote-tailscale-gpu".to_string(),
        hostname: "travel-laptop".to_string(),
        os_family: "windows".to_string(),
        arch: "x86_64".to_string(),
        accelerator_vendor: "nvidia".to_string(),
        gpu_model: "NVIDIA GeForce RTX 3090".to_string(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 20_000,
        mem_bandwidth_gbps: 936.2,
        fp16_tflops: 71.0,
        interconnect: InterconnectTier::classify(18.0, 0.25, false, false, false),
        rtt_ms: 18.0,
        link_bandwidth_gbps: 0.25,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec!["remote-ts-qwen".into()],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };
    peer_client
        .register_node_full(peer_node, None, Some(peer_oai_port), 44, 65, 10)
        .await
        .unwrap();

    // 3. Prove x-rustmesh-privacy: local-only refuses off-LAN WAN/Tailscale peers (privacy wall!),
    // while default encrypted private-mesh routing routes straight through the Tailscale QUIC tunnel.
    let blocked_local_only = client
        .post(format!("http://{addr}/v1/messages"))
        .header("x-rustmesh-privacy", "local-only")
        .json(&json!({
            "model": "rustmesh-auto",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "sensitive"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(blocked_local_only.status(), StatusCode::BAD_GATEWAY);

    let anth_resp = client
        .post(format!("http://{addr}/v1/messages"))
        .json(&json!({
            "model": "rustmesh-auto",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "ping"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(anth_resp.status(), StatusCode::OK);
    assert_eq!(
        anth_resp.headers().get("x-rustmesh-execution-mode").and_then(|v| v.to_str().ok()),
        Some("quic_encrypted_peer_openai_tunnel")
    );
    let anth_val: Value = anth_resp.json().await.unwrap();
    assert_eq!(anth_val["content"][0]["text"], json!("REMOTE_ANTHROPIC_OK"));

    // 4. Prove /v1/embeddings routes straight through the encrypted QUIC peer tunnel!
    let emb_resp = client
        .post(format!("http://{addr}/v1/embeddings"))
        .json(&json!({ "model": "nomic-embed", "input": "hello tailscale" }))
        .send()
        .await
        .unwrap();
    assert_eq!(emb_resp.status(), StatusCode::OK);
    let emb_val: Value = emb_resp.json().await.unwrap();
    assert_eq!(emb_val["data"][0]["embedding"][0], json!(0.42));

    // 5. Verify v1.3.0 /v1/rustmesh/diagnostics topology contribution shares, mutual auth & bottleneck scanner
    let diag: Value = client
        .get(format!("http://{addr}/v1/rustmesh/diagnostics"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(diag["ok"], json!(true));
    assert_eq!(diag["cluster_totals"]["total_nodes"], json!(2));
    assert_eq!(diag["cluster_totals"]["mutual_auth_enforced_for_remote_wan"], json!(true));
    let tnodes = diag["topology_nodes"].as_array().unwrap();
    assert_eq!(tnodes.len(), 2);
    assert_eq!(tnodes[1]["auth_verified"], json!(true));
    assert!(tnodes[1]["vram_share_pct"].as_f64().unwrap() > 10.0);
    assert!(!diag["bottlenecks"].as_array().unwrap().is_empty());

    // 6. Verify v1.4.0 Autonomous System Owner patrol, KV auto-tuner, P2P swarm & training export
    let pat: Value = client
        .post(format!("http://{addr}/v1/rustmesh/patrol/run"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(pat["ok"], json!(true));
    assert!(pat["standby_hub_failover"]["standby_ready"] == json!(true));

    let kv: Value = client
        .post(format!("http://{addr}/v1/rustmesh/kv/autotune"))
        .json(&json!({"model_name": "gemma-4-12b", "current_kv_quant": "f16"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(kv["ok"], json!(true));
    let rq = kv["kv_plan"]["recommended_kv_quant"].as_str().unwrap();
    assert!(rq == "q8_0" || rq == "q4_0", "got {rq}");

    let sw: Value = client
        .post(format!("http://{addr}/v1/rustmesh/swarm/plan"))
        .json(&json!({"file_name": "test.gguf", "size_gb": 12.0}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sw["ok"], json!(true));
    assert!(sw["swarm_plan"]["total_chunks"].as_u64().unwrap() >= 3000);

    let tr: Value = client
        .get(format!("http://{addr}/v1/rustmesh/patrol/training-export?synthetic_count=1000"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(tr["ok"], json!(true));
    assert!(tr["total_trajectories"].as_u64().unwrap() >= 1_005);

    let tr_jsonl = client
        .get(format!("http://{addr}/v1/rustmesh/patrol/training-export?synthetic_count=50&format=jsonl"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(tr_jsonl.lines().count() >= 55);

    // 7. Forbidden arbitrary action MUST be blocked fail-closed (HTTP 403)
    let bad_adm = client
        .post(format!("http://{addr}/v1/rustmesh/peers/admin"))
        .json(&json!({"node_id": "remote-tailscale-gpu", "action": "rm_rf_everything"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_adm.status(), StatusCode::FORBIDDEN);

    peer_client.close();
}

