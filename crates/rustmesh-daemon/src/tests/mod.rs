//! Integration and end-to-end test suite for rustmesh-daemon.

mod moe_and_freetoken;
mod oob_and_stress;
mod rbac_audit_trace_webhook;
mod routing_and_chaos;
mod smart_fit_and_cross_os;
mod sse_and_security;
mod v2_and_sentinel;
mod wan_split_and_amortization;


use super::*;
use rustmesh_net::{MeshJoinTicket, MeshQuicPeerClient};
use std::net::TcpListener as StdTcpListener;

fn build_test_workstation_telemetry() -> CachedWorkstationTelemetry {
    let g = assess_wddm_vram_guard(24_564, 18_064, 6_500, 0, 30, 0);
    let card = synthesize_fallback_gpu_card(
        "Test Local GPU",
        24_564,
        18_064,
        6_500,
        g.safe_allocatable_mib,
        45,
        30,
        0,
        0,
        0,
        false,
    );
    CachedWorkstationTelemetry {
        gpu_device_name: "Test Local GPU".to_string(),
        total_vram_mib: 24_564,
        used_vram_mib: 18_064,
        free_vram_mib: 6_500,
        gpu_util_pct: 0,
        gpu_temp_c: 45,
        gpu_power_w: 30,
        telemetry_source: "unit_test_fixture".to_string(),
        external_vram_mib: g.external_vram_mib,
        wddm_spill_risk: g.wddm_spill_risk,
        external_heavy_load: g.external_heavy_load,
        wddm_watermark_mib: g.physical_watermark_mib,
        wddm_safe_allocatable_mib: g.safe_allocatable_mib,
        wddm_guard_reason: g.reason.to_string(),
        local_gpus: vec![card],
        ..CachedWorkstationTelemetry::default()
    }
}

pub(super) async fn spawn_test_daemon_opts(
    upstream: String,
    api_key: Option<String>,
) -> (SocketAddr, reqwest::Client, Arc<MeshQuicHub>) {
    let hub_id = MeshNodeIdentity::generate();
    let hub = Arc::new(
        MeshQuicHub::bind("127.0.0.1:0".parse().unwrap(), hub_id, "test-cluster").unwrap(),
    );
    let (_tx, rx) = watch::channel(build_test_workstation_telemetry());
    // Keep sender alive in a background task for the test duration
    tokio::spawn(async move {
        let _keep = _tx;
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(16);
    let test_rt_dir = std::env::temp_dir().join(format!(
        "rustmesh_test_rt_{}_{}",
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
        oob_config_path: test_rt_dir.join("rustmesh_test_oob.json"),
        patrol_run_lock: Arc::new(tokio::sync::Mutex::new(())),
        persist_lock: Arc::new(tokio::sync::Mutex::new(())),
        runtime_telemetry: runtime_telemetry::RuntimeTelemetry::new(),
        engine_bootstrap: Arc::new(Mutex::new(EngineBootstrapStatus::default())),
        security: rbac_and_audit::EnterpriseSecurityManager::new(&test_rt_dir, api_key.clone()),
        alert_webhook: trace_and_webhooks::AlertWebhookSink::new(&test_rt_dir),
        http_client: reqwest::Client::new(),
        configured_http_bind: addr.to_string(),
        upstream_openai_base: upstream,
        api_key,
        started_at: Instant::now(),
    };
    let app = build_router(state);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, reqwest::Client::new(), hub)
}

pub(super) async fn spawn_test_daemon_with_upstream(
    upstream: String,
) -> (SocketAddr, reqwest::Client, Arc<MeshQuicHub>) {
    spawn_test_daemon_opts(upstream, None).await
}

pub(super) async fn spawn_test_daemon() -> (SocketAddr, reqwest::Client) {
    let (addr, client, _hub) =
        spawn_test_daemon_with_upstream("http://127.0.0.1:1/v1".to_string()).await;
    (addr, client)
}

#[tokio::test]
async fn daemon_exposes_engines_and_live_rpc_probe_and_metrics() {
    let (addr, client) = spawn_test_daemon().await;

    for path in ["/", "/index.html"] {
        let reply = client.get(format!("http://{addr}{path}")).send().await.unwrap();
        assert_eq!(reply.status(), StatusCode::NOT_FOUND);
        assert!(reply.bytes().await.unwrap().is_empty());
    }

    let engines: Value = client
        .get(format!("http://{addr}/v1/rustmesh/engines"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(engines["ok"], json!(true));
    assert!(engines["engines"]["llama_server"].is_object());
    assert!(engines["engines"]["mistral_rs"].is_object());
    assert!(engines["engines"]["mlx_jaccl"].is_object());

    let rpc_sock = StdTcpListener::bind("127.0.0.1:0").unwrap();
    let rpc_addr = rpc_sock.local_addr().unwrap().to_string();
    let probe: Value = client
        .post(format!("http://{addr}/v1/rustmesh/rpc/probe"))
        .json(&json!({ "peers": [rpc_addr], "timeout_ms": 500 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(probe["ok"], json!(true));
    assert_eq!(probe["all_reachable"], json!(true));
    drop(rpc_sock);

    let metrics_txt = client
        .get(format!("http://{addr}/metrics"))
        .header("x-api-key", "mb_test_secret_key_2027")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_txt.contains("rustmesh_managed_os_workers_active 0"));
    assert!(metrics_txt.contains("rustmesh_enrolled_quic_peers 0"));
}

#[tokio::test]
async fn daemon_refuses_vram_overflow_and_unknown_worker_stop() {
    let (addr, client) = spawn_test_daemon().await;

    let resp = client
        .post(format!("http://{addr}/v1/rustmesh/workers/spawn"))
        .json(&json!({
            "worker_id": "huge-70b-overflow",
            "engine": "llama_server",
            "model": "nonexistent-huge-model.gguf",
            "estimated_vram_mib": 999999,
            "n_gpu_layers": 999,
            "wait_ready": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INSUFFICIENT_STORAGE);

    let stop_resp = client
        .post(format!("http://{addr}/v1/rustmesh/workers/stop"))
        .json(&json!({ "worker_id": "missing-worker" }))
        .send()
        .await
        .unwrap();
    assert_eq!(stop_resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn daemon_exposes_global_compute_state_active_leases_and_no_phantom_3090() {
    let (addr, client) = spawn_test_daemon().await;

    let state: Value = client
        .get(format!("http://{addr}/v1/rustmesh/compute-state"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(state["ok"], json!(true));
    assert_eq!(state["lan_gpu_peer_connected"], json!(false));
    assert_eq!(state["active_lease_count"], json!(0));

    let acq: Value = client
        .post(format!("http://{addr}/v1/rustmesh/leases/acquire"))
        .json(&json!({
            "project_id": "app-foreground",
            "priority_tier": "tier1_foreground_project",
            "requested_model_weight_gb": 6.0,
            "ttl_seconds": 60
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(acq["ok"], json!(true));
    let lease_id = acq["grant"]["lease_id"].as_str().unwrap_or("");
    assert!(!lease_id.is_empty());

    let rel: Value = client
        .post(format!("http://{addr}/v1/rustmesh/leases/release"))
        .json(&json!({ "lease_id": lease_id }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rel["ok"], json!(true));
    assert_eq!(rel["active_leases"], json!(0));
}

#[tokio::test]
async fn daemon_issues_quic_ticket_enrols_live_mac_peer_and_plans_heterogeneous_split() {
    let (addr, client, _hub) =
        spawn_test_daemon_with_upstream("http://127.0.0.1:1/v1".to_string()).await;

    // 1. Fetch signed join ticket from live daemon
    let t_resp: Value = client
        .get(format!("http://{addr}/v1/rustmesh/mesh/ticket"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(t_resp["ok"], json!(true));
    let ticket_str = t_resp["ticket"].as_str().unwrap();
    let ticket = MeshJoinTicket::decode_and_verify(ticket_str, now_epoch_s()).unwrap();

    // 2. Connect a simulated Apple Silicon Mac Studio over encrypted QUIC TLS 1.3
    let peer_client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    let mac_node = EnrolledMeshNode {
        node_id: "rmnode-mac-studio-m4".into(),
        hostname: "lab-mac-studio.local".into(),
        os_family: "macos".into(),
        arch: "aarch64".into(),
        accelerator_vendor: "apple".into(),
        gpu_model: "Apple M4 Max 64GB".into(),
        total_vram_or_uma_mib: 65_536,
        usable_vram_mib: 48_000,
        mem_bandwidth_gbps: 546.0,
        fp16_tflops: 28.0,
        interconnect: InterconnectTier::WiredLan2_5GbE,
        rtt_ms: 0.4,
        link_bandwidth_gbps: 2.5,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: true,
        available_engines: vec!["mistral_rs_native".into(), "mlx_jaccl".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 75,
        last_seen_epoch_s: now_epoch_s(),
    };
    let _ = peer_client.register_node(mac_node, Some(50052)).await.unwrap();

    // 3. Verify peer & encrypted RPC tunnel show up in /v1/rustmesh/mesh/peers
    let peers: Value = client
        .get(format!("http://{addr}/v1/rustmesh/mesh/peers"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(peers["peer_count"], json!(1));
    assert_eq!(peers["encrypted_rpc_tunnel_endpoints"].as_array().unwrap().len(), 1);

    // 4. Plan a 50 GB 70B model across local 4090 + enrolled Mac Studio -> must choose WiredLanPipelineLayerSplit!
    let plan: Value = client
        .post(format!("http://{addr}/v1/rustmesh/mesh/plan"))
        .json(&json!({
            "model_id": "qwen3-72b-iq4kss",
            "model_weight_gb": 50.0,
            "total_layers": 80,
            "context_tokens": 16384
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(plan["ok"], json!(true));
    assert_eq!(
        plan["plan"]["parallelism_mode"],
        json!("wired_lan_pipeline_layer_split")
    );
    assert_eq!(plan["plan"]["assignments"].as_array().unwrap().len(), 2);

    peer_client.close();
}

#[tokio::test]
async fn daemon_supports_sse_streaming_embeddings_anthropic_messages_and_local_only_privacy() {
    // Spin up a lightweight mock local OpenAI upstream supporting SSE + JSON + embeddings
    let mock_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                if body.get("stream").and_then(Value::as_bool) == Some(true) {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"HELLO \"}}]}\n\n\
                             data: {\"choices\":[{\"delta\":{\"content\":\"MESH\"}}]}\n\n\
                             data: [DONE]\n\n",
                        ))
                        .unwrap()
                } else {
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "chatcmpl-mock",
                            "model": body.get("model").cloned().unwrap_or(json!("mock")),
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "BLUE"}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 4}
                        })),
                    )
                        .into_response()
                }
            }),
        )
        .route(
            "/v1/embeddings",
            post(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}]
                }))
            }),
        );
    let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(mock_listener, mock_app).await;
    });

    let (addr, client, _hub) =
        spawn_test_daemon_with_upstream(format!("http://{mock_addr}/v1")).await;

    // 1. SSE Streaming test
    let sse_resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-rustmesh-privacy", "local-only")
        .json(&json!({
            "model": "mock-9b",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text = sse_resp.text().await.unwrap();
    assert!(sse_text.contains("HELLO "));
    assert!(sse_text.contains("[DONE]"));

    // 2. Embeddings test
    let emb: Value = client
        .post(format!("http://{addr}/v1/embeddings"))
        .json(&json!({ "model": "nomic-embed", "input": "rustmesh" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(emb["data"][0]["embedding"][0], json!(0.1));

    // 3. Anthropic /v1/messages translation test
    let anth: Value = client
        .post(format!("http://{addr}/v1/messages"))
        .json(&json!({
            "model": "mock-9b",
            "max_tokens": 64,
            "system": "Be concise.",
            "messages": [{"role": "user", "content": "Say BLUE"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anth["type"], json!("message"));
    assert_eq!(anth["content"][0]["text"], json!("BLUE"));

    // 4. Local-only privacy guard must fail closed (HTTP 451) if upstream is public cloud URL!
    let (cloud_addr, cloud_client, _chub) =
        spawn_test_daemon_with_upstream("https://api.openai.com/v1".to_string()).await;
    let blocked = cloud_client
        .post(format!("http://{cloud_addr}/v1/chat/completions"))
        .header("x-rustmesh-privacy", "local-only")
        .json(&json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "sensitive local doc"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(blocked.status(), StatusCode::UNAVAILABLE_FOR_LEGAL_REASONS);
}

#[tokio::test]
async fn enterprise_cross_node_quic_openai_routing_automatic_failover_auth_and_moe_plan() {
    // 1. Local fallback mock upstream
    let local_app = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"object":"list","data":[{"id":"local-9b"}]})) }),
        )
        .route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id": "chatcmpl-local",
                    "model": "qwen3-14b-peer-warm",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "FROM_LOCAL_FALLBACK"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6}
                }))
            }),
        );
    let local_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let local_addr = local_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(local_listener, local_app).await;
    });

    // 2. Remote peer mock OpenAI server (can be killed mid-test to prove chaos failover!)
    let (peer_kill_tx, peer_kill_rx) = tokio::sync::oneshot::channel::<()>();
    let peer_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-remote-3090",
                "model": "qwen3-14b-peer-warm",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "FROM_WORKER_GPU_QUIC_PEER"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8}
            }))
        }),
    );
    let peer_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let peer_oai_port = peer_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(peer_listener, peer_app)
            .with_graceful_shutdown(async move {
                let _ = peer_kill_rx.await;
            })
            .await;
    });

    // 3. Boot daemon WITH optional API key enforcement enabled
    let (addr, client, hub) = spawn_test_daemon_opts(
        format!("http://{local_addr}/v1"),
        Some("mb_test_secret_key_2027".to_string()),
    )
    .await;

    // 4. Verify /livez & /readyz work without API key, while /v1/models enforces 401/200
    let livez: Value = client
        .get(format!("http://{addr}/livez"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(livez["status"], json!("alive"));

    let readyz = client
        .get(format!("http://{addr}/readyz"))
        .send()
        .await
        .unwrap();
    assert_eq!(readyz.status(), StatusCode::OK);

    let unauth = client
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // 5. Enrol simulated secondary 24 GB GPU peer over encrypted QUIC with warm model `qwen3-14b-peer-warm`
    let ticket = hub.issue_join_ticket(None, 300);
    let peer_client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    peer_client.spawn_dual_tunnel_responder(None, Some(peer_oai_port));
    let worker_node = EnrolledMeshNode {
        node_id: "rmnode-worker-rtx3090".into(),
        hostname: "worker-gpu-1".into(),
        os_family: "windows".into(),
        arch: "x86_64".into(),
        accelerator_vendor: "nvidia".into(),
        gpu_model: "NVIDIA GeForce RTX 3090".into(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 22_000,
        mem_bandwidth_gbps: 936.2,
        fp16_tflops: 35.6,
        interconnect: InterconnectTier::WiredLan1GbE,
        rtt_ms: 0.4,
        link_bandwidth_gbps: 1.0,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec!["qwen3-14b-peer-warm".into()],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };
    let _ = peer_client
        .register_node_full(worker_node, None, Some(peer_oai_port), 55, 120, 10)
        .await
        .unwrap();

    // 6. Send chat completion for `qwen3-14b-peer-warm` -> router MUST pick the warm secondary GPU peer over QUIC!
    let r1 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header(header::AUTHORIZATION, "Bearer mb_test_secret_key_2027")
        .header("x-request-id", "req-trace-001")
        .json(&json!({
            "model": "qwen3-14b-peer-warm",
            "messages": [{"role": "user", "content": "ping peer"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(
        r1.headers().get("x-request-id").and_then(|v| v.to_str().ok()),
        Some("req-trace-001")
    );
    assert_eq!(
        r1.headers()
            .get("x-rustmesh-routed-node")
            .and_then(|v| v.to_str().ok()),
        Some("rmnode-worker-rtx3090")
    );
    let j1: Value = r1.json().await.unwrap();
    assert_eq!(
        j1["choices"][0]["message"]["content"],
        json!("FROM_WORKER_GPU_QUIC_PEER")
    );
    assert_eq!(
        j1["rustmesh_telemetry"]["execution_mode"],
        json!("quic_encrypted_peer_openai_tunnel")
    );

    // 7. CHAOS TEST: Kill the peer HTTP server mid-flight -> hub MUST transparently fail over to local!
    let _ = peer_kill_tx.send(());
    tokio::time::sleep(Duration::from_millis(60)).await;

    let r2 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-api-key", "mb_test_secret_key_2027")
        .json(&json!({
            "model": "qwen3-14b-peer-warm",
            "messages": [{"role": "user", "content": "survive peer crash"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let j2: Value = r2.json().await.unwrap();
    assert_eq!(
        j2["choices"][0]["message"]["content"],
        json!("FROM_LOCAL_FALLBACK")
    );
    assert_eq!(j2["rustmesh_telemetry"]["failover_attempts"], json!(1));

    // 8. Verify /v1/rustmesh/circuits, /v1/rustmesh/moe-plan, and O1 consistent API key enforcement!
    let unauth_circuits = client
        .get(format!("http://{addr}/v1/rustmesh/circuits"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_circuits.status(), StatusCode::UNAUTHORIZED);

    let circuits: Value = client
        .get(format!("http://{addr}/v1/rustmesh/circuits"))
        .header("x-api-key", "mb_test_secret_key_2027")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(circuits["peer_failovers_total"], json!(1));

    let moe: Value = client
        .post(format!("http://{addr}/v1/rustmesh/moe-plan"))
        .header("x-api-key", "mb_test_secret_key_2027")
        .json(&json!({
            "model_id": "qwen3-235b-a22b-iq4kss",
            "total_model_gb": 118.0,
            "total_layers": 94,
            "active_params_ratio": 0.094,
            "available_vram_gb": 24.0,
            "available_system_ram_gb": 192.0,
            "system_ddr_bandwidth_gbps": 85.0,
            "context_tokens": 32768
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(moe["plan"]["feasible"], json!(true));
    assert!(moe["plan"]["recommended_n_cpu_moe_layers"].as_u64().unwrap() > 50);

    let metrics_txt = client
        .get(format!("http://{addr}/metrics"))
        .header("x-api-key", "mb_test_secret_key_2027")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_txt.contains("rustmesh_request_duration_ms_bucket"));
    assert!(metrics_txt.contains("rustmesh_peer_failovers_total 1"));

    peer_client.close();
}

