use super::*;
use crate::*;

#[tokio::test]
async fn live_magnitude_supervision_attach_status_and_openai_proxy_work() {
    // Spin up a real loopback HTTP server speaking Magnitude's exact `/inference/v1/*` contract
    let mag_app = Router::new()
        .route(
            "/inference/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{"id": "deepseek-v4.1-flash", "object": "model"}]
                }))
            }),
        )
        .route(
            "/inference/v1/chat/completions",
            post(|Json(req): Json<Value>| async move {
                let model = req.get("model").and_then(Value::as_str).unwrap_or("deepseek-v4.1-flash");
                Json(json!({
                    "id": "mag-chat-1",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "MAGNITUDE_3TIER_OK"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
                }))
            }),
        );
    let mag_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mag_port = mag_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(mag_listener, mag_app).await;
    });

    let (addr, client) = spawn_test_daemon().await;

    // 1. Verify `/v1/rustmesh/engines/bootstrap` status schema cleanly with zero network stall
    let boot: Value = client
        .get(format!("http://{addr}/v1/rustmesh/engines/bootstrap"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(boot["ok"], true);
    assert!(boot["bootstrap"]["state"].is_string());

    // 2. Attach live loopback Magnitude server via POST /v1/rustmesh/engines/magnitude/serve
    let serve: Value = client
        .post(format!("http://{addr}/v1/rustmesh/engines/magnitude/serve"))
        .json(&json!({
            "worker_id": "mag-test",
            "model": "deepseek-v4.1-flash",
            "port": mag_port,
            "attach_existing": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(serve["ok"], true, "magnitude serve failed: {serve}");
    assert_eq!(serve["mode"], "attached_loopback");
    assert_eq!(
        serve["worker"]["base_url"],
        format!("http://127.0.0.1:{mag_port}/inference/v1")
    );

    // 3. Confirm GET /v1/rustmesh/engines/magnitude/status sees live models & supervised worker
    let status: Value = client
        .get(format!("http://{addr}/v1/rustmesh/engines/magnitude/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["ok"], true);
    assert_eq!(status["loopback_alive"], true);
    assert_eq!(status["loaded_models"][0], "deepseek-v4.1-flash");

    // 4. Route a real OpenAI /v1/chat/completions request through RustMesh straight to Magnitude!
    let chat: Value = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 16
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        chat["choices"][0]["message"]["content"],
        "MAGNITUDE_3TIER_OK",
        "expected proxied Magnitude response, got: {chat}"
    );

    // 5. Detach cleanly via POST /v1/rustmesh/engines/magnitude/stop
    let stop: Value = client
        .post(format!("http://{addr}/v1/rustmesh/engines/magnitude/stop"))
        .json(&json!({ "worker_id": "mag-test" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stop["ok"], true);
}

#[tokio::test]
async fn gap_b_100_concurrent_sse_streams_kv_metric_routing_backpressure_and_operational_gates() {
    #[cfg(target_os = "macos")]
    crate::prepare_stream_descriptors().unwrap();
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    // 1. Verify cross-engine Prometheus parser across vLLM, SGLang, mistral.rs, and llama.cpp
    let vllm_txt = "\
# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage
vllm:gpu_cache_usage_perc{model_name=\"qwen4\"} 0.94
vllm:num_requests_running{model_name=\"qwen4\"} 8
vllm:num_requests_waiting{model_name=\"qwen4\"} 12
vllm:gpu_prefix_cache_hit_rate 0.87
";
    let vllm_snap = process_supervisor::parse_cross_engine_prometheus_metrics(vllm_txt);
    assert_eq!(vllm_snap.kv_cache_usage_pct, Some(94.0));
    assert_eq!(vllm_snap.requests_running, Some(8));
    assert_eq!(vllm_snap.requests_waiting, Some(12));
    assert_eq!(vllm_snap.prefix_cache_hit_pct, Some(87.0));

    let sglang_txt = "\
sglang:token_usage 0.42
sglang:num_running_reqs 5
sglang:num_queue_reqs 1
sglang:cache_hit_rate 0.91
sglang:gen_throughput 142.5
";
    let sg_snap = process_supervisor::parse_cross_engine_prometheus_metrics(sglang_txt);
    assert_eq!(sg_snap.kv_cache_usage_pct, Some(42.0));
    assert_eq!(sg_snap.requests_running, Some(5));
    assert_eq!(sg_snap.requests_waiting, Some(1));
    assert_eq!(sg_snap.decode_tok_s, Some(142.5));

    let mistral_txt = "\
mistralrs_kv_cache_usage_ratio 0.27
mistralrs_requests_running 3
mistralrs_requests_waiting 0
mistralrs_decode_tok_s 98.4
";
    let mr_snap = process_supervisor::parse_cross_engine_prometheus_metrics(mistral_txt);
    assert_eq!(mr_snap.kv_cache_usage_pct, Some(27.0));
    assert_eq!(mr_snap.requests_running, Some(3));
    assert_eq!(mr_snap.requests_waiting, Some(0));
    assert_eq!(mr_snap.decode_tok_s, Some(98.4));

    // 2. Spin up TWO real loopback high-concurrency replicas (`replica-hot` vLLM vs `replica-cool` SGLang)
    let hot_hits = Arc::new(AtomicUsize::new(0));
    let cool_hits = Arc::new(AtomicUsize::new(0));
    let cool_saturated = Arc::new(AtomicBool::new(false));

    let make_replica = |tag: &'static str, hits: Arc<AtomicUsize>, hot_flag: Arc<AtomicBool>| {
        Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({"object":"list","data":[{"id":"qwen4-concurrent","object":"model"}]}))
                }),
            )
            .route(
                "/metrics",
                get(move || {
                    let hf = Arc::clone(&hot_flag);
                    async move {
                        if hf.load(Ordering::Relaxed) {
                            "vllm:gpu_cache_usage_perc 0.975\nvllm:num_requests_running 16\nvllm:num_requests_waiting 12\n".to_string()
                        } else {
                            "sglang:token_usage 0.18\nsglang:num_running_reqs 1\nsglang:num_queue_reqs 0\nsglang:gen_throughput 128.0\n".to_string()
                        }
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |Json(req): Json<Value>| {
                    let h = Arc::clone(&hits);
                    async move {
                        h.fetch_add(1, Ordering::Relaxed);
                        let wants_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
                        if wants_stream {
                            let sse = format!(
                                "data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{tag}\"}},\"finish_reason\":null}}]}}\n\ndata: [DONE]\n\n"
                            );
                            (
                                StatusCode::OK,
                                [(header::CONTENT_TYPE, "text/event-stream")],
                                sse,
                            )
                                .into_response()
                        } else {
                            Json(json!({
                                "id": "c1",
                                "object": "chat.completion",
                                "model": "qwen4-concurrent",
                                "choices": [{
                                    "index": 0,
                                    "message": {"role": "assistant", "content": tag},
                                    "finish_reason": "stop"
                                }],
                                "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}
                            }))
                            .into_response()
                        }
                    }
                }),
            )
    };

    let hot_always = Arc::new(AtomicBool::new(true));
    let hot_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hot_port = hot_listener.local_addr().unwrap().port();
    let hot_router = make_replica("HOT_REPLICA", Arc::clone(&hot_hits), hot_always);
    tokio::spawn(async move {
        let _ = axum::serve(hot_listener, hot_router).await;
    });

    let cool_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cool_port = cool_listener.local_addr().unwrap().port();
    let cool_router = make_replica(
        "COOL_REPLICA",
        Arc::clone(&cool_hits),
        Arc::clone(&cool_saturated),
    );
    tokio::spawn(async move {
        let _ = axum::serve(cool_listener, cool_router).await;
    });

    let (addr, client) = spawn_test_daemon().await;

    // Attach BOTH replicas via POST /v1/rustmesh/engines/high-concurrency/serve
    for (wid, eng, p) in [
        ("replica-a-hot", "wsl_vllm", hot_port),
        ("replica-b-cool", "wsl_sglang", cool_port),
    ] {
        let r: Value = client
            .post(format!("http://{addr}/v1/rustmesh/engines/high-concurrency/serve"))
            .json(&json!({
                "worker_id": wid,
                "engine": eng,
                "model": "qwen4-concurrent",
                "port": p,
                "attach_existing": true
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r["ok"], true, "failed attaching {wid}: {r}");
    }

    // Trigger live Prometheus scrape across both replicas
    let scraped: Value = client
        .post(format!("http://{addr}/v1/rustmesh/workers/metrics/refresh"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(scraped["scraped_workers"], 2);

    // 3. KV-Pressure Load Balancing: fire 12 requests -> ALL MUST route to `replica-b-cool` (18% KV vs 97.5% KV)!
    for i in 0..12 {
        let resp: Value = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .header("x-rustmesh-project", "kv-balance-test")
            .json(&json!({
                "model": "qwen4-concurrent",
                "messages": [{"role": "user", "content": format!("req-{i}")}],
                "temperature": 0.7
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(resp["choices"][0]["message"]["content"], "COOL_REPLICA");
    }
    assert_eq!(hot_hits.load(Ordering::Relaxed), 0, "hot 97.5% KV replica must not be chosen over 18% KV replica");
    assert_eq!(cool_hits.load(Ordering::Relaxed), 12);

    // 4. Graceful HTTP 429 + Retry-After Backpressure + Tier-0 Realtime Preemption!
    cool_saturated.store(true, Ordering::Relaxed);
    let _: Value = client
        .post(format!("http://{addr}/v1/rustmesh/workers/metrics/refresh"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let batch_resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-rustmesh-priority", "tier2_background_batch")
        .header("x-rustmesh-privacy", "local-only")
        .json(&json!({
            "model": "qwen4-concurrent",
            "messages": [{"role": "user", "content": "batch-when-full"}],
            "temperature": 0.7
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(batch_resp.status(), reqwest::StatusCode::TOO_MANY_REQUESTS);
    assert!(batch_resp.headers().contains_key(header::RETRY_AFTER));

    // Tier-0 realtime STILL preempts and succeeds (threshold 99.0% > 97.5%)!
    let rt_resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-rustmesh-priority", "tier0_realtime")
        .header("x-rustmesh-privacy", "local-only")
        .json(&json!({
            "model": "qwen4-concurrent",
            "messages": [{"role": "user", "content": "realtime-preempt"}],
            "temperature": 0.7
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(rt_resp.status(), reqwest::StatusCode::OK);

    // 5. 100-Concurrent-SSE-Stream Operational Stress Gate (mixed priorities + Sticky KV + /livez)!
    cool_saturated.store(false, Ordering::Relaxed);
    let _: Value = client
        .post(format!("http://{addr}/v1/rustmesh/workers/metrics/refresh"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let mut handles = Vec::with_capacity(100);
    for i in 0..100usize {
        let c = client.clone();
        let prio = match i % 3 {
            0 => "tier0_realtime",
            1 => "tier1_foreground_project",
            _ => "tier2_background_batch",
        };
        handles.push(tokio::spawn(async move {
            if i % 10 == 0 {
                let lz = c.get(format!("http://{addr}/livez")).send().await.unwrap();
                assert_eq!(lz.status(), reqwest::StatusCode::OK);
            }
            let r = c
                .post(format!("http://{addr}/v1/chat/completions"))
                .header("x-rustmesh-project", format!("swarm-app-{}", i % 5))
                .header("x-rustmesh-priority", prio)
                .header("x-rustmesh-privacy", "local-only")
                .json(&json!({
                    "model": "qwen4-concurrent",
                    "stream": true,
                    "prompt_cache_key": format!("session-{}", i % 4),
                    "messages": [{"role": "user", "content": format!("stream-turn-{i}")}],
                    "temperature": 0.7
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), reqwest::StatusCode::OK, "stream {i} failed");
            let body = r.text().await.unwrap();
            assert!(body.contains("COOL_REPLICA") && body.contains("[DONE]"), "stream {i} incomplete: {body}");
        }));
    }
    for h in handles {
        h.await.unwrap();
    }
    assert_eq!(cool_hits.load(Ordering::Relaxed), 112);

    let rt: Value = client
        .get(format!("http://{addr}/v1/rustmesh/telemetry/runtime"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rt["summary"]["event_loop_stalls_over_50ms"], 0);
}

#[test]
fn adaptive_worker_ready_timeout_scales_with_rpc_peers_and_honors_override() {
    let base = crate::routes_mesh::compute_adaptive_worker_ready_timeout_secs("nonexistent.gguf", 0, None);
    assert!(base >= 120, "Cold CUDA JIT + SSD load requires >=120s base timeout, got {base}");
    let rpc1 = crate::routes_mesh::compute_adaptive_worker_ready_timeout_secs("nonexistent.gguf", 1, None);
    assert_eq!(rpc1, base + 60);
    let rpc2 = crate::routes_mesh::compute_adaptive_worker_ready_timeout_secs("nonexistent.gguf", 2, None);
    assert_eq!(rpc2, base + 120);
    assert_eq!(
        crate::routes_mesh::compute_adaptive_worker_ready_timeout_secs("nonexistent.gguf", 0, Some(300)),
        300
    );
    assert_eq!(
        crate::routes_mesh::compute_adaptive_worker_ready_timeout_secs("nonexistent.gguf", 0, Some(5)),
        15
    );
}

#[tokio::test]
async fn loopback_dns_rebinding_and_cross_origin_csrf_guard_blocks_browser_attacks() {
    let (addr, client) = spawn_test_daemon().await;

    // The gateway serves an API only. Retain response protections for SDK clients.
    let api_resp = client.get(format!("http://{addr}/health")).send().await.unwrap();
    assert_eq!(api_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        api_resp
            .headers()
            .get("x-frame-options")
            .and_then(|v| v.to_str().ok()),
        Some("DENY")
    );
    assert_eq!(
        api_resp
            .headers()
            .get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );

    // 2. Same-origin loopback browser request -> 200 OK
    let same_origin = client
        .get(format!("http://{addr}/health"))
        .header("Origin", format!("http://{addr}"))
        .send()
        .await
        .unwrap();
    assert_eq!(same_origin.status(), reqwest::StatusCode::OK);

    // 3. Cross-origin browser CSRF (`Origin: https://evil.example` and `Origin: null`) -> 403 Forbidden
    for bad_origin in ["https://evil.example", "http://attacker.lan:8080", "null"] {
        let blocked = client
            .post(format!("http://{addr}/v1/rustmesh/operator/thresholds"))
            .header("Origin", bad_origin)
            .json(&json!({"auto_self_heal_enabled": false}))
            .send()
            .await
            .unwrap();
        assert_eq!(
            blocked.status(),
            reqwest::StatusCode::FORBIDDEN,
            "Origin '{bad_origin}' must be blocked by loopback CSRF guard"
        );
    }

    // 4. DNS-rebinding attack (`Host: evil.example:11435` / `Host: 127.0.0.1.evil.example`) -> 403 Forbidden
    for rebind_host in ["evil.example:11435", "127.0.0.1.evil.example:11435"] {
        let blocked = client
            .get(format!("http://{addr}/v1/models"))
            .header("Host", rebind_host)
            .send()
            .await
            .unwrap();
        assert_eq!(
            blocked.status(),
            reqwest::StatusCode::FORBIDDEN,
            "DNS-rebinding Host '{rebind_host}' must be rejected"
        );
    }

    let policy = api_resp.headers()[header::CONTENT_SECURITY_POLICY].to_str().unwrap();
    assert!(policy.contains("default-src 'none'") && policy.contains("frame-ancestors 'none'"));
    assert!(!policy.contains("unsafe-inline"));

    // 6. Cross-port loopback Origin (e.g. rogue local dev server on another port) must be blocked
    //    on BOTH mutating POST requests and WebSocket upgrades (CSWSH protection), while same-origin
    //    (exact host + port) and native clients (no Origin header) remain allowed.
    let rogue_port = if addr.port() == 3000 { 3001 } else { 3000 };
    let cross_port_origin = format!("http://127.0.0.1:{rogue_port}");
    let blocked_post = client
        .post(format!("http://{addr}/v1/rustmesh/operator/thresholds"))
        .header("Origin", &cross_port_origin)
        .json(&json!({"auto_self_heal_enabled": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        blocked_post.status(),
        reqwest::StatusCode::FORBIDDEN,
        "Cross-port loopback Origin '{cross_port_origin}' must be blocked on mutating POST"
    );

    let blocked_ws = client
        .get(format!("http://{addr}/v1/rustmesh/ws"))
        .header("Origin", &cross_port_origin)
        .header("Connection", "Upgrade")
        .header("Upgrade", "websocket")
        .send()
        .await
        .unwrap();
    assert_eq!(
        blocked_ws.status(),
        reqwest::StatusCode::FORBIDDEN,
        "Cross-port loopback Origin '{cross_port_origin}' must be blocked on WebSocket upgrade (CSWSH)"
    );

    let same_origin_post = client
        .post(format!("http://{addr}/v1/rustmesh/operator/config"))
        .header("Origin", format!("http://{addr}"))
        .json(&json!({"auto_self_heal_enabled": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(same_origin_post.status(), reqwest::StatusCode::OK);

    let native_no_origin_post = client
        .post(format!("http://{addr}/v1/rustmesh/operator/config"))
        .json(&json!({"auto_self_heal_enabled": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(native_no_origin_post.status(), reqwest::StatusCode::OK);
}

#[test]
fn local_only_privacy_filters_wan_and_tailscale_peers_while_keeping_lan_peers() {
    let mk_peer = |route: &str, interconnect: InterconnectTier| -> rustmesh_net::ConnectedPeerRecord {
        rustmesh_net::ConnectedPeerRecord {
            node: EnrolledMeshNode {
                node_id: format!("peer-{route}"),
                hostname: "test-peer".to_string(),
                os_family: "linux".to_string(),
                arch: "x86_64".to_string(),
                accelerator_vendor: "nvidia".to_string(),
                gpu_model: "RTX 3090".to_string(),
                total_vram_or_uma_mib: 24_576,
                usable_vram_mib: 20_000,
                mem_bandwidth_gbps: 936.0,
                fp16_tflops: 71.0,
                interconnect,
                rtt_ms: 1.2,
                link_bandwidth_gbps: 1.0,
                supports_bar1_p2p: false,
                supports_tb5_rdma_jaccl: false,
                available_engines: vec!["llama_server".into()],
                warm_models: vec!["test-model".into()],
                encrypted_tunnel_ready: true,
                polite_vram_cap_pct: 85,
                last_seen_epoch_s: 0,
            },
            remote_addr: "192.168.1.50:11436".to_string(),
            connection_route: route.to_string(),
            auth_verified: true,
            local_rpc_tunnel_endpoint: None,
            local_openai_tunnel_base_url: Some("http://127.0.0.1:41000/v1".to_string()),
            remote_rpc_port: None,
            remote_openai_port: Some(11434),
            gpu_temp_c: 50,
            gpu_power_w: 120,
            gpu_util_pct: 10,
            pcie_gen_cur: 4,
            pcie_gen_max: 4,
            pcie_width_cur: 16,
            pcie_width_max: 16,
            gpu_power_limit_w: 350,
            gpu_power_max_w: 350,
            quic_cwnd_bytes: 0,
            quic_send_window_bytes: None,
            quic_lost_packets: 0,
            quic_non_probe_packets: None,
            quic_flow_bytes_per_second: None,
            packet_loss_ratio: None,
            quic_rates: Default::default(),
            quic_meter: Default::default(),
            quic_congestion_events: 0,
            quic_sent_bytes: 0,
            quic_recv_bytes: 0,
            rpc_compression: Default::default(),
            active_requests: 0,
            connected_at_epoch_s: 0,
            last_heartbeat_epoch_s: 0,
            last_tunnel_error: None,
            last_rpc_tunnel_error: None,
            last_http_tunnel_error: None,
            system_inventory: None,
            llama_cpp_build: None,
            gpus: Vec::new(),
            heartbeat_age_s: 0,
            stale: false,
        }
    };

    for off_lan_route in ["wan_public", "quic_wan", "tailscale_encrypted_wan", "tailscale"] {
        assert!(routes_inference::is_off_lan_peer_route(off_lan_route));
        let peer = mk_peer(off_lan_route, InterconnectTier::WiredLan1GbE);
        assert!(
            !routes_inference::peer_allowed_for_privacy(&peer, true),
            "Off-LAN route '{off_lan_route}' must be excluded when local_only=true"
        );
        assert!(
            routes_inference::peer_allowed_for_privacy(&peer, false),
            "Off-LAN route '{off_lan_route}' must remain eligible when local_only=false"
        );
    }

    for lan_route in ["home_lan", "lan", "direct_ethernet", "local_hub"] {
        assert!(!routes_inference::is_off_lan_peer_route(lan_route));
        let peer = mk_peer(lan_route, InterconnectTier::WiredLan1GbE);
        assert!(routes_inference::peer_allowed_for_privacy(&peer, true));
    }

    let wifi_lan_peer = mk_peer("home_lan", InterconnectTier::WifiOrWanOverlay);
    assert!(routes_inference::peer_allowed_for_privacy(&wifi_lan_peer, true));
    let wan_overlay_peer = mk_peer("wan_overlay", InterconnectTier::WifiOrWanOverlay);
    assert!(!routes_inference::peer_allowed_for_privacy(&wan_overlay_peer, true));
}

