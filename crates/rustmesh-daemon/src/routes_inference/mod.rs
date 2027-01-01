//! OpenAI (`/v1/models`, `/v1/chat/completions` + SSE streaming, `/v1/embeddings`) and
//! Anthropic Messages (`/v1/messages`) Inference Gateway Routes.

mod chat_streaming_and_routing;
mod embeddings_and_anthropic;
mod models_and_sse;
pub(crate) mod prompt_sizing;

pub(crate) use embeddings_and_anthropic::*;
pub(crate) use models_and_sse::*;

use crate::*;
use chat_streaming_and_routing::{
    build_multi_objective_chat_failover_chain, rescue_swallowed_thinking_response_if_needed,
    stream_sse_chat_response, LeaseDropGuard, RouteAttempt, WorkloadActivityGuard,
};

/// Unknown routes cannot establish locality. Only accept the registry's
/// explicit local route classes when a client requires local-only inference.
pub(crate) fn is_off_lan_peer_route(connection_route: &str) -> bool {
    !matches!(connection_route, "local_hub" | "loopback" | "lan" | "home_lan" | "direct_ethernet")
}

/// Returns true if a remote OpenAI tunnel peer is allowed under the caller's `local_only` privacy policy.
/// When `local_only` is true, permits only verified local route classes (`local_hub`, `loopback`,
/// `lan`, `home_lan`, `direct_ethernet`) with LAN-class latency (`!is_wan_link`), including
/// private home-LAN Wi-Fi peers (`InterconnectTier::WifiOrWanOverlay` over `home_lan`), while
/// strictly fail-closing WAN, Tailscale, relay, high-RTT WAN-overlay, and unknown routes.
pub(crate) fn peer_allowed_for_privacy(
    peer: &rustmesh_net::ConnectedPeerRecord,
    local_only: bool,
) -> bool {
    if !peer.auth_verified || peer.stale {
        return false;
    }
    if !local_only {
        return true;
    }
    !is_off_lan_peer_route(&peer.connection_route)
        && !rustmesh_core::wan_split_planner::is_wan_link(&peer.connection_route, peer.node.rtt_ms)
}

#[test]
fn local_only_allows_home_lan_wifi_and_blocks_wan_or_tailscale() {
    let make_peer = |route: &str, interconnect: rustmesh_core::InterconnectTier| {
        rustmesh_net::ConnectedPeerRecord {
            node: rustmesh_core::EnrolledMeshNode {
                node_id: format!("peer-{route}"),
                hostname: "test-peer".to_string(),
                os_family: "windows".to_string(),
                arch: "x86_64".to_string(),
                accelerator_vendor: "nvidia".to_string(),
                gpu_model: "RTX".to_string(),
                total_vram_or_uma_mib: 16_384,
                usable_vram_mib: 12_288,
                mem_bandwidth_gbps: 500.0,
                fp16_tflops: 80.0,
                interconnect,
                rtt_ms: 2.0,
                link_bandwidth_gbps: 1.0,
                supports_bar1_p2p: false,
                supports_tb5_rdma_jaccl: false,
                available_engines: vec!["llama_server".to_string()],
                warm_models: vec!["test-model".to_string()],
                encrypted_tunnel_ready: true,
                polite_vram_cap_pct: 85,
                last_seen_epoch_s: 0,
            },
            remote_addr: "127.0.0.1:11436".to_string(),
            connection_route: route.to_string(),
            auth_verified: true,
            local_rpc_tunnel_endpoint: None,
            local_openai_tunnel_base_url: Some("http://127.0.0.1:41000/v1".to_string()),
            remote_rpc_port: None,
            remote_openai_port: Some(11434),
            gpu_temp_c: 50,
            gpu_power_w: 100,
            gpu_util_pct: 10,
            pcie_gen_cur: 4,
            pcie_gen_max: 4,
            pcie_width_cur: 16,
            pcie_width_max: 16,
            gpu_power_limit_w: 300,
            gpu_power_max_w: 300,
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

    // Home LAN Wi-Fi peer (RFC1918 `home_lan` + `WifiOrWanOverlay`) MUST pass `local_only`
    let wifi_lan = make_peer("home_lan", rustmesh_core::InterconnectTier::WifiOrWanOverlay);
    assert!(peer_allowed_for_privacy(&wifi_lan, true));
    assert!(peer_allowed_for_privacy(&wifi_lan, false));

    // Direct ethernet / LAN / loopback / local_hub also pass
    for local_route in ["local_hub", "loopback", "lan", "direct_ethernet"] {
        let p = make_peer(local_route, rustmesh_core::InterconnectTier::WiredLan2_5GbE);
        assert!(peer_allowed_for_privacy(&p, true), "expected local route '{local_route}' to pass");
    }

    // Off-LAN / WAN / Tailscale / relay / unknown MUST fail closed under `local_only`
    for off_lan_route in ["wan_public", "tailscale_encrypted_wan", "tailscale", "relay", "wan_overlay", "unknown", ""] {
        let p = make_peer(off_lan_route, rustmesh_core::InterconnectTier::WifiOrWanOverlay);
        assert!(
            !peer_allowed_for_privacy(&p, true),
            "expected off-LAN route '{off_lan_route}' to be blocked under local_only"
        );
        assert!(peer_allowed_for_privacy(&p, false));
    }
}

// A loopback server can itself be a multi-host RPC client. Restrict all
// downstream tunnels before replica scoring, including explicit worker IDs.
// An empty set still permits local CPU/GPU workers. Missing peers fail closed.
pub(crate) fn local_rpc_routes(
    st: &DaemonState,
    local_only: bool,
) -> Option<std::collections::HashSet<String>> {
    local_only.then(|| local_rpc_endpoints(st.mesh_hub.registry.list_peers()))
}

fn local_rpc_endpoints(
    peers: Vec<rustmesh_net::ConnectedPeerRecord>,
) -> std::collections::HashSet<String> {
    peers.into_iter()
        .filter(|p| peer_allowed_for_privacy(p, true) && p.last_rpc_tunnel_error.is_none())
        .filter_map(|p| p.local_rpc_tunnel_endpoint)
        .collect()
}

#[test]
#[ignore = "requires real authenticated local and WAN RPC tunnels"]
fn local_only_excludes_live_wan_tunnels() -> Result<(), Box<dyn std::error::Error>> {
    let peers: Vec<rustmesh_net::ConnectedPeerRecord> =
        serde_json::from_str(&std::env::var("RUSTMESH_TEST_PEERS")?)?;
    let endpoints = local_rpc_endpoints(peers.clone());
    assert!(!endpoints.is_empty());
    let mut excluded = 0;
    for peer in &peers {
        if let Some(endpoint) = &peer.local_rpc_tunnel_endpoint {
            if is_off_lan_peer_route(&peer.connection_route) {
                assert!(!endpoints.contains(endpoint));
                excluded += 1;
            }
            if endpoints.contains(endpoint) {
                assert!(peer.auth_verified && !peer.stale && peer.last_rpc_tunnel_error.is_none());
                assert!(peer_allowed_for_privacy(peer, true));
            }
        }
    }
    assert!(excluded > 0);
    println!("Local RPC routes={} excluded WAN routes={excluded}", endpoints.len());
    Ok(())
}

/// Returns `true` when any message `content` array carries multimodal image content
/// (OpenAI `image_url`, Responses `input_image`, Anthropic `image`, or image `source` blocks).
pub(crate) fn request_contains_vision_input(payload: &Value) -> bool {
    let Some(msgs) = payload.get("messages").and_then(Value::as_array) else {
        return false;
    };
    for m in msgs {
        let Some(arr) = m.get("content").and_then(Value::as_array) else {
            continue;
        };
        for blk in arr {
            if let Some(ty) = blk.get("type").and_then(Value::as_str) {
                if matches!(ty, "image_url" | "input_image" | "image") {
                    return true;
                }
            }
            if blk.get("image_url").is_some() {
                return true;
            }
            if let Some(src) = blk.get("source").and_then(Value::as_object) {
                let is_img_media = src
                    .get("media_type")
                    .and_then(Value::as_str)
                    .is_some_and(|mt| mt.trim().to_ascii_lowercase().starts_with("image/"));
                let is_img_kind = src
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.eq_ignore_ascii_case("base64") || t.eq_ignore_ascii_case("url"));
                if is_img_media || (is_img_kind && src.get("data").or_else(|| src.get("url")).is_some()) {
                    return true;
                }
            }
        }
    }
    false
}

#[test]
fn request_contains_vision_input_distinguishes_text_and_multimodal_blocks() {
    let text_only = json!({
        "model": "rustmesh-auto",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello world"},
            {"role": "user", "content": [{"type": "text", "text": "Plain array text"}]}
        ]
    });
    assert!(!request_contains_vision_input(&text_only));

    let openai_image = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]
        }]
    });
    assert!(request_contains_vision_input(&openai_image));

    let responses_input_image = json!({
        "messages": [{
            "role": "user",
            "content": [{"type": "input_image", "image_url": "https://example.invalid/a.png"}]
        }]
    });
    assert!(request_contains_vision_input(&responses_input_image));

    let anthropic_image = json!({
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}
            }]
        }]
    });
    assert!(request_contains_vision_input(&anthropic_image));
}

/// Extracts plain text across both string `content` AND OpenAI/Anthropic multimodal structured
/// content arrays (`[{"type":"text","text":"..."}]`) plus tool-call JSON arguments (`P0-09` fix).
pub(crate) fn extract_all_prompt_text(payload: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(sys) = payload.get("system") {
        match sys {
            Value::String(s) if !s.is_empty() => parts.push(s.clone()),
            Value::Array(arr) => {
                for blk in arr {
                    if let Some(t) = blk.get("text").and_then(Value::as_str) {
                        if !t.is_empty() {
                            parts.push(t.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(msgs) = payload.get("messages").and_then(Value::as_array) {
        for m in msgs {
            if let Some(content) = m.get("content") {
                match content {
                    Value::String(s) if !s.is_empty() => parts.push(s.clone()),
                    Value::Array(arr) => {
                        for blk in arr {
                            if let Some(t) = blk
                                .get("text")
                                .or_else(|| blk.get("input_text"))
                                .and_then(Value::as_str)
                            {
                                if !t.is_empty() {
                                    parts.push(t.to_string());
                                }
                            } else if blk
                                .get("type")
                                .and_then(Value::as_str)
                                .is_some_and(|t| matches!(t, "image_url" | "input_image" | "image"))
                                || blk.get("image_url").is_some()
                            {
                                // Reserve ~256 visual tokens per image block in token estimation
                                parts.push("[image_block_256_tokens]".repeat(42));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    if let Some(args) = tc.pointer("/function/arguments").and_then(Value::as_str) {
                        if !args.is_empty() {
                            parts.push(args.to_string());
                        }
                    }
                }
            }
        }
    }
    parts.join("\n")
}

const CHAT_ATTEMPTS: usize = 3;
const CHAT_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(180);
const CHAT_RECOVERY_TIMEOUT: Duration = Duration::from_secs(45);
const MAX_CHAT_SLO_MS: u64 = 30 * 60 * 1_000;
const TRANSIENT_UPSTREAM_RETRY_BACKOFFS_MS: [u64; 2] = [150, 400];

/// Returns true ONLY for transient upstream HTTP statuses (`503`, `502`, `504`, `429`) safe to
/// retry before response headers are sent to the client. Non-transient `4xx` (`400`, `401`, `403`,
/// `404`, `413`, `422`) and `500`/`501` are never retried on the same target.
pub(crate) fn is_transient_upstream_retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::BAD_GATEWAY
            | StatusCode::GATEWAY_TIMEOUT
            | StatusCode::TOO_MANY_REQUESTS
    )
}

/// Returns true for transient pre-response transport failures (connection refused, stale keep-alive
/// close, connection reset before response headers), while strictly excluding full timeouts and
/// non-transient builder/redirect errors.
pub(crate) fn is_transient_upstream_transport_error(err: &reqwest::Error) -> bool {
    !err.is_timeout()
        && !err.is_builder()
        && !err.is_redirect()
        && (err.is_connect() || err.is_request() || err.is_body())
}

/// Returns the bounded backoff delay for `retry_idx` (`0 => 150ms`, `1 => 400ms`, `>= 2 => None`)
/// only when `remaining_budget` comfortably exceeds the backoff plus a 250ms dispatch margin.
pub(crate) fn should_retry_transient_upstream(
    retry_idx: usize,
    remaining_budget: Option<Duration>,
) -> Option<Duration> {
    let delay_ms = *TRANSIENT_UPSTREAM_RETRY_BACKOFFS_MS.get(retry_idx)?;
    let delay = Duration::from_millis(delay_ms);
    let rem = remaining_budget?;
    (rem > delay + Duration::from_millis(250)).then_some(delay)
}

// reqwest's timeout covers the entire SSE body. Long, explicitly budgeted
// requests share one deadline across queueing, generation and retries. Retain
// the existing per-hop timeout for ordinary interactive clients.
fn chat_attempt_budget(slo_ms: u64, elapsed: Duration) -> Option<Duration> {
    let requested = Duration::from_millis(slo_ms.min(MAX_CHAT_SLO_MS));
    if requested <= CHAT_ATTEMPT_TIMEOUT {
        return Some(CHAT_ATTEMPT_TIMEOUT);
    }
    requested.checked_sub(elapsed).filter(|left| !left.is_zero())
}

#[test]
fn long_chat_budget_counts_queue_and_retries_once() {
    let ceiling = Duration::from_millis(MAX_CHAT_SLO_MS);
    let ordinary_ms = CHAT_ATTEMPT_TIMEOUT.as_millis() as u64;
    assert_eq!(chat_attempt_budget(ordinary_ms, CHAT_ATTEMPT_TIMEOUT), Some(CHAT_ATTEMPT_TIMEOUT));
    assert_eq!(chat_attempt_budget(u64::MAX, Duration::ZERO), Some(ceiling));
    for elapsed in [CHAT_ATTEMPT_TIMEOUT, CHAT_ATTEMPT_TIMEOUT * CHAT_ATTEMPTS as u32] {
        assert_eq!(chat_attempt_budget(MAX_CHAT_SLO_MS, elapsed), Some(ceiling - elapsed));
    }
    assert_eq!(chat_attempt_budget(MAX_CHAT_SLO_MS, ceiling), None);
    assert_eq!(chat_attempt_budget(MAX_CHAT_SLO_MS, Duration::MAX), None);
}

fn matches_worker_pin(
    target: Option<&process_supervisor::RoutedWorkerTarget>,
    pid: u32,
    id: Option<&str>,
    alias: Option<&str>,
) -> bool {
    target.is_some_and(|t| {
        t.pid == pid && id == Some(t.worker_id.as_str()) && alias == Some(t.served_model_alias.as_str())
    })
}

#[test]
#[ignore = "requires two different supervised processes from the live gateway"]
fn worker_pin_requires_the_same_live_process_and_alias() -> Result<(), Box<dyn std::error::Error>> {
    let workers: Vec<process_supervisor::RoutedWorkerTarget> =
        serde_json::from_str(&std::env::var("RUSTMESH_TEST_WORKERS")?)?;
    let a = &workers[0];
    let b = &workers[1];
    assert_ne!(a.pid, b.pid);
    assert_ne!(a.served_model_alias, b.served_model_alias);
    let id = Some(a.worker_id.as_str());
    let alias = Some(a.served_model_alias.as_str());
    assert!(matches_worker_pin(Some(a), a.pid, id, alias));
    assert!(!matches_worker_pin(None, a.pid, id, alias));
    assert!(!matches_worker_pin(Some(a), b.pid, id, alias));
    assert!(!matches_worker_pin(Some(a), a.pid, Some(&b.worker_id), alias));
    assert!(!matches_worker_pin(Some(a), a.pid, id, Some(&b.served_model_alias)));
    Ok(())
}

pub(crate) async fn v1_chat_completions_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(mut payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let _lf_normalised_msgs = normalize_payload_crlf_to_lf(&mut payload);
    let t0 = Instant::now();
    let request_id = resolve_request_id(&headers);
    let local_only = is_local_only_requested(&headers);
    let wants_stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let project_id = headers
        .get("x-rustmesh-project")
        .or_else(|| headers.get("x-meshborne-project"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("interactive")
        .to_string();
    let explicit_worker_id = headers
        .get("x-rustmesh-worker-id")
        .or_else(|| headers.get("x-rustmesh-worker"))
        .or_else(|| headers.get("x-meshborne-worker-id"))
        .or_else(|| headers.get("x-meshborne-worker"))
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    // A worker name may be reused during a queued request. An interactive
    // measurement must either reach the selected process and alias or fail.
    let pinned_pid = match headers.get("x-rustmesh-worker-pid") {
        None => None,
        Some(value) => {
            let pid = value.to_str().ok().and_then(|s| s.parse::<u32>().ok());
            let Some(pid) = pid.filter(|&pid| {
                pid != 0 && explicit_worker_id.as_deref().is_some_and(|id| !id.trim().is_empty())
                    && payload.get("model").and_then(Value::as_str).is_some_and(|m| !m.trim().is_empty())
            }) else {
                return (StatusCode::BAD_REQUEST, Json(json!({
                    "ok": false, "request_id": request_id,
                    "error": "A pinned chat requires a worker ID, positive process ID and model alias.",
                }))).into_response();
            };
            Some(pid)
        }
    };
    let (default_priority, default_slo_ms) = resolve_project_default_policy(&project_id);
    let priority = headers
        .get("x-rustmesh-priority")
        .or_else(|| headers.get("x-meshborne-priority"))
        .and_then(|v| v.to_str().ok())
        .map(ProjectPriorityTier::from_str_lossy)
        .unwrap_or(default_priority);
    let slo_budget_ms = headers
        .get("x-rustmesh-slo-ms")
        .or_else(|| headers.get("x-meshborne-slo-ms"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(default_slo_ms)
        .clamp(250, MAX_CHAT_SLO_MS);

    let priority_label = match priority {
        ProjectPriorityTier::Tier0Realtime => "tier0_realtime",
        ProjectPriorityTier::Tier1ForegroundProject => "tier1_foreground_project",
        ProjectPriorityTier::Tier2BackgroundBatch => "tier2_background_batch",
    };
    let begin_workload = |model: &str, route: &str| {
        if let Ok(mut w) = st.workloads.lock() {
            w.start(&request_id, &project_id, priority_label, model, route, wants_stream);
        }
        crate::ws_stream::invalidate_ws_snapshot_cache();
        let _ = st.ws_notify.send(());
        WorkloadActivityGuard {
            workloads: Arc::clone(&st.workloads),
            ws_notify: st.ws_notify.clone(),
            request_id: request_id.clone(),
            started_at: t0,
            finished: false,
        }
    };

    // Reserve the namespace even when offline. Never retry hosted work on
    // another provider, put it in the local cache or count it as pooled GPU work.
    if payload.get("model").and_then(Value::as_str).is_some_and(|s| s.starts_with("cloud/")) {
        return crate::attached_endpoints::chat(
            &headers, &project_id, payload, local_only || explicit_worker_id.is_some(),
            Duration::from_millis(slo_budget_ms),
            |alias, service| {
                let guard = begin_workload(alias, service);
                Box::new(move |ok, tokens| guard.finish_with(
                    tokens.unwrap_or_default(), if ok { "OK" } else { "CLOSED" },
                ))
            },
        ).await;
    }

    // Track in-flight status immediately upon entering the gateway (before queue wait,
    // JIT autoload, prompt sizing, or upstream streaming) so Studio and `/compute-state`
    // reflect live in-flight count without delay and automatically decrement on drop.
    let mut workload_guard = Some(begin_workload(
        payload.get("model").and_then(Value::as_str).unwrap_or("rustmesh-auto"),
        &st.mesh_hub.identity.node_id,
    ));

    // Zero-stall cached async telemetry (no per-request nvidia-smi subprocess!)
    let tel = st.telemetry_rx.borrow().clone();
    let free_mib = tel.free_vram_mib;
    let residents = tel.warm_residents.clone();

    // Size the request the worker actually receives. Reasoning policy can
    // change the template as well as the number of reply tokens reserved.
    rustmesh_core::normalize_reasoning_request_budget(&mut payload);
    let prompt_concat: String = extract_all_prompt_text(&payload);
    let prompt_tokens_est = ((prompt_concat.len() / 4) as u32).max(32);
    let reply_limit = payload
        .get("max_tokens")
        .or_else(|| payload.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .map(|n| n.clamp(1, u64::from(u32::MAX)) as u32);
    // Without a supplied limit the planner still budgets for a typical
    // reply. An existing slot need only have room to start generating.
    let requested_output = reply_limit.unwrap_or(512);
    // max_tokens is a generation ceiling, not a reservation. The worker
    // enforces its real context policy; never shorten the caller's request.
    let minimum_reply = 1;
    let max_output_est = requested_output.clamp(32, 16_384);
    let est_turn_vram_mib = (((prompt_tokens_est + max_output_est) as u64) * 96 / 1_024).max(128);
    let strict_schema = payload.get("response_format").is_some();

    // =========================================================================
    // ORDERED CHAOS ADMISSION GATE: OSDI '24 VTC + FastServe Skip-Join MLFQ
    // + SoCC '24 QLM/EDF + NSDI '11 DRF + Starvation-Free Aging + AIMD Control
    // =========================================================================
    let healthy_cluster_gpus = 1usize.saturating_add(
        st.mesh_hub
            .registry
            .list_peers()
            .into_iter()
            .filter(|p| !p.stale && p.auth_verified)
            .count(),
    );
    let (ticket_id, rx_dispatch) = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        eng.ordered_chaos
            .aimd
            .sync_cluster_gpu_capacity(healthy_cluster_gpus);
        let ticket = match eng.ordered_chaos.enqueue_turn(
            &project_id,
            priority,
            prompt_tokens_est,
            max_output_est,
            est_turn_vram_mib,
            slo_budget_ms,
            now_epoch_ms(),
        ) {
            Ok(t) => t,
            Err(reason) => {
                return (
                    StatusCode::TOO_MANY_REQUESTS,
                    [(header::RETRY_AFTER, "1")],
                    Json(json!({
                        "ok": false,
                        "request_id": request_id,
                        "error": reason,
                        "retry_after_seconds": 1,
                    })),
                )
                    .into_response();
            }
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        st.queue_waiters
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(ticket.ticket_id, tx);
        (ticket.ticket_id, rx)
    };
    let mut pending = PendingDispatch {
        engine: &st.engine,
        waiters: &st.queue_waiters,
        ticket_id,
        receiver: rx_dispatch,
        claimed: false,
    };
    dispatch_waiting_turns(&st.engine, &st.queue_waiters);

    let dispatch_decision = match tokio::time::timeout(
        Duration::from_millis(slo_budget_ms.max(15_000)),
        &mut pending.receiver,
    ).await {
        Ok(Ok(dec)) => dec,
        _ => return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "ok": false,
                "request_id": request_id,
                "error": "ORDERED_CHAOS_QUEUE_TIMEOUT: request exceeded queue wait deadline.",
            })),
        ).into_response(),
    };
    pending.claimed = true;
    drop(pending);

    let slot_guard = OrderedChaosSlotGuard {
        state: st.clone(),
        ticket_id,
        slo_budget_ms,
        started_at: t0,
        completed: false,
    };
    let current_aimd_limit = st
        .engine
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .ordered_chaos
        .aimd
        .current_limit;
    let now_s = now_epoch_s();

    // Peek managed worker route & estimate BEFORE acquiring `st.engine` mutex (`P1-14` lock un-nesting
    // & zero double-increment of `requests_served`!).
    let allowed_rpc = local_rpc_routes(&st, local_only);
    let (peeked_managed_alias, peeked_est_weight_gb) = st
        .supervisor
        .lock()
        .ok()
        .and_then(|mut sup| {
            let t = sup.peek_route("rustmesh-auto", explicit_worker_id.as_deref(), allowed_rpc.as_ref())?;
            let est_gb = sup
                .list_workers()
                .into_iter()
                .find(|w| w.worker_id == t.worker_id)
                .filter(|w| w.estimated_vram_mib > 0)
                .map(|w| (w.estimated_vram_mib as f64 / 1024.0).clamp(0.5, 512.0))
                .unwrap_or(4.0);
            Some((t.served_model_alias, est_gb))
        })
        .map(|(a, g)| (Some(a), g))
        .unwrap_or((None, 4.0));

    let (frontier_plan, lease_grant, chosen_model, selected_tier, radix_hit_ratio) = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let plan = eng.plan_frontier_turn(
            &project_id,
            priority,
            &prompt_concat,
            strict_schema,
            free_mib,
            &residents,
            None,
        );
        let radix_ratio = plan
            .pointer("/radix_kv_prefix/prefix_hit_ratio")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let route_tier = eng.route_bandit.select_cascade_tier(
            &prompt_concat,
            strict_schema,
            priority,
            &residents,
        );
        let requested_model = payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("rustmesh-auto");
        let is_auto = requested_model.eq_ignore_ascii_case("rustmesh-auto")
            || requested_model.eq_ignore_ascii_case("meshborne-auto")
            || requested_model.eq_ignore_ascii_case("auto")
            || requested_model.trim().is_empty();
        let resolved_model = if is_auto {
            let env_default = std::env::var("RUSTMESH_DEFAULT_MODEL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| {
                    !s.is_empty()
                        && !s.eq_ignore_ascii_case("rustmesh-auto")
                        && !s.eq_ignore_ascii_case("meshborne-auto")
                        && !s.eq_ignore_ascii_case("auto")
                });
            let peer_warm = st
                .mesh_hub
                .registry
                .openai_tunnel_peers()
                .into_iter()
                .filter(|(_, _, p)| peer_allowed_for_privacy(p, local_only))
                .find_map(|(_, _, p)| p.node.warm_models.first().cloned());
            let local_warm = residents.first().cloned();
            if let Some(m) = env_default {
                m
            } else if let Some(m) = peeked_managed_alias {
                m
            } else if (residents.is_empty() || tel.external_heavy_load || tel.wddm_spill_risk)
                && peer_warm.is_some()
            {
                peer_warm.unwrap_or_else(|| "rustmesh-auto".to_string())
            } else if let Some(m) = local_warm {
                m
            } else if let Some(m) = peer_warm {
                m
            } else {
                "rustmesh-auto".to_string()
            }
        } else {
            requested_model.to_string()
        };

        let lease_req = LeaseRequest {
            project_id: project_id.clone(),
            priority,
            requested_model_weight_gb: peeked_est_weight_gb,
            requested_context_tokens: (prompt_tokens_est + max_output_est).max(4_096),
            allow_warm_resident_piggyback: true,
            allow_lan_gpu_overflow: !local_only,
            // LeaseDropGuard releases the lease on completion or cancellation.
            // The crash fallback must cover active streams and the bounded
            // non-streaming response recovery call as well as failover.
            ttl_seconds: slo_budget_ms.div_ceil(1_000)
                .max(CHAT_ATTEMPT_TIMEOUT.as_secs() * CHAT_ATTEMPTS as u64)
                + CHAT_RECOVERY_TIMEOUT.as_secs()
                + 1, // The lease clock rounds to seconds.
        };
        let grant = eng.lease_arbiter.acquire_lease_with_privacy(
            &lease_req,
            free_mib,
            !residents.is_empty(),
            None,
            local_only,
        );
        (plan, grant, resolved_model, route_tier.selected_tier, radix_ratio)
    };
    let mut lease_guard = LeaseDropGuard {
        engine: Arc::clone(&st.engine),
        lease_id: lease_grant.lease_id.clone(),
        disarmed: false,
    };

    // Ultra-fast <1ms deterministic prompt response cache (Bifrost pattern) for temperature <= 0.01
    let cache_opt_out = headers
        .get("x-rustmesh-cache")
        .or_else(|| headers.get("x-meshborne-cache"))
        .and_then(|v| v.to_str().ok())
        .map(|s| s.eq_ignore_ascii_case("no-store") || s.eq_ignore_ascii_case("bypass"))
        .unwrap_or(false)
        || headers
            .get("x-rustmesh-no-cache")
            .or_else(|| headers.get("x-meshborne-no-cache"))
            .and_then(|v| v.to_str().ok())
            .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        || payload
            .get("cache_bypass")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let caller_scope_key = headers
        .get(header::AUTHORIZATION)
        .or_else(|| headers.get("x-api-key"))
        .and_then(|v| v.to_str().ok())
        .map(|s| blake3::hash(s.trim().as_bytes()).to_hex()[..16].to_string())
        .unwrap_or_default();
    let temp_val = payload.get("temperature").and_then(Value::as_f64);
    let cache_eligible = pinned_pid.is_none() && !wants_stream && !cache_opt_out
        && temp_val.is_some_and(|t| t <= 0.01);
    let cache_key = if cache_eligible {
        Some(DeterministicResponseCache::compute_key_scoped(
            &project_id,
            explicit_worker_id.as_deref(),
            &caller_scope_key,
            local_only,
            &chosen_model,
            &payload,
        ))
    } else {
        None
    };
    if let Some(ref key) = cache_key {
        let hit = st
            .response_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key);
        if let Some((mut cached_body, cached_node)) = hit {
            {
                let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
                eng.lease_arbiter.release_lease(&lease_grant.lease_id);
                eng.completed_requests = eng.completed_requests.saturating_add(1);
            }
            slot_guard.finish(0, true);
            if let Some(wg) = workload_guard.take() {
                wg.finish_with(0, "OK");
            }
            if let Some(obj) = cached_body.as_object_mut() {
                if let Some(tel_obj) = obj.get_mut("rustmesh_telemetry").and_then(Value::as_object_mut) {
                    tel_obj.insert("response_cache_hit".to_string(), json!(true));
                    tel_obj.insert("elapsed_ms".to_string(), json!((t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0));
                }
            }
            let mut resp_out = (StatusCode::OK, Json(cached_body)).into_response();
            if let Ok(v) = header::HeaderValue::from_str(&request_id) {
                resp_out.headers_mut().insert("x-request-id", v);
            }
            if let Ok(v) = header::HeaderValue::from_str(&cached_node) {
                resp_out.headers_mut().insert("x-rustmesh-routed-node", v);
            }
            resp_out
                .headers_mut()
                .insert("x-rustmesh-cache", header::HeaderValue::from_static("HIT"));
            return resp_out;
        }
    }

    let yield_local_on = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
    let local_hub_id_pre = st.mesh_hub.identity.node_id.clone();
    let (op_thresh_pre, hub_thermal_latched_pre) = st
        .patrol
        .lock()
        .map(|mut p| {
            let th = p.thresholds.clone();
            let hub_l = p.update_thermal_hysteresis_latch(
                &local_hub_id_pre,
                tel.gpu_temp_c,
                th.thermal_auto_yield_c,
                th.thermal_resume_c,
                now_s,
            );
            (th, hub_l)
        })
        .unwrap_or_else(|_| (rustmesh_core::OperatorThresholds::default(), false));
    let hub_local_gpu_excluded =
        yield_local_on || hub_thermal_latched_pre || tel.gpu_temp_c >= op_thresh_pre.thermal_auto_yield_c;

    // Graceful KV-saturation admission backpressure: when ALL local replicas for this model
    // are critically KV-saturated (>=96% KV & >=8 waiting, or >=99% for Tier-0), return clean HTTP
    // 429 + Retry-After instead of piling up into CUDA OOM (unless a cool remote peer can serve it).
    let kv_saturation_block = {
        let mut sup = st.supervisor.lock().unwrap_or_else(|p| p.into_inner());
        sup.check_model_replicas_saturated(&chosen_model, priority)
    };
    if let Some((retry_after, ref reason)) = kv_saturation_block {
        let has_remote_fallback = !local_only
            && !st.mesh_hub.registry.openai_tunnel_peers().is_empty();
        if !has_remote_fallback {
            {
                let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
                eng.lease_arbiter.release_lease(&lease_grant.lease_id);
            }
            slot_guard.finish(0, false);
            if let Some(wg) = workload_guard.take() {
                wg.finish_with(0, "RATE_LIMITED_KV_SATURATED");
            }
            let mut resp_429 = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": {
                        "type": "kv_cache_saturated_backpressure",
                        "message": reason,
                        "retry_after_secs": retry_after,
                        "priority": format!("{priority:?}"),
                    }
                })),
            )
                .into_response();
            if let Ok(v) = header::HeaderValue::from_str(&retry_after.to_string()) {
                resp_429.headers_mut().insert(header::RETRY_AFTER, v);
            }
            if let Ok(v) = header::HeaderValue::from_str(&request_id) {
                resp_429.headers_mut().insert("x-request-id", v);
            }
            return resp_429;
        }
    }

    // Apply identical yield, thermal, AND KV-saturation exclusion (`P1-06` fix): when local
    // managed replicas are KV-saturated (`kv_saturation_block.is_some()`) and a healthy remote
    // peer is available, skip the saturated local replica so we fail over cleanly to the cool peer!
    let skip_saturated_local_managed = kv_saturation_block.is_some();
    let required_context = prompt_tokens_est.saturating_add(requested_output);
    let mut managed_target = if skip_saturated_local_managed {
        None
    } else {
        let mut sup = st.supervisor.lock().unwrap_or_else(|p| p.into_inner());
        // Never discard a named worker or the last eligible replica just
        // because the size estimate is high. Verify with its own template.
        let mut pick = |need| sup.peek_chat_route(
            &chosen_model, explicit_worker_id.as_deref(), allowed_rpc.as_ref(), need, !hub_local_gpu_excluded,
        );
        pick(required_context).or_else(|| pick(0)).filter(|target| {
            pinned_pid.is_none_or(|pid| matches_worker_pin(
                Some(target), pid, explicit_worker_id.as_deref(), payload.get("model").and_then(Value::as_str),
            ))
        })
    };

    if pinned_pid.is_some() && managed_target.is_none() {
        return (StatusCode::CONFLICT, Json(json!({
            "ok": false, "request_id": request_id,
            "error": "Selected worker changed or is unavailable under this routing policy.",
        }))).into_response();
    }
    if managed_target.is_none()
        && explicit_worker_id.as_deref().is_some_and(|id| !id.trim().is_empty())
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "ok": false, "request_id": request_id,
                "error": "The specified worker is unavailable under this policy or has insufficient context.",
            })),
        ).into_response();
    }
    // A worker started during this turn didn't exist at t0. Keep the
    // original request clock for end-to-end timings and a separate process
    // ownership check for both normal responses and streaming completions.
    let mut managed_since = t0;

    // Zero-VRAM On-Demand Vision (`mmproj`) Lifecycle:
    // Text-only turns NEVER load `--mmproj` (0.00 GiB retained vision VRAM).
    // When an incoming turn carries image input and no vision-capable managed worker is selected,
    // transparently reuse a warm vision worker or spawn an ephemeral on-demand vision worker
    // (`idle_ttl_secs = 45`, `keep_warm = false`) that auto-reaps back to 0.00 GiB VRAM when idle.
    let wants_vision = request_contains_vision_input(&payload);
    if wants_vision
        && !skip_saturated_local_managed
        && explicit_worker_id.is_none()
        && pinned_pid.is_none()
        && managed_target
            .as_ref()
            .is_none_or(|t| !t.vision_mmproj_loaded)
    {
        let active_resolved = managed_target
            .as_ref()
            .map(|t| t.resolved_model.clone())
            .filter(|s| !s.is_empty());
        let budget = chat_attempt_budget(slo_budget_ms, t0.elapsed()).unwrap_or_default();
        if let Ok(Some(vision_target)) = tokio::time::timeout(
            budget,
            Box::pin(v2_features::try_spawn_ondemand_vision_worker(
                &st,
                &chosen_model,
                active_resolved.as_deref(),
                &headers,
                required_context,
                free_mib,
                !hub_local_gpu_excluded,
            )),
        )
        .await
        {
            managed_target = Some(vision_target);
            managed_since = Instant::now();
        }
    }

    let mut jit_peer = None;
    let mut prompt_size = None;
    let mut rejected: Option<prompt_sizing::PromptSize> = None;
    let mut can_load = !skip_saturated_local_managed && explicit_worker_id.is_none();
    let mut can_retry_replica = explicit_worker_id.is_none();
    loop {
        if managed_target.is_none() && can_load {
            can_load = false;
            let hub_busy = hub_local_gpu_excluded || tel.external_heavy_load
                || tel.wddm_spill_risk || tel.thermal_throttling;
            let warm_here = residents.iter().any(|m| m.eq_ignore_ascii_case(&chosen_model));
            let warm_peer = st.mesh_hub.registry.openai_tunnel_peers().iter().any(|(_, _, p)| {
                peer_allowed_for_privacy(p, local_only)
                    && p.node.warm_models.iter().any(|m| m.eq_ignore_ascii_case(&chosen_model))
            });
            if (!warm_here || hub_busy) && !warm_peer {
                let budget = chat_attempt_budget(slo_budget_ms, t0.elapsed()).unwrap_or_default();
                let load = v2_features::try_jit_autoload_model(
                    &st, &chosen_model, &headers, rejected.map_or(prompt_tokens_est, |s| s.input), requested_output,
                    priority, !hub_busy,
                );
                match tokio::time::timeout(budget, Box::pin(load)).await {
                    Ok(Ok(Some(v2_features::JitLoadTarget::Managed(target)))) => {
                        managed_target = Some(target);
                        managed_since = Instant::now();
                    }
                    Ok(Ok(Some(v2_features::JitLoadTarget::Peer {
                        node_id, base_url, served_model_alias, context_tokens_per_slot,
                    }))) => {
                        let need = rejected.map_or(prompt_tokens_est, |s| s.input).saturating_add(requested_output);
                        let valid = context_tokens_per_slot >= need
                            && st.mesh_hub.registry.openai_tunnel_peers().iter().any(|(id, url, p)| {
                                id == &node_id && url == &base_url
                                    && peer_allowed_for_privacy(p, local_only)
                                    && p.node.warm_models.iter().any(|m| m.eq_ignore_ascii_case(&served_model_alias))
                            });
                        if !valid {
                            return prompt_sizing::SizingError::Changed.response(&request_id);
                        }
                        jit_peer = Some(RouteAttempt {
                            node_id, url: format!("{}/chat/completions", base_url.trim_end_matches('/')),
                            model: served_model_alias, execution_mode: "quic_encrypted_peer_openai_tunnel",
                        });
                        rejected = None;
                    }
                    Ok(Ok(None)) => {}
                    Ok(Err((StatusCode::SERVICE_UNAVAILABLE, _))) if rejected.is_some() => {}
                    Ok(Err((status, message))) => {
                        return (status, Json(json!({
                            "ok": false, "request_id": request_id,
                            "error": {"type":"rustmesh_placement_failed", "message":message}
                        }))).into_response();
                    }
                    Err(_) => {
                        return (StatusCode::GATEWAY_TIMEOUT, Json(json!({
                            "ok": false, "request_id": request_id,
                            "error": "Chat deadline elapsed while loading the model."
                        }))).into_response();
                    }
                }
            }
        }
        let Some(target) = managed_target.as_ref() else {
            if let Some(size) = rejected {
                return size.too_long(minimum_reply, &request_id);
            }
            break;
        };
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("model".into(), Value::String(target.served_model_alias.clone()));
        }
        let mut sizing_retry_idx = 0usize;
        let check = loop {
            let budget = chat_attempt_budget(slo_budget_ms, t0.elapsed()).unwrap_or_default();
            let res = prompt_sizing::inspect(
                &st.supervisor, target, managed_since, &payload, prompt_tokens_est, budget,
            ).await;
            if matches!(res, Err(prompt_sizing::SizingError::Unavailable)) {
                if let Some(delay) = should_retry_transient_upstream(
                    sizing_retry_idx,
                    chat_attempt_budget(slo_budget_ms, t0.elapsed()),
                ) {
                    sizing_retry_idx += 1;
                    tokio::time::sleep(delay).await;
                    continue;
                }
            }
            break res;
        };
        let allowed = local_rpc_routes(&st, local_only);
        match check {
            Err(e) => return e.response(&request_id),
            Ok(Some(size)) if !size.fits(minimum_reply) => {
                let Some(need) = size.input.checked_add(minimum_reply) else {
                    return size.too_long(minimum_reply, &request_id);
                };
                if explicit_worker_id.is_some() {
                    return size.too_long(minimum_reply, &request_id);
                }
                rejected = Some(size);
                let mut next = None;
                if can_retry_replica {
                    can_retry_replica = false;
                    let mut sup = st.supervisor.lock().unwrap_or_else(|p| p.into_inner());
                    next = sup.peek_chat_route(
                        &target.served_model_alias, None, allowed.as_ref(),
                        need, !hub_local_gpu_excluded,
                    ).filter(|t| t.served_model_alias == target.served_model_alias);
                }
                managed_target = next;
            }
            Ok(size) => {
                let need = size.map_or(prompt_tokens_est, |s| s.input).saturating_add(minimum_reply);
                if !st.supervisor.lock().unwrap_or_else(|p| p.into_inner()).confirm_chat_route(
                    target, managed_since, allowed.as_ref(), need, !hub_local_gpu_excluded,
                ) {
                    return prompt_sizing::SizingError::Changed.response(&request_id);
                }
                prompt_size = size;
                break;
            }
        }
    }
    // Build ordered failover route chain using sgl-router/llm-d/Mooncake Multi-Objective KV+Load+Thermal scoring
    let mut attempts: Vec<RouteAttempt> = Vec::new();
    let mut multi_objective_verdict_json: Option<Value> = None;
    if let Some(ref target) = managed_target {
        let forwarded_model = if target.engine == process_supervisor::RealEngineKind::Magnitude
            && chosen_model.to_ascii_lowercase().starts_with("local:")
        {
            chosen_model.clone()
        } else {
            target.served_model_alias.clone()
        };
        attempts.push(RouteAttempt {
            node_id: target.worker_id.clone(),
            url: format!("{}/chat/completions", target.base_url.trim_end_matches('/')),
            model: forwarded_model,
            execution_mode: "managed_os_worker",
        });
        // Append healthy remote warm peers as secondary failover hops if the local worker crashes/5xxs
        if explicit_worker_id.is_none() {
            for (nid, base_url, peer) in st
                .mesh_hub
                .registry
                .openai_tunnel_peers()
                .into_iter()
                .filter(|(_, _, p)| peer_allowed_for_privacy(p, local_only))
            {
                if peer
                    .node
                    .warm_models
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(&chosen_model) || m.eq_ignore_ascii_case(&target.served_model_alias))
                {
                    attempts.push(RouteAttempt {
                        node_id: nid,
                        url: format!("{}/chat/completions", base_url.trim_end_matches('/')),
                        model: chosen_model.clone(),
                        execution_mode: "quic_encrypted_peer_openai_tunnel",
                    });
                }
            }
        }
    } else if let Some(peer) = jit_peer {
        attempts.push(peer);
    } else {
        match build_multi_objective_chat_failover_chain(
            &st,
            &tel,
            &residents,
            &chosen_model,
            &prompt_concat,
            prompt_tokens_est,
            priority,
            radix_hit_ratio,
            local_only,
            hub_local_gpu_excluded,
            hub_thermal_latched_pre,
            &op_thresh_pre,
            now_s,
        ) {
            Ok((chain, verdict)) => {
                attempts = chain;
                multi_objective_verdict_json = verdict;
            }
            Err(resp_503) => return *resp_503,
        }
    }
    // Limit failover retries to 3 hops to guarantee bounded tail latency
    attempts.truncate(CHAT_ATTEMPTS);
    let sticky_cache_key = v2_features::extract_sticky_cache_key(&payload, &headers);
    let mut last_error_msg = String::new();
    let mut last_url = String::new();
    let mut last_mode = "upstream_cotenant_proxy";

    'attempts: for (attempt_idx, attempt) in attempts.iter().enumerate() {
        last_url = attempt.url.clone();
        last_mode = attempt.execution_mode;

        // Tunnel endpoints are loopback even when their peer is off-LAN.
        // Revalidate the registry immediately before disclosing the prompt.
        if attempt.execution_mode == "quic_encrypted_peer_openai_tunnel"
            && !st.mesh_hub.registry.openai_tunnel_peers().iter().any(|(id, base, peer)| {
                id == &attempt.node_id && peer_allowed_for_privacy(peer, local_only)
                    && format!("{}/chat/completions", base.trim_end_matches('/')) == attempt.url
            })
        {
            last_error_msg = "peer_route_changed".to_string();
            continue;
        }

        // Strict fail-closed local-only privacy boundary (never leak to non-private cloud routes!)
        if local_only && !is_loopback_or_private_url(&attempt.url) {
            if attempt_idx + 1 < attempts.len() {
                continue;
            }
            let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
            eng.lease_arbiter.release_lease(&lease_grant.lease_id);
            return (
                StatusCode::UNAVAILABLE_FOR_LEGAL_REASONS,
                Json(json!({
                    "ok": false,
                    "request_id": request_id,
                    "error": "PRIVACY_LOCAL_ONLY_BLOCK: upstream route is not loopback or private LAN.",
                    "local_only_enforced": true,
                })),
            )
                .into_response();
        }

        if let Some(obj) = payload.as_object_mut() {
            obj.insert("model".to_string(), Value::String(attempt.model.clone()));
        }
        let _sticky_slot = v2_features::assign_and_inject_sticky_kv_slot(
            &st,
            &attempt.node_id,
            &attempt.model,
            sticky_cache_key.as_ref(),
            &mut payload,
        );

        if let Some(ref wg) = workload_guard {
            wg.update_route(&attempt.node_id, &attempt.model);
        }
        let supports_usage = attempt.execution_mode == "managed_os_worker"
            && managed_target.as_ref().is_some_and(|target| matches!(target.engine,
                process_supervisor::RealEngineKind::NativeRust |
                process_supervisor::RealEngineKind::WslVllm | process_supervisor::RealEngineKind::WslSglang));
        let mut metered_payload = (wants_stream && supports_usage).then(|| payload.clone());
        let hide_usage = metered_payload.as_mut().is_some_and(models_and_sse::request_stream_usage);

        // Bounded polite backoff retry (2 retries: 150ms, 400ms) on transient pre-header errors
        // (`503 Loading/Busy`, `502`/`504`/`429`, or stale keep-alive / connect reset) so brief
        // slot churn or QUIC tunnel stream hiccups never produce fast <200ms soak failures.
        let mut transient_retry_idx = 0usize;
        let upstream_res = loop {
            if transient_retry_idx > 0 {
                if attempt.execution_mode == "quic_encrypted_peer_openai_tunnel"
                    && !st.mesh_hub.registry.openai_tunnel_peers().iter().any(|(id, base, peer)| {
                        id == &attempt.node_id && peer_allowed_for_privacy(peer, local_only)
                            && format!("{}/chat/completions", base.trim_end_matches('/')) == attempt.url
                    })
                {
                    if attempt_idx + 1 < attempts.len() {
                        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
                        eng.circuit_breakers.record_failure(&attempt.node_id, now_epoch_s());
                        eng.peer_failovers_total = eng.peer_failovers_total.saturating_add(1);
                        last_error_msg = "peer_route_changed".to_string();
                        continue 'attempts;
                    }
                    return prompt_sizing::SizingError::Changed.response(&request_id);
                }
                if attempt.execution_mode == "managed_os_worker" {
                    let still_ok = managed_target.as_ref().is_some_and(|target| {
                        st.supervisor.lock().unwrap_or_else(|p| p.into_inner()).route_still_current(target, managed_since)
                    });
                    if !still_ok {
                        if pinned_pid.is_none() && attempt_idx + 1 < attempts.len() {
                            let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
                            eng.circuit_breakers.record_failure(&attempt.node_id, now_epoch_s());
                            eng.peer_failovers_total = eng.peer_failovers_total.saturating_add(1);
                            last_error_msg = "managed_worker_route_changed".to_string();
                            continue 'attempts;
                        }
                        return (StatusCode::CONFLICT, Json(json!({
                            "ok": false, "request_id": request_id,
                            "error": "Selected process or endpoint changed while retrying.",
                        }))).into_response();
                    }
                }
            }
            let Some(timeout) = chat_attempt_budget(slo_budget_ms, t0.elapsed()) else {
                return (
                    StatusCode::GATEWAY_TIMEOUT,
                    Json(json!({
                        "ok": false, "request_id": request_id,
                        "error": "Chat deadline elapsed before dispatch.",
                    })),
                ).into_response();
            };
            // On transient transport retries (`transient_retry_idx > 0`), use a non-pooled
            // HTTP client so we NEVER pop a second stale/half-closed keep-alive socket from
            // `st.http_client`'s idle pool when a loopback worker recently restarted on the same port.
            static RETRY_FRESH_CLIENT: std::sync::OnceLock<reqwest::Client> =
                std::sync::OnceLock::new();
            let req_client: &reqwest::Client = if transient_retry_idx > 0 {
                RETRY_FRESH_CLIENT.get_or_init(|| {
                    reqwest::Client::builder()
                        .connect_timeout(Duration::from_secs(4))
                        .pool_max_idle_per_host(0)
                        .tcp_nodelay(true)
                        .build()
                        .unwrap_or_else(|_| st.http_client.clone())
                })
            } else {
                &st.http_client
            };
            let mut out_req = req_client
                .post(&attempt.url)
                .timeout(timeout)
                .header("x-request-id", &request_id);
            if let Some(tp) = headers.get("traceparent") {
                out_req = out_req.header("traceparent", tp);
            }
            let res = out_req
                .json(metered_payload.as_ref().unwrap_or(&payload))
                .send()
                .await;

            // Recheck after connecting and before exposing bytes, retrying, or recording
            // feedback. Never hold the synchronous supervisor lock across I/O.
            let mut worker_still_original = true;
            if attempt.execution_mode == "managed_os_worker" {
                let (still_orig, intentionally_stopped, exited_stderr) =
                    managed_target.as_ref().map_or((false, false, None), |target| {
                        let mut sup = st.supervisor.lock().unwrap_or_else(|p| p.into_inner());
                        let still = sup.route_still_current(target, managed_since);
                        let stopped = sup.was_stopped_by_operator_or_yield(&target.worker_id);
                        let stderr_tail = if !still && !stopped {
                            sup.last_exited_stderr_for(&target.worker_id)
                                .map(str::to_string)
                        } else {
                            None
                        };
                        (still, stopped, stderr_tail)
                    });
                worker_still_original = still_orig;
                // A failed connection returned no bytes. An unpinned request
                // may still try a warm replica if its selected worker just died.
                if (!worker_still_original && (pinned_pid.is_some() || res.is_ok()))
                    || res.as_ref().is_ok_and(|r| r.url().as_str() != attempt.url)
                {
                    return (StatusCode::CONFLICT, Json(json!({
                        "ok": false, "request_id": request_id,
                        "error": "Selected process or endpoint changed while connecting.",
                    }))).into_response();
                }
                if !worker_still_original
                    && res.is_err()
                    && attempt_idx + 1 >= attempts.len()
                    && (intentionally_stopped
                        || st.yield_state.lock().map(|y| y.enabled).unwrap_or(false))
                {
                    return (StatusCode::CONFLICT, Json(json!({
                        "ok": false,
                        "request_id": request_id,
                        "error": "HUB_GPU_YIELDED: managed worker stopped mid-request by polite GPU yield or operator stop (stopped_by_operator_or_yield).",
                    }))).into_response();
                }
                if let Some(tail) = exited_stderr {
                    if res.is_err() {
                        last_error_msg = format!("worker_exited_mid_request: {tail}");
                    }
                }
            } else if attempt.execution_mode == "quic_encrypted_peer_openai_tunnel"
                && res.as_ref().is_ok_and(|response| {
                    response.url().as_str() != attempt.url
                        || !st.mesh_hub.registry.openai_tunnel_peers().iter().any(|(id, base, peer)| {
                            id == &attempt.node_id && peer_allowed_for_privacy(peer, local_only)
                                && format!("{}/chat/completions", base.trim_end_matches('/')) == attempt.url
                        })
                })
            {
                return prompt_sizing::SizingError::Changed.response(&request_id);
            }

            let should_retry_now = match &res {
                Ok(resp) => {
                    let sc = StatusCode::from_u16(resp.status().as_u16())
                        .unwrap_or(StatusCode::BAD_GATEWAY);
                    is_transient_upstream_retryable_status(sc)
                }
                Err(err) => {
                    worker_still_original && is_transient_upstream_transport_error(err)
                }
            };
            if should_retry_now {
                if let Some(delay) = should_retry_transient_upstream(
                    transient_retry_idx,
                    chat_attempt_budget(slo_budget_ms, t0.elapsed()),
                ) {
                    drop(res);
                    transient_retry_idx += 1;
                    tokio::time::sleep(delay).await;
                    continue;
                }
            }
            break res;
        };

        match upstream_res {
            Ok(resp) => {
                let status_code = StatusCode::from_u16(resp.status().as_u16())
                    .unwrap_or(StatusCode::BAD_GATEWAY);

                // If a peer returns 5xx, 404 (model not loaded on that peer), or 429 (busy) and we have
                // another failover target, record failure and cleanly fail over instead of returning ERR!
                let retryable_status = status_code.is_server_error()
                    || status_code == StatusCode::NOT_FOUND
                    || status_code == StatusCode::TOO_MANY_REQUESTS;
                if retryable_status && attempt_idx + 1 < attempts.len() {
                    let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
                    if status_code.is_server_error() {
                        eng.circuit_breakers.record_failure(&attempt.node_id, now_epoch_s());
                    }
                    eng.peer_failovers_total = eng.peer_failovers_total.saturating_add(1);
                    last_error_msg = format!("http_{}", status_code.as_u16());
                    continue;
                }

                // Real SSE streaming pass-through when caller requested `"stream": true`!
                if wants_stream {
                    let mut stream = stream_sse_chat_response(
                        &st,
                        resp,
                        status_code,
                        hide_usage,
                        &tel,
                        attempt,
                        attempt_idx,
                        &request_id,
                        &lease_grant.lease_id,
                        selected_tier,
                        &prompt_concat,
                        t0,
                        managed_since,
                        slo_budget_ms,
                        &dispatch_decision,
                        current_aimd_limit,
                        &mut workload_guard,
                        &mut lease_guard,
                        slot_guard,
                    );
                    if let Some(size) = prompt_size.filter(|_| attempt.execution_mode == "managed_os_worker") {
                        size.label(&mut stream);
                    }
                    return stream;
                }

                let (mut body_val, json_decode_ok) = match resp.json::<Value>().await {
                    Ok(v) => (v, true),
                    Err(e) => (json!({"error": format!("upstream_json_decode:{e}")}), false),
                };
                let effective_ok = status_code.is_success() && json_decode_ok && body_val.get("error").is_none();

                // Thinking-Model Swallowed-Response Guard (zero empty responses)
                let thinking_rescue_tag = if status_code.is_success() {
                    // Sanitise locally, but a second connection would escape the checked pin.
                    let recovery = if pinned_pid.is_some() { Duration::ZERO } else {
                        chat_attempt_budget(slo_budget_ms, t0.elapsed())
                            .unwrap_or_default()
                            .min(CHAT_RECOVERY_TIMEOUT)
                    };
                    rescue_swallowed_thinking_response_if_needed(
                        &st, &attempt.url, &payload, &mut body_val, recovery,
                    ).await
                } else {
                    None
                };

                let elapsed = t0.elapsed();
                let elapsed_s = elapsed.as_secs_f64();
                let elapsed_ms = elapsed_s * 1_000.0;
                // Never fabricate fake completion tokens or 200+ tok/s on HTTP error responses!
                let completion_tokens = if effective_ok {
                    body_val
                        .pointer("/usage/completion_tokens")
                        .or_else(|| body_val.pointer("/timings/predicted_n"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                } else {
                    0
                };
                let mut sample = process_supervisor::CompletionMetrics::measured(
                    elapsed,
                    None,
                    completion_tokens,
                    body_val.pointer("/timings/predicted_per_second").and_then(Value::as_f64),
                    body_val.pointer("/timings/prompt_per_second").and_then(Value::as_f64),
                );
                if let Some(metrics) = &mut sample {
                    metrics.prompt_tokens = body_val.pointer("/usage/prompt_tokens").and_then(Value::as_u64);
                    metrics.cached_prompt_tokens = body_val.pointer("/usage/prompt_tokens_details/cached_tokens")
                        .and_then(Value::as_u64)
                        .filter(|cached| metrics.prompt_tokens.is_some_and(|total| *cached <= total));
                    metrics.hit_token_limit = body_val.get("choices").and_then(Value::as_array)
                        .is_some_and(|choices| choices.iter().any(|c| c.get("finish_reason")
                            .and_then(Value::as_str) == Some("length")));
                }
                let obs_tok_s = sample.as_ref().map_or(0.0, |s| s.decode_tok_s.unwrap_or(s.output_tok_s));
                let flight_model = payload
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                rustmesh_core::record_flight_event(
                    "inference",
                    "completion",
                    if effective_ok { "info" } else { "error" },
                    json!({
                        "stream": false,
                        "model": flight_model,
                        "node_id": &attempt.node_id,
                        "execution_mode": &attempt.execution_mode,
                        "ok": effective_ok,
                        "wall_ms": elapsed.as_millis() as u64,
                        "completion_tokens": completion_tokens,
                        "decode_tok_s": sample.as_ref().and_then(|s| s.decode_tok_s).or_else(|| (obs_tok_s > 0.0).then_some(obs_tok_s)),
                        "prefill_tok_s": sample.as_ref().and_then(|s| s.prompt_tok_s),
                        "ttft_ms": sample.as_ref().and_then(|s| s.first_output_ms.or(s.first_content_ms)),
                        "prompt_tokens": sample.as_ref().and_then(|s| s.prompt_tokens),
                        "cached_prompt_tokens": sample.as_ref().and_then(|s| s.cached_prompt_tokens),
                        "hit_token_limit": sample.as_ref().is_some_and(|s| s.hit_token_limit),
                    }),
                );
                if attempt.execution_mode == "managed_os_worker" {
                    if let (Some(sample), Ok(mut supervisor)) = (sample, st.supervisor.lock()) {
                        supervisor.record_completion(&attempt.node_id, managed_since, sample);
                    }
                }

                // Record truthful per-node GPU temp & VRAM util for remote peers (never poison
                // cool remote peers with local Hub thermals!).
                let (routed_temp_c, routed_vram_pct) = st
                    .mesh_hub
                    .registry
                    .list_peers()
                    .into_iter()
                    .find(|p| p.node.node_id == attempt.node_id)
                    .map(|p| {
                        let tot = p.node.total_vram_or_uma_mib.max(1) as f64;
                        let used = p
                            .node
                            .total_vram_or_uma_mib
                            .saturating_sub(p.node.usable_vram_mib)
                            as f64;
                        (p.gpu_temp_c, (used / tot) * 100.0)
                    })
                    .unwrap_or_else(|| {
                        let pct = if tel.total_vram_mib > 0 {
                            (tel.used_vram_mib as f64 / tel.total_vram_mib as f64) * 100.0
                        } else {
                            0.0
                        };
                        (tel.gpu_temp_c, pct)
                    });
                {
                    let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
                    eng.lease_arbiter.release_lease(&lease_grant.lease_id);
                    eng.hedge_budget.observe_request();
                    eng.latency_histogram.observe_ms(elapsed_ms);
                    eng.route_bandit.record_outcome(
                        selected_tier,
                        effective_ok,
                        obs_tok_s,
                    );
                    eng.peer_orchestrator.record_turn_feedback(
                        &attempt.node_id,
                        elapsed_ms,
                        slo_budget_ms,
                        if effective_ok { obs_tok_s } else { 0.0 },
                        routed_temp_c,
                        routed_vram_pct,
                        Some(&prompt_concat),
                    );
                    if effective_ok {
                        eng.circuit_breakers.record_success(&attempt.node_id);
                        eng.completed_requests = eng.completed_requests.saturating_add(1);
                        eng.cumulative_generated_tokens = eng
                            .cumulative_generated_tokens
                            .saturating_add(completion_tokens);
                    } else if status_code.is_server_error() {
                        eng.circuit_breakers.record_failure(&attempt.node_id, now_epoch_s());
                    }
                }

                slot_guard.finish(completion_tokens, effective_ok);
                if let Some(wg) = workload_guard.take() {
                    wg.finish_with(
                        completion_tokens,
                        if effective_ok { "OK" } else { "ERR" },
                    );
                }

                let managed_worker_meta = managed_target.as_ref()
                    .filter(|_| attempt.execution_mode == "managed_os_worker").map(|t| {
                    json!({
                        "worker_id": t.worker_id,
                        "engine": t.engine,
                        "pid": t.pid,
                        "base_url": t.base_url,
                        "rpc_peers": t.rpc_peers,
                        "applied_optimisations": t.applied_optimisations,
                    })
                });

                if let Some(obj) = body_val.as_object_mut() {
                    obj.insert(
                        "rustmesh_telemetry".to_string(),
                        json!({
                            "request_id": request_id,
                            "project_id": project_id,
                            "execution_mode": attempt.execution_mode,
                            "routed_node_id": attempt.node_id,
                            "failover_attempts": attempt_idx,
                            "ordered_chaos_dispatch": dispatch_decision,
                            "aimd_concurrency_limit": current_aimd_limit,
                            "multi_objective_verdict": multi_objective_verdict_json,
                            "local_only_enforced": local_only,
                            "managed_worker": managed_worker_meta,
                            "resolved_model": attempt.model,
                            "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
                            "observed_tok_per_sec": (obs_tok_s * 100.0).round() / 100.0,
                            "lease_placement": lease_grant.placement_decision,
                            "cotenant_eviction_performed": false,
                            "radix_kv_prefix": frontier_plan["radix_kv_prefix"],
                            "disaggregated_and_sarathi_plan": frontier_plan["disaggregated_and_sarathi_plan"],
                            "adaptive_speculative_and_kv_quant": frontier_plan["adaptive_speculative_and_kv_quant"],
                        }),
                    );
                }

                if effective_ok {
                    if let Some(key) = cache_key {
                        st.response_cache
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .insert(key, body_val.clone(), attempt.node_id.clone());
                    }
                }

                let mut resp_out = (status_code, Json(body_val)).into_response();
                if let Some(tag) = thinking_rescue_tag {
                    resp_out.headers_mut().insert(
                        "x-rustmesh-thinking-rescue",
                        header::HeaderValue::from_static(tag),
                    );
                }
                if cache_eligible {
                    resp_out
                        .headers_mut()
                        .insert("x-rustmesh-cache", header::HeaderValue::from_static("MISS"));
                }
                if let Ok(v) = header::HeaderValue::from_str(&request_id) {
                    resp_out.headers_mut().insert("x-request-id", v);
                }
                if let Ok(v) = header::HeaderValue::from_str(&attempt.node_id) {
                    resp_out.headers_mut().insert("x-rustmesh-routed-node", v);
                }
                if let Ok(v) = header::HeaderValue::from_str(&attempt_idx.to_string()) {
                    resp_out
                        .headers_mut()
                        .insert("x-rustmesh-failover-attempts", v);
                }
                if let Ok(v) = header::HeaderValue::from_str(&dispatch_decision.queue_wait_ms.to_string()) {
                    resp_out.headers_mut().insert("x-rustmesh-queue-wait-ms", v);
                }
                if let Ok(v) = header::HeaderValue::from_str(dispatch_decision.mlfq_level.as_str()) {
                    resp_out.headers_mut().insert("x-rustmesh-mlfq-level", v);
                }
                if let Ok(v) = header::HeaderValue::from_str(&current_aimd_limit.to_string()) {
                    resp_out
                        .headers_mut()
                        .insert("x-rustmesh-concurrency-limit", v);
                }
                if let Some(size) = prompt_size.filter(|_| attempt.execution_mode == "managed_os_worker") {
                    size.label(&mut resp_out);
                }
                return resp_out;
            }
            Err(err) => {
                if !last_error_msg.starts_with("worker_exited_mid_request:") {
                    last_error_msg = err.to_string();
                }
                let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
                eng.circuit_breakers.record_failure(&attempt.node_id, now_epoch_s());
                if attempt_idx + 1 < attempts.len() {
                    eng.peer_failovers_total = eng.peer_failovers_total.saturating_add(1);
                    continue;
                }
                eng.lease_arbiter.release_lease(&lease_grant.lease_id);
                eng.route_bandit.record_outcome(selected_tier, false, 0.0);
            }
        }
    }

    (
        StatusCode::BAD_GATEWAY,
        Json(json!({
            "ok": false,
            "request_id": request_id,
            "execution_mode": last_mode,
            "local_only_enforced": local_only,
            "error": format!("rustmesh_upstream_unreachable:{last_error_msg}"),
            "target_url": last_url,
            "upstream_openai_base": st.upstream_openai_base,
            "frontier_plan": frontier_plan,
        })),
    )
        .into_response()
}
