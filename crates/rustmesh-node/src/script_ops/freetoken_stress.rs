//! High-Concurrency FreeToken `q*` + Multi-Protocol Gateway Stress Harness
//! (`rustmesh-node freetoken-stress`).
//!
//! Stress-tests RustMesh's FreeToken integration across:
//! 1. Loopback `attach_existing` registration (`POST /v1/rustmesh/engines/freetoken/serve`)
//! 2. Concurrent OpenAI JSON multi-turn coding-agent turns (Sticky KV prefix reuse + cache-bypass)
//! 3. Concurrent OpenAI SSE streaming turns (`stream: true`) + intentional mid-stream client aborts
//!    verifying panic/drop-safe `OrderedChaosSlotGuard` ticket release (`0` leaked slots)
//! 4. Concurrent Anthropic `/v1/messages` turns (`claude-code` protocol compatibility)
//! 5. Concurrent `POST /v1/rustmesh/moe/freetoken-plan` + `GET /livez` zero-wedge probes under load
//! 6. FreeToken `/v1/stats` JSON telemetry scraping (`POST /v1/rustmesh/workers/metrics/refresh`)
//! 7. Clean worker detach (`POST /v1/rustmesh/engines/freetoken/stop`) and runtime health check.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use super::{flag_value, has_flag};

pub async fn run_freetoken_stress_cli(args: &[String]) -> Result<(), String> {
    let daemon_raw = flag_value(args, "--daemon")
        .or_else(|| std::env::var("RUSTMESH_DAEMON_URL").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| "127.0.0.1:11435".to_string());
    let daemon = daemon_raw
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/')
        .to_string();
    let total_requests: usize = flag_value(args, "--requests")
        .and_then(|s| s.parse().ok())
        .unwrap_or(320)
        .clamp(20, 5_000);
    let concurrency: usize = flag_value(args, "--concurrency")
        .and_then(|s| s.parse().ok())
        .unwrap_or(48)
        .clamp(2, 256);
    let live_upstream_url = flag_value(args, "--live-upstream")
        .filter(|s| !s.starts_with('-'));
    let allow_local_simulator = has_flag(args, "--allow-local-simulator");
    let as_json = has_flag(args, "--json");

    if live_upstream_url.is_none() && !allow_local_simulator {
        return Err(
            "Missing --live-upstream <url>: freetoken-stress never starts a local simulator silently. Pass --live-upstream <url> to test a live backend, or pass --allow-local-simulator explicitly for self-test diagnostics only."
                .to_string(),
        );
    }
    let live_upstream = live_upstream_url.is_some();

    // 1. Verify Hub is online
    let (live_code, _) = async_http_request("GET", &daemon, "/livez", None, &[], false, 3_000)
        .await
        .map_err(|e| format!("Hub at {daemon} is unreachable: {e}"))?;
    if live_code != 200 {
        return Err(format!("Hub /livez returned HTTP {live_code}"));
    }

    let worker_id = "freetoken-stress-ephemeral";
    let (target_model, mock_shutdown_tx, attached_mock, attached_mock_port) =
        if let Some(ref upstream_url) = live_upstream_url {
            let trimmed = upstream_url.trim();
            let (default_port, no_scheme) = if let Some(rest) = trimmed.strip_prefix("https://") {
                (443u16, rest)
            } else if let Some(rest) = trimmed.strip_prefix("http://") {
                (80u16, rest)
            } else {
                (80u16, trimmed)
            };
            let host_port_raw = no_scheme.split('/').next().unwrap_or("").trim();
            if host_port_raw.is_empty() {
                return Err(format!("Invalid --live-upstream URL '{upstream_url}'."));
            }
            let host_port = if host_port_raw.contains(':') {
                host_port_raw.to_string()
            } else {
                format!("{host_port_raw}:{default_port}")
            };
            tokio::time::timeout(Duration::from_secs(3), TcpStream::connect(&host_port))
                .await
                .map_err(|_| format!("Timed out connecting to --live-upstream '{upstream_url}' ({host_port})."))?
                .map_err(|e| format!("--live-upstream '{upstream_url}' ({host_port}) is unreachable: {e}"))?;
            let mdl = flag_value(args, "--model").unwrap_or_else(|| "rustmesh-auto".to_string());
            (mdl, None, false, None)
        } else {
            eprintln!(
                "[rustmesh-node] DIAGNOSTIC SIMULATOR MODE (--allow-local-simulator): running embedded FreeToken v0.25 wire simulator for protocol/slot-guard self-test ONLY (not real GPU inference)."
            );
            let (mock_port, shutdown_tx) = spawn_embedded_freetoken_v025_simulator().await?;
            let serve_body = json!({
                "worker_id": worker_id,
                "port": mock_port,
                "model": "freetoken-qstar-stress-moe",
                "attach_existing": true
            })
            .to_string();
            let (sc, sv) = async_http_request(
                "POST",
                &daemon,
                "/v1/rustmesh/engines/freetoken/serve",
                Some(&serve_body),
                &[],
                false,
                5_000,
            )
            .await?;
            if sc != 200 {
                let _ = shutdown_tx.send(true);
                return Err(format!(
                    "Failed attaching simulated FreeToken worker (HTTP {sc}): {sv}"
                ));
            }
            (
                "freetoken-qstar-stress-moe".to_string(),
                Some(shutdown_tx),
                true,
                Some(mock_port),
            )
        };

    // Trigger `/v1/stats` telemetry scrape once attached
    if attached_mock {
        let _ = async_http_request(
            "POST",
            &daemon,
            "/v1/rustmesh/workers/metrics/refresh",
            Some("{}"),
            &[],
            false,
            4_000,
        )
        .await;
    }

    let sem = Arc::new(tokio::sync::Semaphore::new(concurrency));
    let ok_openai_json = Arc::new(AtomicU64::new(0));
    let ok_openai_sse = Arc::new(AtomicU64::new(0));
    let ok_midstream_abort = Arc::new(AtomicU64::new(0));
    let ok_anthropic = Arc::new(AtomicU64::new(0));
    let ok_plan_and_livez = Arc::new(AtomicU64::new(0));
    let unexpected_errors = Arc::new(AtomicU64::new(0));
    let livez_max_during_load_us = Arc::new(AtomicU64::new(0));
    let latencies_us = Arc::new(tokio::sync::Mutex::new(Vec::with_capacity(total_requests)));

    let rt_before = async_http_request("GET", &daemon, "/v1/rustmesh/telemetry/runtime", None, &[], false, 3_000)
        .await
        .ok()
        .and_then(|(_, b)| serde_json::from_str::<Value>(&b).ok())
        .unwrap_or_else(|| json!({}));
    let wedges_before = rt_before
        .pointer("/summary/event_loop_wedges_over_250ms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let stalls_before = rt_before
        .pointer("/summary/event_loop_stalls_over_50ms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let slow_http_before = rt_before
        .pointer("/summary/http_slow_control_requests_total")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let t_start = Instant::now();
    let mut joins = Vec::with_capacity(total_requests);

    for idx in 0..total_requests {
        let permit_res = Arc::clone(&sem).acquire_owned().await;
        let Ok(permit) = permit_res else {
            break;
        };
        let d = daemon.clone();
        let mdl = target_model.clone();
        let c_json = Arc::clone(&ok_openai_json);
        let c_sse = Arc::clone(&ok_openai_sse);
        let c_abort = Arc::clone(&ok_midstream_abort);
        let c_anth = Arc::clone(&ok_anthropic);
        let c_plan = Arc::clone(&ok_plan_and_livez);
        let c_err = Arc::clone(&unexpected_errors);
        let c_livez_max = Arc::clone(&livez_max_during_load_us);
        let lats = Arc::clone(&latencies_us);

        joins.push(tokio::spawn(async move {
            let _p = permit;
            let req_t0 = Instant::now();
            let bucket = idx % 10;
            let outcome_ok = match bucket {
                // 40%: OpenAI non-streaming multi-turn coding agent turns
                0..=3 => {
                    let body = json!({
                        "model": mdl,
                        "max_tokens": 24,
                        "temperature": 0.1,
                        "messages": [
                            { "role": "system", "content": "You are a senior Rust systems architect optimizing MoE expert caches." },
                            { "role": "user", "content": format!("Turn #{idx}: compute q* bandwidth split check.") }
                        ]
                    })
                    .to_string();
                    match async_http_request(
                        "POST",
                        &d,
                        "/v1/chat/completions",
                        Some(&body),
                        &[("X-RustMesh-No-Cache", "1")],
                        false,
                        45_000,
                    )
                    .await
                    {
                        Ok((200, _)) => {
                            c_json.fetch_add(1, Ordering::Relaxed);
                            true
                        }
                        _ => false,
                    }
                }
                // 20%: Full OpenAI SSE stream (`stream: true`)
                4 | 5 => {
                    let body = json!({
                        "model": mdl,
                        "stream": true,
                        "max_tokens": 24,
                        "messages": [
                            { "role": "user", "content": format!("Stream turn #{idx}: verify SSE token flow.") }
                        ]
                    })
                    .to_string();
                    match async_http_request(
                        "POST",
                        &d,
                        "/v1/chat/completions",
                        Some(&body),
                        &[("X-RustMesh-No-Cache", "1")],
                        false,
                        45_000,
                    )
                    .await
                    {
                        Ok((200, txt)) if txt.contains("data:") => {
                            c_sse.fetch_add(1, Ordering::Relaxed);
                            true
                        }
                        _ => false,
                    }
                }
                // 10%: Intentional mid-stream client disconnect after first bytes (tests drop-safe slot guard!)
                6 => {
                    let body = json!({
                        "model": mdl,
                        "stream": true,
                        "max_tokens": 32,
                        "messages": [
                            { "role": "user", "content": format!("Abort test #{idx}") }
                        ]
                    })
                    .to_string();
                    match async_http_request(
                        "POST",
                        &d,
                        "/v1/chat/completions",
                        Some(&body),
                        &[("X-RustMesh-No-Cache", "1")],
                        true,
                        15_000,
                    )
                    .await
                    {
                        Ok((200, _)) => {
                            c_abort.fetch_add(1, Ordering::Relaxed);
                            true
                        }
                        _ => false,
                    }
                }
                // 20%: Anthropic `/v1/messages` (`claude-code` protocol)
                7 | 8 => {
                    let body = json!({
                        "model": mdl,
                        "max_tokens": 24,
                        "messages": [
                            { "role": "user", "content": format!("Anthropic turn #{idx}: verify /v1/messages.") }
                        ]
                    })
                    .to_string();
                    match async_http_request(
                        "POST",
                        &d,
                        "/v1/messages",
                        Some(&body),
                        &[("anthropic-version", "2023-06-01")],
                        false,
                        45_000,
                    )
                    .await
                    {
                        Ok((200, txt)) if txt.contains("message") || txt.contains("content") => {
                            c_anth.fetch_add(1, Ordering::Relaxed);
                            true
                        }
                        _ => false,
                    }
                }
                // 10%: Concurrent FreeToken `q*` planner + `/livez` zero-wedge responsiveness under load
                _ => {
                    let lz_t0 = Instant::now();
                    let lz_ok = async_http_request("GET", &d, "/livez", None, &[], false, 2_000)
                        .await
                        .map(|(c, _)| c == 200)
                        .unwrap_or(false);
                    let lz_us = lz_t0.elapsed().as_micros() as u64;
                    c_livez_max.fetch_max(lz_us, Ordering::Relaxed);

                    let plan_ok = async_http_request(
                        "POST",
                        &d,
                        "/v1/rustmesh/moe/freetoken-plan",
                        Some("{}"),
                        &[],
                        false,
                        5_000,
                    )
                    .await
                    .map(|(c, _)| c == 200)
                    .unwrap_or(false);
                    if lz_ok && plan_ok {
                        c_plan.fetch_add(1, Ordering::Relaxed);
                        true
                    } else {
                        false
                    }
                }
            };
            let elapsed_us = req_t0.elapsed().as_micros() as u64;
            lats.lock().await.push(elapsed_us);
            if !outcome_ok {
                c_err.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    for j in joins {
        let _ = j.await;
    }
    let wall_secs = t_start.elapsed().as_secs_f64().max(0.001);

    // Scrape `/v1/stats` metrics one more time before detaching
    let scraped_metrics = if attached_mock {
        async_http_request(
            "POST",
            &daemon,
            "/v1/rustmesh/workers/metrics/refresh",
            Some("{}"),
            &[],
            false,
            4_000,
        )
        .await
        .ok()
        .and_then(|(_, b)| serde_json::from_str::<Value>(&b).ok())
    } else {
        None
    };

    // Execute all 12 FreeToken variations (including <think> extraction, local-only privacy,
    // 409 experimental toggle gate, all 4 MoE strategies, UMA, 753B NVMe spill, and non-destructive detach!)
    let variations_report = super::freetoken_variations::run_all_freetoken_variations(
        &daemon,
        if attached_mock { Some(target_model.as_str()) } else { None },
        attached_mock_port,
        worker_id,
    )
    .await;
    let variations_all_ok = variations_report
        .get("all_passed")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    // Ensure clean detach & shut down embedded simulator after v12 survival verification
    if attached_mock {
        let stop_body = json!({ "worker_id": worker_id }).to_string();
        let _ = async_http_request(
            "POST",
            &daemon,
            "/v1/rustmesh/engines/freetoken/stop",
            Some(&stop_body),
            &[],
            false,
            4_000,
        )
        .await;
    }
    if let Some(tx) = mock_shutdown_tx {
        let _ = tx.send(true);
    }

    // Brief settle so aborted SSE tasks drop cleanly on the daemon side
    tokio::time::sleep(Duration::from_millis(120)).await;

    let rt_json = async_http_request("GET", &daemon, "/v1/rustmesh/telemetry/runtime", None, &[], false, 3_000)
        .await
        .ok()
        .and_then(|(_, b)| serde_json::from_str::<Value>(&b).ok())
        .unwrap_or_else(|| json!({}));
    let sched_json = async_http_request("GET", &daemon, "/v1/rustmesh/scheduler", None, &[], false, 3_000)
        .await
        .ok()
        .and_then(|(_, b)| serde_json::from_str::<Value>(&b).ok())
        .unwrap_or_else(|| json!({}));

    let in_flight_after = sched_json
        .pointer("/ordered_chaos/active_in_flight")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let wedges_after = rt_json
        .pointer("/summary/event_loop_wedges_over_250ms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let stalls_after = rt_json
        .pointer("/summary/event_loop_stalls_over_50ms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let slow_http_after = rt_json
        .pointer("/summary/http_slow_control_requests_total")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let delta_wedges = wedges_after.saturating_sub(wedges_before);
    let delta_stalls = stalls_after.saturating_sub(stalls_before);
    let delta_slow_http = slow_http_after.saturating_sub(slow_http_before);
    let zero_wedge = delta_wedges == 0 && delta_slow_http == 0;

    let mut samples = latencies_us.lock().await.clone();
    samples.sort_unstable();
    let pct_ms = |p: f64| -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let idx = (((samples.len() - 1) as f64) * p).round() as usize;
        ((samples[idx.min(samples.len() - 1)] as f64 / 1000.0) * 100.0).round() / 100.0
    };

    let errs = unexpected_errors.load(Ordering::Relaxed);
    let passed = errs == 0 && zero_wedge && variations_all_ok && (live_upstream || in_flight_after == 0);
    let rps = ((total_requests as f64 / wall_secs) * 10.0).round() / 10.0;
    let var_passed = variations_report
        .get("passed_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let var_total = variations_report
        .get("total_count")
        .and_then(Value::as_u64)
        .unwrap_or(12);

    let report = json!({
        "ok": passed,
        "passed": passed,
        "mode": if live_upstream { "live_gpu_upstream" } else { "explicit_local_simulator_diagnostic" },
        "live_upstream_url": live_upstream_url,
        "daemon": daemon,
        "target_model": target_model,
        "total_requests": total_requests,
        "concurrency": concurrency,
        "wall_time_secs": (wall_secs * 1000.0).round() / 1000.0,
        "requests_per_sec": rps,
        "variations_matrix": variations_report,
        "breakdown": {
            "openai_json_ok": ok_openai_json.load(Ordering::Relaxed),
            "openai_sse_ok": ok_openai_sse.load(Ordering::Relaxed),
            "midstream_abort_safe_ok": ok_midstream_abort.load(Ordering::Relaxed),
            "anthropic_messages_ok": ok_anthropic.load(Ordering::Relaxed),
            "freetoken_plan_and_livez_ok": ok_plan_and_livez.load(Ordering::Relaxed),
            "unexpected_errors": errs,
        },
        "latency_ms": {
            "p50_ms": pct_ms(0.50),
            "p95_ms": pct_ms(0.95),
            "p99_ms": pct_ms(0.99),
            "livez_max_under_load_ms": ((livez_max_during_load_us.load(Ordering::Relaxed) as f64 / 1000.0) * 100.0).round() / 100.0,
        },
        "post_stress_invariants": {
            "zero_wedge_healthy": zero_wedge,
            "delta_wedges_over_250ms": delta_wedges,
            "delta_stalls_over_50ms": delta_stalls,
            "delta_slow_http_over_500ms": delta_slow_http,
            "active_in_flight_after_drain": in_flight_after,
            "scraped_freetoken_stats": scraped_metrics,
        }
    });

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!(
            "FREETOKEN_STRESS_{}: requests={total_requests} concurrency={concurrency} rps={rps:.1} req/s variations={var_passed}/{var_total} p50={:.2}ms p95={:.2}ms p99={:.2}ms errors={errs} in_flight_after={in_flight_after} zero_wedge={zero_wedge}",
            if passed { "PASSED" } else { "FAILED" },
            pct_ms(0.50),
            pct_ms(0.95),
            pct_ms(0.99)
        );
    }
    if !passed {
        return Err(format!("FreeToken stress test failed: {report}"));
    }
    Ok(())
}

async fn spawn_embedded_freetoken_v025_simulator(
) -> Result<(u16, tokio::sync::watch::Sender<bool>), String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| format!("Failed binding loopback FreeToken simulator: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?
        .port();
    let (tx, mut rx) = tokio::sync::watch::channel(false);

    tokio::spawn(async move {
        let mut req_counter = 0u64;
        loop {
            tokio::select! {
                _ = rx.changed() => {
                    if *rx.borrow() {
                        break;
                    }
                }
                acc = listener.accept() => {
                    let Ok((mut sock, _)) = acc else { continue; };
                    req_counter = req_counter.wrapping_add(1);
                    let turn_no = req_counter;
                    tokio::spawn(async move {
                        let _ = handle_simulated_freetoken_conn(&mut sock, turn_no).await;
                    });
                }
            }
        }
    });
    Ok((port, tx))
}

async fn handle_simulated_freetoken_conn(sock: &mut TcpStream, turn_no: u64) -> Result<(), ()> {
    let _ = sock.set_nodelay(true);
    let mut buf = vec![0u8; 16_384];
    let mut filled = 0usize;
    let mut header_end = None;
    while filled < buf.len() {
        let n = sock.read(&mut buf[filled..]).await.map_err(|_| ())?;
        if n == 0 {
            break;
        }
        filled += n;
        if let Some(pos) = buf[..filled].windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = Some(pos + 4);
            break;
        }
    }
    let Some(hend) = header_end else {
        return Err(());
    };
    let hdr_str = String::from_utf8_lossy(&buf[..hend]).to_string();
    let first_line = hdr_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let _method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");
    let content_len: usize = hdr_str
        .lines()
        .find_map(|l| {
            let low = l.to_ascii_lowercase();
            low.strip_prefix("content-length:")
                .and_then(|v| v.trim().parse().ok())
        })
        .unwrap_or(0);
    while filled < hend.saturating_add(content_len) && filled < buf.len() {
        let n = sock.read(&mut buf[filled..]).await.map_err(|_| ())?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    let body_end = hend.saturating_add(content_len).min(filled);
    let req_body = String::from_utf8_lossy(&buf[hend..body_end]);

    // Simulate occasional 2ms PCIe cache-miss burst every 7th turn
    if turn_no.is_multiple_of(7) {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    if path.starts_with("/v1/models") {
        let payload = json!({
            "object": "list",
            "data": [{
                "id": "freetoken-qstar-stress-moe",
                "object": "model",
                "owned_by": "freetoken-v0.2.5"
            }]
        })
        .to_string();
        write_json_200(sock, &payload).await
    } else if path.starts_with("/health") {
        write_json_200(sock, r#"{"status":"ok"}"#).await
    } else if path.starts_with("/v1/stats") {
        let payload = json!({
            "running_requests": 4,
            "waiting_requests": 0,
            "kv_usage_ratio": 0.34,
            "expert_cache_hit_rate": 0.904,
            "decode_tps": 39.3,
            "prefill_tps": 485.0
        })
        .to_string();
        write_json_200(sock, &payload).await
    } else if path.starts_with("/v1/messages") {
        let is_stream = req_body.contains("\"stream\":true") || req_body.contains("\"stream\": true");
        if is_stream {
            let sse = "event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_ft\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"freetoken-qstar-stress-moe\",\"usage\":{\"input_tokens\":24,\"output_tokens\":1}}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"q* co-execution verified.\"}}\n\n\
event: message_stop\n\
data: {\"type\":\"message_stop\"}\n\n";
            write_sse_200(sock, sse).await
        } else {
            let wants_reasoning = req_body.contains("reasoning_check");
            let content_txt = if wants_reasoning {
                "<think>Computing q* bandwidth split across 32 DDR5 CPU cores and PCIe Gen4 x16 DMA.</think>q* bandwidth-adaptive MoE co-execution verified."
            } else {
                "q* bandwidth-adaptive MoE co-execution verified."
            };
            let payload = json!({
                "id": format!("msg_ft_{turn_no}"),
                "type": "message",
                "role": "assistant",
                "model": "freetoken-qstar-stress-moe",
                "content": [{ "type": "text", "text": content_txt }],
                "stop_reason": "end_turn",
                "usage": { "input_tokens": 28, "output_tokens": 12 }
            })
            .to_string();
            write_json_200(sock, &payload).await
        }
    } else {
        let is_stream = req_body.contains("\"stream\":true") || req_body.contains("\"stream\": true");
        if is_stream {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            sock.write_all(hdr.as_bytes()).await.map_err(|_| ())?;
            for tok in ["q*", " CPU+PCIe+GPU", " co-exec", " OK"] {
                let chunk = format!(
                    "data: {}\n\n",
                    json!({
                        "id": format!("chatcmpl-ft-{turn_no}"),
                        "object": "chat.completion.chunk",
                        "model": "freetoken-qstar-stress-moe",
                        "choices": [{ "index": 0, "delta": { "content": tok }, "finish_reason": Value::Null }]
                    })
                );
                if sock.write_all(chunk.as_bytes()).await.is_err() {
                    return Ok(());
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            let done = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({
                    "id": format!("chatcmpl-ft-{turn_no}"),
                    "object": "chat.completion.chunk",
                    "model": "freetoken-qstar-stress-moe",
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 32, "completion_tokens": 12, "total_tokens": 44 },
                    "timings": { "queue_ms": 0.4, "predicted_per_second": 39.3, "draft_n_accepted": 3 }
                })
            );
            let _ = sock.write_all(done.as_bytes()).await;
            Ok(())
        } else {
            let wants_reasoning = req_body.contains("reasoning_check");
            let content_txt = if wants_reasoning {
                "<think>Computing q* bandwidth split across 32 DDR5 CPU cores and PCIe Gen4 x16 DMA.</think>q* CPU+PCIe+GPU bandwidth-adaptive co-execution verified."
            } else {
                "q* CPU+PCIe+GPU bandwidth-adaptive co-execution verified."
            };
            let payload = json!({
                "id": format!("chatcmpl-ft-{turn_no}"),
                "object": "chat.completion",
                "model": "freetoken-qstar-stress-moe",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": content_txt },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 32, "completion_tokens": 12, "total_tokens": 44 },
                "timings": { "queue_ms": 0.35, "predicted_per_second": 39.3, "draft_n_accepted": 3 },
                "moe_cache_report": { "hit_rate": 0.904, "vram_experts_gb": 13.8, "ram_experts_gb": 122.7 }
            })
            .to_string();
            write_json_200(sock, &payload).await
        }
    }
}

async fn write_json_200(sock: &mut TcpStream, body: &str) -> Result<(), ()> {
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    sock.write_all(resp.as_bytes()).await.map_err(|_| ())
}

async fn write_sse_200(sock: &mut TcpStream, body: &str) -> Result<(), ()> {
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    sock.write_all(resp.as_bytes()).await.map_err(|_| ())
}

pub(super) async fn async_http_request(
    method: &str,
    host_port: &str,
    path: &str,
    body: Option<&str>,
    extra_headers: &[(&str, &str)],
    abort_after_first_chunk: bool,
    timeout_ms: u64,
) -> Result<(u16, String), String> {
    let dur = Duration::from_millis(timeout_ms.clamp(200, 120_000));
    tokio::time::timeout(dur, async move {
        let mut sock = TcpStream::connect(host_port)
            .await
            .map_err(|e| format!("connect {host_port} failed: {e}"))?;
        let _ = sock.set_nodelay(true);
        let payload = body.unwrap_or("");
        let mut hdr = String::with_capacity(256 + payload.len());
        hdr.push_str(&format!("{method} {path} HTTP/1.1\r\nHost: {host_port}\r\n"));
        if method == "POST" {
            hdr.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                payload.len()
            ));
        }
        for (k, v) in extra_headers {
            hdr.push_str(&format!("{k}: {v}\r\n"));
        }
        hdr.push_str("Connection: close\r\n\r\n");
        hdr.push_str(payload);
        sock.write_all(hdr.as_bytes())
            .await
            .map_err(|e| format!("write failed: {e}"))?;

        if abort_after_first_chunk {
            let mut small = [0u8; 512];
            let n = sock
                .read(&mut small)
                .await
                .map_err(|e| format!("read first chunk failed: {e}"))?;
            let preview = String::from_utf8_lossy(&small[..n]).to_string();
            let code = preview
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|c| c.parse::<u16>().ok())
                .unwrap_or(500);
            drop(sock);
            return Ok((code, preview));
        }

        let mut raw = Vec::with_capacity(4_096);
        sock.read_to_end(&mut raw)
            .await
            .map_err(|e| format!("read failed: {e}"))?;
        let txt = String::from_utf8_lossy(&raw);
        let (resp_hdr, resp_body) = txt
            .split_once("\r\n\r\n")
            .ok_or_else(|| "malformed HTTP response".to_string())?;
        let code = resp_hdr
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(500);
        Ok((code, super::decode_http_body(resp_hdr, resp_body)))
    })
    .await
    .map_err(|_| format!("HTTP {method} {path} timed out after {timeout_ms}ms"))?
}
