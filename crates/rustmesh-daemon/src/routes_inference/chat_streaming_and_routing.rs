//! Multi-objective KV+Load+Thermal failover chain builder and chunk-safe SSE stream response builder.

use crate::*;
use super::models_and_sse::{SseLineAccumulator, SseUsageFilter};

#[derive(Clone)]
pub(super) struct RouteAttempt {
    pub(super) node_id: String,
    pub(super) url: String,
    pub(super) model: String,
    pub(super) execution_mode: &'static str,
}

pub(super) struct WorkloadActivityGuard {
    pub(super) workloads: Arc<Mutex<persistence::LiveWorkloadTracker>>,
    pub(super) ws_notify: tokio::sync::broadcast::Sender<()>,
    pub(super) request_id: String,
    pub(super) started_at: Instant,
    pub(super) finished: bool,
}

impl WorkloadActivityGuard {
    pub(super) fn update_route(&self, node_id: &str, model: &str) {
        if let Ok(mut w) = self.workloads.lock() {
            w.update_route(&self.request_id, node_id, model);
        }
        crate::ws_stream::invalidate_ws_snapshot_cache();
        let _ = self.ws_notify.send(());
    }

    pub(super) fn finish_with(mut self, completion_tokens: u64, status: &str) {
        self.finished = true;
        if let Ok(mut w) = self.workloads.lock() {
            w.finish(
                &self.request_id,
                self.started_at.elapsed().as_millis() as u64,
                completion_tokens,
                status,
            );
        }
        crate::ws_stream::invalidate_ws_snapshot_cache();
        let _ = self.ws_notify.send(());
    }
}

impl Drop for WorkloadActivityGuard {
    fn drop(&mut self) {
        if !self.finished {
            if let Ok(mut w) = self.workloads.lock() {
                w.finish(
                    &self.request_id,
                    self.started_at.elapsed().as_millis() as u64,
                    0,
                    "CLOSED",
                );
            }
            crate::ws_stream::invalidate_ws_snapshot_cache();
            let _ = self.ws_notify.send(());
        }
    }
}

pub(super) struct LeaseDropGuard {
    pub(super) engine: Arc<Mutex<RustMeshFrontierEngine>>,
    pub(super) lease_id: String,
    pub(super) disarmed: bool,
}

impl Drop for LeaseDropGuard {
    fn drop(&mut self) {
        if !self.disarmed {
            if let Ok(mut eng) = self.engine.lock() {
                eng.lease_arbiter.release_lease(&self.lease_id);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_multi_objective_chat_failover_chain(
    st: &DaemonState,
    tel: &CachedWorkstationTelemetry,
    residents: &[String],
    chosen_model: &str,
    prompt_concat: &str,
    prompt_tokens_est: u32,
    priority: ProjectPriorityTier,
    radix_hit_ratio: f64,
    local_only: bool,
    hub_local_gpu_excluded: bool,
    hub_thermal_latched_pre: bool,
    op_thresh_pre: &rustmesh_core::OperatorThresholds,
    now_s: u64,
) -> Result<(Vec<RouteAttempt>, Option<Value>), Box<Response>> {
    let mut attempts: Vec<RouteAttempt> = Vec::new();
    let mut multi_objective_verdict_json: Option<Value> = None;
        let local_hub_id = st.mesh_hub.identity.node_id.clone();
        let local_node_spec = local_workstation_mesh_node(&local_hub_id, tel);
        let local_holds_warm = residents.iter().any(|m| m.eq_ignore_ascii_case(chosen_model));
        let yield_local_on = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
        let remote_oai_peers: Vec<_> = st
            .mesh_hub
            .registry
            .openai_tunnel_peers()
            .into_iter()
            .filter(|(_, _, p)| super::peer_allowed_for_privacy(p, local_only))
            .collect();
        let (op_thresh, latched_nodes) = st
            .patrol
            .lock()
            .map(|mut p| {
                let th = p.thresholds.clone();
                let mut latched = std::collections::BTreeSet::new();
                let hub_l = p.update_thermal_hysteresis_latch(
                    &local_hub_id,
                    tel.gpu_temp_c,
                    th.thermal_auto_yield_c,
                    th.thermal_resume_c,
                    now_s,
                );
                if hub_l {
                    latched.insert(local_hub_id.clone());
                }
                for (nid, _, peer) in &remote_oai_peers {
                    let pol = rustmesh_core::resolve_device_training_policy(
                        &th,
                        nid,
                        &peer.node.gpu_model,
                        peer.node.total_vram_or_uma_mib,
                        &peer.node.os_family,
                        false,
                    );
                    let trip = pol.thermal_pause_c.min(th.thermal_auto_yield_c);
                    let res = pol.thermal_resume_c.min(th.thermal_resume_c);
                    if p.update_thermal_hysteresis_latch(nid, peer.gpu_temp_c, trip, res, now_s) {
                        latched.insert(nid.clone());
                    }
                }
                (th, latched)
            })
            .unwrap_or_default();

        let candidates: Vec<MultiObjectiveRouteCandidate> = {
            let eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
            let preble_warm_peers = eng.peer_orchestrator.preble_warm_peers_for_prefix(prompt_concat);
            let local_preble_hit = preble_warm_peers.iter().any(|id| id == &local_hub_id);
            // WDDM Co-Tenant Spill Protection + 1-Click "Yield Local GPU" (v2.0.0):
            let local_cotenant_load_penalty: u32 = if yield_local_on {
                64
            } else if tel.wddm_spill_risk {
                8
            } else if tel.external_heavy_load {
                4
            } else {
                0
            };
            let (local_obs_tok_s, local_slo_q, local_press_q) =
                eng.peer_orchestrator.peer_lyapunov_signals(&local_hub_id, now_s);
            let mut list: Vec<MultiObjectiveRouteCandidate> = Vec::new();
            // Exclude local Hub candidate when yielded or thermally latched (never
            // merely penalize with a finite constant and route onto a shielded/overheating GPU!).
            if !hub_local_gpu_excluded {
                list.push(MultiObjectiveRouteCandidate {
                    node_id: local_hub_id.clone(),
                    base_url: st.upstream_openai_base.clone(),
                    holds_model_warm: local_holds_warm,
                    prefix_hit_ratio: if local_holds_warm {
                        radix_hit_ratio.max(if local_preble_hit { 0.72 } else { 0.0 })
                    } else {
                        0.0
                    },
                    active_in_flight_requests: (eng.ordered_chaos.active_in_flight as u32)
                        .saturating_add(local_cotenant_load_penalty),
                    gpu_temp_c: tel.gpu_temp_c.saturating_add(if tel.thermal_throttling { 12 } else { 0 }),
                    gpu_util_pct: tel.gpu_util_pct as u32,
                    rtt_ms: 0.0,
                    mem_bandwidth_gbps: local_node_spec.mem_bandwidth_gbps,
                    fp16_tflops: local_node_spec.fp16_tflops,
                    fp16_tensor_unlocked: false,
                    observed_ewma_tok_s: local_obs_tok_s,
                    lyapunov_slo_deficit_ms: local_slo_q,
                    lyapunov_pressure_score: local_press_q,
                    circuit_admitted: eng.circuit_breakers.is_admitted(&local_hub_id, now_s),
                });
            }
            for (_nid, tunnel_url, p) in &remote_oai_peers {
                let warm = p
                    .node
                    .warm_models
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(chosen_model));
                let peer_preble_hit = preble_warm_peers.iter().any(|id| id == &p.node.node_id);
                let (peer_obs_tok_s, peer_slo_q, peer_press_q) =
                    eng.peer_orchestrator.peer_lyapunov_signals(&p.node.node_id, now_s);
                let unlocked = p.node.fp16_tflops >= 120.0
                    && p.node.os_family.eq_ignore_ascii_case("linux")
                    && (p.node.gpu_model.to_ascii_lowercase().contains("3090")
                        || p.node.gpu_model.to_ascii_lowercase().contains("4090")
                        || p.node.gpu_model.to_ascii_lowercase().contains("4080")
                        || p.node.gpu_model.to_ascii_lowercase().contains("4070"));
                list.push(MultiObjectiveRouteCandidate {
                    node_id: p.node.node_id.clone(),
                    base_url: tunnel_url.clone(),
                    holds_model_warm: warm,
                    prefix_hit_ratio: if warm {
                        if peer_preble_hit { 0.80 } else { 0.35 }
                    } else if peer_preble_hit {
                        0.45
                    } else {
                        0.0
                    },
                    active_in_flight_requests: p.active_requests,
                    gpu_temp_c: p.gpu_temp_c,
                    gpu_util_pct: p.gpu_util_pct,
                    rtt_ms: p.node.rtt_ms,
                    mem_bandwidth_gbps: p.node.mem_bandwidth_gbps,
                    fp16_tflops: p.node.fp16_tflops,
                    fp16_tensor_unlocked: unlocked,
                    observed_ewma_tok_s: peer_obs_tok_s,
                    lyapunov_slo_deficit_ms: peer_slo_q,
                    lyapunov_pressure_score: peer_press_q,
                    circuit_admitted: eng.circuit_breakers.is_admitted(&p.node.node_id, now_s),
                });
            }
            list
        };

        // When the caller explicitly names a model (not `rustmesh-auto`/`auto`) and at least
        // one candidate node actually holds that exact model warm, NEVER let a faster peer
        // running a *different* model hijack the request and answer with the wrong weights.
        // Preserve an eligible local upstream (`local_hub_id`) as a last-resort failover in case
        // every warm remote peer crashes mid-flight.
        let is_auto_model = chosen_model.trim().is_empty()
            || chosen_model.eq_ignore_ascii_case("rustmesh-auto")
            || chosen_model.eq_ignore_ascii_case("auto");
        let local_failover_candidate = candidates
            .iter()
            .find(|c| c.node_id == local_hub_id && c.circuit_admitted)
            .cloned();
        let effective_candidates: Vec<MultiObjectiveRouteCandidate> =
            if !is_auto_model && candidates.iter().any(|c| c.holds_model_warm) {
                candidates
                    .into_iter()
                    .filter(|c| c.holds_model_warm)
                    .collect()
            } else {
                candidates
            };

        if let Some(verdict) = select_best_kv_load_thermal_peer_with_limits(
            &effective_candidates,
            prompt_tokens_est,
            priority,
            op_thresh.thermal_auto_yield_c,
            op_thresh.thermal_warn_c,
            &latched_nodes,
        ) {
            multi_objective_verdict_json = serde_json::to_value(&verdict).ok();
            for nid in &verdict.ordered_failover_chain {
                if let Some(c) = effective_candidates.iter().find(|x| &x.node_id == nid) {
                    let mode = if c.node_id == local_hub_id {
                        "upstream_cotenant_proxy"
                    } else {
                        "quic_encrypted_peer_openai_tunnel"
                    };
                    attempts.push(RouteAttempt {
                        node_id: c.node_id.clone(),
                        url: format!("{}/chat/completions", c.base_url.trim_end_matches('/')),
                        model: chosen_model.to_string(),
                        execution_mode: mode,
                    });
                }
            }
        }
        if let Some(local_fb) = local_failover_candidate {
            if !attempts.iter().any(|a| a.node_id == local_fb.node_id) {
                attempts.push(RouteAttempt {
                    node_id: local_fb.node_id,
                    url: format!("{}/chat/completions", local_fb.base_url.trim_end_matches('/')),
                    model: chosen_model.to_string(),
                    execution_mode: "upstream_cotenant_proxy",
                });
            }
        }
        // Only fall back to local upstream when the Hub GPU is NOT yielded/latched
        // and its circuit breaker is admitted; otherwise return a bounded, explicit 503.
        if attempts.is_empty() {
            let local_circuit_ok = st
                .engine
                .lock()
                .map(|e| e.circuit_breakers.is_admitted(&local_hub_id, now_s))
                .unwrap_or(true);
            if !hub_local_gpu_excluded && local_circuit_ok {
                attempts.push(RouteAttempt {
                    node_id: local_hub_id,
                    url: format!(
                        "{}/chat/completions",
                        st.upstream_openai_base.trim_end_matches('/')
                    ),
                    model: chosen_model.to_string(),
                    execution_mode: "upstream_cotenant_proxy",
                });
            } else {
                let reason = if yield_local_on || hub_thermal_latched_pre {
                    "No eligible compute node available: Hub local GPU is yielded or thermally protected and no healthy remote peer is ready.".to_string()
                } else {
                    format!(
                        "No eligible compute node available for model '{chosen_model}': no active worker is serving it and the fallback upstream endpoint is unreachable or circuit-open."
                    )
                };
                return Err(Box::new((
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({
                        "error": {
                            "message": reason,
                            "type": "rustmesh_capacity_unavailable",
                            "model": chosen_model,
                            "hub_yielded": yield_local_on,
                            "hub_thermal_latched": hub_thermal_latched_pre,
                            "hub_gpu_temp_c": tel.gpu_temp_c,
                            "thermal_auto_yield_c": op_thresh_pre.thermal_auto_yield_c
                        }
                    })),
                )
                    .into_response()));
            }
        }
    Ok((attempts, multi_objective_verdict_json))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stream_sse_chat_response(
    st: &DaemonState,
    resp: reqwest::Response,
    status_code: StatusCode,
    hide_usage: bool,
    tel: &CachedWorkstationTelemetry,
    attempt: &RouteAttempt,
    attempt_idx: usize,
    request_id: &str,
    lease_id: &str,
    selected_tier: rustmesh_core::ModelComplexityCascadeTier,
    prompt_concat: &str,
    t0: Instant,
    managed_since: Instant,
    slo_budget_ms: u64,
    dispatch_decision: &OrderedChaosDispatchDecision,
    current_aimd_limit: usize,
    workload_guard: &mut Option<WorkloadActivityGuard>,
    lease_guard: &mut LeaseDropGuard,
    slot_guard: OrderedChaosSlotGuard,
) -> Response {
                    let is_ok = status_code.is_success();
                    // Look up the actual routed peer's GPU temp/VRAM util instead of poisoning
                    // cool remote peers with local Hub thermals!
                    let (routed_temp_c, routed_vram_pct) = st
                        .mesh_hub
                        .registry
                        .list_peers()
                        .into_iter()
                        .find(|p| p.node.node_id == attempt.node_id)
                        .map(|p| {
                            let tot = p.node.total_vram_or_uma_mib.max(1) as f64;
                            let used = p.node.total_vram_or_uma_mib.saturating_sub(p.node.usable_vram_mib) as f64;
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
                    let content_type = resp
                        .headers()
                        .get(header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("text/event-stream; charset=utf-8")
                        .to_string();
                    // Chunk-boundary-safe SSE stream metering:
                    // Buffers partial lines across arbitrary TCP chunks, ignores `data: [DONE]`,
                    // prefers reported `usage.completion_tokens` when present, and records
                    // circuit/bandit/Lyapunov/histogram feedback ONCE at actual stream completion!
                    let sse_state = Arc::new(Mutex::new(SseLineAccumulator::default()));
                    struct SseMeterDrop {
                        supervisor: Option<Arc<Mutex<process_supervisor::RealProcessSupervisor>>>,
                        engine: Arc<Mutex<RustMeshFrontierEngine>>,
                        workloads: Arc<Mutex<persistence::LiveWorkloadTracker>>,
                        ws_notify: tokio::sync::broadcast::Sender<()>,
                        request_id: String,
                        lease_id: String,
                        node_id: String,
                        model_name: String,
                        selected_tier: rustmesh_core::ModelComplexityCascadeTier,
                        prompt_concat: String,
                        http_ok: bool,
                        http_5xx: bool,
                        started_at: Instant,
                        managed_since: Instant,
                        slo_budget_ms: u64,
                        gpu_temp_c: u32,
                        vram_util_pct: f64,
                        sse_state: Arc<Mutex<SseLineAccumulator>>,
                        slot_guard: Option<OrderedChaosSlotGuard>,
                    }
                    impl Drop for SseMeterDrop {
                        fn drop(&mut self) {
                            let (toks, stream_errored, terminal, sample) = if let Ok(mut acc) = self.sse_state.lock() {
                                acc.finish();
                                (acc.effective_tokens(), acc.had_error, acc.terminal,
                                    acc.completion_sample(self.started_at, self.started_at.elapsed()))
                            } else {
                                (0, true, false, None)
                            };
                            // A cancelled stream is not a completed response or a backend outage.
                            let final_ok = self.http_ok && !stream_errored && terminal;
                            let client_aborted = self.http_ok && !stream_errored && !terminal;
                            let elapsed = self.started_at.elapsed();
                            let elapsed_ms = elapsed.as_millis() as u64;
                            let elapsed_f64_ms = elapsed.as_secs_f64() * 1_000.0;
                            let sample = sample.filter(|_| final_ok);
                            let tok_s = sample.as_ref().map_or(0.0, |s| s.decode_tok_s.unwrap_or(s.output_tok_s));
                            rustmesh_core::record_flight_event(
                                "inference",
                                "completion",
                                if final_ok || client_aborted { "info" } else { "error" },
                                json!({
                                    "stream": true,
                                    "model": self.model_name,
                                    "node_id": self.node_id,
                                    "ok": final_ok,
                                    "client_aborted": client_aborted,
                                    "wall_ms": elapsed_ms,
                                    "completion_tokens": toks,
                                    "decode_tok_s": sample.as_ref().and_then(|s| s.decode_tok_s).or_else(|| (tok_s > 0.0).then_some(tok_s)),
                                    "prefill_tok_s": sample.as_ref().and_then(|s| s.prompt_tok_s),
                                    "ttft_ms": sample.as_ref().and_then(|s| s.first_output_ms.or(s.first_content_ms)),
                                    "prompt_tokens": sample.as_ref().and_then(|s| s.prompt_tokens),
                                    "cached_prompt_tokens": sample.as_ref().and_then(|s| s.cached_prompt_tokens),
                                    "hit_token_limit": sample.as_ref().is_some_and(|s| s.hit_token_limit),
                                }),
                            );
                            if let (Some(sup), Some(sample)) = (&self.supervisor, sample) {
                                if let Ok(mut sup) = sup.lock() {
                                    sup.record_completion(&self.node_id, self.managed_since, sample);
                                }
                            }
                            if let Some(sg) = self.slot_guard.take() {
                                sg.finish(toks, final_ok);
                            }
                            if let Ok(mut w) = self.workloads.lock() {
                                w.finish(
                                    &self.request_id,
                                    elapsed_ms,
                                    toks,
                                    if final_ok { "OK" } else { "ERR" },
                                );
                            }
                            crate::ws_stream::invalidate_ws_snapshot_cache();
                            let _ = self.ws_notify.send(());
                            if let Ok(mut eng) = self.engine.lock() {
                                eng.lease_arbiter.release_lease(&self.lease_id);
                                eng.hedge_budget.observe_request();
                                eng.latency_histogram.observe_ms(elapsed_f64_ms);
                                if final_ok {
                                    eng.circuit_breakers.record_success(&self.node_id);
                                    eng.completed_requests = eng.completed_requests.saturating_add(1);
                                    eng.cumulative_generated_tokens = eng
                                        .cumulative_generated_tokens
                                        .saturating_add(toks);
                                } else if self.http_5xx || stream_errored {
                                    // Only trip backend circuit breakers on HTTP 5xx or upstream transport error
                                    // (never on HTTP 4xx client payload errors or benign browser tab close!).
                                    eng.circuit_breakers.record_failure(&self.node_id, now_epoch_s());
                                }
                                if final_ok || self.http_5xx || stream_errored {
                                    eng.route_bandit.record_outcome(
                                        self.selected_tier,
                                        final_ok,
                                        tok_s,
                                    );
                                    eng.peer_orchestrator.record_turn_feedback(
                                        &self.node_id,
                                        elapsed_f64_ms,
                                        self.slo_budget_ms,
                                        tok_s,
                                        self.gpu_temp_c,
                                        self.vram_util_pct,
                                        Some(&self.prompt_concat),
                                    );
                                }
                            }
                        }
                    }
                    // Hand off lifecycle & GPU lease ownership from request guard to the live SSE stream drop guard
                    if let Some(mut wg) = workload_guard.take() {
                        wg.finished = true;
                    }
                    lease_guard.disarmed = true;
                    let meter_guard = SseMeterDrop {
                        supervisor: (attempt.execution_mode == "managed_os_worker").then(|| Arc::clone(&st.supervisor)),
                        engine: Arc::clone(&st.engine),
                        workloads: Arc::clone(&st.workloads),
                        ws_notify: st.ws_notify.clone(),
                        request_id: request_id.to_string(),
                        lease_id: lease_id.to_string(),
                        node_id: attempt.node_id.clone(),
                        model_name: attempt.model.clone(),
                        selected_tier,
                        prompt_concat: prompt_concat.to_string(),
                        http_ok: is_ok,
                        http_5xx: status_code.is_server_error(),
                        started_at: t0,
                        managed_since,
                        slo_budget_ms,
                        gpu_temp_c: routed_temp_c,
                        vram_util_pct: routed_vram_pct,
                        sse_state: Arc::clone(&sse_state),
                        slot_guard: Some(slot_guard),
                    };
                    let mut usage_filter = (hide_usage && is_ok
                        && content_type.starts_with("text/event-stream")).then(SseUsageFilter::default);
                    let byte_stream = resp
                        .bytes_stream()
                        .map(|chunk| chunk.map(Some))
                        .chain(futures_util::stream::once(async { Ok(None) }))
                        .map(move |chunk_res| {
                            let _keep = &meter_guard;
                            if let Ok(mut acc) = sse_state.lock() {
                                match &chunk_res {
                                    Ok(Some(bytes)) => acc.push_bytes(bytes),
                                    Ok(None) => acc.finish(),
                                    Err(_) => acc.had_error = true,
                                }
                            }
                            match chunk_res {
                                Ok(bytes) => match &mut usage_filter {
                                    Some(filter) => filter.push(bytes.as_deref()).inspect_err(|_| {
                                        if let Ok(mut acc) = sse_state.lock() { acc.had_error = true; }
                                    }),
                                    None => Ok(bytes.unwrap_or_default()),
                                },
                                Err(error) => Err(std::io::Error::other(error)),
                            }
                        });
                    Response::builder()
                        .status(status_code)
                        .header(header::CONTENT_TYPE, content_type)
                        .header(header::CACHE_CONTROL, "no-cache")
                        .header("x-request-id", request_id)
                        .header("x-rustmesh-execution-mode", attempt.execution_mode)
                        .header("x-rustmesh-routed-node", &attempt.node_id)
                        .header("x-rustmesh-failover-attempts", attempt_idx.to_string())
                        .header("x-rustmesh-queue-wait-ms", dispatch_decision.queue_wait_ms.to_string())
                        .header("x-rustmesh-mlfq-level", dispatch_decision.mlfq_level.as_str())
                        .header("x-rustmesh-concurrency-limit", current_aimd_limit.to_string())
                        .header("x-rustmesh-resolved-model", &attempt.model)
                        .body(Body::from_stream(byte_stream))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Computes a bounded continuation token budget for swallowed-thinking rescue turns so small
/// caller budgets (e.g. `max_tokens: 48`) never balloon to `512` tokens and abort mid-RPC.
pub(crate) fn compute_thinking_rescue_max_tokens(payload: &Value) -> u64 {
    let requested = payload
        .get("max_completion_tokens")
        .or_else(|| payload.get("max_tokens"))
        .and_then(Value::as_u64);
    match requested {
        Some(n) if n > 0 => n.saturating_mul(2).clamp(64, 256),
        _ => 256,
    }
}

pub(super) async fn rescue_swallowed_thinking_response_if_needed(
    st: &DaemonState,
    attempt_url: &str,
    payload: &Value,
    body_val: &mut Value,
    recovery_timeout: Duration,
) -> Option<&'static str> {
    // CRITICAL (`P0-08` fix): When the model emitted OpenAI `tool_calls` or legacy `function_call`,
    // `message.content` is legitimately `null` or `""` (or holds only `<think>...</think>`).
    // NEVER treat tool-calling turns as swallowed-empty, NEVER overwrite `content` with prose,
    // and NEVER issue a continuation retry that clobbers the tool call!
    let has_tool_calls = body_val
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty())
        || body_val
            .pointer("/choices/0/message/function_call")
            .is_some_and(|v| !v.is_null())
        || body_val
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .is_some_and(|f| f == "tool_calls" || f == "function_call");
    let raw_c = body_val
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let raw_r = body_val
        .pointer("/choices/0/message/reasoning_content")
        .and_then(Value::as_str)
        .map(str::to_string);
    let fin = body_val
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .map(str::to_string);

    if has_tool_calls {
        if !raw_c.is_empty() {
            let sanitized = rustmesh_core::sanitize_thinking_response(
                &raw_c,
                raw_r.as_deref(),
                fin.as_deref(),
                true,
            );
            if sanitized.had_thinking_markup {
                if let Some(msg_obj) = body_val
                    .pointer_mut("/choices/0/message")
                    .and_then(Value::as_object_mut)
                {
                    let cleaned = if sanitized.was_swallowed_empty {
                        Value::Null
                    } else {
                        Value::String(sanitized.content)
                    };
                    msg_obj.insert("content".into(), cleaned);
                    if let Some(rc) = sanitized.reasoning_content {
                        msg_obj.insert("reasoning_content".into(), Value::String(rc));
                    }
                }
            }
        }
        return None;
    }

    let strict_json_format = payload
        .get("response_format")
        .and_then(|rf| rf.get("type").and_then(Value::as_str))
        .is_some_and(|t| t == "json_object" || t == "json_schema");

    let mut thinking_rescue_tag: Option<&'static str> = None;
    let sanitized = rustmesh_core::sanitize_thinking_response(
        &raw_c,
        raw_r.as_deref(),
        fin.as_deref(),
        true,
    );
    if sanitized.was_swallowed_empty || sanitized.had_thinking_markup {
        let mut final_text = sanitized.content.clone();
        if sanitized.needs_continuation_retry && !recovery_timeout.is_zero() {
            let rescue_budget = compute_thinking_rescue_max_tokens(payload);
            let mut cont_payload = payload.clone();
            if let Some(obj) = cont_payload.as_object_mut() {
                if obj.contains_key("max_completion_tokens") && !obj.contains_key("max_tokens") {
                    obj.insert("max_completion_tokens".into(), json!(rescue_budget));
                } else {
                    obj.insert("max_tokens".into(), json!(rescue_budget));
                }
                obj.insert("reasoning_effort".into(), json!("none"));
                obj.insert("chat_template_kwargs".into(), json!({ "enable_thinking": false }));
                if let Some(msgs) = obj.get_mut("messages").and_then(Value::as_array_mut) {
                    let trace_tail: String = sanitized
                        .reasoning_content
                        .as_deref()
                        .unwrap_or("")
                        .chars()
                        .take(1_200)
                        .collect();
                    msgs.push(json!({
                        "role": "assistant",
                        "content": format!("<think>{trace_tail}</think>\n")
                    }));
                    msgs.push(json!({
                        "role": "user",
                        "content": "Output ONLY the final concise answer now without repeating thinking steps."
                    }));
                }
            }
            if let Ok(cont_resp) = st
                .http_client
                .post(attempt_url)
                .timeout(recovery_timeout)
                .json(&cont_payload)
                .send()
                .await
            {
                if cont_resp.status().is_success() {
                    if let Ok(cv) = cont_resp.json::<Value>().await {
                        let cont_raw = cv
                            .pointer("/choices/0/message/content")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let cont_clean = rustmesh_core::sanitize_thinking_response(cont_raw, None, None, true);
                        if !cont_clean.content.trim().is_empty() && !cont_clean.was_swallowed_empty {
                            final_text = cont_clean.content;
                            thinking_rescue_tag = Some("continuation");
                        }
                    }
                }
            }
        }
        // Never inject English fallback prose into a strict `json_object` / `json_schema` response (`P0-08` fix)
        if strict_json_format
            && final_text.starts_with("Unable to emit final answer within the current token budget")
        {
            final_text = "{}".to_string();
        }
        if thinking_rescue_tag.is_none() && sanitized.rescued_from_reasoning {
            thinking_rescue_tag = Some("rescued");
        }
        if let Some(msg_obj) = body_val.pointer_mut("/choices/0/message").and_then(Value::as_object_mut) {
            msg_obj.insert("content".into(), Value::String(final_text));
            if let Some(rc) = sanitized.reasoning_content {
                msg_obj.insert("reasoning_content".into(), Value::String(rc));
            }
        }
    }
    thinking_rescue_tag
}

#[cfg(test)]
mod thinking_rescue_budget_tests {
    use super::compute_thinking_rescue_max_tokens;
    use serde_json::json;

    #[test]
    fn thinking_rescue_max_tokens_stays_bounded_by_caller_budget() {
        assert_eq!(compute_thinking_rescue_max_tokens(&json!({ "max_tokens": 48 })), 96);
        assert_eq!(compute_thinking_rescue_max_tokens(&json!({ "max_tokens": 16 })), 64);
        assert_eq!(compute_thinking_rescue_max_tokens(&json!({ "max_tokens": 512 })), 256);
        assert_eq!(
            compute_thinking_rescue_max_tokens(&json!({ "max_completion_tokens": 80 })),
            160
        );
        assert_eq!(compute_thinking_rescue_max_tokens(&json!({})), 256);
    }
}
