//! OpenAI /v1/embeddings and Anthropic /v1/messages inference gateway routes.

use crate::*;

/// OpenAI-compatible `/v1/embeddings` proxy with automatic failover across healthy QUIC OpenAI
/// peers + local upstream (respecting `x-rustmesh-privacy: local-only` & co-tenant load guard).
pub(crate) async fn v1_embeddings_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    if payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "SSE streaming is not supported on OpenAI /v1/embeddings; omit stream or set stream: false.",
                }
            })),
        )
            .into_response();
    }
    let request_id = resolve_request_id(&headers);
    let project_id = headers
        .get("x-rustmesh-project")
        .or_else(|| headers.get("x-meshborne-project"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("embeddings")
        .to_string();
    let local_only = is_local_only_requested(&headers);
    let req_model_hint = payload.get("model").and_then(Value::as_str).unwrap_or("embeddings");
    if let Ok(mut w) = st.workloads.lock() {
        w.start(
            &request_id,
            &project_id,
            "tier1_foreground_project",
            req_model_hint,
            &st.mesh_hub.identity.node_id,
            false,
        );
    }
    crate::ws_stream::invalidate_ws_snapshot_cache();
    let _ = st.ws_notify.send(());
    let workload_guard = super::chat_streaming_and_routing::WorkloadActivityGuard {
        workloads: Arc::clone(&st.workloads),
        ws_notify: st.ws_notify.clone(),
        request_id: request_id.clone(),
        started_at: Instant::now(),
        finished: false,
    };
    let tel = st.telemetry_rx.borrow().clone();
    let now_s = now_epoch_s();
    let eligible_embed_peers: Vec<_> = st
        .mesh_hub
        .registry
        .openai_tunnel_peers()
        .into_iter()
        .filter(|(_, _, p)| super::peer_allowed_for_privacy(p, local_only))
        .collect();
    let admitted_map: std::collections::BTreeSet<String> = {
        let eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let mut ok = std::collections::BTreeSet::new();
        if eng.circuit_breakers.is_admitted(&st.mesh_hub.identity.node_id, now_s) {
            ok.insert(st.mesh_hub.identity.node_id.clone());
        }
        for (nid, _, _) in &eligible_embed_peers {
            if eng.circuit_breakers.is_admitted(nid, now_s) {
                ok.insert(nid.clone());
            }
        }
        ok
    };
    let local_base = st.upstream_openai_base.trim_end_matches('/').to_string();
    let peer_bases: Vec<(String, String)> = eligible_embed_peers
        .into_iter()
        .filter(|(nid, _, p)| p.last_tunnel_error.is_none() && admitted_map.contains(nid))
        .map(|(nid, url, _)| (nid, url.trim_end_matches('/').to_string()))
        .collect();

    let mut targets: Vec<(String, String, &'static str)> = Vec::new();
    let yield_local_on = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
    let (hub_thermal_latched, hub_yield_c) = st
        .patrol
        .lock()
        .map(|mut p| {
            let th = p.thresholds.clone();
            let l = p.update_thermal_hysteresis_latch(
                &st.mesh_hub.identity.node_id,
                tel.gpu_temp_c,
                th.thermal_auto_yield_c,
                th.thermal_resume_c,
                now_epoch_s(),
            );
            (l, th.thermal_auto_yield_c)
        })
        .unwrap_or((false, 74));
    let hub_local_gpu_excluded =
        yield_local_on || hub_thermal_latched || tel.gpu_temp_c >= hub_yield_c;
    let prefer_remote = hub_local_gpu_excluded
        || tel.thermal_throttling
        || tel.external_heavy_load
        || tel.wddm_spill_risk
        || tel.warm_residents.is_empty();
    if prefer_remote {
        for (nid, base) in &peer_bases {
            targets.push((nid.clone(), format!("{base}/embeddings"), "quic_encrypted_peer_openai_tunnel"));
        }
        if !hub_local_gpu_excluded && admitted_map.contains(&st.mesh_hub.identity.node_id) {
            targets.push((st.mesh_hub.identity.node_id.clone(), format!("{local_base}/embeddings"), "upstream_cotenant_proxy"));
        }
    } else {
        if admitted_map.contains(&st.mesh_hub.identity.node_id) {
            targets.push((st.mesh_hub.identity.node_id.clone(), format!("{local_base}/embeddings"), "upstream_cotenant_proxy"));
        }
        for (nid, base) in &peer_bases {
            targets.push((nid.clone(), format!("{base}/embeddings"), "quic_encrypted_peer_openai_tunnel"));
        }
    }
    if targets.is_empty() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "ok": false,
                "error": "No eligible compute node for /v1/embeddings: Hub local GPU is yielded or thermally protected and no healthy remote peer is ready."
            })),
        )
            .into_response();
    }

    let lease_id = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let grant = eng.lease_arbiter.acquire_lease_with_snapshot(
            &LeaseRequest {
                project_id: project_id.clone(),
                priority: ProjectPriorityTier::Tier1ForegroundProject,
                requested_model_weight_gb: 1.5,
                requested_context_tokens: 4_096,
                allow_warm_resident_piggyback: true,
                allow_lan_gpu_overflow: !local_only,
                ttl_seconds: 60,
            },
            tel.free_vram_mib,
            !tel.warm_residents.is_empty(),
            None,
        );
        grant.lease_id
    };
    let _lease_guard = super::chat_streaming_and_routing::LeaseDropGuard {
        engine: Arc::clone(&st.engine),
        lease_id,
        disarmed: false,
    };

    let mut last_err = String::from("no_targets");
    for (idx, (nid, target_url, mode)) in targets.iter().enumerate() {
        workload_guard.update_route(nid, req_model_hint);
        if local_only && !is_loopback_or_private_url(target_url) {
            if idx + 1 < targets.len() {
                continue;
            }
            workload_guard.finish_with(0, "PRIVACY_BLOCKED");
            return (
                StatusCode::UNAVAILABLE_FOR_LEGAL_REASONS,
                Json(json!({ "ok": false, "error": "PRIVACY_LOCAL_ONLY_BLOCK" })),
            )
                .into_response();
        }
        match st
            .http_client
            .post(target_url)
            .timeout(Duration::from_secs(60))
            .json(&payload)
            .send()
            .await
        {
            Ok(resp) => {
                let status =
                    StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
                let val = resp
                    .json::<Value>()
                    .await
                    .unwrap_or_else(|e| json!({"error": format!("embeddings_decode:{e}")}));
                if status.is_success() {
                    if let Ok(mut eng) = st.engine.lock() {
                        eng.circuit_breakers.record_success(nid);
                        eng.completed_requests = eng.completed_requests.saturating_add(1);
                    }
                    workload_guard.finish_with(0, "OK");
                    let mut out = (status, Json(val)).into_response();
                    if let Ok(hv) = axum::http::HeaderValue::from_str(mode) {
                        out.headers_mut().insert("x-rustmesh-execution-mode", hv);
                    }
                    if let Ok(hv) = axum::http::HeaderValue::from_str(nid) {
                        out.headers_mut().insert("x-rustmesh-target-node", hv);
                    }
                    return out;
                }
                if status.is_server_error() {
                    if let Ok(mut eng) = st.engine.lock() {
                        eng.circuit_breakers.record_failure(nid, now_epoch_s());
                    }
                }
                if idx + 1 >= targets.len() {
                    workload_guard.finish_with(0, "ERR");
                    let mut out = (status, Json(val)).into_response();
                    if let Ok(hv) = axum::http::HeaderValue::from_str(mode) {
                        out.headers_mut().insert("x-rustmesh-execution-mode", hv);
                    }
                    if let Ok(hv) = axum::http::HeaderValue::from_str(nid) {
                        out.headers_mut().insert("x-rustmesh-target-node", hv);
                    }
                    return out;
                }
                if let Ok(mut eng) = st.engine.lock() {
                    eng.peer_failovers_total = eng.peer_failovers_total.saturating_add(1);
                }
                last_err = format!("http_{status}");
            }
            Err(e) => {
                last_err = e.to_string();
                if let Ok(mut eng) = st.engine.lock() {
                    eng.circuit_breakers.record_failure(nid, now_epoch_s());
                    if idx + 1 < targets.len() {
                        eng.peer_failovers_total = eng.peer_failovers_total.saturating_add(1);
                    }
                }
            }
        }
    }
    workload_guard.finish_with(0, "ERR");
    (
        StatusCode::BAD_GATEWAY,
        Json(json!({ "ok": false, "error": format!("embeddings_upstream_error:{last_err}") })),
    )
        .into_response()
}

/// Anthropic Messages API compatibility (`POST /v1/messages`) routed across RustMesh managed
/// workers, healthy encrypted QUIC OpenAI peers (LAN & Tailscale peers), and local upstream
/// with automatic failover and fail-closed `x-rustmesh-privacy: local-only` enforcement.
pub(crate) async fn v1_anthropic_messages_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    if payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "SSE streaming is not supported on /v1/messages; omit stream or set stream: false (or use /v1/chat/completions for SSE streaming).",
                }
            })),
        )
            .into_response();
    }
    let request_id = resolve_request_id(&headers);
    let project_id = headers
        .get("x-rustmesh-project")
        .or_else(|| headers.get("x-meshborne-project"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("anthropic_messages")
        .to_string();
    let local_only = is_local_only_requested(&headers);
    let tel = st.telemetry_rx.borrow().clone();

    let requested_model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("rustmesh-auto")
        .to_string();
    if let Ok(mut w) = st.workloads.lock() {
        w.start(
            &request_id,
            &project_id,
            "tier1_foreground_project",
            &requested_model,
            &st.mesh_hub.identity.node_id,
            false,
        );
    }
    crate::ws_stream::invalidate_ws_snapshot_cache();
    let _ = st.ws_notify.send(());
    let msg_workload_guard = super::chat_streaming_and_routing::WorkloadActivityGuard {
        workloads: Arc::clone(&st.workloads),
        ws_notify: st.ws_notify.clone(),
        request_id: request_id.clone(),
        started_at: Instant::now(),
        finished: false,
    };
    let max_tokens = payload
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(1024);

    let mut oai_messages: Vec<Value> = Vec::new();
    if let Some(sys) = payload.get("system").and_then(Value::as_str) {
        oai_messages.push(json!({ "role": "system", "content": sys }));
    } else if let Some(sys_arr) = payload.get("system").and_then(Value::as_array) {
        let joined: String = sys_arr
            .iter()
            .filter_map(|blk| blk.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        if !joined.is_empty() {
            oai_messages.push(json!({ "role": "system", "content": joined }));
        }
    }
    if let Some(msgs) = payload.get("messages").and_then(Value::as_array) {
        for m in msgs {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = if let Some(s) = m.get("content").and_then(Value::as_str) {
                s.to_string()
            } else if let Some(arr) = m.get("content").and_then(Value::as_array) {
                arr.iter()
                    .filter_map(|blk| blk.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                String::new()
            };
            oai_messages.push(json!({ "role": role, "content": content }));
        }
    }

    let is_auto = requested_model.eq_ignore_ascii_case("rustmesh-auto")
        || requested_model.eq_ignore_ascii_case("meshborne-auto")
        || requested_model.eq_ignore_ascii_case("auto")
        || requested_model.trim().is_empty();
    let peer_list: Vec<_> = st
        .mesh_hub
        .registry
        .openai_tunnel_peers()
        .into_iter()
        .filter(|(_, _, p)| super::peer_allowed_for_privacy(p, local_only))
        .collect();
    let allowed_rpc = super::local_rpc_routes(&st, local_only);
    let managed_match = {
        let mut sup = st.supervisor.lock().unwrap_or_else(|p| p.into_inner());
        sup.resolve_route(&requested_model, None, allowed_rpc.as_ref())
    };

    let mut targets: Vec<(String, String, String, &'static str)> = Vec::new();
    if let Some(route) = managed_match {
        targets.push((
            route.worker_id,
            format!("{}/chat/completions", route.base_url.trim_end_matches('/')),
            route.served_model_alias,
            "rustmesh_managed_os_worker",
        ));
    }

    let yield_local_on = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
    let (hub_thermal_latched, hub_yield_c, peer_latched_set) = st
        .patrol
        .lock()
        .map(|mut p| {
            let th = p.thresholds.clone();
            let now_s = now_epoch_s();
            let hub_l = p.update_thermal_hysteresis_latch(
                &st.mesh_hub.identity.node_id,
                tel.gpu_temp_c,
                th.thermal_auto_yield_c,
                th.thermal_resume_c,
                now_s,
            );
            let mut pl = std::collections::BTreeSet::new();
            for (nid, _, peer) in &peer_list {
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
                    pl.insert(nid.clone());
                }
            }
            (hub_l, th.thermal_auto_yield_c, pl)
        })
        .unwrap_or_else(|_| (false, 74, std::collections::BTreeSet::new()));
    let hub_local_gpu_excluded =
        yield_local_on || hub_thermal_latched || tel.gpu_temp_c >= hub_yield_c;
    if hub_local_gpu_excluded {
        // Never route Anthropic /v1/messages to a local-Hub-GPU worker when Hub is yielded or thermally latched!
        let local_worker_ids: std::collections::BTreeSet<String> = st
            .supervisor
            .lock()
            .map(|mut s| {
                s.list_workers()
                    .into_iter()
                    .filter(|w| w.uses_local_hub_gpu)
                    .map(|w| w.worker_id)
                    .collect()
            })
            .unwrap_or_default();
        targets.retain(|(wid, _, _, mode)| *mode != "rustmesh_managed_os_worker" || !local_worker_ids.contains(wid));
    }
    let prefer_remote = hub_local_gpu_excluded
        || tel.thermal_throttling
        || tel.external_heavy_load
        || tel.wddm_spill_risk
        || tel.warm_residents.is_empty();
    let mut remote_targets: Vec<(String, String, String, &'static str)> = Vec::new();
    let mut warm_cool_remote: Vec<(String, String, String, &'static str)> = Vec::new();
    let mut hot_remote_fallback: Vec<(String, String, String, &'static str)> = Vec::new();
    for (nid, base_url, p) in &peer_list {
        if p.last_tunnel_error.is_some() {
            continue;
        }
        let warm_match = p
            .node
            .warm_models
            .iter()
            .find(|m| m.eq_ignore_ascii_case(&requested_model))
            .cloned();
        let peer_model = if is_auto {
            p.node
                .warm_models
                .first()
                .cloned()
                .unwrap_or_else(|| requested_model.clone())
        } else {
            warm_match.clone().unwrap_or_else(|| requested_model.clone())
        };
        let entry = (
            nid.clone(),
            format!("{}/chat/completions", base_url.trim_end_matches('/')),
            peer_model,
            "quic_encrypted_peer_openai_tunnel",
        );
        let peer_hot = peer_latched_set.contains(nid) || p.gpu_temp_c >= hub_yield_c;
        if peer_hot {
            hot_remote_fallback.push(entry);
        } else if warm_match.is_some() {
            warm_cool_remote.push(entry);
        } else {
            remote_targets.push(entry);
        }
    }
    warm_cool_remote.extend(remote_targets);
    warm_cool_remote.extend(hot_remote_fallback);
    let remote_targets = warm_cool_remote;

    let local_model = if is_auto {
        tel.warm_residents
            .first()
            .cloned()
            .unwrap_or_else(|| requested_model.clone())
    } else {
        requested_model.clone()
    };
    let local_target = (
        st.mesh_hub.identity.node_id.clone(),
        format!("{}/chat/completions", st.upstream_openai_base.trim_end_matches('/')),
        local_model,
        "upstream_cotenant_proxy",
    );

    if prefer_remote {
        targets.extend(remote_targets);
        if !hub_local_gpu_excluded {
            targets.push(local_target);
        }
    } else {
        // If a remote peer explicitly holds the requested model warm and local doesn't, try peer first!
        let local_holds = tel
            .warm_residents
            .iter()
            .any(|m| m.eq_ignore_ascii_case(&requested_model));
        let remote_holds = peer_list
            .iter()
            .any(|(_, _, p)| p.last_tunnel_error.is_none() && p.node.warm_models.iter().any(|m| m.eq_ignore_ascii_case(&requested_model)));
        if remote_holds && !local_holds {
            targets.extend(remote_targets);
            targets.push(local_target);
        } else {
            targets.push(local_target);
            targets.extend(remote_targets);
        }
    }

    let now_s_msg = now_epoch_s();
    let admitted_msg_nodes: std::collections::BTreeSet<String> = {
        let eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let mut ok = std::collections::BTreeSet::new();
        if eng.circuit_breakers.is_admitted(&st.mesh_hub.identity.node_id, now_s_msg) {
            ok.insert(st.mesh_hub.identity.node_id.clone());
        }
        for (nid, _, _) in &peer_list {
            if eng.circuit_breakers.is_admitted(nid, now_s_msg) {
                ok.insert(nid.clone());
            }
        }
        ok
    };
    targets.retain(|(nid, _, _, mode)| *mode == "rustmesh_managed_os_worker" || admitted_msg_nodes.contains(nid));
    if targets.is_empty() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "type": "error",
                "error": { "type": "overloaded_error", "message": "No admitted compute node currently available for /v1/messages." }
            })),
        )
            .into_response();
    }
    let msg_lease_id = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        eng.lease_arbiter
            .acquire_lease_with_snapshot(
                &LeaseRequest {
                    project_id: project_id.clone(),
                    priority: ProjectPriorityTier::Tier1ForegroundProject,
                    requested_model_weight_gb: 4.0,
                    requested_context_tokens: (max_tokens as u32).saturating_add(4_096),
                    allow_warm_resident_piggyback: true,
                    allow_lan_gpu_overflow: !local_only,
                    ttl_seconds: 90,
                },
                tel.free_vram_mib,
                !tel.warm_residents.is_empty(),
                None,
            )
            .lease_id
    };
    let _msg_lease_guard = super::chat_streaming_and_routing::LeaseDropGuard {
        engine: Arc::clone(&st.engine),
        lease_id: msg_lease_id,
        disarmed: false,
    };

    let temp = payload.get("temperature").and_then(Value::as_f64).unwrap_or(0.2);
    let sticky_cache_key = v2_features::extract_sticky_cache_key(&payload, &headers);
    let mut last_err = String::from("no_targets");
    for (idx, (nid, target_url, eff_model, mode)) in targets.iter().enumerate() {
        msg_workload_guard.update_route(nid, eff_model);
        if local_only && !is_loopback_or_private_url(target_url) {
            if idx + 1 < targets.len() {
                continue;
            }
            return (
                StatusCode::UNAVAILABLE_FOR_LEGAL_REASONS,
                Json(json!({ "type": "error", "error": { "type": "privacy_error", "message": "PRIVACY_LOCAL_ONLY_BLOCK" } })),
            )
                .into_response();
        }
        let mut oai_body = json!({
            "model": eff_model,
            "messages": oai_messages,
            "max_tokens": max_tokens,
            "temperature": temp,
        });
        let wants_thinking_block = payload
            .pointer("/thinking/type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("enabled"));
        if let Some(th) = payload.get("thinking") {
            if let Some(m) = oai_body.as_object_mut() {
                m.insert("thinking".into(), th.clone());
            }
        }
        if let Some(re) = payload.get("reasoning_effort") {
            if let Some(m) = oai_body.as_object_mut() {
                m.insert("reasoning_effort".into(), re.clone());
            }
        }
        let _ = rustmesh_core::normalize_reasoning_request_budget(&mut oai_body);
        let sticky_slot = v2_features::assign_and_inject_sticky_kv_slot(
            &st,
            nid,
            eff_model,
            sticky_cache_key.as_ref(),
            &mut oai_body,
        );
        match st
            .http_client
            .post(target_url)
            .timeout(Duration::from_secs(120))
            .json(&oai_body)
            .send()
            .await
        {
            Ok(resp) => {
                let status =
                    StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
                let oai = resp.json::<Value>().await.unwrap_or_else(|_| json!({}));
                if !status.is_success() {
                    last_err = format!("http_{status}");
                    if status.is_server_error() {
                        if let Ok(mut eng) = st.engine.lock() {
                            eng.circuit_breakers.record_failure(nid, now_epoch_s());
                        }
                    }
                    if idx + 1 < targets.len() {
                        if let Ok(mut eng) = st.engine.lock() {
                            eng.peer_failovers_total = eng.peer_failovers_total.saturating_add(1);
                        }
                        continue;
                    }
                    msg_workload_guard.finish_with(0, "ERR");
                    return (status, Json(oai)).into_response();
                }
                let raw_text = oai
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let raw_reasoning = oai
                    .pointer("/choices/0/message/reasoning_content")
                    .and_then(Value::as_str);
                let fin_reason = oai.pointer("/choices/0/finish_reason").and_then(Value::as_str);
                let sanitized = rustmesh_core::sanitize_thinking_response(raw_text, raw_reasoning, fin_reason, true);
                let text = sanitized.content;
                let mut content_blocks: Vec<Value> = Vec::new();
                if wants_thinking_block {
                    if let Some(rc) = sanitized.reasoning_content {
                        content_blocks.push(json!({ "type": "thinking", "thinking": rc }));
                    }
                }
                content_blocks.push(json!({ "type": "text", "text": text }));
                let input_tokens = oai.pointer("/usage/prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
                let output_tokens = oai.pointer("/usage/completion_tokens").and_then(Value::as_u64).unwrap_or(0);
                let cache_read_toks = sticky_slot.as_ref().map(|s| s.cache_read_input_tokens).unwrap_or(0);
                let cache_create_toks = sticky_slot.as_ref().map(|s| s.cache_creation_input_tokens).unwrap_or(0);
                if let Ok(mut eng) = st.engine.lock() {
                    eng.circuit_breakers.record_success(nid);
                    eng.completed_requests = eng.completed_requests.saturating_add(1);
                    eng.cumulative_generated_tokens =
                        eng.cumulative_generated_tokens.saturating_add(output_tokens);
                }
                msg_workload_guard.finish_with(output_tokens, "OK");
                let stop_reason = match fin_reason {
                    Some("length") => "max_tokens",
                    Some("tool_calls") | Some("function_call") => "tool_use",
                    Some("stop_sequence") => "stop_sequence",
                    _ => "end_turn",
                };
                let mut out = (
                    StatusCode::OK,
                    Json(json!({
                        "id": format!("msg_mb_{}", uuid::Uuid::new_v4()),
                        "type": "message",
                        "role": "assistant",
                        "model": oai.get("model").and_then(Value::as_str).unwrap_or(eff_model),
                        "content": content_blocks,
                        "stop_reason": stop_reason,
                        "usage": {
                            "input_tokens": input_tokens,
                            "output_tokens": output_tokens,
                            "cache_read_input_tokens": cache_read_toks,
                            "cache_creation_input_tokens": cache_create_toks,
                        }
                    })),
                )
                    .into_response();
                if sanitized.rescued_from_reasoning {
                    out.headers_mut().insert(
                        "x-rustmesh-thinking-rescue",
                        axum::http::HeaderValue::from_static("rescued"),
                    );
                }
                if let Some(ref slot) = sticky_slot {
                    if let Ok(hv) = axum::http::HeaderValue::from_str(&slot.slot_id.to_string()) {
                        out.headers_mut().insert("x-rustmesh-kv-slot", hv);
                    }
                    out.headers_mut().insert(
                        "x-rustmesh-kv-hit",
                        axum::http::HeaderValue::from_static(if slot.cache_hit { "HIT" } else { "MISS" }),
                    );
                }
                if let Ok(hv) = axum::http::HeaderValue::from_str(mode) {
                    out.headers_mut().insert("x-rustmesh-execution-mode", hv);
                }
                if let Ok(hv) = axum::http::HeaderValue::from_str(nid) {
                    out.headers_mut().insert("x-rustmesh-target-node", hv);
                }
                return out;
            }
            Err(e) => {
                last_err = e.to_string();
                if let Ok(mut eng) = st.engine.lock() {
                    eng.circuit_breakers.record_failure(nid, now_epoch_s());
                    if idx + 1 < targets.len() {
                        eng.peer_failovers_total = eng.peer_failovers_total.saturating_add(1);
                    }
                }
            }
        }
    }

    msg_workload_guard.finish_with(0, "ERR");
    (
        StatusCode::BAD_GATEWAY,
        Json(json!({
            "type": "error",
            "error": { "type": "api_error", "message": format!("rustmesh_upstream_unreachable:{last_err}") }
        })),
    )
        .into_response()
}
