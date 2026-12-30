//! OpenAI (`/v1/models`, `/v1/chat/completions` + SSE streaming, `/v1/embeddings`) and
//! Anthropic Messages (`/v1/messages`) Inference Gateway Routes.

use crate::*;

pub(super) fn request_stream_usage(payload: &mut Value) -> bool {
    if payload.get("stream").and_then(Value::as_bool) != Some(true) { return false; }
    let Some(body) = payload.as_object_mut() else { return false };
    let Some(options) = body.entry("stream_options").or_insert_with(|| json!({})).as_object_mut() else {
        return false;
    };
    let hide_usage = options.get("include_usage").and_then(Value::as_bool) != Some(true);
    options.insert("include_usage".into(), json!(true));
    hide_usage
}

/// Remove only gateway-requested usage, after the meter has seen it. Ordinary
/// data lines remain byte-for-byte intact; caller-opted-in streams bypass this.
#[derive(Default)]
pub(super) struct SseUsageFilter { pending: Vec<u8> }

impl SseUsageFilter {
    pub(super) fn push(&mut self, bytes: Option<&[u8]>) -> std::io::Result<axum::body::Bytes> {
        let mut out = Vec::new();
        if let Some(bytes) = bytes {
            for part in bytes.split_inclusive(|&b| b == b'\n') {
                if part.len() > (4 << 20) - self.pending.len() {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "SSE line exceeds limit"));
                }
                self.pending.extend_from_slice(part);
                if part.ends_with(b"\n") { self.flush_line(&mut out)?; }
            }
        } else { self.flush_line(&mut out)?; }
        Ok(out.into())
    }

    fn flush_line(&mut self, out: &mut Vec<u8>) -> std::io::Result<()> {
        let mut value = std::str::from_utf8(&self.pending).ok()
            .and_then(|line| line.strip_prefix("data:"))
            .and_then(|data| serde_json::from_str::<Value>(data.trim()).ok());
        if let Some(body) = value.as_mut().and_then(Value::as_object_mut) {
            if body.contains_key("usage") && !body.contains_key("error") {
                let usage_only = body.get("usage").is_some_and(|v| !v.is_null())
                    && body.get("choices").and_then(Value::as_array).is_some_and(Vec::is_empty);
                body.remove("usage");
                if !usage_only {
                    out.extend_from_slice(b"data: ");
                    serde_json::to_writer(&mut *out, body).map_err(std::io::Error::other)?;
                    if self.pending.ends_with(b"\n") { out.push(b'\n'); }
                }
                self.pending.clear();
                return Ok(());
            }
        }
        out.append(&mut self.pending);
        Ok(())
    }
}

#[test]
fn internal_stream_usage_preserves_options_and_client_preference() {
    let mut payload = json!({"stream":true,"stream_options":{"include_usage":false,"other":true}});
    assert!(request_stream_usage(&mut payload));
    assert_eq!(payload.pointer("/stream_options/include_usage"), Some(&json!(true)));
    assert_eq!(payload.pointer("/stream_options/other"), Some(&json!(true)));
    assert!(!request_stream_usage(&mut payload));
    let mut invalid = json!({"stream":true,"stream_options":[]});
    let before = invalid.clone();
    assert!(!request_stream_usage(&mut invalid));
    assert_eq!(invalid, before);
}

#[test]
fn internal_usage_is_metered_across_chunks_without_exposing_it() -> Result<(), Box<dyn std::error::Error>> {
    let wire = b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}],\"usage\":null}\r\n\r\ndata: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"completion_tokens\":2,\"prompt_tokens\":7}}\n\ndata: [DONE]";
    let mut acc = SseLineAccumulator::default();
    let mut filter = SseUsageFilter::default();
    let mut exposed = Vec::new();
    for chunk in wire.chunks(3) {
        acc.push_bytes(chunk);
        exposed.extend_from_slice(&filter.push(Some(chunk))?);
    }
    acc.finish();
    exposed.extend_from_slice(&filter.push(None)?);
    let exposed = String::from_utf8(exposed)?;
    assert_eq!(acc.reported_completion_tokens, Some(2));
    assert_eq!(acc.prompt_tokens, Some(7));
    assert!(acc.saw_done);
    assert!(!exposed.contains("usage"));
    assert!(exposed.contains("\"content\":\"ok\""));
    assert!(exposed.contains("[DONE]"));
    let mut without_usage = SseLineAccumulator::default();
    without_usage.push_bytes(exposed.as_bytes());
    without_usage.finish();
    assert_eq!(without_usage.reported_completion_tokens, None);
    assert_eq!(without_usage.effective_tokens(), 0);
    Ok(())
}

/// Chunk-boundary-safe SSE line accumulator.
/// Buffers partial UTF-8 lines across arbitrary TCP chunks, tracks `data: [DONE]`,
/// counts output only from engine usage or completion timings.
#[derive(Debug, Default)]
pub(crate) struct SseLineAccumulator {
    pending: Vec<u8>,
    pub(crate) delta_frames: u64,
    pub(crate) reported_completion_tokens: Option<u64>,
    pub(crate) prompt_tokens: Option<u64>,
    pub(crate) cached_prompt_tokens: Option<u64>,
    pub(crate) decode_rate: Option<f64>,
    pub(crate) had_error: bool,
    pub(crate) prompt_rate: Option<f64>,
    pub(crate) first_output: Option<Instant>,
    pub(crate) first_content: Option<Instant>,
    pub(crate) hit_token_limit: bool,
    pub(crate) terminal: bool,
    pub(crate) saw_done: bool,
    pub(crate) completed_chat: bool,
    pub(crate) has_tool_delta: bool,
}

impl SseLineAccumulator {
    pub(crate) fn push_bytes(&mut self, chunk: &[u8]) {
        const MAX_SSE_LINE_BUFFER_BYTES: usize = 4 * 1024 * 1024;
        if self.had_error { return; }
        for part in chunk.split_inclusive(|&b| b == b'\n') {
            if part.len() > MAX_SSE_LINE_BUFFER_BYTES - self.pending.len() {
                self.pending.clear();
                self.had_error = true;
                return;
            }
            if self.pending.is_empty() && part.ends_with(b"\n") {
                self.process_line(part);
            } else {
                self.pending.extend_from_slice(part);
                if part.ends_with(b"\n") {
                    self.finish();
                }
            }
        }
    }

    pub(crate) fn finish(&mut self) {
        if !self.pending.is_empty() {
            let mut line = std::mem::take(&mut self.pending);
            self.process_line(&line);
            line.clear();
            self.pending = line;
        }
    }

    fn process_line(&mut self, line: &[u8]) {
        let Ok(line) = std::str::from_utf8(line) else {
            self.had_error = true;
            return;
        };
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            return;
        };
        if data == "[DONE]" {
            self.terminal = true;
            self.saw_done = true;
            return;
        }
        if data.is_empty() {
            return;
        }
        if let Ok(v) = serde_json::from_str::<Value>(data) {
            if v.get("error").is_some_and(|error| !error.is_null()) {
                self.had_error = true;
                return;
            }
            if let Some(reason) = v.pointer("/choices/0/finish_reason").and_then(Value::as_str) {
                self.terminal = true;
                self.hit_token_limit |= reason == "length";
                self.completed_chat = matches!(reason, "stop" | "tool_calls");
            }
            if let Some(ct) = v.pointer("/usage/completion_tokens").and_then(Value::as_u64)
                .or_else(|| v.pointer("/timings/predicted_n").and_then(Value::as_u64)) {
                self.reported_completion_tokens = Some(ct);
            }
            if let Some(total) = v.pointer("/usage/prompt_tokens").and_then(Value::as_u64) {
                self.prompt_tokens = Some(total);
                self.cached_prompt_tokens = v.pointer("/usage/prompt_tokens_details/cached_tokens")
                    .and_then(Value::as_u64).filter(|cached| *cached <= total);
            }
            if let Some(rate) = v.pointer("/timings/prompt_per_second")
                .and_then(Value::as_f64).filter(|rate| rate.is_finite() && *rate > 0.0) {
                self.prompt_rate = Some(rate);
            }
            if let Some(rate) = v.pointer("/timings/predicted_per_second")
                .and_then(Value::as_f64).filter(|rate| rate.is_finite() && *rate > 0.0) {
                self.decode_rate = Some(rate);
            }
            let Some(delta) = v.pointer("/choices/0/delta") else { return };
            let content = delta.get("content").and_then(Value::as_str).unwrap_or_default();
            let tool_delta = delta.get("tool_calls").and_then(Value::as_array).is_some_and(|a| !a.is_empty());
            self.has_tool_delta |= tool_delta;
            let generated = !content.is_empty()
                || ["reasoning_content", "reasoning"].iter().any(|key|
                    delta.get(*key).and_then(Value::as_str).is_some_and(|s| !s.is_empty()))
                || tool_delta;
            if generated {
                if self.first_output.is_none() || (self.first_content.is_none() && !content.trim().is_empty()) {
                    let now = Instant::now();
                    self.first_output.get_or_insert(now);
                    if !content.trim().is_empty() {
                        self.first_content.get_or_insert(now);
                    }
                }
                self.delta_frames = self.delta_frames.saturating_add(1);
            }
        }
    }

    pub(crate) fn completion_sample(
        &self,
        start: Instant,
        elapsed: std::time::Duration,
    ) -> Option<process_supervisor::CompletionMetrics> {
        if !self.terminal || self.had_error {
            return None;
        }
        let mut sample = process_supervisor::CompletionMetrics::measured(
            elapsed,
            self.first_output.and_then(|t| t.checked_duration_since(start)),
            self.effective_tokens(),
            self.decode_rate,
            self.prompt_rate,
        )?;
        sample.first_content_ms = self.first_content
            .and_then(|t| t.checked_duration_since(start))
            .filter(|dt| *dt <= elapsed)
            .map(|dt| dt.as_secs_f64() * 1000.0);
        sample.hit_token_limit = self.hit_token_limit;
        sample.prompt_tokens = self.prompt_tokens;
        sample.cached_prompt_tokens = self.cached_prompt_tokens;
        Some(sample)
    }

    pub(crate) fn effective_tokens(&self) -> u64 {
        self.reported_completion_tokens.unwrap_or(0)
    }
}

pub(crate) async fn v1_models_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let managed_workers = {
        let sup_arc = Arc::clone(&st.supervisor);
        tokio::task::spawn_blocking(move || {
            let mut sup = sup_arc.lock().unwrap_or_else(|p| p.into_inner());
            sup.list_workers()
        })
        .await
        .unwrap_or_default()
    };
    let mut data: Vec<Value> = Vec::new();
    let mut seen_ids: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let tel_cached = st.telemetry_rx.borrow().clone();
    let url = format!("{}/models", st.upstream_openai_base.trim_end_matches('/'));
    // Fail fast (`<=20 ms` TCP precheck) on localhost when optional co-tenant upstream (e.g. LM Studio)
    // is closed, so /v1/models responds in `<3 ms` instead of waiting 200-350ms on Windows TCP SYN retries.
    let loopback_probe_port = url
        .strip_prefix("http://127.0.0.1:")
        .or_else(|| url.strip_prefix("http://localhost:"))
        .and_then(|rest| rest.split(['/', ':']).next())
        .and_then(|p| p.parse::<u16>().ok());
    let upstream_reachable = if let Some(p) = loopback_probe_port {
        tokio::time::timeout(
            Duration::from_millis(20),
            tokio::net::TcpStream::connect(("127.0.0.1", p)),
        )
        .await
        .map(|r| r.is_ok())
        .unwrap_or(false)
    } else {
        true
    };
    let models_timeout_ms = if is_loopback_or_private_url(&url) {
        if tel_cached.warm_residents.is_empty() { 200 } else { 350 }
    } else {
        2_500
    };
    if upstream_reachable {
        if let Ok(resp) = st
            .http_client
            .get(&url)
            .timeout(Duration::from_millis(models_timeout_ms))
            .send()
            .await
        {
            if let Ok(val) = resp.json::<Value>().await {
                if let Some(arr) = val.get("data").and_then(Value::as_array) {
                    for item in arr {
                        if let Some(id) = item.get("id").and_then(Value::as_str) {
                            seen_ids.insert(id.to_ascii_lowercase());
                        }
                        data.push(item.clone());
                    }
                }
            }
        }
    }

    for w in managed_workers.into_iter().filter(|w| w.ready) {
        let key = w.served_model_alias.to_ascii_lowercase();
        if seen_ids.insert(key) {
            data.push(json!({
                "id": w.served_model_alias,
                "object": "model",
                "owned_by": format!("rustmesh-managed-{}", w.engine.as_str()),
                "rustmesh_worker_id": w.worker_id,
                "rustmesh_pid": w.pid,
                "context_tokens_per_slot": w.context_tokens_per_slot,
                "rustmesh_rpc_peers": w.rpc_peers,
                "rustmesh_applied_optimisations": w.applied_optimisations,
            }));
        }
    }

    // Aggregate warm models advertised by live QUIC mesh peers with encrypted OpenAI tunnels
    for (_nid, _url, peer) in st.mesh_hub.registry.openai_tunnel_peers() {
        for m in &peer.node.warm_models {
            let key = format!("{}@{}", m.to_ascii_lowercase(), peer.node.node_id.to_ascii_lowercase());
            if seen_ids.insert(key) {
                data.push(json!({
                    "id": m,
                    "object": "model",
                    "owned_by": format!("rustmesh-quic-peer-{}", peer.node.node_id),
                    "rustmesh_peer_node_id": peer.node.node_id,
                    "rustmesh_peer_gpu": peer.node.gpu_model,
                    "rustmesh_peer_temp_c": peer.gpu_temp_c,
                    "rustmesh_peer_rtt_ms": peer.node.rtt_ms,
                }));
            }
        }
    }

    if !is_local_only_requested(&headers) {
        for service in crate::attached_endpoints::snapshot() {
            if service["state"] != "ready" { continue; }
            if let Some(models) = service["models"].as_array() {
                for model in models.iter().filter(|m| m["routable"] == true) {
                    let Some(id) = model["id"].as_str() else { continue };
                    if seen_ids.insert(id.to_ascii_lowercase()) {
                        data.push(json!({
                            "id":id, "object":"model", "owned_by":service["id"],
                            "rustmesh_execution_mode":"attached_endpoint", "requires_cloud_opt_in":true,
                        }));
                    }
                }
            }
        }
    }

    if seen_ids.insert("rustmesh-auto".to_string()) {
        data.push(json!({
            "id": "rustmesh-auto",
            "object": "model",
            "owned_by": "rustmesh-routellm-cascade",
        }));
    }

    Json(json!({
        "object": "list",
        "data": data,
    }))
    .into_response()
}

/// Normalises Windows `CRLF` (`\r\n`) line endings to `LF` (`\n`) inside OpenAI chat messages so
/// `llama.cpp` zero-VRAM `ngram-mod` speculative hashing and RadixKV prefix matching never miss on
/// Windows line endings.
pub(crate) fn normalize_payload_crlf_to_lf(payload: &mut Value) -> usize {
    let mut normalised = 0usize;
    if let Some(msgs) = payload.get_mut("messages").and_then(Value::as_array_mut) {
        for m in msgs {
            if let Some(content) = m.get_mut("content") {
                match content {
                    Value::String(s) if s.contains("\r\n") => {
                        *s = s.replace("\r\n", "\n");
                        normalised += 1;
                    }
                    Value::Array(parts) => {
                        for p in parts {
                            if let Some(Value::String(t)) = p.get_mut("text") {
                                if t.contains("\r\n") {
                                    *t = t.replace("\r\n", "\n");
                                    normalised += 1;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    normalised
}

