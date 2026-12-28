//! Private, loopback-only HTTP adapter for the clean-room native decoder.
use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    routing::{get, post},
    Json, Router,
};
use rustmesh_core::native::{extract_message_text, Model};
use serde_json::{json, Value};
use std::{
    convert::Infallible,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};
use tokio::sync::{mpsc, Semaphore};

struct Worker {
    model: Mutex<Model>,
    alias: String,
    context: usize,
    kv_cache_quant: &'static str,
    serial: Arc<Semaphore>,
    capacity: Arc<Semaphore>,
    running: Arc<AtomicUsize>,
    waiting: Arc<AtomicUsize>,
    execution: &'static str,
    cuda: Option<Value>,
}

struct Count(Arc<AtomicUsize>);
impl Count {
    fn new(value: &Arc<AtomicUsize>) -> Self {
        value.fetch_add(1, Ordering::Relaxed);
        Self(value.clone())
    }
}
impl Drop for Count {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({"error":{"type":"native_worker_error","message":message.into()}})),
    )
        .into_response()
}

fn validate_reasoning_controls(body: &Value) -> Result<(), String> {
    if let Some(effort) = body.get("reasoning_effort").filter(|v| !v.is_null()) {
        let ok = effort
            .as_str()
            .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "off" | "false"));
        if !ok {
            return Err("Thinking is unsupported; reasoning_effort must be none".into());
        }
    }
    if let Some(thinking) = body.get("thinking").filter(|v| !v.is_null()) {
        let disabled = thinking
            .as_object()
            .and_then(|o| o.get("type"))
            .and_then(Value::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("disabled"));
        if !disabled {
            return Err("Thinking is unsupported; thinking.type must be disabled".into());
        }
    }
    if let Some(kwargs) = body.get("chat_template_kwargs").filter(|v| !v.is_null()) {
        let obj = kwargs
            .as_object()
            .ok_or("chat_template_kwargs must be an object")?;
        if obj.keys().any(|k| k != "enable_thinking")
            || obj
                .get("enable_thinking")
                .filter(|v| !v.is_null())
                .is_some_and(|v| v.as_bool() != Some(false))
        {
            return Err("Only enable_thinking=false is supported".into());
        }
    }
    Ok(())
}

fn normalize_messages(body: &Value) -> Result<Vec<Value>, String> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
        .ok_or("A nonempty messages array is required")?;
    let mut normalized = Vec::with_capacity(messages.len());
    for message in messages {
        let obj = message
            .as_object()
            .ok_or("Each message must be an object")?;
        let raw_role = message.get("role").and_then(Value::as_str);
        let role = match raw_role {
            Some("system" | "developer") => "system",
            Some("user") => "user",
            Some("assistant") => "assistant",
            _ => {
                return Err(
                    "Only system/user/assistant messages with text content are supported".into(),
                );
            }
        };
        for (k, v) in obj {
            match k.as_str() {
                "role" | "content" => {}
                "name" if v.is_null() || v.as_str() == Some("") => {}
                "tool_calls" if v.is_null() || v.as_array().is_some_and(Vec::is_empty) => {}
                "refusal" if v.is_null() => {}
                _ => {
                    return Err(
                        "Only system/user/assistant messages with text content are supported"
                            .into(),
                    );
                }
            }
        }
        let content_val = message
            .get("content")
            .ok_or("Only system/user/assistant messages with text content are supported")?;
        let text = extract_message_text(content_val)?;
        normalized.push(json!({"role": role, "content": text}));
    }
    Ok(normalized)
}

/// Validate `/apply-template` payloads cleanly for OpenAI / Cursor / Codex / prompt sizing.
/// Gracefully ignores harmless sampling/caching/streaming options that do not affect templating.
fn validate_template_request(body: &Value, alias: &str) -> Result<(Vec<Value>, bool), String> {
    let obj = body.as_object().ok_or("Expected a JSON object")?;
    if obj
        .get("model")
        .filter(|v| !v.is_null())
        .is_some_and(|v| v.as_str() != Some(alias))
    {
        return Err("Requested model is not loaded in this worker".into());
    }
    validate_reasoning_controls(body)?;
    let add_generation_prompt = match obj.get("add_generation_prompt") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(v)) => *v,
        _ => return Err("add_generation_prompt must be a boolean".into()),
    };
    let messages = normalize_messages(body)?;
    Ok((messages, add_generation_prompt))
}

fn validate_chat_request(body: &Value, alias: &str) -> Result<Vec<Value>, String> {
    let obj = body.as_object().ok_or("Expected a JSON object")?;
    let allowed = [
        "model",
        "messages",
        "stream",
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "n",
        "chat_template_kwargs",
        "reasoning_effort",
        "thinking",
        "cache_prompt",
        "id_slot",
        "add_generation_prompt",
        "user",
        "metadata",
        "store",
        "seed",
        "service_tier",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "tools",
        "parallel_tool_calls",
        "logprobs",
        "top_logprobs",
    ];
    if let Some(key) = obj.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(format!("Unsupported request option: {key}"));
    }
    for (key, required) in [("temperature", 0.0), ("top_p", 1.0), ("n", 1.0)] {
        if body
            .get(key)
            .filter(|v| !v.is_null())
            .is_some_and(|v| v.as_f64() != Some(required))
        {
            return Err(format!("Native greedy decoding requires {key}={required}"));
        }
    }
    for penalty in ["presence_penalty", "frequency_penalty"] {
        if body
            .get(penalty)
            .filter(|v| !v.is_null())
            .is_some_and(|v| v.as_f64() != Some(0.0))
        {
            return Err(format!("Native greedy decoding requires {penalty}=0"));
        }
    }
    if body
        .get("stop")
        .filter(|v| !v.is_null())
        .is_some_and(|v| !v.as_array().is_some_and(Vec::is_empty))
    {
        return Err("Custom stop sequences are not supported in native worker".into());
    }
    if body
        .get("tools")
        .filter(|v| !v.is_null())
        .is_some_and(|v| !v.as_array().is_some_and(Vec::is_empty))
    {
        return Err("Tool calling is not supported in native worker".into());
    }
    if body
        .get("logprobs")
        .filter(|v| !v.is_null())
        .is_some_and(|v| v.as_bool() != Some(false))
    {
        return Err("logprobs are not supported in native worker".into());
    }
    let (messages, _) = validate_template_request(body, alias)?;
    Ok(messages)
}

fn parse_tokenize_request(body: &Value) -> Result<(String, bool, bool), String> {
    let obj = body.as_object().ok_or("Expected a JSON object")?;
    let allowed = ["content", "add_special", "parse_special", "with_pieces"];
    if let Some(key) = obj.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(format!("Unsupported tokenisation option: {key}"));
    }
    if obj
        .get("with_pieces")
        .filter(|v| !v.is_null())
        .is_some_and(|v| v.as_bool() != Some(false))
    {
        return Err("with_pieces=true is not supported".into());
    }
    let add_special = match obj.get("add_special") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        _ => return Err("add_special must be a boolean".into()),
    };
    let parse_special = match obj.get("parse_special") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        _ => return Err("parse_special must be a boolean".into()),
    };
    let content = obj
        .get("content")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or("content must be a string")?;
    Ok((content, add_special, parse_special))
}

async fn template(State(worker): State<Arc<Worker>>, Json(body): Json<Value>) -> Response {
    let (messages, add_generation_prompt) = match validate_template_request(&body, &worker.alias) {
        Ok(parsed) => parsed,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    match tokio::task::spawn_blocking(move || {
        worker
            .model
            .lock()
            .map_err(|_| "Decoder lock poisoned".to_owned())?
            .template_with_options(&messages, false, add_generation_prompt)
    })
    .await
    {
        Ok(Ok(prompt)) => Json(json!({"prompt":prompt})).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "Template task failed"),
    }
}

async fn tokenize(State(worker): State<Arc<Worker>>, Json(body): Json<Value>) -> Response {
    let (content, add_special, parse_special) = match parse_tokenize_request(&body) {
        Ok(parsed) => parsed,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    match tokio::task::spawn_blocking(move || {
        worker
            .model
            .lock()
            .map_err(|_| "Decoder lock poisoned".to_owned())?
            .tokenize_with_options(&content, add_special, parse_special)
    })
    .await
    {
        Ok(Ok(tokens)) => Json(json!({"tokens":tokens})).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tokenisation task failed",
        ),
    }
}

enum Piece {
    Delta(String),
    Finished(Value),
    Failed(String),
}

fn chunk(id: &str, alias: &str, created: u64, delta: Value, finish: Value) -> Value {
    json!({"id":id,"object":"chat.completion.chunk","created":created,"model":alias,
        "choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
}

async fn chat(State(worker): State<Arc<Worker>>, Json(body): Json<Value>) -> Response {
    let messages = match validate_chat_request(&body, &worker.alias) {
        Ok(messages) => messages,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let stream = match body.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(value)) => *value,
        _ => return error(StatusCode::BAD_REQUEST, "stream must be a boolean"),
    };
    let include_usage = match body.get("stream_options") {
        None | Some(Value::Null) => false,
        Some(Value::Object(options)) if options.keys().all(|k| k == "include_usage") => {
            match options.get("include_usage") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(value)) => stream && *value,
                _ => return error(StatusCode::BAD_REQUEST, "include_usage must be a boolean"),
            }
        }
        _ => return error(StatusCode::BAD_REQUEST, "Unsupported stream_options"),
    };
    let max_tokens = body.get("max_tokens").filter(|v| !v.is_null());
    let max_completion_tokens = body.get("max_completion_tokens").filter(|v| !v.is_null());
    if max_tokens.is_some() && max_completion_tokens.is_some() {
        return error(StatusCode::BAD_REQUEST, "Supply one output token limit");
    }
    let limit = max_tokens.or(max_completion_tokens);
    let max = match limit {
        None => worker.context,
        Some(value) => match value
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .filter(|v| *v > 0)
        {
            Some(value) => value,
            None => {
                return error(
                    StatusCode::BAD_REQUEST,
                    "Output token limit must be a positive integer",
                )
            }
        },
    };
    let capacity = match worker.capacity.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Native decoder queue is full",
            )
        }
    };
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let (tx, mut rx) = mpsc::channel(32);
    let job_worker = worker.clone();
    let job_id = id.clone();
    tokio::spawn(async move {
        let _capacity = capacity;
        let waiting = Count::new(&job_worker.waiting);
        let permit = tokio::select! {
            _ = tx.closed() => return,
            permit = job_worker.serial.clone().acquire_owned() => match permit { Ok(p) => p, Err(_) => return },
        };
        drop(waiting);
        let running = Count::new(&job_worker.running);
        let output = tx.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<(), String> {
            let (_permit, _running) = (permit, running);
            if output.is_closed() { return Ok(()); }
            let mut model = job_worker.model.lock().map_err(|_| "Decoder lock poisoned")?;
            let prompt = model.template(&messages, false)?;
            let ids = model.tokenize(&prompt)?;
            let available = job_worker.context.checked_sub(ids.len()).filter(|n| *n > 0).ok_or("Prompt exhausts the loaded context")?;
            let mut content = String::new();
            let usage = model.generate(&ids, max.min(available), |text| {
                if output.is_closed() { return false; }
                if text.is_empty() { return true; }
                if stream { output.blocking_send(Piece::Delta(text.to_owned())).is_ok() }
                else { content.push_str(text); true }
            })?;
            // Prefill computes the first logit. Only subsequent tokens consume decode passes.
            let decoded = usage.completion_tokens.saturating_sub(1);
            let rate = |tokens: usize, ms: f64| (tokens > 0 && ms > 0.0).then_some(tokens as f64 * 1000.0 / ms);
            let cuda = model.cuda_status();
            let finish = if usage.stopped { "stop" } else { "length" };
            let result = json!({"id":job_id,"object":"chat.completion","created":created,"model":job_worker.alias,
                "choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":finish}],
                "usage":{"prompt_tokens":usage.prompt_tokens,"completion_tokens":usage.completion_tokens,"total_tokens":usage.prompt_tokens+usage.completion_tokens},
                "timings":{"native_execution":job_worker.execution,"native_cuda":cuda,
                    "prompt_n":usage.prompt_tokens,"predicted_n":decoded,"prompt_ms":usage.prompt_ms,"predicted_ms":usage.decode_ms,
                    "prompt_per_second":rate(usage.prompt_tokens,usage.prompt_ms),"predicted_per_second":rate(decoded,usage.decode_ms)}});
            let _ = output.blocking_send(Piece::Finished(result));
            Ok(())
        }).await;
        let failure = match result {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e),
            Err(_) => Some("Native generation task failed".into()),
        };
        if let Some(message) = failure {
            let _ = tx.send(Piece::Failed(message)).await;
        }
    });
    if !stream {
        return match rx.recv().await {
            Some(Piece::Finished(result)) => Json(result).into_response(),
            Some(Piece::Failed(e)) => error(StatusCode::UNPROCESSABLE_ENTITY, e),
            _ => error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Native generation ended without a result",
            ),
        };
    }
    let alias = worker.alias.clone();
    let initial = chunk(
        &id,
        &alias,
        created,
        json!({"role":"assistant"}),
        Value::Null,
    );
    let events = futures_util::stream::unfold(
        (rx, vec![Event::default().data(initial.to_string())], false),
        move |(mut rx, mut pending, mut done)| {
            let (id, alias) = (id.clone(), alias.clone());
            async move {
                if pending.is_empty() && !done {
                    match rx.recv().await {
                        Some(Piece::Delta(text)) => pending.push(
                            Event::default().data(
                                chunk(&id, &alias, created, json!({"content":text}), Value::Null)
                                    .to_string(),
                            ),
                        ),
                        Some(Piece::Finished(result)) => {
                            done = true;
                            let mut final_chunk = chunk(
                                &id,
                                &alias,
                                created,
                                json!({}),
                                result["choices"][0]["finish_reason"].clone(),
                            );
                            final_chunk["timings"] = result["timings"].clone();
                            pending.push(Event::default().data(final_chunk.to_string()));
                            if include_usage {
                                pending.push(Event::default().data(json!({"id":id,"object":"chat.completion.chunk","created":created,"model":alias,"choices":[],"usage":result["usage"],"timings":result["timings"]}).to_string()));
                            }
                            pending.push(Event::default().data("[DONE]"));
                        }
                        Some(Piece::Failed(e)) => {
                            done = true;
                            pending.push(
                                Event::default().data(
                                    json!({"error":{"message":e,"type":"native_worker_error"}})
                                        .to_string(),
                                ),
                            );
                            pending.push(Event::default().data("[DONE]"));
                        }
                        None => return None,
                    }
                }
                if pending.is_empty() {
                    return None;
                }
                let event = pending.remove(0);
                Some((Ok::<_, Infallible>(event), (rx, pending, done)))
            }
        },
    );
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn metrics(State(worker): State<Arc<Worker>>) -> Response {
    let text = format!(
        "rustmesh_native_requests_running {}\nrustmesh_native_requests_waiting {}\n",
        worker.running.load(Ordering::Relaxed),
        worker.waiting.load(Ordering::Relaxed)
    );
    // Completed request rates are returned with that completion. A scrape
    // cannot turn the preceding request's rates into a current observation.
    (
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        text,
    )
        .into_response()
}

fn env_cuda_device() -> Result<i32, Box<dyn std::error::Error>> {
    match std::env::var("RUSTMESH_NATIVE_CUDA_DEVICE") {
        Ok(raw) if !raw.trim().is_empty() => raw
            .trim()
            .parse::<i32>()
            .ok()
            .filter(|&idx| idx >= 0)
            .ok_or_else(|| {
                std::io::Error::other(format!("Invalid RUSTMESH_NATIVE_CUDA_DEVICE: {raw}")).into()
            }),
        _ => Ok(0),
    }
}

fn env_kv_cache_quant() -> String {
    std::env::var("RUSTMESH_NATIVE_KV_CACHE_QUANT")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "f32".to_owned())
}

pub(crate) async fn run(
    path: PathBuf,
    alias: String,
    port: u16,
    context: usize,
    threads: usize,
    cuda_mib: Option<u64>,
) -> Result<(), Box<dyn std::error::Error>> {
    let cuda_device = env_cuda_device()?;
    let kv_cache_quant = env_kv_cache_quant();
    run_with_options(
        path,
        alias,
        port,
        context,
        threads,
        cuda_mib,
        cuda_device,
        kv_cache_quant,
    )
    .await
}

pub(crate) async fn run_with_kv_quant(
    path: PathBuf,
    alias: String,
    port: u16,
    context: usize,
    threads: usize,
    cuda_mib: Option<u64>,
    kv_cache_quant: String,
) -> Result<(), Box<dyn std::error::Error>> {
    let cuda_device = env_cuda_device()?;
    run_with_options(
        path,
        alias,
        port,
        context,
        threads,
        cuda_mib,
        cuda_device,
        kv_cache_quant,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_with_options(
    path: PathBuf,
    alias: String,
    port: u16,
    context: usize,
    threads: usize,
    cuda_mib: Option<u64>,
    cuda_device: i32,
    kv_cache_quant: String,
) -> Result<(), Box<dyn std::error::Error>> {
    if alias.trim().is_empty() || port == 0 || context == 0 || threads == 0 {
        return Err(
            std::io::Error::other("Alias, port, context and threads must be configured").into(),
        );
    }
    let model = tokio::task::spawn_blocking(move || {
        let mut model = Model::load(&path, context, threads)?;
        model.set_kv_cache_quant(&kv_cache_quant)?;
        if let Some(mib) = cuda_mib {
            model.enable_cuda_on_device(mib, cuda_device)?;
        }
        Ok::<_, String>(model)
    })
    .await?
    .map_err(std::io::Error::other)?;
    let kv_quant_label = model.kv_cache_quant();
    let mut cuda = model.cuda_status();
    // Only publish immutable placement facts here. A completed operation
    // count has a well-defined sample point in the final streaming event.
    if let Some(Value::Object(status)) = &mut cuda {
        status.remove("matvec_calls");
    }
    if cuda_mib.is_some() != cuda.is_some() {
        return Err(std::io::Error::other(
            "Native execution backend did not initialise as requested",
        )
        .into());
    }
    let worker = Arc::new(Worker {
        model: Mutex::new(model),
        alias,
        context,
        kv_cache_quant: kv_quant_label,
        serial: Arc::new(Semaphore::new(1)),
        capacity: Arc::new(Semaphore::new(32)),
        running: Arc::new(AtomicUsize::new(0)),
        waiting: Arc::new(AtomicUsize::new(0)),
        execution: if cuda.is_some() { "cuda" } else { "cpu" },
        cuda,
    });
    let app = Router::new()
        .route("/health", get(|State(w): State<Arc<Worker>>| async move {
            let cuda = &w.cuda;
            Json(json!({"status":"ok","pid":std::process::id(),"native_execution":w.execution,"kv_cache_quant":w.kv_cache_quant,"native_cuda":cuda}))
        }))
        .route("/v1/models", get(|State(w): State<Arc<Worker>>| async move {
            let cuda = &w.cuda;
            Json(json!({"object":"list","data":[{"id":w.alias,"object":"model","owned_by":"rustmesh-native",
                "context_length":w.context,"meta":{"native_execution":w.execution,"kv_cache_quant":w.kv_cache_quant,"native_cuda":cuda}}]}))
        }))
        .route("/apply-template", post(template)).route("/tokenize", post(tokenize))
        .route("/v1/chat/completions", post(chat)).route("/metrics", get(metrics))
        .layer(DefaultBodyLimit::max(16 << 20)).with_state(worker);
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmesh_core::native::render_chatml_prompt;

    #[test]
    fn accepts_system_user_and_multi_turn_openai_payloads() {
        let alias = "test-model";
        let payload = json!({
            "model": alias,
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Explain rust borrow checking."}
            ],
            "cache_prompt": false,
            "id_slot": 0,
            "stream": false,
            "stream_options": {"include_usage": true},
            "temperature": 0.0,
            "max_tokens": 64
        });
        let (tpl_msgs, add_gen) = validate_template_request(&payload, alias).unwrap();
        assert!(add_gen);
        assert_eq!(tpl_msgs.len(), 2);
        let chat_msgs = validate_chat_request(&payload, alias).unwrap();
        let rendered = render_chatml_prompt(&chat_msgs, false, true, true).unwrap();
        assert!(rendered.starts_with("<|im_start|>system\nYou are a concise assistant.<|im_end|>\n"));
        assert!(rendered.contains("<|im_start|>user\nExplain rust borrow checking.<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        let multi = json!({
            "model": alias,
            "messages": [
                {"role": "developer", "content": [{"type": "text", "text": "Be brief."}], "name": null},
                {"role": "user", "content": "One"},
                {"role": "assistant", "content": "Two", "tool_calls": null},
                {"role": "user", "content": "Three"}
            ],
            "cache_prompt": true,
            "stream_options": null,
            "temperature": null,
            "top_p": null,
            "n": null,
            "stop": []
        });
        let multi_msgs = validate_chat_request(&multi, alias).unwrap();
        assert_eq!(multi_msgs.len(), 4);
        assert_eq!(multi_msgs[0]["role"], "system");
        let rendered_multi = render_chatml_prompt(&multi_msgs, false, false, true).unwrap();
        assert_eq!(
            rendered_multi,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nOne<|im_end|>\n<|im_start|>assistant\nTwo<|im_end|>\n<|im_start|>user\nThree<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn template_endpoint_ignores_sampling_fields_for_prompt_sizing() {
        let alias = "test-model";
        let payload = json!({
            "model": alias,
            "messages": [
                {"role": "system", "content": "System instructions."},
                {"role": "user", "content": "Hello"}
            ],
            "temperature": 0.7,
            "top_p": 0.9,
            "cache_prompt": true,
            "stream_options": {"include_usage": true},
            "add_generation_prompt": false
        });
        let (msgs, add_gen) = validate_template_request(&payload, alias).unwrap();
        assert!(!add_gen);
        assert_eq!(msgs.len(), 2);
        // Greedy chat endpoint still rejects non-greedy sampling explicitly.
        assert!(validate_chat_request(&payload, alias).is_err());
    }

    #[test]
    fn tokenize_parser_handles_special_flags() {
        let (content, add_s, parse_s) = parse_tokenize_request(&json!({
            "content": "<|im_start|>system\nhi<|im_end|>\n",
            "add_special": true,
            "parse_special": true
        }))
        .unwrap();
        assert!(content.contains("<|im_start|>system"));
        assert!(add_s && parse_s);

        let (_, add_s, parse_s) = parse_tokenize_request(&json!({
            "content": "plain",
            "add_special": false,
            "parse_special": false
        }))
        .unwrap();
        assert!(!add_s && !parse_s);
    }
}
