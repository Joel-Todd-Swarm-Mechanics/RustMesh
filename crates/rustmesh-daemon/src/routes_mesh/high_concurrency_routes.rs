//! High-concurrency loopback supervisor routes (`mistral_rs`, `wsl_vllm`, `wsl_sglang`).

use crate::*;
use super::engines_and_bootstrap::check_hub_gpu_spawn_guard;

/// Detects whether `127.0.0.1:{port}` is this `rustmesh-daemon` instance itself so `attach_existing`
/// can NEVER register a self-referential proxy loop (`127.0.0.1:11435 -> 127.0.0.1:11435`).
pub(crate) async fn is_self_daemon_loopback_port(client: &reqwest::Client, port: u16) -> bool {
    if let Ok(resp) = client
        .get(format!("http://127.0.0.1:{port}/livez"))
        .timeout(Duration::from_millis(400))
        .send()
        .await
    {
        if let Ok(val) = resp.json::<Value>().await {
            if val.get("service").and_then(Value::as_str) == Some("rustmesh-daemon") {
                return true;
            }
        }
    }
    false
}

/// Unified high-concurrency loopback supervisor entrypoint (`POST /v1/rustmesh/engines/high-concurrency/serve`)
/// supporting `mistral_rs` (pure-Rust continuous batching + PagedAttention), `wsl_vllm`, and `wsl_sglang`.
/// Supports attaching an already-running loopback replica OR spawning a RustMesh-supervised child worker.
pub(crate) async fn high_concurrency_serve_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let raw_engine = payload
        .get("engine")
        .and_then(Value::as_str)
        .unwrap_or("mistral_rs");
    let engine = RealEngineKind::from_str_lossy(raw_engine);
    if !matches!(
        engine,
        RealEngineKind::MistralRs
            | RealEngineKind::MlxJaccl
            | RealEngineKind::WslVllm
            | RealEngineKind::WslSglang
            | RealEngineKind::LlamaServer
            | RealEngineKind::FreeToken
            | RealEngineKind::Tundra
            | RealEngineKind::WarpGrid
    ) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": format!("Unsupported high-concurrency engine '{raw_engine}'. Use mistral_rs, mlx_jaccl, wsl_vllm, wsl_sglang, freetoken, tundra, warpgrid, or llama_server.")
            })),
        );
    }
    let worker_id = payload
        .get("worker_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(engine.as_str())
        .to_string();
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("default-model")
        .to_string();
    let port = payload
        .get("port")
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok());
    let attach_existing = payload
        .get("attach_existing")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let estimated_vram_mib = payload
        .get("estimated_vram_mib")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    // If an explicit loopback port is already serving `/v1/models` or `/health`, attach cleanly.
    if attach_existing {
        if let Some(p) = port {
            if is_self_daemon_loopback_port(&st.http_client, p).await {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": "SELF_ATTACH_FORBIDDEN: cannot attach rustmesh-daemon's own HTTP port as a worker."
                    })),
                );
            }
            let health_ok = st
                .http_client
                .get(format!("http://127.0.0.1:{p}/v1/models"))
                .timeout(Duration::from_millis(900))
                .send()
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false)
                || st
                    .http_client
                    .get(format!("http://127.0.0.1:{p}/health"))
                    .timeout(Duration::from_millis(900))
                    .send()
                    .await
                    .map(|r| r.status().is_success())
                    .unwrap_or(false);
            if health_ok {
                let metrics_snap = st
                    .http_client
                    .get(format!("http://127.0.0.1:{p}/metrics"))
                    .timeout(Duration::from_millis(900))
                    .send()
                    .await
                    .ok()
                    .filter(|r| r.status().is_success());
                let parsed_metrics = if let Some(resp) = metrics_snap {
                    resp.text()
                        .await
                        .ok()
                        .map(|txt| process_supervisor::parse_cross_engine_prometheus_metrics(&txt))
                } else {
                    None
                };
                let attached = st
                    .supervisor
                    .lock()
                    .map_err(|_| "supervisor lock poisoned".to_string())
                    .and_then(|mut s| {
                        let sum = s.attach_external_http_worker(
                            &worker_id,
                            engine,
                            p,
                            &model,
                            estimated_vram_mib,
                        )?;
                        if let Some(ref snap) = parsed_metrics {
                            if snap.has_any() {
                                s.update_worker_full_metrics(&worker_id, snap);
                            }
                        }
                        Ok(s.list_workers()
                            .into_iter()
                            .find(|w| w.worker_id == worker_id)
                            .unwrap_or(sum))
                    });
                return match attached {
                    Ok(summary) => {
                        let _ = st.ws_notify.send(());
                        (
                            StatusCode::OK,
                            Json(json!({
                                "ok": true,
                                "mode": "attached_loopback",
                                "engine": engine.as_str(),
                                "worker": summary,
                                "initial_metrics": parsed_metrics,
                            })),
                        )
                    }
                    Err(e) => (
                        StatusCode::BAD_REQUEST,
                        Json(json!({ "ok": false, "error": e })),
                    ),
                };
            }
        }
    }

    let tel = match check_hub_gpu_spawn_guard(&st, true) {
        Ok(t) => t,
        Err(resp) => return resp,
    };
    let effective_est_vram_mib = if estimated_vram_mib > 0 {
        estimated_vram_mib
    } else {
        tel.wddm_safe_allocatable_mib.saturating_sub(1_536)
    };

    let rpc_peers: Vec<String> = payload
        .get("rpc_peers")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::trim))
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let spawn_req = SpawnWorkerRequest {
        worker_id: worker_id.clone(),
        engine: engine.as_str().to_string(),
        model: model.clone(),
        served_model_alias: Some(model.clone()),
        context_tokens: payload.get("context_tokens").and_then(Value::as_u64).map(|v| v as u32),
        parallel_slots: payload.get("parallel_slots").and_then(Value::as_u64).map(|v| v as u32),
        chunked_prefill_tokens: payload.get("chunked_prefill_tokens").and_then(Value::as_u64).map(|v| v as u32),
        kv_cache_quant: payload.get("kv_cache_quant").and_then(Value::as_str).map(str::to_string),
        keep_warm: Some(true),
        rpc_peers,
        estimated_vram_mib: Some(effective_est_vram_mib),
        port,
        wsl_distro: payload.get("wsl_distro").and_then(Value::as_str).map(str::to_string),
        gpu_memory_fraction: payload.get("gpu_memory_fraction").and_then(Value::as_f64).map(|v| v as f32),
        wait_ready: Some(true),
        idle_ttl_secs: Some(0),
        ready_timeout_secs: Some(payload.get("ready_timeout_secs").and_then(Value::as_u64).unwrap_or(60)),
        ..Default::default()
    };
    let ready_timeout = spawn_req.ready_timeout_secs.unwrap_or(60).clamp(5, 600);
    let sup_spawn = Arc::clone(&st.supervisor);
    let req_spawn = spawn_req.clone();
    let safe_vram_mib = tel.wddm_safe_allocatable_mib;
    let spawned = tokio::task::spawn_blocking(move || {
        RealProcessSupervisor::spawn_worker_lock_minimized(&sup_spawn, &req_spawn, safe_vram_mib)
    })
    .await
    .unwrap_or_else(|e| Err(format!("spawn_blocking join error: {e}")));
    let (mut summary, _, pending_guard) = match spawned {
        Ok(res) => res,
        Err(e) => {
            let status = if e.starts_with("VRAM_SAFETY_BLOCK") {
                StatusCode::INSUFFICIENT_STORAGE
            } else {
                StatusCode::BAD_REQUEST
            };
            return (status, Json(json!({ "ok": false, "error": e })));
        }
    };
    if let Err(e) = pending_guard.wait(&st.http_client, ready_timeout)
    .await
    {
        drop(pending_guard);
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "error": e })),
        );
    }
    if !pending_guard.mark_ready_and_disarm(None) {
        return (
            StatusCode::CONFLICT,
            Json(json!({"ok": false, "error": "Worker exited or was replaced during startup."})),
        );
    }
    summary.ready = true;
    let _ = st.ws_notify.send(());
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "mode": "supervised_child",
            "engine": engine.as_str(),
            "worker": summary,
        })),
    )
}
