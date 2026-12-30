// SPDX-License-Identifier: Apache-2.0
//! Streamable HTTP Model Context Protocol (MCP `2025-03-26`) endpoint (`POST /mcp`).
//!
//! Exposes the same 7 annotated RustMesh cluster orchestration tools as `rustmesh-node mcp-server`,
//! executing directly in-process against the Hub's native handlers and automatically protected by
//! the daemon's RBAC Bearer middleware, DNS-rebinding/Origin guard, W3C traceparent, and BLAKE3
//! audit ledger.

use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::*;

const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

#[derive(Debug, Default, Deserialize)]
pub(crate) struct McpHttpQuery {
    #[serde(default)]
    read_only: Option<String>,
}

fn is_truthy(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn is_mutating_tool(name: &str) -> bool {
    matches!(
        name,
        "spawn_worker" | "acquire_gpu_lease" | "release_gpu_lease"
    )
}

fn effective_read_only(q: &McpHttpQuery, headers: &HeaderMap) -> bool {
    if q.read_only.as_deref().is_some_and(is_truthy) {
        return true;
    }
    if headers
        .get("x-rustmesh-mcp-read-only")
        .and_then(|v| v.to_str().ok())
        .is_some_and(is_truthy)
    {
        return true;
    }
    std::env::var("RUSTMESH_MCP_READ_ONLY")
        .ok()
        .as_deref()
        .is_some_and(is_truthy)
}

fn mcp_tool_definitions(read_only: bool) -> Value {
    let all = vec![
        json!({
            "name": "cluster_status",
            "description": "Return live RustMesh cluster GPU memory, enrolled QUIC peers, active workloads, and thermal headroom.",
            "annotations": {
                "title": "Cluster Status",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "list_models",
            "description": "List discovered local GGUF models and currently warm serving aliases across the Hub and QUIC peers.",
            "annotations": {
                "title": "List Models",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "plan_split",
            "description": "Compute a traffic-aware cooperative LAN/WAN split plan for a GGUF model path without loading weights.",
            "annotations": {
                "title": "Plan Model Split",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": { "type": "string", "description": "GGUF filename or path on the Hub" },
                    "context_tokens": { "type": "integer", "description": "Target context length (default 8192)" }
                },
                "required": ["model"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "spawn_worker",
            "description": "Launch a supervised loopback inference worker on the Hub or cooperatively across enrolled QUIC peers.",
            "annotations": {
                "title": "Spawn Inference Worker",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "worker_id": { "type": "string", "description": "Unique identifier for the managed worker" },
                    "engine": { "type": "string", "description": "Inference backend: llama_server or llama_server_rpc" },
                    "model": { "type": "string", "description": "GGUF filename or local path on the Hub" },
                    "served_model_alias": { "type": "string", "description": "Optional OpenAI-compatible model alias" },
                    "context_tokens": { "type": "integer", "description": "Requested context window in tokens" },
                    "parallel_slots": { "type": "integer", "description": "Concurrent decode slots to allocate" }
                },
                "required": ["worker_id", "model"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "acquire_gpu_lease",
            "description": "Politely reserve Hub GPU VRAM for an external training, rendering, or batch job so RustMesh yields safely.",
            "annotations": {
                "title": "Acquire GPU VRAM Lease",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project": { "type": "string", "description": "Project or workload name" },
                    "vram_mib": { "type": "integer", "description": "Requested VRAM reservation in MiB" },
                    "ttl_seconds": { "type": "integer", "description": "Lease duration in seconds" }
                },
                "required": ["project", "vram_mib"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "release_gpu_lease",
            "description": "Release a previously acquired GPU VRAM lease immediately.",
            "annotations": {
                "title": "Release GPU VRAM Lease",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "lease_id": { "type": "string", "description": "Lease ID returned by acquire_gpu_lease" }
                },
                "required": ["lease_id"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "export_telemetry",
            "description": "Export a local zero-PII scrubbed anonymous telemetry snapshot for debugging or community reporting.",
            "annotations": {
                "title": "Export Anonymous Telemetry",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
    ];

    if !read_only {
        return Value::Array(all);
    }
    Value::Array(
        all.into_iter()
            .filter(|t| {
                t.get("annotations")
                    .and_then(|a| a.get("readOnlyHint"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
            })
            .collect(),
    )
}

async fn response_to_status_and_json(resp: Response) -> (u16, Value) {
    let status = resp.status().as_u16();
    let bytes = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap_or_default();
    let val = serde_json::from_slice::<Value>(&bytes).unwrap_or_else(|_| {
        json!({ "raw": String::from_utf8_lossy(&bytes).trim().to_string() })
    });
    (status, val)
}

fn normalize_lease_payload(args: &Value) -> Value {
    let mut obj = args.as_object().cloned().unwrap_or_default();
    if !obj.contains_key("project_id") {
        if let Some(proj) = obj.get("project").cloned() {
            obj.insert("project_id".to_string(), proj);
        }
    }
    if !obj.contains_key("requested_model_weight_gb") {
        if let Some(vram_mib) = obj.get("vram_mib").and_then(Value::as_f64) {
            let gb = ((vram_mib / 1024.0) * 100.0).round() / 100.0;
            obj.insert("requested_model_weight_gb".to_string(), json!(gb.max(0.1)));
        }
    }
    Value::Object(obj)
}

async fn execute_http_mcp_tool(
    st: &DaemonState,
    headers: &HeaderMap,
    read_only: bool,
    name: &str,
    args: &Value,
) -> Result<Value, String> {
    if read_only && is_mutating_tool(name) {
        return Err(format!(
            "Tool '{name}' is blocked because MCP endpoint is in read-only mode."
        ));
    }
    let (status, body) = match name {
        "cluster_status" => {
            let Json(val) = global_compute_state_handler(State(st.clone())).await;
            (200, val)
        }
        "list_models" => {
            let active_resp = v1_models_handler(State(st.clone()), headers.clone()).await;
            let (s1, active) = response_to_status_and_json(active_resp).await;
            let Json(local) = local_gguf_catalog_handler(State(st.clone())).await;
            (s1, json!({ "active_models": active, "local_catalog": local }))
        }
        "plan_split" => {
            let req: SplitPlanRequest = serde_json::from_value(args.clone())
                .map_err(|e| format!("Invalid plan_split arguments: {e}"))?;
            let resp = plan_split_handler(State(st.clone()), headers.clone(), Json(req))
                .await
                .into_response();
            response_to_status_and_json(resp).await
        }
        "spawn_worker" => {
            let mut obj = args.as_object().cloned().unwrap_or_default();
            obj.entry("engine".to_string())
                .or_insert_with(|| Value::String("llama_server".to_string()));
            let req: SpawnWorkerRequest = serde_json::from_value(Value::Object(obj))
                .map_err(|e| format!("Invalid spawn_worker arguments: {e}"))?;
            let resp = workers_spawn_handler(State(st.clone()), headers.clone(), Json(req))
                .await
                .into_response();
            response_to_status_and_json(resp).await
        }
        "acquire_gpu_lease" => {
            let Json(val) =
                acquire_lease_handler(State(st.clone()), Json(normalize_lease_payload(args))).await;
            (200, val)
        }
        "release_gpu_lease" => {
            let Json(val) = release_lease_handler(State(st.clone()), Json(args.clone())).await;
            (200, val)
        }
        "export_telemetry" => {
            let Json(val) = telemetry_export_anonymous_handler(State(st.clone())).await;
            (200, val)
        }
        other => return Err(format!("Unknown MCP tool '{other}'")),
    };
    Ok(json!({
        "http_status": status,
        "data": body
    }))
}

pub(crate) async fn mcp_http_get_handler() -> Response {
    let mut resp = (
        StatusCode::METHOD_NOT_ALLOWED,
        Json(json!({
            "error": "Use HTTP POST /mcp with JSON-RPC 2.0 payloads (Streamable HTTP MCP 2025-03-26)."
        })),
    )
        .into_response();
    resp.headers_mut()
        .insert(header::ALLOW, HeaderValue::from_static("POST"));
    resp
}

pub(crate) async fn mcp_http_post_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Query(q): Query<McpHttpQuery>,
    Json(req): Json<Value>,
) -> Response {
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let id = req.get("id").cloned();

    // Streamable HTTP MCP 2025-03-26: JSON-RPC notifications return 202 Accepted with no body.
    if id.is_none() || method.starts_with("notifications/") {
        let mut resp = StatusCode::ACCEPTED.into_response();
        resp.headers_mut().insert(
            header::HeaderName::from_static("mcp-protocol-version"),
            HeaderValue::from_static(MCP_PROTOCOL_VERSION),
        );
        return resp;
    }

    let read_only = effective_read_only(&q, &headers);
    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {
                "tools": { "listChanged": false }
            },
            "serverInfo": {
                "name": "rustmesh-mcp",
                "version": env!("CARGO_PKG_VERSION")
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": mcp_tool_definitions(read_only) })),
        "tools/call" => {
            let params = req.get("params").unwrap_or(&Value::Null);
            let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let tool_args = params.get("arguments").unwrap_or(&Value::Null);
            match execute_http_mcp_tool(&st, &headers, read_only, tool_name, tool_args).await {
                Ok(val) => {
                    let pretty =
                        serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                    Ok(json!({
                        "content": [{ "type": "text", "text": pretty }],
                        "isError": false
                    }))
                }
                Err(err) => Ok(json!({
                    "content": [{ "type": "text", "text": err }],
                    "isError": true
                })),
            }
        }
        other => Err((-32601, format!("Method not found: {other}"))),
    };

    let body = match result {
        Ok(res) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": res
        }),
        Err((code, msg)) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": msg }
        }),
    };
    let mut resp = (StatusCode::OK, Json(body)).into_response();
    resp.headers_mut().insert(
        header::HeaderName::from_static("mcp-protocol-version"),
        HeaderValue::from_static(MCP_PROTOCOL_VERSION),
    );
    resp
}
