//! Pure-Rust Model Context Protocol (MCP) stdio server (`rustmesh-node mcp-server`).
//!
//! Bridges any MCP-capable coding agent or orchestration client directly onto the local
//! RustMesh Hub HTTP API (`127.0.0.1:11435`) over newline-delimited JSON-RPC 2.0 stdio
//! with zero external runtime dependencies.

use std::io::{self, BufRead, Write};

use serde_json::{json, Value};

use super::{flag_value, loopback_http_json};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

fn tool_definitions() -> Value {
    json!([
        {
            "name": "cluster_status",
            "description": "Return live RustMesh cluster GPU memory, enrolled QUIC peers, active workloads, and thermal headroom.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "list_models",
            "description": "List discovered local GGUF models and currently warm serving aliases across the Hub and QUIC peers.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "plan_split",
            "description": "Compute a traffic-aware cooperative LAN/WAN split plan for a GGUF model path without loading weights.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": { "type": "string", "description": "GGUF filename or path on the Hub" },
                    "context_tokens": { "type": "integer", "description": "Target context length (default 8192)" }
                },
                "required": ["model"]
            }
        },
        {
            "name": "spawn_worker",
            "description": "Launch a supervised loopback inference worker on the Hub or cooperatively across enrolled QUIC peers.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "worker_id": { "type": "string" },
                    "engine": { "type": "string", "description": "llama_server or llama_server_rpc" },
                    "model": { "type": "string" },
                    "served_model_alias": { "type": "string" },
                    "context_tokens": { "type": "integer" },
                    "parallel_slots": { "type": "integer" }
                },
                "required": ["worker_id", "model"]
            }
        },
        {
            "name": "acquire_gpu_lease",
            "description": "Politely reserve Hub GPU VRAM for an external training, rendering, or batch job so RustMesh yields safely.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project": { "type": "string", "description": "Project or workload name" },
                    "vram_mib": { "type": "integer", "description": "Requested VRAM reservation in MiB" },
                    "ttl_seconds": { "type": "integer", "description": "Lease duration in seconds" }
                },
                "required": ["project", "vram_mib"]
            }
        },
        {
            "name": "release_gpu_lease",
            "description": "Release a previously acquired GPU VRAM lease immediately.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "lease_id": { "type": "string" }
                },
                "required": ["lease_id"]
            }
        },
        {
            "name": "export_telemetry",
            "description": "Export a local zero-PII scrubbed anonymous telemetry snapshot for debugging or community reporting.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }
    ])
}

fn execute_mcp_tool(hub_url: &str, name: &str, args: &Value) -> Result<Value, String> {
    let (status, body) = match name {
        "cluster_status" => loopback_http_json("GET", hub_url, "/v1/rustmesh/compute-state", None, 10_000)?,
        "list_models" => {
            let (s1, active) = loopback_http_json("GET", hub_url, "/v1/models", None, 10_000)?;
            let (_, local) = loopback_http_json("GET", hub_url, "/v1/rustmesh/models/local", None, 10_000)?;
            (s1, json!({ "active_models": active, "local_catalog": local }))
        }
        "plan_split" => {
            let payload = serde_json::to_string(args).map_err(|e| format!("Invalid JSON args: {e}"))?;
            loopback_http_json("POST", hub_url, "/v1/rustmesh/plan/split", Some(&payload), 30_000)?
        }
        "spawn_worker" => {
            let mut obj = args.as_object().cloned().unwrap_or_default();
            obj.entry("engine".to_string())
                .or_insert_with(|| Value::String("llama_server".to_string()));
            let payload = serde_json::to_string(&Value::Object(obj))
                .map_err(|e| format!("Invalid JSON args: {e}"))?;
            loopback_http_json("POST", hub_url, "/v1/rustmesh/workers/spawn", Some(&payload), 120_000)?
        }
        "acquire_gpu_lease" => {
            let payload = serde_json::to_string(args).map_err(|e| format!("Invalid JSON args: {e}"))?;
            loopback_http_json("POST", hub_url, "/v1/rustmesh/leases/acquire", Some(&payload), 10_000)?
        }
        "release_gpu_lease" => {
            let payload = serde_json::to_string(args).map_err(|e| format!("Invalid JSON args: {e}"))?;
            loopback_http_json("POST", hub_url, "/v1/rustmesh/leases/release", Some(&payload), 10_000)?
        }
        "export_telemetry" => {
            loopback_http_json("POST", hub_url, "/v1/rustmesh/telemetry/export-anonymous", Some("{}"), 15_000)?
        }
        other => return Err(format!("Unknown MCP tool '{other}'")),
    };
    Ok(json!({
        "http_status": status,
        "data": body
    }))
}

pub(crate) fn handle_mcp_request(hub_url: &str, req: &Value) -> Option<Value> {
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let id = req.get("id").cloned();

    // JSON-RPC notifications (no `id`) must not emit a response.
    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }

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
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
        "tools/call" => {
            let params = req.get("params").unwrap_or(&Value::Null);
            let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let tool_args = params.get("arguments").unwrap_or(&Value::Null);
            match execute_mcp_tool(hub_url, tool_name, tool_args) {
                Ok(val) => {
                    let pretty = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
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

    Some(match result {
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
    })
}

pub fn run_mcp_server_cli(args: &[String]) -> Result<(), String> {
    let hub_url = flag_value(args, "--url")
        .or_else(|| std::env::var("RUSTMESH_ENDPOINT").ok())
        .unwrap_or_else(|| "http://127.0.0.1:11435".to_string());

    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for line in stdin.lock().lines() {
        let Ok(raw) = line else {
            break;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => handle_mcp_request(&hub_url, &req),
            Err(e) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("Parse error: {e}") }
            })),
        };
        if let Some(resp) = response {
            if let Ok(encoded) = serde_json::to_string(&resp) {
                let _ = writeln!(stdout, "{encoded}");
                let _ = stdout.flush();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_server_handles_initialize_tools_list_and_unknown_tool() {
        let init = handle_mcp_request(
            "http://127.0.0.1:11435",
            &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        )
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "rustmesh-mcp");
        assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);

        let list = handle_mcp_request(
            "http://127.0.0.1:11435",
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        )
        .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert!(tools.len() >= 7);
        assert!(tools.iter().any(|t| t["name"] == "cluster_status"));
        assert!(tools.iter().any(|t| t["name"] == "acquire_gpu_lease"));

        let notif = handle_mcp_request(
            "http://127.0.0.1:11435",
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        );
        assert!(notif.is_none());

        let bad = handle_mcp_request(
            "http://127.0.0.1:11435",
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}}
            }),
        )
        .unwrap();
        assert_eq!(bad["result"]["isError"], true);
    }
}
