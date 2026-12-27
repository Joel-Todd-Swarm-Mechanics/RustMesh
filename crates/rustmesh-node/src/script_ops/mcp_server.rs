//! Pure-Rust Model Context Protocol (MCP) stdio server (`rustmesh-node mcp-server`).
//!
//! Bridges any MCP-capable coding agent or orchestration client directly onto the local
//! RustMesh Hub HTTP API (`127.0.0.1:11435`) over newline-delimited JSON-RPC 2.0 stdio
//! with zero external runtime dependencies.

use std::io::{self, BufRead, Write};

use serde_json::{json, Value};

use super::{flag_value, loopback_http_json};

const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

fn tool_definitions() -> Value {
    json!([
        {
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
        },
        {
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
        },
        {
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
        },
        {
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
        },
        {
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
        },
        {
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
        },
        {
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
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::thread;

    const EXPECTED_TOOLS: &[(&str, bool, bool, bool, bool)] = &[
        ("cluster_status", true, false, true, false),
        ("list_models", true, false, true, false),
        ("plan_split", true, false, true, false),
        ("spawn_worker", false, false, false, false),
        ("acquire_gpu_lease", false, false, false, false),
        ("release_gpu_lease", false, false, true, false),
        ("export_telemetry", true, false, true, false),
    ];

    #[test]
    fn mcp_server_handles_initialize_tools_list_annotations_and_unknown_tool() {
        let init = handle_mcp_request(
            "http://127.0.0.1:11435",
            &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        )
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "rustmesh-mcp");
        assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);

        let ping = handle_mcp_request(
            "http://127.0.0.1:11435",
            &json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        )
        .unwrap();
        assert_eq!(ping["result"], json!({}));

        let list = handle_mcp_request(
            "http://127.0.0.1:11435",
            &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        )
        .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), EXPECTED_TOOLS.len());

        for (name, read_only, destructive, idempotent, open_world) in EXPECTED_TOOLS {
            let tool = tools
                .iter()
                .find(|t| t["name"] == *name)
                .unwrap_or_else(|| panic!("missing MCP tool '{name}'"));
            let ann = tool
                .get("annotations")
                .unwrap_or_else(|| panic!("missing annotations on MCP tool '{name}'"));
            assert_eq!(ann["readOnlyHint"], json!(*read_only), "readOnlyHint for {name}");
            assert_eq!(ann["destructiveHint"], json!(*destructive), "destructiveHint for {name}");
            assert_eq!(ann["idempotentHint"], json!(*idempotent), "idempotentHint for {name}");
            assert_eq!(ann["openWorldHint"], json!(*open_world), "openWorldHint for {name}");
            assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));
        }

        let notif = handle_mcp_request(
            "http://127.0.0.1:11435",
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        );
        assert!(notif.is_none());

        let bad = handle_mcp_request(
            "http://127.0.0.1:11435",
            &json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}}
            }),
        )
        .unwrap();
        assert_eq!(bad["result"]["isError"], true);
    }

    #[test]
    fn mcp_server_dispatches_all_seven_tools_over_loopback_http() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hub_url = format!("http://{addr}");

        // 7 tools issue 8 HTTP calls total (`list_models` queries both `/v1/models` and `/v1/rustmesh/models/local`).
        let server = thread::spawn(move || {
            for _ in 0..8 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                let path = req_line.split_whitespace().nth(1).unwrap_or("/");

                let mut content_len = 0usize;
                loop {
                    let mut hdr = String::new();
                    reader.read_line(&mut hdr).unwrap();
                    if hdr.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = hdr.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut req_body = vec![0u8; content_len];
                if content_len > 0 {
                    reader.read_exact(&mut req_body).unwrap();
                }
                let parsed_req: Value =
                    serde_json::from_slice(&req_body).unwrap_or_else(|_| json!({}));

                let resp_json = match path {
                    "/v1/rustmesh/compute-state" => json!({"ok": true, "endpoint": "compute-state"}),
                    "/v1/models" => json!({"data": [{"id": "sample-alias"}]}),
                    "/v1/rustmesh/models/local" => json!({"models": [{"file": "sample-model.gguf"}]}),
                    "/v1/rustmesh/plan/split" => json!({"ok": true, "model": parsed_req["model"]}),
                    "/v1/rustmesh/workers/spawn" => json!({
                        "ok": true,
                        "worker_id": parsed_req["worker_id"],
                        "engine": parsed_req["engine"]
                    }),
                    "/v1/rustmesh/leases/acquire" => json!({"ok": true, "lease_id": "lease-001"}),
                    "/v1/rustmesh/leases/release" => json!({"ok": true, "released": parsed_req["lease_id"]}),
                    "/v1/rustmesh/telemetry/export-anonymous" => json!({"ok": true, "scrubbed": true}),
                    other => json!({"error": format!("unexpected path {other}")}),
                };
                let body = resp_json.to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(resp.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });

        let cases = [
            ("cluster_status", json!({})),
            ("list_models", json!({})),
            ("plan_split", json!({"model": "sample-model.gguf", "context_tokens": 8192})),
            ("spawn_worker", json!({"worker_id": "test-worker-1", "model": "sample-model.gguf"})),
            ("acquire_gpu_lease", json!({"project": "batch-job", "vram_mib": 4096, "ttl_seconds": 60})),
            ("release_gpu_lease", json!({"lease_id": "lease-001"})),
            ("export_telemetry", json!({})),
        ];

        for (idx, (tool_name, args)) in cases.iter().enumerate() {
            let resp = handle_mcp_request(
                &hub_url,
                &json!({
                    "jsonrpc": "2.0",
                    "id": idx + 10,
                    "method": "tools/call",
                    "params": { "name": tool_name, "arguments": args }
                }),
            )
            .unwrap();
            assert_eq!(resp["result"]["isError"], json!(false), "tool {tool_name} failed");
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            let payload: Value = serde_json::from_str(text).unwrap();
            assert_eq!(payload["http_status"], json!(200), "http_status for {tool_name}");
            if *tool_name == "spawn_worker" {
                assert_eq!(payload["data"]["engine"], json!("llama_server"));
            }
        }

        server.join().unwrap();
    }
}
