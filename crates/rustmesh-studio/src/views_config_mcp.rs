// SPDX-License-Identifier: Apache-2.0
//! Native "MCP & Coding Agents" Settings page for RustMesh Studio.
//!
//! Surfaces real dynamically resolved `rustmesh-node` stdio and Hub Streamable HTTP (`POST /mcp`)
//! configuration generators, RBAC Bearer & `--read-only` safety controls, a live 7-tool capability
//! matrix, and a real live MCP JSON-RPC `initialize` + `tools/list` handshake verifier.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use egui::{CornerRadius, Frame, Margin, RichText, Stroke, Ui};
use serde_json::{json, Value};

use crate::api::ClusterLiveSnapshot;
use crate::theme::{
    accent_card, badge, glass_card, primary_button, section_title, ACCENT_CYAN, ACCENT_VIOLET,
    BG_INSET, BORDER_SUBTLE, STATE_ERR, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::{NavTab, Page, RustMeshStudioApp};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum McpTransportMode {
    Stdio,
    StreamableHttp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum McpClientPreset {
    CursorWindsurfAntigravity,
    CodexCli,
    VsCode,
    OpenCode,
}

impl McpClientPreset {
    const ALL: [Self; 4] = [
        Self::CursorWindsurfAntigravity,
        Self::CodexCli,
        Self::VsCode,
        Self::OpenCode,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::CursorWindsurfAntigravity => "Cursor / Windsurf / Antigravity",
            Self::CodexCli => "Codex CLI (TOML)",
            Self::VsCode => "VS Code (mcp.json)",
            Self::OpenCode => "OpenCode",
        }
    }

    fn target_file_hint(self) -> &'static str {
        match self {
            Self::CursorWindsurfAntigravity => "mcp.json / mcp_config.json",
            Self::CodexCli => "~/.codex/config.toml",
            Self::VsCode => ".vscode/mcp.json",
            Self::OpenCode => "opencode.json",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct McpHandshakeOutcome {
    pub(crate) ok: bool,
    pub(crate) transport_label: String,
    pub(crate) protocol_version: String,
    pub(crate) server_name: String,
    pub(crate) server_version: String,
    pub(crate) tool_count: usize,
    pub(crate) latency_ms: u64,
    pub(crate) detail: String,
}

pub(crate) struct McpSettingsState {
    pub(crate) transport: McpTransportMode,
    pub(crate) client: McpClientPreset,
    pub(crate) read_only: bool,
    pub(crate) include_auth_placeholder: bool,
    pub(crate) resolved_node_bin: Option<PathBuf>,
    pub(crate) node_bin_probed: bool,
    pub(crate) pending_test_rx: Option<mpsc::Receiver<McpHandshakeOutcome>>,
    pub(crate) last_test: Option<McpHandshakeOutcome>,
}

impl Default for McpSettingsState {
    fn default() -> Self {
        Self {
            transport: McpTransportMode::Stdio,
            client: McpClientPreset::CursorWindsurfAntigravity,
            read_only: false,
            include_auth_placeholder: false,
            resolved_node_bin: None,
            node_bin_probed: false,
            pending_test_rx: None,
            last_test: None,
        }
    }
}

const MCP_TOOLS_CATALOG: &[(&str, &str, bool)] = &[
    (
        "cluster_status",
        "Inspect pooled GPU VRAM, enrolled QUIC peers, active workloads, and thermal headroom.",
        true,
    ),
    (
        "list_models",
        "List discovered local GGUF files and warm serving aliases across the Hub and peers.",
        true,
    ),
    (
        "plan_split",
        "Compute a traffic-aware multi-PC LAN/WAN split plan without loading weights.",
        true,
    ),
    (
        "export_telemetry",
        "Export a local zero-PII scrubbed anonymous stability and hardware snapshot.",
        true,
    ),
    (
        "spawn_worker",
        "Launch a supervised loopback inference worker on the Hub or cooperatively over QUIC.",
        false,
    ),
    (
        "acquire_gpu_lease",
        "Politely reserve Hub GPU VRAM so training or batch jobs coexist without OOMs.",
        false,
    ),
    (
        "release_gpu_lease",
        "Release a previously acquired GPU VRAM lease immediately.",
        false,
    ),
];

pub(crate) fn build_mcp_client_config(
    transport: McpTransportMode,
    client: McpClientPreset,
    node_command: &str,
    hub_base_url: &str,
    read_only: bool,
    include_auth_placeholder: bool,
) -> String {
    let base = hub_base_url.trim().trim_end_matches('/');
    let mut stdio_args = vec![
        "mcp-server".to_string(),
        "--url".to_string(),
        base.to_string(),
    ];
    if read_only {
        stdio_args.push("--read-only".to_string());
    }
    let http_url = if read_only {
        format!("{base}/mcp?read_only=1")
    } else {
        format!("{base}/mcp")
    };

    match (transport, client) {
        (McpTransportMode::Stdio, McpClientPreset::CursorWindsurfAntigravity) => {
            let mut server = json!({
                "command": node_command,
                "args": stdio_args,
            });
            if include_auth_placeholder {
                if let Some(obj) = server.as_object_mut() {
                    obj.insert(
                        "env".to_string(),
                        json!({ "RUSTMESH_API_KEY": "${RUSTMESH_API_KEY}" }),
                    );
                }
            }
            serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "rustmesh": server
                }
            }))
            .unwrap_or_default()
        }
        (McpTransportMode::StreamableHttp, McpClientPreset::CursorWindsurfAntigravity) => {
            let mut server = json!({
                "url": http_url,
            });
            if include_auth_placeholder {
                if let Some(obj) = server.as_object_mut() {
                    obj.insert(
                        "headers".to_string(),
                        json!({ "Authorization": "Bearer ${RUSTMESH_API_KEY}" }),
                    );
                }
            }
            serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "rustmesh": server
                }
            }))
            .unwrap_or_default()
        }
        (McpTransportMode::Stdio, McpClientPreset::VsCode) => {
            let mut server = json!({
                "type": "stdio",
                "command": node_command,
                "args": stdio_args,
            });
            if include_auth_placeholder {
                if let Some(obj) = server.as_object_mut() {
                    obj.insert(
                        "env".to_string(),
                        json!({ "RUSTMESH_API_KEY": "${env:RUSTMESH_API_KEY}" }),
                    );
                }
            }
            serde_json::to_string_pretty(&json!({
                "servers": {
                    "rustmesh": server
                }
            }))
            .unwrap_or_default()
        }
        (McpTransportMode::StreamableHttp, McpClientPreset::VsCode) => {
            let mut server = json!({
                "type": "http",
                "url": http_url,
            });
            if include_auth_placeholder {
                if let Some(obj) = server.as_object_mut() {
                    obj.insert(
                        "headers".to_string(),
                        json!({ "Authorization": "Bearer ${env:RUSTMESH_API_KEY}" }),
                    );
                }
            }
            serde_json::to_string_pretty(&json!({
                "servers": {
                    "rustmesh": server
                }
            }))
            .unwrap_or_default()
        }
        (McpTransportMode::Stdio, McpClientPreset::OpenCode) => {
            let mut full_cmd = vec![node_command.to_string()];
            full_cmd.extend(stdio_args);
            let mut server = json!({
                "type": "local",
                "command": full_cmd,
                "enabled": true,
            });
            if include_auth_placeholder {
                if let Some(obj) = server.as_object_mut() {
                    obj.insert(
                        "environment".to_string(),
                        json!({ "RUSTMESH_API_KEY": "{env:RUSTMESH_API_KEY}" }),
                    );
                }
            }
            serde_json::to_string_pretty(&json!({
                "mcp": {
                    "rustmesh": server
                }
            }))
            .unwrap_or_default()
        }
        (McpTransportMode::StreamableHttp, McpClientPreset::OpenCode) => {
            let mut server = json!({
                "type": "remote",
                "url": http_url,
                "enabled": true,
            });
            if include_auth_placeholder {
                if let Some(obj) = server.as_object_mut() {
                    obj.insert(
                        "headers".to_string(),
                        json!({ "Authorization": "Bearer {env:RUSTMESH_API_KEY}" }),
                    );
                }
            }
            serde_json::to_string_pretty(&json!({
                "mcp": {
                    "rustmesh": server
                }
            }))
            .unwrap_or_default()
        }
        (McpTransportMode::Stdio, McpClientPreset::CodexCli) => {
            let esc_cmd = toml_escape_string(node_command);
            let args_toml = stdio_args
                .iter()
                .map(|a| format!("\"{}\"", toml_escape_string(a)))
                .collect::<Vec<_>>()
                .join(", ");
            let mut out = format!(
                "[mcp_servers.rustmesh]\ncommand = \"{esc_cmd}\"\nargs = [{args_toml}]\n"
            );
            if include_auth_placeholder {
                out.push_str("\n[mcp_servers.rustmesh.env]\nRUSTMESH_API_KEY = \"${RUSTMESH_API_KEY}\"\n");
            }
            out
        }
        (McpTransportMode::StreamableHttp, McpClientPreset::CodexCli) => {
            let esc_url = toml_escape_string(&http_url);
            let mut out = format!("[mcp_servers.rustmesh]\nurl = \"{esc_url}\"\n");
            if include_auth_placeholder {
                out.push_str("bearer_token_env_var = \"RUSTMESH_API_KEY\"\n");
            }
            out
        }
    }
}

fn toml_escape_string(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}

fn run_live_stdio_mcp_handshake(
    bin_path: PathBuf,
    hub_url: String,
    api_key: Option<String>,
    read_only: bool,
) -> McpHandshakeOutcome {
    let t0 = Instant::now();
    let mut cmd = Command::new(&bin_path);
    cmd.arg("mcp-server")
        .arg("--url")
        .arg(&hub_url)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if read_only {
        cmd.arg("--read-only");
    }
    if let Some(ref key) = api_key {
        cmd.env("RUSTMESH_API_KEY", key);
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return McpHandshakeOutcome {
                ok: false,
                transport_label: "Stdio".to_string(),
                protocol_version: String::new(),
                server_name: String::new(),
                server_version: String::new(),
                tool_count: 0,
                latency_ms: t0.elapsed().as_millis() as u64,
                detail: format!("Failed spawning {}: {e}", bin_path.display()),
            };
        }
    };

    if let Some(mut stdin) = child.stdin.take() {
        let reqs = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"clientInfo\":{\"name\":\"rustmesh-studio\",\"version\":\"1.0\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n"
        );
        let _ = stdin.write_all(reqs.as_bytes());
        let _ = stdin.flush();
    }

    let mut lines: Vec<String> = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line in reader.lines().take(2).flatten() {
            let trimmed = line.trim().to_string();
            if !trimmed.is_empty() {
                lines.push(trimmed);
            }
        }
    }
    let _ = child.wait();
    let latency_ms = t0.elapsed().as_millis() as u64;

    parse_handshake_responses("Stdio", latency_ms, read_only, lines.first(), lines.get(1))
}

fn run_live_http_mcp_handshake(
    hub_url: String,
    api_key: Option<String>,
    read_only: bool,
) -> McpHandshakeOutcome {
    let t0 = Instant::now();
    let endpoint = if read_only {
        format!("{}/mcp?read_only=1", hub_url.trim_end_matches('/'))
    } else {
        format!("{}/mcp", hub_url.trim_end_matches('/'))
    };

    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            return McpHandshakeOutcome {
                ok: false,
                transport_label: "Streamable HTTP".to_string(),
                protocol_version: String::new(),
                server_name: String::new(),
                server_version: String::new(),
                tool_count: 0,
                latency_ms: t0.elapsed().as_millis() as u64,
                detail: format!("Failed starting probe runtime: {e}"),
            };
        }
    };

    rt.block_on(async move {
        let client = match reqwest::Client::builder()
            .timeout(Duration::from_secs(6))
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                return McpHandshakeOutcome {
                    ok: false,
                    transport_label: "Streamable HTTP".to_string(),
                    protocol_version: String::new(),
                    server_name: String::new(),
                    server_version: String::new(),
                    tool_count: 0,
                    latency_ms: t0.elapsed().as_millis() as u64,
                    detail: format!("HTTP client error: {e}"),
                };
            }
        };

        let send_rpc = |payload: Value| {
            let mut req = client.post(&endpoint).json(&payload);
            if let Some(ref key) = api_key {
                req = req.bearer_auth(key);
            }
            req.send()
        };

        let init_resp = match send_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "rustmesh-studio", "version": env!("CARGO_PKG_VERSION") }
            }
        }))
        .await
        {
            Ok(r) => r,
            Err(e) => {
                return McpHandshakeOutcome {
                    ok: false,
                    transport_label: "Streamable HTTP".to_string(),
                    protocol_version: String::new(),
                    server_name: String::new(),
                    server_version: String::new(),
                    tool_count: 0,
                    latency_ms: t0.elapsed().as_millis() as u64,
                    detail: format!("Could not reach {endpoint}: {e}"),
                };
            }
        };
        let init_status = init_resp.status();
        let init_text = init_resp.text().await.unwrap_or_default();
        if !init_status.is_success() {
            return McpHandshakeOutcome {
                ok: false,
                transport_label: "Streamable HTTP".to_string(),
                protocol_version: String::new(),
                server_name: String::new(),
                server_version: String::new(),
                tool_count: 0,
                latency_ms: t0.elapsed().as_millis() as u64,
                detail: if init_status.as_u16() == 401 || init_status.as_u16() == 403 {
                    format!(
                        "Hub returned HTTP {} on /mcp (RBAC enabled). Apply your Studio API key in Settings > Security first.",
                        init_status.as_u16()
                    )
                } else {
                    format!("Hub returned HTTP {} on /mcp: {}", init_status.as_u16(), init_text.trim())
                },
            };
        }

        let list_resp = match send_rpc(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }))
        .await
        {
            Ok(r) => r,
            Err(e) => {
                return McpHandshakeOutcome {
                    ok: false,
                    transport_label: "Streamable HTTP".to_string(),
                    protocol_version: String::new(),
                    server_name: String::new(),
                    server_version: String::new(),
                    tool_count: 0,
                    latency_ms: t0.elapsed().as_millis() as u64,
                    detail: format!("tools/list request failed: {e}"),
                };
            }
        };
        let list_text = list_resp.text().await.unwrap_or_default();
        let latency_ms = t0.elapsed().as_millis() as u64;
        parse_handshake_responses(
            "Streamable HTTP",
            latency_ms,
            read_only,
            Some(&init_text),
            Some(&list_text),
        )
    })
}

fn parse_handshake_responses(
    transport_label: &str,
    latency_ms: u64,
    read_only: bool,
    init_raw: Option<&String>,
    list_raw: Option<&String>,
) -> McpHandshakeOutcome {
    let init_val = init_raw
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .unwrap_or(Value::Null);
    let list_val = list_raw
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .unwrap_or(Value::Null);

    let protocol = init_val
        .pointer("/result/protocolVersion")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let server_name = init_val
        .pointer("/result/serverInfo/name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let server_version = init_val
        .pointer("/result/serverInfo/version")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let tool_count = list_val
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);

    let expected_tools = if read_only { 4 } else { 7 };
    let ok = server_name == "rustmesh-mcp" && !protocol.is_empty() && tool_count == expected_tools;
    let detail = if ok {
        format!(
            "{transport_label} verified: {server_name} v{server_version} (MCP {protocol}) · {tool_count}/{expected_tools} tools · {latency_ms} ms"
        )
    } else {
        format!(
            "{transport_label} handshake incomplete (server='{server_name}', protocol='{protocol}', tools={tool_count}/{expected_tools})."
        )
    };
    McpHandshakeOutcome {
        ok,
        transport_label: transport_label.to_string(),
        protocol_version: protocol,
        server_name,
        server_version,
        tool_count,
        latency_ms,
        detail,
    }
}

impl RustMeshStudioApp {
    pub(crate) fn render_mcp_agents_page(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        if !self.mcp_state.node_bin_probed {
            self.mcp_state.node_bin_probed = true;
            self.mcp_state.resolved_node_bin =
                crate::deploy::resolve_hub_binary_path("rustmesh-node", None);
        }

        if let Some(rx) = self.mcp_state.pending_test_rx.take() {
            match rx.try_recv() {
                Ok(outcome) => {
                    self.backend.record_local_action(
                        "Test MCP Handshake",
                        if outcome.transport_label == "Stdio" {
                            "mcp-stdio"
                        } else {
                            "/mcp"
                        },
                        outcome.ok,
                        &outcome.detail,
                    );
                    self.mcp_state.last_test = Some(outcome);
                }
                Err(mpsc::TryRecvError::Empty) => {
                    self.mcp_state.pending_test_rx = Some(rx);
                }
                Err(mpsc::TryRecvError::Disconnected) => {}
            }
        }

        let auth_enforced = snap
            .compute_state
            .pointer("/security_summary/rbac/auth_enforced")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let node_bin_opt = self.mcp_state.resolved_node_bin.clone();
        let node_cmd_str = node_bin_opt
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| {
                if cfg!(target_os = "windows") {
                    "rustmesh-node.exe".to_string()
                } else {
                    "rustmesh-node".to_string()
                }
            });

        accent_card(ui, ACCENT_CYAN, |ui| {
            section_title(
                ui,
                "MCP & Coding Agents",
                "Connect local AI coding clients to your RustMesh cluster over stdio or Streamable HTTP",
            );

            ui.horizontal_wrapped(|ui| {
                if node_bin_opt.is_some() {
                    badge(ui, "Stdio binary detected", STATE_OK);
                } else {
                    badge(ui, "rustmesh-node not beside Studio", STATE_WARN);
                }
                if snap.online {
                    badge(
                        ui,
                        &format!("Streamable HTTP live · {}/mcp", self.backend.base_url().trim_end_matches('/')),
                        ACCENT_CYAN,
                    );
                } else {
                    badge(ui, "Hub offline · stdio initialize still works", TEXT_MUTED);
                }
                if auth_enforced {
                    badge(ui, "RBAC Bearer token required", STATE_WARN);
                } else {
                    badge(ui, "Loopback open", TEXT_MUTED);
                }
                badge(
                    ui,
                    if self.mcp_state.read_only {
                        "Read-only lock · 4 tools"
                    } else {
                        "Full cluster tools · 7 tools"
                    },
                    if self.mcp_state.read_only {
                        ACCENT_VIOLET
                    } else {
                        STATE_OK
                    },
                );
            });

            if auth_enforced && !self.mcp_state.include_auth_placeholder {
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(
                            "Hub API authentication is enabled. Enable the RBAC token placeholder below and pass a scoped token from Settings > Security.",
                        )
                        .color(STATE_WARN)
                        .size(11.5),
                    );
                    if ui.small_button("Open Security").clicked() {
                        self.open_page(NavTab::ConfigAndAudit, Page::Security);
                    }
                });
            }

            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Transport:").color(TEXT_MUTED).size(11.5));
                if ui
                    .selectable_label(
                        self.mcp_state.transport == McpTransportMode::Stdio,
                        "Stdio (recommended)",
                    )
                    .clicked()
                {
                    self.mcp_state.transport = McpTransportMode::Stdio;
                }
                if ui
                    .selectable_label(
                        self.mcp_state.transport == McpTransportMode::StreamableHttp,
                        "Streamable HTTP (POST /mcp)",
                    )
                    .clicked()
                {
                    self.mcp_state.transport = McpTransportMode::StreamableHttp;
                }
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Client format:").color(TEXT_MUTED).size(11.5));
                for preset in McpClientPreset::ALL {
                    if ui
                        .selectable_label(self.mcp_state.client == preset, preset.label())
                        .clicked()
                    {
                        self.mcp_state.client = preset;
                    }
                }
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(
                    &mut self.mcp_state.read_only,
                    "Read-only mode (allow status, models, split plans & telemetry; block worker spawn and GPU leases)",
                );
                ui.checkbox(
                    &mut self.mcp_state.include_auth_placeholder,
                    "Include RBAC Bearer auth (RUSTMESH_API_KEY)",
                );
            });

            let snippet = build_mcp_client_config(
                self.mcp_state.transport,
                self.mcp_state.client,
                &node_cmd_str,
                self.backend.base_url(),
                self.mcp_state.read_only,
                self.mcp_state.include_auth_placeholder || auth_enforced,
            );

            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Paste into {}:",
                        self.mcp_state.client.target_file_hint()
                    ))
                    .color(TEXT_MUTED)
                    .size(11.5),
                );
            });
            ui.add_space(4.0);
            Frame::new()
                .fill(BG_INSET)
                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.add(
                        egui::Label::new(
                            RichText::new(&snippet)
                                .monospace()
                                .color(TEXT_PRIMARY)
                                .size(11.5),
                        )
                        .selectable(true),
                    );
                });

            ui.add_space(8.0);
            let test_running = self.mcp_state.pending_test_rx.is_some();
            let can_test = !test_running
                && match self.mcp_state.transport {
                    McpTransportMode::Stdio => node_bin_opt.is_some(),
                    McpTransportMode::StreamableHttp => snap.online,
                };
            ui.horizontal_wrapped(|ui| {
                if ui.add(primary_button("Copy Config")).clicked() {
                    ui.ctx().copy_text(snippet.clone());
                    self.backend.record_local_action(
                        "Copy MCP Config",
                        "mcp-config-copy",
                        true,
                        &format!("Copied {} MCP snippet to clipboard", self.mcp_state.client.label()),
                    );
                }

                let test_lbl = if test_running {
                    "Testing MCP Handshake..."
                } else {
                    "Test MCP Handshake"
                };
                if ui
                    .add_enabled(can_test, egui::Button::new(test_lbl))
                    .on_hover_text(match self.mcp_state.transport {
                        McpTransportMode::Stdio => {
                            "Spawns the real rustmesh-node mcp-server binary and verifies JSON-RPC initialize + tools/list."
                        }
                        McpTransportMode::StreamableHttp => {
                            "Sends real JSON-RPC initialize + tools/list requests to POST /mcp on the connected Hub."
                        }
                    })
                    .on_disabled_hover_text(match self.mcp_state.transport {
                        McpTransportMode::Stdio => {
                            "Place rustmesh-node beside RustMesh Studio or on PATH to test the stdio server."
                        }
                        McpTransportMode::StreamableHttp => {
                            "Start or connect to the Hub daemon first to test Streamable HTTP POST /mcp."
                        }
                    })
                    .clicked()
                {
                    let (tx, rx) = mpsc::channel();
                    let ctx = ui.ctx().clone();
                    let transport = self.mcp_state.transport;
                    let hub_url = self.backend.base_url().to_string();
                    let api_key = self.backend.effective_api_key();
                    let read_only = self.mcp_state.read_only;
                    let bin_opt = node_bin_opt.clone();
                    std::thread::spawn(move || {
                        let outcome = match transport {
                            McpTransportMode::Stdio => match bin_opt {
                                Some(bin) => {
                                    run_live_stdio_mcp_handshake(bin, hub_url, api_key, read_only)
                                }
                                None => McpHandshakeOutcome {
                                    ok: false,
                                    transport_label: "Stdio".to_string(),
                                    protocol_version: String::new(),
                                    server_name: String::new(),
                                    server_version: String::new(),
                                    tool_count: 0,
                                    latency_ms: 0,
                                    detail: "rustmesh-node executable was not found.".to_string(),
                                },
                            },
                            McpTransportMode::StreamableHttp => {
                                run_live_http_mcp_handshake(hub_url, api_key, read_only)
                            }
                        };
                        let _ = tx.send(outcome);
                        ctx.request_repaint();
                    });
                    self.mcp_state.pending_test_rx = Some(rx);
                }
                if test_running {
                    ui.add(egui::Spinner::new().size(13.0));
                }
            });

            if let Some(ref outcome) = self.mcp_state.last_test {
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    badge(
                        ui,
                        if outcome.ok { "Verified" } else { "Failed" },
                        if outcome.ok { STATE_OK } else { STATE_ERR },
                    );
                    if !outcome.protocol_version.is_empty() {
                        badge(ui, &format!("MCP {}", outcome.protocol_version), ACCENT_CYAN);
                    }
                    if !outcome.server_name.is_empty() {
                        badge(
                            ui,
                            &format!("{} v{}", outcome.server_name, outcome.server_version),
                            TEXT_MUTED,
                        );
                    }
                    if outcome.tool_count > 0 {
                        badge(ui, &format!("{} tools", outcome.tool_count), STATE_OK);
                    }
                    badge(ui, &format!("{} ms", outcome.latency_ms), ACCENT_VIOLET);
                });
                ui.add_space(3.0);
                ui.label(
                    RichText::new(&outcome.detail)
                        .color(if outcome.ok { STATE_OK } else { STATE_ERR })
                        .size(11.5),
                );
            }
        });

        ui.add_space(10.0);

        glass_card(ui, |ui| {
            section_title(
                ui,
                "Exposed MCP Tool Capabilities",
                "MCP 2025-03-26 annotated tools available to connected coding agents",
            );
            egui::Grid::new("mcp_tools_capability_grid")
                .num_columns(3)
                .spacing([14.0, 6.0])
                .show(ui, |ui| {
                    for &(tool_name, desc, is_ro) in MCP_TOOLS_CATALOG {
                        let blocked = self.mcp_state.read_only && !is_ro;
                        ui.label(
                            RichText::new(tool_name)
                                .monospace()
                                .strong()
                                .color(if blocked { TEXT_DIM } else { TEXT_PRIMARY })
                                .size(11.5),
                        );
                        if blocked {
                            badge(ui, "Blocked (read-only)", TEXT_DIM);
                        } else if is_ro {
                            badge(ui, "Read-only", ACCENT_CYAN);
                        } else {
                            badge(ui, "Write / Lease", STATE_WARN);
                        }
                        ui.label(
                            RichText::new(desc)
                                .color(if blocked { TEXT_DIM } else { TEXT_MUTED })
                                .size(11.5),
                        );
                        ui.end_row();
                    }
                });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_config_generator_covers_all_presets_transports_read_only_and_rbac() {
        for preset in McpClientPreset::ALL {
            let stdio = build_mcp_client_config(
                McpTransportMode::Stdio,
                preset,
                "rustmesh-node",
                "http://127.0.0.1:11435",
                true,
                true,
            );
            assert!(stdio.contains("mcp-server"), "preset={preset:?}");
            assert!(stdio.contains("--read-only"), "preset={preset:?}");
            assert!(stdio.contains("RUSTMESH_API_KEY"), "preset={preset:?}");

            let http = build_mcp_client_config(
                McpTransportMode::StreamableHttp,
                preset,
                "rustmesh-node",
                "http://127.0.0.1:11435",
                true,
                true,
            );
            assert!(http.contains("/mcp?read_only=1"), "preset={preset:?}");
            assert!(http.contains("RUSTMESH_API_KEY"), "preset={preset:?}");
        }
    }
}
