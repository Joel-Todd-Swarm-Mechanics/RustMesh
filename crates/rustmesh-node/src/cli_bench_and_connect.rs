//! Bottleneck audit, inventory, bench, repo-audit, LAN beacon discovery, shard pull, and agent connect CLI subcommands.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rustmesh_net::{
    compute_file_blake3, listen_for_lan_beacons, now_epoch_s, MeshJoinTicket, MeshQuicPeerClient,
};
use serde_json::json;

use crate::cleanroom;
use crate::engine_cli::{parse_flag_str, parse_flag_u64, parse_flag_u8};
use crate::hardening::apply_endpoint_hardening;
use crate::inventory::{build_local_bottleneck_audit, collect_endpoint_system_inventory};
use crate::local_engines::node_data_dir;
use crate::probe::probe_local_hardware;
use crate::read_ticket_from_file;

pub(crate) async fn dispatch_bench_and_mesh_subcommand(
    cmd: &str,
    args: &[String],
) -> Result<bool, Box<dyn std::error::Error>> {
    match cmd {

        "audit" => {
            let cap = parse_flag_u8(args, "--max-vram-pct")
                .or_else(|| parse_flag_u8(args, "--vram-cap-pct"))
                .unwrap_or(85);
            let want_json = args.iter().any(|a| a == "--json");
            let hw = tokio::task::spawn_blocking(move || probe_local_hardware(cap))
        .await
        .map_err(|e| format!("hardware probe task error: {e}"))?;
            let report = build_local_bottleneck_audit(&hw);
            if want_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "=== RUSTMESH HARDWARE & NETWORK BOTTLENECK AUDIT ({} | {}) ===",
                    hw.hostname, hw.gpu_model
                );
                println!(
                    "  Efficiency Score : {}/100 | Usable VRAM: {} / {} MiB | PCIe: {} | Power: {}",
                    report["efficiency_score"],
                    hw.usable_vram_mib,
                    hw.total_vram_or_uma_mib,
                    report["pcie_link"].as_str().unwrap_or("n/a"),
                    report["power_limit"].as_str().unwrap_or("n/a")
                );
                if let Some(arr) = report["findings"].as_array() {
                    for f in arr {
                        println!(
                            "  [{}] {}: {}",
                            f["severity"].as_str().unwrap_or("INFO"),
                            f["category"].as_str().unwrap_or("sys").to_uppercase(),
                            f["title"].as_str().unwrap_or("")
                        );
                        let act = f["action"].as_str().unwrap_or("");
                        if !act.is_empty() && act != "None needed." {
                            println!("      -> Push Max: {act}");
                        }
                    }
                }
            }
        }
        "inventory" => {
            let models_dir = node_data_dir().join("models");
            let inv = collect_endpoint_system_inventory(&models_dir);
            println!("{}", serde_json::to_string_pretty(&inv)?);
        }
        "harden" | "harden-endpoint" => {
            let check_only = args
                .iter()
                .any(|a| a == "--check" || a == "--check-only" || a == "--dry-run");
            let summary = apply_endpoint_hardening(check_only);
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "os": std::env::consts::OS,
                    "check_only": check_only,
                    "summary": summary,
                }))?
            );
        }
        "eval-fixer" => {
            let tier_raw = parse_flag_str(args, "--tier").unwrap_or_else(|| "fast_60".to_string());
            let tier = rustmesh_core::FixerEvalTier::from_str_lossy(&tier_raw);
            let trials = parse_flag_u64(args, "--trials")
                .map(|v| v.clamp(1, 3) as usize)
                .unwrap_or_else(|| tier.default_trials());
            let daemon = parse_flag_str(args, "--daemon")
                .unwrap_or_else(|| "127.0.0.1:11435".to_string());
            let host_port = daemon
                .trim()
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .split('/')
                .next()
                .unwrap_or("127.0.0.1:11435");
            let body_str = json!({
                "tier": tier.as_str(),
                "trials": trials,
                "allow_dry_run_when_off": true,
            })
            .to_string();
            let req_bytes = format!(
                "POST /v1/rustmesh/operator/advisor/prove HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
                body_str.len()
            );
            let mut stream = tokio::net::TcpStream::connect(host_port).await?;
            tokio::io::AsyncWriteExt::write_all(&mut stream, req_bytes.as_bytes()).await?;
            let mut raw = Vec::new();
            tokio::io::AsyncReadExt::read_to_end(&mut stream, &mut raw).await?;
            let txt = String::from_utf8_lossy(&raw);
            let json_body = txt
                .split_once("\r\n\r\n")
                .map(|(_, b)| b)
                .unwrap_or(&txt)
                .trim();
            let val: serde_json::Value = serde_json::from_str(json_body)
                .unwrap_or_else(|_| json!({ "ok": false, "raw": json_body }));
            println!("{}", serde_json::to_string_pretty(&val)?);
            if !val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
                std::process::exit(1);
            }
        }
        "bench" => {
            let concurrency = parse_flag_u64(args, "--concurrency").unwrap_or(100).clamp(1, 500) as usize;
            let daemon = parse_flag_str(args, "--daemon")
                .unwrap_or_else(|| "127.0.0.1:11435".to_string());
            let model = parse_flag_str(args, "--model").unwrap_or_else(|| "rustmesh-auto".to_string());
            let stream = args.iter().any(|a| a == "--stream");
            let livez_only = args.iter().any(|a| a == "--control-plane");
            let host_port = daemon
                .trim()
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .split('/')
                .next()
                .unwrap_or("127.0.0.1:11435")
                .to_string();
            // Capture baseline stall count before the burst so long-lived daemons are graded on
            // stalls incurred *during* this benchmark window rather than historical boot-lifetime noise.
            let mut stalls_before = 0u64;
            if let Ok(mut s) = tokio::net::TcpStream::connect(&host_port).await {
                let req = format!("GET /livez HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
                if tokio::io::AsyncWriteExt::write_all(&mut s, req.as_bytes()).await.is_ok() {
                    let mut buf = Vec::new();
                    let _ = tokio::io::AsyncReadExt::read_to_end(&mut s, &mut buf).await;
                    let txt = String::from_utf8_lossy(&buf);
                    if let Some((_, body)) = txt.split_once("\r\n\r\n") {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(body.trim()) {
                            stalls_before = v
                                .get("event_loop_stalls_over_50ms")
                                .and_then(|n| n.as_u64())
                                .unwrap_or(0);
                        }
                    }
                }
            }
            let t0 = Instant::now();
            let mut tasks = Vec::with_capacity(concurrency);
            for i in 0..concurrency {
                let hp = host_port.clone();
                let mdl = model.clone();
                tasks.push(tokio::spawn(async move {
                    let s0 = Instant::now();
                    let req = if livez_only {
                        format!("GET /livez HTTP/1.1\r\nHost: {hp}\r\nConnection: close\r\n\r\n")
                    } else {
                        let prio = match i % 3 {
                            0 => "tier0_realtime",
                            1 => "tier1_foreground_project",
                            _ => "tier2_background_batch",
                        };
                        let payload = json!({
                            "model": mdl,
                            "stream": stream,
                            "max_tokens": 8,
                            "prompt_cache_key": format!("bench-slot-{}", i % 4),
                            "messages": [{"role": "user", "content": format!("Reply OK ({i})")}]
                        })
                        .to_string();
                        format!(
                            "POST /v1/chat/completions HTTP/1.1\r\nHost: {hp}\r\nContent-Type: application/json\r\nx-rustmesh-priority: {prio}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                            payload.len()
                        )
                    };
                    let mut stream_io = match tokio::net::TcpStream::connect(&hp).await {
                        Ok(s) => s,
                        Err(_) => return (0u16, s0.elapsed().as_millis() as u64),
                    };
                    if tokio::io::AsyncWriteExt::write_all(&mut stream_io, req.as_bytes()).await.is_err() {
                        return (0u16, s0.elapsed().as_millis() as u64);
                    }
                    let mut buf = Vec::new();
                    let _ = tokio::io::AsyncReadExt::read_to_end(&mut stream_io, &mut buf).await;
                    let head = String::from_utf8_lossy(&buf[..buf.len().min(64)]);
                    let status = head
                        .split_whitespace()
                        .nth(1)
                        .and_then(|s| s.parse::<u16>().ok())
                        .unwrap_or(0);
                    (status, s0.elapsed().as_millis() as u64)
                }));
            }
            let mut latencies = Vec::with_capacity(concurrency);
            let mut ok_200 = 0usize;
            let mut rate_429 = 0usize;
            let mut failed = 0usize;
            for t in tasks {
                if let Ok((st_code, ms)) = t.await {
                    latencies.push(ms);
                    match st_code {
                        200 => ok_200 += 1,
                        429 => rate_429 += 1,
                        _ => failed += 1,
                    }
                } else {
                    failed += 1;
                }
            }
            latencies.sort_unstable();
            let pct_at = |p: usize| -> u64 {
                if latencies.is_empty() {
                    0
                } else {
                    latencies[((latencies.len().saturating_sub(1)) * p) / 100]
                }
            };
            let wall_ms = t0.elapsed().as_millis().max(1) as u64;
            let rps = ((concurrency as f64 / (wall_ms as f64 / 1000.0)) * 10.0).round() / 10.0;
            // Query /livez after burst to report daemon event-loop health
            let mut livez_json = json!({});
            if let Ok(mut s) = tokio::net::TcpStream::connect(&host_port).await {
                let req = format!("GET /livez HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
                if tokio::io::AsyncWriteExt::write_all(&mut s, req.as_bytes()).await.is_ok() {
                    let mut buf = Vec::new();
                    let _ = tokio::io::AsyncReadExt::read_to_end(&mut s, &mut buf).await;
                    let txt = String::from_utf8_lossy(&buf);
                    if let Some((_, body)) = txt.split_once("\r\n\r\n") {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(body.trim()) {
                            livez_json = v;
                        }
                    }
                }
            }
            let stalls_after = livez_json
                .get("event_loop_stalls_over_50ms")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let stalls_during_burst = stalls_after.saturating_sub(stalls_before);
            let gate_passed =
                failed == 0 && stalls_during_burst == 0 && (ok_200 + rate_429) == concurrency;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": gate_passed,
                    "gate_passed": gate_passed,
                    "mode": if livez_only { "control_plane_livez" } else if stream { "sse_chat_streams" } else { "http_chat_completions" },
                    "concurrency": concurrency,
                    "succeeded_200": ok_200,
                    "rate_limited_429": rate_429,
                    "failed": failed,
                    "wall_ms": wall_ms,
                    "req_per_sec": rps,
                    "p50_ms": pct_at(50),
                    "p95_ms": pct_at(95),
                    "p99_ms": pct_at(99),
                    "event_loop_stalls_during_burst": stalls_during_burst,
                    "daemon_livez": livez_json,
                }))?
            );
            if !gate_passed {
                std::process::exit(1);
            }
        }
        "repo-audit" | "cleanroom-audit" => {
            let root = parse_flag_str(args, "--root")
                .or_else(|| {
                    args.iter()
                        .skip(1)
                        .find(|a| !a.starts_with('-'))
                        .cloned()
                })
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            if !root.is_dir() {
                eprintln!(
                    "repo-audit error: target root '{}' does not exist or is not a directory.",
                    root.display()
                );
                std::process::exit(2);
            }
            let report = cleanroom::run_cleanroom_repo_audit(&root);
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report["passed"].as_bool().unwrap_or(false) {
                std::process::exit(2);
            }
        }
        "discover" => {
            let secs = parse_flag_u64(args, "--timeout-secs").unwrap_or(4).clamp(1, 30);
            let found = listen_for_lan_beacons(Duration::from_secs(secs)).await;
            let list: Vec<_> = found
                .into_iter()
                .map(|(src, b)| {
                    json!({
                        "hub_ip": src.ip().to_string(),
                        "hub_quic_addr": format!("{}:{}", src.ip(), b.hub_quic_port),
                        "cluster_id": b.cluster_id,
                        "hub_node_id": b.hub_node_id,
                        "hub_cert_sha256_hex": b.hub_cert_sha256_hex,
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "discovered_hubs": list,
                }))?
            );
        }
        "hash" => {
            if args.len() < 2 {
                return Err("Usage: rustmesh-node hash <path-to-gguf>".into());
            }
            let digest = compute_file_blake3(Path::new(&args[1]))?;
            println!("{}", serde_json::to_string_pretty(&digest)?);
        }
        "pull-shard" => {
            let (ticket_str, positional_offset) =
                if let Some(tf) = parse_flag_str(args, "--ticket-file") {
                    (read_ticket_from_file(Path::new(&tf))?, 3usize)
                } else if args.len() >= 4 && args[1].starts_with("rustmesh1:") {
                    (args[1].clone(), 2usize)
                } else {
                    return Err(
                        "Usage: rustmesh-node pull-shard <rustmesh1:ticket | --ticket-file path> <file-name> <dest-path>"
                            .into(),
                    );
                };
            if args.len() < positional_offset + 2 {
                return Err(
                    "Usage: rustmesh-node pull-shard <ticket | --ticket-file path> <file-name> <dest-path>"
                        .into(),
                );
            }
            let file_name = &args[positional_offset];
            let dest_path = Path::new(&args[positional_offset + 1]);
            let ticket = MeshJoinTicket::decode_and_verify(&ticket_str, now_epoch_s())?;
            let client = MeshQuicPeerClient::connect_with_ticket(&ticket).await?;
            let digest = client.pull_shard_verified(file_name, dest_path).await?;
            client.close();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "verified_blake3": true,
                    "dest_path": dest_path.display().to_string(),
                    "digest": digest,
                }))?
            );
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn is_supported_connect_tool(tool_id: &str) -> bool {
    matches!(
        tool_id.trim().to_ascii_lowercase().as_str(),
        "codex" | "opencode" | "cursor"
    )
}

fn select_connect_recipes(
    base_url: &str,
    model: &str,
    target: &str,
) -> Result<Vec<rustmesh_core::AgentConnectRecipe>, String> {
    let supported: Vec<_> = rustmesh_core::build_agent_connect_recipes(base_url, model)
        .into_iter()
        .filter(|r| is_supported_connect_tool(&r.tool_id))
        .collect();
    let selected: Vec<_> = if target == "all" {
        supported
    } else {
        supported
            .into_iter()
            .filter(|r| r.tool_id.eq_ignore_ascii_case(target))
            .collect()
    };
    if selected.is_empty() {
        return Err(format!(
            "Unknown tool '{target}'. Supported tools: codex, opencode, cursor, all."
        ));
    }
    Ok(selected)
}

fn connect_config_dest_path(home: &Path, tool_id: &str) -> Option<PathBuf> {
    match tool_id {
        "opencode" => Some(home.join(".config").join("opencode").join("opencode.json")),
        "codex" => Some(home.join(".codex").join("config.rustmesh.toml")),
        _ => None,
    }
}

pub(crate) async fn run_agent_connect_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let target = parse_flag_str(args, "--client")
        .or_else(|| parse_flag_str(args, "--tool"))
        .or_else(|| args.first().filter(|a| !a.starts_with("--")).cloned())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "all".to_string());
    let base_url = parse_flag_str(args, "--url")
        .unwrap_or_else(|| "http://127.0.0.1:11435".to_string());
    let model = parse_flag_str(args, "--model")
        .unwrap_or_else(|| "rustmesh-auto".to_string());
    let do_check = args.iter().any(|a| a == "--check");
    let do_write = args.iter().any(|a| a == "--write");
    let as_json = args.iter().any(|a| a == "--json");

    let selected = select_connect_recipes(&base_url, &model, &target)?;

    let gateway_live = if do_check {
        probe_local_gateway_healthz(&base_url).await
    } else {
        false
    };

    let mut written_paths: Vec<String> = Vec::new();
    if do_write {
        if target == "all" {
            return Err(
                "Refusing silent bulk --write across all tools. Pass an explicit tool name (e.g. `rustmesh-node connect codex --write` or `opencode --write`).".into(),
            );
        }
        let home = std::env::var("USERPROFILE")
            .or_else(|_| std::env::var("HOME"))
            .map(PathBuf::from)
            .map_err(|_| "Could not determine user home directory for --write")?;
        for r in &selected {
            let Some(dest) = connect_config_dest_path(&home, r.tool_id.as_str()) else {
                continue;
            };
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)?;
            }
            if dest.exists() {
                let bak = dest.with_extension("bak");
                let _ = std::fs::copy(&dest, &bak);
            }
            std::fs::write(&dest, &r.config_snippet)?;
            written_paths.push(dest.display().to_string());
        }
    }

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": true,
                "gateway_base_url": base_url,
                "gateway_live_checked": do_check,
                "gateway_live": gateway_live,
                "written_files": written_paths,
                "recipes": selected,
            }))?
        );
        return Ok(());
    }

    println!("=== RustMesh Local Coding Agent Connector ===");
    println!("Gateway : {base_url}  (Default model: {model})");
    if do_check {
        println!(
            "Health  : {}",
            if gateway_live {
                "ONLINE (/healthz 200 OK)"
            } else {
                "OFFLINE (start rustmesh-daemon on 127.0.0.1:11435 first)"
            }
        );
    }
    for r in &selected {
        println!("\n[{}]: {}", r.display_name, r.protocol);
        println!("  Endpoint : {}", r.endpoint_url);
        println!("  Config   : {}", r.config_file_hint);
        println!("  QuickRun : {}", r.quick_run_command);
        println!("  Snippet  :\n{}", r.config_snippet);
    }
    if !written_paths.is_empty() {
        println!("\n[WRITTEN] Updated explicit config files (backup saved as .bak):");
        for p in &written_paths {
            println!("  - {p}");
        }
    }
    Ok(())
}

async fn probe_local_gateway_healthz(base_url: &str) -> bool {
    let stripped = base_url
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let host_port = stripped.split('/').next().unwrap_or("127.0.0.1:11435");
    let Ok(Ok(mut stream)) =
        tokio::time::timeout(Duration::from_millis(800), tokio::net::TcpStream::connect(host_port))
            .await
    else {
        return false;
    };
    let req = format!("GET /healthz HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    if tokio::io::AsyncWriteExt::write_all(&mut stream, req.as_bytes())
        .await
        .is_err()
    {
        return false;
    }
    let mut buf = [0u8; 256];
    match tokio::time::timeout(
        Duration::from_millis(800),
        tokio::io::AsyncReadExt::read(&mut stream, &mut buf),
    )
    .await
    {
        Ok(Ok(n)) if n > 0 => String::from_utf8_lossy(&buf[..n]).contains("200 OK"),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connect_cli_supports_only_codex_opencode_and_cursor() {
        let all = select_connect_recipes("http://127.0.0.1:11435", "rustmesh-auto", "all")
            .expect("all supported connect recipes");
        let ids: Vec<&str> = all.iter().map(|r| r.tool_id.as_str()).collect();
        assert!(ids.contains(&"codex"));
        assert!(ids.contains(&"opencode"));
        assert!(ids.contains(&"cursor"));
        assert!(ids.iter().all(|id| is_supported_connect_tool(id)));

        let err = select_connect_recipes("http://127.0.0.1:11435", "rustmesh-auto", "unsupported-tool")
            .expect_err("unsupported tool must fail");
        assert!(err.contains("Supported tools: codex, opencode, cursor, all."));

        let fake_home = PathBuf::from("mock-home");
        assert!(connect_config_dest_path(&fake_home, "codex").is_some());
        assert!(connect_config_dest_path(&fake_home, "opencode").is_some());
        assert!(connect_config_dest_path(&fake_home, "cursor").is_none());
        assert!(connect_config_dest_path(&fake_home, "unsupported-tool").is_none());
    }
}
