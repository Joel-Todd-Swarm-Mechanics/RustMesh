//! Cross-OS pure-Rust operational commands replacing legacy OS-specific shell scripts:
//! - `export-cleanroom`: Deterministic Apache-2.0 public release exporter, leak audit, and Markdown link verifier
//! - `install`: Cross-platform binary installer & uninstaller (Windows user PATH / macOS `codesign` / Linux `~/.local/bin`)
//! - `build-usb-kit`: Cross-platform 3-OS portable USB compute-node kit packager
//! - `freetoken-stress`: High-concurrency FreeToken `q*` + OpenAI/SSE/Yield-shield gateway stress harness
//! - `mcp-server`: Pure-Rust stdio Model Context Protocol (MCP) server for cluster orchestration
//! - `verify-remote`: Zero-trust SSH clean-room verifier for Apple Silicon macOS (`M1`-`M5`) & Linux CUDA nodes

pub mod apple_silicon_stress;
pub mod cleanroom_export;
pub mod fixer_setup;
pub mod freetoken_stress;
pub mod freetoken_variations;
pub mod installer;
pub mod mcp_server;
pub mod remote_verify;
pub mod sbom;
pub mod sign_release;
pub mod telemetry_analyze;
pub mod usb_kit;

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde_json::Value;

pub fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

pub fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Minimal zero-dependency blocking loopback HTTP helper (`GET` / `POST`) for CLI subcommands.
pub fn loopback_http_json(
    method: &str,
    host_port: &str,
    path: &str,
    body: Option<&str>,
    timeout_ms: u64,
) -> Result<(u16, Value), String> {
    let clean_hp = host_port
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    let addr: SocketAddr = clean_hp
        .parse()
        .ok()
        .or_else(|| clean_hp.to_socket_addrs().ok().and_then(|mut it| it.next()))
        .ok_or_else(|| format!("Invalid host:port '{clean_hp}'"))?;
    let timeout = Duration::from_millis(timeout_ms.clamp(100, 120_000));
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("Connect {clean_hp} failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let payload = body.unwrap_or("");
    let req = if method == "POST" {
        format!(
            "POST {path} HTTP/1.1\r\nHost: {clean_hp}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("GET {path} HTTP/1.1\r\nHost: {clean_hp}\r\nConnection: close\r\n\r\n")
    };
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write failed: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("HTTP read failed: {e}"))?;
    let txt = String::from_utf8_lossy(&raw);
    let (hdr, resp_body) = txt
        .split_once("\r\n\r\n")
        .ok_or_else(|| "Malformed HTTP response".to_string())?;
    let status = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(500);
    let json_body = decode_http_body(hdr, resp_body);
    let parsed = serde_json::from_str::<Value>(&json_body)
        .unwrap_or_else(|_| serde_json::json!({ "raw": json_body }));
    Ok((status, parsed))
}

fn decode_http_body(headers: &str, body: &str) -> String {
    let is_chunked = headers.lines().any(|l| {
        let low = l.to_ascii_lowercase();
        low.starts_with("transfer-encoding:") && low.contains("chunked")
    });
    if !is_chunked {
        return body.trim().to_string();
    }
    let mut out = String::new();
    let mut rest = body;
    while let Some((len_line, after_len)) = rest.split_once("\r\n") {
        let hex_part = len_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
            break;
        };
        if chunk_len == 0 {
            break;
        }
        if after_len.len() < chunk_len {
            out.push_str(after_len);
            break;
        }
        out.push_str(&after_len[..chunk_len]);
        let rem = &after_len[chunk_len..];
        rest = rem.strip_prefix("\r\n").unwrap_or(rem);
    }
    out
}
