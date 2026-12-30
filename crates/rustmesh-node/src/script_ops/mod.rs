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
pub mod horizon_kv_cli;
pub mod installer;
pub mod macos_bundle;
pub mod mcp_server;
pub mod remote_verify;
pub mod sbom;
pub mod sign_release;
pub mod soak_runner;
pub mod telemetry_analyze;
pub mod usb_kit;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::{Mutex, OnceLock};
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

fn keepalive_pool() -> &'static Mutex<HashMap<SocketAddr, Vec<TcpStream>>> {
    static POOL: OnceLock<Mutex<HashMap<SocketAddr, Vec<TcpStream>>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

fn checkout_pooled_stream(addr: SocketAddr) -> Option<TcpStream> {
    keepalive_pool()
        .lock()
        .ok()
        .and_then(|mut map| map.get_mut(&addr).and_then(Vec::pop))
}

fn return_pooled_stream(addr: SocketAddr, stream: TcpStream) {
    if let Ok(mut map) = keepalive_pool().lock() {
        let entry = map.entry(addr).or_default();
        if entry.len() < 32 {
            entry.push(stream);
        }
    }
}

fn connect_with_ephemeral_retry(addr: SocketAddr, timeout: Duration) -> Result<TcpStream, String> {
    for attempt in 0..3u32 {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => {
                let _ = s.set_nodelay(true);
                return Ok(s);
            }
            Err(e) if e.kind() == ErrorKind::AddrInUse && attempt < 2 => {
                std::thread::sleep(Duration::from_millis(150 * u64::from(attempt + 1)));
            }
            Err(e) => return Err(format!("Connect {addr} failed: {e}")),
        }
    }
    Err(format!("Connect {addr} failed after retries"))
}

fn execute_http_once(
    stream: TcpStream,
    req_bytes: &[u8],
    timeout: Duration,
) -> Result<(u16, String, Option<TcpStream>), String> {
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let mut writer = stream;
    writer
        .write_all(req_bytes)
        .map_err(|e| format!("HTTP write failed: {e}"))?;

    let mut reader = BufReader::new(writer);
    let mut header_lines: Vec<String> = Vec::new();
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("HTTP header read failed: {e}"))?;
        if n == 0 {
            return Err("EOF reading HTTP response headers".to_string());
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        header_lines.push(trimmed.to_string());
        if header_lines.len() > 256 {
            return Err("Too many HTTP response headers".to_string());
        }
    }

    let status = header_lines
        .first()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(500);

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut server_closed = false;
    for h in header_lines.iter().skip(1) {
        if let Some((k, v)) = h.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim().to_ascii_lowercase();
            if kl == "content-length" {
                content_length = vl.parse::<usize>().ok();
            } else if kl == "transfer-encoding" && vl.contains("chunked") {
                is_chunked = true;
            } else if kl == "connection" && vl.contains("close") {
                server_closed = true;
            }
        }
    }

    let (body_bytes, reusable) = if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("HTTP body read failed: {e}"))?;
        (buf, !server_closed)
    } else if is_chunked {
        let mut out = Vec::new();
        loop {
            let mut sz_line = String::new();
            let n = reader
                .read_line(&mut sz_line)
                .map_err(|e| format!("HTTP chunk size read failed: {e}"))?;
            if n == 0 {
                return Err("EOF inside chunked HTTP body".to_string());
            }
            let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
            let chunk_len = usize::from_str_radix(hex, 16)
                .map_err(|_| format!("Malformed HTTP chunk length '{hex}'"))?;
            if chunk_len == 0 {
                // Consume trailing headers/CRLF terminating the chunked body.
                loop {
                    let mut trail = String::new();
                    let tn = reader.read_line(&mut trail).unwrap_or(0);
                    if tn == 0 || trail.trim().is_empty() {
                        break;
                    }
                }
                break;
            }
            let start = out.len();
            out.resize(start + chunk_len, 0);
            reader
                .read_exact(&mut out[start..start + chunk_len])
                .map_err(|e| format!("HTTP chunk payload read failed: {e}"))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
        (out, !server_closed)
    } else {
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .map_err(|e| format!("HTTP read_to_end failed: {e}"))?;
        (buf, false)
    };

    let body_txt = String::from_utf8_lossy(&body_bytes).trim().to_string();
    let keep = if reusable && reader.buffer().is_empty() {
        Some(reader.into_inner())
    } else {
        None
    };
    Ok((status, body_txt, keep))
}

/// Zero-dependency blocking loopback HTTP/1.1 helper (`GET` / `POST`) with persistent
/// keep-alive connection pooling to eliminate Windows `TIME_WAIT` ephemeral port churn.
pub fn loopback_http_json(
    method: &str,
    host_port: &str,
    path: &str,
    body: Option<&str>,
    timeout_ms: u64,
) -> Result<(u16, Value), String> {
    loopback_http_json_with_token(method, host_port, path, body, timeout_ms, None)
}

/// Zero-dependency blocking loopback HTTP/1.1 helper (`GET` / `POST`) with optional
/// `Authorization: Bearer` RBAC token forwarding and keep-alive connection pooling.
pub fn loopback_http_json_with_token(
    method: &str,
    host_port: &str,
    path: &str,
    body: Option<&str>,
    timeout_ms: u64,
    bearer_token: Option<&str>,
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
    let timeout = Duration::from_millis(timeout_ms.clamp(100, 300_000));

    let auth_header = bearer_token
        .map(str::trim)
        .filter(|t| !t.is_empty() && !t.contains('\r') && !t.contains('\n'))
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();

    let payload = body.unwrap_or("");
    let req = if method == "POST" {
        format!(
            "POST {path} HTTP/1.1\r\nHost: {clean_hp}\r\n{auth_header}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!(
            "GET {path} HTTP/1.1\r\nHost: {clean_hp}\r\n{auth_header}Connection: keep-alive\r\n\r\n"
        )
    };

    // Fast path: reuse an idle keep-alive socket; seamlessly reconnect once if the server closed it.
    if let Some(pooled) = checkout_pooled_stream(addr) {
        if let Ok((status, json_body, keep)) = execute_http_once(pooled, req.as_bytes(), timeout) {
            if let Some(s) = keep {
                return_pooled_stream(addr, s);
            }
            let parsed = serde_json::from_str::<Value>(&json_body)
                .unwrap_or_else(|_| serde_json::json!({ "raw": json_body }));
            return Ok((status, parsed));
        }
    }

    let fresh = connect_with_ephemeral_retry(addr, timeout)?;
    let (status, json_body, keep) = execute_http_once(fresh, req.as_bytes(), timeout)?;
    if let Some(s) = keep {
        return_pooled_stream(addr, s);
    }
    let parsed = serde_json::from_str::<Value>(&json_body)
        .unwrap_or_else(|_| serde_json::json!({ "raw": json_body }));
    Ok((status, parsed))
}

pub(super) fn decode_http_body(headers: &str, body: &str) -> String {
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
