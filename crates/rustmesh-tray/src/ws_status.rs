//! Zero-bloat WebSocket tray telemetry stream parser, cross-OS launcher, and 1-click HTTP action helpers.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::{json, Value};

const DEFAULT_HUB_ADDR: &str = "127.0.0.1:11435";

/// Resolves the Hub `host:port` dynamically from `RUSTMESH_DAEMON_URL` or `RUSTMESH_BIND`,
/// rewriting `localhost:<port>` -> `127.0.0.1:<port>` and wildcard binds `0.0.0.0:<port>` ->
/// `127.0.0.1:<port>` and `[::]:<port>` -> `[::1]:<port>` so loopback clients connect cleanly.
pub(crate) fn parse_hub_addr_from_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let stripped = if lower.starts_with("http://") {
        &trimmed[7..]
    } else if lower.starts_with("https://") {
        &trimmed[8..]
    } else if lower.starts_with("ws://") {
        &trimmed[5..]
    } else if lower.starts_with("wss://") {
        &trimmed[6..]
    } else {
        trimmed
    };
    let host_port = stripped.split('/').next().unwrap_or("").trim();
    if let Some((host_part, port_part)) = host_port.rsplit_once(':') {
        if host_part.trim().eq_ignore_ascii_case("localhost") {
            let port: u16 = port_part.trim().parse().ok()?;
            if port == 0 {
                return None;
            }
            return Some(format!("127.0.0.1:{port}"));
        }
    }
    let sa = host_port.parse::<SocketAddr>().ok()?;
    if sa.port() == 0 {
        return None;
    }
    match sa {
        SocketAddr::V4(v4) if v4.ip().is_unspecified() => Some(format!("127.0.0.1:{}", v4.port())),
        SocketAddr::V6(v6) if v6.ip().is_unspecified() => Some(format!("[::1]:{}", v6.port())),
        other => Some(other.to_string()),
    }
}

pub(crate) fn resolve_hub_addr_from_env_pairs(pairs: &[(String, String)]) -> Option<String> {
    for key in ["RUSTMESH_DAEMON_URL", "RUSTMESH_BIND"] {
        if let Some((_, val)) = pairs.iter().find(|(k, _)| k == key) {
            if let Some(addr) = parse_hub_addr_from_str(val) {
                return Some(addr);
            }
        }
    }
    None
}

fn push_unique_candidate(out: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !out.contains(&candidate) {
        out.push(candidate);
    }
}

/// Pure cross-OS `rustmesh-hub.env` path resolver across executable sibling dir, Windows
/// `%LOCALAPPDATA%`, Linux `$XDG_CONFIG_HOME` / `$XDG_DATA_HOME` / `~/.local/share`, and
/// macOS `~/Library/Application Support/RustMesh`.
pub(crate) fn hub_env_file_candidates_from_env(
    exe_dir: Option<&Path>,
    local_app_data: Option<&str>,
    xdg_config_home: Option<&str>,
    xdg_data_home: Option<&str>,
    home_dir: Option<&str>,
) -> Vec<PathBuf> {
    let mut env_candidates = Vec::new();
    if let Some(dir) = exe_dir {
        if !dir.as_os_str().is_empty() {
            push_unique_candidate(&mut env_candidates, dir.join("rustmesh-hub.env"));
        }
    }
    if let Some(local) = local_app_data.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique_candidate(
            &mut env_candidates,
            PathBuf::from(local)
                .join("RustMesh")
                .join("bin")
                .join("rustmesh-hub.env"),
        );
    }
    if let Some(xcfg) = xdg_config_home.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique_candidate(
            &mut env_candidates,
            PathBuf::from(xcfg).join("rustmesh").join("rustmesh-hub.env"),
        );
    }
    if let Some(home) = home_dir.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique_candidate(
            &mut env_candidates,
            PathBuf::from(home)
                .join(".config")
                .join("rustmesh")
                .join("rustmesh-hub.env"),
        );
    }
    if let Some(xdata) = xdg_data_home.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique_candidate(
            &mut env_candidates,
            PathBuf::from(xdata)
                .join("rustmesh")
                .join("rustmesh-hub.env"),
        );
    }
    if let Some(home) = home_dir.map(str::trim).filter(|s| !s.is_empty()) {
        let home_pb = PathBuf::from(home);
        push_unique_candidate(
            &mut env_candidates,
            home_pb
                .join(".local")
                .join("share")
                .join("rustmesh")
                .join("rustmesh-hub.env"),
        );
        let mac_support = home_pb
            .join("Library")
            .join("Application Support")
            .join("RustMesh");
        push_unique_candidate(&mut env_candidates, mac_support.join("rustmesh-hub.env"));
        push_unique_candidate(
            &mut env_candidates,
            mac_support.join("bin").join("rustmesh-hub.env"),
        );
        push_unique_candidate(
            &mut env_candidates,
            mac_support.join("runtime").join("rustmesh-hub.env"),
        );
    }
    env_candidates
}

pub(crate) fn hub_env_file_candidates() -> Vec<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let local_app_data = std::env::var("LOCALAPPDATA").ok();
    let xdg_config_home = std::env::var("XDG_CONFIG_HOME").ok();
    let xdg_data_home = std::env::var("XDG_DATA_HOME").ok();
    let home_dir = std::env::var("HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("USERPROFILE").ok());
    hub_env_file_candidates_from_env(
        exe_dir.as_deref(),
        local_app_data.as_deref(),
        xdg_config_home.as_deref(),
        xdg_data_home.as_deref(),
        home_dir.as_deref(),
    )
}

pub(crate) fn configured_hub_addr() -> String {
    for key in ["RUSTMESH_DAEMON_URL", "RUSTMESH_BIND"] {
        if let Ok(val) = std::env::var(key) {
            if let Some(addr) = parse_hub_addr_from_str(&val) {
                return addr;
            }
        }
    }
    for ef in hub_env_file_candidates() {
        if let Ok(raw) = std::fs::read_to_string(&ef) {
            let pairs = crate::hidden_supervisor::parse_env_file_contents(&raw);
            if let Some(addr) = resolve_hub_addr_from_env_pairs(&pairs) {
                return addr;
            }
        }
    }
    DEFAULT_HUB_ADDR.to_string()
}

/// Distinct visual tray state driving the 4 dynamic Win32 ARGB `HICON` badges and `--json` status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrayVisualState {
    Online = 0,
    Yielded = 1,
    Alert = 2,
    Offline = 3,
}

impl TrayVisualState {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Online => "online",
            Self::Yielded => "yielded",
            Self::Alert => "alert",
            Self::Offline => "offline",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct TrayIconRenderKey {
    pub(crate) online: bool,
    pub(crate) yield_enabled: bool,
    pub(crate) open_notifications: u64,
    pub(crate) tooltip: String,
}

impl TrayIconRenderKey {
    pub(crate) const fn visual_state(&self) -> TrayVisualState {
        if !self.online {
            TrayVisualState::Offline
        } else if self.open_notifications > 0 {
            TrayVisualState::Alert
        } else if self.yield_enabled {
            TrayVisualState::Yielded
        } else {
            TrayVisualState::Online
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TrayActionFeedback {
    pub(crate) ok: bool,
    pub(crate) status_code: Option<u16>,
    pub(crate) title: String,
    pub(crate) message: String,
}

impl TrayActionFeedback {
    pub(crate) fn to_json_line(&self) -> String {
        json!({
            "ok": self.ok,
            "status_code": self.status_code,
            "title": self.title,
            "message": self.message,
        })
        .to_string()
    }

    pub(crate) fn format_cli_line(&self) -> String {
        let prefix = if self.ok { "OK" } else { "ERROR" };
        format!("[{prefix}] {}: {}", self.title, self.message)
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TrayStatusSummary {
    pub(crate) online: bool,
    pub(crate) version: String,
    pub(crate) pooled_free_gb: f64,
    pub(crate) healthy_peers: u64,
    pub(crate) yield_enabled: bool,
    pub(crate) open_notifications: u64,
}

impl TrayStatusSummary {
    pub(crate) fn format_tooltip(&self) -> String {
        if !self.online {
            return format!("RustMesh Hub: OFFLINE ({})", configured_hub_addr());
        }
        let mode = if self.yield_enabled {
            "YIELDED (Remote Peers)"
        } else {
            "Hybrid Pool"
        };
        if self.open_notifications > 0 {
            format!(
                "RustMesh v{} | {:.1} GB | {} Peer(s) | {} | {} Alert(s)",
                self.version,
                self.pooled_free_gb,
                self.healthy_peers,
                mode,
                self.open_notifications
            )
        } else {
            format!(
                "RustMesh v{} | {:.1} GB Free | {} Peer(s) | {}",
                self.version, self.pooled_free_gb, self.healthy_peers, mode
            )
        }
    }

    pub(crate) fn format_menu_header(&self) -> String {
        if !self.online {
            "RustMesh Hub: Offline".to_string()
        } else {
            let suffix = if self.healthy_peers == 1 { "" } else { "s" };
            format!(
                "RustMesh Hub: Online \u{00B7} {} Peer{suffix}",
                self.healthy_peers
            )
        }
    }

    pub(crate) fn render_key(&self) -> TrayIconRenderKey {
        TrayIconRenderKey {
            online: self.online,
            yield_enabled: self.yield_enabled,
            open_notifications: self.open_notifications,
            tooltip: self.format_tooltip(),
        }
    }

    pub(crate) fn to_json_line(&self) -> String {
        let key = self.render_key();
        json!({
            "online": self.online,
            "visual_state": key.visual_state().as_str(),
            "hub_addr": configured_hub_addr(),
            "version": self.version,
            "pooled_free_gb": self.pooled_free_gb,
            "healthy_peers": self.healthy_peers,
            "yield_enabled": self.yield_enabled,
            "open_notifications": self.open_notifications,
            "header": self.format_menu_header(),
            "tooltip": key.tooltip,
        })
        .to_string()
    }
}

pub(crate) fn parse_compute_state_value(v: &Value) -> TrayStatusSummary {
    let free_mib = v
        .get("total_pooled_healthy_vram_mib")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let peers = v
        .get("healthy_quic_peer_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let yield_on = v
        .pointer("/yield_local_gpu/enabled")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let version = v
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or(env!("CARGO_PKG_VERSION"))
        .to_string();
    let open_notifications = v
        .get("open_notification_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    TrayStatusSummary {
        online: v.get("ok").and_then(Value::as_bool).unwrap_or(true),
        version,
        pooled_free_gb: ((free_mib as f64 / 1024.0) * 10.0).round() / 10.0,
        healthy_peers: peers,
        yield_enabled: yield_on,
        open_notifications,
    }
}

#[cfg(test)]
pub(crate) fn parse_compute_state_body(http_raw: &str) -> TrayStatusSummary {
    let body = http_raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .or_else(|| http_raw.split_once("\n\n").map(|(_, b)| b))
        .unwrap_or(http_raw);
    let start = body.find('{').unwrap_or(0);
    let end = body.rfind('}').map(|i| i + 1).unwrap_or(body.len());
    if start >= end {
        return TrayStatusSummary::default();
    }
    let Ok(v) = serde_json::from_str::<Value>(&body[start..end]) else {
        return TrayStatusSummary::default();
    };
    parse_compute_state_value(&v)
}

pub(crate) fn parse_ws_tray_snapshot(json_text: &str) -> Option<TrayStatusSummary> {
    let v: Value = serde_json::from_str(json_text).ok()?;
    let cs = v.get("compute_state").unwrap_or(&v);
    Some(parse_compute_state_value(cs))
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum WsServerFrame {
    Text(String),
    Ping(Vec<u8>),
    Close,
    Other,
}

pub(crate) fn read_ws_server_frame<R: Read>(reader: &mut R) -> Option<WsServerFrame> {
    let mut hdr = [0u8; 2];
    reader.read_exact(&mut hdr).ok()?;
    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let len_byte = hdr[1] & 0x7F;
    let payload_len: usize = match len_byte {
        0..=125 => len_byte as usize,
        126 => {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext).ok()?;
            u16::from_be_bytes(ext) as usize
        }
        _ => {
            let mut ext = [0u8; 8];
            reader.read_exact(&mut ext).ok()?;
            usize::try_from(u64::from_be_bytes(ext)).ok()?
        }
    };
    if payload_len > 4 * 1024 * 1024 {
        return None;
    }
    let mut mask_key = [0u8; 4];
    if masked {
        reader.read_exact(&mut mask_key).ok()?;
    }
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        reader.read_exact(&mut payload).ok()?;
    }
    if masked {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mask_key[i % 4];
        }
    }
    match opcode {
        0x1 => Some(WsServerFrame::Text(
            String::from_utf8_lossy(&payload).into_owned(),
        )),
        0x8 => Some(WsServerFrame::Close),
        0x9 => Some(WsServerFrame::Ping(payload)),
        _ => Some(WsServerFrame::Other),
    }
}

fn fill_os_random_bytes(out: &mut [u8]) {
    #[cfg(target_os = "windows")]
    {
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut core::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let status = unsafe {
            BCryptGenRandom(
                core::ptr::null_mut(),
                out.as_mut_ptr(),
                out.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status == 0 {
            return;
        }
    }
    #[cfg(unix)]
    {
        if let Ok(mut urand) = std::fs::File::open("/dev/urandom") {
            if urand.read_exact(out).is_ok() {
                return;
            }
        }
    }
    // Fallback entropy mixer if OS CSPRNG is temporarily unavailable (never static).
    static NONCE_CTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = NONCE_CTR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let now_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut hasher = blake3::Hasher::new();
    hasher.update(&seq.to_le_bytes());
    hasher.update(&now_ns.to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    hasher.update(&(out.as_ptr() as usize).to_le_bytes());
    let digest = hasher.finalize();
    for (dst, src) in out.iter_mut().zip(digest.as_bytes().iter().cycle()) {
        *dst = *src;
    }
}

fn base64_encode_bytes(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub(crate) fn generate_random_ws_key() -> String {
    let mut nonce = [0u8; 16];
    fill_os_random_bytes(&mut nonce);
    base64_encode_bytes(&nonce)
}

pub(crate) fn generate_random_ws_mask() -> [u8; 4] {
    let mut mask = [0u8; 4];
    fill_os_random_bytes(&mut mask);
    mask
}

pub(crate) fn write_masked_ws_frame<W: Write>(writer: &mut W, opcode: u8, payload: &[u8]) -> bool {
    if payload.len() > 125 {
        return false;
    }
    let mask = generate_random_ws_mask();
    let mut frame = Vec::with_capacity(6 + payload.len());
    frame.push(0x80 | (opcode & 0x0F));
    frame.push(0x80 | (payload.len() as u8));
    frame.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        frame.push(b ^ mask[i % 4]);
    }
    writer.write_all(&frame).is_ok() && writer.flush().is_ok()
}

/// Strips `\r`, `\n`, and all control characters from an API key before interpolating into
/// HTTP `x-api-key` headers so CRLF header injection is structurally impossible.
pub(crate) fn sanitize_hub_api_key(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .filter(|&c| c != '\r' && c != '\n' && !c.is_control())
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

pub(crate) fn configured_hub_api_key() -> Option<String> {
    if let Ok(k) = std::env::var("RUSTMESH_API_KEY") {
        if let Some(clean) = sanitize_hub_api_key(&k) {
            return Some(clean);
        }
    }
    for ef in hub_env_file_candidates() {
        if let Ok(raw) = std::fs::read_to_string(&ef) {
            for (k, v) in crate::hidden_supervisor::parse_env_file_contents(&raw) {
                if k == "RUSTMESH_API_KEY" {
                    if let Some(clean) = sanitize_hub_api_key(&v) {
                        return Some(clean);
                    }
                }
            }
        }
    }
    None
}

pub(crate) fn open_tray_ws_stream() -> Option<TcpStream> {
    let hub_addr = configured_hub_addr();
    let addr: SocketAddr = hub_addr.parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(800)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let auth_line = configured_hub_api_key()
        .map(|k| format!("x-api-key: {k}\r\n"))
        .unwrap_or_default();
    let ws_key = generate_random_ws_key();
    let req = format!(
        "GET /v1/rustmesh/ws?scope=tray HTTP/1.1\r\n\
         Host: {hub_addr}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         {auth_line}\
         Sec-WebSocket-Key: {ws_key}\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut hdr_buf = Vec::with_capacity(512);
    let mut byte = [0u8; 1];
    while hdr_buf.len() < 4096 {
        stream.read_exact(&mut byte).ok()?;
        hdr_buf.push(byte[0]);
        if hdr_buf.ends_with(b"\r\n\r\n") {
            break;
        }
    }
    let header_txt = String::from_utf8_lossy(&hdr_buf);
    if !header_txt.starts_with("HTTP/1.1 101") {
        return None;
    }
    let _ = stream.set_read_timeout(Some(Duration::from_secs(25)));
    Some(stream)
}

pub(crate) fn fetch_hub_status_via_ws() -> TrayStatusSummary {
    let Some(mut stream) = open_tray_ws_stream() else {
        return TrayStatusSummary::default();
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let summary = loop {
        match read_ws_server_frame(&mut stream) {
            Some(WsServerFrame::Text(txt)) => {
                break parse_ws_tray_snapshot(&txt).unwrap_or_default();
            }
            Some(WsServerFrame::Ping(p)) => {
                let _ = write_masked_ws_frame(&mut stream, 0xA, &p);
            }
            _ => break TrayStatusSummary::default(),
        }
    };
    let _ = write_masked_ws_frame(&mut stream, 0x8, &[]);
    summary
}

fn emit_watch_line(summary: &TrayStatusSummary, json_output: bool) -> bool {
    let line = if json_output {
        summary.to_json_line()
    } else {
        summary.format_tooltip()
    };
    crate::hidden_supervisor::write_status_checked(&line)
}

/// Streams live WebSocket status updates from `/v1/rustmesh/ws?scope=tray` to stdout until Ctrl-C
/// or stdout pipe closure, automatically responding to server pings and reconnecting on Hub restarts.
pub(crate) fn watch_hub_status_stream(json_output: bool) -> i32 {
    let mut backoff_ms = 1_000u64;
    let mut last_key: Option<TrayIconRenderKey> = None;
    loop {
        if let Some(mut stream) = open_tray_ws_stream() {
            backoff_ms = 1_000;
            let mut consecutive_read_timeouts = 0u32;
            loop {
                match read_ws_server_frame(&mut stream) {
                    Some(WsServerFrame::Text(txt)) => {
                        consecutive_read_timeouts = 0;
                        if let Some(summary) = parse_ws_tray_snapshot(&txt) {
                            let next_key = summary.render_key();
                            if last_key.as_ref() != Some(&next_key) {
                                last_key = Some(next_key);
                                if !emit_watch_line(&summary, json_output) {
                                    return 0;
                                }
                            }
                        }
                    }
                    Some(WsServerFrame::Ping(p)) => {
                        consecutive_read_timeouts = 0;
                        if !write_masked_ws_frame(&mut stream, 0xA, &p) {
                            break;
                        }
                    }
                    Some(WsServerFrame::Other) => {
                        consecutive_read_timeouts = 0;
                    }
                    Some(WsServerFrame::Close) => break,
                    None => {
                        consecutive_read_timeouts = consecutive_read_timeouts.saturating_add(1);
                        if consecutive_read_timeouts > 2
                            || !write_masked_ws_frame(&mut stream, 0x9, &[])
                        {
                            break;
                        }
                    }
                }
            }
        }
        let offline = TrayStatusSummary::default();
        let offline_key = offline.render_key();
        if last_key.as_ref() != Some(&offline_key) {
            last_key = Some(offline_key);
            if !emit_watch_line(&offline, json_output) {
                return 0;
            }
        }
        std::thread::sleep(Duration::from_millis(backoff_ms));
        backoff_ms = (backoff_ms * 2).min(15_000);
    }
}

pub(crate) fn parse_http_status_and_message(
    raw_http: &str,
) -> (Option<u16>, Option<bool>, Option<String>) {
    let status_code = raw_http
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code_s| code_s.parse::<u16>().ok());
    let body = raw_http
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .or_else(|| raw_http.split_once("\n\n").map(|(_, b)| b))
        .unwrap_or("");
    if let (Some(start), Some(end_idx)) = (body.find('{'), body.rfind('}')) {
        if start <= end_idx {
            if let Ok(v) = serde_json::from_str::<Value>(&body[start..=end_idx]) {
                let json_ok = v.get("ok").and_then(Value::as_bool);
                let msg = v
                    .get("message")
                    .or_else(|| v.get("error"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                return (status_code, json_ok, msg);
            }
        }
    }
    (status_code, None, None)
}

pub(crate) fn interpret_tray_http_action(
    action_label: &str,
    ok_title: &str,
    default_ok_msg: &str,
    result: Result<(u16, String), String>,
) -> TrayActionFeedback {
    match result {
        Ok((code, raw)) => {
            let (_, json_ok, msg) = parse_http_status_and_message(&raw);
            if (200..300).contains(&code) && json_ok != Some(false) {
                TrayActionFeedback {
                    ok: true,
                    status_code: Some(code),
                    title: ok_title.to_string(),
                    message: msg.unwrap_or_else(|| default_ok_msg.to_string()),
                }
            } else if code == 401 || code == 403 {
                TrayActionFeedback {
                    ok: false,
                    status_code: Some(code),
                    title: "RustMesh: Authentication Required".to_string(),
                    message: format!(
                        "{action_label} denied (HTTP {code}). Configure RUSTMESH_API_KEY in rustmesh-hub.env."
                    ),
                }
            } else {
                TrayActionFeedback {
                    ok: false,
                    status_code: Some(code),
                    title: format!("RustMesh: {action_label} Failed"),
                    message: msg.unwrap_or_else(|| format!("Hub returned HTTP {code}.")),
                }
            }
        }
        Err(err) => TrayActionFeedback {
            ok: false,
            status_code: None,
            title: "RustMesh: Hub Unreachable".to_string(),
            message: err,
        },
    }
}

fn loopback_http_request(
    method: &str,
    path: &str,
    json_body: Option<&str>,
    read_timeout: Duration,
) -> Result<(u16, String), String> {
    let hub_addr = configured_hub_addr();
    let addr: SocketAddr = hub_addr
        .parse()
        .map_err(|_| format!("Invalid Hub address '{hub_addr}'."))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(1_200))
        .map_err(|_| format!("RustMesh Hub is offline at {hub_addr}."))?;
    let _ = stream.set_read_timeout(Some(read_timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    let auth_line = configured_hub_api_key()
        .map(|k| format!("x-api-key: {k}\r\n"))
        .unwrap_or_default();
    let body = json_body.unwrap_or("");
    let req = if body.is_empty() {
        format!("{method} {path} HTTP/1.1\r\nHost: {hub_addr}\r\n{auth_line}Connection: close\r\n\r\n")
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {hub_addr}\r\n{auth_line}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    };
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Failed sending {path} to Hub: {e}"))?;
    let mut buf = Vec::with_capacity(8192);
    if let Err(e) = stream.read_to_end(&mut buf) {
        if buf.is_empty() {
            return Err(format!(
                "Hub request {path} timed out or closed after {}s ({e}).",
                read_timeout.as_secs()
            ));
        }
    }
    let raw = String::from_utf8_lossy(&buf).to_string();
    let (code_opt, _, _) = parse_http_status_and_message(&raw);
    let code = code_opt.ok_or_else(|| format!("Malformed HTTP response from Hub on {path}."))?;
    Ok((code, raw))
}

pub(crate) fn set_yield_local_gpu(enable: bool, reason: &str) -> TrayActionFeedback {
    let body = json!({
        "enabled": enable,
        "reason": reason,
    })
    .to_string();
    let res = loopback_http_request(
        "POST",
        "/v1/rustmesh/yield",
        Some(&body),
        Duration::from_secs(6),
    );
    let (ok_title, ok_msg) = if enable {
        (
            "RustMesh: Local GPU Yielded",
            "Drained local workers; steering inference to remote peers.",
        )
    } else {
        (
            "RustMesh: Local GPU Resumed",
            "Local GPU restored to Hybrid Compute Pool.",
        )
    };
    interpret_tray_http_action("Yield Local GPU", ok_title, ok_msg, res)
}

pub(crate) fn toggle_yield_local_gpu(currently_enabled: bool) -> TrayActionFeedback {
    set_yield_local_gpu(!currently_enabled, "tray_1click_toggle")
}

pub(crate) fn toggle_yield_from_live_state() -> TrayActionFeedback {
    let st = fetch_hub_status_via_ws();
    if !st.online {
        return TrayActionFeedback {
            ok: false,
            status_code: None,
            title: "RustMesh: Hub Unreachable".to_string(),
            message: format!("RustMesh Hub is offline at {}.", configured_hub_addr()),
        };
    }
    toggle_yield_local_gpu(st.yield_enabled)
}

pub(crate) fn trigger_patrol_now() -> TrayActionFeedback {
    let res = loopback_http_request(
        "POST",
        "/v1/rustmesh/patrol/run",
        Some("{}"),
        Duration::from_secs(30),
    );
    interpret_tray_http_action(
        "Fleet Health Patrol",
        "RustMesh: Fleet Patrol Complete",
        "Completed proactive fleet health patrol cycle.",
        res,
    )
}

fn configure_studio_launch(cmd: &mut Command) {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
}

pub(crate) fn studio_executable_candidates_from_env(
    exe_dir: Option<&Path>,
    local_app_data: Option<&str>,
    user_profile: Option<&str>,
    xdg_data_home: Option<&str>,
    home_dir: Option<&str>,
    path_os: Option<&std::ffi::OsStr>,
) -> Vec<PathBuf> {
    let bin_names: &[&str] = if cfg!(target_os = "windows") {
        &["rustmesh-studio.exe", "RustMesh Studio.exe"]
    } else {
        &["rustmesh-studio", "RustMesh Studio"]
    };
    let macos_app_bin_names: &[&str] = &["rustmesh-studio", "RustMesh Studio"];
    let mut candidates = Vec::new();
    if let Some(dir) = exe_dir {
        if !dir.as_os_str().is_empty() {
            for name in bin_names {
                push_unique_candidate(&mut candidates, dir.join(name));
            }
        }
    }
    if let Some(local_app) = local_app_data.map(str::trim).filter(|s| !s.is_empty()) {
        let bin = PathBuf::from(local_app).join("RustMesh").join("bin");
        for name in bin_names {
            push_unique_candidate(&mut candidates, bin.join(name));
        }
    }
    if let Some(profile) = user_profile.map(str::trim).filter(|s| !s.is_empty()) {
        let desk = PathBuf::from(profile).join("Desktop");
        for name in bin_names {
            push_unique_candidate(&mut candidates, desk.join(name));
        }
    }
    if let Some(xdata) = xdg_data_home.map(str::trim).filter(|s| !s.is_empty()) {
        let bin = PathBuf::from(xdata).join("rustmesh").join("bin");
        for name in bin_names {
            push_unique_candidate(&mut candidates, bin.join(name));
        }
    }
    if let Some(home) = home_dir.map(str::trim).filter(|s| !s.is_empty()) {
        let home_pb = PathBuf::from(home);
        for sub in [
            home_pb.join(".local").join("bin"),
            home_pb.join(".local").join("share").join("rustmesh").join("bin"),
            home_pb.join(".cargo").join("bin"),
            home_pb
                .join("Library")
                .join("Application Support")
                .join("RustMesh")
                .join("bin"),
        ] {
            for name in bin_names {
                push_unique_candidate(&mut candidates, sub.join(name));
            }
        }
        let user_mac_app = home_pb
            .join("Applications")
            .join("RustMesh Studio.app")
            .join("Contents")
            .join("MacOS");
        for name in macos_app_bin_names {
            push_unique_candidate(&mut candidates, user_mac_app.join(name));
        }
    }
    let sys_mac_app = PathBuf::from("/Applications")
        .join("RustMesh Studio.app")
        .join("Contents")
        .join("MacOS");
    for name in macos_app_bin_names {
        push_unique_candidate(&mut candidates, sys_mac_app.join(name));
    }
    if let Some(paths) = path_os {
        for dir in std::env::split_paths(paths) {
            for name in bin_names {
                push_unique_candidate(&mut candidates, dir.join(name));
            }
        }
    }
    candidates
}

pub(crate) fn resolve_studio_executable() -> Option<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let local_app = std::env::var("LOCALAPPDATA").ok();
    let profile = std::env::var("USERPROFILE").ok();
    let xdata = std::env::var("XDG_DATA_HOME").ok();
    let home = std::env::var("HOME").ok();
    let path_os = std::env::var_os("PATH");
    studio_executable_candidates_from_env(
        exe_dir.as_deref(),
        local_app.as_deref(),
        profile.as_deref(),
        xdata.as_deref(),
        home.as_deref(),
        path_os.as_deref(),
    )
    .into_iter()
    .find(|p| p.is_file())
}

fn studio_launch_command(studio_exe: Option<&Path>) -> Result<Command, String> {
    let studio_exe = studio_exe.ok_or_else(|| {
        "RustMesh Studio is unavailable. Install or restore the native application beside the tray companion or in a configured application directory.".to_string()
    })?;
    let mut cmd = Command::new(studio_exe);
    configure_studio_launch(&mut cmd);
    Ok(cmd)
}

pub(crate) fn open_studio() -> Result<(), String> {
    let studio_exe = resolve_studio_executable();
    studio_launch_command(studio_exe.as_deref())?
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Could not launch RustMesh Studio. Check the native application installation and permissions. {error}"))
}

#[cfg(test)]
mod tests {
    use super::{sanitize_hub_api_key, studio_launch_command};

    #[test]
    fn studio_launch_requires_and_preserves_native_executable() {
        let error = studio_launch_command(None).expect_err("a native application is required");
        assert!(error.contains("RustMesh Studio is unavailable"));
        let native = std::env::current_exe().expect("native test executable");
        let cmd = studio_launch_command(Some(&native)).expect("native launch command");
        assert_eq!(cmd.get_program(), native.as_os_str());
        assert_eq!(cmd.get_args().count(), 0);
    }

    #[test]
    fn sanitize_hub_api_key_strips_crlf_and_control_chars() {
        assert_eq!(
            sanitize_hub_api_key("  rmk_live_key_123  "),
            Some("rmk_live_key_123".to_string())
        );
        let injected = sanitize_hub_api_key("rmk_live_abc\r\nX-Injected: evil\n\0\x1f")
            .expect("sanitized key should remain non-empty");
        assert!(!injected.contains('\r'));
        assert!(!injected.contains('\n'));
        assert!(!injected.chars().any(char::is_control));
        assert_eq!(injected, "rmk_live_abcX-Injected: evil");

        assert_eq!(sanitize_hub_api_key("\r\n\t \0\x07"), None);
        assert_eq!(sanitize_hub_api_key(""), None);
    }
}
