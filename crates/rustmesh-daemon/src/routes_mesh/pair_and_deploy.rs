use crate::*;

#[derive(Debug, Clone)]
struct PairCodeEntry {
    ticket_file: String,
    os_hint: String,
    hub_http_base: String,
    max_vram_pct: u8,
    start_rpc: bool,
    auto_openai: bool,
    install_autostart: bool,
    expires_at_epoch_s: u64,
}

/// Returns the canonical writable `<install_dir>/releases` directory on the Hub where Tier B
/// cross-OS native remote builds pull compiled `rustmesh-{node,tray,daemon}-{os}-{arch}` binaries
/// so subsequent 1-click deploys (Tier A), `/join/{code}.sh`, and QUIC `fleet/update` serve them in ~3s.
pub(crate) fn canonical_hub_releases_write_dir() -> PathBuf {
    if let Ok(extra) = std::env::var("RUSTMESH_OTA_RELEASE_DIR") {
        let t = extra.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    if let Ok(inst) = std::env::var("RUSTMESH_INSTALL_DIR") {
        let t = inst.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join("releases");
        }
    }
    let rt = crate::runtime_dir_path();
    if let Some(parent) = rt.parent().filter(|p| !p.as_os_str().is_empty()) {
        return parent.join("releases");
    }
    rt.join("releases")
}

pub(crate) fn resolve_hub_cached_release_binary_in_dirs(
    os: &str,
    arch: &str,
    component: &str,
    dirs: &[PathBuf],
) -> Option<PathBuf> {
    if !matches!(os, "macos" | "linux" | "windows")
        || !matches!(arch, "aarch64" | "x86_64")
        || !matches!(
            component,
            "rustmesh-node" | "rustmesh-tray" | "rustmesh-daemon"
        )
    {
        return None;
    }
    let ext = if os == "windows" { ".exe" } else { "" };
    let file_name = format!("{component}-{os}-{arch}{ext}");
    let universal_name = (os == "macos").then(|| format!("{component}-macos-universal"));

    for dir in dirs {
        let exact = dir.join(&file_name);
        if exact.is_file() && std::fs::metadata(&exact).map(|m| m.len() > 0).unwrap_or(false) {
            return Some(exact);
        }
        if let Some(ref uni) = universal_name {
            let uni_cand = dir.join(uni);
            if uni_cand.is_file()
                && std::fs::metadata(&uni_cand)
                    .map(|m| m.len() > 0)
                    .unwrap_or(false)
            {
                return Some(uni_cand);
            }
        }
    }
    None
}

/// Resolves `<install_dir>/releases/{component}-{os}-{arch}[.exe]` across all configured Hub
/// install/release roots with strict allowlist validation and zero path traversal.
pub(crate) fn resolve_hub_cached_release_binary(
    os: &str,
    arch: &str,
    component: &str,
) -> Option<PathBuf> {
    if !matches!(os, "macos" | "linux" | "windows")
        || !matches!(arch, "aarch64" | "x86_64")
        || !matches!(
            component,
            "rustmesh-node" | "rustmesh-tray" | "rustmesh-daemon"
        )
    {
        return None;
    }
    let ext = if os == "windows" { ".exe" } else { "" };

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(extra) = std::env::var("RUSTMESH_OTA_RELEASE_DIR") {
        let t = extra.trim();
        if !t.is_empty() {
            let p = PathBuf::from(t);
            dirs.push(p.clone());
            dirs.push(p.join("releases"));
        }
    }
    if let Ok(inst) = std::env::var("RUSTMESH_INSTALL_DIR") {
        let t = inst.trim();
        if !t.is_empty() {
            dirs.push(PathBuf::from(t).join("releases"));
        }
    }
    let rt = crate::runtime_dir_path();
    if let Some(parent) = rt.parent().filter(|p| !p.as_os_str().is_empty()) {
        dirs.push(parent.join("releases"));
    }
    dirs.push(rt.join("releases"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            dirs.push(exe_dir.join("releases"));
            if let Some(parent) = exe_dir.parent() {
                dirs.push(parent.join("releases"));
            }
        }
    }

    if let Some(found) = resolve_hub_cached_release_binary_in_dirs(os, arch, component, &dirs) {
        return Some(found);
    }

    // Same-OS + same-arch local Hub binary fallback (e.g. Mac Hub serving another Apple Silicon Mac)
    if os == std::env::consts::OS && arch == std::env::consts::ARCH {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(sib) = exe.parent().map(|d| d.join(format!("{component}{ext}"))) {
                if sib.is_file() && std::fs::metadata(&sib).map(|m| m.len() > 0).unwrap_or(false) {
                    return Some(sib);
                }
            }
        }
    }
    None
}

/// Static Hub Release Binary Route (`GET /v1/rustmesh/releases/{os}/{arch}/rustmesh-node`):
/// Safely serves `<install_dir>/releases/rustmesh-node-{os}-{arch}[.exe]` with strict allowlist
/// checking (`os` in `["macos","linux","windows"]`, `arch` in `["aarch64","x86_64"]`, zero path
/// traversal) so `/join/{code}.sh` can `curl` `rustmesh-node` straight from the Hub in 1 command.
pub(crate) async fn hub_release_node_binary_handler(
    axum::extract::Path((raw_os, raw_arch)): axum::extract::Path<(String, String)>,
) -> Response {
    let os = raw_os.trim();
    let arch = raw_arch.trim();
    if !matches!(os, "macos" | "linux" | "windows") || !matches!(arch, "aarch64" | "x86_64") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "INVALID_RELEASE_TARGET",
                "message": "os must be one of [macos, linux, windows] and arch must be one of [aarch64, x86_64].",
            })),
        )
            .into_response();
    }
    let os_owned = os.to_string();
    let arch_owned = arch.to_string();
    let loaded = tokio::task::spawn_blocking(move || {
        let path = resolve_hub_cached_release_binary(&os_owned, &arch_owned, "rustmesh-node")?;
        let bytes = std::fs::read(&path).ok()?;
        if bytes.is_empty() {
            return None;
        }
        use sha2::{Digest, Sha256};
        let sha256_hex = format!("{:x}", Sha256::digest(&bytes));
        Some((bytes, sha256_hex))
    })
    .await
    .ok()
    .flatten();

    let Some((bytes, sha256_hex)) = loaded else {
        let ext = if os == "windows" { ".exe" } else { "" };
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": "RELEASE_BINARY_NOT_STAGED",
                "message": format!(
                    "No cached Hub binary found for {os}/{arch} (expected '<install_dir>/releases/rustmesh-node-{os}-{arch}{ext}')."
                ),
            })),
        )
            .into_response();
    };
    let dl_name = if os == "windows" {
        "rustmesh-node.exe"
    } else {
        "rustmesh-node"
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{dl_name}\""),
        )
        .header("x-rustmesh-sha256", sha256_hex)
        .body(Body::from(bytes))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn pair_code_store() -> &'static std::sync::Mutex<BTreeMap<String, PairCodeEntry>> {
    static STORE: std::sync::OnceLock<std::sync::Mutex<BTreeMap<String, PairCodeEntry>>> =
        std::sync::OnceLock::new();
    STORE.get_or_init(|| std::sync::Mutex::new(BTreeMap::new()))
}

/// Per-source sliding-window brute-force limiter for 6-digit pairing code lookups (`max 10 misses / 60s` per source + global cap `30 misses / 60s`).
fn pair_code_fail_windows() -> &'static std::sync::Mutex<BTreeMap<String, (u64, u32)>> {
    static FAIL_WIN: std::sync::OnceLock<std::sync::Mutex<BTreeMap<String, (u64, u32)>>> =
        std::sync::OnceLock::new();
    FAIL_WIN.get_or_init(|| std::sync::Mutex::new(BTreeMap::new()))
}

pub(super) fn check_and_record_pair_code_miss_with_limit(
    window: &mut (u64, u32),
    now_s: u64,
    record_miss: bool,
    max_misses: u32,
) -> bool {
    const WINDOW_SECS: u64 = 60;
    if now_s.saturating_sub(window.0) >= WINDOW_SECS {
        *window = (now_s, 0);
    }
    if window.1 >= max_misses {
        return false;
    }
    if record_miss {
        window.1 = window.1.saturating_add(1);
    }
    true
}

#[cfg(test)]
pub(super) fn check_and_record_pair_code_miss(
    window: &mut (u64, u32),
    now_s: u64,
    record_miss: bool,
) -> bool {
    check_and_record_pair_code_miss_with_limit(window, now_s, record_miss, 20)
}

fn check_and_record_pair_code_miss_for_ip(remote_ip: &str, now_s: u64, record_miss: bool) -> bool {
    const WINDOW_SECS: u64 = 60;
    let ip_key = remote_ip
        .split(':')
        .next()
        .unwrap_or("global")
        .trim()
        .to_string();
    let Ok(mut map) = pair_code_fail_windows().lock() else {
        return true;
    };
    map.retain(|_, (ts, _)| now_s.saturating_sub(*ts) < WINDOW_SECS * 2);
    if map.len() > 256 && !map.contains_key(&ip_key) {
        return false;
    }
    {
        let global_entry = map.entry("__global__".to_string()).or_insert((now_s, 0));
        if !check_and_record_pair_code_miss_with_limit(global_entry, now_s, false, 30) {
            return false;
        }
    }
    {
        let entry = map.entry(ip_key.clone()).or_insert((now_s, 0));
        if !check_and_record_pair_code_miss_with_limit(entry, now_s, false, 10) {
            return false;
        }
    }
    if record_miss {
        if let Some(global_entry) = map.get_mut("__global__") {
            let _ = check_and_record_pair_code_miss_with_limit(global_entry, now_s, true, 30);
        }
        if let Some(entry) = map.get_mut(&ip_key) {
            let _ = check_and_record_pair_code_miss_with_limit(entry, now_s, true, 10);
        }
    }
    true
}

/// Redeems a 6-digit pairing code over cert-pinned TLS 1.3 QUIC 11436 (consuming the one-time
/// code on match and enforcing the sliding-window brute-force limiter on miss).
pub(crate) fn redeem_pair_code_quic(
    raw_code: &str,
    remote_ip: &str,
) -> rustmesh_net::PairCodeRedeemResult {
    let clean_code: String = raw_code
        .trim()
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    let now_s = now_epoch_s();
    if !check_and_record_pair_code_miss_for_ip(remote_ip, now_s, false) {
        return Err("Too many invalid pairing code attempts. Wait 60 seconds and retry.".to_string());
    }
    if clean_code.len() != 6 {
        let _ = check_and_record_pair_code_miss_for_ip(remote_ip, now_s, true);
        return Err("Pairing code must be 6 digits.".to_string());
    }
    let entry = pair_code_store()
        .lock()
        .ok()
        .and_then(|mut map| {
            map.retain(|_, v| v.expires_at_epoch_s > now_s);
            map.remove(&clean_code)
        });
    match entry {
        Some(e) => Ok((
            e.ticket_file,
            e.max_vram_pct,
            e.start_rpc,
            e.auto_openai,
            e.install_autostart,
        )),
        None => {
            let _ = check_and_record_pair_code_miss_for_ip(remote_ip, now_s, true);
            Err("Pairing code expired, already used, or invalid. Generate a fresh code in RustMesh Studio.".to_string())
        }
    }
}

pub(super) fn is_safe_deploy_token(raw: &str) -> bool {
    let mut chars = raw.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && raw.len() <= 128
        && !raw.contains("..")
        && !raw.starts_with("\\\\")
        && chars
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':' | '@' | '\\'))
}

/// Mints a short-lived (5-minute) 6-digit pairing code (`POST /v1/rustmesh/mesh/pair-code`)
/// so new machines can join with a tiny 1-line command instead of pasting a giant raw ticket.
pub(crate) async fn mesh_pair_code_handler(
    State(st): State<DaemonState>,
    body: Option<Json<Value>>,
) -> Json<Value> {
    let payload = body.map(|Json(v)| v).unwrap_or_else(|| json!({}));
    let os_hint = payload
        .get("target_os")
        .and_then(Value::as_str)
        .unwrap_or("windows")
        .to_ascii_lowercase();
    let route_mode = payload
        .get("route_mode")
        .and_then(Value::as_str)
        .unwrap_or("lan")
        .to_ascii_lowercase();
    let want_tailscale = route_mode.contains("tailscale") || route_mode.contains("wan");
    let max_vram_pct = payload
        .get("max_vram_pct")
        .and_then(Value::as_u64)
        .unwrap_or(85)
        .clamp(30, 95) as u8;
    let start_rpc = payload
        .get("start_rpc")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let auto_openai = payload
        .get("auto_openai")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let install_autostart = payload
        .get("install_autostart")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let ttl_secs = payload
        .get("ttl_secs")
        .and_then(Value::as_u64)
        .unwrap_or(300)
        .clamp(60, 900);

    let st_for_ticket = st.clone();
    let (ticket_file, primary_lan_ip, tailscale_ip) = tokio::task::spawn_blocking(move || {
        let tf = build_fresh_multi_route_ticket_file(&st_for_ticket);
        let ifaces = rustmesh_net::discover_local_ipv4_interfaces();
        let lan_ip = ifaces
            .iter()
            .find(|i| i.ip.is_private() && !i.is_virtual_or_vpn)
            .or_else(|| ifaces.iter().find(|i| !i.ip.is_loopback() && !i.ip.is_unspecified() && !is_tailscale_cgnat_ip(i.ip)))
            .or_else(|| ifaces.iter().find(|i| is_tailscale_cgnat_ip(i.ip)))
            .map(|i| i.ip.to_string())
            .unwrap_or_else(|| "127.0.0.1".to_string());
        let ts_ip = ifaces
            .iter()
            .find(|i| is_tailscale_cgnat_ip(i.ip))
            .map(|i| i.ip.to_string());
        (tf, lan_ip, ts_ip)
    })
    .await
    .unwrap_or_else(|_| (String::new(), "127.0.0.1".to_string(), None));
    let now_s = now_epoch_s();
    let expires_s = now_s.saturating_add(ttl_secs);

    // Derive an unpredictable 6-digit numeric pairing code using OS CSPRNG (`rand::Rng`).
    let num: u32 = rand::Rng::gen_range(&mut rand::thread_rng(), 100_000..1_000_000);
    let code = format!("{num:06}");
    let code_display = format!("{}-{}", &code[0..3], &code[3..6]);

    let http_bind = std::env::var("RUSTMESH_BIND")
        .or_else(|_| std::env::var("RUSTMESH_BIND_ADDR"))
        .unwrap_or_else(|_| "127.0.0.1:11435".to_string());
    let http_port = http_bind
        .rsplit(':')
        .next()
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or(11435);
    let lan_http_enabled = !http_bind.starts_with("127.") && !http_bind.starts_with("localhost");

    let quic_port = st.mesh_hub.local_addr.port();
    let chosen_ip = if want_tailscale {
        tailscale_ip.clone().unwrap_or_else(|| primary_lan_ip.clone())
    } else {
        primary_lan_ip.clone()
    };
    let hub_http_base = format!("http://{chosen_ip}:{http_port}");

    if let Ok(mut map) = pair_code_store().lock() {
        map.retain(|_, v| v.expires_at_epoch_s > now_s);
        while map.len() >= 16 {
            if let Some(soonest) = map
                .iter()
                .min_by_key(|(_, v)| v.expires_at_epoch_s)
                .map(|(k, _)| k.clone())
            {
                map.remove(&soonest);
            } else {
                break;
            }
        }
        map.insert(
            code.clone(),
            PairCodeEntry {
                ticket_file,
                os_hint: os_hint.clone(),
                hub_http_base,
                max_vram_pct,
                start_rpc,
                auto_openai,
                install_autostart,
                expires_at_epoch_s: expires_s,
            },
        );
    }
    let hub_quic_addr = format!("{chosen_ip}:{quic_port}");
    let cert_pin16: String = st.mesh_hub.cert_sha256_hex.chars().take(16).collect();
    let bin_prefix = if os_hint.starts_with("win") {
        ".\\rustmesh-node.exe"
    } else {
        "./rustmesh-node"
    };
    let mut quic_join_cmd = format!(
        "{bin_prefix} join --code {code_display} --hub {hub_quic_addr} --pin {cert_pin16}"
    );
    if install_autostart {
        quic_join_cmd.push_str(" --install-autostart");
    }

    let win_cmd = format!("irm http://{chosen_ip}:{http_port}/join/{code} | iex");
    let unix_cmd = format!("curl -fsSL http://{chosen_ip}:{http_port}/join/{code}.sh | sh");

    Json(json!({
        "ok": true,
        "code": code,
        "code_display": code_display,
        "expires_in_secs": ttl_secs,
        "expires_at_epoch_s": expires_s,
        "route_mode": if want_tailscale { "tailscale" } else { "lan" },
        "hub_quic_addr": hub_quic_addr,
        "cert_pin16": cert_pin16,
        "join_command": quic_join_cmd,
        "lan_http_enabled": lan_http_enabled,
        "hub_lan_ip": primary_lan_ip,
        "hub_tailscale_ip": tailscale_ip,
        "http_port": http_port,
        "windows_one_liner": win_cmd,
        "unix_one_liner": unix_cmd,
        "message": format!(
            "Generated 5-min QUIC pairing code {code_display} for {hub_quic_addr} (cert-pinned TLS 1.3; click Copy Short Pair Command)."
        )
    }))
}

fn staged_release_node_sha256_hex(os: &str, arch: &str) -> Option<String> {
    let path = resolve_hub_cached_release_binary(os, arch, "rustmesh-node")?;
    let bytes = std::fs::read(&path).ok()?;
    if bytes.is_empty() {
        return None;
    }
    use sha2::{Digest, Sha256};
    Some(format!("{:x}", Sha256::digest(&bytes)))
}

/// Serves a self-bootstrapping PowerShell or POSIX shell 1-click join script for an active
/// 6-digit pairing code (`GET /join/{code}` or `GET /join/{code}.sh`). One-time single-use consumption; fail-closed (404) when expired or already used.
pub(crate) async fn mesh_join_bootstrap_handler(
    headers: HeaderMap,
    axum::extract::Path(raw_code): axum::extract::Path<String>,
) -> Response {
    let is_unix = raw_code.ends_with(".sh");
    let clean_code = raw_code
        .trim_end_matches(".sh")
        .replace('-', "");
    let now_s = now_epoch_s();
    if !check_and_record_pair_code_miss_for_ip("http_join", now_s, false) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [
                (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
                (header::RETRY_AFTER, "60"),
            ],
            "# Too many invalid pairing code attempts. Wait 60 seconds and retry.\n",
        )
            .into_response();
    }
    let entry = pair_code_store()
        .lock()
        .ok()
        .and_then(|mut map| {
            map.retain(|_, v| v.expires_at_epoch_s > now_s);
            map.remove(&clean_code)
        });
    let Some(e) = entry else {
        let _ = check_and_record_pair_code_miss_for_ip("http_join", now_s, true);
        return (
            StatusCode::NOT_FOUND,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            "# Pairing code expired, already used, or invalid. Generate a fresh 6-digit code in RustMesh Studio.\n",
        )
            .into_response();
    };

    let hub_base = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| {
            crate::is_safe_daemon_host_header(h)
                && h.chars().all(|c| {
                    c.is_ascii_alphanumeric() || matches!(c, '.' | ':' | '-' | '[' | ']')
                })
        })
        .map(|h| format!("http://{h}"))
        .unwrap_or_else(|| e.hub_http_base.clone());

    let mut flags = format!("--max-vram-pct {} --reconnect", e.max_vram_pct);
    if e.start_rpc {
        flags.push_str(" --start-rpc");
    }
    if e.auto_openai {
        flags.push_str(" --auto-openai");
    }
    if e.install_autostart {
        flags.push_str(" --install-autostart");
    }
    let autostart_note = if e.install_autostart {
        "# Note: --install-autostart registers unattended boot persistence (systemd/launchd/Scheduled Task)."
    } else {
        ""
    };

    let want_unix_script = is_unix || e.os_hint == "linux" || e.os_hint == "macos";
    let (sha_mac_arm, sha_mac_x64, sha_lin_arm, sha_lin_x64, sha_win_x64, sha_win_arm) =
        tokio::task::spawn_blocking(move || {
            if want_unix_script {
                (
                    staged_release_node_sha256_hex("macos", "aarch64").unwrap_or_default(),
                    staged_release_node_sha256_hex("macos", "x86_64").unwrap_or_default(),
                    staged_release_node_sha256_hex("linux", "aarch64").unwrap_or_default(),
                    staged_release_node_sha256_hex("linux", "x86_64").unwrap_or_default(),
                    String::new(),
                    String::new(),
                )
            } else {
                (
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    staged_release_node_sha256_hex("windows", "x86_64").unwrap_or_default(),
                    staged_release_node_sha256_hex("windows", "aarch64").unwrap_or_default(),
                )
            }
        })
        .await
        .unwrap_or_default();

    let script = if want_unix_script {
        let safe_ticket = e
            .ticket_file
            .lines()
            .filter(|l| l.trim() != "RUSTMESH_EOF")
            .collect::<Vec<_>>()
            .join("\n");
        let canon_path = oob_recovery::CANONICAL_MACOS_PATH;
        format!(
            "#!/usr/bin/env sh\n\
             set -e\n\
             export PATH=\"$HOME/.local/bin:$PATH\"\n\
             export PATH=\"{canon_path}:$PATH\"\n\
             {autostart_note}\n\
             DIR=\"$HOME/.config/rustmesh\"\n\
             mkdir -p \"$DIR\" \"$HOME/.rustmesh\" \"$HOME/.local/bin\"\n\
             chmod 700 \"$DIR\" \"$HOME/.rustmesh\" 2>/dev/null || true\n\
             cat <<'RUSTMESH_EOF' > \"$DIR/join-ticket.txt\"\n\
             {safe_ticket}\n\
             RUSTMESH_EOF\n\
             cp -f \"$DIR/join-ticket.txt\" \"$HOME/.rustmesh/join-ticket.txt\"\n\
             chmod 600 \"$DIR/join-ticket.txt\" \"$HOME/.rustmesh/join-ticket.txt\"\n\
             if [ \"$(uname -s 2>/dev/null)\" = \"Darwin\" ]; then\n\
               mkdir -p \"$HOME/Library/Application Support/RustMesh/node/logs\"\n\
               cp -f \"$DIR/join-ticket.txt\" \"$HOME/Library/Application Support/RustMesh/node/join-ticket.txt\"\n\
               chmod 600 \"$HOME/Library/Application Support/RustMesh/node/join-ticket.txt\"\n\
             fi\n\
             if ! command -v rustmesh-node >/dev/null 2>&1; then\n\
               RM_OS=\"\"\n\
               case \"$(uname -s 2>/dev/null)\" in\n\
                 Darwin*) RM_OS=\"macos\" ;;\n\
                 Linux*) RM_OS=\"linux\" ;;\n\
               esac\n\
               RM_ARCH=\"\"\n\
               case \"$(uname -m 2>/dev/null)\" in\n\
                 arm64|aarch64) RM_ARCH=\"aarch64\" ;;\n\
                 x86_64|amd64) RM_ARCH=\"x86_64\" ;;\n\
               esac\n\
               EXP_SHA=\"\"\n\
               case \"${{RM_OS}}-${{RM_ARCH}}\" in\n\
                 macos-aarch64) EXP_SHA=\"{sha_mac_arm}\" ;;\n\
                 macos-x86_64) EXP_SHA=\"{sha_mac_x64}\" ;;\n\
                 linux-aarch64) EXP_SHA=\"{sha_lin_arm}\" ;;\n\
                 linux-x86_64) EXP_SHA=\"{sha_lin_x64}\" ;;\n\
               esac\n\
               if [ -n \"$RM_OS\" ] && [ -n \"$RM_ARCH\" ]; then\n\
                 TMP_BIN=\"$HOME/.local/bin/.rustmesh-node.$$\"\n\
                 if curl -fsSL \"{hub_base}/v1/rustmesh/releases/${{RM_OS}}/${{RM_ARCH}}/rustmesh-node\" -o \"$TMP_BIN\" 2>/dev/null && [ -s \"$TMP_BIN\" ]; then\n\
                   if [ -n \"$EXP_SHA\" ]; then\n\
                     if command -v sha256sum >/dev/null 2>&1; then\n\
                       GOT_SHA=$(sha256sum \"$TMP_BIN\" | awk '{{print $1}}')\n\
                     elif command -v shasum >/dev/null 2>&1; then\n\
                       GOT_SHA=$(shasum -a 256 \"$TMP_BIN\" | awk '{{print $1}}')\n\
                     else\n\
                       echo \"SHA-256 verifier (sha256sum/shasum) missing; aborting.\" >&2\n\
                       rm -f \"$TMP_BIN\" 2>/dev/null || true\n\
                       exit 1\n\
                     fi\n\
                     if [ \"$GOT_SHA\" != \"$EXP_SHA\" ]; then\n\
                       echo \"SHA-256 mismatch for rustmesh-node (expected $EXP_SHA, got $GOT_SHA); aborting.\" >&2\n\
                       rm -f \"$TMP_BIN\" 2>/dev/null || true\n\
                       exit 1\n\
                     fi\n\
                   fi\n\
                   chmod 755 \"$TMP_BIN\"\n\
                   if [ \"$RM_OS\" = \"macos\" ]; then\n\
                     xattr -dr com.apple.quarantine \"$TMP_BIN\" 2>/dev/null || true\n\
                     codesign --force --sign - \"$TMP_BIN\" 2>/dev/null || true\n\
                   fi\n\
                   mv -f \"$TMP_BIN\" \"$HOME/.local/bin/rustmesh-node\"\n\
                 else\n\
                   rm -f \"$TMP_BIN\" 2>/dev/null || true\n\
                 fi\n\
               fi\n\
             fi\n\
             if command -v rustmesh-node >/dev/null 2>&1; then\n\
               NODE_BIN=$(command -v rustmesh-node)\n\
               if [ \"$(uname -s 2>/dev/null)\" = \"Darwin\" ]; then\n\
                 xattr -dr com.apple.quarantine \"$NODE_BIN\" 2>/dev/null || true\n\
                 codesign --force --sign - \"$NODE_BIN\" 2>/dev/null || true\n\
               fi\n\
               \"$NODE_BIN\" doctor --json >/dev/null 2>&1 || true\n\
               exec rustmesh-node join --ticket-file \"$DIR/join-ticket.txt\" {flags}\n\
             else\n\
               echo \"Ticket saved to $DIR/join-ticket.txt. Place rustmesh-node in PATH and run: rustmesh-node join --ticket-file $DIR/join-ticket.txt {flags}\"\n\
             fi\n",
        )
    } else {
        let safe_ticket = e
            .ticket_file
            .lines()
            .filter(|l| !l.trim_start().starts_with("'@"))
            .collect::<Vec<_>>()
            .join("\n");
        format!(
            "$ErrorActionPreference = 'Stop'\n\
             {autostart_note}\n\
             $dir = Join-Path $env:LOCALAPPDATA 'RustMesh'\n\
             New-Item -ItemType Directory -Force -Path $dir | Out-Null\n\
             $ticketPath = Join-Path $dir 'join-ticket.txt'\n\
             @'\n\
             {safe_ticket}\n\
             '@ | Set-Content -Path $ticketPath -Encoding UTF8\n\
             $shaMap = @{{ 'x86_64' = '{sha_win_x64}'; 'aarch64' = '{sha_win_arm}' }}\n\
             $bin = Get-Command rustmesh-node -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1\n\
             if (-not $bin) {{\n\
               $cand = Join-Path $dir 'rustmesh-node.exe'\n\
               if (Test-Path $cand) {{\n\
                 $bin = $cand\n\
               }} else {{\n\
                 $arch = if ($env:PROCESSOR_ARCHITECTURE -match 'ARM64') {{ 'aarch64' }} else {{ 'x86_64' }}\n\
                 $tmpBin = \"$cand.$PID.tmp\"\n\
                 $expSha = $shaMap[$arch]\n\
                 try {{\n\
                   Invoke-WebRequest -UseBasicParsing -Uri \"{hub_base}/v1/rustmesh/releases/windows/$arch/rustmesh-node\" -OutFile $tmpBin -ErrorAction Stop\n\
                   if ($expSha) {{\n\
                     $gotSha = (Get-FileHash -Algorithm SHA256 -Path $tmpBin).Hash.ToLowerInvariant()\n\
                     if ($gotSha -ne $expSha.ToLowerInvariant()) {{\n\
                       Remove-Item -Force -ErrorAction SilentlyContinue $tmpBin\n\
                       throw \"SHA-256 mismatch for rustmesh-node.exe (expected $expSha, got $gotSha)\"\n\
                     }}\n\
                   }}\n\
                   Move-Item -Force $tmpBin $cand\n\
                   if (Test-Path $cand) {{ $bin = $cand }}\n\
                 }} catch {{\n\
                   Remove-Item -Force -ErrorAction SilentlyContinue $tmpBin\n\
                   if ($_.Exception.Message -like 'SHA-256 mismatch*') {{ throw }}\n\
                 }}\n\
               }}\n\
             }}\n\
             if ($bin) {{\n\
               & $bin join --ticket-file $ticketPath {flags}\n\
             }} else {{\n\
               Write-Host \"Saved signed ticket to $ticketPath. Copy rustmesh-node.exe to $dir and run: rustmesh-node.exe join --ticket-file $ticketPath {flags}\"\n\
             }}\n"
        )
    };

    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        script,
    )
        .into_response()
}

/// Selects the ordered transport attempt plan for `deploy_one_click_handler`.
/// When targeting Windows with `transport == "auto"`, prefers `"winrm"` whenever `ssh_key_path`
/// is empty (or `winrm_cred_path` is provided) on a Windows Hub, with automatic `"ssh"` fallback
/// when an SSH username is supplied instead of misrouting blank WinRM credentials directly to SSH.
pub(crate) fn select_one_click_transport_order(
    os_family: &str,
    transport: &str,
    ssh_key_path: Option<&str>,
    winrm_cred_path: Option<&str>,
    hub_is_windows: bool,
) -> Vec<&'static str> {
    if transport.eq_ignore_ascii_case("winrm") {
        return vec!["winrm"];
    }
    if transport.eq_ignore_ascii_case("ssh") {
        return vec!["ssh"];
    }
    let target_is_win = os_family.trim().to_ascii_lowercase().starts_with("win");
    if target_is_win && hub_is_windows {
        if ssh_key_path.is_none() || winrm_cred_path.is_some() {
            vec!["winrm", "ssh"]
        } else {
            vec!["ssh", "winrm"]
        }
    } else {
        vec!["ssh"]
    }
}

/// Typed request payload for `POST /v1/rustmesh/deploy/one-click`.
/// `ssh_password` is strictly ephemeral in-memory for one-time SSH key enrollment (`SSH_ASKPASS`)
/// and is NEVER logged, echoed, or written to `oob_recovery.json`.
#[derive(Clone, Default, serde::Deserialize)]
pub(crate) struct OneClickDeployRequest {
    #[serde(default)]
    pub host: String,
    #[serde(default)]
    pub username: String,
    #[serde(default, alias = "target_os")]
    pub os_family: Option<String>,
    #[serde(default)]
    pub transport: Option<String>,
    #[serde(default)]
    pub ssh_port: Option<u64>,
    #[serde(default)]
    pub winrm_port: Option<u64>,
    #[serde(default)]
    pub ssh_key_path: Option<String>,
    #[serde(default)]
    pub ssh_password: Option<String>,
    #[serde(default)]
    pub winrm_cred_path: Option<String>,
    #[serde(default)]
    pub max_vram_pct: Option<u64>,
    #[serde(default)]
    pub start_rpc: Option<bool>,
    #[serde(default)]
    pub auto_openai: Option<bool>,
    #[serde(default)]
    pub install_autostart: Option<bool>,
    #[serde(default)]
    pub save_oob_profile: Option<bool>,
    #[serde(default)]
    pub bootstrap_if_missing: Option<bool>,
    #[serde(default)]
    pub release_base_url: Option<String>,
}

impl std::fmt::Debug for OneClickDeployRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OneClickDeployRequest")
            .field("host", &self.host)
            .field("username", &self.username)
            .field("os_family", &self.os_family)
            .field("transport", &self.transport)
            .field("ssh_port", &self.ssh_port)
            .field("ssh_password", &self.ssh_password.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

/// True 1-Click Remote Endpoint Deploy (`POST /v1/rustmesh/deploy/one-click`):
/// Pushes the signed multi-route ticket (and matching `rustmesh-node` binary via 3-tier bootstrap)
/// over SSH or WinRM, enrolls passwordless Ed25519 OOB keys when `ssh_password` is provided,
/// enables boot auto-start, verifies live QUIC enrollment, and saves an OOB recovery profile.
pub(crate) async fn deploy_one_click_handler(
    State(st): State<DaemonState>,
    Json(req_body): Json<OneClickDeployRequest>,
) -> Json<Value> {
    let host = req_body.host.trim().to_string();
    let username = req_body.username.trim().to_string();
    let os_family = req_body
        .os_family
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(std::env::consts::OS)
        .to_ascii_lowercase();
    let transport = req_body
        .transport
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("auto")
        .to_ascii_lowercase();
    let ssh_port = req_body.ssh_port.unwrap_or(22).clamp(1, 65535) as u16;
    let winrm_port = req_body.winrm_port.unwrap_or(5985).clamp(1, 65535) as u16;
    let ssh_key_path = req_body
        .ssh_key_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let ssh_password = req_body
        .ssh_password
        .filter(|s| !s.is_empty());
    let winrm_cred_path = req_body
        .winrm_cred_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let max_vram_pct = req_body.max_vram_pct.unwrap_or(85).clamp(30, 95) as u8;
    let start_rpc = req_body.start_rpc.unwrap_or(true);
    let auto_openai = req_body.auto_openai.unwrap_or(true);
    let install_autostart = req_body.install_autostart.unwrap_or(true);
    let save_oob_profile = req_body.save_oob_profile.unwrap_or(true);
    let bootstrap_if_missing = req_body.bootstrap_if_missing.unwrap_or(true);
    let release_base_url = req_body
        .release_base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("RUSTMESH_RELEASE_BASE_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| {
            let repo = env!("CARGO_PKG_REPOSITORY").trim().trim_end_matches('/');
            if repo.is_empty() {
                "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh/releases/latest/download".to_string()
            } else {
                format!("{repo}/releases/latest/download")
            }
        });

    if !is_safe_deploy_token(&host) || !oob_recovery::is_safe_host_or_ip(&host) {
        return Json(json!({
            "ok": false,
            "error": "invalid_host",
            "message": "Enter a valid hostname or IP address for 1-click remote deployment."
        }));
    }
    if !username.is_empty() && !is_safe_deploy_token(&username) {
        return Json(json!({
            "ok": false,
            "error": "invalid_username",
            "message": "Username contains disallowed characters."
        }));
    }
    if let Some(ref kp) = ssh_key_path {
        if !oob_recovery::is_safe_local_cred_file_path(kp) {
            return Json(json!({
                "ok": false,
                "error": "invalid_ssh_key_path",
                "message": "ssh_key_path must be a local file path (no UNC shares, '..' traversal, or quotes)."
            }));
        }
    }
    if let Some(ref cp) = winrm_cred_path {
        if !oob_recovery::is_safe_local_cred_file_path(cp) {
            return Json(json!({
                "ok": false,
                "error": "invalid_winrm_cred_path",
                "message": "winrm_cred_path must be a local file path (no UNC shares, '..' traversal, or quotes)."
            }));
        }
    }
    if !oob_recovery::is_safe_release_base_url(&release_base_url) {
        return Json(json!({
            "ok": false,
            "error": "invalid_release_base_url",
            "message": "release_base_url must be a valid http(s):// URL without shell metacharacters."
        }));
    }

    let st_for_ticket = st.clone();
    let ticket_file = tokio::task::spawn_blocking(move || build_fresh_multi_route_ticket_file(&st_for_ticket))
        .await
        .unwrap_or_default();
    let before_peer_ids: std::collections::BTreeSet<String> = st
        .mesh_hub
        .registry
        .list_peers()
        .into_iter()
        .map(|p| p.node.node_id)
        .collect();

    // Auto-select transport: Windows prefers WinRM when ssh_key_path is empty (or winrm_cred_path
    // is present), and falls back cleanly to SSH if WinRM fails and a username is available.
    let transport_plan = if transport == "auto"
        && ssh_password.is_some()
        && winrm_cred_path.is_none()
    {
        vec!["ssh"]
    } else {
        select_one_click_transport_order(
            &os_family,
            &transport,
            ssh_key_path.as_deref(),
            winrm_cred_path.as_deref(),
            cfg!(target_os = "windows"),
        )
    };
    let primary_transport = transport_plan.first().copied().unwrap_or("ssh");
    let user_opt = (!username.is_empty()).then(|| username.clone());

    let prof = oob_recovery::OobPeerProfile {
        node_id: host.clone(),
        host_ip: Some(host.clone()),
        tailscale_ip: None,
        mac_address: None,
        ssh_user: if transport == "winrm" { None } else { user_opt.clone() },
        ssh_port,
        ssh_key_path: ssh_key_path.clone(),
        winrm_user: if transport == "ssh" { None } else { user_opt },
        winrm_port,
        winrm_cred_path: winrm_cred_path.clone(),
        ssh_key_vault_ref: None,
        winrm_cred_vault_ref: None,
        os_family: Some(os_family.clone()),
        allow_auto_rejoin: true,
    };

    let use_reverse_dial_quic = oob_recovery::is_public_wan_host(&host)
        && !oob_recovery::ticket_has_public_wan_route(&ticket_file);
    let reverse_dial_port: u16 = 11437;
    let boot_cfg = oob_recovery::OneClickBootstrapConfig {
        os_family: os_family.clone(),
        release_base_url: release_base_url.clone(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        max_vram_pct,
        start_rpc,
        auto_openai,
        install_autostart,
        bootstrap_if_missing,
        reverse_dial_hub_pubkey_hex: use_reverse_dial_quic
            .then(|| st.mesh_hub.identity.pubkey_hex.clone()),
        reverse_dial_port,
    };

    let route_warning = if use_reverse_dial_quic {
        None
    } else {
        oob_recovery::check_wan_target_lan_only_ticket_warning(&host, &ticket_file)
    };

    let mut resolved_transport = primary_transport;
    let mut outcome = oob_recovery::execute_one_click_deploy_bootstrap_with_secret(
        primary_transport,
        &host,
        &prof,
        &boot_cfg,
        &ticket_file,
        ssh_password.as_deref(),
    )
    .await;
    if !outcome.dispatched_ok && transport_plan.len() > 1 {
        let fallback_transport = transport_plan[1];
        let can_try_fallback = fallback_transport != "ssh" || !username.is_empty();
        if can_try_fallback {
            let fb_outcome = oob_recovery::execute_one_click_deploy_bootstrap_with_secret(
                fallback_transport,
                &host,
                &prof,
                &boot_cfg,
                &ticket_file,
                ssh_password.as_deref(),
            )
            .await;
            if fb_outcome.dispatched_ok {
                resolved_transport = fallback_transport;
                outcome = fb_outcome;
            } else {
                outcome.detail = format!(
                    "{} (fallback {fallback_transport}: {})",
                    outcome.detail, fb_outcome.detail
                );
            }
        }
    }
    drop(ssh_password);

    let mut enrolled_node_id: Option<String> = None;
    let mut reverse_dial_pin: Option<String> = None;
    let mut reverse_dial_detail: Option<String> = None;
    if outcome.dispatched_ok && use_reverse_dial_quic {
        if let Some(cert_pin) = oob_recovery::extract_reverse_cert_pin(&outcome.detail) {
            reverse_dial_pin = Some(cert_pin.clone());
            let peer_addr_str = if host.contains(':') && !host.starts_with('[') {
                format!("[{host}]:{reverse_dial_port}")
            } else {
                format!("{host}:{reverse_dial_port}")
            };
            let spec = rustmesh_net::OutboundPeerSpec {
                id: String::new(),
                peer_addr: peer_addr_str.clone(),
                cert_pin_hex: cert_pin.clone(),
                label: host.clone(),
                created_at_epoch_s: rustmesh_net::now_epoch_s(),
            };
            let saved_id = st
                .mesh_hub
                .upsert_outbound_peer(spec)
                .ok()
                .map(|s| s.id);
            if let Ok(sock_addr) = peer_addr_str.parse::<std::net::SocketAddr>() {
                // Give remote launchd/systemd a moment to bind UDP reverse listener, then dial with 1 retry.
                tokio::time::sleep(Duration::from_millis(900)).await;
                let mut dial_res = st
                    .mesh_hub
                    .connect_outbound_peer(sock_addr, &cert_pin, Duration::from_secs(15))
                    .await;
                if dial_res.is_err() {
                    tokio::time::sleep(Duration::from_millis(1600)).await;
                    dial_res = st
                        .mesh_hub
                        .connect_outbound_peer(sock_addr, &cert_pin, Duration::from_secs(15))
                        .await;
                }
                match dial_res {
                    Ok(conn) => {
                        let stable_id = conn.stable_id();
                        if let Some(ref id) = saved_id {
                            st.mesh_hub.record_outbound_peer_connected(id, conn);
                        }
                        enrolled_node_id = st.mesh_hub.registry.node_id_for_conn(stable_id);
                        reverse_dial_detail = Some(format!(
                            "Direct Hub-Initiated Reverse-Dial QUIC established to {peer_addr_str} (cert pin verified)"
                        ));
                    }
                    Err(e) => {
                        let err_msg = e.to_string();
                        if let Some(ref id) = saved_id {
                            st.mesh_hub.record_outbound_peer_error(id, err_msg.clone());
                        }
                        reverse_dial_detail = Some(format!(
                            "Reverse-Dial QUIC attempt to {peer_addr_str} deferred to reconnect loop: {err_msg}"
                        ));
                    }
                }
            }
        }
    }
    if outcome.dispatched_ok && enrolled_node_id.is_none() {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(12);
        while tokio::time::Instant::now() < deadline {
            let peers = st.mesh_hub.registry.list_peers();
            if let Some(found) = peers.iter().find(|p| {
                p.remote_addr.starts_with(&format!("{host}:"))
                    || p.node.hostname.eq_ignore_ascii_case(&host)
                    || !before_peer_ids.contains(&p.node.node_id)
            }) {
                enrolled_node_id = Some(found.node.node_id.clone());
                break;
            }
            tokio::time::sleep(Duration::from_millis(600)).await;
        }
    }

    if save_oob_profile && outcome.dispatched_ok {
        let save_id = enrolled_node_id.clone().unwrap_or_else(|| host.clone());
        let mut to_save = prof;
        to_save.node_id = save_id.clone();
        if resolved_transport == "ssh" && to_save.ssh_key_path.is_none() {
            to_save.ssh_key_path = oob_recovery::hub_managed_oob_ssh_private_key_if_exists()
                .map(|p| p.to_string_lossy().to_string());
        }
        // Seal configured SSH/WinRM credential references into the native OS Credential Vault
        // (Windows DPAPI, macOS Keychain, or Linux Secret Service).
        {
            let vault_dir = oob_recovery::default_oob_vault_dir(&st.oob_config_path);
            let nid_for_vault = save_id.clone();
            let ssh_val = to_save
                .ssh_key_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let winrm_val = to_save
                .winrm_cred_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if ssh_val.is_some() || winrm_val.is_some() {
                if let Ok((s_ref, w_ref)) = tokio::task::spawn_blocking(move || {
                    let sr = ssh_val.and_then(|v| {
                        oob_recovery::oob_vault_key_id(&nid_for_vault, "ssh_key")
                            .ok()
                            .and_then(|k| oob_recovery::store_oob_secret(&vault_dir, &k, &v).ok())
                    });
                    let wr = winrm_val.and_then(|v| {
                        oob_recovery::oob_vault_key_id(&nid_for_vault, "winrm_cred")
                            .ok()
                            .and_then(|k| oob_recovery::store_oob_secret(&vault_dir, &k, &v).ok())
                    });
                    (sr, wr)
                })
                .await
                {
                    if s_ref.is_some() {
                        to_save.ssh_key_vault_ref = s_ref;
                    }
                    if w_ref.is_some() {
                        to_save.winrm_cred_vault_ref = w_ref;
                    }
                }
            }
        }
        let store_clone = st.oob_store.lock().ok().map(|mut store| {
            store.profiles.insert(save_id, to_save);
            store.clone()
        });
        if let Some(cloned) = store_clone {
            let _guard = st.persist_lock.lock().await;
            let cfg_path = st.oob_config_path.clone();
            let _ = tokio::task::spawn_blocking(move || cloned.save(&cfg_path)).await;
        }
    }
    let _ = st.ws_notify.send(());

    Json(json!({
        "ok": outcome.dispatched_ok,
        "transport": resolved_transport,
        "host": host,
        "os_family": os_family,
        "max_vram_pct": max_vram_pct,
        "start_rpc": start_rpc,
        "auto_openai": auto_openai,
        "install_autostart": install_autostart,
        "bootstrap_if_missing": bootstrap_if_missing,
        "release_base_url": release_base_url,
        "enrolled_node_id": enrolled_node_id,
        "connection_mode": if use_reverse_dial_quic { "reverse_dial_quic" } else { "inbound_quic" },
        "reverse_dial_cert_pin": reverse_dial_pin,
        "reverse_dial_detail": reverse_dial_detail,
        "route_warning": route_warning,
        "detail": outcome.detail,
        "message": if let Some(ref nid) = enrolled_node_id {
            if use_reverse_dial_quic {
                format!("1-Click Deploy succeeded: '{nid}' enrolled live via direct Hub-Initiated Reverse-Dial QUIC ({resolved_transport}) with pinned TLS cert and OOB protection saved.")
            } else {
                format!("1-Click Deploy succeeded: '{nid}' enrolled live over encrypted QUIC ({resolved_transport}) and OOB protection saved.")
            }
        } else if outcome.dispatched_ok {
            format!("1-Click Deploy pushed to '{host}' via {resolved_transport}. Waiting for peer QUIC handshake ({})", outcome.detail)
        } else {
            format!("1-Click Deploy to '{host}' via {resolved_transport} failed: {}", outcome.detail)
        }
    }))
}

/// Selects the optimal automatic KV cache quantisation based on model footprint vs effective
/// free VRAM (`effective_free_mib`). Only runs when the user did not supply an explicit override.
/// - On tight headroom (`model_mib / effective_free_mib >= 78%`) for `llama.cpp` / `ik_llama.cpp`,
///   switches `"q8_0"` -> `"q4_0"` to reclaim ~1 GiB of KV/context room and prevent OOM.
/// - On comfortable headroom (`< 78%`), preserves `"q8_0"` (empirically +5.4% faster than `q4_0`
///   on high-bandwidth Blackwell GPUs with zero-VRAM `ngram-mod,ngram-map-k4v` drafting).
pub(crate) fn select_adaptive_kv_cache_quant_for_bytes(
    model_bytes: u64,
    effective_free_mib: u64,
    planned_kv: &str,
    engine_kind: RealEngineKind,
) -> String {
    let supports_ggml_q4_kv = matches!(
        engine_kind,
        RealEngineKind::LlamaServer
            | RealEngineKind::LlamaServerRpc
            | RealEngineKind::IkLlamaCpp
    );
    if !supports_ggml_q4_kv || model_bytes == 0 || effective_free_mib == 0 {
        return planned_kv.to_string();
    }
    let model_mib = model_bytes / (1024 * 1024);
    let is_tight_headroom = model_mib.saturating_mul(100) >= effective_free_mib.saturating_mul(78);
    if is_tight_headroom
        && (planned_kv.eq_ignore_ascii_case("q8_0") || planned_kv.eq_ignore_ascii_case("f16"))
    {
        "q4_0".to_string()
    } else {
        planned_kv.to_string()
    }
}

/// Excludes high-latency WAN peers (`>= 15 ms` RTT over `tailscale_encrypted_wan` or `wan_public`)
/// from *automatic* per-token `ggml-rpc` layer splitting while keeping them active for whole-model
/// remote OpenAI serving and honoring explicit user-selected `rpc_peers`.
pub(crate) fn is_auto_rpc_split_latency_eligible(connection_route: &str, rtt_ms: f64) -> bool {
    !((connection_route == "tailscale_encrypted_wan" || connection_route == "wan_public")
        && rtt_ms >= 15.0)
}

