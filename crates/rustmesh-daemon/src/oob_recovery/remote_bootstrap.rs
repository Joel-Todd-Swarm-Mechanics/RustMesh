//! Windows SMB binary push and cross-OS 1-click SHA-256 bootstrap deploy over SSH/WinRM.

use std::path::Path;
use super::*;

/// Builds the PowerShell SMB 445 staging script that places canonical `<name>.staged` alongside
/// BOTH `.staged.sha256` and `.staged.blake3` digests (committing sidecars before atomic move into
/// `.staged`) and arms `restart-now.flag` across EVERY matching existing candidate install directory
/// (`%LOCALAPPDATA%\RustMesh\bin`, `%LOCALAPPDATA%\RustMesh\usb-node`, `%SystemDrive%\RustMesh`,
/// `%ProgramData%\RustMesh`, plus any existing `windows` subdirectory under each).
#[cfg(any(target_os = "windows", test))]
pub(crate) fn build_windows_smb_ota_stage_script(
    ip: &str,
    cred_path: &str,
    local_bin_str: &str,
    canonical_name: &str,
    sha256_hex: &str,
    blake3_hex: &str,
    safe_user_hint: &str,
) -> String {
    format!(
        "$ErrorActionPreference='Stop'; $cred=Import-Clixml -Path '{cred_path}'; $drv=New-PSDrive -Name RMOTA -PSProvider FileSystem -Root '\\\\{ip}\\C$' -Credential $cred; try {{ $cands=@(); if ('{safe_user_hint}') {{ $cands += ('RMOTA:\\Users\\{safe_user_hint}\\AppData\\Local\\RustMesh\\bin'); $cands += ('RMOTA:\\Users\\{safe_user_hint}\\AppData\\Local\\RustMesh\\usb-node') }}; $cands += @('RMOTA:\\RustMesh','RMOTA:\\ProgramData\\RustMesh'); $hits=@($cands | Where-Object {{ Test-Path $_ }}); if ($hits.Count -eq 0) {{ throw 'No RustMesh install dir found on C$' }}; $stageOne={{ param($dir) $staged=Join-Path $dir '{canonical_name}.staged'; $tmp=$staged + '.tmp'; Copy-Item -Force '{local_bin_str}' $tmp; Set-Content -Path ($staged + '.sha256') -Value '{sha256_hex}' -Encoding Ascii; Set-Content -Path ($staged + '.blake3') -Value '{blake3_hex}' -Encoding Ascii; Move-Item -Force -LiteralPath $tmp -Destination $staged; Set-Content -Path (Join-Path $dir 'restart-now.flag') -Value 'upgrade' -Encoding Ascii }}; $stagedDirs=@(); foreach ($h in $hits) {{ & $stageOne $h; $stagedDirs += $h; $winSub=Join-Path $h 'windows'; if (Test-Path $winSub) {{ & $stageOne $winSub; $stagedDirs += $winSub }} }}; 'SMB_OTA_STAGED:' + ($stagedDirs -join ',') }} finally {{ Remove-PSDrive -Name RMOTA -Force -ErrorAction SilentlyContinue }}"
    )
}

/// Automatically pushes a verified Windows peer binary (`rustmesh-node.exe`) over authenticated
/// SMB 445 (`C$`) with canonical `rustmesh-node.exe.staged` + `.staged.sha256` + `.staged.blake3`
/// and arms `restart-now.flag` when in-band QUIC OTA hits a legacy Windows file lock.
pub async fn push_windows_binary_over_smb(
    prof: &OobPeerProfile,
    local_binary_path: &Path,
    target_file_name: &str,
) -> (bool, String) {
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (prof, local_binary_path, target_file_name);
        (
            false,
            "SMB 445 PowerShell OTA fallback requires a Windows Hub; use encrypted QUIC OTA or SSH on Linux/macOS Hubs.".into(),
        )
    }
    #[cfg(target_os = "windows")]
    {
    let Some(ip) = prof
        .host_ip
        .as_deref()
        .or(prof.tailscale_ip.as_deref())
        .map(str::trim)
        .filter(|s| is_safe_host_or_ip(s))
        .map(str::to_string)
    else {
        return (false, "No valid Windows peer IP configured for SMB binary upgrade.".into());
    };
    let Some(cred_path) = prof
        .winrm_cred_path
        .as_deref()
        .map(str::trim)
        .filter(|s| is_safe_local_cred_file_path(s) && Path::new(s).is_file())
        .map(str::to_string)
    else {
        return (false, format!("No valid local SMB/WinRM credential file configured for {ip}."));
    };
    let (sha256_hex, blake3_hex) = {
        use sha2::{Digest, Sha256};
        match std::fs::read(local_binary_path) {
            Ok(bytes) => (
                format!("{:x}", Sha256::digest(&bytes)),
                blake3::hash(&bytes).to_hex().to_string(),
            ),
            Err(e) => return (false, format!("Failed reading local update binary for digests: {e}")),
        }
    };
    let local_bin_str = local_binary_path.to_string_lossy().replace('\'', "''");
    let clean_name: String = target_file_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        .collect();
    if clean_name.is_empty() || clean_name.contains("..") {
        return (false, "Invalid target binary filename for SMB push.".into());
    }
    let canonical_name = if clean_name.to_ascii_lowercase().starts_with("rustmesh-node") {
        "rustmesh-node.exe".to_string()
    } else {
        clean_name
    };
    let smb_user_hint = prof
        .winrm_user
        .as_deref()
        .unwrap_or("")
        .rsplit('\\')
        .next()
        .unwrap_or("")
        .trim();
    let safe_user_hint = if is_safe_smb_user_folder_hint(smb_user_hint) {
        smb_user_hint
    } else {
        ""
    };
    let smb_script = build_windows_smb_ota_stage_script(
        &ip,
        &cred_path,
        &local_bin_str,
        &canonical_name,
        &sha256_hex,
        &blake3_hex,
        safe_user_hint,
    );
    let smb_args = vec![
        "-NoProfile".into(),
        "-NonInteractive".into(),
        "-WindowStyle".into(),
        "Hidden".into(),
        "-Command".into(),
        smb_script,
    ];
    match tokio::task::spawn_blocking(move || spawn_hidden_output("powershell.exe", &smb_args)).await {
        Ok(Ok((true, out))) => (
            true,
            format!("SMB 445 fallback staged verified {canonical_name} (.sha256 + .blake3) and armed restart-now.flag on {ip} ({out})."),
        ),
        Ok(Ok((false, err))) => (false, format!("SMB 445 binary upgrade on {ip} failed: {err}")),
        Ok(Err(e)) => (false, e),
        Err(e) => (false, format!("SMB binary upgrade task error: {e}")),
    }
    }
}

pub(super) fn base64_encode_utf16le(input: &str) -> String {
    let mut bytes = Vec::with_capacity(input.len() * 2);
    for unit in input.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    base64_encode_simple(&bytes)
}

const WINDOWS_SSH_CMD_MAX_CHARS: usize = 7_500;

/// Chooses the safest Windows OpenSSH PowerShell invocation for `remote_script`:
/// - Uses `-EncodedCommand` when the full remote command line is `<= 7_500` characters
///   (safely below Windows `cmd.exe`'s 8,191-character command-line limit).
/// - Automatically switches to streaming the script over SSH stdin
///   (`powershell -NoProfile -NonInteractive -Command -`) when the encoded command would
///   exceed 7,500 characters (e.g. long multi-route join tickets).
pub(crate) fn build_windows_ssh_powershell_dispatch(
    remote_script: &str,
) -> (String, Option<String>) {
    let enc_ps = base64_encode_utf16le(remote_script);
    let encoded_cmd = format!("powershell -NoProfile -NonInteractive -EncodedCommand {enc_ps}");
    if encoded_cmd.len() <= WINDOWS_SSH_CMD_MAX_CHARS {
        (encoded_cmd, None)
    } else {
        let mut stdin_script = remote_script.to_string();
        if !stdin_script.ends_with('\n') {
            stdin_script.push('\n');
        }
        (
            "powershell -NoProfile -NonInteractive -Command -".to_string(),
            Some(stdin_script),
        )
    }
}

/// Spawns a subprocess hidden with piped stdin (writing `stdin_bytes` on a dedicated thread so
/// large payloads never deadlock stdout/stderr), optional env overrides, and a hard kill timeout.
fn spawn_hidden_output_with_timeout_env_and_stdin(
    program: &str,
    args: &[String],
    extra_envs: &[(String, String)],
    current_dir: Option<&Path>,
    timeout_secs: u64,
    stdin_bytes: &[u8],
) -> Result<(bool, String), String> {
    use std::io::{Read, Write};
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in extra_envs {
        cmd.env(k, v);
    }
    if let Some(cwd) = current_dir {
        cmd.current_dir(cwd);
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed launching '{program}': {e}"))?;

    let mut stdin_pipe = child.stdin.take();
    let payload = stdin_bytes.to_vec();
    let in_handle = std::thread::spawn(move || {
        if let Some(ref mut w) = stdin_pipe {
            let _ = w.write_all(&payload);
            let _ = w.flush();
        }
    });

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout_pipe {
            let _ = r.take(65_536).read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stderr_pipe {
            let _ = r.take(65_536).read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(2));
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    drop(in_handle);
                    drop(out_handle);
                    drop(err_handle);
                    return Err(format!(
                        "Command '{program}' timed out after {timeout_secs}s and was terminated cleanly"
                    ));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = in_handle.join();
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err(format!("Failed waiting on '{program}': {e}"));
            }
        }
    };

    let _ = in_handle.join();
    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();
    let stdout = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
    let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
    let combined = match (!stdout.is_empty(), !stderr.is_empty()) {
        (true, true) if !status.success() => format!("{stdout} | stderr: {stderr}"),
        (true, _) => stdout,
        (false, true) => stderr,
        (false, false) => format!("exit={}", status.code().unwrap_or(-1)),
    };
    Ok((status.success(), combined.chars().take(640).collect()))
}

/// Canonical macOS `PATH` covering `~/.local/bin`, Cargo, Apple Silicon & Intel Homebrew,
/// Mac App Store Tailscale CLI, and standard BSD system directories.
pub const CANONICAL_MACOS_PATH: &str =
    "$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin";

/// Escapes XML character data (`&`, `<`, `>`, `"`, `'`) for safe macOS `launchd` `.plist` generation.
#[cfg(test)]
pub fn xml_escape_plist_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 16);
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Renders an XML-escaped macOS `launchd` plist for `com.rustmesh.node` (supporting both user
/// `LaunchAgents` and headless system `LaunchDaemons` with optional `UserName`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn render_macos_launchd_plist_xml(
    home_dir: &str,
    bin_path: &str,
    ticket_path: &str,
    log_path: &str,
    max_vram_pct: u8,
    start_rpc: bool,
    auto_openai: bool,
    daemon_user_name: Option<&str>,
) -> String {
    let vram = max_vram_pct.clamp(30, 95);
    let resolved_path = format!(
        "{home_dir}/.local/bin:{home_dir}/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin"
    );
    let h_esc = xml_escape_plist_str(home_dir);
    let b_esc = xml_escape_plist_str(bin_path);
    let t_esc = xml_escape_plist_str(ticket_path);
    let l_esc = xml_escape_plist_str(log_path);
    let p_esc = xml_escape_plist_str(&resolved_path);
    let user_kv = match daemon_user_name.map(str::trim).filter(|u| !u.is_empty()) {
        Some(u) => format!("<key>UserName</key><string>{}</string>", xml_escape_plist_str(u)),
        None => String::new(),
    };
    let rpc_el = if start_rpc {
        "<string>--start-rpc</string>"
    } else {
        ""
    };
    let oai_el = if auto_openai {
        "<string>--auto-openai</string>"
    } else {
        ""
    };
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?><!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\"><plist version=\"1.0\"><dict><key>Label</key><string>com.rustmesh.node</string>{user_kv}<key>EnvironmentVariables</key><dict><key>RUSTMESH_SUPERVISED</key><string>1</string><key>HOME</key><string>{h_esc}</string><key>PATH</key><string>{p_esc}</string></dict><key>ProgramArguments</key><array><string>{b_esc}</string><string>join</string><string>--ticket-file</string><string>{t_esc}</string><string>--max-vram-pct</string><string>{vram}</string>{rpc_el}{oai_el}<string>--reconnect</string></array><key>StandardOutPath</key><string>{l_esc}</string><key>StandardErrorPath</key><string>{l_esc}</string><key>ThrottleInterval</key><integer>5</integer><key>RunAtLoad</key><true/><key>KeepAlive</key><true/></dict></plist>"
    )
}

/// Returns `true` when `target_host` is a globally routable public WAN IP (not RFC1918 private,
/// loopback, link-local, or Tailscale CGNAT `100.64.0.0/10`).
pub fn is_public_wan_host(target_host: &str) -> bool {
    match target_host.trim().parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => {
            !v4.is_private()
                && !v4.is_loopback()
                && !v4.is_link_local()
                && !v4.is_unspecified()
                && !v4.is_broadcast()
                && !v4.is_multicast()
                && !is_tailscale_cgnat_ip(v4)
        }
        Ok(IpAddr::V6(v6)) => {
            !v6.is_loopback()
                && !v6.is_unspecified()
                && !v6.is_multicast()
                && !v6.is_unicast_link_local()
                && !v6.is_unique_local()
        }
        Err(_) => false,
    }
}

/// Returns `true` when the Hub's minted multi-route join ticket advertises at least one globally
/// routable public WAN IP (excluding RFC1918, loopback, link-local, and Tailscale CGNAT).
pub fn ticket_has_public_wan_route(ticket_file: &str) -> bool {
    for raw_line in ticket_file.lines() {
        let line = raw_line.trim();
        let addr_opt: Option<SocketAddr> = if let Some(rest) = line.strip_prefix("# Route:") {
            rest.split_once("->")
                .and_then(|(_, rhs)| rhs.split_whitespace().next())
                .and_then(|tok| tok.parse::<SocketAddr>().ok())
        } else if line.starts_with("rustmesh1:") {
            rustmesh_net::MeshJoinTicket::decode_and_verify(line, 0)
                .or_else(|_| {
                    let now = rustmesh_net::now_epoch_s();
                    rustmesh_net::MeshJoinTicket::decode_and_verify(line, now)
                })
                .ok()
                .and_then(|tkt| tkt.payload.hub_quic_addr.parse::<SocketAddr>().ok())
        } else {
            None
        };
        if let Some(sa) = addr_opt {
            if is_public_wan_host(&sa.ip().to_string()) {
                return true;
            }
        }
    }
    false
}

/// Extracts `RUSTMESH_REVERSE_CERT_PIN=<64-hex>` printed by a remote Reverse-Dial QUIC 1-click
/// deploy script.
pub fn extract_reverse_cert_pin(output: &str) -> Option<String> {
    for line in output.lines() {
        if let Some(idx) = line.find("RUSTMESH_REVERSE_CERT_PIN=") {
            let tail = &line[idx + "RUSTMESH_REVERSE_CERT_PIN=".len()..];
            let token: String = tail
                .trim()
                .chars()
                .take_while(|c| c.is_ascii_hexdigit())
                .collect();
            if token.len() == 64 {
                return Some(token.to_ascii_lowercase());
            }
        }
    }
    None
}

/// Checks if a 1-click deploy target `host` is a public WAN IPv4 address (e.g. headless Cloud Mac
/// or remote VPS) while the Hub's minted multi-route join ticket only contains RFC1918/link-local
/// LAN addresses without Tailscale or a public advertise address.
pub fn check_wan_target_lan_only_ticket_warning(
    target_host: &str,
    ticket_file: &str,
) -> Option<String> {
    let IpAddr::V4(target_v4) = target_host.trim().parse::<IpAddr>().ok()? else {
        return None;
    };
    if !is_public_wan_host(&target_v4.to_string()) {
        return None;
    }

    let mut route_ips: Vec<Ipv4Addr> = Vec::new();
    for raw_line in ticket_file.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("# Route:") {
            if let Some((_, rhs)) = rest.split_once("->") {
                let addr_tok = rhs.split_whitespace().next().unwrap_or("");
                if let Ok(SocketAddr::V4(sa)) = addr_tok.parse::<SocketAddr>() {
                    route_ips.push(*sa.ip());
                }
            }
        } else if line.starts_with("rustmesh1:") {
            if let Ok(tkt) = rustmesh_net::MeshJoinTicket::decode_and_verify(line, 0)
                .or_else(|_| {
                    let now = rustmesh_net::now_epoch_s();
                    rustmesh_net::MeshJoinTicket::decode_and_verify(line, now)
                })
            {
                if let Ok(SocketAddr::V4(sa)) = tkt.payload.hub_quic_addr.parse::<SocketAddr>() {
                    route_ips.push(*sa.ip());
                }
            }
        }
    }
    if route_ips.is_empty() {
        return None;
    }
    let has_tailscale_or_wan = route_ips.iter().any(|ip| {
        is_tailscale_cgnat_ip(*ip)
            || (!ip.is_private()
                && !ip.is_loopback()
                && !ip.is_link_local()
                && !ip.is_unspecified())
    });
    if has_tailscale_or_wan {
        None
    } else {
        Some(format!(
            "WAN_ROUTE_HINT: target '{target_v4}' is a public WAN IP, while the Hub join ticket only advertises private RFC1918/LAN routes without Tailscale. Connect Tailscale on both Hub and remote node (or set RUSTMESH_MESH_ADVERTISE_ADDR) so the remote peer can reach Hub QUIC."
        ))
    }
}

/// Parameters for 1-click cross-OS remote onboarding with automatic target-OS binary bootstrap.
#[derive(Debug, Clone)]
pub struct OneClickBootstrapConfig {
    pub os_family: String,
    pub release_base_url: String,
    pub version: String,
    pub max_vram_pct: u8,
    pub start_rpc: bool,
    pub auto_openai: bool,
    pub install_autostart: bool,
    pub bootstrap_if_missing: bool,
    /// When `Some(64-hex Hub Ed25519 pubkey)`, deploys the remote node in Hub-Initiated Outbound
    /// Reverse-Dial QUIC listener mode (`rustmesh-node listen --bind 0.0.0.0:<port> --allow-hub-pubkey <pk>`)
    /// so public/cloud peers connect straight to a NATted Hub without Tailscale or port-forwarding.
    pub reverse_dial_hub_pubkey_hex: Option<String>,
    /// UDP port bound by `rustmesh-node listen` when `reverse_dial_hub_pubkey_hex` is `Some` (default 11437).
    pub reverse_dial_port: u16,
}

/// Validates a release download base URL against shell metacharacters and plaintext HTTP MITM.
/// Requires `https://` by default (plaintext `http://` is permitted only when the operator
/// explicitly opts in via `RUSTMESH_ALLOW_HTTP_BOOTSTRAP=1` for an air-gapped mirror).
pub fn is_safe_release_base_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.len() > 256 {
        return false;
    }
    let allow_http = std::env::var("RUSTMESH_ALLOW_HTTP_BOOTSTRAP")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let scheme_ok = trimmed.starts_with("https://") || (allow_http && trimmed.starts_with("http://"));
    if !scheme_ok {
        return false;
    }
    trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, ':' | '/' | '.' | '-' | '_' | '~'))
}

/// Builds a strictly sanitized cross-OS remote onboarding script (Windows PowerShell, Linux POSIX
/// sh, or macOS POSIX sh) that downloads and fail-closed SHA-256 verifies `rustmesh-node` when
/// not yet installed on the target host, applies NIC/power hardening, writes the signed join
/// ticket (`0600`), configures boot persistence, and starts the encrypted QUIC peer agent.
pub fn build_cross_os_one_click_deploy_script(
    cfg: &OneClickBootstrapConfig,
    fresh_ticket_file: &str,
) -> Result<String, String> {
    let base_url = cfg.release_base_url.trim().trim_end_matches('/');
    if !is_safe_release_base_url(base_url) {
        return Err("Invalid release_base_url: must be an https:// URL with no shell metacharacters.".into());
    }
    let version = cfg.version.trim();
    if version.is_empty()
        || !version
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    {
        return Err("Invalid RustMesh version string for remote bootstrap.".into());
    }
    let b64_ticket = base64_encode_simple(fresh_ticket_file.as_bytes());
    let os_l = cfg.os_family.trim().to_ascii_lowercase();
    let vram = cfg.max_vram_pct.clamp(30, 95);
    let rpc_flag = if cfg.start_rpc { " --start-rpc" } else { "" };
    let oai_flag = if cfg.auto_openai { " --auto-openai" } else { "" };
    let reverse_dial_pk: Option<String> = match cfg
        .reverse_dial_hub_pubkey_hex
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(pk) => {
            if pk.len() != 64 || !pk.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(
                    "Invalid reverse_dial_hub_pubkey_hex: must be a 64-character hex Ed25519 public key."
                        .into(),
                );
            }
            Some(pk.to_ascii_lowercase())
        }
        None => None,
    };
    let reverse_port = if cfg.reverse_dial_port == 0 {
        11437
    } else {
        cfg.reverse_dial_port
    };

    if os_l.contains("win") {
        let dl_block = if cfg.bootstrap_if_missing {
            format!(
                "if(-not $bin){{$binDir=Join-Path $env:LOCALAPPDATA 'RustMesh\\bin';New-Item -ItemType Directory -Path $binDir -Force|Out-Null;$arch=if($env:PROCESSOR_ARCHITECTURE -match 'ARM64'){{'aarch64'}}else{{'x86_64'}};$arc=\"rustmesh-v{version}-windows-$arch.zip\";$tmp=Join-Path $env:TEMP ('rm-boot-'+[guid]::NewGuid().ToString('N'));New-Item -ItemType Directory -Path $tmp -Force|Out-Null;$zip=Join-Path $tmp $arc;$sums=Join-Path $tmp 'SHA256SUMS.txt';Invoke-WebRequest -UseBasicParsing -Uri \"{base_url}/$arc\" -OutFile $zip -EA Stop;Invoke-WebRequest -UseBasicParsing -Uri \"{base_url}/SHA256SUMS.txt\" -OutFile $sums -EA Stop;$line=(Get-Content $sums|Where-Object{{$_ -match ('\\s+' + [regex]::Escape($arc) + '$')}}|Select-Object -First 1);if(-not $line){{Remove-Item -Recurse -Force $tmp -EA SilentlyContinue;throw \"SHA256_ENTRY_MISSING:$arc\"}};$exp=($line -split '\\s+')[0].ToLowerInvariant();if($exp -notmatch '^[0-9a-f]{{64}}$'){{Remove-Item -Recurse -Force $tmp -EA SilentlyContinue;throw \"SHA256_FORMAT_INVALID:$arc\"}};$got=(Get-FileHash -Algorithm SHA256 -Path $zip).Hash.ToLowerInvariant();if($got -ne $exp){{Remove-Item -Recurse -Force $tmp -EA SilentlyContinue;throw \"SHA256_MISMATCH:$arc\"}};Expand-Archive -Path $zip -DestinationPath $tmp -Force;$found=Get-ChildItem -Path $tmp -Recurse -Filter 'rustmesh-node.exe'|Select-Object -First 1;if(-not $found){{Remove-Item -Recurse -Force $tmp -EA SilentlyContinue;throw 'BINARY_MISSING_IN_ARCHIVE'}};$bin=Join-Path $binDir 'rustmesh-node.exe';Copy-Item -Force $found.FullName $bin;Remove-Item -Recurse -Force $tmp -EA SilentlyContinue}};"
            )
        } else {
            String::new()
        };
        let (node_args, pin_emit_block) = if let Some(ref hub_pk) = reverse_dial_pk {
            (
                format!(
                    "listen --bind 0.0.0.0:{reverse_port} --allow-hub-pubkey {hub_pk} --max-vram-pct {vram}{rpc_flag}{oai_flag}"
                ),
                "try{$pinOut=(& $bin listen --print-cert-pin 2>$null|Select-String 'RUSTMESH_REVERSE_CERT_PIN='|Select-Object -First 1).Line;if($pinOut){Write-Output $pinOut}}catch{};",
            )
        } else {
            (
                format!(
                    "join --ticket-file `\"$ticketPath`\" --max-vram-pct {vram}{rpc_flag}{oai_flag} --reconnect"
                ),
                "",
            )
        };
        let autostart_block = if cfg.install_autostart {
            "$act=New-ScheduledTaskAction -Execute $bin -Argument $tArgs;$trg=New-ScheduledTaskTrigger -AtLogOn;$set=New-ScheduledTaskSettingsSet -Hidden -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1);Register-ScheduledTask -TaskName 'RustMesh-Node-AutoStart' -Action $act -Trigger $trg -Settings $set -Force -EA SilentlyContinue|Out-Null;Start-ScheduledTask -TaskName 'RustMesh-Node-AutoStart' -EA SilentlyContinue;Start-Sleep -Seconds 2;".to_string()
        } else {
            String::new()
        };
        Ok(format!(
            "$ErrorActionPreference='Stop';$raw=[Convert]::FromBase64String('{b64_ticket}');$d=Join-Path $env:LOCALAPPDATA 'RustMesh\\usb-node';New-Item -ItemType Directory -Path $d -Force|Out-Null;$ticketPath=Join-Path $d 'join-ticket.txt';[IO.File]::WriteAllBytes($ticketPath,$raw);$sysRm=Join-Path $env:SystemDrive 'RustMesh';if(Test-Path $sysRm){{[IO.File]::WriteAllBytes((Join-Path $sysRm 'join-ticket.txt'),$raw)}};$cands=@((Join-Path $env:LOCALAPPDATA 'RustMesh\\bin\\rustmesh-node.exe'),(Join-Path $env:LOCALAPPDATA 'RustMesh\\usb-node\\windows\\rustmesh-node.exe'),(Join-Path $sysRm 'windows\\rustmesh-node-live.exe'));$bin=($cands|Where-Object{{Test-Path $_}}|Select-Object -First 1);{dl_block}if(-not $bin){{throw 'RUSTMESH_NODE_NOT_INSTALLED'}};try{{& $bin harden|Out-Null}}catch{{}};{pin_emit_block}Get-Process -Name 'rustmesh-node*' -EA SilentlyContinue|Stop-Process -Force -EA SilentlyContinue;Start-Sleep -Milliseconds 400;$tArgs=\"{node_args}\";{autostart_block}if(-not (Get-Process -Name 'rustmesh-node*' -EA SilentlyContinue)){{try{{$r=Invoke-CimMethod Win32_Process Create @{{CommandLine=\"`\"$bin`\" $tArgs\"}};if($r.ReturnValue -ne 0){{throw $r.ReturnValue}}}}catch{{Start-Process -FilePath $bin -ArgumentList $tArgs -WindowStyle Hidden}}}};Write-Output 'RUSTMESH_ONE_CLICK_DEPLOY_OK'"
        ))
    } else if os_l.contains("mac") || os_l.contains("darwin") {
        let dl_block = if cfg.bootstrap_if_missing {
            format!(
                "if [ -z \"$BIN\" ]; then ARCH=$(uname -m); [ \"$ARCH\" = \"arm64\" ] && ARCH=aarch64; ARC=\"rustmesh-v{version}-macos-${{ARCH}}.tar.gz\"; TMP=$(mktemp -d); curl -fsSL \"{base_url}/${{ARC}}\" -o \"$TMP/$ARC\"; curl -fsSL \"{base_url}/SHA256SUMS.txt\" -o \"$TMP/SHA256SUMS.txt\" || {{ echo SHA256SUMS_DOWNLOAD_FAILED; rm -rf \"$TMP\"; exit 1; }}; EXP=$(tr -d '\\r' < \"$TMP/SHA256SUMS.txt\" | grep -E \"[[:space:]]${{ARC}}$\" | awk '{{print $1}}' | head -n1); [ \"${{#EXP}}\" -eq 64 ] || {{ echo SHA256_ENTRY_MISSING; rm -rf \"$TMP\"; exit 1; }}; GOT=$(shasum -a 256 \"$TMP/$ARC\" | awk '{{print $1}}'); [ \"$GOT\" = \"$EXP\" ] || {{ echo SHA256_MISMATCH; rm -rf \"$TMP\"; exit 1; }}; tar --no-same-owner --no-same-permissions -xzf \"$TMP/$ARC\" -C \"$TMP\"; FOUND=$(find \"$TMP\" -type f -name rustmesh-node | head -n1); [ -n \"$FOUND\" ] || {{ echo BINARY_MISSING; rm -rf \"$TMP\"; exit 1; }}; mkdir -p \"$HOME/.local/bin\"; rm -f \"$HOME/.local/bin/rustmesh-node\"; cp \"$FOUND\" \"$HOME/.local/bin/rustmesh-node\"; chmod 755 \"$HOME/.local/bin/rustmesh-node\"; xattr -dr com.apple.quarantine \"$HOME/.local/bin/rustmesh-node\" 2>/dev/null || true; codesign --force --sign - \"$HOME/.local/bin/rustmesh-node\" 2>/dev/null || true; BIN=\"$HOME/.local/bin/rustmesh-node\"; rm -rf \"$TMP\"; fi; "
            )
        } else {
            String::new()
        };
        let ticket_main = "$HOME/Library/Application Support/RustMesh/node/join-ticket.txt";
        let log_main = "$HOME/Library/Application Support/RustMesh/node/logs/rustmesh-node.log";
        let rpc_plist = if cfg.start_rpc { "<string>--start-rpc</string>" } else { "" };
        let oai_plist = if cfg.auto_openai { "<string>--auto-openai</string>" } else { "" };
        let (launch_cmd, prog_args_xml, pin_emit_block) = if let Some(ref hub_pk) = reverse_dial_pk {
            let bind_str = format!("0.0.0.0:{reverse_port}");
            (
                format!(
                    "\"$BIN\" listen --bind {bind_str} --allow-hub-pubkey {hub_pk} --max-vram-pct {vram}{rpc_flag}{oai_flag}"
                ),
                format!(
                    "<string>${{B_ESC}}</string><string>listen</string><string>--bind</string><string>{bind_str}</string><string>--allow-hub-pubkey</string><string>{hub_pk}</string><string>--max-vram-pct</string><string>{vram}</string>{rpc_plist}{oai_plist}"
                ),
                "PIN_LINE=$(\"$BIN\" listen --print-cert-pin 2>/dev/null | grep '^RUSTMESH_REVERSE_CERT_PIN=' | head -n1 || true); [ -n \"$PIN_LINE\" ] && printf '%s\\n' \"$PIN_LINE\"; ",
            )
        } else {
            (
                format!(
                    "\"$BIN\" join --ticket-file \"{ticket_main}\" --max-vram-pct {vram}{rpc_flag}{oai_flag} --reconnect"
                ),
                format!(
                    "<string>${{B_ESC}}</string><string>join</string><string>--ticket-file</string><string>${{T_ESC}}</string><string>--max-vram-pct</string><string>{vram}</string>{rpc_plist}{oai_plist}<string>--reconnect</string>"
                ),
                "",
            )
        };
        let autostart_block = if cfg.install_autostart {
            format!(
                "xml_esc() {{ printf '%s' \"$1\" | sed -e 's/&/\\&amp;/g' -e 's/</\\&lt;/g' -e 's/>/\\&gt;/g' -e 's/\"/\\&quot;/g' -e \"s/'/\\&apos;/g\"; }}; \
                 H_ESC=$(xml_esc \"$HOME\"); \
                 B_ESC=$(xml_esc \"$BIN\"); \
                 U_ESC=$(xml_esc \"$(id -un)\"); \
                 T_ESC=$(xml_esc \"{ticket_main}\"); \
                 L_ESC=$(xml_esc \"{log_main}\"); \
                 P_ESC=$(xml_esc \"{CANONICAL_MACOS_PATH}\"); \
                 AGENT_XML=\"<?xml version=\\\"1.0\\\" encoding=\\\"UTF-8\\\"?><!DOCTYPE plist PUBLIC \\\"-//Apple//DTD PLIST 1.0//EN\\\" \\\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\\\"><plist version=\\\"1.0\\\"><dict><key>Label</key><string>com.rustmesh.node</string><key>EnvironmentVariables</key><dict><key>RUSTMESH_SUPERVISED</key><string>1</string><key>HOME</key><string>${{H_ESC}}</string><key>PATH</key><string>${{P_ESC}}</string></dict><key>ProgramArguments</key><array>{prog_args_xml}</array><key>StandardOutPath</key><string>${{L_ESC}}</string><key>StandardErrorPath</key><string>${{L_ESC}}</string><key>ThrottleInterval</key><integer>5</integer><key>RunAtLoad</key><true/><key>KeepAlive</key><true/></dict></plist>\"; \
                 LAUNCHED=0; \
                 if [ \"$(id -u)\" -eq 0 ] || sudo -n true 2>/dev/null; then \
                   USER_KV=\"\"; \
                   DAEMON_XML=\"<?xml version=\\\"1.0\\\" encoding=\\\"UTF-8\\\"?><!DOCTYPE plist PUBLIC \\\"-//Apple//DTD PLIST 1.0//EN\\\" \\\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\\\"><plist version=\\\"1.0\\\"><dict><key>Label</key><string>com.rustmesh.node</string>${{USER_KV}}<key>EnvironmentVariables</key><dict><key>RUSTMESH_SUPERVISED</key><string>1</string><key>HOME</key><string>${{H_ESC}}</string><key>PATH</key><string>${{P_ESC}}</string></dict><key>ProgramArguments</key><array>{prog_args_xml}</array><key>StandardOutPath</key><string>${{L_ESC}}</string><key>StandardErrorPath</key><string>${{L_ESC}}</string><key>ThrottleInterval</key><integer>5</integer><key>RunAtLoad</key><true/><key>KeepAlive</key><true/></dict></plist>\"; \
                   TMP_D=$(mktemp); printf '%s\\n' \"$DAEMON_XML\" > \"$TMP_D\"; chmod 644 \"$TMP_D\"; \
                   SYS_PLIST=\"/Library/LaunchDaemons/com.rustmesh.node.plist\"; \
                   if [ \"$(id -u)\" -eq 0 ]; then \
                     mv -f \"$TMP_D\" \"$SYS_PLIST\" && chown root:wheel \"$SYS_PLIST\" 2>/dev/null || true; \
                     launchctl bootout system/com.rustmesh.node 2>/dev/null || true; \
                     if launchctl bootstrap system \"$SYS_PLIST\" 2>/dev/null && launchctl kickstart -k system/com.rustmesh.node 2>/dev/null; then LAUNCHED=1; fi; \
                   else \
                     if sudo -n mv -f \"$TMP_D\" \"$SYS_PLIST\" 2>/dev/null && sudo -n chown root:wheel \"$SYS_PLIST\" 2>/dev/null && sudo -n chmod 644 \"$SYS_PLIST\" 2>/dev/null; then \
                       sudo -n launchctl bootout system/com.rustmesh.node 2>/dev/null || true; \
                       if sudo -n launchctl bootstrap system \"$SYS_PLIST\" 2>/dev/null && sudo -n launchctl kickstart -k system/com.rustmesh.node 2>/dev/null; then LAUNCHED=1; fi; \
                     else rm -f \"$TMP_D\" 2>/dev/null || true; fi; \
                   fi; \
                 fi; \
                 if [ \"$LAUNCHED\" -eq 0 ]; then \
                   mkdir -p \"$HOME/Library/LaunchAgents\"; \
                   PLIST=\"$HOME/Library/LaunchAgents/com.rustmesh.node.plist\"; \
                   printf '%s\\n' \"$AGENT_XML\" > \"$PLIST\"; \
                   launchctl bootout \"gui/$(id -u)/com.rustmesh.node\" 2>/dev/null || true; \
                   if launchctl bootstrap \"gui/$(id -u)\" \"$PLIST\" 2>/dev/null && launchctl kickstart -k \"gui/$(id -u)/com.rustmesh.node\" 2>/dev/null; then \
                     LAUNCHED=1; \
                   else \
                     launchctl bootout \"user/$(id -u)/com.rustmesh.node\" 2>/dev/null || true; \
                     launchctl enable \"user/$(id -u)/com.rustmesh.node\" 2>/dev/null || true; \
                     if launchctl bootstrap \"user/$(id -u)\" \"$PLIST\" 2>/dev/null && launchctl kickstart -k \"user/$(id -u)/com.rustmesh.node\" 2>/dev/null; then \
                       LAUNCHED=1; \
                     fi; \
                   fi; \
                 fi; \
                 if [ \"$LAUNCHED\" -eq 0 ]; then (pkill -f 'rustmesh-node (join|listen)' 2>/dev/null || true; nohup {launch_cmd} >\"{log_main}\" 2>&1 </dev/null &); fi; "
            )
        } else {
            format!(
                "(pkill -f 'rustmesh-node (join|listen)' 2>/dev/null || true; nohup {launch_cmd} >\"{log_main}\" 2>&1 </dev/null &); "
            )
        };
        Ok(format!(
            "set -e; export PATH=\"{CANONICAL_MACOS_PATH}:$PATH\"; mkdir -p \"$HOME/Library/Application Support/RustMesh/node/logs\" \"$HOME/.rustmesh\" \"$HOME/.config/rustmesh\" \"$HOME/.local/bin\" \"$HOME/.local/state/rustmesh\"; chmod 700 \"$HOME/.rustmesh\" \"$HOME/.config/rustmesh\" \"$HOME/.local/state/rustmesh\"; printf '%s' '{b64_ticket}' | (base64 -D 2>/dev/null || base64 -d) > \"$HOME/.rustmesh/join-ticket.txt\"; cp -f \"$HOME/.rustmesh/join-ticket.txt\" \"{ticket_main}\"; cp -f \"$HOME/.rustmesh/join-ticket.txt\" \"$HOME/.config/rustmesh/join-ticket.txt\"; chmod 600 \"$HOME/.rustmesh/join-ticket.txt\" \"{ticket_main}\" \"$HOME/.config/rustmesh/join-ticket.txt\"; BIN=$(command -v rustmesh-node || ([ -x \"$HOME/.local/bin/rustmesh-node\" ] && echo \"$HOME/.local/bin/rustmesh-node\") || true); {dl_block}[ -n \"$BIN\" ] || {{ echo RUSTMESH_NODE_NOT_INSTALLED; exit 1; }}; xattr -dr com.apple.quarantine \"$BIN\" 2>/dev/null || true; codesign --force --sign - \"$BIN\" 2>/dev/null || true; \"$BIN\" harden >/dev/null 2>&1 || true; \"$BIN\" doctor --json >/dev/null 2>&1 || true; {pin_emit_block}{autostart_block}echo RUSTMESH_ONE_CLICK_DEPLOY_OK"
        ))
    } else {
        let dl_block = if cfg.bootstrap_if_missing {
            format!(
                "if [ -z \"$BIN\" ]; then ARCH=$(uname -m); [ \"$ARCH\" = \"arm64\" ] && ARCH=aarch64; ARC=\"rustmesh-v{version}-linux-${{ARCH}}.tar.gz\"; TMP=$(mktemp -d); curl -fsSL \"{base_url}/${{ARC}}\" -o \"$TMP/$ARC\"; curl -fsSL \"{base_url}/SHA256SUMS.txt\" -o \"$TMP/SHA256SUMS.txt\" || {{ echo SHA256SUMS_DOWNLOAD_FAILED; rm -rf \"$TMP\"; exit 1; }}; EXP=$(tr -d '\\r' < \"$TMP/SHA256SUMS.txt\" | grep -E \"[[:space:]]${{ARC}}$\" | awk '{{print $1}}' | head -n1); [ \"${{#EXP}}\" -eq 64 ] || {{ echo SHA256_ENTRY_MISSING; rm -rf \"$TMP\"; exit 1; }}; GOT=$(sha256sum \"$TMP/$ARC\" | awk '{{print $1}}'); [ \"$GOT\" = \"$EXP\" ] || {{ echo SHA256_MISMATCH; rm -rf \"$TMP\"; exit 1; }}; tar --no-same-owner --no-same-permissions -xzf \"$TMP/$ARC\" -C \"$TMP\"; FOUND=$(find \"$TMP\" -type f -name rustmesh-node | head -n1); [ -n \"$FOUND\" ] || {{ echo BINARY_MISSING; rm -rf \"$TMP\"; exit 1; }}; mkdir -p \"$HOME/.local/bin\"; rm -f \"$HOME/.local/bin/rustmesh-node\"; cp \"$FOUND\" \"$HOME/.local/bin/rustmesh-node\"; chmod +x \"$HOME/.local/bin/rustmesh-node\"; BIN=\"$HOME/.local/bin/rustmesh-node\"; rm -rf \"$TMP\"; fi; "
            )
        } else {
            String::new()
        };
        let (launch_cmd, exec_start_args, pin_emit_block) = if let Some(ref hub_pk) = reverse_dial_pk {
            let bind_str = format!("0.0.0.0:{reverse_port}");
            (
                format!(
                    "\"$BIN\" listen --bind {bind_str} --allow-hub-pubkey {hub_pk} --max-vram-pct {vram}{rpc_flag}{oai_flag}"
                ),
                format!(
                    "listen --bind {bind_str} --allow-hub-pubkey {hub_pk} --max-vram-pct {vram}{rpc_flag}{oai_flag}"
                ),
                "PIN_LINE=$(\"$BIN\" listen --print-cert-pin 2>/dev/null | grep '^RUSTMESH_REVERSE_CERT_PIN=' | head -n1 || true); [ -n \"$PIN_LINE\" ] && printf '%s\\n' \"$PIN_LINE\"; ",
            )
        } else {
            (
                format!(
                    "\"$BIN\" join --ticket-file \"$HOME/.rustmesh/join-ticket.txt\" --max-vram-pct {vram}{rpc_flag}{oai_flag} --reconnect"
                ),
                format!(
                    "join --ticket-file \\\"$HOME/.rustmesh/join-ticket.txt\\\" --max-vram-pct {vram}{rpc_flag}{oai_flag} --reconnect"
                ),
                "",
            )
        };
        let autostart_block = if cfg.install_autostart {
            format!(
                "mkdir -p \"$HOME/.config/systemd/user\"; printf '%s\\n' '[Unit]' 'Description=RustMesh Compute Node' 'After=network-online.target' '[Service]' 'Environment=\"RUSTMESH_SUPERVISED=1\"' 'Environment=\"PATH=%h/.local/bin:/usr/local/cuda/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin\"' \"ExecStart=\\\"$BIN\\\" {exec_start_args}\" 'Restart=always' 'RestartSec=5' '[Install]' 'WantedBy=default.target' > \"$HOME/.config/systemd/user/rustmesh-node.service\"; USER=\"${{USER:-$(id -un)}}\"; loginctl enable-linger \"$USER\" 2>/dev/null || true; (systemctl --user daemon-reload && systemctl --user enable --now rustmesh-node && systemctl --user restart rustmesh-node) 2>/dev/null || "
            )
        } else {
            String::new()
        };
        Ok(format!(
            "set -e; export XDG_RUNTIME_DIR=\"/run/user/$(id -u)\"; export PATH=\"$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:/opt/rocm/bin:/usr/local/bin:$PATH\"; mkdir -p \"$HOME/.local/share/rustmesh\" \"$HOME/.rustmesh\" \"$HOME/.config/rustmesh\" \"$HOME/.local/bin\" \"$HOME/.local/state/rustmesh\"; chmod 700 \"$HOME/.rustmesh\" \"$HOME/.config/rustmesh\" \"$HOME/.local/state/rustmesh\"; printf '%s' '{b64_ticket}' | base64 -d > \"$HOME/.rustmesh/join-ticket.txt\"; cp -f \"$HOME/.rustmesh/join-ticket.txt\" \"$HOME/.local/share/rustmesh/join-ticket.txt\"; cp -f \"$HOME/.rustmesh/join-ticket.txt\" \"$HOME/.config/rustmesh/join-ticket.txt\"; chmod 600 \"$HOME/.rustmesh/join-ticket.txt\" \"$HOME/.local/share/rustmesh/join-ticket.txt\" \"$HOME/.config/rustmesh/join-ticket.txt\"; BIN=$(command -v rustmesh-node || ([ -x \"$HOME/.local/bin/rustmesh-node\" ] && echo \"$HOME/.local/bin/rustmesh-node\") || true); {dl_block}[ -n \"$BIN\" ] || {{ echo RUSTMESH_NODE_NOT_INSTALLED; exit 1; }}; \"$BIN\" harden >/dev/null 2>&1 || true; \"$BIN\" doctor --json >/dev/null 2>&1 || true; {pin_emit_block}{autostart_block}(pkill -f 'rustmesh-node (join|listen)' 2>/dev/null || true; nohup {launch_cmd} >\"$HOME/.local/state/rustmesh/node.log\" 2>&1 </dev/null &); echo RUSTMESH_ONE_CLICK_DEPLOY_OK"
        ))
    }
}

fn format_scp_remote_spec(user: &str, host: &str, remote_path: &str) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("{user}@[{host}]:{remote_path}")
    } else {
        format!("{user}@{host}:{remote_path}")
    }
}

fn build_ssh_or_scp_common_args(
    is_scp: bool,
    port: u16,
    user: &str,
    key_path: Option<&str>,
    has_askpass: bool,
    connect_timeout_secs: u64,
) -> Vec<String> {
    let mut args = Vec::with_capacity(18);
    if has_askpass {
        args.push("-o".into());
        args.push("PreferredAuthentications=publickey,keyboard-interactive,password".into());
        args.push("-o".into());
        args.push("NumberOfPasswordPrompts=1".into());
    } else {
        args.push("-o".into());
        args.push("BatchMode=yes".into());
    }
    args.push("-o".into());
    args.push("StrictHostKeyChecking=accept-new".into());
    args.push("-o".into());
    args.push(format!("ConnectTimeout={connect_timeout_secs}"));
    args.push("-o".into());
    args.push("ServerAliveInterval=10".into());
    args.push("-o".into());
    args.push("ServerAliveCountMax=6".into());
    if is_scp {
        args.push("-P".into());
        args.push(port.to_string());
    } else {
        args.push("-p".into());
        args.push(port.to_string());
        args.push("-l".into());
        args.push(user.to_string());
    }
    if let Some(kp) = key_path {
        if is_safe_local_cred_file_path(kp) && Path::new(kp).is_file() {
            args.push("-i".into());
            args.push(kp.to_string());
        }
    }
    args
}

fn normalize_detected_unix_os_and_arch(
    uname_s: Option<&str>,
    uname_m: Option<&str>,
    fallback_os: &str,
) -> Option<(&'static str, &'static str)> {
    let os = match uname_s.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("darwin") => "macos",
        Some("linux") => "linux",
        _ => {
            let low = fallback_os.trim().to_ascii_lowercase();
            if low.contains("mac") || low.contains("darwin") {
                "macos"
            } else if low.contains("lin") {
                "linux"
            } else {
                return None;
            }
        }
    };
    let arch = match uname_m.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("arm64" | "aarch64") => "aarch64",
        Some("x86_64" | "amd64") => "x86_64",
        _ => {
            if os == "macos" {
                "aarch64"
            } else {
                "x86_64"
            }
        }
    };
    Some((os, arch))
}

struct TempFileCleanupGuard(PathBuf);
impl Drop for TempFileCleanupGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Packages `Cargo.toml`, `Cargo.lock` (when present), and `crates/` from the local RustMesh
/// workspace root into a clean temporary `.tar.gz` archive (excluding `target/`, `.git/`, secrets).
fn package_local_workspace_source_tarball(workspace_root: &Path, ts: u64) -> Result<PathBuf, String> {
    let tar_path = std::env::temp_dir().join(format!(
        "rustmesh-src-{}-{ts}.tar.gz",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tar_path);
    let mut args = vec![
        "--exclude=target".to_string(),
        "--exclude=.git".to_string(),
        "--exclude=*.key".to_string(),
        "--exclude=*.pem".to_string(),
        "--exclude=*.pfx".to_string(),
        "--exclude=.env*".to_string(),
        "-czf".to_string(),
        tar_path.to_string_lossy().to_string(),
        "Cargo.toml".to_string(),
    ];
    if workspace_root.join("Cargo.lock").is_file() {
        args.push("Cargo.lock".to_string());
    }
    args.push("crates".to_string());
    let tar_bin = resolve_native_system_tool("tar");
    let (ok, out) =
        spawn_hidden_output_with_timeout_and_env(&tar_bin, &args, &[], Some(workspace_root), 120)?;
    if !ok || !tar_path.is_file() {
        let _ = std::fs::remove_file(&tar_path);
        return Err(format!("Failed packaging RustMesh workspace source tarball: {out}"));
    }
    Ok(tar_path)
}

/// Executes a 1-click cross-OS remote onboarding over SSH (Windows/Linux/macOS) or WinRM
/// (Windows-to-Windows), automatically pushing cached Hub release binaries (Tier A), compiling
/// natively on remote & pulling compiled binaries back into Hub `releases/` (Tier B), or
/// downloading SHA-256 verified release archives (Tier C).
pub async fn execute_one_click_deploy_bootstrap_with_secret(
    transport: &str,
    host: &str,
    prof: &OobPeerProfile,
    cfg: &OneClickBootstrapConfig,
    fresh_ticket_file: &str,
    ssh_password: Option<&str>,
) -> OobExecOutcome {
    let clean_host = host.trim();
    if !is_safe_host_or_ip(clean_host) {
        return OobExecOutcome {
            dispatched_ok: false,
            verified_by_remote_ack: false,
            permanent_blocker: true,
            detail: "Invalid target host/IP for 1-click bootstrap deploy.".into(),
            suggested_admin_cmd: None,
            discovered_ip: None,
        };
    }
    let wan_hint = check_wan_target_lan_only_ticket_warning(clean_host, fresh_ticket_file);

    if transport.eq_ignore_ascii_case("winrm") {
        let remote_script = match build_cross_os_one_click_deploy_script(cfg, fresh_ticket_file) {
            Ok(s) => s,
            Err(e) => {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: e,
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            }
        };
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (clean_host, prof, remote_script, wan_hint);
            return OobExecOutcome {
                dispatched_ok: false,
                verified_by_remote_ack: false,
                permanent_blocker: true,
                detail: "WinRM 1-click deploy requires a Windows Hub; select SSH for Linux/macOS Hubs.".into(),
                suggested_admin_cmd: None,
                discovered_ip: None,
            };
        }
        #[cfg(target_os = "windows")]
        {
            let has_cred_file = prof
                .winrm_cred_path
                .as_deref()
                .map(str::trim)
                .filter(|s| is_safe_local_cred_file_path(s) && Path::new(s).is_file())
                .map(str::to_string);
            let cred_clause = if let Some(ref cred_path) = has_cred_file {
                format!("$cred=Import-Clixml -Path '{cred_path}'; $icArgs['Credential']=$cred; ")
            } else {
                String::new()
            };
            let port_clause = if prof.winrm_port != 5985 {
                let ssl = if prof.winrm_port == 5986 { "$icArgs['UseSSL']=$true; " } else { "" };
                format!("$icArgs['Port']={}; {ssl}", prof.winrm_port)
            } else {
                String::new()
            };
            let b64_script = base64_encode_simple(remote_script.as_bytes());
            let ps_outer = format!(
                "$ErrorActionPreference='Stop'; try {{ $th=(Get-Item WSMan:\\localhost\\Client\\TrustedHosts -ErrorAction SilentlyContinue).Value; if ($th -notlike '*{clean_host}*' -and $th -ne '*') {{ Set-Item WSMan:\\localhost\\Client\\TrustedHosts -Value '{clean_host}' -Concatenate -Force -ErrorAction SilentlyContinue }} }} catch {{}}; $so=New-PSSessionOption -OpenTimeout 8000 -OperationTimeout 90000; $icArgs=@{{ ComputerName='{clean_host}'; SessionOption=$so; ArgumentList=@('{b64_script}') }}; {port_clause}{cred_clause}Invoke-Command @icArgs -ScriptBlock {{ param($sb64) $code=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($sb64)); Invoke-Expression $code }}"
            );
            let args = vec![
                "-NoProfile".into(),
                "-NonInteractive".into(),
                "-WindowStyle".into(),
                "Hidden".into(),
                "-Command".into(),
                ps_outer,
            ];
            let hint_opt = wan_hint.clone();
            return match tokio::task::spawn_blocking(move || spawn_hidden_output_with_timeout("powershell.exe", &args, 120)).await {
                Ok(Ok((ok, out))) => {
                    let mut msg = if ok {
                        format!("WinRM cross-OS bootstrap deploy succeeded on {clean_host}: {out}")
                    } else {
                        format!("WinRM deploy on {clean_host} returned error: {out}")
                    };
                    if let Some(h) = hint_opt {
                        msg.push_str(&format!(" [{h}]"));
                    }
                    OobExecOutcome {
                        dispatched_ok: ok,
                        verified_by_remote_ack: ok && out.contains("RUSTMESH_ONE_CLICK_DEPLOY_OK"),
                        permanent_blocker: !ok,
                        detail: msg,
                        suggested_admin_cmd: None,
                        discovered_ip: None,
                    }
                }
                Ok(Err(e)) => OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: e,
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
                Err(e) => OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: format!("WinRM deploy task error: {e}"),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
            };
        }
    }

    let Some(user) = prof.ssh_user.as_deref().map(str::trim).filter(|u| is_safe_ssh_user(u)) else {
        return OobExecOutcome {
            dispatched_ok: false,
            verified_by_remote_ack: false,
            permanent_blocker: true,
            detail: "SSH 1-click deploy requires a valid username.".into(),
            suggested_admin_cmd: None,
            discovered_ip: None,
        };
    };

    let host_owned = clean_host.to_string();
    let user_owned = user.to_string();
    let prof_cloned = prof.clone();
    let cfg_cloned = cfg.clone();
    let ticket_owned = fresh_ticket_file.to_string();
    let pass_owned = ssh_password
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    match tokio::task::spawn_blocking(move || -> Result<OobExecOutcome, String> {
        // RAII guard ensures the single-use temp askpass script is deleted immediately on exit!
        let askpass_guard = match pass_owned.as_deref() {
            Some(pw) => Some(EphemeralSshAskpassGuard::create(pw)?),
            None => None,
        };
        let extra_envs = askpass_guard
            .as_ref()
            .map(EphemeralSshAskpassGuard::env_pairs)
            .unwrap_or_default();
        let has_askpass = askpass_guard.is_some();

        let managed_keypair = ensure_hub_managed_oob_ssh_keypair();
        let effective_key_path: Option<String> = prof_cloned
            .ssh_key_path
            .as_deref()
            .map(str::trim)
            .filter(|s| is_safe_local_cred_file_path(s) && Path::new(s).is_file())
            .map(str::to_string)
            .or_else(|| {
                managed_keypair
                    .as_ref()
                    .map(|(priv_p, _)| priv_p.to_string_lossy().to_string())
            });

        let ssh_bin = resolve_native_system_tool("ssh");
        let scp_bin = resolve_native_system_tool("scp");
        let mut effective_cfg = cfg_cloned.clone();
        let mut tier_notes: Vec<String> = Vec::new();

        // Step 1: On POSIX targets (or non-Windows targets), probe `uname -s`/`uname -m`,
        // check `rustmesh-node`, and automatically enroll Hub's `~/.ssh/rustmesh_oob_ed25519.pub`
        // into remote `~/.ssh/authorized_keys` (`0700` / `0600`) so subsequent `scp` & OOB heals
        // run passwordlessly!
        let requested_win = effective_cfg.os_family.to_ascii_lowercase().contains("win");
        if !requested_win {
            let enroll_snippet = if let Some((_, ref pub_line)) = managed_keypair {
                let b64_pub = base64_encode_simple(pub_line.as_bytes());
                format!(
                    "umask 077; mkdir -p \"$HOME/.ssh\" && chmod 700 \"$HOME/.ssh\"; \
                     PUB_LINE=$(printf '%s' '{b64_pub}' | (base64 -D 2>/dev/null || base64 -d)); \
                     touch \"$HOME/.ssh/authorized_keys\" && chmod 600 \"$HOME/.ssh/authorized_keys\"; \
                     grep -qxF \"$PUB_LINE\" \"$HOME/.ssh/authorized_keys\" 2>/dev/null || printf '%s\\n' \"$PUB_LINE\" >> \"$HOME/.ssh/authorized_keys\"; "
                )
            } else {
                String::new()
            };
            let probe_cmd = format!(
                "{enroll_snippet}export PATH=\"{CANONICAL_MACOS_PATH}:$PATH\"; \
                 echo \"RM_UNAME_S=$(uname -s 2>/dev/null || echo unknown)\"; \
                 echo \"RM_UNAME_M=$(uname -m 2>/dev/null || echo unknown)\"; \
                 if command -v rustmesh-node >/dev/null 2>&1 || [ -x \"$HOME/.local/bin/rustmesh-node\" ]; then echo \"RM_HAS_NODE=1\"; else echo \"RM_HAS_NODE=0\"; fi"
            );
            let mut probe_args = build_ssh_or_scp_common_args(
                false,
                prof_cloned.ssh_port,
                &user_owned,
                effective_key_path.as_deref(),
                has_askpass,
                8,
            );
            probe_args.push("--".into());
            probe_args.push(host_owned.clone());
            probe_args.push(probe_cmd);

            let (probe_ok, probe_out) = spawn_hidden_output_with_timeout_and_env(
                &ssh_bin,
                &probe_args,
                &extra_envs,
                None,
                25,
            )?;
            if !probe_ok {
                let mut detail = format!("SSH deploy on {host_owned} returned error: {probe_out}");
                if let Some(ref h) = wan_hint {
                    detail.push_str(&format!(" [{h}]"));
                }
                return Ok(OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: probe_out.contains("Permission denied")
                        || probe_out.contains("Host key verification failed"),
                    detail,
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                });
            }
            if managed_keypair.is_some() {
                tier_notes.push("enrolled_oob_ed25519_key".to_string());
            }

            let mut uname_s: Option<String> = None;
            let mut uname_m: Option<String> = None;
            let mut remote_has_node = false;
            for line in probe_out.lines() {
                let trimmed = line.trim();
                if let Some(v) = trimmed.strip_prefix("RM_UNAME_S=") {
                    uname_s = Some(v.trim().to_string());
                } else if let Some(v) = trimmed.strip_prefix("RM_UNAME_M=") {
                    uname_m = Some(v.trim().to_string());
                } else if trimmed == "RM_HAS_NODE=1" {
                    remote_has_node = true;
                }
            }

            if let Some((det_os, det_arch)) = normalize_detected_unix_os_and_arch(
                uname_s.as_deref(),
                uname_m.as_deref(),
                &effective_cfg.os_family,
            ) {
                effective_cfg.os_family = det_os.to_string();
                let ts = rustmesh_net::now_epoch_s();

                let is_safe_remote_stage_dir = |raw: &str| -> bool {
                    let p = raw.trim();
                    !p.is_empty()
                        && p.len() <= 256
                        && p.starts_with('/')
                        && !p.contains("..")
                        && p.contains("/.cache/rustmesh/")
                        && p.chars()
                            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-'))
                };

                // Tier A (3s Hub Binary Push): if Hub `<install_dir>/releases/rustmesh-node-{os}-{arch}`
                // exists, push it into a private `umask 077` `mktemp -d` under `$HOME/.cache/rustmesh`
                // and atomically install into `$HOME/.local/bin/rustmesh-node`!
                if let Some(cached_hub_bin) = crate::routes_mesh::resolve_hub_cached_release_binary(
                    det_os,
                    det_arch,
                    "rustmesh-node",
                ) {
                    let mut mk_args = build_ssh_or_scp_common_args(
                        false,
                        prof_cloned.ssh_port,
                        &user_owned,
                        effective_key_path.as_deref(),
                        has_askpass,
                        10,
                    );
                    mk_args.push("--".into());
                    mk_args.push(host_owned.clone());
                    mk_args.push(
                        "set -e; umask 077; mkdir -p \"$HOME/.cache/rustmesh\"; mktemp -d \"$HOME/.cache/rustmesh/tier_a.XXXXXX\""
                            .to_string(),
                    );
                    if let Ok((true, stage_out)) = spawn_hidden_output_with_timeout_and_env(
                        &ssh_bin,
                        &mk_args,
                        &extra_envs,
                        None,
                        20,
                    ) {
                        let remote_stage_dir = stage_out.lines().last().unwrap_or("").trim().to_string();
                        if is_safe_remote_stage_dir(&remote_stage_dir) {
                            let remote_tmp = format!("{remote_stage_dir}/rustmesh-node");
                            let mut scp_args = build_ssh_or_scp_common_args(
                                true,
                                prof_cloned.ssh_port,
                                &user_owned,
                                effective_key_path.as_deref(),
                                has_askpass,
                                10,
                            );
                            scp_args.push(cached_hub_bin.to_string_lossy().to_string());
                            scp_args.push(format_scp_remote_spec(
                                &user_owned,
                                &host_owned,
                                &remote_tmp,
                            ));
                            if let Ok((true, _)) = spawn_hidden_output_with_timeout_and_env(
                                &scp_bin,
                                &scp_args,
                                &extra_envs,
                                None,
                                180,
                            ) {
                                let sign_clause = if det_os == "macos" {
                                    format!(
                                        "xattr -dr com.apple.quarantine \"{remote_tmp}\" 2>/dev/null || true; codesign --force --sign - \"{remote_tmp}\" 2>/dev/null || true; "
                                    )
                                } else {
                                    String::new()
                                };
                                let install_cmd = format!(
                                    "set -e; trap 'rm -rf \"{remote_stage_dir}\"' EXIT; mkdir -p \"$HOME/.local/bin\"; chmod 755 \"{remote_tmp}\"; {sign_clause}mv -f \"{remote_tmp}\" \"$HOME/.local/bin/rustmesh-node\"; echo TIER_A_OK"
                                );
                                let mut mv_args = build_ssh_or_scp_common_args(
                                    false,
                                    prof_cloned.ssh_port,
                                    &user_owned,
                                    effective_key_path.as_deref(),
                                    has_askpass,
                                    10,
                                );
                                mv_args.push("--".into());
                                mv_args.push(host_owned.clone());
                                mv_args.push(install_cmd);
                                if let Ok((true, out_mv)) = spawn_hidden_output_with_timeout_and_env(
                                    &ssh_bin,
                                    &mv_args,
                                    &extra_envs,
                                    None,
                                    30,
                                ) {
                                    if out_mv.contains("TIER_A_OK") {
                                        remote_has_node = true;
                                        tier_notes.push(format!(
                                            "tier_a_hub_binary_push={det_os}-{det_arch}"
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }

                // Tier B (Automatic Source-Sync + Native Remote `cargo build --release` + Isolated Cache):
                // When `rustmesh-node` is not yet on the remote machine AND Hub `releases/` is missing
                // `rustmesh-node-{os}-{arch}`, build natively inside a private `umask 077` `mktemp -d`
                // under `$HOME/.cache/rustmesh` using `--no-same-owner --no-same-permissions`.
                // Pulled artifacts are staged ONLY into an isolated `remote-builds/` cache directory and
                // NEVER overwrite trusted OTA Hub `releases/` binaries without explicit operator verification.
                if !remote_has_node && effective_cfg.bootstrap_if_missing {
                    if let Some(ws_root) = locate_rustmesh_workspace_root() {
                        if let Ok(local_tar) = package_local_workspace_source_tarball(&ws_root, ts) {
                            let _tar_cleanup = TempFileCleanupGuard(local_tar.clone());
                            let mut mk_build_args = build_ssh_or_scp_common_args(
                                false,
                                prof_cloned.ssh_port,
                                &user_owned,
                                effective_key_path.as_deref(),
                                has_askpass,
                                10,
                            );
                            mk_build_args.push("--".into());
                            mk_build_args.push(host_owned.clone());
                            mk_build_args.push(
                                "set -e; umask 077; mkdir -p \"$HOME/.cache/rustmesh\"; mktemp -d \"$HOME/.cache/rustmesh/build.XXXXXX\""
                                    .to_string(),
                            );
                            if let Ok((true, build_dir_out)) =
                                spawn_hidden_output_with_timeout_and_env(
                                    &ssh_bin,
                                    &mk_build_args,
                                    &extra_envs,
                                    None,
                                    20,
                                )
                            {
                                let remote_build_dir =
                                    build_dir_out.lines().last().unwrap_or("").trim().to_string();
                                if is_safe_remote_stage_dir(&remote_build_dir) {
                                    let remote_tar = format!("{remote_build_dir}/src.tar.gz");
                                    let mut scp_src_args = build_ssh_or_scp_common_args(
                                        true,
                                        prof_cloned.ssh_port,
                                        &user_owned,
                                        effective_key_path.as_deref(),
                                        has_askpass,
                                        10,
                                    );
                                    scp_src_args.push(local_tar.to_string_lossy().to_string());
                                    scp_src_args.push(format_scp_remote_spec(
                                        &user_owned,
                                        &host_owned,
                                        &remote_tar,
                                    ));
                                    if let Ok((true, _)) = spawn_hidden_output_with_timeout_and_env(
                                        &scp_bin,
                                        &scp_src_args,
                                        &extra_envs,
                                        None,
                                        180,
                                    ) {
                                        let mac_sign = if det_os == "macos" {
                                            "xattr -dr com.apple.quarantine \"$TMP_OUT\" 2>/dev/null || true; codesign --force --sign - \"$TMP_OUT\" 2>/dev/null || true; "
                                        } else {
                                            ""
                                        };
                                        let build_cmd = format!(
                                            "set -e; umask 077; export PATH=\"{CANONICAL_MACOS_PATH}:$PATH\"; \
                                             BUILD_DIR=\"{remote_build_dir}\"; \
                                             trap 'rm -rf \"$BUILD_DIR\"' EXIT; \
                                             tar --no-same-owner --no-same-permissions -xzf \"{remote_tar}\" -C \"$BUILD_DIR\"; \
                                             rm -f \"{remote_tar}\"; \
                                             if ! command -v cargo >/dev/null 2>&1; then \
                                               curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; \
                                               export PATH=\"$HOME/.cargo/bin:$PATH\"; \
                                             fi; \
                                             cd \"$BUILD_DIR\"; \
                                             cargo build --release -p rustmesh_node -p rustmesh_tray -p rustmesh_daemon; \
                                             mkdir -p \"$HOME/.local/bin\"; \
                                             for B in rustmesh-node rustmesh-tray rustmesh-daemon; do \
                                               if [ -f \"$BUILD_DIR/target/release/$B\" ]; then \
                                                 TMP_OUT=\"$HOME/.local/bin/.$B.tmp.$$\"; \
                                                 cp -f \"$BUILD_DIR/target/release/$B\" \"$TMP_OUT\"; \
                                                 chmod 755 \"$TMP_OUT\"; \
                                                 {mac_sign}mv -f \"$TMP_OUT\" \"$HOME/.local/bin/$B\"; \
                                               fi; \
                                             done; \
                                             echo RUSTMESH_TIER_B_BUILD_OK"
                                        );
                                        let mut build_args = build_ssh_or_scp_common_args(
                                            false,
                                            prof_cloned.ssh_port,
                                            &user_owned,
                                            effective_key_path.as_deref(),
                                            has_askpass,
                                            10,
                                        );
                                        build_args.push("--".into());
                                        build_args.push(host_owned.clone());
                                        build_args.push(build_cmd);
                                        if let Ok((true, build_out)) =
                                            spawn_hidden_output_with_timeout_and_env(
                                                &ssh_bin,
                                                &build_args,
                                                &extra_envs,
                                                None,
                                                900,
                                            )
                                        {
                                            if build_out.contains("RUSTMESH_TIER_B_BUILD_OK") {
                                                tier_notes.push(format!(
                                                    "tier_b_native_remote_build={det_os}-{det_arch}"
                                                ));
                                                let hub_rel_dir =
                                                    crate::routes_mesh::canonical_hub_releases_write_dir();
                                                let remote_builds_dir = hub_rel_dir
                                                    .parent()
                                                    .filter(|p| !p.as_os_str().is_empty())
                                                    .map(|p| p.join("remote-builds"))
                                                    .unwrap_or_else(|| {
                                                        crate::runtime_dir_path()
                                                            .join("remote-builds")
                                                    });
                                                let _ = std::fs::create_dir_all(&remote_builds_dir);
                                                let mut pulled = 0usize;
                                                for comp in [
                                                    "rustmesh-node",
                                                    "rustmesh-tray",
                                                    "rustmesh-daemon",
                                                ] {
                                                    let tmp_local = remote_builds_dir.join(format!(
                                                        ".{comp}-{det_os}-{det_arch}.{ts}.tmp"
                                                    ));
                                                    let final_local = remote_builds_dir
                                                        .join(format!("{comp}-{det_os}-{det_arch}"));
                                                    let mut pull_args = build_ssh_or_scp_common_args(
                                                        true,
                                                        prof_cloned.ssh_port,
                                                        &user_owned,
                                                        effective_key_path.as_deref(),
                                                        has_askpass,
                                                        10,
                                                    );
                                                    pull_args.push(format_scp_remote_spec(
                                                        &user_owned,
                                                        &host_owned,
                                                        &format!(".local/bin/{comp}"),
                                                    ));
                                                    pull_args.push(
                                                        tmp_local.to_string_lossy().to_string(),
                                                    );
                                                    if let Ok((true, _)) =
                                                        spawn_hidden_output_with_timeout_and_env(
                                                            &scp_bin,
                                                            &pull_args,
                                                            &extra_envs,
                                                            None,
                                                            180,
                                                        )
                                                    {
                                                        if std::fs::metadata(&tmp_local)
                                                            .map(|m| m.len() > 0)
                                                            .unwrap_or(false)
                                                        {
                                                            let _ =
                                                                std::fs::remove_file(&final_local);
                                                            if std::fs::rename(
                                                                &tmp_local,
                                                                &final_local,
                                                            )
                                                            .is_ok()
                                                            {
                                                                pulled += 1;
                                                            }
                                                        }
                                                    }
                                                    let _ = std::fs::remove_file(&tmp_local);
                                                }
                                                if pulled > 0 {
                                                    tier_notes.push(format!(
                                                        "staged_unverified_remote_builds={pulled}"
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let remote_script =
            build_cross_os_one_click_deploy_script(&effective_cfg, &ticket_owned)?;
        let (final_ssh_cmd, stdin_payload) =
            if effective_cfg.os_family.to_ascii_lowercase().contains("win") {
                build_windows_ssh_powershell_dispatch(&remote_script)
            } else {
                (remote_script, None)
            };
        let mut args = build_ssh_or_scp_common_args(
            false,
            prof_cloned.ssh_port,
            &user_owned,
            effective_key_path.as_deref(),
            has_askpass,
            8,
        );
        args.push("--".into());
        args.push(host_owned.clone());
        args.push(final_ssh_cmd);

        let (ok, out) = if let Some(stdin_script) = stdin_payload {
            spawn_hidden_output_with_timeout_env_and_stdin(
                &ssh_bin,
                &args,
                &extra_envs,
                None,
                120,
                stdin_script.as_bytes(),
            )?
        } else {
            spawn_hidden_output_with_timeout_and_env(&ssh_bin, &args, &extra_envs, None, 120)?
        };
        let tier_summary = if tier_notes.is_empty() {
            String::new()
        } else {
            format!(" [{}]", tier_notes.join(", "))
        };
        let mut detail = if ok {
            format!("SSH cross-OS bootstrap deploy succeeded on {host_owned}{tier_summary}: {out}")
        } else {
            format!("SSH deploy on {host_owned}{tier_summary} returned error: {out}")
        };
        if let Some(h) = wan_hint {
            detail.push_str(&format!(" [{h}]"));
        }
        Ok(OobExecOutcome {
            dispatched_ok: ok,
            verified_by_remote_ack: ok && out.contains("RUSTMESH_ONE_CLICK_DEPLOY_OK"),
            permanent_blocker: !ok
                && (out.contains("Permission denied")
                    || out.contains("Host key verification failed")),
            detail,
            suggested_admin_cmd: None,
            discovered_ip: None,
        })
    })
    .await
    {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(e)) => OobExecOutcome {
            dispatched_ok: false,
            verified_by_remote_ack: false,
            permanent_blocker: false,
            detail: e,
            suggested_admin_cmd: None,
            discovered_ip: None,
        },
        Err(e) => OobExecOutcome {
            dispatched_ok: false,
            verified_by_remote_ack: false,
            permanent_blocker: false,
            detail: format!("SSH deploy task error: {e}"),
            suggested_admin_cmd: None,
            discovered_ip: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_oob_selector_picks_winrm_ssh_tailscale_or_wol_without_llm() {
        let winrm_ready = OobReachabilityReport {
            target_ip: Some("169.254.12.34".into()),
            ssh_22_open: false,
            winrm_5985_open: true,
            rdp_3389_open: true,
            smb_445_open: true,
            is_tailscale_ip: false,
            wol_mac_available: true,
            ssh_profile_ready: false,
            winrm_profile_ready: true,
            ..Default::default()
        };
        assert_eq!(
            winrm_ready.select_best_auto_recovery_action(),
            Some("winrm_reconfigure_and_rejoin")
        );

        let ssh_ready = OobReachabilityReport {
            ssh_22_open: true,
            ssh_profile_ready: true,
            ..winrm_ready.clone()
        };
        assert_eq!(
            ssh_ready.select_best_auto_recovery_action(),
            Some("ssh_reconfigure_and_rejoin")
        );

        let powered_off_wol = OobReachabilityReport {
            target_ip: Some("192.168.1.50".into()),
            ssh_22_open: false,
            winrm_5985_open: false,
            rdp_3389_open: false,
            smb_445_open: false,
            is_tailscale_ip: false,
            wol_mac_available: true,
            ssh_profile_ready: false,
            winrm_profile_ready: false,
            ..Default::default()
        };
        assert_eq!(
            powered_off_wol.select_best_auto_recovery_action(),
            Some("wake_on_lan")
        );
        // When WOL is exhausted or local Hub NIC is faulted, never loop WOL!
        assert_eq!(
            powered_off_wol.select_best_auto_recovery_action_excluding(&["wake_on_lan".into()]),
            None
        );
        let nic_faulted = OobReachabilityReport {
            local_nic_fault: Some(LocalNicFault {
                adapter_name: "Intel(R) Ethernet Controller I226-V".into(),
                instance_id: "PCI\\TEST".into(),
                problem_code: "Code 3".into(),
                problem_desc: "CM_PROB_OUT_OF_MEMORY".into(),
                suggested_admin_cmd: "pnputil /restart-device \"PCI\\TEST\"".into(),
            }),
            ..powered_off_wol.clone()
        };
        assert_eq!(
            nic_faulted.select_best_auto_recovery_action(),
            Some("reset_local_network_adapter")
        );
    }

    #[test]
    fn wol_magic_packet_sends_valid_102_byte_payload_on_udp() {
        let mac = parse_mac_bytes("AA:BB:CC:11:22:33").unwrap();
        let pkt = build_wol_magic_packet(mac);
        assert_eq!(pkt.len(), 102);
        assert_eq!(&pkt[..6], &[0xFF; 6]);
        assert_eq!(&pkt[6..12], &mac);
        assert_eq!(&pkt[96..102], &mac);

        let rx = UdpSocket::bind("127.0.0.1:0").unwrap();
        rx.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let rx_addr = rx.local_addr().unwrap();
        let msg = send_wake_on_lan_packet("AA:BB:CC:11:22:33", Some(rx_addr)).unwrap();
        assert!(msg.contains("102-byte"));
        let mut buf = [0u8; 128];
        let (n, _) = rx.recv_from(&mut buf).unwrap();
        assert_eq!(n, 102);
        assert_eq!(&buf[..102], &pkt[..]);
    }

    #[test]
    fn oob_tcp_and_wol_plans_bypass_vpn_and_vm_switches_for_any_user_network() {
        let ifaces = vec![
            LocalIpv4Interface {
                ip: Ipv4Addr::new(10, 2, 0, 2),
                adapter_name: "Unknown adapter ProtonVPN".into(),
                is_virtual_or_vpn: true,
            },
            LocalIpv4Interface {
                ip: Ipv4Addr::new(169, 254, 10, 1),
                adapter_name: "Ethernet adapter VMware Network Adapter VMnet1".into(),
                is_virtual_or_vpn: true,
            },
            LocalIpv4Interface {
                ip: Ipv4Addr::new(169, 254, 12, 34),
                adapter_name: "Ethernet adapter Ethernet".into(),
                is_virtual_or_vpn: false,
            },
            LocalIpv4Interface {
                ip: Ipv4Addr::new(10, 20, 0, 15),
                adapter_name: "Wireless LAN adapter Wi-Fi".into(),
                is_virtual_or_vpn: false,
            },
            LocalIpv4Interface {
                ip: Ipv4Addr::new(100, 88, 4, 2),
                adapter_name: "Unknown adapter Tailscale".into(),
                is_virtual_or_vpn: true,
            },
        ];

        // Direct Ethernet peer picks physical 169.254.12.34 FIRST + OS fallback None (never VMnet1!)
        let eth_cands = select_oob_tcp_source_candidates(IpAddr::V4(Ipv4Addr::new(169, 254, 88, 99)), &ifaces);
        assert_eq!(eth_cands, vec![Some(Ipv4Addr::new(169, 254, 12, 34)), None]);

        // Custom 10.20.0.x LAN peer picks physical Wi-Fi 10.20.0.15 FIRST + OS fallback None (never ProtonVPN!)
        let lan_cands = select_oob_tcp_source_candidates(IpAddr::V4(Ipv4Addr::new(10, 20, 0, 55)), &ifaces);
        assert_eq!(lan_cands, vec![Some(Ipv4Addr::new(10, 20, 0, 15)), None]);

        // Cross-VLAN / non-matching subnet gracefully falls back to OS default route (None)
        let vlan_cands = select_oob_tcp_source_candidates(IpAddr::V4(Ipv4Addr::new(172, 16, 5, 9)), &ifaces);
        assert_eq!(vlan_cands, vec![None]);

        // Multi-NIC WOL plan broadcasts out BOTH physical NICs (Ethernet + Wi-Fi), never VPN/VMnet
        let wol_plan = build_wol_broadcast_plan(&ifaces);
        assert!(wol_plan.contains(&(Ipv4Addr::new(169, 254, 12, 34), SocketAddr::from((Ipv4Addr::BROADCAST, 9)))));
        assert!(wol_plan.contains(&(Ipv4Addr::new(169, 254, 12, 34), SocketAddr::from((Ipv4Addr::new(169, 254, 255, 255), 9)))));
        assert!(wol_plan.contains(&(Ipv4Addr::new(10, 20, 0, 15), SocketAddr::from((Ipv4Addr::BROADCAST, 9)))));
        assert!(wol_plan.contains(&(Ipv4Addr::new(10, 20, 0, 15), SocketAddr::from((Ipv4Addr::new(10, 20, 0, 255), 9)))));
        assert!(!wol_plan.iter().any(|(src, _)| *src == Ipv4Addr::new(10, 2, 0, 2)));
        assert!(!wol_plan.iter().any(|(src, _)| *src == Ipv4Addr::new(169, 254, 10, 1)));
    }

    #[tokio::test]
    async fn tcp_port_open_races_candidates_and_detects_live_listener() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let accept_task = tokio::spawn(async move {
            let _ = listener.accept().await;
        });
        assert!(tcp_port_open(IpAddr::V4(Ipv4Addr::LOCALHOST), port, &[]).await);
        accept_task.abort();
    }

    #[test]
    fn cross_os_one_click_deploy_script_bootstraps_verifies_sha256_and_blocks_injection() {
        let base_cfg = OneClickBootstrapConfig {
            os_family: "linux".into(),
            release_base_url: "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh/releases/latest/download".into(),
            version: "2.3.0".into(),
            max_vram_pct: 80,
            start_rpc: true,
            auto_openai: true,
            install_autostart: true,
            bootstrap_if_missing: true,
            reverse_dial_hub_pubkey_hex: None,
            reverse_dial_port: 11437,
        };
        let lin = build_cross_os_one_click_deploy_script(&base_cfg, "rustmesh1:test-ticket").unwrap();
        assert!(lin.contains("rustmesh-v2.3.0-linux-${ARCH}.tar.gz"));
        assert!(lin.contains("SHA256SUMS.txt") && lin.contains("sha256sum"));
        assert!(lin.contains("export XDG_RUNTIME_DIR=\"/run/user/$(id -u)\""));
        assert!(lin.contains("Environment=\"PATH=%h/.local/bin:/usr/local/cuda/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin\""));
        assert!(lin.contains("Environment=\"RUSTMESH_SUPERVISED=1\""));
        assert!(lin.contains("rm -f \"$HOME/.local/bin/rustmesh-node\""));
        assert!(lin.contains("\"$BIN\" harden"));
        assert!(lin.contains("systemctl --user"));
        assert!(lin.contains("RUSTMESH_ONE_CLICK_DEPLOY_OK"));

        let mut mac_cfg = base_cfg.clone();
        mac_cfg.os_family = "macos".into();
        let mac = build_cross_os_one_click_deploy_script(&mac_cfg, "rustmesh1:test-ticket").unwrap();
        assert!(mac.contains("rustmesh-v2.3.0-macos-${ARCH}.tar.gz"));
        assert!(mac.contains("shasum -a 256"));
        assert!(mac.contains("rm -f \"$HOME/.local/bin/rustmesh-node\""));
        assert!(mac.contains("xattr -dr com.apple.quarantine"));
        assert!(mac.contains("codesign --force --sign -"));
        assert!(mac.contains("doctor --json"));
        assert!(mac.contains("/Applications/Tailscale.app/Contents/MacOS"));
        assert!(mac.contains("$HOME/Library/Application Support/RustMesh/node/join-ticket.txt"));
        assert!(mac.contains("$HOME/.rustmesh/join-ticket.txt"));
        assert!(mac.contains("$HOME/.config/rustmesh/join-ticket.txt"));
        assert!(mac.contains("/Library/LaunchDaemons/com.rustmesh.node.plist"));
        assert!(mac.contains("system/com.rustmesh.node"));
        assert!(mac.contains("gui/$(id -u)"));
        assert!(mac.contains("user/$(id -u)"));
        assert!(mac.contains("<key>ThrottleInterval</key><integer>5</integer>"));
        assert!(mac.contains("<key>StandardOutPath</key>"));
        assert!(mac.contains("<key>StandardErrorPath</key>"));
        assert!(mac.contains("<key>RUSTMESH_SUPERVISED</key><string>1</string>"));
        assert!(mac.contains("/opt/homebrew/bin"));
        assert!(mac.contains("launchctl kickstart"));

        let mut win_cfg = base_cfg.clone();
        win_cfg.os_family = "windows".into();
        let win = build_cross_os_one_click_deploy_script(&win_cfg, "rustmesh1:test-ticket").unwrap();
        assert!(win.contains("rustmesh-v2.3.0-windows-$arch.zip"));
        assert!(win.contains("Get-FileHash -Algorithm SHA256"));
        assert!(win.contains("& $bin harden"));
        assert!(win.contains("Register-ScheduledTask"));

        // Reverse-Dial WAN 1-click mode across macOS, Linux, and Windows
        let mut rev_cfg = base_cfg.clone();
        rev_cfg.os_family = "macos".into();
        rev_cfg.reverse_dial_hub_pubkey_hex = Some("a".repeat(64));
        rev_cfg.reverse_dial_port = 11437;
        let rev_mac = build_cross_os_one_click_deploy_script(&rev_cfg, "rustmesh1:test-ticket").unwrap();
        assert!(rev_mac.contains("listen --print-cert-pin"));
        assert!(rev_mac.contains("<string>listen</string><string>--bind</string><string>0.0.0.0:11437</string>"));
        assert!(rev_mac.contains(&"a".repeat(64)));
        assert_eq!(
            extract_reverse_cert_pin(&format!("ok\nRUSTMESH_REVERSE_CERT_PIN={}\nRUSTMESH_ONE_CLICK_DEPLOY_OK", "b".repeat(64))),
            Some("b".repeat(64))
        );
        let mut bad_pk = rev_cfg;
        bad_pk.reverse_dial_hub_pubkey_hex = Some("not-a-pubkey; rm -rf /".into());
        assert!(build_cross_os_one_click_deploy_script(&bad_pk, "rustmesh1:test").is_err());

        // Reject shell injection in release_base_url or version
        let mut evil = base_cfg.clone();
        evil.release_base_url = "https://example.com/dl; rm -rf /".into();
        assert!(build_cross_os_one_click_deploy_script(&evil, "rustmesh1:test").is_err());
        let mut bad_ver = base_cfg;
        bad_ver.version = "2.3.0$(id)".into();
        assert!(build_cross_os_one_click_deploy_script(&bad_ver, "rustmesh1:test").is_err());
    }

    #[test]
    fn macos_ifconfig_parser_flags_fault_only_when_all_physical_en_ports_are_down() {
        let healthy_dual_port = "\
lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
\tinet 127.0.0.1 netmask 0xff000000
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tether aa:bb:cc:11:22:33
\tinet 192.168.1.42 netmask 0xffffff00 broadcast 192.168.1.255
\tstatus: active
en1: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tether aa:bb:cc:11:22:34
\tstatus: inactive
utun3: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1380
";
        assert!(parse_macos_ifconfig_nic_fault(healthy_dual_port).is_none());

        let all_down = "\
lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
\tinet 127.0.0.1 netmask 0xff000000
en0: flags=8822<BROADCAST,SMART,SIMPLEX,MULTICAST> mtu 1500
\tether aa:bb:cc:11:22:33
\tstatus: inactive
en1: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tstatus: inactive
";
        let fault = parse_macos_ifconfig_nic_fault(all_down).expect("must detect macOS NIC down");
        assert_eq!(fault.adapter_name, "en0");
        assert_eq!(fault.suggested_admin_cmd, "sudo ifconfig en0 up");
    }

    #[test]
    fn macos_plist_xml_escape_ephemeral_askpass_and_wan_route_hint_are_bulletproof() {
        let plist = render_macos_launchd_plist_xml(
            "/var/tmp/rm&acct",
            "/var/tmp/rm&acct/.local/bin/rustmesh-node",
            "/var/tmp/rm&acct/Library/Application Support/RustMesh/node/join-ticket.txt",
            "/var/tmp/rm&acct/Library/Application Support/RustMesh/node/logs/rustmesh-node.log",
            85,
            true,
            true,
            Some("acct<admin>"),
        );
        assert!(plist.contains("rm&amp;acct"));
        assert!(plist.contains("<key>UserName</key><string>acct&lt;admin&gt;</string>"));
        assert!(plist.contains("<key>ThrottleInterval</key><integer>5</integer>"));
        assert!(plist.contains("<key>StandardOutPath</key>"));
        assert!(plist.contains("<key>StandardErrorPath</key>"));
        assert!(plist.contains("/Applications/Tailscale.app/Contents/MacOS"));

        // Ephemeral SSH_ASKPASS guard never writes secret to disk and deletes helper on Drop
        let secret = "Ephem#Pass&99!";
        let helper_path = {
            let guard = EphemeralSshAskpassGuard::create(secret).unwrap();
            let p = guard.script_path().to_path_buf();
            assert!(p.is_file());
            let disk_txt = std::fs::read_to_string(&p).unwrap();
            assert!(
                !disk_txt.contains(secret),
                "SSH password must NEVER be written to disk in askpass script"
            );
            let envs = guard.env_pairs();
            assert!(envs.iter().any(|(k, v)| k == "SSH_ASKPASS_REQUIRE" && v == "force"));
            assert!(envs.iter().any(|(k, v)| k == "RUSTMESH_EPHEMERAL_SSH_PASS" && v == secret));
            p
        };
        assert!(
            !helper_path.exists(),
            "RAII Drop guard must immediately delete ephemeral askpass script"
        );

        // WAN IP target vs LAN-only ticket hint
        let lan_only_ticket = "# Route: lan -> 192.168.1.10:11436 (Hub: rmnode-hub)\n";
        let with_tailscale_ticket = "# Route: lan -> 192.168.1.10:11436 (Hub: rmnode-hub)\n# Route: tailscale_remote -> 100.88.1.2:11436 (Hub: rmnode-hub)\n";
        assert!(check_wan_target_lan_only_ticket_warning("203.0.113.42", lan_only_ticket).is_some());
        assert!(check_wan_target_lan_only_ticket_warning("203.0.113.42", with_tailscale_ticket).is_none());
        assert!(check_wan_target_lan_only_ticket_warning("192.168.1.50", lan_only_ticket).is_none());

        // Windows SMB fallback script stages canonical rustmesh-node.exe.staged + .sha256 + .blake3
        // and includes %LOCALAPPDATA%\RustMesh\bin in candidate install paths.
        let smb_script = build_windows_smb_ota_stage_script(
            "198.51.100.55",
            "cred.xml",
            "rustmesh-node-windows-x86_64.exe",
            "rustmesh-node.exe",
            &"a".repeat(64),
            &"b".repeat(64),
            "operator",
        );
        assert!(smb_script.contains("rustmesh-node.exe.staged"));
        assert!(smb_script.contains("'.sha256'"));
        assert!(smb_script.contains("'.blake3'"));
        assert!(smb_script.contains("AppData\\Local\\RustMesh\\bin"));
        assert!(smb_script.contains("AppData\\Local\\RustMesh\\usb-node"));
        assert!(smb_script.contains("Move-Item -Force -LiteralPath $tmp -Destination $staged"));
    }

    #[test]
    fn remote_bootstrap_hardens_windows_task_linux_linger_sha256_anchoring_smb_all_dirs_and_ssh_stdin() {
        let base_cfg = OneClickBootstrapConfig {
            os_family: "windows".into(),
            release_base_url: "https://example.invalid/rustmesh/releases/latest/download".into(),
            version: "2.5.0".into(),
            max_vram_pct: 80,
            start_rpc: true,
            auto_openai: false,
            install_autostart: true,
            bootstrap_if_missing: true,
            reverse_dial_hub_pubkey_hex: None,
            reverse_dial_port: 11437,
        };

        // 1 & 2. Windows Scheduled Task disables 72h limit, keeps Start-ScheduledTask inside
        //        autostart_block, and sleeps 2s before the duplicate-process fallback check.
        let win_auto =
            build_cross_os_one_click_deploy_script(&base_cfg, "rustmesh1:short-ticket").unwrap();
        assert!(
            win_auto.contains("-ExecutionTimeLimit ([TimeSpan]::Zero)"),
            "Windows task settings must disable the 72h execution time limit"
        );
        let start_task_pos = win_auto
            .find("Start-ScheduledTask -TaskName 'RustMesh-Node-AutoStart'")
            .expect("autostart=true must start the scheduled task");
        let sleep_pos = win_auto
            .find("Start-Sleep -Seconds 2;")
            .expect("autostart=true must sleep 2s before fallback process check");
        let fallback_pos = win_auto
            .find("if(-not (Get-Process -Name 'rustmesh-node*'")
            .expect("must include fallback Get-Process check");
        assert!(
            start_task_pos < sleep_pos && sleep_pos < fallback_pos,
            "Start-ScheduledTask -> Start-Sleep -Seconds 2 -> Get-Process fallback ordering required"
        );
        assert!(
            win_auto.contains("Invoke-CimMethod Win32_Process Create"),
            "Windows SSH fallback must detach via Win32_Process.Create so OpenSSH job teardown cannot kill rustmesh-node"
        );

        let mut win_no_auto_cfg = base_cfg.clone();
        win_no_auto_cfg.install_autostart = false;
        let win_no_auto =
            build_cross_os_one_click_deploy_script(&win_no_auto_cfg, "rustmesh1:short-ticket")
                .unwrap();
        assert!(
            !win_no_auto.contains("Register-ScheduledTask"),
            "install_autostart=false must not register a scheduled task"
        );
        assert!(
            !win_no_auto.contains("Start-ScheduledTask"),
            "install_autostart=false must NEVER launch a stale scheduled task"
        );

        // 3. Linux systemd --user enables linger and quotes both "$BIN" and join-ticket path.
        let mut lin_cfg = base_cfg.clone();
        lin_cfg.os_family = "linux".into();
        let lin_script =
            build_cross_os_one_click_deploy_script(&lin_cfg, "rustmesh1:short-ticket").unwrap();
        assert!(
            lin_script.contains("loginctl enable-linger \"$USER\" 2>/dev/null || true"),
            "Linux systemd setup must enable user linger"
        );
        assert!(
            lin_script.contains("\"ExecStart=\\\"$BIN\\\" join --ticket-file \\\"$HOME/.rustmesh/join-ticket.txt\\\""),
            "Linux systemd ExecStart must quote both $BIN and join-ticket path: {lin_script}"
        );

        // 4. SHA256SUMS.txt matching is strictly whitespace+EOL anchored across ALL 3 OSes.
        assert!(
            win_auto.contains("-match ('\\s+' + [regex]::Escape($arc) + '$')"),
            "Windows SHA256SUMS matching must anchor to whitespace + EOL"
        );
        assert!(
            lin_script.contains("grep -E \"[[:space:]]${ARC}$\""),
            "Linux SHA256SUMS matching must anchor to whitespace + EOL"
        );
        assert!(!lin_script.contains("grep -F \"${ARC}\""));
        let mut mac_cfg = base_cfg.clone();
        mac_cfg.os_family = "macos".into();
        let mac_script =
            build_cross_os_one_click_deploy_script(&mac_cfg, "rustmesh1:short-ticket").unwrap();
        assert!(
            mac_script.contains("grep -E \"[[:space:]]${ARC}$\""),
            "macOS SHA256SUMS matching must anchor to whitespace + EOL"
        );
        assert!(!mac_script.contains("grep -F \"${ARC}\""));

        // 5. Windows SMB OTA stages .staged + .sha256 + .blake3 + restart-now.flag into EVERY
        //    matching candidate directory (never `break`ing on the first match!).
        let smb_script = build_windows_smb_ota_stage_script(
            "198.51.100.77",
            "cred.xml",
            "rustmesh-node-windows-x86_64.exe",
            "rustmesh-node.exe",
            &"a".repeat(64),
            &"b".repeat(64),
            "operator",
        );
        assert!(
            !smb_script.contains("break"),
            "SMB OTA script must NOT break on the first candidate dir"
        );
        assert!(smb_script.contains("foreach ($h in $hits)"));
        assert!(smb_script.contains("Set-Content -Path (Join-Path $dir 'restart-now.flag')"));
        assert!(smb_script.contains("if (Test-Path $winSub) { & $stageOne $winSub;"));

        // 6. Windows SSH cmd.exe 8,191-char limit guard: compact script uses -EncodedCommand
        //    (<= 7,500 chars); full bootstrap or long multi-route ticket switches cleanly to `-Command -` stdin!
        let (short_cmd, short_stdin) = build_windows_ssh_powershell_dispatch("Write-Output 'RUSTMESH_OK'");
        assert!(short_cmd.starts_with("powershell -NoProfile -NonInteractive -EncodedCommand "));
        assert!(
            short_cmd.len() <= WINDOWS_SSH_CMD_MAX_CHARS,
            "short Windows SSH command should fit under 7,500 chars, got {}",
            short_cmd.len()
        );
        assert!(short_stdin.is_none());
        let (auto_cmd, _) = build_windows_ssh_powershell_dispatch(&win_auto);
        assert!(
            auto_cmd.len() <= WINDOWS_SSH_CMD_MAX_CHARS,
            "auto Windows SSH command must never exceed 7,500 chars, got {}",
            auto_cmd.len()
        );

        let long_multi_route_ticket = (0..12)
            .map(|i| {
                format!(
                    "# Route: route_{i} -> 198.51.100.{}:11436 (Hub: rmnode-hub)\nrustmesh1:{}\n",
                    10 + i,
                    "X".repeat(220)
                )
            })
            .collect::<String>();
        let long_win_script =
            build_cross_os_one_click_deploy_script(&base_cfg, &long_multi_route_ticket).unwrap();
        let (long_cmd, long_stdin) = build_windows_ssh_powershell_dispatch(&long_win_script);
        assert_eq!(long_cmd, "powershell -NoProfile -NonInteractive -Command -");
        assert!(long_cmd.len() < 100);
        let stdin_body = long_stdin.expect("long script must stream via SSH stdin");
        assert!(stdin_body.ends_with('\n'));
        assert!(stdin_body.contains("RUSTMESH_ONE_CLICK_DEPLOY_OK"));
    }
}
