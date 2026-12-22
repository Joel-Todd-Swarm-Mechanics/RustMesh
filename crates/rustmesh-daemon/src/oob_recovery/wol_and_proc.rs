//! IEEE 802.3 Wake-on-LAN broadcast and bounded windowless process execution helpers.

use super::*;

pub fn parse_mac_bytes(mac: &str) -> Option<[u8; 6]> {
    let parts: Vec<&str> = mac
        .trim()
        .split([':', '-'])
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() != 6 {
        return None;
    }
    let mut out = [0u8; 6];
    for (slot, part) in out.iter_mut().zip(parts.iter()) {
        *slot = u8::from_str_radix(part, 16).ok()?;
    }
    Some(out)
}

pub fn build_wol_magic_packet(mac: [u8; 6]) -> [u8; 102] {
    let mut pkt = [0u8; 102];
    pkt[..6].fill(0xFF);
    for i in 0..16 {
        let off = 6 + i * 6;
        pkt[off..off + 6].copy_from_slice(&mac);
    }
    pkt
}

/// Builds a universal multi-NIC Wake-on-LAN broadcast plan across all physical IPv4 interfaces
/// (plus OS default fallback) so magic packets reach peers on direct Ethernet, Wi-Fi, or custom
/// LAN subnets even when a commercial VPN (`0.0.0.0/0` metric 0) or VM switch is active.
pub fn build_wol_broadcast_plan(interfaces: &[LocalIpv4Interface]) -> Vec<(Ipv4Addr, SocketAddr)> {
    let mut plan: Vec<(Ipv4Addr, SocketAddr)> = Vec::new();
    let mut push_unique = |src: Ipv4Addr, dst: SocketAddr| {
        if !plan.contains(&(src, dst)) {
            plan.push((src, dst));
        }
    };

    let mut targets: Vec<Ipv4Addr> = interfaces
        .iter()
        .filter(|i| !i.is_virtual_or_vpn && !i.ip.is_loopback() && !i.ip.is_unspecified())
        .map(|i| i.ip)
        .collect();
    if targets.is_empty() {
        targets = interfaces
            .iter()
            .filter(|i| !i.ip.is_loopback() && !i.ip.is_unspecified() && !is_tailscale_cgnat_ip(i.ip))
            .map(|i| i.ip)
            .collect();
    }

    for ip in targets {
        // 1. Limited L2 broadcast explicitly bound to this physical NIC
        push_unique(ip, SocketAddr::from((Ipv4Addr::BROADCAST, 9)));
        // 2. Subnet-directed broadcast (handles routers/switches that prefer directed broadcast)
        let o = ip.octets();
        if ip.is_link_local() {
            push_unique(ip, SocketAddr::from((Ipv4Addr::new(169, 254, 255, 255), 9)));
        } else if ip.is_private() {
            push_unique(ip, SocketAddr::from((Ipv4Addr::new(o[0], o[1], o[2], 255), 9)));
        }
    }
    // 3. Default OS route fallback for minimal single-NIC environments
    push_unique(Ipv4Addr::UNSPECIFIED, SocketAddr::from((Ipv4Addr::BROADCAST, 9)));
    plan
}

pub fn send_wake_on_lan_packet(mac_str: &str, dest_override: Option<SocketAddr>) -> Result<String, String> {
    let mac = parse_mac_bytes(mac_str)
        .ok_or_else(|| format!("Invalid MAC address '{mac_str}' for Wake-on-LAN."))?;
    let pkt = build_wol_magic_packet(mac);
    if let Some(dest) = dest_override {
        let sock = UdpSocket::bind(SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0)))
            .map_err(|e| format!("WOL UDP bind failed: {e}"))?;
        let _ = sock.set_broadcast(true);
        sock.send_to(&pkt, dest)
            .map_err(|e| format!("WOL UDP send to {dest} failed: {e}"))?;
        return Ok(format!("Sent 102-byte Wake-on-LAN magic packet for {mac_str} to {dest}."));
    }

    let ifaces = discover_local_ipv4_interfaces();
    let plan = build_wol_broadcast_plan(&ifaces);
    let mut sent_packets = 0usize;
    let mut distinct_srcs = std::collections::BTreeSet::<Ipv4Addr>::new();
    let mut last_err = String::new();
    for (src_ip, dest) in plan {
        match UdpSocket::bind(SocketAddr::from((src_ip, 0))) {
            Ok(sock) => {
                let _ = sock.set_broadcast(true);
                match sock.send_to(&pkt, dest) {
                    Ok(_) => {
                        sent_packets += 1;
                        if !src_ip.is_unspecified() {
                            distinct_srcs.insert(src_ip);
                        }
                    }
                    Err(e) => last_err = format!("send {src_ip}->{dest}: {e}"),
                }
            }
            Err(e) => last_err = format!("bind {src_ip}: {e}"),
        }
    }
    if sent_packets == 0 {
        return Err(format!("WOL UDP broadcast failed on all local NICs ({last_err})."));
    }
    Ok(format!(
        "Sent {sent_packets} Wake-on-LAN 102-byte magic packet(s) for {mac_str} across {} physical NIC(s).",
        distinct_srcs.len().max(1)
    ))
}

pub(crate) fn is_safe_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && s.len() <= 96
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '\\' | '@'))
}

pub(crate) fn is_safe_ssh_user(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && s.len() <= 64
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

pub(crate) fn is_safe_host_or_ip(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return false;
    }
    if trimmed.parse::<std::net::IpAddr>().is_ok() {
        return true;
    }
    let mut chars = trimmed.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && !trimmed.contains("..")
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'))
}

#[cfg(target_os = "windows")]
pub(crate) fn is_safe_smb_user_folder_hint(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && s.len() <= 64
        && !s.contains("..")
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Rejects UNC paths (`\\evil\share` / `//evil/share`), traversal (`..`), single quotes, and
/// control characters so `Import-Clixml -Path` and `ssh -i` can NEVER coerce outbound SMB/NTLM leaks.
pub(crate) fn is_safe_local_cred_file_path(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 320 {
        return false;
    }
    if trimmed.starts_with("\\\\")
        || trimmed.starts_with("//")
        || trimmed.to_ascii_lowercase().starts_with("\\\\?\\unc\\")
        || trimmed.contains('\'')
        || trimmed.contains('"')
        || trimmed.chars().any(|c| c.is_control())
    {
        return false;
    }
    let p = std::path::Path::new(trimmed);
    for comp in p.components() {
        match comp {
            std::path::Component::ParentDir => return false,
            std::path::Component::Prefix(pref) => {
                if matches!(
                    pref.kind(),
                    std::path::Prefix::UNC(..) | std::path::Prefix::VerbatimUNC(..)
                ) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Spawns a subprocess hidden with a hard kill-on-timeout deadline so a hung WinRM, SMB,
/// SSH, PnP, or Tailscale command can NEVER wedge the patrol loop or leak blocking threads.
pub fn spawn_hidden_output_with_timeout(
    program: &str,
    args: &[String],
    timeout_secs: u64,
) -> Result<(bool, String), String> {
    spawn_hidden_output_with_timeout_and_env(program, args, &[], None, timeout_secs)
}

/// Spawns a subprocess hidden with optional environment overrides (never logged) and optional
/// working directory, enforcing a hard kill-on-timeout deadline.
pub fn spawn_hidden_output_with_timeout_and_env(
    program: &str,
    args: &[String],
    extra_envs: &[(String, String)],
    current_dir: Option<&Path>,
    timeout_secs: u64,
) -> Result<(bool, String), String> {
    use std::io::Read;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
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
                    // Detach pipe reader threads on timeout so a grandchild process holding
                    // inherited stdout/stderr handles can never wedge a Tokio blocking thread.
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
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err(format!("Failed waiting on '{program}': {e}"));
            }
        }
    };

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

pub(super) fn spawn_hidden_output(program: &str, args: &[String]) -> Result<(bool, String), String> {
    spawn_hidden_output_with_timeout(program, args, 25)
}

/// Short-lived RAII single-use `SSH_ASKPASS` helper script in a randomized `0700` per-invocation
/// directory under OS temp. Never writes the password to disk: the script reads
/// `RUSTMESH_EPHEMERAL_SSH_PASS` from the child process environment, and `Drop` deletes both the
/// script and its directory while volatile-zeroing the in-memory secret.
pub struct EphemeralSshAskpassGuard {
    dir_path: PathBuf,
    script_path: PathBuf,
    secret: String,
}

impl EphemeralSshAskpassGuard {
    pub fn create(raw_password: &str) -> Result<Self, String> {
        let mut nonce = [0u8; 12];
        rand::RngCore::fill_bytes(&mut rand::thread_rng(), &mut nonce);
        let suffix = hex::encode(nonce);
        let dir_path = std::env::temp_dir().join(format!("rm_askpass_{}_{suffix}", std::process::id()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
            std::fs::DirBuilder::new()
                .mode(0o700)
                .create(&dir_path)
                .map_err(|e| format!("Failed creating private SSH_ASKPASS directory: {e}"))?;
            std::fs::set_permissions(&dir_path, std::fs::Permissions::from_mode(0o700))
                .map_err(|e| format!("Failed setting 0700 on SSH_ASKPASS directory: {e}"))?;
        }
        #[cfg(not(unix))]
        {
            std::fs::create_dir(&dir_path)
                .map_err(|e| format!("Failed creating private SSH_ASKPASS directory: {e}"))?;
        }
        #[cfg(target_os = "windows")]
        let (file_name, script_body) = (
            "askpass.cmd",
            "@echo off\r\nif exist \"%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe\" (\r\n  \"%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe\" -NoProfile -NonInteractive -Command \"[Console]::Out.WriteLine($env:RUSTMESH_EPHEMERAL_SSH_PASS)\"\r\n  exit /b 0\r\n)\r\necho %RUSTMESH_EPHEMERAL_SSH_PASS%\r\n".to_string(),
        );
        #[cfg(not(target_os = "windows"))]
        let (file_name, script_body) = (
            "askpass.sh",
            "#!/bin/sh\nprintf '%s\\n' \"$RUSTMESH_EPHEMERAL_SSH_PASS\"\n".to_string(),
        );
        let script_path = dir_path.join(file_name);
        #[cfg(unix)]
        {
            use std::io::Write as _;
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            let mut f = std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o700)
                .open(&script_path)
                .map_err(|e| {
                    let _ = std::fs::remove_dir_all(&dir_path);
                    format!("Failed creating ephemeral SSH_ASKPASS helper: {e}")
                })?;
            f.write_all(script_body.as_bytes()).map_err(|e| {
                let _ = std::fs::remove_dir_all(&dir_path);
                format!("Failed writing ephemeral SSH_ASKPASS helper: {e}")
            })?;
            std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o700))
                .map_err(|e| {
                    let _ = std::fs::remove_dir_all(&dir_path);
                    format!("Failed setting 0700 on ephemeral SSH_ASKPASS helper: {e}")
                })?;
        }
        #[cfg(not(unix))]
        {
            if let Err(e) = std::fs::write(&script_path, script_body.as_bytes()) {
                let _ = std::fs::remove_dir_all(&dir_path);
                return Err(format!("Failed creating ephemeral SSH_ASKPASS helper: {e}"));
            }
        }
        Ok(Self {
            dir_path,
            script_path,
            secret: raw_password.to_string(),
        })
    }

    pub fn env_pairs(&self) -> Vec<(String, String)> {
        vec![
            (
                "SSH_ASKPASS".to_string(),
                self.script_path.to_string_lossy().to_string(),
            ),
            ("SSH_ASKPASS_REQUIRE".to_string(), "force".to_string()),
            ("DISPLAY".to_string(), "rustmesh:0".to_string()),
            ("RUSTMESH_EPHEMERAL_SSH_PASS".to_string(), self.secret.clone()),
        ]
    }

    #[cfg(test)]
    pub fn script_path(&self) -> &Path {
        &self.script_path
    }
}

impl Drop for EphemeralSshAskpassGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.script_path);
        let _ = std::fs::remove_dir_all(&self.dir_path);
        // SAFETY: zeroing every byte in the owned UTF-8 buffer with `0u8` preserves valid UTF-8
        // and prevents the compiler from eliding the secret wipe before deallocation.
        unsafe {
            let bytes = self.secret.as_bytes_mut();
            for b in bytes.iter_mut() {
                std::ptr::write_volatile(b, 0);
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        self.secret.clear();
    }
}

fn resolve_hub_user_ssh_dir() -> PathBuf {
    if let Some(home) = std::env::var("USERPROFILE")
        .ok()
        .or_else(|| std::env::var("HOME").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        PathBuf::from(home).join(".ssh")
    } else {
        crate::runtime_dir_path().join(".ssh")
    }
}

/// Returns the Hub's managed `~/.ssh/rustmesh_oob_ed25519` private key path if it already exists.
pub fn hub_managed_oob_ssh_private_key_if_exists() -> Option<PathBuf> {
    let priv_key = resolve_hub_user_ssh_dir().join("rustmesh_oob_ed25519");
    priv_key.is_file().then_some(priv_key)
}

/// Resolves `ssh`, `scp`, `ssh-keygen`, or `tar` preferring Windows `%SystemRoot%\System32` native
/// binaries so Windows drive-letter paths (`C:\...`) and `.cmd` `SSH_ASKPASS` helpers work reliably
/// even when MSYS/Git tools appear earlier in `PATH`.
pub(crate) fn resolve_native_system_tool(tool: &str) -> String {
    #[cfg(target_os = "windows")]
    {
        if let Ok(sys_root) = std::env::var("SystemRoot") {
            let sr = PathBuf::from(sys_root.trim());
            let cand = if tool.eq_ignore_ascii_case("tar") {
                sr.join("System32").join("tar.exe")
            } else {
                sr.join("System32")
                    .join("OpenSSH")
                    .join(format!("{tool}.exe"))
            };
            if cand.is_file() {
                return cand.to_string_lossy().to_string();
            }
        }
    }
    tool.to_string()
}

/// Ensures the Hub's managed `~/.ssh/rustmesh_oob_ed25519` Ed25519 keypair exists (generating it
/// via `ssh-keygen -t ed25519 -N ""` if missing) and returns `(private_key_path, public_key_line)`.
pub fn ensure_hub_managed_oob_ssh_keypair() -> Option<(PathBuf, String)> {
    let ssh_dir = resolve_hub_user_ssh_dir();
    let _ = std::fs::create_dir_all(&ssh_dir);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&ssh_dir, std::fs::Permissions::from_mode(0o700));
    }
    let priv_key = ssh_dir.join("rustmesh_oob_ed25519");
    let pub_key = ssh_dir.join("rustmesh_oob_ed25519.pub");
    if !priv_key.is_file() || !pub_key.is_file() {
        let _ = std::fs::remove_file(&priv_key);
        let _ = std::fs::remove_file(&pub_key);
        let args = vec![
            "-q".to_string(),
            "-t".to_string(),
            "ed25519".to_string(),
            "-N".to_string(),
            String::new(),
            "-C".to_string(),
            "rustmesh-hub-oob".to_string(),
            "-f".to_string(),
            priv_key.to_string_lossy().to_string(),
        ];
        let keygen_bin = resolve_native_system_tool("ssh-keygen");
        let (ok, _) = spawn_hidden_output_with_timeout(&keygen_bin, &args, 15).ok()?;
        if !ok || !priv_key.is_file() || !pub_key.is_file() {
            return None;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&priv_key, std::fs::Permissions::from_mode(0o600));
        }
    }
    let pub_line = std::fs::read_to_string(&pub_key)
        .ok()?
        .lines()
        .next()?
        .trim()
        .to_string();
    if !pub_line.starts_with("ssh-ed25519 ") || pub_line.chars().any(|c| c.is_control()) {
        return None;
    }
    Some((priv_key, pub_line))
}

/// Locates the local RustMesh workspace source root dynamically (via `RUSTMESH_WORKSPACE_DIR` or
/// runtime ancestors containing workspace `Cargo.toml` + `crates/rustmesh-node/Cargo.toml`) for
/// Tier B cross-OS native source-sync builds.
pub fn locate_rustmesh_workspace_root() -> Option<PathBuf> {
    let is_valid_ws = |dir: &Path| -> bool {
        dir.join("Cargo.toml").is_file()
            && dir.join("crates").join("rustmesh-node").join("Cargo.toml").is_file()
            && dir.join("crates").join("rustmesh-daemon").join("Cargo.toml").is_file()
    };
    if let Ok(explicit) = std::env::var("RUSTMESH_WORKSPACE_DIR") {
        let p = PathBuf::from(explicit.trim());
        if is_valid_ws(&p) {
            return Some(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        while let Some(d) = cur {
            if is_valid_ws(d) {
                return Some(d.to_path_buf());
            }
            cur = d.parent();
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur: Option<&Path> = exe.parent();
        while let Some(d) = cur {
            if is_valid_ws(d) {
                return Some(d.to_path_buf());
            }
            cur = d.parent();
        }
    }
    None
}

pub(super) fn base64_encode_simple(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

