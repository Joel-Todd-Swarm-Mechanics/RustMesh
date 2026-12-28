//! Windowless background process launcher, liveness checker, Unix `flock` lock, and atomic staged binary swapper.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(unix)]
const UNIX_SIGINT: i32 = 2;
#[cfg(unix)]
const UNIX_SIGTERM: i32 = 15;

#[cfg(unix)]
#[link(name = "c")]
extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
    fn setsid() -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

#[cfg(unix)]
static SUPERVISOR_STOP_REQUESTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_supervisor_stop_signal(_sig: i32) {
    SUPERVISOR_STOP_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(unix)]
fn install_unix_supervisor_signal_handlers() {
    SUPERVISOR_STOP_REQUESTED.store(false, std::sync::atomic::Ordering::SeqCst);
    unsafe {
        let _ = signal(UNIX_SIGTERM, handle_supervisor_stop_signal);
        let _ = signal(UNIX_SIGINT, handle_supervisor_stop_signal);
    }
}

fn supervisor_stop_requested() -> bool {
    #[cfg(unix)]
    {
        SUPERVISOR_STOP_REQUESTED.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn sleep_unless_stop_requested(total: Duration) -> bool {
    let deadline = std::time::Instant::now() + total;
    loop {
        if supervisor_stop_requested() {
            return true;
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            return false;
        }
        let step = (deadline - now).min(Duration::from_millis(100));
        std::thread::sleep(step);
    }
}

/// Gracefully stops a supervised child process: on Unix sends `SIGTERM` (`15`), polls
/// `try_wait()` for up to `1500ms`, and falls back to `SIGKILL` (`child.kill()`) + `wait()`.
pub(crate) fn terminate_supervised_child(child: &mut std::process::Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    #[cfg(unix)]
    {
        let pid = child.id();
        if pid > 0 && pid <= i32::MAX as u32 {
            unsafe {
                let _ = kill(pid as i32, UNIX_SIGTERM);
            }
            let deadline = std::time::Instant::now() + Duration::from_millis(1_500);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) => {
                        if std::time::Instant::now() >= deadline {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    Err(_) => break,
                }
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub(crate) fn write_status_checked(msg: &str) -> bool {
    #[cfg(target_os = "windows")]
    {
        const STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5; // -11i32 as u32
        #[link(name = "kernel32")]
        extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> isize;
            fn GetFileType(h_file: isize) -> u32;
            fn AttachConsole(dw_process_id: u32) -> i32;
        }
        // Preserve redirected pipes/files (`rustmesh-tray.exe --status --json | ...`);
        // only attach to the parent console when launched interactively without stdout handle.
        let has_valid_stdout = unsafe {
            let h = GetStdHandle(STD_OUTPUT_HANDLE);
            h != 0 && h != -1 && GetFileType(h) != 0
        };
        if !has_valid_stdout {
            let attached = unsafe { AttachConsole(0xFFFF_FFFF) != 0 };
            if attached {
                if let Ok(mut conout) = std::fs::OpenOptions::new().write(true).open("CONOUT$") {
                    return conout.write_all(format!("{msg}\n").as_bytes()).is_ok()
                        && conout.flush().is_ok();
                }
            }
        }
    }
    let mut stdout = std::io::stdout();
    stdout.write_all(format!("{msg}\n").as_bytes()).is_ok() && stdout.flush().is_ok()
}

pub(crate) fn write_status_safely(msg: &str) {
    let _ = write_status_checked(msg);
}

pub(crate) fn parse_env_file_contents(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed);
        let Some((k, v)) = body.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let mut val = v.trim();
        if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            val = &val[1..val.len() - 1];
        }
        out.push((key.to_string(), val.to_string()));
    }
    out
}

pub(crate) struct HiddenLaunchSpec {
    pub(crate) target_exe: String,
    pub(crate) env_file: Option<String>,
    pub(crate) log_file: Option<String>,
    pub(crate) health_url: Option<String>,
    pub(crate) pass_args: Vec<String>,
}

pub(crate) fn parse_hidden_launch_spec(args: &[String]) -> Option<HiddenLaunchSpec> {
    let mut target_exe: Option<String> = None;
    let mut env_file: Option<String> = None;
    let mut log_file: Option<String> = None;
    let mut health_url: Option<String> = None;
    let mut pass_args: Vec<String> = Vec::new();
    let mut i = 0;
    let mut after_sep = false;
    while i < args.len() {
        let a = &args[i];
        if after_sep {
            pass_args.push(a.clone());
            i += 1;
            continue;
        }
        match a.as_str() {
            "--" => {
                after_sep = true;
                i += 1;
            }
            "--env-file" if i + 1 < args.len() => {
                env_file = Some(args[i + 1].clone());
                i += 2;
            }
            "--log-file" if i + 1 < args.len() => {
                log_file = Some(args[i + 1].clone());
                i += 2;
            }
            "--health-url" if i + 1 < args.len() => {
                health_url = Some(args[i + 1].clone());
                i += 2;
            }
            "--launch-hidden" | "--supervise-hidden" => {
                i += 1;
            }
            other if target_exe.is_none() => {
                target_exe = Some(other.to_string());
                i += 1;
            }
            other => {
                pass_args.push(other.to_string());
                i += 1;
            }
        }
    }
    Some(HiddenLaunchSpec {
        target_exe: target_exe?,
        env_file,
        log_file,
        health_url,
        pass_args,
    })
}

pub(crate) fn build_hidden_command(
    spec: &HiddenLaunchSpec,
    detached: bool,
) -> std::process::Command {
    let mut cmd = std::process::Command::new(&spec.target_exe);
    cmd.args(&spec.pass_args);
    if let Some(parent) = Path::new(&spec.target_exe).parent() {
        if !parent.as_os_str().is_empty() {
            cmd.current_dir(parent);
        }
    }
    if let Some(ref ef) = spec.env_file {
        if let Ok(raw) = std::fs::read_to_string(ef) {
            for (k, v) in parse_env_file_contents(&raw) {
                cmd.env(k, v);
            }
        }
    }
    cmd.stdin(std::process::Stdio::null());
    if let Some(ref lf) = spec.log_file {
        if let Some(parent) = Path::new(lf).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(lf)
        {
            if let Ok(err_file) = file.try_clone() {
                cmd.stdout(std::process::Stdio::from(file));
                cmd.stderr(std::process::Stdio::from(err_file));
            } else {
                cmd.stdout(std::process::Stdio::null());
                cmd.stderr(std::process::Stdio::null());
            }
        } else {
            cmd.stdout(std::process::Stdio::null());
            cmd.stderr(std::process::Stdio::null());
        }
    } else {
        cmd.stdout(std::process::Stdio::null());
        cmd.stderr(std::process::Stdio::null());
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        let flags = if detached {
            CREATE_NO_WINDOW | DETACHED_PROCESS
        } else {
            CREATE_NO_WINDOW
        };
        cmd.creation_flags(flags);
    }
    #[cfg(unix)]
    if detached {
        use std::os::unix::process::CommandExt;
        unsafe {
            cmd.pre_exec(|| {
                let _ = setsid();
                Ok(())
            });
        }
    }
    #[cfg(all(not(target_os = "windows"), not(unix)))]
    let _ = detached;
    cmd
}

/// Normalizes a local HTTP liveness probe URL into `(loopback_socket_addr, host_header, path)`.
///
/// Rewrites `localhost:<port>` and wildcard binds (`0.0.0.0:<port>`, `[::]:<port>`) to
/// loopback targets (`127.0.0.1:<port>` / `[::1]:<port>`) and strictly rejects remote
/// non-loopback hosts, non-HTTP schemes, zero ports, and malformed paths.
pub(crate) fn normalize_local_probe_socket_addr(
    health_url: &str,
) -> Option<(SocketAddr, String, String)> {
    let raw = health_url.trim();
    if raw.is_empty() {
        return None;
    }
    let stripped = if raw.len() >= 7 && raw[..7].eq_ignore_ascii_case("http://") {
        &raw[7..]
    } else if raw.contains("://") {
        return None;
    } else {
        raw
    };
    let (host_port, path) = match stripped.split_once('/') {
        Some((hp, rest)) => (hp.trim(), format!("/{rest}")),
        None => (stripped.trim(), "/livez".to_string()),
    };
    if host_port.is_empty()
        || path
            .bytes()
            .any(|b| b == b'\r' || b == b'\n' || b == b' ' || b == b'\t')
    {
        return None;
    }
    if let Some((host, port_str)) = host_port.rsplit_once(':') {
        if !host_port.starts_with('[') && host.trim().eq_ignore_ascii_case("localhost") {
            let port: u16 = port_str.trim().parse().ok()?;
            if port == 0 {
                return None;
            }
            let addr = SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, port));
            return Some((addr, format!("localhost:{port}"), path));
        }
    }
    let parsed = host_port.parse::<SocketAddr>().ok()?;
    if parsed.port() == 0 {
        return None;
    }
    let normalized = match parsed {
        SocketAddr::V4(v4) if v4.ip().is_unspecified() => {
            SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, v4.port()))
        }
        SocketAddr::V4(v4) if v4.ip().is_loopback() => SocketAddr::V4(v4),
        SocketAddr::V6(v6) if v6.ip().is_unspecified() => {
            SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, v6.port()))
        }
        SocketAddr::V6(v6) if v6.ip().is_loopback() => SocketAddr::V6(v6),
        _ => return None,
    };
    let host_header = normalized.to_string();
    Some((normalized, host_header, path))
}

/// Lightweight loopback HTTP liveness check (`http://127.0.0.1:11435/livez`, `http://localhost:11435/livez`, etc.).
pub(crate) fn probe_local_http_liveness(url: &str) -> bool {
    let Some((addr, host_header, path)) = normalize_local_probe_socket_addr(url) else {
        return false;
    };
    let mut stream = match TcpStream::connect_timeout(&addr, Duration::from_millis(2_500)) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            std::thread::sleep(Duration::from_millis(250));
            match TcpStream::connect_timeout(&addr, Duration::from_millis(2_500)) {
                Ok(s) => s,
                Err(_) => return false,
            }
        }
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(3_000)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(1_500)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 64];
    match stream.read(&mut buf) {
        Ok(n) if n >= 12 => {
            let head = String::from_utf8_lossy(&buf[..n]);
            head.contains(" 200 ") || head.contains(" 204 ")
        }
        _ => false,
    }
}

fn append_supervisor_log(log_file: Option<&str>, msg: &str) {
    let Some(lf) = log_file else {
        return;
    };
    if let Some(parent) = Path::new(lf).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(lf)
    {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _ = writeln!(f, "[rustmesh-supervisor ts={secs}] {msg}");
    }
}

pub(crate) fn run_launch_hidden(args: &[String]) -> i32 {
    let Some(spec) = parse_hidden_launch_spec(args) else {
        return 2;
    };
    let mut cmd = build_hidden_command(&spec, true);
    match cmd.spawn() {
        Ok(_) => 0,
        Err(_) => 1,
    }
}

/// Resolves candidate `restart-now.flag` paths beside a supervised binary and its parent root
/// so OOB recovery (SSH, WinRM, or file-share fallback) can trigger a clean restart of a wedged node.
pub(crate) fn restart_flag_candidates(target_exe: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let p = Path::new(target_exe);
    if let Some(dir) = p.parent() {
        if !dir.as_os_str().is_empty() {
            out.push(dir.join("restart-now.flag"));
        }
        if let Some(grand) = dir.parent() {
            if !grand.as_os_str().is_empty() {
                let f = grand.join("restart-now.flag");
                if !out.contains(&f) {
                    out.push(f);
                }
            }
        }
    }
    out
}

pub(crate) fn consume_restart_flag(candidates: &[PathBuf]) -> Option<PathBuf> {
    for path in candidates {
        if path.is_file() {
            let _ = std::fs::remove_file(path);
            return Some(path.clone());
        }
    }
    None
}

const MIN_STAGED_BINARY_BYTES: u64 = 4096;
const MAX_STAGED_BINARY_BYTES: u64 = 256 * 1024 * 1024;

/// Host-OS executable magic validator (PE only on Windows, ELF only on Linux, Mach-O only on macOS).
pub(crate) fn is_valid_host_os_executable_header(bytes: &[u8]) -> bool {
    #[cfg(target_os = "windows")]
    {
        if bytes.len() < 64 || &bytes[0..2] != b"MZ" {
            return false;
        }
        let pe_off = u32::from_le_bytes([bytes[0x3C], bytes[0x3D], bytes[0x3E], bytes[0x3F]]) as usize;
        let Some(end) = pe_off.checked_add(24) else {
            return false;
        };
        if end > bytes.len() || &bytes[pe_off..pe_off + 4] != b"PE\0\0" {
            return false;
        }
        let characteristics = u16::from_le_bytes([bytes[pe_off + 22], bytes[pe_off + 23]]);
        if (characteristics & 0x2000) != 0 {
            return false;
        }
        let machine = u16::from_le_bytes([bytes[pe_off + 4], bytes[pe_off + 5]]);
        matches!(machine, 0x8664 | 0xAA64)
    }
    #[cfg(target_os = "linux")]
    {
        if bytes.len() < 20 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 {
            return false;
        }
        let (e_type, e_machine) = match bytes[5] {
            1 => (
                u16::from_le_bytes([bytes[16], bytes[17]]),
                u16::from_le_bytes([bytes[18], bytes[19]]),
            ),
            2 => (
                u16::from_be_bytes([bytes[16], bytes[17]]),
                u16::from_be_bytes([bytes[18], bytes[19]]),
            ),
            _ => return false,
        };
        matches!(e_type, 2 | 3) && matches!(e_machine, 62 | 183)
    }
    #[cfg(target_os = "macos")]
    {
        if bytes.len() < 8 {
            return false;
        }
        if bytes[0..4] == [0xCF, 0xFA, 0xED, 0xFE] {
            let cputype = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            matches!(cputype, 0x0100_0007 | 0x0100_000C)
        } else if bytes[0..4] == [0xFE, 0xED, 0xFA, 0xCF] {
            let cputype = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            matches!(cputype, 0x0100_0007 | 0x0100_000C)
        } else if bytes[0..4] == [0xCA, 0xFE, 0xBA, 0xBE] {
            let nfat = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            (1..=16).contains(&nfat)
        } else if bytes[0..4] == [0xBE, 0xBA, 0xFE, 0xCA] {
            let nfat = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            (1..=16).contains(&nfat)
        } else {
            false
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = bytes;
        false
    }
}

fn quarantine_rejected_staged_file(staged: &Path) {
    let is_sym = std::fs::symlink_metadata(staged)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false);
    if is_sym {
        let _ = std::fs::remove_file(staged);
    } else if staged.exists() {
        let rejected = PathBuf::from(format!("{}.rejected", staged.display()));
        let _ = std::fs::remove_file(&rejected);
        if std::fs::rename(staged, &rejected).is_err() {
            let _ = std::fs::remove_file(staged);
        }
    }
    let _ = std::fs::remove_file(format!("{}.blake3", staged.display()));
    let _ = std::fs::remove_file(format!("{}.sha256", staged.display()));
}

/// Reads a bounded (`<= 256 MiB`) staged binary once into memory, rejects symlinks, enforces
/// host-OS executable magic, and verifies cryptographic `.blake3` and/or `.sha256` sidecars
/// fail-closed (zero unsigned bypass, zero TOCTOU between verify and write).
fn read_and_verify_staged_executable(staged: &Path) -> Result<Vec<u8>, String> {
    let meta = std::fs::symlink_metadata(staged)
        .map_err(|e| format!("staged metadata failed: {e}"))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err("staged path is not a regular file or is a symlink".to_string());
    }
    if meta.len() < MIN_STAGED_BINARY_BYTES || meta.len() > MAX_STAGED_BINARY_BYTES {
        return Err(format!(
            "staged size {} outside bounds ({MIN_STAGED_BINARY_BYTES}..={MAX_STAGED_BINARY_BYTES})",
            meta.len()
        ));
    }
    let file = std::fs::File::open(staged).map_err(|e| format!("open staged failed: {e}"))?;
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(16 * 1024 * 1024));
    file.take(MAX_STAGED_BINARY_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("read staged failed: {e}"))?;
    if (bytes.len() as u64) < MIN_STAGED_BINARY_BYTES || (bytes.len() as u64) > MAX_STAGED_BINARY_BYTES {
        return Err("staged byte length out of bounds".to_string());
    }
    if !is_valid_host_os_executable_header(&bytes) {
        return Err("staged binary failed host-OS executable magic validation".to_string());
    }
    let b3_sidecar = PathBuf::from(format!("{}.blake3", staged.display()));
    let sha_sidecar = PathBuf::from(format!("{}.sha256", staged.display()));

    let mut verified_any = false;
    if let Ok(b3_meta) = std::fs::symlink_metadata(&b3_sidecar) {
        if b3_meta.file_type().is_symlink() || !b3_meta.is_file() {
            return Err("staged .blake3 sidecar is a symlink or invalid file".to_string());
        }
        let exp = std::fs::read_to_string(&b3_sidecar)
            .map_err(|e| format!("read .blake3 sidecar failed: {e}"))?;
        let exp_hex = exp.split_whitespace().next().unwrap_or("").trim();
        let got_hex = blake3::hash(&bytes).to_hex().to_string();
        if exp_hex.len() != 64 || !got_hex.eq_ignore_ascii_case(exp_hex) {
            return Err(format!("staged BLAKE3 mismatch (expected {exp_hex}, got {got_hex})"));
        }
        verified_any = true;
    }
    if let Ok(sha_meta) = std::fs::symlink_metadata(&sha_sidecar) {
        if sha_meta.file_type().is_symlink() || !sha_meta.is_file() {
            return Err("staged .sha256 sidecar is a symlink or invalid file".to_string());
        }
        use sha2::{Digest, Sha256};
        let exp = std::fs::read_to_string(&sha_sidecar)
            .map_err(|e| format!("read .sha256 sidecar failed: {e}"))?;
        let exp_hex = exp.split_whitespace().next().unwrap_or("").trim();
        let got_hex = format!("{:x}", Sha256::digest(&bytes));
        if exp_hex.len() != 64 || !got_hex.eq_ignore_ascii_case(exp_hex) {
            return Err(format!("staged SHA-256 mismatch (expected {exp_hex}, got {got_hex})"));
        }
        verified_any = true;
    }
    if !verified_any {
        return Err("missing required .blake3 or .sha256 digest sidecar (fail-closed)".to_string());
    }
    Ok(bytes)
}

/// Acquires an OS-level single-instance lock per supervised target path (Win32 named mutex on
/// Windows, kernel `flock(LOCK_EX | LOCK_NB)` on Unix) so repeating 1-minute watchdog triggers
/// or duplicate logins can never spawn two supervisors for the same node or hub.
pub(crate) struct SupervisorInstanceLock {
    #[cfg(target_os = "windows")]
    _mutex_handle: isize,
    #[cfg(unix)]
    _lock_file: std::fs::File,
}

#[cfg(target_os = "windows")]
impl Drop for SupervisorInstanceLock {
    fn drop(&mut self) {
        if self._mutex_handle != 0 {
            #[link(name = "kernel32")]
            extern "system" {
                fn CloseHandle(h: isize) -> i32;
            }
            unsafe {
                let _ = CloseHandle(self._mutex_handle);
            }
        }
    }
}

#[cfg(unix)]
pub(crate) fn try_acquire_unix_flock_at(lock_path: &Path) -> Option<SupervisorInstanceLock> {
    use std::io::Seek;
    use std::os::unix::io::AsRawFd;

    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;

    if let Some(parent) = lock_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .ok()?;
    let rc = unsafe { flock(f.as_raw_fd(), LOCK_EX | LOCK_NB) };
    if rc != 0 {
        return None;
    }
    let _ = f.set_len(0);
    let _ = f.seek(std::io::SeekFrom::Start(0));
    let _ = writeln!(f, "{}", std::process::id());
    let _ = f.flush();
    Some(SupervisorInstanceLock { _lock_file: f })
}

fn try_acquire_supervisor_instance_lock(target_exe: &str) -> Option<SupervisorInstanceLock> {
    let normalized_key = if cfg!(target_os = "windows") {
        target_exe.to_ascii_lowercase()
    } else {
        target_exe.to_string()
    };
    let key_hash = &blake3::hash(normalized_key.as_bytes()).to_hex()[..16];
    #[cfg(target_os = "windows")]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn CreateMutexW(
                attrs: *const core::ffi::c_void,
                initial_owner: i32,
                name: *const u16,
            ) -> isize;
            fn GetLastError() -> u32;
            fn CloseHandle(h: isize) -> i32;
        }
        const ERROR_ALREADY_EXISTS: u32 = 183;
        let mutex_name = format!("Local\\RustMeshSupervisor_{key_hash}\0");
        let wide: Vec<u16> = mutex_name.encode_utf16().collect();
        unsafe {
            let h = CreateMutexW(core::ptr::null(), 1, wide.as_ptr());
            if h == 0 {
                return None;
            }
            if GetLastError() == ERROR_ALREADY_EXISTS {
                let _ = CloseHandle(h);
                return None;
            }
            Some(SupervisorInstanceLock { _mutex_handle: h })
        }
    }
    #[cfg(unix)]
    {
        let base_dir = std::env::var("XDG_RUNTIME_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(|h| PathBuf::from(h).join(".rustmesh"))
            })
            .unwrap_or_else(std::env::temp_dir);
        let lock_path = base_dir.join(format!("rustmesh-sup-{key_hash}.lock"));
        try_acquire_unix_flock_at(&lock_path)
    }
}

fn write_verified_bytes_to_synced_temp(bytes: &[u8], tmp_dest: &Path) -> bool {
    let _ = std::fs::remove_file(tmp_dest);
    let Ok(mut dst) = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(tmp_dest)
    else {
        return false;
    };
    if dst.write_all(bytes).is_err() || dst.sync_all().is_err() {
        let _ = std::fs::remove_file(tmp_dest);
        return false;
    }
    drop(dst);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if std::fs::set_permissions(tmp_dest, std::fs::Permissions::from_mode(0o755)).is_err() {
            let _ = std::fs::remove_file(tmp_dest);
            return false;
        }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("xattr")
            .args(["-d", "com.apple.quarantine"])
            .arg(tmp_dest)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        let verified = std::process::Command::new("codesign")
            .args(["--verify", "--strict"])
            .arg(tmp_dest)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !verified {
            let signed = std::process::Command::new("codesign")
                .args(["--force", "--sign", "-"])
                .arg(tmp_dest)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
            if !signed {
                let _ = std::fs::remove_file(tmp_dest);
                return false;
            }
        }
    }
    true
}

fn rename_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    const BACKOFF_MS: [u64; 5] = [50, 100, 200, 350, 500];
    let mut last_err = None;
    for (idx, wait_ms) in BACKOFF_MS.iter().enumerate() {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last_err = Some(e);
                if idx + 1 < BACKOFF_MS.len() {
                    std::thread::sleep(Duration::from_millis(*wait_ms));
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::other("rename failed")))
}

/// Atomically swaps `tmp_dest` into `target` while RETAINING `<target>.prev` on disk so the
/// supervisor can automatically roll back if the swapped child crashes or fails `/livez`.
fn atomic_swap_retaining_prev_backup(tmp_dest: &Path, target: &Path) -> Option<Option<PathBuf>> {
    if target.exists() {
        let prev_backup = PathBuf::from(format!("{}.prev", target.display()));
        if prev_backup.exists() && std::fs::remove_file(&prev_backup).is_err() {
            let stale = PathBuf::from(format!("{}.old.{}", target.display(), std::process::id()));
            let _ = std::fs::remove_file(&stale);
            let _ = std::fs::rename(&prev_backup, &stale);
        }
        if rename_with_retry(target, &prev_backup).is_err() {
            return None;
        }
        if rename_with_retry(tmp_dest, target).is_ok() {
            return Some(Some(prev_backup));
        }
        // Swap failed after moving `target` aside -> restore backup immediately!
        let _ = rename_with_retry(&prev_backup, target);
        None
    } else if rename_with_retry(tmp_dest, target).is_ok() {
        Some(None)
    } else {
        None
    }
}

/// Restores `<target>.prev` over a broken/crashed swapped binary with 5-attempt Windows backoff.
pub(crate) fn rollback_target_from_prev_backup(
    target: &Path,
    backup_path: &Path,
) -> Result<String, String> {
    let bak_md = std::fs::symlink_metadata(backup_path)
        .map_err(|e| format!("rollback backup '{}' missing: {e}", backup_path.display()))?;
    if bak_md.file_type().is_symlink() || !bak_md.is_file() {
        return Err(format!("rollback backup '{}' is invalid or symlink", backup_path.display()));
    }
    let bad_aside = PathBuf::from(format!("{}.bad.{}", target.display(), std::process::id()));
    let _ = std::fs::remove_file(&bad_aside);
    let moved_bad = if target.exists() {
        rename_with_retry(target, &bad_aside).is_ok()
    } else {
        false
    };
    if let Err(e) = rename_with_retry(backup_path, target) {
        if moved_bad {
            let _ = rename_with_retry(&bad_aside, target);
        }
        return Err(format!("rollback rename '{}' -> '{}' failed: {e}", backup_path.display(), target.display()));
    }
    if moved_bad {
        let _ = std::fs::remove_file(&bad_aside);
    }
    Ok(format!(
        "Automatically rolled back '{}' from healthy backup '{}'",
        target.display(),
        backup_path.display()
    ))
}

#[derive(Debug, Clone)]
pub(crate) struct StagedSwapOutcome {
    pub(crate) message: String,
    pub(crate) backup_path: Option<PathBuf>,
}

fn find_staged_candidate(target_exe: &str) -> Option<PathBuf> {
    let target = Path::new(target_exe);
    let direct_staged = PathBuf::from(format!("{target_exe}.staged"));
    let is_node_target = target
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().starts_with("rustmesh-node"));
    let fallback_name = if cfg!(target_os = "windows") {
        "rustmesh-node.exe.staged"
    } else {
        "rustmesh-node.staged"
    };
    let fallback_staged = if is_node_target {
        target
            .parent()
            .map(|d| d.join(fallback_name))
            .filter(|p| p != &direct_staged)
    } else {
        None
    };
    if std::fs::symlink_metadata(&direct_staged).is_ok() {
        Some(direct_staged)
    } else {
        fallback_staged.filter(|p| std::fs::symlink_metadata(p).is_ok())
    }
}

fn has_pending_restart_or_staged_update(target_exe: &str, flag_candidates: &[PathBuf]) -> bool {
    flag_candidates.iter().any(|p| p.is_file()) || find_staged_candidate(target_exe).is_some()
}

/// If an OTA/OOB upgrade dropped `<target>.staged` (or `rustmesh-node[.exe].staged`) alongside
/// the supervised binary with a verified `.staged.blake3` / `.staged.sha256` sidecar, writes the
/// exact verified in-memory bytes to a synced temp file, swaps it atomically while RETAINING
/// `<target>.prev` for post-spawn crash/health rollback, and quarantines rejected `.staged` files.
pub(crate) fn apply_staged_binary_swap_with_backup(target_exe: &str) -> Option<StagedSwapOutcome> {
    let target = Path::new(target_exe);
    if std::fs::symlink_metadata(target)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
    {
        return None;
    }
    let staged = find_staged_candidate(target_exe)?;
    let verified_bytes = match read_and_verify_staged_executable(&staged) {
        Ok(b) => b,
        Err(_) => {
            quarantine_rejected_staged_file(&staged);
            return None;
        }
    };
    let tmp_dest = PathBuf::from(format!("{target_exe}.new.{}", std::process::id()));
    if write_verified_bytes_to_synced_temp(&verified_bytes, &tmp_dest) {
        if let Some(backup_path) = atomic_swap_retaining_prev_backup(&tmp_dest, target) {
            let _ = std::fs::remove_file(&staged);
            let _ = std::fs::remove_file(format!("{}.blake3", staged.display()));
            let _ = std::fs::remove_file(format!("{}.sha256", staged.display()));
            return Some(StagedSwapOutcome {
                message: format!(
                    "Swapped verified staged binary into {} (backup retained: {:?})",
                    target.display(),
                    backup_path.as_ref().map(|p| p.display().to_string())
                ),
                backup_path,
            });
        }
        let _ = std::fs::remove_file(&tmp_dest);
    }
    None
}

#[cfg(test)]
pub(crate) fn apply_staged_binary_swap(target_exe: &str) -> Option<String> {
    apply_staged_binary_swap_with_backup(target_exe).map(|o| o.message)
}

/// Spawns a freshly swapped child and monitors its initial startup window:
/// - If spawn fails, OR the child exits non-zero within `crash_window`, OR `spec.health_url`
///   fails to report healthy within `health_deadline`, automatically rolls back `<target>.prev`
///   over `<target>` so the supervisor immediately restarts the healthy backup!
pub(crate) fn spawn_and_verify_swapped_child(
    spec: &HiddenLaunchSpec,
    backup_path: &Path,
    crash_window: Duration,
    health_deadline: Duration,
) -> Result<std::process::Child, String> {
    let target = Path::new(&spec.target_exe);
    let mut cmd = build_hidden_command(spec, false);
    cmd.env("RUSTMESH_SUPERVISED", "1")
        .env("RUSTMESH_SUPERVISED_BY_TRAY", "1");
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(spawn_err) => {
            let rb = rollback_target_from_prev_backup(target, backup_path)
                .unwrap_or_else(|re| format!("rollback error: {re}"));
            return Err(format!(
                "POST-SWAP SPAWN ROLLBACK: swapped '{}' failed to spawn ({spawn_err}); {rb}",
                spec.target_exe
            ));
        }
    };
    let started = std::time::Instant::now();
    let monitor_limit = if spec.health_url.is_some() {
        health_deadline.max(crash_window)
    } else {
        crash_window
    };
    let mut last_health_check = std::time::Instant::now();
    loop {
        if supervisor_stop_requested() {
            return Ok(child);
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                // The service must stay alive even when a one-shot command succeeds.
                let rb = rollback_target_from_prev_backup(target, backup_path)
                    .unwrap_or_else(|re| format!("rollback error: {re}"));
                return Err(format!(
                    "POST-SWAP CRASH ROLLBACK: newly swapped '{}' exited ({status}) after {}ms; {rb}",
                    spec.target_exe,
                    started.elapsed().as_millis()
                ));
            }
            Ok(None) => {
                if let Some(ref health) = spec.health_url {
                    if started.elapsed() >= Duration::from_secs(1)
                        && last_health_check.elapsed() >= Duration::from_secs(1)
                    {
                        last_health_check = std::time::Instant::now();
                        if probe_local_http_liveness(health) && matches!(child.try_wait(), Ok(None)) {
                            return Ok(child);
                        }
                    }
                    if started.elapsed() >= monitor_limit {
                        terminate_supervised_child(&mut child);
                        let rb = rollback_target_from_prev_backup(target, backup_path)
                            .unwrap_or_else(|re| format!("rollback error: {re}"));
                        return Err(format!(
                            "POST-SWAP HEALTH ROLLBACK: newly swapped '{}' failed initial '{}' liveness probe within {}s; {rb}",
                            spec.target_exe,
                            health,
                            monitor_limit.as_secs()
                        ));
                    }
                } else if started.elapsed() >= crash_window {
                    return Ok(child);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                terminate_supervised_child(&mut child);
                let rb = rollback_target_from_prev_backup(target, backup_path)
                    .unwrap_or_else(|re| format!("rollback error: {re}"));
                return Err(format!(
                    "POST-SWAP WAIT ROLLBACK: wait error on swapped '{}' ({e}); {rb}",
                    spec.target_exe
                ));
            }
        }
    }
}

/// 99.9% uptime zero-window supervisor loop: keeps `rustmesh-daemon` or `rustmesh-node`
/// alive across crashes, restarts within 1 to 10 seconds with exponential backoff, honors
/// `restart-now.flag` for OOB recovery, automatically rolls back broken staged binary updates
/// on early crash or initial `/livez` failure, and actively restarts wedged HTTP daemons if 4
/// consecutive `/livez` probes fail.
/// Promotes the background supervisor (and its inherited child daemon/node processes) out of
/// Windows Task Scheduler's default `BELOW_NORMAL_PRIORITY_CLASS` (Priority 7) + EcoQoS throttling.
fn promote_supervisor_process_priority() {
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct ProcessPowerThrottlingState {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetPriorityClass(h_process: isize, dw_priority_class: u32) -> i32;
            fn SetProcessInformation(
                h_process: isize,
                process_information_class: u32,
                process_information: *const std::ffi::c_void,
                process_information_size: u32,
            ) -> i32;
        }
        const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;
        const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
        const PROCESS_POWER_THROTTLING: u32 = 4;
        const CURRENT_VERSION: u32 = 1;
        const EXECUTION_SPEED: u32 = 0x1;
        unsafe {
            let h = GetCurrentProcess();
            if SetPriorityClass(h, ABOVE_NORMAL_PRIORITY_CLASS) == 0 {
                let _ = SetPriorityClass(h, NORMAL_PRIORITY_CLASS);
            }
            let state = ProcessPowerThrottlingState {
                version: CURRENT_VERSION,
                control_mask: EXECUTION_SPEED,
                state_mask: 0,
            };
            let _ = SetProcessInformation(
                h,
                PROCESS_POWER_THROTTLING,
                (&state as *const ProcessPowerThrottlingState) as *const std::ffi::c_void,
                std::mem::size_of::<ProcessPowerThrottlingState>() as u32,
            );
        }
    }
}

pub(crate) fn run_supervise_hidden(args: &[String]) -> i32 {
    promote_supervisor_process_priority();
    let Some(spec) = parse_hidden_launch_spec(args) else {
        return 2;
    };
    let Some(_instance_lock) = try_acquire_supervisor_instance_lock(&spec.target_exe) else {
        return 0;
    };
    #[cfg(unix)]
    install_unix_supervisor_signal_handlers();

    let flag_candidates = restart_flag_candidates(&spec.target_exe);
    if !has_pending_restart_or_staged_update(&spec.target_exe, &flag_candidates) {
        if let Some(ref health) = spec.health_url {
            if probe_local_http_liveness(health) {
                return 0;
            }
        }
    }

    let mut backoff_secs: u64 = 1;
    loop {
        if supervisor_stop_requested() {
            append_supervisor_log(
                spec.log_file.as_deref(),
                "supervisor received SIGTERM/SIGINT; exiting cleanly",
            );
            return 0;
        }
        let pending_update = has_pending_restart_or_staged_update(&spec.target_exe, &flag_candidates);
        if !pending_update {
            if let Some(ref health) = spec.health_url {
                if probe_local_http_liveness(health) {
                    if sleep_unless_stop_requested(Duration::from_secs(5)) {
                        return 0;
                    }
                    continue;
                }
            }
        } else {
            let _ = consume_restart_flag(&flag_candidates);
        }
        let swap_outcome = apply_staged_binary_swap_with_backup(&spec.target_exe);
        if let Some(ref outcome) = swap_outcome {
            append_supervisor_log(spec.log_file.as_deref(), &outcome.message);
        }
        let started = std::time::Instant::now();
        let mut child = if let Some(backup_path) = swap_outcome.as_ref().and_then(|o| o.backup_path.as_ref()) {
            match spawn_and_verify_swapped_child(
                &spec,
                backup_path,
                Duration::from_secs(10),
                Duration::from_secs(15),
            ) {
                Ok(c) => {
                    append_supervisor_log(
                        spec.log_file.as_deref(),
                        &format!(
                            "post-swap startup verification PASSED for '{}' (pid={})",
                            spec.target_exe,
                            c.id()
                        ),
                    );
                    c
                }
                Err(rb_msg) => {
                    append_supervisor_log(spec.log_file.as_deref(), &rb_msg);
                    backoff_secs = 1;
                    if sleep_unless_stop_requested(Duration::from_secs(1)) {
                        return 0;
                    }
                    continue;
                }
            }
        } else {
            let mut cmd = build_hidden_command(&spec, false);
            cmd.env("RUSTMESH_SUPERVISED", "1")
                .env("RUSTMESH_SUPERVISED_BY_TRAY", "1");
            match cmd.spawn() {
                Ok(c) => c,
                Err(_) => {
                    append_supervisor_log(
                        spec.log_file.as_deref(),
                        &format!(
                            "spawn failed for '{}'; retrying in {backoff_secs}s",
                            spec.target_exe
                        ),
                    );
                    if sleep_unless_stop_requested(Duration::from_secs(backoff_secs)) {
                        return 0;
                    }
                    backoff_secs = (backoff_secs * 2).min(15);
                    continue;
                }
            }
        };
        let pid = child.id();
        append_supervisor_log(
            spec.log_file.as_deref(),
            &format!("supervised '{}' started (pid={pid})", spec.target_exe),
        );

        let mut consecutive_health_fails: u32 = 0;
        let mut last_probe = std::time::Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    if supervisor_stop_requested() {
                        append_supervisor_log(
                            spec.log_file.as_deref(),
                            &format!(
                                "child pid={pid} exited ({status}) during supervisor shutdown; exiting cleanly"
                            ),
                        );
                        return 0;
                    }
                    append_supervisor_log(
                        spec.log_file.as_deref(),
                        &format!(
                            "child pid={pid} exited ({status}) after {}s; auto-restarting in {backoff_secs}s",
                            started.elapsed().as_secs()
                        ),
                    );
                    break;
                }
                Ok(None) => {
                    if supervisor_stop_requested() {
                        append_supervisor_log(
                            spec.log_file.as_deref(),
                            &format!(
                                "supervisor received SIGTERM/SIGINT; forwarding graceful SIGTERM to child pid={pid}"
                            ),
                        );
                        terminate_supervised_child(&mut child);
                        return 0;
                    }
                    if let Some(flag_path) = consume_restart_flag(&flag_candidates) {
                        append_supervisor_log(
                            spec.log_file.as_deref(),
                            &format!(
                                "restart flag '{}' detected; cleanly restarting child pid={pid}",
                                flag_path.display()
                            ),
                        );
                        terminate_supervised_child(&mut child);
                        backoff_secs = 1;
                        break;
                    }
                    if let Some(ref health) = spec.health_url {
                        if started.elapsed() >= Duration::from_secs(15)
                            && last_probe.elapsed() >= Duration::from_secs(15)
                        {
                            last_probe = std::time::Instant::now();
                            if probe_local_http_liveness(health) {
                                consecutive_health_fails = 0;
                            } else {
                                consecutive_health_fails =
                                    consecutive_health_fails.saturating_add(1);
                                append_supervisor_log(
                                    spec.log_file.as_deref(),
                                    &format!(
                                        "liveness probe '{health}' failed ({consecutive_health_fails}/4) for pid={pid}"
                                    ),
                                );
                                if consecutive_health_fails >= 4 {
                                    append_supervisor_log(
                                        spec.log_file.as_deref(),
                                        &format!(
                                            "child pid={pid} wedged (4 failed probes); stopping and respawning"
                                        ),
                                    );
                                    terminate_supervised_child(&mut child);
                                    break;
                                }
                            }
                        }
                    }
                    if sleep_unless_stop_requested(Duration::from_millis(500)) {
                        append_supervisor_log(
                            spec.log_file.as_deref(),
                            &format!(
                                "supervisor received SIGTERM/SIGINT; forwarding graceful SIGTERM to child pid={pid}"
                            ),
                        );
                        terminate_supervised_child(&mut child);
                        return 0;
                    }
                }
                Err(_) => {
                    terminate_supervised_child(&mut child);
                    break;
                }
            }
        }

        if started.elapsed() >= Duration::from_secs(30) {
            backoff_secs = 1;
        }
        if sleep_unless_stop_requested(Duration::from_secs(backoff_secs)) {
            return 0;
        }
        backoff_secs = (backoff_secs * 2).min(10);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr, TcpListener};

    #[test]
    fn normalize_local_probe_socket_addr_normalizes_loopback_and_wildcards() {
        let v4_loop = SocketAddr::from((Ipv4Addr::LOCALHOST, 11435));
        let v6_loop = SocketAddr::from((Ipv6Addr::LOCALHOST, 11435));

        assert_eq!(
            normalize_local_probe_socket_addr("http://127.0.0.1:11435/livez"),
            Some((v4_loop, "127.0.0.1:11435".to_string(), "/livez".to_string()))
        );
        assert_eq!(
            normalize_local_probe_socket_addr("http://localhost:11435/livez"),
            Some((v4_loop, "localhost:11435".to_string(), "/livez".to_string()))
        );
        assert_eq!(
            normalize_local_probe_socket_addr("http://0.0.0.0:11435/livez"),
            Some((v4_loop, "127.0.0.1:11435".to_string(), "/livez".to_string()))
        );
        assert_eq!(
            normalize_local_probe_socket_addr("http://[::]:11435/livez"),
            Some((v6_loop, "[::1]:11435".to_string(), "/livez".to_string()))
        );
        assert_eq!(
            normalize_local_probe_socket_addr("http://[::1]:11435/livez"),
            Some((v6_loop, "[::1]:11435".to_string(), "/livez".to_string()))
        );
        // Bare authority defaults path to /livez and case-insensitive scheme/hostname work.
        assert_eq!(
            normalize_local_probe_socket_addr("HTTP://LOCALHOST:11435"),
            Some((v4_loop, "localhost:11435".to_string(), "/livez".to_string()))
        );
        assert_eq!(
            normalize_local_probe_socket_addr("127.0.0.1:11435/readyz"),
            Some((v4_loop, "127.0.0.1:11435".to_string(), "/readyz".to_string()))
        );
    }

    #[test]
    fn normalize_local_probe_socket_addr_rejects_remote_and_malformed_urls() {
        let remote_v4 = format!("http://{}:11435/livez", Ipv4Addr::new(203, 0, 113, 10));
        let remote_v6 = format!(
            "http://[{}]:11435/livez",
            Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 1)
        );
        assert_eq!(normalize_local_probe_socket_addr(&remote_v4), None);
        assert_eq!(normalize_local_probe_socket_addr(&remote_v6), None);
        assert_eq!(
            normalize_local_probe_socket_addr("http://example.com:11435/livez"),
            None
        );
        assert_eq!(
            normalize_local_probe_socket_addr("http://localhost.example.com:11435/livez"),
            None
        );
        assert_eq!(
            normalize_local_probe_socket_addr("http://localhost@example.com:11435/livez"),
            None
        );
        assert_eq!(
            normalize_local_probe_socket_addr("https://127.0.0.1:11435/livez"),
            None
        );
        assert_eq!(
            normalize_local_probe_socket_addr("http://localhost:0/livez"),
            None
        );
        assert_eq!(
            normalize_local_probe_socket_addr("http://127.0.0.1:0/livez"),
            None
        );
        assert_eq!(
            normalize_local_probe_socket_addr("http://localhost:11435/livez\r\nX-Inject: 1"),
            None
        );
        assert_eq!(normalize_local_probe_socket_addr(""), None);
    }

    #[test]
    fn probe_local_http_liveness_succeeds_for_localhost_and_wildcard_against_live_loopback() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut req_buf = [0u8; 256];
                    let _ = stream.read(&mut req_buf);
                    let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
                }
            }
        });
        assert!(probe_local_http_liveness(&format!(
            "http://localhost:{port}/livez"
        )));
        assert!(probe_local_http_liveness(&format!(
            "http://0.0.0.0:{port}/livez"
        )));
        server.join().unwrap();
    }
}
