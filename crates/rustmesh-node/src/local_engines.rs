//! Local loopback inference engine guards (`rpc-server` and `llama-server`), binary discovery,
//! accelerator speed-hack env injection, and local OpenAI port/model probing.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use std::sync::Arc;
use rustmesh_hw::{
    attach_child_to_kill_on_close_job, detect_best_local_accelerator, snap_context_bucket,
    synthesize_accelerator_tuning, AcceleratorClass,
};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::probe::binary_available;
pub struct RpcChildGuard {
    pub child: Option<Child>,
    consecutive_spawn_failures: u32,
    next_retry_after: Option<std::time::Instant>,
}

impl RpcChildGuard {
    pub fn new(child: Option<Child>) -> Self {
        Self {
            child,
            consecutive_spawn_failures: 0,
            next_retry_after: None,
        }
    }

    pub fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            rustmesh_hw::terminate_child_process_group(&mut c);
        }
    }

    /// Terminates both a directly owned `rpc-server` child AND any adopted loopback
    /// `ggml-rpc-server` / `rpc-server` process from a previous `rustmesh-node` restart
    /// listening on `127.0.0.1:<port>`, ensuring upgraded binaries take effect immediately.
    pub fn stop_all_on_port(&mut self, port: Option<u16>) {
        self.stop();
        let Some(p) = port else {
            return;
        };
        if !Self::is_port_listening(p) {
            return;
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            let script = format!(
                "$conns = Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort {p} -State Listen -ErrorAction SilentlyContinue; \
                 foreach ($c in $conns) {{ \
                   $pr = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue; \
                   if ($pr -and $pr.ProcessName -match 'rpc-server') {{ Stop-Process -Id $pr.Id -Force -ErrorAction SilentlyContinue }} \
                 }}"
            );
            let _ = Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-Command", &script])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(0x0800_0000)
                .status();
        }
        #[cfg(not(target_os = "windows"))]
        {
            let pattern = format!("rpc-server.*{p}");
            let _ = Command::new("pkill")
                .args(["-f", &pattern])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        for _ in 0..8 {
            if !Self::is_port_listening(p) {
                break;
            }
            std::thread::sleep(Duration::from_millis(80));
        }
    }

    pub fn is_port_listening(port: u16) -> bool {
        std::net::TcpStream::connect_timeout(
            &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
            Duration::from_millis(250),
        )
        .is_ok()
    }

    pub fn is_port_bound(port: u16) -> bool {
        match std::net::TcpListener::bind(std::net::SocketAddr::from(([127, 0, 0, 1], port))) {
            Ok(_listener) => false,
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => true,
            Err(_) => Self::is_port_listening(port),
        }
    }

    pub fn is_running(&mut self, port: u16) -> bool {
        if let Some(ref mut c) = self.child {
            // `llama.cpp rpc-server` is single-client while serving tensors and does not accept
            // extra probe sockets mid-load; trust OS process liveness (`try_wait == None`) so we
            // NEVER disturb or kill an actively serving rpc-server!
            if matches!(c.try_wait(), Ok(None)) {
                return true;
            }
            let _ = c.wait();
            self.child = None;
            return false;
        }
        // When adopting an already-running external rpc-server, `is_port_bound` detects
        // `EADDRINUSE` without opening a probe socket that would time out when single-client
        // `ggml-rpc-server` is mid-transfer streaming multi-GB weights.
        Self::is_port_bound(port) || Self::is_port_listening(port)
    }

    pub fn ensure_running(&mut self, port: u16, cache_dir: &Path) -> Result<bool, String> {
        if self.is_running(port) {
            self.consecutive_spawn_failures = 0;
            self.next_retry_after = None;
            return Ok(false);
        }
        if let Some(until) = self.next_retry_after {
            if std::time::Instant::now() < until {
                return Err(format!(
                    "rpc-server respawn cooling down after {} consecutive failure(s)",
                    self.consecutive_spawn_failures
                ));
            }
        }
        let mut spawned = match maybe_spawn_loopback_rpc_server(port, cache_dir) {
            Ok(c) => c,
            Err(e) => {
                self.record_spawn_failure();
                return Err(e);
            }
        };
        // Verify rpc-server actually bound 127.0.0.1:<port> (6s accommodates slower Optimus/Vulkan init)
        let deadline = std::time::Instant::now() + Duration::from_secs(6);
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let mut bound = false;
        while std::time::Instant::now() < deadline {
            if let Ok(Some(status)) = spawned.try_wait() {
                self.record_spawn_failure();
                let hint = if cfg!(target_os = "macos") {
                    "check Metal runtime, codesign/quarantine, or port conflict on 127.0.0.1"
                } else if cfg!(target_os = "linux") {
                    "check CUDA/ROCm/Vulkan driver, libgomp1, or port conflict on 127.0.0.1"
                } else {
                    "check VC++ runtime, CUDA/Vulkan driver, or port conflict on 127.0.0.1"
                };
                return Err(format!(
                    "rpc-server exited immediately with status {status} ({hint})."
                ));
            }
            if std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(150)).is_ok() {
                bound = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(120));
        }
        if !bound {
            // Kill wedged/unresponsive rpc-server process group immediately so zombie processes never leak OS handles!
            rustmesh_hw::terminate_child_process_group(&mut spawned);
            self.record_spawn_failure();
            return Err(format!(
                "rpc-server did not accept TCP on 127.0.0.1:{port} within 6s; terminated cleanly to prevent handle leaks."
            ));
        }
        self.consecutive_spawn_failures = 0;
        self.next_retry_after = None;
        self.child = Some(spawned);
        Ok(true)
    }

    fn record_spawn_failure(&mut self) {
        self.consecutive_spawn_failures = self.consecutive_spawn_failures.saturating_add(1);
        let backoff_secs = (5u64
            .saturating_mul(1u64 << self.consecutive_spawn_failures.min(4)))
        .min(60);
        self.next_retry_after = Some(std::time::Instant::now() + Duration::from_secs(backoff_secs));
    }
}

impl Drop for RpcChildGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

fn standard_engine_search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(self_exe) = std::env::current_exe() {
        if let Some(dir) = self_exe.parent() {
            roots.push(dir.to_path_buf());
        }
    }
    for env_key in ["RUSTMESH_INSTALL_DIR", "RUSTMESH_DATA_DIR", "RUSTMESH_NODE_DIR"] {
        if let Ok(val) = std::env::var(env_key) {
            let p = PathBuf::from(val.trim());
            if !p.as_os_str().is_empty() {
                roots.push(p.join("engine"));
                roots.push(p.join("bin"));
                roots.push(p);
            }
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let rm = PathBuf::from(local_app).join("RustMesh");
        roots.push(rm.join("engine"));
        roots.push(rm.join("bin"));
        roots.push(rm.join("node"));
    }
    if let Ok(xdg_data) = std::env::var("XDG_DATA_HOME") {
        let xp = PathBuf::from(xdg_data.trim());
        if !xp.as_os_str().is_empty() {
            let rm = xp.join("rustmesh");
            roots.push(rm.join("engine"));
            roots.push(rm.join("bin"));
            roots.push(rm);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let hp = PathBuf::from(home.trim());
        if !hp.as_os_str().is_empty() {
            let mac_rm = hp
                .join("Library")
                .join("Application Support")
                .join("RustMesh");
            roots.push(mac_rm.join("engine"));
            roots.push(mac_rm.join("bin"));
            roots.push(mac_rm.join("node"));
            let xdg_rm = hp.join(".local").join("share").join("rustmesh");
            roots.push(xdg_rm.join("engine"));
            roots.push(xdg_rm.join("bin"));
            roots.push(xdg_rm);
            roots.push(hp.join(".local").join("bin"));
            roots.push(hp.join(".rustmesh"));
        }
    }
    roots.push(node_data_dir());
    #[cfg(target_os = "macos")]
    {
        roots.push(PathBuf::from("/opt/homebrew/bin"));
        roots.push(PathBuf::from("/usr/local/bin"));
    }
    #[cfg(target_os = "linux")]
    {
        roots.push(PathBuf::from("/usr/local/bin"));
    }
    roots
}

/// Locates `ggml-rpc-server` (llama.cpp b13360+) or legacy `rpc-server`, preferring native CUDA over portable Vulkan:
/// 1) `RUSTMESH_RPC_SERVER_BIN`
/// 2) Sibling & standard RustMesh install folders (`cuda/`, `engine/`, `.`, `bin/`, `vulkan/`)
/// 3) WinGet `ggml.llamacpp*` package on Windows
/// 4) `PATH`
pub fn resolve_rpc_server_binary() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("RUSTMESH_RPC_SERVER_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let exe_names: &[&str] = if cfg!(target_os = "windows") {
        &["ggml-rpc-server.exe", "rpc-server.exe"]
    } else {
        &["ggml-rpc-server", "rpc-server"]
    };
    for dir in standard_engine_search_roots() {
        for sub in ["cuda", "engine", "", "bin", "vulkan", "windows", "linux", "macos"] {
            for exe_name in exe_names {
                let cand = if sub.is_empty() {
                    dir.join(exe_name)
                } else {
                    dir.join(sub).join(exe_name)
                };
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let pkg_root = PathBuf::from(local_app)
                .join("Microsoft")
                .join("WinGet")
                .join("Packages");
            if let Ok(entries) = std::fs::read_dir(pkg_root) {
                for entry in entries.flatten() {
                    let fname = entry.file_name().to_string_lossy().to_ascii_lowercase();
                    if fname.starts_with("ggml.llamacpp") {
                        for exe_name in exe_names {
                            let cand = entry.path().join(exe_name);
                            if cand.is_file() {
                                return Some(cand);
                            }
                        }
                    }
                }
            }
        }
    }
    for (bin_name, exe_name) in [
        ("ggml-rpc-server", exe_names[0]),
        ("rpc-server", exe_names[1]),
    ] {
        if binary_available(bin_name) {
            return Some(PathBuf::from(exe_name));
        }
    }
    None
}

/// Locates native `llama-server` for zero-RPC-hop local model serving behind encrypted QUIC OpenAI tunnels.
pub fn resolve_llama_server_binary() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("RUSTMESH_LLAMA_SERVER_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let exe_name = if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    for dir in standard_engine_search_roots() {
        for sub in ["cuda", "engine", "", "bin", "vulkan", "windows", "linux", "macos"] {
            let cand = if sub.is_empty() {
                dir.join(exe_name)
            } else {
                dir.join(sub).join(exe_name)
            };
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let pkg_root = PathBuf::from(local_app)
                .join("Microsoft")
                .join("WinGet")
                .join("Packages");
            if let Ok(entries) = std::fs::read_dir(pkg_root) {
                for entry in entries.flatten() {
                    let fname = entry.file_name().to_string_lossy().to_ascii_lowercase();
                    if fname.starts_with("ggml.llamacpp") {
                        let cand = entry.path().join("llama-server.exe");
                        if cand.is_file() {
                            return Some(cand);
                        }
                    }
                }
            }
        }
    }
    if binary_available("llama-server") {
        return Some(PathBuf::from(exe_name));
    }
    None
}


pub fn node_data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("RUSTMESH_NODE_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local_app).join("RustMesh").join("node");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".rustmesh");
    }
    std::env::temp_dir().join("rustmesh-node")
}

fn bounded_stderr_stdio(log_path: &Path) -> Stdio {
    if let Some(parent) = log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null())
}

pub fn maybe_spawn_loopback_rpc_server(port: u16, cache_dir: &Path) -> Result<Child, String> {
    let bin = resolve_rpc_server_binary().ok_or_else(|| {
        "rpc-server binary not found next to rustmesh-node, in WinGet, or on PATH.".to_string()
    })?;
    let _ = std::fs::create_dir_all(cache_dir);
    let stderr_log = cache_dir.join("rpc-server-stderr.log");
    let tuning_hw = detect_best_local_accelerator();
    let tuning = synthesize_accelerator_tuning(&tuning_hw.0, tuning_hw.1, std::env::consts::OS);
    let mut cmd = Command::new(&bin);
    // Strict security & Cat 5 speed invariants:
    // - `-H 127.0.0.1`: NEVER expose raw unauthenticated rpc-server on LAN!
    // - `-c`: Enable local tensor weight cache so restarts don't re-transfer 20GB over Cat 5!
    cmd.args(["-H", "127.0.0.1", "-p", &port.to_string(), "-c"])
        .env("XDG_CACHE_HOME", cache_dir)
        .env("LLAMA_CACHE", cache_dir)
        .env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(bounded_stderr_stdio(&stderr_log));
    for (k, v) in &tuning.env_vars {
        cmd.env(k, v);
    }
    if let Some(parent) = bin.parent() {
        if parent.is_dir() {
            cmd.current_dir(parent);
            rustmesh_core::apply_engine_shared_lib_env(&mut cmd, parent);
        }
    }
    rustmesh_hw::configure_zero_orphan_child_command(&mut cmd);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        // Keep Endpoint GPU workers at NORMAL_PRIORITY_CLASS so `rustmesh-node`'s ABOVE_NORMAL
        // QUIC mesh transport & heartbeat loop strictly preempts worker CPU bursts.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;
        cmd.creation_flags(CREATE_NO_WINDOW | NORMAL_PRIORITY_CLASS);
    }
    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to launch loopback rpc-server '{}': {e}", bin.display()))?;
    let _ = attach_child_to_kill_on_close_job(&child);
    Ok(child)
}

pub struct LocalServeChildGuard {
    pub child: Option<Child>,
    pub served_alias: Option<String>,
    pub port: u16,
    /// Held for the full lifetime of a non-replacing JIT child so a new managed
    /// RPC workload cannot race GPU admission after the idle check.
    pub idle_rpc_lease: Option<tokio::sync::OwnedRwLockWriteGuard<()>>,
}

impl LocalServeChildGuard {
    pub fn new(port: u16) -> Self {
        Self {
            child: None,
            served_alias: None,
            port,
            idle_rpc_lease: None,
        }
    }

    /// Returns `true` if the managed local `llama-server` child process is still alive in VRAM.
    /// Hoisted outside `run_connected_session` in v1.2.0 so brief Wi-Fi/Tailscale/cable blips
    /// NEVER unload a warm 12B–24B model on reconnect!
    pub fn is_running(&mut self) -> bool {
        if let Some(ref mut c) = self.child {
            if matches!(c.try_wait(), Ok(None)) {
                return true;
            }
            let _ = c.wait();
            self.child = None;
            self.served_alias = None;
            self.idle_rpc_lease = None;
        }
        false
    }

    pub fn stop(&mut self) -> String {
        let message = if let Some(mut c) = self.child.take() {
            rustmesh_hw::terminate_child_process_group(&mut c);
            let old = self.served_alias.take().unwrap_or_else(|| "model".to_string());
            format!("Stopped local llama-server for '{old}' and freed VRAM.")
        } else {
            self.served_alias = None;
            "No remote-served local llama-server was running.".to_string()
        };
        self.idle_rpc_lease = None;
        message
    }
}

impl Drop for LocalServeChildGuard {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

pub async fn wait_local_http_health(port: u16, timeout_secs: u64) -> bool {
    let deadline = std::time::Instant::now() + Duration::from_secs(timeout_secs);
    while std::time::Instant::now() < deadline {
        if probe_local_http_health_once(port).await {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(350)).await;
    }
    false
}

async fn probe_local_http_health_once(port: u16) -> bool {
    if let Ok(Ok(mut stream)) = tokio::time::timeout(
        Duration::from_millis(500),
        TcpStream::connect(("127.0.0.1", port)),
    )
    .await
    {
        let req = format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
        if stream.write_all(req.as_bytes()).await.is_ok() {
            let mut buf = Vec::with_capacity(512);
            let _ = tokio::time::timeout(
                Duration::from_millis(600),
                (&mut stream).take(256 * 1024).read_to_end(&mut buf),
            )
            .await;
            let txt = String::from_utf8_lossy(&buf);
            if txt.starts_with("HTTP/1.1 200") || txt.starts_with("HTTP/1.0 200") {
                return true;
            }
        }
    }
    false
}

/// Reads the last `max_lines` non-empty lines from the peer's `llama-server-stderr.log`
/// so startup failures report the exact engine diagnostic instead of a blind timeout.
pub fn read_local_llama_stderr_tail(max_lines: usize) -> String {
    let path = node_data_dir().join("llama-server-stderr.log");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return String::new();
    };
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return String::new();
    }
    let start = lines.len().saturating_sub(max_lines.max(1));
    let joined = lines[start..].join(" | ");
    if joined.len() > 600 {
        format!("...{}", &joined[joined.len().saturating_sub(600)..])
    } else {
        joined
    }
}

/// Waits for `127.0.0.1:<port>/health` to return HTTP 200 while checking the launched
/// `llama-server` child process on every tick. If the process crashes or exits early,
/// this fails immediately (in `< 1s`) with the exit status and stderr excerpt instead
/// of blocking for the full timeout window.
pub async fn wait_local_http_health_guarded(
    port: u16,
    timeout_secs: u64,
    launched_pid: u32,
    serve_guard: &Arc<tokio::sync::Mutex<LocalServeChildGuard>>,
) -> Result<(), String> {
    let deadline = std::time::Instant::now() + Duration::from_secs(timeout_secs);
    while std::time::Instant::now() < deadline {
        {
            let mut guard = serve_guard.lock().await;
            match guard.child.as_mut() {
                Some(child) if child.id() == launched_pid => {
                    match child.try_wait() {
                        Ok(Some(status)) => {
                            let tail = read_local_llama_stderr_tail(6);
                            return Err(if tail.is_empty() {
                                format!("Local llama-server exited prematurely ({status}) before becoming healthy.")
                            } else {
                                format!("Local llama-server exited prematurely ({status}): {tail}")
                            });
                        }
                        Ok(None) => {}
                        Err(e) => {
                            return Err(format!("Failed polling local llama-server process status: {e}"));
                        }
                    }
                }
                _ => {
                    return Err("PEER_MODEL_CHANGED: local llama-server child was replaced during startup.".to_string());
                }
            }
        }
        if probe_local_http_health_once(port).await {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(350)).await;
    }
    let tail = read_local_llama_stderr_tail(4);
    Err(if tail.is_empty() {
        format!("Local llama-server failed to become healthy within {timeout_secs}s.")
    } else {
        format!("Local llama-server failed to become healthy within {timeout_secs}s (stderr: {tail})")
    })
}

/// Resolves exact `--model-draft` + `--spec-type` CLI flags for an auto-matched sidecar drafter
/// (`draft-dflash2`, `draft-dflash`, `draft-dspark`, or `draft-mtp`), matching Hub `command_builder.rs`
/// so an MTP drafter (`mtp-*.gguf`) is never mis-flagged as `draft-dflash`.
pub fn resolve_sidecar_drafter_cli_args(
    drafter_path: &Path,
    llama_build: Option<u64>,
    supports_dflash2: bool,
    supports_dflash: bool,
    supports_dspark: bool,
    supports_mtp: bool,
) -> Option<Vec<String>> {
    let draft_insp = rustmesh_core::inspect_gguf_header_quick(drafter_path);
    if draft_insp
        .architecture
        .as_deref()
        .is_some_and(|a| a.to_ascii_lowercase().ends_with("_mtp_support"))
    {
        return None;
    }
    let leaf = drafter_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_dflash2 = (leaf.contains("dflash2") || leaf.contains("dflash-2")) && supports_dflash2;
    let is_dflash1 = !is_dflash2
        && (leaf.contains("dflash") || leaf.contains("sagittarius"))
        && supports_dflash;
    let is_dspark = !is_dflash2 && !is_dflash1 && leaf.contains("dspark") && supports_dspark;
    let is_mtp = !is_dflash2 && !is_dflash1 && !is_dspark && leaf.contains("mtp") && supports_mtp;

    let (spec_flag, gamma) = if is_dflash2 {
        ("draft-dflash2", 7u32)
    } else if is_dflash1 {
        ("draft-dflash", 7u32)
    } else if is_dspark {
        ("draft-dspark", 7u32)
    } else if is_mtp {
        let is_two_head_mtp2 = leaf.starts_with("mtp-")
            || leaf.starts_with("mtp_")
            || leaf.contains("mtp-2")
            || leaf.contains("mtp2");
        ("draft-mtp", if is_two_head_mtp2 { 2u32 } else { 4u32 })
    } else {
        return None;
    };

    let mut out = vec![
        "--model-draft".to_string(),
        drafter_path.display().to_string(),
        "--spec-type".to_string(),
        spec_flag.to_string(),
    ];
    if is_mtp && llama_build.unwrap_or(13_525) >= 13_435 {
        out.push("--spec-draft-ngl".to_string());
        out.push("all".to_string());
        out.push("--spec-draft-n-ubatch".to_string());
        out.push("64".to_string());
    }
    out.push("--spec-draft-n-max".to_string());
    out.push(gamma.to_string());
    Some(out)
}

pub fn binary_supports_flag(bin: &Path, needle: &str) -> bool {
    let mut cmd = Command::new(bin);
    cmd.arg("--help").stdin(Stdio::null());
    if let Some(parent) = bin.parent() {
        if parent.is_dir() {
            rustmesh_core::apply_engine_shared_lib_env(&mut cmd, parent);
        }
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd.output()
        .ok()
        .map(|o| {
            let txt = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            txt.contains(needle)
        })
        .unwrap_or(false)
}

pub fn spawn_local_cuda_llama_server(
    model_path: &Path,
    alias: &str,
    port: u16,
    context_tokens: u32,
    kv_cache_quant: &str,
    parallel_slots: u32,
    spec_type: &str,
) -> Result<Child, String> {
    spawn_local_llama_server_impl(
        model_path, alias, port, context_tokens, kv_cache_quant, parallel_slots, spec_type, false,
    )
}

/// Launch exactly the admitted JIT allocation: no automatic context/slot/KV
/// changes, sidecar discovery, host tensor offload, or engine memory fitting.
pub fn spawn_local_cuda_llama_server_if_idle(
    model_path: &Path,
    alias: &str,
    port: u16,
    context_tokens: u32,
    kv_cache_quant: &str,
    parallel_slots: u32,
    spec_type: &str,
) -> Result<Child, String> {
    spawn_local_llama_server_impl(
        model_path, alias, port, context_tokens, kv_cache_quant, parallel_slots, spec_type, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_local_llama_server_impl(
    model_path: &Path,
    alias: &str,
    port: u16,
    context_tokens: u32,
    kv_cache_quant: &str,
    parallel_slots: u32,
    spec_type: &str,
    strict_jit: bool,
) -> Result<Child, String> {
    let bin = resolve_llama_server_binary().ok_or_else(|| {
        let hint = if cfg!(target_os = "windows") {
            "windows/cuda/llama-server.exe"
        } else if cfg!(target_os = "macos") {
            "macos/llama-server"
        } else {
            "linux/llama-server"
        };
        format!("llama-server binary not found next to rustmesh-node ({hint}) or on PATH.")
    })?;
    if strict_jit {
        if context_tokens == 0 || parallel_slots == 0 {
            return Err("JIT context_tokens and parallel_slots must be non-zero.".to_string());
        }
        if !matches!(kv_cache_quant, "q4_0" | "q4_1" | "q5_0" | "q5_1" | "q8_0" | "f16") {
            return Err("JIT KV cache type must be an explicit supported quantisation.".to_string());
        }
        let spec = spec_type.trim();
        if !spec.is_empty()
            && !spec.eq_ignore_ascii_case("none")
            && spec.split(',').any(|kind| !kind.trim().starts_with("ngram-"))
        {
            return Err("JIT sidecar drafting requires a separate memory budget.".to_string());
        }
        if !binary_supports_flag(&bin, "--fit") {
            return Err("JIT requires an engine supporting explicit --fit off.".to_string());
        }
    }
    let tuning_hw = detect_best_local_accelerator();
    let tuning = synthesize_accelerator_tuning(&tuning_hw.0, tuning_hw.1, std::env::consts::OS);
    let is_constrained_8gb = tuning.class == AcceleratorClass::NvidiaAmpereMobile8Gb
        || tuning.is_mobile_or_tgp_constrained
        || tuning_hw.1 <= 8_400;

    let ctx = if strict_jit {
        context_tokens
    } else {
        snap_context_bucket(if is_constrained_8gb {
            context_tokens.clamp(2_048, 16_384)
        } else {
            context_tokens.clamp(2_048, 4_194_304)
        })
    };
    let slots = if strict_jit {
        parallel_slots
    } else {
        parallel_slots.clamp(1, if is_constrained_8gb { 2 } else { 8 })
    };
    let kv = if strict_jit {
        kv_cache_quant
    } else if is_constrained_8gb {
        "q4_0"
    } else {
        match kv_cache_quant.trim().to_ascii_lowercase().as_str() {
            "q4_0" => "q4_0",
            "q4_1" => "q4_1",
            "q5_0" => "q5_0",
            "q5_1" => "q5_1",
            "q8_0" => "q8_0",
            "f16" => "f16",
            _ => tuning.recommended_kv_quant.as_str(),
        }
    };
    let use_kv_unified = slots > 1 && binary_supports_flag(&bin, "--kv-unified");
    let mut args = vec![
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--model".to_string(),
        model_path.display().to_string(),
        "--alias".to_string(),
        alias.to_string(),
        "--ctx-size".to_string(),
        ctx.to_string(),
        "--n-gpu-layers".to_string(),
        "999".to_string(),
        "--parallel".to_string(),
        slots.to_string(),
        "--cont-batching".to_string(),
        "--flash-attn".to_string(),
        "on".to_string(),
        "--cache-type-k".to_string(),
        kv.to_string(),
        "--cache-type-v".to_string(),
        kv.to_string(),
        "--batch-size".to_string(),
        tuning.recommended_batch_tokens.to_string(),
        "--ubatch-size".to_string(),
        tuning.recommended_ubatch_tokens.to_string(),
        "--cache-reuse".to_string(),
        if use_kv_unified { "0" } else { "256" }.to_string(),
        "--slot-prompt-similarity".to_string(),
        "0.5".to_string(),
        "--jinja".to_string(),
        "--metrics".to_string(),
    ];
    if use_kv_unified {
        args.push("--kv-unified".to_string());
    }
    if strict_jit {
        args.extend(["--fit".to_string(), "off".to_string()]);
    }
    let cpu_topo = rustmesh_hw::detect_cpu_core_topology();
    args.push("--threads".to_string());
    args.push(cpu_topo.recommended_decode_threads().to_string());
    args.push("--threads-batch".to_string());
    args.push(cpu_topo.recommended_batch_threads().to_string());
    let llama_build = rustmesh_core::probe_llama_binary_version(&bin).build_number;
    // Preserve zero-copy Metal / Strix Halo Unified Memory `mmap`; apply `--load-mode none` only on discrete PCIe VRAM.
    if !tuning.supports_unified_memory_zero_copy {
        if llama_build.is_some_and(|b| b >= 12_000) {
            args.push("--load-mode".to_string());
            args.push("none".to_string());
        } else {
            args.push("--no-mmap".to_string());
        }
    }
    // Auto-offload static multi-GB PLE/N-Gram lookup tables (e.g. `qwen4exp` per_layer_token_embd.weight)
    // to host RAM so 100% of active MoE compute layers stay resident in GPU VRAM.
    if !strict_jit {
        let gguf_insp = rustmesh_core::inspect_gguf_header_quick(model_path);
        for ov in rustmesh_core::recommended_ple_tensor_overrides(&gguf_insp) {
            args.push("-ot".to_string());
            args.push(ov);
        }
    }
    // Auto-pair local DFlash2 / DFlash / DSpark / MTP sidecar drafter when present & supported.
    let mut dflash2_paired = false;
    if let (false, Some(parent), Some(fname)) = (
        strict_jit,
        model_path.parent(),
        model_path.file_name().and_then(|n| n.to_str()),
    ) {
        let sib_files: Vec<String> = std::fs::read_dir(parent)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .collect();
        if let Some(drafter_name) = rustmesh_core::auto_match_dflash2_drafter(fname, &sib_files) {
            let drafter_path = parent.join(&drafter_name);
            if let Some(drafter_args) = resolve_sidecar_drafter_cli_args(
                &drafter_path,
                llama_build,
                binary_supports_flag(&bin, "draft-dflash2"),
                binary_supports_flag(&bin, "draft-dflash"),
                binary_supports_flag(&bin, "draft-dspark"),
                binary_supports_flag(&bin, "draft-mtp"),
            ) {
                args.extend(drafter_args);
                dflash2_paired = true;
            }
        }
    }
    let spec_clean = spec_type.trim();
    if !dflash2_paired && !spec_clean.is_empty() && !spec_clean.eq_ignore_ascii_case("none") {
        let effective_spec = if spec_clean.contains("draft-dflash") && !binary_supports_flag(&bin, "draft-dflash") {
            "ngram-mod,ngram-map-k4v"
        } else {
            spec_clean
        };
        args.push("--spec-type".to_string());
        args.push(effective_spec.to_string());
        if effective_spec.contains("ngram-mod") {
            args.push("--spec-ngram-mod-n-match".to_string());
            args.push("24".to_string());
            args.push("--spec-ngram-mod-n-min".to_string());
            args.push("48".to_string());
            args.push("--spec-ngram-mod-n-max".to_string());
            args.push("64".to_string());
        }
    }
    let stderr_log = node_data_dir().join("llama-server-stderr.log");
    let mut cmd = Command::new(&bin);
    cmd.args(&args)
        .env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(bounded_stderr_stdio(&stderr_log));
    for (k, v) in &tuning.env_vars {
        cmd.env(k, v);
    }
    // Always scrub inherited host `LLAMA_ARG_*` env vars so stale system env vars
    // (such as an unrelated `LLAMA_ARG_MMPROJ` or `LLAMA_ARG_MODEL`) never crash peers.
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().to_ascii_uppercase().starts_with("LLAMA_ARG_") {
            cmd.env_remove(name);
        }
    }
    if strict_jit {
        cmd.env_remove("GGML_RPC_SERVERS")
            .env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0");
        #[cfg(windows)]
        cmd.env_remove("APPDATA").env_remove("PROGRAMDATA");
    }
    if let Some(parent) = bin.parent() {
        if parent.is_dir() {
            cmd.current_dir(parent);
            rustmesh_core::apply_engine_shared_lib_env(&mut cmd, parent);
        }
    }
    rustmesh_hw::configure_zero_orphan_child_command(&mut cmd);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        // Keep Endpoint GPU workers at NORMAL_PRIORITY_CLASS so `rustmesh-node`'s ABOVE_NORMAL
        // QUIC mesh transport & heartbeat loop strictly preempts worker CPU bursts.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;
        cmd.creation_flags(CREATE_NO_WINDOW | NORMAL_PRIORITY_CLASS);
    }
    if strict_jit {
        std::net::TcpListener::bind(std::net::SocketAddr::from(([127, 0, 0, 1], port)))
            .map_err(|e| format!("JIT serve port became unavailable before spawn: {e}"))?;
    }
    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn local llama-server '{}': {e}", bin.display()))?;
    let _ = attach_child_to_kill_on_close_job(&child);
    Ok(child)
}

pub fn parse_openai_models_http_response(raw_http: &str) -> Vec<String> {
    let body = raw_http
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .or_else(|| raw_http.split_once("\n\n").map(|(_, b)| b))
        .unwrap_or(raw_http)
        .trim();
    let json_start = body.find('{').unwrap_or(0);
    let json_end = body.rfind('}').map(|i| i + 1).unwrap_or(body.len());
    if json_start >= json_end {
        return Vec::new();
    }
    let Ok(val) = serde_json::from_str::<Value>(&body[json_start..json_end]) else {
        return Vec::new();
    };
    val.get("data")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
                .filter(|id| !id.to_ascii_lowercase().contains("embed"))
                .collect()
        })
        .unwrap_or_default()
}

/// Probes a localhost OpenAI server (`127.0.0.1:<port>/v1/models`) with zero extra crate bloat.
pub async fn probe_local_openai_models(port: u16) -> Option<Vec<String>> {
    let mut stream = tokio::time::timeout(
        Duration::from_millis(500),
        TcpStream::connect(("127.0.0.1", port)),
    )
    .await
    .ok()?
    .ok()?;
    let req = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).await.ok()?;
    let mut buf = Vec::with_capacity(4096);
    let _ = tokio::time::timeout(
        Duration::from_millis(800),
        stream.take(256 * 1024).read_to_end(&mut buf),
    )
    .await;
    let txt = String::from_utf8_lossy(&buf);
    if !txt.starts_with("HTTP/1.1 200") && !txt.starts_with("HTTP/1.0 200") {
        return None;
    }
    Some(parse_openai_models_http_response(&txt))
}

/// Probes `127.0.0.1:<port>/slots` on a local `llama-server` to count actively processing slots
/// (prevents heartbeat `active_requests=0` and prevents mid-stream JIT eviction).
pub async fn probe_local_llama_active_slots(port: u16) -> u32 {
    let Ok(Ok(mut stream)) = tokio::time::timeout(
        Duration::from_millis(350),
        TcpStream::connect(("127.0.0.1", port)),
    )
    .await
    else {
        return 0;
    };
    let req = format!(
        "GET /slots HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).await.is_err() {
        return 0;
    }
    let mut buf = Vec::with_capacity(4096);
    let _ = tokio::time::timeout(
        Duration::from_millis(450),
        stream.take(256 * 1024).read_to_end(&mut buf),
    )
    .await;
    let txt = String::from_utf8_lossy(&buf);
    if !txt.starts_with("HTTP/1.1 200") && !txt.starts_with("HTTP/1.0 200") {
        return 0;
    }
    let body = txt
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .or_else(|| txt.split_once("\n\n").map(|(_, b)| b))
        .unwrap_or(&txt);
    let Ok(val) = serde_json::from_str::<Value>(body.trim()) else {
        return 0;
    };
    val.as_array()
        .map(|arr| {
            arr.iter()
                .filter(|slot| {
                    slot.get("is_processing").and_then(Value::as_bool).unwrap_or(false)
                        || slot.get("state").and_then(Value::as_u64).unwrap_or(0) > 0
                })
                .count() as u32
        })
        .unwrap_or(0)
}

pub async fn is_local_llama_server_busy(port: u16) -> bool {
    probe_local_llama_active_slots(port).await > 0
}

pub async fn resolve_active_openai_port(explicit: Option<u16>, auto_detect: bool) -> Option<u16> {
    if let Some(p) = explicit {
        return Some(p);
    }
    if !auto_detect {
        return None;
    }
    // Probes LM Studio (1234), Ollama (11434), Apple Silicon MLX / vllm-mlx (8000), and llama-server (8080)
    for cand in [1234u16, 11434u16, 8000u16, 8080u16] {
        if probe_local_openai_models(cand).await.is_some() {
            return Some(cand);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_drafter_cli_args_routes_mtp_dflash2_dflash_and_dspark_accurately() {
        let mtp = resolve_sidecar_drafter_cli_args(
            Path::new("mtp-gemma-4-12B-it.gguf"),
            Some(13_563),
            true,
            true,
            true,
            true,
        )
        .expect("mtp sidecar must resolve");
        assert!(mtp.windows(2).any(|w| w == ["--spec-type", "draft-mtp"]));
        assert!(mtp.windows(2).any(|w| w == ["--spec-draft-n-max", "2"]));
        assert!(mtp.windows(2).any(|w| w == ["--spec-draft-ngl", "all"]));
        assert!(mtp.windows(2).any(|w| w == ["--spec-draft-n-ubatch", "64"]));
        assert!(!mtp.iter().any(|a| a == "draft-dflash" || a == "draft-dflash2"));

        let df2 = resolve_sidecar_drafter_cli_args(
            Path::new("Qwen4-35B-A3B-DFlash2-MXFP4.gguf"),
            Some(13_563),
            true,
            true,
            true,
            true,
        )
        .expect("dflash2 sidecar must resolve");
        assert!(df2.windows(2).any(|w| w == ["--spec-type", "draft-dflash2"]));
        assert!(df2.windows(2).any(|w| w == ["--spec-draft-n-max", "7"]));

        let df1 = resolve_sidecar_drafter_cli_args(
            Path::new("dflash-Nemotron-74B.gguf"),
            Some(13_563),
            true,
            true,
            true,
            true,
        )
        .expect("dflash1 sidecar must resolve");
        assert!(df1.windows(2).any(|w| w == ["--spec-type", "draft-dflash"]));

        let ds = resolve_sidecar_drafter_cli_args(
            Path::new("dspark-30b.gguf"),
            Some(13_563),
            true,
            true,
            true,
            true,
        )
        .expect("dspark sidecar must resolve");
        assert!(ds.windows(2).any(|w| w == ["--spec-type", "draft-dspark"]));

        // If the peer binary does not advertise draft-mtp, skip rather than crashing with draft-dflash!
        assert!(resolve_sidecar_drafter_cli_args(
            Path::new("mtp-gemma-4-12B-it.gguf"),
            Some(13_563),
            true,
            true,
            true,
            false,
        )
        .is_none());
    }
}
