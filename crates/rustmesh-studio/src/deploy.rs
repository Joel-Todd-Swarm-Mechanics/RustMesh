//! Compute Node Agent Deployment Builder & Local Hub Daemon Config for RustMesh Studio.
//!
//! Focuses strictly on deploying `rustmesh-node` compute agents (USB kit, LAN/Tailscale join,
//! and signed QUIC fleet self-updates) plus explicit Local Hub daemon supervision.

/// Explicit configuration for deploying a `rustmesh-node` compute agent onto a machine.
#[derive(Debug, Clone)]
pub struct NodeAgentDeploySpec {
    pub target_os: String,   // "windows" | "linux" | "macos"
    pub route_mode: String,  // "lan" | "tailscale"
    pub max_vram_pct: u8,    // 30..=95
    pub start_rpc: bool,     // loopback-only RPC tunneled over QUIC TLS 1.3
    pub auto_openai: bool,   // expose local OpenAI engine over QUIC TLS 1.3
    pub install_autostart: bool,
}

impl Default for NodeAgentDeploySpec {
    fn default() -> Self {
        let host_os = if cfg!(target_os = "macos") {
            "macos"
        } else if cfg!(target_os = "linux") {
            "linux"
        } else {
            "windows"
        };
        Self {
            target_os: host_os.to_string(),
            route_mode: "lan".to_string(),
            max_vram_pct: 85,
            start_rpc: true,
            auto_openai: true,
            install_autostart: true,
        }
    }
}

impl NodeAgentDeploySpec {
    /// Builds the exact copyable `rustmesh-node join` CLI command from a signed Hub ticket.
    pub fn build_join_command(&self, lan_cmd: &str, tailscale_cmd: &str) -> String {
        let base = if self.route_mode == "tailscale" && !tailscale_cmd.is_empty() {
            tailscale_cmd.trim()
        } else {
            lan_cmd.trim()
        };
        if !base.contains(" join ") {
            return base.to_string();
        }
        let bin_prefix = if self.target_os == "windows" {
            "rustmesh-node.exe"
        } else {
            "./rustmesh-node"
        };
        let mut cmd = if let Some(rest) = base.strip_prefix("rustmesh-node.exe ") {
            format!("{bin_prefix} {rest}")
        } else if let Some(rest) = base.strip_prefix("./rustmesh-node ") {
            format!("{bin_prefix} {rest}")
        } else if let Some(rest) = base.strip_prefix("rustmesh-node ") {
            format!("{bin_prefix} {rest}")
        } else {
            base.to_string()
        };
        if !self.start_rpc {
            cmd = cmd.replace(" --start-rpc", "");
        }
        if !self.auto_openai {
            cmd = cmd.replace(" --auto-openai", "");
        }
        // Strip any pre-existing --max-vram-pct or --install-autostart flag before appending user settings
        let mut cleaned: Vec<&str> = Vec::new();
        let mut skip_next = false;
        for tok in cmd.split_whitespace() {
            if skip_next {
                skip_next = false;
                continue;
            }
            if tok == "--max-vram-pct" {
                skip_next = true;
                continue;
            }
            if tok == "--install-autostart" {
                continue;
            }
            cleaned.push(tok);
        }
        if self.install_autostart {
            cleaned.push("--install-autostart");
        }
        format!("{} --max-vram-pct {}", cleaned.join(" "), self.max_vram_pct)
    }

    /// Returns the matching plug-and-play USB Kit launcher command for the selected OS.
    pub fn usb_launcher_hint(&self) -> &'static str {
        match self.target_os.as_str() {
            "windows" => {
                if self.install_autostart {
                    "Run Join-RustMesh.cmd --install-autostart from the USB drive to install startup persistence and join the mesh"
                } else {
                    "Double-click Join-RustMesh.cmd on the USB drive (portable session join, no system changes)"
                }
            }
            "macos" => {
                if self.install_autostart {
                    "Double-click SETUP-MACOS-ONE-CLICK.command (or run ./join-rustmesh.sh --install-autostart) for LaunchAgent startup persistence on macOS"
                } else {
                    "Run ./join-rustmesh.sh --no-persist on macOS for a foreground session"
                }
            }
            _ => {
                if self.install_autostart {
                    "Run ./SETUP-LINUX-ONE-CLICK.sh (or ./join-rustmesh.sh --install-autostart) for permanent systemd boot persistence (Restart=always + linger)"
                } else {
                    "Run ./join-rustmesh.sh --no-persist on Linux (portable foreground session)"
                }
            }
        }
    }
}

/// Explicit local Hub Daemon launch specification.
#[derive(Debug, Clone)]
pub struct DaemonLaunchConfig {
    pub binary_path: String,
    pub http_bind: String,
    pub enable_lan_mesh: bool,
    pub quic_bind: String,
    pub cluster_id: String,
    pub shard_dir: String,
    pub upstream_openai_base: String,
}

/// Dynamically locates a RustMesh companion binary (`rustmesh-daemon` or `rustmesh-tray`) across:
/// 1. Explicit file hint (if already pointing to an existing file)
/// 2. `RUSTMESH_DAEMON_BIN` / `RUSTMESH_TRAY_BIN` environment variable
/// 3. Sibling directory of `std::env::current_exe()`
/// 4. OS standard user install folder (`%LOCALAPPDATA%\RustMesh\bin` or `$HOME/.local/bin`)
/// 5. System `PATH` directories
/// 6. Local workspace `target/release` directory
///
/// Works cleanly even when `RustMesh Studio.exe` is copied directly onto the user's Desktop.
pub fn resolve_hub_binary_path(exe_stem: &str, explicit_hint: Option<&str>) -> Option<std::path::PathBuf> {
    use std::path::{Path, PathBuf};
    let exe_name = if cfg!(target_os = "windows") {
        format!("{exe_stem}.exe")
    } else {
        exe_stem.to_string()
    };
    if let Some(h) = explicit_hint.map(str::trim).filter(|s| !s.is_empty()) {
        let hp = Path::new(h);
        if hp.is_file() {
            return Some(hp.to_path_buf());
        }
    }
    let env_key = if exe_stem.contains("tray") {
        "RUSTMESH_TRAY_BIN"
    } else {
        "RUSTMESH_DAEMON_BIN"
    };
    if let Ok(ev) = std::env::var(env_key) {
        let ep = PathBuf::from(ev.trim());
        if ep.is_file() {
            return Some(ep);
        }
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(parent) = cur.parent() {
            let sib = parent.join(&exe_name);
            if sib.is_file() {
                return Some(sib);
            }
        }
    }
    if cfg!(target_os = "windows") {
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let cand = PathBuf::from(local_app)
                .join("RustMesh")
                .join("bin")
                .join(&exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    } else if let Ok(home) = std::env::var("HOME") {
        let cand = PathBuf::from(home).join(".local").join("bin").join(&exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Some(path_os) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_os) {
            let cand = dir.join(&exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let rel = cwd.join("target").join("release").join(&exe_name);
        if rel.is_file() {
            return Some(rel);
        }
    }
    None
}

impl DaemonLaunchConfig {
    pub fn detect_explicit_defaults() -> Self {
        let exe_name = if cfg!(target_os = "windows") {
            "rustmesh-daemon.exe"
        } else {
            "rustmesh-daemon"
        };
        let resolved_daemon = resolve_hub_binary_path("rustmesh-daemon", None);
        let binary_path = resolved_daemon
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| exe_name.to_string());
        let shard_dir = std::env::var("RUSTMESH_SHARD_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                // Anchor default `models` folder beside the resolved daemon install root
                // (never `Desktop\..\models` when Studio is launched from a Desktop copy).
                let anchor = resolved_daemon.or_else(|| std::env::current_exe().ok());
                anchor
                    .and_then(|e| {
                        e.parent().and_then(|p| {
                            let p_name = p
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("")
                                .to_ascii_lowercase();
                            if p_name == "desktop" {
                                None
                            } else {
                                p.parent().map(|r| r.join("models"))
                            }
                        })
                    })
                    .map(|p| p.display().to_string())
            })
            .or_else(|| {
                if cfg!(target_os = "windows") {
                    std::env::var("LOCALAPPDATA")
                        .ok()
                        .map(|la| std::path::PathBuf::from(la).join("RustMesh").join("models").display().to_string())
                } else {
                    std::env::var("HOME")
                        .ok()
                        .map(|h| std::path::PathBuf::from(h).join(".local/share/rustmesh/models").display().to_string())
                }
            })
            .unwrap_or_else(|| "./models".to_string());
        Self {
            binary_path,
            http_bind: std::env::var("RUSTMESH_BIND")
                .unwrap_or_else(|_| "127.0.0.1:11435".to_string()),
            enable_lan_mesh: true,
            quic_bind: std::env::var("RUSTMESH_MESH_QUIC_BIND")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "0.0.0.0:11436".to_string()),
            cluster_id: std::env::var("RUSTMESH_CLUSTER_ID")
                .unwrap_or_else(|_| "rustmesh-private-mesh".to_string()),
            shard_dir,
            upstream_openai_base: std::env::var("RUSTMESH_UPSTREAM_OPENAI_BASE")
                .unwrap_or_else(|_| "http://127.0.0.1:1234/v1".to_string()),
        }
    }

    pub fn env_preview_lines(&self) -> Vec<(String, String)> {
        vec![
            ("RUSTMESH_BIND".into(), self.http_bind.clone()),
            (
                "RUSTMESH_ENABLE_LAN_MESH".into(),
                if self.enable_lan_mesh { "1".into() } else { "0".into() },
            ),
            ("RUSTMESH_MESH_QUIC_BIND".into(), self.quic_bind.clone()),
            ("RUSTMESH_CLUSTER_ID".into(), self.cluster_id.clone()),
            ("RUSTMESH_SHARD_DIR".into(), self.shard_dir.clone()),
            (
                "RUSTMESH_UPSTREAM_OPENAI_BASE".into(),
                self.upstream_openai_base.clone(),
            ),
        ]
    }
}

/// Summary returned by 1-click portable USB kit synchronization.
#[derive(Debug, Clone)]
pub struct UsbKitSyncReport {
    pub target_dir: String,
    pub synced_items: Vec<String>,
    pub oob_pubkey_included: bool,
}

/// Probes whether a mounted directory is writable without leaving artefacts behind.
fn is_directory_writable_probe(dir: &std::path::Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if std::fs::metadata(dir)
        .map(|m| m.permissions().readonly())
        .unwrap_or(true)
    {
        return false;
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let probe = dir.join(format!(
        ".rustmesh_usb_probe_{}_{}",
        std::process::id(),
        stamp
    ));
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(file) => {
            drop(file);
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn is_macos_system_volume_name(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.starts_with('.') {
        return true;
    }
    matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "macintosh hd"
            | "macintosh hd - data"
            | "data"
            | "preboot"
            | "recovery"
            | "vm"
            | "update"
            | "hardware"
            | "xarts"
            | "iscpreboot"
            | "system"
    )
}

pub(crate) fn select_single_writable_blank_usb_mount(
    candidates: &[std::path::PathBuf],
) -> Option<std::path::PathBuf> {
    let mut writable_unique: Vec<std::path::PathBuf> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for cand in candidates {
        if !is_directory_writable_probe(cand) {
            continue;
        }
        let canon = cand.canonicalize().unwrap_or_else(|_| cand.clone());
        let key = if cfg!(target_os = "windows") {
            canon.to_string_lossy().to_ascii_lowercase()
        } else {
            canon.to_string_lossy().into_owned()
        };
        if seen.insert(key) {
            writable_unique.push(cand.clone());
        }
    }
    if writable_unique.len() == 1 {
        writable_unique.into_iter().next()
    } else {
        None
    }
}

fn discover_single_blank_removable_usb_volume() -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    #[cfg(target_os = "windows")]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalDrives() -> u32;
            fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
        }
        const DRIVE_REMOVABLE: u32 = 2;
        let mask = unsafe { GetLogicalDrives() };
        for bit in 3u32..26 {
            if (mask & (1u32 << bit)) == 0 {
                continue;
            }
            let ch = (b'A' + bit as u8) as char;
            let root_wide: [u16; 4] = [ch as u16, b':' as u16, b'\\' as u16, 0];
            if unsafe { GetDriveTypeW(root_wide.as_ptr()) } == DRIVE_REMOVABLE {
                candidates.push(std::path::PathBuf::from(format!("{ch}:\\")));
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(entries) = std::fs::read_dir("/Volumes") {
            for e in entries.flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().to_string();
                if is_macos_system_volume_name(&name) {
                    continue;
                }
                let is_symlink = std::fs::symlink_metadata(&p)
                    .map(|m| m.file_type().is_symlink())
                    .unwrap_or(true);
                if is_symlink {
                    continue;
                }
                if p.canonicalize().ok().as_deref() == Some(std::path::Path::new("/")) {
                    continue;
                }
                candidates.push(p);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        let user_opt = std::env::var("USER")
            .or_else(|_| std::env::var("LOGNAME"))
            .ok()
            .map(|u| u.trim().to_string())
            .filter(|u| !u.is_empty());
        for mount_root in ["/run/media", "/media"] {
            if let Some(ref u) = user_opt {
                let user_dir = std::path::Path::new(mount_root).join(u);
                if let Ok(entries) = std::fs::read_dir(&user_dir) {
                    for e in entries.flatten() {
                        let name = e.file_name().to_string_lossy().to_string();
                        if !name.starts_with('.') {
                            candidates.push(e.path());
                        }
                    }
                }
            } else if let Ok(users) = std::fs::read_dir(mount_root) {
                for uent in users.flatten() {
                    if let Ok(vols) = std::fs::read_dir(uent.path()) {
                        for vent in vols.flatten() {
                            let name = vent.file_name().to_string_lossy().to_string();
                            if !name.starts_with('.') {
                                candidates.push(vent.path());
                            }
                        }
                    }
                }
            }
        }
    }
    select_single_writable_blank_usb_mount(&candidates)
}

/// Auto-discovers a mounted RustMesh USB kit drive, a single writable blank removable USB drive,
/// or a local sibling `usb-kit` folder with zero hardcoded drive letters or user paths.
pub fn discover_usb_kit_target(custom_dir: Option<&str>) -> Option<std::path::PathBuf> {
    if let Some(raw) = custom_dir.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(std::path::PathBuf::from(raw));
    }
    // Tier 1: Existing stamped RustMesh USB drive
    #[cfg(target_os = "windows")]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalDrives() -> u32;
            fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
        }
        const DRIVE_REMOVABLE: u32 = 2;
        const DRIVE_FIXED: u32 = 3;
        let mask = unsafe { GetLogicalDrives() };
        for desired_type in [DRIVE_REMOVABLE, DRIVE_FIXED] {
            for bit in 3u32..26 {
                if (mask & (1u32 << bit)) == 0 {
                    continue;
                }
                let ch = (b'A' + bit as u8) as char;
                let root_wide: [u16; 4] = [ch as u16, b':' as u16, b'\\' as u16, 0];
                let dtype = unsafe { GetDriveTypeW(root_wide.as_ptr()) };
                if dtype != desired_type {
                    continue;
                }
                let root = std::path::PathBuf::from(format!("{ch}:\\"));
                if root.join("SETUP-ALL-ONE-CLICK.cmd").is_file()
                    || root.join("Join-RustMesh.cmd").is_file()
                    || root.join("join-rustmesh.sh").is_file()
                {
                    return Some(root);
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(entries) = std::fs::read_dir("/Volumes") {
            for e in entries.flatten() {
                let p = e.path();
                if p.join("SETUP-MACOS-ONE-CLICK.command").is_file()
                    || p.join("join-rustmesh.sh").is_file()
                    || p.join("Join-RustMesh.cmd").is_file()
                {
                    return Some(p);
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        for mount_base in ["/run/media", "/media", "/mnt"] {
            if let Ok(entries) = std::fs::read_dir(mount_base) {
                for e in entries.flatten() {
                    let p = e.path();
                    if p.join("join-rustmesh.sh").is_file()
                        || p.join("SETUP-LINUX-ONE-CLICK.sh").is_file()
                        || p.join("Join-RustMesh.cmd").is_file()
                    {
                        return Some(p);
                    }
                    if let Ok(sub) = std::fs::read_dir(&p) {
                        for se in sub.flatten() {
                            let sp = se.path();
                            if sp.join("join-rustmesh.sh").is_file()
                                || sp.join("SETUP-LINUX-ONE-CLICK.sh").is_file()
                                || sp.join("Join-RustMesh.cmd").is_file()
                            {
                                return Some(sp);
                            }
                        }
                    }
                }
            }
        }
    }
    // Tier 2: Unambiguous single writable blank removable USB drive
    if let Some(blank_usb) = discover_single_blank_removable_usb_volume() {
        return Some(blank_usb);
    }
    // Tier 3: Fallback to sibling `<install_root>/usb-kit` beside Studio
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().and_then(|p| p.parent()).map(|r| r.join("usb-kit")))
        .filter(|p| p.is_dir())
}

/// Locates this Hub's public Ed25519 SSH key (strictly `.pub`, never private keys) so
/// USB-enrolled endpoints can enable zero-password SSH OOB recovery automatically.
fn find_hub_oob_public_ssh_key() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(std::path::PathBuf::from)?;
    let ssh_dir = home.join(".ssh");
    for name in ["rustmesh_oob_ed25519.pub", "id_ed25519.pub"] {
        let p = ssh_dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn set_unix_executable_mode(path: &std::path::Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

/// Inspect executable headers instead of inferring the destination from filenames.
fn portable_binary_targets(path: &std::path::Path) -> Result<Vec<(&'static str, &'static str)>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut header = [0u8; 512];
    let len = file.metadata().map_err(|e| e.to_string())?.len().min(512) as usize;
    file.read_exact(&mut header[..len]).map_err(|e| e.to_string())?;
    let cpu = |n| match n { 0x0100_0007 => Some("x86_64"), 0x0100_000c => Some("aarch64"), _ => None };
    let targets = if len >= 64 && header[..2] == *b"MZ" {
        let offset = u32::from_le_bytes(header[60..64].try_into().map_err(|_| "PE offset")?);
        file.seek(SeekFrom::Start(offset as u64)).map_err(|e| e.to_string())?;
        let mut pe = [0; 6];
        file.read_exact(&mut pe).map_err(|e| e.to_string())?;
        if pe[..4] != *b"PE\0\0" { return Err("Invalid PE signature".into()); }
        match u16::from_le_bytes([pe[4], pe[5]]) {
            0x8664 => vec![("windows", "x86_64")],
            0xaa64 => vec![("windows", "aarch64")],
            _ => vec![],
        }
    } else if len >= 20 && header[..6] == *b"\x7fELF\x02\x01" {
        match u16::from_le_bytes([header[18], header[19]]) {
            62 => vec![("linux", "x86_64")],
            183 => vec![("linux", "aarch64")],
            _ => vec![],
        }
    } else if len >= 8 && header[..4] == [0xcf, 0xfa, 0xed, 0xfe] {
        cpu(u32::from_le_bytes(header[4..8].try_into().map_err(|_| "Mach-O CPU")?))
            .map(|arch| vec![("macos", arch)]).unwrap_or_default()
    } else if len >= 8 && matches!(&header[..4], [0xca, 0xfe, 0xba, 0xbe] | [0xca, 0xfe, 0xba, 0xbf]) {
        let count = u32::from_be_bytes(header[4..8].try_into().map_err(|_| "Mach-O count")?) as usize;
        let stride = if header[3] == 0xbf { 32 } else { 20 };
        if count == 0 || count > 8 || 8 + count * stride > len { return Err("Invalid universal binary".into()); }
        (0..count).filter_map(|n| {
            let pos = 8 + n * stride;
            cpu(u32::from_be_bytes(header[pos..pos+4].try_into().ok()?)).map(|arch| ("macos", arch))
        }).collect()
    } else { vec![] };
    if targets.is_empty() { return Err(format!("Unsupported executable format or CPU: {}", path.display())); }
    Ok(targets)
}

fn copy_usb_binary(src: &std::path::Path, dst: &std::path::Path) -> Result<(), String> {
    for ancestor in dst.ancestors() {
        if let Ok(meta) = std::fs::symlink_metadata(ancestor) {
            #[cfg(windows)]
            { use std::os::windows::fs::MetadataExt;
                if meta.file_attributes() & 0x400 != 0 { return Err("USB output contains a reparse point".into()); }
            }
            if meta.file_type().is_symlink() { return Err("USB output contains a symlink".into()); }
        }
    }
    if dst.exists() {
        use std::io::Read;
        fn digest(p: &std::path::Path) -> Result<blake3::Hash, String> {
            let mut f = std::fs::File::open(p).map_err(|e| e.to_string())?;
            let mut h = blake3::Hasher::new();
            let mut chunk = [0u8; 65536];
            loop { let n = f.read(&mut chunk).map_err(|e| e.to_string())?; if n == 0 { break; } h.update(&chunk[..n]); }
            Ok(h.finalize())
        }
        if digest(src)? == digest(dst)? { return Ok(()); }
        return Err(format!("Existing binary preserved at {}. Select an empty kit folder to package this build.", dst.display()));
    }
    let parent = dst.parent().ok_or("USB binary parent missing")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let mut input = std::fs::File::open(src).map_err(|e| e.to_string())?;
    let mut output = std::fs::OpenOptions::new().write(true).create_new(true).open(dst).map_err(|e| e.to_string())?;
    std::io::copy(&mut input, &mut output).map_err(|e| e.to_string())?;
    output.sync_all().map_err(|e| e.to_string())?;
    set_unix_executable_mode(dst);
    Ok(())
}

fn stamp_missing_usb_launchers(target: &std::path::Path, synced: &mut Vec<String>) -> Result<(), String> {
    const JOIN_SH: &str = "#!/usr/bin/env bash\n\
set -euo pipefail\n\
SCRIPT_DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n\
TICKET_FILE=\"$SCRIPT_DIR/join-ticket.txt\"\n\
if [[ ! -f \"$TICKET_FILE\" ]]; then\n\
  echo \"ERROR: join-ticket.txt not found in $SCRIPT_DIR\" >&2\n\
  exit 1\n\
fi\n\
TICKET=\"$(grep -E '^rustmesh1:' \"$TICKET_FILE\" | head -n 1 | tr -d '\\r')\"\n\
if [[ -z \"$TICKET\" ]]; then\n\
  echo \"ERROR: No valid rustmesh1: ticket found in $TICKET_FILE\" >&2\n\
  exit 1\n\
fi\n\
OS_NAME=\"$(uname -s)\"\n\
ARCH_RAW=\"$(uname -m)\"\n\
case \"$ARCH_RAW\" in\n\
  arm64|aarch64) ARCH_NORM=\"aarch64\" ;;\n\
  amd64|x86_64)  ARCH_NORM=\"x86_64\" ;;\n\
  *)             ARCH_NORM=\"$ARCH_RAW\" ;;\n\
esac\n\
case \"$OS_NAME\" in\n\
  Darwin)\n\
    export PATH=\"$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin\"\n\
    SUB_DIR=\"$SCRIPT_DIR/macos\"\n\
    STAGE_DIR=\"$HOME/Library/Application Support/RustMesh/node\"\n\
    ;;\n\
  *)\n\
    SUB_DIR=\"$SCRIPT_DIR/linux\"\n\
    STAGE_DIR=\"${XDG_DATA_HOME:-$HOME/.local/share}/rustmesh/bin\"\n\
    ;;\n\
esac\n\
SUB_BIN=\"\"\n\
if [[ -f \"$SUB_DIR/rustmesh-node-$ARCH_NORM\" ]]; then\n\
  SUB_BIN=\"$SUB_DIR/rustmesh-node-$ARCH_NORM\"\n\
elif [[ -f \"$SUB_DIR/rustmesh-node\" ]]; then\n\
  SUB_BIN=\"$SUB_DIR/rustmesh-node\"\n\
fi\n\
if [[ -n \"$SUB_BIN\" ]]; then\n\
  mkdir -p \"$STAGE_DIR\"\n\
  rm -f \"$STAGE_DIR/rustmesh-node\"\n\
  cp \"$SUB_BIN\" \"$STAGE_DIR/rustmesh-node\"\n\
  chmod 0755 \"$STAGE_DIR/rustmesh-node\" 2>/dev/null || true\n\
  if [[ \"$OS_NAME\" == \"Darwin\" ]]; then\n\
    xattr -dr com.apple.quarantine \"$STAGE_DIR/rustmesh-node\" 2>/dev/null || true\n\
    (codesign --verify --strict \"$STAGE_DIR/rustmesh-node\" >/dev/null 2>&1 || codesign --force --sign - \"$STAGE_DIR/rustmesh-node\" >/dev/null 2>&1 || true)\n\
  fi\n\
  NODE_BIN=\"$STAGE_DIR/rustmesh-node\"\n\
elif [[ -x \"$STAGE_DIR/rustmesh-node\" ]]; then\n\
  NODE_BIN=\"$STAGE_DIR/rustmesh-node\"\n\
elif [[ -x \"$HOME/.local/bin/rustmesh-node\" ]]; then\n\
  NODE_BIN=\"$HOME/.local/bin/rustmesh-node\"\n\
elif command -v rustmesh-node >/dev/null 2>&1; then\n\
  NODE_BIN=\"$(command -v rustmesh-node)\"\n\
else\n\
  echo \"ERROR: rustmesh-node binary not found in $SUB_DIR or PATH.\" >&2\n\
  exit 1\n\
fi\n\
PERSIST_FLAG=\"--install-autostart\"\n\
EXTRA_ARGS=()\n\
for arg in \"$@\"; do\n\
  if [[ \"$arg\" == \"--no-persist\" ]]; then\n\
    PERSIST_FLAG=\"\"\n\
  elif [[ \"$arg\" == \"--install-autostart\" ]]; then\n\
    PERSIST_FLAG=\"--install-autostart\"\n\
  else\n\
    EXTRA_ARGS+=(\"$arg\")\n\
  fi\n\
done\n\
if [[ -n \"$PERSIST_FLAG\" && -f \"$SCRIPT_DIR/hub-oob.pub\" ]]; then\n\
  mkdir -p \"$HOME/.ssh\"\n\
  chmod 700 \"$HOME/.ssh\"\n\
  touch \"$HOME/.ssh/authorized_keys\"\n\
  chmod 600 \"$HOME/.ssh/authorized_keys\"\n\
  PUB_KEY=\"$(tr -d '\\r' < \"$SCRIPT_DIR/hub-oob.pub\" | head -n 1)\"\n\
  if [[ -n \"$PUB_KEY\" ]] && ! grep -Fqx \"$PUB_KEY\" \"$HOME/.ssh/authorized_keys\" 2>/dev/null; then\n\
    printf '%s\\n' \"$PUB_KEY\" >> \"$HOME/.ssh/authorized_keys\"\n\
  fi\n\
fi\n\
CMD=(\"$NODE_BIN\" join \"$TICKET\" --start-rpc --auto-openai --max-vram-pct 85)\n\
if [[ -n \"$PERSIST_FLAG\" ]]; then\n\
  CMD+=(\"$PERSIST_FLAG\")\n\
fi\n\
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then\n\
  CMD+=(\"${EXTRA_ARGS[@]}\")\n\
fi\n\
exec \"${CMD[@]}\"\n";

    const SETUP_LINUX_SH: &str = "#!/usr/bin/env bash\n\
set -euo pipefail\n\
SCRIPT_DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n\
chmod +x \"$SCRIPT_DIR/join-rustmesh.sh\" 2>/dev/null || true\n\
exec bash \"$SCRIPT_DIR/join-rustmesh.sh\" --install-autostart \"$@\"\n";

    const SETUP_MACOS_CMD: &str = "#!/usr/bin/env bash\n\
set -euo pipefail\n\
export PATH=\"$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin\"\n\
SCRIPT_DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n\
xattr -dr com.apple.quarantine \"$SCRIPT_DIR\" 2>/dev/null || true\n\
chmod +x \"$SCRIPT_DIR/join-rustmesh.sh\" 2>/dev/null || true\n\
bash \"$SCRIPT_DIR/join-rustmesh.sh\" --install-autostart \"$@\"\n";

    const JOIN_WIN_CMD: &str = "@echo off\r\n\
setlocal EnableExtensions\r\n\
set \"USB_DIR=%~dp0\"\r\n\
set \"TICKET_FILE=%USB_DIR%join-ticket.txt\"\r\n\
if not exist \"%TICKET_FILE%\" (\r\n\
    echo ERROR: join-ticket.txt not found in %USB_DIR%\r\n\
    exit /b 1\r\n\
)\r\n\
set \"TICKET=\"\r\n\
for /f \"usebackq tokens=* delims=\" %%L in (\"%TICKET_FILE%\") do (\r\n\
    echo %%L | findstr /b \"rustmesh1:\" >nul && if not defined TICKET set \"TICKET=%%L\"\r\n\
)\r\n\
if not defined TICKET (\r\n\
    echo ERROR: No valid rustmesh1: ticket found in %TICKET_FILE%\r\n\
    exit /b 1\r\n\
)\r\n\
set \"NODE_EXE=%USB_DIR%windows\\rustmesh-node.exe\"\r\n\
if not exist \"%NODE_EXE%\" set \"NODE_EXE=%LOCALAPPDATA%\\RustMesh\\bin\\rustmesh-node.exe\"\r\n\
if not exist \"%NODE_EXE%\" set \"NODE_EXE=rustmesh-node.exe\"\r\n\
\"%NODE_EXE%\" join \"%TICKET%\" --start-rpc --auto-openai --max-vram-pct 85 %*\r\n";

    const README_TXT: &str = "RustMesh Universal Portable USB Onboarding Kit\n\
===============================================\n\
\n\
1. Windows:\n\
   - Double-click Join-RustMesh.cmd (or SETUP-ALL-ONE-CLICK.cmd if bundled)\n\
   - Joins your machine to the encrypted QUIC TLS 1.3 GPU pool.\n\
\n\
2. macOS (Apple Silicon):\n\
   - Double-click SETUP-MACOS-ONE-CLICK.command (or run ./join-rustmesh.sh)\n\
   - Installs LaunchAgent boot persistence and joins the mesh.\n\
\n\
3. Linux (NVIDIA / AMD / UMA):\n\
   - Run ./SETUP-LINUX-ONE-CLICK.sh (or ./join-rustmesh.sh --no-persist for a single session)\n\
   - Installs rootless systemd user persistence and joins the mesh.\n";

    // Retain exact legacy templates for ownership-aware migration of generated launchers.
    let join_sh = JOIN_SH
        .replace("*)             ARCH_NORM=\"$ARCH_RAW\" ;;", "*) echo \"ERROR: Unsupported CPU architecture: $ARCH_RAW\" >&2; exit 1 ;;")
        .replace("*)\nSUB_DIR=", "Linux)\nSUB_DIR=")
        .replace(";;\nesac\nSUB_BIN=", ";;\n*) echo \"ERROR: Unsupported OS: $OS_NAME\" >&2; exit 1 ;;\nesac\nSUB_BIN=")
        .replace("$SCRIPT_DIR/macos", "$SCRIPT_DIR/macos/$ARCH_NORM")
        .replace("$SCRIPT_DIR/linux", "$SCRIPT_DIR/linux/$ARCH_NORM")
        .replace("if [[ -f \"$SUB_DIR/rustmesh-node-$ARCH_NORM\" ]]; then\nSUB_BIN=\"$SUB_DIR/rustmesh-node-$ARCH_NORM\"\nelif", "if")
        .replace("rm -f \"$STAGE_DIR/rustmesh-node\"\n", "")
        .replace("\"$STAGE_DIR/rustmesh-node\"", "\"$STAGE_DIR/rustmesh-node-$ARCH_NORM\"")
        .replace("cp \"$SUB_BIN\" \"$STAGE_DIR/rustmesh-node-$ARCH_NORM\"", "if [[ -f \"$STAGE_DIR/rustmesh-node-$ARCH_NORM\" ]] && ! cmp -s \"$SUB_BIN\" \"$STAGE_DIR/rustmesh-node-$ARCH_NORM\"; then\n  echo \"ERROR: Existing installed binary preserved. Use the native updater first.\" >&2\n  exit 1\nfi\ncp \"$SUB_BIN\" \"$STAGE_DIR/rustmesh-node-$ARCH_NORM\"")
        .replace("xattr -dr com.apple.quarantine \"$STAGE_DIR/rustmesh-node-$ARCH_NORM\" 2>/dev/null || true\n", "")
        .replace("(codesign --verify --strict \"$STAGE_DIR/rustmesh-node-$ARCH_NORM\" >/dev/null 2>&1 || codesign --force --sign - \"$STAGE_DIR/rustmesh-node-$ARCH_NORM\" >/dev/null 2>&1 || true)", "codesign --verify --strict \"$STAGE_DIR/rustmesh-node-$ARCH_NORM\"")
        .replace("binary not found in $SUB_DIR or PATH.", "binary for $OS_NAME/$ARCH_NORM is not bundled or installed. See BUNDLED_PLATFORMS.txt.");
    let macos_cmd = SETUP_MACOS_CMD
        .replace("xattr -dr com.apple.quarantine \"$SCRIPT_DIR\" 2>/dev/null || true\n", "");
    let win_cmd = JOIN_WIN_CMD.replace(
        "set \"NODE_EXE=%USB_DIR%windows\\rustmesh-node.exe\"",
        "set \"CPU=%PROCESSOR_ARCHITECTURE%\"\r\nif defined PROCESSOR_ARCHITEW6432 set \"CPU=%PROCESSOR_ARCHITEW6432%\"\r\nset \"ARCH=\"\r\nif /I \"%CPU%\"==\"AMD64\" set \"ARCH=x86_64\"\r\nif /I \"%CPU%\"==\"ARM64\" set \"ARCH=aarch64\"\r\nif not defined ARCH (\r\n  echo ERROR: Unsupported CPU architecture: %CPU%\r\n  exit /b 1\r\n)\r\nset \"NODE_EXE=%USB_DIR%windows\\%ARCH%\\rustmesh-node.exe\"",
    ).replace(
        "if not exist \"%NODE_EXE%\" set \"NODE_EXE=rustmesh-node.exe\"",
        "if not exist \"%NODE_EXE%\" (\r\n  where.exe rustmesh-node.exe >nul 2>nul\r\n  if errorlevel 1 (\r\n    echo ERROR: No node for windows/%ARCH%. See BUNDLED_PLATFORMS.txt.\r\n    exit /b 1\r\n  )\r\n  set \"NODE_EXE=rustmesh-node.exe\"\r\n)",
    );
    let readme = README_TXT.replace("macOS (Apple Silicon)", "macOS (Apple Silicon or Intel)")
        + "\nBUNDLED_PLATFORMS.txt lists actual included architectures. Launchers use the host CPU and report a missing build. Existing user launchers and binaries are preserved.\n";
    let templates = [
        ("join-rustmesh.sh", join_sh.as_str(), JOIN_SH, true),
        ("SETUP-LINUX-ONE-CLICK.sh", SETUP_LINUX_SH, SETUP_LINUX_SH, true),
        ("SETUP-MACOS-ONE-CLICK.command", macos_cmd.as_str(), SETUP_MACOS_CMD, true),
        ("Join-RustMesh.cmd", win_cmd.as_str(), JOIN_WIN_CMD, false),
        ("README_USB.txt", readme.as_str(), README_TXT, false),
    ];
    for (fname, content, legacy, unix_exec) in templates {
        let dst = target.join(fname);
        match std::fs::read_to_string(&dst) {
            Ok(old) if old.replace("\r\n", "\n") == legacy.replace("\r\n", "\n") || old == content => {}
            Ok(_) => return Err(format!("Custom launcher preserved: {}. Select a blank kit folder to use the architecture-aware launchers.", dst.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("Cannot inspect {}: {e}", dst.display())),
        }
        std::fs::write(&dst, content).map_err(|e| format!("Cannot write {}: {e}", dst.display()))?;
        synced.push(fname.to_string());
        if unix_exec { set_unix_executable_mode(&dst); }
    }
    Ok(())
}

/// One-click USB Kit synchronizer: writes a fresh signed `join-ticket.txt`, stamps cross-OS
/// launcher scripts when missing on a blank USB drive, syncs the Hub's latest `rustmesh-node`
/// and `rustmesh-tray` binaries (with `0o755` permissions on Unix), and bundles `hub-oob.pub`
/// (public key only) for zero-password OOB SSH auto-enrollment.
pub fn sync_portable_usb_kit(
    signed_ticket: &str,
    custom_dir: Option<&str>,
) -> Result<UsbKitSyncReport, String> {
    let trimmed = signed_ticket.trim();
    let has_valid_ticket = trimmed
        .lines()
        .any(|line| line.trim().starts_with("rustmesh1:"));
    if trimmed.is_empty() || !has_valid_ticket {
        return Err("Hub is offline or no valid signed rustmesh1: ticket is available yet.".into());
    }
    let target = discover_usb_kit_target(custom_dir).ok_or_else(|| {
        "No mounted RustMesh USB drive or single blank removable USB drive detected. Plug in a USB drive or enter a target folder path.".to_string()
    })?;
    std::fs::create_dir_all(&target)
        .map_err(|e| format!("Failed creating target '{}': {e}", target.display()))?;

    let mut synced = Vec::new();
    let ticket_body = if trimmed.starts_with('#') {
        format!("{trimmed}\n")
    } else {
        format!("# RustMesh multi-route signed join ticket\n{trimmed}\n")
    };
    std::fs::write(target.join("join-ticket.txt"), ticket_body)
        .map_err(|e| format!("Failed writing join-ticket.txt: {e}"))?;
    synced.push("join-ticket.txt".into());

    stamp_missing_usb_launchers(&target, &mut synced)?;

    // Keep each executable under its measured OS and CPU. Filenames cannot select an architecture.
    let mut sources = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            for stem in ["rustmesh-node", "rustmesh-tray"] {
                let file = bin_dir.join(format!("{stem}{}", std::env::consts::EXE_SUFFIX));
                if file.is_file() { sources.push(file); }
            }
            let release_dirs = [Some(bin_dir.join("releases")), bin_dir.parent().map(|p| p.join("releases"))];
            for dir in release_dirs.into_iter().flatten() {
                if let Ok(entries) = std::fs::read_dir(dir) {
                    let mut entries: Vec<_> = entries.flatten().map(|e| e.path()).filter(|p| {
                        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                        (name.starts_with("rustmesh-node-") || name.starts_with("rustmesh-tray-"))
                            && (p.extension().is_none() || p.extension().is_some_and(|e| e == "exe"))
                    }).collect();
                    entries.sort();
                    sources.extend(entries);
                }
            }
        }
    }
    // Migrate existing generic files by inspecting them. Preserve the originals.
    for os in ["windows", "linux", "macos"] {
        for stem in ["rustmesh-node", "rustmesh-tray"] {
            let suffix = if os == "windows" { ".exe" } else { "" };
            let file = target.join(os).join(format!("{stem}{suffix}"));
            if file.is_file() { sources.push(file); }
        }
    }
    let mut bundled = std::collections::BTreeSet::new();
    for src in sources {
        let name = src.file_name().and_then(|n| n.to_str()).ok_or("Invalid executable name")?;
        let stem = if name.starts_with("rustmesh-node") { "rustmesh-node" } else { "rustmesh-tray" };
        for (os, arch) in portable_binary_targets(&src)? {
            let suffix = if os == "windows" { ".exe" } else { "" };
            let label = format!("{os}/{arch}/{stem}{suffix}");
            if !bundled.insert(label.clone()) { continue; }
            copy_usb_binary(&src, &target.join(&label))?;
            synced.push(label);
        }
    }
    let mut inventory = String::from("RustMesh bundled architectures v1\nOnly PRESENT entries include a native node binary. No engine or driver qualification is implied.\n");
    for os in ["windows", "linux", "macos"] {
        for arch in ["x86_64", "aarch64"] {
            let suffix = if os == "windows" { ".exe" } else { "" };
            let node = target.join(os).join(arch).join(format!("rustmesh-node{suffix}"));
            let present = node.is_file() && portable_binary_targets(&node)?.contains(&(os, arch));
            inventory.push_str(&format!("{os}/{arch}: {}\n", if present { "PRESENT" } else { "MISSING" }));
        }
    }
    let manifest = target.join("BUNDLED_PLATFORMS.txt");
    if manifest.exists() && !std::fs::read_to_string(&manifest).map_err(|e| e.to_string())?.starts_with("RustMesh bundled architectures v1\n") {
        return Err("Existing BUNDLED_PLATFORMS.txt is user content and was preserved.".into());
    }
    std::fs::write(&manifest, inventory).map_err(|e| e.to_string())?;
    synced.push("BUNDLED_PLATFORMS.txt".into());

    // Bundle public OOB SSH key (strictly .pub, zero private key material)
    let mut oob_pub_ok = false;
    if let Some(raw) =
        find_hub_oob_public_ssh_key().and_then(|pub_path| std::fs::read_to_string(pub_path).ok())
    {
        let clean = raw.trim();
        if (clean.starts_with("ssh-ed25519 ") || clean.starts_with("ssh-rsa "))
            && std::fs::write(target.join("hub-oob.pub"), format!("{clean}\n")).is_ok()
        {
            synced.push("hub-oob.pub".into());
            oob_pub_ok = true;
        }
    }

    Ok(UsbKitSyncReport {
        target_dir: target.display().to_string(),
        synced_items: synced,
        oob_pubkey_included: oob_pub_ok,
    })
}
