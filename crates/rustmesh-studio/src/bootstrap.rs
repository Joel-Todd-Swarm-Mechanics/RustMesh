//! Startup self-update swap, embedded window icon decoder, and headless WebSocket smoke check.

use crate::api::{self, ClusterLiveSnapshot};
use crate::RustMeshStudioApp;

pub(crate) fn write_line_safe(msg: &str) {
    #[cfg(target_os = "windows")]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn AttachConsole(dw_process_id: u32) -> i32;
        }
        unsafe {
            let _ = AttachConsole(0xFFFF_FFFF);
        }
    }
    let _ = std::io::Write::write_all(&mut std::io::stdout(), format!("{msg}\n").as_bytes());
    let _ = std::io::Write::flush(&mut std::io::stdout());
}

pub(crate) fn run_headless_smoke_test(base_url: &str) -> Result<(), String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio init error: {e}"))?;
    rt.block_on(async move {
        let snap_arc = std::sync::Arc::new(std::sync::Mutex::new(std::sync::Arc::new(
            ClusterLiveSnapshot::default(),
        )));
        api::receive_one_ws_snapshot(base_url.trim_end_matches('/'), &snap_arc).await;
        let snap = snap_arc
            .lock()
            .map(|s| std::sync::Arc::clone(&*s))
            .unwrap_or_else(|_| std::sync::Arc::new(ClusterLiveSnapshot::default()));
        let nodes = RustMeshStudioApp::extract_topology_nodes(&snap);
        if !snap.online || nodes.is_empty() {
            return Err("No live topology received from the configured hub.".to_string());
        }
        write_line_safe(&format!(
            "RUSTMESH_STUDIO_SMOKE_OK: online={} topology_nodes={} version={}",
            snap.online,
            nodes.len(),
            env!("CARGO_PKG_VERSION")
        ));
        Ok(())
    })
}

/// Decodes the embedded uncompressed 32-bit BGRA `.ico` asset into `egui::IconData`
/// without external image crates (zero panics, cross-platform window/taskbar icon).
pub(crate) fn decode_embedded_studio_icon() -> Option<egui::IconData> {
    const ICO: &[u8] = include_bytes!("../../../docs/assets/rustmesh-studio.ico");
    if ICO.len() < 22 {
        return None;
    }
    let width = if ICO[6] == 0 { 256usize } else { ICO[6] as usize };
    let height = if ICO[7] == 0 { 256usize } else { ICO[7] as usize };
    let img_offset = u32::from_le_bytes([ICO[18], ICO[19], ICO[20], ICO[21]]) as usize;
    let dib_header = ICO.get(img_offset..img_offset + 40)?;
    let dib_size = u32::from_le_bytes([dib_header[0], dib_header[1], dib_header[2], dib_header[3]]) as usize;
    let bpp = u16::from_le_bytes([dib_header[14], dib_header[15]]);
    if dib_size < 40 || bpp != 32 {
        return None;
    }
    let px_start = img_offset + dib_size;
    let row_bytes = width.checked_mul(4)?;
    let total_bytes = row_bytes.checked_mul(height)?;
    let bgra = ICO.get(px_start..px_start + total_bytes)?;
    let mut rgba = vec![0u8; total_bytes];
    // ICO BMP rows are stored bottom-up in BGRA order.
    for y in 0..height {
        let src_row = (height - 1 - y) * row_bytes;
        let dst_row = y * row_bytes;
        for x in 0..width {
            let s = src_row + x * 4;
            let d = dst_row + x * 4;
            rgba[d] = bgra[s + 2];
            rgba[d + 1] = bgra[s + 1];
            rgba[d + 2] = bgra[s];
            rgba[d + 3] = bgra[s + 3];
        }
    }
    Some(egui::IconData {
        rgba,
        width: width as u32,
        height: height as u32,
    })
}

const MIN_STAGED_STUDIO_BYTES: u64 = 4096;
#[cfg(not(test))]
const MAX_STAGED_STUDIO_BYTES: u64 = 256 * 1024 * 1024;
#[cfg(test)]
const MAX_STAGED_STUDIO_BYTES: u64 = 1024 * 1024 * 1024;
const STALE_BACKUP_MAX_AGE: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// Removes stale `<exe>.old.<pid>` backup files older than `max_age` in the executable's directory
/// (cleaning up Windows locked-file remnants from prior upgrades without touching active or fresh backups).
fn sweep_stale_studio_backups(exe_path: &std::path::Path, max_age: std::time::Duration) -> usize {
    let Some(parent) = exe_path.parent() else {
        return 0;
    };
    let Some(fname) = exe_path.file_name().and_then(|n| n.to_str()) else {
        return 0;
    };
    let prefix = format!("{fname}.old.");
    let Ok(entries) = std::fs::read_dir(parent) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(suffix) = name.strip_prefix(&prefix) else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(md) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if md.file_type().is_symlink() || !md.is_file() {
            continue;
        }
        let is_stale = md
            .modified()
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age >= max_age);
        if is_stale && std::fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }
    removed
}

struct StudioUpdateLockGuard(std::path::PathBuf);
impl Drop for StudioUpdateLockGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn try_acquire_studio_update_lock(parent: &std::path::Path, fname: &str) -> Option<StudioUpdateLockGuard> {
    let lock_path = parent.join(format!("{fname}.update.lock"));
    // Reclaim abandoned lockfile if older than 60s.
    if let Ok(md) = std::fs::symlink_metadata(&lock_path) {
        let stale = md
            .modified()
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > std::time::Duration::from_secs(60));
        if stale {
            let _ = std::fs::remove_file(&lock_path);
        }
    }
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)
        .ok()?;
    let _ = std::io::Write::write_all(&mut f, format!("{}\n", std::process::id()).as_bytes());
    Some(StudioUpdateLockGuard(lock_path))
}

fn is_valid_host_os_studio_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 64 {
        return false;
    }
    #[cfg(target_os = "windows")]
    {
        if !bytes.starts_with(b"MZ") {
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
        bytes.starts_with(b"\x7fELF")
    }
    #[cfg(target_os = "macos")]
    {
        if bytes[0..4] == [0xCF, 0xFA, 0xED, 0xFE] || bytes[0..4] == [0xFE, 0xED, 0xFA, 0xCF] {
            true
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

fn quarantine_corrupt_studio_staged(staged: &std::path::Path, b3_sidecar: &std::path::Path, sha_sidecar: &std::path::Path) {
    let is_sym = std::fs::symlink_metadata(staged)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false);
    if is_sym {
        let _ = std::fs::remove_file(staged);
    } else if staged.exists() {
        let rejected = std::path::PathBuf::from(format!("{}.rejected", staged.display()));
        let _ = std::fs::remove_file(&rejected);
        if std::fs::rename(staged, &rejected).is_err() {
            let _ = std::fs::remove_file(staged);
        }
    }
    let _ = std::fs::remove_file(b3_sidecar);
    let _ = std::fs::remove_file(sha_sidecar);
}

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct MacOsSigningIdentity {
    team_id: String,
    identifier: String,
    designated_requirement: String,
}

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MacOsUpdateTrustDecision {
    /// Installed binary is Apple-Developer signed and candidate matches its exact TeamIdentifier,
    /// Identifier, and designated requirement.
    AppleSignedMatch,
    /// Installed binary is unsigned or ad-hoc signed (open-source / cargo / Homebrew / CI build);
    /// candidate passed BLAKE3/SHA-256 + Mach-O magic checks and should be ad-hoc signed on its
    /// fresh inode before atomic swap.
    AdHocOpenSourceAllowed,
    /// Installed binary is Apple-Developer signed, but candidate failed identity/requirement match.
    Rejected,
}

/// Pure trust-branching helper for macOS Studio self-updates.
///
/// - When `installed_identity` is `Some` (Apple Developer signed), strictly requires the
///   candidate to have the exact same `team_id` and `identifier` AND satisfy the installed
///   binary's designated requirement (preventing downgrade/hijack of notarized builds).
/// - When `installed_identity` is `None` (unsigned or ad-hoc open-source build), permits
///   updating via verified BLAKE3/SHA-256 + Mach-O checks and fresh-inode ad-hoc re-signing.
#[cfg(any(target_os = "macos", test))]
fn evaluate_macos_studio_update_trust(
    installed_identity: Option<&MacOsSigningIdentity>,
    candidate_identity: Option<&MacOsSigningIdentity>,
    candidate_meets_designated_req: bool,
) -> MacOsUpdateTrustDecision {
    match installed_identity {
        Some(installed) => match candidate_identity {
            Some(candidate)
                if installed.team_id == candidate.team_id
                    && installed.identifier == candidate.identifier
                    && candidate_meets_designated_req =>
            {
                MacOsUpdateTrustDecision::AppleSignedMatch
            }
            _ => MacOsUpdateTrustDecision::Rejected,
        },
        None => MacOsUpdateTrustDecision::AdHocOpenSourceAllowed,
    }
}

#[cfg(target_os = "macos")]
fn macos_studio_signing_identity(path: &std::path::Path) -> Option<MacOsSigningIdentity> {
    use std::process::{Command, Stdio};
    // Integrity alone also accepts ad hoc signatures. Require an Apple-issued
    // identity before trusting the installed program's designated requirement.
    let verified = Command::new("codesign")
        .args(["--verify", "--strict", "--all-architectures", "--test-requirement", "=anchor apple generic"])
        .arg(path).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null())
        .status().ok()?.success();
    if !verified { return None; }
    let output = Command::new("codesign").args(["--display", "--verbose=4", "-r-"])
        .arg(path).stdin(Stdio::null()).output().ok()?;
    if !output.status.success() { return None; }
    let details = format!("{}\n{}", String::from_utf8(output.stdout).ok()?, String::from_utf8(output.stderr).ok()?);
    let field = |prefix: &str| details.lines().find_map(|line| line.strip_prefix(prefix))
        .map(str::trim).filter(|value| !value.is_empty()).map(str::to_owned);
    let team_id = field("TeamIdentifier=")?;
    if team_id == "not set" { return None; }
    Some(MacOsSigningIdentity {
        team_id,
        identifier: field("Identifier=")?,
        designated_requirement: field("designated => ")?,
    })
}

#[cfg(target_os = "macos")]
fn macos_verify_candidate_requirement(candidate: &std::path::Path, requirement: &str) -> bool {
    use std::process::{Command, Stdio};
    Command::new("codesign")
        .args(["--verify", "--strict", "--all-architectures", "--test-requirement"])
        .arg(format!("=({requirement}) and anchor apple generic"))
        .arg(candidate).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null())
        .status().is_ok_and(|status| status.success())
}

#[cfg(target_os = "macos")]
fn macos_codesign_verify_strict(path: &std::path::Path) -> bool {
    use std::process::{Command, Stdio};
    let ok = Command::new("codesign")
        .args(["--verify", "--strict"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if !ok {
        return false;
    }
    // Reject non-Mach-O / corrupt-header blobs that macOS `codesign` signs as `Format=generic` via xattrs.
    let Ok(out) = Command::new("codesign")
        .args(["--display", "--verbose=2"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    combined
        .lines()
        .any(|line| line.trim_start().starts_with("Format=Mach-O"))
}

#[cfg(target_os = "macos")]
fn macos_codesign_adhoc_fresh_inode(path: &std::path::Path) -> bool {
    use std::process::{Command, Stdio};
    Command::new("codesign")
        .args(["--force", "--sign", "-"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
        && macos_codesign_verify_strict(path)
}

#[cfg(target_os = "macos")]
fn macos_studio_update_is_trusted(installed: &std::path::Path, candidate: &std::path::Path) -> bool {
    let installed_id = macos_studio_signing_identity(installed);
    let candidate_id = installed_id
        .as_ref()
        .and_then(|_| macos_studio_signing_identity(candidate));
    let meets_req = match (&installed_id, &candidate_id) {
        (Some(inst), Some(cand))
            if inst.team_id == cand.team_id && inst.identifier == cand.identifier =>
        {
            macos_verify_candidate_requirement(candidate, &inst.designated_requirement)
        }
        _ => false,
    };
    match evaluate_macos_studio_update_trust(
        installed_id.as_ref(),
        candidate_id.as_ref(),
        meets_req,
    ) {
        MacOsUpdateTrustDecision::AppleSignedMatch => true,
        MacOsUpdateTrustDecision::AdHocOpenSourceAllowed => macos_codesign_verify_strict(candidate),
        MacOsUpdateTrustDecision::Rejected => false,
    }
}

#[cfg(target_os = "macos")]
fn macos_prepare_and_trust_studio_candidate(
    installed: &std::path::Path,
    staged: &std::path::Path,
    staged_tmp: &std::path::Path,
) -> bool {
    let installed_id = macos_studio_signing_identity(installed);
    let candidate_id = installed_id
        .as_ref()
        .and_then(|_| macos_studio_signing_identity(staged_tmp));
    let meets_req = match (&installed_id, &candidate_id) {
        (Some(inst), Some(cand))
            if inst.team_id == cand.team_id && inst.identifier == cand.identifier =>
        {
            macos_verify_candidate_requirement(staged_tmp, &inst.designated_requirement)
        }
        _ => false,
    };
    match evaluate_macos_studio_update_trust(
        installed_id.as_ref(),
        candidate_id.as_ref(),
        meets_req,
    ) {
        MacOsUpdateTrustDecision::AppleSignedMatch => {
            macos_preserve_studio_quarantine(staged, staged_tmp)
        }
        MacOsUpdateTrustDecision::AdHocOpenSourceAllowed => {
            macos_codesign_adhoc_fresh_inode(staged_tmp)
                && macos_preserve_studio_quarantine(staged, staged_tmp)
        }
        MacOsUpdateTrustDecision::Rejected => false,
    }
}

#[cfg(target_os = "macos")]
fn macos_preserve_studio_quarantine(staged: &std::path::Path, candidate: &std::path::Path) -> bool {
    use std::process::{Command, Stdio};
    let Ok(attributes) = Command::new("xattr").arg(staged).stdin(Stdio::null()).output() else { return false; };
    if !attributes.status.success() { return false; }
    if !String::from_utf8_lossy(&attributes.stdout).lines().any(|name| name == "com.apple.quarantine") {
        return true;
    }
    let Ok(value) = Command::new("xattr").args(["-px", "com.apple.quarantine"])
        .arg(staged).stdin(Stdio::null()).output() else { return false; };
    if !value.status.success() { return false; }
    let Ok(value) = String::from_utf8(value.stdout) else { return false; };
    Command::new("xattr").args(["-wx", "com.apple.quarantine"]).arg(value.trim())
        .arg(candidate).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null())
        .status().is_ok_and(|status| status.success())
}

/// Keep the verified previous binary and the swap lock until the child has
/// actually entered its native frame loop. A process handle alone is insufficient.
pub(crate) struct PendingUpdate {
    backup: std::path::PathBuf,
    expected: blake3::Hash,
    _lock: StudioUpdateLockGuard,
}

fn launch_marker(path: &std::path::Path, pid: u32) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".frame.{pid}"));
    std::path::PathBuf::from(name)
}

pub(crate) fn acknowledge_native_frame() {
    use std::io::Write;
    if std::env::var("RUSTMESH_STUDIO_REEXEC").as_deref()!=Ok("1"){return;}
    let Ok(exe)=std::env::current_exe() else{return;};
    let Ok(token)=std::env::var("RUSTMESH_STUDIO_HANDSHAKE") else{return;};
    if token.len()!=64 || !token.bytes().all(|c|c.is_ascii_hexdigit()){return;}
    let marker=launch_marker(&exe, std::process::id());
    if let Ok(mut file)=std::fs::OpenOptions::new().create_new(true).write(true).open(marker) {
        let _=file.write_all(token.as_bytes());
    }
}

impl PendingUpdate {
    #[cfg(test)]
    pub(crate) fn expected_hash_hex(&self) -> String {
        self.expected.to_hex().to_string()
    }
    fn matches(&self, path:&std::path::Path)->bool {
        std::fs::symlink_metadata(path).is_ok_and(|m|m.is_file() && m.len() <= MAX_STAGED_STUDIO_BYTES)
            && std::fs::read(path).is_ok_and(|bytes|blake3::hash(&bytes)==self.expected)
    }
    fn rollback(&self, exe:&std::path::Path) -> std::io::Result<()> {
        if !self.matches(exe) || !std::fs::symlink_metadata(&self.backup)?.is_file() {
            return Err(std::io::Error::other("Studio files changed during restart"));
        }
        let rejected=self.backup.with_extension(format!("failed.{}",std::process::id()));
        if rejected.try_exists()? {return Err(std::io::Error::other("Previous failed update retained"));}
        std::fs::rename(exe,&rejected)?;
        if let Err(e)=std::fs::rename(&self.backup,exe){
            let _=std::fs::rename(&rejected,exe);
            return Err(e);
        }
        Ok(())
    }

    pub(crate) fn launch(self, exe:&std::path::Path, args:&[String])->std::io::Result<bool> {
        use std::time::{Duration,Instant};
        if !self.matches(exe){return Err(std::io::Error::other("Studio candidate changed before launch"));}
        #[cfg(target_os = "macos")]
        if !macos_studio_update_is_trusted(&self.backup, exe) {
            self.rollback(exe)?;
            return Ok(false);
        }
        let token=blake3::hash(format!("{}:{:?}:{}",std::process::id(),std::time::SystemTime::now(),self.expected).as_bytes()).to_hex().to_string();
        let mut cmd=std::process::Command::new(exe);
        cmd.args(args).env("RUSTMESH_STUDIO_REEXEC","1").env("RUSTMESH_STUDIO_HANDSHAKE",&token);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        if let Ok(mut child)=cmd.spawn() {
            let marker=launch_marker(exe,child.id());
            let deadline=Instant::now()+Duration::from_secs(25);
            let mut ack=None;
            while Instant::now()<deadline {
                if child.try_wait()?.is_some(){break;}
                if ack.is_none() && std::fs::symlink_metadata(&marker).is_ok_and(|m|m.is_file() && m.len()==64)
                    && std::fs::read_to_string(&marker).is_ok_and(|value|value==token){
                    std::fs::remove_file(&marker)?;
                    ack=Some(Instant::now());
                }
                if ack.is_some_and(|at| at.elapsed() >= Duration::from_millis(750)) {
                    let _ = std::fs::remove_file(&self.backup);
                    return Ok(true);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            if child.try_wait()?.is_none(){child.kill()?;child.wait()?;}
        }
        self.rollback(exe)?;
        Ok(false)
    }
}

/// Verify the staged file before replacing Studio. Preserve the previous
/// executable until the new application has actually rendered.
pub(crate) fn apply_pending_studio_staged_update(
    exe_path: &std::path::Path,
) -> Option<PendingUpdate> {
    if std::env::var("RUSTMESH_STUDIO_REEXEC").as_deref() != Ok("1") {
        let _ = sweep_stale_studio_backups(exe_path, STALE_BACKUP_MAX_AGE);
    }
    if std::fs::symlink_metadata(exe_path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
    {
        return None;
    }
    let parent = exe_path.parent()?;
    let fname = exe_path.file_name().and_then(|n| n.to_str())?;
    let staged = parent.join(format!("{fname}.staged"));
    let meta = std::fs::symlink_metadata(&staged).ok()?;
    let b3_sidecar = parent.join(format!("{fname}.staged.blake3"));
    let sha_sidecar = parent.join(format!("{fname}.staged.sha256"));
    if meta.file_type().is_symlink() || !meta.is_file() {
        quarantine_corrupt_studio_staged(&staged, &b3_sidecar, &sha_sidecar);
        return None;
    }
    if meta.len() < MIN_STAGED_STUDIO_BYTES || meta.len() > MAX_STAGED_STUDIO_BYTES {
        quarantine_corrupt_studio_staged(&staged, &b3_sidecar, &sha_sidecar);
        return None;
    }
    let _lock = try_acquire_studio_update_lock(parent, fname)?;
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(16 * 1024 * 1024));
    {
        use std::io::Read;
        let f = std::fs::File::open(&staged).ok()?;
        if f.take(MAX_STAGED_STUDIO_BYTES + 1).read_to_end(&mut bytes).is_err() {
            return None;
        }
    }
    if (bytes.len() as u64) < MIN_STAGED_STUDIO_BYTES || (bytes.len() as u64) > MAX_STAGED_STUDIO_BYTES {
        quarantine_corrupt_studio_staged(&staged, &b3_sidecar, &sha_sidecar);
        return None;
    }
    if !is_valid_host_os_studio_magic(&bytes) {
        quarantine_corrupt_studio_staged(&staged, &b3_sidecar, &sha_sidecar);
        return None;
    }

    let has_b3 = std::fs::symlink_metadata(&b3_sidecar).is_ok();
    let has_sha = std::fs::symlink_metadata(&sha_sidecar).is_ok();
    if !has_b3 && !has_sha {
        // Fail closed with zero unsigned env bypass (leave `.staged` intact in case a staging writer is still committing its sidecar).
        return None;
    }
    if has_b3 {
        let valid_b3 = std::fs::symlink_metadata(&b3_sidecar)
            .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file())
            && std::fs::read_to_string(&b3_sidecar).is_ok_and(|exp| {
                let exp_hex = exp.split_whitespace().next().unwrap_or("").trim();
                exp_hex.len() == 64
                    && blake3::hash(&bytes).to_hex().as_str().eq_ignore_ascii_case(exp_hex)
            });
        if !valid_b3 {
            quarantine_corrupt_studio_staged(&staged, &b3_sidecar, &sha_sidecar);
            return None;
        }
    }
    if has_sha {
        let valid_sha = std::fs::symlink_metadata(&sha_sidecar)
            .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file())
            && std::fs::read_to_string(&sha_sidecar).is_ok_and(|exp| {
                let exp_hex = exp.split_whitespace().next().unwrap_or("").trim();
                exp_hex.len() == 64
                    && rustmesh_core::engine_updater::compute_bytes_sha256_hex(&bytes)
                        .eq_ignore_ascii_case(exp_hex)
            });
        if !valid_sha {
            quarantine_corrupt_studio_staged(&staged, &b3_sidecar, &sha_sidecar);
            return None;
        }
    }

    let staged_tmp = parent.join(format!("{fname}.new.{}", std::process::id()));
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&staged_tmp)
            .ok()?;
        if f.write_all(&bytes).is_err() || f.sync_all().is_err() {
            let _ = std::fs::remove_file(&staged_tmp);
            return None;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if std::fs::set_permissions(&staged_tmp, std::fs::Permissions::from_mode(0o755)).is_err() {
            let _ = std::fs::remove_file(&staged_tmp);
            return None;
        }
    }
    #[cfg(target_os = "macos")]
    let expected_hash = {
        if !macos_prepare_and_trust_studio_candidate(exe_path, &staged, &staged_tmp) {
            let _ = std::fs::remove_file(&staged_tmp);
            quarantine_corrupt_studio_staged(&staged, &b3_sidecar, &sha_sidecar);
            write_line_safe(
                "Studio update rejected: macOS signing trust or quarantine preservation failed.",
            );
            return None;
        }
        let Ok(final_bytes) = std::fs::read(&staged_tmp) else {
            let _ = std::fs::remove_file(&staged_tmp);
            quarantine_corrupt_studio_staged(&staged, &b3_sidecar, &sha_sidecar);
            return None;
        };
        blake3::hash(&final_bytes)
    };
    #[cfg(not(target_os = "macos"))]
    let expected_hash = blake3::hash(&bytes);
    let backup = parent.join(format!("{fname}.old.{}", std::process::id()));
    if backup.try_exists().unwrap_or(true) || std::fs::rename(exe_path, &backup).is_err() {
        let _ = std::fs::remove_file(&staged_tmp);
        return None;
    }
    if std::fs::rename(&staged_tmp, exe_path).is_err() {
        let _ = std::fs::rename(&backup, exe_path);
        let _ = std::fs::remove_file(&staged_tmp);
        return None;
    }
    let _ = std::fs::remove_file(&staged);
    let _ = std::fs::remove_file(&b3_sidecar);
    let _ = std::fs::remove_file(&sha_sidecar);
    Some(PendingUpdate { backup, expected: expected_hash, _lock })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_valid_studio_bytes() -> Vec<u8> {
        #[cfg(target_os = "windows")]
        let b = {
            let mut b = vec![0u8; 4096];
            b[0..2].copy_from_slice(b"MZ");
            let pe_off: usize = 0x80;
            b[0x3C..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
            b[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
            b[pe_off + 4..pe_off + 6].copy_from_slice(&0x8664u16.to_le_bytes());
            b[pe_off + 22..pe_off + 24].copy_from_slice(&0x0002u16.to_le_bytes());
            b
        };
        #[cfg(target_os = "linux")]
        let b = {
            let mut b = b"\x7fELF-verified-studio-binary-".to_vec();
            b.resize(4096, b'S');
            b
        };
        #[cfg(target_os = "macos")]
        let b = {
            let mut b = vec![0xCF, 0xFA, 0xED, 0xFE, 0x0C, 0x00, 0x00, 0x01];
            b.resize(4096, b'S');
            b
        };
        b
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn studio_windows_pe_magic_rejects_bare_mz_non_pe_oob_and_dll() {
        // Bare MZ file (no PE\0\0 signature) must fail CLOSED.
        let mut bare_mz = b"MZ-plain-text-not-a-pe-executable".to_vec();
        bare_mz.resize(4096, b'A');
        assert!(!is_valid_host_os_studio_magic(&bare_mz));

        // MZ with in-bounds pe_off pointing to garbage instead of PE\0\0 must fail CLOSED.
        let mut bad_pe_sig = vec![0u8; 4096];
        bad_pe_sig[0..2].copy_from_slice(b"MZ");
        bad_pe_sig[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        bad_pe_sig[0x80..0x84].copy_from_slice(b"NOPE");
        assert!(!is_valid_host_os_studio_magic(&bad_pe_sig));

        // MZ with out-of-bounds pe_off (u32::MAX or past buffer end) must fail CLOSED.
        let mut oob_pe_off = vec![0u8; 4096];
        oob_pe_off[0..2].copy_from_slice(b"MZ");
        oob_pe_off[0x3C..0x40].copy_from_slice(&0xFFFF_FFFEu32.to_le_bytes());
        assert!(!is_valid_host_os_studio_magic(&oob_pe_off));

        let mut past_end_pe = vec![0u8; 4096];
        past_end_pe[0..2].copy_from_slice(b"MZ");
        past_end_pe[0x3C..0x40].copy_from_slice(&4090u32.to_le_bytes());
        assert!(!is_valid_host_os_studio_magic(&past_end_pe));

        // Valid PE header with IMAGE_FILE_DLL (0x2000) set must be rejected.
        let mut dll = host_valid_studio_bytes();
        dll[0x80 + 22..0x80 + 24].copy_from_slice(&0x2002u16.to_le_bytes());
        assert!(!is_valid_host_os_studio_magic(&dll));

        // Valid AMD64 and ARM64 PE executables must pass.
        let valid_x64 = host_valid_studio_bytes();
        assert!(is_valid_host_os_studio_magic(&valid_x64));
        let mut valid_arm64 = host_valid_studio_bytes();
        valid_arm64[0x80 + 4..0x80 + 6].copy_from_slice(&0xAA64u16.to_le_bytes());
        assert!(is_valid_host_os_studio_magic(&valid_arm64));
    }

    #[test]
    fn studio_macos_trust_policy_enforces_apple_team_and_allows_adhoc_opensource() {
        let apple_a = MacOsSigningIdentity {
            team_id: "TEAM123456".to_string(),
            identifier: "dev.rustmesh.studio".to_string(),
            designated_requirement: "identifier \"dev.rustmesh.studio\" and certificate leaf[subject.OU] = TEAM123456".to_string(),
        };
        let apple_a_same = apple_a.clone();
        let apple_other_team = MacOsSigningIdentity {
            team_id: "EVIL999999".to_string(),
            identifier: "dev.rustmesh.studio".to_string(),
            designated_requirement: "identifier \"dev.rustmesh.studio\"".to_string(),
        };
        let apple_other_id = MacOsSigningIdentity {
            team_id: "TEAM123456".to_string(),
            identifier: "dev.other.app".to_string(),
            designated_requirement: "identifier \"dev.other.app\"".to_string(),
        };

        // Installed Apple-signed build strictly requires matching TeamIdentifier, Identifier, and designated req.
        assert_eq!(
            evaluate_macos_studio_update_trust(Some(&apple_a), Some(&apple_a_same), true),
            MacOsUpdateTrustDecision::AppleSignedMatch
        );
        // Must reject unsigned/ad-hoc candidate (no downgrade/hijack of notarized builds).
        assert_eq!(
            evaluate_macos_studio_update_trust(Some(&apple_a), None, false),
            MacOsUpdateTrustDecision::Rejected
        );
        // Must reject different TeamIdentifier.
        assert_eq!(
            evaluate_macos_studio_update_trust(Some(&apple_a), Some(&apple_other_team), true),
            MacOsUpdateTrustDecision::Rejected
        );
        // Must reject different Identifier.
        assert_eq!(
            evaluate_macos_studio_update_trust(Some(&apple_a), Some(&apple_other_id), true),
            MacOsUpdateTrustDecision::Rejected
        );
        // Must reject when designated requirement verification fails.
        assert_eq!(
            evaluate_macos_studio_update_trust(Some(&apple_a), Some(&apple_a_same), false),
            MacOsUpdateTrustDecision::Rejected
        );

        // Installed unsigned / ad-hoc open-source build allows verified update with fresh-inode ad-hoc re-sign.
        assert_eq!(
            evaluate_macos_studio_update_trust(None, None, false),
            MacOsUpdateTrustDecision::AdHocOpenSourceAllowed
        );
        assert_eq!(
            evaluate_macos_studio_update_trust(None, Some(&apple_a), true),
            MacOsUpdateTrustDecision::AdHocOpenSourceAllowed
        );
    }

    #[test]
    fn studio_reexec_child_handshake_helper() {
        if std::env::var("RUSTMESH_STUDIO_REEXEC").as_deref() == Ok("1") {
            acknowledge_native_frame();
            std::thread::sleep(std::time::Duration::from_millis(1200));
        }
    }

    #[test]
    fn studio_verified_launch_removes_old_backup_and_startup_sweeps_stale_backups() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_studio_backup_cleanup_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        let name = format!("rustmesh-studio{}", std::env::consts::EXE_SUFFIX);
        let exe = tmp.join(&name);
        let staged = tmp.join(format!("{name}.staged"));
        let sidecar = tmp.join(format!("{name}.staged.blake3"));
        let old_remnant = tmp.join(format!("{name}.old.42424"));
        let failed_forensic = tmp.join(format!("{name}.old.failed.42424"));
        std::fs::write(&exe, b"old-studio-v1").unwrap();
        std::fs::write(&old_remnant, b"stale-old-backup").unwrap();
        std::fs::write(&failed_forensic, b"keep-forensic-failed").unwrap();

        // Fresh .old.<pid> (< 5 minutes) is NOT swept by the 5-minute threshold.
        assert_eq!(sweep_stale_studio_backups(&exe, STALE_BACKUP_MAX_AGE), 0);
        assert!(old_remnant.is_file());
        assert!(failed_forensic.is_file());

        // Aged .old.<pid> (>= max_age) IS swept, while non-numeric .old.failed.<pid> is preserved.
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(
            sweep_stale_studio_backups(&exe, std::time::Duration::from_millis(5)),
            1
        );
        assert!(!old_remnant.exists(), "stale .old.<pid> backup must be swept");
        assert!(
            failed_forensic.is_file(),
            "non-numeric .old.failed.<pid> forensic artifact must not be swept"
        );

        // Verified PendingUpdate::launch handoff must remove self.backup (.old.<pid>) on Ok(true).
        let native = std::env::current_exe().unwrap();
        std::fs::copy(&native, &staged).unwrap();
        let digest = blake3::hash(&std::fs::read(&native).unwrap())
            .to_hex()
            .to_string();
        std::fs::write(&sidecar, &digest).unwrap();

        let pending =
            apply_pending_studio_staged_update(&exe).expect("verified native staged swap");
        let backup_path = pending.backup.clone();
        assert!(backup_path.is_file(), "backup must exist before verified launch");

        let launched = pending
            .launch(
                &exe,
                &[
                    "--exact".to_string(),
                    "bootstrap::tests::studio_reexec_child_handshake_helper".to_string(),
                ],
            )
            .expect("verified child frame handshake must succeed");
        assert!(launched, "PendingUpdate::launch must return Ok(true)");
        assert!(
            !backup_path.exists(),
            "PendingUpdate::launch must clean up .old.<pid> backup after verified handoff"
        );

        // Allow child helper thread to exit before removing temp dir on Windows.
        std::thread::sleep(std::time::Duration::from_millis(600));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn studio_macos_rejects_unverified_candidate_and_quarantines_staged() {
        let tmp = std::env::temp_dir().join(format!("rustmesh-macos-signature-{}-{}",
            std::process::id(), std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir(&tmp).unwrap();
        let exe = tmp.join("rustmesh-studio");
        let staged = tmp.join("rustmesh-studio.staged");
        let sidecar = tmp.join("rustmesh-studio.staged.blake3");
        let rejected = tmp.join("rustmesh-studio.staged.rejected");
        let bytes = host_valid_studio_bytes();
        std::fs::write(&exe, b"previous-studio").unwrap();
        std::fs::write(&staged, &bytes).unwrap();
        std::fs::write(&sidecar, blake3::hash(&bytes).to_hex().as_str()).unwrap();
        assert!(!macos_studio_update_is_trusted(&exe, &staged));
        assert!(apply_pending_studio_staged_update(&exe).is_none());
        assert_eq!(std::fs::read(&exe).unwrap(), b"previous-studio");
        assert!(!staged.exists(), "rejected macOS staged candidate must be quarantined to prevent startup loop");
        assert!(!sidecar.exists(), "rejected macOS staged sidecar must be removed");
        assert!(rejected.is_file(), "rejected macOS staged candidate must be preserved as .staged.rejected");
        assert!(!tmp.join(format!("rustmesh-studio.old.{}", std::process::id())).exists());
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn studio_bootstrap_supports_sha256_quarantines_corrupt_and_respects_lockfile() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_studio_bootstrap_hardening_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let exe = tmp.join("rustmesh-studio.exe");
        let staged = tmp.join("rustmesh-studio.exe.staged");
        let sha_sidecar = tmp.join("rustmesh-studio.exe.staged.sha256");
        let rejected = tmp.join("rustmesh-studio.exe.staged.rejected");
        std::fs::write(&exe, b"old-studio-v1").unwrap();

        // 1. Corrupt non-host magic header must be quarantined to `.staged.rejected`
        let mut corrupt = b"#!/bin/sh\necho evil\n".to_vec();
        corrupt.resize(4096, b'A');
        std::fs::write(&staged, &corrupt).unwrap();
        std::fs::write(
            &sha_sidecar,
            rustmesh_core::engine_updater::compute_bytes_sha256_hex(&corrupt),
        )
        .unwrap();
        assert!(apply_pending_studio_staged_update(&exe).is_none());
        assert!(!staged.exists());
        assert!(rejected.is_file(), "corrupt staged binary must be quarantined to .rejected");
        let _ = std::fs::remove_file(&rejected);

        // 2. Active lockfile prevents concurrent double-launch swap race
        let good = host_valid_studio_bytes();
        std::fs::write(&staged, &good).unwrap();
        std::fs::write(
            &sha_sidecar,
            rustmesh_core::engine_updater::compute_bytes_sha256_hex(&good),
        )
        .unwrap();
        let lock = try_acquire_studio_update_lock(&tmp, "rustmesh-studio.exe").expect("lock");
        assert!(apply_pending_studio_staged_update(&exe).is_none());
        assert_eq!(std::fs::read(&exe).unwrap(), b"old-studio-v1");
        drop(lock);

        // 3. Valid `.staged.sha256` swaps cleanly and returns `.old.<pid>` backup
        #[cfg(not(target_os = "macos"))]
        {
            let backup = apply_pending_studio_staged_update(&exe)
                .expect("valid .staged.sha256 must swap");
            assert!(backup.backup.is_file(), "preserve the previous Studio");
            assert_eq!(std::fs::read(&exe).unwrap(), good);
            assert!(!staged.exists());
            assert!(!sha_sidecar.exists());
            assert!(try_acquire_studio_update_lock(&tmp, "rustmesh-studio.exe").is_none());
            backup.rollback(&exe).expect("restore previous Studio");
            assert_eq!(std::fs::read(&exe).unwrap(), b"old-studio-v1");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
