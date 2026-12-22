//! Cross-OS Pure-Rust Binary Installer & Uninstaller (`rustmesh-node install`).
//!
//! Works identically across Windows (`%LOCALAPPDATA%\RustMesh\bin` + User `PATH` + `.staged` swap),
//! macOS (`~/.local/bin` + atomic replacement + preserved signing identity and quarantine),
//! and Linux (`~/.local/bin` + `0755` permissions).

use std::path::{Path, PathBuf};
#[cfg(any(target_os = "windows", target_os = "macos"))]
use std::process::Command;

use serde_json::json;

use super::{flag_value, has_flag};

const BIN_STEMS: &[&str] = &[
    "rustmesh-daemon",
    "rustmesh-node",
    "rustmesh-studio",
    "rustmesh-tray",
];

pub fn run_cross_os_install_cli(args: &[String]) -> Result<(), String> {
    let uninstall = has_flag(args, "--uninstall");
    let dry_run = has_flag(args, "--dry-run");
    let shortcut = has_flag(args, "--desktop-shortcut");
    let as_json = has_flag(args, "--json");

    let install_dir = flag_value(args, "--install-dir")
        .or_else(|| flag_value(args, "--prefix"))
        .or_else(|| std::env::var("RUSTMESH_INSTALL_DIR").ok().filter(|s| !s.trim().is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(default_install_dir);

    let ext = if cfg!(target_os = "windows") { ".exe" } else { "" };

    if uninstall {
        let mut removed = Vec::new();
        if !dry_run {
            for stem in BIN_STEMS {
                for cand in [
                    install_dir.join(format!("{stem}{ext}")),
                    install_dir.join(format!("{stem}{ext}.staged")),
                    install_dir.join(format!("{stem}{ext}.staged.blake3")),
                    install_dir.join(format!("{stem}{ext}.staged.sha256")),
                    install_dir.join(format!("{stem}{ext}.staged.rejected")),
                ] {
                    if cand.is_file() && std::fs::remove_file(&cand).is_ok() {
                        removed.push(cand.display().to_string());
                    }
                }
            }
            #[cfg(target_os = "windows")]
            {
                let _ = update_windows_user_path(&install_dir, true);
            }
        }
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "action": "uninstall",
                    "dry_run": dry_run,
                    "install_dir": install_dir.display().to_string(),
                    "removed": removed,
                }))
                .unwrap_or_else(|_| "{}".to_string())
            );
        } else {
            println!(
                "[RustMesh] {}Uninstall complete for '{}'.",
                if dry_run { "[DRY-RUN] " } else { "" },
                install_dir.display()
            );
        }
        return Ok(());
    }

    let source_dir = resolve_source_dir(flag_value(args, "--source-dir"), ext)?;
    let mut found = Vec::new();
    for stem in BIN_STEMS {
        let fname = format!("{stem}{ext}");
        let src = source_dir.join(&fname);
        if src.is_file() {
            found.push((fname, src));
        }
    }
    if found.is_empty() {
        return Err(format!(
            "No RustMesh binaries found in '{}'. Run 'cargo build --release --workspace' first.",
            source_dir.display()
        ));
    }

    let mut installed = Vec::new();
    let mut staged = Vec::new();
    if !dry_run {
        std::fs::create_dir_all(&install_dir)
            .map_err(|e| format!("Failed creating '{}': {e}", install_dir.display()))?;
        for (fname, src) in &found {
            let dst = install_dir.join(fname);
            let same_file = std::fs::canonicalize(src).ok() == std::fs::canonicalize(&dst).ok();
            if same_file {
                installed.push(fname.clone());
                continue;
            }
            if install_binary_atomic_or_direct(src, &dst).is_ok() {
                installed.push(fname.clone());
            } else {
                let staged_dst = install_dir.join(format!("{fname}.staged"));
                stage_binary_with_blake3_sidecar(src, &staged_dst).map_err(|e| {
                    format!("Failed copying '{}' or staging verified update: {e}", fname)
                })?;
                staged.push(format!("{fname}.staged"));
            }
        }
        #[cfg(target_os = "windows")]
        {
            let _ = update_windows_user_path(&install_dir, false);
            if shortcut {
                create_windows_desktop_shortcut(&install_dir)?;
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = shortcut;
        }
    } else {
        for (fname, _) in &found {
            installed.push(fname.clone());
        }
    }

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": true,
                "action": "install",
                "dry_run": dry_run,
                "source_dir": source_dir.display().to_string(),
                "install_dir": install_dir.display().to_string(),
                "installed": installed,
                "staged": staged,
            }))
            .unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!(
            "[RustMesh] {}Installed {} binary(s) from '{}' -> '{}'.",
            if dry_run { "[DRY-RUN] " } else { "" },
            installed.len() + staged.len(),
            source_dir.display(),
            install_dir.display()
        );
        if !staged.is_empty() {
            println!("  Staged running binaries (auto-swap on next restart): {}", staged.join(", "));
        }
    }
    Ok(())
}

fn default_install_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("RustMesh").join("bin");
            }
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".local").join("bin");
        }
    }
    std::env::temp_dir().join("rustmesh-bin")
}

fn resolve_source_dir(explicit: Option<String>, ext: &str) -> Result<PathBuf, String> {
    let probe_name = format!("rustmesh-node{ext}");
    if let Some(exp) = explicit {
        let p = PathBuf::from(exp);
        if p.is_dir() {
            return Ok(p);
        }
        return Err(format!("Explicit --source-dir '{}' does not exist.", p.display()));
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut candidates = vec![
        cwd.join("target").join("release"),
        cwd.join("bin"),
        cwd.clone(),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
        }
    }
    for cand in candidates {
        if cand.join(&probe_name).is_file() {
            return Ok(cand);
        }
    }
    Err("Could not locate compiled RustMesh release binaries. Run 'cargo build --release --workspace' or pass --source-dir <dir>.".to_string())
}

fn write_sidecar_atomic(path: &Path, content: &str) -> Result<(), String> {
    let tmp = PathBuf::from(format!("{}.tmp.{}", path.display(), std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    std::fs::write(&tmp, content.as_bytes())
        .map_err(|e| format!("Failed writing digest sidecar '{}': {e}", tmp.display()))?;
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("Failed committing digest sidecar '{}': {e}", path.display())
    })
}

/// Installs `src` into `dst` atomically on Unix (copy to sibling temp file + `sync_all` + `0755` +
/// macOS codesign + atomic `rename`, avoiding Linux `ETXTBSY` and macOS vnode `SIGKILL`) and
/// directly on Windows (falling back to verified `.staged` + `.staged.blake3` when locked).
fn install_binary_atomic_or_direct(src: &Path, dst: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        let parent = dst
            .parent()
            .ok_or_else(|| format!("Missing parent dir for '{}'", dst.display()))?;
        let fname = dst
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("binary");
        let tmp = parent.join(format!(".{fname}.install.{}.tmp", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        {
            let mut in_f = std::fs::File::open(src)
                .map_err(|e| format!("Failed opening '{}': {e}", src.display()))?;
            let mut out_f = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp)
                .map_err(|e| format!("Failed creating '{}': {e}", tmp.display()))?;
            std::io::copy(&mut in_f, &mut out_f)
                .map_err(|e| format!("Failed copying into '{}': {e}", tmp.display()))?;
            out_f
                .sync_all()
                .map_err(|e| format!("Failed syncing '{}': {e}", tmp.display()))?;
        }
        if let Err(e) = apply_posix_exec_and_macos_codesign(src, &tmp) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&tmp, dst) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("Failed atomic rename '{}' -> '{}': {e}", tmp.display(), dst.display()));
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::copy(src, dst)
            .map(|_| ())
            .map_err(|e| format!("Copy '{}' -> '{}' failed: {e}", src.display(), dst.display()))
    }
}

/// Stages a locked/running binary into `<target>.staged` and ALWAYS commits verified
/// `<target>.staged.blake3` (and `<target>.staged.sha256`) digest sidecars atomically BEFORE
/// renaming the staged binary into place so supervisors never observe an unsigned `.staged` file.
pub(crate) fn stage_binary_with_blake3_sidecar(
    src: &Path,
    staged_dst: &Path,
) -> Result<String, String> {
    let tmp_staged = PathBuf::from(format!("{}.tmp.{}", staged_dst.display(), std::process::id()));
    let _ = std::fs::remove_file(&tmp_staged);
    {
        let mut in_f = std::fs::File::open(src)
            .map_err(|e| format!("Failed opening '{}': {e}", src.display()))?;
        let mut out_f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_staged)
            .map_err(|e| format!("Failed creating '{}': {e}", tmp_staged.display()))?;
        std::io::copy(&mut in_f, &mut out_f)
            .map_err(|e| format!("Failed staging copy into '{}': {e}", tmp_staged.display()))?;
        out_f
            .sync_all()
            .map_err(|e| format!("Failed syncing '{}': {e}", tmp_staged.display()))?;
    }
    if let Err(e) = apply_posix_exec_and_macos_codesign(src, &tmp_staged) {
        let _ = std::fs::remove_file(&tmp_staged);
        return Err(e);
    }
    // Compute post-codesign BLAKE3 + SHA-256 digests directly from the exact staged temp file.
    let bytes = std::fs::read(&tmp_staged).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_staged);
        format!("Failed reading staged binary '{}' for hashing: {e}", tmp_staged.display())
    })?;
    let b3_hex = blake3::hash(&bytes).to_hex().to_string();
    let sha_hex = rustmesh_core::engine_updater::compute_bytes_sha256_hex(&bytes);
    let b3_path = PathBuf::from(format!("{}.blake3", staged_dst.display()));
    let sha_path = PathBuf::from(format!("{}.sha256", staged_dst.display()));
    if let Err(e) = write_sidecar_atomic(&b3_path, &b3_hex) {
        let _ = std::fs::remove_file(&tmp_staged);
        return Err(e);
    }
    if let Err(e) = write_sidecar_atomic(&sha_path, &sha_hex) {
        let _ = std::fs::remove_file(&tmp_staged);
        let _ = std::fs::remove_file(&b3_path);
        return Err(e);
    }
    if staged_dst.exists() {
        let _ = std::fs::remove_file(staged_dst);
    }
    if let Err(e) = std::fs::rename(&tmp_staged, staged_dst) {
        let _ = std::fs::remove_file(&tmp_staged);
        let _ = std::fs::remove_file(&b3_path);
        let _ = std::fs::remove_file(&sha_path);
        return Err(format!(
            "Failed committing staged binary '{}': {e}",
            staged_dst.display()
        ));
    }
    Ok(b3_hex)
}

fn apply_posix_exec_and_macos_codesign(src: &Path, dst: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(dst) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(dst, perms)
                .map_err(|e| format!("Failed setting 0755 on '{}': {e}", dst.display()))?;
        }
    }
    #[cfg(target_os = "macos")]
    {
        // File::copy does not retain extended attributes. Preserve Gatekeeper's
        // quarantine decision instead of silently stripping it during install.
        let attributes = Command::new("xattr")
            .arg(src)
            .output()
            .map_err(|e| format!("Failed reading macOS source attributes: {e}"))?;
        if !attributes.status.success() {
            return Err("Failed reading macOS source attributes.".to_string());
        }
        if String::from_utf8_lossy(&attributes.stdout).lines()
            .any(|name| name == "com.apple.quarantine")
        {
            let value = Command::new("xattr")
                .args(["-px", "com.apple.quarantine"])
                .arg(src)
                .output()
                .map_err(|e| format!("Failed reading macOS quarantine: {e}"))?;
            if !value.status.success() {
                return Err("Failed reading macOS quarantine.".to_string());
            }
            let value = String::from_utf8(value.stdout)
                .map_err(|_| "Invalid macOS quarantine encoding".to_string())?;
            let saved = Command::new("xattr")
                .args(["-wx", "com.apple.quarantine"])
                .arg(value.trim())
                .arg(dst)
                .status()
                .map_err(|e| format!("Failed preserving macOS quarantine: {e}"))?;
            if !saved.success() {
                return Err("Failed preserving macOS quarantine.".to_string());
            }
        }
        let verified = Command::new("codesign")
            .args(["--verify", "--strict", "--all-architectures"])
            .arg(dst)
            .output()
            .map_err(|e| format!("macOS codesign verification failed: {e}"))?;
        if verified.status.success() {
            return Ok(());
        }
        // Unsigned developer builds remain installable; valid release signatures
        // above retain the identity required by the Studio update trust check.
        let out = Command::new("codesign")
            .args(["--force", "--sign", "-"])
            .arg(dst)
            .output()
            .map_err(|e| format!("macOS codesign failed for '{}': {e}", dst.display()))?;
        if !out.status.success() {
            return Err(format!(
                "macOS codesign exited {} for '{}': {}",
                out.status,
                dst.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (src, dst);
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn update_windows_user_path(dir: &Path, remove: bool) -> Result<(), String> {
    let dir_str = dir.to_string_lossy().replace('\'', "''");
    let script = if remove {
        format!(
            "$d='{dir_str}'; $c=[Environment]::GetEnvironmentVariable('Path','User'); if($c){{ $p=$c.Split(';')|Where-Object{{ $_ -and ($_ -ne $d) }}; [Environment]::SetEnvironmentVariable('Path',($p -join ';'),'User') }}"
        )
    } else {
        format!(
            "$d='{dir_str}'; $c=[Environment]::GetEnvironmentVariable('Path','User'); $p=@(); if($c){{ $p=$c.Split(';')|Where-Object{{ $_ }} }}; if($p -notcontains $d){{ $p+=$d; [Environment]::SetEnvironmentVariable('Path',($p -join ';'),'User') }}"
        )
    };
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let _ = Command::new("pwsh")
        .args(["-NoProfile", "-Command", &script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .or_else(|_| {
            Command::new("powershell")
                .args(["-NoProfile", "-Command", &script])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
        });
    Ok(())
}

#[cfg(target_os = "windows")]
fn create_windows_desktop_shortcut(install_dir: &Path) -> Result<(), String> {
    // Keep ordinary DOS/UNC spelling: canonicalize produces a verbatim path
    // prefix that Windows shell links do not consistently support.
    let install_dir = std::path::absolute(install_dir)
        .map_err(|e| format!("Cannot resolve desktop shortcut installation folder: {e}"))?;
    let studio = install_dir.join("rustmesh-studio.exe");
    if !studio.is_file() {
        return Err("Cannot create a desktop shortcut: Studio is not installed.".to_string());
    }
    let target = studio.to_string_lossy().replace('\'', "''");
    let working_dir = install_dir.to_string_lossy().replace('\'', "''");
    let script = format!(
        "$ErrorActionPreference='Stop'; $desktop=[Environment]::GetFolderPath('Desktop'); if (-not $desktop -or -not [IO.Directory]::Exists($desktop)) {{ throw 'Windows Desktop folder is unavailable' }}; $shell=New-Object -ComObject WScript.Shell; $link=$shell.CreateShortcut([IO.Path]::Combine($desktop,'RustMesh Studio.lnk')); $link.TargetPath='{target}'; $link.WorkingDirectory='{working_dir}'; $link.Save()"
    );
    use std::os::windows::process::CommandExt;
    let output = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .creation_flags(0x0800_0000)
        .output()
        .map_err(|e| format!("Failed creating Windows desktop shortcut: {e}"))?;
    if !output.status.success() {
        return Err(format!("Failed creating Windows desktop shortcut: {}",
            String::from_utf8_lossy(&output.stderr).trim()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;

    #[test]
    #[cfg(not(target_os = "macos"))]
    fn installer_stage_binary_writes_verified_blake3_and_sha256_sidecars() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_installer_stage_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let src = tmp.join("rustmesh-node-src.bin");
        let staged = tmp.join("rustmesh-node.staged");
        let mut payload = vec![0x4Du8, 0x5Au8, 0x90, 0x00];
        payload.resize(8192, 0x5A);
        std::fs::write(&src, &payload).unwrap();

        {
            let b3 = stage_binary_with_blake3_sidecar(&src, &staged)
                .expect("staging binary must write verified sidecars");
            assert_eq!(b3.len(), 64);
            assert!(staged.is_file());
            let b3_sidecar = PathBuf::from(format!("{}.blake3", staged.display()));
            let sha_sidecar = PathBuf::from(format!("{}.sha256", staged.display()));
            assert!(b3_sidecar.is_file(), ".staged.blake3 sidecar MUST exist");
            assert!(sha_sidecar.is_file(), ".staged.sha256 sidecar MUST exist");

            let staged_bytes = std::fs::read(&staged).unwrap();
            assert_eq!(staged_bytes, payload);
            assert_eq!(
                std::fs::read_to_string(&b3_sidecar).unwrap().trim(),
                blake3::hash(&staged_bytes).to_hex().as_str()
            );
            assert_eq!(
                std::fs::read_to_string(&sha_sidecar).unwrap().trim(),
                rustmesh_core::engine_updater::compute_bytes_sha256_hex(&staged_bytes)
            );
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
