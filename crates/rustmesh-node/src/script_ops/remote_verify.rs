//! Cross-OS Zero-Trust Remote SSH Hardware Verifier (`rustmesh-node verify-remote`).
//!
//! Exports a zero-PII clean-room source bundle in-process (zero private governance, Git history,
//! or tokens), packages a source tarball, uploads over OpenSSH (`ssh` / `scp`) to an Apple Silicon
//! Mac (`M1`-`M6`) or Linux GPU node, compiles & ad-hoc codesigns all 4 RustMesh binaries natively,
//! runs `cargo test --workspace`, boots an ephemeral loopback `rustmesh-daemon` on a free port,
//! runs `rustmesh-studio --smoke-test`, `doctor --json`, `apple-silicon-stress --json`, and
//! `freetoken-stress`, verifies clean `SIGTERM` zero-orphan teardown, and pulls signed
//! `rustmesh-{node,tray,daemon}-{os}-{arch}` binaries back into Hub `<releases_dir>`.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::json;

use super::cleanroom_export::{export_public_cleanroom, CleanroomExportOptions};
use super::{flag_value, has_flag};

pub(crate) fn is_safe_ssh_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && s.len() <= 128
        && !s.contains("..")
        && !s.contains('\\')
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':' | '@'))
}

pub(crate) fn is_safe_env_var_name(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && s.len() <= 128
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(crate) fn is_safe_ssh_pubkey_line(line: &str) -> bool {
    let trimmed = line.trim();
    !trimmed.is_empty()
        && trimmed.len() <= 2_048
        && (trimmed.starts_with("ssh-ed25519 ")
            || trimmed.starts_with("ssh-rsa ")
            || trimmed.starts_with("ecdsa-sha2-"))
        && !trimmed.contains('\'')
        && !trimmed.contains('"')
        && !trimmed.contains('`')
        && !trimmed.contains('$')
        && !trimmed.contains('\n')
        && !trimmed.contains('\r')
        && !trimmed.contains('\0')
}

#[cfg(target_os = "windows")]
fn apply_no_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    cmd.creation_flags(0x0800_0000);
}

#[cfg(not(target_os = "windows"))]
fn apply_no_window(_cmd: &mut Command) {}

/// RAII temporary `SSH_ASKPASS` helper directory.
/// Reads the password directly from the caller's environment variable at prompt time so
/// zero secret bytes are ever written to disk, passed in CLI args, or printed to logs.
pub(crate) struct SshAskpassGuard {
    temp_dir: PathBuf,
    script_path: PathBuf,
    env_var_name: String,
}

impl SshAskpassGuard {
    pub(crate) fn create(env_var_name: &str) -> Result<Self, String> {
        if !is_safe_env_var_name(env_var_name) {
            return Err(
                "Invalid --password-env variable name (must be ASCII alphanumeric/underscore)."
                    .to_string(),
            );
        }
        let secret_present = std::env::var_os(env_var_name).is_some_and(|v| !v.is_empty());
        if !secret_present {
            return Err(format!(
                "Environment variable '{env_var_name}' specified by --password-env is unset or empty."
            ));
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let temp_dir = std::env::temp_dir().join(format!(
            "rustmesh-askpass-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&temp_dir)
            .map_err(|e| format!("Failed creating temporary askpass dir: {e}"))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&temp_dir, std::fs::Permissions::from_mode(0o700));
        }

        #[cfg(target_os = "windows")]
        let script_path = {
            let p = temp_dir.join("askpass.cmd");
            let body = "@echo off\r\npowershell.exe -NoProfile -NonInteractive -Command \"$k=[Environment]::GetEnvironmentVariable('RUSTMESH_SSH_PASS_ENV_KEY'); if($k){[Console]::Out.WriteLine([Environment]::GetEnvironmentVariable($k))}\"\r\n";
            std::fs::write(&p, body)
                .map_err(|e| format!("Failed writing temporary askpass helper: {e}"))?;
            p
        };

        #[cfg(not(target_os = "windows"))]
        let script_path = {
            let p = temp_dir.join("askpass.sh");
            let body = "#!/bin/sh\nexec printenv \"$RUSTMESH_SSH_PASS_ENV_KEY\"\n";
            std::fs::write(&p, body)
                .map_err(|e| format!("Failed writing temporary askpass helper: {e}"))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o700));
            }
            p
        };

        Ok(Self {
            temp_dir,
            script_path,
            env_var_name: env_var_name.to_string(),
        })
    }

    fn apply_to_command(&self, cmd: &mut Command) {
        cmd.env("SSH_ASKPASS", &self.script_path)
            .env("SSH_ASKPASS_REQUIRE", "force")
            .env("DISPLAY", "rustmesh:0")
            .env("RUSTMESH_SSH_PASS_ENV_KEY", &self.env_var_name);
    }
}

impl Drop for SshAskpassGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.temp_dir);
    }
}

fn resolve_user_home_dir() -> Option<PathBuf> {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn ensure_local_oob_ed25519_keypair(explicit_key: Option<&str>) -> Result<(PathBuf, String), String> {
    let priv_path = if let Some(k) = explicit_key.map(str::trim).filter(|s| !s.is_empty()) {
        PathBuf::from(k)
    } else {
        let home = resolve_user_home_dir()
            .ok_or_else(|| "Cannot resolve HOME/USERPROFILE for ~/.ssh/rustmesh_oob_ed25519.".to_string())?;
        let ssh_dir = home.join(".ssh");
        std::fs::create_dir_all(&ssh_dir)
            .map_err(|e| format!("Failed creating '{}': {e}", ssh_dir.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&ssh_dir, std::fs::Permissions::from_mode(0o700));
        }
        ssh_dir.join("rustmesh_oob_ed25519")
    };
    let pub_path = PathBuf::from(format!("{}.pub", priv_path.display()));
    if !priv_path.is_file() || !pub_path.is_file() {
        if priv_path.is_file() && !pub_path.is_file() {
            let mut derive_cmd = Command::new("ssh-keygen");
            derive_cmd.args(["-y", "-f"]).arg(&priv_path);
            apply_no_window(&mut derive_cmd);
            if let Ok(out) = derive_cmd.output() {
                if out.status.success() {
                    let pub_txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    if is_safe_ssh_pubkey_line(&pub_txt) {
                        std::fs::write(&pub_path, format!("{pub_txt}\n"))
                            .map_err(|e| format!("Failed writing '{}': {e}", pub_path.display()))?;
                    }
                }
            }
        } else {
            let mut gen_cmd = Command::new("ssh-keygen");
            gen_cmd
                .args(["-q", "-t", "ed25519", "-N", "", "-C", "rustmesh-oob", "-f"])
                .arg(&priv_path)
                .stdin(Stdio::null());
            apply_no_window(&mut gen_cmd);
            let st = gen_cmd
                .status()
                .map_err(|e| format!("ssh-keygen failed generating OOB Ed25519 key: {e}"))?;
            if !st.success() {
                return Err(format!("ssh-keygen exited with {st}"));
            }
        }
    }
    let raw_pub = std::fs::read_to_string(&pub_path)
        .map_err(|e| format!("Failed reading public key '{}': {e}", pub_path.display()))?;
    let first_line = raw_pub
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string();
    if !is_safe_ssh_pubkey_line(&first_line) {
        return Err(format!(
            "Public key '{}' did not contain a valid OpenSSH public key line.",
            pub_path.display()
        ));
    }
    Ok((priv_path, first_line))
}

/// Resolves the destination directory for pulled cross-OS release binaries (`--pull-releases-dir <DIR>`,
/// defaulting to Hub `<install_dir>/releases` if present).
pub(crate) fn resolve_pull_releases_dir(explicit: Option<String>, cwd: &Path) -> Option<PathBuf> {
    if let Some(dir) = explicit.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    if let Ok(env_rel) = std::env::var("RUSTMESH_RELEASES_DIR") {
        let trimmed = env_rel.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(inst) = std::env::var("RUSTMESH_INSTALL_DIR") {
        let ip = PathBuf::from(inst.trim());
        if !inst.trim().is_empty() && ip.is_dir() {
            return Some(ip.join("releases"));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            let ext = if cfg!(target_os = "windows") { ".exe" } else { "" };
            if bin_dir.join(format!("rustmesh-daemon{ext}")).is_file()
                || bin_dir.join(format!("rustmesh-studio{ext}")).is_file()
            {
                return Some(bin_dir.join("releases"));
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let trimmed = local.trim();
            if !trimmed.is_empty() {
                let rm_root = PathBuf::from(trimmed).join("RustMesh");
                let rm_bin = rm_root.join("bin");
                if rm_bin.is_dir() {
                    return Some(rm_bin.join("releases"));
                }
                if rm_root.is_dir() {
                    return Some(rm_root.join("releases"));
                }
            }
        }
    }
    if let Some(home) = resolve_user_home_dir() {
        let local_bin = home.join(".local").join("bin");
        if local_bin.join("rustmesh-daemon").is_file() || local_bin.join("rustmesh-node").is_file() {
            return Some(local_bin.join("releases"));
        }
    }
    let repo_releases = cwd.join("releases");
    if repo_releases.is_dir() {
        return Some(repo_releases);
    }
    None
}

pub fn run_verify_remote_cli(args: &[String]) -> Result<(), String> {
    let host = flag_value(args, "--host")
        .or_else(|| flag_value(args, "--mac-host"))
        .ok_or_else(|| {
            "Pass --host <ip-or-hostname> (and optional --user <user> --port 22 --os macos|linux --password-env <ENV_VAR> --pull-releases-dir <DIR>)."
                .to_string()
        })?;
    if !is_safe_ssh_ident(host.trim()) {
        return Err(
            "Invalid --host value (must start with ASCII alphanumeric and contain no shell/SSH options)."
                .to_string(),
        );
    }
    let target_os = flag_value(args, "--os")
        .unwrap_or_else(|| "macos".to_string())
        .to_ascii_lowercase();
    let user = match flag_value(args, "--user") {
        Some(u) => u,
        None => std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                "Missing --user <ssh-username> and neither USER nor USERNAME is set in environment."
                    .to_string()
            })?,
    };
    if !is_safe_ssh_ident(user.trim()) {
        return Err("Invalid --user value (must start with ASCII alphanumeric).".to_string());
    }
    let port: u16 = match flag_value(args, "--port") {
        Some(raw) => raw
            .parse::<u16>()
            .ok()
            .filter(|&p| p > 0)
            .ok_or_else(|| format!("Invalid --port '{raw}' (expected 1..=65535)."))?,
        None => 22,
    };
    let ssh_key = flag_value(args, "--ssh-key")
        .or_else(|| flag_value(args, "--key"))
        .or_else(|| flag_value(args, "-i"));
    let password_env = flag_value(args, "--password-env");
    let skip_model = has_flag(args, "--skip-live-model");
    let test_freetoken = has_flag(args, "--with-freetoken");
    let keep_remote = has_flag(args, "--keep-remote");
    let dry_run = has_flag(args, "--dry-run");
    let as_json = has_flag(args, "--json");

    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let pull_releases_dir = resolve_pull_releases_dir(flag_value(args, "--pull-releases-dir"), &cwd);

    // Validate --password-env upfront (even in --dry-run if set) without ever reading/printing the secret value into logs.
    let askpass_guard = match password_env.as_deref() {
        Some(env_name) => Some(SshAskpassGuard::create(env_name)?),
        None => None,
    };

    let out_dir = flag_value(args, "--out-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("rustmesh-remote-verify-{}", std::process::id()))
        });
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Failed creating '{}': {e}", out_dir.display()))?;

    let clean_stage = out_dir.join("cleanroom-src");
    let tarball = out_dir.join("rustmesh-cleanroom-src.tar.gz");

    export_public_cleanroom(&CleanroomExportOptions {
        repo_root: cwd,
        destination: clean_stage.clone(),
        repo_url: Some(env!("CARGO_PKG_REPOSITORY").to_string()),
        copyright_holder: None,
        author_name: "RustMesh Maintainers".to_string(),
        author_email: "maintainers@rustmesh.dev".to_string(),
        commit_message: format!("Release RustMesh v{}", env!("CARGO_PKG_VERSION")),
        init_git: false,
        sync_existing: false,
    })?;

    let mut tar_cmd = Command::new("tar");
    tar_cmd.args([
        "-czf",
        &tarball.to_string_lossy(),
        "-C",
        &clean_stage.to_string_lossy(),
        ".",
    ]);
    apply_no_window(&mut tar_cmd);
    let tar_status = tar_cmd
        .status()
        .map_err(|e| format!("tar command failed: {e}"))?;
    if !tar_status.success() {
        return Err("Failed creating clean-room source tarball.".to_string());
    }

    let login = format!("{user}@{host}");
    if dry_run {
        let rep = json!({
            "ok": true,
            "dry_run": true,
            "target": login,
            "os": target_os,
            "port": port,
            "password_env_configured": password_env.is_some(),
            "pull_releases_dir": pull_releases_dir.as_ref().map(|p| p.display().to_string()),
            "cleanroom_tarball": tarball.display().to_string(),
            "with_freetoken": test_freetoken,
        });
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).unwrap_or_else(|_| "{}".to_string())
            );
        } else {
            println!(
                "[DRY-RUN] Staged zero-PII clean-room tarball '{}' for {login}:{port} ({target_os}).",
                tarball.display()
            );
        }
        return Ok(());
    }

    let mut active_key: Option<String> = ssh_key.clone();
    let mut use_askpass = askpass_guard.is_some();
    let mut oob_pubkey_installed = false;

    // When --password-env is provided, install local ~/.ssh/rustmesh_oob_ed25519.pub on first login
    // so subsequent SSH/SCP steps and Hub 1-click OOB operations authenticate passwordlessly via Ed25519.
    if askpass_guard.is_some() {
        let (oob_priv, oob_pub_line) = ensure_local_oob_ed25519_keypair(ssh_key.as_deref())?;
        let oob_priv_str = oob_priv.display().to_string();
        if run_ssh(&login, port, Some(&oob_priv_str), None, "true").is_ok() {
            active_key = Some(oob_priv_str);
            use_askpass = false;
            oob_pubkey_installed = true;
        } else {
            let install_key_cmd = format!(
                "umask 077 && mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && (grep -qxF '{oob_pub_line}' ~/.ssh/authorized_keys || printf '%s\\n' '{oob_pub_line}' >> ~/.ssh/authorized_keys)"
            );
            run_ssh(
                &login,
                port,
                active_key.as_deref(),
                askpass_guard.as_ref(),
                &install_key_cmd,
            )?;
            oob_pubkey_installed = true;
            if run_ssh(&login, port, Some(&oob_priv_str), None, "true").is_ok() {
                active_key = Some(oob_priv_str);
                use_askpass = false;
            }
        }
    }

    let askpass_ref = if use_askpass {
        askpass_guard.as_ref()
    } else {
        None
    };

    run_ssh(
        &login,
        port,
        active_key.as_deref(),
        askpass_ref,
        "rm -rf /tmp/rustmesh-remote-verify && mkdir -p /tmp/rustmesh-remote-verify/src /tmp/rustmesh-remote-verify/out /tmp/rustmesh-remote-verify/export-bins",
    )?;
    run_scp_to_remote(
        &tarball,
        &login,
        port,
        active_key.as_deref(),
        askpass_ref,
        "/tmp/rustmesh-remote-verify/src.tar.gz",
    )?;

    let script = build_remote_verify_sh(&target_os, !skip_model, test_freetoken);
    run_ssh_stdin(&login, port, active_key.as_deref(), askpass_ref, &script)?;

    let results_dir = out_dir.join("remote-results");
    std::fs::create_dir_all(&results_dir)
        .map_err(|e| format!("mkdir results failed: {e}"))?;
    run_scp_from_remote(
        &login,
        port,
        active_key.as_deref(),
        askpass_ref,
        "/tmp/rustmesh-remote-verify/out/.",
        &results_dir,
    )?;

    let remote_os_norm = std::fs::read_to_string(results_dir.join("os_norm.txt"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| matches!(s.as_str(), "macos" | "linux"))
        .unwrap_or_else(|| {
            if target_os == "macos" {
                "macos".to_string()
            } else {
                "linux".to_string()
            }
        });
    let remote_arch_norm = std::fs::read_to_string(results_dir.join("arch_norm.txt"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| matches!(s.as_str(), "aarch64" | "x86_64"))
        .unwrap_or_else(|| {
            if remote_os_norm == "macos" {
                "aarch64".to_string()
            } else {
                "x86_64".to_string()
            }
        });

    let mut pulled_release_binaries: Vec<String> = Vec::new();
    if let Some(ref rel_dir) = pull_releases_dir {
        std::fs::create_dir_all(rel_dir)
            .map_err(|e| format!("Failed creating releases dir '{}': {e}", rel_dir.display()))?;
        let sibling_parent_rel = rel_dir
            .parent()
            .and_then(|bin_p| {
                if bin_p.file_name().and_then(|n| n.to_str()) == Some("bin") {
                    bin_p.parent().map(|root_p| root_p.join("releases"))
                } else {
                    None
                }
            })
            .filter(|p| p.is_dir() && p != rel_dir);

        for stem in ["rustmesh-node", "rustmesh-tray", "rustmesh-daemon"] {
            let tagged = format!("{stem}-{remote_os_norm}-{remote_arch_norm}");
            let remote_bin = format!("/tmp/rustmesh-remote-verify/export-bins/{tagged}");
            let local_tmp = rel_dir.join(format!("{tagged}.tmp"));
            let local_dst = rel_dir.join(&tagged);
            let _ = std::fs::remove_file(&local_tmp);
            run_scp_file_from_remote(
                &login,
                port,
                active_key.as_deref(),
                askpass_ref,
                &remote_bin,
                &local_tmp,
            )?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&local_tmp, std::fs::Permissions::from_mode(0o755));
            }
            let _ = std::fs::remove_file(&local_dst);
            std::fs::rename(&local_tmp, &local_dst).map_err(|e| {
                format!(
                    "Failed finalizing pulled release binary '{}': {e}",
                    local_dst.display()
                )
            })?;
            if let Some(ref mirror_dir) = sibling_parent_rel {
                let _ = std::fs::copy(&local_dst, mirror_dir.join(&tagged));
            }
            pulled_release_binaries.push(local_dst.display().to_string());
        }
    }

    if !keep_remote {
        let _ = run_ssh(
            &login,
            port,
            active_key.as_deref(),
            askpass_ref,
            "rm -rf /tmp/rustmesh-remote-verify",
        );
    }

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": true,
                "target": login,
                "port": port,
                "os": remote_os_norm,
                "arch": remote_arch_norm,
                "oob_ed25519_key_installed": oob_pubkey_installed,
                "results_dir": results_dir.display().to_string(),
                "pulled_release_binaries": pulled_release_binaries,
            }))
            .unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!(
            "REMOTE_VERIFY_OK: os={remote_os_norm} arch={remote_arch_norm} pulled_binaries={} results='{}'",
            pulled_release_binaries.len(),
            results_dir.display()
        );
    }
    Ok(())
}

pub(crate) fn build_remote_verify_sh(target_os: &str, run_model: bool, test_freetoken: bool) -> String {
    let run_mdl = if run_model { "1" } else { "0" };
    let run_ft = if test_freetoken { "1" } else { "0" };
    let os_fallback = if target_os == "macos" { "macos" } else { "linux" };
    format!(
        "set -eu\n\
export PATH=\"$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/opt/rocm/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH\"\n\
cd /tmp/rustmesh-remote-verify/src\n\
tar -xzf ../src.tar.gz\n\
uname -a > /tmp/rustmesh-remote-verify/out/uname.txt\n\
UNAME_S=$(uname -s)\n\
case \"$UNAME_S\" in\n\
  Darwin) OS_NORM=\"macos\" ;;\n\
  Linux)  OS_NORM=\"linux\" ;;\n\
  *)      OS_NORM=\"{os_fallback}\" ;;\n\
esac\n\
printf '%s\\n' \"$OS_NORM\" > /tmp/rustmesh-remote-verify/out/os_norm.txt\n\
ARCH_RAW=$(uname -m)\n\
case \"$ARCH_RAW\" in\n\
  arm64|aarch64) ARCH_NORM=\"aarch64\" ;;\n\
  *) ARCH_NORM=\"x86_64\" ;;\n\
esac\n\
printf '%s\\n' \"$ARCH_NORM\" > /tmp/rustmesh-remote-verify/out/arch_norm.txt\n\
if [ \"$UNAME_S\" = \"Darwin\" ]; then\n\
  if ! xcode-select -p >/dev/null 2>&1; then\n\
    echo \"ERROR: Apple Xcode Command Line Tools not installed (/usr/bin/clang is an xcrun stub). Install headlessly via: touch /tmp/.com.apple.dt.CommandLineTools.installondemand.in-progress && sudo softwareupdate -i \\\"$(softwareupdate -l | grep -o 'Command Line Tools for Xcode[^*]*' | head -n1)\\\"\" >&2\n\
    exit 1\n\
  fi\n\
  system_profiler SPDisplaysDataType SPHardwareDataType > /tmp/rustmesh-remote-verify/out/apple_metal_hardware.txt 2>&1 || true\n\
  pmset -g > /tmp/rustmesh-remote-verify/out/macos_pmset.txt 2>&1 || true\n\
fi\n\
if command -v amd-smi >/dev/null 2>&1; then\n\
  amd-smi static > /tmp/rustmesh-remote-verify/out/amd_rocm_hardware.txt 2>&1 || true\n\
elif command -v rocm-smi >/dev/null 2>&1; then\n\
  rocm-smi --showproductname --showmeminfo vram > /tmp/rustmesh-remote-verify/out/amd_rocm_hardware.txt 2>&1 || true\n\
fi\n\
if command -v xpu-smi >/dev/null 2>&1; then\n\
  xpu-smi discovery > /tmp/rustmesh-remote-verify/out/intel_arc_hardware.txt 2>&1 || true\n\
fi\n\
if ! command -v cargo >/dev/null 2>&1; then\n\
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable\n\
  export PATH=\"$HOME/.cargo/bin:$PATH\"\n\
fi\n\
cargo clippy --workspace --all-targets -- -D warnings\n\
cargo build --release --workspace\n\
for req_bin in rustmesh-daemon rustmesh-node rustmesh-tray rustmesh-studio; do\n\
  if [ ! -f \"target/release/$req_bin\" ]; then\n\
    echo \"ERROR: expected compiled binary target/release/$req_bin missing\" >&2\n\
    exit 1\n\
  fi\n\
  chmod 0755 \"target/release/$req_bin\"\n\
done\n\
if [ \"$UNAME_S\" = \"Darwin\" ] && command -v codesign >/dev/null 2>&1; then\n\
  codesign --force --sign - target/release/rustmesh-daemon target/release/rustmesh-node target/release/rustmesh-tray target/release/rustmesh-studio\n\
fi\n\
cargo test --workspace -- --test-threads=1\n\
./target/release/rustmesh-node install --source-dir target/release --install-dir /tmp/rustmesh-remote-verify/bin\n\
if [ \"$UNAME_S\" = \"Darwin\" ] && command -v codesign >/dev/null 2>&1; then\n\
  codesign --force --sign - /tmp/rustmesh-remote-verify/bin/rustmesh-daemon /tmp/rustmesh-remote-verify/bin/rustmesh-node /tmp/rustmesh-remote-verify/bin/rustmesh-tray /tmp/rustmesh-remote-verify/bin/rustmesh-studio\n\
fi\n\
for pull_stem in rustmesh-node rustmesh-tray rustmesh-daemon; do\n\
  cp \"/tmp/rustmesh-remote-verify/bin/$pull_stem\" \"/tmp/rustmesh-remote-verify/export-bins/${{pull_stem}}-${{OS_NORM}}-${{ARCH_NORM}}\"\n\
  chmod 0755 \"/tmp/rustmesh-remote-verify/export-bins/${{pull_stem}}-${{OS_NORM}}-${{ARCH_NORM}}\"\n\
  if [ \"$UNAME_S\" = \"Darwin\" ] && command -v codesign >/dev/null 2>&1; then\n\
    codesign --force --sign - \"/tmp/rustmesh-remote-verify/export-bins/${{pull_stem}}-${{OS_NORM}}-${{ARCH_NORM}}\"\n\
  fi\n\
done\n\
EPH_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind((\"127.0.0.1\",0)); print(s.getsockname()[1]); s.close()' 2>/dev/null || true)\n\
if [ -z \"$EPH_PORT\" ]; then\n\
  EPH_PORT=28435\n\
  while nc -z 127.0.0.1 \"$EPH_PORT\" >/dev/null 2>&1; do\n\
    EPH_PORT=$((EPH_PORT + 1))\n\
  done\n\
fi\n\
mkdir -p /tmp/rustmesh-remote-verify/ephemeral-rt\n\
DPID=\"\"\n\
cleanup_ephemeral() {{\n\
  if [ -n \"$DPID\" ] && kill -0 \"$DPID\" 2>/dev/null; then\n\
    kill -TERM \"$DPID\" 2>/dev/null || true\n\
    wait \"$DPID\" 2>/dev/null || true\n\
  fi\n\
}}\n\
trap cleanup_ephemeral EXIT INT TERM\n\
RUSTMESH_RUNTIME_DIR=\"/tmp/rustmesh-remote-verify/ephemeral-rt\" \\\n\
RUSTMESH_BIND=\"127.0.0.1:${{EPH_PORT}}\" \\\n\
RUSTMESH_MESH_QUIC_BIND=\"127.0.0.1:0\" \\\n\
RUSTMESH_AUTO_BOOTSTRAP_ENGINE=0 \\\n\
  /tmp/rustmesh-remote-verify/bin/rustmesh-daemon > /tmp/rustmesh-remote-verify/out/daemon.log 2>&1 &\n\
DPID=$!\n\
READY_I=0\n\
while ! curl -fsS \"http://127.0.0.1:${{EPH_PORT}}/livez\" >/dev/null 2>&1; do\n\
  READY_I=$((READY_I + 1))\n\
  if [ \"$READY_I\" -ge 40 ]; then\n\
    echo \"ERROR: ephemeral rustmesh-daemon on 127.0.0.1:${{EPH_PORT}} failed readiness check\" >&2\n\
    cat /tmp/rustmesh-remote-verify/out/daemon.log >&2 || true\n\
    exit 1\n\
  fi\n\
  sleep 0.25\n\
done\n\
RUSTMESH_ENDPOINT=\"http://127.0.0.1:${{EPH_PORT}}\" /tmp/rustmesh-remote-verify/bin/rustmesh-studio --smoke-test --url \"http://127.0.0.1:${{EPH_PORT}}\" > /tmp/rustmesh-remote-verify/out/studio_smoke.txt\n\
/tmp/rustmesh-remote-verify/bin/rustmesh-node doctor --json > /tmp/rustmesh-remote-verify/out/doctor.json\n\
/tmp/rustmesh-remote-verify/bin/rustmesh-node apple-silicon-stress --json > /tmp/rustmesh-remote-verify/out/apple_silicon_stress.json\n\
/tmp/rustmesh-remote-verify/bin/rustmesh-node tune --json > /tmp/rustmesh-remote-verify/out/tune.json\n\
/tmp/rustmesh-remote-verify/bin/rustmesh-node moe-plan --model verify-moe --total-params-b 35 --active-params-b 3 --weight-gb 22 --top-k 8 --json > /tmp/rustmesh-remote-verify/out/moe_plan.json\n\
/tmp/rustmesh-remote-verify/bin/rustmesh-node sbom --cargo-lock Cargo.lock --artifacts-dir target/release --out /tmp/rustmesh-remote-verify/out/sbom.cdx.json\n\
/tmp/rustmesh-remote-verify/bin/rustmesh-node freetoken-stress --daemon \"127.0.0.1:${{EPH_PORT}}\" --requests 160 --concurrency 32 --allow-local-simulator --json > /tmp/rustmesh-remote-verify/out/freetoken_stress.json\n\
if [ \"{run_ft}\" = \"1\" ] && [ \"$UNAME_S\" = \"Linux\" ]; then\n\
  python3 -m pip install -U \"freetoken[accel]\" >/tmp/rustmesh-remote-verify/out/ft_install.log 2>&1 || true\n\
fi\n\
if [ \"{run_mdl}\" = \"1\" ]; then\n\
  /tmp/rustmesh-remote-verify/bin/rustmesh-node telemetry-bundle --out /tmp/rustmesh-remote-verify/out/bundle --daemon \"127.0.0.1:${{EPH_PORT}}\" --concurrency 64 --json > /tmp/rustmesh-remote-verify/out/telemetry_summary.json\n\
fi\n\
kill -TERM \"$DPID\" 2>/dev/null || true\n\
TERM_I=0\n\
while kill -0 \"$DPID\" 2>/dev/null && [ \"$TERM_I\" -lt 30 ]; do\n\
  sleep 0.2\n\
  TERM_I=$((TERM_I + 1))\n\
done\n\
if kill -0 \"$DPID\" 2>/dev/null; then\n\
  echo \"ERROR: ephemeral rustmesh-daemon (PID $DPID) did not terminate cleanly on SIGTERM\" >&2\n\
  kill -KILL \"$DPID\" 2>/dev/null || true\n\
  exit 1\n\
fi\n\
wait \"$DPID\" 2>/dev/null || true\n\
DPID=\"\"\n\
if ps -ax -o pid=,command= 2>/dev/null | grep \"/tmp/rustmesh-remote-verify/bin/rustmesh-\" | grep -v grep >/dev/null 2>&1; then\n\
  echo \"ERROR: orphan ephemeral rustmesh process remained after SIGTERM shutdown\" >&2\n\
  ps -ax -o pid=,command= | grep \"/tmp/rustmesh-remote-verify/bin/rustmesh-\" | grep -v grep >&2 || true\n\
  exit 1\n\
fi\n\
VER=$(grep '^version' Cargo.toml | head -n1 | cut -d'\"' -f2)\n\
REL=\"rustmesh-v${{VER}}-${{OS_NORM}}-${{ARCH_NORM}}\"\n\
mkdir -p \"/tmp/rustmesh-remote-verify/out/${{REL}}\"\n\
cp /tmp/rustmesh-remote-verify/bin/rustmesh-daemon /tmp/rustmesh-remote-verify/bin/rustmesh-node /tmp/rustmesh-remote-verify/bin/rustmesh-tray /tmp/rustmesh-remote-verify/bin/rustmesh-studio LICENSE NOTICE README.md \"/tmp/rustmesh-remote-verify/out/${{REL}}/\"\n\
cp -r usb-kit \"/tmp/rustmesh-remote-verify/out/${{REL}}/\"\n\
if [ \"$UNAME_S\" = \"Darwin\" ] && command -v codesign >/dev/null 2>&1; then\n\
  codesign --force --sign - \"/tmp/rustmesh-remote-verify/out/${{REL}}/rustmesh-daemon\" \"/tmp/rustmesh-remote-verify/out/${{REL}}/rustmesh-node\" \"/tmp/rustmesh-remote-verify/out/${{REL}}/rustmesh-tray\" \"/tmp/rustmesh-remote-verify/out/${{REL}}/rustmesh-studio\"\n\
fi\n\
cd /tmp/rustmesh-remote-verify/out && tar -czf \"${{REL}}.tar.gz\" \"${{REL}}\" && rm -rf \"${{REL}}\"\n"
    )
}

fn ssh_base_args(
    port: u16,
    key: Option<&str>,
    askpass: Option<&SshAskpassGuard>,
    is_scp: bool,
) -> Vec<String> {
    let mut v = vec![
        "-o".into(),
        if askpass.is_some() {
            "BatchMode=no".into()
        } else {
            "BatchMode=yes".into()
        },
        "-o".into(),
        "StrictHostKeyChecking=accept-new".into(),
        "-o".into(),
        "ConnectTimeout=20".into(),
    ];
    if askpass.is_some() {
        v.push("-o".into());
        v.push("NumberOfPasswordPrompts=1".into());
    }
    v.push(if is_scp { "-P".into() } else { "-p".into() });
    v.push(port.to_string());
    if let Some(k) = key.filter(|s| !s.trim().is_empty()) {
        v.push("-i".into());
        v.push(k.trim().to_string());
    }
    v
}

fn run_ssh(
    login: &str,
    port: u16,
    key: Option<&str>,
    askpass: Option<&SshAskpassGuard>,
    remote_cmd: &str,
) -> Result<(), String> {
    let mut args = ssh_base_args(port, key, askpass, false);
    args.push("--".to_string());
    args.push(login.to_string());
    args.push(remote_cmd.to_string());
    let mut cmd = Command::new("ssh");
    cmd.args(&args).stdin(Stdio::null());
    if let Some(ap) = askpass {
        ap.apply_to_command(&mut cmd);
    }
    apply_no_window(&mut cmd);
    let st = cmd.status().map_err(|e| format!("ssh failed: {e}"))?;
    if !st.success() {
        return Err(format!("ssh command exited with {st}"));
    }
    Ok(())
}

fn run_ssh_stdin(
    login: &str,
    port: u16,
    key: Option<&str>,
    askpass: Option<&SshAskpassGuard>,
    script: &str,
) -> Result<(), String> {
    use std::io::Write;
    let mut args = ssh_base_args(port, key, askpass, false);
    args.push("--".to_string());
    args.push(login.to_string());
    args.push("sh -s".to_string());
    let mut cmd = Command::new("ssh");
    cmd.args(&args).stdin(Stdio::piped());
    if let Some(ap) = askpass {
        ap.apply_to_command(&mut cmd);
    }
    apply_no_window(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("ssh spawn failed: {e}"))?;
    if let Some(mut sin) = child.stdin.take() {
        sin.write_all(script.as_bytes())
            .map_err(|e| format!("ssh stdin write failed: {e}"))?;
    }
    let st = child.wait().map_err(|e| format!("ssh wait failed: {e}"))?;
    if !st.success() {
        return Err(format!("Remote verification script exited with {st}"));
    }
    Ok(())
}

fn run_scp_to_remote(
    local: &Path,
    login: &str,
    port: u16,
    key: Option<&str>,
    askpass: Option<&SshAskpassGuard>,
    remote_path: &str,
) -> Result<(), String> {
    let mut args = ssh_base_args(port, key, askpass, true);
    args.push("--".to_string());
    args.push(local.to_string_lossy().to_string());
    args.push(format!("{login}:{remote_path}"));
    let mut cmd = Command::new("scp");
    cmd.args(&args).stdin(Stdio::null());
    if let Some(ap) = askpass {
        ap.apply_to_command(&mut cmd);
    }
    apply_no_window(&mut cmd);
    let st = cmd.status().map_err(|e| format!("scp upload failed: {e}"))?;
    if !st.success() {
        return Err(format!("scp upload exited with {st}"));
    }
    Ok(())
}

fn run_scp_from_remote(
    login: &str,
    port: u16,
    key: Option<&str>,
    askpass: Option<&SshAskpassGuard>,
    remote_path: &str,
    local_dir: &Path,
) -> Result<(), String> {
    let mut args = ssh_base_args(port, key, askpass, true);
    args.push("-r".into());
    args.push("--".into());
    args.push(format!("{login}:{remote_path}"));
    args.push(local_dir.to_string_lossy().to_string());
    let mut cmd = Command::new("scp");
    cmd.args(&args).stdin(Stdio::null());
    if let Some(ap) = askpass {
        ap.apply_to_command(&mut cmd);
    }
    apply_no_window(&mut cmd);
    let st = cmd.status().map_err(|e| format!("scp download failed: {e}"))?;
    if !st.success() {
        return Err(format!("scp download exited with {st}"));
    }
    Ok(())
}

fn run_scp_file_from_remote(
    login: &str,
    port: u16,
    key: Option<&str>,
    askpass: Option<&SshAskpassGuard>,
    remote_file: &str,
    local_file: &Path,
) -> Result<(), String> {
    let mut args = ssh_base_args(port, key, askpass, true);
    args.push("--".into());
    args.push(format!("{login}:{remote_file}"));
    args.push(local_file.to_string_lossy().to_string());
    let mut cmd = Command::new("scp");
    cmd.args(&args).stdin(Stdio::null());
    if let Some(ap) = askpass {
        ap.apply_to_command(&mut cmd);
    }
    apply_no_window(&mut cmd);
    let st = cmd
        .status()
        .map_err(|e| format!("scp binary pull failed: {e}"))?;
    if !st.success() {
        return Err(format!("scp binary pull exited with {st}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_verify_script_uses_valid_explicit_moe_plan_dimensions_and_repo_url() {
        let sh = build_remote_verify_sh("linux", false, false);
        assert!(sh.contains(
            "rustmesh-node moe-plan --model verify-moe --total-params-b 35 --active-params-b 3 --weight-gb 22 --top-k 8 --json"
        ));
        assert!(!sh.contains("rustmesh-node moe-plan --json"));
        assert!(!env!("CARGO_PKG_REPOSITORY").is_empty());
    }
}
