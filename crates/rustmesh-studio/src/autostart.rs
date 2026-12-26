//! Cross-platform OS Boot Persistence Manager for RustMesh Studio (Windows / Linux / macOS).
//!
//! Manages explicit, zero-silent-config Hub auto-start across PC reboots:
//! - Windows: Hidden Task Scheduler (`RustMesh-Hub-AutoStart`) launching
//!   `rustmesh-tray.exe --supervise-hidden` with `/livez` hang detection + 1-minute watchdog.
//! - Linux: Rootless `systemd --user` service (`rustmesh-hub.service`) with `Restart=always`,
//!   `StartLimitIntervalSec=0`, and `loginctl enable-linger` so it starts on boot before login.
//! - macOS: Native `launchd` LaunchAgent (`io.rustmesh.hub.plist`) with `RunAtLoad` + `KeepAlive`.

#[cfg(target_os = "windows")]
use std::path::Path;
use std::path::PathBuf;

use crate::deploy::DaemonLaunchConfig;

#[derive(Debug, Clone, Default)]
pub struct BootPersistenceStatus {
    pub enabled: bool,
    pub mechanism: String,
    pub detail: String,
}

#[cfg(target_os = "windows")]
fn resolve_sibling_tray_binary(daemon_exe: &str) -> Option<PathBuf> {
    let dpath = Path::new(daemon_exe);
    if let Some(parent) = dpath.parent() {
        let cand = parent.join("rustmesh-tray.exe");
        if cand.is_file() {
            return Some(cand);
        }
    }
    crate::deploy::resolve_hub_binary_path("rustmesh-tray", None)
}

#[cfg(target_os = "windows")]
fn windows_user_data_dir() -> Result<PathBuf, String> {
    if let Some(local) = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        return Ok(local.join("RustMesh"));
    }
    if let Some(profile) = std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        return Ok(profile.join("AppData").join("Local").join("RustMesh"));
    }
    Err("Cannot locate the Windows per-user application data folder.".to_string())
}

#[cfg(target_os = "macos")]
fn default_log_file_path() -> PathBuf {
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    home.join(".local")
        .join("share")
        .join("rustmesh")
        .join("logs")
        .join("rustmesh-daemon.log")
}

#[cfg(any(target_os = "windows", test))]
fn escape_ps_single(s: &str) -> String {
    s.replace('\'', "''")
}

/// Builds the explicit Windows PowerShell command that registers `RustMesh-Hub-AutoStart`
/// with 99.9% uptime supervision (`--supervise-hidden` + `/livez` + `AtLogOn` + 1m watchdog).
#[cfg(any(target_os = "windows", test))]
pub fn build_windows_hub_autostart_script(
    daemon_exe: &str,
    tray_exe: Option<&str>,
    env_file: &str,
    log_file: &str,
    http_bind: &str,
) -> String {
    let health_url = format!("http://{http_bind}/livez");
    let (exec_path, args_str) = if let Some(tray) = tray_exe {
        (
            tray.to_string(),
            format!(
                "--supervise-hidden \"{daemon_exe}\" --env-file \"{env_file}\" --log-file \"{log_file}\" --health-url \"{health_url}\""
            ),
        )
    } else {
        (
            "powershell.exe".to_string(),
            format!(
                "-NoProfile -NonInteractive -WindowStyle Hidden -Command \"if (-not (Get-Process -Name 'rustmesh-daemon' -ErrorAction SilentlyContinue)) {{ if (Test-Path -LiteralPath '{}') {{ Get-Content -LiteralPath '{}' | ForEach-Object {{ if ($_ -match '^\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*=\\s*(.*)$') {{ [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim()) }} }} }}; Start-Process -FilePath '{}' -WindowStyle Hidden }}\"",
                escape_ps_single(env_file),
                escape_ps_single(env_file),
                escape_ps_single(daemon_exe)
            ),
        )
    };
    let exec_esc = escape_ps_single(&exec_path);
    let args_esc = escape_ps_single(&args_str);
    format!(
        "$ErrorActionPreference='Stop'; \
         $a = New-ScheduledTaskAction -Execute '{exec_esc}' -Argument '{args_esc}'; \
         $t1 = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME; \
         $t2 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1) -RepetitionDuration (New-TimeSpan -Days 3650); \
         $s = New-ScheduledTaskSettingsSet -Hidden -Priority 4 -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable; \
         $tn = 'RustMesh-Hub-AutoStart'; \
         try {{ Register-ScheduledTask -TaskName $tn -Action $a -Trigger @($t1, $t2) -Settings $s -Description 'RustMesh 99.9% uptime supervised Hub service (auto-start on reboot + 1-minute watchdog, zero console window).' -Force | Out-Null }} \
         catch {{ $tn = 'RustMesh-Hub-AutoStart-' + $env:USERNAME; Register-ScheduledTask -TaskName $tn -Action $a -Trigger @($t1, $t2) -Settings $s -Description 'RustMesh per-user supervised Hub service.' -Force | Out-Null }}; \
         Start-ScheduledTask -TaskName $tn"
    )
}

/// Builds a rootless Linux `systemd --user` unit for 99.9% uptime Hub boot persistence.
#[cfg(any(target_os = "linux", test))]
pub fn build_linux_systemd_hub_unit(daemon_exe: &str, env_file: &str) -> String {
    let exe_esc = daemon_exe.replace('\\', "\\\\").replace('"', "\\\"");
    let env_esc = env_file.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        "[Unit]\n\
         Description=RustMesh Encrypted QUIC GPU Compute Hub\n\
         After=network-online.target\n\
         Wants=network-online.target\n\
         StartLimitIntervalSec=0\n\
         \n\
         [Service]\n\
         Type=simple\n\
         Environment=\"RUSTMESH_SUPERVISED=1\"\n\
         Environment=\"PATH=%h/.local/bin:/usr/local/cuda/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\"\n\
         EnvironmentFile=-\"{env_esc}\"\n\
         ExecStart=\"{exe_esc}\"\n\
         Restart=always\n\
         RestartSec=2\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n"
    )
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn escape_plist_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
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

/// Builds a native macOS `launchd` LaunchAgent plist for 99.9% uptime Hub boot persistence.
#[cfg(any(target_os = "macos", test))]
pub fn build_macos_launchd_hub_plist(
    daemon_exe: &str,
    log_file: &str,
    cfg: &DaemonLaunchConfig,
) -> String {
    let home_prefix = std::env::var("HOME")
        .ok()
        .map(|h| h.trim().trim_end_matches('/').to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "$HOME".to_string());
    let home_local_bin = format!("{home_prefix}/.local/bin");
    let home_cargo_bin = format!("{home_prefix}/.cargo/bin");
    let macos_path = format!(
        "{home_local_bin}:{home_cargo_bin}:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin"
    );
    let mut env_xml = String::new();
    env_xml.push_str("    <key>RUSTMESH_SUPERVISED</key><string>1</string>\n");
    env_xml.push_str(&format!(
        "    <key>PATH</key><string>{}</string>\n",
        escape_plist_xml(&macos_path)
    ));
    for (k, v) in cfg.env_preview_lines() {
        env_xml.push_str(&format!(
            "    <key>{}</key><string>{}</string>\n",
            escape_plist_xml(&k),
            escape_plist_xml(&v)
        ));
    }
    let daemon_esc = escape_plist_xml(daemon_exe);
    let log_esc = escape_plist_xml(log_file);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
           <key>Label</key><string>io.rustmesh.hub</string>\n\
           <key>ProgramArguments</key>\n\
           <array>\n\
             <string>{daemon_esc}</string>\n\
           </array>\n\
           <key>EnvironmentVariables</key>\n\
           <dict>\n\
         {env_xml}\
           </dict>\n\
           <key>RunAtLoad</key><true/>\n\
           <key>KeepAlive</key><true/>\n\
           <key>ThrottleInterval</key><integer>2</integer>\n\
           <key>StandardOutPath</key><string>{log_esc}</string>\n\
           <key>StandardErrorPath</key><string>{log_esc}</string>\n\
         </dict>\n\
         </plist>\n"
    )
}

#[cfg(target_os = "windows")]
fn run_hidden_powershell(script: &str) -> Result<String, String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let out = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("Failed invoking powershell.exe: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if out.status.success() {
        Ok(stdout)
    } else {
        Err(if stderr.is_empty() { stdout } else { stderr })
    }
}

/// Probes the real local OS boot persistence state (zero cached mocks).
pub fn probe_hub_boot_persistence() -> BootPersistenceStatus {
    #[cfg(target_os = "windows")]
    {
        let script = "$names = @('RustMesh-Hub-AutoStart', ('RustMesh-Hub-AutoStart-' + $env:USERNAME)); $t = Get-ScheduledTask -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.TaskName } | Select-Object -First 1; if ($t) { Write-Output ('ENABLED|' + $t.TaskName + '|' + $t.State) } else { Write-Output 'DISABLED' }";
        match run_hidden_powershell(script) {
            Ok(out) if out.starts_with("ENABLED|") => {
                let parts: Vec<&str> = out.splitn(3, '|').collect();
                let tname = parts.get(1).copied().unwrap_or("RustMesh-Hub-AutoStart");
                let st = parts.get(2).copied().unwrap_or("Ready");
                BootPersistenceStatus {
                    enabled: true,
                    mechanism: "Windows Task Scheduler (AtLogOn + 1m Watchdog + Supervised)".into(),
                    detail: format!("Task '{tname}' is installed ({st})."),
                }
            }
            _ => BootPersistenceStatus {
                enabled: false,
                mechanism: "Windows Task Scheduler (AtLogOn + 1m Watchdog + Supervised)".into(),
                detail: "Not installed. Hub starts only when launched manually.".into(),
            },
        }
    }
    #[cfg(target_os = "linux")]
    {
        let home = std::env::var("HOME").unwrap_or_default();
        let unit = PathBuf::from(&home).join(".config/systemd/user/rustmesh-hub.service");
        let enabled = unit.is_file()
            && std::process::Command::new("systemctl")
                .args(["--user", "is-enabled", "rustmesh-hub.service"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
        BootPersistenceStatus {
            enabled,
            mechanism: "Linux systemd user service (Restart=always + linger)".into(),
            detail: if enabled {
                format!("Active unit: {}", unit.display())
            } else {
                "Not installed. Hub starts only when launched manually.".into()
            },
        }
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var("HOME").unwrap_or_default();
        let plist = PathBuf::from(&home).join("Library/LaunchAgents/io.rustmesh.hub.plist");
        let uid = std::process::Command::new("id").arg("-u").output()
            .ok().filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .filter(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()));
        let query = uid.as_ref().map(|uid| {
            let domain = format!("gui/{uid}");
            let service = std::process::Command::new("launchctl")
                .args(["print", &format!("{domain}/io.rustmesh.hub")]).output();
            let policy = std::process::Command::new("launchctl")
                .args(["print-disabled", &domain]).output();
            (service, policy)
        });
        let (loaded, policy_known, disabled, state) = match query {
            Some((Ok(service), Ok(policy))) => {
                let output = String::from_utf8_lossy(&service.stdout);
                let state = output.lines().map(str::trim).find(|l| l.starts_with("state = "))
                    .unwrap_or("state unavailable").to_owned();
                let disabled = String::from_utf8_lossy(&policy.stdout).lines().any(|l| {
                    l.trim().split_once("=>").is_some_and(|(name, value)| {
                        name.trim() == "\"io.rustmesh.hub\"" && value.trim().trim_end_matches(';') == "true"
                    })
                });
                (service.status.success(), policy.status.success(), disabled, state)
            }
            _ => (false, false, false, String::new()),
        };
        let enabled = plist.is_file() && loaded && policy_known && !disabled;
        BootPersistenceStatus {
            enabled,
            mechanism: "macOS launchd LaunchAgent (RunAtLoad + KeepAlive)".into(),
            detail: if enabled {
                format!("LaunchAgent loaded ({state}). Plist: {}", plist.display())
            } else if disabled {
                "LaunchAgent is disabled in launchd.".into()
            } else if loaded && !policy_known {
                "LaunchAgent is loaded, but its enable policy could not be checked.".into()
            } else if plist.is_file() {
                "Plist exists, but launchd has not confirmed an enabled loaded service.".into()
            } else {
                "No persistent LaunchAgent plist is installed.".into()
            },
        }
    }
}

/// Enables or disables real OS boot persistence for the local RustMesh Hub.
pub fn set_hub_boot_persistence(
    enable: bool,
    cfg: &DaemonLaunchConfig,
) -> Result<BootPersistenceStatus, String> {
    #[cfg(target_os = "windows")]
    {
        if !enable {
            let _ = run_hidden_powershell(
                "foreach ($n in @('RustMesh-Hub-AutoStart', ('RustMesh-Hub-AutoStart-' + $env:USERNAME))) { Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue }",
            );
            return Ok(probe_hub_boot_persistence());
        }
        let resolved_daemon =
            crate::deploy::resolve_hub_binary_path("rustmesh-daemon", Some(cfg.binary_path.trim()))
                .ok_or_else(|| {
                    format!(
                        "Hub binary '{}' not found in install dir (%LOCALAPPDATA%\\RustMesh\\bin) or PATH. Run `rustmesh-node install` or browse to rustmesh-daemon.exe.",
                        cfg.binary_path.trim()
                    )
                })?;
        let daemon_exe_owned = resolved_daemon.display().to_string();
        let daemon_exe = daemon_exe_owned.as_str();
        let user_data = windows_user_data_dir()?;
        let env_dir = user_data.join("config");
        std::fs::create_dir_all(&env_dir)
            .map_err(|e| format!("Failed creating Hub configuration folder: {e}"))?;
        let env_file = env_dir.join("rustmesh-hub.env");
        let mut env_body = String::new();
        for (k, v) in cfg.env_preview_lines() {
            env_body.push_str(&format!("{k}={v}\n"));
        }
        std::fs::write(&env_file, env_body)
            .map_err(|e| format!("Failed saving Hub startup configuration: {e}"))?;
        let log_file = user_data.join("logs").join("rustmesh-daemon.log");
        if let Some(parent) = log_file.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating Hub log folder: {e}"))?;
        }
        let tray_path = resolve_sibling_tray_binary(daemon_exe);
        let tray_str = tray_path.as_ref().map(|p| p.display().to_string());
        let ps = build_windows_hub_autostart_script(
            daemon_exe,
            tray_str.as_deref(),
            &env_file.display().to_string(),
            &log_file.display().to_string(),
            cfg.http_bind.trim(),
        );
        run_hidden_powershell(&ps)?;
        Ok(probe_hub_boot_persistence())
    }
    #[cfg(target_os = "linux")]
    {
        let home = std::env::var("HOME").map_err(|_| "HOME not set".to_string())?;
        let unit_dir = PathBuf::from(&home).join(".config/systemd/user");
        let unit_path = unit_dir.join("rustmesh-hub.service");
        let env_dir = PathBuf::from(&home).join(".local/share/rustmesh");
        let env_path = env_dir.join("rustmesh-hub.env");
        if !enable {
            let _ = std::process::Command::new("systemctl")
                .args(["--user", "disable", "--now", "rustmesh-hub.service"])
                .output();
            let _ = std::fs::remove_file(&unit_path);
            let _ = std::process::Command::new("systemctl")
                .args(["--user", "daemon-reload"])
                .output();
            return Ok(probe_hub_boot_persistence());
        }
        let resolved_daemon =
            crate::deploy::resolve_hub_binary_path("rustmesh-daemon", Some(cfg.binary_path.trim()))
                .ok_or_else(|| {
                    format!(
                        "Hub binary '{}' not found in ~/.local/bin or PATH. Run `rustmesh-node install` first.",
                        cfg.binary_path.trim()
                    )
                })?;
        std::fs::create_dir_all(&unit_dir).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(&env_dir).map_err(|e| e.to_string())?;
        let mut env_body = String::new();
        for (k, v) in cfg.env_preview_lines() {
            env_body.push_str(&format!("{k}={v}\n"));
        }
        std::fs::write(&env_path, env_body).map_err(|e| e.to_string())?;
        let unit_body = build_linux_systemd_hub_unit(&resolved_daemon.display().to_string(), &env_path.display().to_string());
        std::fs::write(&unit_path, unit_body).map_err(|e| e.to_string())?;
        let _ = std::process::Command::new("systemctl")
            .args(["--user", "daemon-reload"])
            .output();
        let st = std::process::Command::new("systemctl")
            .args(["--user", "enable", "--now", "rustmesh-hub.service"])
            .output()
            .map_err(|e| format!("systemctl --user failed: {e}"))?;
        if !st.status.success() {
            return Err(String::from_utf8_lossy(&st.stderr).trim().to_string());
        }
        let linger_user = std::env::var("USER")
            .or_else(|_| std::env::var("LOGNAME"))
            .ok()
            .map(|u| u.trim().to_string())
            .filter(|u| !u.is_empty());
        if let Some(ref user) = linger_user {
            let _ = std::process::Command::new("loginctl")
                .args(["enable-linger", user])
                .output();
        } else {
            let _ = std::process::Command::new("loginctl")
                .arg("enable-linger")
                .output();
        }
        Ok(probe_hub_boot_persistence())
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var("HOME").map_err(|_| "HOME not set".to_string())?;
        let agents_dir = PathBuf::from(&home).join("Library/LaunchAgents");
        let plist_path = agents_dir.join("io.rustmesh.hub.plist");
        let plist_str = plist_path.display().to_string();
        let uid = std::process::Command::new("id")
            .arg("-u")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .filter(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()));
        if !enable {
            if let Some(ref u) = uid {
                let _ = std::process::Command::new("launchctl")
                    .args(["bootout", &format!("gui/{u}/io.rustmesh.hub")])
                    .output();
                let _ = std::process::Command::new("launchctl")
                    .args(["bootout", &format!("user/{u}/io.rustmesh.hub")])
                    .output();
            }
            let _ = std::process::Command::new("launchctl")
                .args(["unload", "-w", &plist_str])
                .output();
            let _ = std::fs::remove_file(&plist_path);
            return Ok(probe_hub_boot_persistence());
        }
        let resolved_daemon =
            crate::deploy::resolve_hub_binary_path("rustmesh-daemon", Some(cfg.binary_path.trim()))
                .ok_or_else(|| {
                    format!(
                        "Hub binary '{}' not found in ~/.local/bin or PATH. Run `rustmesh-node install` first.",
                        cfg.binary_path.trim()
                    )
                })?;
        std::fs::create_dir_all(&agents_dir).map_err(|e| e.to_string())?;
        let log_file = default_log_file_path();
        if let Some(parent) = log_file.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let plist_xml = build_macos_launchd_hub_plist(
            &resolved_daemon.display().to_string(),
            &log_file.display().to_string(),
            cfg,
        );
        std::fs::write(&plist_path, plist_xml).map_err(|e| e.to_string())?;
        let mut bootstrapped = false;
        if let Some(ref u) = uid {
            let _ = std::process::Command::new("launchctl")
                .args(["bootout", &format!("gui/{u}/io.rustmesh.hub")])
                .output();
            let _ = std::process::Command::new("launchctl")
                .args(["bootout", &format!("user/{u}/io.rustmesh.hub")])
                .output();
            let _ = std::process::Command::new("launchctl")
                .args(["enable", &format!("gui/{u}/io.rustmesh.hub")])
                .output();
            if std::process::Command::new("launchctl")
                .args(["bootstrap", &format!("gui/{u}"), &plist_str])
                .output()
                .is_ok_and(|o| o.status.success())
                || std::process::Command::new("launchctl")
                    .args(["bootstrap", &format!("user/{u}"), &plist_str])
                    .output()
                    .is_ok_and(|o| o.status.success())
            {
                bootstrapped = true;
            }
        }
        if !bootstrapped {
            let _ = std::process::Command::new("launchctl")
                .args(["unload", &plist_str])
                .output();
            let st = std::process::Command::new("launchctl")
                .args(["load", "-w", &plist_str])
                .output()
                .map_err(|e| format!("launchctl failed: {e}"))?;
            if !st.status.success() {
                return Err(String::from_utf8_lossy(&st.stderr).trim().to_string());
            }
        }
        Ok(probe_hub_boot_persistence())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_valid_windows_linux_and_macos_boot_persistence_specs() {
        let mut cfg = DaemonLaunchConfig::detect_explicit_defaults();
        cfg.cluster_id = "mesh&prod<01>".to_string();
        let tmp = std::env::temp_dir();
        let win_daemon = tmp.join("rustmesh-daemon.exe").display().to_string();
        let win_tray = tmp.join("rustmesh-tray.exe").display().to_string();
        let win_env = tmp.join("rustmesh-hub.env").display().to_string();
        let win_log = tmp.join("rustmesh-daemon.log").display().to_string();

        let win_ps = build_windows_hub_autostart_script(
            &win_daemon,
            Some(&win_tray),
            &win_env,
            &win_log,
            "127.0.0.1:11435",
        );
        assert!(win_ps.contains("--supervise-hidden"));
        assert!(win_ps.contains("-Priority 4"));
        assert!(win_ps.contains("http://127.0.0.1:11435/livez"));
        assert!(win_ps.contains("AtLogOn"));
        assert!(win_ps.contains("RepetitionInterval (New-TimeSpan -Minutes 1)"));
        assert!(win_ps.contains("RestartCount 999"));

        let linux_unit = build_linux_systemd_hub_unit("/usr/local/bin/rustmesh-daemon", "/opt/rustmesh/hub.env");
        assert!(linux_unit.contains("Restart=always"));
        assert!(linux_unit.contains("StartLimitIntervalSec=0"));
        assert!(linux_unit.contains("WantedBy=default.target"));
        assert!(linux_unit.contains("Environment=\"RUSTMESH_SUPERVISED=1\""));
        assert!(linux_unit.contains("Environment=\"PATH=%h/.local/bin:"));

        let mac_plist = build_macos_launchd_hub_plist(
            "/Applications/RustMesh & Co/rustmesh-daemon",
            "/tmp/hub<1>.log",
            &cfg,
        );
        assert!(mac_plist.contains("<key>RunAtLoad</key><true/>"));
        assert!(mac_plist.contains("<key>KeepAlive</key><true/>"));
        assert!(mac_plist.contains("<key>ThrottleInterval</key><integer>2</integer>"));
        assert!(mac_plist.contains("<key>RUSTMESH_SUPERVISED</key><string>1</string>"));
        assert!(mac_plist.contains("/.local/bin:"));
        assert!(mac_plist.contains("/.cargo/bin:"));
        assert!(mac_plist.contains("/opt/homebrew/bin:/usr/local/bin:"));
        assert!(mac_plist.contains("/Applications/Tailscale.app/Contents/MacOS:"));
        assert!(mac_plist.contains(":/usr/bin:/bin:/usr/sbin:/sbin"));
        assert!(mac_plist.contains("RustMesh &amp; Co"));
        assert!(mac_plist.contains("hub&lt;1&gt;.log"));
        assert!(mac_plist.contains("mesh&amp;prod&lt;01&gt;"));
    }
}
