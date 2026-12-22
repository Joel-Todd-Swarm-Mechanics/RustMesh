//! Cross-OS keep-awake guards, NIC/PCIe power hardening, NVIDIA transient power capping,
//! and local disk free-space telemetry.

use std::path::Path;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::process::{Command, Stdio};

use crate::probe::run_windowless_capture;

pub(crate) struct OsKeepAwakeGuard {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    child: Option<std::process::Child>,
}

impl Drop for OsKeepAwakeGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        {
            #[link(name = "kernel32")]
            extern "system" {
                fn SetThreadExecutionState(es_flags: u32) -> u32;
            }
            // ES_CONTINUOUS alone releases the sleep block cleanly when the agent exits.
            unsafe {
                let _ = SetThreadExecutionState(0x8000_0000);
            }
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            if let Some(mut c) = self.child.take() {
                rustmesh_hw::terminate_child_process_group(&mut c);
            }
        }
    }
}

/// Asserts an OS-level kernel keep-awake reservation (requires zero Admin privileges on Windows/macOS
/// and uses rootless `systemd-inhibit` process-group guard on Linux when present) so active GPU
/// compute nodes never enter idle sleep or Modern Standby mid-session.
pub(crate) fn start_os_keep_awake_guard() -> OsKeepAwakeGuard {
    keep_system_awake_tick();
    #[cfg(target_os = "macos")]
    {
        let pid = std::process::id().to_string();
        let mut cmd = Command::new("caffeinate");
        cmd.args(["-i", "-s", "-w", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        rustmesh_hw::configure_zero_orphan_child_command(&mut cmd);
        let child = cmd.spawn().ok();
        OsKeepAwakeGuard { child }
    }
    #[cfg(target_os = "linux")]
    {
        let child = if crate::probe::binary_available("systemd-inhibit") {
            let mut cmd = Command::new("systemd-inhibit");
            cmd.args([
                "--what=idle:sleep",
                "--who=RustMesh",
                "--why=Active GPU compute node",
                "sleep",
                "infinity",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
            rustmesh_hw::configure_zero_orphan_child_command(&mut cmd);
            cmd.spawn().ok()
        } else {
            None
        };
        OsKeepAwakeGuard { child }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        OsKeepAwakeGuard {}
    }
}

pub(crate) fn keep_system_awake_tick() {
    #[cfg(target_os = "windows")]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn SetThreadExecutionState(es_flags: u32) -> u32;
        }
        // ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000001) | ES_AWAYMODE_REQUIRED (0x00000040)
        unsafe {
            let _ = SetThreadExecutionState(0x8000_0000 | 0x0000_0001 | 0x0000_0040);
        }
    }
}

/// Safely and idempotently enforces zero-sleep AC power, PCIe ASPM off, and NIC power-save off
/// on compute nodes without altering any OS network routes or IP configuration.
/// Builds the cross-vendor Windows physical NIC & power-crash hardening script
/// (disables Intel/Realtek/Marvell EEE, Idle Power Down, Ultra Low Power, Green Ethernet,
/// Power Saving Mode, Gigabit Lite; enables Wake-on-Magic-Packet; sets non-destructive
/// private-range WinRM TrustedHosts when WinRM is active; checks Event 41 / nvlddmkm / WHEA).
#[cfg(any(target_os = "windows", test))]
pub(crate) fn windows_nic_and_stability_hardening_script() -> &'static str {
    "Get-NetAdapter -Physical -ErrorAction SilentlyContinue | Where-Object { $_.Status -eq 'Up' } | ForEach-Object { Disable-NetAdapterPowerManagement -Name $_.Name -NoRestart -ErrorAction SilentlyContinue | Out-Null; foreach ($prop in @('*Energy*Efficient*Ethernet*','*Idle Power Down*','*Ultra Low Power*','*Green Ethernet*','*Power Saving Mode*','*Gigabit Lite*')) { Set-NetAdapterAdvancedProperty -Name $_.Name -DisplayName $prop -DisplayValue 'Disabled' -NoRestart -ErrorAction SilentlyContinue | Out-Null }; Set-NetAdapterAdvancedProperty -Name $_.Name -DisplayName '*Wake on Magic Packet*' -DisplayValue 'Enabled' -NoRestart -ErrorAction SilentlyContinue | Out-Null }; try { $wsvc = Get-Service WinRM -ErrorAction SilentlyContinue; if ($wsvc -and $wsvc.Status -eq 'Running') { $cur = (Get-Item WSMan:\\localhost\\Client\\TrustedHosts -ErrorAction SilentlyContinue).Value; $want = @('192.168.*','10.*','172.16.*','169.254.*'); $parts = @(); if ($cur) { $parts = @($cur -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ -and $_ -ne '100.*' }) }; if ($parts -notcontains '*') { $changed = $false; foreach ($w in $want) { if ($parts -notcontains $w) { $parts += $w; $changed = $true } }; if ($changed) { Set-Item WSMan:\\localhost\\Client\\TrustedHosts -Value ($parts -join ',') -Force -ErrorAction SilentlyContinue } } } } catch {}; try { $au = 'HKLM:\\SOFTWARE\\Policies\\Microsoft\\Windows\\WindowsUpdate\\AU'; if (-not (Test-Path $au)) { New-Item -Path $au -Force | Out-Null }; Set-ItemProperty -Path $au -Name NoAutoRebootWithLoggedOnUsers -Value 1 -Type DWord -ErrorAction SilentlyContinue; Set-ItemProperty -Path $au -Name AUOptions -Value 3 -Type DWord -ErrorAction SilentlyContinue } catch {}; $out = @(); $e41 = Get-WinEvent -FilterHashtable @{LogName='System'; Id=41; StartTime=(Get-Date).AddDays(-7)} -MaxEvents 3 -ErrorAction SilentlyContinue; if ($e41) { $cnt41 = @($e41).Count; $first = @($e41)[0]; $xml = [xml]$first.ToXml(); $bc = ($xml.Event.EventData.Data | Where-Object { $_.Name -eq 'BugcheckCode' }).'#text'; $cause = if ($bc -eq '0' -or -not $bc) { 'PSU_OCP_OR_POWER_LOSS(Bugcheck=0)' } else { 'WINDOWS_BSOD(0x' + ('{0:X}' -f [int64]$bc) + ')' }; $out += ('event41=' + $cause + '@count' + $cnt41 + '@' + $first.TimeCreated.ToString('MM-dd_HH:mm')) }; $tdr = Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'; Level=2,3; StartTime=(Get-Date).AddDays(-7)} -MaxEvents 2 -ErrorAction SilentlyContinue; if ($tdr) { $out += ('nvlddmkm_err=' + @($tdr).Count + '@' + @($tdr)[0].TimeCreated.ToString('MM-dd_HH:mm')) }; $whea = Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-WHEA-Logger'; StartTime=(Get-Date).AddDays(-7)} -MaxEvents 2 -ErrorAction SilentlyContinue; if ($whea) { $out += ('whea_err=' + @($whea).Count + '@' + @($whea)[0].TimeCreated.ToString('MM-dd_HH:mm')) }; $bsod = Get-WinEvent -FilterHashtable @{LogName='System'; Id=1001; StartTime=(Get-Date).AddDays(-7)} -MaxEvents 1 -ErrorAction SilentlyContinue; if ($bsod) { $out += ('bugcheck1001=' + $bsod.TimeCreated.ToString('MM-dd_HH:mm')) }; Write-Output ($out -join ' ; ')"
}

/// Extracts the active Linux PCIe ASPM policy from `/sys/module/pcie_aspm/parameters/policy`
/// (e.g. `"default [performance] powersave powersupersave"` -> `"performance"`).
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_linux_pcie_aspm_policy(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "unavailable".to_string();
    }
    if let Some(start) = trimmed.find('[') {
        if let Some(end_rel) = trimmed[start + 1..].find(']') {
            let active = trimmed[start + 1..start + 1 + end_rel].trim();
            if !active.is_empty() {
                return active.to_string();
            }
        }
    }
    trimmed.to_string()
}

#[cfg(any(target_os = "macos", test))]
pub(crate) const MACOS_HEADLESS_PMSET_ARGS: &[&str] = &[
    "-a",
    "sleep",
    "0",
    "displaysleep",
    "0",
    "disksleep",
    "0",
    "standby",
    "0",
    "autopoweroff",
    "0",
    "powernap",
    "0",
    "tcpkeepalive",
    "1",
    "womp",
    "1",
    "autorestart",
    "1",
];

pub(crate) fn enforce_node_power_and_nic_hygiene() -> String {
    apply_endpoint_hardening(false)
}

pub(crate) fn apply_endpoint_hardening(check_only: bool) -> String {
    if !check_only {
        keep_system_awake_tick();
    }
    #[cfg(target_os = "windows")]
    {
        if check_only {
            let scheme = run_windowless_capture("powercfg", &["/getactivescheme"])
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| "unknown".to_string());
            return format!("Endpoint hardening check (read-only): active_power_scheme=[{scheme}]");
        }
        let mut applied = Vec::new();
        let power_cmds: &[&[&str]] = &[
            &["/setactive", "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"],
            &["/change", "standby-timeout-ac", "0"],
            &["/change", "hibernate-timeout-ac", "0"],
            &["/change", "disk-timeout-ac", "0"],
            &["/setacvalueindex", "SCHEME_CURRENT", "SUB_PCIEXPRESS", "ASPM", "0"],
            &[
                "/setacvalueindex",
                "SCHEME_CURRENT",
                "2a737441-1930-4402-8d77-b2bebba308a3",
                "48e6b7a6-50f5-4782-a5d4-53bb8f07e226",
                "0",
            ],
            &["/setactive", "SCHEME_CURRENT"],
        ];
        let mut ok_count = 0usize;
        for args in power_cmds {
            if run_windowless_capture("powercfg", args).is_some() {
                ok_count += 1;
            }
        }
        if ok_count > 0 {
            applied.push(format!("powercfg_ac_zero_sleep({ok_count}/{})", power_cmds.len()));
        }
        let nic_ps = windows_nic_and_stability_hardening_script();
        let mut saw_power_loss_e41 = false;
        if let Some(out) = run_windowless_capture("powershell", &["-NoProfile", "-Command", nic_ps]) {
            let trimmed = out.trim();
            applied.push("nic_eee_idle_power_down_wol_and_wu_checked".to_string());
            if trimmed.contains("PSU_OCP_OR_POWER_LOSS") {
                saw_power_loss_e41 = true;
            }
            if !trimmed.is_empty() {
                applied.push(format!("crash_forensics=[{trimmed}]"));
            }
        }
        if let Some(pl_note) = apply_nvidia_transient_power_stability_cap(saw_power_loss_e41) {
            applied.push(pl_note);
        }
        applied.push("kernel_keep_awake=ACTIVE".to_string());
        format!("Anti-sleep & NIC stability enforced: {}", applied.join(", "))
    }
    #[cfg(target_os = "linux")]
    {
        let mut notes = Vec::new();
        if check_only {
            notes.push("mode=check_only".to_string());
        } else {
            notes.push("kernel_keep_awake=ACTIVE".to_string());
        }
        let aspm_policy = std::fs::read_to_string("/sys/module/pcie_aspm/parameters/policy")
            .ok()
            .map(|s| parse_linux_pcie_aspm_policy(&s))
            .unwrap_or_else(|| "unavailable".to_string());
        notes.push(format!("pcie_aspm_policy={aspm_policy}"));

        let persistenced_running = run_windowless_capture(
            "systemctl",
            &["is-active", "nvidia-persistenced"],
        )
        .is_some_and(|s| s.trim() == "active")
            || Path::new("/var/run/nvidia-persistenced/socket").exists()
            || Path::new("/run/nvidia-persistenced/socket").exists()
            || run_windowless_capture("pgrep", &["-x", "nvidia-persistenced"])
                .is_some_and(|s| !s.trim().is_empty());
        let has_nvidia_dev =
            Path::new("/proc/driver/nvidia").exists() || Path::new("/dev/nvidiactl").exists();
        let persist_label = if persistenced_running {
            "active"
        } else if has_nvidia_dev {
            "inactive"
        } else {
            "not_applicable"
        };
        notes.push(format!("nvidia_persistenced={persist_label}"));

        if !check_only {
            // Dynamically disable EEE / Wi-Fi power-save on physical Linux NICs when permitted (never fails non-root)
            let mut eee_disabled = 0usize;
            let mut wifi_ps_disabled = 0usize;
            if let Ok(entries) = std::fs::read_dir("/sys/class/net") {
                for ent in entries.flatten() {
                    let name = ent.file_name().to_string_lossy().to_string();
                    if name == "lo"
                        || name.starts_with("docker")
                        || name.starts_with("veth")
                        || name.starts_with("br-")
                        || name.starts_with("virbr")
                        || name.starts_with("tailscale")
                        || name.starts_with("wg")
                    {
                        continue;
                    }
                    if !ent.path().join("device").exists() {
                        continue;
                    }
                    if run_windowless_capture("ethtool", &["--set-eee", &name, "eee", "off"])
                        .is_some()
                    {
                        eee_disabled += 1;
                    }
                    if ent.path().join("wireless").exists()
                        && run_windowless_capture(
                            "iw",
                            &["dev", &name, "set", "power_save", "off"],
                        )
                        .is_some()
                    {
                        wifi_ps_disabled += 1;
                    }
                }
            }
            if eee_disabled > 0 {
                notes.push(format!("linux_ethtool_eee_off={eee_disabled}"));
            }
            if wifi_ps_disabled > 0 {
                notes.push(format!("linux_wifi_power_save_off={wifi_ps_disabled}"));
            }
            if let Some(pl_note) = apply_nvidia_transient_power_stability_cap(false) {
                notes.push(pl_note);
            }
            format!("Anti-sleep & NIC stability enforced: {}", notes.join(", "))
        } else {
            format!("Endpoint hardening check (read-only): {}", notes.join(", "))
        }
    }
    #[cfg(target_os = "macos")]
    {
        if check_only {
            let pmset = run_windowless_capture("pmset", &["-g"])
                .map(|s| s.lines().map(str::trim).collect::<Vec<_>>().join(" "))
                .unwrap_or_else(|| "unavailable".to_string());
            return format!("Endpoint hardening check (read-only): pmset=[{pmset}]");
        }
        let mut notes = vec!["kernel_keep_awake=ACTIVE".to_string()];
        let pmset_applied = Command::new("pmset")
            .args(MACOS_HEADLESS_PMSET_ARGS)
            .output()
            .is_ok_and(|out| out.status.success());
        if pmset_applied {
            notes.push("macos_pmset_headless_zero_sleep=APPLIED".to_string());
        } else {
            notes.push("macos_pmset_headless_zero_sleep=NEEDS_SUDO".to_string());
        }
        format!("Anti-sleep & NIC stability enforced: {}", notes.join(", "))
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        if check_only {
            "Endpoint hardening check (read-only): generic_os".to_string()
        } else {
            "Anti-sleep enforced: kernel_keep_awake=ACTIVE".to_string()
        }
    }
}

/// Computes a safe transient-spike stability power cap (80% of default TDP, clamped >= min_limit)
/// for high-transient >=320 W desktop GPUs (e.g., 350 W RTX 3090 -> 280 W) to stop PSU OCP trips
/// while retaining ~97% memory-bandwidth-bound LLM decode speed.
pub(crate) fn compute_transient_stability_power_cap_w(
    default_limit_w: f64,
    min_limit_w: f64,
    explicit_override_w: Option<u32>,
    event41_power_loss_detected: bool,
) -> Option<u32> {
    if let Some(ov) = explicit_override_w {
        let clamped = (ov as f64).clamp(min_limit_w.max(100.0), default_limit_w.max(100.0));
        return Some(clamped.round() as u32);
    }
    if event41_power_loss_detected && default_limit_w >= 320.0 {
        let target = (default_limit_w * 0.80).max(min_limit_w.max(100.0));
        return Some(target.round() as u32);
    }
    None
}

/// Inspects NVIDIA GPU power limits + headless display status and applies a device-scoped
/// (`-i <uuid>`) safe stability power cap when either `RUSTMESH_GPU_POWER_LIMIT_W` is configured
/// OR `Event 41 (Bugcheck=0)` hard power reboots were detected on a >=320 W GPU.
pub(crate) fn apply_nvidia_transient_power_stability_cap(event41_power_loss_hint: bool) -> Option<String> {
    let q = run_windowless_capture(
        "nvidia-smi",
        &[
            "--query-gpu=uuid,name,power.limit,power.default_limit,power.min_limit,temperature.gpu,display_active,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ],
    )?;
    let target_uuid_env = std::env::var("RUSTMESH_GPU_UUID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let line = q
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .find(|l| match target_uuid_env.as_deref() {
            Some(u) => l.starts_with(u),
            None => true,
        })?;
    let cols: Vec<&str> = line.split(',').map(str::trim).collect();
    if cols.len() < 7 {
        return None;
    }
    let gpu_uuid = cols[0];
    let cur_w = cols[2].parse::<f64>().ok()?;
    let def_w = cols[3].parse::<f64>().unwrap_or(cur_w);
    let min_w = cols[4].parse::<f64>().unwrap_or(100.0);
    let temp_c = cols[5];
    let display_active = cols[6];
    let throttle = cols.get(7).copied().unwrap_or("n/a");

    let explicit_w = std::env::var("RUSTMESH_GPU_POWER_LIMIT_W")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok());
    let auto_e41_cap_enabled = std::env::var("RUSTMESH_AUTO_EVENT41_POWER_CAP").as_deref() == Ok("1");
    let has_e41 = auto_e41_cap_enabled && event41_power_loss_hint;

    let mut summary = format!(
        "gpu_uuid={gpu_uuid} gpu_power={cur_w:.0}W/{def_w:.0}W(min={min_w:.0}W) temp={temp_c}C display={display_active} throttle={throttle}"
    );
    if let Some(target_w) = compute_transient_stability_power_cap_w(def_w, min_w, explicit_w, has_e41) {
        if (cur_w - target_w as f64).abs() > 3.0 {
            let pl_arg = target_w.to_string();
            // Device-scoped `-i <uuid>` so multi-GPU hosts never alter unrelated cards (H4 fix).
            if run_windowless_capture("nvidia-smi", &["-i", gpu_uuid, "-pl", &pl_arg]).is_some() {
                summary = format!(
                    "gpu_uuid={gpu_uuid} gpu_power_cap_applied={cur_w:.0}W->{target_w}W(default={def_w:.0}W) temp={temp_c}C display={display_active}"
                );
            } else {
                summary.push_str(&format!(" (power_cap_{target_w}W_needs_admin)"));
            }
        } else {
            summary.push_str(&format!(" (stability_cap={target_w}W_active)"));
        }
    }
    Some(summary)
}

pub(crate) fn probe_disk_free_gb(dir: &Path) -> f64 {
    let abs_input = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(dir))
            .unwrap_or_else(|_| dir.to_path_buf())
    };
    let mut existing = abs_input.as_path();
    while !existing.exists() {
        if let Some(parent) = existing.parent() {
            existing = parent;
        } else {
            break;
        }
    }
    let target = std::fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    let raw_str = target.to_string_lossy();
    let clean_target = Path::new(raw_str.strip_prefix(r"\\?\").unwrap_or(&raw_str));
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let mut best_depth = 0usize;
    let mut best_gb = 0.0f64;
    for d in disks.list() {
        let mp = d.mount_point();
        let matches = if cfg!(windows) {
            let t_low = clean_target.to_string_lossy().to_ascii_lowercase();
            let m_low = mp.to_string_lossy().to_ascii_lowercase();
            Path::new(&t_low).starts_with(Path::new(&m_low))
        } else {
            clean_target.starts_with(mp)
        };
        if matches {
            let depth = mp.components().count().max(1);
            let avail_gb = d.available_space() as f64 / (1024.0 * 1024.0 * 1024.0);
            if depth > best_depth || (depth == best_depth && avail_gb > best_gb) {
                best_depth = depth;
                best_gb = avail_gb;
            }
        }
    }
    #[cfg(unix)]
    if best_gb <= 0.01 {
        // Fallback for macOS APFS firmlinks (user home directories -> `/System/Volumes/Data`) or virtual filesystems
        let probe_path = if target.exists() { target.as_path() } else { Path::new("/") };
        if let Ok(out) = std::process::Command::new("df")
            .args(["-kP"])
            .arg(probe_path)
            .output()
        {
            if out.status.success() {
                if let Some(line) = String::from_utf8_lossy(&out.stdout).lines().nth(1) {
                    let cols: Vec<&str> = line.split_whitespace().collect();
                    if let Some(avail_kib) = cols.get(3).and_then(|s| s.parse::<u64>().ok()) {
                        best_gb = (avail_kib as f64) / (1024.0 * 1024.0);
                    }
                }
            }
        }
    }
    best_gb
}

