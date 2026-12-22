//! Out-of-Band Endpoint Recovery Toolkit for RustMesh's Autonomous Fleet Operator.
//!
//! When an enrolled compute peer drops off encrypted QUIC (`>=45s`), the Hub cannot reach it
//! in-band. This module gives the Orbital Sentinel LLM Fixer a compiled, strictly allowlisted
//! set of pure-Rust out-of-band tools to inspect, wake, reconfigure with a fresh signed join
//! ticket, and rejoin the endpoint automatically:
//!
//! 1. `probe_reachability`: Concurrent async TCP checks (SSH 22, WinRM 5985, RDP 3389, SMB 445)
//! 2. `wake_on_lan`: Pure-Rust IEEE 802.3 UDP Magic Packet broadcast (`[0xFF; 6] + 16x MAC`)
//! 3. `tailscale_ping_and_route_refresh`: Re-establishes WireGuard direct route for `100.64.0.0/10`
//! 4. `ssh_reconfigure_and_rejoin`: Key-based non-interactive SSH pushes fresh signed join ticket
//!    and restarts `rustmesh-node` (Linux systemd, macOS launchd, or Windows Scheduled Task)
//! 5. `winrm_reconfigure_and_rejoin`: Hidden PowerShell Remoting pushes fresh signed join ticket
//!    and restarts `RustMesh-Node-AutoStart` on Windows peers
//!
//! Security boundary: Zero hardcoded credentials. Optional per-node SSH/WinRM/WOL profiles live
//! strictly in the operator's local runtime directory (`oob_recovery.json`), and the LLM can only
//! select a compiled tool name, never arbitrary shell text.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use rustmesh_net::{
    discover_local_ipv4_interfaces, is_tailscale_cgnat_ip,
    pick_matching_local_ipv4_with_interfaces, LocalIpv4Interface,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OobPeerProfile {
    pub node_id: String,
    #[serde(default)]
    pub host_ip: Option<String>,
    #[serde(default)]
    pub tailscale_ip: Option<String>,
    #[serde(default)]
    pub mac_address: Option<String>,
    #[serde(default)]
    pub ssh_user: Option<String>,
    #[serde(default)]
    pub ssh_key_path: Option<String>,
    #[serde(default = "default_ssh_port")]
    pub ssh_port: u16,
    #[serde(default)]
    pub winrm_user: Option<String>,
    #[serde(default = "default_winrm_port")]
    pub winrm_port: u16,
    /// Optional path to a local Windows DPAPI-encrypted Export-Clixml PSCredential file
    /// (never plaintext passwords; readable only by the current local OS user).
    #[serde(default)]
    pub winrm_cred_path: Option<String>,
    /// OS Credential Vault reference (`vault:<node_id>.ssh_key`) sealed via Windows DPAPI,
    /// macOS Keychain, or Linux Secret Service.
    #[serde(default)]
    pub ssh_key_vault_ref: Option<String>,
    /// OS Credential Vault reference (`vault:<node_id>.winrm_cred`) sealed via Windows DPAPI,
    /// macOS Keychain, or Linux Secret Service.
    #[serde(default)]
    pub winrm_cred_vault_ref: Option<String>,
    #[serde(default)]
    pub os_family: Option<String>,
    #[serde(default = "default_true")]
    pub allow_auto_rejoin: bool,
}

fn default_ssh_port() -> u16 {
    22
}

fn default_winrm_port() -> u16 {
    5985
}

fn default_true() -> bool {
    true
}

impl OobPeerProfile {
    pub fn redacted_json(&self) -> Value {
        let ssh_vaulted = self
            .ssh_key_vault_ref
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        let winrm_vaulted = self
            .winrm_cred_vault_ref
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        json!({
            "node_id": self.node_id,
            "host_ip": self.host_ip,
            "tailscale_ip": self.tailscale_ip,
            "mac_address": self.mac_address,
            "ssh_user": self.ssh_user,
            "ssh_key_configured": ssh_vaulted || self.ssh_key_path.as_deref().is_some_and(|s| !s.trim().is_empty()),
            "ssh_key_vault_sealed": ssh_vaulted,
            "ssh_port": self.ssh_port,
            "winrm_user": self.winrm_user,
            "winrm_port": self.winrm_port,
            "winrm_cred_configured": winrm_vaulted || self.winrm_cred_path.as_deref().is_some_and(|s| !s.trim().is_empty()),
            "winrm_cred_vault_sealed": winrm_vaulted,
            "secret_vault_backend": active_secret_vault_backend_name(),
            "os_family": self.os_family,
            "allow_auto_rejoin": self.allow_auto_rejoin,
        })
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OobRecoveryStore {
    #[serde(default)]
    pub profiles: BTreeMap<String, OobPeerProfile>,
}

impl OobRecoveryStore {
    pub fn config_path(runtime_dir: &Path) -> PathBuf {
        std::env::var("RUSTMESH_OOB_CONFIG")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| runtime_dir.join("oob_recovery.json"))
    }

    pub fn load(path: &Path) -> Self {
        let mut store = std::fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str::<Self>(&raw).ok())
            .unwrap_or_default();
        let vault_dir = default_oob_vault_dir(path);
        for prof in store.profiles.values_mut() {
            hydrate_profile_from_vault(&vault_dir, prof);
        }
        store
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
        let txt = serde_json::to_string_pretty(self)
            .map_err(|e| format!("serialize oob_recovery failed: {e}"))?;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = path.with_extension(format!("json.{}.{}.tmp", std::process::id(), nanos));
        #[cfg(unix)]
        {
            use std::io::Write as _;
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)
                .map_err(|e| format!("open oob_recovery temp failed: {e}"))?;
            f.write_all(txt.as_bytes())
                .map_err(|e| format!("write failed: {e}"))?;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        #[cfg(not(unix))]
        {
            std::fs::write(&tmp, txt).map_err(|e| format!("write failed: {e}"))?;
        }
        std::fs::rename(&tmp, path).map_err(|e| format!("rename failed: {e}"))?;
        Ok(())
    }

    pub fn find_for_peer(
        &self,
        node_id: &str,
        display_name: &str,
        last_known_ip: Option<&str>,
    ) -> Option<OobPeerProfile> {
        let ip_clean = last_known_ip.map(str::trim).filter(|s| !s.is_empty());
        self.profiles
            .get(node_id)
            .or_else(|| self.profiles.get(display_name))
            .or_else(|| {
                self.profiles.values().find(|p| {
                    p.node_id.eq_ignore_ascii_case(node_id)
                        || p.node_id.eq_ignore_ascii_case(display_name)
                        || ip_clean.is_some_and(|ip| {
                            p.host_ip.as_deref().map(str::trim) == Some(ip)
                                || p.tailscale_ip.as_deref().map(str::trim) == Some(ip)
                        })
                })
            })
            .cloned()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalNicFault {
    pub adapter_name: String,
    pub instance_id: String,
    pub problem_code: String,
    pub problem_desc: String,
    pub suggested_admin_cmd: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OobReachabilityReport {
    pub target_ip: Option<String>,
    pub ssh_22_open: bool,
    pub winrm_5985_open: bool,
    pub rdp_3389_open: bool,
    pub smb_445_open: bool,
    pub is_tailscale_ip: bool,
    pub wol_mac_available: bool,
    pub ssh_profile_ready: bool,
    pub winrm_profile_ready: bool,
    #[serde(default)]
    pub local_nic_fault: Option<LocalNicFault>,
    #[serde(default)]
    pub discovered_alternate_ip: Option<String>,
}

impl OobReachabilityReport {
    pub fn prompt_summary(&self) -> String {
        let ip = self.target_ip.as_deref().unwrap_or("unknown");
        let nic_note = match &self.local_nic_fault {
            Some(f) => format!(" local_nic_fault={}({})", f.adapter_name, f.problem_code),
            None => String::new(),
        };
        let alt_note = match &self.discovered_alternate_ip {
            Some(alt) => format!(" alternate_ip={alt}"),
            None => String::new(),
        };
        format!(
            "ip={ip} ssh_22={} winrm_5985={} rdp_3389={} smb_445={} tailscale={} wol_mac={} ssh_profile={} winrm_profile={}{nic_note}{alt_note}",
            if self.ssh_22_open { "OPEN" } else { "CLOSED" },
            if self.winrm_5985_open { "OPEN" } else { "CLOSED" },
            if self.rdp_3389_open { "OPEN" } else { "CLOSED" },
            if self.smb_445_open { "OPEN" } else { "CLOSED" },
            if self.is_tailscale_ip { "YES" } else { "NO" },
            if self.wol_mac_available { "YES" } else { "NO" },
            if self.ssh_profile_ready { "READY" } else { "UNCONFIGURED" },
            if self.winrm_profile_ready { "READY" } else { "UNCONFIGURED" },
        )
    }

    pub fn any_port_open(&self) -> bool {
        self.ssh_22_open || self.winrm_5985_open || self.rdp_3389_open || self.smb_445_open
    }

    /// Deterministically picks the highest-priority verified allowlisted out-of-band recovery
    /// tool when a peer drops off encrypted QUIC, respecting exhausted actions and local Hub NIC faults.
    #[cfg(test)]
    pub fn select_best_auto_recovery_action(&self) -> Option<&'static str> {
        self.select_best_auto_recovery_action_excluding(&[])
    }

    pub fn select_best_auto_recovery_action_excluding(
        &self,
        exhausted: &[String],
    ) -> Option<&'static str> {
        let is_ex = |name: &str| exhausted.iter().any(|e| e == name);
        if self.local_nic_fault.is_some() && !is_ex("reset_local_network_adapter") {
            Some("reset_local_network_adapter")
        } else if self.discovered_alternate_ip.is_some() && !is_ex("discover_peer_new_ip") {
            Some("discover_peer_new_ip")
        } else if self.ssh_22_open && self.ssh_profile_ready && !is_ex("ssh_reconfigure_and_rejoin")
        {
            Some("ssh_reconfigure_and_rejoin")
        } else if (self.winrm_5985_open || self.smb_445_open)
            && self.winrm_profile_ready
            && !is_ex("winrm_reconfigure_and_rejoin")
        {
            Some("winrm_reconfigure_and_rejoin")
        } else if self.is_tailscale_ip && !is_ex("tailscale_ping_and_route_refresh") {
            Some("tailscale_ping_and_route_refresh")
        } else if !self.any_port_open()
            && self.local_nic_fault.is_none()
            && self.wol_mac_available
            && !is_ex("wake_on_lan")
        {
            Some("wake_on_lan")
        } else {
            None
        }
    }
}

/// Inspects the local Hub's physical network adapters for driver crashes or hardware faults
/// (for example Windows PnP Code 3 `CM_PROB_OUT_OF_MEMORY` on Intel I226-V Ethernet, or Linux
/// physical Ethernet links stuck `DOWN`) so the fixer diagnoses local NIC faults instead of
/// blindly firing Wake-on-LAN out Wi-Fi.
pub fn probe_local_nic_health(target_ip: Option<&str>) -> Option<LocalNicFault> {
    #[cfg(target_os = "windows")]
    {
        let _ = target_ip;
        let ps = "$ErrorActionPreference='SilentlyContinue'; \
            $devs = @(Get-PnpDevice -Class Net | Where-Object { $_.Status -eq 'Error' -and $_.FriendlyName -notmatch 'Bluetooth|Apple Mobile|WAN Miniport|VMware|Virtual|Hyper-V|TAP|VPN|Tailscale|Wi-Fi Direct|Kernel Debug' }); \
            if ($devs.Count -gt 0) { \
                $d = $devs | Sort-Object { if ($_.FriendlyName -match 'Ethernet|GbE|ConnectX|Mellanox|Intel|Realtek|Killer|Aquanti|Marvell|Broadcom') { 0 } else { 1 } } | Select-Object -First 1; \
                $pc = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_ProblemCode').Data; \
                $ps2 = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_ProblemStatus').Data; \
                $hex = if ($ps2) { ('0x{0:X8}' -f [uint32]$ps2) } else { '' }; \
                [pscustomobject]@{ name=$d.FriendlyName; id=$d.InstanceId; code=(\"Code \" + $pc + \" \" + $hex).Trim(); desc=([string]$d.Problem + ': ' + [string]$d.ProblemDescription).Trim() } | ConvertTo-Json -Compress \
            }";
        let args = vec![
            "-NoProfile".into(),
            "-NonInteractive".into(),
            "-WindowStyle".into(),
            "Hidden".into(),
            "-Command".into(),
            ps.into(),
        ];
        if let Ok((true, raw)) = spawn_hidden_output_with_timeout("powershell.exe", &args, 12) {
            let trimmed = raw.trim();
            if trimmed.starts_with('{') {
                if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                    let name = v.get("name").and_then(Value::as_str).unwrap_or("Local NIC").to_string();
                    let id = v.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                    let code = v.get("code").and_then(Value::as_str).unwrap_or("Error").to_string();
                    let desc = v.get("desc").and_then(Value::as_str).unwrap_or("Adapter driver fault").to_string();
                    let cmd = if !id.is_empty() {
                        format!("pnputil /restart-device \"{id}\"")
                    } else {
                        "Restart-NetAdapter -Name 'Ethernet'".to_string()
                    };
                    if !name.is_empty() {
                        return Some(LocalNicFault {
                            adapter_name: name,
                            instance_id: id,
                            problem_code: code,
                            problem_desc: desc,
                            suggested_admin_cmd: cmd,
                        });
                    }
                }
            }
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let target_is_wan_ts = target_ip
            .and_then(|s| s.parse::<Ipv4Addr>().ok())
            .is_some_and(is_tailscale_cgnat_ip);
        if target_is_wan_ts {
            return None;
        }
        if let Ok(entries) = std::fs::read_dir("/sys/class/net") {
            let mut phys_up = 0usize;
            let mut first_down: Option<String> = None;
            for entry in entries.flatten() {
                let iface = entry.file_name().to_string_lossy().to_string();
                if iface == "lo"
                    || iface.starts_with("docker")
                    || iface.starts_with("br-")
                    || iface.starts_with("veth")
                    || iface.starts_with("tailscale")
                    || iface.starts_with("wg")
                    || iface.starts_with("virbr")
                {
                    continue;
                }
                let is_phys = iface.starts_with("en") || iface.starts_with("eth") || iface.starts_with("wl");
                if !is_phys {
                    continue;
                }
                let oper = std::fs::read_to_string(format!("/sys/class/net/{iface}/operstate"))
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                if oper == "up" {
                    phys_up += 1;
                } else if oper == "down" && first_down.is_none() {
                    first_down = Some(iface);
                }
            }
            // Only flag a local NIC fault when NO physical interface is up (prevents false
            // positives on dual-NIC or Ethernet+Wi-Fi Linux boxes with one unplugged port).
            if phys_up == 0 {
                if let Some(iface) = first_down {
                    return Some(LocalNicFault {
                        adapter_name: iface.clone(),
                        instance_id: iface.clone(),
                        problem_code: "operstate=down".into(),
                        problem_desc: format!("All physical network interfaces are DOWN (e.g. '{iface}')."),
                        suggested_admin_cmd: format!("sudo ip link set {iface} up"),
                    });
                }
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        let target_is_wan_ts = target_ip
            .and_then(|s| s.parse::<Ipv4Addr>().ok())
            .is_some_and(is_tailscale_cgnat_ip);
        if target_is_wan_ts {
            return None;
        }
        if let Ok((true, raw)) = spawn_hidden_output_with_timeout("ifconfig", &[], 5) {
            return parse_macos_ifconfig_nic_fault(&raw);
        }
        None
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = target_ip;
        None
    }
}

/// Parses `ifconfig` output on macOS across physical `en<digits>` interfaces and reports a
/// `LocalNicFault` only when zero physical interfaces are active/UP (preventing false positives
/// on dual-port Mac Studio or MacBook hosts with an unplugged secondary port).
#[cfg(any(target_os = "macos", test))]
pub(crate) fn parse_macos_ifconfig_nic_fault(raw: &str) -> Option<LocalNicFault> {
    let mut phys_up = 0usize;
    let mut first_down: Option<(String, String)> = None;

    let mut cur_iface: Option<String> = None;
    let mut cur_up = false;
    let mut cur_running = false;
    let mut cur_status: Option<String> = None;
    let mut cur_has_inet = false;

    let finalize = |iface: Option<String>,
                    has_up: bool,
                    has_running: bool,
                    status: Option<String>,
                    has_inet: bool,
                    phys_up_cnt: &mut usize,
                    first_down_slot: &mut Option<(String, String)>| {
        let Some(name) = iface else {
            return;
        };
        let status_l = status.as_deref().unwrap_or("");
        let is_active = has_up
            && (status_l == "active"
                || (status_l.is_empty() && (has_running || has_inet)));
        if is_active {
            *phys_up_cnt += 1;
        } else if first_down_slot.is_none()
            && (!has_up || status_l == "inactive" || status_l == "no carrier")
        {
            let code = if !has_up {
                "flags=down".to_string()
            } else {
                format!("status={}", status_l.replace(' ', "_"))
            };
            *first_down_slot = Some((name, code));
        }
    };

    for line in raw.lines() {
        let starts_new_block = !line.is_empty()
            && !line.starts_with(' ')
            && !line.starts_with('\t')
            && line.contains(':');
        if starts_new_block {
            finalize(
                cur_iface.take(),
                cur_up,
                cur_running,
                cur_status.take(),
                cur_has_inet,
                &mut phys_up,
                &mut first_down,
            );
            cur_up = false;
            cur_running = false;
            cur_has_inet = false;

            let Some((raw_name, rest)) = line.split_once(':') else {
                continue;
            };
            let iface = raw_name.trim();
            let is_phys_en = iface.starts_with("en")
                && !iface[2..].is_empty()
                && iface[2..].chars().all(|c| c.is_ascii_digit());
            if !is_phys_en {
                continue;
            }
            if let (Some(lt), Some(gt)) = (rest.find('<'), rest.find('>')) {
                if lt < gt {
                    for flag in rest[lt + 1..gt].split(',') {
                        match flag.trim() {
                            "UP" => cur_up = true,
                            "RUNNING" => cur_running = true,
                            _ => {}
                        }
                    }
                }
            }
            cur_iface = Some(iface.to_string());
        } else if cur_iface.is_some() {
            let trimmed = line.trim();
            if let Some(st) = trimmed.strip_prefix("status:") {
                cur_status = Some(st.trim().to_ascii_lowercase());
            } else if let Some(inet_rest) = trimmed.strip_prefix("inet ") {
                let addr_tok = inet_rest.split_whitespace().next().unwrap_or("");
                if !addr_tok.is_empty() && !addr_tok.starts_with("127.") {
                    cur_has_inet = true;
                }
            }
        }
    }

    finalize(
        cur_iface.take(),
        cur_up,
        cur_running,
        cur_status.take(),
        cur_has_inet,
        &mut phys_up,
        &mut first_down,
    );

    if phys_up == 0 {
        if let Some((iface, code)) = first_down {
            return Some(LocalNicFault {
                adapter_name: iface.clone(),
                instance_id: iface.clone(),
                problem_code: code,
                problem_desc: format!(
                    "All physical macOS network interfaces are DOWN or inactive (e.g. '{iface}')."
                ),
                suggested_admin_cmd: format!("sudo ifconfig {iface} up"),
            });
        }
    }
    None
}

/// Looks up a live online peer's L2 MAC address from the Hub's OS ARP/neighbor table
/// so Wake-on-LAN and DHCP IP-drift rediscovery work automatically with zero manual MAC config.
pub fn discover_peer_mac_by_ip(ip_str: &str) -> Option<String> {
    let parsed: Ipv4Addr = ip_str.trim().parse().ok()?;
    if parsed.is_loopback() || parsed.is_unspecified() || is_tailscale_cgnat_ip(parsed) {
        return None;
    }
    let ip_clean = parsed.to_string();
    #[cfg(target_os = "windows")]
    {
        let ps = format!(
            "$n = Get-NetNeighbor -AddressFamily IPv4 -IPAddress '{ip_clean}' -ErrorAction SilentlyContinue | \
             Where-Object {{ $_.LinkLayerAddress -and $_.LinkLayerAddress -notmatch '^(00[-:]?){{6}}$' -and $_.LinkLayerAddress -notmatch '^(FF[-:]?){{6}}$' }} | \
             Select-Object -First 1; \
             if ($n) {{ $n.LinkLayerAddress }}"
        );
        let args = vec![
            "-NoProfile".into(),
            "-NonInteractive".into(),
            "-WindowStyle".into(),
            "Hidden".into(),
            "-Command".into(),
            ps,
        ];
        if let Ok((true, raw)) = spawn_hidden_output_with_timeout("powershell.exe", &args, 5) {
            return normalize_mac_lower(raw.trim())
                .filter(|m| m != "00:00:00:00:00:00" && m != "ff:ff:ff:ff:ff:ff");
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(txt) = std::fs::read_to_string("/proc/net/arp") {
            for line in txt.lines().skip(1) {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() >= 4 && cols[0] == ip_clean {
                    if let Some(mac) = normalize_mac_lower(cols[3]) {
                        if mac != "00:00:00:00:00:00" {
                            return Some(mac);
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let args = vec!["-n".into(), ip_clean];
        if let Ok((true, raw)) = spawn_hidden_output_with_timeout("arp", &args, 5) {
            for tok in raw.split_whitespace() {
                if let Some(mac) = normalize_mac_lower(tok) {
                    if mac != "00:00:00:00:00:00" {
                        return Some(mac);
                    }
                }
            }
        }
        None
    }
}

pub(super) fn normalize_mac_lower(mac: &str) -> Option<String> {
    let bytes = parse_mac_bytes(mac)?;
    Some(format!(
        "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5]
    ))
}

/// Scans local OS neighbor/ARP caches for a peer's MAC address so DHCP/APIPA IP shifts
/// are discovered automatically instead of hammering a stale IP.
pub fn discover_peer_ip_by_mac(mac_str: &str, current_ip: Option<&str>) -> Option<String> {
    let target_mac = normalize_mac_lower(mac_str)?;
    let cur = current_ip.map(str::trim);

    #[cfg(target_os = "windows")]
    {
        let ps = "Get-NetNeighbor -AddressFamily IPv4 -ErrorAction SilentlyContinue | \
            Where-Object { $_.State -in @('Reachable','Stale','Delay','Probe') -and $_.LinkLayerAddress } | \
            ForEach-Object { ($_.IPAddress + '|' + $_.LinkLayerAddress) }";
        let args = vec![
            "-NoProfile".into(),
            "-NonInteractive".into(),
            "-WindowStyle".into(),
            "Hidden".into(),
            "-Command".into(),
            ps.into(),
        ];
        if let Ok((true, raw)) = spawn_hidden_output("powershell.exe", &args) {
            for line in raw.lines() {
                if let Some((ip_s, mac_s)) = line.trim().split_once('|') {
                    if normalize_mac_lower(mac_s).as_deref() == Some(target_mac.as_str()) {
                        let ip_clean = ip_s.trim();
                        if ip_clean.parse::<Ipv4Addr>().is_ok() && Some(ip_clean) != cur {
                            return Some(ip_clean.to_string());
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = std::fs::read_to_string("/proc/net/arp") {
            for line in raw.lines().skip(1) {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() >= 4
                    && normalize_mac_lower(cols[3]).as_deref() == Some(target_mac.as_str())
                {
                    let ip_clean = cols[0].trim();
                    if ip_clean.parse::<Ipv4Addr>().is_ok() && Some(ip_clean) != cur {
                        return Some(ip_clean.to_string());
                    }
                }
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok((true, raw)) = spawn_hidden_output("arp", &["-an".into()]) {
            for line in raw.lines() {
                if let (Some(l), Some(r)) = (line.find('('), line.find(')')) {
                    let ip_clean = &line[l + 1..r];
                    if let Some(at_pos) = line.find(" at ") {
                        let rest = &line[at_pos + 4..];
                        let mac_tok = rest.split_whitespace().next().unwrap_or("");
                        if normalize_mac_lower(mac_tok).as_deref() == Some(target_mac.as_str())
                            && ip_clean.parse::<Ipv4Addr>().is_ok()
                            && Some(ip_clean) != cur
                        {
                            return Some(ip_clean.to_string());
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = (target_mac, cur);
        None
    }
}

/// Chooses local IPv4 source candidates for TCP reachability probing so OOB recon works reliably
/// both on standard non-VPN home/office networks AND on multi-homed hosts running commercial VPNs
/// (ProtonVPN, WireGuard, Mullvad, OpenVPN) or VM switches (VMware, Hyper-V, Docker).
/// Always includes `None` (OS default routing table) as a fallback for cross-VLAN and WAN routes.
pub fn select_oob_tcp_source_candidates(
    target: IpAddr,
    interfaces: &[LocalIpv4Interface],
) -> Vec<Option<Ipv4Addr>> {
    let mut cands: Vec<Option<Ipv4Addr>> = Vec::new();
    if let IpAddr::V4(v4) = target {
        if !v4.is_loopback() && (v4.is_link_local() || is_tailscale_cgnat_ip(v4) || v4.is_private()) {
            if let Some(best) = pick_matching_local_ipv4_with_interfaces(v4, interfaces) {
                cands.push(Some(best));
            }
            if v4.is_link_local() {
                for iface in interfaces {
                    if !iface.is_virtual_or_vpn
                        && iface.ip.is_link_local()
                        && !cands.contains(&Some(iface.ip))
                    {
                        cands.push(Some(iface.ip));
                    }
                }
            }
        }
    }
    cands.push(None);
    cands
}

async fn tcp_connect_once(addr: SocketAddr, src_v4: Option<Ipv4Addr>) -> bool {
    match (addr, src_v4) {
        (SocketAddr::V4(_), Some(local_ip)) => {
            let Ok(sock) = tokio::net::TcpSocket::new_v4() else {
                return false;
            };
            if sock.bind(SocketAddr::from((local_ip, 0))).is_err() {
                return false;
            }
            sock.connect(addr).await.is_ok()
        }
        _ => tokio::net::TcpStream::connect(addr).await.is_ok(),
    }
}

pub(super) async fn tcp_port_open(ip: IpAddr, port: u16, interfaces: &[LocalIpv4Interface]) -> bool {
    let addr = SocketAddr::new(ip, port);
    let cands = select_oob_tcp_source_candidates(ip, interfaces);
    if cands.len() == 1 {
        return tokio::time::timeout(
            Duration::from_millis(1200),
            tcp_connect_once(addr, cands[0]),
        )
        .await
        .unwrap_or(false);
    }
    let mut set = tokio::task::JoinSet::new();
    for src in cands {
        set.spawn(async move { tcp_connect_once(addr, src).await });
    }
    let result = tokio::time::timeout(Duration::from_millis(1200), async {
        while let Some(res) = set.join_next().await {
            if matches!(res, Ok(true)) {
                return true;
            }
        }
        false
    })
    .await
    .unwrap_or(false);
    set.abort_all();
    result
}

pub fn extract_ip_from_remote_addr(remote_addr: &str) -> Option<String> {
    if let Ok(sa) = remote_addr.trim().parse::<SocketAddr>() {
        return Some(sa.ip().to_string());
    }
    if let Ok(ip) = remote_addr.trim().parse::<IpAddr>() {
        return Some(ip.to_string());
    }
    None
}

pub async fn probe_peer_reachability(
    last_known_ip: Option<&str>,
    last_known_mac: Option<&str>,
    profile: Option<&OobPeerProfile>,
) -> OobReachabilityReport {
    fn non_empty(opt: Option<&str>) -> Option<&str> {
        opt.map(str::trim).filter(|s| !s.is_empty())
    }
    // Prefer the most recently observed / ARP-discovered live IP over a potentially stale
    // static `profile.host_ip` so DHCP/APIPA IP shifts are followed immediately!
    let target_ip_str = non_empty(last_known_ip)
        .or_else(|| {
            profile.and_then(|p| {
                non_empty(p.host_ip.as_deref()).or_else(|| non_empty(p.tailscale_ip.as_deref()))
            })
        })
        .map(str::to_string);

    let ssh_port = profile.map(|p| p.ssh_port).unwrap_or(22);
    let winrm_port = profile.map(|p| p.winrm_port).unwrap_or(5985);
    let mac_avail = profile
        .and_then(|p| non_empty(p.mac_address.as_deref()))
        .or_else(|| non_empty(last_known_mac))
        .and_then(parse_mac_bytes)
        .is_some();
    let ssh_ready = profile.is_some_and(|p| {
        p.allow_auto_rejoin && p.ssh_user.as_deref().is_some_and(|u| !u.trim().is_empty())
    });
    let winrm_ready = cfg!(target_os = "windows")
        && profile.is_some_and(|p| {
            p.allow_auto_rejoin
                && (p
                    .winrm_cred_path
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty() && Path::new(s).exists())
                    || p.winrm_user
                        .as_deref()
                        .is_some_and(|u| !u.trim().is_empty()))
        });

    let parsed_ip = target_ip_str
        .as_deref()
        .and_then(|s| s.parse::<IpAddr>().ok());
    let is_ts = match parsed_ip {
        Some(IpAddr::V4(v4)) => is_tailscale_cgnat_ip(v4),
        _ => false,
    };

    if let Some(ip) = parsed_ip {
        let local_ifaces = tokio::task::spawn_blocking(discover_local_ipv4_interfaces)
            .await
            .unwrap_or_default();
        let (ssh_open, winrm_open, rdp_open, smb_open) = tokio::join!(
            tcp_port_open(ip, ssh_port, &local_ifaces),
            tcp_port_open(ip, winrm_port, &local_ifaces),
            tcp_port_open(ip, 3389, &local_ifaces),
            tcp_port_open(ip, 445, &local_ifaces),
        );
        let any_open = ssh_open || winrm_open || rdp_open || smb_open;
        let mac_for_lookup = profile
            .and_then(|p| non_empty(p.mac_address.as_deref()))
            .or_else(|| non_empty(last_known_mac))
            .map(str::to_string);
        let target_clone = target_ip_str.clone();
        let (local_nic_fault, discovered_alternate_ip) = if !any_open {
            tokio::task::spawn_blocking(move || {
                let nic_fault = probe_local_nic_health(target_clone.as_deref());
                let alt_ip = mac_for_lookup
                    .as_deref()
                    .and_then(|m| discover_peer_ip_by_mac(m, target_clone.as_deref()));
                (nic_fault, alt_ip)
            })
            .await
            .unwrap_or((None, None))
        } else {
            (None, None)
        };
        OobReachabilityReport {
            target_ip: target_ip_str,
            ssh_22_open: ssh_open,
            winrm_5985_open: winrm_open,
            rdp_3389_open: rdp_open,
            smb_445_open: smb_open,
            is_tailscale_ip: is_ts,
            wol_mac_available: mac_avail,
            ssh_profile_ready: ssh_ready,
            winrm_profile_ready: winrm_ready,
            local_nic_fault,
            discovered_alternate_ip,
        }
    } else {
        OobReachabilityReport {
            target_ip: target_ip_str,
            ssh_22_open: false,
            winrm_5985_open: false,
            rdp_3389_open: false,
            smb_445_open: false,
            is_tailscale_ip: false,
            wol_mac_available: mac_avail,
            ssh_profile_ready: ssh_ready,
            winrm_profile_ready: winrm_ready,
            local_nic_fault: None,
            discovered_alternate_ip: None,
        }
    }
}


mod exec_and_bootstrap;
mod remote_bootstrap;
mod secret_vault;
mod wol_and_proc;
pub use exec_and_bootstrap::*;
pub use remote_bootstrap::*;
pub use secret_vault::*;
pub use wol_and_proc::*;
