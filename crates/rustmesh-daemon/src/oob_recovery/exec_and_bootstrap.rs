//! Out-of-band recovery tool execution (SSH/WinRM/SMB/WoL/Tailscale) and 1-click cross-OS bootstrap.

use std::path::Path;
use super::*;

/// Structured outcome returned by out-of-band recovery tools so the Fleet Operator
/// distinguishes fire-and-forget dispatches (like Wake-on-LAN) from verified remote
/// restarts and permanent OS/elevation blockers (never looping 468x on fake successes!).
#[derive(Debug, Clone)]
pub struct OobExecOutcome {
    pub dispatched_ok: bool,
    pub verified_by_remote_ack: bool,
    pub permanent_blocker: bool,
    pub detail: String,
    pub suggested_admin_cmd: Option<String>,
    pub discovered_ip: Option<String>,
}

/// Full structured out-of-band recovery executor supporting local NIC fault reset,
/// MAC-to-IP rediscovery, WinRM + SMB/schtasks 3-tier Windows recovery, SSH, Tailscale, and WOL.
#[allow(clippy::too_many_arguments)]
pub async fn execute_oob_recovery_tool_detailed(
    action: &str,
    os_family: &str,
    last_known_ip: Option<&str>,
    last_known_mac: Option<&str>,
    profile: Option<&OobPeerProfile>,
    fresh_ticket_file: &str,
    known_recon: Option<&OobReachabilityReport>,
) -> OobExecOutcome {
    let target_ip = known_recon
        .and_then(|r| r.target_ip.as_deref())
        .or(last_known_ip)
        .or_else(|| {
            profile.and_then(|p| p.host_ip.as_deref().or(p.tailscale_ip.as_deref()))
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    match action {
        "reset_local_network_adapter" => {
            let fault = if let Some(f) = known_recon.and_then(|r| r.local_nic_fault.clone()) {
                Some(f)
            } else {
                let tip = target_ip.clone();
                tokio::task::spawn_blocking(move || probe_local_nic_health(tip.as_deref()))
                    .await
                    .ok()
                    .flatten()
            };
            let Some(f) = fault else {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: "No faulted local Hub network adapter detected on live re-check.".into(),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            };

            #[cfg(target_os = "windows")]
            {
                let id_clean = f
                    .instance_id
                    .chars()
                    .filter(|c| !matches!(c, '"' | '\'' | '$' | '`' | ';' | '|' | '&' | '\n' | '\r'))
                    .collect::<String>();
                let name_clean = f
                    .adapter_name
                    .chars()
                    .filter(|c| !matches!(c, '"' | '\'' | '$' | '`' | ';' | '|' | '&' | '\n' | '\r'))
                    .collect::<String>();
                let ps = format!(
                    "$ErrorActionPreference='Stop'; \
                     $isAdm=([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator); \
                     if (-not $isAdm) {{ Write-Output 'ELEVATION_REQUIRED'; exit 5 }}; \
                     if ('{id_clean}') {{ pnputil /restart-device \"{id_clean}\" | Out-Null }}; \
                     Restart-NetAdapter -Name '{name_clean}' -ErrorAction SilentlyContinue; \
                     Write-Output 'RUSTMESH_LOCAL_NIC_RESTARTED'"
                );
                let args = vec![
                    "-NoProfile".into(),
                    "-NonInteractive".into(),
                    "-WindowStyle".into(),
                    "Hidden".into(),
                    "-Command".into(),
                    ps,
                ];
                match tokio::task::spawn_blocking(move || spawn_hidden_output("powershell.exe", &args)).await {
                    Ok(Ok((true, out))) if out.contains("RUSTMESH_LOCAL_NIC_RESTARTED") => OobExecOutcome {
                        dispatched_ok: true,
                        verified_by_remote_ack: false,
                        permanent_blocker: false,
                        detail: format!(
                            "Restarted faulted local Hub NIC '{}' ({}) successfully.",
                            f.adapter_name, f.problem_code
                        ),
                        suggested_admin_cmd: None,
                        discovered_ip: None,
                    },
                    Ok(Ok((_, out))) if out.contains("ELEVATION_REQUIRED") || out.contains("Access is denied") => OobExecOutcome {
                        dispatched_ok: false,
                        verified_by_remote_ack: false,
                        permanent_blocker: true,
                        detail: format!(
                            "Hub local NIC '{}' crashed ({}: {}). Automatic driver restart requires Administrator elevation.",
                            f.adapter_name, f.problem_code, f.problem_desc
                        ),
                        suggested_admin_cmd: Some(f.suggested_admin_cmd),
                        discovered_ip: None,
                    },
                    Ok(Ok((_, out))) => OobExecOutcome {
                        dispatched_ok: false,
                        verified_by_remote_ack: false,
                        permanent_blocker: true,
                        detail: format!(
                            "Local Hub NIC '{}' ({}) restart failed: {out}",
                            f.adapter_name, f.problem_code
                        ),
                        suggested_admin_cmd: Some(f.suggested_admin_cmd),
                        discovered_ip: None,
                    },
                    Ok(Err(e)) => OobExecOutcome {
                        dispatched_ok: false,
                        verified_by_remote_ack: false,
                        permanent_blocker: true,
                        detail: format!("Failed invoking local NIC restart: {e}"),
                        suggested_admin_cmd: Some(f.suggested_admin_cmd),
                        discovered_ip: None,
                    },
                    Err(e) => OobExecOutcome {
                        dispatched_ok: false,
                        verified_by_remote_ack: false,
                        permanent_blocker: true,
                        detail: format!("Local NIC restart task error: {e}"),
                        suggested_admin_cmd: Some(f.suggested_admin_cmd),
                        discovered_ip: None,
                    },
                }
            }
            #[cfg(target_os = "linux")]
            {
                let iface = f.adapter_name.clone();
                let res = tokio::task::spawn_blocking(move || {
                    let direct = spawn_hidden_output("ip", &["link".into(), "set".into(), iface.clone(), "up".into()]);
                    if matches!(direct, Ok((true, _))) {
                        direct
                    } else {
                        spawn_hidden_output("sudo", &["-n".into(), "ip".into(), "link".into(), "set".into(), iface, "up".into()])
                    }
                })
                .await;
                match res {
                    Ok(Ok((true, _))) => OobExecOutcome {
                        dispatched_ok: true,
                        verified_by_remote_ack: false,
                        permanent_blocker: false,
                        detail: format!("Brought local Hub interface '{}' back UP.", f.adapter_name),
                        suggested_admin_cmd: None,
                        discovered_ip: None,
                    },
                    _ => OobExecOutcome {
                        dispatched_ok: false,
                        verified_by_remote_ack: false,
                        permanent_blocker: true,
                        detail: format!(
                            "Local Hub interface '{}' is DOWN and requires root privileges to bring up.",
                            f.adapter_name
                        ),
                        suggested_admin_cmd: Some(f.suggested_admin_cmd),
                        discovered_ip: None,
                    },
                }
            }
            #[cfg(target_os = "macos")]
            {
                let iface = f.adapter_name.clone();
                let res = tokio::task::spawn_blocking(move || {
                    let direct = spawn_hidden_output("ifconfig", &[iface.clone(), "up".into()]);
                    if matches!(direct, Ok((true, _))) {
                        direct
                    } else {
                        spawn_hidden_output("sudo", &["-n".into(), "ifconfig".into(), iface, "up".into()])
                    }
                })
                .await;
                match res {
                    Ok(Ok((true, _))) => OobExecOutcome {
                        dispatched_ok: true,
                        verified_by_remote_ack: false,
                        permanent_blocker: false,
                        detail: format!("Brought local macOS Hub interface '{}' back UP.", f.adapter_name),
                        suggested_admin_cmd: None,
                        discovered_ip: None,
                    },
                    _ => OobExecOutcome {
                        dispatched_ok: false,
                        verified_by_remote_ack: false,
                        permanent_blocker: true,
                        detail: format!(
                            "Local macOS Hub interface '{}' is DOWN/inactive ({}) and requires root privileges to bring up.",
                            f.adapter_name, f.problem_code
                        ),
                        suggested_admin_cmd: Some(f.suggested_admin_cmd),
                        discovered_ip: None,
                    },
                }
            }
            #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
            {
                OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: format!("Local Hub NIC '{}' faulted ({}).", f.adapter_name, f.problem_code),
                    suggested_admin_cmd: Some(f.suggested_admin_cmd),
                    discovered_ip: None,
                }
            }
        }
        "discover_peer_new_ip" => {
            let mac = profile
                .and_then(|p| p.mac_address.as_deref())
                .or(last_known_mac)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let Some(mac_owned) = mac else {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: "MAC-to-IP rediscovery skipped: no peer MAC address stored.".into(),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            };
            let cur_ip = target_ip.clone();
            let found = tokio::task::spawn_blocking(move || {
                discover_peer_ip_by_mac(&mac_owned, cur_ip.as_deref())
            })
            .await
            .ok()
            .flatten();
            if let Some(new_ip) = found {
                OobExecOutcome {
                    dispatched_ok: true,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: format!(
                        "Discovered peer MAC at new IPv4 address {new_ip} (previous: {}). Updated peer hint.",
                        target_ip.as_deref().unwrap_or("unknown")
                    ),
                    suggested_admin_cmd: None,
                    discovered_ip: Some(new_ip),
                }
            } else {
                OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: "Peer MAC was not seen at any alternate IPv4 in local neighbor/ARP caches.".into(),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                }
            }
        }
        "probe_reachability" => {
            let rep = probe_peer_reachability(last_known_ip, last_known_mac, profile).await;
            OobExecOutcome {
                dispatched_ok: true,
                verified_by_remote_ack: false,
                permanent_blocker: false,
                detail: format!("Live reachability recon: {}", rep.prompt_summary()),
                suggested_admin_cmd: rep.local_nic_fault.map(|f| f.suggested_admin_cmd),
                discovered_ip: rep.discovered_alternate_ip,
            }
        }
        "wake_on_lan" => {
            // Never fire useless Wake-on-LAN out Wi-Fi when the Hub's local NIC on the peer route is faulted!
            if let Some(f) = known_recon.and_then(|r| r.local_nic_fault.as_ref()) {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: format!(
                        "Skipped Wake-on-LAN because local Hub NIC '{}' is faulted ({}). Reset local NIC first.",
                        f.adapter_name, f.problem_code
                    ),
                    suggested_admin_cmd: Some(f.suggested_admin_cmd.clone()),
                    discovered_ip: None,
                };
            }
            let mac = profile
                .and_then(|p| p.mac_address.as_deref())
                .or(last_known_mac)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(mac_s) = mac else {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: "Wake-on-LAN skipped: no MAC address registered for this peer (set via POST /v1/rustmesh/operator/oob-profiles).".to_string(),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            };
            let mac_owned = mac_s.to_string();
            match tokio::task::spawn_blocking(move || send_wake_on_lan_packet(&mac_owned, None)).await {
                // Critical fix: sending UDP magic packets is fire-and-forget (`verified_by_remote_ack = false`)!
                // Caller MUST verify actual peer reconnect before counting this as a heal.
                Ok(Ok(msg)) => OobExecOutcome {
                    dispatched_ok: true,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: msg,
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
                Ok(Err(e)) => OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: e,
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
                Err(e) => OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: format!("WOL worker error: {e}"),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
            }
        }
        "tailscale_ping_and_route_refresh" => {
            let ts_ip = profile
                .and_then(|p| p.tailscale_ip.as_deref())
                .or(target_ip.as_deref())
                .and_then(|s| s.parse::<IpAddr>().ok())
                .map(|ip| ip.to_string());
            let Some(ip) = ts_ip else {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: "Tailscale ping skipped: no valid peer IP known.".to_string(),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            };
            match tokio::task::spawn_blocking(move || {
                let ts_bin = crate::process_supervisor::resolve_binary_path(
                    "RUSTMESH_TAILSCALE_BIN",
                    "tailscale",
                )
                .unwrap_or_else(|| {
                    let mac_app_ts = "/Applications/Tailscale.app/Contents/MacOS/Tailscale";
                    if Path::new(mac_app_ts).is_file() {
                        mac_app_ts.to_string()
                    } else {
                        "tailscale".to_string()
                    }
                });
                spawn_hidden_output(&ts_bin, &["ping".into(), "--c".into(), "2".into(), ip])
            })
            .await
            {
                Ok(Ok((ok, out))) => OobExecOutcome {
                    dispatched_ok: ok,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: format!("Tailscale route refresh: {out}"),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
                Ok(Err(e)) => OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: e,
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
                Err(e) => OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: format!("Tailscale ping task error: {e}"),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
            }
        }
        "ssh_reconfigure_and_rejoin" => {
            let Some(ip) = target_ip.filter(|s| s.parse::<IpAddr>().is_ok()) else {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: "SSH reconfigure skipped: no valid target IP known.".to_string(),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            };
            let Some(prof) = profile.filter(|p| p.allow_auto_rejoin) else {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: format!("SSH port open on {ip}, but no operator SSH recovery profile is configured yet (add via POST /v1/rustmesh/operator/oob-profiles)."),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            };
            let Some(user) = prof.ssh_user.as_deref().map(str::trim).filter(|u| is_safe_ssh_user(u)) else {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: "SSH reconfigure skipped: invalid or missing ssh_user in profile.".to_string(),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            };
            let b64_ticket = base64_encode_simple(fresh_ticket_file.as_bytes());
            let target_os = prof
                .os_family
                .as_deref()
                .unwrap_or(os_family)
                .to_ascii_lowercase();
            let remote_cmd = if target_os.contains("win") {
                let ps_body = format!(
                    "$ErrorActionPreference='Stop'; $raw=[Convert]::FromBase64String('{b64_ticket}'); $d=Join-Path $env:LOCALAPPDATA 'RustMesh\\usb-node'; New-Item -ItemType Directory -Path $d -Force|Out-Null; [IO.File]::WriteAllBytes((Join-Path $d 'join-ticket.txt'),$raw); $sysRm=Join-Path $env:SystemDrive 'RustMesh'; if (Test-Path $sysRm) {{ [IO.File]::WriteAllBytes((Join-Path $sysRm 'join-ticket.txt'),$raw) }}; Get-Process -Name 'rustmesh-node*' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Milliseconds 400; Start-ScheduledTask -TaskName 'RustMesh-Node-AutoStart'; Write-Output 'RUSTMESH_SSH_REJOIN_TRIGGERED'"
                );
                let enc = base64_encode_utf16le(&ps_body);
                format!("powershell -NoProfile -NonInteractive -EncodedCommand {enc}")
            } else if target_os.contains("mac") || target_os.contains("darwin") {
                format!(
                    "export PATH=\"$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin\"; \
                     mkdir -p \"$HOME/Library/Application Support/RustMesh/node/logs\" \"$HOME/.rustmesh\" \"$HOME/.config/rustmesh\" && \
                     printf '%s' '{b64_ticket}' | (base64 -D 2>/dev/null || base64 -d) > \"$HOME/.rustmesh/join-ticket.txt\" && \
                     cp -f \"$HOME/.rustmesh/join-ticket.txt\" \"$HOME/Library/Application Support/RustMesh/node/join-ticket.txt\" && \
                     cp -f \"$HOME/.rustmesh/join-ticket.txt\" \"$HOME/.config/rustmesh/join-ticket.txt\" && \
                     chmod 600 \"$HOME/.rustmesh/join-ticket.txt\" \"$HOME/Library/Application Support/RustMesh/node/join-ticket.txt\" \"$HOME/.config/rustmesh/join-ticket.txt\" && \
                     (launchctl kickstart -k system/com.rustmesh.node 2>/dev/null \
                      || sudo -n launchctl kickstart -k system/com.rustmesh.node 2>/dev/null \
                      || launchctl kickstart -k \"gui/$(id -u)/com.rustmesh.node\" 2>/dev/null \
                      || launchctl kickstart -k \"user/$(id -u)/com.rustmesh.node\" 2>/dev/null \
                      || launchctl kickstart -k \"gui/$(id -u)/io.rustmesh.node\" 2>/dev/null \
                      || (BIN=$(command -v rustmesh-node || ([ -x \"$HOME/.local/bin/rustmesh-node\" ] && echo \"$HOME/.local/bin/rustmesh-node\") || true); \
                          [ -n \"$BIN\" ] && (pkill -f 'rustmesh-node join' 2>/dev/null || true; nohup \"$BIN\" join --ticket-file \"$HOME/Library/Application Support/RustMesh/node/join-ticket.txt\" --max-vram-pct 85 --start-rpc --auto-openai --reconnect >\"$HOME/Library/Application Support/RustMesh/node/logs/rustmesh-node.log\" 2>&1 </dev/null &))) && \
                     echo RUSTMESH_SSH_REJOIN_TRIGGERED"
                )
            } else {
                format!(
                    "export XDG_RUNTIME_DIR=\"/run/user/$(id -u)\"; mkdir -p \"$HOME/.local/share/rustmesh\" \"$HOME/.rustmesh\" && printf '%s' '{b64_ticket}' | base64 -d | tee \"$HOME/.local/share/rustmesh/join-ticket.txt\" > \"$HOME/.rustmesh/join-ticket.txt\" && chmod 600 \"$HOME/.rustmesh/join-ticket.txt\" \"$HOME/.local/share/rustmesh/join-ticket.txt\" && ([ -d /opt/rustmesh ] && printf '%s' '{b64_ticket}' | base64 -d | sudo -n tee /opt/rustmesh/join-ticket.txt >/dev/null 2>&1 || true) && (systemctl --user restart rustmesh-node 2>/dev/null || sudo -n systemctl restart rustmesh-node 2>/dev/null) && echo RUSTMESH_SSH_REJOIN_TRIGGERED"
                )
            };
            let mut args = vec![
                "-o".into(),
                "BatchMode=yes".into(),
                "-o".into(),
                "StrictHostKeyChecking=accept-new".into(),
                "-o".into(),
                "ConnectTimeout=6".into(),
                "-o".into(),
                "ServerAliveInterval=5".into(),
                "-o".into(),
                "ServerAliveCountMax=2".into(),
                "-p".into(),
                prof.ssh_port.to_string(),
                "-l".into(),
                user.to_string(),
            ];
            if let Some(key_path) = prof
                .ssh_key_path
                .as_deref()
                .map(str::trim)
                .filter(|s| is_safe_local_cred_file_path(s) && Path::new(s).is_file())
                .map(str::to_string)
                .or_else(|| {
                    hub_managed_oob_ssh_private_key_if_exists()
                        .map(|p| p.to_string_lossy().to_string())
                })
            {
                args.push("-i".into());
                args.push(key_path);
            }
            args.push("--".into());
            args.push(ip.clone());
            args.push(remote_cmd);
            let ssh_bin = resolve_native_system_tool("ssh");
            match tokio::task::spawn_blocking(move || spawn_hidden_output_with_timeout(&ssh_bin, &args, 120)).await {
                Ok(Ok((ok, out))) => {
                    let acked = ok && out.contains("RUSTMESH_SSH_REJOIN_TRIGGERED");
                    OobExecOutcome {
                        dispatched_ok: ok,
                        verified_by_remote_ack: acked,
                        permanent_blocker: !ok && (out.contains("Permission denied") || out.contains("Host key verification failed")),
                        detail: if ok {
                            format!("SSH reconfigured fresh signed ticket & restarted node on {ip}: {out}")
                        } else {
                            format!("SSH recovery attempt on {ip} returned error: {out}")
                        },
                        suggested_admin_cmd: None,
                        discovered_ip: None,
                    }
                }
                Ok(Err(e)) => OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: e,
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
                Err(e) => OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: format!("SSH task error: {e}"),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                },
            }
        }
        "winrm_reconfigure_and_rejoin" => {
            #[cfg(not(target_os = "windows"))]
            {
                let _ = (os_family, profile, fresh_ticket_file, known_recon, target_ip);
                OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: false,
                    detail: "WinRM OOB recovery requires a Windows Hub; configure SSH OOB recovery for cross-platform Linux/macOS Hubs.".to_string(),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                }
            }
            #[cfg(target_os = "windows")]
            {
            let Some(ip) = target_ip.filter(|s| s.parse::<IpAddr>().is_ok()) else {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: "WinRM/SMB reconfigure skipped: no valid target IP known.".to_string(),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            };
            let Some(prof) = profile.filter(|p| p.allow_auto_rejoin) else {
                return OobExecOutcome {
                    dispatched_ok: false,
                    verified_by_remote_ack: false,
                    permanent_blocker: true,
                    detail: format!("WinRM/SMB open on {ip}, but no operator WinRM/SMB profile is configured yet (add via POST /v1/rustmesh/operator/oob-profiles)."),
                    suggested_admin_cmd: None,
                    discovered_ip: None,
                };
            };
            let b64_ticket = base64_encode_simple(fresh_ticket_file.as_bytes());
            let has_cred_file = prof
                .winrm_cred_path
                .as_deref()
                .map(str::trim)
                .filter(|s| is_safe_local_cred_file_path(s) && Path::new(s).is_file())
                .map(str::to_string);
            let cred_clause = if let Some(ref cred_path) = has_cred_file {
                format!("$cred=Import-Clixml -Path '{cred_path}'; $icArgs['Credential']=$cred; ")
            } else {
                String::new()
            };
            let port_clause = if prof.winrm_port != 5985 {
                let ssl = if prof.winrm_port == 5986 { "$icArgs['UseSSL']=$true; " } else { "" };
                format!("$icArgs['Port']={}; {ssl}", prof.winrm_port)
            } else {
                String::new()
            };

            let try_winrm = known_recon.map(|r| r.winrm_5985_open).unwrap_or(true);
            let mut winrm_err_text = String::new();
            if try_winrm {
                let ps_script = format!(
                    "$ErrorActionPreference='Stop'; try {{ $th=(Get-Item WSMan:\\localhost\\Client\\TrustedHosts -ErrorAction SilentlyContinue).Value; if ($th -notlike '*{ip}*' -and $th -ne '*') {{ Set-Item WSMan:\\localhost\\Client\\TrustedHosts -Value '{ip}' -Concatenate -Force -ErrorAction SilentlyContinue }} }} catch {{}}; $so=New-PSSessionOption -OpenTimeout 8000 -OperationTimeout 20000; $icArgs=@{{ ComputerName='{ip}'; SessionOption=$so; ArgumentList=@('{b64_ticket}') }}; {port_clause}{cred_clause}Invoke-Command @icArgs -ScriptBlock {{ param($b64) $raw=[Convert]::FromBase64String($b64); $d=Join-Path $env:LOCALAPPDATA 'RustMesh\\usb-node'; New-Item -ItemType Directory -Path $d -Force|Out-Null; [IO.File]::WriteAllBytes((Join-Path $d 'join-ticket.txt'),$raw); $sysRm=if ($env:SystemDrive) {{ Join-Path $env:SystemDrive 'RustMesh' }} else {{ '' }}; if ($sysRm -and (Test-Path $sysRm)) {{ [IO.File]::WriteAllBytes((Join-Path $sysRm 'join-ticket.txt'),$raw) }}; Get-Process -Name 'rustmesh-node*' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Milliseconds 400; Start-ScheduledTask -TaskName 'RustMesh-Node-AutoStart' -ErrorAction SilentlyContinue; 'RUSTMESH_WINRM_REJOIN_TRIGGERED' }}"
                );
                let args = vec![
                    "-NoProfile".into(),
                    "-NonInteractive".into(),
                    "-WindowStyle".into(),
                    "Hidden".into(),
                    "-Command".into(),
                    ps_script,
                ];
                match tokio::task::spawn_blocking(move || spawn_hidden_output("powershell.exe", &args)).await {
                    Ok(Ok((true, out))) => {
                        return OobExecOutcome {
                            dispatched_ok: true,
                            verified_by_remote_ack: out.contains("RUSTMESH_WINRM_REJOIN_TRIGGERED"),
                            permanent_blocker: false,
                            detail: format!("WinRM pushed fresh signed ticket & restarted RustMesh-Node-AutoStart on {ip}: {out}"),
                            suggested_admin_cmd: None,
                            discovered_ip: None,
                        };
                    }
                    Ok(Ok((false, out))) => {
                        if out.contains("0xc000009a") || out.contains("Insufficient system resources") {
                            return OobExecOutcome {
                                dispatched_ok: false,
                                verified_by_remote_ack: false,
                                permanent_blocker: true,
                                detail: format!("Peer {ip} Windows kernel exhausted system resources (STATUS_INSUFFICIENT_RESOURCES 0xc000009a); host reboot required."),
                                suggested_admin_cmd: None,
                                discovered_ip: None,
                            };
                        }
                        winrm_err_text = out;
                    }
                    Ok(Err(e)) => winrm_err_text = e,
                    Err(e) => winrm_err_text = format!("WinRM task error: {e}"),
                }
            }

            // Tier 2 automatic fallback: authenticated SMB 445 (`C$` ticket + `restart-now.flag`)
            // PLUS CIM/DCOM `Start-ScheduledTask` using `$cred` in-memory (NEVER exposing plaintext
            // passwords on `schtasks.exe /P` CLI argv!).
            if let Some(cred_path) = has_cred_file {
                let raw_user_hint = prof
                    .winrm_user
                    .as_deref()
                    .unwrap_or("")
                    .rsplit('\\')
                    .next()
                    .unwrap_or("")
                    .trim();
                let safe_user_hint = if is_safe_smb_user_folder_hint(raw_user_hint) {
                    raw_user_hint
                } else {
                    ""
                };
                let smb_script = format!(
                    "$ErrorActionPreference='Stop'; \
                     $cred=Import-Clixml -Path '{cred_path}'; \
                     $raw=[Convert]::FromBase64String('{b64_ticket}'); \
                     $smbNote='no_c_share'; \
                     try {{ \
                       net use \"\\\\{ip}\\IPC$\" /delete /y 2>$null | Out-Null; \
                       $drv=New-PSDrive -Name RMRECOVER -PSProvider FileSystem -Root '\\\\{ip}\\C$' -Credential $cred; \
                       try {{ \
                         $cands=@('RMRECOVER:\\RustMesh','RMRECOVER:\\ProgramData\\RustMesh'); \
                         if ('{safe_user_hint}') {{ $cands += ('RMRECOVER:\\Users\\{safe_user_hint}\\AppData\\Local\\RustMesh\\usb-node') }}; \
                         $hit=$null; \
                         foreach ($c in $cands) {{ if (Test-Path $c) {{ $hit=$c; break }} }}; \
                         if ($hit) {{ \
                           [IO.File]::WriteAllBytes((Join-Path $hit 'join-ticket.txt'),$raw); \
                           Set-Content -Path (Join-Path $hit 'restart-now.flag') -Value 'restart' -Encoding Ascii; \
                           $smbNote=\"ticket+flag:$hit\"; \
                         }} \
                       }} finally {{ Remove-PSDrive -Name RMRECOVER -Force -ErrorAction SilentlyContinue }} \
                     }} catch {{ $smbNote=('smb_err:' + $_.Exception.Message) }}; \
                     $cimTriggered=$false; $taskOut=''; \
                     try {{ \
                       $csOpt=New-CimSessionOption -Protocol Dcom; \
                       $cs=New-CimSession -ComputerName '{ip}' -Credential $cred -SessionOption $csOpt -OperationTimeoutSec 10 -ErrorAction Stop; \
                       try {{ Start-ScheduledTask -CimSession $cs -TaskName 'RustMesh-Node-AutoStart' -ErrorAction Stop; $cimTriggered=$true; $taskOut='cim_dcom_ok' }} \
                       finally {{ Remove-CimSession $cs -ErrorAction SilentlyContinue }} \
                     }} catch {{ $taskOut=('cim_err:' + $_.Exception.Message) }}; \
                     if ($cimTriggered) {{ \
                       Write-Output \"RUSTMESH_SMB_SCHTASKS_REJOIN_TRIGGERED ($smbNote | $taskOut)\" \
                     }} elseif ($smbNote -like 'ticket+flag:*') {{ \
                       Write-Output \"RUSTMESH_SMB_TICKET_AND_FLAG_ARMED ($smbNote | $taskOut)\" \
                     }} else {{ \
                       throw \"SMB=$smbNote; task=$taskOut\" \
                     }}"
                );
                let smb_args = vec![
                    "-NoProfile".into(),
                    "-NonInteractive".into(),
                    "-WindowStyle".into(),
                    "Hidden".into(),
                    "-Command".into(),
                    smb_script,
                ];
                match tokio::task::spawn_blocking(move || spawn_hidden_output("powershell.exe", &smb_args)).await {
                    Ok(Ok((true, smb_out))) => {
                        let acked = smb_out.contains("RUSTMESH_SMB_SCHTASKS_REJOIN_TRIGGERED");
                        return OobExecOutcome {
                            dispatched_ok: true,
                            verified_by_remote_ack: acked,
                            permanent_blocker: false,
                            detail: format!("SMB 445 + schtasks recovery on {ip} succeeded: {smb_out}"),
                            suggested_admin_cmd: None,
                            discovered_ip: None,
                        };
                    }
                    Ok(Ok((false, smb_err))) if smb_err.contains("0xc000009a") || smb_err.contains("Insufficient system resources") => {
                        return OobExecOutcome {
                            dispatched_ok: false,
                            verified_by_remote_ack: false,
                            permanent_blocker: true,
                            detail: format!("Peer {ip} Windows kernel exhausted system resources over SMB (STATUS_INSUFFICIENT_RESOURCES 0xc000009a); host reboot required."),
                            suggested_admin_cmd: None,
                            discovered_ip: None,
                        };
                    }
                    Ok(Ok((false, smb_err))) => {
                        let admin_cmd = format!(
                            "Start-Service WinRM; Set-Item WSMan:\\localhost\\Client\\TrustedHosts -Value '{ip}' -Concatenate -Force"
                        );
                        return OobExecOutcome {
                            dispatched_ok: false,
                            verified_by_remote_ack: false,
                            permanent_blocker: true,
                            detail: format!(
                                "WinRM and SMB+schtasks recovery on {ip} failed (winrm: {winrm_err_text} | smb: {smb_err})."
                            ),
                            suggested_admin_cmd: Some(admin_cmd),
                            discovered_ip: None,
                        };
                    }
                    _ => {}
                }
            }

            let admin_cmd = format!(
                "Start-Service WinRM; Set-Item WSMan:\\localhost\\Client\\TrustedHosts -Value '{ip}' -Concatenate -Force"
            );
            let detail_msg = if winrm_err_text.trim().is_empty() {
                format!("WinRM/SMB recovery on {ip} skipped or unavailable (ensure WinRM credentials XML exists and WinRM/SMB is reachable).")
            } else {
                format!("WinRM recovery on {ip} failed: {winrm_err_text}")
            };
            OobExecOutcome {
                dispatched_ok: false,
                verified_by_remote_ack: false,
                permanent_blocker: true,
                detail: detail_msg,
                suggested_admin_cmd: Some(admin_cmd),
                discovered_ip: None,
            }
            }
        }
        other => OobExecOutcome {
            dispatched_ok: false,
            verified_by_remote_ack: false,
            permanent_blocker: true,
            detail: format!("Unsupported out-of-band recovery tool '{other}'."),
            suggested_admin_cmd: None,
            discovered_ip: None,
        },
    }
}

