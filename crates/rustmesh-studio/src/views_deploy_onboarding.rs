//! Add a device card (SSH/WinRM Remote Push, 6-Digit Pair Code, Portable USB Kit,
//! and Cloud Peer Reverse-Dial connect).

use egui::{CornerRadius, Frame, Margin, RichText, Stroke, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::theme::{
    badge, glass_card, primary_button, section_title, ACCENT_CYAN, ACCENT_VIOLET, BG_SURFACE,
    BORDER_SUBTLE, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED,
};
use crate::RustMeshStudioApp;

/// Minimal zero-dependency RFC 4648 base64url (no padding) decoder used solely to read the Hub's
/// Ed25519 public key out of its signed `rustmesh1:` ticket payload when not returned top-level.
fn decode_base64url_no_pad(input: &str) -> Option<Vec<u8>> {
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            b'=' => break,
            _ => return None,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    Some(out)
}

pub(crate) fn extract_hub_ed25519_pubkey_hex(snap: &ClusterLiveSnapshot) -> String {
    for direct in [
        snap.ticket.get("hub_pubkey_hex"),
        snap.ticket.get("hub_ed25519_pubkey_hex"),
        snap.ticket.get("hub_public_key_hex"),
        snap.compute_state.get("hub_pubkey_hex"),
        snap.compute_state.get("hub_ed25519_pubkey_hex"),
    ] {
        if let Some(pk) = direct.and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
            return pk.to_string();
        }
    }
    if let Some(raw) = snap.ticket.get("ticket").and_then(Value::as_str) {
        let b64 = raw.trim().strip_prefix("rustmesh1:").unwrap_or(raw.trim());
        if let Some(bytes) = decode_base64url_no_pad(b64) {
            if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
                if let Some(pk) = val
                    .pointer("/payload/hub_pubkey_hex")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return pk.to_string();
                }
            }
        }
    }
    String::new()
}

/// Splits a convenience `host:port` entry (exactly one `:` so IPv6 literals are never mangled,
/// where the port suffix parses as `u16` in `1..=65535`) into `(host, port, true)`.
pub(crate) fn split_deploy_host_and_port(raw_host: &str, current_port: u16) -> (String, u16, bool) {
    let trimmed = raw_host.trim();
    if trimmed.matches(':').count() == 1 {
        if let Some((host_part, port_part)) = trimmed.split_once(':') {
            let clean_host = host_part.trim();
            if !clean_host.is_empty() {
                if let Ok(port) = port_part.trim().parse::<u16>() {
                    if (1..=65535).contains(&port) {
                        return (clean_host.to_string(), port, true);
                    }
                }
            }
        }
    }
    (trimmed.to_string(), current_port, false)
}

impl RustMeshStudioApp {
    pub(crate) fn normalize_deploy_host_port(&mut self) -> bool {
        let (host, port, did_split) =
            split_deploy_host_and_port(&self.deploy_host, self.deploy_ssh_port);
        if did_split {
            self.deploy_host = host;
            self.deploy_ssh_port = port;
        }
        did_split
    }

    pub(crate) fn is_deploy_host_valid(&self) -> bool {
        let trimmed = self.deploy_host.trim();
        if trimmed.is_empty() {
            return false;
        }
        if trimmed.matches(':').count() == 1 {
            return trimmed.split_once(':').is_some_and(|(h, p)| {
                !h.trim().is_empty()
                    && p.trim()
                        .parse::<u16>()
                        .is_ok_and(|port| (1..=65535).contains(&port))
            });
        }
        true
    }

    pub(crate) fn build_one_click_deploy_payload(
        &mut self,
        hub_is_windows: bool,
    ) -> serde_json::Value {
        self.normalize_deploy_host_port();
        if self.deploy_ssh_port == 0 {
            self.deploy_ssh_port = 22;
        }
        let eff_transport = if !hub_is_windows
            && (self.deploy_transport == "winrm"
                || (self.deploy_transport == "auto" && self.node_spec.target_os == "windows"))
        {
            "ssh"
        } else {
            self.deploy_transport.as_str()
        };
        let using_winrm = hub_is_windows
            && (eff_transport == "winrm"
                || (eff_transport == "auto" && self.node_spec.target_os == "windows"));
        // GUI-P1-06: Never send stale `deploy_ssh_key_path` when Windows Auto / WinRM is active
        let eff_ssh_key = if using_winrm {
            ""
        } else {
            self.deploy_ssh_key_path.trim()
        };
        let eff_winrm_cred = if using_winrm {
            self.deploy_winrm_cred_path.trim()
        } else {
            ""
        };
        let mut body = json!({
            "host": self.deploy_host.trim(),
            "ssh_port": self.deploy_ssh_port,
            "username": self.deploy_username.trim(),
            "os_family": self.node_spec.target_os,
            "transport": eff_transport,
            "ssh_key_path": eff_ssh_key,
            "winrm_cred_path": eff_winrm_cred,
            "max_vram_pct": self.node_spec.max_vram_pct,
            "start_rpc": self.node_spec.start_rpc,
            "auto_openai": self.node_spec.auto_openai,
            "install_autostart": self.node_spec.install_autostart,
            "bootstrap_if_missing": true,
            "save_oob_profile": true,
        });
        if !self.deploy_ssh_password.is_empty() {
            if let Some(obj) = body.as_object_mut() {
                obj.insert(
                    "ssh_password".to_string(),
                    serde_json::Value::String(self.deploy_ssh_password.clone()),
                );
            }
        }
        body
    }
    pub(crate) fn render_one_click_onboarding_card(
        &mut self,
        ui: &mut Ui,
        snap: &ClusterLiveSnapshot,
        lan_cmd: &str,
        ts_cmd: &str,
        ts_addr: &str,
        usb_ticket_file: &str,
    ) {
        // ====================================================================
        // CARD 3: 1-CLICK ENDPOINT DEPLOYMENT (Zero Unsightly Base64 Key Wall!)
        // ====================================================================
        glass_card(ui, |ui| {
            section_title(
                ui,
                "Add a device",
                "Choose how to connect a Windows, Linux or macOS device",
            );

            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.deploy_mode, 0, "Remote install");
                ui.selectable_value(&mut self.deploy_mode, 1, "Pairing code");
                ui.selectable_value(&mut self.deploy_mode, 2, "USB drive");
                ui.selectable_value(
                    &mut self.deploy_mode,
                    3,
                    "Outbound connection",
                );
            });
            ui.add_space(8.0);

            let grid_avail_w = ui.available_width();
            let field_w = (grid_avail_w - 150.0).clamp(260.0, 480.0);
            let cred_w = (grid_avail_w - 230.0).clamp(250.0, 420.0);
            let user_w = (grid_avail_w - 310.0).clamp(250.0, 380.0);

            let hub_is_windows = crate::hub_is_windows(snap);
            if !hub_is_windows && self.deploy_transport == "winrm" {
                self.deploy_transport = "ssh".to_string();
            }
            let using_winrm = hub_is_windows
                && (self.deploy_transport == "winrm"
                    || (self.deploy_transport == "auto" && self.node_spec.target_os == "windows"));

            let hub_pubkey_hex = extract_hub_ed25519_pubkey_hex(snap);
            egui::Grid::new("node_join_grid")
                .num_columns(2)
                .spacing([16.0, 8.0])
                .show(ui, |ui| {
                    // Hide unused Target OS, VRAM Cap, and Capabilities rows on Portable USB & Cloud Reverse-Dial modes
                    if self.deploy_mode < 2 {
                        ui.label("Target OS:");
                        ui.horizontal_wrapped(|ui| {
                            ui.radio_value(
                                &mut self.node_spec.target_os,
                                "windows".into(),
                                "Windows",
                            );
                            ui.radio_value(&mut self.node_spec.target_os, "linux".into(), "Linux");
                            ui.radio_value(&mut self.node_spec.target_os, "macos".into(), "macOS");
                        });
                        ui.end_row();
                    }

                    if self.deploy_mode == 0 {
                        ui.label("Host / IP:");
                        let had_paste = ui.input(|i| {
                            i.events
                                .iter()
                                .any(|ev| matches!(ev, egui::Event::Paste(_)))
                        });
                        let host_w = (grid_avail_w - 265.0).clamp(200.0, 370.0);
                        ui.horizontal_wrapped(|ui| {
                            let host_resp = ui.add(
                                egui::TextEdit::singleline(&mut self.deploy_host)
                                    .hint_text(
                                        "Device hostname or address, with optional port",
                                    )
                                    .desired_width(host_w),
                            );
                            if !host_resp.has_focus() || (host_resp.changed() && had_paste) {
                                self.normalize_deploy_host_port();
                            }
                            ui.label("SSH port");
                            ui.add(egui::DragValue::new(&mut self.deploy_ssh_port).range(1..=65535));
                        });
                        ui.end_row();

                        ui.label("Username:");
                        ui.horizontal_wrapped(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.deploy_username)
                                    .hint_text("SSH or Windows user (optional if saved in OOB)")
                                    .desired_width(user_w),
                            );
                            ui.radio_value(&mut self.deploy_transport, "auto".into(), "Auto");
                            ui.radio_value(&mut self.deploy_transport, "ssh".into(), "SSH");
                            ui.add_enabled_ui(hub_is_windows, |ui| {
                                ui.radio_value(
                                    &mut self.deploy_transport,
                                    "winrm".into(),
                                    "WinRM",
                                )
                                .on_disabled_hover_text(
                                    "PowerShell WinRM remote push requires a Windows Hub; Linux and macOS Hubs push to Windows nodes via OpenSSH.",
                                );
                            });
                        });
                        ui.end_row();

                        ui.label("Credential file");
                        if using_winrm {
                            ui.horizontal_wrapped(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.deploy_winrm_cred_path)
                                        .hint_text(
                                            "Optional DPAPI WinRM cred XML (blank uses default SSH/OOB)",
                                        )
                                        .desired_width(cred_w),
                                );
                                if ui.small_button("Browse...").clicked() {
                                    let cur = self.deploy_winrm_cred_path.clone();
                                    let sd = self.daemon_cfg.shard_dir.clone();
                                    self.model_picker.open_browser(
                                        crate::model_picker::PickerTarget::DeployCredentialFile {
                                            winrm: true,
                                        },
                                        &cur,
                                        &sd,
                                        snap,
                                    );
                                }
                            });
                        } else {
                            ui.horizontal_wrapped(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.deploy_ssh_key_path)
                                        .hint_text(
                                            "Optional SSH private key path (blank uses default key)",
                                        )
                                        .desired_width(cred_w),
                                );
                                if ui.small_button("Browse...").clicked() {
                                    let cur = self.deploy_ssh_key_path.clone();
                                    let sd = self.daemon_cfg.shard_dir.clone();
                                    self.model_picker.open_browser(
                                        crate::model_picker::PickerTarget::DeployCredentialFile {
                                            winrm: false,
                                        },
                                        &cur,
                                        &sd,
                                        snap,
                                    );
                                }
                            });
                        }
                        ui.end_row();

                        ui.label("SSH password");
                        ui.add_enabled(
                            self.deploy_transport != "winrm",
                            egui::TextEdit::singleline(&mut self.deploy_ssh_password)
                                .password(true)
                                .hint_text(
                                    "Optional initial SSH password (auto-enrolls Ed25519 key, never saved)",
                                )
                                .desired_width(field_w),
                        );
                        ui.end_row();
                    } else if self.deploy_mode == 1 {
                        ui.label("Connection route");
                        ui.horizontal_wrapped(|ui| {
                            ui.radio_value(
                                &mut self.node_spec.route_mode,
                                "lan".into(),
                                "Local Network / Direct Ethernet",
                            );
                            ui.radio_value(
                                &mut self.node_spec.route_mode,
                                "tailscale".into(),
                                "Tailscale Remote Mesh",
                            );
                        });
                        ui.end_row();
                    } else if self.deploy_mode == 2 {
                        ui.label("USB destination");
                        ui.horizontal_wrapped(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.usb_sync_target)
                                    .hint_text(
                                        "Leave blank to auto-detect mounted RustMesh USB drive",
                                    )
                                    .desired_width(cred_w),
                            );
                            if ui.small_button("Browse Folder...").clicked() {
                                let cur = self.usb_sync_target.clone();
                                let sd = self.daemon_cfg.shard_dir.clone();
                                self.model_picker.open_browser(
                                    crate::model_picker::PickerTarget::UsbKitTargetDir,
                                    &cur,
                                    &sd,
                                    snap,
                                );
                            }
                        });
                        ui.end_row();
                    } else {
                        ui.label("Peer QUIC Address:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.cloud_peer_addr)
                                .hint_text("Remote hostname or address and listening port")
                                .desired_width(field_w),
                        );
                        ui.end_row();

                        ui.label("TLS Cert Pin (SHA-256):");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.cloud_peer_cert_pin_hex)
                                .hint_text("64-char hex SHA-256 TLS cert pin printed by `rustmesh-node listen`")
                                .font(egui::TextStyle::Monospace)
                                .desired_width(field_w),
                        );
                        ui.end_row();

                        ui.label("Node Label (Optional):");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.cloud_peer_label)
                                .hint_text("Device display name")
                                .desired_width(field_w),
                        );
                        ui.end_row();

                        ui.label("Hub Ed25519 Public Key:");
                        ui.horizontal_wrapped(|ui| {
                            let mut pubkey_view = if !hub_pubkey_hex.is_empty() {
                                hub_pubkey_hex.as_str()
                            } else if snap.online {
                                "Syncing Hub Ed25519 public key..."
                            } else {
                                "Hub offline"
                            };
                            ui.add(
                                egui::TextEdit::singleline(&mut pubkey_view)
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(cred_w),
                            );
                            if ui
                                .add_enabled(!hub_pubkey_hex.is_empty(), egui::Button::new("Copy PubKey").small())
                                .on_hover_text("Copy this Hub's Ed25519 public key to allowlist on the cloud peer")
                                .clicked()
                            {
                                ui.ctx().copy_text(hub_pubkey_hex.clone());
                                self.backend
                                    .show_toast("Copied Hub Ed25519 public key to clipboard");
                            }
                        });
                        ui.end_row();
                    }

                    if self.deploy_mode < 2 {
                        ui.label("VRAM Cap:");
                        ui.add(
                            egui::Slider::new(&mut self.node_spec.max_vram_pct, 30..=95)
                                .suffix("%"),
                        );
                        ui.end_row();

                        ui.label("Capabilities:");
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut self.node_spec.start_rpc, "Pool GPU VRAM (RPC)");
                            ui.checkbox(&mut self.node_spec.auto_openai, "Serve Local Compute");
                            ui.checkbox(
                                &mut self.node_spec.install_autostart,
                                "Boot Auto-Start & Watchdog",
                            );
                        });
                        ui.end_row();
                    }
                });

            ui.add_space(10.0);

            let explicit_cmd = self.node_spec.build_join_command(lan_cmd, ts_cmd);
            let cmd_ready = explicit_cmd.contains(" join ");
            let route_label = if self.node_spec.route_mode == "tailscale" && !ts_cmd.is_empty() {
                format!("Tailscale ({ts_addr})")
            } else {
                "Local Network / Direct Ethernet".to_string()
            };

            Frame::new()
                .fill(BG_SURFACE)
                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        if self.deploy_mode == 3 {
                            badge(
                                ui,
                                if snap.online {
                                    "Outbound connection"
                                } else {
                                    "Hub disconnected"
                                },
                                if snap.online { STATE_OK } else { STATE_WARN },
                            );
                            badge(ui, "Device initiates the connection", TEXT_MUTED);
                            badge(ui, "Pinned TLS and signed identity", ACCENT_VIOLET);
                        } else {
                            badge(
                                ui,
                                if cmd_ready || (self.deploy_mode == 2 && !usb_ticket_file.is_empty()) {
                                    "Pairing ticket available"
                                } else if snap.online {
                                    "Waiting for a pairing ticket…"
                                } else {
                                    "Hub disconnected"
                                },
                                if cmd_ready || (self.deploy_mode == 2 && !usb_ticket_file.is_empty()) {
                                    STATE_OK
                                } else if snap.online {
                                    ACCENT_CYAN
                                } else {
                                    STATE_WARN
                                },
                            );
                            if self.deploy_mode == 2 {
                                badge(ui, "LAN and Tailscale routes", TEXT_MUTED);
                                badge(ui, "Portable device installer", TEXT_MUTED);
                            } else {
                                badge(ui, &format!("Route: {route_label}"), TEXT_MUTED);
                                badge(
                                    ui,
                                    &format!("OS: {}", self.node_spec.target_os.to_uppercase()),
                                    TEXT_MUTED,
                                );
                            }
                        }
                    });
                    ui.add_space(6.0);
                    let mode_hint = match self.deploy_mode {
                        0 => "Auto-downloads & SHA-256 verifies rustmesh-node for Windows, Linux, or macOS if missing, applies NIC/power hardening, pushes fresh signed credentials over SSH/WinRM, enables boot auto-start, and saves OOB protection.".to_string(),
                        1 => "Generates a short-lived 5-minute 6-digit pairing code or copies the clean 1-click join command with hidden Ed25519 signing.".to_string(),
                        2 => self.node_spec.usb_launcher_hint().to_string(),
                        _ => "The Hub connects outbound to the peer's listening QUIC address. Allow inbound UDP at the peer's configured port, provide its certificate pin, and allowlist this Hub's public key on the peer. Routing and firewall rules must permit that connection.".to_string(),
                    };
                    ui.add(
                        egui::Label::new(RichText::new(mode_hint).color(TEXT_MUTED).size(11.5))
                            .wrap(),
                    );
                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        if self.deploy_mode == 0 {
                            let host_ok = self.is_deploy_host_valid();
                            let deploy_flight =
                                self.backend.is_path_in_flight("/v1/rustmesh/deploy/one-click");
                            let btn_lbl = if deploy_flight {
                                "Deploying & Joining..."
                            } else {
                                "Deploy & Join in 1 Click"
                            };
                            if ui
                                .add_enabled(
                                    snap.online && host_ok && !deploy_flight,
                                    primary_button(btn_lbl),
                                )
                                .on_hover_text(
                                    "Remotely pushes signed ticket, configures auto-start, joins mesh, and registers OOB self-healing",
                                )
                                .on_disabled_hover_text(if !snap.online {
                                    "Start the Primary Hub daemon first to deploy remote endpoints."
                                } else if deploy_flight {
                                    "Remote deployment is currently running in the background..."
                                } else {
                                    "Enter a target Host / IP address above to enable 1-click deployment."
                                })
                                .clicked()
                            {
                                let body = self.build_one_click_deploy_payload(hub_is_windows);
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("1-Click Deploy ({})", self.deploy_host.trim()),
                                    path: "/v1/rustmesh/deploy/one-click".into(),
                                    body,
                                    headers: vec![],
                                });
                                self.deploy_ssh_password.clear();
                            }
                            if deploy_flight {
                                ui.add(egui::Spinner::new().size(14.0));
                            }
                        } else if self.deploy_mode == 1 {
                            let pair_flight =
                                self.backend.is_path_in_flight("/v1/rustmesh/mesh/pair-code");
                            if ui
                                .add_enabled(
                                    snap.online && !pair_flight,
                                    primary_button(if pair_flight {
                                        "Generating Pair Code..."
                                    } else {
                                        "Generate 5-Min Pair Code"
                                    }),
                                )
                                .on_hover_text(
                                    "Mints an ephemeral 6-digit pairing code (auto-expires in 5 minutes) for tiny 1-line LAN enrollment",
                                )
                                .on_disabled_hover_text(
                                    "Start the Primary Hub daemon first to generate a signed 6-digit pairing code.",
                                )
                                .clicked()
                            {
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: "Generate 6-Digit Pair Code".into(),
                                    path: "/v1/rustmesh/mesh/pair-code".into(),
                                    body: json!({
                                        "target_os": self.node_spec.target_os,
                                        "route_mode": self.node_spec.route_mode,
                                        "max_vram_pct": self.node_spec.max_vram_pct,
                                        "start_rpc": self.node_spec.start_rpc,
                                        "auto_openai": self.node_spec.auto_openai,
                                        "install_autostart": self.node_spec.install_autostart,
                                        "ttl_secs": 300,
                                    }),
                                    headers: vec![],
                                });
                            }
                            if pair_flight {
                                ui.add(egui::Spinner::new().size(14.0));
                            }
                            if ui
                                .add_enabled(
                                    cmd_ready,
                                    egui::Button::new("Copy 1-Click Join Command"),
                                )
                                .on_hover_text(
                                    "Copies the full signed rustmesh-node join command directly to your clipboard",
                                )
                                .on_disabled_hover_text(
                                    "Start the Primary Hub daemon first so a signed Ed25519 join command is available.",
                                )
                                .clicked()
                            {
                                ui.ctx().copy_text(explicit_cmd.clone());
                                self.backend
                                    .show_toast("Copied 1-click signed join command to clipboard");
                            }
                        } else if self.deploy_mode == 2 {
                            let usb_flight = self.backend.is_path_in_flight("usb-kit-sync");
                            if ui
                                .add_enabled(
                                    snap.online && !usb_ticket_file.is_empty() && !usb_flight,
                                    primary_button(if usb_flight {
                                        "Writing Portable USB Kit..."
                                    } else {
                                        "Write Portable USB Kit"
                                    }),
                                )
                                .on_hover_text(
                                    "Writes fresh multi-route join-ticket.txt, latest node binaries, and public OOB SSH key to your USB drive",
                                )
                                .on_disabled_hover_text(
                                    "Start the Primary Hub daemon first so multi-route join tickets can be written to your USB drive.",
                                )
                                .clicked()
                            {
                                self.trigger_usb_kit_sync(usb_ticket_file);
                            }
                            if usb_flight {
                                ui.add(egui::Spinner::new().size(14.0));
                            }
                        } else {
                            let connect_flight = self
                                .backend
                                .is_path_in_flight("/v1/rustmesh/mesh/connect-peer");
                            let addr_ready = !self.cloud_peer_addr.trim().is_empty();
                            let pin_clean = self.cloud_peer_cert_pin_hex.trim();
                            let pin_ready = (16..=64).contains(&pin_clean.len())
                                && pin_clean.bytes().all(|b| b.is_ascii_hexdigit());
                            if ui
                                .add_enabled(
                                    snap.online && addr_ready && pin_ready && !connect_flight,
                                    primary_button(if connect_flight {
                                        "Connecting Cloud Peer..."
                                    } else {
                                        "Connect Cloud Peer"
                                    }),
                                )
                                .on_hover_text(
                                    "Dial outbound over encrypted QUIC TLS 1.3 and enrol this listening cloud peer directly into the mesh",
                                )
                                .on_disabled_hover_text(if !snap.online {
                                    "Start the Primary Hub daemon first to connect cloud peers."
                                } else if connect_flight {
                                    "Outbound cloud peer QUIC handshake in progress..."
                                } else if !addr_ready {
                                    "Enter the cloud peer's QUIC host:port address above first."
                                } else {
                                    "Enter the cloud peer's SHA-256 certificate pin (16..64 hex characters)."
                                })
                                .clicked()
                            {
                                let mut body = json!({
                                    "peer_addr": self.cloud_peer_addr.trim(),
                                    "cert_pin_hex": pin_clean,
                                });
                                let lbl = self.cloud_peer_label.trim();
                                if !lbl.is_empty() {
                                    if let Some(obj) = body.as_object_mut() {
                                        obj.insert("label".into(), json!(lbl));
                                    }
                                }
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("Connect Cloud Peer ({})", self.cloud_peer_addr.trim()),
                                    path: "/v1/rustmesh/mesh/connect-peer".into(),
                                    body,
                                    headers: vec![],
                                });
                            }
                            if connect_flight {
                                ui.add(egui::Spinner::new().size(14.0));
                            }
                            if !hub_pubkey_hex.is_empty() {
                                let listen_cmd = format!(
                                    "rustmesh-node listen --allow-hub-pubkey {hub_pubkey_hex} --start-rpc --auto-openai --print-cert-pin"
                                );
                                if ui
                                    .button("Copy Peer Listen Command")
                                    .on_hover_text(
                                        "Run this on the peer to listen for this Hub's outbound QUIC connection. The peer's configured UDP port must be reachable from the Hub.",
                                    )
                                    .clicked()
                                {
                                    ui.ctx().copy_text(listen_cmd);
                                    self.backend
                                        .show_toast("Copied cloud peer listen command to clipboard");
                                }
                            }
                        }
                    });
                    if self.deploy_mode == 2 {
                        let usb_flight = self.backend.is_path_in_flight("usb-kit-sync");
                        if usb_flight {
                            ui.add_space(5.0);
                            ui.label(
                                RichText::new("Writing USB installer…")
                                    .color(ACCENT_VIOLET)
                                    .size(11.5),
                            );
                        } else if let Some(summary) = snap.last_usb_sync.as_deref() {
                            ui.add_space(5.0);
                            let col = if summary.starts_with("USB sync skipped") {
                                STATE_WARN
                            } else {
                                STATE_OK
                            };
                            ui.add(egui::Label::new(RichText::new(summary).color(col).size(11.5)).wrap());
                        }
                    }
                    if self.deploy_mode == 3 && !hub_pubkey_hex.is_empty() {
                        ui.add_space(5.0);
                        ui.label(
                            RichText::new(format!(
                                "On cloud peer: rustmesh-node listen --allow-hub-pubkey {hub_pubkey_hex} --start-rpc --auto-openai"
                            ))
                            .monospace()
                            .color(TEXT_DIM)
                            .size(10.5),
                        );
                    }
                    if self.deploy_mode == 1 {
                        if let Some(code) = snap
                            .last_pair_code
                            .get("code")
                            .or_else(|| snap.last_pair_code.get("pair_code"))
                            .and_then(serde_json::Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            let pair_cmd = snap
                                .last_pair_code
                                .get("join_command")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("");
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                badge(ui, &format!("Pairing code · {code}"), STATE_OK);
                                if !pair_cmd.is_empty()
                                    && ui.small_button("Copy Short Pair Command").clicked()
                                {
                                    ui.ctx().copy_text(pair_cmd.to_string());
                                    self.backend
                                        .show_toast("Copied 6-digit pair command to clipboard");
                                }
                            });
                        }
                    }
                    if self.deploy_mode == 1
                        && self.node_spec.route_mode == "tailscale"
                        && ts_cmd.is_empty()
                    {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(
                                "Tailscale is not active on this Hub yet; using Local Network route until Tailscale connects.",
                            )
                            .color(STATE_WARN)
                            .size(11.0),
                        );
                    }
                    ui.add_space(4.0);
                    ui.collapsing("Advanced: Inspect Raw Signed Ticket", |ui| {
                        let mut readonly_view = explicit_cmd.as_str();
                        ui.add(
                            egui::TextEdit::multiline(&mut readonly_view)
                                .font(egui::TextStyle::Monospace)
                                .desired_width(f32::INFINITY)
                                .desired_rows(3),
                        );
                    });
                });
        });
    }
}
