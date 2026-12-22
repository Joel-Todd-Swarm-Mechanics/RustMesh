//! Enterprise Endpoint Manager (`Deploy Node Agents` tab):
//! 1. Fleet: live fleet counts, engine parity status, OOB coverage & 1-click signed OTA updates.
//! 2. Per-Endpoint Lifecycle Matrix: live 1-click OTA Update, Restart RPC, Power/NIC Check,
//!    OOB Profile setup, and Forget Node for online & dropped peers.
//! 3. The Add Device page provides SSH/WinRM push, pairing codes, USB kits,
//!    and outbound connections to listening peers.

use egui::{CornerRadius, Frame, Margin, RichText, Stroke, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::smart_fit::compute_peer_staleness;
use crate::theme::{
    accent_card, badge, danger_button, glass_card, os_tag_style, primary_button, section_title,
    ACCENT_CYAN, BG_SURFACE, BORDER_SUBTLE, STATE_ERR, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED,
    TEXT_PRIMARY,
};
use crate::{NavTab, RustMeshStudioApp};

impl RustMeshStudioApp {
    fn prefill_oob_and_open_operator(
        &mut self,
        node_id: &str,
        host_ip: &str,
        tailscale_ip: Option<&str>,
        mac: Option<&str>,
        os_family: &str,
        existing_profile: Option<&Value>,
    ) {
        self.oob_node_id = node_id.to_string();
        if let Some(prof) = existing_profile {
            self.oob_host_ip = prof
                .get("host_ip")
                .and_then(Value::as_str)
                .unwrap_or(host_ip)
                .to_string();
            self.oob_tailscale_ip = prof
                .get("tailscale_ip")
                .and_then(Value::as_str)
                .or(tailscale_ip)
                .unwrap_or("")
                .to_string();
            self.oob_mac_address = prof
                .get("mac_address")
                .and_then(Value::as_str)
                .or(mac)
                .unwrap_or("")
                .to_string();
            self.oob_ssh_user = prof
                .get("ssh_user")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            self.oob_ssh_port = prof
                .get("ssh_port")
                .and_then(Value::as_u64)
                .unwrap_or(22) as u16;
            self.oob_winrm_user = prof
                .get("winrm_user")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            self.oob_winrm_port = prof
                .get("winrm_port")
                .and_then(Value::as_u64)
                .unwrap_or(5985) as u16;
            self.oob_editing_has_ssh_key = prof
                .get("ssh_key_configured")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            self.oob_editing_has_winrm_cred = prof
                .get("winrm_cred_configured")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            self.oob_os_family = prof
                .get("os_family")
                .and_then(Value::as_str)
                .unwrap_or(os_family)
                .to_string();
            self.oob_allow_auto_rejoin = prof
                .get("allow_auto_rejoin")
                .and_then(Value::as_bool)
                .unwrap_or(true);
        } else {
            self.oob_host_ip = host_ip.to_string();
            self.oob_tailscale_ip = tailscale_ip.unwrap_or("").to_string();
            self.oob_mac_address = mac.unwrap_or("").to_string();
            self.oob_ssh_user.clear();
            self.oob_ssh_port = 22;
            self.oob_winrm_user.clear();
            self.oob_winrm_port = 5985;
            self.oob_editing_has_ssh_key = false;
            self.oob_editing_has_winrm_cred = false;
            self.oob_os_family = if os_family.is_empty() || os_family == "unknown" {
                std::env::consts::OS.to_string()
            } else {
                os_family.to_string()
            };
            self.oob_allow_auto_rejoin = true;
        }
        self.oob_ssh_key_path.clear();
        self.oob_winrm_cred_path.clear();
        self.oob_section_force_open = true;
        self.scroll_to_oob_once = true;
        self.open_page(NavTab::FleetOperator, crate::Page::Recovery);
        self.backend
            .show_toast(&format!("Loaded OOB profile editor for '{node_id}'"));
    }

    pub(crate) fn trigger_usb_kit_sync(&mut self, ticket_payload: &str) {
        let custom = self.usb_sync_target.trim().to_string();
        let custom_opt = (!custom.is_empty()).then_some(custom);
        self.backend.dispatch(StudioAction::SyncUsbKit {
            raw_ticket: ticket_payload.to_string(),
            custom_dir: custom_opt,
        });
    }

    pub(crate) fn render_deploy_nodes_tab(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        let peers = snap
            .peers
            .get("peers")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let dropped_peers = snap
            .patrol
            .pointer("/patrol/dropped_out_peers")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let oob_profiles = snap
            .oob_profiles
            .get("profiles")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        let raw_ticket = snap
            .ticket
            .get("ticket")
            .and_then(Value::as_str)
            .unwrap_or("");
        let usb_ticket_file = snap
            .ticket
            .get("multi_route_ticket_file")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(raw_ticket);
        let lan_cmd = snap
            .ticket
            .get("join_command")
            .and_then(Value::as_str)
            .unwrap_or("");
        let ts_cmd = snap
            .ticket
            .get("tailscale_join_command")
            .and_then(Value::as_str)
            .unwrap_or("");
        let ts_addr = snap
            .ticket
            .get("tailscale_quic_addr")
            .and_then(Value::as_str)
            .unwrap_or("Not detected");
        if self.page(NavTab::DeployNodes) == crate::Page::Enrol {
            self.render_one_click_onboarding_card(ui, snap, lan_cmd, ts_cmd, ts_addr, usb_ticket_file);
            return;
        }

        let hub_build = snap
            .engine_updates
            .get("hub_build")
            .and_then(Value::as_u64);
        let skew_detected = snap
            .engine_updates
            .pointer("/fleet_skew/skew_detected")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let oob_ready_count = oob_profiles
            .iter()
            .filter(|p| {
                p.get("ssh_key_configured").and_then(Value::as_bool).unwrap_or(false)
                    || p.get("winrm_cred_configured")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
            })
            .count();
        let connected_count = peers.iter().filter(|p| {
            !compute_peer_staleness(p).0 && p.get("last_tunnel_error").is_none_or(Value::is_null)
        }).count();

        // ====================================================================
        // CARD 1: FLEET ENDPOINT CONTROLS (Overview + Signed Fleet OTA)
        // ====================================================================
        accent_card(ui, ACCENT_CYAN, |ui| {
            section_title(
                ui,
                "Fleet",
                "Connected devices, recovery access and signed updates",
            );
            ui.horizontal_wrapped(|ui| {
                badge(
                    ui,
                    &if snap.online { format!("{connected_count} connected") } else { "Connection status unavailable".to_string() },
                    if !snap.online || connected_count == 0 { TEXT_DIM } else { STATE_OK },
                );
                if !dropped_peers.is_empty() {
                    badge(
                        ui,
                        &format!("{} Offline", dropped_peers.len()),
                        STATE_WARN,
                    );
                }
                badge(
                    ui,
                    &format!("{oob_ready_count} Recovery profiles configured"),
                    if oob_ready_count > 0 { TEXT_MUTED } else { STATE_WARN },
                );
                if let Some(hb) = hub_build {
                    let eng_lbl = if skew_detected {
                        format!("Engine mismatch · hub b{hb}")
                    } else {
                        format!("Hub engine b{hb}")
                    };
                    badge(
                        ui,
                        &eng_lbl,
                        if skew_detected { STATE_WARN } else { TEXT_MUTED },
                    );
                }
            });

            ui.add_space(8.0);
            let fleet_ota_flight = self.backend.is_path_in_flight("/v1/rustmesh/fleet/update");
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        snap.online && !peers.is_empty() && !fleet_ota_flight,
                        primary_button(if fleet_ota_flight {
                            "Updating devices…"
                        } else {
                            "Update all devices"
                        }),
                    )
                    .on_hover_text("Pushes Ed25519 + BLAKE3 verified rustmesh-node binary to all enrolled nodes over encrypted QUIC")
                    .on_disabled_hover_text("Connect at least one enrolled compute node while the Hub is online.")
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Signed QUIC Fleet Update".into(),
                        path: "/v1/rustmesh/fleet/update".into(),
                        body: json!({ "node_id": "all" }),
                        headers: vec![],
                    });
                }
                if fleet_ota_flight {
                    ui.add(egui::Spinner::new().size(13.0));
                }
            });
        });

        ui.add_space(10.0);

        // ====================================================================
        // CARD 2: LIVE ENDPOINT CONTROL MATRIX (Per-Node 1-Click Actions)
        // ====================================================================
        glass_card(ui, |ui| {
            section_title(
                ui,
                "Devices",
                "Inspect connection state and manage each device",
            );

            if peers.is_empty() && dropped_peers.is_empty() {
                ui.label(
                    RichText::new("No devices connected. Open Add Device to enrol one.")
                        .color(TEXT_MUTED),
                );
            }

            // Online enrolled peers (auto-disambiguate duplicate hostnames across devices)
            let deploy_label_inputs: Vec<(String, String, String)> = peers
                .iter()
                .map(|p| {
                    let nid = p.pointer("/node/node_id").and_then(Value::as_str).unwrap_or("node");
                    let host = p.pointer("/node/hostname").and_then(Value::as_str).unwrap_or("");
                    let base = if nid.starts_with("rmnode-") && !host.is_empty() {
                        host.to_string()
                    } else if !host.is_empty() && !nid.eq_ignore_ascii_case(host) {
                        format!("{nid} ({host})")
                    } else {
                        nid.to_string()
                    };
                    let gpu = p
                        .pointer("/node/gpu_model")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    (nid.to_string(), base, gpu)
                })
                .collect();
            let deploy_labels = crate::theme::disambiguate_peer_labels(&deploy_label_inputs);
            for (peer_idx, p) in peers.iter().enumerate() {
                let nid = p.pointer("/node/node_id").and_then(Value::as_str).unwrap_or("node");
                let host = p.pointer("/node/hostname").and_then(Value::as_str).unwrap_or("");
                let disp = deploy_labels
                    .get(peer_idx)
                    .cloned()
                    .unwrap_or_else(|| nid.to_string());
                let gpu = p
                    .pointer("/node/gpu_model")
                    .and_then(Value::as_str)
                    .unwrap_or("GPU");
                let os = p
                    .pointer("/node/os_family")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                let route = p
                    .get("connection_route")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                let rtt = p.pointer("/node/rtt_ms").and_then(Value::as_f64).unwrap_or(0.0);
                let temp = p.get("gpu_temp_c").and_then(Value::as_u64).unwrap_or(0);
                let usable_gb = p
                    .pointer("/node/usable_vram_mib")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0)
                    / 1024.0;
                let total_gb = p
                    .pointer("/node/total_vram_or_uma_mib")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0)
                    / 1024.0;
                let peer_build = p.get("llama_cpp_build").and_then(Value::as_u64);
                let healthy = p.get("last_tunnel_error").is_none_or(Value::is_null);
                let rpc_ready = p
                    .get("local_rpc_tunnel_endpoint")
                    .and_then(Value::as_str)
                    .is_some();
                let remote_ip_owned = p
                    .get("remote_addr")
                    .and_then(Value::as_str)
                    .map(|a| {
                        a.parse::<std::net::SocketAddr>()
                            .map(|sa| sa.ip().to_string())
                            .unwrap_or_else(|_| a.split(':').next().unwrap_or(a).to_string())
                    })
                    .unwrap_or_default();
                let remote_ip = remote_ip_owned.as_str();
                let peer_ts_ip = p
                    .pointer("/system_inventory/tailscale_ipv4")
                    .and_then(Value::as_str);

                let matching_oob = oob_profiles.iter().find(|prof| {
                    let pid = prof.get("node_id").and_then(Value::as_str).unwrap_or("");
                    pid.eq_ignore_ascii_case(nid) || (!host.is_empty() && pid.eq_ignore_ascii_case(host))
                });
                let has_ssh = matching_oob
                    .and_then(|o| o.get("ssh_key_configured").and_then(Value::as_bool))
                    .unwrap_or(false);
                let has_winrm = matching_oob
                    .and_then(|o| o.get("winrm_cred_configured").and_then(Value::as_bool))
                    .unwrap_or(false);

                let build_skewed = match (hub_build, peer_build) {
                    (Some(hb), Some(pb)) => {
                        hb.abs_diff(pb) > rustmesh_core::engine_updater::MAX_TOLERATED_RPC_BUILD_SKEW
                    }
                    (Some(_), None) => true,
                    _ => false,
                };
                let peer_gpu_cnt = p
                    .get("gpus")
                    .or_else(|| p.pointer("/node/gpus"))
                    .or_else(|| p.pointer("/system_inventory/gpus"))
                    .and_then(Value::as_array)
                    .map(Vec::len)
                    .or_else(|| {
                        p.get("gpu_count")
                            .and_then(Value::as_u64)
                            .map(|v| v as usize)
                    })
                    .unwrap_or(1);
                let (peer_stale, peer_hb_age) = compute_peer_staleness(p);

                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            badge(
                                ui,
                                if healthy && !peer_stale {
                                    "Connected"
                                } else if peer_stale {
                                    "Stale"
                                } else {
                                    "Connection error"
                                },
                                if healthy && !peer_stale {
                                    STATE_OK
                                } else if peer_stale {
                                    STATE_WARN
                                } else {
                                    STATE_ERR
                                },
                            );
                            ui.label(RichText::new(&disp).strong().color(TEXT_PRIMARY).size(13.5));
                            ui.label(RichText::new(gpu).color(TEXT_MUTED).size(11.5));
                            let (os_tag, _) = os_tag_style(os);
                            badge(ui, os_tag, TEXT_MUTED);
                            if peer_gpu_cnt > 1 {
                                badge(ui, &format!("{peer_gpu_cnt}x GPU"), TEXT_MUTED);
                            }
                            if peer_stale {
                                let stale_s = rustmesh_core::PEER_HEARTBEAT_STALE_SECS;
                                let st_lbl = peer_hb_age
                                    .map(|a| format!("HB {a}s (>{stale_s}s)"))
                                    .unwrap_or_else(|| format!("STALE >{stale_s}s"));
                                badge(ui, &st_lbl, STATE_WARN);
                            } else if let Some(age) = peer_hb_age {
                                badge(ui, &format!("HB {age}s"), TEXT_MUTED);
                            }
                            if let Some(pb) = peer_build {
                                badge(
                                    ui,
                                    &format!("b{pb}"),
                                    if build_skewed { STATE_WARN } else { TEXT_MUTED },
                                );
                            }
                            if has_ssh && has_winrm {
                                badge(ui, "SSH and WinRM configured", STATE_OK);
                            } else if has_ssh {
                                badge(ui, "SSH configured", STATE_OK);
                            } else if has_winrm {
                                badge(ui, "WinRM configured", STATE_OK);
                            } else {
                                badge(ui, "Recovery not configured", STATE_WARN);
                            }
                        });

                        ui.add_space(3.0);
                        let route_lbl = crate::theme::route_label(route);
                        let mut meta_parts: Vec<String> = Vec::new();
                        if total_gb > 0.01 {
                            meta_parts.push(format!("VRAM: {usable_gb:.1} / {total_gb:.1} GB"));
                        }
                        if temp > 0 {
                            meta_parts.push(format!("{temp}°C"));
                        }
                        if rtt > 0.0 {
                            meta_parts.push(format!("Route: {route_lbl} ({rtt:.2} ms)"));
                        } else {
                            meta_parts.push(format!("Route: {route_lbl}"));
                        }
                        meta_parts.push(format!(
                            "RPC tunnel · {}",
                            if rpc_ready { "Mapped" } else { "Unavailable" }
                        ));
                        ui.label(
                            RichText::new(meta_parts.join("  ·  "))
                                .color(TEXT_DIM)
                                .size(11.0),
                        );

                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add_enabled(snap.online, egui::Button::new("OTA Update").small())
                                .on_hover_text("Push signed Ed25519 + BLAKE3 rustmesh-node binary to this node")
                                .clicked()
                            {
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("OTA Update ({disp})"),
                                    path: "/v1/rustmesh/fleet/update".into(),
                                    body: json!({ "node_id": nid }),
                                    headers: vec![],
                                });
                            }
                            if ui
                                .add_enabled(snap.online, egui::Button::new("Restart RPC").small())
                                .on_hover_text("Cleanly restart this node's loopback ggml-rpc-server over encrypted QUIC")
                                .clicked()
                            {
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("Restart RPC ({disp})"),
                                    path: "/v1/rustmesh/peers/admin".into(),
                                    body: json!({ "node_id": nid, "action": "heal_loopback_rpc" }),
                                    headers: vec![],
                                });
                            }
                            if ui
                                .add_enabled(snap.online, egui::Button::new("Power & NIC Check").small())
                                .on_hover_text("Verify AC zero-sleep power plan and Ethernet/Wi-Fi link hygiene")
                                .clicked()
                            {
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("Power/NIC Check ({disp})"),
                                    path: "/v1/rustmesh/peers/admin".into(),
                                    body: json!({ "node_id": nid, "action": "verify_power_and_nic_hygiene" }),
                                    headers: vec![],
                                });
                            }
                            if ui
                                .add(egui::Button::new("OOB Setup").small())
                                .on_hover_text("Open and scroll directly to this endpoint in the Fleet Operator OOB recovery editor")
                                .clicked()
                            {
                                self.prefill_oob_and_open_operator(
                                    nid,
                                    remote_ip,
                                    peer_ts_ip,
                                    None,
                                    os,
                                    matching_oob,
                                );
                            }
                        });
                    });
                ui.add_space(6.0);
            }

            // Offline / dropped peers with 1-click Auto-Heal & Forget
            for d in &dropped_peers {
                let nid = d.get("node_id").and_then(Value::as_str).unwrap_or("offline-node");
                let disp = d.get("display_name").and_then(Value::as_str).unwrap_or(nid);
                let last_ip = d.get("last_known_ip").and_then(Value::as_str).unwrap_or("");
                let last_mac = d.get("last_known_mac").and_then(Value::as_str);
                let route = d.get("connection_route").and_then(Value::as_str).unwrap_or("unknown");
                let os = d
                    .get("os_family")
                    .and_then(Value::as_str)
                    .unwrap_or(std::env::consts::OS);
                let matching_oob = oob_profiles.iter().find(|prof| {
                    let pid = prof.get("node_id").and_then(Value::as_str).unwrap_or("");
                    pid.eq_ignore_ascii_case(nid) || pid.eq_ignore_ascii_case(disp)
                });

                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, STATE_WARN))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            badge(ui, "Offline", STATE_WARN);
                            ui.label(RichText::new(disp).strong().color(TEXT_PRIMARY).size(13.0));
                            ui.label(
                                RichText::new(format!("Last route: {route} ({last_ip}) · {os}"))
                                    .color(TEXT_MUTED)
                                    .size(11.5),
                            );
                        });
                        ui.add_space(5.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add_enabled(snap.online, egui::Button::new("Auto-Heal Now").small())
                                .on_hover_text("Reset backoff circuit breaker for this node and trigger autonomous diagnostics & OOB recovery immediately")
                                .clicked()
                            {
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("Auto-Heal ({disp})"),
                                    path: "/v1/rustmesh/patrol/run".into(),
                                    body: json!({ "node_id": nid, "force_retry": true }),
                                    headers: vec![],
                                });
                            }
                            if ui.add(egui::Button::new("OOB Setup").small()).clicked() {
                                self.prefill_oob_and_open_operator(
                                    nid,
                                    last_ip,
                                    None,
                                    last_mac,
                                    os,
                                    matching_oob,
                                );
                            }
                            if ui
                                .add_enabled(snap.online, danger_button("Forget Node").small())
                                .on_hover_text("Remove this offline peer from known-peer tracking")
                                .clicked()
                            {
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("Forget Peer ({disp})"),
                                    path: "/v1/rustmesh/operator/known-peers/forget".into(),
                                    body: json!({ "node_id": nid }),
                                    headers: vec![],
                                });
                            }
                        });
                    });
                ui.add_space(6.0);
            }
        });
    }
}
