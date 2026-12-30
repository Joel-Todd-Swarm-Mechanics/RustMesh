//! Config, Boot Persistence & Live Audit Log view for RustMesh Studio.

use std::time::{Duration, Instant};

use egui::{RichText, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::theme::{
    accent_card, badge, glass_card, primary_button, section_title, ACCENT_CYAN, ACCENT_VIOLET,
    BRAND_COPPER, STATE_ERR, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::RustMeshStudioApp;


/// A form retains its draft until its particular save is confirmed.
#[derive(Default)]
pub(crate) struct SettingsSave {
    submitted: Option<SettingsSubmission>,
    pub(crate) feedback: Option<String>,
}

struct SettingsSubmission {
    started: Instant,
    endpoint: String,
    path: String,
    label: String,
    expected: Value,
    complete_draft: bool,
}

impl SettingsSave {
    pub(crate) fn pending(&self) -> bool { self.submitted.is_some() }

    pub(crate) fn begin(&mut self, backend: &crate::api::StudioBackend, path: &str, label: &str, expected: Value, complete_draft: bool) {
        self.submitted = Some(SettingsSubmission { started: Instant::now(), endpoint: backend.base_url().to_string(), path: path.to_string(), label: label.to_string(), expected, complete_draft });
        self.feedback = None;
    }

    pub(crate) fn observe(&mut self, backend: &crate::api::StudioBackend, snap: &ClusterLiveSnapshot, readback: Option<&Value>, current: &Value) -> Option<bool> {
        let SettingsSubmission { started, endpoint, path, label, expected, complete_draft } = self.submitted.as_ref()?;
        if backend.base_url() != endpoint {
            self.submitted = None;
            self.feedback = Some("Hub changed. Review the retained settings before saving.".into());
            return Some(false);
        }
        let receipt = backend.completion_since(path, label, *started);
        if receipt.as_ref().is_some_and(|(ok, state)| !ok || state == "failed") {
            self.submitted = None;
            self.feedback = Some("Save failed. Your changes are retained for retry.".into());
            return Some(false);
        }
        let confirmed = receipt.as_ref().is_some_and(|(ok, state)| *ok && state == "verified");
        let fresh = snap.online && snap.last_ws_frame_at.is_some_and(|at| at >= *started && at.elapsed() <= Duration::from_secs(5));
        let mut public_expected = expected.clone();
        let secret_changed = public_expected.as_object_mut().and_then(|o| o.remove("hmac_secret")).is_some_and(|s| !s.is_null());
        let observed = fresh && !secret_changed && readback.is_some_and(|actual| settings_values_match(&public_expected, actual));
        if confirmed || observed {
            let clean = *complete_draft && settings_values_match(expected, current);
            self.submitted = None;
            self.feedback = Some(if clean { "Settings confirmed by the hub." } else { "Submitted settings confirmed. Review any remaining changes." }.into());
            return Some(clean);
        }
        None
    }

    pub(crate) fn abandon(&mut self) { self.submitted = None; self.feedback = None; }
}

fn settings_values_match(expected: &Value, actual: &Value) -> bool {
    match (expected, actual) {
        (Value::Object(want), Value::Object(have)) => want.iter().all(|(key, value)| have.get(key).is_some_and(|found| settings_values_match(value, found))),
        (Value::Number(want), Value::Number(have)) => want.as_f64().zip(have.as_f64()).is_some_and(|(a,b)| (a-b).abs() <= 0.00001 * a.abs().max(1.0)),
        _ => expected == actual,
    }
}

fn parse_endpoint_host_port(url_or_addr: &str) -> (String, Option<u16>) {
    let trimmed = url_or_addr.trim();
    let stripped = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let authority = stripped.split('/').next().unwrap_or("");
    if let Some(rest) = authority.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            let host = rest[..end].to_string();
            let port = rest[end + 1..]
                .strip_prefix(':')
                .and_then(|p| p.parse::<u16>().ok());
            return (host, port);
        }
    }
    if let Some((h, p)) = authority.rsplit_once(':') {
        if let Ok(port) = p.parse::<u16>() {
            return (h.to_string(), Some(port));
        }
    }
    (authority.to_string(), None)
}

impl RustMeshStudioApp {


    pub(crate) fn reconcile_settings_saves(&mut self, snap: &ClusterLiveSnapshot) {
        let ft = self.freetoken_settings_payload();
        if self.ft_save.observe(&self.backend, snap, snap.patrol.pointer("/patrol/thresholds/freetoken"), &ft) == Some(true) {
            self.ft_dirty = false;
        }
        let hook = self.alert_webhook_payload();
        if self.webhook_save.observe(&self.backend, snap, snap.compute_state.pointer("/security_summary/alert_webhook"), &hook) == Some(true) {
            self.webhook_dirty = false;
            self.webhook_secret.clear();
        }
        let operator = self.operator_settings_payload();
        if self.op_save.observe(&self.backend, snap, snap.patrol.pointer("/patrol/thresholds"), &operator) == Some(true) {
            self.op_thresholds_dirty = false;
        }
    }

    pub(crate) fn freetoken_settings_payload(&self) -> Value {
        json!({
            "experimental_enabled": self.ft_experimental_enabled, "release_stage": self.ft_release_stage,
            "default_moe_strategy": self.ft_moe_strategy, "memory_ratio": self.ft_memory_ratio,
            "host_ram_reserve_gb": self.ft_host_ram_reserve_gb, "kv_reserve_tokens": self.ft_kv_reserve_tokens,
            "loopback_port": self.ft_loopback_port, "wsl_bridge_enabled": self.ft_wsl_bridge_enabled,
            "wsl_distro": self.ft_wsl_distro, "auto_spec_sidecar": self.ft_auto_spec_sidecar,
            "auto_host_embed_low_vram": self.ft_auto_host_embed_low_vram, "enable_prefill_hit_d2d": self.ft_enable_prefill_hit_d2d,
            "enable_timings_and_cache_report": self.ft_enable_timings_report, "kv_cache_dtype": self.ft_kv_cache_dtype,
            "tp_size": self.ft_tp_size, "native_windows_qstar_fallback": self.ft_native_qstar_fallback
        })
    }

    // A loopback URL can be a tunnel to another OS. Only use the workstation's
    // file APIs for a matching local hub. Other paths are checked by the hub.
    pub(crate) fn hub_files_are_local(&self, snap: &ClusterLiveSnapshot) -> bool {
        let (host, port) = parse_endpoint_host_port(self.backend.base_url());
        let (_, configured) = parse_endpoint_host_port(&self.daemon_cfg.http_bind);
        let loopback = host.eq_ignore_ascii_case("localhost")
            || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
        let os = snap.compute_state.get("os_family")
            .or_else(|| snap.compute_state.pointer("/local_host/os_family"))
            .and_then(Value::as_str);
        snap.online && loopback && port.is_some() && port == configured
            && os.is_some_and(|v| v.eq_ignore_ascii_case(std::env::consts::OS))
    }

    pub(crate) fn render_config_and_audit_tab(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        self.reconcile_settings_saves(snap);
        self.sync_app_update_status_from_snapshot(snap);
        self.sync_freetoken_settings_from_snapshot(snap);
        self.sync_webhook_settings(snap);
        if let Some(rx) = self.pending_boot_persistence_rx.take() {
            match rx.try_recv() {
                Ok((was_mutation, Ok(updated))) => {
                    self.boot_persistence = updated;
                    if was_mutation {
                        let status_word = if self.boot_persistence.enabled {
                            "ENABLED"
                        } else {
                            "DISABLED"
                        };
                        self.backend.show_toast(&format!(
                            "Boot persistence {status_word}: {}",
                            self.boot_persistence.detail
                        ));
                    }
                }
                Ok((_, Err(err))) => {
                    self.backend.report_ui_error("boot-persistence", &err);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.pending_boot_persistence_rx = Some(rx);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {}
            }
        }
        if !self.boot_persistence_loaded {
            self.boot_persistence_loaded = true;
            let ctx = ui.ctx().clone();
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let st = crate::autostart::probe_hub_boot_persistence();
                let _ = tx.send((false, Ok(st)));
                ctx.request_repaint();
            });
            self.pending_boot_persistence_rx = Some(rx);
        }

        match self.page(crate::NavTab::ConfigAndAudit) {
            crate::Page::Tuning => return self.render_tuning(ui, snap),
            crate::Page::Runtime => return self.render_runtime(ui, snap),
            crate::Page::Mcp => return self.render_mcp_agents_page(ui, snap),
            crate::Page::Security => return self.render_enterprise_security_card(ui, snap),
            crate::Page::Activity => return self.render_activity(ui),
            _ => {}
        }

        let hub_os = snap
            .compute_state
            .get("os_family")
            .or_else(|| snap.compute_state.pointer("/local_host/os_family"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let local_hub_online = self.hub_files_are_local(snap);
        let is_remote_hub = snap.online && !local_hub_online;

        if is_remote_hub {
            accent_card(ui, ACCENT_VIOLET, |ui| {
                ui.horizontal_wrapped(|ui| {
                    badge(ui, "Separate hub endpoint", ACCENT_VIOLET);
                    ui.label(
                        RichText::new(&self.backend.base_url)
                            .color(TEXT_PRIMARY)
                            .monospace()
                            .strong()
                            .size(12.0),
                    );
                    if !hub_os.is_empty() {
                        badge(ui, &format!("HUB OS: {}", hub_os.to_ascii_uppercase()), TEXT_MUTED);
                    }
                    badge(
                        ui,
                        &format!("LOCAL STUDIO: {}", std::env::consts::OS.to_ascii_uppercase()),
                        TEXT_MUTED,
                    );
                });
                ui.add_space(3.0);
                ui.label(
                    RichText::new(
                        "Studio cannot confirm this hub is local. Startup and launcher settings apply to this workstation.",
                    )
                    .color(TEXT_MUTED)
                    .size(11.5),
                );
            });
            ui.add_space(10.0);
        }

        // 1. OS Startup (always interactive, works online or offline)
        let external_hub_service_active = local_hub_online && !self.backend.has_owned_daemon();
        glass_card(ui, |ui| {
            section_title(
                ui,
                if is_remote_hub {
                    "Local startup"
                } else {
                    "Startup"
                },
                "Configure automatic startup on this workstation",
            );
            ui.horizontal_wrapped(|ui| {
                if self.boot_persistence.enabled {
                    badge(ui, "Startup enabled", STATE_OK);
                } else if external_hub_service_active {
                    badge(ui, "Separate hub running", ACCENT_CYAN);
                } else if is_remote_hub {
                    badge(ui, "Local startup disabled", TEXT_MUTED);
                } else {
                    badge(ui, "Manual startup", TEXT_MUTED);
                }
            });
            ui.add_space(4.0);
            let mut desired_persist = self.boot_persistence.enabled;
            let changed = ui
                .add_enabled(
                    self.pending_boot_persistence_rx.is_none(),
                    egui::Checkbox::new(
                        &mut desired_persist,
                        "Start RustMesh Hub automatically on PC boot & reboot (supervised crash/hang recovery)",
                    ),
                )
                .changed();
            if changed {
                if desired_persist {
                    if let Some(resolved) = crate::deploy::resolve_hub_binary_path(
                        "rustmesh-daemon",
                        Some(self.daemon_cfg.binary_path.trim()),
                    ) {
                        self.daemon_cfg.binary_path = resolved.display().to_string();
                    }
                }
                let cfg_clone = self.daemon_cfg.clone();
                let ctx = ui.ctx().clone();
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let res = crate::autostart::set_hub_boot_persistence(desired_persist, &cfg_clone);
                    let _ = tx.send((true, res));
                    ctx.request_repaint();
                });
                self.pending_boot_persistence_rx = Some(rx);
            }
            let detail_msg = if !self.boot_persistence.enabled && external_hub_service_active {
                format!(
                    "A hub is already online at {}. Startup applies to this user profile.",
                    self.backend.base_url
                )
            } else {
                self.boot_persistence.detail.clone()
            };
            let mech_trimmed = self.boot_persistence.mechanism.trim();
            let status_line = if mech_trimmed.is_empty() {
                if detail_msg.trim().is_empty() {
                    "Startup status unavailable".to_string()
                } else {
                    format!("Status: {detail_msg}")
                }
            } else {
                format!("Mechanism: {mech_trimmed}  ·  Status: {detail_msg}")
            };
            ui.label(
                RichText::new(status_line)
                    .color(if self.boot_persistence.enabled || external_hub_service_active {
                        STATE_OK
                    } else {
                        TEXT_MUTED
                    })
                    .size(11.5),
            );
        });

        ui.add_space(10.0);

        // 2. RustMesh App Updates (GitHub Releases checker & safe staged updater)
        self.render_app_updates_card(ui, snap);

        ui.add_space(10.0);

        // 3. Local Hub Launch Configuration & Service Status (zero duplicates; GPU protection controls live in Fleet Operator)
        glass_card(ui, |ui| {
            section_title(
                ui,
                if is_remote_hub {
                    "Local hub launcher"
                } else {
                    "Hub configuration"
                },
                "Local executable and storage settings. Stop the local hub to edit.",
            );
            ui.horizontal_wrapped(|ui| {
                if is_remote_hub {
                    badge(ui, "Remote hub endpoint · LOCAL LAUNCHER SEPARATE", ACCENT_VIOLET);
                } else if local_hub_online {
                    badge(
                        ui,
                        if self.backend.has_owned_daemon() { "Managed by Studio" } else { "Separate process" },
                        STATE_OK,
                    );
                } else {
                    badge(ui, "HUB STOPPED · EDITABLE", STATE_WARN);
                }
            });
            let cfg_input_w = (ui.available_width() - 160.0).clamp(180.0, 500.0);
            let cfg_browse_w = (cfg_input_w - 88.0).max(160.0);
            ui.add_enabled_ui(!local_hub_online, |ui| {
                egui::Grid::new("daemon_cfg_grid")
                    .num_columns(2)
                    .spacing([14.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Hub Binary:");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.daemon_cfg.binary_path)
                                    .desired_width(cfg_browse_w),
                            );
                            if ui.small_button("Browse...").clicked() {
                                let cur = self.daemon_cfg.binary_path.clone();
                                let sd = self.daemon_cfg.shard_dir.clone();
                                self.model_picker.open_browser(
                                    crate::model_picker::PickerTarget::HubBinaryFile,
                                    &cur,
                                    &sd,
                                    snap,
                                );
                            }
                        });
                        ui.end_row();
                        ui.label("Local API Address:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.daemon_cfg.http_bind)
                                .desired_width(cfg_input_w),
                        );
                        ui.end_row();
                        ui.label("Encrypted QUIC Mesh:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.daemon_cfg.quic_bind)
                                .desired_width(cfg_input_w),
                        );
                        ui.end_row();
                        ui.label("Multi-Node Mesh:");
                        ui.checkbox(
                            &mut self.daemon_cfg.enable_lan_mesh,
                            "Enable LAN & Tailscale Node Pooling",
                        );
                        ui.end_row();
                        ui.label("Cluster Name:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.daemon_cfg.cluster_id)
                                .desired_width(cfg_input_w),
                        );
                        ui.end_row();
                        ui.label("Shard Cache Directory:");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.daemon_cfg.shard_dir)
                                    .desired_width((cfg_browse_w - 15.0).max(150.0)),
                            );
                            if ui.small_button("Browse Folder...").clicked() {
                                let cur = self.daemon_cfg.shard_dir.clone();
                                self.model_picker.open_browser(
                                    crate::model_picker::PickerTarget::HubShardCacheDir,
                                    &cur,
                                    &cur,
                                    snap,
                                );
                            }
                        });
                        ui.end_row();
                        ui.label("Local Inference Upstream:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.daemon_cfg.upstream_openai_base)
                                .desired_width(cfg_input_w),
                        );
                        ui.end_row();
                    });
            });
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                if !local_hub_online && ui.button("Launch Local Hub").clicked() {
                    if let Some(resolved) = crate::deploy::resolve_hub_binary_path(
                        "rustmesh-daemon",
                        Some(self.daemon_cfg.binary_path.trim()),
                    ) {
                        self.daemon_cfg.binary_path = resolved.display().to_string();
                    }
                    if let Err(e) = self.backend.start_local_daemon_explicit(&self.daemon_cfg) {
                        self.backend.report_ui_error(&self.daemon_cfg.binary_path, &e);
                    }
                }
                if self.backend.has_owned_daemon() && ui.button("Stop Studio-Owned Hub").clicked() {
                    let _ = self.backend.stop_owned_daemon();
                }
            });
            if local_hub_online && !self.backend.has_owned_daemon() {
                ui.label(
                    RichText::new("A separate hub process is running. Manage GPU limits and automatic recovery in Fleet health.")
                        .color(STATE_OK)
                        .size(11.5),
                );
            }
        });
    }

    pub(crate) fn render_app_updates_card(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        let info = self.app_update_status.clone();
        let update_available = info.as_ref().is_some_and(|u| u.update_available);
        let check_in_flight = self.backend.is_path_in_flight("/v1/rustmesh/app/updates");
        let stage_in_flight = self
            .backend
            .is_path_in_flight("/v1/rustmesh/app/updates/stage");

        let body = |ui: &mut Ui, app: &mut Self| {
            section_title(
                ui,
                "RustMesh App Updates",
                "Check GitHub Releases and stage verified application updates",
            );

            let current_ver = info
                .as_ref()
                .map(|u| u.display_current_version())
                .unwrap_or_else(|| format!("v{}", env!("CARGO_PKG_VERSION")));
            let status_low = info
                .as_ref()
                .map(|u| u.status.trim().to_ascii_lowercase())
                .unwrap_or_default();
            let latest_display = info
                .as_ref()
                .and_then(|u| u.display_latest_label())
                .unwrap_or_else(|| {
                    if status_low == "no_release_published_yet" {
                        "None published yet".to_string()
                    } else if info.is_some() {
                        "Unavailable".to_string()
                    } else {
                        "Not checked yet".to_string()
                    }
                });

            ui.horizontal_wrapped(|ui| {
                if update_available {
                    badge(
                        ui,
                        &format!("Update available ({latest_display})"),
                        BRAND_COPPER,
                    );
                } else if status_low == "up_to_date" {
                    badge(ui, "Up to date", STATE_OK);
                } else if status_low == "no_release_published_yet" {
                    badge(ui, "No release published yet", TEXT_MUTED);
                } else if status_low == "offline_or_unreachable" {
                    badge(ui, "GitHub unreachable", STATE_WARN);
                } else if status_low.starts_with("fail")
                    || status_low.starts_with("error")
                    || status_low == "check_failed"
                {
                    badge(ui, "Update check failed", STATE_ERR);
                } else if !status_low.is_empty() {
                    badge(ui, &status_low, TEXT_MUTED);
                } else if !snap.online {
                    badge(ui, "Connect hub to check updates", TEXT_MUTED);
                } else if check_in_flight {
                    badge(ui, "Checking GitHub Releases", ACCENT_CYAN);
                } else {
                    badge(ui, "Not checked yet", TEXT_MUTED);
                }
            });

            ui.add_space(6.0);
            egui::Grid::new("app_updates_info_grid")
                .num_columns(2)
                .spacing([14.0, 4.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("Current Version:").color(TEXT_MUTED).size(11.5));
                    ui.label(
                        RichText::new(&current_ver)
                            .color(TEXT_PRIMARY)
                            .monospace()
                            .strong()
                            .size(11.5),
                    );
                    ui.end_row();

                    ui.label(
                        RichText::new("Latest GitHub Release:")
                            .color(TEXT_MUTED)
                            .size(11.5),
                    );
                    ui.label(
                        RichText::new(&latest_display)
                            .color(if update_available {
                                BRAND_COPPER
                            } else {
                                TEXT_PRIMARY
                            })
                            .monospace()
                            .strong()
                            .size(11.5),
                    );
                    ui.end_row();

                    if let Some(ref u) = info {
                        if !u.asset_name.is_empty() {
                            ui.label(RichText::new("Release Asset:").color(TEXT_MUTED).size(11.5));
                            ui.label(
                                RichText::new(&u.asset_name)
                                    .color(TEXT_MUTED)
                                    .monospace()
                                    .size(11.0),
                            );
                            ui.end_row();
                        }
                        if !u.checked_at_utc.is_empty() {
                            ui.label(RichText::new("Last Checked:").color(TEXT_MUTED).size(11.5));
                            ui.label(
                                RichText::new(&u.checked_at_utc)
                                    .color(TEXT_DIM)
                                    .monospace()
                                    .size(11.0),
                            );
                            ui.end_row();
                        }
                    }
                });

            if let Some(ref u) = info {
                if !u.message.is_empty() {
                    ui.add_space(4.0);
                    let msg_color = if status_low.starts_with("fail")
                        || status_low.starts_with("error")
                        || status_low == "check_failed"
                    {
                        STATE_ERR
                    } else if status_low == "offline_or_unreachable" {
                        STATE_WARN
                    } else if update_available {
                        TEXT_PRIMARY
                    } else {
                        TEXT_MUTED
                    };
                    ui.label(RichText::new(&u.message).color(msg_color).size(11.5));
                }
            }

            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                let check_lbl = if check_in_flight {
                    "Checking..."
                } else {
                    "Check for App Updates"
                };
                if ui
                    .add_enabled(snap.online && !check_in_flight, egui::Button::new(check_lbl))
                    .on_hover_text("Force a live check against GitHub Releases via the Hub daemon.")
                    .on_disabled_hover_text("Start or connect to the Hub daemon first to check for app updates.")
                    .clicked()
                {
                    app.backend
                        .dispatch(StudioAction::CheckAppUpdates { force: true });
                }
                if check_in_flight {
                    ui.add(egui::Spinner::new().size(13.0));
                }

                if let Some(ref u) = info {
                    if u.update_available {
                        let stage_lbl = if stage_in_flight {
                            "Staging Update..."
                        } else {
                            "Download & Stage Update"
                        };
                        if ui
                            .add_enabled(
                                snap.online && !stage_in_flight,
                                primary_button(stage_lbl),
                            )
                            .on_hover_text(
                                "Download, verify, and stage the latest RustMesh release for restart swap.",
                            )
                            .on_disabled_hover_text(
                                "Connect to the Hub daemon and wait for active staging to finish.",
                            )
                            .clicked()
                        {
                            app.backend.dispatch(StudioAction::PostJson {
                                label: "Download & Stage Update".to_string(),
                                path: "/v1/rustmesh/app/updates/stage".to_string(),
                                body: json!({
                                    "tag": u.latest_tag,
                                    "version": u.latest_version,
                                    "asset_name": u.asset_name,
                                }),
                                headers: vec![],
                            });
                        }
                        if stage_in_flight {
                            ui.add(egui::Spinner::new().size(13.0));
                        }
                    }

                    if u.has_safe_github_release_url()
                        && ui
                            .button("Open Release Notes")
                            .on_hover_text(&u.release_url)
                            .clicked()
                    {
                        match crate::api::open_github_release_url(&u.release_url) {
                            Ok(()) => {
                                app.backend.record_local_action(
                                    "Open Release Notes",
                                    "open-release-notes",
                                    true,
                                    &format!("Opened {}", u.release_url),
                                );
                            }
                            Err(err) => {
                                app.backend.report_ui_error("open-release-notes", &err);
                            }
                        }
                    }
                }
            });

            if check_in_flight {
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Contacting Hub to check GitHub Releases...")
                        .color(ACCENT_CYAN)
                        .size(11.0),
                );
            } else if stage_in_flight {
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Downloading and staging verified RustMesh release archive...")
                        .color(BRAND_COPPER)
                        .size(11.0),
                );
            } else if let Some(out) = app
                .backend
                .last_outcome_snapshot(Duration::from_secs(30))
                .filter(|o| {
                    o.path == "/v1/rustmesh/app/updates"
                        || o.path == "/v1/rustmesh/app/updates/stage"
                })
            {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(&out.message)
                        .color(if out.ok { STATE_OK } else { STATE_ERR })
                        .size(11.0),
                );
            }
        };

        if update_available {
            accent_card(ui, BRAND_COPPER, |ui| body(ui, self));
        } else {
            glass_card(ui, |ui| body(ui, self));
        }
    }

    fn render_tuning(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        let hub_is_windows = crate::hub_is_windows(snap);
        accent_card(ui, ACCENT_VIOLET, |ui| {
            let ft_avail = snap
                .compute_state
                .pointer("/available_engines/freetoken")
                .unwrap_or(&Value::Null);
            let native_ready = ft_avail
                .get("native_binary")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let wsl_ready = ft_avail
                .get("wsl2_cuda_bridge_ready")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let ft_is_ga = self.ft_release_stage.eq_ignore_ascii_case("ga");
            section_title(
                ui,
                if ft_is_ga {
                    "FreeToken engine"
                } else {
                    "FreeToken engine · experimental"
                },
                "Configure GPU and host-memory execution",
            );
            ui.horizontal_wrapped(|ui| {
                if ft_is_ga {
                    badge(ui, "GA", STATE_OK);
                } else {
                    badge(ui, "EXPERIMENTAL", STATE_WARN);
                }
                badge(
                    ui,
                    if self.ft_experimental_enabled {
                        "ENABLED"
                    } else {
                        "DISABLED"
                    },
                    if self.ft_experimental_enabled {
                        STATE_OK
                    } else {
                        TEXT_DIM
                    },
                );
                if native_ready {
                    badge(ui, "FREETOKEN CLI DETECTED", STATE_OK);
                } else if hub_is_windows && wsl_ready && self.ft_wsl_bridge_enabled {
                    badge(ui, "WSL2 CUDA BRIDGE READY", ACCENT_CYAN);
                } else if ft_avail.get("default_backend").and_then(Value::as_str) == Some("llama_server") {
                    badge(ui, "GPU + RAM · llama-server fallback", ACCENT_CYAN);
                } else {
                    badge(ui, "No active launch route", TEXT_DIM);
                }
                if !ft_is_ga {
                    badge(ui, "OPTIONAL ENGINE", TEXT_MUTED);
                }
                if self.ft_save.pending() { badge(ui, "Awaiting hub confirmation", ACCENT_CYAN); }
                else if self.ft_dirty { badge(ui, "Unsaved changes", STATE_WARN); }
                if let Some(message) = &self.ft_save.feedback { ui.label(RichText::new(message).color(TEXT_MUTED)); }
            });

            ui.add_space(4.0);
            ui.add_enabled_ui(snap.online, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(
                            &mut self.ft_experimental_enabled,
                            RichText::new(if ft_is_ga {
                                "Enable FreeToken Integration"
                            } else {
                                "Enable Experimental FreeToken Integration"
                            })
                            .color(TEXT_PRIMARY)
                            .strong(),
                        )
                        .changed()
                    {
                        self.ft_dirty = true;
                    }
                    if ui
                        .checkbox(
                            &mut self.ft_auto_spec_sidecar,
                            "Auto-Pair MTP / DFlash / DSpark",
                        )
                        .on_hover_text(
                            "Automatically pairs matching mtp-*.gguf (mtp), *dflash*.gguf (dflash), and *dspark*.gguf / Inkling-2 (dspark) draft accelerators",
                        )
                        .changed()
                    {
                        self.ft_dirty = true;
                    }
                    if ui
                        .checkbox(
                            &mut self.ft_native_qstar_fallback,
                            "Allow llama-server for GPU + RAM",
                        )
                        .on_hover_text(
                            "When the FreeToken CLI is unavailable, use the installed llama-server. Expert caching depends on the model and engine options.",
                        )
                        .changed()
                    {
                        self.ft_dirty = true;
                    }
                    if hub_is_windows
                        && ui
                            .checkbox(
                                &mut self.ft_wsl_bridge_enabled,
                                "Windows WSL2 CUDA Bridge",
                            )
                            .on_hover_text(
                                "Automatically bridges `ft serve` through WSL2 Linux CUDA on Windows when native ft.exe is absent",
                            )
                            .changed()
                    {
                        self.ft_dirty = true;
                    }
                    if ui
                        .checkbox(
                            &mut self.ft_auto_host_embed_low_vram,
                            "Low-VRAM Host RAM Embeddings",
                        )
                        .on_hover_text(
                            "Places large token & per-layer embedding tables (--embed-weights host) in pinned host RAM on <= 12 GB GPUs for any model family",
                        )
                        .changed()
                    {
                        self.ft_dirty = true;
                    }
                    if ui
                        .checkbox(
                            &mut self.ft_enable_prefill_hit_d2d,
                            "CUDA 13 Prefill Hit D2D",
                        )
                        .changed()
                    {
                        self.ft_dirty = true;
                    }
                    if ui
                        .checkbox(
                            &mut self.ft_enable_timings_report,
                            "Cache & Timings Report",
                        )
                        .changed()
                    {
                        self.ft_dirty = true;
                    }
                });

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Default MoE Strategy:").color(TEXT_MUTED).size(11.5));
                    for (key, lbl) in [
                        ("auto", "Auto (q* Optimal)"),
                        ("hybrid", "Hybrid (CPU + PCIe + GPU)"),
                        ("fused", "Fused (100% VRAM / UMA)"),
                        ("offload", "Offload (PCIe Stream)"),
                        ("cpu", "CPU Experts"),
                    ] {
                        let selected = self.ft_moe_strategy.eq_ignore_ascii_case(key);
                        if ui.selectable_label(selected, lbl).clicked() && !selected {
                            self.ft_moe_strategy = key.to_string();
                            self.ft_dirty = true;
                        }
                    }
                });
                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("KV Dtype:").color(TEXT_MUTED).size(11.5));
                    for (kvd, klbl) in [
                        ("auto", "Auto"),
                        ("fp8", "FP8"),
                        ("nvfp4", "NVFP4"),
                        ("bf16", "BF16"),
                    ] {
                        let sel = self.ft_kv_cache_dtype.eq_ignore_ascii_case(kvd);
                        if ui.selectable_label(sel, klbl).clicked() && !sel {
                            self.ft_kv_cache_dtype = kvd.to_string();
                            self.ft_dirty = true;
                        }
                    }
                    ui.add_space(12.0);
                    ui.label(RichText::new("Local TP:").color(TEXT_MUTED).size(11.5));
                    if ui
                        .add(
                            egui::DragValue::new(&mut self.ft_tp_size)
                                .speed(0.2)
                                .range(1..=16)
                                .suffix(" GPU"),
                        )
                        .on_hover_text(
                            "FreeToken v0.2.5 `--tp-size N` local multi-GPU tensor parallelism across host GPUs",
                        )
                        .changed()
                    {
                        self.ft_dirty = true;
                    }
                });

                ui.add_space(6.0);
                egui::Grid::new("freetoken_exp_cfg_grid")
                    .num_columns(4)
                    .spacing([16.0, 8.0])
                    .show(ui, |ui| {
                        ui.label("VRAM Memory Ratio:");
                        if ui
                            .add(
                                egui::Slider::new(&mut self.ft_memory_ratio, 0.15..=0.95)
                                    .step_by(0.01)
                                    .fixed_decimals(2),
                            )
                            .on_hover_text("Upstream `ft serve --memory-ratio` (click number to type exact ratio; capped automatically below live safe VRAM)")
                            .changed()
                        {
                            self.ft_dirty = true;
                        }
                        ui.label("Zero-Swap OS RAM Cushion:");
                        if ui
                            .add(
                                egui::Slider::new(&mut self.ft_host_ram_reserve_gb, 1.0..=64.0)
                                    .step_by(0.5)
                                    .suffix(" GB"),
                            )
                            .on_hover_text("Untouched physical RAM cushion reserved for OS + desktop apps (click value to enter exact GB from 1 to 64 GB)")
                            .changed()
                        {
                            self.ft_dirty = true;
                        }
                        ui.end_row();

                        ui.label("KV Reserve Token Floor:");
                        if ui
                            .add(
                                egui::DragValue::new(&mut self.ft_kv_reserve_tokens)
                                    .speed(256.0)
                                    .range(1_024..=4_194_304)
                                    .suffix(" tok"),
                            )
                            .on_hover_text("Upstream `ft serve --kv-reserve-tokens` reserved before `--moe-cache-auto` fills VRAM with hot experts")
                            .changed()
                        {
                            self.ft_dirty = true;
                        }
                        if hub_is_windows {
                            ui.label("Loopback Port / WSL Distro:");
                        } else {
                            ui.label("Loopback Port:");
                        }
                        ui.horizontal(|ui| {
                            if ui
                                .add(
                                    egui::DragValue::new(&mut self.ft_loopback_port)
                                        .speed(1.0)
                                        .range(1_024..=65_535),
                                )
                                .changed()
                            {
                                self.ft_dirty = true;
                            }
                            if hub_is_windows
                                && ui
                                    .add(
                                        egui::TextEdit::singleline(&mut self.ft_wsl_distro)
                                            .desired_width(110.0)
                                            .hint_text("Ubuntu"),
                                    )
                                    .on_hover_text("Target WSL2 Linux distribution name for Windows WSL2 CUDA Bridge")
                                    .changed()
                            {
                                self.ft_dirty = true;
                            }
                        });
                        ui.end_row();

                        ui.label("Magnitude 3-Tier Port:");
                        ui.add(
                            egui::DragValue::new(&mut self.magnitude_port)
                                .speed(1.0)
                                .range(1_024..=65_535),
                        )
                        .on_hover_text("Loopback port used for Magnitude 3-tier NVMe MoE planning & attach");
                        ui.label("");
                        ui.label("");
                        ui.end_row();
                    });
            });

            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(snap.online && !self.backend.is_path_in_flight("/v1/rustmesh/engines/freetoken/config"), crate::theme::primary_button(if self.backend.is_path_in_flight("/v1/rustmesh/engines/freetoken/config") { "Saving settings…" } else { "Save FreeToken Settings" }))
                    .on_disabled_hover_text("Start the Hub daemon first to persist FreeToken settings.")
                    .clicked()
                {
                    self.ft_dirty = true;
                    let body = self.freetoken_settings_payload();
                    self.ft_save.begin(&self.backend, "/v1/rustmesh/engines/freetoken/config", "Save FreeToken Settings", body.clone(), true);
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Save FreeToken Settings".into(),
                        path: "/v1/rustmesh/engines/freetoken/config".into(),
                        body,
                        headers: vec![],
                    });
                }
                if ui
                    .add_enabled(snap.online && !self.backend.is_path_in_flight("/v1/rustmesh/engines/freetoken/config"), egui::Button::new("Reset Defaults"))
                    .on_disabled_hover_text("Start the Hub daemon first to reset persisted FreeToken settings.")
                    .clicked()
                {
                    // GUI-P2-07: Reset all `ft_*` fields immediately in memory as well
                    self.ft_experimental_enabled = true;
                    self.ft_release_stage = "experimental".to_string();
                    self.ft_moe_strategy = "auto".to_string();
                    self.ft_memory_ratio = 0.82;
                    self.ft_host_ram_reserve_gb = 4.5;
                    self.ft_kv_reserve_tokens = 8_192;
                    self.ft_loopback_port = 1_919;
                    self.magnitude_port = 10_100;
                    self.ft_wsl_bridge_enabled = true;
                    self.ft_wsl_distro = "Ubuntu".to_string();
                    self.ft_auto_spec_sidecar = true;
                    self.ft_auto_host_embed_low_vram = true;
                    self.ft_enable_prefill_hit_d2d = true;
                    self.ft_enable_timings_report = true;
                    self.ft_kv_cache_dtype = "auto".to_string();
                    self.ft_tp_size = 1;
                    self.ft_native_qstar_fallback = true;
                    self.ft_dirty = true;
                    self.ft_save.begin(&self.backend, "/v1/rustmesh/engines/freetoken/config", "Reset FreeToken Defaults", self.freetoken_settings_payload(), true);
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Reset FreeToken Defaults".into(),
                        path: "/v1/rustmesh/engines/freetoken/config".into(),
                        body: json!({ "reset_to_default": true }),
                        headers: vec![],
                    });
                }
            });

            ui.add_space(4.0);
            ui.label(
                RichText::new(if ft_is_ga {
                    "Release status: FreeToken q* bandwidth-adaptive MoE co-execution is promoted to General Availability (GA)."
                } else {
                    "Experimental status: FreeToken q* bandwidth-adaptive MoE co-execution is shipped as an opt-in experimental tier and will graduate to core default status after community multi-OS validation."
                })
                .color(TEXT_DIM)
                .size(11.0),
            );
        });
    }

    fn render_runtime(&self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        if snap.online && snap.runtime_telemetry.get("zero_wedge_healthy").and_then(Value::as_bool).is_some()
            && ["livez_max_us", "event_loop_lag_max_ms", "event_loop_stalls_over_50ms",
                "http_slow_control_requests_total", "http_requests_total", "uptime_secs"].iter()
                .all(|key| snap.runtime_telemetry["summary"].get(*key).and_then(Value::as_u64).is_some()) {
            let rt_sum = &snap.runtime_telemetry["summary"];
            let healthy = snap
                .runtime_telemetry
                .get("zero_wedge_healthy")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let livez_us = rt_sum.get("livez_max_us").and_then(Value::as_u64).unwrap_or(0);
            let lag_max = rt_sum.get("event_loop_lag_max_ms").and_then(Value::as_u64).unwrap_or(0);
            let stalls = rt_sum
                .get("event_loop_stalls_over_50ms")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let slow_http = rt_sum
                .get("http_slow_control_requests_total")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let reqs = rt_sum.get("http_requests_total").and_then(Value::as_u64).unwrap_or(0);
            let up = rt_sum.get("uptime_secs").and_then(Value::as_u64).unwrap_or(0);

            glass_card(ui, |ui| {
                section_title(
                    ui,
                    "Runtime health",
                    "Current responsiveness and request handling",
                );
                ui.horizontal_wrapped(|ui| {
                    badge(
                        ui,
                        if healthy { "Runtime responsive" } else { "Slow response detected" },
                        if healthy { STATE_OK } else { STATE_WARN },
                    );
                    badge(ui, &format!("/livez max: {livez_us} us"), ACCENT_CYAN);
                    badge(ui, &format!("Event-loop max lag: {lag_max} ms"), ACCENT_VIOLET);
                    badge(
                        ui,
                        &format!("Stalls >50ms: {stalls}"),
                        if stalls == 0 { STATE_OK } else { STATE_WARN },
                    );
                    badge(
                        ui,
                        &format!("Slow HTTP >500ms: {slow_http}"),
                        if slow_http == 0 { STATE_OK } else { STATE_WARN },
                    );
                    ui.label(
                        RichText::new(format!("HTTP requests: {reqs}  ·  Uptime: {up}s"))
                            .color(TEXT_MUTED)
                            .size(11.5),
                    );
                });
                ui.add_space(6.0);
                let fr_written = snap
                    .runtime_telemetry
                    .pointer("/flight_recorder/written_events")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let fr_active = snap
                    .runtime_telemetry
                    .pointer("/flight_recorder/active")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(if fr_active {
                            format!("Black-box flight recorder active ({fr_written} events persisted)")
                        } else {
                            "Black-box flight recorder standby".to_string()
                        })
                        .color(TEXT_MUTED)
                        .size(11.5),
                    );
                    if ui
                        .button("Export & Analyse Fleet Telemetry")
                        .on_hover_text(
                            "Pulls persisted flight-recorder logs from the Hub and all connected QUIC peers and writes an offline Markdown + JSON weakness report.",
                        )
                        .clicked()
                    {
                        self.backend.dispatch(StudioAction::PostJson {
                            path: "/v1/rustmesh/telemetry/export-bundle".to_string(),
                            body: json!({ "hours": 24 }),
                            label: "Export & Analyse Fleet Telemetry".to_string(),
                            headers: vec![],
                        });
                    }
                });
            });
            ui.add_space(10.0);
        } else {
            glass_card(ui, |ui| {
                section_title(ui, "Runtime health", "Current measurements unavailable");
            });
            ui.add_space(10.0);
        }
    }

    fn render_activity(&self, ui: &mut Ui) {
        glass_card(ui, |ui| {
            let log_count = self.backend.audit_log.lock().map(|l| l.len()).unwrap_or(0);
            section_title(ui, "Activity log", "Actions taken in this Studio session");
            if log_count > 0 && ui.small_button("Clear Log").clicked() {
                if let Ok(mut logs) = self.backend.audit_log.lock() {
                    logs.clear();
                }
            }
            if let Ok(logs) = self.backend.audit_log.lock() {
                if logs.is_empty() {
                    ui.label(RichText::new("No actions recorded in this session.").color(TEXT_MUTED));
                } else {
                    for entry in logs.iter().take(30) {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(&entry.timestamp_utc).color(TEXT_DIM).monospace().size(10.5));
                            badge(ui, &entry.method, ACCENT_CYAN);
                            badge(
                                ui,
                                &entry.status,
                                if entry.status.contains("200") || entry.status.contains("202") || entry.status == "STARTED" {
                                    STATE_OK
                                } else {
                                    STATE_WARN
                                },
                            );
                            ui.label(RichText::new(&entry.path).monospace().size(11.0));
                        });
                        ui.label(RichText::new(format!("   {}", entry.summary)).color(TEXT_MUTED).size(11.0));
                    }
                }
            }
        });
    }
}
