//! Configurable Guardrail Settings, Per-Device Training Policies, and Out-of-Band Recovery Profiles.

use egui::{CornerRadius, Frame, Margin, RichText, Stroke, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::theme::{
    badge, danger_button, glass_card, primary_button, ACCENT_CYAN, ACCENT_VIOLET, BG_SURFACE,
    BORDER_SUBTLE, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::RustMeshStudioApp;
use super::{stepper_f64, stepper_u32, stepper_u64};

impl RustMeshStudioApp {
    pub(super) fn render_operator_guardrails_and_oob(
        &mut self,
        ui: &mut Ui,
        snap: &ClusterLiveSnapshot,
        p: &Value,
    ) {
        // 4. Configurable Guardrail Settings & Hardware Details (live-synced & immediately enforced)
        glass_card(ui, |ui| {
            let live_warn = p
                .pointer("/thresholds/thermal_warn_c")
                .and_then(Value::as_u64)
                .unwrap_or(self.op_thermal_warn_c as u64);
            let live_yield = p
                .pointer("/thresholds/thermal_auto_yield_c")
                .and_then(Value::as_u64)
                .unwrap_or(self.op_thermal_yield_c as u64);
            let live_resume = p
                .pointer("/thresholds/thermal_resume_c")
                .and_then(Value::as_u64)
                .unwrap_or(self.op_thermal_resume_c as u64);
            let live_crit = p
                .pointer("/thresholds/thermal_critical_c")
                .and_then(Value::as_u64)
                .unwrap_or(self.op_thermal_crit_c as u64);
            let live_vram = p
                .pointer("/thresholds/hub_vram_shield_pct")
                .and_then(Value::as_u64)
                .unwrap_or(self.op_hub_vram_shield_pct as u64);
            let live_disk = p
                .pointer("/thresholds/disk_low_gb")
                .and_then(Value::as_f64)
                .unwrap_or(self.op_disk_low_gb);
            let header_text = if self.op_thresholds_dirty {
                "Guardrail Settings (Unsaved changes: click Save & Enforce Now)"
            } else {
                "Guardrail Settings (Use -, +, drag, or click to type any custom limit)"
            };
            egui::CollapsingHeader::new(
                RichText::new(header_text)
                    .color(if self.op_thresholds_dirty {
                        STATE_WARN
                    } else {
                        TEXT_PRIMARY
                    })
                    .strong()
                    .size(12.5),
            )
            .id_salt("guardrail_settings_header")
            .default_open(true)
            .show(ui, |ui| {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    let limits_known = snap.online && snap.last_ws_frame_at.is_some_and(|at| at.elapsed() <= std::time::Duration::from_secs(5))
                        && ["thermal_warn_c", "thermal_auto_yield_c", "thermal_resume_c", "thermal_critical_c", "hub_vram_shield_pct", "disk_low_gb"]
                            .iter().all(|key| p.pointer("/thresholds").and_then(|th| th.get(*key)).and_then(Value::as_f64).is_some());
                    if limits_known {
                        ui.label(RichText::new("Reported limits").color(TEXT_DIM).size(11.0));
                        badge(ui, &format!("Warn {live_warn}°C · Yield {live_yield}°C · Resume {live_resume}°C · Alert {live_crit}°C · VRAM shield {live_vram}% · Disk {live_disk:.0} GB"), STATE_OK);
                    } else {
                        ui.label(RichText::new("Live guardrail limits unavailable").color(TEXT_MUTED));
                    }
                    if self.op_save.pending() { badge(ui, "Awaiting hub confirmation", ACCENT_CYAN); }
                    if self.op_thresholds_dirty {
                        badge(ui, "UNSAVED", STATE_WARN);
                    }
                });
                ui.add_space(6.0);

                // Rows 1-3: Thermal, Memory/Disk, and Patrol/Net Guardrails (disabled when Hub is offline)
                ui.add_enabled_ui(snap.online, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Thermal:").color(TEXT_MUTED).strong().size(11.5));
                        if stepper_u32(
                            ui,
                            "Warn:",
                            &mut self.op_thermal_warn_c,
                            40..=92,
                            1,
                            "°C",
                            "Blocks new Hub background training at or above this temperature.",
                        ) {
                            self.op_thresholds_dirty = true;
                            if self.op_thermal_yield_c <= self.op_thermal_warn_c {
                                self.op_thermal_yield_c = (self.op_thermal_warn_c + 1).min(95);
                            }
                            if self.op_thermal_crit_c < self.op_thermal_yield_c + 2 {
                                self.op_thermal_crit_c = (self.op_thermal_yield_c + 2).min(99);
                            }
                        }
                        ui.add_space(6.0);
                        if stepper_u32(
                            ui,
                            "Auto-Yield:",
                            &mut self.op_thermal_yield_c,
                            42..=95,
                            1,
                            "°C",
                            "Shifts pool inference & training leases away from Hub GPU to cool peers.",
                        ) {
                            self.op_thresholds_dirty = true;
                            if self.op_thermal_warn_c >= self.op_thermal_yield_c {
                                self.op_thermal_warn_c =
                                    self.op_thermal_yield_c.saturating_sub(1).max(40);
                            }
                            if self.op_thermal_resume_c > self.op_thermal_yield_c.saturating_sub(2) {
                                self.op_thermal_resume_c =
                                    self.op_thermal_yield_c.saturating_sub(2).max(30);
                            }
                            if self.op_thermal_crit_c < self.op_thermal_yield_c + 2 {
                                self.op_thermal_crit_c = (self.op_thermal_yield_c + 2).min(99);
                            }
                        }
                        ui.add_space(6.0);
                        if stepper_u32(
                            ui,
                            "Auto-Resume:",
                            &mut self.op_thermal_resume_c,
                            30..=90,
                            1,
                            "°C",
                            "Returns Hub GPU to the pool once cooled to or below this temperature.",
                        ) {
                            self.op_thresholds_dirty = true;
                            let max_res = self.op_thermal_yield_c.saturating_sub(2).max(30);
                            if self.op_thermal_resume_c > max_res {
                                self.op_thermal_resume_c = max_res;
                            }
                        }
                        ui.add_space(6.0);
                        if stepper_u32(
                            ui,
                            "Critical Alert:",
                            &mut self.op_thermal_crit_c,
                            45..=99,
                            1,
                            "°C",
                            "Raises an urgent thermal alert if GPU reaches this temperature while yielded.",
                        ) {
                            self.op_thresholds_dirty = true;
                            let min_crit = (self.op_thermal_yield_c + 2).min(99);
                            if self.op_thermal_crit_c < min_crit {
                                self.op_thermal_crit_c = min_crit;
                            }
                        }
                    });

                    ui.add_space(5.0);
                    // Row 2: Hub VRAM Shield & Storage Floors
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Memory & Disk:")
                                .color(TEXT_MUTED)
                                .strong()
                                .size(11.5),
                        );
                        let mut vram_u32 = self.op_hub_vram_shield_pct as u32;
                        if stepper_u32(
                            ui,
                            "Hub VRAM Shield:",
                            &mut vram_u32,
                            50..=95,
                            5,
                            "%",
                            "Shields Hub GPU for external apps once total VRAM reaches this percentage (default 80%).",
                        ) {
                            self.op_hub_vram_shield_pct = vram_u32 as u8;
                            self.op_thresholds_dirty = true;
                        }
                        ui.add_space(6.0);
                        if stepper_f64(
                            ui,
                            "Min Free Disk:",
                            &mut self.op_disk_low_gb,
                            5.0..=1_000.0,
                            5.0,
                            " GB",
                            "Enforced by both Fleet Health Monitor cache pruning and Cluster Model Inventory.",
                        ) {
                            self.op_thresholds_dirty = true;
                            if self.op_disk_crit_gb > self.op_disk_low_gb {
                                self.op_disk_crit_gb = self.op_disk_low_gb;
                            }
                        }
                        ui.add_space(6.0);
                        if stepper_f64(
                            ui,
                            "Critical Disk:",
                            &mut self.op_disk_crit_gb,
                            2.0..=self.op_disk_low_gb.max(2.0),
                            2.0,
                            " GB",
                            "Raises a storage critical alert if free disk drops below this floor.",
                        ) {
                            self.op_thresholds_dirty = true;
                        }
                    });

                    ui.add_space(5.0);
                    // Row 3: Patrol Cycle & Network Thresholds
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Patrol & Net:")
                                .color(TEXT_MUTED)
                                .strong()
                                .size(11.5),
                        );
                        if stepper_u64(
                            ui,
                            "Cycle:",
                            &mut self.op_patrol_secs,
                            5..=300,
                            5,
                            "s",
                            "How often Fleet Health Monitor inspects all GPUs, links, and storage.",
                        ) {
                            self.op_thresholds_dirty = true;
                        }
                        ui.add_space(6.0);
                        if stepper_u64(
                            ui,
                            "QUIC Loss:",
                            &mut self.op_quic_loss_warn,
                            1..=5_000,
                            5,
                            " pkts",
                            "Triggers link hygiene check when QUIC packet loss delta exceeds this count.",
                        ) {
                            self.op_thresholds_dirty = true;
                        }
                        ui.add_space(6.0);
                        if stepper_f64(
                            ui,
                            "RTT Warn:",
                            &mut self.op_rtt_warn_ms,
                            1.0..=2_000.0,
                            5.0,
                            " ms",
                            "Flags elevated peer link latency above this round-trip time.",
                        ) {
                            self.op_thresholds_dirty = true;
                        }
                        ui.add_space(6.0);
                        if stepper_u64(
                            ui,
                            "Heal Cooldown:",
                            &mut self.op_heal_cooldown_secs,
                            10..=3_600,
                            10,
                            "s",
                            "Minimum wait between repeated automatic heal attempts on the same peer.",
                        ) {
                            self.op_thresholds_dirty = true;
                        }
                    });
                });

                ui.add_space(6.0);
                let cfg_busy = self
                    .backend
                    .is_path_in_flight("/v1/rustmesh/operator/config");
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            snap.online && !cfg_busy,
                            primary_button(if cfg_busy { "Saving guardrails…" } else { "Save & Enforce Now" }),
                        )
                        .on_disabled_hover_text("Hub must be online to save and enforce guardrails.")
                        .clicked()
                    {
                        self.submit_operator_setting("Save & Enforce Guardrails".into(), json!({
                                "patrol_interval_secs": self.op_patrol_secs,
                                "thermal_warn_c": self.op_thermal_warn_c,
                                "thermal_auto_yield_c": self.op_thermal_yield_c,
                                "thermal_resume_c": self.op_thermal_resume_c,
                                "thermal_critical_c": self.op_thermal_crit_c,
                                "hub_vram_shield_pct": self.op_hub_vram_shield_pct,
                                "disk_low_gb": self.op_disk_low_gb,
                                "disk_critical_gb": self.op_disk_crit_gb,
                                "quic_loss_warn_packets": self.op_quic_loss_warn,
                                "rtt_warn_ms": self.op_rtt_warn_ms,
                                "auto_heal_cooldown_secs": self.op_heal_cooldown_secs,
                                "auto_self_heal_enabled": self.op_auto_self_heal,
                                "divert_training_from_hub": self.op_divert_training,
                                "mesh_advisor_enabled": self.op_advisor_enabled,
                                "fixer_trace_capture_enabled": self.op_fixer_trace_capture,
                                "mesh_advisor_model": self.op_advisor_model,
                            }), true);
                    }
                    if ui
                        .add_enabled(
                            snap.online && !cfg_busy,
                            egui::Button::new("Safe Defaults (70/74/64/80°C · 80%)"),
                        )
                        .on_disabled_hover_text("Hub must be online to apply safe defaults.")
                        .clicked()
                    {
                        self.op_patrol_secs = 15;
                        self.op_thermal_warn_c = 70;
                        self.op_thermal_yield_c = 74;
                        self.op_thermal_resume_c = 64;
                        self.op_thermal_crit_c = 80;
                        self.op_hub_vram_shield_pct = 80;
                        self.op_disk_low_gb = 20.0;
                        self.op_disk_crit_gb = 8.0;
                        self.op_quic_loss_warn = 15;
                        self.op_rtt_warn_ms = 25.0;
                        self.op_heal_cooldown_secs = 60;
                        self.submit_operator_setting("Apply Safe Default Guardrails".into(), json!({
                                "patrol_interval_secs": 15,
                                "thermal_warn_c": 70,
                                "thermal_auto_yield_c": 74,
                                "thermal_resume_c": 64,
                                "thermal_critical_c": 80,
                                "hub_vram_shield_pct": 80,
                                "disk_low_gb": 20.0,
                                "disk_critical_gb": 8.0,
                                "quic_loss_warn_packets": 15,
                                "rtt_warn_ms": 25.0,
                                "auto_heal_cooldown_secs": 60,
                                "auto_self_heal_enabled": self.op_auto_self_heal,
                                "divert_training_from_hub": self.op_divert_training,
                                "mesh_advisor_enabled": self.op_advisor_enabled,
                                "fixer_trace_capture_enabled": self.op_fixer_trace_capture,
                                "mesh_advisor_model": self.op_advisor_model,
                            }), true);
                    }
                    if self.op_thresholds_dirty && !cfg_busy && ui.button("Revert").clicked() {
                        self.op_save.abandon();
                        self.op_thresholds_dirty = false;
                    }
                });
            });

            ui.add_space(4.0);
            let dev_policies = snap
                .compute_state
                .get("per_device_training_policies")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            egui::CollapsingHeader::new(
                RichText::new(format!(
                    "Per-Device Training Policies & Overrides ({} device{})",
                    dev_policies.len(),
                    if dev_policies.len() == 1 { "" } else { "s" }
                ))
                .color(TEXT_MUTED)
                .size(12.0),
            )
            .id_salt("device_training_policies_header")
            .default_open(false)
            .show(ui, |ui| {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Hardware-safe defaults protect 8 GB mobile laptops (inference-only) and Windows WDDM headroom. Override any device below.",
                    )
                    .color(TEXT_DIM)
                    .size(11.0),
                );
                ui.add_space(4.0);
                let pol_busy = self
                    .backend
                    .is_path_in_flight("/v1/rustmesh/operator/device-training-overrides");
                for dev in &dev_policies {
                    let nid = dev.get("node_id").and_then(Value::as_str).unwrap_or("");
                    let name = dev.get("display_name").and_then(Value::as_str).unwrap_or(nid);
                    let gpu = dev.get("gpu_model").and_then(Value::as_str).unwrap_or("GPU");
                    let pol = dev.get("policy").unwrap_or(&Value::Null);
                    let allow = pol
                        .get("allow_training")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let vram_pct = pol
                        .get("max_training_vram_pct")
                        .and_then(Value::as_u64)
                        .unwrap_or(78);
                    let pause_c = pol
                        .get("thermal_pause_c")
                        .and_then(Value::as_u64)
                        .unwrap_or(72);
                    let resume_c = pol
                        .get("thermal_resume_c")
                        .and_then(Value::as_u64)
                        .unwrap_or(62);
                    let overnight = pol
                        .get("overnight_only")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let overridden = pol
                        .get("user_overridden")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);

                    Frame::new()
                        .fill(BG_SURFACE)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(name)
                                        .color(TEXT_PRIMARY)
                                        .strong()
                                        .size(11.5),
                                );
                                ui.label(
                                    RichText::new(format!("({gpu})"))
                                        .color(TEXT_DIM)
                                        .size(11.0),
                                );
                                badge(
                                    ui,
                                    if allow {
                                        "TRAINING ALLOWED"
                                    } else {
                                        "INFERENCE ONLY"
                                    },
                                    if allow { STATE_OK } else { STATE_WARN },
                                );
                                if overridden {
                                    badge(ui, "CUSTOM", ACCENT_VIOLET);
                                }
                                ui.label(
                                    RichText::new(format!(
                                        "VRAM <= {vram_pct}% · Pause {pause_c}C / Resume {resume_c}C{}",
                                        if overnight { " · Overnight" } else { "" }
                                    ))
                                    .color(TEXT_MUTED)
                                    .size(11.0),
                                );
                                if ui
                                    .add_enabled(
                                        snap.online && !pol_busy,
                                        egui::Button::new(if allow {
                                            "Block Training"
                                        } else {
                                            "Allow Training"
                                        })
                                        .small(),
                                    )
                                    .on_disabled_hover_text(
                                        "Hub must be online to update device training policies.",
                                    )
                                    .clicked()
                                {
                                    self.backend.dispatch(StudioAction::PostJson {
                                        label: format!("Toggle training policy for {name}"),
                                        path: "/v1/rustmesh/operator/device-training-overrides".into(),
                                        body: json!({
                                            "node_id": nid,
                                            "allow_training": !allow,
                                            "max_training_vram_pct": vram_pct,
                                            "thermal_pause_c": pause_c,
                                            "thermal_resume_c": resume_c,
                                            "overnight_only": overnight,
                                        }),
                                        headers: vec![],
                                    });
                                }
                                if ui
                                    .add_enabled(
                                        snap.online && !pol_busy,
                                        egui::Button::new(if overnight {
                                            "Anytime"
                                        } else {
                                            "Overnight Only"
                                        })
                                        .small(),
                                    )
                                    .on_disabled_hover_text(
                                        "Hub must be online to update overnight window.",
                                    )
                                    .clicked()
                                {
                                    self.backend.dispatch(StudioAction::PostJson {
                                        label: format!("Toggle overnight window for {name}"),
                                        path: "/v1/rustmesh/operator/device-training-overrides".into(),
                                        body: json!({
                                            "node_id": nid,
                                            "allow_training": allow,
                                            "max_training_vram_pct": vram_pct,
                                            "thermal_pause_c": pause_c,
                                            "thermal_resume_c": resume_c,
                                            "overnight_only": !overnight,
                                        }),
                                        headers: vec![],
                                    });
                                }
                                if overridden
                                    && ui
                                        .add_enabled(
                                            snap.online && !pol_busy,
                                            egui::Button::new("Reset Default").small(),
                                        )
                                        .clicked()
                                {
                                    self.backend.dispatch(StudioAction::PostJson {
                                        label: format!("Reset training override for {name}"),
                                        path: "/v1/rustmesh/operator/device-training-overrides".into(),
                                        body: json!({
                                            "node_id": nid,
                                            "reset_to_default": true,
                                        }),
                                        headers: vec![],
                                    });
                                }
                            });
                        });
                    ui.add_space(4.0);
                }
            });

            ui.add_space(4.0);
            let oob_list = snap
                .oob_profiles
                .get("profiles")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let should_scroll_oob = self.scroll_to_oob_once;
            let force_open_oob = if self.oob_section_force_open || should_scroll_oob {
                self.oob_section_force_open = false;
                Some(true)
            } else {
                None
            };
            let oob_collapsing = egui::CollapsingHeader::new(
                RichText::new(format!(
                    "Out-of-Band Recovery Profiles (SSH / WinRM / WOL · {} configured)",
                    oob_list.len()
                ))
                .color(TEXT_MUTED)
                .size(12.0),
            )
            .id_salt("oob_profiles_header")
            .default_open(false)
            .open(force_open_oob)
            .show(ui, |ui| {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Stored locally in the Hub recovery profile file (never transmitted externally). Blank credential paths preserve existing saved paths on update.",
                    )
                    .color(TEXT_DIM)
                    .size(11.0),
                );
                ui.add_space(6.0);
                if oob_list.is_empty() {
                    ui.label(
                        RichText::new("No out-of-band peer profiles configured yet.")
                            .color(TEXT_MUTED)
                            .size(11.5),
                    );
                } else {
                    for prof in &oob_list {
                        let nid = prof.get("node_id").and_then(Value::as_str).unwrap_or("peer");
                        let hip = prof.get("host_ip").and_then(Value::as_str).unwrap_or("-");
                        let ts = prof
                            .get("tailscale_ip")
                            .and_then(Value::as_str)
                            .unwrap_or("-");
                        let mac = prof
                            .get("mac_address")
                            .and_then(Value::as_str)
                            .unwrap_or("-");
                        let ssh_u = prof.get("ssh_user").and_then(Value::as_str).unwrap_or("-");
                        let winrm_u =
                            prof.get("winrm_user").and_then(Value::as_str).unwrap_or("-");
                        let os = prof
                            .get("os_family")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown");
                        let auto_rejoin = prof
                            .get("allow_auto_rejoin")
                            .and_then(Value::as_bool)
                            .unwrap_or(true);
                        let ssh_key_ok = prof
                            .get("ssh_key_configured")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let winrm_cred_ok = prof
                            .get("winrm_cred_configured")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        ui.horizontal_wrapped(|ui| {
                            badge(ui, nid, ACCENT_CYAN);
                            ui.label(
                                RichText::new(format!(
                                    "IP: {hip} · TS: {ts} · MAC: {mac} · SSH: {ssh_u} · WinRM: {winrm_u} · OS: {os}"
                                ))
                                .color(TEXT_MUTED)
                                .size(11.0),
                            );
                            if ssh_key_ok {
                                badge(ui, "SSH KEY", STATE_OK);
                            }
                            if winrm_cred_ok {
                                badge(ui, "WINRM CRED", STATE_OK);
                            }
                            badge(
                                ui,
                                if auto_rejoin { "AUTO-REJOIN" } else { "MANUAL" },
                                if auto_rejoin { STATE_OK } else { STATE_WARN },
                            );
                            if ui
                                .add_enabled(snap.online, egui::Button::new("Edit").small())
                                .clicked()
                            {
                                self.oob_node_id = nid.to_string();
                                self.oob_host_ip = prof
                                    .get("host_ip")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                self.oob_tailscale_ip = prof
                                    .get("tailscale_ip")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                self.oob_mac_address = prof
                                    .get("mac_address")
                                    .and_then(Value::as_str)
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
                                self.oob_ssh_key_path.clear();
                                self.oob_winrm_user = prof
                                    .get("winrm_user")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                self.oob_winrm_port = prof
                                    .get("winrm_port")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(5985) as u16;
                                self.oob_winrm_cred_path.clear();
                                self.oob_editing_has_ssh_key = ssh_key_ok;
                                self.oob_editing_has_winrm_cred = winrm_cred_ok;
                                self.oob_os_family = prof
                                    .get("os_family")
                                    .and_then(Value::as_str)
                                    .unwrap_or(std::env::consts::OS)
                                    .to_string();
                                self.oob_allow_auto_rejoin = auto_rejoin;
                            }
                            if ui
                                .add_enabled(snap.online, danger_button("Remove").small())
                                .clicked()
                            {
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("Remove OOB Profile ({nid})"),
                                    path: "/v1/rustmesh/operator/oob-profiles".into(),
                                    body: json!({ "node_id": nid, "remove": true }),
                                    headers: vec![],
                                });
                            }
                        });
                    }
                }
                ui.add_space(6.0);

                // Responsive OOB Grid: 4 columns on wide screens (>= 820px), clean 2x2 stacked pairs below 820px
                let narrow_oob = ui.available_width() < 820.0;
                let ssh_hint = if self.oob_editing_has_ssh_key {
                    "configured (leave blank to keep)"
                } else {
                    "optional path to SSH key"
                };
                let winrm_hint = if self.oob_editing_has_winrm_cred {
                    "configured (leave blank to keep)"
                } else {
                    "optional DPAPI Clixml path"
                };

                ui.add_enabled_ui(snap.online, |ui| {
                    egui::Grid::new("oob_profile_editor_grid")
                        .num_columns(if narrow_oob { 2 } else { 4 })
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            let field_w = if narrow_oob {
                                (ui.available_width() - 150.0).clamp(160.0, 320.0)
                            } else {
                                175.0
                            };

                            ui.label("Node ID / Alias:");
                            ui.add(
                                egui::TextEdit::singleline(&mut self.oob_node_id)
                                    .hint_text("peer-node-id")
                                    .desired_width(field_w),
                            );
                            if narrow_oob {
                                ui.end_row();
                            }
                            ui.label("LAN Host IP:");
                            ui.add(
                                egui::TextEdit::singleline(&mut self.oob_host_ip)
                                    .hint_text("192.0.2.50")
                                    .desired_width(field_w),
                            );
                            ui.end_row();

                            ui.label("Tailscale IP:");
                            ui.add(
                                egui::TextEdit::singleline(&mut self.oob_tailscale_ip)
                                    .hint_text("100.x.y.z (optional)")
                                    .desired_width(field_w),
                            );
                            if narrow_oob {
                                ui.end_row();
                            }
                            ui.label("WOL MAC:");
                            ui.add(
                                egui::TextEdit::singleline(&mut self.oob_mac_address)
                                    .hint_text("AA:BB:CC:11:22:33")
                                    .desired_width(field_w),
                            );
                            ui.end_row();

                            ui.label("SSH User:");
                            ui.add(
                                egui::TextEdit::singleline(&mut self.oob_ssh_user)
                                    .hint_text("operator")
                                    .desired_width(field_w),
                            );
                            if narrow_oob {
                                ui.end_row();
                            }
                            ui.label("SSH Port:");
                            ui.add(egui::DragValue::new(&mut self.oob_ssh_port).range(1..=65535));
                            ui.end_row();

                            ui.label("SSH Key Path:");
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.oob_ssh_key_path)
                                        .hint_text(ssh_hint)
                                        .desired_width((field_w - 54.0).max(115.0)),
                                );
                                if ui.small_button("Browse").clicked() {
                                    let cur = self.oob_ssh_key_path.clone();
                                    let sd = self.daemon_cfg.shard_dir.clone();
                                    self.model_picker.open_browser(
                                        crate::model_picker::PickerTarget::OobSshKeyFile,
                                        &cur,
                                        &sd,
                                        snap,
                                    );
                                }
                            });
                            if narrow_oob {
                                ui.end_row();
                            }
                            ui.label("WinRM User:");
                            ui.add(
                                egui::TextEdit::singleline(&mut self.oob_winrm_user)
                                    .hint_text("Windows user")
                                    .desired_width(field_w),
                            );
                            ui.end_row();

                            ui.label("WinRM Cred XML:");
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.oob_winrm_cred_path)
                                        .hint_text(winrm_hint)
                                        .desired_width((field_w - 54.0).max(115.0)),
                                );
                                if ui.small_button("Browse").clicked() {
                                    let cur = self.oob_winrm_cred_path.clone();
                                    let sd = self.daemon_cfg.shard_dir.clone();
                                    self.model_picker.open_browser(
                                        crate::model_picker::PickerTarget::OobWinrmCredFile,
                                        &cur,
                                        &sd,
                                        snap,
                                    );
                                }
                            });
                            if narrow_oob {
                                ui.end_row();
                            }
                            ui.label("WinRM Port:");
                            ui.add(egui::DragValue::new(&mut self.oob_winrm_port).range(1..=65535));
                            ui.end_row();

                            ui.label("Target OS:");
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut self.oob_os_family,
                                    "windows".into(),
                                    "Windows",
                                );
                                ui.selectable_value(
                                    &mut self.oob_os_family,
                                    "linux".into(),
                                    "Linux",
                                );
                                ui.selectable_value(
                                    &mut self.oob_os_family,
                                    "macos".into(),
                                    "macOS",
                                );
                            });
                            if narrow_oob {
                                ui.end_row();
                            }
                            ui.label("Auto-Rejoin:");
                            ui.checkbox(
                                &mut self.oob_allow_auto_rejoin,
                                "Allow ticket refresh & restart",
                            );
                            ui.end_row();
                        });
                    ui.add_space(6.0);
                    let oob_save_busy = self
                        .backend
                        .is_path_in_flight("/v1/rustmesh/operator/oob-profiles");
                    ui.horizontal_wrapped(|ui| {
                        let can_save =
                            snap.online && !oob_save_busy && !self.oob_node_id.trim().is_empty();
                        if ui
                            .add_enabled(can_save, primary_button("Save OOB Profile"))
                            .on_disabled_hover_text("Requires online Hub and a Node ID / Alias.")
                            .clicked()
                        {
                            let opt_str = |s: &str| -> Value {
                                let t = s.trim();
                                if t.is_empty() {
                                    Value::Null
                                } else {
                                    json!(t)
                                }
                            };
                            self.backend.dispatch(StudioAction::PostJson {
                                label: format!("Save OOB Profile ({})", self.oob_node_id.trim()),
                                path: "/v1/rustmesh/operator/oob-profiles".into(),
                                body: json!({
                                    "node_id": self.oob_node_id.trim(),
                                    "host_ip": opt_str(&self.oob_host_ip),
                                    "tailscale_ip": opt_str(&self.oob_tailscale_ip),
                                    "mac_address": opt_str(&self.oob_mac_address),
                                    "ssh_user": opt_str(&self.oob_ssh_user),
                                    "ssh_port": self.oob_ssh_port,
                                    "ssh_key_path": opt_str(&self.oob_ssh_key_path),
                                    "winrm_user": opt_str(&self.oob_winrm_user),
                                    "winrm_port": self.oob_winrm_port,
                                    "winrm_cred_path": opt_str(&self.oob_winrm_cred_path),
                                    "os_family": opt_str(&self.oob_os_family),
                                    "allow_auto_rejoin": self.oob_allow_auto_rejoin,
                                }),
                                headers: vec![],
                            });
                        }
                        if ui.button("Clear Form").clicked() {
                            self.oob_node_id.clear();
                            self.oob_host_ip.clear();
                            self.oob_tailscale_ip.clear();
                            self.oob_mac_address.clear();
                            self.oob_ssh_user.clear();
                            self.oob_ssh_port = 22;
                            self.oob_ssh_key_path.clear();
                            self.oob_winrm_user.clear();
                            self.oob_winrm_port = 5985;
                            self.oob_winrm_cred_path.clear();
                            self.oob_editing_has_ssh_key = false;
                            self.oob_editing_has_winrm_cred = false;
                            self.oob_os_family = std::env::consts::OS.to_string();
                            self.oob_allow_auto_rejoin = true;
                        }
                    });
                });
            });
            if should_scroll_oob {
                oob_collapsing
                    .header_response
                    .scroll_to_me(Some(egui::Align::TOP));
                self.scroll_to_oob_once = false;
            }
        });
    }
}
