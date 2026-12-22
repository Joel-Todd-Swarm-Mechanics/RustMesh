//! Hands-Free Autonomous Fleet Operator view (Fleet Operator tab).

mod fixer_and_activity;
mod guardrails_and_oob;

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use egui::{RichText, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::theme::{
    accent_card, badge, danger_button, draw_operator_sentinel_canvas, glass_card, primary_button,
    route_label as theme_route_label, SentinelCoreVisual, SentinelNodeVisual, ACCENT_CYAN,
    STATE_ERR, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::RustMeshStudioApp;

pub(crate) fn format_local_hhmm(ts_raw: &str) -> String {
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(ts_raw.trim()) {
        return dt.with_timezone(&chrono::Local).format("%H:%M").to_string();
    }
    ts_raw.get(11..16).unwrap_or("").to_string()
}

fn humanize_surprise_driver(raw: &str) -> Option<(String, bool)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();
    if low.contains("dropped") || low.contains("offline") || low.contains("unreachable") {
        Some(("OFFLINE".to_string(), true))
    } else if low.contains("thermal_crit") || low.contains("overheat") {
        Some(("THERMAL CRIT".to_string(), true))
    } else if low.contains("thermal") {
        Some(("THERMAL HIGH".to_string(), false))
    } else if low.contains("disk_crit") {
        Some(("DISK CRIT".to_string(), true))
    } else if low.contains("disk") || low.contains("storage") {
        Some(("DISK LOW".to_string(), false))
    } else if low.contains("tunnel") || low.contains("rpc") {
        Some(("TUNNEL ERR".to_string(), true))
    } else if low.contains("quic") || low.contains("loss") {
        Some(("QUIC LOSS".to_string(), false))
    } else if low.contains("rtt") || low.contains("latency") {
        Some(("HIGH RTT".to_string(), false))
    } else if low.contains("stale") || low.contains("heartbeat") {
        Some(("STALE".to_string(), true))
    } else if low.contains("vram") || low.contains("oom") {
        Some(("VRAM HIGH".to_string(), false))
    } else {
        let head = trimmed.split(':').next().unwrap_or(trimmed).replace('_', " ");
        let tag: String = head.to_ascii_uppercase().chars().take(14).collect();
        if tag.is_empty() {
            None
        } else {
            Some((tag, low.contains("crit") || low.contains("fail")))
        }
    }
}

fn push_unique_issue_tag(tags: &mut Vec<(String, bool)>, label: String, is_critical: bool) {
    if label.trim().is_empty() {
        return;
    }
    if let Some(existing) = tags.iter_mut().find(|(l, _)| l.eq_ignore_ascii_case(&label)) {
        existing.1 |= is_critical;
    } else if tags.len() < 3 {
        tags.push((label, is_critical));
    }
}

pub(super) fn stepper_u32(
    ui: &mut Ui,
    label: &str,
    val: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    step: u32,
    suffix: &str,
    tip: &str,
) -> bool {
    let min = *range.start();
    let max = *range.end();
    let mut changed = false;
    ui.label(label).on_hover_text(tip);
    if ui.small_button("-").on_hover_text(tip).clicked() {
        *val = val.saturating_sub(step).max(min);
        changed = true;
    }
    if ui
        .add(egui::DragValue::new(val).speed(0.5).range(range).suffix(suffix))
        .on_hover_text(tip)
        .changed()
    {
        changed = true;
    }
    if ui.small_button("+").on_hover_text(tip).clicked() {
        *val = val.saturating_add(step).min(max);
        changed = true;
    }
    changed
}

pub(super) fn stepper_u64(
    ui: &mut Ui,
    label: &str,
    val: &mut u64,
    range: std::ops::RangeInclusive<u64>,
    step: u64,
    suffix: &str,
    tip: &str,
) -> bool {
    let min = *range.start();
    let max = *range.end();
    let mut changed = false;
    ui.label(label).on_hover_text(tip);
    if ui.small_button("-").on_hover_text(tip).clicked() {
        *val = val.saturating_sub(step).max(min);
        changed = true;
    }
    if ui
        .add(egui::DragValue::new(val).speed(1.0).range(range).suffix(suffix))
        .on_hover_text(tip)
        .changed()
    {
        changed = true;
    }
    if ui.small_button("+").on_hover_text(tip).clicked() {
        *val = val.saturating_add(step).min(max);
        changed = true;
    }
    changed
}

pub(super) fn stepper_f64(
    ui: &mut Ui,
    label: &str,
    val: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    step: f64,
    suffix: &str,
    tip: &str,
) -> bool {
    let min = *range.start();
    let max = *range.end();
    let mut changed = false;
    ui.label(label).on_hover_text(tip);
    if ui.small_button("-").on_hover_text(tip).clicked() {
        *val = (*val - step).clamp(min, max);
        changed = true;
    }
    if ui
        .add(egui::DragValue::new(val).speed(1.0).range(range).suffix(suffix))
        .on_hover_text(tip)
        .changed()
    {
        changed = true;
    }
    if ui.small_button("+").on_hover_text(tip).clicked() {
        *val = (*val + step).clamp(min, max);
        changed = true;
    }
    changed
}

impl RustMeshStudioApp {

    pub(crate) fn operator_settings_payload(&self) -> Value {
        json!({
            "patrol_interval_secs": self.op_patrol_secs, "thermal_warn_c": self.op_thermal_warn_c,
            "thermal_auto_yield_c": self.op_thermal_yield_c, "thermal_resume_c": self.op_thermal_resume_c,
            "thermal_critical_c": self.op_thermal_crit_c, "hub_vram_shield_pct": self.op_hub_vram_shield_pct,
            "disk_low_gb": self.op_disk_low_gb, "disk_critical_gb": self.op_disk_crit_gb,
            "quic_loss_warn_packets": self.op_quic_loss_warn, "rtt_warn_ms": self.op_rtt_warn_ms,
            "auto_heal_cooldown_secs": self.op_heal_cooldown_secs, "auto_self_heal_enabled": self.op_auto_self_heal,
            "divert_training_from_hub": self.op_divert_training, "mesh_advisor_enabled": self.op_advisor_enabled,
            "fixer_trace_capture_enabled": self.op_fixer_trace_capture, "mesh_advisor_model": self.op_advisor_model
        })
    }

    pub(crate) fn submit_operator_setting(&mut self, label: String, body: Value, complete_draft: bool) {
        if complete_draft { self.op_thresholds_dirty = true; }
        self.op_save.begin(&self.backend, "/v1/rustmesh/operator/config", &label, body.clone(), complete_draft);
        self.backend.dispatch(StudioAction::PostJson {
            label, path: "/v1/rustmesh/operator/config".into(), body, headers: vec![],
        });
    }

    pub(crate) fn render_fleet_operator_tab(
        &mut self,
        ui: &mut Ui,
        snap: &ClusterLiveSnapshot,
        now_s: f64,
    ) {
        let p = snap.patrol.get("patrol").unwrap_or(&Value::Null);
        let standby = snap
            .patrol
            .pointer("/standby_hub_failover/promoted_standby_node_id")
            .and_then(Value::as_str)
            .unwrap_or("");
        let yield_on = snap
            .compute_state
            .pointer("/yield_local_gpu/enabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let current = self.operator_settings_payload();
        if self.op_save.observe(&self.backend, snap, p.get("thresholds"), &current) == Some(true) {
            self.op_thresholds_dirty = false;
        }
        let save_in_flight = self.op_save.pending()
            || self.backend.is_path_in_flight("/v1/rustmesh/operator/config");
        if !self.op_thresholds_dirty && !save_in_flight {
            if let Some(th) = p.get("thresholds") {
                if let Some(v) = th.get("patrol_interval_secs").and_then(Value::as_u64) {
                    self.op_patrol_secs = v;
                }
                if let Some(v) = th.get("thermal_warn_c").and_then(Value::as_u64) {
                    self.op_thermal_warn_c = v as u32;
                }
                if let Some(v) = th.get("thermal_auto_yield_c").and_then(Value::as_u64) {
                    self.op_thermal_yield_c = v as u32;
                }
                if let Some(v) = th.get("thermal_resume_c").and_then(Value::as_u64) {
                    self.op_thermal_resume_c = v as u32;
                }
                if let Some(v) = th.get("thermal_critical_c").and_then(Value::as_u64) {
                    self.op_thermal_crit_c = v as u32;
                }
                if let Some(v) = th.get("disk_low_gb").and_then(Value::as_f64) {
                    self.op_disk_low_gb = v;
                }
                if let Some(v) = th.get("disk_critical_gb").and_then(Value::as_f64) {
                    self.op_disk_crit_gb = v;
                }
                if let Some(v) = th.get("hub_vram_shield_pct").and_then(Value::as_u64) {
                    self.op_hub_vram_shield_pct = (v as u8).clamp(50, 95);
                }
                if let Some(v) = th.get("quic_loss_warn_packets").and_then(Value::as_u64) {
                    self.op_quic_loss_warn = v;
                }
                if let Some(v) = th.get("rtt_warn_ms").and_then(Value::as_f64) {
                    self.op_rtt_warn_ms = v;
                }
                if let Some(v) = th.get("auto_heal_cooldown_secs").and_then(Value::as_u64) {
                    self.op_heal_cooldown_secs = v;
                }
                if let Some(v) = th.get("auto_self_heal_enabled").and_then(Value::as_bool) {
                    self.op_auto_self_heal = v;
                }
                if let Some(v) = th.get("divert_training_from_hub").and_then(Value::as_bool) {
                    self.op_divert_training = v;
                }
                if let Some(v) = th.get("mesh_advisor_enabled").and_then(Value::as_bool) {
                    self.op_advisor_enabled = v;
                }
                if let Some(v) = th.get("fixer_trace_capture_enabled").and_then(Value::as_bool) {
                    self.op_fixer_trace_capture = v;
                }
                if let Some(v) = th.get("mesh_advisor_model").and_then(Value::as_str) {
                    self.op_advisor_model = v.to_string();
                }
            }
        }

        // 0. Always-visible Automatic recovery & Hub Training Diversion Controls (gated on `snap.online`)
        glass_card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let mut desired_heal = self.op_auto_self_heal;
                let toggled = ui
                    .add_enabled(
                        snap.online && !save_in_flight,
                        egui::Checkbox::new(
                            &mut desired_heal,
                            RichText::new("Autonomous Self-Healing")
                                .color(TEXT_PRIMARY)
                                .strong()
                                .size(13.0),
                        ),
                    )
                    .on_disabled_hover_text("Hub must be online to change Autonomous Self-Healing.")
                    .changed();
                badge(
                    ui,
                    if desired_heal {
                        if save_in_flight { "Recovery update pending" } else { "Automatic recovery requested" }
                    } else {
                        "MANUAL APPROVAL"
                    },
                    if desired_heal { STATE_OK } else { STATE_WARN },
                );
                ui.add_space(10.0);
                let mut desired_divert = self.op_divert_training;
                let divert_toggled = ui
                    .add_enabled(
                        snap.online && !save_in_flight,
                        egui::Checkbox::new(
                            &mut desired_divert,
                            RichText::new("Keep training off hub GPU")
                                .color(TEXT_PRIMARY)
                                .strong()
                                .size(13.0),
                        ),
                    )
                    .on_disabled_hover_text(
                        "Hub must be online to toggle Hub GPU training diversion.",
                    )
                    .changed();
                badge(
                    ui,
                    if desired_divert {
                        if save_in_flight { "Training policy pending" } else { "Training diversion requested" }
                    } else {
                        "HUB OPEN"
                    },
                    if desired_divert {
                        ACCENT_CYAN
                    } else {
                        TEXT_DIM
                    },
                );
                let yield_busy = self.backend.is_path_in_flight("/v1/rustmesh/yield");
                let yield_lbl = if yield_busy {
                    "Updating Hub Yield..."
                } else if yield_on {
                    "Resume hub GPU"
                } else {
                    "Release hub GPU"
                };
                ui.add_space(6.0);
                if ui
                    .add_enabled(
                        snap.online && !yield_busy,
                        egui::Button::new(yield_lbl).small(),
                    )
                    .on_hover_text(
                        "Immediately shift pool traffic off or back onto the local Hub GPU.",
                    )
                    .on_disabled_hover_text("Hub must be online to toggle manual GPU yield.")
                    .clicked()
                {
self.backend.dispatch(StudioAction::PostJson {
                        label: yield_lbl.into(),
                        path: "/v1/rustmesh/yield".into(),
                        body: json!({
                            "enabled": !yield_on,
                            "reason": if yield_on { "manual_override_resume" } else { "manual_override_yield" }
                        }),
                        headers: vec![],
                    });
                }
                let patrol_in_flight = self.backend.is_path_in_flight("/v1/rustmesh/patrol/run");
                let patrol_lbl = if patrol_in_flight {
                    "Checking fleet…"
                } else {
                    "Run patrol"
                };
                ui.add_space(6.0);
                if ui
                    .add_enabled(
                        snap.online && !patrol_in_flight,
                        primary_button(patrol_lbl),
                    )
                    .on_hover_text(
                        "Runs an immediate full patrol and self-healing check across all enrolled machines.",
                    )
                    .on_disabled_hover_text("Hub must be online to run a fleet patrol.")
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Run Immediate Fleet Patrol".into(),
                        path: "/v1/rustmesh/patrol/run".into(),
                        body: json!({}),
                        headers: vec![],
                    });
                }
                if toggled {
                    self.op_auto_self_heal = desired_heal;
                    self.submit_operator_setting(if desired_heal {
                            "Enable Autonomous Self-Healing".into()
                        } else {
                            "Switch to Manual Approval".into()
                        }, json!({ "auto_self_heal_enabled": desired_heal }), false);
                }
                if divert_toggled {
                    self.op_divert_training = desired_divert;
                    self.submit_operator_setting(if desired_divert {
                            "Divert Training Away From Hub GPU".into()
                        } else {
                            "Allow Hub GPU Training".into()
                        }, json!({ "divert_training_from_hub": desired_divert }), false);
                }
            });
            ui.add_space(3.0);
            if let Some(message) = &self.op_save.feedback { ui.label(RichText::new(message).color(TEXT_MUTED)); }
            ui.label(
                RichText::new(if save_in_flight {
                    "Waiting for the hub to confirm the requested settings."
                } else if self.op_divert_training {
                    "Training diversion is selected. The hub enforces its reported training policy."
                } else {
                    "Hub GPU automatically blocks new background training whenever temperature reaches the Warn threshold and yields inference at Yield."
                })
                .color(TEXT_MUTED)
                .size(11.5),
            );
        });
        ui.add_space(10.0);

        // 1. Escalations appear only if autonomous recovery fails after retries or manual approval is selected
        let open_notifs: Vec<&Value> = snap
            .notifications
            .get("notifications")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter(|n| n.get("status").and_then(Value::as_str) == Some("OPEN"))
                    .collect()
            })
            .unwrap_or_default();
        if !open_notifs.is_empty() {
            let resolve_busy = self
                .backend
                .is_path_in_flight("/v1/rustmesh/operator/notifications/resolve");
            accent_card(ui, STATE_WARN, |ui| {
                for n in &open_notifs {
                    let nid = n.get("id").and_then(Value::as_str).unwrap_or("");
                    let disp = n
                        .get("display_name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .or_else(|| n.get("node_id").and_then(Value::as_str))
                        .unwrap_or("Node");
                    let title = n.get("title").and_then(Value::as_str).unwrap_or("");
                    let cause = n.get("root_cause").and_then(Value::as_str).unwrap_or("");
                    let rec_fix = n.get("recommended_fix").and_then(Value::as_str).unwrap_or("");
                    let has_action = n
                        .get("proposed_action")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty());
                    let needs_approval = n
                        .get("requires_approval")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    ui.horizontal_wrapped(|ui| {
                        badge(ui, disp, STATE_WARN);
                        ui.label(RichText::new(title).strong());
                    });
                    if !cause.is_empty() {
                        ui.add(
                            egui::Label::new(RichText::new(cause).color(TEXT_MUTED).size(11.5))
                                .wrap(),
                        );
                    }
                    if !rec_fix.is_empty() {
                        ui.add_space(2.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!("Recommended Fix: {rec_fix}"))
                                        .color(ACCENT_CYAN)
                                        .size(11.0),
                                )
                                .wrap(),
                            );
                            if ui.small_button("Copy Fix").clicked() {
                                ui.ctx().copy_text(rec_fix.to_string());
                                self.backend
                                    .show_toast("Copied recommended fix command to clipboard");
                            }
                        });
                    }
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        if has_action || needs_approval {
                            let btn_lbl = if needs_approval {
                                "Approve & Fix"
                            } else {
                                "Retry Fix Now"
                            };
                            if ui
                                .add_enabled(
                                    snap.online && !resolve_busy,
                                    primary_button(btn_lbl),
                                )
                                .on_disabled_hover_text(
                                    "Hub must be online to approve or retry fix.",
                                )
                                .clicked()
                            {
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("{btn_lbl} '{nid}'"),
                                    path: "/v1/rustmesh/operator/notifications/resolve".into(),
                                    body: json!({ "id": nid, "approve": true }),
                                    headers: vec![],
                                });
                            }
                        }
                        if ui
                            .add_enabled(
                                snap.online && !resolve_busy,
                                egui::Button::new("Dismiss"),
                            )
                            .on_disabled_hover_text("Hub must be online to dismiss escalation.")
                            .clicked()
                        {
                            self.backend.dispatch(StudioAction::PostJson {
                                label: format!("Dismiss '{nid}'"),
                                path: "/v1/rustmesh/operator/notifications/resolve".into(),
                                body: json!({ "id": nid, "approve": false }),
                                headers: vec![],
                            });
                        }
                    });
                }
            });
            ui.add_space(10.0);
        }

        let page = self.page(crate::NavTab::FleetOperator);
        if page == crate::Page::Recovery {
            self.render_operator_guardrails_and_oob(ui, snap, p);
            return;
        }

        let frame_age = snap.last_ws_frame_at.map(|at| at.elapsed());
        let snapshot_fresh = snap.online
            && frame_age.is_some_and(|age| age < Duration::from_secs(5));
        let current_epoch_s = SystemTime::now().duration_since(UNIX_EPOCH).ok()
            .map(|elapsed| elapsed.as_secs());
        let topo_nodes = snap
            .diagnostics
            .get("topology_nodes")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let beliefs = p
            .get("endpoint_beliefs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let live_peers = snap
            .peers
            .get("peers")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let inv_peers = snap
            .inventory
            .get("peers")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let pending_verifs = p.get("pending_verifications").and_then(Value::as_object);


        let adv_diag = p
            .pointer("/advisor/last_diagnosis")
            .and_then(Value::as_str)
            .unwrap_or("");
        let adv_step_idx = p
            .pointer("/advisor/active_step_index")
            .and_then(Value::as_u64)
            .and_then(|value| u8::try_from(value).ok())
            .unwrap_or(0);
        let adv_step_total = p
            .pointer("/advisor/active_step_total")
            .and_then(Value::as_u64)
            .and_then(|value| u8::try_from(value).ok())
            .unwrap_or(0);
        let adv_active_target = p
            .pointer("/advisor/active_target_node")
            .or_else(|| p.pointer("/advisor/active_target_node_id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let adv_active_phase = p
            .pointer("/advisor/active_phase")
            .or_else(|| p.pointer("/advisor/active_stage"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let adv_active_step = p
            .pointer("/advisor/active_step_label")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let adv_active_now = snapshot_fresh
            && p.pointer("/advisor/active_now").and_then(Value::as_bool) == Some(true);
        let adv_last_act = p
            .pointer("/advisor/last_recommended_action")
            .and_then(Value::as_str)
            .unwrap_or("");

        let mut sentinel_nodes: Vec<SentinelNodeVisual> = Vec::new();
        let mut protecting_name: Option<String> = None;
        let mut any_healing = false;

        for tn in &topo_nodes {
            let nid = tn.get("node_id").and_then(Value::as_str).unwrap_or("");
            let disp = tn
                .get("display_name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(nid)
                .to_string();
            let role = tn.get("role").and_then(Value::as_str).unwrap_or("peer");
            let heartbeat_age = tn.get("heartbeat_age_s").and_then(Value::as_u64)
                .map(|age| age.saturating_add(frame_age.map_or(0, |a| a.as_secs())));
            if role != "hub" && heartbeat_age.is_some_and(|age| age > rustmesh_core::PEER_DISPLAY_TTL_SECS) {
                continue;
            }
            let gpu_age_ms = if role == "hub" {
                tn["gpu_sample_age_ms"].as_u64()
                    .or_else(|| snap.compute_state["local_gpu"]["sample_age_ms"].as_u64())
            } else {
                tn["heartbeat_age_s"].as_u64().map(|s| s.saturating_mul(1000))
            };
            let gpu_fresh = snapshot_fresh && gpu_age_ms.zip(frame_age)
                .is_some_and(|(age, elapsed)| u128::from(age) + elapsed.as_millis() < 5_000);
            let gpu = tn
                .get("gpu_model")
                .and_then(Value::as_str)
                .unwrap_or("GPU")
                .to_string();
            let healthy = tn.get("healthy").and_then(Value::as_bool);
            let temp_c = tn.get("gpu_temp_c").and_then(Value::as_u64)
                .filter(|_| gpu_fresh).unwrap_or(0) as u32;
            let power_w = tn.get("gpu_power_w").and_then(Value::as_u64)
                .filter(|_| gpu_fresh).unwrap_or(0) as u32;
            let free_mib = tn
                .get("usable_vram_mib")
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                .max(0.0);
            let total_mib = tn.get("total_vram_mib")
                .filter(|_| gpu_fresh && tn.get("usable_vram_mib").and_then(Value::as_f64).is_some())
                .and_then(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(0.0).max(0.0);
            let usable_pct = if total_mib > 0.0 {
                ((free_mib / total_mib) * 100.0).clamp(0.0, 100.0) as f32
            } else { 0.0 };
            let rtt_ms = tn.get("rtt_ms").and_then(Value::as_f64).unwrap_or(0.0) as f32;

            let belief = beliefs
                .iter()
                .find(|b| b.get("node_id").and_then(Value::as_str) == Some(nid));
            let matched_peer = live_peers.iter().find(|pr| {
                pr.pointer("/node/node_id")
                    .or_else(|| pr.get("node_id"))
                    .and_then(Value::as_str)
                    .is_some_and(|id| id.eq_ignore_ascii_case(nid))
            });
            let matched_inv = inv_peers.iter().find(|ip| {
                ip.get("node_id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| id.eq_ignore_ascii_case(nid))
            });

            let health_pct = belief
                .and_then(|b| b.get("health_probability").and_then(Value::as_f64))
                .filter(|h| h.is_finite() && (0.0..=1.0).contains(h))
                .map(|h| (h * 100.0) as f32)
                .filter(|_| snapshot_fresh);
            let act = belief
                .and_then(|b| b.get("recommended_action").and_then(Value::as_str))
                .unwrap_or("none");

            let is_verifying = snapshot_fresh && pending_verifs.is_some_and(|m| {
                m.contains_key(nid)
                    || m.keys()
                        .any(|k| k.eq_ignore_ascii_case(nid) || k.eq_ignore_ascii_case(&disp))
            });
            let is_adv_target = adv_active_target.as_deref().is_some_and(|tid| {
                tid.eq_ignore_ascii_case(nid) || tid.eq_ignore_ascii_case(&disp)
            });

            let mut issue_tags: Vec<(String, bool)> = Vec::new();
            if let Some(drivers) = belief
                .and_then(|b| b.get("surprise_drivers"))
                .and_then(Value::as_array)
            {
                for d in drivers.iter().filter_map(Value::as_str) {
                    if let Some((lbl, crit)) = humanize_surprise_driver(d) {
                        push_unique_issue_tag(&mut issue_tags, lbl, crit);
                    }
                }
            }
            let tunnel_err = tn
                .get("last_tunnel_error")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    matched_peer
                        .and_then(|pr| pr.get("last_tunnel_error").and_then(Value::as_str))
                        .filter(|s| !s.trim().is_empty())
                });
            if tunnel_err.is_some() {
                push_unique_issue_tag(&mut issue_tags, "TUNNEL ERR".to_string(), true);
            }
            // Packet-loss warnings come from the patrol's interval delta
            // above. A connection lifetime counter cannot indicate a live fault.
            let is_stale = !snapshot_fresh || tn.get("stale").and_then(Value::as_bool).unwrap_or(false)
                || matched_peer
                    .and_then(|pr| pr.get("stale").and_then(Value::as_bool))
                    .unwrap_or(false)
                || matched_peer
                    .and_then(|pr| pr.get("heartbeat_age_s").and_then(Value::as_u64))
                    .is_some_and(|age| age > rustmesh_core::PEER_HEARTBEAT_STALE_SECS);
            if is_stale {
                push_unique_issue_tag(&mut issue_tags, "STALE".to_string(), true);
            }
            let disk_free_gb = tn
                .get("disk_free_gb")
                .and_then(Value::as_f64)
                .or_else(|| {
                    matched_peer.and_then(|pr| {
                        pr.pointer("/system_inventory/shard_cache_free_gb")
                            .and_then(Value::as_f64)
                    })
                })
                .or_else(|| {
                    matched_inv.and_then(|ip| {
                        ip.get("shard_cache_free_gb")
                            .or_else(|| ip.pointer("/system_inventory/shard_cache_free_gb"))
                            .and_then(Value::as_f64)
                    })
                });
            if let Some(free_gb) = disk_free_gb.filter(|&g| !is_stale && g.is_finite() && g >= 0.0) {
                if free_gb < self.op_disk_crit_gb {
                    push_unique_issue_tag(&mut issue_tags, format!("DISK {free_gb:.0}G"), true);
                } else if free_gb < self.op_disk_low_gb {
                    push_unique_issue_tag(&mut issue_tags, format!("DISK {free_gb:.0}G"), false);
                }
            }
            if temp_c >= self.op_thermal_crit_c {
                push_unique_issue_tag(&mut issue_tags, format!("THERM {temp_c}C"), true);
            } else if temp_c >= self.op_thermal_warn_c {
                push_unique_issue_tag(&mut issue_tags, format!("THERM {temp_c}C"), false);
            }
            if is_verifying {
                push_unique_issue_tag(&mut issue_tags, "VERIFYING".to_string(), false);
            }

            let is_shielded = snapshot_fresh && role == "hub" && yield_on;
            let is_standby = snapshot_fresh && !standby.is_empty() && (standby == nid || standby == disp);
            let is_offline = !snapshot_fresh || is_stale
                || tn.get("is_offline").and_then(Value::as_bool) == Some(true);
            let is_remediating = snapshot_fresh && (is_verifying || (adv_active_now && is_adv_target));
            if is_shielded {
                protecting_name = Some(disp.clone());
            }
            if snapshot_fresh && healthy == Some(false) {
                push_unique_issue_tag(&mut issue_tags, "NEEDS ATTENTION".to_string(), true);
            }
            any_healing |= is_remediating;
            let active_verb = if is_shielded {
                let y_reason = snap
                    .compute_state
                    .pointer("/yield_local_gpu/reason")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if y_reason.contains("cotenant") {
                    Some("Shielding app · Using pool".to_string())
                } else {
                    Some("Shielded · Using pool".to_string())
                }
            } else if is_verifying {
                Some("Verifying recovery".to_string())
            } else if is_remediating && act == "heal_loopback_rpc" {
                Some("Restoring tunnel".to_string())
            } else if is_remediating && act == "prune_stale_shard_cache" {
                Some("Clearing cache".to_string())
            } else if is_remediating && act == "flush_idle_local_serve" {
                Some("Cooling GPU".to_string())
            } else if is_remediating && act == "refresh_system_inventory" {
                Some("Syncing specs".to_string())
            } else if is_adv_target && adv_active_now {
                Some("Running diagnostics".to_string())
            } else {
                None
            };

            let active_reqs = tn
                .get("active_requests")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let live_bps = tn.get("tunnel_tx_rx_bytes_per_second")
                .filter(|_| !is_offline && tn["auth_verified"] == true && healthy == Some(true))
                .and_then(Value::as_array)
                .filter(|pair| pair.len() == 2)
                .and_then(|pair| Some(pair[0].as_u64()? as f64 + pair[1].as_u64()? as f64));
            let raw_route = tn
                .get("connection_route")
                .and_then(Value::as_str)
                .unwrap_or("");
            let route_label = if raw_route.is_empty() && role == "hub" {
                "Local Hub".to_string()
            } else if raw_route.is_empty() {
                "Mesh".to_string()
            } else {
                theme_route_label(raw_route).to_string()
            };
            sentinel_nodes.push(SentinelNodeVisual {
                node_id: nid.to_string(),
                display_name: disp,
                is_hub: role == "hub",
                route_label,
                os_family: tn
                    .get("os_family")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                gpu_short: gpu,
                health_pct: health_pct.filter(|_| !is_offline),
                temp_c: if is_offline { 0 } else { temp_c },
                power_w: if is_offline { 0 } else { power_w },
                vram_usable_pct: if is_offline { 0.0 } else { usable_pct },
                vram_free_gb: if is_offline { 0.0 } else { (free_mib / 1024.0) as f32 },
                vram_total_gb: if is_offline { 0.0 } else { (total_mib / 1024.0) as f32 },
                is_shielded,
                is_standby,
                is_offline,
                active_verb,
                rtt_ms: if is_offline { 0.0 } else { rtt_ms },
                active_requests: if is_offline { 0 } else { active_reqs },
                live_traffic_bps: live_bps,
                issue_tags,
                is_remediating,
            });
        }

        // Disambiguate duplicate hostnames across nodes sharing the same OS default hostname
        {
            let label_inputs: Vec<(String, String, String)> = sentinel_nodes
                .iter()
                .map(|n| (n.node_id.clone(), n.display_name.clone(), n.gpu_short.clone()))
                .collect();
            let disambiguated = crate::theme::disambiguate_peer_labels(&label_inputs);
            for (n, lbl) in sentinel_nodes.iter_mut().zip(disambiguated) {
                n.display_name = lbl;
            }
        }

        // Surface dropped-out known peers on the radar (deduplicated against topology_nodes)
        let mut any_offline = sentinel_nodes.iter().any(|n| n.is_offline);
        if let Some(dropped) = p.get("dropped_out_peers").and_then(Value::as_array) {
            for dp in dropped {
                let recent = dp.get("last_seen_epoch_s").and_then(Value::as_u64)
                    .zip(current_epoch_s)
                    .and_then(|(seen, now)| now.checked_sub(seen))
                    .is_some_and(|age| age <= rustmesh_core::PEER_DISPLAY_TTL_SECS);
                if !recent { continue; }
                let raw_id = dp
                    .get("node_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let disp = dp
                    .get("display_name")
                    .and_then(Value::as_str)
                    .or_else(|| dp.get("node_id").and_then(Value::as_str))
                    .unwrap_or("Offline Node")
                    .to_string();
                let is_verifying = snapshot_fresh && pending_verifs.is_some_and(|m| {
                    (!raw_id.is_empty() && m.contains_key(&raw_id))
                        || m.keys().any(|k| {
                            (!raw_id.is_empty() && k.eq_ignore_ascii_case(&raw_id))
                                || k.eq_ignore_ascii_case(&disp)
                        })
                });
                if let Some(existing) = sentinel_nodes.iter_mut().find(|sn| {
                    (!raw_id.is_empty() && sn.node_id.eq_ignore_ascii_case(&raw_id))
                        || sn.display_name.eq_ignore_ascii_case(&disp)
                }) {
                    // A current connection takes precedence over historical recovery records.
                    if !existing.is_offline { continue; }
                    any_offline = true;
                    existing.is_offline = true;
                    existing.is_remediating = snapshot_fresh && (is_verifying
                        || (adv_active_now && adv_active_target.as_deref().is_some_and(|target|
                            target.eq_ignore_ascii_case(&raw_id) || target.eq_ignore_ascii_case(&disp))));
                    existing.health_pct = None;
                    existing.temp_c = 0;
                    existing.power_w = 0;
                    existing.vram_total_gb = 0.0;
                    existing.vram_free_gb = 0.0;
                    existing.vram_usable_pct = 0.0;
                    existing.rtt_ms = 0.0;
                    existing.active_requests = 0;
                    existing.live_traffic_bps = None;
                    push_unique_issue_tag(&mut existing.issue_tags, "OFFLINE".to_string(), true);
                    if is_verifying {
                        push_unique_issue_tag(&mut existing.issue_tags, "VERIFYING".to_string(), false);
                    }
                    existing.active_verb = existing.is_remediating.then(|| {
                        if is_verifying { "Verifying recovery" } else { "Diagnostics active" }.to_string()
                    });
                } else {
                    any_offline = true;
                    let mut issue_tags = vec![("OFFLINE".to_string(), true)];
                    if is_verifying {
                        issue_tags.push(("VERIFYING".to_string(), false));
                    }
                    sentinel_nodes.push(SentinelNodeVisual {
                        node_id: raw_id,
                        display_name: disp,
                        is_hub: false,
                        route_label: "Offline".to_string(),
                        os_family: dp
                            .get("os_family")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        gpu_short: "Offline peer".to_string(),
                        health_pct: None,
                        temp_c: 0,
                        power_w: 0,
                        vram_usable_pct: 0.0,
                        vram_free_gb: 0.0,
                        vram_total_gb: 0.0,
                        is_shielded: false,
                        is_standby: false,
                        is_offline: true,
                        active_verb: is_verifying.then(|| "Verifying recovery".to_string()),
                        rtt_ms: 0.0,
                        active_requests: 0,
                        live_traffic_bps: None,
                        issue_tags,
                        is_remediating: snapshot_fresh && is_verifying,
                    });
                }
            }
        }

        if page == crate::Page::Diagnostics {
            self.render_operator_fixer_and_activity(ui, snap, p, &sentinel_nodes);
            return;
        }
        let any_pending_verif = snapshot_fresh && pending_verifs.is_some_and(|m| !m.is_empty());
        let first_remediating = sentinel_nodes.iter().find(|n| n.is_remediating);
        let llm_enabled_for_radar = self.op_advisor_enabled || adv_active_now;
        let remediation_active = snapshot_fresh && (adv_active_now || any_pending_verif || first_remediating.is_some());
        let remediation_target = adv_active_target
            .clone()
            .or_else(|| first_remediating.map(|n| n.node_id.clone()));
        let remediation_phase = if adv_active_now && !adv_active_phase.is_empty() {
            adv_active_phase.clone()
        } else if any_pending_verif {
            "VERIFYING".to_string()
        } else {
            String::new()
        };
        let has_step = remediation_active && adv_step_idx > 0 && adv_step_idx <= adv_step_total;
        let remediation_step_idx = if has_step { adv_step_idx } else { 0 };
        let remediation_step_total = if has_step { adv_step_total } else { 0 };
        let llm_exact_action = if adv_active_now && !adv_active_step.is_empty() {
            adv_active_step
        } else if remediation_active && any_offline {
            if !adv_last_act.is_empty() && adv_last_act != "none" {
                format!("Recommended action · {adv_last_act} · {adv_diag}")
            } else if !adv_diag.is_empty() {
                adv_diag.to_string()
            } else {
                "Action details unavailable".to_string()
            }
        } else if let Some(verb) = first_remediating.and_then(|n| n.active_verb.as_deref()) {
            format!("{verb} on {}", first_remediating.map(|n| n.display_name.as_str()).unwrap_or("peer"))
        } else {
            adv_diag.to_string()
        };

        let caption = if !snap.online {
            "Offline".to_string()
        } else if !snapshot_fresh {
            "Waiting for telemetry".to_string()
        } else if adv_active_now {
            if adv_active_phase.is_empty() {
                "Auto-remediation active".to_string()
            } else {
                format!("Auto-remediation · {adv_active_phase}")
            }
        } else if any_offline {
            if remediation_active { "Peer unavailable · Recovery active" } else { "Peer unavailable" }.to_string()
        } else if let Some(ref p_name) = protecting_name {
            format!("Shielding {p_name} · Routing pool")
        } else if any_healing {
            "Self-healing in progress".to_string()
        } else if sentinel_nodes.is_empty() || sentinel_nodes.iter().any(|n| n.health_pct.is_none()) {
            "Health unavailable".to_string()
        } else if sentinel_nodes.iter().any(|n| n.health_pct.is_some_and(|h| h < 90.0) || !n.issue_tags.is_empty()) {
            "Fleet needs attention".to_string()
        } else {
            format!("No issues reported · {} nodes", sentinel_nodes.len())
        };

        let configured_model = self.op_advisor_model.trim();
        let adv_model_for_radar = if !adv_active_now
            && !configured_model.is_empty()
            && !configured_model.eq_ignore_ascii_case("auto")
        {
            configured_model.to_string()
        } else {
            p.pointer("/advisor/model_used")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(configured_model)
                .to_string()
        };
        let adv_conf_for_radar = remediation_target.as_deref()
            .or_else(|| self.selected_sentinel_node.and_then(|i| sentinel_nodes.get(i)).map(|n| n.node_id.as_str()))
            .and_then(|id| p.get("advisor_by_node")?.get(id))
            .filter(|rec| rec["model_used"].as_str() == Some(adv_model_for_radar.as_str()))
            .and_then(|rec| rec["confidence"].as_f64())
            .filter(|c| c.is_finite() && (0.0..=1.0).contains(c) && snapshot_fresh)
            .map(|c| (c * 100.0) as f32);

        let patrol_cycles = p
            .get("completed_patrol_cycles")
            .and_then(Value::as_u64);
        let current_epoch_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).ok()
            .and_then(|elapsed| u64::try_from(elapsed.as_millis()).ok());
        let patrol_sample = patrol_cycles
            .zip(snap.last_ws_epoch_ms)
            .filter(|(_, epoch)| current_epoch_ms.is_some_and(|now| {
                *epoch <= now && now - *epoch < 5_000
            }))
            .zip(snap.last_ws_frame_at)
            .map(|((cycles, emitted_epoch_ms), received_at)| crate::canvas_sentinel::SentinelPatrolSample {
                cycles, emitted_epoch_ms, received_at,
                connection_generation: snap.ws_connection_generation,
            });
        let core_vis = SentinelCoreVisual {
            online: snapshot_fresh,
            patrol_cycles: patrol_cycles.unwrap_or(0),
            patrol_sample,
            protecting_hub: protecting_name.is_some(),
            healing_active: any_healing,
            llm_enabled: llm_enabled_for_radar,
            llm_fixer_active: remediation_active,
            llm_target_node_id: remediation_target,
            llm_phase: remediation_phase,
            llm_exact_action,
            llm_step_index: remediation_step_idx,
            llm_step_total: remediation_step_total,
            llm_model_label: adv_model_for_radar,
            llm_confidence_pct: adv_conf_for_radar,
            patrol_interval_secs: self.op_patrol_secs as f32,
            caption,
            open_escalations: open_notifs.len(),
        };

        if self.live_capture.as_ref().is_some_and(|c| c.network.is_some()) {
            for (i, node) in sentinel_nodes.iter_mut().enumerate() {
                node.display_name = if node.is_hub { "Primary hub".into() } else { format!("{} · {i}", node.route_label) };
            }
        }
        glass_card(ui, |ui| {
            if let Some(clicked_idx) = draw_operator_sentinel_canvas(
                ui,
                &core_vis,
                &sentinel_nodes,
                self.selected_sentinel_node,
                now_s,
                &mut self.radar_camera,
            ) {
                self.selected_sentinel_node = Some(clicked_idx);
            }

            if let Some(sel) = self
                .selected_sentinel_node
                .and_then(|i| sentinel_nodes.get(i))
            {
                ui.add_space(8.0);
                let reset_busy = self
                    .backend
                    .is_path_in_flight("/v1/rustmesh/operator/reset-circuit");
                let oob_busy = self
                    .backend
                    .is_path_in_flight("/v1/rustmesh/operator/oob-test");
                let forget_busy = self
                    .backend
                    .is_path_in_flight("/v1/rustmesh/operator/known-peers/forget");
                let node_adv = p
                    .pointer(&format!("/advisor_by_node/{}", sel.node_id))
                    .and_then(Value::as_object);
                let node_diag = node_adv
                    .and_then(|o| o.get("diagnosis").and_then(Value::as_str))
                    .filter(|s| !s.is_empty())
                    .unwrap_or("");
                let node_conf =
                    node_adv.and_then(|o| o.get("confidence").and_then(Value::as_f64));
                let node_exhausted = p
                    .pointer(&format!("/exhausted_actions_by_node/{}", sel.node_id))
                    .and_then(Value::as_array)
                    .map(|a| a.len())
                    .unwrap_or(0);
                let node_quarantined = p
                    .pointer(&format!("/flapping_quarantine_until/{}", sel.node_id))
                    .and_then(Value::as_u64)
                    .is_some();
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(&sel.display_name)
                            .color(TEXT_PRIMARY)
                            .strong()
                            .size(12.5),
                    );
                    if node_quarantined {
                        badge(ui, "FLAP QUARANTINE", STATE_ERR);
                    }
                    if node_exhausted > 0 {
                        badge(ui, &format!("{node_exhausted} tool(s) exhausted"), STATE_WARN);
                    }
                    if let Some(c) = node_conf {
                        badge(ui, &format!("{:.0}% conf", c * 100.0), ACCENT_CYAN);
                    }
                    if sel.is_offline {
                        ui.label(
                            RichText::new(if node_diag.is_empty() {
                                "Offline · awaiting diagnostic assessment (auto-clears on reconnect)"
                                    .to_string()
                            } else {
                                format!("Offline · {node_diag}")
                            })
                            .color(STATE_WARN)
                            .size(11.5),
                        );
                        if ui
                            .add_enabled(
                                snap.online && !reset_busy,
                                egui::Button::new(if reset_busy {
                                    "Resetting..."
                                } else {
                                    "Reset Circuit & Retry"
                                })
                                .small(),
                            )
                            .clicked()
                        {
                            self.backend.dispatch(StudioAction::PostJson {
                                label: format!("Reset & Retry '{}'", sel.display_name),
                                path: "/v1/rustmesh/operator/reset-circuit".into(),
                                body: json!({ "node_id": sel.node_id, "run_patrol_now": true }),
                                headers: vec![],
                            });
                        }
                        if ui
                            .add_enabled(
                                snap.online && !oob_busy,
                                egui::Button::new(if oob_busy { "Probing..." } else { "Test OOB" })
                                    .small(),
                            )
                            .clicked()
                        {
                            self.backend.dispatch(StudioAction::PostJson {
                                label: format!("OOB Probe '{}'", sel.display_name),
                                path: "/v1/rustmesh/operator/oob-test".into(),
                                body: json!({ "node_id": sel.node_id }),
                                headers: vec![],
                            });
                        }
                        if ui
                            .add_enabled(
                                snap.online && !forget_busy,
                                danger_button("Forget").small(),
                            )
                            .on_disabled_hover_text("Hub must be online to forget a retired peer.")
                            .clicked()
                        {
                            self.backend.dispatch(StudioAction::PostJson {
                                label: format!("Forget '{}'", sel.display_name),
                                path: "/v1/rustmesh/operator/known-peers/forget".into(),
                                body: json!({ "node_id": sel.node_id }),
                                headers: vec![],
                            });
                            self.selected_sentinel_node = None;
                        }
                    } else {
                        let mut parts = vec![
                            sel.gpu_short.clone(),
                            sel.health_pct.map_or_else(|| "Health unavailable".to_string(), |h| format!("{h:.0}% health")),
                        ];
                        if sel.temp_c > 0 && sel.power_w > 0 {
                            parts.push(format!("{}°C / {}W", sel.temp_c, sel.power_w));
                        } else if sel.temp_c > 0 {
                            parts.push(format!("{}°C", sel.temp_c));
                        } else if sel.power_w > 0 {
                            parts.push(format!("{}W", sel.power_w));
                        }
                        if sel.vram_total_gb > 0.05 {
                            parts.push(format!("{:.1}/{:.0} GB usable VRAM", sel.vram_free_gb, sel.vram_total_gb));
                        }
                        if sel.is_hub {
                            parts.push("Primary Hub".to_string());
                        } else if sel.rtt_ms > 0.005 {
                            parts.push(format!("{} · {:.2} ms", sel.route_label, sel.rtt_ms));
                        } else {
                            parts.push(sel.route_label.clone());
                        }
                        ui.label(
                            RichText::new(parts.join("  ·  "))
                                .color(TEXT_MUTED)
                                .size(11.5),
                        );
                        if !sel.is_hub
                            && ui
                                .add_enabled(
                                    snap.online && !oob_busy,
                                    egui::Button::new(if oob_busy {
                                        "Probing..."
                                    } else {
                                        "Test OOB"
                                    })
                                    .small(),
                                )
                                .clicked()
                        {
                            self.backend.dispatch(StudioAction::PostJson {
                                label: format!("OOB Probe '{}'", sel.display_name),
                                path: "/v1/rustmesh/operator/oob-test".into(),
                                body: json!({ "node_id": sel.node_id }),
                                headers: vec![],
                            });
                        }
                    }
                });
            }
        });
    }
}
