//! Enterprise Security (Scoped RBAC Tokens, BLAKE3 Audit Chain & Signed Alert Webhooks)
//! plus Keyboard Shortcuts & Accessibility Legend (`F1`) for RustMesh Studio.

use egui::{RichText, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::theme::{
    accent_card, badge, danger_button, primary_button, section_title, ACCENT_CYAN, ACCENT_VIOLET,
    STATE_ERR, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::{NavTab, RustMeshStudioApp};

impl RustMeshStudioApp {

    pub(crate) fn alert_webhook_payload(&self) -> Value {
        json!({
            "enabled": self.webhook_enabled, "url": self.webhook_url.trim(),
            "hmac_secret": (!self.webhook_secret.trim().is_empty()).then(|| self.webhook_secret.trim().to_string())
        })
    }

    pub(crate) fn handle_global_keyboard_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let mut switch_to: Option<NavTab> = None;
        let mut toggle_help = false;
        let mut close_help = false;

        ctx.input(|i| {
            if i.key_pressed(egui::Key::F1) {
                toggle_help = true;
            }
            if i.key_pressed(egui::Key::Escape) && self.show_shortcuts_modal {
                close_help = true;
            }
            if i.modifiers.command {
                if i.key_pressed(egui::Key::Num1) {
                    switch_to = Some(NavTab::Topology);
                } else if i.key_pressed(egui::Key::Num2) {
                    switch_to = Some(NavTab::DeployNodes);
                } else if i.key_pressed(egui::Key::Num3) {
                    switch_to = Some(NavTab::HardwareAndBench);
                } else if i.key_pressed(egui::Key::Num4) {
                    switch_to = Some(NavTab::FleetOperator);
                } else if i.key_pressed(egui::Key::Num5) {
                    switch_to = Some(NavTab::ConfigAndAudit);
                }
            }
        });

        if let Some(tab) = switch_to {
            self.active_tab = tab;
        }
        if toggle_help {
            self.show_shortcuts_modal = !self.show_shortcuts_modal;
        } else if close_help {
            self.show_shortcuts_modal = false;
        }
    }

    pub(crate) fn render_shortcuts_modal_if_open(&mut self, ctx: &egui::Context) {
        if !self.show_shortcuts_modal {
            return;
        }
        let mut open = self.show_shortcuts_modal;
        egui::Window::new("Keyboard Shortcuts & Accessibility")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(420.0)
            .show(ctx, |ui| {
                let mod_key = crate::PRIMARY_SHORTCUT_MOD;
                let nav_keys = format!("{mod_key}+1 .. {mod_key}+5");
                egui::Grid::new("studio_shortcuts_grid")
                    .num_columns(2)
                    .spacing([18.0, 6.0])
                    .show(ui, |ui| {
                        for (keys, desc) in [
                            (nav_keys.as_str(), "Jump directly across the 5 Studio workspace tabs"),
                            ("LIVE WS", "Continuous real-time telemetry stream (no manual refresh needed)"),
                            ("Tab / Shift+Tab", "Traverse interactive buttons, sliders, and inputs"),
                            ("Space / Enter", "Activate focused button or toggle focused checkbox"),
                            ("F1 / Esc", "Toggle or close this keyboard shortcuts legend"),
                        ] {
                            badge(ui, keys, ACCENT_CYAN);
                            ui.label(RichText::new(desc).color(TEXT_PRIMARY).size(12.0));
                            ui.end_row();
                        }
                    });
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "Accessibility: All custom vector navigation controls publish egui WidgetInfo role and selection states for assistive screen readers.",
                    )
                    .color(TEXT_DIM)
                    .size(11.0),
                );
            });
        self.show_shortcuts_modal = open;
    }

    pub(crate) fn sync_webhook_settings(&mut self, snap: &ClusterLiveSnapshot) {
        let Some(hook) = snap.compute_state.pointer("/security_summary/alert_webhook") else {
            return;
        };
        let Some(enabled) = hook.get("enabled").and_then(Value::as_bool) else {
            return;
        };
        let current = self.alert_webhook_payload();
        if self.webhook_save.observe(&self.backend, snap, Some(hook), &current) == Some(true) {
            self.webhook_dirty = false;
            self.webhook_secret.clear();
        }
        if !snap.online || self.webhook_dirty || self.webhook_save.pending() {
            return;
        }
        self.webhook_enabled = enabled;
        // The hub permits its unchanged masked URL for edits to the other settings.
        // Preserve a complete URL already owned by this form after a confirmed save.
        if self.webhook_url.is_empty() {
            if let Some(url) = hook.get("url").and_then(Value::as_str) {
                self.webhook_url = url.to_string();
            }
        }
    }

    pub(crate) fn render_enterprise_security_card(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        let rbac = snap
            .compute_state
            .pointer("/security_summary/rbac")
            .unwrap_or(&Value::Null);
        let auth_known = rbac.get("auth_enforced").and_then(Value::as_bool).is_some();
        let hook = snap
            .compute_state
            .pointer("/security_summary/alert_webhook")
            .unwrap_or(&Value::Null);

        let auth_enforced = rbac
            .get("auth_enforced")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let active_tokens = rbac
            .get("active_scoped_tokens")
            .and_then(Value::as_u64)
            .map_or_else(|| "Unavailable".to_string(), |v| v.to_string());
        let denied_total = rbac
            .get("rbac_denied_total")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let audit_entries = rbac
            .pointer("/audit_ledger/entries_total")
            .and_then(Value::as_u64)
            .map_or_else(|| "Unavailable".to_string(), |v| v.to_string());
        let head_hash = rbac
            .pointer("/audit_ledger/head_blake3")
            .and_then(Value::as_str)
            .unwrap_or("Unavailable");
        let short_hash: String = head_hash.chars().take(12).collect();

        let vault_backend = snap
            .compute_state
            .pointer("/security_summary/oob_secret_vault/backend")
            .and_then(Value::as_str)
            .unwrap_or("");
        let hook_enabled = hook
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let hook_delivered = hook
            .get("delivered_total")
            .and_then(Value::as_u64)
            .map_or_else(|| "Unavailable".to_string(), |v| v.to_string());

        accent_card(ui, ACCENT_CYAN, |ui| {
            section_title(
                ui,
                "Access and security",
                "Manage API access, audit records and alert delivery",
            );
            ui.horizontal_wrapped(|ui| {
                if !snap.online {
                    badge(ui, "Security status unavailable · hub disconnected", STATE_ERR);
                } else {
                    if !auth_known {
                        badge(ui, "Authentication status unavailable", TEXT_MUTED);
                    } else if auth_enforced {
                        badge(ui, "API authentication required", STATE_OK);
                    } else {
                        badge(ui, "Loopback access open", ACCENT_CYAN);
                    }
                    badge(ui, &format!("Scoped tokens · {active_tokens}"), TEXT_MUTED);
                    badge(
                        ui,
                        &format!("Audit entries · {audit_entries} · {short_hash}"),
                        TEXT_MUTED,
                    );
                    if !vault_backend.is_empty() {
                        badge(
                            ui,
                            &format!("Credential vault · {}", vault_backend.to_ascii_uppercase()),
                            STATE_OK,
                        );
                    }
                    if denied_total > 0 {
                        badge(ui, &format!("Denied requests · {denied_total}"), STATE_WARN);
                    }
                    if hook_enabled {
                        badge(ui, &format!("Webhook enabled · {hook_delivered} delivered"), STATE_OK);
                    } else if hook.get("enabled").and_then(Value::as_bool) == Some(false) {
                        badge(ui, "Webhook disabled", TEXT_MUTED);
                    } else {
                        badge(ui, "Webhook status unavailable", TEXT_MUTED);
                    }
                }
            });

            ui.add_space(6.0);
            let has_session_key = self.backend.effective_api_key().is_some();
            let admin_key_w = (ui.available_width() - 280.0).clamp(240.0, 420.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("Studio API key");
                ui.add(
                    egui::TextEdit::singleline(&mut self.rbac_admin_key_input)
                        .password(true)
                        .desired_width(admin_key_w)
                        .hint_text(if has_session_key {
                            "Enter a replacement session key"
                        } else {
                            "Enter the Studio administrator key"
                        }),
                );
                if ui
                    .add_enabled(
                        !self.rbac_admin_key_input.trim().is_empty(),
                        egui::Button::new("Apply key"),
                    )
                    .on_hover_text("Authenticates this Studio session against an RBAC-enforced Hub")
                    .on_disabled_hover_text("Paste a Studio Admin API key first to apply it to this session.")
                    .clicked()
                {
                    let key = self.rbac_admin_key_input.trim().to_string();
                    self.rbac_admin_key_input.clear();
                    self.backend.set_session_api_key(Some(key));
                }
                if has_session_key
                    && ui
                        .small_button("Clear key")
                        .on_hover_text("Clears the in-memory Studio session API key")
                        .clicked()
                {
                    self.backend.set_session_api_key(None);
                }
                if has_session_key {
                    badge(ui, "Session key configured", STATE_OK);
                }
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("Token label");
                ui.add(
                    egui::TextEdit::singleline(&mut self.rbac_token_label)
                        .desired_width(155.0)
                        .hint_text("Describe who will use this token"),
                );
                ui.label("Scope:");
                for (val, title) in [
                    ("inference", "Inference only"),
                    ("peer_enrol", "Peer Enrol"),
                    ("operator_admin", "Operator administrator"),
                ] {
                    if ui
                        .selectable_label(self.rbac_token_scope == val, title)
                        .clicked()
                    {
                        self.rbac_token_scope = val.to_string();
                    }
                }
                ui.label("RPM Quota:");
                ui.add(
                    egui::DragValue::new(&mut self.rbac_token_rpm)
                        .range(0..=10_000)
                        .speed(5.0)
                        .suffix(" /m"),
                )
                .on_hover_text("0 = unlimited requests per minute");

                if ui
                    .add_enabled(snap.online, primary_button("Mint Scoped Token"))
                    .on_hover_text("Mints a scoped token without locking out existing unauthenticated Studio sessions")
                    .on_disabled_hover_text("Start the Hub daemon first to mint scoped RBAC tokens.")
                    .clicked()
                {
                    let rpm = (self.rbac_token_rpm > 0).then_some(self.rbac_token_rpm);
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Mint Scoped RBAC Token".into(),
                        path: "/v1/rustmesh/security/rbac/tokens".into(),
                        body: json!({
                            "label": self.rbac_token_label.trim(),
                            "scope": self.rbac_token_scope,
                            "rpm_limit": rpm
                        }),
                        headers: vec![],
                    });
                }

                let toggle_lbl = if auth_enforced {
                    "Disable API authentication"
                } else {
                    "Require API authentication"
                };
                let toggle_btn = if auth_enforced {
                    danger_button(toggle_lbl)
                } else {
                    egui::Button::new(toggle_lbl)
                };
                if ui
                    .add_enabled(snap.online && auth_known, toggle_btn)
                    .on_hover_text(if auth_enforced {
                        "Returns local loopback endpoints to open non-RBAC mode"
                    } else {
                        "Enables RBAC enforcement (auto-mints & adopts an Operator administrator key for this Studio session if none is active)"
                    })
                    .on_disabled_hover_text("Wait for the connected hub to report its authentication status.")
                    .clicked()
                {
                    let body = if !auth_enforced && !has_session_key {
                        json!({
                            "label": "studio-session-admin",
                            "scope": "operator_admin",
                            "enforce_rbac": true
                        })
                    } else {
                        json!({ "enforce_rbac": !auth_enforced })
                    };
                    self.backend.dispatch(StudioAction::PostJson {
                        label: toggle_lbl.into(),
                        path: "/v1/rustmesh/security/rbac/tokens".into(),
                        body,
                        headers: vec![],
                    });
                }
            });

            if let Some(raw_tok) = snap
                .last_minted_token
                .get("token")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                let scope_s = snap
                    .last_minted_token
                    .get("scope")
                    .and_then(Value::as_str)
                    .unwrap_or("scoped");
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    badge(ui, &format!("New {scope_s} token · copy once"), STATE_WARN);
                    ui.label(RichText::new(raw_tok).monospace().color(STATE_OK).size(11.0));
                    if ui.small_button("Copy Token").clicked() {
                        ui.ctx().copy_text(raw_tok.to_string());
                        self.backend
                            .show_toast("Copied newly minted RBAC token to clipboard");
                    }
                    if ui
                        .small_button("Dismiss Token")
                        .on_hover_text("Clear this one-time RBAC token from Studio memory")
                        .clicked()
                    {
                        self.backend.clear_last_minted_token();
                    }
                });
            }

            if let Some(arr) = rbac.get("tokens").and_then(Value::as_array) {
                let active_list: Vec<&Value> = arr
                    .iter()
                    .filter(|t| t.get("revoked").and_then(Value::as_bool) == Some(false))
                    .collect();
                if !active_list.is_empty() {
                    ui.add_space(4.0);
                    egui::ScrollArea::vertical()
                        .id_salt("rbac_active_tokens_scroll")
                        .max_height(220.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            for tok in active_list {
                                let tid =
                                    tok.get("token_id").and_then(Value::as_str).unwrap_or("");
                                let lbl =
                                    tok.get("label").and_then(Value::as_str).unwrap_or("key");
                                let sc = tok
                                    .get("scope")
                                    .and_then(Value::as_str)
                                    .unwrap_or("Scope unavailable");
                                let pref = tok
                                    .get("token_prefix")
                                    .and_then(Value::as_str)
                                    .unwrap_or("Prefix unavailable");
                                let rpm = tok.get("rpm_limit").and_then(Value::as_u64);
                                ui.horizontal_wrapped(|ui| {
                                    badge(ui, sc, ACCENT_CYAN);
                                    ui.label(RichText::new(lbl).strong().size(11.5));
                                    ui.label(
                                        RichText::new(pref)
                                            .monospace()
                                            .color(TEXT_MUTED)
                                            .size(11.0),
                                    );
                                    if let Some(r) = rpm {
                                        badge(ui, &format!("{r} req/m"), ACCENT_VIOLET);
                                    }
                                    if ui
                                        .add_enabled(
                                            snap.online,
                                            danger_button("Revoke").small(),
                                        )
                                        .on_disabled_hover_text(
                                            "Start the Hub daemon first to revoke scoped tokens.",
                                        )
                                        .clicked()
                                    {
                                        self.backend.dispatch(StudioAction::PostJson {
                                            label: format!("Revoke {tid}"),
                                            path: "/v1/rustmesh/security/rbac/revoke".into(),
                                            body: json!({ "token_id": tid }),
                                            headers: vec![],
                                        });
                                    }
                                });
                            }
                        });
                }
            }

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);
            let webhook_url_w = (ui.available_width() - 320.0).clamp(260.0, 480.0);
            ui.add_enabled_ui(snap.online, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(&mut self.webhook_enabled, "Enable Alert Webhook")
                        .on_disabled_hover_text(
                            "Start the Hub daemon first to configure signed alert webhooks.",
                        )
                        .changed()
                    {
                        self.webhook_dirty = true;
                    }
                    ui.label("URL:");
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut self.webhook_url)
                                .desired_width(webhook_url_w)
                                .hint_text("Webhook HTTPS endpoint"),
                        )
                        .changed()
                    {
                        self.webhook_dirty = true;
                    }
                    ui.label("HMAC Secret:");
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut self.webhook_secret)
                                .password(true)
                                .desired_width(145.0)
                                .hint_text("Optional SHA-256 key"),
                        )
                        .changed()
                    {
                        self.webhook_dirty = true;
                    }
                    let hook_busy = self.backend.is_path_in_flight("/v1/rustmesh/security/alert-webhook");
                    let can_save_hook = snap.online && !hook_busy
                        && (!self.webhook_enabled || !self.webhook_url.trim().is_empty());
                    if ui
                        .add_enabled(can_save_hook, egui::Button::new(if hook_busy { "Saving webhook…" } else { "Save Alert Webhook" }))
                        .on_disabled_hover_text(if !snap.online {
                            "Start the Hub daemon first to save webhook settings."
                        } else {
                            "Enter a target HTTPS webhook URL or uncheck Enable Alert Webhook."
                        })
                        .clicked()
                    {
                        self.webhook_dirty = true;
                        let body = self.alert_webhook_payload();
                        self.webhook_save.begin(&self.backend, "/v1/rustmesh/security/alert-webhook", "Save Signed Alert Webhook", body.clone(), true);
                        self.backend.dispatch(StudioAction::PostJson {
                            label: "Save Signed Alert Webhook".into(),
                            path: "/v1/rustmesh/security/alert-webhook".into(),
                            body,
                            headers: vec![],
                        });
                    }
                    if self.webhook_save.pending() { badge(ui, "Awaiting hub confirmation", ACCENT_CYAN); }
                    else if self.webhook_dirty { badge(ui, "Unsaved changes", STATE_WARN); }
                    if let Some(message) = &self.webhook_save.feedback { ui.label(RichText::new(message).color(TEXT_MUTED)); }
                    if ui
                        .add_enabled(
                            snap.online && !self.backend.is_path_in_flight("/v1/rustmesh/security/alert-webhook/test") && (!self.webhook_url.trim().is_empty() || hook_enabled),
                            egui::Button::new("Send Signed Test Alert"),
                        )
                        .on_disabled_hover_text(
                            "Enter an Alert Webhook URL while the Hub is online to send a signed test payload.",
                        )
                        .clicked()
                    {
                        let sec = (!self.webhook_secret.trim().is_empty())
                            .then(|| self.webhook_secret.trim().to_string());
                        self.backend.dispatch(StudioAction::PostJson {
                            label: "Test Signed Alert Webhook".into(),
                            path: "/v1/rustmesh/security/alert-webhook/test".into(),
                            body: json!({
                                "url": self.webhook_url.trim(),
                                "hmac_secret": sec
                            }),
                            headers: vec![],
                        });
                    }
                });
            });
        });
    }
}
