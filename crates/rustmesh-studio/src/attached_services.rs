//! Native presentation of the gateway's live attached-service inventory.

use std::time::{SystemTime, UNIX_EPOCH};

use egui::{Color32, RichText, Ui};
use serde_json::Value;

use crate::theme::{
    badge, glass_card, section_title, ACCENT_CYAN, BRAND_COPPER, STATE_ERR, STATE_OK, STATE_WARN,
    TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};

fn has_live_discovered_models(endpoint: &Value) -> bool {
    let verified_models = endpoint
        .get("models")
        .and_then(Value::as_array)
        .is_some_and(|list| list.iter().any(verified_alias));
    let live_deployments = endpoint
        .get("deployments")
        .and_then(Value::as_array)
        .is_some_and(|list| !list.is_empty());
    verified_models || live_deployments
}

/// Keep genuinely live hosted routes visible above the map without showing unverified catalogues.
pub(crate) fn summary(ui: &mut Ui, compute: &Value) {
    let services: Vec<&Value> = compute
        .get("attached_endpoints")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|ep| has_live_discovered_models(ep))
        .collect();
    if services.is_empty() {
        return;
    }
    ui.add_space(5.0);
    ui.separator();
    for service in services {
        let (state, colour) = status(string(service, "state").unwrap_or_default());
        let models = service.get("models").and_then(Value::as_array);
        let name = public_text(string(service, "label"), 120);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Hosted").color(TEXT_MUTED).size(12.5));
            ui.label(
                RichText::new(name.as_deref().unwrap_or("Service"))
                    .color(TEXT_PRIMARY)
                    .strong()
                    .size(14.0),
            );
            badge(ui, state, colour);
            if let Some(count) = service["in_flight"].as_u64().filter(|&n| n > 0) {
                ui.spinner();
                badge(ui, &format!("{count} in flight"), BRAND_COPPER);
            }
            if let Some(list) = models {
                let count = list.iter().filter(|m| verified_alias(m)).count();
                if count > 0 {
                    ui.label(
                        RichText::new(format!("{count} live models"))
                            .size(12.5)
                            .color(TEXT_MUTED),
                    );
                }
            }
            if let Some(last) = service["last_request"].as_object() {
                if last.get("limited") == Some(&Value::Bool(true)) {
                    badge(ui, "Reply limit reached", STATE_WARN);
                } else if last.get("ok") == Some(&Value::Bool(false)) {
                    badge(ui, "Last request failed", STATE_ERR);
                } else if last.get("ok") == Some(&Value::Bool(true)) {
                    if let Some(model) = model_alias(last.get("model").and_then(Value::as_str)) {
                        let display = model.splitn(3, '/').nth(2).unwrap_or(model);
                        ui.add(
                            egui::Label::new(RichText::new(display).size(12.5).color(TEXT_PRIMARY))
                                .wrap(),
                        );
                    }
                    if let Some(ms) = last
                        .get("elapsed_ms")
                        .and_then(Value::as_f64)
                        .filter(|&v| v > 0.0)
                    {
                        ui.label(
                            RichText::new(format!("Last reply  {:.2} s", ms / 1000.0))
                                .size(12.5)
                                .color(TEXT_MUTED),
                        );
                        if let Some(tokens) = last.get("output_tokens").and_then(Value::as_u64) {
                            ui.label(
                                RichText::new(format!(
                                    "{:.1} tok/s end to end",
                                    tokens as f64 * 1000.0 / ms
                                ))
                                .color(BRAND_COPPER)
                                .strong()
                                .size(13.0),
                            );
                        }
                    }
                }
            }
        });
    }
}

/// Show only live, verified hosted services discovered in real time.
/// Never show undeployed or unverified provider catalogue lists.
pub(crate) fn show(ui: &mut Ui, compute: &Value) {
    let live_endpoints: Vec<&Value> = compute
        .get("attached_endpoints")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|ep| has_live_discovered_models(ep))
        .collect();
    if live_endpoints.is_empty() {
        return;
    }
    section_title(
        ui,
        "Attached services",
        "Live hosted endpoints with active verified models discovered in real time.",
    );
    glass_card(ui, |ui| {
        let mut first = true;
        for (index, endpoint) in live_endpoints.iter().enumerate() {
            if !first {
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);
            }
            first = false;
            let identity = string(endpoint, "id").unwrap_or_default();
            ui.push_id(("attached-service", identity, index), |ui| {
                service(ui, endpoint);
            });
        }
    });
}

fn service(ui: &mut Ui, endpoint: &Value) {
    let state = string(endpoint, "state").unwrap_or_default();
    let (status, colour) = status(state);
    let kind = match string(endpoint, "kind") {
        Some("vertex") => "Vertex AI",
        Some("openai") => "OpenAI compatible",
        _ => "Hosted endpoint",
    };
    let label = public_text(string(endpoint, "label"), 120);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(label.as_deref().unwrap_or(kind))
                .color(TEXT_PRIMARY)
                .strong()
                .size(14.0),
        );
        if label
            .as_deref()
            .is_some_and(|label| !label.eq_ignore_ascii_case(kind))
        {
            badge(ui, kind, ACCENT_CYAN);
        }
        let in_flight = endpoint.get("in_flight").and_then(Value::as_u64);
        if state == "checking" || in_flight.is_some_and(|count| count > 0) {
            ui.spinner();
        }
        badge(ui, status, colour);
        if let Some(count) = in_flight.filter(|count| *count > 0) {
            badge(ui, &format!("{count} in flight"), BRAND_COPPER);
        }
        if let Some(count) = endpoint.get("deployed_count").and_then(Value::as_u64) {
            badge(ui, &format!("{count} custom deployments"), TEXT_MUTED);
        }
    });

    let explanation = match state {
        "ready" => "Live verified models discovered in real time.",
        "checking" => "The gateway is checking this service.",
        "unavailable" => "The latest service check failed.",
        "stale" => "The latest service information is stale.",
        _ => "Live endpoint attached.",
    };
    ui.add(egui::Label::new(RichText::new(explanation).color(TEXT_MUTED).size(12.0)).wrap());
    if endpoint.get("studio_allowed").and_then(Value::as_bool) == Some(false) {
        ui.add(
            egui::Label::new(
                RichText::new("This service is not assigned to Studio.")
                    .color(STATE_WARN)
                    .size(12.0),
            )
            .wrap(),
        );
    }
    if let Some(detail) = public_text(string(endpoint, "detail"), 320) {
        if detail != explanation {
            ui.add(egui::Label::new(RichText::new(detail).color(TEXT_DIM).size(12.0)).wrap());
        }
    }

    ui.horizontal_wrapped(|ui| {
        if let Some(checked) = endpoint.get("checked_epoch_s").and_then(Value::as_u64) {
            if let Some((label, colour)) = checked_label(checked) {
                ui.label(RichText::new(label).color(colour).size(11.0));
            }
        }
        if let Some(last) = endpoint
            .get("last_request")
            .filter(|value| value.is_object())
        {
            last_request(
                ui,
                last,
                endpoint
                    .get("in_flight")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            );
        }
    });
    deployments(ui, endpoint);

    let Some(models) = endpoint.get("models").and_then(Value::as_array) else {
        return;
    };
    for model in models.iter().filter(|model| verified_alias(model)) {
        model_row(ui, model);
    }
}

fn model_row(ui: &mut Ui, model: &Value) {
    let id = model_alias(string(model, "id"));
    let label = public_text(string(model, "label"), 160);
    ui.horizontal_wrapped(|ui| {
        badge(ui, "Live verified", STATE_OK);
        if let Some(label) = label.as_deref().filter(|label| Some(*label) != id) {
            ui.add(egui::Label::new(RichText::new(label).color(TEXT_PRIMARY).size(12.5)).wrap());
        } else if id.is_none() {
            ui.colored_label(STATE_WARN, "Model identity unavailable.");
        }
    });
    if let Some(id) = id {
        ui.add(
            egui::Label::new(RichText::new(id).monospace().color(TEXT_MUTED).size(11.5))
                .selectable(true)
                .wrap(),
        )
        .on_hover_text("Select the model identifier to copy it with your usual copy shortcut.");
    }
}

fn status(state: &str) -> (&'static str, Color32) {
    match state {
        "ready" => ("Live verified", STATE_OK),
        "checking" => ("Checking", BRAND_COPPER),
        "unavailable" => ("Unavailable", STATE_ERR),
        "stale" => ("Stale", STATE_WARN),
        _ => ("Live", TEXT_DIM),
    }
}

fn last_request(ui: &mut Ui, last: &Value, in_flight: u64) {
    let result = last.get("ok").and_then(Value::as_bool);
    match result {
        Some(true) => badge(ui, "Last request completed", TEXT_MUTED),
        Some(false) if last["limited"] == true => badge(ui, "Reply limit reached", STATE_WARN),
        Some(false) => badge(ui, "Last request failed", STATE_ERR),
        None if in_flight > 0 => badge(ui, "Request in progress", BRAND_COPPER),
        None => return,
    }
    if let Some(model) = model_alias(string(last, "model")) {
        ui.add(
            egui::Label::new(
                RichText::new(model)
                    .monospace()
                    .color(TEXT_MUTED)
                    .size(11.5),
            )
            .wrap(),
        );
    }
    let elapsed = last
        .get("elapsed_ms")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value >= 0.0);
    if let Some(ms) = elapsed {
        let duration = if ms < 1_000.0 {
            format!("{ms:.0} ms")
        } else {
            format!("{:.2} s", ms / 1_000.0)
        };
        ui.label(RichText::new(duration).color(TEXT_DIM).size(11.5));
    }
    if let Some(tokens) = last.get("output_tokens").and_then(Value::as_u64) {
        ui.label(
            RichText::new(format!("{tokens} output tokens"))
                .color(TEXT_DIM)
                .size(11.5),
        );
        if let Some(ms) = elapsed.filter(|value| result == Some(true) && *value > 0.0) {
            let rate = tokens as f64 / (ms / 1_000.0);
            if rate.is_finite() {
                ui.label(
                    RichText::new(format!("{rate:.1} tok/s end to end"))
                        .color(TEXT_MUTED)
                        .size(11.5),
                );
            }
        }
    }
}

fn deployments(ui: &mut Ui, endpoint: &Value) {
    let known_count = endpoint.get("deployed_count").and_then(Value::as_u64);
    let found = endpoint.get("deployments").and_then(Value::as_array);
    if endpoint["kind"] == "vertex" && known_count.is_none() {
        ui.colored_label(TEXT_DIM, "Deployment inventory is incomplete.");
    }
    let Some(found) = found.filter(|found| !found.is_empty()) else {
        return;
    };
    ui.add_space(3.0);
    ui.label(
        RichText::new("Deployed endpoints")
            .color(TEXT_MUTED)
            .size(12.0)
            .strong(),
    );
    for deployment in found {
        ui.horizontal_wrapped(|ui| {
            if let Some(label) = public_text(string(deployment, "label"), 160) {
                ui.add(
                    egui::Label::new(RichText::new(label).color(TEXT_PRIMARY).size(12.0)).wrap(),
                );
            }
            if let Some(location) = public_text(string(deployment, "location"), 80) {
                ui.label(RichText::new(location).color(TEXT_DIM).size(11.5));
            }
            if let Some(count) = deployment.get("models").and_then(Value::as_u64) {
                ui.label(
                    RichText::new(format!("{count} deployed models"))
                        .color(TEXT_DIM)
                        .size(11.5),
                );
            }
        });
    }
}

fn verified_alias(model: &Value) -> bool {
    model.get("routable").and_then(Value::as_bool) == Some(true)
        && model_alias(string(model, "id")).is_some()
}

fn model_alias(value: Option<&str>) -> Option<&str> {
    value.filter(|value| {
        !value.contains("://")
            && value.chars().all(|ch| {
                ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | '/' | ':' | '@' | '+')
            })
    })
}

fn checked_label(checked: u64) -> Option<(String, Color32)> {
    if checked == 0 {
        return None;
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
    let Some(age) = now.checked_sub(checked) else {
        return Some(("Check time is ahead of this device".into(), STATE_WARN));
    };
    let text = match age {
        0 => "Checked just now".into(),
        1..=59 => format!("Checked {age}s ago"),
        60..=3599 => format!("Checked {}m ago", age / 60),
        3600..=86399 => format!("Checked {}h ago", age / 3600),
        _ => format!("Checked {}d ago", age / 86400),
    };
    Some((text, TEXT_DIM))
}

fn string<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value
        .get(key)?
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

// Provider errors can contain request URLs or credentials. Only display human text
// and model aliases here. The gateway owns the detailed diagnostic record.
fn public_text(value: Option<&str>, limit: usize) -> Option<String> {
    let value = value?;
    let lower = value.to_ascii_lowercase();
    if value.contains("://")
        || value.contains('\\')
        || value.contains('@')
        || [
            "bearer ",
            "authorization",
            "api_key",
            "access_token",
            "refresh_token",
            "-----begin",
        ]
        .iter()
        .any(|marker| lower.contains(marker))
    {
        return None;
    }
    let text = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return None;
    }
    if text.chars().count() <= limit {
        Some(text)
    } else {
        Some(
            text.chars()
                .take(limit)
                .chain(std::iter::once('…'))
                .collect(),
        )
    }
}
