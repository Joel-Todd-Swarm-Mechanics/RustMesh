//! Direct native prompt and measurement panel. All content stays in memory for this session.
use crate::api::{ClusterLiveSnapshot, StudioBackend};
use crate::theme::*;
use crate::trial_stream::{Channel, Event, Query, Readings, Target};
use egui::{RichText, Ui};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

struct Active {
    task: tokio::task::JoinHandle<()>,
    events: mpsc::Receiver<Event>,
    start: Instant,
}
impl Drop for Active {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub(crate) struct TrialPanel {
    identity: Option<blake3::Hash>,
    selected: Option<Target>,
    disk_selected: Option<(String, String)>,
    permit: bool,
    prompt: String,
    limit: u32,
    temperature: f32,
    deadline: u32,
    no_thinking: bool,
    active: Option<Active>,
    readings: Readings,
    reply: String,
    status: Option<(String, egui::Color32)>,
    source: String,
    #[cfg(test)]
    controls: std::collections::BTreeMap<&'static str, egui::Rect>,
}
impl Default for TrialPanel {
    fn default() -> Self {
        Self {
            identity: None,
            selected: None,
            disk_selected: None,
            permit: false,
            prompt: String::new(),
            limit: 256,
            temperature: 0.,
            deadline: 120,
            no_thinking: false,
            active: None,
            readings: Readings::default(),
            reply: String::new(),
            status: None,
            source: String::new(),
            #[cfg(test)]
            controls: Default::default(),
        }
    }
}
impl TrialPanel {
    fn clear_reply(&mut self) {
        self.status = None;
        self.readings = Readings::default();
        self.reply.clear();
        self.source.clear();
    }
    fn end(&mut self, message: impl Into<String>, colour: egui::Color32) {
        self.active = None;
        self.permit = false;
        self.status = Some((message.into(), colour));
    }
    pub fn poll(&mut self, backend: &StudioBackend, snap: &ClusterLiveSnapshot) {
        let mut next = blake3::Hasher::new();
        next.update(backend.base_url().as_bytes()).update(&[0]);
        if let Ok(key) = backend.session_api_key.lock() {
            if let Some(token) = key.as_ref() {
                next.update(token.as_bytes());
            }
        }
        let next = next.finalize();
        if self.identity.is_some_and(|previous| previous != next) {
            *self = Self::default();
            self.status = Some((
                "Gateway session changed. Previous prompt and reply cleared.".into(),
                STATE_WARN,
            ));
        }
        self.identity = Some(next);
        if self.selected.as_ref().is_some_and(|w| {
            !(Target::ready(snap).contains(w) || (w.hosted && self.active.is_some()))
        }) {
            self.selected = None;
            self.permit = false;
            if self.active.is_some() {
                self.end(
                    "Model route or live connection lost. Stopped reading the stream.",
                    STATE_ERR,
                );
            }
        }
        if let Some(selected) = &self.selected {
            if let Some(current) = Target::ready(snap).into_iter().find(|w| w == selected) {
                self.selected = Some(current);
            }
        }
        for _ in 0..256 {
            let Some(a) = &mut self.active else { break };
            match a.events.try_recv() {
                Ok(Event::Data(text, r)) => {
                    self.reply.push_str(&text);
                    self.readings = r;
                }
                Ok(Event::Finished(reason, r)) => {
                    self.readings = r;
                    match reason.as_str() {
                        "length" => self.end("Reply limit reached. Partial response.", STATE_WARN),
                        "stop" if r.visible.is_none() => {
                            self.end("The worker returned no visible text.", STATE_WARN)
                        }
                        "stop" if r.mismatch() => self.end(
                            "Token counts disagree. End-to-end rate withheld.",
                            STATE_WARN,
                        ),
                        "stop" => self.end("Response complete", STATE_OK),
                        _ => self.end(
                            "The worker stopped before a complete text response.",
                            STATE_WARN,
                        ),
                    }
                }
                Ok(Event::Error(e)) => self.end(e, STATE_ERR),
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    self.end("The streaming task stopped unexpectedly.", STATE_ERR)
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
            }
        }
    }
    fn run(&mut self, ui: &Ui, backend: &StudioBackend, snap: &ClusterLiveSnapshot) {
        let Some(target) = self.selected.clone() else {
            return;
        };
        if target.engine == "rustmesh_native" {
            self.temperature = 0.0;
            self.no_thinking = false;
        }
        if self.active.is_some()
            || self.prompt.trim().is_empty()
            || (target.needs_permit() && !self.permit)
            || !Target::ready(snap).contains(&target)
        {
            return;
        }
        let Some(rt) = backend.tasks.get() else {
            self.end("Gateway connection is starting.", STATE_WARN);
            return;
        };
        self.clear_reply();
        self.source = format!(
            "{}   ·   Reply limit {}   ·   {:.2} temperature",
            target.alias, self.limit, self.temperature
        );
        let query = Query {
            base: backend.base_url().to_owned(),
            key: backend.effective_api_key(),
            cloud_consent: target.hosted && self.permit,
            target,
            prompt: self.prompt.clone(),
            temperature: self.temperature,
            limit: self.limit,
            deadline: self.deadline,
            no_thinking: self.no_thinking,
        };
        self.permit = false;
        let (tx, events) = mpsc::channel(128);
        let start = Instant::now();
        let task = rt.spawn(query.run(Channel {
            tx,
            ctx: ui.ctx().clone(),
        }));
        self.active = Some(Active {
            task,
            events,
            start,
        });
    }
    pub fn render(&mut self, ui: &mut Ui, backend: &StudioBackend, snap: &ClusterLiveSnapshot) {
        let workers = Target::ready(snap);
        let booting_workers: Vec<String> = snap
            .compute_state
            .get("managed_os_workers")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .filter(|w| {
                w.get("alive") == Some(&serde_json::Value::Bool(true))
                    && w.get("ready") != Some(&serde_json::Value::Bool(true))
            })
            .filter_map(|w| {
                w.get("served_model_alias")
                    .or_else(|| w.get("worker_id"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
            .collect();
        let disk_models: Vec<(String, String, Option<f64>)> = snap
            .fleet_models
            .get("models")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|m| {
                let fp = m.get("full_path").and_then(serde_json::Value::as_str)?.trim();
                let fnm = m.get("file_name").and_then(serde_json::Value::as_str)?.trim();
                if fp.is_empty() || fnm.is_empty() {
                    return None;
                }
                let role = m
                    .get("role")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_else(|| rustmesh_core::classify_gguf_model_role(fnm));
                if role != "primary" {
                    return None;
                }
                let sz = m.get("size_gb").and_then(serde_json::Value::as_f64);
                Some((fnm.to_owned(), fp.to_owned(), sz))
            })
            .collect();
        if let Some((_, ref fp)) = self.disk_selected {
            if !disk_models.iter().any(|(_, p, _)| p == fp) {
                self.disk_selected = None;
            }
        }
        // Auto-promote into the live worker once a disk model loaded from this screen finishes booting.
        if self.selected.is_none() && self.disk_selected.is_some() && !workers.is_empty() {
            if let Some((_, ref fp)) = self.disk_selected {
                let leaf = rustmesh_core::cross_os_file_name(fp).to_ascii_lowercase();
                if let Some(matched) = workers.iter().find(|w| {
                    leaf.contains(&w.alias.to_ascii_lowercase())
                        || w.alias.to_ascii_lowercase().contains(leaf.trim_end_matches(".gguf"))
                }) {
                    self.selected = Some(matched.clone());
                    self.disk_selected = None;
                }
            }
        }
        let has_any_choice = !workers.is_empty() || !disk_models.is_empty();
        let busy = self.active.is_some();
        section_title(
            ui,
            "Test a model",
            "Pick any running worker or load a discovered model from disk to send a live prompt.",
        );
        glass_card(ui, |ui| {
            ui.add_enabled_ui(!busy, |ui|{
                let prior=self.selected.clone();
                ui.horizontal_wrapped(|ui|{
                    let label = if let Some(sel) = self.selected.as_ref() {
                        sel.label()
                    } else if let Some((ref fnm, _)) = self.disk_selected {
                        format!("{fnm}   ·   Not loaded yet")
                    } else if !workers.is_empty() {
                        format!("Choose a running model ({} ready)", workers.len())
                    } else if !disk_models.is_empty() {
                        format!("Choose a discovered model ({} on disk)", disk_models.len())
                    } else {
                        "No models discovered".into()
                    };
                    ui.add_enabled_ui(snap.online && has_any_choice, |ui|{
                        let chooser=egui::ComboBox::from_id_salt("trial-worker").width((ui.available_width()-8.).clamp(200.,480.)).selected_text(label).show_ui(ui,|ui|{
                            if !workers.is_empty() {
                                ui.label(RichText::new("RUNNING NOW").color(STATE_OK).strong().size(10.5));
                                for target in &workers {
                                    let _option=ui.selectable_value(&mut self.selected,Some(target.clone()),target.label());
                                    if _option.clicked() {
                                        self.disk_selected = None;
                                    }
                                    #[cfg(test)]
                                    if std::env::var("RUSTMESH_TRIAL_WORKER").ok().as_deref()==Some(target.id.as_str())
                                        || std::env::var("RUSTMESH_TRIAL_MODEL").ok().as_deref()==Some(target.alias.as_str()){
                                        self.controls.insert("target",_option.rect);
                                    }
                                }
                            }
                            if !disk_models.is_empty() {
                                if !workers.is_empty() {
                                    ui.separator();
                                }
                                ui.label(RichText::new("DISCOVERED ON DISK (CLICK TO LOAD)").color(TEXT_DIM).strong().size(10.5));
                                for (fnm, fp, sz) in &disk_models {
                                    let row_lbl = sz.map_or_else(
                                        || fnm.clone(),
                                        |gb| format!("{fnm} ({gb:.1} GiB)"),
                                    );
                                    let is_cur = self.selected.is_none()
                                        && self.disk_selected.as_ref().is_some_and(|(_, p)| p == fp);
                                    if ui.selectable_label(is_cur, row_lbl).clicked() {
                                        self.selected = None;
                                        self.disk_selected = Some((fnm.clone(), fp.clone()));
                                    }
                                }
                            }
                        });
                        #[cfg(test)]
                        self.controls.insert("choose",chooser.response.rect);
                        chooser.response.on_hover_text("Live running workers and models discovered on disk in real time.");
                    });
                    if prior!=self.selected {self.permit=false;self.no_thinking=false;self.clear_reply();
                        if let Some(cap)=self.selected.as_ref().and_then(|w| w.max_output_tokens){ self.limit=self.limit.min(cap); }
                    }
                    if self.selected.as_ref().is_some_and(|w| w.engine == "rustmesh_native") {
                        self.temperature = 0.0;
                        self.no_thinking = false;
                    }
                    if let Some((ref fnm, ref fp)) = self.disk_selected.clone() {
                        let loading_now = backend.is_path_in_flight("/v1/rustmesh/workers/spawn") || !booting_workers.is_empty();
                        if ui.add_enabled(snap.online && !loading_now, primary_button(if loading_now { "Loading…" } else { "Load & Ready" })).clicked() {
                            let alias = fnm.trim_end_matches(".gguf").to_string();
                            backend.dispatch(crate::api::StudioAction::PostJson {
                                label: format!("Load {alias} for Test a model"),
                                path: "/v1/rustmesh/workers/spawn".into(),
                                body: serde_json::json!({
                                    "worker_id": format!("trial-{}", alias.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(24).collect::<String>().to_ascii_lowercase()),
                                    "engine": "llama_server",
                                    "model": fp,
                                    "served_model_alias": alias,
                                    "context_tokens": 16384,
                                    "kv_cache_quant": "q8_0",
                                    "wait_ready": false
                                }),
                                headers: vec![],
                            });
                        }
                    }
                    if !booting_workers.is_empty() {
                        ui.spinner();
                        badge(ui, &format!("Loading {}", booting_workers.join(", ")), BRAND_COPPER);
                    }
                    if let Some(w)=&self.selected{
                        if w.hosted {
                            badge(ui,"Live hosted service",STATE_WARN);
                            let _permit=ui.checkbox(&mut self.permit,"Send this non-sensitive prompt to the hosted service for this run")
                                .on_hover_text("The prompt and reply leave this device. Provider charges may apply.");
                            #[cfg(test)]
                            self.controls.insert("permit",_permit.rect);
                        } else if w.peers.is_empty(){badge(ui,"Local only",STATE_OK);}
                        else{let _permit=ui.checkbox(&mut self.permit,format!("Allow mesh processing for this run · {} configured peers",w.peers.len()))
                            .on_hover_text("Use only public prompts. Configured peer count does not establish participation.");
                            #[cfg(test)]
                            self.controls.insert("permit",_permit.rect);
                        }
                    }else if workers.is_empty() && self.disk_selected.is_none() && booting_workers.is_empty() {
                        let msg = if !snap.online {
                            "Connect to the gateway to run a prompt."
                        } else if !disk_models.is_empty() {
                            "Pick any discovered model above and click Load & Ready."
                        } else {
                            "Add a model folder in Library to discover models."
                        };
                        ui.colored_label(TEXT_MUTED, msg);
                    }
                });
                if self.selected.as_ref().is_some_and(|w| w.hosted) {
                    ui.colored_label(STATE_WARN,"Hosted processing sends the prompt outside your mesh. Use non-sensitive content. Provider charges may apply.");
                }
                ui.add_space(7.);
                ui.label(RichText::new("Prompt").color(TEXT_MUTED).size(13.));
                let _prompt=ui.add(egui::TextEdit::multiline(&mut self.prompt).desired_width(f32::INFINITY).desired_rows(3).char_limit(262144));
                #[cfg(test)]
                self.controls.insert("prompt",_prompt.rect);
                ui.add_space(5.);
                ui.horizontal_wrapped(|ui|{
                    ui.label("Reply limit");
                    let cap=self.selected.as_ref().and_then(|w| w.max_output_tokens).unwrap_or(131072);
                    let _n=ui.add(egui::DragValue::new(&mut self.limit).range(1..=cap).suffix(" tokens"));
                    if self.selected.as_ref().is_some_and(|w| w.hosted) {
                        if let Some(cap)=self.selected.as_ref().and_then(|w| w.max_output_tokens){ui.label(format!("Endpoint maximum {cap} tokens"));}
                    }
                    ui.label("Temperature");
                    let native = self.selected.as_ref().is_some_and(|w| w.engine == "rustmesh_native");
                    let _t=ui.add_enabled(!native, egui::DragValue::new(&mut self.temperature).range(0.0..=2.0).speed(0.01).fixed_decimals(2))
                        .on_disabled_hover_text("Rust CPU supports greedy decoding at temperature 0.");
                    ui.label("Time limit");
                    let _d=ui.add(egui::DragValue::new(&mut self.deadline).range(1..=1800).suffix(" s"));
                    #[cfg(test)]
                    { self.controls.insert("limit",_n.rect); self.controls.insert("temp",_t.rect);self.controls.insert("time",_d.rect); }
                    if self.selected.as_ref().is_some_and(|t|matches!(t.engine.as_str(),"llama_server"|"llama_server_rpc")){
                        let _thinking=ui.checkbox(&mut self.no_thinking,"Request direct answer")
                            .on_hover_text("Asks the chat template to skip chain-of-thought reasoning. Support depends on the model.");
                        #[cfg(test)]
                        self.controls.insert("direct",_thinking.rect);
                    }
                });
            });
            ui.add_space(10.);
            ui.horizontal_wrapped(|ui| {
                if let Some(a) = &self.active {
                    let elapsed = a.start.elapsed().as_secs_f64();
                    let stop = ui.add(danger_button("Stop"));
                    #[cfg(test)]
                    self.controls.insert("stop", stop.rect);
                    if stop.clicked() {
                        self.end(
                            "Stopped locally. The service may still be finishing the request.",
                            STATE_WARN,
                        );
                    } else {
                        let label = if self.readings.visible.is_some() {
                            "Receiving answer"
                        } else if self.readings.first.is_some() {
                            "Generating before visible text"
                        } else {
                            "Waiting for output"
                        };
                        ui.colored_label(BRAND_COPPER, format!("{label}   ·   {elapsed:.1} s"));
                        ui.ctx().request_repaint_after(Duration::from_millis(100));
                    }
                } else {
                    let can_run = !self.prompt.trim().is_empty()
                        && self.selected.as_ref().is_some_and(|w| {
                            workers.contains(w) && (!w.needs_permit() || self.permit)
                        });
                    let send = ui.add_enabled(can_run, primary_button("Run prompt"));
                    #[cfg(test)]
                    self.controls.insert("run", send.rect);
                    if send.clicked() {
                        self.run(ui, backend, snap);
                    }
                    let clear = ui.add_enabled(
                        self.active.is_none() && (!self.prompt.is_empty() || self.status.is_some()),
                        egui::Button::new("Clear"),
                    );
                    #[cfg(test)]
                    self.controls.insert("clear", clear.rect);
                    if clear.clicked() {
                        self.clear_reply();
                        self.prompt.clear();
                        self.permit = false;
                    }
                }
                if let Some((text, colour)) = &self.status {
                    ui.colored_label(*colour, text);
                }
            });
        });
        if self.source.is_empty() {
            ui.add_space(12.0);
            crate::attached_services::show(ui, &snap.compute_state);
            return;
        }
        ui.add_space(12.);
        glass_card(ui, |ui| {
            ui.label(RichText::new(&self.source).color(TEXT_MUTED));
            ui.add_space(8.);
            let r = self.readings;
            let metrics = [
                ("Engine decode", r.decode, "tok/s", BRAND_COPPER),
                ("End to end", r.wall_rate(), "tok/s", TEXT_PRIMARY),
                (
                    "First output",
                    r.first.map(|t| t.as_secs_f64()),
                    "s",
                    ACCENT_CYAN,
                ),
                (
                    "First visible text",
                    r.visible.map(|t| t.as_secs_f64()),
                    "s",
                    STATE_OK,
                ),
            ];
            let cols = responsive_cols(ui.available_width(), 185., 4);
            for row in metrics.chunks(cols) {
                ui.columns(row.len(), |uis| {
                    for (col, &(label, val, unit, colour)) in uis.iter_mut().zip(row) {
                        performance_reading(col, label, val, unit, colour);
                    }
                });
            }
            let mut detail = Vec::new();
            if let Some(n) = r.prompt {
                detail.push(format!("{n} prompt tokens"));
            }
            if let Some(n) = r.output {
                detail.push(format!("{n} output tokens including reasoning"));
            }
            if let Some(n) = r.prefill {
                detail.push(format!("{n:.2} prefill tok/s"));
            }
            if let Some(n) = r.queue_ms {
                detail.push(format!("{n} ms queued"));
            }
            if let Some(t) = r.elapsed {
                detail.push(format!("{:.2} s elapsed", t.as_secs_f64()));
            }
            if !detail.is_empty() {
                ui.add_space(6.);
                ui.colored_label(TEXT_MUTED, detail.join("   ·   "));
            }
            if let (Some(input), Some(cap)) = (r.input, r.slot.filter(|c| *c > 0)) {
                let label = if r.measured {
                    "Tokenised prompt"
                } else {
                    "Estimated prompt"
                };
                ui.add(
                    egui::ProgressBar::new((input as f32 / cap as f32).min(1.))
                        .text(format!("{label}   {input} / {cap} slot tokens")),
                );
            }
            if !self.reply.is_empty() {
                ui.add_space(8.);
                ui.separator();
                ui.add_space(6.);
                egui::ScrollArea::vertical()
                    .id_salt("trial-output")
                    .max_height(440.)
                    .stick_to_bottom(busy)
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(&self.reply).size(16.).color(TEXT_PRIMARY),
                            )
                            .selectable(true)
                            .wrap(),
                        );
                    });
            }
        });
        ui.add_space(12.0);
        crate::attached_services::show(ui, &snap.compute_state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event as Input, Modifiers, PointerButton};

    fn frame(ctx: &egui::Context, ui: &mut TrialPanel, bridge: &StudioBackend, events: Vec<Input>) {
        let snapshot = bridge.snapshot.lock().unwrap().clone();
        ui.poll(bridge, &snapshot);
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1380., 860.),
                )),
                events,
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |root| ui.render(root, bridge, &snapshot));
            },
        );
    }
    fn click(
        ctx: &egui::Context,
        panel: &mut TrialPanel,
        bridge: &StudioBackend,
        name: &'static str,
    ) {
        frame(ctx, panel, bridge, vec![]);
        let pos = panel
            .controls
            .get(name)
            .unwrap_or_else(|| panic!("Missing native control {name}"))
            .center();
        for pressed in [true, false] {
            frame(
                ctx,
                panel,
                bridge,
                vec![
                    Input::PointerMoved(pos),
                    Input::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
        frame(ctx, panel, bridge, vec![]);
    }
    fn value(
        ctx: &egui::Context,
        panel: &mut TrialPanel,
        bridge: &StudioBackend,
        name: &'static str,
        text: &str,
    ) {
        click(ctx, panel, bridge, name);
        frame(
            ctx,
            panel,
            bridge,
            vec![
                Input::Text(text.into()),
                Input::Key {
                    key: egui::Key::Enter,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        frame(
            ctx,
            panel,
            bridge,
            vec![Input::Key {
                key: egui::Key::Enter,
                physical_key: None,
                pressed: false,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
        );
    }
    fn finish(ctx: &egui::Context, panel: &mut TrialPanel, bridge: &StudioBackend) {
        let limit = Instant::now() + Duration::from_secs(panel.deadline as u64 + 3);
        while panel.active.is_some() && Instant::now() < limit {
            std::thread::sleep(Duration::from_millis(35));
            frame(ctx, panel, bridge, vec![]);
        }
        assert!(panel.active.is_none(), "No terminal state");
    }

    #[test]
    #[ignore = "requires an exclusively reserved live local worker, with an exact public arithmetic answer"]
    fn live_native_prompt_roundtrip() {
        let endpoint = std::env::var("RUSTMESH_ENDPOINT").unwrap();
        let id = std::env::var("RUSTMESH_TRIAL_WORKER").unwrap();
        let pid = std::env::var("RUSTMESH_TRIAL_PID")
            .unwrap()
            .parse::<u64>()
            .unwrap();
        let bridge = StudioBackend::start(endpoint);
        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        bridge.attach_egui_context(ctx.clone());
        let mut panel = TrialPanel::default();
        let wait = Instant::now() + Duration::from_secs(15);
        loop {
            if Target::ready(&bridge.snapshot.lock().unwrap())
                .iter()
                .any(|w| w.id == id && w.alias == id && w.pid == pid && w.peers.is_empty())
            {
                break;
            }
            assert!(Instant::now() < wait, "Worker not seen in live Studio feed");
            std::thread::sleep(Duration::from_millis(60));
        }
        let tap = |p: &mut TrialPanel, key| click(&ctx, p, &bridge, key);
        frame(&ctx, &mut panel, &bridge, vec![]);
        tap(&mut panel, "choose");
        tap(&mut panel, "target");
        assert!(panel
            .selected
            .as_ref()
            .is_some_and(|w| w.id == id && w.pid == pid && w.peers.is_empty()));
        tap(&mut panel, "direct");
        assert!(panel.no_thinking);
        value(&ctx, &mut panel, &bridge, "limit", "48");
        value(&ctx, &mut panel, &bridge, "temp", "0.05");
        value(&ctx, &mut panel, &bridge, "time", "90");
        assert_eq!((panel.limit, panel.deadline), (48, 90));
        assert!((panel.temperature - 0.05).abs() < 0.001);
        let enter = |p: &mut TrialPanel| {
            tap(p, "prompt");
            frame(
                &ctx,
                p,
                &bridge,
                vec![Input::Text(
                    "What is 37 multiplied by 43? Respond only with the integer.".into(),
                )],
            );
            assert!(!p.prompt.is_empty());
            tap(p, "run");
            assert!(p.active.is_some(), "failed to enter running state");
        };
        enter(&mut panel);
        finish(&ctx, &mut panel, &bridge);
        assert_eq!(
            panel.status.as_ref().map(|p| p.0.as_str()),
            Some("Response complete")
        );
        assert!(
            panel.reply.trim() == (37 * 43).to_string(),
            "Unexpected answer"
        );
        let m = panel.readings;
        assert!(m.first <= m.visible && m.visible <= m.elapsed && m.first.is_some());
        assert!(m.output.is_some_and(|n| n > 0 && n <= 48) && m.wall_rate().is_some());
        eprintln!("Live prompt matched. First {:?}, visible {:?}, complete {:?}, count {:?}, decode {:?}, end to end {:?}",m.first,m.visible,m.elapsed,m.output,m.decode,m.wall_rate());
        tap(&mut panel, "clear");
        assert!(panel.prompt.is_empty() && panel.reply.is_empty() && panel.status.is_none());
        enter(&mut panel);
        tap(&mut panel, "stop");
        assert!(
            panel.active.is_none()
                && panel
                    .status
                    .as_ref()
                    .is_some_and(|p| p.0.starts_with("Stopped locally"))
        );
        tap(&mut panel, "clear");
        assert!(panel.prompt.is_empty() && panel.reply.is_empty());
    }
    #[test]
    #[ignore = "requires a verified attached model and authorised provider inference"]
    fn live_native_attached_prompt_roundtrip() {
        let endpoint = std::env::var("RUSTMESH_ENDPOINT").unwrap();
        let alias = std::env::var("RUSTMESH_TRIAL_MODEL").unwrap();
        assert!(
            alias.starts_with("cloud/"),
            "Select an explicit attached model"
        );
        let bridge = StudioBackend::start(endpoint);
        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        bridge.attach_egui_context(ctx.clone());
        let mut panel = TrialPanel::default();
        let wait = Instant::now() + Duration::from_secs(30);
        loop {
            if Target::ready(&bridge.snapshot.lock().unwrap())
                .iter()
                .any(|w| w.hosted && w.verified && w.alias == alias)
            {
                break;
            }
            assert!(
                Instant::now() < wait,
                "Verified attached model absent from live feed"
            );
            std::thread::sleep(Duration::from_millis(60));
        }
        let tap = |p: &mut TrialPanel, key| click(&ctx, p, &bridge, key);
        frame(&ctx, &mut panel, &bridge, vec![]);
        assert!(
            panel.selected.is_none(),
            "Hosted model was selected automatically"
        );
        tap(&mut panel, "choose");
        tap(&mut panel, "target");
        assert!(panel
            .selected
            .as_ref()
            .is_some_and(|w| w.hosted && w.alias == alias));
        // Hosted reasoning models can consume a reply allowance before any
        // visible text. Exercise the actual limit control with the trial budget.
        let limit = std::env::var("RUSTMESH_TRIAL_OUTPUT_LIMIT")
            .map(|s| s.parse::<u32>().expect("integer trial output limit"))
            .unwrap_or(48);
        assert!(limit > 0 && panel.selected.as_ref().and_then(|t| t.max_output_tokens)
            .is_some_and(|cap| limit <= cap));
        value(&ctx, &mut panel, &bridge, "limit", &limit.to_string());
        assert_eq!(panel.limit, limit);
        value(&ctx, &mut panel, &bridge, "temp", "0.05");
        value(&ctx, &mut panel, &bridge, "time", "90");
        tap(&mut panel, "prompt");
        frame(
            &ctx,
            &mut panel,
            &bridge,
            vec![Input::Text(
                "What is 37 multiplied by 43? Respond only with the integer.".into(),
            )],
        );
        tap(&mut panel, "run");
        assert!(
            panel.active.is_none(),
            "Hosted request escaped per-run consent"
        );
        tap(&mut panel, "permit");
        assert!(panel.permit);
        tap(&mut panel, "run");
        assert!(
            panel.active.is_some() && !panel.permit,
            "Consent was not consumed"
        );
        finish(&ctx, &mut panel, &bridge);
        assert_eq!(
            panel.status.as_ref().map(|p| p.0.as_str()),
            Some("Response complete")
        );
        assert_eq!(
            panel.reply.trim(),
            (37 * 43).to_string(),
            "Unexpected answer"
        );
        assert!(panel.readings.first.is_some() && panel.readings.visible.is_some());
        assert!(panel.readings.elapsed.is_some() && !panel.readings.measured);
        assert!(panel.readings.input.is_none() && panel.readings.slot.is_none());
        tap(&mut panel, "run");
        assert!(panel.active.is_none(), "Consent was reused");
        tap(&mut panel, "clear");
        assert!(panel.prompt.is_empty() && panel.reply.is_empty() && !panel.permit);
    }
}
