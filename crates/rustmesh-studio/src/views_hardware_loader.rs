//! Unified Model Loader, Target Machine Guard, Smart Fit Execution Plan Card, Progressive
//! Advanced Engine Tuning, and Supervised Worker Manager (`views_hardware_loader.rs`).

use std::path::Path;
use std::time::{Duration, Instant};

use egui::{Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::model_picker::{
    format_human_bytes, is_model_bundle_directory, picker_selection_error, CompletedPick, PickerTarget,
};
use crate::smart_fit::{
    build_smart_fit_execution_plan_with_workload,
    cooperative_workload, extract_hub_memory_ceilings_gib, placement_peers,
    resolve_model_bytes, PeerFitSummary, SmartFitExecutionPlan, SPLIT_MODES,
};
use rustmesh_core::wan_split_planner::SplitWorkload;
use crate::theme::{
    accent_card, badge, danger_button, performance_reading, primary_button, responsive_cols,
    secondary_button, section_title, worker_performance, BG_CANVAS,
    BG_SURFACE, BORDER_STRONG, BORDER_SUBTLE, BRAND_AMBER, BRAND_COPPER, STATE_ERR, STATE_OK,
    STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::{LoadTargetScope, NavTab, RustMeshStudioApp};

impl RustMeshStudioApp {
    fn split_settings_id(&self) -> egui::Id {
        egui::Id::new(("model_loader_workload", self.backend.base_url()))
    }

    pub(crate) fn selected_split_workload(&self, ctx: Option<&egui::Context>) -> SplitWorkload {
        let defaults = cooperative_workload(
            self.local_load_context_tokens,
            &self.local_load_kv_quant,
            &self.local_load_engine_mode,
        );
        let mut work = ctx
            .and_then(|ctx| ctx.data(|d| d.get_temp::<SplitWorkload>(self.split_settings_id())))
            .unwrap_or_else(|| defaults.clone());
        work.goal = defaults.goal;
        work.context_tokens = self.local_load_context_tokens;
        work.kv_bits = defaults.kv_bits;
        work.cooperative = true;
        work.load_mtp = !self.local_load_draft_path.trim().is_empty();
        work
    }

    fn render_loader_placement_controls(&mut self, ui: &mut Ui) {
        let cooperative = matches!(self.load_target_scope, LoadTargetScope::CooperativeMesh);
        let mut work = self.selected_split_workload(Some(ui.ctx()));
        ui.add_space(6.0);
        Frame::new().fill(BG_SURFACE).corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::symmetric(10, 8)).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Placement").color(TEXT_MUTED).size(11.5));
                    match self.load_target_scope {
                        LoadTargetScope::LocalHubOnly => {
                            for (id, label) in [("auto", "Auto"), ("local_gpu", "GPU"), ("local_cpu", "CPU only"), ("rustmesh_native", "Rust CPU"),
                                ("freetoken_qstar", "GPU + RAM"), ("magnitude_3tier", "GPU + RAM + NVMe")] {
                                let selected = self.local_load_engine_mode == id || id == "auto"
                                    && SPLIT_MODES.iter().any(|(v, _, _)| *v == self.local_load_engine_mode);
                                if ui.selectable_label(selected, label).clicked() {
                                    self.local_load_engine_mode = id.to_owned();
                                }
                            }
                        }
                        LoadTargetScope::RemotePeer(_) => { badge(ui, "Whole remote model", BRAND_AMBER); }
                        LoadTargetScope::CooperativeMesh => {
                            let selected = SPLIT_MODES.iter().find(|(id, _, _)|
                                *id == self.local_load_engine_mode).unwrap_or(&SPLIT_MODES[0]);
                            egui::ComboBox::from_id_salt("cooperative_split_goal")
                                .selected_text(selected.1).width(146.0).show_ui(ui, |ui| {
                                    for (id, label, goal) in SPLIT_MODES {
                                        if ui.selectable_label(work.goal == goal, label).clicked() {
                                            self.local_load_engine_mode = id.to_owned();
                                            work.goal = goal;
                                        }
                                    }
                                }).response.on_hover_text("Choose the placement objective. Explicit goals compare all permitted nodes. Slot count is preserved when the objective changes.");
                        }
                    }
                    ui.add_space(8.0);
                    ui.label(RichText::new(if cooperative { "Total context" } else { "Context" })
                        .color(TEXT_MUTED).size(11.5));
                    if ui.add(egui::DragValue::new(&mut self.local_load_context_tokens)
                        .range(2_048..=4_194_304).speed(1_024).suffix(" tokens")).changed() {
                        work.context_tokens = self.local_load_context_tokens;
                        work.normalise();
                        self.local_load_context_tokens = work.context_tokens;
                    }
                });
                if cooperative {
                    ui.add_space(5.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Concurrent sequences").color(TEXT_MUTED).size(11.5));
                        ui.add(egui::DragValue::new(&mut work.parallel_slots).range(1..=16).speed(1));
                        token_estimate_control(ui, "Prompt", &mut work.prompt_tokens);
                        token_estimate_control(ui, "Output", &mut work.output_tokens);
                        ui.label(RichText::new("CPU fallback").color(TEXT_MUTED).size(11.5));
                        let mut mib = work.max_host_layer_bytes >> 20;
                        if ui.add(egui::DragValue::new(&mut mib).speed(128).range(0..=(u64::MAX >> 20)).suffix(" MiB"))
                            .on_hover_text("Zero keeps all layers on GPUs. A positive limit allows leading blocks on the hub CPU only if full offload cannot fit. This can slow inference.")
                            .changed() {
                            work.max_host_layer_bytes = mib << 20;
                        }
                        ui.label(RichText::new("Weights per WAN peer").color(TEXT_MUTED).size(11.5));
                        let mut limit = work.max_wan_weight_bytes >> 20;
                        if ui.add(egui::DragValue::new(&mut limit).speed(128).range(0..=(u64::MAX >> 20)).suffix(" MiB"))
                            .on_hover_text("Limit the model weights sent to each WAN peer at load. Zero leaves the limit unset. Excludes protocol overhead and later inference traffic.")
                            .changed() {
                            work.max_wan_weight_bytes = limit << 20;
                        }
                    });
                    ui.add_space(3.0);
                    let per_sequence = self.local_load_context_tokens / work.parallel_slots.max(1);
                    ui.label(RichText::new(format!("{per_sequence} context tokens per sequence · Prompt and output are planning estimates · 0 means unknown"))
                        .color(TEXT_DIM).size(10.5));
                    if work.prompt_tokens.unwrap_or(0).saturating_add(work.output_tokens.unwrap_or(0)) > per_sequence {
                        ui.label(RichText::new("Expected prompt and output exceed the context per sequence.")
                            .color(STATE_WARN).size(10.5));
                    }
                }
            });
        if cooperative {
            work.context_tokens = self.local_load_context_tokens;
            ui.ctx().data_mut(|d| d.insert_temp(self.split_settings_id(), work));
        }
    }

    fn model_loader_plan(
        &self,
        model: &str,
        file_bytes: u64,
        snap: &ClusterLiveSnapshot,
        workload: &SplitWorkload,
        probe_local_file: bool,
    ) -> SmartFitExecutionPlan {
        let build = |engine: &str, kv: &str| build_smart_fit_execution_plan_with_workload(
            model, file_bytes, &self.load_target_scope, engine, self.local_load_context_tokens, kv,
            &snap.compute_state, &snap.peers, &snap.fleet_models, self.load_include_wan_rpc,
            Some(workload), probe_local_file,
        );
        let bundle = probe_local_file && is_model_bundle_directory(Path::new(model));
        let engine = if bundle && self.local_load_engine_mode == "auto"
            && self.load_target_scope == LoadTargetScope::LocalHubOnly {
            "freetoken_qstar"
        } else {
            &self.local_load_engine_mode
        };
        let plan = build(engine, &self.local_load_kv_quant);
        let mut plan = match plan.resolved_engine_id {
            "freetoken_qstar" => build("freetoken_qstar", &self.ft_kv_cache_dtype),
            "magnitude_3tier" => build("magnitude_3tier", "auto"),
            _ => plan,
        };
        if bundle && (self.load_target_scope != LoadTargetScope::LocalHubOnly
            || plan.resolved_engine_id != "freetoken_qstar") {
            plan.blocking_error = Some(
                "Directory bundles require This Machine with Auto or GPU + RAM. CPU, remote file serving and cooperative llama.cpp launches require a model file.".into(),
            );
        }
        plan
    }

    /// Applies a confirmed file or folder selection from the in-app Studio Folder/Model Browser,
    /// Native OS File/Folder Dialog, or OS drag-and-drop without clobbering unrelated target slots.
    pub(crate) fn apply_completed_picker_selection(
        &mut self,
        pick: CompletedPick,
        snap: &ClusterLiveSnapshot,
    ) {
        let path_str = pick.selected_path.display().to_string();
        let file_name = rustmesh_core::cross_os_file_name(&path_str).to_string();

        match pick.target {
            PickerTarget::LoadLocalModelPrimary => {
                self.local_load_model_path = path_str;
                self.local_load_cached_stat = None;
                if matches!(self.load_target_scope, LoadTargetScope::RemotePeer(_)) {
                    self.load_target_scope = LoadTargetScope::LocalHubOnly;
                }
                self.open_page(NavTab::HardwareAndBench, crate::Page::Load);
                self.backend
                    .show_toast(&format!("Selected local model '{file_name}'"));
                if pick.load_immediately && snap.online {
                    self.dispatch_active_target_load(snap);
                }
            }
            PickerTarget::LoadLocalDraftSidecar => {
                self.local_load_draft_path = path_str;
                self.backend
                    .show_toast(&format!("Selected draft sidecar '{file_name}'"));
            }
            PickerTarget::LoadLocalControlVector => {
                self.local_load_cvec_path = path_str;
                self.backend
                    .show_toast(&format!("Selected reversible control vector '{file_name}'"));
            }
            PickerTarget::PeerRemoteServeModel {
                node_id,
                display_name,
            } => {
                // GUI-P2-05 fix: store strictly in `remote_peer_model_path`, switch scope to
                // `RemotePeer(node_id)` on `Models & Hardware`, and respect `pick.load_immediately`!
                self.remote_peer_model_path = path_str.clone();
                self.load_target_scope = LoadTargetScope::RemotePeer(node_id.clone());
                self.open_page(NavTab::HardwareAndBench, crate::Page::Load);
                if pick.load_immediately && snap.online {
                    self.dispatch_active_target_load(snap);
                } else if !snap.online {
                    self.backend.show_toast(&format!(
                        "Staged '{file_name}' for remote peer '{display_name}' (start Hub to serve)"
                    ));
                } else {
                    self.backend.show_toast(&format!(
                        "Staged model for remote peer '{display_name}' -- review Smart Fit plan and click Load"
                    ));
                }
            }
            PickerTarget::AiFixerCustomModel => {
                self.op_advisor_model = path_str.clone();
                if snap.online {
                    self.submit_operator_setting(
                        format!("Pin Diagnostics Model ({file_name})"),
                        json!({ "mesh_advisor_model": path_str }),
                        false,
                    );
                } else {
                    self.backend
                        .show_toast(&format!("Selected Diagnostics model '{file_name}' (start Hub to save)"));
                }
            }
            PickerTarget::RegisterHubModelFolder => {
                self.daemon_cfg.shard_dir = path_str.clone();
                if snap.online {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: format!("Add Hub Model Folder ({file_name})"),
                        path: "/v1/rustmesh/models/register-dir".into(),
                        body: json!({ "dir": path_str }),
                        headers: vec![],
                    });
                } else {
                    self.backend
                        .show_toast(&format!("Set Hub Shard Cache Directory to '{path_str}'"));
                }
            }
            PickerTarget::HubShardCacheDir => {
                self.daemon_cfg.shard_dir = path_str.clone();
                self.backend
                    .show_toast(&format!("Set Shard Cache Directory to '{path_str}'"));
            }
            PickerTarget::HubBinaryFile => {
                self.daemon_cfg.binary_path = path_str.clone();
                self.backend
                    .show_toast(&format!("Set Hub Binary to '{path_str}'"));
            }
            PickerTarget::UsbKitTargetDir => {
                self.usb_sync_target = path_str.clone();
                self.backend
                    .show_toast(&format!("Selected USB target folder '{path_str}'"));
            }
            PickerTarget::DeployCredentialFile { winrm } => {
                if winrm {
                    self.deploy_winrm_cred_path = path_str;
                } else {
                    self.deploy_ssh_key_path = path_str;
                }
                self.backend
                    .show_toast(&format!("Selected credential file '{file_name}'"));
            }
            PickerTarget::OobSshKeyFile => {
                self.oob_ssh_key_path = path_str;
                self.backend
                    .show_toast(&format!("Selected OOB SSH key '{file_name}'"));
            }
            PickerTarget::OobWinrmCredFile => {
                self.oob_winrm_cred_path = path_str;
                self.backend
                    .show_toast(&format!("Selected OOB WinRM credential '{file_name}'"));
            }
        }
    }

    /// Launches `self.local_load_model_path` strictly on the Primary Hub (`LocalHubOnly`).
    pub(crate) fn dispatch_local_model_load(&mut self, snap: &ClusterLiveSnapshot) {
        self.load_target_scope = LoadTargetScope::LocalHubOnly;
        self.dispatch_active_target_load(snap);
    }

    /// Launches the active model using the resolved `SmartFitExecutionPlan` for `self.load_target_scope`
    /// so pre-launch preview and actual execution never diverge.
    pub(crate) fn dispatch_active_target_load(&mut self, snap: &ClusterLiveSnapshot) {
        let mdl = match self.load_target_scope {
            LoadTargetScope::RemotePeer(_) => self.remote_peer_model_path.trim().to_string(),
            LoadTargetScope::LocalHubOnly | LoadTargetScope::CooperativeMesh => {
                self.local_load_model_path.trim().to_string()
            }
        };
        if mdl.is_empty() {
            return;
        }
        let p = Path::new(&mdl);
        if p.is_dir() && matches!(self.load_target_scope, LoadTargetScope::RemotePeer(_)) {
            self.backend.show_toast(
                "Remote file serving cannot transfer a directory bundle. Select a model file or serve the bundle on This Machine with GPU + RAM.",
            );
            return;
        }
        let local_file = !matches!(self.load_target_scope, LoadTargetScope::RemotePeer(_))
            && self.hub_files_are_local(snap);
        if local_file {
            if let Some(error) = picker_selection_error(&PickerTarget::LoadLocalModelPrimary, p) {
                self.local_load_cached_stat = None;
                self.backend.show_toast(error);
                return;
            }
        }
        let base_name = rustmesh_core::cross_os_file_name(&mdl).to_string();
        let alias = base_name
            .trim_end_matches(".gguf")
            .trim_end_matches(".ftw")
            .trim_end_matches(".strata")
            .to_string();
        let draft_opt = {
            let d = self.local_load_draft_path.trim();
            (!d.is_empty()).then(|| d.to_string())
        };
        let cvec_opt = {
            let c = self.local_load_cvec_path.trim();
            (!c.is_empty()).then(|| (c.to_string(), self.local_load_cvec_scale.clamp(-4.0, 4.0)))
        };
        let matched_mmproj = resolve_matched_mmproj_for_model(&mdl, snap);
        let file_bytes = if local_file {
            rustmesh_core::total_gguf_model_bytes(p)
        } else {
            resolve_model_bytes(&mdl, 0, &snap.fleet_models)
        };

        let ctx = self.backend.egui_context();
        let workload = self.selected_split_workload(ctx.as_ref());
        let plan = self.model_loader_plan(&mdl, file_bytes, snap, &workload, local_file);

        if let Some(ref block_err) = plan.blocking_error {
            self.backend.show_toast(block_err);
            return;
        }

        match plan.resolved_engine_id {
            "rustmesh_native" => {
                if draft_opt.is_some() || cvec_opt.is_some() {
                    self.backend.show_toast("Clear draft and control files before a Rust CPU launch.");
                    return;
                }
                self.backend.dispatch(StudioAction::PostJson {
                    label: format!("Load Rust CPU ({base_name})"),
                    path: "/v1/rustmesh/workers/spawn".into(),
                    body: native_cpu_payload(&plan, &mdl, &alias),
                    headers: vec![("x-rustmesh-privacy".into(), "local-only".into())],
                });
            }
            "llama_server" if plan.device_override.as_deref() == Some("none") => {
                if draft_opt.is_some() || cvec_opt.is_some() {
                    self.backend.show_toast("Clear draft and control files before a CPU-only launch.");
                    return;
                }
                self.backend.dispatch(StudioAction::PostJson {
                    label: format!("Load on hub CPU ({base_name})"),
                    path: "/v1/rustmesh/workers/spawn".into(),
                    body: cpu_payload(&plan, &mdl, &alias),
                    headers: vec![("x-rustmesh-privacy".into(), "local-only".into())],
                });
            }
            "remote_peer_quic" => {
                let LoadTargetScope::RemotePeer(ref nid) = self.load_target_scope else {
                    return;
                };
                let peer_disp = plan
                    .target_devices
                    .first()
                    .map(|d| d.display_name.clone())
                    .unwrap_or_else(|| nid.clone());
                self.backend.dispatch(StudioAction::PostJson {
                    label: format!("Load '{base_name}' on {peer_disp}"),
                    path: "/v1/rustmesh/peers/serve".into(),
                    body: json!({
                        "node_id": nid,
                        "model": base_name,
                        "model_file_name": base_name,
                        "served_model_alias": alias,
                        "hub_model_path": mdl,
                        "context_tokens": plan.context_tokens,
                        "kv_cache_quant": plan.resolved_kv_quant,
                    }),
                    headers: vec![],
                });
            }
            "freetoken_qstar" => {
                let mut body = self.build_freetoken_payload_base();
                if let Some(obj) = body.as_object_mut() {
                    obj.insert(
                        "worker_id".into(),
                        json!(format!("gui-qstar-{}", sanitize_worker_slug(&alias))),
                    );
                    obj.insert("attach_existing".into(), json!(false));
                    obj.insert("pool_cluster_vram".into(), json!(false));
                    obj.insert("model".into(), json!(mdl));
                    obj.insert("served_model_alias".into(), json!(alias));
                    obj.insert("context_tokens".into(), json!(plan.context_tokens));
                    if let Some(d) = draft_opt {
                        obj.insert("draft_model_path".into(), json!(d));
                    }
                    if let Some((cv_path, cv_scale)) = cvec_opt {
                        obj.insert("control_vector_path".into(), json!(cv_path));
                        obj.insert("control_vector_scale".into(), json!(cv_scale));
                    }
                }
                apply_vision_mode_to_spawn_payload(
                    &mut body,
                    &self.local_load_vision_mode,
                    matched_mmproj.as_deref(),
                );
                self.backend.dispatch(StudioAction::PostJson {
                    label: format!("Load on hub with GPU + RAM ({base_name})"),
                    path: "/v1/rustmesh/engines/freetoken/serve".into(),
                    body,
                    headers: vec![],
                });
            }
            "magnitude_3tier" => {
                let mut body = json!({
                    "worker_id": format!("gui-mag-{}", sanitize_worker_slug(&alias)),
                    "attach_existing": false,
                    "model": mdl,
                    "port": self.magnitude_port,
                    "magnitude_port": self.magnitude_port,
                    "context_tokens": plan.context_tokens,
                });
                if let Some(obj) = body.as_object_mut() {
                    if let Some(d) = draft_opt {
                        obj.insert("draft_model_path".into(), json!(d));
                    }
                    if let Some((cv_path, cv_scale)) = cvec_opt {
                        obj.insert("control_vector_path".into(), json!(cv_path));
                        obj.insert("control_vector_scale".into(), json!(cv_scale));
                    }
                }
                self.backend.dispatch(StudioAction::PostJson {
                    label: format!("Load on Hub via Magnitude 3-Tier ({base_name})"),
                    path: "/v1/rustmesh/engines/magnitude/serve".into(),
                    body,
                    headers: vec![],
                });
            }
            "llama_server_rpc" => {
                let mut body = cooperative_split_payload(
                    &plan,
                    self.load_include_wan_rpc,
                    &format!("gui-mesh-{}", sanitize_worker_slug(&alias)),
                    &mdl,
                    &alias,
                );
                if let Some(obj) = body.as_object_mut() {
                    if let Some(d) = draft_opt {
                        obj.insert("draft_model_path".into(), json!(d));
                    }
                    if let Some((cv_path, cv_scale)) = cvec_opt {
                        obj.insert("control_vector_path".into(), json!(cv_path));
                        obj.insert("control_vector_scale".into(), json!(cv_scale));
                    }
                }
                apply_vision_mode_to_spawn_payload(
                    &mut body,
                    &self.local_load_vision_mode,
                    matched_mmproj.as_deref(),
                );
                self.backend.dispatch(StudioAction::PostJson {
                    label: format!("Launch Mesh Split ({base_name})"),
                    path: "/v1/rustmesh/workers/spawn".into(),
                    body,
                    headers: vec![],
                });
            }
            _ => {
                let mut body = json!({
                    "worker_id": format!("gui-hub-{}", sanitize_worker_slug(&alias)),
                    "engine": "llama_server",
                    "model": mdl,
                    "served_model_alias": alias,
                    "context_tokens": plan.context_tokens,
                    "kv_cache_quant": plan.resolved_kv_quant,
                    "n_gpu_layers": 999,
                    "keep_warm": true,
                    "wait_ready": true,
                });
                if let Some(obj) = body.as_object_mut() {
                    if let Some(d) = draft_opt {
                        obj.insert("draft_model_path".into(), json!(d));
                    }
                    if let Some((cv_path, cv_scale)) = cvec_opt {
                        obj.insert("control_vector_path".into(), json!(cv_path));
                        obj.insert("control_vector_scale".into(), json!(cv_scale));
                    }
                }
                apply_vision_mode_to_spawn_payload(
                    &mut body,
                    &self.local_load_vision_mode,
                    matched_mmproj.as_deref(),
                );
                self.backend.dispatch(StudioAction::PostJson {
                    label: format!("Load on Primary Hub ({base_name})"),
                    path: "/v1/rustmesh/workers/spawn".into(),
                    body,
                    headers: vec![],
                });
            }
        }
    }

    /// Renders the guided `Load & Serve` card, Smart Fit Execution Plan card, progressive
    /// `Advanced Engine & Memory Tuning` section, and `Active Supervised Workers` list.
    pub(crate) fn render_local_model_loader_card(
        &mut self,
        ui: &mut Ui,
        snap: &ClusterLiveSnapshot,
    ) {
        accent_card(ui, BRAND_COPPER, |ui| {
            let managed_workers = snap
                .compute_state
                .get("managed_os_workers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let peer_summaries = if snap.online {
                placement_peers(&snap.peers, &snap.compute_state)
            } else {
                Vec::new()
            };
            let lan_rpc_peers: Vec<&PeerFitSummary> = peer_summaries
                .iter()
                .filter(|p| p.is_lan_rpc_eligible())
                .collect();
            let wan_rpc_peers: Vec<&PeerFitSummary> = peer_summaries
                .iter()
                .filter(|p| p.is_wan_rpc_eligible())
                .collect();
            let eligible_rpc_peers: Vec<&PeerFitSummary> = peer_summaries
                .iter()
                .filter(|p| p.is_cooperative_rpc_eligible())
                .collect();
            let (hub_safe_gib, _hub_free_gib, _host_ram_gib, hub_yielded) =
                extract_hub_memory_ceilings_gib(&snap.compute_state);
            let hub_usable = snap.online && crate::smart_fit::hub_gpu_available(&snap.compute_state);
            let hub_contrib_gib = if hub_yielded || !hub_usable { 0.0 } else { hub_safe_gib };
            let lan_gib =
                hub_contrib_gib + lan_rpc_peers.iter().map(|p| p.safe_vram_gib).sum::<f64>();
            let full_gib =
                hub_contrib_gib + eligible_rpc_peers.iter().map(|p| p.safe_vram_gib).sum::<f64>();

            section_title(
                ui,
                "Run a model",
                "Choose where to run it, then check the placement and memory estimate.",
            );
            if snap.online {
                let vision_lc = snap.compute_state.pointer("/vision_lifecycle");
                let active_vision = vision_lc
                    .and_then(|v| v.get("active_vision_workers"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let detected_mmproj = vision_lc
                    .and_then(|v| v.get("detected_mmproj_count"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let retained_vram = vision_lc
                    .and_then(|v| v.get("retained_vision_vram_mib"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                ui.horizontal_wrapped(|ui| {
                    if active_vision > 0 {
                        let lbl = if retained_vram > 0 {
                            format!(
                                "VISION: ACTIVE ({active_vision} WORKER · {retained_vram} MiB GPU)"
                            )
                        } else {
                            format!("VISION: ACTIVE ({active_vision} WORKER · 0 MiB GPU)")
                        };
                        badge(
                            ui,
                            &lbl,
                            if retained_vram > 0 { BRAND_AMBER } else { STATE_OK },
                        );
                    } else if detected_mmproj > 0 {
                        badge(ui, "VISION: ON-DEMAND (0 MiB IDLE)", STATE_OK);
                    } else {
                        badge(ui, "VISION: NO MMPROJ ON DISK", TEXT_DIM);
                    }
                });
                ui.add_space(4.0);
            }

            // ================================================================
            // STEP 1: "WHERE TO RUN" TARGET MACHINE SELECTOR (Default: Hub!)
            // ================================================================
            ui.label(
                RichText::new("Where to run")
                    .color(TEXT_PRIMARY)
                    .size(14.0)
                    .strong(),
            );
            ui.add_space(3.0);

            let cols = responsive_cols(ui.available_width(), 240.0, 3);
            let spacing_x = 8.0_f32;
            let col_w = (((ui.available_width() - 6.0) - spacing_x * (cols.saturating_sub(1) as f32))
                / (cols as f32))
                .max(160.0);

            let is_local_scope = matches!(self.load_target_scope, LoadTargetScope::LocalHubOnly);
            let is_remote_scope = matches!(self.load_target_scope, LoadTargetScope::RemotePeer(_));
            let is_coop_scope = matches!(self.load_target_scope, LoadTargetScope::CooperativeMesh);

            let mut clicked_scope: Option<LoadTargetScope> = None;
            let hub_badge = if !snap.online {
                ("Hub Offline".to_string(), STATE_ERR)
            } else if is_local_scope && matches!(self.local_load_engine_mode.as_str(), "local_cpu" | "rustmesh_native") {
                match snap.compute_state.pointer("/local_host/free_ram_mib").and_then(Value::as_u64) {
                    Some(free) => (format!("{:.1} GiB RAM free", free as f64 / 1024.0), TEXT_MUTED),
                    None => ("RAM unavailable".to_owned(), STATE_WARN),
                }
            } else if hub_yielded {
                ("GPU released".to_string(), STATE_WARN)
            } else if !hub_usable {
                ("GPU unavailable".to_string(), TEXT_MUTED)
            } else if hub_safe_gib > 0.0 {
                (format!("{hub_safe_gib:.2} GiB safe"), TEXT_MUTED)
            } else {
                ("No safe allocation".to_string(), TEXT_MUTED)
            };
            let remote_badge = if !snap.online || !snap.peers.get("peers").unwrap_or(&snap.peers).is_array() {
                ("Inventory unavailable".to_string(), TEXT_MUTED)
            } else if let LoadTargetScope::RemotePeer(ref nid) = self.load_target_scope {
                if let Some(p) = peer_summaries.iter().find(|x| x.node_id == *nid) {
                    (format!("{} · {:.1} GiB", p.display_name, p.safe_vram_gib), TEXT_MUTED)
                } else {
                    (format!("{} enrolled", peer_summaries.len()), TEXT_MUTED)
                }
            } else if peer_summaries.is_empty() {
                ("No nodes".to_string(), TEXT_DIM)
            } else {
                (format!("{} enrolled", peer_summaries.len()), TEXT_MUTED)
            };
            let coop_badge = if !snap.online {
                ("Unavailable".to_string(), TEXT_MUTED)
            } else if eligible_rpc_peers.is_empty() {
                ("No eligible nodes".to_string(), TEXT_DIM)
            } else if !wan_rpc_peers.is_empty() {
                (format!("{lan_gib:.1} GiB LAN · {full_gib:.1} GiB total"), TEXT_MUTED)
            } else {
                (
                    format!("{full_gib:.1} GiB · {} eligible", eligible_rpc_peers.len()),
                    TEXT_MUTED,
                )
            };

            egui::Grid::new("where_to_run_scope_grid")
                .num_columns(cols)
                .spacing([spacing_x, 6.0])
                .show(ui, |ui| {
                    if render_target_scope_tile(
                        ui,
                        col_w,
                        is_local_scope,
                        BRAND_COPPER,
                        "This hub",
                        "Use local compute and memory only",
                        &hub_badge.0,
                        hub_badge.1,
                    ) {
                        clicked_scope = Some(LoadTargetScope::LocalHubOnly);
                    }
                    if cols == 1 {
                        ui.end_row();
                    }
                    if render_target_scope_tile(
                        ui,
                        col_w,
                        is_remote_scope,
                        BRAND_COPPER,
                        "One remote node",
                        "Serve the entire model on one enrolled device",
                        &remote_badge.0,
                        remote_badge.1,
                    ) {
                        let default_nid = match self.load_target_scope {
                            LoadTargetScope::RemotePeer(ref existing) if !existing.is_empty() => {
                                existing.clone()
                            }
                            _ => peer_summaries
                                .first()
                                .map(|p| p.node_id.clone())
                                .unwrap_or_default(),
                        };
                        clicked_scope = Some(LoadTargetScope::RemotePeer(default_nid));
                    }
                    if cols == 1 || cols == 2 {
                        ui.end_row();
                    }
                    if render_target_scope_tile(
                        ui,
                        col_w,
                        is_coop_scope,
                        BRAND_COPPER,
                        "Split across nodes",
                        "Distribute model layers across the LAN or WAN",
                        &coop_badge.0,
                        coop_badge.1,
                    ) {
                        clicked_scope = Some(LoadTargetScope::CooperativeMesh);
                    }
                    ui.end_row();
                });

            if let Some(next_scope) = clicked_scope {
                if matches!(next_scope, LoadTargetScope::RemotePeer(_))
                    && self.remote_peer_model_path.trim().is_empty()
                    && !self.local_load_model_path.trim().is_empty()
                {
                    self.remote_peer_model_path = self.local_load_model_path.clone();
                }
                self.load_target_scope = next_scope;
            }

            // Ensure RemotePeer node_id snaps to a valid peer if previously empty and a peer came online
            if let LoadTargetScope::RemotePeer(ref cur_nid) = self.load_target_scope {
                if cur_nid.is_empty() {
                    if let Some(first_p) = peer_summaries.first() {
                        self.load_target_scope = LoadTargetScope::RemotePeer(first_p.node_id.clone());
                    }
                }
            }

            // ================================================================
            // STEP 2: MODEL SELECTION, PLACEMENT PROFILE & CONTEXT
            // ================================================================
            ui.add_space(6.0);
            ui.label(
                RichText::new("Model and workload")
                    .color(TEXT_PRIMARY)
                    .size(14.0)
                    .strong(),
            );
            ui.add_space(3.0);

            let live_primary_models: Vec<(String, String, Option<f64>)> = snap
                .fleet_models
                .get("models")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|m| {
                            let fnm = m.get("file_name").and_then(Value::as_str)?;
                            let role = m
                                .get("role")
                                .and_then(Value::as_str)
                                .unwrap_or_else(|| rustmesh_core::classify_gguf_model_role(fnm));
                            if role != "primary" {
                                return None;
                            }
                            let fp = m
                                .get("full_path")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .unwrap_or(fnm);
                            let sz = m.get("size_gb").and_then(Value::as_f64).filter(|v| v.is_finite() && *v > 0.0);
                            Some((fnm.to_string(), fp.to_string(), sz))
                        })
                        .collect()
                })
                .unwrap_or_default();

            let active_remote_target: Option<(String, String)> =
                if let LoadTargetScope::RemotePeer(ref nid) = self.load_target_scope {
                    let disp = peer_summaries
                        .iter()
                        .find(|p| p.node_id == *nid)
                        .map(|p| p.display_name.clone())
                        .unwrap_or_else(|| {
                            if nid.is_empty() {
                                "Remote Machine".to_string()
                            } else {
                                nid.clone()
                            }
                        });
                    Some((nid.clone(), disp))
                } else {
                    None
                };

            ui.horizontal_wrapped(|ui| {
                let cur_model_str = if active_remote_target.is_some() {
                    self.remote_peer_model_path.trim().to_string()
                } else {
                    self.local_load_model_path.trim().to_string()
                };
                let current_leaf = if cur_model_str.is_empty() {
                    if snap.online && snap.fleet_models["models"].is_array() {
                        format!("Select a discovered model ({})", live_primary_models.len())
                    } else {
                        "Library unavailable".to_owned()
                    }
                } else {
                    rustmesh_core::cross_os_file_name(&cur_model_str).to_string()
                };
                let mut picked_full_path = cur_model_str.clone();
                egui::ComboBox::from_id_salt("live_local_loader_quick_pick")
                    .selected_text(current_leaf)
                    .width((ui.available_width() - 220.0).clamp(240.0, 440.0))
                    .show_ui(ui, |ui| {
                        if live_primary_models.is_empty() {
                            ui.label(
                                RichText::new("No discovered models found. Add a folder in Library.")
                                    .color(TEXT_DIM)
                                    .size(11.0),
                            );
                        } else {
                            for (fnm, fp, sz) in &live_primary_models {
                                ui.selectable_value(
                                    &mut picked_full_path,
                                    fp.clone(),
                                    sz.map_or_else(|| fnm.clone(), |size| format!("{fnm} ({size:.2} GiB)")),
                                );
                            }
                        }
                    });
                if picked_full_path != cur_model_str {
                    if active_remote_target.is_some() {
                        self.remote_peer_model_path = picked_full_path;
                    } else {
                        self.local_load_model_path = picked_full_path;
                    }
                    self.local_load_cached_stat = None;
                }

                let picker_target = if let Some((ref rnid, ref rdisp)) = active_remote_target {
                    PickerTarget::PeerRemoteServeModel {
                        node_id: rnid.clone(),
                        display_name: rdisp.clone(),
                    }
                } else {
                    PickerTarget::LoadLocalModelPrimary
                };

                if ui
                    .button("Browse…")
                    .on_hover_text(
                        "Open native operating system file chooser (Windows Explorer, macOS Finder, or Linux Zenity/KDialog)",
                    )
                    .clicked()
                {
                    let cur = if active_remote_target.is_some() {
                        self.remote_peer_model_path.clone()
                    } else {
                        self.local_load_model_path.clone()
                    };
                    let sd = self.daemon_cfg.shard_dir.clone();
                    self.model_picker.launch_native_os_dialog(
                        picker_target.clone(),
                        &cur,
                        &sd,
                        snap,
                        ui.ctx(),
                    );
                }
                if ui
                    .small_button("Folder browser")
                    .on_hover_text(
                        "Browse watched folders and multi-shard model bundles across all drives",
                    )
                    .clicked()
                {
                    let cur = if active_remote_target.is_some() {
                        self.remote_peer_model_path.clone()
                    } else {
                        self.local_load_model_path.clone()
                    };
                    let sd = self.daemon_cfg.shard_dir.clone();
                    self.model_picker
                        .open_browser(picker_target, &cur, &sd, snap);
                }
            });
            ui.add_space(3.0);
            let path_slot = if active_remote_target.is_some() {
                &mut self.remote_peer_model_path
            } else {
                &mut self.local_load_model_path
            };
            let hint = if let Some((_, ref rdisp)) = active_remote_target {
                format!("Model path or filename for remote node '{rdisp}'")
            } else {
                    "Drop a model or enter the path on the hub".to_string()
            };
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(path_slot)
                        .hint_text(hint)
                        .desired_width((ui.available_width() - 72.0).max(170.0)),
                );
                if !path_slot.is_empty() && ui.small_button("Clear").clicked() {
                    path_slot.clear();
                    self.local_load_cached_stat = None;
                }
            });

            // Probe off the UI thread. A catalogue match cannot override a removed local file.
            if let Some(rx) = self.pending_local_model_stat_rx.take() {
                match rx.try_recv() {
                    Ok((path_s, ex, sz)) => {
                        self.local_load_cached_stat = Some((path_s, ex, sz, Instant::now()));
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        self.pending_local_model_stat_rx = Some(rx);
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {}
                }
            }

            let active_model_str = match self.load_target_scope {
                LoadTargetScope::RemotePeer(_) => self.remote_peer_model_path.trim().to_string(),
                LoadTargetScope::LocalHubOnly | LoadTargetScope::CooperativeMesh => {
                    self.local_load_model_path.trim().to_string()
                }
            };

            let mut missing_local_file = false;
            let mut checking_file = false;
            let mut stat_bytes: u64 = 0;
            let local_path = active_remote_target.is_none() && self.hub_files_are_local(snap);
            if !active_model_str.is_empty() {
                let need_probe = local_path
                    && self
                        .local_load_cached_stat
                        .as_ref()
                        .is_none_or(|(cp, _, _, at)| cp != &active_model_str
                            || at.elapsed() >= Duration::from_secs(3));
                if need_probe && self.pending_local_model_stat_rx.is_none() {
                    let probe_path = active_model_str.clone();
                    let ctx = ui.ctx().clone();
                    let (tx, rx) = std::sync::mpsc::channel();
                    std::thread::spawn(move || {
                        let p = Path::new(&probe_path);
                        let ex = picker_selection_error(&PickerTarget::LoadLocalModelPrimary, p).is_none();
                        let sz = if ex {
                            rustmesh_core::total_gguf_model_bytes(p)
                        } else {
                            0
                        };
                        let _ = tx.send((probe_path, ex, sz));
                        ctx.request_repaint();
                    });
                    self.pending_local_model_stat_rx = Some(rx);
                }
                let cached_probe = self
                    .local_load_cached_stat
                    .as_ref()
                    .filter(|(cp, _, _, at)| cp == &active_model_str && at.elapsed() < Duration::from_secs(3));
                if local_path && cached_probe.is_none() {
                    checking_file = true;
                    badge(ui, "Checking the selected file…", TEXT_MUTED);
                } else if !local_path {
                    stat_bytes = resolve_model_bytes(&active_model_str, 0, &snap.fleet_models);
                    ui.horizontal_wrapped(|ui| {
                        if stat_bytes > 0 {
                            badge(ui, "Discovered size", TEXT_MUTED);
                            ui.label(format_human_bytes(stat_bytes));
                        } else {
                            badge(ui, "File size unverified", STATE_WARN);
                        }
                    });
                } else if let Some((_, exists, tot_bytes, _)) = cached_probe {
                    stat_bytes = *tot_bytes;
                    if *exists {
                        ui.horizontal_wrapped(|ui| {
                            let leaf = rustmesh_core::cross_os_file_name(&active_model_str);
                            badge(ui, "READY TO STAGE", STATE_OK);
                            ui.label(RichText::new(leaf).color(TEXT_PRIMARY).strong().size(11.5));
                            if stat_bytes > 0 {
                                badge(ui, &format_human_bytes(stat_bytes), TEXT_MUTED);
                            }
                        });
                    } else if active_remote_target.is_none()
                        && (active_model_str.contains('\\')
                            || active_model_str.contains('/')
                            || active_model_str.to_ascii_lowercase().ends_with(".gguf"))
                    {
                        missing_local_file = true;
                        ui.horizontal_wrapped(|ui| {
                            badge(ui, "File unavailable", STATE_WARN);
                            ui.label(
                                RichText::new(
                                    "Choose an existing model file or a supported directory bundle with non-empty weights.",
                                )
                                .color(STATE_WARN)
                                .size(11.5),
                            );
                        });
                    }
                }
            }

            self.render_loader_placement_controls(ui);
            let workload = self.selected_split_workload(Some(ui.ctx()));
            // Compute the preview after input changes so launch and preview share these settings.
            let mut plan = self.model_loader_plan(
                &active_model_str, stat_bytes, snap, &workload,
                local_path && !checking_file && !missing_local_file,
            );

            let cpu_only = plan.device_override.as_deref() == Some("none");
            if cpu_only && (!self.local_load_draft_path.trim().is_empty() || !self.local_load_cvec_path.trim().is_empty()) {
                plan.blocking_error = Some("Clear draft and control files under advanced settings for CPU-only execution.".into());
            }

            // Scope-specific peer dropdown / sync guard / cooperative eligibility details
            match self.load_target_scope.clone() {
                LoadTargetScope::LocalHubOnly => {
                    if let Some(ref suggestion) = plan.cross_scope_suggestion {
                        ui.add_space(4.0);
                        Frame::new()
                            .fill(BG_SURFACE)
                            .stroke(Stroke::new(1.0_f32, BRAND_COPPER))
                            .corner_radius(CornerRadius::same(7))
                            .inner_margin(Margin::symmetric(9, 5))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    badge(ui, "OPT-IN MESH FIT", BRAND_AMBER);
                                    ui.label(
                                        RichText::new(suggestion)
                                            .color(TEXT_PRIMARY)
                                            .size(11.5),
                                    );
                                    if ui
                                        .small_button("Switch to Cooperative Mesh Split")
                                        .clicked()
                                    {
                                        self.load_target_scope = LoadTargetScope::CooperativeMesh;
                                    }
                                });
                            });
                    }
                }
                LoadTargetScope::RemotePeer(selected_nid) => {
                    ui.add_space(4.0);
                    Frame::new()
                        .fill(BG_SURFACE)
                        .stroke(Stroke::new(1.0_f32, BRAND_COPPER))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(9, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            let selected_peer = peer_summaries
                                .iter()
                                .find(|p| p.node_id == selected_nid);
                            let combo_text = selected_peer
                                .map(|p| {
                                    format!(
                                        "{} · {} ({:.1} GiB safe)",
                                        p.display_name, p.gpu_label, p.safe_vram_gib
                                    )
                                })
                                .unwrap_or_else(|| "Select Remote Machine...".to_string());
                            let mut next_nid = selected_nid.clone();
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("Remote Machine:")
                                        .color(BRAND_AMBER)
                                        .strong()
                                        .size(11.5),
                                );
                                egui::ComboBox::from_id_salt("remote_peer_target_selector")
                                    .selected_text(combo_text)
                                    .width(260.0)
                                    .show_ui(ui, |ui| {
                                        if peer_summaries.is_empty() {
                                            ui.label(
                                                RichText::new("No enrolled peers online")
                                                    .color(TEXT_DIM)
                                                    .size(11.0),
                                            );
                                        } else {
                                            for p in &peer_summaries {
                                                ui.selectable_value(
                                                    &mut next_nid,
                                                    p.node_id.clone(),
                                                    format!(
                                                        "{} · {} · {:.1} GiB safe · {}",
                                                        p.display_name,
                                                        p.gpu_label,
                                                        p.safe_vram_gib,
                                                        p.rtt_label()
                                                    ),
                                                );
                                            }
                                        }
                                    });
                                if let Some(p) = selected_peer {
                                    badge(
                                        ui,
                                        &format!("{:.1} / {:.1} GiB Safe", p.safe_vram_gib, p.total_vram_gib),
                                        TEXT_MUTED,
                                    );
                                    badge(ui, &p.rtt_label(), TEXT_MUTED);
                                    if p.stale {
                                        let age_lbl = p
                                            .heartbeat_age_s
                                            .map(|a| format!("STALE ({a}s)"))
                                            .unwrap_or_else(|| "Freshness unverified".to_string());
                                        badge(ui, &age_lbl, STATE_WARN);
                                    } else {
                                        let age_lbl = p
                                            .heartbeat_age_s
                                            .map(|a| format!("FRESH ({a}s)"))
                                            .unwrap_or_else(|| "FRESH".to_string());
                                        badge(ui, &age_lbl, STATE_OK);
                                    }

                                    if !active_model_str.is_empty() {
                                        let file_leaf =
                                            rustmesh_core::cross_os_file_name(&active_model_str)
                                                .to_string();
                                        if plan.peer_has_synced_model {
                                            badge(
                                                ui,
                                                &format!("CACHED ON {}", p.display_name.to_ascii_uppercase()),
                                                STATE_OK,
                                            );
                                        } else {
                                            badge(
                                                ui,
                                                &format!("MISSING ON {}", p.display_name.to_ascii_uppercase()),
                                                STATE_WARN,
                                            );
                                            let sync_in_flight = self
                                                .backend
                                                .is_path_in_flight("/v1/rustmesh/models/sync");
                                            if sync_in_flight {
                                                ui.add(egui::Spinner::new().size(13.0));
                                            }
                                            let sync_btn_lbl = if sync_in_flight {
                                                format!("Syncing to {}...", p.display_name)
                                            } else {
                                                format!("Sync Model to {} First", p.display_name)
                                            };
                                            if ui
                                                .add_enabled(
                                                    snap.online && !sync_in_flight,
                                                    primary_button(sync_btn_lbl),
                                                )
                                                .on_hover_text(
                                                    "Streams this GGUF model to the selected peer over encrypted QUIC BBR + BLAKE3 before launching",
                                                )
                                                .clicked()
                                            {
                                                if let Some(parent_dir) = Path::new(&active_model_str)
                                                    .parent()
                                                    .filter(|d| self.hub_files_are_local(snap) && d.is_dir())
                                                {
                                                    let p_str = parent_dir.display().to_string();
                                                    let already_watched = snap
                                                        .fleet_models
                                                        .get("registered_dirs")
                                                        .and_then(Value::as_array)
                                                        .is_some_and(|dirs| {
                                                            dirs.iter()
                                                                .filter_map(Value::as_str)
                                                                .any(|d| {
                                                                    if cfg!(target_os = "windows") {
                                                                        d.eq_ignore_ascii_case(&p_str)
                                                                    } else {
                                                                        d == p_str
                                                                    }
                                                                })
                                                        });
                                                    if !already_watched {
                                                        self.backend.dispatch(StudioAction::PostJson {
                                                            label: format!("Watch Folder ({p_str})"),
                                                            path: "/v1/rustmesh/models/register-dir".into(),
                                                            body: json!({ "dir": p_str }),
                                                            headers: vec![],
                                                        });
                                                    }
                                                }
                                                self.backend.dispatch(StudioAction::PostJson {
                                                    label: format!("Sync {file_leaf} -> {}", p.display_name),
                                                    path: "/v1/rustmesh/models/sync".into(),
                                                    body: json!({
                                                        "model_file": file_leaf,
                                                        "node_id": p.node_id,
                                                    }),
                                                    headers: vec![],
                                                });
                                            }
                                        }
                                    }
                                }
                            });
                            if next_nid != selected_nid {
                                self.load_target_scope = LoadTargetScope::RemotePeer(next_nid);
                            }
                        });
                }
                LoadTargetScope::CooperativeMesh => {
                    ui.add_space(4.0);
                    Frame::new()
                        .fill(BG_SURFACE)
                        .stroke(Stroke::new(1.0_f32, BRAND_COPPER))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(9, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("Planned devices")
                                        .color(BRAND_COPPER)
                                        .strong()
                                        .size(11.5),
                                );
                                if active_model_str.is_empty() {
                                    ui.label("Choose a model to see how it will be split.");
                                } else if plan.target_devices.is_empty() {
                                    badge(ui, "No eligible split", STATE_WARN);
                                } else if stat_bytes == 0 {
                                    badge(ui, "Waiting for model size", TEXT_MUTED);
                                } else {
                                    for sl in &plan.target_devices {
                                        ui.label(RichText::new(format!(
                                            "{} · {:.2} GiB", sl.display_name, sl.assigned_gib
                                        )).color(if sl.is_remote { TEXT_MUTED } else { BRAND_COPPER })
                                            .size(11.5))
                                            .on_hover_text(format!("{} · {}% of the planned allocation", sl.gpu_label, sl.share_pct));
                                    }
                                }
                                let excluded_cnt =
                                    peer_summaries.len().saturating_sub(eligible_rpc_peers.len());
                                let reserved = peer_summaries.iter().filter(|p| p.rpc_reserved).count();
                                if reserved > 0 {
                                    badge(ui, &format!("{reserved} RPC in use"), STATE_WARN);
                                }
                                if excluded_cnt > reserved {
                                    badge(ui, &format!("{} unavailable", excluded_cnt - reserved), TEXT_DIM);
                                }
                                if plan.blocking_error.is_some() {
                                    if let Some(ref sug) = plan.cross_scope_suggestion {
                                        if ui
                                            .button(RichText::new(sug).strong())
                                            .clicked()
                                        {
                                            if hub_yielded && eligible_rpc_peers.len() == 1 {
                                                if !self.local_load_model_path.trim().is_empty()
                                                    && self.remote_peer_model_path.trim().is_empty()
                                                {
                                                    self.remote_peer_model_path =
                                                        self.local_load_model_path.clone();
                                                }
                                                self.load_target_scope = LoadTargetScope::RemotePeer(
                                                    eligible_rpc_peers[0].node_id.clone(),
                                                );
                                            } else if sug.contains("Primary Hub") {
                                                self.load_target_scope =
                                                    LoadTargetScope::LocalHubOnly;
                                            } else {
                                                self.load_target_scope =
                                                    LoadTargetScope::LocalHubOnly;
                                                self.local_load_engine_mode =
                                                    "freetoken_qstar".to_string();
                                            }
                                        }
                                    }
                                }
                            });
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(
                                    &mut self.load_include_wan_rpc,
                                    "Include all eligible LAN and WAN peers",
                                )
                                .on_hover_text(
                                    "Auto chooses a cooperative layout using the model and current devices. Check to require all eligible peers in the split.",
                                );
                                if !wan_rpc_peers.is_empty() {
                                    badge(
                                        ui,
                                        &format!("{} WAN RPC Ready", wan_rpc_peers.len()),
                                        if self.load_include_wan_rpc || plan.uses_wan_peers {
                                            BRAND_COPPER
                                        } else {
                                            TEXT_MUTED
                                        },
                                    );
                                }
                            });
                        });
                }
            }


            // ================================================================
            // STEP 3: SMART FIT EXECUTION PLAN CARD (Explainability)
            // ================================================================
            if !active_model_str.is_empty() && !checking_file && !missing_local_file {
                ui.add_space(6.0);
                render_smart_fit_plan_card(
                    ui,
                    &plan,
                    matches!(self.load_target_scope, LoadTargetScope::CooperativeMesh)
                        && local_path && !checking_file && !missing_local_file,
                    &mut self.smart_fit_compare_open,
                );
                if !cpu_only && !matches!(self.load_target_scope, LoadTargetScope::RemotePeer(_))
                    && (!self.local_load_draft_path.trim().is_empty() || !self.local_load_cvec_path.trim().is_empty())
                {
                    ui.label(RichText::new("The estimate excludes separate draft and control files. The hub counts them when planning a split at launch.").color(STATE_WARN));
                }
            }

            // ================================================================
            // STEP 4: TARGET-NAMED PRIMARY LAUNCH CTA + PROGRESSIVE TUNING
            // ================================================================
            ui.add_space(6.0);
            let load_in_flight = self.backend.is_path_in_flight("/v1/rustmesh/workers/spawn")
                || self
                    .backend
                    .is_path_in_flight("/v1/rustmesh/engines/freetoken/serve")
                || self
                    .backend
                    .is_path_in_flight("/v1/rustmesh/engines/magnitude/serve")
                || self.backend.is_path_in_flight("/v1/rustmesh/peers/serve");

            let cta_label = match self.load_target_scope {
                LoadTargetScope::LocalHubOnly => {
                    if load_in_flight {
                        "Loading on Primary Hub...".to_string()
                    } else if plan.resolved_engine_id == "rustmesh_native" {
                        "Load Rust CPU".to_owned()
                    } else if cpu_only {
                        "Load on hub CPU".to_owned()
                    } else {
                        "Load on this hub".to_string()
                    }
                }
                LoadTargetScope::RemotePeer(ref nid) => {
                    let p_name = peer_summaries
                        .iter()
                        .find(|p| p.node_id == *nid)
                        .map(|p| p.display_name.as_str())
                        .unwrap_or("Remote Node");
                    if load_in_flight {
                        format!("Loading on {p_name}...")
                    } else {
                        format!("Load on Remote Node ({p_name})")
                    }
                }
                LoadTargetScope::CooperativeMesh => {
                    let nodes = plan.target_devices.len();
                    if load_in_flight {
                        "Starting split…".to_owned()
                    } else if active_model_str.is_empty() || plan.blocking_error.is_some()
                        || plan.split_rpc_endpoints.is_empty() || checking_file || missing_local_file
                    {
                        "Start split".to_owned()
                    } else if plan.uses_wan_peers {
                        format!("Run across {nodes} devices · {} WAN", plan.wan_peer_count)
                    } else {
                        format!("Run across {nodes} devices")
                    }
                }
            };

            let can_load = snap.online
                && !load_in_flight
                && !active_model_str.is_empty()
                && !missing_local_file && !checking_file
                && plan.blocking_error.is_none();

            let disabled_reason = if !snap.online {
                "Start the Primary Hub daemon first to load and serve models.".to_string()
            } else if load_in_flight {
                "A model launch request is currently in progress.".to_string()
            } else if active_model_str.is_empty() {
                "Choose a model from the library or enter its path.".to_string()
            } else if checking_file {
                "Checking the selected file.".to_string()
            } else if missing_local_file {
                "The selected model file was not found on disk.".to_string()
            } else if let Some(ref err) = plan.blocking_error {
                err.clone()
            } else {
                "Select a model and verify Hub readiness.".to_string()
            };

            let whole_remote = matches!(self.load_target_scope, LoadTargetScope::RemotePeer(_));
            let kv_managed_by_engine = matches!(plan.resolved_engine_id, "freetoken_qstar" | "magnitude_3tier" | "rustmesh_native");
            let has_custom_overrides = (!kv_managed_by_engine && self.local_load_kv_quant != "auto")
                || (!whole_remote && (!self.local_load_draft_path.trim().is_empty()
                    || !self.local_load_cvec_path.trim().is_empty()
                    || (!cpu_only
                        && plan.resolved_engine_id != "rustmesh_native"
                        && self.local_load_vision_mode != "on_demand_zero_vram")
                    || self.ft_moe_strategy != "auto"
                    || self.magnitude_port != 10_100));

            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(can_load, primary_button(cta_label))
                    .on_disabled_hover_text(disabled_reason)
                    .clicked()
                {
                    self.dispatch_active_target_load(snap);
                }
                if load_in_flight {
                    ui.add(egui::Spinner::new().size(15.0));
                }

                let adv_toggle_lbl = if self.advanced_engine_open {
                    "Hide advanced settings"
                } else {
                    "Advanced settings"
                };
                if ui.button(adv_toggle_lbl).clicked() {
                    self.advanced_engine_open = !self.advanced_engine_open;
                }
                let draft_summary = if whole_remote {
                    "Managed by peer"
                } else if !self.local_load_draft_path.trim().is_empty() {
                    "Paired"
                } else {
                    "Auto"
                };
                badge(
                    ui,
                    &format!(
                        "KV {} · Draft {draft_summary}", if plan.resolved_engine_id == "rustmesh_native" {
                            "F32".to_owned()
                        } else if kv_managed_by_engine {
                            "managed by engine".to_owned()
                        } else {
                            self.local_load_kv_quant.to_ascii_uppercase()
                        }
                    ),
                    TEXT_MUTED,
                );
                if has_custom_overrides {
                    badge(ui, "CUSTOM OVERRIDES", BRAND_AMBER);
                }
            });

            if self.advanced_engine_open {
                ui.add_space(6.0);
                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("KV Cache Quant Override:")
                                    .color(TEXT_MUTED)
                                    .size(11.5),
                            );
                            if kv_managed_by_engine {
                                let detail = if plan.resolved_engine_id == "rustmesh_native" {
                                    "Rust CPU uses F32 KV, one sequence and greedy decoding.".to_owned()
                                } else if plan.resolved_engine_id == "freetoken_qstar" {
                                    if snap.compute_state.pointer("/available_engines/freetoken/default_backend")
                                        .and_then(Value::as_str) == Some("llama_server") {
                                        "GPU + RAM will use the installed llama-server fallback. KV settings follow the placement plan.".to_owned()
                                    } else {
                                        format!("FreeToken KV preference is {}.", crate::theme::humanize_display_token(&self.ft_kv_cache_dtype).to_ascii_uppercase())
                                    }
                                } else {
                                    "Magnitude manages its cache. The memory estimate uses automatic cache sizing.".to_owned()
                                };
                                ui.label(RichText::new(detail).color(TEXT_MUTED).size(11.5));
                                if plan.resolved_engine_id == "freetoken_qstar"
                                    && ui.small_button("Engine tuning").clicked() {
                                    self.open_page(NavTab::ConfigAndAudit, crate::Page::Tuning);
                                }
                            } else {
                                for (kv_id, kv_lbl) in [
                                    ("auto", "Auto (Q8 / Q4 >=78%)"),
                                    ("q8_0", "Q8"),
                                    ("q4_0", "Q4"),
                                    ("fp8", "FP8"),
                                    ("f16", "F16"),
                                ] {
                                    if cpu_only && kv_id == "fp8" {
                                        continue;
                                    }
                                    let kv_lbl = if cpu_only && kv_id == "auto" { "Auto (Q8)" } else { kv_lbl };
                                    let sel = self.local_load_kv_quant == kv_id;
                                    if ui.selectable_label(sel, kv_lbl).clicked() {
                                        self.local_load_kv_quant = kv_id.to_string();
                                    }
                                }
                            }
                            ui.add_space(8.0);
                            if cpu_only {
                                ui.label(RichText::new("CPU only · one sequence · unloads after 3 minutes idle").color(TEXT_MUTED));
                                if (!self.local_load_draft_path.is_empty() || !self.local_load_cvec_path.is_empty())
                                    && ui.small_button("Clear draft and control files").clicked() {
                                    self.local_load_draft_path.clear();
                                    self.local_load_cvec_path.clear();
                                    self.local_load_cvec_scale = 1.0;
                                }
                                return;
                            }
                            if whole_remote {
                                ui.label(RichText::new("Remote workers manage their own draft settings. Local sidecars and control vectors apply only on the hub.").color(TEXT_MUTED));
                                return;
                            }
                            if ui
                                .small_button("Draft Sidecar (Optional)...")
                                .on_hover_text(
                                    "Browse for an optional speculative draft GGUF (DFlash2, DSpark, or MTP) to accelerate decode tok/s",
                                )
                                .clicked()
                            {
                                let cur = self.local_load_draft_path.clone();
                                let sd = self.daemon_cfg.shard_dir.clone();
                                self.model_picker.open_browser(
                                    PickerTarget::LoadLocalDraftSidecar,
                                    &cur,
                                    &sd,
                                    snap,
                                );
                            }
                            if !self.local_load_draft_path.trim().is_empty() {
                                let d_leaf = rustmesh_core::cross_os_file_name(
                                    self.local_load_draft_path.trim(),
                                );
                                badge(ui, &format!("Draft: {d_leaf}"), TEXT_MUTED);
                                if ui.small_button("x").clicked() {
                                    self.local_load_draft_path.clear();
                                }
                            }
                            ui.add_space(6.0);
                            if ui
                                .small_button("Control Vector (.gguf)...")
                                .on_hover_text(
                                    "Attach an optional reversible steering/refusal-direction .gguf (--control-vector / --control-vector-scaled) while keeping base model weights untouched on disk",
                                )
                                .clicked()
                            {
                                let cur = self.local_load_cvec_path.clone();
                                let sd = self.daemon_cfg.shard_dir.clone();
                                self.model_picker.open_browser(
                                    PickerTarget::LoadLocalControlVector,
                                    &cur,
                                    &sd,
                                    snap,
                                );
                            }
                            if !self.local_load_cvec_path.trim().is_empty() {
                                let cv_leaf = rustmesh_core::cross_os_file_name(
                                    self.local_load_cvec_path.trim(),
                                );
                                badge(ui, &format!("CVec: {cv_leaf}"), BRAND_COPPER);
                                ui.add(
                                    egui::DragValue::new(&mut self.local_load_cvec_scale)
                                        .speed(0.05)
                                        .range(-4.0..=4.0)
                                        .prefix("scale "),
                                );
                                if ui.small_button("Clear CVec").clicked() {
                                    self.local_load_cvec_path.clear();
                                    self.local_load_cvec_scale = 1.0;
                                }
                            }
                        });
                        if !whole_remote
                            && !cpu_only
                            && plan.resolved_engine_id != "rustmesh_native"
                            && plan.resolved_engine_id != "magnitude_3tier"
                        {
                            let matched_mmproj =
                                resolve_matched_mmproj_for_model(&active_model_str, snap);
                            let has_mmproj = matched_mmproj.is_some();
                            if !has_mmproj && self.local_load_vision_mode != "on_demand_zero_vram" {
                                self.local_load_vision_mode = "on_demand_zero_vram".to_string();
                            }
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("Vision projector mode:")
                                        .color(TEXT_MUTED)
                                        .size(11.5),
                                );
                                if ui
                                    .selectable_label(
                                        self.local_load_vision_mode == "on_demand_zero_vram",
                                        "On-demand 0 VRAM",
                                    )
                                    .on_hover_text(
                                        "Default: keeps 0 MiB vision VRAM on text turns and auto-spawns a short-lived vision worker on image turns.",
                                    )
                                    .clicked()
                                {
                                    self.local_load_vision_mode = "on_demand_zero_vram".to_string();
                                }
                                let cpu_resp = ui
                                    .add_enabled_ui(has_mmproj, |ui| {
                                        ui.selectable_label(
                                            self.local_load_vision_mode == "cpu_offload",
                                            "CPU offload",
                                        )
                                    })
                                    .inner
                                    .on_hover_text(
                                        "Load the matched mmproj-*.gguf projector in host CPU RAM (--no-mmproj-offload) to keep GPU VRAM free.",
                                    )
                                    .on_disabled_hover_text(
                                        "Select a model with a matching local mmproj-*.gguf projector to enable CPU offload.",
                                    );
                                if has_mmproj && cpu_resp.clicked() {
                                    self.local_load_vision_mode = "cpu_offload".to_string();
                                }
                                let gpu_resp = ui
                                    .add_enabled_ui(has_mmproj, |ui| {
                                        ui.selectable_label(
                                            self.local_load_vision_mode == "pinned_gpu",
                                            "Pin on GPU",
                                        )
                                    })
                                    .inner
                                    .on_hover_text(
                                        "Pin the matched mmproj-*.gguf projector on GPU VRAM for lowest-latency multimodal turns.",
                                    )
                                    .on_disabled_hover_text(
                                        "Select a model with a matching local mmproj-*.gguf projector to pin on GPU.",
                                    );
                                if has_mmproj && gpu_resp.clicked() {
                                    self.local_load_vision_mode = "pinned_gpu".to_string();
                                }
                                if let Some(ref mp) = matched_mmproj {
                                    badge(
                                        ui,
                                        &format!("Projector: {}", rustmesh_core::cross_os_file_name(mp)),
                                        STATE_OK,
                                    );
                                } else if !active_model_str.is_empty() {
                                    ui.label(
                                        RichText::new("No matching local mmproj-*.gguf detected")
                                            .color(TEXT_DIM)
                                            .size(10.5),
                                    );
                                }
                            });
                        }
                        ui.add_space(8.0);
                        if !whole_remote && !cpu_only && matches!(self.load_target_scope, LoadTargetScope::LocalHubOnly) {
                            self.render_elastic_moe_card(ui, snap);
                            self.render_horizon_kv_card(ui, snap);
                        }
                    });
            }

            // ================================================================
            // ACTIVE SUPERVISED WORKERS (Local Hub + Remote Peer-Served!)
            // ================================================================
            let remote_serving_peers: Vec<&PeerFitSummary> = peer_summaries
                .iter()
                .filter(|p| snap.online && p.remote_serving())
                .collect();
            let total_active_workers = managed_workers.len() + remote_serving_peers.len();

            if total_active_workers > 0 {
                ui.add_space(8.0);
                ui.label(
                    RichText::new(format!(
                        "Managed workers ({total_active_workers})"
                    ))
                    .color(TEXT_PRIMARY)
                    .size(12.0)
                    .strong(),
                );
                let stop_local_flight =
                    self.backend.is_path_in_flight("/v1/rustmesh/workers/stop");
                let pin_local_flight =
                    self.backend.is_path_in_flight("/v1/rustmesh/workers/pin");
                let kv_save_flight =
                    self.backend.is_path_in_flight("/v1/rustmesh/kv-sessions/save");
                for w in &managed_workers {
                    let wid = w
                        .get("worker_id")
                        .and_then(Value::as_str)
                        .unwrap_or("worker");
                    let alias = w
                        .get("served_model_alias")
                        .and_then(Value::as_str)
                        .unwrap_or(wid);
                    let eng = w.get("engine").and_then(Value::as_str).unwrap_or("engine");
                    let keep_warm = w.get("keep_warm").and_then(Value::as_bool).unwrap_or(false);
                    let swa_full_on = w
                        .get("applied_optimisations")
                        .and_then(Value::as_array)
                        .is_some_and(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .any(|s| s == "swa_full_slot_retention=on")
                        });
                    let supports_kv_slot =
                        matches!(eng, "llama_server" | "llama_server_rpc")
                            && w.get("ready").and_then(Value::as_bool) == Some(true);
                    let base_ep = w
                        .get("base_url")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("Endpoint unavailable");
                    let fresh = snap.online && snap.last_ws_frame_at
                        .is_some_and(|at| at.elapsed() < Duration::from_secs(5));
                    let performance = worker_performance(w, fresh);

                    Frame::new()
                        .fill(BG_SURFACE)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(14, 12))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                badge(
                                    ui,
                                    performance.status,
                                    if performance.processing { STATE_OK }
                                        else if matches!(performance.status, "Not ready" | "Starting" | "Deadline reached") { STATE_WARN }
                                        else { TEXT_MUTED },
                                );
                                badge(ui, eng, TEXT_MUTED);
                                badge(
                                    ui,
                                    if keep_warm { "PINNED" } else { "SWAPPABLE" },
                                    if keep_warm { BRAND_AMBER } else { TEXT_MUTED },
                                );
                                if swa_full_on {
                                    badge(ui, "SWA-FULL", STATE_OK);
                                }
                                ui.label(
                                    RichText::new(alias)
                                        .color(TEXT_PRIMARY)
                                        .strong()
                                        .size(14.0),
                                );
                                ui.label(
                                    RichText::new(base_ep)
                                        .monospace()
                                        .color(TEXT_DIM)
                                        .size(11.0),
                                );
                                if ui
                                    .add_enabled(
                                        snap.online && !pin_local_flight,
                                        secondary_button(if keep_warm { "Unpin" } else { "Pin" })
                                            .small(),
                                    )
                                    .on_hover_text(if keep_warm {
                                        "Allow idle reaping and automatic cluster hot-swap eviction for this worker."
                                    } else {
                                        "Pin this worker in VRAM so automatic cluster hot-swap and idle reaping keep it resident."
                                    })
                                    .clicked()
                                {
                                    self.backend.dispatch(StudioAction::PostJson {
                                        label: format!(
                                            "{} Worker ({alias})",
                                            if keep_warm { "Unpin" } else { "Pin" }
                                        ),
                                        path: "/v1/rustmesh/workers/pin".into(),
                                        body: json!({
                                            "worker_id": wid,
                                            "keep_warm": !keep_warm,
                                        }),
                                        headers: vec![],
                                    });
                                }
                                if supports_kv_slot
                                    && ui
                                        .add_enabled(
                                            snap.online && !kv_save_flight,
                                            secondary_button("Save KV").small(),
                                        )
                                        .on_hover_text(
                                            "Snapshot slot 0 KV cache to compressed NVMe for sub-40 ms cold resume across swaps.",
                                        )
                                        .clicked()
                                {
                                    let sid = self.kv_session_name_draft.trim().to_string();
                                    self.backend.dispatch(StudioAction::PostJson {
                                        label: format!("Save KV ({alias})"),
                                        path: "/v1/rustmesh/kv-sessions/save".into(),
                                        body: json!({
                                            "worker_id": wid,
                                            "session_id": sid,
                                            "slot_id": 0,
                                        }),
                                        headers: vec![],
                                    });
                                }
                                if ui
                                    .add_enabled(
                                        snap.online && !stop_local_flight,
                                        danger_button("Unload / Stop").small(),
                                    )
                                    .clicked()
                                {
                                    self.backend.dispatch(StudioAction::PostJson {
                                        label: format!("Stop Worker ({wid})"),
                                        path: "/v1/rustmesh/workers/stop".into(),
                                        body: json!({ "worker_id": wid }),
                                        headers: vec![],
                                    });
                                }
                            });
                            ui.add_space(6.0);
                            if w.get("ready").and_then(Value::as_bool) == Some(true) {
                                ui.columns(2, |cols| {
                                    performance_reading(&mut cols[0], "Last reply · decode", performance.decode_rate, "tok/s", BRAND_COPPER);
                                    performance_reading(&mut cols[1], "Last reply · prompt processing", performance.prompt_rate, "tok/s", TEXT_PRIMARY);
                                });
                            }
                            ui.label(RichText::new(performance.caption).color(TEXT_DIM).size(11.5));
                            let mut counters = Vec::new();
                            for (key, label) in [("live_requests_running", "Running"), ("live_requests_waiting", "Queued")] {
                                if let Some(count) = w.get(key).and_then(Value::as_u64) {
                                    counters.push(format!("{label} {count}"));
                                }
                            }
                            for (key, label) in [("live_kv_cache_usage_pct", "KV cache"), ("live_prefix_cache_hit_pct", "Prefix hits")] {
                                if let Some(percent) = crate::theme::measured_rate(w.get(key)).filter(|v| *v <= 100.0) {
                                    counters.push(format!("{label} {percent:.1}%"));
                                }
                            }
                            if !counters.is_empty() {
                                ui.label(RichText::new(counters.join(" · ")).color(TEXT_MUTED).size(12.0));
                            }
                        });
                    ui.add_space(3.0);
                }

                let stop_remote_flight =
                    self.backend.is_path_in_flight("/v1/rustmesh/peers/stop");
                for rp in remote_serving_peers {
                    let model_list = rp.warm_models.join(", ");
                    Frame::new()
                        .fill(BG_SURFACE)
                        .stroke(Stroke::new(1.0_f32, BRAND_COPPER))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(9, 5))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                badge(ui, "REMOTE SERVING", STATE_OK);
                                badge(ui, &format!("NODE: {}", rp.display_name), TEXT_MUTED);
                                ui.label(
                                    RichText::new(model_list)
                                        .color(TEXT_PRIMARY)
                                        .strong()
                                        .size(12.0),
                                );
                                if let Some(ref ep) = rp.openai_endpoint {
                                    ui.label(
                                        RichText::new(ep)
                                            .monospace()
                                            .color(TEXT_DIM)
                                            .size(11.0),
                                    );
                                }
                                if ui
                                    .add_enabled(
                                        snap.online && !stop_remote_flight,
                                        danger_button("Stop Remote").small(),
                                    )
                                    .on_hover_text(format!(
                                        "Stop the remotely served model on '{}'",
                                        rp.display_name
                                    ))
                                    .clicked()
                                {
                                    self.backend.dispatch(StudioAction::PostJson {
                                        label: format!("Stop Remote ({})", rp.display_name),
                                        path: "/v1/rustmesh/peers/stop".into(),
                                        body: json!({ "node_id": rp.node_id }),
                                        headers: vec![],
                                    });
                                }
                            });
                        });
                    ui.add_space(3.0);
                }
            }

            // ================================================================
            // SAVED KV SESSIONS & CLUSTER HOT-SWAP CACHE (Real-Time WS Pushed)
            // ================================================================
            let kv_sessions_arr: Vec<&Value> = snap
                .kv_sessions
                .get("sessions")
                .and_then(Value::as_array)
                .map(|a| a.iter().collect())
                .unwrap_or_default();
            let kv_session_count = snap
                .kv_sessions
                .get("session_count")
                .and_then(Value::as_u64)
                .unwrap_or(kv_sessions_arr.len() as u64);
            let kv_total_comp_mib = snap
                .kv_sessions
                .get("total_compressed_mib")
                .and_then(Value::as_f64);
            let kv_agg_ratio = snap
                .kv_sessions
                .get("aggregate_compression_ratio_x")
                .and_then(Value::as_f64);
            let sticky_hits = snap
                .sticky_kv
                .get("total_hits")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let sticky_misses = snap
                .sticky_kv
                .get("total_misses")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let sticky_total = sticky_hits.saturating_add(sticky_misses);
            let sticky_ratio_pct = snap
                .sticky_kv
                .get("hit_ratio")
                .and_then(Value::as_f64)
                .map(|r| (r * 100.0).clamp(0.0, 100.0));
            let sticky_tokens_saved = snap
                .sticky_kv
                .get("total_prompt_tokens_saved")
                .and_then(Value::as_u64)
                .unwrap_or(0);

            let has_ready_kv_worker = managed_workers.iter().any(|w| {
                let eng = w.get("engine").and_then(Value::as_str).unwrap_or("");
                matches!(eng, "llama_server" | "llama_server_rpc")
                    && w.get("ready").and_then(Value::as_bool) == Some(true)
            });

            if !kv_sessions_arr.is_empty() || has_ready_kv_worker || sticky_total > 0 {
                ui.add_space(10.0);
                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Saved KV Sessions & Hot-Swap Cache")
                                    .color(TEXT_PRIMARY)
                                    .size(12.5)
                                    .strong(),
                            );
                            badge(
                                ui,
                                &format!("{kv_session_count} SAVED"),
                                if kv_session_count > 0 { STATE_OK } else { TEXT_MUTED },
                            );
                            if kv_session_count > 0 {
                                if let (Some(comp_mib), Some(ratio)) = (kv_total_comp_mib, kv_agg_ratio) {
                                    badge(
                                        ui,
                                        &format!("{comp_mib:.2} MiB · {ratio:.2}x"),
                                        TEXT_MUTED,
                                    );
                                }
                            }
                            if sticky_total > 0 {
                                if let Some(pct) = sticky_ratio_pct {
                                    badge(
                                        ui,
                                        &format!("STICKY KV {pct:.1}% · {sticky_tokens_saved} TOK SAVED"),
                                        BRAND_AMBER,
                                    );
                                }
                            }
                        });
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Snapshot ID:")
                                    .color(TEXT_DIM)
                                    .size(11.5),
                            );
                            ui.add(
                                egui::TextEdit::singleline(&mut self.kv_session_name_draft)
                                    .desired_width(250.0)
                                    .hint_text("Optional custom name for Save KV (blank = autoswap)"),
                            );
                            ui.label(
                                RichText::new("Auto-saved before cluster hot-swap eviction; sub-40 ms NVMe cold resume.")
                                    .color(TEXT_DIM)
                                    .size(11.0),
                            );
                        });
                        ui.add_space(6.0);

                        if kv_sessions_arr.is_empty() {
                            ui.label(
                                RichText::new(
                                    "No persisted NVMe KV sessions yet. Click Save KV on a ready worker or switch models via Hot-Swap to preserve prompt cache.",
                                )
                                .color(TEXT_DIM)
                                .size(11.5),
                            );
                        } else {
                            let kv_restore_flight =
                                self.backend.is_path_in_flight("/v1/rustmesh/kv-sessions/restore");
                            let kv_hotswap_flight =
                                self.backend.is_path_in_flight("/v1/rustmesh/models/hot-swap");
                            let kv_delete_flight =
                                self.backend.is_path_in_flight("/v1/rustmesh/kv-sessions/delete");

                            for sess in kv_sessions_arr {
                                let sid = sess
                                    .get("session_id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("session");
                                let model_name = sess
                                    .get("model")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                let slot_id = sess
                                    .get("slot_id")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0);
                                let tokens = sess
                                    .get("tokens_saved")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0);
                                let comp_mib = sess
                                    .get("compressed_bytes")
                                    .and_then(Value::as_u64)
                                    .map(|b| b as f64 / 1_048_576.0)
                                    .unwrap_or(0.0);
                                let ratio_x = sess
                                    .get("compression_ratio_x")
                                    .and_then(Value::as_f64)
                                    .unwrap_or(1.0);
                                let save_ms = sess
                                    .get("save_ms")
                                    .and_then(Value::as_f64);
                                let resume_ms = sess
                                    .get("last_cold_resume_ms")
                                    .and_then(Value::as_f64);

                                let matching_worker_id = managed_workers.iter().find_map(|w| {
                                    let eng = w.get("engine").and_then(Value::as_str).unwrap_or("");
                                    let ready = w.get("ready").and_then(Value::as_bool) == Some(true);
                                    let alias = w
                                        .get("served_model_alias")
                                        .and_then(Value::as_str)
                                        .unwrap_or("");
                                    if ready
                                        && matches!(eng, "llama_server" | "llama_server_rpc")
                                        && !model_name.is_empty()
                                        && alias.eq_ignore_ascii_case(model_name)
                                    {
                                        w.get("worker_id").and_then(Value::as_str)
                                    } else {
                                        None
                                    }
                                });

                                Frame::new()
                                    .fill(BG_CANVAS)
                                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(10, 7))
                                    .show(ui, |ui| {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(
                                                RichText::new(sid)
                                                    .monospace()
                                                    .strong()
                                                    .color(TEXT_PRIMARY)
                                                    .size(12.0),
                                            );
                                            if !model_name.is_empty() {
                                                badge(ui, model_name, BRAND_COPPER);
                                            }
                                            let mut meta_bits = vec![
                                                format!("{tokens} tok"),
                                                format!("{comp_mib:.2} MiB ({ratio_x:.2}x)"),
                                            ];
                                            if let Some(ms) = save_ms {
                                                meta_bits.push(format!("saved {ms:.1} ms"));
                                            }
                                            ui.label(
                                                RichText::new(meta_bits.join(" · "))
                                                    .color(TEXT_MUTED)
                                                    .size(11.5),
                                            );
                                            if let Some(rms) = resume_ms {
                                                badge(ui, &format!("RESUMED {rms:.1} ms"), STATE_OK);
                                            }

                                            if has_ready_kv_worker
                                                && ui
                                                    .add_enabled(
                                                        snap.online && !kv_restore_flight,
                                                        secondary_button("Cold Resume").small(),
                                                    )
                                                    .on_hover_text(
                                                        "Decompress and restore this KV checkpoint directly into the running worker's slot.",
                                                    )
                                                    .clicked()
                                            {
                                                let mut body = json!({
                                                    "session_id": sid,
                                                    "slot_id": slot_id,
                                                });
                                                if let Some(wid) = matching_worker_id {
                                                    body["worker_id"] = json!(wid);
                                                }
                                                self.backend.dispatch(StudioAction::PostJson {
                                                    label: format!("Cold Resume ({sid})"),
                                                    path: "/v1/rustmesh/kv-sessions/restore".into(),
                                                    body,
                                                    headers: vec![],
                                                });
                                            }

                                            if !model_name.is_empty()
                                                && ui
                                                    .add_enabled(
                                                        snap.online && !kv_hotswap_flight,
                                                        primary_button("Hot-Swap & Resume").small(),
                                                    )
                                                    .on_hover_text(
                                                        "Save any idle local worker's KV cache, swap in this session's model, and cold-resume this KV checkpoint.",
                                                    )
                                                    .clicked()
                                            {
                                                self.backend.dispatch(StudioAction::PostJson {
                                                    label: format!("Hot-Swap & Resume ({model_name})"),
                                                    path: "/v1/rustmesh/models/hot-swap".into(),
                                                    body: json!({
                                                        "model": model_name,
                                                        "session_id": sid,
                                                    }),
                                                    headers: vec![],
                                                });
                                            }

                                            if ui
                                                .add_enabled(
                                                    snap.online && !kv_delete_flight,
                                                    danger_button("Delete").small(),
                                                )
                                                .on_hover_text("Delete this compressed NVMe KV snapshot.")
                                                .clicked()
                                            {
                                                self.backend.dispatch(StudioAction::PostJson {
                                                    label: format!("Delete KV Session ({sid})"),
                                                    path: "/v1/rustmesh/kv-sessions/delete".into(),
                                                    body: json!({ "session_id": sid }),
                                                    headers: vec![],
                                                });
                                            }
                                        });
                                    });
                                ui.add_space(4.0);
                            }
                        }
                    });
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn render_target_scope_tile(
    ui: &mut Ui,
    width: f32,
    selected: bool,
    accent: Color32,
    title: &str,
    subtitle: &str,
    pill_text: &str,
    pill_color: Color32,
) -> bool {
    let fill = if selected {
        crate::theme::BG_COPPER_TINT
    } else {
        BG_SURFACE
    };
    let stroke = if selected {
        Stroke::new(1.5_f32, accent)
    } else {
        Stroke::new(1.0_f32, BORDER_SUBTLE)
    };
    let resp = Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            let inner_w = (width - 22.0).max(120.0);
            ui.set_width(inner_w);
            ui.set_max_width(inner_w);
            ui.vertical(|ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(title)
                            .color(if selected { Color32::WHITE } else { TEXT_PRIMARY })
                            .size(14.0)
                            .strong(),
                    );
                    badge(ui, pill_text, pill_color);
                });
                ui.add_space(2.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(subtitle)
                            .color(if selected { TEXT_MUTED } else { TEXT_DIM })
                            .size(12.0),
                    )
                    .wrap(),
                );
            });
        })
        .response
        .interact(egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::selected(
        egui::WidgetType::RadioButton, true, selected, title,
    ));
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp.clicked()
}

fn token_estimate_control(ui: &mut Ui, label: &str, value: &mut Option<u32>) {
    ui.add_space(6.0);
    ui.label(RichText::new(label).color(TEXT_MUTED).size(11.5));
    let mut tokens = value.unwrap_or(0);
    if ui.add(egui::DragValue::new(&mut tokens).range(0..=u32::MAX).speed(128).suffix(" tok"))
        .on_hover_text("Expected length for placement. Zero leaves the length unknown. The setting does not change generation limits.")
        .changed() {
        *value = (tokens > 0).then_some(tokens);
    }
}

pub(crate) fn cpu_payload(plan: &SmartFitExecutionPlan, model: &str, alias: &str) -> Value {
    json!({
        "worker_id": format!("gui-cpu-{}", sanitize_worker_slug(alias)),
        "engine": "llama_server",
        "model": model,
        "served_model_alias": alias,
        "context_tokens": plan.context_tokens,
        "kv_cache_quant": plan.resolved_kv_quant,
        "n_gpu_layers": 0,
        "device": "none",
        "no_mmap": false,
        "parallel_slots": 1,
        "chunked_prefill_tokens": 256,
        "spec_type": "none",
        "skip_spec_micro_gate": true,
        "wan_amortize": false,
        "keep_warm": false,
        "idle_ttl_secs": 180,
        "wait_ready": true,
    })
}

pub(crate) fn native_cpu_payload(plan: &SmartFitExecutionPlan, model: &str, alias: &str) -> Value {
    json!({
        "worker_id": format!("gui-rust-cpu-{}", sanitize_worker_slug(alias)),
        "engine": "rustmesh_native", "model": model, "served_model_alias": alias,
        "context_tokens": plan.context_tokens, "kv_cache_quant": "f32",
        "n_gpu_layers": 0, "device": "none", "parallel_slots": 1,
        "spec_type": "none", "keep_warm": false, "idle_ttl_secs": 180,
        "wait_ready": true,
    })
}

pub(crate) fn cooperative_split_payload(
    plan: &SmartFitExecutionPlan,
    include_all_peers: bool,
    worker_id: &str,
    model: &str,
    alias: &str,
) -> Value {
    let mut body = json!({
        "worker_id": worker_id,
        "engine": "llama_server_rpc",
        "model": model,
        "served_model_alias": alias,
        "context_tokens": plan.context_tokens,
        "kv_cache_quant": plan.resolved_kv_quant,
        "rpc_peers": plan.split_rpc_endpoints,
        "split_policy": if include_all_peers { "include_wan_pool" } else { "auto_traffic_aware" },
        "split_workload": plan.split_workload,
        "parallel_slots": plan.split_workload.as_ref().map(|w| w.parallel_slots),
        "n_gpu_layers": 999,
        "keep_warm": true,
        "wait_ready": true,
    });
    if let Some(obj) = body.as_object_mut() {
        if !plan.rpc_first_tensor_split.is_empty() {
            obj.insert("tensor_split".into(), json!(plan.rpc_first_tensor_split));
        }
        if let Some(ref device) = plan.device_override {
            obj.insert("device".into(), json!(device));
        }
    }
    body
}

fn render_smart_fit_plan_card(
    ui: &mut Ui,
    plan: &SmartFitExecutionPlan,
    local_split: bool,
    compare_open: &mut bool,
) {
    let border_col = if plan.blocking_error.is_some() {
        STATE_WARN
    } else {
        BORDER_STRONG
    };

    Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0_f32, border_col))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(11, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Placement estimate").strong().size(15.0).color(TEXT_PRIMARY));
            if !local_split && plan.resolved_engine_id != "rustmesh_native" {
                ui.label(RichText::new("Preliminary estimate from the file size and context. Architecture and runtime overhead may change the required memory.").color(TEXT_MUTED).size(12.5));
            }
            ui.horizontal_wrapped(|ui| {
                if plan.blocking_error.is_some() {
                    ui.label(RichText::new("No feasible placement").color(STATE_WARN).strong());
                } else {
                    ui.label(RichText::new(&plan.target_summary).color(BRAND_COPPER).strong());
                    ui.label(RichText::new(&plan.engine_badge).color(TEXT_MUTED));
                }
                badge(ui, &format!("{} KV · {} tokens",
                    plan.resolved_kv_quant.to_ascii_uppercase(), plan.context_tokens), TEXT_MUTED);
                if !plan.mode_alternatives.is_empty() {
                    let cmp_lbl = if *compare_open {
                        "Hide comparison"
                    } else {
                        "Compare modes"
                    };
                    if ui.small_button(cmp_lbl).clicked() {
                        *compare_open = !*compare_open;
                    }
                }
            });

            let cpu = plan.device_override.as_deref() == Some("none");
            let ceiling = if cpu { plan.host_ram_safe_ceiling_gib } else { plan.wddm_safe_vram_ceiling_gib };
            // Segmented visual memory budget bar (Weights + KV Cache vs WDDM Safe Ceiling tick + RAM/NVMe tiers)
            if (plan.weights_gib > 0.01 || plan.wddm_safe_vram_ceiling_gib > 0.1)
                && (!cpu || ceiling > 0.0)
            {
                ui.add_space(5.0);
                let vram_weights = (plan.weights_gib
                    - plan.host_ram_spill_gib
                    - plan.nvme_stream_gib)
                    .max(0.0);
                let total_footprint = vram_weights
                    + plan.kv_cache_gib
                    + plan.runtime_reserve_gib
                    + plan.host_ram_spill_gib
                    + plan.nvme_stream_gib;
                let domain = total_footprint
                    .max(ceiling * 1.08)
                    .max(plan.raw_free_vram_gib)
                    .max(1.0);

                let bar_w = ui.available_width().max(160.0);
                let (bar_rect, _) =
                    ui.allocate_exact_size(egui::vec2(bar_w, 13.0), egui::Sense::hover());
                let p = ui.painter_at(bar_rect);
                p.rect_filled(
                    bar_rect,
                    CornerRadius::same(5),
                    BG_CANVAS,
                );

                let mut x_cur = bar_rect.left();
                let segs = [
                    (vram_weights, BRAND_COPPER),
                    (plan.kv_cache_gib, STATE_OK),
                    (plan.runtime_reserve_gib, BRAND_AMBER),
                    (plan.host_ram_spill_gib, TEXT_MUTED),
                    (plan.nvme_stream_gib, STATE_WARN),
                ];
                for (gib, col) in segs {
                    if gib > 0.01 {
                        let w = ((gib / domain) as f32 * bar_w)
                            .min((bar_rect.right() - x_cur).max(0.0));
                        if w > 0.5 {
                            p.rect_filled(
                                Rect::from_min_size(
                                    Pos2::new(x_cur, bar_rect.top()),
                                    egui::vec2(w, bar_rect.height()),
                                ),
                                CornerRadius::same(3),
                                col,
                            );
                            x_cur += w;
                        }
                    }
                }

                if ceiling > 0.05 {
                    let tick_x = bar_rect.left()
                        + ((ceiling / domain) as f32 * bar_w)
                            .clamp(2.0, bar_w - 2.0);
                    p.line_segment(
                        [
                            Pos2::new(tick_x, bar_rect.top() - 1.0),
                            Pos2::new(tick_x, bar_rect.bottom() + 1.0),
                        ],
                        Stroke::new(2.0_f32, BRAND_AMBER),
                    );
                }

                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(if plan.resolved_engine_id == "rustmesh_native" {
                            format!("Resident RAM {vram_weights:.2} GiB")
                        } else { format!("{} weights {vram_weights:.2} GiB", if cpu { "RAM" } else { "VRAM" }) })
                            .color(BRAND_COPPER)
                            .size(10.5)
                            .strong(),
                    );
                    if plan.resolved_engine_id != "rustmesh_native" {
                        ui.label(
                            RichText::new(format!(
                                "·  KV and state ({}): {:.2} GiB",
                                crate::theme::humanize_display_token(plan.resolved_kv_quant), plan.kv_cache_gib
                            ))
                            .color(STATE_OK)
                            .size(10.5)
                            .strong(),
                        );
                    }
                    if plan.runtime_reserve_gib > 0.01 {
                        ui.label(
                            RichText::new(format!(
                                "·  Runtime reserve: {:.2} GiB",
                                plan.runtime_reserve_gib
                            ))
                            .color(BRAND_AMBER)
                            .size(10.5),
                        );
                    }
                    ui.label(
                        RichText::new(format!(
                            "·  {} Ceiling: {:.2} GiB",
                            plan.safe_vram_guard_label, ceiling
                        ))
                        .color(BRAND_AMBER)
                        .size(10.5)
                        .strong(),
                    );
                    if plan.host_ram_spill_gib > 0.01 {
                        ui.label(
                            RichText::new(format!(
                                "·  Host RAM Tier: {:.2} GiB",
                                plan.host_ram_spill_gib
                            ))
                            .color(TEXT_MUTED)
                            .size(10.5)
                            .strong(),
                        );
                    }
                    if plan.nvme_stream_gib > 0.01 {
                        ui.label(
                            RichText::new(format!(
                                "·  NVMe Stream Tier: {:.2} GiB",
                                plan.nvme_stream_gib
                            ))
                            .color(STATE_WARN)
                            .size(10.5)
                            .strong(),
                        );
                    }
                });
            }

            if let Some(ref wan_note) = plan.wan_amortization_note {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    badge(ui, "WAN SPLIT", BRAND_COPPER);
                    ui.label(
                        RichText::new(wan_note)
                            .color(TEXT_MUTED)
                            .size(11.0),
                    );
                });
                if !plan.node_score_summary.is_empty() {
                    let scores_line = plan
                        .node_score_summary
                        .iter()
                        .map(|(name, score, is_wan)| {
                            if *is_wan {
                                format!("{name} [WAN] {score:.1}")
                            } else {
                                format!("{name} {score:.1}")
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" · ");
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("Discovery scores: {scores_line}"))
                                .color(TEXT_DIM)
                                .size(10.5),
                        )
                        .wrap(),
                    );
                }
            }

            ui.add_space(3.0);
            ui.add(
                egui::Label::new(
                    RichText::new(format!("Why: {}", plan.why_chosen))
                        .color(TEXT_MUTED)
                        .size(11.5),
                )
                .wrap(),
            );

            if let Some(ref block_err) = plan.blocking_error {
                ui.add_space(3.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("Action Needed: {block_err}"))
                            .color(STATE_WARN)
                            .strong()
                            .size(11.5),
                    )
                    .wrap(),
                );
            }

            if *compare_open && !plan.mode_alternatives.is_empty() {
                ui.add_space(5.0);
                ui.separator();
                ui.add_space(3.0);
                for alt in &plan.mode_alternatives {
                    ui.horizontal_wrapped(|ui| {
                        let (st_lbl, st_col) = if alt.selected {
                            ("SELECTED", STATE_OK)
                        } else if alt.accepted {
                            ("ELIGIBLE", TEXT_MUTED)
                        } else {
                            ("REJECTED", STATE_ERR)
                        };
                        badge(ui, st_lbl, st_col);
                        ui.label(
                            RichText::new(alt.label)
                                .color(TEXT_PRIMARY)
                                .strong()
                                .size(11.0),
                        );
                        ui.label(RichText::new(&alt.reason).color(TEXT_DIM).size(11.0));
                    });
                }
            }
        });
}

pub(crate) fn resolve_matched_mmproj_for_model(
    model_path: &str,
    snap: &ClusterLiveSnapshot,
) -> Option<String> {
    let trimmed = model_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let available: Vec<String> = snap
        .fleet_models
        .get("models")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|m| {
                    m.get("full_path")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .or_else(|| m.get("file_name").and_then(Value::as_str))
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_default();
    rustmesh_core::auto_match_vision_mmproj(trimmed, &available)
}

pub(crate) fn apply_vision_mode_to_spawn_payload(
    body: &mut Value,
    vision_mode: &str,
    matched_mmproj: Option<&str>,
) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let Some(mmproj) = matched_mmproj.map(str::trim).filter(|s| !s.is_empty()) else {
        return;
    };
    match rustmesh_core::VisionLifecycleMode::from_str_lossy(vision_mode) {
        rustmesh_core::VisionLifecycleMode::CpuOffload => {
            obj.insert("mmproj_path".into(), json!(mmproj));
            obj.insert("no_mmproj_offload".into(), json!(true));
        }
        rustmesh_core::VisionLifecycleMode::PinnedGpu => {
            obj.insert("mmproj_path".into(), json!(mmproj));
            obj.insert("no_mmproj_offload".into(), json!(false));
        }
        rustmesh_core::VisionLifecycleMode::OnDemandZeroVram
        | rustmesh_core::VisionLifecycleMode::Disabled => {}
    }
}

fn sanitize_worker_slug(raw: &str) -> String {
    let mut out = String::with_capacity(28);
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if matches!(ch, '-' | '_' | '.') && !out.ends_with('-') {
            out.push('-');
        }
        if out.len() >= 24 {
            break;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "local-model".to_string()
    } else {
        trimmed.to_string()
    }
}
