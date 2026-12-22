//! Real-time Cluster Model Sync, Watched Folder Controls, and Hub/Peer Model Deletion (`views_hardware_sync.rs`).

use std::time::{Duration, Instant};

use egui::{Frame, Margin, RichText, Stroke, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::theme::{
    badge, danger_button, glass_card, section_title, BORDER_SUBTLE, BRAND_COPPER,
    STATE_ERR, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::RustMeshStudioApp;

impl RustMeshStudioApp {
    /// Clears local Studio selection slots if they refer to a model file that was just deleted.
    pub(crate) fn clear_selected_model_if_matches(&mut self, file_name: &str, full_path: &str) {
        let fname_clean = rustmesh_core::cross_os_file_name(file_name.trim());
        let fpath_clean = full_path.trim();
        let matches_slot = |slot: &str| -> bool {
            let s = slot.trim();
            if s.is_empty() {
                return false;
            }
            let slot_leaf = rustmesh_core::cross_os_file_name(s);
            if cfg!(target_os = "windows") {
                s.eq_ignore_ascii_case(fname_clean)
                    || s.eq_ignore_ascii_case(fpath_clean)
                    || slot_leaf.eq_ignore_ascii_case(fname_clean)
            } else {
                s == fname_clean || s == fpath_clean || slot_leaf == fname_clean
            }
        };
        if matches_slot(&self.local_load_model_path) {
            self.local_load_model_path.clear();
            self.local_load_cached_stat = None;
        }
        if matches_slot(&self.remote_peer_model_path) {
            self.remote_peer_model_path.clear();
        }
        if matches_slot(&self.local_load_draft_path) {
            self.local_load_draft_path.clear();
        }
        if matches_slot(&self.local_load_cvec_path) {
            self.local_load_cvec_path.clear();
            self.local_load_cvec_scale = 1.0;
        }
    }

    pub(crate) fn render_cluster_model_sync_card(
        &mut self,
        ui: &mut Ui,
        snap: &ClusterLiveSnapshot,
    ) {
        glass_card(ui, |ui| {
            let hub_count = snap
                .fleet_models
                .get("hub_model_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let primary_count = snap
                .fleet_models
                .get("primary_model_count")
                .and_then(Value::as_u64)
                .unwrap_or(hub_count);
            let sidecar_count = snap
                .fleet_models
                .get("sidecar_model_count")
                .and_then(Value::as_u64)
                .unwrap_or_else(|| hub_count.saturating_sub(primary_count));
            let orphan_peer_count = snap
                .fleet_models
                .get("peer_orphan_shard_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let peer_count = snap
                .fleet_models
                .get("peer_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let active_cnt = snap
                .fleet_models
                .get("active_sync_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let registered_dirs: Vec<String> = snap
                .fleet_models
                .get("registered_dirs")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();

            section_title(
                ui,
                "Model library",
                "Manage watched folders and encrypted model copies across your devices.",
            );

            if !snap.online || snap.fleet_models.get("primary_model_count").and_then(Value::as_u64).is_none() {
                ui.label(RichText::new("Model inventory unavailable. Connect to the hub to browse watched folders and model copies.").color(TEXT_MUTED));
                ui.add_enabled(false, egui::Button::new("Add model folder…"));
                return;
            }

            ui.horizontal_wrapped(|ui| {
                let meta = if sidecar_count > 0 {
                    format!("{primary_count} models   ·   {sidecar_count} auxiliary")
                } else {
                    format!("{primary_count} models")
                };
                ui.label(RichText::new(meta).color(TEXT_MUTED).size(12.0));
                if active_cnt > 0 {
                    badge(ui, "Syncing", BRAND_COPPER);
                }
                ui.add_space(8.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.model_sync_filter)
                        .hint_text("Filter models…")
                        .desired_width(210.0),
                );
                if !self.model_sync_filter.is_empty() && ui.small_button("Clear").clicked() {
                    self.model_sync_filter.clear();
                }
                if ui
                    .add_enabled(snap.online, egui::Button::new("+ Add folder").small())
                    .on_hover_text(
                        "Watch an additional local or NAS models folder and discover models in real time",
                    )
                    .clicked()
                {
                    let sd = self.daemon_cfg.shard_dir.clone();
                    self.model_picker.open_browser(
                        crate::model_picker::PickerTarget::RegisterHubModelFolder,
                        &sd,
                        &sd,
                        snap,
                    );
                }
                if peer_count > 0 && orphan_peer_count > 0
                    && ui
                        .add_enabled(
                            snap.online,
                            egui::Button::new(format!("Clean unused ({orphan_peer_count})")).small(),
                        )
                        .on_hover_text(
                            "Removes cached shards on remote peers that are no longer in any watched folder",
                        )
                        .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Prune Unused Peer Model Caches".into(),
                        path: "/v1/rustmesh/models/delete".into(),
                        body: json!({ "scope": "prune_peer_orphans" }),
                        headers: vec![],
                    });
                }
                ui.add_space(4.0);
                let mut auto_toggle = self.op_auto_sync_fit_models;
                if ui
                    .add_enabled(
                        snap.online
                            && snap
                                .fleet_models
                                .get("auto_sync_fit_models")
                                .and_then(Value::as_bool)
                                .is_some(),
                        egui::Checkbox::new(&mut auto_toggle, "Auto-sync idle"),
                    )
                    .on_hover_text("Copy eligible models to idle peers automatically over encrypted QUIC")
                    .changed()
                {
                    self.op_auto_sync_fit_models = auto_toggle;
                    self.auto_sync_saving_until = Some(Instant::now() + Duration::from_secs(2));
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Toggle Auto-Sync".into(),
                        path: "/v1/rustmesh/models/sync/policy".into(),
                        body: json!({ "auto_sync_fit_models": auto_toggle }),
                        headers: vec![],
                    });
                }
            });

            // Quiet single-line watched folder strip (no chunky nested boxes)
            if !registered_dirs.is_empty() {
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Watched").color(TEXT_DIM).size(11.0));
                    for (idx, dir) in registered_dirs.iter().enumerate() {
                        if idx > 0 {
                            ui.label(RichText::new("·").color(BORDER_SUBTLE).size(11.0));
                        }
                        ui.label(
                            RichText::new(dir)
                                .color(TEXT_MUTED)
                                .monospace()
                                .size(11.0),
                        );
                        if ui
                            .add_enabled(
                                snap.online,
                                egui::Button::new(RichText::new("×").color(TEXT_DIM).size(11.0))
                                    .fill(egui::Color32::TRANSPARENT)
                                    .stroke(Stroke::NONE),
                            )
                            .on_hover_text(format!(
                                "Stop watching '{dir}' (does not delete files on disk)"
                            ))
                            .clicked()
                        {
                            self.backend.dispatch(StudioAction::PostJson {
                                label: format!("Unwatch Folder ({dir})"),
                                path: "/v1/rustmesh/models/unregister-dir".into(),
                                body: json!({ "dir": dir }),
                                headers: vec![],
                            });
                        }
                    }
                });
            }

            // Active & recent transfers
            let active_jobs = snap
                .fleet_models
                .get("active_sync_jobs")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let recent_jobs = snap
                .fleet_models
                .get("recent_sync_jobs")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();

            if !active_jobs.is_empty() {
                ui.add_space(6.0);
                for job in &active_jobs {
                    let mf = job.get("model_file").and_then(Value::as_str).unwrap_or("model");
                    let peer = job.get("peer_name").and_then(Value::as_str).unwrap_or("peer");
                    let msg = job.get("message").and_then(Value::as_str).unwrap_or("Streaming…");
                    ui.horizontal_wrapped(|ui| {
                        badge(ui, "Streaming", BRAND_COPPER);
                        ui.label(RichText::new(mf).strong().color(TEXT_PRIMARY).size(12.0));
                        ui.label(RichText::new(format!("→ {peer}  ·  {msg}")).color(TEXT_MUTED).size(11.5));
                    });
                }
            }

            if !recent_jobs.is_empty() {
                ui.add_space(4.0);
                for job in recent_jobs.iter().take(3) {
                    let mf = job.get("model_file").and_then(Value::as_str).unwrap_or("model");
                    let peer = job.get("peer_name").and_then(Value::as_str).unwrap_or("peer");
                    let st = job.get("status").and_then(Value::as_str).unwrap_or("unavailable");
                    let mb_s = job.get("speed_mb_s").and_then(Value::as_f64);
                    let col = match st { "failed" => STATE_ERR, "already_cached" | "completed" => STATE_OK, _ => TEXT_MUTED };
                    let lbl = match st {
                        "already_cached" => "Cached",
                        "completed" => "Synced",
                        "failed" => "Failed",
                        _ => "Status unavailable",
                    };
                    ui.horizontal_wrapped(|ui| {
                        badge(ui, lbl, col);
                        ui.label(RichText::new(mf).color(TEXT_PRIMARY).size(11.5));
                        ui.label(
                            RichText::new(mb_s.map_or_else(|| format!("to {peer}"), |speed| format!("to {peer} · {speed:.1} MB/s")))
                                .color(TEXT_DIM)
                                .size(11.0),
                        );
                    });
                }
            }

            ui.add_space(10.0);
            let models = snap
                .fleet_models
                .get("models")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let filter_low = self.model_sync_filter.trim().to_ascii_lowercase();
            let show_sidecars = matches!(filter_low.as_str(), "sidecar" | "sidecars" | "all");
            let filtered: Vec<&Value> = models
                .iter()
                .filter(|m| {
                    let fname = m.get("file_name").and_then(Value::as_str).unwrap_or("");
                    let src_lbl = m.get("source_label").and_then(Value::as_str).unwrap_or("");
                    let role = m
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or_else(|| rustmesh_core::classify_gguf_model_role(fname));
                    if filter_low.is_empty() {
                        role == "primary"
                    } else if show_sidecars {
                        if filter_low == "all" {
                            true
                        } else {
                            role != "primary"
                        }
                    } else {
                        fname.to_ascii_lowercase().contains(&filter_low)
                            || src_lbl.to_ascii_lowercase().contains(&filter_low)
                    }
                })
                .collect();

            if filtered.is_empty() {
                ui.label(
                    RichText::new(if models.is_empty() {
                        "No model files found in watched folders. Add a model folder to begin."
                    } else {
                        "No models match this filter. Search for sidecar or all to include auxiliary files."
                    })
                    .color(TEXT_MUTED)
                    .size(12.0),
                );
            } else {
                // Clean hairline architectural table - zero nested boxes, zero pill clutter, max 2 actions per row
                let default_cap = 10usize;
                let show_all_now = !filter_low.is_empty() || self.model_sync_show_all;
                let visible_count = if show_all_now {
                    filtered.len()
                } else {
                    filtered.len().min(default_cap)
                };
                for (row_idx, m) in filtered.iter().take(visible_count).enumerate() {
                    if row_idx > 0 {
                        let sep_y = ui.cursor().top();
                        let min_x = ui.min_rect().left();
                        let max_x = min_x + ui.available_width();
                        ui.painter().line_segment(
                            [egui::pos2(min_x, sep_y), egui::pos2(max_x, sep_y)],
                            Stroke::new(1.0_f32, BORDER_SUBTLE),
                        );
                    }
                    let fname = m.get("file_name").and_then(Value::as_str).unwrap_or("model.gguf");
                    let role = m
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or_else(|| rustmesh_core::classify_gguf_model_role(fname));
                    let full_path = m
                        .get("full_path")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(fname);
                    let source_label = m.get("source_label").and_then(Value::as_str).unwrap_or("");
                    let size_gb = m.get("size_gb").and_then(Value::as_f64);
                    let fit_missing = m.get("fit_missing_peers").and_then(Value::as_u64).unwrap_or(0);
                    let synced_peers = m.get("synced_peers").and_then(Value::as_u64).unwrap_or(0);
                    let peer_states = m
                        .get("peer_states")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();

                    let sync_label_inputs: Vec<(String, String, String)> = peer_states
                        .iter()
                        .map(|ps| {
                            let nid = ps.get("node_id").and_then(Value::as_str).unwrap_or("");
                            let base_disp = ps
                                .get("display_name")
                                .and_then(Value::as_str)
                                .unwrap_or(nid)
                                .to_string();
                            let gpu_hint = snap
                                .peers
                                .get("peers")
                                .and_then(Value::as_array)
                                .and_then(|arr| {
                                    arr.iter().find(|p| {
                                        p.pointer("/node/node_id")
                                            .and_then(Value::as_str)
                                            == Some(nid)
                                    })
                                })
                                .and_then(|p| {
                                    p.pointer("/node/gpu_model")
                                        .and_then(Value::as_str)
                                })
                                .unwrap_or("")
                                .to_string();
                            (nid.to_string(), base_disp, gpu_hint)
                        })
                        .collect();
                    let sync_labels = crate::theme::disambiguate_peer_labels(&sync_label_inputs);

                    let is_confirming = self
                        .pending_delete_model
                        .as_deref()
                        .is_some_and(|p| {
                            p == full_path
                                || (!p.contains('/') && !p.contains('\\') && p == fname)
                        });

                    Frame::new()
                        .fill(egui::Color32::TRANSPARENT)
                        .inner_margin(Margin::symmetric(2, 9))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                // Left: Model identity + clean tabular size + quiet peer replication dots
                                ui.vertical(|ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new(fname)
                                                .strong()
                                                .color(TEXT_PRIMARY)
                                                .size(13.0),
                                        )
                                        .on_hover_text(full_path);
                                        if role == "draft_sidecar" {
                                            ui.label(
                                                RichText::new("Draft")
                                                    .color(BRAND_COPPER)
                                                    .size(11.0),
                                            );
                                        } else if role != "primary" {
                                            ui.label(
                                                RichText::new("Auxiliary")
                                                    .color(TEXT_DIM)
                                                    .size(11.0),
                                            );
                                        }
                                    });
                                    ui.horizontal_wrapped(|ui| {
                                        let size_txt = size_gb
                                            .map(|size| format!("{size:.2} GB"))
                                            .unwrap_or_else(|| "--".to_string());
                                        ui.label(
                                            RichText::new(size_txt)
                                                .color(TEXT_MUTED)
                                                .monospace()
                                                .size(11.0),
                                        );
                                        if !source_label.is_empty() {
                                            ui.label(
                                                RichText::new(format!("·  {source_label}"))
                                                    .color(TEXT_DIM)
                                                    .size(11.0),
                                            )
                                            .on_hover_text(full_path);
                                        }
                                        for (ps_idx, ps) in peer_states.iter().enumerate() {
                                            let p_disp = sync_labels
                                                .get(ps_idx)
                                                .cloned()
                                                .unwrap_or_default();
                                            let st = ps.get("status").and_then(Value::as_str).unwrap_or("missing_fit");
                                            match st {
                                                "synced" => badge(ui, &format!("{p_disp} synced"), STATE_OK),
                                                "syncing" => badge(ui, &format!("{p_disp} syncing"), BRAND_COPPER),
                                                "disk_low" => badge(ui, &format!("{p_disp} disk low"), STATE_WARN),
                                                "split_only" => {
                                                    ui.label(
                                                        RichText::new(format!("·  {p_disp} split"))
                                                            .color(TEXT_DIM)
                                                            .size(11.0),
                                                    );
                                                }
                                                _ => {}
                                            }
                                        }
                                    });
                                });

                                // Right: Max 2 sleek architectural controls (Load + Overflow menu ···)
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if is_confirming {
                                        if ui.small_button("Cancel").clicked() {
                                            self.pending_delete_model = None;
                                        }
                                        if synced_peers > 0
                                            && ui
                                                .add_enabled(snap.online, danger_button("Delete all").small())
                                                .on_hover_text(format!(
                                                    "Delete '{fname}' from Hub disk and all cached peer copies"
                                                ))
                                                .clicked()
                                        {
                                            self.pending_delete_model = None;
                                            self.clear_selected_model_if_matches(fname, full_path);
                                            self.backend.dispatch(StudioAction::PostJson {
                                                label: format!("Delete {fname} Across Cluster"),
                                                path: "/v1/rustmesh/models/delete".into(),
                                                body: json!({
                                                    "file_name": fname,
                                                    "full_path": full_path,
                                                    "scope": "all",
                                                }),
                                                headers: vec![],
                                            });
                                        }
                                        if ui
                                            .add_enabled(snap.online, danger_button("Delete Hub").small())
                                            .on_hover_text(format!("Permanently delete '{full_path}' from Hub disk"))
                                            .clicked()
                                        {
                                            self.pending_delete_model = None;
                                            self.clear_selected_model_if_matches(fname, full_path);
                                            self.backend.dispatch(StudioAction::PostJson {
                                                label: format!("Delete {fname} on Hub"),
                                                path: "/v1/rustmesh/models/delete".into(),
                                                body: json!({
                                                    "file_name": fname,
                                                    "full_path": full_path,
                                                    "scope": "hub",
                                                }),
                                                headers: vec![],
                                            });
                                        }
                                    } else {
                                        ui.push_id(("model_row_menu", row_idx, full_path), |ui| {
                                            ui.menu_button("···", |ui| {
                                                ui.set_min_width(190.0);
                                                if role == "primary" {
                                                    if ui.button("Review placement").clicked() {
                                                        self.local_load_model_path = full_path.to_string();
                                                        self.local_load_cached_stat = None;
                                                        self.load_target_scope =
                                                            crate::LoadTargetScope::LocalHubOnly;
                                                        self.open_page(
                                                            crate::NavTab::HardwareAndBench,
                                                            crate::Page::Load,
                                                        );
                                                        self.backend.show_toast(&format!(
                                                            "Staged '{fname}' for placement review"
                                                        ));
                                                        ui.close_menu();
                                                    }
                                                    ui.separator();
                                                }
                                                for (ps_idx, ps) in peer_states.iter().enumerate() {
                                                    let nid = ps.get("node_id").and_then(Value::as_str).unwrap_or("");
                                                    let p_disp = sync_labels
                                                        .get(ps_idx)
                                                        .cloned()
                                                        .unwrap_or_else(|| nid.to_string());
                                                    let st = ps.get("status").and_then(Value::as_str).unwrap_or("missing_fit");
                                                    if st == "synced" {
                                                        if ui.add_enabled(snap.online, egui::Button::new(format!("Remove copy from {p_disp}"))).clicked() {
                                                            self.backend.dispatch(StudioAction::PostJson {
                                                                label: format!("Clear {fname} from {p_disp}"),
                                                                path: "/v1/rustmesh/models/delete".into(),
                                                                body: json!({
                                                                    "file_name": fname,
                                                                    "scope": "peer",
                                                                    "node_id": nid,
                                                                }),
                                                                headers: vec![],
                                                            });
                                                            ui.close_menu();
                                                        }
                                                    } else if !matches!(st, "syncing" | "disk_low" | "split_only")
                                                        && ui.add_enabled(snap.online, egui::Button::new(format!("Sync to {p_disp}"))).clicked()
                                                    {
                                                        self.backend.dispatch(StudioAction::PostJson {
                                                            label: format!("Sync {fname} -> {p_disp}"),
                                                            path: "/v1/rustmesh/models/sync".into(),
                                                            body: json!({
                                                                "model_file": fname,
                                                                "node_id": nid
                                                            }),
                                                            headers: vec![],
                                                        });
                                                        ui.close_menu();
                                                    }
                                                }
                                                if fit_missing > 1 && ui.add_enabled(snap.online, egui::Button::new("Sync to all fit peers")).clicked() {
                                                    self.backend.dispatch(StudioAction::PostJson {
                                                        label: format!("Sync {fname}"),
                                                        path: "/v1/rustmesh/models/sync".into(),
                                                        body: json!({
                                                            "model_file": fname,
                                                            "node_id": "all_fit"
                                                        }),
                                                        headers: vec![],
                                                    });
                                                    ui.close_menu();
                                                }
                                                ui.separator();
                                                if ui.add_enabled(snap.online, danger_button("Delete from disk…")).clicked() {
                                                    self.pending_delete_model = Some(full_path.to_string());
                                                    ui.close_menu();
                                                }
                                            });
                                        });
                                        if role == "draft_sidecar" {
                                            if ui.small_button("Use as draft").clicked() {
                                                self.local_load_draft_path = full_path.to_string();
                                                self.backend.show_toast(&format!("Selected draft sidecar '{fname}'"));
                                            }
                                        } else if role == "primary"
                                            && ui
                                                .add_enabled(snap.online, egui::Button::new("Load").small())
                                                .on_hover_text("Load and serve this model on the Primary Hub")
                                                .clicked()
                                        {
                                            self.local_load_model_path = full_path.to_string();
                                            self.local_load_cached_stat = None;
                                            self.open_page(
                                                crate::NavTab::HardwareAndBench,
                                                crate::Page::Load,
                                            );
                                            self.dispatch_local_model_load(snap);
                                        }
                                    }
                                });
                            });
                        });
                }
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if filter_low.is_empty() && filtered.len() > default_cap {
                        let toggle_lbl = if self.model_sync_show_all {
                            format!("Show fewer ({default_cap})")
                        } else {
                            format!("Show all {} models", filtered.len())
                        };
                        if ui.small_button(toggle_lbl).clicked() {
                            self.model_sync_show_all = !self.model_sync_show_all;
                        }
                    }
                    ui.label(
                        RichText::new(format!(
                            "Showing {visible_count} of {} files from the latest inventory.",
                            filtered.len()
                        ))
                        .color(TEXT_DIM)
                        .size(10.5),
                    );
                });
            }
        });
    }
}
