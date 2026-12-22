//! Unified Cross-OS Local Model & Folder Picker for RustMesh Studio.
//!
//! Combines:
//! 1. An instant, 100% cross-OS in-app `egui` Folder & Model Browser modal (with multi-shard GGUF
//!    aggregation, `.ftw` / HuggingFace safetensors bundle recognition, file sizes, quant badges,
//!    and dynamically discovered OS drives/model roots),
//! 2. Non-blocking Native OS File & Folder Dialogs (`os_dialog.rs`: Windows Win32 Explorer,
//!    macOS Finder `osascript`, Linux `zenity`/`kdialog`/`yad`/`qarma`),
//! 3. Cross-OS drag-and-drop file/folder support (`egui::DroppedFile`).

pub mod os_dialog;
pub mod scanner;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use egui::{CornerRadius, Frame, Margin, RichText, ScrollArea, Stroke};

use crate::api::ClusterLiveSnapshot;
use crate::theme::{
    badge, ACCENT_CYAN, ACCENT_VIOLET, BG_COPPER_TINT, BG_ELEVATED, BG_SURFACE, BORDER_HOVER,
    BORDER_SUBTLE, BRAND_AMBER, BRAND_COPPER, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED,
    TEXT_PRIMARY,
};
use os_dialog::{
    detect_user_home_dir, discover_dynamic_os_roots, open_folder_in_os_shell,
    spawn_native_os_dialog, OsDialogMode, OsDialogReceiver,
};
pub use scanner::{
    format_human_bytes, is_loadable_model_path, is_model_bundle_directory,
    scan_directory_for_picker, CompletedPick, PickerEntry, PickerTarget,
};
use scanner::build_breadcrumbs;

type AutoScanResult = (PathBuf, bool, Result<Vec<PickerEntry>, String>);

pub(crate) fn picker_selection_error(target: &PickerTarget, path: &Path) -> Option<&'static str> {
    if path.to_str().is_none() {
        return Some("Choose a path that can be represented in the model request.");
    }
    let Ok(metadata) = path.metadata() else {
        return Some("The selection is unavailable. Choose an existing file or folder.");
    };
    let extension = path.extension().and_then(|ext| ext.to_str());
    match target.dialog_mode() {
        OsDialogMode::Folder if !metadata.is_dir() => Some("Choose an existing folder."),
        OsDialogMode::AnyFile if !metadata.is_file() => Some("Choose an existing file."),
        OsDialogMode::ModelFile
            if matches!(target, PickerTarget::LoadLocalDraftSidecar
                | PickerTarget::LoadLocalControlVector | PickerTarget::AiFixerCustomModel)
                && (!metadata.is_file()
                    || !extension.is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))) =>
        {
            Some("This control requires a GGUF file.")
        }
        OsDialogMode::ModelFile if metadata.is_dir() => {
            (!is_model_bundle_directory(path)).then_some(
                "Choose a supported model bundle containing non-empty model weights.",
            )
        }
        OsDialogMode::ModelFile if !metadata.is_file()
            || !extension.is_some_and(|ext| scanner::SUPPORTED_MODEL_EXTENSIONS
                .iter().any(|supported| ext.eq_ignore_ascii_case(supported))) =>
        {
            Some("Choose a supported model file.")
        }
        OsDialogMode::ModelFile if metadata.len() == 0 => Some("Choose a non-empty model file."),
        _ => None,
    }
}

pub struct ModelPickerState {
    pub open: bool,
    pub target: Option<PickerTarget>,
    pub current_dir: PathBuf,
    pub dir_input: String,
    pub filter_query: String,
    pub show_all_files: bool,
    pub entries: Vec<PickerEntry>,
    pub selected_path: Option<PathBuf>,
    pub last_scan_error: Option<String>,
    pub recent_folders: Vec<String>,
    pub cached_quick_roots: Vec<(String, PathBuf)>,
    ui_ctx: Option<egui::Context>,
    pending_roots_rx: Option<std::sync::mpsc::Receiver<Vec<(String, PathBuf)>>>,
    pending_os_dialog: Option<(PickerTarget, OsDialogReceiver)>,
    last_auto_scan: Option<Instant>,
    pending_auto_scan_rx: Option<std::sync::mpsc::Receiver<AutoScanResult>>,
}

impl Default for ModelPickerState {
    fn default() -> Self {
        let start = detect_user_home_dir().unwrap_or_else(std::env::temp_dir);
        Self {
            open: false,
            target: None,
            dir_input: start.display().to_string(),
            current_dir: start,
            filter_query: String::new(),
            show_all_files: false,
            entries: Vec::new(),
            selected_path: None,
            last_scan_error: None,
            recent_folders: Vec::new(),
            cached_quick_roots: Vec::new(),
            ui_ctx: None,
            pending_roots_rx: None,
            pending_os_dialog: None,
            last_auto_scan: None,
            pending_auto_scan_rx: None,
        }
    }
}

impl ModelPickerState {
    pub fn resolve_best_initial_dir(
        &self,
        current_value: &str,
        hub_shard_dir: &str,
        snap: &ClusterLiveSnapshot,
    ) -> PathBuf {
        let trimmed = current_value.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                return p;
            }
            if let Some(parent) = p.parent().filter(|d| d.is_dir()) {
                return parent.to_path_buf();
            }
        }
        if let Some(recent) = self
            .recent_folders
            .iter()
            .map(PathBuf::from)
            .find(|p| p.is_dir())
        {
            return recent;
        }
        if let Some(reg_arr) = snap
            .fleet_models
            .get("registered_dirs")
            .and_then(serde_json::Value::as_array)
        {
            if let Some(dir) = reg_arr
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(PathBuf::from)
                .find(|p| p.is_dir())
            {
                return dir;
            }
        }
        if !hub_shard_dir.trim().is_empty() {
            let sd = PathBuf::from(hub_shard_dir.trim());
            if sd.is_dir() {
                return sd;
            }
        }
        if let Some((_, first_cached)) = self.cached_quick_roots.first() {
            return first_cached.clone();
        }
        detect_user_home_dir().unwrap_or_else(|| self.current_dir.clone())
    }

    fn spawn_quick_roots_refresh(&mut self, hub_shard_dir: &str, snap: &ClusterLiveSnapshot) {
        let mut extra_dirs = self.recent_folders.clone();
        if let Some(arr) = snap
            .fleet_models
            .get("registered_dirs")
            .and_then(serde_json::Value::as_array)
        {
            for d in arr.iter().filter_map(serde_json::Value::as_str) {
                let exists_already = extra_dirs.iter().any(|x| {
                    if cfg!(target_os = "windows") {
                        x.eq_ignore_ascii_case(d)
                    } else {
                        x == d
                    }
                });
                if !exists_already {
                    extra_dirs.push(d.to_string());
                }
            }
        }
        let hub_sd = hub_shard_dir.to_string();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let roots = discover_dynamic_os_roots(Some(&hub_sd), &extra_dirs);
            let _ = tx.send(roots);
        });
        self.pending_roots_rx = Some(rx);
    }

    /// Opens the built-in cross-OS Studio Folder & Model Browser modal.
    pub fn open_browser(
        &mut self,
        target: PickerTarget,
        current_value: &str,
        hub_shard_dir: &str,
        snap: &ClusterLiveSnapshot,
    ) {
        self.spawn_quick_roots_refresh(hub_shard_dir, snap);
        let start_dir = self.resolve_best_initial_dir(current_value, hub_shard_dir, snap);
        let next_show_all =
            !target.is_model_target() && target.dialog_mode() != OsDialogMode::Folder;
        let folder_only = target.dialog_mode() == OsDialogMode::Folder;
        let reuse_recent_listing = self.current_dir == start_dir
            && self.show_all_files == next_show_all
            && !self.entries.is_empty()
            && self
                .last_auto_scan
                .is_some_and(|t| t.elapsed() < Duration::from_secs(10));
        self.show_all_files = next_show_all;
        self.filter_query.clear();
        self.target = Some(target);
        self.open = true;
        if reuse_recent_listing {
            self.dir_input = start_dir.display().to_string();
            self.last_scan_error = None;
            self.selected_path = if folder_only {
                Some(start_dir.clone())
            } else {
                None
            };
        } else {
            // Debounce / async-scan on modal open so slow NAS or cold disks never stall the UI thread.
            let target_dir = if start_dir.is_file() {
                start_dir
                    .parent()
                    .unwrap_or(&start_dir)
                    .to_path_buf()
            } else {
                start_dir.clone()
            };
            self.current_dir = target_dir.clone();
            self.dir_input = target_dir.display().to_string();
            self.last_scan_error = None;
            self.remember_recent_folder(&target_dir);
            self.selected_path = if folder_only {
                Some(target_dir.clone())
            } else {
                None
            };
            self.last_auto_scan = None;
            self.pending_auto_scan_rx = None;
        }
        let trimmed = current_value.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.exists() {
                self.selected_path = Some(p);
            }
        }
    }

    /// Directly launches the non-blocking Native OS File/Folder Dialog (`Explorer` / `Finder` / `Zenity`/`KDialog`).
    pub fn launch_native_os_dialog(
        &mut self,
        target: PickerTarget,
        current_value: &str,
        hub_shard_dir: &str,
        snap: &ClusterLiveSnapshot,
        ctx: &egui::Context,
    ) {
        let start_dir = self.resolve_best_initial_dir(current_value, hub_shard_dir, snap);
        let mode = target.dialog_mode();
        let title = target.title();
        let rx = spawn_native_os_dialog(mode, title, Some(start_dir), ctx.clone());
        self.pending_os_dialog = Some((target, rx));
    }

    fn spawn_async_dir_scan(&mut self, dir_to_scan: PathBuf) {
        let show_all = self.show_all_files;
        let ctx_opt = self.ui_ctx.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let res = scan_directory_for_picker(&dir_to_scan, show_all);
            let _ = tx.send((dir_to_scan, show_all, res));
            if let Some(c) = ctx_opt {
                c.request_repaint();
            }
        });
        self.pending_auto_scan_rx = Some(rx);
    }

    fn apply_scan_result(
        &mut self,
        scanned_dir: PathBuf,
        scanned_all: bool,
        res: Result<Vec<PickerEntry>, String>,
    ) {
        let folder_only =
            self.target.as_ref().map(PickerTarget::dialog_mode) == Some(OsDialogMode::Folder);
        if scanned_dir == self.current_dir && scanned_all == self.show_all_files {
            match res {
                Ok(items) => {
                    self.entries = items;
                    self.last_scan_error = None;
                    if let Some(ref sel) = self.selected_path {
                        if !folder_only && !sel.exists() {
                            self.selected_path = None;
                        }
                    }
                }
                Err(err) => {
                    self.last_scan_error = Some(err);
                }
            }
        }
        self.last_auto_scan = Some(Instant::now());
    }

    pub fn navigate_to(&mut self, dir: &Path) {
        let target = if dir.is_file() {
            dir.parent().unwrap_or(dir).to_path_buf()
        } else {
            dir.to_path_buf()
        };
        self.current_dir = target.clone();
        self.dir_input = target.display().to_string();
        self.entries.clear();
        self.last_scan_error = None;
        self.last_auto_scan = None;
        self.remember_recent_folder(&target);
        if self.target.as_ref().map(PickerTarget::dialog_mode) == Some(OsDialogMode::Folder) {
            self.selected_path = Some(target.clone());
        } else {
            self.selected_path = None;
        }
        self.spawn_async_dir_scan(target);
    }

    #[cfg(test)]
    pub fn flush_pending_scan_for_test(&mut self) {
        if let Some(rx) = self.pending_auto_scan_rx.take() {
            if let Ok((scanned_dir, scanned_all, res)) = rx.recv_timeout(Duration::from_secs(5)) {
                self.apply_scan_result(scanned_dir, scanned_all, res);
            }
        }
    }

    fn remember_recent_folder(&mut self, dir: &Path) {
        if !dir.is_dir() {
            return;
        }
        let s = dir.display().to_string();
        self.recent_folders.retain(|x| {
            if cfg!(target_os = "windows") {
                !x.eq_ignore_ascii_case(&s)
            } else {
                x != &s
            }
        });
        self.recent_folders.insert(0, s);
        if self.recent_folders.len() > 6 {
            self.recent_folders.truncate(6);
        }
    }

    /// Polls any pending Native OS dialog, handles drag-and-drop files, and renders the in-app
    /// Studio Folder & Model Browser modal if open. Returns a `CompletedPick` whenever the user
    /// confirms a selection.
    pub fn poll_and_render(
        &mut self,
        ctx: &egui::Context,
        hub_shard_dir: &str,
        snap: &ClusterLiveSnapshot,
        on_error_toast: &mut dyn FnMut(String),
    ) -> Option<CompletedPick> {
        self.ui_ctx = Some(ctx.clone());
        // 1. Poll non-blocking Native OS Dialog completion
        if let Some((target, rx)) = self.pending_os_dialog.take() {
            match rx.try_recv() {
                Ok(Ok(Some(chosen))) => {
                    if let Some(error) = picker_selection_error(&target, &chosen) {
                        on_error_toast(error.to_owned());
                        return None;
                    }
                    let parent = if chosen.is_dir() {
                        chosen.clone()
                    } else {
                        chosen.parent().map(Path::to_path_buf).unwrap_or_else(|| chosen.clone())
                    };
                    self.remember_recent_folder(&parent);
                    self.open = false;
                    return Some(CompletedPick {
                        target,
                        selected_path: chosen,
                        load_immediately: false,
                    });
                }
                Ok(Ok(None)) => {
                    // User cancelled OS dialog cleanly
                }
                Ok(Err(err)) => {
                    // e.g. minimal Linux WM without zenity/kdialog -> fall back seamlessly to built-in Studio modal!
                    on_error_toast(err);
                    if !self.open {
                        self.open_browser(target, "", hub_shard_dir, snap);
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.pending_os_dialog = Some((target, rx));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {}
            }
        }

        // 2. Check cross-OS drag-and-drop files/folders onto the Studio window
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if let Some(first_drop) = dropped.into_iter().find(|p| p.exists()) {
            if is_loadable_model_path(&first_drop) || first_drop.is_dir() {
                if self.open {
                    if first_drop.is_dir() && !is_model_bundle_directory(&first_drop) {
                        self.navigate_to(&first_drop);
                    } else if let Some(tgt) = self.target.clone() {
                        if let Some(error) = picker_selection_error(&tgt, &first_drop) {
                            on_error_toast(error.to_owned());
                            return None;
                        }
                        self.open = false;
                        return Some(CompletedPick {
                            target: tgt,
                            selected_path: first_drop,
                            load_immediately: false,
                        });
                    }
                } else if is_loadable_model_path(&first_drop) {
                    if let Some(error) = picker_selection_error(&PickerTarget::LoadLocalModelPrimary, &first_drop) {
                        on_error_toast(error.to_owned());
                        return None;
                    }
                    return Some(CompletedPick {
                        target: PickerTarget::LoadLocalModelPrimary,
                        selected_path: first_drop,
                        load_immediately: false,
                    });
                }
            }
        }

        if !self.open {
            return None;
        }
        let Some(active_target) = self.target.clone() else {
            self.open = false;
            return None;
        };

        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.open = false;
            return None;
        }

        let folder_only = active_target.dialog_mode() == OsDialogMode::Folder;
        let mut completed: Option<CompletedPick> = None;
        let mut keep_open = self.open;
        let mut cancel_requested = false;
        let mut nav_next: Option<PathBuf> = None;
        let mut rescan_dir = false;
        let mut trigger_os_dialog = false;
        let mut trigger_bundle_dialog = false;

        if let Some(rx) = self.pending_roots_rx.take() {
            match rx.try_recv() {
                Ok(roots) => {
                    self.cached_quick_roots = roots;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.pending_roots_rx = Some(rx);
                    ctx.request_repaint_after(std::time::Duration::from_millis(60));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {}
            }
        }
        if self.cached_quick_roots.is_empty() && self.pending_roots_rx.is_none() {
            self.spawn_quick_roots_refresh(hub_shard_dir, snap);
        }

        // Non-blocking background directory auto-watcher (2s live watch while picker modal is open)
        if let Some(rx) = self.pending_auto_scan_rx.take() {
            match rx.try_recv() {
                Ok((scanned_dir, scanned_all, res)) => {
                    self.apply_scan_result(scanned_dir, scanned_all, res);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.pending_auto_scan_rx = Some(rx);
                    ctx.request_repaint_after(Duration::from_millis(30));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.last_auto_scan = Some(Instant::now());
                }
            }
        } else if self
            .last_auto_scan
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(2))
        {
            let dir_to_scan = self.current_dir.clone();
            self.spawn_async_dir_scan(dir_to_scan);
        }
        ctx.request_repaint_after(Duration::from_secs(2));
        let quick_roots = self.cached_quick_roots.clone();

        // Dim full-screen backdrop scrim behind the modal so background cards recede cleanly (`Visual-04`)
        let screen_rect = ctx.screen_rect();
        egui::Area::new(egui::Id::new("rustmesh_picker_backdrop_scrim"))
            .order(egui::Order::Middle)
            .fixed_pos(screen_rect.min)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, _) = ui.allocate_exact_size(screen_rect.size(), egui::Sense::click());
                ui.painter().rect_filled(
                    rect,
                    CornerRadius::ZERO,
                    egui::Color32::from_black_alpha(155),
                );
            });

        egui::Window::new(active_target.title())
            .id(egui::Id::new("rustmesh_cross_os_model_picker_modal"))
            .order(egui::Order::Foreground)
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(true)
            .default_width(860.0)
            .default_height(535.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                if let PickerTarget::PeerRemoteServeModel {
                    ref display_name, ..
                } = active_target
                {
                    Frame::new()
                        .fill(BG_COPPER_TINT)
                        .stroke(Stroke::new(1.0_f32, BRAND_COPPER))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                badge(
                                    ui,
                                    &format!("REMOTE TARGET: {display_name}"),
                                    BRAND_AMBER,
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "Model selected here targets remote endpoint '{display_name}' and will never clobber your Primary Hub model."
                                    ))
                                    .color(TEXT_PRIMARY)
                                    .size(11.5),
                                );
                            });
                        });
                    ui.add_space(6.0);
                }

                // Row 1: Quick OS Roots & Discovered Model Directories
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Locations:").color(TEXT_DIM).size(11.0).strong());
                    for (lbl, path) in quick_roots.iter().take(12) {
                        let is_cur = self.current_dir == *path;
                        if ui
                            .selectable_label(is_cur, lbl)
                            .on_hover_text(path.display().to_string())
                            .clicked()
                        {
                            nav_next = Some(path.clone());
                        }
                    }
                });

                ui.add_space(4.0);

                // Row 2: Folder Path Bar + Up + Auto-Watch + Native OS Dialog + Open in OS Explorer/Finder
                ui.horizontal(|ui| {
                    let has_parent = self.current_dir.parent().is_some();
                    if ui
                        .add_enabled(has_parent, egui::Button::new("Up"))
                        .on_hover_text("Go to parent folder")
                        .clicked()
                    {
                        if let Some(p) = self.current_dir.parent() {
                            nav_next = Some(p.to_path_buf());
                        }
                    }
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.dir_input)
                            .hint_text("Enter folder path...")
                            .desired_width((ui.available_width() - 395.0).max(140.0)),
                    );
                    if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        || ui.button("Go").clicked()
                    {
                        let candidate = PathBuf::from(self.dir_input.trim());
                        if candidate.exists() {
                            if !folder_only && (candidate.is_file() || is_model_bundle_directory(&candidate)) {
                                completed = Some(CompletedPick {
                                    target: active_target.clone(),
                                    selected_path: candidate,
                                    load_immediately: false,
                                });
                            } else {
                                nav_next = Some(candidate);
                            }
                        } else {
                            self.last_scan_error = Some(format!(
                                "Path '{}' was not found on this machine.",
                                self.dir_input.trim()
                            ));
                        }
                    }
                    badge(ui, "AUTO-WATCH LIVE", STATE_OK);
                    if ui
                        .button("OS Dialog...")
                        .on_hover_text(
                            "Open native operating system file/folder chooser (Windows Explorer, macOS Finder, or Linux Zenity/KDialog)",
                        )
                        .clicked()
                    {
                        trigger_os_dialog = true;
                    }
                    if ui
                        .small_button("Open Dir")
                        .on_hover_text("Open current folder in OS File Manager")
                        .clicked()
                    {
                        if let Err(e) = open_folder_in_os_shell(&self.current_dir) {
                            on_error_toast(e);
                        }
                    }
                });

                // Row 3: Breadcrumb chips + Search Filter + Show-All toggle
                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    let crumbs = build_breadcrumbs(&self.current_dir);
                    for (idx, (name, cpath)) in crumbs.iter().enumerate() {
                        if idx > 0 {
                            ui.label(RichText::new("/").color(TEXT_DIM).size(11.0));
                        }
                        if ui.small_button(name).clicked() {
                            nav_next = Some(cpath.clone());
                        }
                    }
                    ui.add_space(10.0);
                    ui.add(
                        egui::TextEdit::singleline(&mut self.filter_query)
                            .hint_text("Filter folder or model name...")
                            .desired_width(190.0),
                    );
                    if !self.filter_query.is_empty() && ui.small_button("Clear").clicked() {
                        self.filter_query.clear();
                    }
                    if !folder_only
                        && ui
                            .checkbox(&mut self.show_all_files, "Show all files & shards")
                            .changed()
                    {
                        rescan_dir = true;
                    }
                });

                if let Some(ref err) = self.last_scan_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).color(STATE_WARN).size(11.5));
                }

                ui.add_space(6.0);

                // Row 4: Scrollable Folder & Model List
                let q_low = self.filter_query.trim().to_ascii_lowercase();
                let visible: Vec<PickerEntry> = self
                    .entries
                    .iter()
                    .filter(|e| {
                        if folder_only && !e.is_dir {
                            return false;
                        }
                        if q_low.is_empty() {
                            true
                        } else {
                            e.name.to_ascii_lowercase().contains(&q_low)
                        }
                    })
                    .cloned()
                    .collect();

                let model_cnt = visible
                    .iter()
                    .filter(|e| e.is_supported_model_file || e.is_model_bundle_dir)
                    .count();
                let dir_cnt = visible.iter().filter(|e| e.is_dir).count();
                ui.label(
                    RichText::new(if folder_only {
                        format!("{dir_cnt} subfolder(s) in {} (navigate into target folder and click Select This Folder)", self.current_dir.display())
                    } else {
                        format!("{model_cnt} selectable model(s) · {dir_cnt} folder(s) (click folder to open; double-click model to select)")
                    })
                    .color(TEXT_DIM)
                    .size(10.5),
                );

                ui.add_space(4.0);
                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ScrollArea::vertical()
                            .id_salt("studio_cross_os_picker_scroll")
                            .max_height(310.0)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                if visible.is_empty() {
                                    ui.add_space(16.0);
                                    if self.pending_auto_scan_rx.is_some() {
                                        ui.horizontal(|ui| {
                                            ui.spinner();
                                            ui.label(
                                                RichText::new("Scanning folder in background...")
                                                    .color(ACCENT_CYAN)
                                                    .size(11.5),
                                            );
                                        });
                                    } else {
                                        ui.label(
                                            RichText::new(if folder_only {
                                                "No subfolders in this directory. You can select this folder below or navigate Up."
                                            } else {
                                                "No supported local models (.gguf, .ftw, .safetensors, .strata, .exl2/.exl3) in this folder. Click a subfolder above to open it, or enable 'Show all files & shards'."
                                            })
                                            .color(TEXT_MUTED)
                                            .size(11.5),
                                        );
                                    }
                                    ui.add_space(16.0);
                                }
                                for entry in &visible {
                                    let is_sel = self
                                        .selected_path
                                        .as_ref()
                                        .is_some_and(|s| s == &entry.path);
                                    let row_fill = if is_sel {
                                        BG_ELEVATED
                                    } else {
                                        egui::Color32::TRANSPARENT
                                    };
                                    let row_stroke = if is_sel {
                                        Stroke::new(1.0_f32, BORDER_HOVER)
                                    } else {
                                        Stroke::NONE
                                    };
                                    let inner = Frame::new()
                                        .fill(row_fill)
                                        .stroke(row_stroke)
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::symmetric(8, 5))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.horizontal_wrapped(|ui| {
                                                if entry.is_dir && !entry.is_model_bundle_dir {
                                                    badge(ui, "DIR", ACCENT_CYAN);
                                                } else if entry.is_model_bundle_dir {
                                                    badge(ui, "MODEL BUNDLE", ACCENT_VIOLET);
                                                } else if let Some(ref fb) = entry.format_badge {
                                                    badge(
                                                        ui,
                                                        fb,
                                                        if entry.is_supported_model_file {
                                                            STATE_OK
                                                        } else {
                                                            TEXT_DIM
                                                        },
                                                    );
                                                }
                                                let name_col = if entry.is_dir
                                                    || entry.is_supported_model_file
                                                {
                                                    TEXT_PRIMARY
                                                } else {
                                                    TEXT_MUTED
                                                };
                                                let click_lbl = ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&entry.name)
                                                            .color(name_col)
                                                            .strong()
                                                            .size(12.0),
                                                    )
                                                    .sense(egui::Sense::click()),
                                                );
                                                if let Some(ref sb) = entry.shard_badge {
                                                    badge(ui, sb, ACCENT_VIOLET);
                                                }
                                                if let Some(ref qb) = entry.quant_or_role_badge {
                                                    badge(ui, qb, ACCENT_CYAN);
                                                }
                                                if entry.size_bytes > 0 {
                                                    badge(
                                                        ui,
                                                        &format_human_bytes(entry.size_bytes),
                                                        TEXT_MUTED,
                                                    );
                                                }
                                                if entry.is_dir
                                                    && entry.is_model_bundle_dir
                                                    && ui
                                                        .small_button("Open Folder")
                                                        .on_hover_text("Inspect files inside this bundle directory")
                                                        .clicked()
                                                {
                                                    nav_next = Some(entry.path.clone());
                                                }
                                                click_lbl
                                            })
                                            .inner
                                        });
                                    let row_resp = inner.response.interact(egui::Sense::click());
                                    let lbl_resp = inner.inner;
                                    let clicked = row_resp.clicked() || lbl_resp.clicked();
                                    let double_clicked =
                                        row_resp.double_clicked() || lbl_resp.double_clicked();

                                    if entry.is_dir && !entry.is_model_bundle_dir {
                                        if folder_only {
                                            if double_clicked {
                                                nav_next = Some(entry.path.clone());
                                            } else if clicked {
                                                // Single click navigates straight into subfolder AND updates current folder selection for speed!
                                                nav_next = Some(entry.path.clone());
                                            }
                                        } else if clicked || double_clicked {
                                            nav_next = Some(entry.path.clone());
                                        }
                                    } else {
                                        if clicked {
                                            self.selected_path = Some(entry.path.clone());
                                        }
                                        if double_clicked && !folder_only {
                                            completed = Some(CompletedPick {
                                                target: active_target.clone(),
                                                selected_path: entry.path.clone(),
                                                load_immediately: false,
                                            });
                                        }
                                    }
                                    ui.add_space(2.0);
                                }
                            });
                    });

                ui.add_space(8.0);

                // Row 5: Dedicated Selection Preview Row above Footer Action Buttons
                let effective_selection: Option<PathBuf> = if folder_only {
                    Some(
                        self.selected_path
                            .clone()
                            .unwrap_or_else(|| self.current_dir.clone()),
                    )
                } else {
                    self.selected_path.clone()
                };
                let selection_error = effective_selection.as_ref()
                    .and_then(|path| picker_selection_error(&active_target, path));
                if let Some(error) = selection_error {
                    ui.label(RichText::new(error).color(STATE_WARN).size(11.5));
                }

                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if let Some(ref sel) = effective_selection {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!("Selected: {}", sel.display()))
                                        .color(ACCENT_CYAN)
                                        .monospace()
                                        .size(11.0),
                                )
                                .wrap(),
                            );
                        } else {
                            ui.label(
                                RichText::new(
                                    "Tip: Drag & drop any model file onto Studio, or click a folder above to browse.",
                                )
                                .color(TEXT_DIM)
                                .size(11.0),
                            );
                        }
                    });

                ui.add_space(6.0);

                // Row 6: Footer Action Buttons (never crowded by long paths)
                let immediate_cta_lbl = match active_target {
                    PickerTarget::PeerRemoteServeModel {
                        ref display_name, ..
                    } => format!("Select & Serve on {display_name}"),
                    _ => "Select & Load Now".to_string(),
                };
                let immediate_hover = match active_target {
                    PickerTarget::PeerRemoteServeModel {
                        ref display_name, ..
                    } => format!(
                        "Select this model and immediately start serving it on remote endpoint '{display_name}'"
                    ),
                    _ => "Select this local model and immediately start serving it on the Primary Hub".to_string(),
                };

                ui.horizontal_wrapped(|ui| {
                    if matches!(active_target, PickerTarget::LoadLocalModelPrimary)
                        && ui.button("Choose Bundle Folder…").clicked() {
                        trigger_bundle_dialog = true;
                    }
                    if let Some(ref sel) = effective_selection {
                        let confirm_lbl = if folder_only {
                            "Select This Folder"
                        } else {
                            "Select Model"
                        };
                        if ui
                            .add_enabled(selection_error.is_none(), egui::Button::new(RichText::new(confirm_lbl).strong()))
                            .on_hover_text(if folder_only {
                                "Confirm this folder selection"
                            } else {
                                "Stage this model in the loader card without launching immediately"
                            })
                            .clicked()
                        {
                            completed = Some(CompletedPick {
                                target: active_target.clone(),
                                selected_path: sel.clone(),
                                load_immediately: false,
                            });
                        }
                        if !folder_only
                            && snap.online
                            && active_target.supports_immediate_load()
                            && matches!(active_target, PickerTarget::LoadLocalModelPrimary | PickerTarget::PeerRemoteServeModel { .. })
                            && ui
                                .add_enabled(selection_error.is_none(), crate::theme::primary_button(immediate_cta_lbl))
                                .on_hover_text(immediate_hover)
                                .clicked()
                        {
                            completed = Some(CompletedPick {
                                target: active_target.clone(),
                                selected_path: sel.clone(),
                                load_immediately: true,
                            });
                        }
                    } else {
                        ui.add_enabled(false, egui::Button::new("Select Model"))
                            .on_disabled_hover_text("Click a model file in the list above first.");
                    }

                    if ui.button("Cancel").clicked() {
                        cancel_requested = true;
                    }
                });
            });

        self.open = keep_open && !cancel_requested;
        if cancel_requested || !keep_open {
            return None;
        }
        if let Some(next_dir) = nav_next {
            self.navigate_to(&next_dir);
        } else if rescan_dir {
            let cur = self.current_dir.clone();
            self.navigate_to(&cur);
        }
        if trigger_bundle_dialog {
            let rx = spawn_native_os_dialog(OsDialogMode::Folder, active_target.title(),
                Some(self.current_dir.clone()), ctx.clone());
            self.pending_os_dialog = Some((active_target, rx));
        } else if trigger_os_dialog {
            let cur_str = self.current_dir.display().to_string();
            self.launch_native_os_dialog(active_target, &cur_str, hub_shard_dir, snap, ctx);
        }
        if let Some(ref pick) = completed {
            if let Some(error) = picker_selection_error(&pick.target, &pick.selected_path) {
                on_error_toast(error.to_owned());
                self.last_scan_error = Some(error.to_owned());
                return None;
            }
            self.open = false;
        }
        completed
    }
}

#[cfg(test)]
mod native_picker_tests {
    use super::*;

    fn render(
        picker: &mut ModelPickerState,
        ctx: &egui::Context,
        events: Vec<egui::Event>,
    ) -> egui::FullOutput {
        ctx.run(egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO, egui::vec2(1280.0, 1024.0),
            )),
            events,
            ..Default::default()
        }, |ctx| {
            let _ = picker.poll_and_render(
                ctx, "", &ClusterLiveSnapshot::default(), &mut |_| {},
            );
        })
    }

    fn label_centre(shape: &egui::epaint::Shape, label: &str) -> Option<egui::Pos2> {
        match shape {
            egui::epaint::Shape::Text(text) if text.galley.job.text == label => {
                Some(text.pos + text.galley.size() * 0.5)
            }
            egui::epaint::Shape::Vec(shapes) => shapes.iter()
                .find_map(|shape| label_centre(shape, label)),
            _ => None,
        }
    }

    #[test]
    fn native_picker_cancel_closes_the_actual_modal() {
        let executable = std::env::current_exe().expect("test executable");
        let directory = executable.parent().expect("executable directory").to_path_buf();
        let mut picker = ModelPickerState {
            open: true,
            target: Some(PickerTarget::HubBinaryFile),
            current_dir: directory.clone(),
            dir_input: directory.display().to_string(),
            cached_quick_roots: vec![("Executable folder".to_owned(), directory)],
            last_auto_scan: Some(Instant::now()),
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let _ = render(&mut picker, &ctx, Vec::new());
        let frame = render(&mut picker, &ctx, Vec::new());
        let centre = frame.shapes.iter().find_map(|shape| label_centre(&shape.shape, "Cancel"))
            .expect("visible Cancel button");
        for pressed in [true, false] {
            let _ = render(&mut picker, &ctx, vec![
                egui::Event::PointerMoved(centre),
                egui::Event::PointerButton {
                    pos: centre,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::default(),
                },
            ]);
        }
        assert!(!picker.open, "Cancel must remain closed after Window::show");
    }

    #[test]
    fn native_picker_validates_real_file_and_folder_selections() {
        let executable = std::env::current_exe().expect("test executable");
        let directory = executable.parent().expect("executable directory");
        assert_eq!(picker_selection_error(&PickerTarget::HubBinaryFile, &executable), None);
        assert_eq!(picker_selection_error(&PickerTarget::HubShardCacheDir, directory), None);
        assert!(picker_selection_error(&PickerTarget::HubBinaryFile, directory).is_some());
        assert!(picker_selection_error(&PickerTarget::LoadLocalModelPrimary, directory)
            .is_some_and(|message| message.contains("model bundle")));
        assert!(picker_selection_error(&PickerTarget::LoadLocalControlVector, &executable).is_some());
        let absent = directory.join(format!(
            "absent-picker-selection-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .expect("system time").as_nanos(),
        ));
        assert!(!absent.exists());
        assert!(picker_selection_error(&PickerTarget::HubBinaryFile, &absent).is_some());
    }

    #[test]
    fn native_picker_accepts_weighted_bundles_and_keeps_gguf_only_controls_strict() {
        let root = std::env::temp_dir().join(format!("rustmesh-picker-bundles-{}-{}",
            std::process::id(), std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let ftw = root.join("model.ftw");
        let hf = root.join("model-hf");
        std::fs::create_dir_all(&ftw).unwrap();
        std::fs::create_dir_all(&hf).unwrap();
        assert!(!is_model_bundle_directory(&ftw), "an empty suffix is not a model");
        std::fs::create_dir(ftw.join("directory.bin")).unwrap();
        assert!(!is_model_bundle_directory(&ftw), "a directory is not weight payload");
        std::fs::write(ftw.join("weights.bin"), b"weights").unwrap();
        std::fs::write(hf.join("config.json"), b"{}").unwrap();
        std::fs::write(hf.join("weights.safetensors"), b"weights").unwrap();
        for bundle in [&ftw, &hf] {
            assert_eq!(picker_selection_error(&PickerTarget::LoadLocalModelPrimary, bundle), None);
            for target in [PickerTarget::LoadLocalDraftSidecar,
                PickerTarget::LoadLocalControlVector, PickerTarget::AiFixerCustomModel] {
                assert_eq!(picker_selection_error(&target, bundle), Some("This control requires a GGUF file."));
            }
            let (tx, rx) = std::sync::mpsc::channel();
            tx.send(Ok(Some(bundle.clone()))).unwrap();
            let mut picker = ModelPickerState {
                pending_os_dialog: Some((PickerTarget::LoadLocalModelPrimary, rx)),
                ..Default::default()
            };
            let picked = picker.poll_and_render(&egui::Context::default(), "",
                &ClusterLiveSnapshot::default(), &mut |error| panic!("{error}"))
                .expect("valid bundle completion");
            assert_eq!(picked.selected_path, *bundle);
            assert!(!picked.load_immediately);
        }
        std::fs::write(hf.join("config.json"), b"invalid JSON").unwrap();
        assert!(!is_model_bundle_directory(&hf));
        std::fs::remove_dir_all(root).unwrap();
    }
}
