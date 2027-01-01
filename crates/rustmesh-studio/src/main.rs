#![cfg_attr(all(target_os = "windows", not(debug_assertions)), windows_subsystem = "windows")]
//! `rustmesh-studio`: Native GPU-Accelerated Pure-Rust Desktop Control Plane
//! for Distributed Pooled Compute & Memory + Autonomous Fleet Operator.
//!
//! Modular layout:
//! - `theme.rs`, `canvas_topology.rs`, `canvas_sentinel.rs`: Obsidian design system & 60 FPS GPU canvases
//! - `deploy.rs`: Compute-node agent (`rustmesh-node`) USB/QUIC onboarding & Hub launcher config
//! - `api.rs`: Non-blocking Tokio telemetry poller, action dispatcher, and Local Hub supervisor
//! - `views_cluster.rs`: Top KPI header, animated QUIC topology canvas & bottleneck scanner
//! - `views_deploy.rs`: Deploy Compute Node Agents (`rustmesh-node`), USB Kit & Signed QUIC Updates
//! - `views_hardware.rs`, `views_operator.rs`, `views_config.rs`: Hardware & Bench, Autonomous Fleet Operator, and Config/Audit Log

mod api;
mod attached_services;
mod autostart;
mod bootstrap;
mod canvas_camera;
mod canvas_sentinel;
mod canvas_sentinel_hud;
mod canvas_topology;
mod deploy;
mod live_capture;
mod model_picker;
mod smart_fit;
mod theme;
mod views_cluster;
mod views_config;
mod views_config_mcp;
mod views_config_security;
mod views_deploy;
mod views_deploy_onboarding;
mod views_hardware;
mod views_hardware_loader;
mod views_hardware_moe;
mod views_hardware_sync;
mod views_operator;
mod trial_stream;
mod views_trial;

use std::time::{Duration, Instant};

use egui::{Color32, CornerRadius, Frame, Margin, RichText, ScrollArea, Stroke, Vec2};

use crate::api::{AppUpdateInfo, ClusterLiveSnapshot, StudioBackend};
use crate::deploy::{DaemonLaunchConfig, NodeAgentDeploySpec};
use crate::theme::{
    apply_2027_obsidian_theme, apply_native_dark_titlebar, CanvasCamera2D,
    BG_COPPER_TINT, BG_INSET, BG_RAIL, BG_SHELL, BG_SURFACE, BG_TOAST, BG_VOID, BORDER_SUBTLE,
    BRAND_AMBER, BRAND_COPPER, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};

pub(crate) const PRIMARY_SHORTCUT_MOD: &str = if cfg!(target_os = "macos") {
    "Cmd"
} else {
    "Ctrl"
};

pub(crate) fn hub_is_windows(snap: &ClusterLiveSnapshot) -> bool {
    snap.compute_state
        .get("os_family")
        .or_else(|| snap.compute_state.pointer("/local_host/os_family"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|os| os.eq_ignore_ascii_case("windows"))
        .unwrap_or(cfg!(target_os = "windows"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LoadTargetScope {
    /// Run strictly on the local Primary Hub machine (never silently loads on remote peers).
    LocalHubOnly,
    /// Run a standalone model worker on one explicitly chosen remote peer (`node_id`).
    RemotePeer(String),
    /// Cooperative multi-node tensor/layer split across Hub + eligible wired RPC peers.
    CooperativeMesh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NavTab {
    Topology,
    DeployNodes,
    HardwareAndBench,
    FleetOperator,
    ConfigAndAudit,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum Page {
    Map, Workloads, Trends,
    Enrol, Peers,
    Load, Trial, Library, Devices, Benchmarks, Engines,
    Health, Diagnostics, Recovery,
    Hub, Tuning, Runtime, Mcp, Security, Activity,
}

impl NavTab {
    fn pages(self) -> &'static [(Page, &'static str)] {
        use Page::*;
        match self {
            Self::Topology => &[(Map, "Network"), (Workloads, "Workloads"), (Trends, "Trends & insights")],
            Self::DeployNodes => &[(Peers, "Enrolled nodes"), (Enrol, "Connect a device")],
            Self::HardwareAndBench => &[
                (Load, "Run a model"), (Trial, "Test a model"), (Library, "Library"), (Devices, "Devices"),
                (Benchmarks, "Benchmarks"), (Engines, "Engines"),
            ],
            Self::FleetOperator => &[
                (Health, "Status"), (Diagnostics, "Diagnostics"), (Recovery, "Recovery & limits"),
            ],
            Self::ConfigAndAudit => &[
                (Hub, "Local hub"), (Tuning, "Engine tuning"), (Runtime, "Runtime"),
                (Mcp, "MCP & agents"), (Security, "Security"), (Activity, "Activity log"),
            ],
        }
    }

    const ALL: [Self; 5] = [
        Self::Topology,
        Self::DeployNodes,
        Self::HardwareAndBench,
        Self::FleetOperator,
        Self::ConfigAndAudit,
    ];

    fn title(self) -> &'static str {
        match self {
            Self::Topology => "Overview",
            Self::DeployNodes => "Add nodes",
            Self::HardwareAndBench => "Models & hardware",
            Self::FleetOperator => "Fleet health",
            Self::ConfigAndAudit => "Settings & audit",
        }
    }

    fn icon_id(self) -> u8 {
        match self {
            Self::Topology => 0,
            Self::DeployNodes => 1,
            Self::HardwareAndBench => 2,
            Self::FleetOperator => 3,
            Self::ConfigAndAudit => 4,
        }
    }
}

struct RustMeshStudioApp {
    backend: StudioBackend,
    trial: views_trial::TrialPanel,
    ft_save: crate::views_config::SettingsSave,
    webhook_save: crate::views_config::SettingsSave,
    op_save: crate::views_config::SettingsSave,
    hub_url_input: String,
    active_tab: NavTab,
    pages: [Page; NavTab::ALL.len()],
    scroll_to_start: bool,
    selected_topo_node: Option<usize>,
    link_scope: live_capture::Links,
    selected_sentinel_node: Option<usize>,
    topo_camera: CanvasCamera2D,
    radar_camera: CanvasCamera2D,
    node_spec: NodeAgentDeploySpec,
    daemon_cfg: DaemonLaunchConfig,
    boot_persistence: crate::autostart::BootPersistenceStatus,
    boot_persistence_loaded: bool,
    pending_boot_persistence_rx: Option<
        std::sync::mpsc::Receiver<(bool, Result<crate::autostart::BootPersistenceStatus, String>)>,
    >,
    pub(crate) app_update_status: Option<AppUpdateInfo>,
    // Autonomous Fleet Operator live threshold controls
    op_patrol_secs: u64,
    op_thermal_warn_c: u32,
    op_thermal_yield_c: u32,
    op_thermal_resume_c: u32,
    op_thermal_crit_c: u32,
    op_disk_low_gb: f64,
    op_disk_crit_gb: f64,
    op_hub_vram_shield_pct: u8,
    op_quic_loss_warn: u64,
    op_rtt_warn_ms: f64,
    op_heal_cooldown_secs: u64,
    op_auto_self_heal: bool,
    op_divert_training: bool,
    op_advisor_enabled: bool,
    op_fixer_trace_capture: bool,
    op_advisor_model: String,
    op_thresholds_dirty: bool,
    // 1-Click Remote Endpoint Deploy & Cloud Reverse-Dial form state
    deploy_mode: u8,
    deploy_host: String,
    deploy_ssh_port: u16,
    deploy_username: String,
    deploy_transport: String,
    deploy_ssh_key_path: String,
    deploy_ssh_password: String,
    deploy_winrm_cred_path: String,
    cloud_peer_addr: String,
    cloud_peer_cert_pin_hex: String,
    cloud_peer_label: String,
    // Out-of-Band Recovery Profile editor (SSH / WinRM / WOL)
    oob_node_id: String,
    oob_host_ip: String,
    oob_tailscale_ip: String,
    oob_mac_address: String,
    oob_ssh_user: String,
    oob_ssh_port: u16,
    oob_ssh_key_path: String,
    oob_winrm_user: String,
    oob_winrm_port: u16,
    oob_winrm_cred_path: String,
    oob_editing_has_ssh_key: bool,
    oob_editing_has_winrm_cred: bool,
    oob_os_family: String,
    oob_allow_auto_rejoin: bool,
    oob_section_force_open: bool,
    scroll_to_oob_once: bool,
    repair_timeline_filter: String,
    repair_timeline_node_filter: String,
    repair_timeline_expanded: std::collections::HashSet<String>,
    repair_timeline_collapsed_active: std::collections::HashSet<String>,
    repair_timeline_show_raw: std::collections::HashSet<String>,
    // Cluster Model Sync filter, expand toggle, delete confirmation & flicker-free Auto-Sync toggle state
    model_sync_filter: String,
    model_sync_show_all: bool,
    pending_delete_model: Option<String>,
    kv_session_name_draft: String,
    op_auto_sync_fit_models: bool,
    auto_sync_saving_until: Option<Instant>,
    // Endpoint Manager 1-click USB sync & optional custom target folder
    usb_sync_target: String,
    // FreeToken (FlashML-org/FreeToken, arXiv:2608.16157) persistent settings
    ft_experimental_enabled: bool,
    ft_release_stage: String,
    ft_moe_strategy: String,
    ft_memory_ratio: f32,
    ft_host_ram_reserve_gb: f32,
    ft_kv_reserve_tokens: u32,
    ft_loopback_port: u16,
    ft_wsl_bridge_enabled: bool,
    ft_wsl_distro: String,
    ft_auto_spec_sidecar: bool,
    ft_auto_host_embed_low_vram: bool,
    ft_enable_prefill_hit_d2d: bool,
    ft_enable_timings_report: bool,
    ft_kv_cache_dtype: String,
    ft_tp_size: u8,
    ft_native_qstar_fallback: bool,
    ft_dirty: bool,
    magnitude_port: u16,
    hkv_context_tokens: usize,
    hkv_hot_ring_tokens: usize,
    hkv_bench_tokens: usize,
    hkv_direct_io: bool,
    hkv_prefer_gpu: bool,
    local_load_model_path: String,
    local_load_cached_stat: Option<(String, bool, u64, Instant)>,
    pending_local_model_stat_rx: Option<std::sync::mpsc::Receiver<(String, bool, u64)>>,
    local_load_draft_path: String,
    local_load_cvec_path: String,
    local_load_cvec_scale: f32,
    local_load_engine_mode: String,
    local_load_context_tokens: u32,
    local_load_kv_quant: String,
    local_load_vision_mode: String,
    load_target_scope: LoadTargetScope,
    load_include_wan_rpc: bool,
    remote_peer_model_path: String,
    advanced_engine_open: bool,
    smart_fit_compare_open: bool,
    model_picker: model_picker::ModelPickerState,
    rbac_token_label: String,
    rbac_token_scope: String,
    rbac_token_rpm: u32,
    rbac_admin_key_input: String,
    mcp_state: views_config_mcp::McpSettingsState,
    webhook_enabled: bool,
    webhook_url: String,
    webhook_secret: String,
    webhook_dirty: bool,
    show_shortcuts_modal: bool,
    live_capture: Option<live_capture::LiveCaptureState>,
    started_at: Instant,
    theme_applied: bool,
}

impl RustMeshStudioApp {
    fn page(&self, tab: NavTab) -> Page {
        self.pages[tab as usize]
    }

    fn open_page(&mut self, tab: NavTab, page: Page) {
        debug_assert!(tab.pages().iter().any(|&(p, _)| p == page));
        self.pages[tab as usize] = page;
        self.active_tab = tab;
        self.scroll_to_start = true;
    }

    pub(crate) fn sync_app_update_status_from_snapshot(&mut self, snap: &ClusterLiveSnapshot) {
        if !snap.app_updates.is_null() {
            if let Some(parsed) = AppUpdateInfo::from_json(&snap.app_updates) {
                self.app_update_status = Some(parsed);
            }
        }
    }

    pub(crate) fn render_top_header_bar(&mut self, ui: &mut egui::Ui, snap: &ClusterLiveSnapshot) {
        self.sync_app_update_status_from_snapshot(snap);
        let update_label = self
            .app_update_status
            .as_ref()
            .filter(|info| info.update_available)
            .map(|info| {
                let latest = info
                    .display_latest_label()
                    .unwrap_or_else(|| "new".to_string());
                format!("Update available ({latest})")
            });
        if let Some(btn_label) = update_label {
            let mut open_updates = false;
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui.vertical(|ui| {
                        self.render_top_header(ui, snap);
                    });
                },
                |ui| {
                    let btn = egui::Button::new(
                        RichText::new(&btn_label)
                            .color(BRAND_AMBER)
                            .size(11.5)
                            .strong(),
                    )
                    .fill(BG_COPPER_TINT)
                    .stroke(Stroke::new(1.0_f32, BRAND_COPPER))
                    .corner_radius(CornerRadius::same(4));
                    if ui
                        .add(btn)
                        .on_hover_text(
                            "Open Settings & audit > Local hub to inspect or stage this RustMesh release",
                        )
                        .clicked()
                    {
                        open_updates = true;
                    }
                },
            );
            if open_updates {
                self.open_page(NavTab::ConfigAndAudit, Page::Hub);
            }
        } else {
            self.render_top_header(ui, snap);
        }
    }

    fn render_page_navigation(&mut self, ui: &mut egui::Ui) {
        let tab = self.active_tab;
        let selected = self.page(tab);
        Frame::new()
            .fill(BG_SHELL)
            .inner_margin(Margin::symmetric(20, 0))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 22.0;
                    for &(page, label) in tab.pages() {
                        let colour = if selected == page { BRAND_COPPER } else { TEXT_MUTED };
                        let response = ui.add(
                            egui::Button::new(RichText::new(label).color(colour).size(13.5))
                                .frame(false).min_size(Vec2::new(0.0, 40.0))
                        );
                        response.widget_info(|| egui::WidgetInfo::selected(
                            egui::WidgetType::SelectableLabel, true, selected == page, label
                        ));
                        if response.hovered() || response.has_focus() || page == selected {
                            let r = response.rect.shrink2(Vec2::new(0.0, 1.0));
                            ui.painter().line_segment(
                                [r.left_bottom(), r.right_bottom()], Stroke::new(2.0_f32, colour)
                            );
                        }
                        if response.clicked() && selected != page {
                            self.open_page(tab, page);
                        }
                    }
                });
            });
    }

    #[cfg(test)]
    fn new(base_url: String) -> Self {
        Self::new_live(base_url, None)
    }

    fn new_live(base_url: String, capture_out: Option<std::path::PathBuf>) -> Self {
        let selected = std::env::var("RUSTMESH_STUDIO_TAB").unwrap_or_default().to_ascii_lowercase();
        let initial_tab = match selected.as_str() {
            "deploy" => NavTab::DeployNodes,
            "hardware" | "test" => NavTab::HardwareAndBench,
            "operator" => NavTab::FleetOperator,
            "config" => NavTab::ConfigAndAudit,
            _ => NavTab::Topology,
        };
        let hub_url_input = base_url.clone();
        let backend = StudioBackend::start(base_url);
        let mut pages = NavTab::ALL.map(|tab| tab.pages()[0].0);
        if selected == "test" {
            pages[NavTab::HardwareAndBench as usize] = Page::Trial;
        }
        Self {
            backend,
            trial: Default::default(),
            ft_save: Default::default(),
            webhook_save: Default::default(),
            op_save: Default::default(),
            hub_url_input,
            active_tab: initial_tab,
            pages,
            scroll_to_start: false,
            selected_topo_node: Some(0),
            link_scope: live_capture::Links::All,
            selected_sentinel_node: None,
            topo_camera: CanvasCamera2D::default(),
            radar_camera: CanvasCamera2D::default(),
            node_spec: NodeAgentDeploySpec::default(),
            daemon_cfg: DaemonLaunchConfig::detect_explicit_defaults(),
            boot_persistence: crate::autostart::BootPersistenceStatus::default(),
            boot_persistence_loaded: false,
            pending_boot_persistence_rx: None,
            app_update_status: None,
            op_patrol_secs: 15,
            op_thermal_warn_c: 70,
            op_thermal_yield_c: 74,
            op_thermal_resume_c: 64,
            op_thermal_crit_c: 80,
            op_disk_low_gb: 20.0,
            op_disk_crit_gb: 8.0,
            op_hub_vram_shield_pct: 80,
            op_quic_loss_warn: 15,
            op_rtt_warn_ms: 25.0,
            op_heal_cooldown_secs: 60,
            op_auto_self_heal: true,
            op_divert_training: false,
            op_advisor_enabled: false,
            op_fixer_trace_capture: false,
            op_advisor_model: "auto".to_string(),
            op_thresholds_dirty: false,
            deploy_mode: 0,
            deploy_host: String::new(),
            deploy_ssh_port: 22,
            deploy_username: String::new(),
            deploy_transport: "auto".to_string(),
            deploy_ssh_key_path: String::new(),
            deploy_ssh_password: String::new(),
            deploy_winrm_cred_path: String::new(),
            cloud_peer_addr: String::new(),
            cloud_peer_cert_pin_hex: String::new(),
            cloud_peer_label: String::new(),
            oob_node_id: String::new(),
            oob_host_ip: String::new(),
            oob_tailscale_ip: String::new(),
            oob_mac_address: String::new(),
            oob_ssh_user: String::new(),
            oob_ssh_port: 22,
            oob_ssh_key_path: String::new(),
            oob_winrm_user: String::new(),
            oob_winrm_port: 5985,
            oob_winrm_cred_path: String::new(),
            oob_editing_has_ssh_key: false,
            oob_editing_has_winrm_cred: false,
            oob_os_family: std::env::consts::OS.to_string(),
            oob_allow_auto_rejoin: true,
            oob_section_force_open: false,
            scroll_to_oob_once: false,
            repair_timeline_filter: "all".to_string(),
            repair_timeline_node_filter: "all".to_string(),
            repair_timeline_expanded: std::collections::HashSet::new(),
            repair_timeline_collapsed_active: std::collections::HashSet::new(),
            repair_timeline_show_raw: std::collections::HashSet::new(),
            model_sync_filter: String::new(),
            model_sync_show_all: false,
            pending_delete_model: None,
            kv_session_name_draft: String::new(),
            op_auto_sync_fit_models: false,
            auto_sync_saving_until: None,
            usb_sync_target: String::new(),
            ft_experimental_enabled: true,
            ft_release_stage: "experimental".to_string(),
            ft_moe_strategy: "auto".to_string(),
            ft_memory_ratio: 0.82,
            ft_host_ram_reserve_gb: 4.5,
            ft_kv_reserve_tokens: 8_192,
            ft_loopback_port: 1_919,
            ft_wsl_bridge_enabled: true,
            ft_wsl_distro: "Ubuntu".to_string(),
            ft_auto_spec_sidecar: true,
            ft_auto_host_embed_low_vram: true,
            ft_enable_prefill_hit_d2d: true,
            ft_enable_timings_report: true,
            ft_kv_cache_dtype: "auto".to_string(),
            ft_tp_size: 1,
            ft_native_qstar_fallback: true,
            ft_dirty: false,
            magnitude_port: 10_100,
            hkv_context_tokens: 1_048_576,
            hkv_hot_ring_tokens: 512,
            hkv_bench_tokens: 16_384,
            hkv_direct_io: true,
            hkv_prefer_gpu: true,
            local_load_model_path: String::new(),
            local_load_cached_stat: None,
            pending_local_model_stat_rx: None,
            local_load_draft_path: String::new(),
            local_load_cvec_path: String::new(),
            local_load_cvec_scale: 1.0,
            local_load_engine_mode: "auto".to_string(),
            local_load_context_tokens: 16_384,
            local_load_kv_quant: "auto".to_string(),
            local_load_vision_mode: rustmesh_core::VisionLifecycleMode::OnDemandZeroVram
                .as_str()
                .to_string(),
            load_target_scope: LoadTargetScope::LocalHubOnly,
            load_include_wan_rpc: false,
            remote_peer_model_path: String::new(),
            advanced_engine_open: false,
            smart_fit_compare_open: false,
            model_picker: model_picker::ModelPickerState::default(),
            rbac_token_label: String::new(),
            rbac_token_scope: "inference".to_string(),
            rbac_token_rpm: 0,
            rbac_admin_key_input: String::new(),
            mcp_state: views_config_mcp::McpSettingsState::default(),
            webhook_enabled: true,
            webhook_url: String::new(),
            webhook_secret: String::new(),
            webhook_dirty: false,
            show_shortcuts_modal: false,
            live_capture: capture_out.map(live_capture::LiveCaptureState::new),
            started_at: Instant::now(),
            theme_applied: false,
        }
    }

    pub(crate) fn build_freetoken_payload_base(&self) -> serde_json::Value {
        serde_json::json!({
            "port": self.ft_loopback_port,
            "loopback_port": self.ft_loopback_port,
            "release_stage": self.ft_release_stage,
            "moe_strategy": self.ft_moe_strategy,
            "memory_ratio": self.ft_memory_ratio,
            "host_ram_reserve_gb": self.ft_host_ram_reserve_gb,
            "kv_reserve_tokens": self.ft_kv_reserve_tokens,
            "kv_cache_dtype": self.ft_kv_cache_dtype,
            "tp_size": self.ft_tp_size,
            "wsl_bridge_enabled": self.ft_wsl_bridge_enabled,
            "wsl_distro": self.ft_wsl_distro,
            "auto_spec_sidecar": self.ft_auto_spec_sidecar,
            "auto_host_embed_low_vram": self.ft_auto_host_embed_low_vram,
            "host_embed_low_vram": self.ft_auto_host_embed_low_vram,
            "enable_prefill_hit_d2d": self.ft_enable_prefill_hit_d2d,
            "enable_timings_and_cache_report": self.ft_enable_timings_report,
            "native_windows_qstar_fallback": self.ft_native_qstar_fallback,
        })
    }

    pub(crate) fn sync_freetoken_settings_from_snapshot(&mut self, snap: &ClusterLiveSnapshot) {
        if self.ft_dirty || self.ft_save.pending() {
            return;
        }
        if let Some(ft) = snap.patrol.pointer("/patrol/thresholds/freetoken") {
            if let Some(v) = ft.get("experimental_enabled").and_then(serde_json::Value::as_bool) {
                self.ft_experimental_enabled = v;
            }
            if let Some(v) = ft.get("release_stage").and_then(serde_json::Value::as_str) {
                self.ft_release_stage = v.to_string();
            }
            if let Some(v) = ft.get("default_moe_strategy").and_then(serde_json::Value::as_str) {
                self.ft_moe_strategy = v.to_string();
            }
            if let Some(v) = ft.get("memory_ratio").and_then(serde_json::Value::as_f64) {
                self.ft_memory_ratio = v as f32;
            }
            if let Some(v) = ft.get("host_ram_reserve_gb").and_then(serde_json::Value::as_f64) {
                self.ft_host_ram_reserve_gb = v as f32;
            }
            if let Some(v) = ft.get("kv_reserve_tokens").and_then(serde_json::Value::as_u64) {
                self.ft_kv_reserve_tokens = v as u32;
            }
            if let Some(v) = ft.get("loopback_port").and_then(serde_json::Value::as_u64) {
                self.ft_loopback_port = v as u16;
            }
            if let Some(v) = ft.get("wsl_bridge_enabled").and_then(serde_json::Value::as_bool) {
                self.ft_wsl_bridge_enabled = v;
            }
            if let Some(v) = ft.get("wsl_distro").and_then(serde_json::Value::as_str) {
                self.ft_wsl_distro = v.to_string();
            }
            if let Some(v) = ft.get("auto_spec_sidecar").and_then(serde_json::Value::as_bool) {
                self.ft_auto_spec_sidecar = v;
            }
            if let Some(v) = ft.get("auto_host_embed_low_vram").and_then(serde_json::Value::as_bool) {
                self.ft_auto_host_embed_low_vram = v;
            }
            if let Some(v) = ft.get("enable_prefill_hit_d2d").and_then(serde_json::Value::as_bool) {
                self.ft_enable_prefill_hit_d2d = v;
            }
            if let Some(v) = ft
                .get("enable_timings_and_cache_report")
                .and_then(serde_json::Value::as_bool)
            {
                self.ft_enable_timings_report = v;
            }
            if let Some(v) = ft.get("kv_cache_dtype").and_then(serde_json::Value::as_str) {
                self.ft_kv_cache_dtype = v.to_string();
            }
            if let Some(v) = ft.get("tp_size").and_then(serde_json::Value::as_u64) {
                self.ft_tp_size = (v as u8).clamp(1, 16);
            }
            if let Some(v) = ft
                .get("native_windows_qstar_fallback")
                .and_then(serde_json::Value::as_bool)
            {
                self.ft_native_qstar_fallback = v;
            }
        }
    }
}

impl eframe::App for RustMeshStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if ctx.cumulative_pass_nr() == 1 {
            bootstrap::acknowledge_native_frame();
        }
        if !self.theme_applied {
            apply_2027_obsidian_theme(ctx);
            apply_native_dark_titlebar();
            self.backend.attach_egui_context(ctx.clone());
            self.theme_applied = true;
        }
        self.handle_global_keyboard_shortcuts(ctx);
        self.render_shortcuts_modal_if_open(ctx);
        let (is_minimized, is_focused) = ctx.input(|i| {
            (
                i.viewport().minimized == Some(true),
                i.viewport().focused != Some(false),
            )
        });
        // O(1) Arc pointer clone instead of deep-cloning 14 JSON trees on the UI thread.
        let mut capture_scroll_y: Option<f32> = None;
        let (snap, now_s) = if let Some(ref mut lc) = self.live_capture {
            ctx.request_repaint();
            let mut captured_img: Option<std::sync::Arc<egui::ColorImage>> = None;
            ctx.input(|i| {
                for ev in &i.events {
                    if let egui::Event::Screenshot { image, .. } = ev {
                        captured_img = Some(std::sync::Arc::clone(image));
                    }
                }
            });
            if let Some(img) = captured_img {
                if let Some(sc) = lc.current_scene() {
                    let out_path = if lc.network.is_some() {
                        lc.out_dir.join(format!("{}-{}.ppm", sc.file_stem, lc.frame_micros))
                    } else {
                        lc.out_dir.join(format!("{}.ppm", sc.file_stem))
                    };
                    if let Err(e) = live_capture::write_color_image_ppm(&out_path, &img) {
                        write_line_safe(&format!("RUSTMESH_STUDIO_CAPTURE_ERR: {e}"));
                        std::process::exit(1);
                    }
                }
                lc.current_idx += 1;
                lc.warmup_frames = 0;
                lc.requested_shot = false;
            }
            let live_snap = self
                .backend
                .snapshot
                .lock()
                .map(|g| std::sync::Arc::clone(&*g))
                .unwrap_or_else(|_| std::sync::Arc::new(ClusterLiveSnapshot::default()));
            let elapsed = self.started_at.elapsed().as_secs_f64();
            let wt = if lc.network.is_some() && lc.current_idx > 0 { 1 } else { lc.warmup_target };
            if let Some(filter) = lc.network {
                self.link_scope = filter;
                self.selected_topo_node = None;
                self.selected_sentinel_node = None;
            }
            if let Some(sc) = lc.current_scene() {
                if elapsed > 120.0 {
                    write_line_safe("RUSTMESH_STUDIO_CAPTURE_ERR: native screenshot timeout");
                    std::process::exit(1);
                }
                self.active_tab = sc.tab;
                self.pages[sc.tab as usize] = sc.page;
                capture_scroll_y = Some(sc.scroll_y);
                ctx.request_repaint();
                let ready = live_snap.online && live_snap.last_ws_frame_at.is_some_and(|t| t.elapsed() < Duration::from_secs(5));
                if !ready {
                    lc.warmup_frames = 0;
                    if elapsed > 45.0 {
                        write_line_safe("RUSTMESH_STUDIO_CAPTURE_ERR: live telemetry unavailable");
                        std::process::exit(1);
                    }
                }
                if ready {
                    lc.warmup_frames = lc.warmup_frames.saturating_add(1);
                    if lc.warmup_frames >= wt && !lc.requested_shot && Instant::now() >= lc.next_at {
                        lc.requested_shot = true;
                        lc.frame_micros = self.started_at.elapsed().as_micros();
                        lc.next_at = Instant::now() + Duration::from_millis(125);
                        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
                    }
                }
                (live_snap, elapsed)
            } else {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                (live_snap, elapsed)
            }
        } else {
            let s = self
                .backend
                .snapshot
                .lock()
                .map(|s| std::sync::Arc::clone(&*s))
                .unwrap_or_else(|_| std::sync::Arc::new(ClusterLiveSnapshot::default()));
            let elapsed = self.started_at.elapsed().as_secs_f64();
            let has_live_motion = !self.backend.in_flight_snapshot().is_empty()
                || crate::api::compute_live_in_flight(&s.compute_state).unwrap_or(0) > 0
                || s.peer_live_bps.values().any(|&bps| bps.is_finite() && bps > 0.0)
                || s.patrol
                    .pointer("/patrol/advisor/active_now")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
                || s.patrol
                    .pointer("/patrol/pending_verifications")
                    .and_then(serde_json::Value::as_object)
                    .is_some_and(|m| !m.is_empty())
                || s.patrol
                    .pointer("/patrol/dropped_out_peers")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|a| !a.is_empty());
            if !is_minimized {
                let repaint_ms = if has_live_motion && is_focused {
                    16
                } else if is_focused {
                    200
                } else {
                    1_000
                };
                ctx.request_repaint_after(Duration::from_millis(repaint_ms));
            }
            (s, elapsed)
        };

        self.reconcile_settings_saves(&snap);
        self.sync_app_update_status_from_snapshot(&snap);
        self.trial.poll(&self.backend, &snap);
        // Seamless Full-Bleed Obsidian Desktop Shell (zero double-bezel box-in-a-box gutter)
        egui::SidePanel::left("nav_rail")
            .resizable(false)
            .exact_width(226.0)
            .frame(
                Frame::new()
                    .fill(BG_RAIL)
                    .inner_margin(Margin {
                        left: 14,
                        right: 14,
                        top: 16,
                        bottom: 14,
                    }),
            )
            .show(ctx, |ui| {
                // Crisp 1px vertical hairline divider along right edge of sidebar
                let rail_rect = ui.max_rect();
                ui.painter().line_segment(
                    [
                        egui::pos2(rail_rect.right() + 14.0, rail_rect.top() - 16.0),
                        egui::pos2(rail_rect.right() + 14.0, rail_rect.bottom() + 14.0),
                    ],
                    Stroke::new(1.0_f32, BORDER_SUBTLE),
                );
                ui.horizontal(|ui| {
                    crate::theme::paint_brand_logo(ui);
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.label(RichText::new("RustMesh").color(TEXT_PRIMARY).size(20.0).strong());
                        ui.label(
                            RichText::new(format!("Studio   /   v{}", env!("CARGO_PKG_VERSION")))
                                .color(crate::theme::BRAND_AMBER)
                                .size(10.5),
                        );
                    });
                });
                ui.add_space(12.0);
                let sep_y = ui.cursor().top();
                ui.painter().line_segment(
                    [
                        egui::pos2(ui.min_rect().left(), sep_y),
                        egui::pos2(ui.min_rect().left() + 196.0, sep_y),
                    ],
                    Stroke::new(1.0_f32, BORDER_SUBTLE),
                );
                ui.add_space(10.0);

                let open_alerts = snap
                    .notifications
                    .get("open_count")
                    .and_then(serde_json::Value::as_u64)
                    .or_else(|| {
                        snap.compute_state
                            .get("open_notification_count")
                            .and_then(serde_json::Value::as_u64)
                    })
                    .unwrap_or(0);

                let nav_max_h = (ui.available_height() - 136.0).max(120.0);
                ScrollArea::vertical()
                    .id_salt("nav_rail_scroll")
                    .max_height(nav_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for (tab_idx, tab) in NavTab::ALL.into_iter().enumerate() {
                            let group_hdr = match tab_idx {
                                0 => Some("COMPUTE"),
                                3 => Some("OPERATIONS"),

                                _ => None,
                            };
                            if let Some(hdr) = group_hdr {
                                if tab_idx > 0 {
                                    ui.add_space(8.0);
                                }
                                ui.label(RichText::new(hdr).color(TEXT_DIM).size(10.0).strong());
                                ui.add_space(3.0);
                            }
                            let active = self.active_tab == tab;
                            let id = ui.make_persistent_id(("nav_tab_item", tab as u8));
                            let was_hovered = ui.ctx().memory(|m| m.data.get_temp::<bool>(id).unwrap_or(false));
                            let fill = if active {
                                BG_SURFACE
                            } else if was_hovered {
                                BG_INSET
                            } else {
                                Color32::TRANSPARENT
                            };
                            let resp = Frame::new()
                                .fill(fill)
                                .stroke(Stroke::NONE)
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(Margin::symmetric(10, 8))
                                .show(ui, |ui| {
                                    ui.set_min_width(176.0);
                                    ui.horizontal(|ui| {
                                        crate::theme::paint_nav_icon(
                                            ui,
                                            tab.icon_id(),
                                            if active { BRAND_COPPER } else { TEXT_DIM },
                                        );
                                        ui.add_space(4.0);
                                        ui.label(
                                            RichText::new(tab.title())
                                                .color(if active || was_hovered {
                                                    TEXT_PRIMARY
                                                } else {
                                                    TEXT_MUTED
                                                })
                                                .size(13.0)
                                                .strong(),
                                        );
                                        if tab == NavTab::FleetOperator && open_alerts > 0 {
                                            crate::theme::badge(
                                                ui,
                                                &format!("{open_alerts}"),
                                                crate::theme::STATE_WARN,
                                            );
                                        }
                                    });
                                })
                                .response
                                .interact(egui::Sense::click())
                                .on_hover_text(format!(
                                    "{} ({PRIMARY_SHORTCUT_MOD}+{})",
                                    tab.title(),
                                    tab_idx + 1
                                ));
                            if active {
                                let r = resp.rect;
                                ui.painter().rect_filled(
                                    egui::Rect::from_min_max(
                                        egui::pos2(r.left(), r.top() + 5.0),
                                        egui::pos2(r.left() + 2.0, r.bottom() - 5.0),
                                    ),
                                    CornerRadius::same(1),
                                    BRAND_COPPER,
                                );
                            }
                            resp.widget_info(|| {
                                egui::WidgetInfo::selected(
                                    egui::WidgetType::Button,
                                    true,
                                    active,
                                    tab.title(),
                                )
                            });
                            ui.ctx().memory_mut(|m| m.data.insert_temp(id, resp.hovered()));
                            if resp.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            if resp.clicked() {
                                self.active_tab = tab;
                            }
                            ui.add_space(2.0);
                        }
                    });

                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{PRIMARY_SHORTCUT_MOD}+1-5   /   F1 for shortcuts"
                        ))
                        .color(TEXT_DIM)
                        .size(10.0),
                    );
                    ui.add_space(3.0);
                    let mut do_connect = false;
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.hub_url_input)
                            .password(self.live_capture.as_ref().is_some_and(|c| c.network.is_some()))
                            .desired_width(194.0)
                            .font(egui::FontId::monospace(10.0))
                            .hint_text("http://127.0.0.1:11435"),
                    );
                    if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        do_connect = true;
                    }
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("HUB CONNECTION")
                                .color(TEXT_DIM)
                                .size(9.0)
                                .strong(),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("Connect")
                                .on_hover_text("Switch live WebSocket stream to this Hub endpoint")
                                .clicked()
                            {
                                do_connect = true;
                            }
                        });
                    });
                    if do_connect {
                        let raw = self.hub_url_input.trim().to_string();
                        if !raw.is_empty() {
                            let normalized = if raw.starts_with("http://") || raw.starts_with("https://") {
                                raw
                            } else {
                                format!("http://{raw}")
                            };
                            self.hub_url_input = normalized.clone();
                            self.app_update_status = None;
                            self.backend.set_base_url(normalized.clone());
                            self.backend
                                .show_toast(&format!("Connecting live WebSocket to {normalized}"));
                        }
                    }
                    ui.add_space(4.0);
                    ui.separator();
                });
            });

        // Seamless Full-Bleed Top Status Header (1px bottom hairline only)
        egui::TopBottomPanel::top("top_header")
            .frame(
                Frame::new()
                    .fill(BG_SHELL)
                    .inner_margin(Margin::symmetric(20, 11)),
            )
            .show(ctx, |ui| {
                self.render_top_header_bar(ui, &snap);
                let h_rect = ui.max_rect();
                ui.painter().line_segment(
                    [
                        egui::pos2(h_rect.left() - 20.0, h_rect.bottom() + 11.0),
                        egui::pos2(h_rect.right() + 20.0, h_rect.bottom() + 11.0),
                    ],
                    Stroke::new(1.0_f32, BORDER_SUBTLE),
                );
            });

        // Main Scrollable Workspace Viewport (elevated cards over deep obsidian canvas)
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_VOID).inner_margin(Margin::same(0)))
            .show(ctx, |ui| {
                self.render_page_navigation(ui);
                let mut scroll = ScrollArea::vertical()
                    .id_salt(("tab_scroll", self.page(self.active_tab)))
                    .auto_shrink([false, false])
                    .scroll_bar_visibility(
                        egui::scroll_area::ScrollBarVisibility::AlwaysVisible,
                    );
                if std::mem::take(&mut self.scroll_to_start) {
                    scroll = scroll.vertical_scroll_offset(0.0);
                }
                if let Some(sy) = capture_scroll_y {
                    scroll = scroll.vertical_scroll_offset(sy);
                }
                scroll.show(ui, |ui| {
                        Frame::new()
                            .inner_margin(Margin {
                                left: 20,
                                right: 20,
                                top: 16,
                                bottom: 32,
                            })
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                match self.active_tab {
                                    NavTab::Topology => {
                                        self.render_topology_tab(ui, &snap, now_s)
                                    }
                                    NavTab::DeployNodes => {
                                        self.render_deploy_nodes_tab(ui, &snap)
                                    }
                                    NavTab::HardwareAndBench => {
                                        self.render_hardware_and_bench_tab(ui, &snap)
                                    }
                                    NavTab::FleetOperator => {
                                        self.render_fleet_operator_tab(ui, &snap, now_s)
                                    }
                                    NavTab::ConfigAndAudit => {
                                        self.render_config_and_audit_tab(ui, &snap)
                                    }
                                }
                            });
                    });
            });

        let sd_for_picker = self.daemon_cfg.shard_dir.clone();
        let mut picker_toasts: Vec<String> = Vec::new();
        let completed_pick = self.model_picker.poll_and_render(
            ctx,
            &sd_for_picker,
            &snap,
            &mut |msg| picker_toasts.push(msg),
        );
        for t in picker_toasts {
            self.backend.show_toast(&t);
        }
        if let Some(pick) = completed_pick {
            self.apply_completed_picker_selection(pick, &snap);
        }

        // Non-colliding bottom-right floating toast overlay (never suppressed by 18s action outcome banner)
        if let Some(toast_msg) = self.backend.toast_snapshot(Duration::from_secs(6)) {
            egui::Area::new(egui::Id::new("floating_toast_overlay"))
                .anchor(egui::Align2::RIGHT_BOTTOM, Vec2::new(-22.0, -18.0))
                .order(egui::Order::Tooltip)
                .interactable(false)
                .show(ctx, |ui| {
                    Frame::new()
                        .fill(BG_TOAST)
                        .stroke(Stroke::new(1.0_f32, BRAND_COPPER))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(14, 8))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(toast_msg)
                                    .color(TEXT_PRIMARY)
                                    .size(12.0)
                                    .strong(),
                            );
                        });
                });
        }
    }
}

use bootstrap::{
    apply_pending_studio_staged_update, decode_embedded_studio_icon, run_headless_smoke_test,
    write_line_safe,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let is_smoke = args.iter().any(|a| a == "--smoke-test");
    if !is_smoke && !args.iter().any(|a| a == "--capture-live")
        && std::env::var("RUSTMESH_STUDIO_REEXEC").as_deref() != Ok("1") {
        if let Ok(cur_exe) = std::env::current_exe() {
            if let Some(update) = apply_pending_studio_staged_update(&cur_exe) {
                match update.launch(&cur_exe, &args[1..]) {
                    Ok(true) => return,
                    Ok(false) => write_line_safe("Studio could not start the update. Restored the previous version."),
                    Err(_) => write_line_safe("Studio update recovery needs attention. Preserved the previous version."),
                }
            }
        }
    }
    let capture_out: Option<std::path::PathBuf> = args
        .windows(2)
        .find(|w| w[0] == "--capture-live")
        .map(|w| std::path::PathBuf::from(&w[1]));
    let base_url = std::env::var("RUSTMESH_ENDPOINT")
        .unwrap_or_else(|_| "http://127.0.0.1:11435".to_string());
    if is_smoke {
        if let Err(e) = run_headless_smoke_test(&base_url) {
            write_line_safe(&format!("RUSTMESH_STUDIO_SMOKE_ERR: {e}"));
            std::process::exit(1);
        }
        return;
    }

    let win_size = if capture_out.is_some() {
        Vec2::new(1480.0, 900.0)
    } else {
        Vec2::new(1380.0, 860.0)
    };
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("RustMesh Studio")
        .with_inner_size(win_size)
        .with_min_inner_size(Vec2::new(980.0, 640.0));
    if let Some(icon) = decode_embedded_studio_icon() {
        viewport = viewport.with_icon(std::sync::Arc::new(icon));
    }
    let native_opts = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    if let Err(e) = eframe::run_native(
        "RustMesh Studio",
        native_opts,
        Box::new(move |_cc| {
            Ok(Box::new(RustMeshStudioApp::new_live(base_url, capture_out)))
        }),
    ) {
        write_line_safe(&format!("RUSTMESH_STUDIO_START_ERR: {e}"));
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ui_proof;
