//! Hardware & Benchmarker view for RustMesh Studio (Per-GPU Multi-Card Specs & Full Benchmark Provenance).

use std::time::Duration;

use egui::{CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::smart_fit::compute_peer_staleness;
use crate::theme::{
    badge, glass_card, humanize_route_mode, measured_rate, performance_reading,
    primary_button, responsive_cols, section_title, ACCENT_CYAN, BG_CANVAS, BG_INSET,
    BG_SURFACE, BORDER_SUBTLE, BRAND_AMBER, BRAND_COPPER, STATE_ERR, STATE_OK, STATE_WARN,
    TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::RustMeshStudioApp;

#[derive(Debug, Clone)]
pub(crate) struct GpuCardDisplay {
    pub(crate) index: usize,
    pub(crate) name: String,
    pub(crate) architecture: String,
    pub(crate) safe_label: &'static str,
    pub(crate) used_gib: f64,
    pub(crate) safe_alloc_gib: f64,
    pub(crate) safe_ceiling_gib: f64,
    pub(crate) total_gib: f64,
    pub(crate) temp_c: u64,
    pub(crate) power_w: u64,
    pub(crate) power_limit_w: u64,
    pub(crate) util_pct: Option<u64>,
    pub(crate) memory_available: bool,
    pub(crate) pcie_label: String,
}

pub(crate) fn gpu_safe_ceiling_short_label(
    os_family: &str,
    vendor: &str,
    gpu_name: &str,
) -> &'static str {
    let vendor_low = vendor.trim().to_ascii_lowercase();
    let os_low = os_family.trim().to_ascii_lowercase();
    let name_low = gpu_name.trim().to_ascii_lowercase();
    if vendor_low == "apple"
        || os_low == "macos"
        || os_low == "darwin"
        || name_low.contains("apple")
    {
        "Metal Wired"
    } else if os_low == "linux" {
        "DRM-Safe"
    } else if os_low == "windows" {
        "WDDM-Safe"
    } else {
        match std::env::consts::OS {
            "macos" => "Metal Wired",
            "linux" => "DRM-Safe",
            _ => "WDDM-Safe",
        }
    }
}

impl RustMeshStudioApp {
    pub(crate) fn render_hardware_and_bench_tab(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        self.sync_freetoken_settings_from_snapshot(snap);
        if snap.online && self.auto_sync_saving_until.is_none_or(|until| std::time::Instant::now() >= until) {
            if let Some(enabled) = snap.fleet_models.get("auto_sync_fit_models").and_then(Value::as_bool) {
                self.auto_sync_saving_until = None;
                self.op_auto_sync_fit_models = enabled;
            }
        }
        match self.page(crate::NavTab::HardwareAndBench) {
            crate::Page::Trial => self.trial.render(ui, &self.backend, snap),
            crate::Page::Library => self.render_cluster_model_sync_card(ui, snap),
            crate::Page::Devices => self.render_devices(ui, snap),
            crate::Page::Benchmarks => self.render_benchmarks(ui, snap),
            crate::Page::Engines => self.render_engines(ui, snap),
            _ => self.render_local_model_loader_card(ui, snap),
        }
    }

    fn render_engines(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        glass_card(ui, |ui| {
            let eu = &snap.engine_updates;
            let hub_b = eu.get("hub_build").and_then(Value::as_u64);
            let lat_b = eu.get("latest_build").and_then(Value::as_u64);
            let staged_tag = eu.get("staged_tag").and_then(Value::as_str).filter(|s| !s.is_empty());
            let staged_b = eu.get("staged_build").and_then(Value::as_u64)
                .filter(|n| staged_tag.is_some_and(|tag| tag.strip_prefix('b').and_then(|v| v.parse().ok()) == Some(*n)));
            let latest_tag = eu.pointer("/latest_release/tag_name").and_then(Value::as_str);
            let verify_existing = staged_b.is_some_and(|sb| lat_b.is_none_or(|lb| sb >= lb));
            let staged_dir = eu
                .pointer("/staged_engine/staged_dir")
                .and_then(Value::as_str);
            let upg_avail = eu.get("upgrade_available").and_then(Value::as_bool).unwrap_or(false);
            let gpu_busy = eu
                .get("gpu_busy_recommend_stage_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let incompat_cnt = eu
                .get("incompatible_model_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let bk = eu
                .get("hub_backend")
                .and_then(Value::as_str)
                .unwrap_or("backend unavailable");
            let upgrade_in_flight = self.backend.is_path_in_flight("/v1/rustmesh/engines/upgrade");
            let check_in_flight = self.backend.is_path_in_flight("/v1/rustmesh/engines/updates");

            section_title(
                ui,
                "Inference engines",
                "Manage engine versions across your devices.",
            );

            if !snap.online || eu.as_object().is_none_or(|data| data.is_empty()) {
                ui.label(RichText::new("Engine status unavailable. Connect to the hub to inspect or update engines.").color(TEXT_MUTED));
                ui.horizontal_wrapped(|ui| {
                    ui.add_enabled(false, egui::Button::new("Stage latest"));
                    ui.add_enabled(false, egui::Button::new("Activate and sync"));
                });
                return;
            }

            let skew_detected = eu
                .get("fleet_skew")
                .and_then(|s| s.get("skew_detected"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let outdated_skew_nodes: Vec<&str> = eu
                .get("fleet_skew")
                .and_then(|s| s.get("outdated_nodes"))
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();

            ui.horizontal_wrapped(|ui| {
                let cur_lbl = hub_b
                    .map(|b| format!("Hub: b{b} ({bk})"))
                    .unwrap_or_else(|| "Hub build unavailable".to_string());
                badge(ui, &cur_lbl, TEXT_MUTED);
                if let Some(lb) = lat_b {
                    badge(ui, &format!("Latest: b{lb}"), TEXT_MUTED);
                    if upg_avail {
                        let status_lbl = if gpu_busy {
                            "Upgrade Available · GPU Busy"
                        } else {
                            "Upgrade Available"
                        };
                        badge(
                            ui,
                            status_lbl,
                            if gpu_busy { STATE_WARN } else { BRAND_COPPER },
                        );
                    } else if hub_b.is_some_and(|build| build >= lb) {
                        badge(ui, "Up to date", STATE_OK);
                    } else {
                        badge(ui, "Installed build unavailable", TEXT_MUTED);
                    }
                } else if gpu_busy {
                    badge(ui, "GPU workload active", STATE_WARN);
                }
                if let Some(sb) = staged_b {
                    badge(ui, &format!("Staged build b{sb}"), STATE_OK);
                }
                if upgrade_in_flight {
                    badge(ui, "Verifying & Staging...", BRAND_COPPER);
                }
                if incompat_cnt > 0 {
                    badge(
                        ui,
                        &format!("{incompat_cnt} Model(s) Need Newer Build"),
                        STATE_WARN,
                    );
                }
            });
            if skew_detected {
                ui.add_space(3.0);
                let skew_note = if outdated_skew_nodes.is_empty() {
                    "Fleet build skew detected across RPC peers; stage and sync peers when idle.".to_string()
                } else {
                    format!("Build skew: {}", outdated_skew_nodes.join(", "))
                };
                ui.label(RichText::new(skew_note).color(TEXT_DIM).size(10.5));
            }

            ui.add_space(6.0);
            let stage_lbl = if upgrade_in_flight {
                "Staging & Verifying..."
            } else if let Some(sb) = staged_b {
                if lat_b.is_none_or(|lb| sb >= lb) {
                    "Verify staged build"
                } else {
                    "Stage newer build"
                }
            } else {
                "Stage latest"
            };
            let activate_lbl = if let Some(sb) = staged_b {
                format!("Activate b{sb} and sync")
            } else {
                "Update hub and sync".to_string()
            };
            ui.horizontal_wrapped(|ui| {
                if check_in_flight {
                    ui.add(egui::Spinner::new().size(13.0));
                }
                if ui
                    .add_enabled(
                        snap.online && !upgrade_in_flight,
                        egui::Button::new(stage_lbl),
                    )
                    .on_hover_text(
                        "Downloads, SHA-256 verifies, and smoke-tests the latest build in staging without touching running GPUs",
                    )
                    .on_disabled_hover_text("Start the Hub daemon first to stage verified engine builds.")
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Stage Engine Upgrade".into(),
                        path: "/v1/rustmesh/engines/upgrade".into(),
                        body: json!({
                            "tag": if verify_existing { staged_tag } else { latest_tag },
                            "stage_only": true,
                            "include_peers": true
                        }),
                        headers: vec![],
                    });
                }
                if ui
                    .add_enabled(
                        snap.online && eu.get("gpu_busy_recommend_stage_only").and_then(Value::as_bool) == Some(false) && !upgrade_in_flight,
                        egui::Button::new(activate_lbl),
                    )
                    .on_hover_text(
                        "Activate the selected engine and sync connected peers. Rollback protection remains enabled.",
                    )
                    .on_disabled_hover_text(
                        "Activation requires confirmed idle GPUs and no engine operation in progress.",
                    )
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Upgrade Engine + Peers".into(),
                        path: "/v1/rustmesh/engines/upgrade".into(),
                        body: json!({
                            "tag": if staged_b.is_some() { staged_tag } else { latest_tag },
                            "stage_only": false,
                            "include_peers": true
                        }),
                        headers: vec![],
                    });
                }
                if upgrade_in_flight {
                    ui.add(egui::Spinner::new().size(13.0));
                }
            });
            if upgrade_in_flight {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Downloading, SHA-256 verifying, GPU smoke-testing, and syncing QUIC peers in background...",
                    )
                    .color(BRAND_COPPER)
                    .size(11.0),
                );
            } else if let Some(sb) = staged_b {
                ui.add_space(4.0);
                let loc = staged_dir.unwrap_or("location unavailable");
                ui.label(
                    RichText::new(format!(
                        "Build b{sb} is staged at {loc}. Activate it when the selected GPUs are idle."
                    ))
                    .color(STATE_OK)
                    .size(11.0),
                );
            } else if let Some(out) = self
                .backend
                .last_outcome_snapshot(Duration::from_secs(30))
                .filter(|o| o.path == "/v1/rustmesh/engines/upgrade")
            {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(&out.message)
                        .color(if out.ok { STATE_OK } else { STATE_ERR })
                        .size(11.0),
                );
            } else if gpu_busy {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "A GPU workload is running. You can stage an update now and activate it after the workload finishes.",
                    )
                    .color(STATE_WARN)
                    .size(11.0),
                );
            }
        });

        ui.add_space(10.0);
        glass_card(ui, |ui| {
            section_title(
                ui,
                "Discovered inference engines",
                "Live backends detected on the Hub host and measured active worker throughput",
            );
            if !snap.online {
                ui.label(
                    RichText::new("Connect to the hub to inspect detected inference engines.")
                        .color(TEXT_MUTED)
                        .size(11.5),
                );
                return;
            }
            let avail = snap
                .compute_state
                .get("available_engines")
                .unwrap_or(&Value::Null);
            let engine_rows: [(&str, &str, &str, &str); 7] = [
                (
                    "llama_server",
                    "llama.cpp",
                    "MIT",
                    "QUIC RPC multi-PC splits, FlashAttention, unified KV, DFlash2/MTP",
                ),
                (
                    "tundra",
                    "Tundra (Ampere sm_86/sm_80)",
                    "MIT",
                    "Zero-spill CUDA 12.8 Ampere kernels, --kv-type q4/q8/fp8, 3-tier offload",
                ),
                (
                    "mistral_rs",
                    "mistral.rs",
                    "MIT",
                    "Pure-Rust Candle/CUDA/Metal continuous batching & PagedAttention ISQ",
                ),
                (
                    "freetoken",
                    "FreeToken (q* MoE)",
                    "Apache-2.0",
                    "Bandwidth-adaptive GPU + host RAM MoE expert co-execution",
                ),
                (
                    "strata",
                    "Strata",
                    "MIT",
                    "4-tier dynamic MoE experts, DMTP-5 & elastic 128K-1M context",
                ),
                (
                    "mlx_jaccl",
                    "Apple MLX / JACCL",
                    "MIT",
                    "Apple Silicon unified Metal & Thunderbolt 5 RDMA tensor parallelism",
                ),
                (
                    "rustmesh_native",
                    "RustMesh Native",
                    "Apache-2.0",
                    "Zero-dependency built-in pure-Rust GGUF runtime",
                ),
            ];
            egui::Grid::new("studio_discovered_engines_grid")
                .num_columns(4)
                .spacing([14.0, 6.0])
                .show(ui, |ui| {
                    for (key, label, license, caps) in engine_rows {
                        let entry = avail.get(key).unwrap_or(&Value::Null);
                        let is_avail = entry
                            .get("available")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let built_in = entry
                            .get("built_in")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let wsl_only = is_avail
                            && entry.get("native_binary").and_then(Value::as_bool) == Some(false)
                            && entry.get("wsl2_cuda_bridge_ready").and_then(Value::as_bool)
                                == Some(true);
                        let ver = entry
                            .get("installed_version")
                            .and_then(Value::as_str)
                            .or_else(|| {
                                entry
                                    .get("build_number")
                                    .and_then(Value::as_u64)
                                    .map(|_| "")
                            });
                        ui.label(RichText::new(label).strong().color(TEXT_PRIMARY).size(11.5));
                        if built_in {
                            badge(ui, "Built-in", ACCENT_CYAN);
                        } else if wsl_only {
                            badge(ui, "WSL2 CUDA ready", ACCENT_CYAN);
                        } else if is_avail {
                            let tag = if let Some(b) = entry.get("build_number").and_then(Value::as_u64) {
                                format!("Detected · b{b}")
                            } else if let Some(v) = ver.filter(|s| !s.is_empty()) {
                                format!("Detected · {v}")
                            } else {
                                "Detected".to_string()
                            };
                            badge(ui, &tag, STATE_OK);
                        } else {
                            badge(ui, "Not installed", TEXT_DIM);
                        }
                        badge(ui, license, TEXT_MUTED);
                        ui.label(RichText::new(caps).color(TEXT_MUTED).size(11.0));
                        ui.end_row();
                    }
                });

            if let Some(workers) = snap.compute_state.get("workers").and_then(Value::as_array) {
                if !workers.is_empty() {
                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("Live running workers (measured telemetry)")
                            .strong()
                            .color(TEXT_PRIMARY)
                            .size(11.5),
                    );
                    ui.add_space(4.0);
                    for w in workers {
                        let wid = w.get("worker_id").and_then(Value::as_str).unwrap_or("worker");
                        let eng = w.get("engine").and_then(Value::as_str).unwrap_or("unknown");
                        let ready = w.get("ready").and_then(Value::as_bool).unwrap_or(false);
                        let tps = w
                            .pointer("/live_metrics/decode_tok_s")
                            .and_then(Value::as_f64)
                            .filter(|v| *v > 0.0);
                        ui.horizontal_wrapped(|ui| {
                            badge(ui, eng, ACCENT_CYAN);
                            ui.label(RichText::new(wid).monospace().size(11.0));
                            badge(
                                ui,
                                if ready { "Ready" } else { "Starting" },
                                if ready { STATE_OK } else { STATE_WARN },
                            );
                            if let Some(rate) = tps {
                                badge(ui, &format!("{rate:.1} tok/s"), STATE_OK);
                            }
                        });
                    }
                }
            }
            ui.add_space(8.0);
            if ui
                .button("Open Model Loader")
                .on_hover_text("Jump to Models & hardware > Run a model to launch or switch engines.")
                .clicked()
            {
                self.open_page(crate::NavTab::HardwareAndBench, crate::Page::Load);
            }
        });
    }

    fn render_devices(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        glass_card(ui, |ui| {
            section_title(
                ui,
                "Connected devices",
                "Available memory, hardware and sensor readings for each device.",
            );
            if !snap.online {
                ui.label(RichText::new("Hardware readings unavailable while disconnected.").color(TEXT_MUTED));
                return;
            }
            let nodes = snap
                .diagnostics
                .get("topology_nodes")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let raw_peers = snap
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

            if nodes.is_empty() {
                ui.label(
                    RichText::new("Waiting for live cluster hardware telemetry...")
                        .color(TEXT_MUTED),
                );
            } else {
                for n in &nodes {
                    let nid = n.get("node_id").and_then(Value::as_str).unwrap_or("");
                    let disp = n
                        .get("display_name")
                        .and_then(Value::as_str)
                        .unwrap_or("Node");
                    let role = n.get("role").and_then(Value::as_str).unwrap_or("peer");
                    let os = n.get("os_family").and_then(Value::as_str).unwrap_or("");
                    let bw = n
                        .get("mem_bandwidth_gbps")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let tflops = n.get("fp16_tflops").and_then(Value::as_f64).unwrap_or(0.0);
                    let rtt = n.get("rtt_ms").and_then(Value::as_f64).unwrap_or(0.0);
                    let healthy = n.get("healthy").and_then(Value::as_bool);

                    let matched_peer = raw_peers.iter().find(|p| {
                        let pnid = p
                            .pointer("/node/node_id")
                            .or_else(|| p.get("node_id"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let phost = p
                            .pointer("/node/hostname")
                            .or_else(|| p.get("hostname"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        (!nid.is_empty() && pnid.eq_ignore_ascii_case(nid))
                            || (!phost.is_empty() && phost.eq_ignore_ascii_case(disp))
                    });
                    let peer_inv = inv_peers
                        .iter()
                        .find(|p| p.get("node_id").and_then(Value::as_str) == Some(nid))
                        .and_then(|p| p.get("system_inventory"))
                        .or_else(|| matched_peer.and_then(|p| p.get("system_inventory")));

                    let gpus = extract_machine_gpus(n, role, &snap.compute_state, matched_peer, peer_inv);

                    Frame::new()
                        .fill(BG_SURFACE)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                badge(
                                    ui,
                                    if role == "hub" {
                                        "PRIMARY HUB"
                                    } else {
                                        "COMPUTE NODE"
                                    },
                                    if role == "hub" {
                                        BRAND_COPPER
                                    } else {
                                        TEXT_MUTED
                                    },
                                );
                                ui.label(
                                    RichText::new(disp).strong().color(TEXT_PRIMARY).size(13.5),
                                );
                                if !os.trim().is_empty() {
                                    badge(ui, &os.to_ascii_uppercase(), TEXT_MUTED);
                                }
                                badge(
                                    ui,
                                    &format!(
                                        "{} GPU{}",
                                        gpus.len(),
                                        if gpus.len() == 1 { "" } else { "S" }
                                    ),
                                    TEXT_MUTED,
                                );
                                badge(
                                    ui,
                                    match healthy { Some(true) => "Online", Some(false) => "Needs attention", None => "Health unavailable" },
                                    match healthy { Some(true) => STATE_OK, Some(false) => STATE_WARN, None => TEXT_MUTED },
                                );
                                if let Some(mp) = matched_peer {
                                    let (stale, age_s) = compute_peer_staleness(mp);
                                    if stale {
                                        let stale_s = rustmesh_core::PEER_HEARTBEAT_STALE_SECS;
                                        let lbl = age_s
                                            .map(|a| format!("STALE ({a}s)"))
                                            .unwrap_or_else(|| format!("STALE (>{stale_s}s)"));
                                        badge(ui, &lbl, STATE_WARN);
                                    } else if let Some(a) = age_s {
                                        badge(ui, &format!("HB {a}s"), STATE_OK);
                                    }
                                }
                                if n.get("stale").and_then(Value::as_bool) == Some(true)
                                    || matched_peer.is_some_and(|peer| compute_peer_staleness(peer).0) {
                                    ui.label(RichText::new("Current hardware readings unavailable. Waiting for a fresh heartbeat.").color(TEXT_MUTED));
                                    return;
                                }
                                let mut metric_parts: Vec<String> = Vec::new();
                                if bw > 0.05 {
                                    metric_parts.push(format!("BW: {bw:.0} GB/s"));
                                }
                                if tflops > 0.05 {
                                    metric_parts.push(format!("FP16: {tflops:.1} TFLOPS"));
                                }
                                if role == "hub" {
                                    metric_parts.push("Local Host".to_string());
                                } else if rtt > 0.005 {
                                    metric_parts.push(format!("RTT: {rtt:.2} ms"));
                                }
                                if !metric_parts.is_empty() {
                                    ui.label(
                                        RichText::new(metric_parts.join("  ·  "))
                                            .color(TEXT_MUTED)
                                            .size(11.0),
                                    );
                                }
                            });

                            ui.add_space(5.0);
                            for g in &gpus {
                                render_single_gpu_row(ui, g, role == "hub");
                                ui.add_space(3.0);
                            }

                            if let Some(inv) = peer_inv {
                                let cpu = inv
                                    .get("cpu_model")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .trim();
                                let ram_gb = inv
                                    .get("total_ram_mib")
                                    .and_then(Value::as_f64)
                                    .unwrap_or(0.0)
                                    / 1024.0;
                                let ssd_gb = inv
                                    .get("shard_cache_free_gb")
                                    .and_then(Value::as_f64)
                                    .unwrap_or(0.0);
                                let mut host_parts: Vec<String> = Vec::new();
                                if !cpu.is_empty() {
                                    host_parts.push(format!("Host: {cpu}"));
                                }
                                if ram_gb > 0.05 {
                                    host_parts.push(format!("{ram_gb:.0} GB RAM"));
                                }
                                if ssd_gb > 0.05 {
                                    host_parts.push(format!("{ssd_gb:.0} GB shard cache free"));
                                }
                                if !host_parts.is_empty() {
                                    ui.label(
                                        RichText::new(host_parts.join("  ·  "))
                                            .color(TEXT_DIM)
                                            .size(11.0),
                                    );
                                }
                            } else if role == "hub" {
                                let hub_cores = snap
                                    .compute_state
                                    .pointer("/local_host/cpu_logical_cores")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0);
                                let hub_ram = snap
                                    .compute_state
                                    .pointer("/local_host/total_ram_mib")
                                    .and_then(Value::as_f64)
                                    .unwrap_or(0.0)
                                    / 1024.0;
                                let hub_free_ram = snap
                                    .compute_state
                                    .pointer("/local_host/elastic_moe_safe_free_ram_mib")
                                    .and_then(Value::as_f64)
                                    .unwrap_or(0.0)
                                    / 1024.0;
                                if hub_ram > 0.05 {
                                    let ram_detail = if hub_free_ram > 0.05 {
                                        format!("{hub_ram:.0} GB RAM ({hub_free_ram:.0} GB safe Elastic MoE tier)")
                                    } else {
                                        format!("{hub_ram:.0} GB RAM")
                                    };
                                    let host_line = if hub_cores > 0 {
                                        format!("Host: {hub_cores} logical CPU cores  ·  {ram_detail}")
                                    } else {
                                        format!("Host: {ram_detail}")
                                    };
                                    ui.label(
                                        RichText::new(host_line)
                                            .color(TEXT_DIM)
                                            .size(11.0),
                                    );
                                }
                            }
                        });
                    ui.add_space(5.0);
                }
            }

            if let Some(hub_tune) = snap.hardware_matrix.get("active_hub_tuning") {
                let backend = hub_tune
                    .get("recommended_backend")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let kv = hub_tune
                    .get("recommended_kv_quant")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let ver = hub_tune
                    .get("verification_status")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let env_cnt = hub_tune
                    .get("env_vars")
                    .and_then(Value::as_object)
                    .map(|m| m.len())
                    .unwrap_or(0);
                let drv = hub_tune
                    .pointer("/recommended_driver_firmware/primary_driver_stack")
                    .and_then(Value::as_str)
                    .unwrap_or("");

                if !backend.is_empty() {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Recommended launch settings")
                                .color(TEXT_DIM)
                                .size(11.5),
                        );
                        badge(ui, backend, TEXT_MUTED);
                        if !kv.is_empty() {
                            badge(ui, &format!("KV cache · {kv}"), TEXT_MUTED);
                        }
                        badge(ui, &format!("{env_cnt} Auto Env Vars"), TEXT_MUTED);

                        if !ver.is_empty() {
                            badge(
                                ui,
                                if ver == "LIVE_VERIFIED" {
                                    "LIVE VERIFIED"
                                } else {
                                    "COMMUNITY VERIFY"
                                },
                                if ver == "LIVE_VERIFIED" {
                                    STATE_OK
                                } else {
                                    STATE_WARN
                                },
                            );
                        }
                    });
                    if !drv.is_empty() {
                        ui.label(
                            RichText::new(format!("Matched Driver / Firmware: {drv}"))
                                .color(TEXT_MUTED)
                                .size(11.0),
                        );
                    }
                }
            }
        });
    }

    fn render_benchmarks(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        glass_card(ui, |ui| {
            section_title(
                ui,
                "Performance",
                "Measure response time, generation speed and reported power across loaded models.",
            );
            ui.add_space(4.0);

            let bench_in_flight = self.backend.is_path_in_flight("/v1/rustmesh/benchmark/run");
            let bench_report = snap
                .benchmark
                .get("last_benchmark")
                .filter(|v| !v.is_null())
                .unwrap_or(&snap.benchmark);
            let bench_ts = bench_report
                .get("benchmarked_at_utc")
                .and_then(Value::as_str)
                .unwrap_or("");
            let tested_n = bench_report
                .get("tested_targets")
                .and_then(Value::as_u64);
            let passed_n = bench_report
                .get("passed_targets")
                .and_then(Value::as_u64);

            ui.horizontal_wrapped(|ui| {
                let btn_lbl = if bench_in_flight {
                    "Measuring performance…"
                } else {
                    "Run benchmark"
                };
                if ui
                    .add_enabled(
                        snap.online && !bench_in_flight,
                        primary_button(btn_lbl),
                    )
                    .on_disabled_hover_text(if bench_in_flight {
                        "Benchmark run in flight across active warm cluster targets..."
                    } else {
                        "Start the Hub daemon first to benchmark online nodes."
                    })
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Live Cluster Benchmark".into(),
                        path: "/v1/rustmesh/benchmark/run".into(),
                        body: json!({ "max_tokens": 96 }),
                        headers: vec![],
                    });
                }
                if bench_in_flight {
                    ui.add(egui::Spinner::new().size(15.0));
                }
                if let Some((tested_n, passed_n)) = tested_n.zip(passed_n).filter(|(tested, _)| *tested > 0) {
                    badge(
                        ui,
                        &format!("{passed_n}/{tested_n} targets measured"),
                        if passed_n == tested_n { STATE_OK } else { STATE_WARN },
                    );
                }
                if !bench_ts.is_empty() {
                    badge(ui, &format_benchmark_age_badge(bench_ts), TEXT_MUTED);
                }
            });

            ui.add_space(6.0);
            if let Some(runs) = bench_report.get("runs").and_then(Value::as_array) {
                if runs.is_empty() {
                    let msg = bench_report
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("No results returned. Check the running models in Run a model before trying again.");
                    ui.label(RichText::new(msg).color(STATE_WARN));
                }
                for r in runs {
                    let nid = r.get("node_id").and_then(Value::as_str).unwrap_or("target");
                    let model = r.get("model").and_then(Value::as_str).unwrap_or("model");
                    let ok = r.get("ok").and_then(Value::as_bool).unwrap_or(true);
                    let target_kind = r
                        .get("target_kind")
                        .and_then(Value::as_str)
                        .map(humanize_route_mode)
                        .unwrap_or_else(|| "Direct Worker".to_string());
                    let topo_arr = snap
                        .diagnostics
                        .get("topology_nodes")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    let label_inputs: Vec<(String, String, String)> = topo_arr
                        .iter()
                        .map(|n| {
                            let id = n.get("node_id").and_then(Value::as_str).unwrap_or("").to_string();
                            let dn = n
                                .get("display_name")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .unwrap_or(&id)
                                .to_string();
                            let gpu = n.get("gpu_model").and_then(Value::as_str).unwrap_or("").to_string();
                            (id, dn, gpu)
                        })
                        .collect();
                    let disambig_labels = crate::theme::disambiguate_peer_labels(&label_inputs);
                    let resolve_friendly_node = |raw_id: &str| -> String {
                        for (idx, n) in topo_arr.iter().enumerate() {
                            if n.get("node_id").and_then(Value::as_str) == Some(raw_id)
                                || n.get("rpc_tunnel").and_then(Value::as_str) == Some(raw_id)
                            {
                                if let Some(lbl) = disambig_labels.get(idx).filter(|s| !s.trim().is_empty()) {
                                    return lbl.clone();
                                }
                            }
                        }
                        if snap
                            .compute_state
                            .get("node_id")
                            .and_then(Value::as_str)
                            == Some(raw_id)
                        {
                            if let Some(host) = snap
                                .compute_state
                                .pointer("/local_host/hostname")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                            {
                                return host.to_string();
                            }
                        }
                        raw_id.to_string()
                    };
                    let mut node_names: Vec<String> = r
                        .get("participating_nodes")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .map(&resolve_friendly_node)
                                .collect()
                        })
                        .unwrap_or_default();
                    if node_names.is_empty() {
                        node_names.push(resolve_friendly_node(nid));
                    }
                    if let Some(rpc_arr) = r.get("rpc_peers").and_then(Value::as_array) {
                        for ep in rpc_arr.iter().filter_map(Value::as_str) {
                            let peer_name = resolve_friendly_node(ep);
                            if !peer_name.is_empty()
                                && peer_name != ep
                                && !node_names.iter().any(|existing| existing == &peer_name)
                            {
                                node_names.push(peer_name);
                            }
                        }
                    }
                    let participating = node_names.join(" + ");
                    let engine = r
                        .get("engine")
                        .or_else(|| r.get("backend"))
                        .and_then(Value::as_str)
                        .unwrap_or("");

                    Frame::new()
                        .fill(BG_SURFACE)
                        .stroke(Stroke::new(
                            1.0_f32,
                            if ok { BORDER_SUBTLE } else { STATE_ERR },
                        ))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            if r.get("ok").and_then(Value::as_bool).is_none() {
                                ui.label(RichText::new("Benchmark result unavailable").color(TEXT_MUTED));
                                return;
                            }
                            if !ok {
                                let err =
                                    r.get("error").and_then(Value::as_str).unwrap_or("failed");
                                ui.horizontal_wrapped(|ui| {
                                    badge(ui, &participating, STATE_WARN);
                                    badge(ui, &target_kind, TEXT_DIM);
                                    ui.label(RichText::new(model).strong().color(TEXT_PRIMARY));
                                    badge(ui, &format!("ERR: {err}"), STATE_ERR);
                                });
                                return;
                            }
                            let ttft_ms = measured_rate(r.get("ttft_ms"))
                                .filter(|_| r["ttft_source"] == "first_streamed_output");
                            let elapsed_ms = measured_rate(r.get("elapsed_ms"));
                            let pp = measured_rate(r.get("prompt_tok_s"))
                                .filter(|_| r["prompt_rate_source"] == "engine_timings");
                            let tg = measured_rate(r.get("decode_tok_s"))
                                .filter(|_| r["decode_rate_source"] == "engine_timings");
                            let output = measured_rate(r.get("output_tok_s"))
                                .filter(|_| r["output_rate_source"] == "reported_completion_tokens_over_response_wall_time");
                            let load_w = r.get("load_power_w").or_else(|| r.get("gpu_power_w"))
                                .and_then(Value::as_f64).filter(|value| value.is_finite() && *value >= 0.0);
                            let power_src = r
                                .get("power_source")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let tpj = measured_rate(r.get("tok_per_joule"))
                                .filter(|_| r["measurement_version"] == 2);
                            let token_usage = r.get("prompt_tokens").and_then(Value::as_u64)
                                .zip(r.get("completion_tokens").and_then(Value::as_u64));
                            ui.horizontal_wrapped(|ui| {
                                badge(ui, &participating, TEXT_PRIMARY);
                                badge(ui, &target_kind, TEXT_DIM);
                                if !engine.is_empty() {
                                    badge(ui, engine, TEXT_DIM);
                                }
                                ui.label(
                                    RichText::new(model)
                                        .strong()
                                        .color(TEXT_PRIMARY)
                                        .size(14.0),
                                );
                            });
                            ui.add_space(8.0);
                            let measurements = [
                                ("Decode", tg, "tok/s", BRAND_COPPER),
                                ("Prompt processing", pp, "tok/s", TEXT_PRIMARY),
                                ("Time to first token", ttft_ms, "ms", TEXT_PRIMARY),
                                ("Output throughput", output, "tok/s", TEXT_PRIMARY),
                                ("Request elapsed", elapsed_ms, "ms", TEXT_PRIMARY),
                            ];
                            let cols = responsive_cols(ui.available_width(), 185.0, 3);
                            for row in measurements.chunks(cols) {
                                ui.columns(row.len(), |cols| {
                                    for (col, &(label, rate, unit, colour)) in cols.iter_mut().zip(row) {
                                        performance_reading(col, label, rate, unit, colour);
                                    }
                                });
                                ui.add_space(8.0);
                            }
                            ui.label(RichText::new("Output throughput includes the complete request. Decode and prompt rates describe their separate engine phases.")
                                .color(TEXT_DIM).size(11.5));
                            let source = r.get("timing_source").and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .map(|s| s.replace('_', " "))
                                .unwrap_or_else(|| "Timing provenance unavailable".to_owned());
                            ui.label(RichText::new(source).color(TEXT_MUTED).size(11.5));
                            let mut detail_parts: Vec<String> = Vec::new();
                            if let Some(load_w) = load_w {
                                let pwr_str = if power_src.is_empty() {
                                    format!("{load_w:.0}W")
                                } else {
                                    format!("{load_w:.0}W ({power_src})")
                                };
                                detail_parts.push(format!("Reported GPU power {pwr_str}"));
                            } else {
                                detail_parts.push("Power sensor unavailable".to_string());
                            }
                            if let Some(tpj) = tpj {
                                detail_parts.push(format!("GPU efficiency estimate {tpj:.3} tok/J · host energy excluded"));
                            }
                            detail_parts.push(token_usage.map_or_else(
                                || "Token usage unavailable".to_string(),
                                |(prompt, completion)| format!("{prompt} prompt tokens · {completion} generated tokens"),
                            ));
                            ui.label(
                                RichText::new(detail_parts.join("  ·  "))
                                    .color(TEXT_DIM)
                                    .size(11.0),
                            );
                        });
                    ui.add_space(4.0);
                }
            } else {
                ui.label(
                    RichText::new(
                        "No benchmark captured. Load a model, then run a benchmark to measure it.",
                    )
                    .color(TEXT_MUTED),
                );
            }
        });
    }
}

pub(crate) fn extract_machine_gpus(
    topo_node: &Value,
    role: &str,
    compute_state: &Value,
    matched_peer: Option<&Value>,
    peer_inv: Option<&Value>,
) -> Vec<GpuCardDisplay> {
    let node_os = topo_node
        .get("os_family")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            matched_peer.and_then(|p| {
                p.pointer("/node/os_family")
                    .or_else(|| p.get("os_family"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
            })
        })
        .or_else(|| {
            (role == "hub")
                .then(|| {
                    compute_state
                        .get("os_family")
                        .or_else(|| compute_state.pointer("/local_host/os_family"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                })
                .flatten()
        })
        .unwrap_or(std::env::consts::OS);

    let gpu_array = if role == "hub" {
        topo_node
            .get("gpus")
            .and_then(Value::as_array)
            .or_else(|| compute_state.pointer("/local_gpu/gpus").and_then(Value::as_array))
            .or_else(|| compute_state.get("local_gpus").and_then(Value::as_array))
    } else {
        topo_node
            .get("gpus")
            .and_then(Value::as_array)
            .or_else(|| matched_peer.and_then(|p| p.get("gpus").and_then(Value::as_array)))
            .or_else(|| {
                matched_peer.and_then(|p| p.pointer("/node/gpus").and_then(Value::as_array))
            })
            .or_else(|| peer_inv.and_then(|inv| inv.get("gpus").and_then(Value::as_array)))
    };

    let node_pcie = topo_node
        .get("pcie_link")
        .and_then(Value::as_str)
        .unwrap_or("n/a");
    let node_power_limit_w = parse_power_limit_watts(
        topo_node
            .get("power_limit")
            .and_then(Value::as_str)
            .unwrap_or(""),
    )
    .or_else(|| {
        matched_peer.and_then(|p| p.get("gpu_power_limit_w").and_then(Value::as_u64))
    })
    .unwrap_or(0);

    if let Some(arr) = gpu_array.filter(|a| !a.is_empty()) {
        let mut out = Vec::with_capacity(arr.len());
        for (idx, g) in arr.iter().enumerate() {
            let gpu_idx = g
                .get("index")
                .or_else(|| g.get("gpu_index"))
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(idx);
            let name = g
                .get("name")
                .or_else(|| g.get("device"))
                .or_else(|| g.get("gpu_model"))
                .or_else(|| g.get("model"))
                .and_then(Value::as_str)
                .unwrap_or("GPU")
                .to_string();
            let arch = g
                .get("architecture")
                .or_else(|| g.get("arch"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| infer_gpu_arch_tag(&name));
            let total_mib = g
                .get("total_vram_mib")
                .or_else(|| g.get("total_mib"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let free_mib = g
                .get("free_vram_mib")
                .or_else(|| g.get("free_mib"))
                .or_else(|| g.get("usable_vram_mib"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let used = g.get("used_vram_mib").or_else(|| g.get("used_mib"))
                .and_then(Value::as_f64).or_else(|| {
                    let free = g.get("free_vram_mib").or_else(|| g.get("free_mib"))
                        .and_then(Value::as_f64)?;
                    (total_mib > 0.0).then(|| (total_mib - free).max(0.0))
                });
            let used_mib = used.unwrap_or(0.0);
            let vendor = g.get("vendor").and_then(Value::as_str).unwrap_or("");
            let safe_label = gpu_safe_ceiling_short_label(node_os, vendor, &name);
            let safe_alloc_mib = g
                .get("wddm_safe_mib")
                .or_else(|| g.get("wddm_safe_allocatable_mib"))
                .or_else(|| g.get("safe_allocatable_mib"))
                .or_else(|| g.get("usable_vram_mib"))
                .and_then(Value::as_f64)
                .unwrap_or(free_mib)
                .max(0.0);
            let safe_ceiling_mib = g
                .get("wddm_watermark_mib")
                .and_then(Value::as_f64)
                .filter(|&v| v > 0.0)
                .unwrap_or_else(|| (used_mib + safe_alloc_mib).min(total_mib.max(safe_alloc_mib)));
            let temp_c = g
                .get("temperature_c")
                .or_else(|| g.get("temp_c"))
                .or_else(|| g.get("gpu_temp_c"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let power_w = g
                .get("power_draw_w")
                .or_else(|| g.get("gpu_power_w"))
                .or_else(|| g.get("power_w"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let power_limit_w = g
                .get("power_limit_w")
                .or_else(|| g.get("gpu_power_limit_w"))
                .or_else(|| g.get("max_power_w"))
                .and_then(Value::as_u64)
                .unwrap_or(node_power_limit_w);
            let util_pct = g.get("utilization_gpu_pct").or_else(|| g.get("utilization_pct"))
                .or_else(|| g.get("util_pct")).or_else(|| g.get("gpu_util_pct"))
                .and_then(Value::as_u64).filter(|value| *value <= 100);
            let pcie_label = g
                .get("pcie_link")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .or_else(|| {
                    let gcur = g.get("pcie_gen_cur").or_else(|| g.get("pcie_gen")).and_then(Value::as_u64)?;
                    let wcur = g.get("pcie_width_cur").or_else(|| g.get("pcie_width")).and_then(Value::as_u64)?;
                    if gcur > 0 && wcur > 0 {
                        Some(format!("Gen{gcur} x{wcur}"))
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| node_pcie.to_string());

            out.push(GpuCardDisplay {
                index: gpu_idx,
                name,
                architecture: arch,
                safe_label,
                used_gib: used_mib / 1024.0,
                safe_alloc_gib: safe_alloc_mib / 1024.0,
                safe_ceiling_gib: safe_ceiling_mib / 1024.0,
                total_gib: total_mib / 1024.0,
                temp_c,
                power_w,
                power_limit_w,
                util_pct,
                memory_available: total_mib > 0.0 && used.is_some(),
                pcie_label,
            });
        }
        return out;
    }

    // Fallback single-GPU card synthesized from node / local_gpu telemetry
    let name = topo_node
        .get("gpu_model")
        .and_then(Value::as_str)
        .unwrap_or("GPU")
        .to_string();
    let total_mib = topo_node
        .get("total_vram_mib")
        .and_then(Value::as_f64)
        .or_else(|| {
            (role == "hub")
                .then(|| compute_state.pointer("/local_gpu/total_mib").and_then(Value::as_f64))
                .flatten()
        })
        .unwrap_or(0.0);
    let usable_mib = topo_node
        .get("usable_vram_mib")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let used = topo_node.get("used_vram_mib").and_then(Value::as_f64)
        .or_else(|| (role == "hub").then(|| compute_state.pointer("/local_gpu/used_mib")
            .and_then(Value::as_f64)).flatten())
        .or_else(|| {
            let free = topo_node.get("free_vram_mib").and_then(Value::as_f64)?;
            (total_mib > 0.0).then(|| (total_mib - free).max(0.0))
        });
    let used_mib = used.unwrap_or(0.0);
    let safe_alloc_mib = if role == "hub" {
        compute_state
            .pointer("/local_gpu/wddm_safe_mib")
            .or_else(|| compute_state.pointer("/local_gpu/wddm_safe_allocatable_mib"))
            .or_else(|| compute_state.pointer("/local_gpu/safe_allocatable_mib"))
            .and_then(Value::as_f64)
            .unwrap_or(usable_mib)
            .max(0.0)
    } else {
        matched_peer
            .and_then(|p| {
                p.pointer("/node/wddm_safe_mib")
                    .or_else(|| p.get("wddm_safe_mib"))
                    .or_else(|| p.pointer("/node/safe_allocatable_mib"))
                    .or_else(|| p.get("safe_allocatable_mib"))
                    .and_then(Value::as_f64)
            })
            .unwrap_or(usable_mib)
            .max(0.0)
    };
    let safe_ceiling_mib = if role == "hub" {
        compute_state
            .pointer("/local_gpu/wddm_watermark_mib")
            .and_then(Value::as_f64)
            .filter(|&v| v > 0.0)
            .unwrap_or_else(|| (used_mib + safe_alloc_mib).min(total_mib.max(safe_alloc_mib)))
    } else {
        (used_mib + safe_alloc_mib).min(total_mib.max(safe_alloc_mib))
    };
    let fallback_vendor = if role == "hub" {
        compute_state
            .pointer("/local_gpu/vendor")
            .and_then(Value::as_str)
            .unwrap_or("")
    } else {
        ""
    };
    let safe_label = gpu_safe_ceiling_short_label(node_os, fallback_vendor, &name);

    vec![GpuCardDisplay {
        index: 0,
        architecture: infer_gpu_arch_tag(&name),
        name,
        safe_label,
        used_gib: used_mib / 1024.0,
        safe_alloc_gib: safe_alloc_mib / 1024.0,
        safe_ceiling_gib: safe_ceiling_mib / 1024.0,
        total_gib: total_mib.max(usable_mib) / 1024.0,
        temp_c: topo_node
            .get("gpu_temp_c")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        power_w: topo_node
            .get("gpu_power_w")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        power_limit_w: node_power_limit_w,
        util_pct: topo_node.get("utilization_gpu_pct")
            .or_else(|| topo_node.get("gpu_util_pct"))
            .and_then(Value::as_u64).filter(|value| *value <= 100),
        memory_available: total_mib > 0.0 && used.is_some(),
        pcie_label: node_pcie.to_string(),
    }]
}

fn render_single_gpu_row(ui: &mut Ui, g: &GpuCardDisplay, is_hub: bool) {
    let temp_col = if g.temp_c >= 78 {
        STATE_ERR
    } else if g.temp_c >= 68 {
        STATE_WARN
    } else {
        STATE_OK
    };
    Frame::new()
        .fill(BG_INSET)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(9, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                badge(
                    ui,
                    &format!("GPU {}", g.index),
                    if is_hub { BRAND_COPPER } else { TEXT_MUTED },
                );
                ui.label(
                    RichText::new(&g.name)
                        .color(TEXT_PRIMARY)
                        .strong()
                        .size(12.0),
                );
                if !g.architecture.is_empty() {
                    badge(ui, &g.architecture, TEXT_MUTED);
                }
                if g.temp_c > 0 {
                    badge(ui, &format!("{}°C", g.temp_c), temp_col);
                }
                if g.power_w > 0 || g.power_limit_w > 0 {
                    let pwr_lbl = if g.power_limit_w > 0 {
                        if g.power_w > 0 { format!("{}W / {}W", g.power_w, g.power_limit_w) }
                        else { format!("Power limit {}W", g.power_limit_w) }
                    } else {
                        format!("{}W", g.power_w)
                    };
                    badge(ui, &pwr_lbl, TEXT_MUTED);
                }
                let utilisation = g.util_pct.map_or_else(
                    || "Utilisation unavailable".to_string(), |value| format!("{value}% utilisation"),
                );
                badge(ui, &utilisation, TEXT_MUTED);
                let bus_lbl = if g.pcie_label.to_ascii_lowercase().contains("uma") {
                    g.pcie_label.clone()
                } else if g.pcie_label.trim().is_empty()
                    || g.pcie_label.eq_ignore_ascii_case("n/a")
                {
                    "Bus unavailable".to_string()
                } else {
                    format!("PCIe: {}", g.pcie_label)
                };
                ui.label(
                    RichText::new(bus_lbl)
                        .color(TEXT_DIM)
                        .size(11.0),
                );
            });

            if g.memory_available && g.total_gib > 0.05 {
                ui.add_space(4.0);
                let bar_w = ui.available_width().max(1.0);
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(bar_w, 9.0), egui::Sense::hover());
                let p = ui.painter_at(rect);
                p.rect_filled(rect, CornerRadius::same(4), BG_CANVAS);
                let used_frac = (g.used_gib / g.total_gib).clamp(0.0, 1.0) as f32;
                let safe_frac = (g.safe_ceiling_gib / g.total_gib).clamp(0.0, 1.0) as f32;
                if used_frac > 0.005 {
                    p.rect_filled(
                        Rect::from_min_size(
                            rect.min,
                            egui::vec2(bar_w * used_frac, rect.height()),
                        ),
                        CornerRadius::same(4),
                        if used_frac > safe_frac {
                            STATE_WARN
                        } else {
                            BRAND_COPPER
                        },
                    );
                }
                if safe_frac > 0.05 && safe_frac < 0.995 {
                    let tx = rect.left() + bar_w * safe_frac;
                    p.line_segment(
                        [Pos2::new(tx, rect.top() - 1.0), Pos2::new(tx, rect.bottom() + 1.0)],
                        Stroke::new(1.6_f32, BRAND_AMBER),
                    );
                }
                let avail_safe_gib = g.safe_alloc_gib;
                ui.label(
                    RichText::new(format!(
                        "Memory · {:.1} GiB used · {} {:.1} GiB available · Ceiling {:.1} GiB · {:.1} GiB total",
                        g.used_gib, g.safe_label, avail_safe_gib, g.safe_ceiling_gib, g.total_gib
                    ))
                    .color(TEXT_MUTED)
                    .size(10.5),
                );
            } else {
                ui.label(RichText::new("Memory readings unavailable").color(TEXT_MUTED).size(10.5));
            }
        });
}

fn parse_power_limit_watts(raw: &str) -> Option<u64> {
    let first = raw.split('/').next()?.trim().trim_end_matches('W').trim();
    first.parse::<u64>().ok().filter(|&v| v > 0)
}

pub(crate) fn infer_gpu_arch_tag(gpu_name: &str) -> String {
    let low = gpu_name.to_ascii_lowercase();
    if low.contains("5090") || low.contains("5080") || low.contains("5070") || low.contains("b200") {
        "Blackwell".to_string()
    } else if low.contains("4090") || low.contains("4080") || low.contains("4070") || low.contains("4060") || low.contains("l40") {
        "Ada".to_string()
    } else if low.contains("3090") || low.contains("3080") || low.contains("3070") || low.contains("3060") || low.contains("a100") || low.contains("a6000") {
        "Ampere".to_string()
    } else if low.contains("2080") || low.contains("2070") || low.contains("t4") {
        "Turing".to_string()
    } else if low.contains("1080") || low.contains("1070") || low.contains("p100") || low.contains("p40") {
        "Pascal".to_string()
    } else if low.contains("7900") || low.contains("7800") {
        "RDNA 3".to_string()
    } else if low.contains("9070") {
        "RDNA 4".to_string()
    } else if low.contains("mi300") || low.contains("mi325") {
        "CDNA 3".to_string()
    } else if low.contains("arc") {
        "Xe".to_string()
    } else if low.contains("apple")
        || low.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
            w.len() == 2 && w.starts_with('m') && w.as_bytes()[1].is_ascii_digit() && w != "m0"
        })
    {
        "Apple UMA".to_string()
    } else {
        String::new()
    }
}

fn format_benchmark_age_badge(ts_raw: &str) -> String {
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(ts_raw.trim()) {
        let local_t = dt.with_timezone(&chrono::Local).format("%H:%M:%S");
        let age_s = chrono::Utc::now()
            .signed_duration_since(dt.with_timezone(&chrono::Utc))
            .num_seconds();
        if (0..120).contains(&age_s) {
            return format!("Captured {local_t} ({age_s}s ago)");
        } else if (120..7_200).contains(&age_s) {
            return format!("Captured {local_t} ({}m ago)", age_s / 60);
        }
        return format!("Captured {local_t}");
    }
    format!("Captured {ts_raw}")
}
