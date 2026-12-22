//! Cluster Topology Canvas, KPI Telemetry Header, Per-GPU Node Inspector, and Bottleneck Advisories for RustMesh Studio.

use std::time::Duration;

use egui::{Color32, CornerRadius, Frame, Margin, RichText, Stroke, Ui};
use serde_json::Value;

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::canvas_topology::TopologyGpuSlice;
use crate::theme::{
    badge, glass_card, humanize_lane_label, humanize_route_mode, kpi_tile, paint_sparkline,
    paint_topology_canvas, performance_reading, responsive_cols, route_color, route_label,
    section_title, worker_performance,
    TopologyCanvasNode, ACCENT_CYAN, ACCENT_VIOLET, BG_CARD, BG_SURFACE,
    BORDER_SUBTLE, BRAND_COPPER, STATE_ERR, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED,
    TEXT_PRIMARY,
};
use crate::{NavTab, RustMeshStudioApp};

fn worker_for_performance(snap: &ClusterLiveSnapshot) -> Option<&Value> {
    let fresh = snap.online && snap.last_ws_frame_at
        .is_some_and(|at| at.elapsed() < Duration::from_secs(5));
    snap.compute_state.get("managed_os_workers")?.as_array()?.iter()
        .filter(|worker| worker.get("alive").and_then(Value::as_bool) != Some(false))
        .max_by_key(|worker| {
            let recent = worker.pointer("/last_completion/age_ms").and_then(Value::as_u64);
            // Select by activity and recency. A fast idle model may belong to
            // an unrelated task, and its rate says nothing about this run.
            let processing = fresh && worker["ready"] == true
                && worker["metrics_age_ms"].as_u64().is_some_and(|ms| ms < 5_000)
                && worker["live_requests_running"].as_u64().is_some_and(|count| count > 0);
            (processing, recent.is_some(), std::cmp::Reverse(recent.unwrap_or(u64::MAX)))
        })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_gpu_slice(
    g: &Value,
    fallback_idx: u32,
    fallback_name: &str,
    fallback_os: &str,
    fallback_total_mib: f64,
    fallback_free_mib: f64,
    fallback_temp_c: u64,
    fallback_power_w: u64,
    fallback_util_pct: u64,
    fallback_pcie: &str,
) -> TopologyGpuSlice {
    let index = g
        .get("index")
        .or_else(|| g.get("gpu_index"))
        .or_else(|| g.get("device_index"))
        .or_else(|| g.get("id"))
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .unwrap_or(fallback_idx);
    let name = g
        .get("name")
        .or_else(|| g.get("device"))
        .or_else(|| g.get("model"))
        .or_else(|| g.get("gpu_model"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(fallback_name)
        .to_string();
    let total_mib = g
        .get("total_vram_mib")
        .or_else(|| g.get("total_mib"))
        .or_else(|| g.get("vram_total_mib"))
        .and_then(Value::as_f64)
        .or_else(|| g.get("total_vram_gb").and_then(Value::as_f64).map(|gb| gb * 1024.0))
        .unwrap_or(fallback_total_mib)
        .max(0.0);
    let _free_mib = g
        .get("free_vram_mib")
        .or_else(|| g.get("free_mib"))
        .or_else(|| g.get("usable_vram_mib"))
        .and_then(Value::as_f64)
        .or_else(|| g.get("free_vram_gb").and_then(Value::as_f64).map(|gb| gb * 1024.0))
        .unwrap_or(fallback_free_mib)
        .max(0.0);
    let used_mib = g
        .get("used_vram_mib")
        .or_else(|| g.get("used_mib"))
        .and_then(Value::as_f64)
        .or_else(|| g.get("used_vram_gb").and_then(Value::as_f64).map(|gb| gb * 1024.0))
        .or_else(|| g.get("free_vram_mib").or_else(|| g.get("free_mib"))
            .and_then(Value::as_f64).filter(|free| total_mib > 0.0 && *free <= total_mib)
            .map(|free| total_mib - free));
    let vendor = g.get("vendor").and_then(Value::as_str).unwrap_or("");
    let safe_label =
        crate::views_hardware::gpu_safe_ceiling_short_label(fallback_os, vendor, &name);
    let safe_mib = g
        .get("wddm_safe_mib")
        .or_else(|| g.get("safe_allocatable_mib"))
        .or_else(|| g.get("wddm_safe_allocatable_mib"))
        .or_else(|| g.get("usable_vram_mib"))
        .or_else(|| g.get("safe_mib"))
        .and_then(Value::as_f64)
        .or_else(|| g.get("safe_vram_gb").and_then(Value::as_f64).map(|gb| gb * 1024.0))
        .filter(|v| v.is_finite() && *v >= 0.0);
    let temp_c = g
        .get("temp_c")
        .or_else(|| g.get("temperature_c"))
        .or_else(|| g.get("gpu_temp_c"))
        .and_then(Value::as_u64)
        .unwrap_or(fallback_temp_c);
    let power_w = g
        .get("power_w")
        .or_else(|| g.get("power_draw_w"))
        .or_else(|| g.get("gpu_power_w"))
        .and_then(Value::as_u64)
        .unwrap_or(fallback_power_w);
    let util_pct = g
        .get("utilization_gpu_pct")
        .or_else(|| g.get("util_pct"))
        .or_else(|| g.get("utilization_pct"))
        .or_else(|| g.get("gpu_util_pct"))
        .and_then(Value::as_u64)
        .or_else(|| (fallback_util_pct > 0).then_some(fallback_util_pct))
        .filter(|value| *value <= 100);
    let pcie_link = if let Some(s) = g
        .get("pcie_link")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        s.to_string()
    } else {
        let gen_v = g
            .get("pcie_gen")
            .or_else(|| g.get("pcie_gen_cur"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let width_v = g
            .get("pcie_width")
            .or_else(|| g.get("pcie_width_cur"))
            .or_else(|| g.get("pcie_lanes"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if gen_v > 0 && width_v > 0 {
            format!("Gen{gen_v} x{width_v}")
        } else {
            fallback_pcie.to_string()
        }
    };

    TopologyGpuSlice {
        index,
        name,
        safe_label,
        used_vram_gb: used_mib.filter(|v| v.is_finite() && *v >= 0.0).map(|value| value / 1024.0),
        safe_vram_gb: safe_mib.map(|value| value / 1024.0),
        total_vram_gb: total_mib / 1024.0,
        temp_c,
        power_w,
        util_pct,
        pcie_link,
    }
}

/// Formats p50/p95 end-to-end completion latency cleanly in `ms` or `s` when >= 1000 ms.
fn format_completion_latency(p50_ms: u64, p95_ms: u64) -> String {
    if p50_ms == 0 && p95_ms == 0 {
        return "Idle".to_string();
    }
    if p50_ms < 1_000 && p95_ms < 1_000 {
        format!("{p50_ms} / {p95_ms} ms")
    } else {
        let fmt_one = |ms: u64| -> String {
            if ms >= 1_000 {
                format!("{:.1}s", ms as f64 / 1000.0)
            } else {
                format!("{ms}ms")
            }
        };
        format!("{} / {}", fmt_one(p50_ms), fmt_one(p95_ms))
    }
}

/// Snaps `responsive_cols(..., 4)` to `4`, `2` (`2x2` grid below `860px`), or `1` so 4-tile grids never leave a `3 + 1` orphan row.
fn snap_four_tile_cols(available_width: f32) -> usize {
    let raw = responsive_cols(available_width, 215.0, 4);
    if raw >= 4 {
        4
    } else if raw >= 2 {
        2
    } else {
        1
    }
}

impl RustMeshStudioApp {
    pub(crate) fn extract_topology_nodes(
        snap: &ClusterLiveSnapshot,
    ) -> Vec<TopologyCanvasNode> {
        if !snap.online {
            return Vec::new();
        }
        let peers_arr = snap
            .peers
            .get("peers")
            .and_then(Value::as_array);
        let inv_peers_arr = snap
            .inventory
            .get("peers")
            .and_then(Value::as_array);

        let mut nodes: Vec<TopologyCanvasNode> = snap.diagnostics
            .get("topology_nodes")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|n| {
                        let node_id = n
                            .get("node_id")
                            .and_then(Value::as_str)
                            .unwrap_or("node")
                            .to_string();
                        let role = n
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("peer")
                            .to_string();
                        let display_name = n
                            .get("display_name")
                            .and_then(Value::as_str)
                            .unwrap_or("Primary Hub")
                            .to_string();
                        let gpu_model = n
                            .get("gpu_model")
                            .and_then(Value::as_str)
                            .unwrap_or("GPU")
                            .to_string();
                        let remote_addr = n
                            .get("remote_addr")
                            .and_then(Value::as_str)
                            .unwrap_or("-")
                            .to_string();
                        let usable_mib = n
                            .get("usable_vram_mib")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0);
                        let _total_mib = n
                            .get("total_vram_mib")
                            .and_then(Value::as_f64)
                            .unwrap_or(usable_mib)
                            .max(usable_mib);
                        let gpu_fresh = snap.online && snap.last_ws_frame_at.is_some_and(|at| {
                            let age = if role == "hub" {
                                n["gpu_sample_age_ms"].as_u64()
                                    .or_else(|| snap.compute_state["local_gpu"]["sample_age_ms"].as_u64())
                            } else {
                                n["heartbeat_age_s"].as_u64().map(|s| s.saturating_mul(1000))
                            };
                            age.is_some_and(|ms| u128::from(ms) + at.elapsed().as_millis() < 5_000)
                        });
                        let reading = |key: &str| n[key].as_u64().filter(|_| gpu_fresh);
                        let temp_c = reading("gpu_temp_c").unwrap_or(0);
                        let power_w = reading("gpu_power_w").unwrap_or(0);
                        let gpu_util_pct = if n.get("gpu_util_pct_observed").is_some() {
                            reading("gpu_util_pct_observed")
                        } else {
                            reading("gpu_util_pct")
                        }.filter(|value| *value <= 100);
                        let pcie_link = n
                            .get("pcie_link")
                            .and_then(Value::as_str)
                            .unwrap_or("n/a")
                            .to_string();

                        let matched_peer = peers_arr.and_then(|list| {
                            list.iter().find(|p| {
                                let pid = p
                                    .pointer("/node/node_id")
                                    .or_else(|| p.get("node_id"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                let phost = p
                                    .pointer("/node/hostname")
                                    .or_else(|| p.get("hostname"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                (!pid.is_empty() && pid == node_id)
                                    || (pid.is_empty() && !phost.is_empty()
                                        && phost.eq_ignore_ascii_case(&display_name))
                            })
                        });
                        let matched_inv = inv_peers_arr.and_then(|list| {
                            list.iter().find(|p| {
                                p.get("node_id").and_then(Value::as_str) == Some(node_id.as_str())
                            })
                        });

                        let heartbeat_age_s = n
                            .get("heartbeat_age_s")
                            .or_else(|| n.get("heartbeat_age_secs"))
                            .or_else(|| n.get("last_seen_age_s"))
                            .and_then(Value::as_u64)
                            .or_else(|| {
                                matched_peer.and_then(|mp| {
                                    mp.get("heartbeat_age_s")
                                        .or_else(|| mp.get("heartbeat_age_secs"))
                                        .or_else(|| mp.get("last_heartbeat_age_s"))
                                        .or_else(|| mp.pointer("/node/heartbeat_age_s"))
                                        .and_then(Value::as_u64)
                                })
                            })
                            .unwrap_or(0);
                        let explicit_stale = n
                            .get("stale")
                            .and_then(Value::as_bool)
                            .or_else(|| {
                                matched_peer.and_then(|mp| {
                                    mp.get("stale")
                                        .or_else(|| mp.pointer("/node/stale"))
                                        .and_then(Value::as_bool)
                                })
                            })
                            .unwrap_or(false);
                        let stale = !snap.online || snap.last_ws_frame_at.is_none_or(|at| at.elapsed() >= Duration::from_secs(5)) || if role == "hub" {
                            snap.compute_state.get("local_gpu_sample_age_ms")
                                .and_then(Value::as_u64).is_some_and(|age| age >= 15_000)
                        } else { explicit_stale || heartbeat_age_s > 15 };

                        // Resolve per-GPU array from `/local_gpu/gpus` | `/local_gpus` (Hub) or `peer.gpus` (Peer)
                        let raw_gpus_opt = if role == "hub" {
                            n.get("gpus")
                                .and_then(Value::as_array)
                                .filter(|a| !a.is_empty())
                                .or_else(|| {
                                    snap.compute_state
                                        .pointer("/local_gpu/gpus")
                                        .and_then(Value::as_array)
                                        .filter(|a| !a.is_empty())
                                })
                                .or_else(|| {
                                    snap.compute_state
                                        .get("local_gpus")
                                        .and_then(Value::as_array)
                                        .filter(|a| !a.is_empty())
                                })
                        } else {
                            n.get("gpus")
                                .and_then(Value::as_array)
                                .filter(|a| !a.is_empty())
                                .or_else(|| {
                                    matched_peer.and_then(|mp| {
                                        mp.get("gpus")
                                            .or_else(|| mp.pointer("/node/gpus"))
                                            .and_then(Value::as_array)
                                            .filter(|a| !a.is_empty())
                                    })
                                })
                                .or_else(|| {
                                    matched_inv.and_then(|ip| {
                                        ip.pointer("/system_inventory/gpus")
                                            .or_else(|| ip.get("gpus"))
                                            .and_then(Value::as_array)
                                            .filter(|a| !a.is_empty())
                                    })
                                })
                        };

                        let node_os = n
                            .get("os_family")
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .or_else(|| {
                                matched_peer.and_then(|mp| {
                                    mp.pointer("/node/os_family")
                                        .or_else(|| mp.get("os_family"))
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.trim().is_empty())
                                })
                            })
                            .or_else(|| {
                                (role == "hub")
                                    .then(|| {
                                        snap.compute_state
                                            .get("os_family")
                                            .or_else(|| {
                                                snap.compute_state.pointer("/local_host/os_family")
                                            })
                                            .and_then(Value::as_str)
                                            .filter(|s| !s.trim().is_empty())
                                    })
                                    .flatten()
                            })
                            .unwrap_or("unknown");

                        let gpus: Vec<TopologyGpuSlice> = if let Some(gpu_arr) = raw_gpus_opt {
                            gpu_arr
                                .iter()
                                .enumerate()
                                .map(|(g_idx, g_val)| {
                                    let mut slice = parse_gpu_slice(
                                        g_val,
                                        g_idx as u32,
                                        &gpu_model,
                                        node_os,
                                        0.0,
                                        0.0,
                                        0,
                                        0,
                                        0,
                                        &pcie_link,
                                    );
                                    let current_array = role == "hub"
                                        || n.get("gpus").and_then(Value::as_array).is_some_and(|g| !g.is_empty())
                                        || matched_peer.and_then(|p| p.get("gpus")
                                            .or_else(|| p.pointer("/node/gpus")))
                                            .and_then(Value::as_array).is_some_and(|g| !g.is_empty());
                                    if !gpu_fresh || !current_array {
                                        slice.used_vram_gb = None;
                                        slice.safe_vram_gb = None;
                                        slice.temp_c = 0;
                                        slice.power_w = 0;
                                        slice.util_pct = None;
                                    } else if n.get("gpu_util_pct_observed").is_some() && gpu_util_pct.is_none() {
                                        // Older peers cannot distinguish an absent load reading from zero.
                                        slice.util_pct = None;
                                    }
                                    slice
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };

                        // Read both directions from one daemon interval. Summing
                        // wire bytes here would light up idle links on heartbeats.
                        let pair = |key: &str| n.get(key)
                            .filter(|_| !stale && n["auth_verified"] == true && n["healthy"] == true)
                            .and_then(|v| Some([v.get(0)?.as_u64()?, v.get(1)?.as_u64()?]));
                        let live_tx_rx = pair("tunnel_tx_rx_bytes_per_second");
                        let live_traffic_bps = live_tx_rx.map(|[tx, rx]| tx as f64 + rx as f64);
                        let rpc_tunnel_str = n
                            .get("rpc_tunnel")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        // Sum live requests, not workers. A reserved RPC
                        // tunnel alone does not demonstrate participation.
                        let coop_rpc_active: u64 = snap.compute_state
                            .get("managed_os_workers")
                            .and_then(Value::as_array)
                            .into_iter().flatten()
                            .filter(|w| !stale && !rpc_tunnel_str.is_empty()
                                && w.get("alive").and_then(Value::as_bool) == Some(true)
                                && w.get("ready").and_then(Value::as_bool) == Some(true)
                                && w.get("metrics_age_ms").and_then(Value::as_u64)
                                    .is_some_and(|age| age < 5_000)
                                && w.get("rpc_peers").and_then(Value::as_array)
                                    .is_some_and(|routes| routes.iter()
                                        .any(|v| v.as_str() == Some(rpc_tunnel_str))))
                            .filter_map(|w| w.get("live_requests_running").and_then(Value::as_u64))
                            .fold(0, u64::saturating_add);
                        let active_requests = n
                            .get("active_requests")
                            .and_then(Value::as_u64)
                            .map(|value| value.max(coop_rpc_active))
                            .or_else(|| (coop_rpc_active > 0).then_some(coop_rpc_active));
                        TopologyCanvasNode {
                            node_id,
                            display_name,
                            os_family: node_os.to_string(),
                            gpu_model,
                            remote_addr,
                            route: n
                                .get("connection_route")
                                .and_then(Value::as_str)
                                .unwrap_or(if role == "hub" { "local_hub" } else { "" })
                                .to_string(),
                            healthy: n.get("healthy").and_then(Value::as_bool).unwrap_or(false),
                            auth_verified: n
                                .get("auth_verified")
                                .and_then(Value::as_bool)
                                .unwrap_or(false),
                            usable_vram_gb: n.get("usable_vram_mib").and_then(Value::as_f64)
                                .filter(|v| v.is_finite() && *v >= 0.0).map(|v| v / 1024.0),
                            total_vram_gb: n.get("total_vram_mib").and_then(Value::as_f64)
                                .filter(|v| v.is_finite() && *v > 0.0).map(|v| v / 1024.0),
                            temp_c,
                            power_w,
                            rtt_ms: n.get("rtt_ms").and_then(Value::as_f64).filter(|v| v.is_finite() && *v > 0.0),
                            link_gbps: n.get("link_gbps").and_then(Value::as_f64).unwrap_or(0.0),
                            pcie_link,
                            live_tx_rx,
                            wire_tx_rx: pair("quic_live_tx_rx_bytes_per_second"),
                            sample_interval_ms: n["link_sample_interval_ms"].as_u64(),
                            recent_bulk: n.get("quic_rates")
                                .and_then(|v| serde_json::from_value(v.clone()).ok())
                                .unwrap_or_default(),
                            tx_loss_ratio: n.get("packet_loss_ratio").and_then(Value::as_f64)
                                .filter(|v| (0.0..=1.0).contains(v)),
                            lost_packets: (role != "hub").then(|| n.get("quic_lost_packets")
                                .and_then(Value::as_u64)).flatten(),
                            role,
                            active_requests,
                            live_traffic_bps,
                            gpu_util_pct,
                            stale,
                            heartbeat_age_s,
                            gpus,
                        }
                    })
                    .collect::<Vec<TopologyCanvasNode>>()
            })
            .unwrap_or_default();
        let label_inputs: Vec<(String, String, String)> = nodes
            .iter()
            .map(|n| (n.node_id.clone(), n.display_name.clone(), n.gpu_model.clone()))
            .collect();
        let disambiguated = crate::theme::disambiguate_peer_labels(&label_inputs);
        for (n, lbl) in nodes.iter_mut().zip(disambiguated) {
            n.display_name = lbl;
        }
        nodes
    }

    pub(crate) fn clean_client_tag(raw: &str) -> String {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            "client".to_string()
        } else {
            trimmed.to_string()
        }
    }

    pub(crate) fn render_top_header(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        let yield_on = snap
            .compute_state
            .pointer("/yield_local_gpu/enabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ext_busy = snap
            .compute_state
            .pointer("/local_gpu/external_heavy_load")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(self.active_tab.title()).color(TEXT_PRIMARY).size(22.0).strong());
            ui.add_space(8.0);
            if !snap.online {
                badge(ui, "Disconnected", STATE_ERR);
                if ui.button("Hub settings").clicked() {
                    self.open_page(NavTab::ConfigAndAudit, crate::Page::Hub);
                }
                if !snap.last_sync_utc.is_empty() {
                    ui.label(RichText::new(format!("Last seen {}", snap.last_sync_utc)).color(TEXT_DIM).size(12.0));
                }
                return;
            }
            if snap.last_ws_frame_at.is_some_and(|t| t.elapsed().as_secs() >= 5) {
                badge(ui, "Waiting for telemetry", STATE_WARN);
            } else {
                badge(ui, "Connected", STATE_OK);
            }
            if yield_on {
                badge(ui, "Hub GPU reserved", STATE_WARN);
            } else if ext_busy {
                badge(ui, "GPU pressure estimate", STATE_WARN);
            }
            if let Some(count) = crate::api::compute_live_in_flight(&snap.compute_state)
                .filter(|_| snap.last_ws_frame_at.is_some_and(|at| at.elapsed() < Duration::from_secs(5))) {
                let flight_text = RichText::new(format!("Gateway  ·  {count} in flight"))
                    .color(if count > 0 { BRAND_COPPER } else { TEXT_MUTED })
                    .size(13.0);
                let flight_text = if count > 0 { flight_text.strong() } else { flight_text };
                ui.label(flight_text)
                    .on_hover_text("Live requests currently executing across the hub gateway and managed inference workers.");
            }
            if !snap.last_sync_utc.is_empty() {
                ui.label(RichText::new(format!("Updated {}", snap.last_sync_utc)).color(TEXT_DIM).size(11.5));
            }
        });

        // In-flight progress & 3-state outcome verification banner (toasts render separately in main.rs bottom-right overlay)
        let in_flight = self.backend.in_flight_snapshot();
        if let Some(active) = in_flight.last() {
            let elapsed_s = active.started_at.elapsed().as_secs_f32();
            let extra = if in_flight.len() > 1 {
                format!(" (+{} more)", in_flight.len() - 1)
            } else {
                String::new()
            };
            ui.add_space(4.0);
            Frame::new()
                .fill(BG_CARD)
                .stroke(Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(
                        ACCENT_VIOLET.r(),
                        ACCENT_VIOLET.g(),
                        ACCENT_VIOLET.b(),
                        80,
                    ),
                ))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(10, 4))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spinner();
                        ui.label(
                            RichText::new(format!(
                                "Working: {} ({elapsed_s:.1}s)...{extra}",
                                active.label
                            ))
                            .color(ACCENT_VIOLET)
                            .size(11.5)
                            .strong(),
                        );
                    });
                });
        } else if let Some(outcome) = self.backend.last_outcome_snapshot(Duration::from_secs(18)) {
            let (state_badge, accent) = if !outcome.ok || outcome.verified_state == "failed" {
                ("FAILED", STATE_ERR)
            } else if outcome.verified_state == "dispatched_pending" {
                ("DISPATCHED · VERIFYING", ACCENT_CYAN)
            } else {
                ("VERIFIED", STATE_OK)
            };
            ui.add_space(4.0);
            Frame::new()
                .fill(BG_SURFACE)
                .stroke(Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 105),
                ))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 4))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        badge(ui, state_badge, accent);
                        ui.label(
                            RichText::new(format!("{}: {}", outcome.label, outcome.message))
                                .color(accent)
                                .size(11.5)
                                .strong(),
                        );
                        if ui.small_button("Dismiss").clicked() {
                            self.backend.dismiss_last_outcome();
                        }
                    });
                });
        }
    }

    pub(crate) fn render_topology_tab(
        &mut self,
        ui: &mut Ui,
        snap: &ClusterLiveSnapshot,
        now_s: f64,
    ) {
        if !snap.online {
            glass_card(ui, |ui| {
                section_title(ui, "Connect a hub", "Live capacity, workload history and the network map appear when a hub sends telemetry.");
                if let Some(reason) = &snap.last_error {
                    ui.label(RichText::new(reason).color(TEXT_MUTED));
                }
                if ui.add(crate::theme::primary_button("Open connection settings")).clicked() {
                    self.open_page(NavTab::ConfigAndAudit, crate::Page::Hub);
                }
            });
            return;
        }
        let state = &snap.compute_state;
        let presenting = self.live_capture.as_ref().is_some_and(|c| c.network.is_some());
        let latency = |key: &str| state.get(key)
            .and_then(Value::as_f64).filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.round() as u64);
        let missing = || "Unavailable".to_owned();
        let active_worker = worker_for_performance(snap);
        let fresh = snap.last_ws_frame_at
            .is_some_and(|at| at.elapsed() < Duration::from_secs(5));
        let active_perf = active_worker.map(|w| worker_performance(w, fresh));
        let recent_jobs_arr = state.pointer("/live_workloads/recent_jobs").and_then(Value::as_array);
        let latest_recent_job = recent_jobs_arr.and_then(|arr| arr.first());
        let hero_decode_tps = active_perf
            .as_ref()
            .and_then(|p| p.decode_rate)
            .or_else(|| {
                active_worker.and_then(|w| {
                    let last = &w["last_completion"];
                    let tok = last["output_tokens"].as_f64().filter(|v| v.is_finite() && *v > 0.0)?;
                    let ms = last["elapsed_ms"].as_f64().filter(|v| v.is_finite() && *v > 0.0)?;
                    Some(tok * 1_000.0 / ms)
                })
            })
            .or_else(|| snap.current_decode_tok_s.map(f64::from).filter(|v| v.is_finite() && *v > 0.0))
            .or_else(|| {
                latest_recent_job
                    .and_then(|j| j.get("tokens_per_sec").and_then(Value::as_f64))
                    .filter(|v| v.is_finite() && *v > 0.0)
            });
        let hero_prefill_tps = active_perf.as_ref().and_then(|p| p.prompt_rate);
        let hero_ttft_ms = active_worker.and_then(|w| {
            w.pointer("/last_completion/first_content_ms")
                .or_else(|| w.pointer("/last_completion/first_output_ms"))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
        });

        glass_card(ui, |ui| {
            if let (Some(worker), Some(performance)) = (active_worker, active_perf.as_ref()) {
                let model = worker.get("served_model_alias").and_then(Value::as_str)
                    .unwrap_or("Active model");
                let is_starting = worker["alive"] == true && worker["ready"] == false;
                let has_completion = worker.get("last_completion").is_some_and(Value::is_object);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Inference performance").color(TEXT_PRIMARY).size(19.0).strong());
                    badge(ui, performance.status,
                        if performance.processing { STATE_OK }
                        else if is_starting { BRAND_COPPER }
                        else { TEXT_MUTED });
                    if !presenting {
                        ui.label(RichText::new(model).color(TEXT_PRIMARY).size(13.0).strong());
                    }
                });
                if is_starting {
                    ui.add_space(6.0);
                    let elapsed_s = worker.get("readiness_elapsed_ms").and_then(Value::as_u64).unwrap_or(0) / 1000;
                    let timeout_s = worker.get("readiness_timeout_secs").and_then(Value::as_u64).unwrap_or(180).max(1);
                    let frac = ((elapsed_s as f32) / (timeout_s as f32)).clamp(0.02, 1.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.add(egui::Spinner::new().size(14.0).color(BRAND_COPPER));
                        ui.label(RichText::new(format!(
                            "Loading {model} · {elapsed_s}s elapsed (timeout {timeout_s}s)"
                        )).color(TEXT_MUTED).size(13.0));
                    });
                    ui.add_space(4.0);
                    let bar_w = ui.available_width().max(120.0);
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(bar_w, 4.0), egui::Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(rect, CornerRadius::same(2), BG_SURFACE);
                    let fill_rect = egui::Rect::from_min_size(rect.min, egui::vec2(bar_w * frac, rect.height()));
                    p.rect_filled(fill_rect, CornerRadius::same(2), BRAND_COPPER);
                } else if !has_completion {
                    ui.add_space(5.0);
                    ui.label(RichText::new(
                        "Engine ready · send a prompt to measure live decode tok/s, prefill tok/s, and TTFT."
                    ).color(TEXT_MUTED).size(12.5));
                } else {
                    ui.add_space(8.0);
                    let last = &worker["last_completion"];
                    let measured = |key: &str| last[key].as_f64().filter(|v| v.is_finite() && *v >= 0.0);
                    let end_to_end = measured("output_tokens").zip(measured("elapsed_ms"))
                        .filter(|(tokens, ms)| *tokens > 0.0 && *ms > 0.0)
                        .map(|(tokens, ms)| tokens * 1_000.0 / ms);
                    let primary_decode = performance.decode_rate.or(end_to_end);
                    let primary_label = if performance.decode_rate.is_some() {
                        "Decode speed"
                    } else {
                        "Output speed"
                    };
                    let ttft = measured("first_content_ms").or_else(|| measured("first_output_ms"));
                    let window = crate::theme::worker_window(worker);
                    ui.columns(4, |cols| {
                        performance_reading(&mut cols[0], primary_label, primary_decode, "tok/s", BRAND_COPPER);
                        performance_reading(&mut cols[1], "Prefill speed", performance.prompt_rate, "tok/s", TEXT_PRIMARY);
                        performance_reading(&mut cols[2], "Time to first token", ttft, "ms", TEXT_PRIMARY);
                        if let Some(ref win) = window {
                            performance_reading(&mut cols[3], "Rolling throughput", Some(win.wall_tok_s), "tok/s", STATE_OK);
                        } else {
                            performance_reading(&mut cols[3], "Output tokens", measured("output_tokens"), "tok", TEXT_PRIMARY);
                        }
                    });
                    ui.add_space(6.0);
                    let mut meta_parts = vec![performance.caption.clone()];
                    if let (Some(dec), Some(e2e)) = (performance.decode_rate, end_to_end) {
                        if (dec - e2e).abs() > 0.5 {
                            meta_parts.push(format!("Wall incl. queue {e2e:.2} tok/s"));
                        }
                    }
                    if let Some(ref win) = window {
                        let mut win_txt = format!(
                            "Window {} replies ({} tok, peak {} concurrent)",
                            win.requests, win.output_tokens, win.peak_overlap
                        );
                        if let Some(p50) = win.first_text_p50_ms.filter(|v| *v >= 0.0) {
                            if let Some(p95) = win.first_text_p95_ms.filter(|v| *v >= p50) {
                                win_txt.push_str(&format!(" · TTFT p50 {p50:.0} / p95 {p95:.0} ms ({} timed)", win.timed_texts));
                            } else {
                                win_txt.push_str(&format!(" · TTFT p50 {p50:.0} ms ({} timed)", win.timed_texts));
                            }
                        }
                        if let Some(n) = win.length_stops.filter(|n| *n > 0 && *n <= win.requests) {
                            win_txt.push_str(&format!(" · {n}/{} hit token cap", win.requests));
                        }
                        meta_parts.push(win_txt);
                    }
                    if let Some(ms) = worker["metrics_age_ms"].as_u64().filter(|_| fresh) {
                        if let Some(running) = worker["live_requests_running"].as_u64() {
                            meta_parts.push(format!("{running} active · {ms} ms ago"));
                        }
                    }
                    ui.label(RichText::new(meta_parts.join("  ·  ")).color(TEXT_MUTED).size(12.0));
                }
            } else {
                ui.horizontal_wrapped(|ui| {
                    let preparing = state.get("managed_os_workers").and_then(Value::as_array)
                        .is_some_and(|workers| workers.iter().any(|w| w["alive"] == true));
                    ui.label(RichText::new("Inference").color(TEXT_PRIMARY).size(16.0).strong());
                    if preparing {
                        ui.add(egui::Spinner::new().size(13.0).color(BRAND_COPPER));
                        ui.colored_label(TEXT_MUTED, "Starting worker and waiting for engine readiness...");
                    } else if let Some(tps) = hero_decode_tps {
                        let last_model = latest_recent_job
                            .and_then(|j| j.get("model").and_then(Value::as_str))
                            .unwrap_or("recent model");
                        ui.label(RichText::new(format!("{tps:.1} tok/s")).color(BRAND_COPPER).strong().size(15.0));
                        ui.colored_label(TEXT_MUTED, format!("last run ({last_model}) · ready for next workload"));
                    } else {
                        ui.colored_label(TEXT_MUTED, "Idle · ready to load a model");
                    }
                    if ui.add(crate::theme::primary_button("Run a model")).clicked() {
                        self.open_page(NavTab::HardwareAndBench, crate::Page::Load);
                    }
                });
            }
            crate::attached_services::summary(ui, state);
        });
        ui.add_space(12.0);
        let tps_val = hero_decode_tps.map_or_else(|| "Idle".to_owned(), |v| format!("{v:.1} tok/s"));
        let tps_sub = match (hero_prefill_tps, hero_ttft_ms) {
            (Some(pf), Some(ttft)) => format!("Prefill {pf:.0} tok/s · TTFT {ttft:.0} ms"),
            (Some(pf), None) => format!("Prefill {pf:.0} tok/s"),
            (None, Some(ttft)) => format!("TTFT {ttft:.0} ms"),
            (None, None) => latest_recent_job
                .and_then(|j| j.get("model").and_then(Value::as_str))
                .map(|m| format!("Last · {m}"))
                .unwrap_or_else(|| "Decode throughput".to_owned()),
        };
        let nodes_online = state.get("healthy_quic_peer_count").and_then(Value::as_u64).map(|p| p + 1);
        let bw_sub = nodes_online.map_or_else(
            || "Estimated across devices".to_owned(),
            |n| format!("Across {n} online devices"),
        );
        let kpis = [
            ("Decode speed", tps_val, tps_sub, BRAND_COPPER),
            ("Available GPU memory", snap.current_vram_gb.map_or_else(missing,
                |v| format!("{v:.1} GiB")),
                state.get("total_cluster_vram_mib").and_then(Value::as_f64)
                    .map_or_else(|| "Pool total unavailable".into(), |mib| format!("{:.1} GiB total", mib / 1024.0)),
                TEXT_PRIMARY),
            ("Memory bandwidth", snap.diagnostics.pointer("/cluster_totals/total_mem_bandwidth_gbps")
                .or_else(|| snap.diagnostics.pointer("/cluster_totals/aggregate_bandwidth_gbps"))
                .and_then(Value::as_f64).filter(|v| *v > 0.0)
                .map_or_else(missing, |v| format!("{v:.0} GB/s")),
                bw_sub, TEXT_MUTED),
            ("Completion latency", latency("latency_p50_ms").zip(latency("latency_p95_ms"))
                .map_or_else(|| "No sample".into(), |(p50,p95)| format_completion_latency(p50, p95)),
                "Median / 95th percentile".to_owned(), TEXT_MUTED),
        ];
        let kpi_cols = snap_four_tile_cols(ui.available_width());
        for (chunk_idx, row_slice) in kpis.chunks(kpi_cols).filter(|_| !presenting).enumerate() {
            if chunk_idx > 0 {
                ui.add_space(8.0);
            }
            ui.columns(row_slice.len(), |cols| {
                for (c_idx, (lbl, val, sub, acc)) in row_slice.iter().enumerate() {
                    kpi_tile(&mut cols[c_idx], lbl, val, sub, *acc);
                }
            });
        }

        ui.add_space(10.0);

        let page = self.page(NavTab::Topology);
        if page == crate::Page::Trends {
            self.render_trends(ui, snap);
            return;
        }
        let mut topo_nodes = Self::extract_topology_nodes(snap);
        if page == crate::Page::Workloads {
            self.render_workloads(ui, snap, &topo_nodes);
            return;
        }
        let hub_endpoint_label = self
            .backend
            .base_url()
            .trim()
            .trim_start_matches("https://")
            .trim_start_matches("http://")
            .trim_end_matches('/');

        glass_card(ui, |ui| {
            use crate::live_capture::Links;
            let total = topo_nodes.len();
            let previous = self.link_scope;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Network map").color(TEXT_PRIMARY).size(19.0).strong());
                ui.add_space(12.0);
                for (scope, label) in [(Links::All, "All links"), (Links::Local, "LAN"), (Links::Wide, "WAN")] {
                    ui.selectable_value(&mut self.link_scope, scope, label);
                }
                if presenting {
                    for (i, node) in topo_nodes.iter_mut().enumerate() {
                        node.display_name = if node.role == "hub" { "Primary hub".into() } else { format!("{} · {i}", route_label(&node.route)) };
                        node.remote_addr.clear();
                    }
                }
                topo_nodes.retain(|n| n.role == "hub" || self.link_scope.includes(&n.route));
                ui.label(RichText::new(format!("{} of {total} devices", topo_nodes.len())).size(12.0).color(TEXT_MUTED));
            });
            if self.link_scope != previous {
                self.selected_topo_node = None;
                self.topo_camera = Default::default();
            }
            ui.add_space(8.0);
            if self.link_scope != Links::All && !topo_nodes.iter().any(|n| n.role != "hub") {
                ui.colored_label(TEXT_MUTED, "No peers on the selected links.");
            }
            if let Some(clicked) = paint_topology_canvas(
                ui,
                &topo_nodes,
                self.selected_topo_node,
                now_s,
                hub_endpoint_label,
                &mut self.topo_camera,
            ) {
                self.selected_topo_node = Some(clicked);
            }
            if let Some(node) = self.selected_topo_node.and_then(|i| topo_nodes.get(i)) {
                ui.add_space(8.0);
                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            badge(
                                ui,
                                &node.display_name,
                                route_color(&node.route, node.healthy && !node.stale),
                            );
                            if node.stale {
                                badge(
                                    ui,
                                    &format!("STALE · {}s", node.heartbeat_age_s),
                                    STATE_WARN,
                                );
                            }
                            badge(
                                ui,
                                &if node.gpus.is_empty() { "GPU count unavailable".to_string() }
                                else if node.gpus.len() == 1 { "1 GPU".to_string() }
                                else { format!("{} GPUs", node.gpus.len()) },
                                TEXT_MUTED,
                            );
                            let jobs = node.active_requests.map_or_else(|| "unavailable".to_string(), |n| n.to_string());
                            if node.role != "hub" && !node.remote_addr.is_empty() {
                                ui.label(RichText::new(&node.remote_addr).small().color(TEXT_MUTED));
                            }
                            let link_meta = if node.stale {
                                "Current measurements unavailable · telemetry stale".to_string()
                            } else if node.role == "hub" {
                                format!(
                                    "Local Host (Primary Hub) · Active Jobs: {}",
                                    jobs
                                )
                            } else {
                                let flow_part = match node.live_traffic_bps {
                Some(bps) => format!(" · Model tunnels {} / {}", crate::canvas_topology::flow_label(bps),
                                        crate::canvas_topology::bit_label(bps)),
                                    None => " · Flow unavailable".to_string(),
                                };
                                let link_part = if node.link_gbps > 0.05 {
                                    format!(" · Reported link {:.1} Gbit/s", node.link_gbps)
                                } else {
                                    String::new()
                                };
                                format!(
                                    "Route: {} · RTT: {}{link_part}{flow_part} · Active jobs: {jobs} · QUIC lost: {}",
                                    route_label(&node.route),
                                    node.rtt_ms.map_or_else(|| "unavailable".to_string(), |ms| format!("{ms:.2} ms")),
                                    node.lost_packets.map_or_else(|| "unavailable".to_string(), |n| n.to_string())
                                )
                            };
                            ui.label(RichText::new(link_meta).color(TEXT_MUTED).size(11.5));
                        });
                        if node.role != "hub" && node.healthy && !node.stale {
                            let bulk = node.recent_bulk;
                            if node.tx_loss_ratio.is_some() || bulk.tx_bps.is_some() || bulk.rx_bps.is_some() {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new("Recent bulk QUIC").color(TEXT_MUTED).small());
                                    for (direction, bps) in [("TX", bulk.tx_bps), ("RX", bulk.rx_bps)] {
                                        if let Some(bits) = bps.filter(|&v| v > 0) {
                                            badge(ui, &format!("{direction}  {:.2} Mbps", bits as f64 / 1e6), ACCENT_CYAN);
                                        }
                                    }
                                    if let Some(loss) = node.tx_loss_ratio {
                                        let pct = if loss > 0.0 && loss < 0.00001 {
                                            "<0.001".to_owned()
                                        } else {
                                            format!("{:.3}", 100.0 * loss)
                                        };
                                        badge(ui, &format!("TX loss  {pct}%"), TEXT_MUTED);
                                    }
                                }).response.on_hover_text("Recent bulk traffic at the hub. Transmit loss is cumulative and excludes MTU probes.");
                            }
                        }
                        ui.add_space(5.0);
                        for g in node.gpus.iter().filter(|_| !node.stale) {
                            ui.horizontal_wrapped(|ui| {
                                badge(ui, &format!("GPU {}", g.index), ACCENT_CYAN);
                                ui.label(
                                    RichText::new(&g.name)
                                        .color(TEXT_PRIMARY)
                                        .strong()
                                        .size(11.5),
                                );
                                let vram_line = if g.total_vram_gb <= 0.0 {
                                    "Memory reading unavailable".to_string()
                                } else {
                                    format!(
                                        "{} · {} / {:.1} GiB total",
                                        g.used_vram_gb.map_or_else(|| "Usage unavailable".to_string(), |v| format!("{v:.1} GiB used")),
                                        g.safe_vram_gb.map_or_else(|| "Allocation limit unavailable".to_string(), |v| format!("{v:.1} GiB {}", g.safe_label)), g.total_vram_gb
                                    )
                                };
                                ui.label(
                                    RichText::new(vram_line)
                                        .color(ACCENT_CYAN)
                                        .monospace()
                                        .size(11.0),
                                );
                                let mut sensor_parts: Vec<String> = Vec::new();
                                if g.temp_c > 0 {
                                    sensor_parts.push(format!("{}°C", g.temp_c));
                                }
                                if g.power_w > 0 {
                                    sensor_parts.push(format!("{}W", g.power_w));
                                }
                                sensor_parts.push(g.util_pct.map_or_else(|| "Utilisation unavailable".to_string(), |v| format!("{v}% utilisation")));
                                let bus_part = if g.pcie_link.to_ascii_lowercase().contains("uma") {
                                    g.pcie_link.clone()
                                } else if g.pcie_link.trim().is_empty()
                                    || g.pcie_link.eq_ignore_ascii_case("n/a")
                                {
                                    "Bus unavailable".to_string()
                                } else {
                                    format!("PCIe {}", g.pcie_link)
                                };
                                sensor_parts.push(bus_part);
                                ui.label(
                                    RichText::new(format!("· {}", sensor_parts.join(" · ")))
                                        .color(TEXT_MUTED)
                                        .size(11.0),
                                );
                            });
                        }
                    });
            }
        });

        if !presenting {
            ui.add_space(12.0);
            self.render_overview_sparklines(ui, snap);
        }
    }

    fn render_overview_sparklines(&self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        let vram_lbl = if !snap.online {
            "Offline".to_string()
        } else {
            snap.current_vram_gb.map_or_else(
                || "Memory reading unavailable".to_string(),
                |v| format!("{v:.1} GB"),
            )
        };
        let ram_lbl = if !snap.online {
            "Offline".to_string()
        } else {
            snap.current_ram_gb.map_or_else(
                || "Memory reading unavailable".to_string(),
                |value| format!("{value:.0} GB"),
            )
        };
        let (power_lbl, power_col) = if !snap.online {
            ("Offline".to_string(), TEXT_DIM)
        } else if let Some(w) = snap.current_power_w {
            (format!("{w:.0} W"), STATE_WARN)
        } else {
            ("Power sensor unavailable".to_string(), TEXT_DIM)
        };
        let (rtt_lbl, rtt_col) = if !snap.online {
            ("Offline".to_string(), TEXT_DIM)
        } else if let Some(ms) = snap.current_rtt_ms {
            (format!("{ms:.2} ms"), STATE_OK)
        } else {
            ("Peer RTT unavailable".to_string(), TEXT_DIM)
        };

        let spark_specs: [(&str, String, &[f32], Color32); 4] = [
            (
                "Pooled VRAM history (GB)",
                vram_lbl,
                snap.vram_history_gb.as_slice(),
                if snap.online && snap.current_vram_gb.is_some() { ACCENT_CYAN } else { TEXT_DIM },
            ),
            (
                "Elastic MoE RAM history (GB)",
                ram_lbl,
                snap.ram_history_gb.as_slice(),
                if snap.online && snap.current_ram_gb.is_some() { ACCENT_VIOLET } else { TEXT_DIM },
            ),
            (
                "Hub power history (W)",
                power_lbl,
                snap.power_history_w.as_slice(),
                power_col,
            ),
            (
                "Peer RTT history (ms)",
                rtt_lbl,
                snap.rtt_history_ms.as_slice(),
                rtt_col,
            ),
        ];
        let sp_cols = snap_four_tile_cols(ui.available_width());
        for (chunk_idx, row_slice) in spark_specs.chunks(sp_cols).enumerate() {
            if chunk_idx > 0 {
                ui.add_space(8.0);
            }
            ui.columns(row_slice.len(), |cols| {
                for (c_idx, (title, latest, vals, col)) in row_slice.iter().enumerate() {
                    paint_sparkline(&mut cols[c_idx], title, latest, vals, *col);
                }
            });
        }
    }

    fn render_workloads(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot, topo_nodes: &[TopologyCanvasNode]) {
        glass_card(ui, |ui| {
            let active_leases = snap
                .compute_state
                .get("active_leases")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let active_jobs = snap
                .compute_state
                .pointer("/live_workloads/active_jobs")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let recent_jobs = snap
                .compute_state
                .pointer("/live_workloads/recent_jobs")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let ext_vram_mib = snap
                .compute_state
                .pointer("/local_gpu/external_vram_mib")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let warm_models: Vec<String> = snap
                .compute_state
                .get("warm_vram_residents")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();

            let hub_disp = topo_nodes
                .iter()
                .find(|n| n.role == "hub")
                .map(|n| n.display_name.clone())
                .unwrap_or_else(|| "Primary Hub".to_string());
            let managed_workers = snap
                .compute_state
                .get("managed_os_workers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let resolve_node_label = |raw_id: &str| -> String {
                if let Some(n) = topo_nodes.iter().find(|n| n.node_id == raw_id || n.display_name == raw_id) {
                    return n.display_name.clone();
                }
                if let Some(w) = managed_workers.iter().find(|w| {
                    w.get("worker_id").and_then(Value::as_str) == Some(raw_id)
                }) {
                    let has_rpc = w
                        .get("rpc_peers")
                        .and_then(Value::as_array)
                        .is_some_and(|a| !a.is_empty());
                    return if has_rpc {
                        format!("{hub_disp} + RPC Pool")
                    } else {
                        hub_disp.clone()
                    };
                }
                let low = raw_id.trim().to_ascii_lowercase();
                if low.is_empty()
                    || low == "local"
                    || low.starts_with("sp-")
                    || low.starts_with("hub-")
                    || low.starts_with("gui-")
                {
                    hub_disp.clone()
                } else if low.starts_with("mesh-") {
                    format!("{hub_disp} + RPC Pool")
                } else {
                    raw_id.to_string()
                }
            };

            section_title(
                ui,
                "Workloads",
                "Only request metadata is shown.",
            );
            ui.horizontal_wrapped(|ui| {
                let running_total = active_jobs.len() + active_leases.len();
                if !snap.online {
                    badge(ui, "HUB OFFLINE", STATE_ERR);
                } else if running_total > 0 {
                    badge(ui, &format!("{running_total} RUNNING NOW"), ACCENT_VIOLET);
                } else {
                    badge(ui, "IDLE · READY", STATE_OK);
                }
            });

            if !snap.online {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Hub is offline. Start local Hub or link a remote endpoint to stream live workloads.",
                    )
                    .color(TEXT_MUTED)
                    .size(12.0),
                );
            } else {
            if ext_vram_mib >= 1024 {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    badge(ui, "EXTERNAL GPU WORKLOAD", STATE_WARN);
                    ui.label(
                        RichText::new(format!(
                            "Non-RustMesh process holding {:.1} GB VRAM on local GPU (protected automatically).",
                            ext_vram_mib as f64 / 1024.0
                        ))
                        .color(TEXT_MUTED)
                        .size(11.5),
                    );
                });
            }

            if !warm_models.is_empty() {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Loaded in VRAM:").color(TEXT_DIM).size(11.5));
                    for m in warm_models.iter().take(4) {
                        badge(ui, m, ACCENT_CYAN);
                    }
                });
            }

            if active_jobs.is_empty() && active_leases.is_empty() && recent_jobs.is_empty() {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(snap.current_vram_gb.map_or_else(
                        || "No active workloads reported. Memory reading unavailable.".to_string(),
                        |value| format!("Pool is idle with {value:.1} GB of healthy VRAM available."),
                    ))
                    .color(TEXT_MUTED)
                    .size(12.0),
                );
            } else {
                if !active_leases.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("Active Compute Leases")
                            .color(TEXT_PRIMARY)
                            .size(12.0)
                            .strong(),
                    );
                    for l in &active_leases {
                        let client = Self::clean_client_tag(
                            l.get("project_id")
                                .and_then(Value::as_str)
                                .unwrap_or("client"),
                        );
                        let prio_lbl = humanize_lane_label(
                            l.get("priority").and_then(Value::as_str).unwrap_or(""),
                        );
                        let placement_lbl = humanize_route_mode(
                            l.get("placement_decision")
                                .or_else(|| l.get("route_mode"))
                                .and_then(Value::as_str)
                                .unwrap_or(""),
                        );
                        let ttl = l.get("ttl_seconds").and_then(Value::as_u64).unwrap_or(0);
                        ui.horizontal_wrapped(|ui| {
                            badge(ui, "LEASE", ACCENT_CYAN);
                            badge(ui, &client, ACCENT_VIOLET);
                            ui.label(
                                RichText::new(format!("{placement_lbl} · {prio_lbl} · TTL {ttl}s"))
                                    .color(TEXT_MUTED)
                                    .size(11.5),
                            );
                        });
                    }
                }
                if !active_jobs.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("ACTIVE NOW")
                            .color(ACCENT_VIOLET)
                            .size(10.5)
                            .strong(),
                    );
                    for j in &active_jobs {
                        let client = Self::clean_client_tag(
                            j.get("client_tag")
                                .and_then(Value::as_str)
                                .unwrap_or("client"),
                        );
                        let prio_lbl = humanize_lane_label(
                            j.get("priority").and_then(Value::as_str).unwrap_or(""),
                        );
                        let route_raw = j
                            .get("route_mode")
                            .or_else(|| j.get("execution_mode"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let route_suffix = if route_raw.trim().is_empty() {
                            String::new()
                        } else {
                            format!(" · {}", humanize_route_mode(route_raw))
                        };
                        let model = j.get("model").and_then(Value::as_str).unwrap_or("model");
                        let node_lbl = resolve_node_label(
                            j.get("routed_node").and_then(Value::as_str).unwrap_or(""),
                        );
                        let elapsed_s =
                            j.get("elapsed_ms").and_then(Value::as_f64).unwrap_or(0.0) / 1000.0;
                        let stream_tag =
                            if j.get("streaming").and_then(Value::as_bool).unwrap_or(false) {
                                "STREAM"
                            } else {
                                "BATCH"
                            };
                        ui.horizontal_wrapped(|ui| {
                            badge(ui, stream_tag, ACCENT_VIOLET);
                            badge(ui, &client, ACCENT_CYAN);
                            ui.label(RichText::new(model).strong().size(12.0));
                            ui.label(
                                RichText::new(format!(
                                    "-> {node_lbl} · {prio_lbl}{route_suffix} · {elapsed_s:.1}s"
                                ))
                                .color(TEXT_MUTED)
                                .size(11.5),
                            );
                        });
                    }
                }
                if !recent_jobs.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("RECENT COMPLETIONS")
                            .color(TEXT_DIM)
                            .size(10.5)
                            .strong(),
                    );
                    for j in recent_jobs.iter().take(6) {
                        let client = Self::clean_client_tag(
                            j.get("client_tag")
                                .and_then(Value::as_str)
                                .unwrap_or("client"),
                        );
                        let prio_raw = j.get("priority").and_then(Value::as_str).unwrap_or("");
                        let prio_part = if prio_raw.trim().is_empty() {
                            String::new()
                        } else {
                            format!(" · {}", humanize_lane_label(prio_raw))
                        };
                        let route_raw = j
                            .get("route_mode")
                            .or_else(|| j.get("execution_mode"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let route_part = if route_raw.trim().is_empty() {
                            String::new()
                        } else {
                            format!(" · {}", humanize_route_mode(route_raw))
                        };
                        let model = j.get("model").and_then(Value::as_str).unwrap_or("model");
                        let node_lbl = resolve_node_label(
                            j.get("routed_node").and_then(Value::as_str).unwrap_or(""),
                        );
                        let toks = j.get("completion_tokens").and_then(Value::as_u64)
                            .map_or_else(|| "tokens unavailable".into(), |v| format!("{v} tok"));
                        let tps = j.get("tok_per_s").and_then(Value::as_f64)
                            .filter(|v| v.is_finite() && *v >= 0.0)
                            .map_or_else(|| "rate unavailable".into(), |v| format!("{v:.1} tok/s"));
                        let lat_ms = j.get("latency_ms").and_then(Value::as_u64)
                            .map_or_else(|| "latency unavailable".into(), |v| format!("{v} ms"));
                        let status = j.get("status").and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty()).unwrap_or("Unknown");
                        let ts_raw = j
                            .get("completed_at_utc")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let hhmmss = chrono::DateTime::parse_from_rfc3339(ts_raw.trim())
                            .map(|dt| {
                                dt.with_timezone(&chrono::Local)
                                    .format("%H:%M:%S")
                                    .to_string()
                            })
                            .unwrap_or_else(|_| ts_raw.get(11..19).unwrap_or("").to_string());
                        ui.horizontal_wrapped(|ui| {
                            if !hhmmss.is_empty() {
                                ui.label(
                                    RichText::new(hhmmss)
                                        .color(TEXT_DIM)
                                        .monospace()
                                        .size(10.5),
                                );
                            }
                            badge(
                                ui,
                                status,
                                match status { "OK" => STATE_OK, "Unknown" => TEXT_MUTED, _ => STATE_WARN },
                            );
                            badge(ui, &client, ACCENT_CYAN);
                            ui.label(RichText::new(model).color(TEXT_PRIMARY).size(11.5));
                            ui.label(
                                RichText::new(format!(
                                    "· {node_lbl}{prio_part}{route_part} · {toks} · {tps} · {lat_ms}"
                                ))
                                .color(TEXT_MUTED)
                                .size(11.0),
                            );
                        });
                    }
                }
            }
            }
        });
    }

    fn render_trends(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        let mem_score = snap.diagnostics.pointer("/cluster_totals/memory_efficiency_score")
            .and_then(Value::as_u64);
        let (decode_lbl, decode_col) = if !snap.online {
            ("Offline".to_string(), TEXT_DIM)
        } else if let Some(tps) = snap.current_decode_tok_s {
            (format!("{tps:.1} tok/s"), BRAND_COPPER)
        } else {
            ("No decode sample".to_string(), TEXT_DIM)
        };
        let (flight_lbl, flight_col) = if !snap.online {
            ("Offline".to_string(), TEXT_DIM)
        } else if let Some(n) = snap.current_in_flight {
            let col = if n > 0 { ACCENT_VIOLET } else { ACCENT_CYAN };
            (format!("{n} in flight"), col)
        } else {
            ("Activity unavailable".to_string(), TEXT_DIM)
        };
        let (thermal_lbl, thermal_col) = if !snap.online {
            ("Offline".to_string(), TEXT_DIM)
        } else {
            match (snap.current_hub_gpu_util_pct, snap.current_hub_temp_c) {
                (Some(util), Some(temp)) => {
                    let col = if temp >= 80.0 {
                        STATE_ERR
                    } else if temp >= 70.0 {
                        STATE_WARN
                    } else {
                        STATE_OK
                    };
                    (format!("{util}% · {temp:.0}°C"), col)
                }
                (None, Some(temp)) => {
                    let col = if temp >= 80.0 {
                        STATE_ERR
                    } else if temp >= 70.0 {
                        STATE_WARN
                    } else {
                        STATE_OK
                    };
                    (format!("{temp:.0}°C"), col)
                }
                (Some(util), None) => (format!("{util}% load"), ACCENT_CYAN),
                (None, None) => ("Thermal sensor unavailable".to_string(), TEXT_DIM),
            }
        };
        let (traffic_lbl, traffic_col) = if !snap.online {
            ("Offline".to_string(), TEXT_DIM)
        } else if let Some(kbps) = snap.current_mesh_traffic_kbps {
            let lbl = if kbps >= 1024.0 {
                format!("{:.1} MB/s", kbps / 1024.0)
            } else {
                format!("{kbps:.1} KB/s")
            };
            (lbl, ACCENT_CYAN)
        } else {
            ("No active peers".to_string(), TEXT_DIM)
        };

        let trend_specs: [(&str, String, &[f32], Color32); 4] = [
            (
                "Live decode speed (tok/s)",
                decode_lbl,
                snap.decode_tok_s_history.as_slice(),
                decode_col,
            ),
            (
                "Gateway activity (in flight)",
                flight_lbl,
                snap.in_flight_history.as_slice(),
                flight_col,
            ),
            (
                "Hub GPU load & temp (°C)",
                thermal_lbl,
                snap.hub_temp_history_c.as_slice(),
                thermal_col,
            ),
            (
                "Mesh QUIC traffic (KB/s)",
                traffic_lbl,
                snap.mesh_traffic_history_kbps.as_slice(),
                traffic_col,
            ),
        ];
        let sp_cols = snap_four_tile_cols(ui.available_width());
        for (chunk_idx, row_slice) in trend_specs.chunks(sp_cols).enumerate() {
            if chunk_idx > 0 {
                ui.add_space(8.0);
            }
            ui.columns(row_slice.len(), |cols| {
                for (c_idx, (title, latest, vals, col)) in row_slice.iter().enumerate() {
                    paint_sparkline(&mut cols[c_idx], title, latest, vals, *col);
                }
            });
        }

        ui.add_space(10.0);

        // Automated Infrastructure Insights (Hub-dependent dismiss/restore buttons gated on `snap.online`)
        glass_card(ui, |ui| {
            let active_items = snap
                .diagnostics
                .get("bottlenecks")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let archived_items = snap
                .diagnostics
                .get("archived_advisories")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let active_tip_ids: Vec<String> = active_items
                .iter()
                .filter(|b| b.get("lifecycle").and_then(Value::as_str) == Some("hardware_tip"))
                .filter_map(|b| {
                    b.get("advisory_id")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .collect();

            section_title(
                ui,
                "Infrastructure insights",
                "Live incidents clear automatically. Dismiss or restore recommendations as needed.",
            );
            ui.horizontal_wrapped(|ui| {
                if !snap.online {
                    badge(ui, "HUB OFFLINE", STATE_ERR);
                } else if let Some(mem_score) = mem_score {
                    badge(
                        ui,
                        &format!("Memory efficiency {mem_score}/100"),
                        if mem_score >= 80 { STATE_OK } else { STATE_WARN },
                    );
                }
                if !active_tip_ids.is_empty()
                    && ui
                        .add_enabled(snap.online, egui::Button::new("Dismiss All Tips").small())
                        .on_disabled_hover_text("Hub must be online to dismiss hardware tips.")
                        .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Dismiss Hardware Tips".into(),
                        path: "/v1/rustmesh/diagnostics/advisories/dismiss".into(),
                        body: serde_json::json!({ "advisory_ids": active_tip_ids }),
                        headers: vec![],
                    });
                }
            });

            if !snap.online {
                ui.label(
                    RichText::new("Hub is offline - live advisory stream paused.")
                        .color(TEXT_MUTED),
                );
            } else if active_items.is_empty() {
                ui.label(
                    RichText::new(
                        "All live cluster telemetry is nominal. Live alerts clear automatically when resolved.",
                    )
                    .color(STATE_OK),
                );
            } else {
                for b in &active_items {
                    let sev = b.get("severity").and_then(Value::as_str).unwrap_or("INFO");
                    let nid = b.get("node_id").and_then(Value::as_str).unwrap_or("cluster");
                    let title = b.get("title").and_then(Value::as_str).unwrap_or("");
                    let action = b.get("action").and_then(Value::as_str).unwrap_or("");
                    let lifecycle = b
                        .get("lifecycle")
                        .and_then(Value::as_str)
                        .unwrap_or("live_incident");
                    let adv_id = b.get("advisory_id").and_then(Value::as_str).unwrap_or("");
                    let col = match sev {
                        "BOTTLENECK" => STATE_ERR,
                        "ADVISORY" => STATE_WARN,
                        _ => STATE_OK,
                    };
                    Frame::new()
                        .fill(BG_SURFACE)
                        .stroke(Stroke::new(
                            1.0_f32,
                            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 90),
                        ))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(9))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                badge(ui, sev, col);
                                let heading = if title.starts_with(nid) {
                                    title.to_string()
                                } else {
                                    format!("[{nid}] {title}")
                                };
                                ui.label(RichText::new(heading).strong());
                                if lifecycle == "live_incident" {
                                    badge(ui, "AUTO-CLEARS", ACCENT_CYAN);
                                } else if !adv_id.is_empty()
                                    && ui
                                        .add_enabled(
                                            snap.online,
                                            egui::Button::new("Dismiss").small(),
                                        )
                                        .on_disabled_hover_text(
                                            "Hub must be online to dismiss hardware tip.",
                                        )
                                        .clicked()
                                {
                                    self.backend.dispatch(StudioAction::PostJson {
                                        label: "Dismiss Hardware Tip".into(),
                                        path: "/v1/rustmesh/diagnostics/advisories/dismiss".into(),
                                        body: serde_json::json!({ "advisory_id": adv_id }),
                                        headers: vec![],
                                    });
                                }
                            });
                            ui.add(
                                egui::Label::new(
                                    RichText::new(action).color(TEXT_MUTED).size(11.5),
                                )
                                .wrap(),
                            );
                        });
                    ui.add_space(4.0);
                }
            }

            if !archived_items.is_empty() {
                ui.add_space(6.0);
                egui::CollapsingHeader::new(
                    RichText::new(format!(
                        "Hardware & Upgrade Notes ({} acknowledged or aged off after 24h)",
                        archived_items.len()
                    ))
                    .color(TEXT_DIM)
                    .size(11.5),
                )
                .id_salt("archived_advisories_header")
                .default_open(false)
                .show(ui, |ui| {
                    ui.add_space(4.0);
                    for b in &archived_items {
                        let nid = b.get("node_id").and_then(Value::as_str).unwrap_or("cluster");
                        let title = b.get("title").and_then(Value::as_str).unwrap_or("");
                        let action = b.get("action").and_then(Value::as_str).unwrap_or("");
                        let heading = if title.starts_with(nid) {
                            title.to_string()
                        } else {
                            format!("[{nid}] {title}")
                        };
                        ui.label(RichText::new(heading).color(TEXT_MUTED).strong().size(11.5));
                        ui.add(
                            egui::Label::new(RichText::new(action).color(TEXT_DIM).size(11.0))
                                .wrap(),
                        );
                        ui.add_space(4.0);
                    }
                    if ui
                        .add_enabled(snap.online, egui::Button::new("Restore All Notes").small())
                        .on_disabled_hover_text("Hub must be online to restore hardware notes.")
                        .clicked()
                    {
                        self.backend.dispatch(StudioAction::PostJson {
                            label: "Restore Hardware Notes".into(),
                            path: "/v1/rustmesh/diagnostics/advisories/restore".into(),
                            body: serde_json::json!({}),
                            headers: vec![],
                        });
                    }
                });
            }
        });
    }
}
