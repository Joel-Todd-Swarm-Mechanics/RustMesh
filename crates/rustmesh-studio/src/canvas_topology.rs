//! Interactive native cluster map with measured link activity and device telemetry.
//!
//! Features:
//! - True interactive `CanvasCamera2D` (cursor-anchored wheel zoom `0.45x..=1.80x` without
//!   jumping the outer scroll container, primary-drag pan, double-click Fit, auto-fit on node
//!   count changes, and a screen-space `Fit | - | 100% | +` toolbar pill).
//! - Adaptive world-space topology layouts:
//!   - `0` peers: centered Primary Hub
//!   - `1..=3` peers: Hub left + right-column peer rack
//!   - `4..=8` peers: Bilateral Hub-centered wing layout (LAN/Direct left, Cloud/WAN right,
//!     balanced wings, clear 175px link corridors so 5 nodes fit at ~0.95x with zero scroll)
//!   - `9..=32+` peers: Top-Hub balanced multi-column grid
//! - Link weight follows measured QUIC byte changes. Idle and selected nodes stay still.
//! - Missing measurements remain unavailable and full details appear on hover.

use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Painter, Pos2, Rect, Sense, Shape, Stroke,
    StrokeKind, Ui, Vec2,
};

use crate::canvas_camera::{draw_camera_toolbar, CanvasCamera2D};
use crate::theme::{
    os_tag_style, route_label, BG_CANVAS, BG_CARD, BG_CARD_HUB, BG_HOVER, BG_SURFACE, BG_TRACK,
    ACCENT_CYAN, BORDER_HOVER, BORDER_SUBTLE, BRAND_COPPER, BRAND_CORE, STATE_ERR, STATE_OK, STATE_WARN,
    TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};

#[derive(Debug, Clone)]
pub struct TopologyGpuSlice {
    pub index: u32,
    pub name: String,
    pub safe_label: &'static str,
    pub used_vram_gb: Option<f64>,
    pub safe_vram_gb: Option<f64>,
    pub total_vram_gb: f64,
    pub temp_c: u64,
    pub power_w: u64,
    pub util_pct: Option<u64>,
    pub pcie_link: String,
}

#[derive(Debug, Clone)]
pub struct TopologyCanvasNode {
    pub node_id: String,
    pub display_name: String,
    pub role: String,
    pub os_family: String,
    pub gpu_model: String,
    pub remote_addr: String,
    pub route: String,
    pub healthy: bool,
    pub auth_verified: bool,
    pub usable_vram_gb: Option<f64>,
    pub total_vram_gb: Option<f64>,
    pub temp_c: u64,
    pub power_w: u64,
    pub rtt_ms: Option<f64>,
    pub link_gbps: f64,
    pub pcie_link: String,
    pub lost_packets: Option<u64>,
    pub tx_loss_ratio: Option<f64>,
    pub recent_bulk: rustmesh_core::QuicRates,
    pub live_tx_rx: Option<[u64; 2]>,
    pub wire_tx_rx: Option<[u64; 2]>,
    pub sample_interval_ms: Option<u64>,
    pub active_requests: Option<u64>,
    pub live_traffic_bps: Option<f64>,
    pub gpu_util_pct: Option<u64>,
    pub stale: bool,
    pub heartbeat_age_s: u64,
    pub gpus: Vec<TopologyGpuSlice>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeerWing {
    Left,
    Right,
    Bottom,
}

struct WorldPeerPlacement {
    node_idx: usize,
    world_rect: Rect,
    wing: PeerWing,
    slot_in_wing: usize,
}

fn card_height_for_node(node: &TopologyCanvasNode) -> f32 {
    if node.gpus.len() > 1 {
        let shown = node.gpus.len().min(4);
        144.0 + (shown.saturating_sub(2) as f32) * 10.5
    } else {
        122.0
    }
}

fn is_wan_or_cloud_peer(node: &TopologyCanvasNode) -> bool {
    matches!(
        node.route.trim(),
        "wan_public" | "quic_wan" | "tailscale_encrypted_wan" | "tailscale"
    )
}

fn format_bus_status_line(_os_family: &str, pcie_link: &str, lost_packets: Option<u64>) -> String {
    let loss = lost_packets.filter(|n| *n > 0).map_or_else(String::new, |count| format!(" · {count} lost in session"));
    let p_trim = pcie_link.trim();
    if p_trim.to_ascii_lowercase().contains("uma") {
        return format!("Unified memory{loss}");
    }
    if p_trim.is_empty() || p_trim.eq_ignore_ascii_case("n/a") {
        return format!("Bus unavailable{loss}");
    }
    let short_pcie = if let Some((cur, paren_rest)) = p_trim.split_once(" (") {
        let inner = paren_rest.trim_end_matches(')');
        if let Some((_, max_part)) = inner.rsplit_once("max ") {
            let max = max_part.trim();
            if cur.trim().eq_ignore_ascii_case(max) {
                cur.trim().to_string()
            } else {
                format!("{} / {max}", cur.trim())
            }
        } else {
            cur.trim().to_string()
        }
    } else {
        p_trim.to_string()
    };
    format!("PCIe {}{loss}", clip_label(&short_pcie, 22))
}

fn compute_topology_world_layout(
    nodes: &[TopologyCanvasNode],
    hub_idx: usize,
    peer_indices: &[usize],
) -> (Rect, Vec<WorldPeerPlacement>, Rect) {
    let hub = &nodes[hub_idx];
    let hub_w = 236.0_f32;
    let hub_h = card_height_for_node(hub).max(128.0);
    let peer_w = 256.0_f32;
    let peer_count = peer_indices.len();

    let mut placements: Vec<WorldPeerPlacement> = Vec::with_capacity(peer_count);
    let hub_world_rect: Rect;

    if peer_count == 0 {
        hub_world_rect = Rect::from_center_size(Pos2::ZERO, Vec2::new(hub_w, hub_h));
    } else if peer_count <= 3 {
        // 1..=3 peers: Hub left, clean vertical right column with wide link corridor
        hub_world_rect = Rect::from_center_size(Pos2::new(-230.0, 0.0), Vec2::new(hub_w, hub_h));
        let max_ph = peer_indices
            .iter()
            .map(|&i| card_height_for_node(&nodes[i]))
            .fold(122.0_f32, f32::max);
        let pitch_y = max_ph + 18.0;
        let total_h = (peer_count.saturating_sub(1) as f32) * pitch_y;
        let peer_x = 215.0_f32;
        for (slot, &idx) in peer_indices.iter().enumerate() {
            let ph = card_height_for_node(&nodes[idx]);
            let py = -total_h * 0.5 + (slot as f32) * pitch_y;
            placements.push(WorldPeerPlacement {
                node_idx: idx,
                world_rect: Rect::from_center_size(Pos2::new(peer_x, py), Vec2::new(peer_w, ph)),
                wing: PeerWing::Right,
                slot_in_wing: slot,
            });
        }
    } else if peer_count <= 8 {
        // 4..=8 peers: Bilateral Hub-centered layout (LAN left, Cloud/WAN right, 175px corridors!)
        hub_world_rect = Rect::from_center_size(Pos2::ZERO, Vec2::new(hub_w, hub_h));
        let mut left_peers: Vec<usize> = Vec::new();
        let mut right_peers: Vec<usize> = Vec::new();
        for &idx in peer_indices {
            if is_wan_or_cloud_peer(&nodes[idx]) {
                right_peers.push(idx);
            } else {
                left_peers.push(idx);
            }
        }
        // Keep wings visually balanced (within 1 card of equal height) while preserving LAN/WAN split
        let max_side = peer_count.div_ceil(2);
        while left_peers.len() > max_side {
            if let Some(moved) = left_peers.pop() {
                right_peers.insert(0, moved);
            }
        }
        while right_peers.len() > max_side {
            if let Some(moved) = right_peers.pop() {
                left_peers.push(moved);
            }
        }

        // Hub half-width = 118, wide 225px corridor (fits full "Direct Ethernet · 1.04ms · 1.0 Gbps" pills with zero clipping), peer half-width = 128 => center X = ±471
        let wing_x = hub_w * 0.5 + 225.0 + peer_w * 0.5;
        let place_wing = |side: &[usize], cx: f32, wing: PeerWing, out: &mut Vec<WorldPeerPlacement>| {
            if side.is_empty() {
                return;
            }
            let max_ph = side
                .iter()
                .map(|&i| card_height_for_node(&nodes[i]))
                .fold(122.0_f32, f32::max);
            let pitch_y = max_ph + 20.0;
            let span_y = (side.len().saturating_sub(1) as f32) * pitch_y;
            for (slot, &idx) in side.iter().enumerate() {
                let ph = card_height_for_node(&nodes[idx]);
                let py = -span_y * 0.5 + (slot as f32) * pitch_y;
                out.push(WorldPeerPlacement {
                    node_idx: idx,
                    world_rect: Rect::from_center_size(Pos2::new(cx, py), Vec2::new(peer_w, ph)),
                    wing,
                    slot_in_wing: slot,
                });
            }
        };
        place_wing(&left_peers, -wing_x, PeerWing::Left, &mut placements);
        place_wing(&right_peers, wing_x, PeerWing::Right, &mut placements);
    } else {
        // 9..=32+ peers: Top-Hub balanced multi-column grid
        let cols = if peer_count <= 12 { 3 } else { 4 };
        let gap_x = 24.0_f32;
        let gap_y = 24.0_f32;
        let max_ph = peer_indices
            .iter()
            .map(|&i| card_height_for_node(&nodes[i]))
            .fold(122.0_f32, f32::max);
        let grid_w = (cols as f32) * peer_w + ((cols - 1) as f32) * gap_x;
        let top_corridor = 110.0_f32;
        hub_world_rect = Rect::from_center_size(
            Pos2::new(0.0, -(top_corridor + hub_h * 0.5)),
            Vec2::new(hub_w, hub_h),
        );
        for (slot, &idx) in peer_indices.iter().enumerate() {
            let col = slot % cols;
            let row = slot / cols;
            let ph = card_height_for_node(&nodes[idx]);
            let px = -grid_w * 0.5 + peer_w * 0.5 + (col as f32) * (peer_w + gap_x);
            let py = max_ph * 0.5 + (row as f32) * (max_ph + gap_y);
            placements.push(WorldPeerPlacement {
                node_idx: idx,
                world_rect: Rect::from_center_size(Pos2::new(px, py), Vec2::new(peer_w, ph)),
                wing: PeerWing::Bottom,
                slot_in_wing: slot,
            });
        }
    }

    let mut bounds = hub_world_rect;
    for pl in &placements {
        bounds = bounds.union(pl.world_rect);
    }
    bounds = bounds.expand2(Vec2::new(26.0, 22.0));
    (hub_world_rect, placements, bounds)
}

/// Interactive 60 FPS GPU-rendered Cluster Topology Canvas with pan/zoom/auto-fit camera.
/// Returns `Some(index)` if the user clicked a node card.
pub fn paint_topology_canvas(
    ui: &mut Ui,
    nodes: &[TopologyCanvasNode],
    selected_idx: Option<usize>,
    time_secs: f64,
    hub_endpoint_label: &str,
    camera: &mut CanvasCamera2D,
) -> Option<usize> {
    let screen_h = ui.ctx().screen_rect().height();
    let canvas_h = (screen_h * 0.50).clamp(380.0, 520.0);
    let desired = Vec2::new(ui.available_width().max(160.0), canvas_h);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    // Matte obsidian backdrop
    painter.rect(
        rect,
        CornerRadius::same(5),
        BG_CANVAS,
        Stroke::new(1.0_f32, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    if nodes.is_empty() {
        draw_subtle_dot_grid(&painter, rect, camera);
        let host_clean = hub_endpoint_label.trim();
        let empty_msg = if host_clean.is_empty() {
            "Waiting for RustMesh Hub telemetry...".to_string()
        } else {
            format!("Waiting for RustMesh Hub telemetry ({host_clean})...")
        };
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            empty_msg,
            FontId::proportional(14.0),
            TEXT_MUTED,
        );
        return None;
    }

    // Reserve a quiet header and footer so fitting never covers the camera controls.
    let map_rect = Rect::from_min_max(rect.min + Vec2::new(14.0, 48.0), rect.max - Vec2::new(14.0, 32.0));
    let hub_idx = nodes.iter().position(|n| n.role == "hub").unwrap_or(0);
    let peer_indices: Vec<usize> = (0..nodes.len()).filter(|&i| i != hub_idx).collect();

    let (hub_world_rect, placements, content_bounds) =
        compute_topology_world_layout(nodes, hub_idx, &peer_indices);

    if camera.last_node_count != nodes.len() {
        camera.last_node_count = nodes.len();
        camera.auto_fit = true;
    }
    if camera.auto_fit {
        camera.fit_bounds(map_rect, content_bounds, 16.0);
    }

    let toolbar_top_right = Pos2::new(rect.right() - 10.0, rect.top() + 10.0);
    let toolbar_est_rect = Rect::from_min_size(
        Pos2::new(toolbar_top_right.x - 138.0, toolbar_top_right.y),
        Vec2::new(138.0, 24.0),
    );
    camera.handle_interaction(
        ui,
        map_rect,
        &response,
        content_bounds,
        16.0,
        Some(toolbar_est_rect),
    );
    if camera.auto_fit {
        camera.fit_bounds(map_rect, content_bounds, 16.0);
    }

    let painter = ui.painter_at(map_rect);
    draw_subtle_dot_grid(&painter, map_rect, camera);

    let zoom = camera.zoom;
    let hub = &nodes[hub_idx];
    let hub_rect = camera.world_rect_to_screen(map_rect, hub_world_rect);

    let hover_pos = response
        .hover_pos()
        .filter(|hp| map_rect.contains(*hp) && !toolbar_est_rect.contains(*hp));
    let click_pos = if response.clicked() {
        response
            .interact_pointer_pos()
            .filter(|cp| map_rect.contains(*cp) && !toolbar_est_rect.contains(*cp))
    } else {
        None
    };
    let mut clicked = None;
    let mut hovered_node = None;

    // 1. Draw encrypted QUIC link curves first so node cards sit cleanly above wires
    type ScreenPeerEntry = (usize, Rect, Color32, Pos2, Pos2, Pos2, PeerWing, usize);
    let mut screen_peers: Vec<ScreenPeerEntry> = Vec::with_capacity(placements.len());
    for pl in &placements {
        let p = &nodes[pl.node_idx];
        let p_rect = camera.world_rect_to_screen(map_rect, pl.world_rect);
        let measured = p.live_traffic_bps.filter(|rate| p.healthy && !p.stale && rate.is_finite() && *rate >= 0.0);
        let has_real_traffic = measured.is_some_and(|rate| rate > 0.0);
        let col = if !p.healthy {
            STATE_ERR
        } else if p.stale {
            STATE_WARN
        } else if has_real_traffic && matches!(p.route.as_str(), "direct_ethernet" | "home_lan" | "lan") {
            ACCENT_CYAN
        } else if has_real_traffic {
            BRAND_COPPER
        } else {
            // Calm monochrome architectural wire for idle healthy links (no Skittles rainbow)
            Color32::from_rgb(135, 153, 176)
        };
        let (p0, p2, arc_offset) = match pl.wing {
            PeerWing::Left => (
                Pos2::new(hub_rect.left(), hub_rect.center().y),
                Pos2::new(p_rect.right(), p_rect.center().y),
                Vec2::new(0.0, -14.0 * zoom),
            ),
            PeerWing::Right => (
                Pos2::new(hub_rect.right(), hub_rect.center().y),
                Pos2::new(p_rect.left(), p_rect.center().y),
                Vec2::new(0.0, -14.0 * zoom),
            ),
            PeerWing::Bottom => (
                Pos2::new(hub_rect.center().x, hub_rect.bottom()),
                Pos2::new(p_rect.center().x, p_rect.top()),
                Vec2::new(0.0, -10.0 * zoom),
            ),
        };
        // Each peer terminates at its own position on the hub, even when
        // multiple links sit on one side of the canvas.
        let p0 = match pl.wing {
            PeerWing::Bottom => Pos2::new(p0.x + (p2.x - p0.x).clamp(-hub_rect.width(), hub_rect.width()) * 0.34, p0.y),
            _ => Pos2::new(p0.x, p0.y + (p2.y - p0.y).clamp(-hub_rect.height(), hub_rect.height()) * 0.34),
        };
        let p1 = Pos2::new(
            (p0.x + p2.x) * 0.5 + arc_offset.x,
            (p0.y + p2.y) * 0.5 + arc_offset.y,
        );
        let alpha = if !p.healthy || p.stale { 82 } else if has_real_traffic || selected_idx == Some(pl.node_idx) { 245 } else { 165 };
        let stroke = Stroke::new(
            link_width(measured, zoom),
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), alpha),
        );
        if let Some(rates) = p.live_tx_rx.filter(|_| has_real_traffic) {
            // Two independent, directional traces. The luminous length and
            // weight respond only to bytes relayed in this sampling interval.
            let normal = if pl.wing == PeerWing::Bottom { Vec2::X } else { Vec2::Y };
            let gap = (5.0 * zoom).clamp(3.0, 7.0);
            for (i, bytes) in rates.into_iter().enumerate().filter(|(_, n)| *n > 0) {
                let offset = normal * if i == 0 { -gap } else { gap };
                let (a, b, shade) = if i == 0 { (p0, p2, col) } else { (p2, p0, STATE_OK) };
                let points = [a, p1 + 2.0 * offset, b];
                let width = link_width(Some(bytes as f64), zoom);
                draw_link_halo(&painter, points, shade, width);
                painter.add(egui::epaint::QuadraticBezierShape::from_points_stroke(
                    points, false, Color32::TRANSPARENT, Stroke::new(width, shade),
                ));
                let tip = quad_bezier(a, points[1], b, 0.91);
                let towards = (b - tip).normalized();
                painter.arrow(tip - towards * 8.0, towards * 10.0, Stroke::new(2.0_f32, shade));
            }
        } else {
            painter.add(egui::epaint::QuadraticBezierShape::from_points_stroke(
                [p0, p1, p2], false, Color32::TRANSPARENT, stroke,
            ));
        }
        if p.healthy && !p.stale {
            let radius = (stroke.width + 1.6).clamp(2.2, 5.5);
            for end in [p0, p2] {
                let toward = (p1 - end).normalized();
                let port = end + toward * (radius + 1.5);
                painter.circle_filled(port, radius + 1.6, BG_CANVAS);
                painter.circle_filled(port, radius, col);
            }
        }
        screen_peers.push((pl.node_idx, p_rect, col, p0, p1, p2, pl.wing, pl.slot_in_wing));
    }

    // 2. Draw staggered link telemetry pills & peer cards
    let compact_pills = peer_indices.len() >= 9 || zoom < 0.72;
    let card_rects: Vec<Rect> = std::iter::once(hub_rect).chain(screen_peers.iter().map(|p| p.1)).collect();
    let mut label_rects: Vec<Rect> = Vec::with_capacity(screen_peers.len());
    for &(idx, p_rect, col, p0, p1, p2, wing, _slot_in_wing) in &screen_peers {
        let p = &nodes[idx];
        let t_pill = match wing {
            PeerWing::Bottom => 0.72_f32,
            PeerWing::Left | PeerWing::Right => 0.50_f32,
        };
        let pill_center = quad_bezier(p0, p1, p2, t_pill);
        let rtt_text = p.rtt_ms.filter(|ms| ms.is_finite() && *ms >= 0.0)
            .map_or_else(|| "RTT unavailable".to_string(), |ms| format!("{ms:.2} ms"));
        let pill_text = match p.live_tx_rx {
            _ if p.stale => "Telemetry stale".to_owned(),
            _ if !p.healthy => "Unavailable".to_owned(),
            Some([0, 0]) => format!("{rtt_text} · Idle"),
            Some([tx, rx]) => format!("TX  {}\nRX  {}\n{rtt_text}", flow_label(tx as f64), flow_label(rx as f64)),
            None => format!("{rtt_text} · No sample"),
        };
        let pill_text_col = if !p.healthy {
            STATE_ERR
        } else if p.stale {
            STATE_WARN
        } else if p.live_traffic_bps.is_some_and(|bps| bps > 0.0) {
            BRAND_CORE
        } else {
            TEXT_MUTED
        };
        let font_sz = (if compact_pills { 10.5 } else { 12.5 } * zoom).clamp(10.0, 13.0);
        let pill_font = FontId::proportional(font_sz);
        let corridor = match wing {
            PeerWing::Left => hub_rect.left() - p_rect.right(),
            PeerWing::Right => p_rect.left() - hub_rect.right(),
            PeerWing::Bottom => p_rect.width(),
        };
        let galley = fit_text(&painter, &pill_text, pill_font, (corridor - 26.0).max(0.0), pill_text_col);
        let pill_w = galley.size().x + (14.0 * zoom).clamp(10.0, 20.0);
        let pill_h = (galley.size().y + 9.0).max((24.0 * zoom).clamp(19.0, 28.0));
        let pill_rect = [0.0, -18.0 * zoom, 18.0 * zoom].into_iter().map(|dy| {
            Rect::from_center_size(pill_center + Vec2::new(0.0, dy), Vec2::new(pill_w, pill_h))
        }).find(|candidate| corridor >= 76.0 && map_rect.contains_rect(*candidate)
            && !card_rects.iter().chain(label_rects.iter()).any(|taken| taken.expand(4.0).intersects(*candidate)));
        if let Some(pill_rect) = pill_rect {
            label_rects.push(pill_rect);
            painter.rect(
                pill_rect,
                CornerRadius::same(4),
                BG_SURFACE,
                Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 110),
                ),
                StrokeKind::Inside,
            );
            painter.galley(
                Pos2::new(
                    pill_rect.center().x - galley.size().x * 0.5,
                    pill_rect.center().y - galley.size().y * 0.5,
                ),
                galley,
                pill_text_col,
            );
        }

        let is_sel = selected_idx == Some(idx);
        let is_hov = hover_pos.is_some_and(|hp| p_rect.contains(hp));
        if is_hov {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            hovered_node = Some(idx);
        }
        draw_node_card(&painter, p_rect, p, col, is_sel, is_hov, time_secs, zoom);
        if click_pos.is_some_and(|cp| p_rect.contains(cp)) {
            clicked = Some(idx);
        }
    }

    // 3. Draw Hub card cleanly on top
    let hub_col = if hub.healthy { BRAND_COPPER } else { STATE_WARN };
    let hub_hov = hover_pos.is_some_and(|hp| hub_rect.contains(hp));
    if hub_hov {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        hovered_node = Some(hub_idx);
    }
    draw_node_card(
        &painter,
        hub_rect,
        hub,
        hub_col,
        selected_idx == Some(hub_idx),
        hub_hov,
        time_secs,
        zoom,
    );
    if click_pos.is_some_and(|cp| hub_rect.contains(cp)) {
        clicked = Some(hub_idx);
    }

    // 4. Screen-space labels and camera controls stay legible at every zoom level.
    let painter = ui.painter_at(rect);
    let mut count = 0usize;
    let mut sums = [0.0, 0.0];
    for n in nodes.iter().filter(|n| n.role != "hub" && n.healthy && !n.stale) {
        if let Some([tx, rx]) = n.live_tx_rx {
            count += 1;
            sums[0] += tx as f64;
            sums[1] += rx as f64;
        }
    }
    if count > 0 {
        let summary = format!("Model tunnels  ·  {}  ·  Hub TX {}   RX {}   /   {} combined",
            if count == 1 { "1 link".to_owned() } else { format!("{count} links") },
            flow_label(sums[0]), flow_label(sums[1]), bit_label(sums[0] + sums[1]));
        let galley = painter.layout_no_wrap(summary, FontId::proportional(12.0), ACCENT_CYAN);
        if galley.size().x + 340.0 < rect.width() {
            painter.galley(egui::pos2(rect.center().x - galley.size().x * 0.5, rect.top() + 14.0), galley, ACCENT_CYAN);
        }
    }
    painter.text(
        Pos2::new(rect.left() + 16.0, rect.top() + 15.0),
        Align2::LEFT_TOP,
        format!("NETWORK  /  {} {}", nodes.len(), if nodes.len() == 1 { "device" } else { "devices" }),
        FontId::proportional(11.0), TEXT_PRIMARY,
    );
    painter.text(
        Pos2::new(rect.left() + 16.0, rect.bottom() - 17.0),
        Align2::LEFT_CENTER,
        "Drag to pan · Scroll to zoom · Double-click to fit",
        FontId::proportional(10.0), TEXT_DIM,
    );
    let _ = draw_camera_toolbar(
        ui,
        "topo_cam_toolbar",
        toolbar_top_right,
        camera,
        map_rect,
        content_bounds,
        16.0,
    );
    if let Some(idx) = hovered_node {
        response.clone().on_hover_ui(|ui| node_details(ui, &nodes[idx]));
    }

    clicked
}

fn draw_subtle_dot_grid(painter: &Painter, rect: Rect, camera: &CanvasCamera2D) {
    let step = (28.0 * camera.zoom).clamp(18.0, 44.0);
    let origin = camera.world_to_screen(rect, Pos2::ZERO);
    let ox = ((origin.x - rect.left()).rem_euclid(step)) + rect.left();
    let oy = ((origin.y - rect.top()).rem_euclid(step)) + rect.top();
    let cols_est = ((rect.width() / step) as usize).saturating_add(2);
    let rows_est = ((rect.height() / step) as usize).saturating_add(2);
    let dot_est = cols_est.saturating_mul(rows_est);
    let dot_col = Color32::from_rgba_unmultiplied(244, 245, 248, 13);
    let mut grid_mesh = egui::epaint::Mesh::default();
    grid_mesh.vertices.reserve(dot_est.saturating_mul(4));
    grid_mesh.indices.reserve(dot_est.saturating_mul(6));
    let mut gx = ox;
    while gx < rect.right() - 4.0 {
        let mut gy = oy;
        while gy < rect.bottom() - 4.0 {
            grid_mesh.add_colored_rect(
                Rect::from_center_size(Pos2::new(gx, gy), Vec2::splat(1.5)),
                dot_col,
            );
            gy += step;
        }
        gx += step;
    }
    if !grid_mesh.is_empty() {
        painter.add(Shape::mesh(grid_mesh));
    }
}

pub(crate) fn flow_label(bytes: f64) -> String {
    if bytes >= 1e9 {
        format!("{:.2} GB/s", bytes / 1e9)
    } else if bytes >= 1e6 {
        format!("{:.2} MB/s", bytes / 1e6)
    } else if bytes >= 1e3 {
        format!("{:.1} kB/s", bytes / 1e3)
    } else {
        format!("{bytes:.0} B/s")
    }
}

pub(crate) fn bit_label(bytes: f64) -> String {
    let bits = 8.0 * bytes;
    if bits >= 1e9 {
        format!("{:.2} Gbit/s", bits / 1e9)
    } else if bits >= 1e6 {
        format!("{:.2} Mbit/s", bits / 1e6)
    } else if bits >= 1e3 {
        format!("{:.1} kbit/s", bits / 1e3)
    } else {
        format!("{bits:.0} bit/s")
    }
}

pub(crate) fn draw_link_halo(painter: &Painter, points: [Pos2; 3], colour: Color32, width: f32) {
    for (spread, alpha) in [(8.0, 16), (3.0, 38)] {
        let tint = Color32::from_rgba_unmultiplied(colour.r(), colour.g(), colour.b(), alpha);
        painter.add(egui::epaint::QuadraticBezierShape::from_points_stroke(
            points, false, Color32::TRANSPARENT, Stroke::new(width + spread, tint),
        ));
    }
}

pub(crate) fn quad_bezier(p0: Pos2, p1: Pos2, p2: Pos2, t: f32) -> Pos2 {
    let u = 1.0 - t;
    Pos2::new(
        u * u * p0.x + 2.0 * u * t * p1.x + t * t * p2.x,
        u * u * p0.y + 2.0 * u * t * p1.y + t * t * p2.y,
    )
}

/// A single stroke for both views. Aggregated byte counters provide
/// magnitude only. They cannot establish a packet's direction or position.
pub(crate) fn link_width(bytes_per_second: Option<f64>, zoom: f32) -> f32 {
    let weight = bytes_per_second
        .filter(|v| v.is_finite() && *v >= 4_096.0)
        .map_or(0.0, |rate| ((rate.log2() - 12.0) / 18.0).clamp(0.0, 1.0) as f32);
    ((1.75 + 4.0 * weight) * zoom).clamp(1.3, 6.0)
}

pub(crate) fn clip_label(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn fit_text(painter: &Painter, text: &str, font: FontId, width: f32, color: Color32) -> std::sync::Arc<egui::Galley> {
    let full = painter.layout_no_wrap(text.to_string(), font.clone(), color);
    if full.size().x <= width {
        return full;
    }
    let (mut low, mut high) = (0, text.chars().count());
    while low < high {
        let mid = (low + high).div_ceil(2);
        let candidate = painter.layout_no_wrap(clip_label(text, mid), font.clone(), color);
        if candidate.size().x <= width {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    painter.layout_no_wrap(if low == 0 { String::new() } else { clip_label(text, low) }, font, color)
}

fn node_details(ui: &mut Ui, node: &TopologyCanvasNode) {
    ui.set_max_width(360.0);
    ui.strong(if node.display_name.trim().is_empty() { &node.node_id } else { &node.display_name });
    if !node.gpu_model.trim().is_empty() {
        ui.label(&node.gpu_model);
    }
    ui.separator();
    let status = if !node.healthy { "Unhealthy" } else if node.stale { "Telemetry stale" } else { "Connected" };
    ui.label(format!("{status} · {}", if node.role == "hub" { "Primary hub" } else { route_label(&node.route) }));
    if node.role != "hub" {
        ui.label(if node.auth_verified { "Authenticated mesh connection" } else { "Authentication unverified" });
        ui.label(format!("Last heartbeat {} s ago", node.heartbeat_age_s));
    }
    if !node.stale {
        if let Some(rate) = node.live_traffic_bps.filter(|rate| rate.is_finite() && *rate >= 0.0) {
            ui.label(format!("Model tunnels   {}  ·  {}", flow_label(rate), bit_label(rate)));
            if let Some([tx, rx]) = node.live_tx_rx {
                ui.label(format!("Hub TX {}   RX {}", flow_label(tx as f64), flow_label(rx as f64)));
            }
        }
        if let Some([tx, rx]) = node.wire_tx_rx {
            ui.label(format!("QUIC including control and retries  ·  TX {}   RX {}", flow_label(tx as f64), flow_label(rx as f64)));
        }
        if let Some(ms) = node.sample_interval_ms {
            ui.label(format!("Hub sampling interval {ms} ms"));
        }
        if let Some(ms) = node.rtt_ms.filter(|ms| ms.is_finite() && *ms >= 0.0) {
            ui.label(format!("Round trip {ms:.2} ms"));
        }
        if let Some(count) = node.active_requests {
            ui.label(format!("{count} active requests"));
        }
        if node.link_gbps.is_finite() && node.link_gbps > 0.0 {
            ui.label(format!("Reported link capacity {:.2} Gbps", node.link_gbps));
        }
        for gpu in &node.gpus {
            let memory = gpu.used_vram_gb.map_or_else(|| "memory unavailable".into(), |used| format!("{used:.1} / {:.1} GiB used", gpu.total_vram_gb));
            ui.label(format!("GPU {} · {} · {memory}", gpu.index, gpu.name));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_node_card(
    painter: &Painter,
    rect: Rect,
    node: &TopologyCanvasNode,
    accent: Color32,
    selected: bool,
    hovered: bool,
    _time_secs: f64,
    zoom: f32,
) {
    let z = zoom.clamp(0.45, 1.80);
    let compact = z < 0.72;
    let busy = node.healthy && !node.stale && if node.role == "hub" {
        node.active_requests.is_some_and(|count| count > 0)
    } else {
        node.live_tx_rx.is_some_and(|[tx,rx]| tx > 0 || rx > 0)
    };
    if busy || selected {
        painter.rect_filled(
            rect.expand(3.0 * z),
            CornerRadius::same((13.0 * z).clamp(6.0, 18.0) as u8),
            Color32::from_rgba_unmultiplied(BRAND_COPPER.r(), BRAND_COPPER.g(), BRAND_COPPER.b(), 14),
        );
    }
    let card_bg = if hovered {
        BG_HOVER
    } else if node.role == "hub" {
        BG_CARD_HUB
    } else {
        BG_CARD
    };
    let card_border = if !node.healthy {
        STATE_ERR
    } else if node.stale {
        Color32::from_rgba_unmultiplied(STATE_WARN.r(), STATE_WARN.g(), STATE_WARN.b(), 195)
    } else if selected {
        Color32::from_rgba_unmultiplied(BRAND_COPPER.r(), BRAND_COPPER.g(), BRAND_COPPER.b(), 220)
    } else if busy {
        Color32::from_rgba_unmultiplied(BRAND_COPPER.r(), BRAND_COPPER.g(), BRAND_COPPER.b(), 175)
    } else if hovered {
        BORDER_HOVER
    } else {
        BORDER_SUBTLE
    };
    let cr = (10.0 * z).clamp(5.0, 14.0) as u8;
    painter.rect(
        rect,
        CornerRadius::same(cr),
        card_bg,
        Stroke::new(
            if selected || busy || node.stale { 1.6_f32 } else { 1.0_f32 },
            card_border,
        ),
        StrokeKind::Inside,
    );
    // Clean left status rail indicator
    painter.rect_filled(
        Rect::from_min_max(
            Pos2::new(rect.left() + 1.0, rect.top() + 11.0 * z),
            Pos2::new(rect.left() + (3.2 * z).clamp(2.0, 4.5), rect.bottom() - 11.0 * z),
        ),
        CornerRadius::same(2),
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 200),
    );

    let mut right_badge_x = rect.right() - 8.0 * z;
    if node.stale {
        let stale_lbl = "STALE".to_string();
        let sg = painter.layout_no_wrap(
            stale_lbl,
            FontId::new((8.0 * z).clamp(6.5, 11.0), FontFamily::Monospace),
            STATE_WARN,
        );
        let sw = sg.size().x + 8.0 * z;
        let sh = (14.0 * z).clamp(10.0, 18.0);
        let s_rect = Rect::from_min_size(
            Pos2::new(right_badge_x - sw, rect.top() + 10.0 * z),
            Vec2::new(sw, sh),
        );
        painter.rect(
            s_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(STATE_WARN.r(), STATE_WARN.g(), STATE_WARN.b(), 28),
            Stroke::new(
                0.9_f32,
                Color32::from_rgba_unmultiplied(STATE_WARN.r(), STATE_WARN.g(), STATE_WARN.b(), 165),
            ),
            StrokeKind::Inside,
        );
        painter.galley(
            Pos2::new(
                s_rect.center().x - sg.size().x * 0.5,
                s_rect.center().y - sg.size().y * 0.5,
            ),
            sg,
            STATE_WARN,
        );
        right_badge_x = s_rect.left() - 4.0 * z;
    } else if busy {
        let dot_pos = Pos2::new(right_badge_x - 5.0 * z, rect.top() + 17.0 * z);
        let dot_col = if node.active_requests.is_some_and(|count| count > 0) {
            BRAND_COPPER
        } else {
            STATE_OK
        };
        painter.circle_filled(dot_pos, (3.8 * z).clamp(2.4, 5.5), dot_col);
        right_badge_x = dot_pos.x - 8.0 * z;
    }

    // Refined monochrome OS tag (`MAC` / `WIN` / `LNX`)
    let (os_lbl, os_col) = os_tag_style(&node.os_family);
    let os_w = 27.0 * z;
    let os_h = (13.0 * z).clamp(10.0, 17.0);
    let os_rect = Rect::from_min_size(
        Pos2::new(right_badge_x - os_w, rect.top() + 10.5 * z),
        Vec2::new(os_w, os_h),
    );
    painter.rect(
        os_rect,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(os_col.r(), os_col.g(), os_col.b(), 18),
        Stroke::new(
            0.8_f32,
            Color32::from_rgba_unmultiplied(os_col.r(), os_col.g(), os_col.b(), 72),
        ),
        StrokeKind::Inside,
    );
    painter.text(
        os_rect.center(),
        Align2::CENTER_CENTER,
        os_lbl,
        FontId::new((7.8 * z).clamp(6.2, 10.5), FontFamily::Monospace),
        os_col,
    );

    let painter = painter.with_clip_rect(rect.shrink(2.0 * z));
    let x = rect.left() + 12.0 * z;
    let label_name = if node.display_name.trim().is_empty() {
        node.node_id.as_str()
    } else {
        node.display_name.as_str()
    };
    let title_x = if node.role == "hub" {
        let emblem_c = Pos2::new(x + 5.5 * z, rect.top() + 17.5 * z);
        let r = 5.0 * z;
        let diamond = vec![
            Pos2::new(emblem_c.x, emblem_c.y - r),
            Pos2::new(emblem_c.x + r, emblem_c.y),
            Pos2::new(emblem_c.x, emblem_c.y + r),
            Pos2::new(emblem_c.x - r, emblem_c.y),
        ];
        painter.add(Shape::convex_polygon(diamond, BRAND_COPPER, Stroke::NONE));
        painter.circle_filled(emblem_c, (1.8 * z).clamp(1.1, 2.8), BG_CANVAS);
        x + 15.5 * z
    } else if node.auth_verified && !compact {
        let lock_w = 32.0 * z;
        let lock_rect = Rect::from_min_size(
            Pos2::new(x, rect.top() + 11.0 * z),
            Vec2::new(lock_w, os_h),
        );
        painter.rect(
            lock_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(STATE_OK.r(), STATE_OK.g(), STATE_OK.b(), 22),
            Stroke::new(
                0.8_f32,
                Color32::from_rgba_unmultiplied(STATE_OK.r(), STATE_OK.g(), STATE_OK.b(), 120),
            ),
            StrokeKind::Inside,
        );
        painter.text(
            lock_rect.center(),
            Align2::CENTER_CENTER,
            "AUTH",
            FontId::new((8.0 * z).clamp(6.2, 10.5), FontFamily::Monospace),
            STATE_OK,
        );
        x + lock_w + 5.5 * z
    } else {
        x
    };

    let title = fit_text(&painter, label_name,
        FontId::proportional((12.6 * z).clamp(8.5, 17.0)),
        (os_rect.left() - title_x - 6.0 * z).max(0.0), TEXT_PRIMARY);
    painter.galley(Pos2::new(title_x, rect.top() + 17.5 * z - title.size().y * 0.5), title, TEXT_PRIMARY);
    let gpu_summary = if node.gpus.len() > 1 {
        format!("{}x · {}", node.gpus.len(), node.gpu_model)
    } else {
        node.gpu_model.clone()
    };
    let gpu = fit_text(&painter, &gpu_summary,
        FontId::proportional((10.3 * z).clamp(7.4, 14.0)),
        rect.width() - 24.0 * z, TEXT_MUTED);
    painter.galley(Pos2::new(x, rect.top() + (if compact { 43.0 } else { 34.5 }) * z - gpu.size().y * 0.5), gpu, TEXT_MUTED);
    let memory = if node.stale { "Memory reading stale".to_string() } else {
            match (node.usable_vram_gb, node.total_vram_gb) {
                (Some(available), Some(total)) => format!("{available:.1} / {total:.1} GiB available"),
                (Some(available), None) => format!("{available:.1} GiB available"),
                _ => "Memory reading unavailable".to_string(),
            }
        };
    let memory = fit_text(&painter, &memory,
        FontId::new((10.0 * z).clamp(8.0, 13.5), FontFamily::Monospace),
        rect.width() - 24.0 * z, TEXT_PRIMARY);
    painter.galley(Pos2::new(x, rect.top() + (if compact { 69.0 } else { 52.0 }) * z - memory.size().y * 0.5), memory, TEXT_PRIMARY);
    let mut tel_parts = Vec::with_capacity(3);
    if !node.stale && node.temp_c > 0 {
        tel_parts.push(format!("{}°C", node.temp_c));
    }
    if !node.stale && node.power_w > 0 {
        tel_parts.push(format!("{}W", node.power_w));
    }
    tel_parts.push(if node.stale { "Telemetry stale".to_string() } else {
        node.gpu_util_pct.map_or_else(|| "GPU unverified".to_string(), |pct| format!("{pct}% GPU"))
    });
    let telemetry = fit_text(&painter, &tel_parts.join(" · "),
        FontId::new((9.6 * z).clamp(8.0, 13.0), FontFamily::Monospace),
        rect.width() - 24.0 * z, TEXT_MUTED);
    painter.galley(Pos2::new(x, rect.top() + (if compact { 94.0 } else { 69.0 }) * z - telemetry.size().y * 0.5), telemetry, TEXT_MUTED);
    if !compact {
    painter.text(
        Pos2::new(x, rect.top() + 85.5 * z),
        Align2::LEFT_CENTER,
        if node.stale { format!("Last heartbeat {}s ago", node.heartbeat_age_s) }
        else { format_bus_status_line(&node.os_family, &node.pcie_link, node.lost_packets) },
        FontId::proportional((9.5 * z).clamp(7.0, 13.0)),
        if !node.healthy {
            STATE_ERR
        } else if node.stale {
            STATE_WARN
        } else {
            TEXT_MUTED
        },
    );
    }

    // Multi-GPU stacked per-GPU mini VRAM bars (`GPU 0`, `GPU 1`, up to 4 stacked micro-bars)
    if !compact && !node.stale && node.gpus.len() > 1 {
        let shown = node.gpus.len().min(4);
        let extra_gpus = node.gpus.len().saturating_sub(shown);
        let start_y = rect.top() + 98.5 * z;
        for (row_idx, g) in node.gpus.iter().take(shown).enumerate() {
            let ry = start_y + (row_idx as f32) * 10.0 * z;
            let lbl = if row_idx + 1 == shown && extra_gpus > 0 {
                format!("G{}+{}", g.index, extra_gpus)
            } else {
                format!("GPU {}", g.index)
            };
            painter.text(
                Pos2::new(x, ry + 2.5 * z),
                Align2::LEFT_CENTER,
                lbl,
                FontId::new((7.8 * z).clamp(6.2, 10.5), FontFamily::Monospace),
                TEXT_DIM,
            );
            let bar_left = x + 34.0 * z;
            let right_txt = g.used_vram_gb.filter(|_| g.total_vram_gb > 0.0).map_or_else(
                || "Unavailable".to_string(), |used| format!("{used:.1}/{:.1} GiB", g.total_vram_gb));
            let rg = painter.layout_no_wrap(
                right_txt,
                FontId::new((7.8 * z).clamp(6.2, 10.5), FontFamily::Monospace),
                TEXT_MUTED,
            );
            let bar_right = (rect.right() - 10.0 * z - rg.size().x - 5.0 * z).max(bar_left + 16.0);
            let bw = (bar_right - bar_left).max(16.0);
            let bh = (4.0 * z).clamp(2.5, 5.5);
            let brect = Rect::from_min_size(Pos2::new(bar_left, ry + 0.5 * z), Vec2::new(bw, bh));
            painter.rect_filled(brect, CornerRadius::same(2), BG_TRACK);
            let frac = if g.total_vram_gb > 0.05 {
                (g.used_vram_gb.unwrap_or(0.0) / g.total_vram_gb).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            if frac > 0.005 {
                let g_col = if frac >= 0.85 { STATE_WARN } else { BRAND_COPPER };
                painter.rect_filled(
                    Rect::from_min_size(brect.min, Vec2::new((bw * frac).max(2.0), bh)),
                    CornerRadius::same(2),
                    g_col,
                );
            }
            painter.galley(
                Pos2::new(
                    rect.right() - 9.0 * z - rg.size().x,
                    ry + 2.5 * z - rg.size().y * 0.5,
                ),
                rg,
                TEXT_MUTED,
            );
        }
    } else if !node.stale && node.gpu_util_pct.is_some() {
        // A bar is shown only when utilisation was reported.
        let bar_w = (rect.width() - 24.0 * z).max(32.0);
        let bh = (4.0 * z).clamp(2.5, 5.5);
        let bar_rect = Rect::from_min_size(
            Pos2::new(x, rect.bottom() - 11.5 * z),
            Vec2::new(bar_w, bh),
        );
        painter.rect_filled(bar_rect, CornerRadius::same(2), BG_TRACK);
        let util_frac = (node.gpu_util_pct.unwrap_or(0) as f32 / 100.0).clamp(0.0, 1.0);
        if util_frac > 0.005 {
            let util_col = if node.gpu_util_pct.is_some_and(|pct| pct >= 85) {
                STATE_WARN
            } else if node.active_requests.is_some_and(|count| count > 0) {
                BRAND_COPPER
            } else {
                accent
            };
            painter.rect_filled(
                Rect::from_min_size(bar_rect.min, Vec2::new((bar_w * util_frac).max(2.0), bh)),
                CornerRadius::same(2),
                util_col,
            );
        }
    }
}
