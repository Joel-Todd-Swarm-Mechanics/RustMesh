//! Real-Time 3-Tier Network Topology & Fleet Health Radar canvas painter for RustMesh Studio.
//!
//! Ground-truth visual contract:
//! - Places the ACTUAL Primary Hub machine (`is_hub == true`) at the exact world origin `(0, 0)`.
//! - Groups observed routes on schematic rings, with interactive camera zoom, pan and fit.
//!   Ring distance represents route grouping rather than physical distance or measured RTT.
//! - Briefly acknowledges newly completed patrols without implying a physical scan path.
//! - Surfaces real detected issue pills under affected nodes and always visualizes active
//!   autonomous remediation (whether model-assisted or deterministic rules).

use std::time::{Duration, Instant};

use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Frame, Margin, Painter, Pos2, Rect,
    RichText, ScrollArea, Sense, Shape, Stroke, StrokeKind, Ui, Vec2,
};

use crate::canvas_camera::{draw_camera_toolbar, CanvasCamera2D};
use crate::canvas_topology::{clip_label, quad_bezier};
use crate::theme::{
    os_tag_style, ACCENT_CYAN, ACCENT_VIOLET, BG_CANVAS, BG_CARD, BG_CARD_HUB, BG_COPPER_TINT,
    BG_HOVER, BG_INSET, BG_SURFACE, BG_TRACK, BORDER_SUBTLE, BRAND_AMBER, BRAND_COPPER, STATE_ERR,
    STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};

#[derive(Debug, Clone)]
pub struct SentinelNodeVisual {
    pub node_id: String,
    pub display_name: String,
    pub is_hub: bool,
    pub route_label: String,
    pub os_family: String,
    pub gpu_short: String,
    /// Patrol belief's estimated probability of a healthy state, in percent.
    pub health_pct: Option<f32>,
    pub temp_c: u32,
    pub power_w: u32,
    /// Scheduler-usable share of reported VRAM, rather than physical allocation.
    pub vram_usable_pct: f32,
    pub vram_free_gb: f32,
    pub vram_total_gb: f32,
    pub is_shielded: bool,
    pub is_standby: bool,
    pub is_offline: bool,
    pub active_verb: Option<String>,
    pub rtt_ms: f32,
    pub active_requests: u64,
    pub live_traffic_bps: Option<f64>,
    /// Real detected telemetry issues `(short_label, is_critical)` rendered as pills under affected cards.
    pub issue_tags: Vec<(String, bool)>,
    /// True whenever autonomous remediation (model-assisted or deterministic) is targeting this node.
    pub is_remediating: bool,
}

#[derive(Debug, Clone)]
pub struct SentinelCoreVisual {
    pub online: bool,
    pub patrol_cycles: u64,
    pub patrol_sample: Option<SentinelPatrolSample>,
    pub protecting_hub: bool,
    pub healing_active: bool,
    pub llm_enabled: bool,
    pub llm_fixer_active: bool,
    pub llm_target_node_id: Option<String>,
    pub llm_phase: String,
    pub llm_exact_action: String,
    pub llm_step_index: u8,
    pub llm_step_total: u8,
    pub llm_model_label: String,
    pub llm_confidence_pct: Option<f32>,
    pub patrol_interval_secs: f32,
    pub caption: String,
    pub open_escalations: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SentinelPatrolSample {
    pub cycles: u64,
    pub emitted_epoch_ms: u64,
    pub received_at: Instant,
    pub connection_generation: u64,
}

#[derive(Debug, Clone, Copy)]
struct RadarSweepFrame {
    progress: f32,
    beam_angle_cw_from_top: f32,
    fade: f32,
}

/// Real patrol-triggered 360-degree radar sweep state.
/// Triggers strictly when `patrol_cycles` increments on a fresh continuous stream,
/// sweeps smoothly once over 2.4 seconds, and settles to complete stillness (0% idle motion).
#[derive(Clone, Default)]
struct RadarScanState {
    previous: Option<SentinelPatrolSample>,
    sweep_started_at: Option<Instant>,
}

impl RadarScanState {
    const SWEEP_DURATION_SECS: f32 = 2.4;

    fn observe(&mut self, sample: Option<SentinelPatrolSample>, now: Instant) -> Option<RadarSweepFrame> {
        let fresh = sample.filter(|sample| {
            now.checked_duration_since(sample.received_at)
                .is_some_and(|age| age < Duration::from_secs(5))
        });
        let Some(next) = fresh else {
            self.previous = None;
            self.sweep_started_at = None;
            return None;
        };
        if let Some(previous) = self.previous {
            let continuous = next.connection_generation == previous.connection_generation
                && next.emitted_epoch_ms >= previous.emitted_epoch_ms
                && next.cycles >= previous.cycles
                && next.received_at.checked_duration_since(previous.received_at)
                    .is_some_and(|gap| gap < Duration::from_secs(5));
            if !continuous {
                self.sweep_started_at = None;
            } else if next.emitted_epoch_ms > previous.emitted_epoch_ms
                && next.received_at > previous.received_at
                && next.cycles > previous.cycles
            {
                self.sweep_started_at = Some(now);
            }
        }
        self.previous = Some(next);
        self.sweep_started_at.and_then(|started| {
            let elapsed = now.checked_duration_since(started)?.as_secs_f32();
            if elapsed >= Self::SWEEP_DURATION_SECS {
                return None;
            }
            let progress = (elapsed / Self::SWEEP_DURATION_SECS).clamp(0.0, 1.0);
            let fade_in = (progress / 0.08).min(1.0);
            let fade_out = ((1.0 - progress) / 0.16).min(1.0);
            Some(RadarSweepFrame {
                progress,
                beam_angle_cw_from_top: progress * std::f32::consts::TAU,
                fade: (fade_in * fade_out).clamp(0.0, 1.0),
            })
        })
    }
}

fn node_sweep_illumination(sweep: Option<RadarSweepFrame>, node_cw_from_top: f32) -> f32 {
    let Some(sw) = sweep else {
        return 0.0;
    };
    if sw.beam_angle_cw_from_top < node_cw_from_top {
        return 0.0;
    }
    let lag = sw.beam_angle_cw_from_top - node_cw_from_top;
    if lag >= 1.15 {
        return 0.0;
    }
    ((1.0 - lag / 1.15).powf(1.4) * sw.fade).clamp(0.0, 1.0)
}

fn thermal_color(temp_c: u32) -> Color32 {
    if temp_c >= 75 {
        STATE_ERR
    } else if temp_c >= 65 {
        STATE_WARN
    } else {
        STATE_OK
    }
}

fn draw_radar_sweep_wave(
    painter: &Painter,
    center: Pos2,
    outer_r: f32,
    r_lan_s: f32,
    r_wan_s: f32,
    sw: RadarSweepFrame,
) {
    let lead_rad = sw.beam_angle_cw_from_top - std::f32::consts::FRAC_PI_2;
    let sector_span = 0.92_f32;
    let steps = 28usize;

    // Translucent emerald-to-copper trailing radar sector mesh
    let mut mesh = egui::epaint::Mesh::default();
    let center_col = Color32::from_rgba_unmultiplied(
        STATE_OK.r(),
        STATE_OK.g(),
        STATE_OK.b(),
        (16.0 * sw.fade) as u8,
    );
    mesh.colored_vertex(center, center_col);
    for i in 0..=steps {
        let t = i as f32 / steps as f32; // 0 = trail tail, 1 = leading ray
        let a = lead_rad - sector_span * (1.0 - t);
        let pt = Pos2::new(center.x + outer_r * a.cos(), center.y + outer_r * a.sin());
        let r = (STATE_OK.r() as f32 * (1.0 - t) + BRAND_COPPER.r() as f32 * t) as u8;
        let g = (STATE_OK.g() as f32 * (1.0 - t) + BRAND_COPPER.g() as f32 * t) as u8;
        let b = (STATE_OK.b() as f32 * (1.0 - t) + BRAND_COPPER.b() as f32 * t) as u8;
        let alpha = (t.powf(1.8) * 52.0 * sw.fade) as u8;
        mesh.colored_vertex(pt, Color32::from_rgba_unmultiplied(r, g, b, alpha));
    }
    for i in 1..=steps as u32 {
        mesh.add_triangle(0, i, i + 1);
    }
    painter.add(Shape::mesh(mesh));

    // Crisp illuminated arc segments on the compass bezel and range rings inside the sweep tail
    for (ring_r, width, base_a) in [(outer_r, 1.8_f32, 135.0_f32), (r_wan_s, 1.3_f32, 90.0_f32), (r_lan_s, 1.2_f32, 80.0_f32)] {
        if ring_r > 24.0 {
            draw_radial_arc(
                painter,
                center,
                ring_r,
                lead_rad - sector_span * 0.65,
                sector_span * 0.65,
                Stroke::new(
                    width,
                    Color32::from_rgba_unmultiplied(
                        STATE_OK.r(),
                        STATE_OK.g(),
                        STATE_OK.b(),
                        (base_a * sw.fade) as u8,
                    ),
                ),
            );
        }
    }

    // Leading luminous sweep ray + soft outer glow
    let tip = Pos2::new(
        center.x + outer_r * lead_rad.cos(),
        center.y + outer_r * lead_rad.sin(),
    );
    painter.line_segment(
        [center, tip],
        Stroke::new(
            4.2_f32,
            Color32::from_rgba_unmultiplied(
                BRAND_COPPER.r(),
                BRAND_COPPER.g(),
                BRAND_COPPER.b(),
                (54.0 * sw.fade) as u8,
            ),
        ),
    );
    painter.line_segment(
        [center, tip],
        Stroke::new(
            1.6_f32,
            Color32::from_rgba_unmultiplied(
                BRAND_AMBER.r(),
                BRAND_AMBER.g(),
                BRAND_AMBER.b(),
                (225.0 * sw.fade) as u8,
            ),
        ),
    );
    painter.circle_filled(
        tip,
        3.0,
        Color32::from_rgba_unmultiplied(
            BRAND_AMBER.r(),
            BRAND_AMBER.g(),
            BRAND_AMBER.b(),
            (235.0 * sw.fade) as u8,
        ),
    );
}

fn draw_live_traffic_beam(
    painter: &Painter,
    pts: [Pos2; 3],
    bps: f64,
    time_secs: f64,
    z: f32,
) {
    let speed = (0.38 + (bps.max(1.0).log10() as f32 - 3.0).clamp(0.0, 4.0) * 0.14).clamp(0.38, 0.95);
    let base_t = (time_secs as f32 * speed).rem_euclid(1.0);
    for phase in [0.0_f32, 0.5_f32] {
        let t_head = (base_t + phase).rem_euclid(1.0);
        if !(0.06..=0.94).contains(&t_head) {
            continue;
        }
        let tail_steps = 8usize;
        let tail_len = 0.14_f32;
        let seg_pts: Vec<Pos2> = (0..=tail_steps)
            .map(|i| {
                let frac = i as f32 / tail_steps as f32;
                let t = (t_head - tail_len * (1.0 - frac)).clamp(0.0, 1.0);
                quad_bezier(pts[0], pts[1], pts[2], t)
            })
            .collect();
        painter.add(Shape::line(
            seg_pts,
            Stroke::new(
                (2.6 * z).clamp(1.6, 3.6),
                Color32::from_rgba_unmultiplied(ACCENT_CYAN.r(), ACCENT_CYAN.g(), ACCENT_CYAN.b(), 195),
            ),
        ));
        let head = quad_bezier(pts[0], pts[1], pts[2], t_head);
        let prev = quad_bezier(pts[0], pts[1], pts[2], (t_head - 0.025).max(0.0));
        let dir = (head - prev).normalized();
        let perp = Vec2::new(-dir.y, dir.x);
        let chev_len = (6.0 * z).clamp(4.0, 8.5);
        let chev_w = (3.4 * z).clamp(2.2, 4.8);
        let left_wing = head - dir * chev_len + perp * chev_w;
        let right_wing = head - dir * chev_len - perp * chev_w;
        painter.circle_filled(
            head,
            (4.6 * z).clamp(2.8, 6.2),
            Color32::from_rgba_unmultiplied(ACCENT_CYAN.r(), ACCENT_CYAN.g(), ACCENT_CYAN.b(), 72),
        );
        painter.line_segment([left_wing, head], Stroke::new((1.5 * z).clamp(1.1, 2.2), TEXT_PRIMARY));
        painter.line_segment([right_wing, head], Stroke::new((1.5 * z).clamp(1.1, 2.2), TEXT_PRIMARY));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RadarDensityTier {
    FullCards,
    CompactCapsules,
    BlipsAndList,
}

fn node_details(ui: &mut Ui, node: &SentinelNodeVisual) {
    ui.set_max_width(320.0);
    ui.label(RichText::new(&node.display_name).size(14.0).strong());
    if !node.gpu_short.is_empty() { ui.label(&node.gpu_short); }
    ui.label(format!("Estimated health probability · {}", health_text(node)));
    ui.label(memory_text(node));
    ui.label(format!("{} · {}", node.route_label, latency_text(node)));
    if !node.is_offline {
        if node.active_requests > 0 { ui.label(format!("{} active requests", node.active_requests)); }
        if node.temp_c > 0 { ui.label(format!("{}°C", node.temp_c)); }
        if node.power_w > 0 { ui.label(format!("{} W", node.power_w)); }
        if !node.is_hub { ui.label(format!("Model traffic · {}", format_live_rate(node.live_traffic_bps))); }
    }
    for (issue, critical) in &node.issue_tags {
        ui.colored_label(if *critical { STATE_ERR } else { STATE_WARN }, issue);
    }
}

fn draw_target_lock_brackets(painter: &Painter, rect: Rect, color: Color32, arm: f32) {
    let stroke = Stroke::new(2.0_f32, color);
    painter.line_segment([rect.left_top(), Pos2::new(rect.left() + arm, rect.top())], stroke);
    painter.line_segment([rect.left_top(), Pos2::new(rect.left(), rect.top() + arm)], stroke);
    painter.line_segment([rect.right_top(), Pos2::new(rect.right() - arm, rect.top())], stroke);
    painter.line_segment([rect.right_top(), Pos2::new(rect.right(), rect.top() + arm)], stroke);
    painter.line_segment([rect.left_bottom(), Pos2::new(rect.left() + arm, rect.bottom())], stroke);
    painter.line_segment([rect.left_bottom(), Pos2::new(rect.left(), rect.bottom() - arm)], stroke);
    painter.line_segment([rect.right_bottom(), Pos2::new(rect.right() - arm, rect.bottom())], stroke);
    painter.line_segment([rect.right_bottom(), Pos2::new(rect.right(), rect.bottom() - arm)], stroke);
}

fn short_gpu_label(gpu: &str) -> String {
    gpu.replace("NVIDIA GeForce ", "")
        .replace("AMD Radeon ", "")
        .replace("Laptop GPU", "Laptop")
}

fn format_live_rate(bps: Option<f64>) -> String {
    match bps.filter(|rate| rate.is_finite() && *rate >= 0.0) {
        Some(0.0) => "Idle".to_string(),
        Some(rate) => crate::canvas_topology::flow_label(rate),
        None => "Traffic unavailable".to_string(),
    }
}

fn node_status_color(n: &SentinelNodeVisual) -> Color32 {
    if n.is_offline {
        STATE_ERR
    } else if n.is_shielded {
        STATE_WARN
    } else if n.issue_tags.iter().any(|(_, critical)| *critical) {
        STATE_ERR
    } else if !n.issue_tags.is_empty() {
        STATE_WARN
    } else {
        match n.health_pct.filter(|health| health.is_finite()) {
            Some(health) if health >= 90.0 => STATE_OK,
            Some(health) if health >= 65.0 => STATE_WARN,
            Some(_) => STATE_ERR,
            None => TEXT_MUTED,
        }
    }
}

fn health_text(n: &SentinelNodeVisual) -> String {
    if n.is_offline { "Unavailable".to_string() }
    else { n.health_pct.filter(|h| h.is_finite()).map_or_else(|| "Health unavailable".to_string(), |h| format!("{h:.0}%")) }
}

fn memory_text(n: &SentinelNodeVisual) -> String {
    if n.is_offline || !n.vram_total_gb.is_finite() || !n.vram_free_gb.is_finite() || n.vram_total_gb <= 0.0 {
        "VRAM unavailable".to_string()
    } else {
        format!("{:.1} / {:.0} GiB free", n.vram_free_gb, n.vram_total_gb)
    }
}

fn latency_text(n: &SentinelNodeVisual) -> String {
    if n.is_hub { "Local".to_string() }
    else if n.is_offline || !n.rtt_ms.is_finite() || n.rtt_ms <= 0.0 { "RTT unavailable".to_string() }
    else { format!("{:.1} ms", n.rtt_ms) }
}

fn is_wan_or_outer_ring(n: &SentinelNodeVisual) -> bool {
    n.is_offline || !matches!(n.route_label.as_str(),
        "Direct Ethernet" | "Home LAN" | "Local Hub" | "Primary Hub")
}

fn is_node_remediation_target(
    core: &SentinelCoreVisual,
    remediation_visually_active: bool,
    n: &SentinelNodeVisual,
) -> bool {
    if n.is_remediating {
        return true;
    }
    remediation_visually_active
        && (core
            .llm_target_node_id
            .as_deref()
            .is_some_and(|tid| {
                !tid.is_empty()
                    && (tid.eq_ignore_ascii_case(&n.node_id)
                        || tid.eq_ignore_ascii_case(&n.display_name))
            })
)
}

fn fit_text_to_width(
    painter: &Painter,
    prefix: &str,
    action: &str,
    font: &FontId,
    max_width_px: f32,
) -> String {
    let full = format!("{prefix}{action}");
    let fits = |text: &str| painter.layout_no_wrap(text.to_owned(), font.clone(), TEXT_PRIMARY)
        .size().x <= max_width_px.max(0.0);
    if fits(&full) { return full; }
    let chars: Vec<char> = full.chars().collect();
    let (mut low, mut high) = (0, chars.len());
    while low < high {
        let middle = (low + high).div_ceil(2);
        let candidate = format!("{}…", chars[..middle].iter().collect::<String>());
        if fits(&candidate) { low = middle; } else { high = middle - 1; }
    }
    if low == 0 { String::new() }
    else { format!("{}…", chars[..low].iter().collect::<String>()) }
}

fn draw_radial_arc(
    painter: &Painter,
    center: Pos2,
    radius: f32,
    start_angle: f32,
    sweep_angle: f32,
    stroke: Stroke,
) {
    let steps = 36usize;
    let pts: Vec<Pos2> = (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            let a = start_angle + sweep_angle * t;
            Pos2::new(center.x + radius * a.cos(), center.y + radius * a.sin())
        })
        .collect();
    painter.add(Shape::line(pts, stroke));
}


fn draw_issue_pills_under_card(
    painter: &Painter,
    card_rect: Rect,
    issue_tags: &[(String, bool)],
    z: f32,
) {
    if issue_tags.is_empty() {
        return;
    }
    let font = FontId::new((7.8 * z).clamp(6.5, 10.2), FontFamily::Monospace);
    let shown: Vec<(&str, Color32, std::sync::Arc<egui::Galley>)> = issue_tags
        .iter()
        .take(2)
        .map(|(txt, crit)| {
            let col = if *crit { STATE_ERR } else { STATE_WARN };
            let g = painter.layout_no_wrap(clip_label(txt, 14), font.clone(), col);
            (txt.as_str(), col, g)
        })
        .collect();
    let pad_x = (8.0 * z).clamp(6.0, 12.0);
    let gap = (4.0 * z).clamp(3.0, 6.0);
    let pill_h = (14.5 * z).clamp(11.0, 18.0);
    let total_w: f32 = shown.iter().map(|(_, _, g)| g.size().x + pad_x).sum::<f32>()
        + gap * (shown.len().saturating_sub(1) as f32);
    let mut cur_x = card_rect.center().x - total_w * 0.5;
    let top_y = card_rect.bottom() + (3.5 * z).clamp(2.5, 5.5);
    for (_, col, g) in shown {
        let pw = g.size().x + pad_x;
        let prect = Rect::from_min_size(Pos2::new(cur_x, top_y), Vec2::new(pw, pill_h));
        painter.rect(
            prect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(BG_INSET.r(), BG_INSET.g(), BG_INSET.b(), 242),
            Stroke::new(
                0.9_f32,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 175),
            ),
            StrokeKind::Inside,
        );
        painter.galley(
            Pos2::new(
                prect.center().x - g.size().x * 0.5,
                prect.center().y - g.size().y * 0.5,
            ),
            g,
            col,
        );
        cur_x += pw + gap;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_full_node_card(
    painter: &Painter,
    n_rect: Rect,
    n: &SentinelNodeVisual,
    is_sel: bool,
    is_hov: bool,
    is_target_card: bool,
    sweep_glow: f32,
    z: f32,
) {
    let ring_col = if n.is_hub && !n.is_shielded && !n.is_offline
        && n.health_pct.is_some_and(|health| health >= 90.0) {
        BRAND_COPPER
    } else {
        node_status_color(n)
    };
    if sweep_glow > 0.01 {
        let glow_col = if n.is_offline || !n.issue_tags.is_empty() {
            ring_col
        } else {
            STATE_OK
        };
        painter.rect_stroke(
            n_rect.expand(4.2 * z),
            CornerRadius::same((14.0 * z).clamp(6.0, 18.0) as u8),
            Stroke::new(
                (2.2 * z).clamp(1.4, 3.0),
                Color32::from_rgba_unmultiplied(
                    glow_col.r(),
                    glow_col.g(),
                    glow_col.b(),
                    (175.0 * sweep_glow) as u8,
                ),
            ),
            StrokeKind::Outside,
        );
        painter.rect_filled(
            n_rect.expand(2.2 * z),
            CornerRadius::same((12.0 * z).clamp(5.0, 16.0) as u8),
            Color32::from_rgba_unmultiplied(
                glow_col.r(),
                glow_col.g(),
                glow_col.b(),
                (26.0 * sweep_glow) as u8,
            ),
        );
    }
    if is_target_card {
        let lock_col = Color32::from_rgba_unmultiplied(
            ACCENT_VIOLET.r(),
            ACCENT_VIOLET.g(),
            ACCENT_VIOLET.b(),
            200,
        );
        draw_target_lock_brackets(painter, n_rect.expand(5.0 * z), lock_col, 11.0 * z);
    }
    if is_sel || is_hov {
        painter.rect_stroke(
            n_rect.expand(2.8 * z),
            CornerRadius::same((13.0 * z).clamp(6.0, 17.0) as u8),
            Stroke::new(
                if is_sel { 1.8_f32 } else { 1.2_f32 },
                Color32::from_rgba_unmultiplied(
                    BRAND_COPPER.r(),
                    BRAND_COPPER.g(),
                    BRAND_COPPER.b(),
                    if is_sel { 210 } else { 105 },
                ),
            ),
            StrokeKind::Outside,
        );
    }
    let card_fill = if is_hov {
        BG_HOVER
    } else if n.is_hub {
        BG_CARD_HUB
    } else {
        BG_CARD
    };
    let card_stroke = if n.is_hub && !n.is_shielded && !n.is_offline {
        Color32::from_rgba_unmultiplied(BRAND_COPPER.r(), BRAND_COPPER.g(), BRAND_COPPER.b(), 190)
    } else if is_sel || n.is_offline || n.is_shielded || !n.issue_tags.is_empty() {
        Color32::from_rgba_unmultiplied(ring_col.r(), ring_col.g(), ring_col.b(), 200)
    } else {
        BORDER_SUBTLE
    };
    painter.rect(
        n_rect,
        CornerRadius::same((10.5 * z).clamp(5.0, 15.0) as u8),
        card_fill,
        Stroke::new(if is_sel || n.is_hub { 1.6_f32 } else { 1.0_f32 }, card_stroke),
        StrokeKind::Inside,
    );

    // Dual concentric radial gauge: outer Health ring + inner crisp VRAM utilization arc
    let gauge_c = Pos2::new(n_rect.left() + 30.0 * z, n_rect.center().y);
    let gauge_r = 19.5 * z;
    let vram_r = 14.2 * z;
    painter.circle_stroke(gauge_c, gauge_r, Stroke::new((2.6 * z).clamp(1.7, 3.6), BG_TRACK));
    if let Some(health) = n.health_pct.filter(|h| !n.is_offline && h.is_finite()) {
        draw_radial_arc(
            painter,
            gauge_c,
            gauge_r,
            -std::f32::consts::FRAC_PI_2,
            health.clamp(0.0, 100.0) / 100.0 * std::f32::consts::TAU,
            Stroke::new((2.8 * z).clamp(1.9, 3.8), ring_col),
        );
    }
    painter.circle_stroke(
        gauge_c,
        vram_r,
        Stroke::new(
            (2.0 * z).clamp(1.3, 2.8),
            Color32::from_rgba_unmultiplied(BG_TRACK.r(), BG_TRACK.g(), BG_TRACK.b(), 170),
        ),
    );
    if !n.is_offline && n.vram_total_gb > 0.01 && n.vram_free_gb.is_finite() {
        let used_frac = (1.0 - (n.vram_free_gb / n.vram_total_gb).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        if used_frac > 0.01 {
            let vram_arc_col = if used_frac >= 0.90 {
                STATE_ERR
            } else if used_frac >= 0.75 {
                STATE_WARN
            } else {
                ACCENT_CYAN
            };
            draw_radial_arc(
                painter,
                gauge_c,
                vram_r,
                -std::f32::consts::FRAC_PI_2,
                used_frac * std::f32::consts::TAU,
                Stroke::new((2.1 * z).clamp(1.4, 3.0), vram_arc_col),
            );
        }
    }
    let gauge_txt = if n.is_offline {
        "OFF".to_string()
    } else {
        n.health_pct.filter(|h| h.is_finite()).map_or_else(|| "n/a".to_string(), |health| format!("{health:.0}%"))
    };
    painter.text(
        gauge_c,
        Align2::CENTER_CENTER,
        gauge_txt,
        FontId::new((if n.is_offline { 8.8 } else { 9.6 } * z).clamp(6.8, 13.0), FontFamily::Monospace),
        if n.is_offline { STATE_ERR } else { TEXT_PRIMARY },
    );

    let tx = n_rect.left() + 56.0 * z;
    let mut right_edge_x = n_rect.right() - 8.0 * z;
    if !n.os_family.trim().is_empty() {
        let (os_tag, os_col) = os_tag_style(&n.os_family);
        if os_tag != "OS" {
            let os_w = 24.0 * z;
            let os_h = (12.0 * z).clamp(9.0, 16.0);
            let os_r = Rect::from_min_size(
                Pos2::new(right_edge_x - os_w, n_rect.top() + 11.0 * z),
                Vec2::new(os_w, os_h),
            );
            painter.rect(
                os_r,
                CornerRadius::same(3),
                Color32::from_rgba_unmultiplied(os_col.r(), os_col.g(), os_col.b(), 18),
                Stroke::new(
                    0.7_f32,
                    Color32::from_rgba_unmultiplied(os_col.r(), os_col.g(), os_col.b(), 72),
                ),
                StrokeKind::Inside,
            );
            painter.text(
                os_r.center(),
                Align2::CENTER_CENTER,
                os_tag,
                FontId::new((7.4 * z).clamp(6.0, 10.0), FontFamily::Monospace),
                os_col,
            );
            right_edge_x = os_r.left() - 4.0 * z;
        }
    }
    if n.is_hub {
        let hub_w = 28.0 * z;
        let hub_h = (12.0 * z).clamp(9.0, 16.0);
        let hub_r = Rect::from_min_size(
            Pos2::new(right_edge_x - hub_w, n_rect.top() + 11.0 * z),
            Vec2::new(hub_w, hub_h),
        );
        painter.rect(
            hub_r,
            CornerRadius::same(3),
            Color32::from_rgba_unmultiplied(BRAND_COPPER.r(), BRAND_COPPER.g(), BRAND_COPPER.b(), 30),
            Stroke::new(
                0.8_f32,
                Color32::from_rgba_unmultiplied(BRAND_COPPER.r(), BRAND_COPPER.g(), BRAND_COPPER.b(), 165),
            ),
            StrokeKind::Inside,
        );
        painter.text(
            hub_r.center(),
            Align2::CENTER_CENTER,
            "HUB",
            FontId::new((7.4 * z).clamp(6.0, 10.0), FontFamily::Monospace),
            BRAND_AMBER,
        );
        right_edge_x = hub_r.left() - 4.0 * z;
    }

    let title_font = FontId::proportional((12.8 * z).clamp(9.2, 16.5));
    let title = if n.is_standby { format!("{} · Standby", n.display_name) } else { n.display_name.clone() };
    let title_str = fit_text_to_width(painter, "", &title, &title_font, right_edge_x - tx);
    painter.text(
        Pos2::new(tx, n_rect.top() + 17.5 * z),
        Align2::LEFT_CENTER,
        title_str,
        title_font,
        TEXT_PRIMARY,
    );

    // Subtitle: crisp readable GPU name + thermal color dot & temperature + power
    let sub_font = FontId::proportional((10.3 * z).clamp(8.2, 13.2));
    let sub_y = n_rect.top() + 37.0 * z;
    if n.is_offline {
        let sub_line = if n.is_remediating { "Unavailable · Recovery active" } else { "Unavailable" };
        let sub_line = fit_text_to_width(painter, "", sub_line, &sub_font, n_rect.right() - tx - 8.0 * z);
        painter.text(Pos2::new(tx, sub_y), Align2::LEFT_CENTER, sub_line, sub_font, STATE_WARN);
    } else {
        let mut right_sub_x = n_rect.right() - 8.0 * z;
        if n.temp_c > 0 {
            let t_col = thermal_color(n.temp_c);
            let t_txt = if n.power_w > 0 {
                format!("{}°C · {}W", n.temp_c, n.power_w)
            } else {
                format!("{}°C", n.temp_c)
            };
            let t_font = FontId::new((9.2 * z).clamp(7.4, 11.8), FontFamily::Monospace);
            let tg = painter.layout_no_wrap(t_txt, t_font, t_col);
            let tw = tg.size().x;
            painter.galley(Pos2::new(right_sub_x - tw, sub_y - tg.size().y * 0.5), tg, t_col);
            let dot_x = right_sub_x - tw - 5.5 * z;
            painter.circle_filled(Pos2::new(dot_x, sub_y), (2.5 * z).clamp(1.8, 3.4), t_col);
            right_sub_x = dot_x - 6.0 * z;
        } else if n.power_w > 0 {
            let p_txt = format!("{}W", n.power_w);
            let p_font = FontId::new((9.2 * z).clamp(7.4, 11.8), FontFamily::Monospace);
            let pg = painter.layout_no_wrap(p_txt, p_font, TEXT_DIM);
            let pw = pg.size().x;
            painter.galley(Pos2::new(right_sub_x - pw, sub_y - pg.size().y * 0.5), pg, TEXT_DIM);
            right_sub_x -= pw + 6.0 * z;
        }
        let gpu_label = short_gpu_label(&n.gpu_short);
        let gpu_fit = fit_text_to_width(painter, "", &gpu_label, &sub_font, (right_sub_x - tx).max(24.0));
        painter.text(Pos2::new(tx, sub_y), Align2::LEFT_CENTER, gpu_fit, sub_font, TEXT_MUTED);
    }

    let bar_w = (n_rect.right() - tx - 8.0 * z).max(28.0);
    let bar_h = (4.2 * z).clamp(2.8, 5.6);
    let bar_rect = Rect::from_min_size(Pos2::new(tx, n_rect.top() + 53.0 * z), Vec2::new(bar_w, bar_h));
    painter.rect_filled(bar_rect, CornerRadius::same(2), BG_TRACK);
    let fill_frac = if n.is_offline || n.vram_total_gb <= 0.01 {
        0.0
    } else {
        (n.vram_usable_pct / 100.0).clamp(0.0, 1.0)
    };
    if fill_frac > 0.005 {
        let fill_col = if n.vram_usable_pct <= 15.0 {
            STATE_WARN
        } else {
            ACCENT_CYAN
        };
        painter.rect_filled(
            Rect::from_min_size(bar_rect.min, Vec2::new((bar_w * fill_frac).max(2.0), bar_h)),
            CornerRadius::same(2),
            fill_col,
        );
    }

    let footer_font_sz = (9.0 * z).clamp(7.8, 11.8);
    let compact_footer = n_rect.width() < 210.0;
    let vram_lbl = if n.is_offline {
        "Unavailable".to_string()
    } else if n.vram_total_gb > 0.01 && compact_footer {
        format!("{:.1} GiB free", n.vram_free_gb)
    } else {
        memory_text(n)
    };
    let right_lbl = if n.is_offline {
        "LOST".to_string()
    } else if n.is_hub {
        if n.is_shielded {
            "YIELDED".to_string()
        } else {
            "PRIMARY".to_string()
        }
    } else {
        latency_text(n)
    };
    let footer_font = FontId::new(footer_font_sz, FontFamily::Monospace);
    let right_width = painter.layout_no_wrap(right_lbl.clone(), footer_font.clone(), TEXT_MUTED).size().x;
    let left_width = (n_rect.right() - tx - right_width - 16.0 * z).max(0.0);
    let memory = fit_text_to_width(painter, "", &vram_lbl, &footer_font, left_width);
    painter.text(Pos2::new(tx, n_rect.top() + 70.0 * z), Align2::LEFT_CENTER,
        memory, footer_font, TEXT_DIM);
    painter.text(
        Pos2::new(n_rect.right() - 8.0 * z, n_rect.top() + 70.0 * z),
        Align2::RIGHT_CENTER,
        right_lbl,
        FontId::new(footer_font_sz, FontFamily::Monospace),
        if n.is_offline {
            STATE_ERR
        } else if n.is_hub {
            if n.is_shielded { STATE_WARN } else { ACCENT_CYAN }
        } else if n.rtt_ms > 25.0 {
            STATE_WARN
        } else {
            TEXT_MUTED
        },
    );

    draw_issue_pills_under_card(painter, n_rect, &n.issue_tags, z);
}

/// Interactive pure-Rust Fleet Health Monitor & Real Topology Radar (`1..64+` nodes) with
/// pan/zoom/auto-fit camera and measured node status.
pub fn draw_operator_sentinel_canvas(
    ui: &mut Ui,
    core: &SentinelCoreVisual,
    nodes: &[SentinelNodeVisual],
    selected_idx: Option<usize>,
    time_secs: f64,
    camera: &mut CanvasCamera2D,
) -> Option<usize> {
    let hub_idx = nodes.iter().position(|n| n.is_hub);
    let peer_indices: Vec<usize> = (0..nodes.len())
        .filter(|&i| Some(i) != hub_idx)
        .collect();

    let tier = match peer_indices.len() {
        0..=4 => RadarDensityTier::FullCards,
        5..=8 => RadarDensityTier::CompactCapsules,
        _ => RadarDensityTier::BlipsAndList,
    };
    let canvas_h = match tier {
        RadarDensityTier::FullCards => 540.0,
        RadarDensityTier::CompactCapsules => 560.0,
        RadarDensityTier::BlipsAndList => 560.0,
    };
    let desired = Vec2::new(ui.available_width().max(1.0), canvas_h);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());

    let show_tier_c_dock = tier == RadarDensityTier::BlipsAndList && rect.width() >= 480.0;
    let safe_top = rect.top() + 58.0;
    let safe_bot = rect.bottom() - 56.0;
    let status_capsule_zone = 22.0_f32;
    let radar_top = safe_top;
    let radar_bot = (safe_bot - status_capsule_zone).max(radar_top + 140.0);

    let dock_rect = Rect::from_min_max(
        Pos2::new(rect.right() - 197.0, safe_top),
        Pos2::new(rect.right() - 12.0, safe_bot),
    );
    let arena_left = rect.left() + 12.0;
    let arena_right = if show_tier_c_dock {
        (dock_rect.left() - 10.0).max(arena_left + 160.0)
    } else {
        (rect.right() - 12.0).max(arena_left + 160.0)
    };
    let arena = Rect::from_min_max(
        Pos2::new(arena_left, radar_top),
        Pos2::new(arena_right, radar_bot),
    );

    let response = ui.interact(
        arena,
        ui.id().with("sentinel_radar_canvas_hit"),
        Sense::click_and_drag(),
    );
    let painter = ui.painter_at(rect);
    let scan_id = ui.id().with("sentinel_radar_scan_state");
    let now = Instant::now();
    let mut radar_scan = ui.ctx().data_mut(|data| {
        data.get_temp::<RadarScanState>(scan_id).unwrap_or_default()
    });
    let sweep = radar_scan.observe(core.patrol_sample.filter(|_| core.online), now);
    ui.ctx().data_mut(|data| data.insert_temp(scan_id, radar_scan));

    // Matte obsidian radar surface
    painter.rect(
        rect,
        CornerRadius::same(5),
        BG_CANVAS,
        Stroke::new(1.0_f32, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    // True world-space concentric ring radii around Hub at exact world origin (0, 0)
    let (r_lan, r_wan, item_w, item_h, hub_world_size) = match tier {
        RadarDensityTier::FullCards => (280.0_f32, 315.0_f32, 236.0_f32, 84.0_f32, Vec2::new(244.0, 84.0)),
        RadarDensityTier::CompactCapsules => (215.0_f32, 260.0_f32, 160.0_f32, 46.0_f32, Vec2::new(172.0, 54.0)),
        RadarDensityTier::BlipsAndList => (175.0_f32, 250.0_f32, 26.0_f32, 26.0_f32, Vec2::new(72.0, 30.0)),
    };

    // Place ONLY real peers on true concentric world rings around origin (0, 0)
    let peer_world_positions: Vec<(Pos2, f32)> = match tier {
        RadarDensityTier::FullCards => {
            // Group LAN peers on West side and Cloud/WAN peers on East side when 4 peers exist
            // so 3-5 node clusters fit at ~92-100% zoom with full, non-truncated card labels.
            let angles_deg: Vec<f32> = match peer_indices.len() {
                0 => vec![],
                1 => vec![0.0],
                2 => vec![180.0, 0.0],
                3 => vec![180.0, -25.0, 25.0],
                _ => {
                    let mut out = vec![0.0; peer_indices.len()];
                    let mut lan_slots = Vec::new();
                    let mut wan_slots = Vec::new();
                    for (slot, &idx) in peer_indices.iter().enumerate() {
                        if is_wan_or_outer_ring(&nodes[idx]) {
                            wan_slots.push(slot);
                        } else {
                            lan_slots.push(slot);
                        }
                    }
                    let west_angles = [-155.0_f32, 155.0];
                    let east_angles = [-25.0_f32, 25.0];
                    if lan_slots.len() == 2 && wan_slots.len() == 2 {
                        for (k, &s) in lan_slots.iter().enumerate() {
                            out[s] = west_angles[k];
                        }
                        for (k, &s) in wan_slots.iter().enumerate() {
                            out[s] = east_angles[k];
                        }
                    } else {
                        let defaults = [-155.0_f32, -25.0, 25.0, 155.0];
                        for (slot, deg) in defaults.iter().enumerate().take(peer_indices.len()) {
                            out[slot] = *deg;
                        }
                    }
                    out
                }
            };
            peer_indices
                .iter()
                .enumerate()
                .map(|(slot, &node_idx)| {
                    let deg = angles_deg.get(slot).copied().unwrap_or(0.0);
                    let rad = deg.to_radians();
                    let n = &nodes[node_idx];
                    let r = if is_wan_or_outer_ring(n) { r_wan } else { r_lan };
                    let pt = Pos2::new(r * rad.cos(), r * rad.sin());
                    let cw_from_top = (rad + std::f32::consts::FRAC_PI_2).rem_euclid(std::f32::consts::TAU);
                    (pt, cw_from_top)
                })
                .collect()
        }
        RadarDensityTier::CompactCapsules => {
            let n_cnt = peer_indices.len().max(1);
            peer_indices
                .iter()
                .enumerate()
                .map(|(slot, &node_idx)| {
                    let ang = ((slot as f32 + 0.5) / n_cnt as f32) * std::f32::consts::TAU
                        - std::f32::consts::FRAC_PI_2;
                    let n = &nodes[node_idx];
                    let r = if is_wan_or_outer_ring(n) { r_wan } else { r_lan };
                    let pt = Pos2::new(r * ang.cos(), r * ang.sin());
                    let cw_from_top = (ang + std::f32::consts::FRAC_PI_2).rem_euclid(std::f32::consts::TAU);
                    (pt, cw_from_top)
                })
                .collect()
        }
        RadarDensityTier::BlipsAndList => {
            let mut inner_slots: Vec<usize> = Vec::new();
            let mut outer_slots: Vec<usize> = Vec::new();
            for (slot, &node_idx) in peer_indices.iter().enumerate() {
                if !is_wan_or_outer_ring(&nodes[node_idx]) {
                    inner_slots.push(slot);
                } else {
                    outer_slots.push(slot);
                }
            }
            let mut pts = vec![(Pos2::ZERO, 0.0_f32); peer_indices.len()];
            let place_ring = |slots: &[usize], base_r: f32, phase_off: f32, out: &mut [(Pos2, f32)]| {
                let cnt = slots.len();
                if cnt == 0 {
                    return;
                }
                for (k, &slot) in slots.iter().enumerate() {
                    let ang = ((k as f32 + 0.5) / cnt as f32) * std::f32::consts::TAU
                        - std::f32::consts::FRAC_PI_2
                        + phase_off;
                    let stagger = if cnt > 18 {
                        if k % 2 == 0 { -10.0_f32 } else { 10.0_f32 }
                    } else {
                        0.0
                    };
                    let r = base_r + stagger;
                    let cw_from_top = (ang + std::f32::consts::FRAC_PI_2).rem_euclid(std::f32::consts::TAU);
                    out[slot] = (Pos2::new(r * ang.cos(), r * ang.sin()), cw_from_top);
                }
            };
            place_ring(&inner_slots, r_lan, 0.16, &mut pts);
            place_ring(&outer_slots, r_wan, -0.14, &mut pts);
            pts
        }
    };

    // World-space content bounds enclosing Hub + all peers (plus actual issue/verb headroom)
    let hub_world_rect = Rect::from_center_size(Pos2::ZERO, hub_world_size);
    let mut content_bounds = hub_world_rect;
    for (slot, &(wpos, _)) in peer_world_positions.iter().enumerate() {
        let n = &nodes[peer_indices[slot]];
        let extra_h = if !n.issue_tags.is_empty() || n.active_verb.is_some() {
            28.0
        } else {
            6.0
        };
        let pr = Rect::from_center_size(wpos, Vec2::new(item_w, item_h + extra_h));
        content_bounds = content_bounds.union(pr);
    }
    if peer_indices.is_empty() {
        content_bounds = Rect::from_center_size(Pos2::ZERO, Vec2::splat(r_lan * 1.25));
    } else if tier == RadarDensityTier::BlipsAndList {
        let ring_box = Rect::from_center_size(Pos2::ZERO, Vec2::splat((r_wan + 24.0) * 2.0));
        content_bounds = content_bounds.union(ring_box);
    } else {
        content_bounds = content_bounds.expand2(Vec2::new(14.0, 14.0));
    }

    if camera.last_node_count != nodes.len() {
        camera.last_node_count = nodes.len();
        camera.auto_fit = true;
    }
    if camera.auto_fit {
        camera.fit_bounds(arena, content_bounds, 12.0);
    }

    let toolbar_top_right = Pos2::new(arena.right() - 4.0, arena.top() + 4.0);
    let toolbar_est_rect = Rect::from_min_size(
        Pos2::new(toolbar_top_right.x - 138.0, toolbar_top_right.y),
        Vec2::new(138.0, 24.0),
    );
    camera.handle_interaction(
        ui,
        arena,
        &response,
        content_bounds,
        12.0,
        Some(toolbar_est_rect),
    );
    if camera.auto_fit {
        camera.fit_bounds(arena, content_bounds, 12.0);
    }

    let z = camera.zoom;
    let world_painter = ui.painter_at(arena);
    let center = camera.world_to_screen(arena, Pos2::ZERO);
    let r_compass_s = (r_wan + 16.0) * z;
    let r_lan_s = r_lan * z;
    let r_wan_s = r_wan * z;

    // Subtle world-space crosshairs & 45-degree radial guides centered at Primary Hub origin (0, 0)
    let hair_col = Color32::from_rgba_unmultiplied(244, 245, 248, 15);
    let diag_col = Color32::from_rgba_unmultiplied(244, 245, 248, 9);
    let cross_ext = (r_wan + 24.0) * z;
    world_painter.line_segment(
        [
            Pos2::new(center.x - cross_ext, center.y),
            Pos2::new(center.x + cross_ext, center.y),
        ],
        Stroke::new(0.8_f32, hair_col),
    );
    world_painter.line_segment(
        [
            Pos2::new(center.x, center.y - cross_ext),
            Pos2::new(center.x, center.y + cross_ext),
        ],
        Stroke::new(0.8_f32, hair_col),
    );
    let diag_ext = r_compass_s * std::f32::consts::FRAC_1_SQRT_2;
    world_painter.line_segment(
        [
            Pos2::new(center.x - diag_ext, center.y - diag_ext),
            Pos2::new(center.x + diag_ext, center.y + diag_ext),
        ],
        Stroke::new(0.7_f32, diag_col),
    );
    world_painter.line_segment(
        [
            Pos2::new(center.x - diag_ext, center.y + diag_ext),
            Pos2::new(center.x + diag_ext, center.y - diag_ext),
        ],
        Stroke::new(0.7_f32, diag_col),
    );

    // Subtle inner reference ring + primary range rings + outer precision compass bezel
    if r_lan_s * 0.52 >= 42.0 {
        world_painter.circle_stroke(
            center,
            r_lan_s * 0.52,
            Stroke::new(0.7_f32, Color32::from_rgba_unmultiplied(244, 245, 248, 10)),
        );
    }
    let ring_specs: [(f32, &str); 2] = [(r_lan, "LOCAL LAN"), (r_wan, "REMOTE / WAN")];
    for (world_r, ring_lbl) in ring_specs {
        let sr = world_r * z;
        world_painter.circle_stroke(
            center,
            sr,
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(244, 245, 248, 22)),
        );
        if sr >= 64.0 {
            let lbl_font = FontId::new(8.2, FontFamily::Monospace);
            let lbl_col = Color32::from_rgba_unmultiplied(TEXT_MUTED.r(), TEXT_MUTED.g(), TEXT_MUTED.b(), 165);
            let lg = world_painter.layout_no_wrap(ring_lbl.to_string(), lbl_font, lbl_col);
            let pill_pos = Pos2::new(center.x + 8.0, center.y - sr + 8.0);
            let pill_rect = Rect::from_min_size(
                Pos2::new(pill_pos.x - 4.0, pill_pos.y - lg.size().y * 0.5 - 1.5),
                Vec2::new(lg.size().x + 8.0, lg.size().y + 3.0),
            );
            world_painter.rect_filled(
                pill_rect,
                CornerRadius::same(3),
                Color32::from_rgba_unmultiplied(BG_CANVAS.r(), BG_CANVAS.g(), BG_CANVAS.b(), 210),
            );
            world_painter.galley(
                Pos2::new(pill_pos.x, pill_pos.y - lg.size().y * 0.5),
                lg,
                lbl_col,
            );
        }
    }

    // Precision outer compass bezel with 5/15/90-degree ticks and cardinal azimuth markers
    if r_compass_s >= 72.0 {
        world_painter.circle_stroke(
            center,
            r_compass_s,
            Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(244, 245, 248, 18)),
        );
        for deg_idx in 0..72u32 {
            let deg = deg_idx * 5;
            let rad = (deg as f32).to_radians() - std::f32::consts::FRAC_PI_2;
            let (tick_len, alpha, width) = if deg % 90 == 0 {
                ((9.0 * z).clamp(5.0, 11.0), 78u8, 1.2_f32)
            } else if deg % 15 == 0 {
                ((6.0 * z).clamp(3.5, 7.5), 42u8, 0.9_f32)
            } else {
                ((3.2 * z).clamp(2.0, 4.5), 22u8, 0.7_f32)
            };
            let p_out = Pos2::new(center.x + r_compass_s * rad.cos(), center.y + r_compass_s * rad.sin());
            let p_in = Pos2::new(
                center.x + (r_compass_s - tick_len) * rad.cos(),
                center.y + (r_compass_s - tick_len) * rad.sin(),
            );
            world_painter.line_segment(
                [p_in, p_out],
                Stroke::new(width, Color32::from_rgba_unmultiplied(244, 245, 248, alpha)),
            );
        }
        let az_col = Color32::from_rgba_unmultiplied(TEXT_DIM.r(), TEXT_DIM.g(), TEXT_DIM.b(), 165);
        let az_font = FontId::new((8.4 * z).clamp(7.2, 10.0), FontFamily::Monospace);
        let cardinals: [(f32, &str, Align2); 4] = [
            (-std::f32::consts::FRAC_PI_2, "N 0°", Align2::CENTER_BOTTOM),
            (0.0, "E 90°", Align2::LEFT_CENTER),
            (std::f32::consts::FRAC_PI_2, "S 180°", Align2::CENTER_TOP),
            (std::f32::consts::PI, "W 270°", Align2::RIGHT_CENTER),
        ];
        for (rad, lbl, align) in cardinals {
            let off = r_compass_s + (5.0 * z).clamp(3.0, 7.0);
            let pos = Pos2::new(center.x + off * rad.cos(), center.y + off * rad.sin());
            if arena.contains(pos) {
                world_painter.text(pos, align, lbl, az_font.clone(), az_col);
            }
        }
    }

    // Patrol-triggered 360-degree luminous radar sweep wave (0% idle motion between patrols)
    if let Some(sw) = sweep.filter(|_| ui.is_rect_visible(arena)) {
        draw_radar_sweep_wave(&world_painter, center, r_compass_s, r_lan_s, r_wan_s, sw);
    }

    // Active remediation visibility: ALWAYS active whenever model-assisted OR deterministic
    // investigation / healing / verification is running!
    let any_node_remediating = nodes.iter().any(|n| n.is_remediating);
    let remediation_visually_active =
        core.online && (core.llm_fixer_active || core.healing_active || any_node_remediating);


    let core_col = if !core.online {
        STATE_ERR
    } else if remediation_visually_active {
        ACCENT_VIOLET
    } else if core.open_escalations > 0 || core.protecting_hub {
        STATE_WARN
    } else {
        ACCENT_CYAN
    };

    let hub_rect = camera.world_rect_to_screen(arena, hub_world_rect);
    let mut clicked = None;
    let mut link_labels: Vec<Rect> = Vec::new();
    let hover_pos = response
        .hover_pos()
        .filter(|hp| !toolbar_est_rect.contains(*hp));
    let click_pos = if response.clicked() {
        response
            .interact_pointer_pos()
            .filter(|cp| !toolbar_est_rect.contains(*cp))
    } else {
        None
    };

    // One curve per peer. Magnitude is measured from tunnel payload counters.
    let mut any_live_traffic = false;
    for (slot, &node_idx) in peer_indices.iter().enumerate() {
        let n = &nodes[node_idx];
        let (wpos, _) = peer_world_positions[slot];
        let pos = camera.world_to_screen(arena, wpos);
        let node_col = node_status_color(n);
        let is_target = is_node_remediation_target(core, remediation_visually_active, n);
        let is_sel = selected_idx == Some(node_idx);
        let is_live_traffic = core.online && !n.is_offline
            && n.live_traffic_bps.is_some_and(|rate| rate.is_finite() && rate > 0.0);
        if is_live_traffic {
            any_live_traffic = true;
        }

        let tether_alpha = if tier == RadarDensityTier::BlipsAndList {
            if is_target || is_sel || is_live_traffic || n.is_offline || n.health_pct.is_some_and(|health| health < 90.0) {
                135
            } else {
                34
            }
        } else if n.is_offline {
            85
        } else if is_live_traffic {
            195
        } else {
            105
        };

        let same_row = (pos.y - center.y).abs() < 6.0;
        let mid = Pos2::new(
            (center.x + pos.x) * 0.5,
            (center.y + pos.y) * 0.5
                - if same_row || tier == RadarDensityTier::BlipsAndList {
                    0.0
                } else {
                    12.0 * z
                },
        );
        if is_live_traffic && tier != RadarDensityTier::BlipsAndList {
            crate::canvas_topology::draw_link_halo(&world_painter, [center, mid, pos], ACCENT_CYAN,
                crate::canvas_topology::link_width(n.live_traffic_bps, z));
        }
        world_painter.add(egui::epaint::QuadraticBezierShape::from_points_stroke(
            [center, mid, pos], false, Color32::TRANSPARENT,
            Stroke::new(
                if tier == RadarDensityTier::BlipsAndList && !is_sel && !is_target {
                    1.1_f32
                } else if is_live_traffic {
                    crate::canvas_topology::link_width(n.live_traffic_bps, z)
                } else if n.is_offline {
                    (1.6 * z).clamp(1.1, 2.4)
                } else {
                    (1.9 * z).clamp(1.2, 2.8)
                },
                Color32::from_rgba_unmultiplied(
                    if is_live_traffic { ACCENT_CYAN.r() } else { node_col.r() },
                    if is_live_traffic { ACCENT_CYAN.g() } else { node_col.g() },
                    if is_live_traffic { ACCENT_CYAN.b() } else { node_col.b() },
                    tether_alpha,
                ),
            ),
        ));
        if is_live_traffic {
            if let Some(bps) = n.live_traffic_bps.filter(|r| r.is_finite() && *r > 0.0) {
                draw_live_traffic_beam(&world_painter, [center, mid, pos], bps, time_secs, z);
            }
        }

        // Tier A: real route + measured RTT + live throughput pill along uncluttered tether
        if tier == RadarDensityTier::FullCards {
            let rate = format_live_rate(n.live_traffic_bps);
            let link_txt = if n.is_offline {
                "Unavailable".to_string()
            } else if !rate.is_empty() {
                format!("{} · {rate}", latency_text(n))
            } else if !n.route_label.is_empty() {
                format!("{} · {}", n.route_label, latency_text(n))
            } else {
                latency_text(n)
            };
            let lp_col = if n.is_offline {
                STATE_ERR
            } else if is_live_traffic {
                ACCENT_CYAN
            } else {
                TEXT_MUTED
            };
            let l_galley = world_painter.layout_no_wrap(
                link_txt,
                FontId::new((10.5 * z).clamp(9.5, 12.5), FontFamily::Monospace),
                lp_col,
            );
            let l_w = l_galley.size().x + (11.0 * z).clamp(8.0, 16.0);
            let l_h = (20.0 * z).clamp(17.0, 23.0);
            let anchor = if same_row {
                let ax = if pos.x > center.x {
                    (hub_rect.right() + (pos.x - item_w * z * 0.5)) * 0.5
                } else {
                    (hub_rect.left() + (pos.x + item_w * z * 0.5)) * 0.5
                };
                Pos2::new(ax, center.y - 13.0 * z)
            } else {
                quad_bezier(center, mid, pos, 0.50)
            };
            let clear = |label: &Rect| arena.contains_rect(*label) && !label.intersects(hub_rect.expand(8.0))
                && !link_labels.iter().any(|other| label.intersects(other.expand(3.0)))
                && peer_world_positions.iter().all(|&(point, _)| {
                    let card = camera.world_rect_to_screen(arena,
                        Rect::from_center_size(point, Vec2::new(item_w + 12.0, item_h + 48.0)));
                    !label.intersects(card)
                });
            let candidates = [0.0, -24.0, 24.0, -48.0, 48.0];
            let l_rect = candidates.into_iter().map(|dy| Rect::from_center_size(
                anchor + Vec2::new(0.0, dy * z), Vec2::new(l_w, l_h))).find(clear);
            if let Some(l_rect) = l_rect {
                link_labels.push(l_rect);
                world_painter.rect(
                    l_rect,
                    CornerRadius::same((l_h * 0.5) as u8),
                    Color32::from_rgba_unmultiplied(BG_INSET.r(), BG_INSET.g(), BG_INSET.b(), 238),
                    Stroke::new(
                        0.8_f32,
                        Color32::from_rgba_unmultiplied(lp_col.r(), lp_col.g(), lp_col.b(), 105),
                    ),
                    StrokeKind::Inside,
                );
                world_painter.galley(
                    Pos2::new(
                        l_rect.center().x - l_galley.size().x * 0.5,
                        l_rect.center().y - l_galley.size().y * 0.5,
                    ),
                    l_galley,
                    lp_col,
                );
            }
            if let Some(ref verb) = n.active_verb {
                let font = FontId::proportional((9.5 * z).clamp(7.2, 13.0));
                let text = fit_text_to_width(&world_painter, "", verb, &font, item_w * z - 10.0);
                let galley = world_painter.layout_no_wrap(text, font, node_col);
                let pill_w = (galley.size().x + 14.0 * z).min((item_w + 18.0) * z);
                let pill_h = (17.0 * z).clamp(13.0, 22.0);
                let pill_center = Pos2::new(pos.x, pos.y - item_h * z * 0.5 - 12.0 * z);
                let pill_rect = Rect::from_center_size(pill_center, Vec2::new(pill_w, pill_h));
                world_painter.rect(
                    pill_rect,
                    CornerRadius::same((pill_h * 0.5) as u8),
                    Color32::from_rgba_unmultiplied(BG_INSET.r(), BG_INSET.g(), BG_INSET.b(), 242),
                    Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(
                            node_col.r(),
                            node_col.g(),
                            node_col.b(),
                            165,
                        ),
                    ),
                    StrokeKind::Inside,
                );
                world_painter.galley(
                    Pos2::new(
                        pill_center.x - galley.size().x * 0.5,
                        pill_center.y - galley.size().y * 0.5,
                    ),
                    galley,
                    node_col,
                );
            }
        }
    }

    if (sweep.is_some() || any_live_traffic) && ui.is_rect_visible(arena) {
        ui.ctx().request_repaint_after(Duration::from_millis(16));
    }

    // 2. Draw peer cards / capsules / beacons
    let mut tier_c_callout: Option<(Pos2, &SentinelNodeVisual, Color32)> = None;
    for (slot, &node_idx) in peer_indices.iter().enumerate() {
        let n = &nodes[node_idx];
        let (wpos, node_cw) = peer_world_positions[slot];
        let pos = camera.world_to_screen(arena, wpos);
        let n_rect = Rect::from_center_size(pos, Vec2::new(item_w * z, item_h * z));
        let is_sel = selected_idx == Some(node_idx);
        let is_hov = hover_pos.is_some_and(|hp| n_rect.contains(hp));
        if is_hov {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if is_hov { response.clone().on_hover_ui(|ui| node_details(ui, n)); }
        let ring_col = node_status_color(n);
        let is_target_card = is_node_remediation_target(core, remediation_visually_active, n);
        let sweep_glow = node_sweep_illumination(sweep, node_cw);

        match tier {
            RadarDensityTier::FullCards => {
                draw_full_node_card(
                    &world_painter,
                    n_rect,
                    n,
                    is_sel,
                    is_hov,
                    is_target_card,
                    sweep_glow,
                    z,
                );
            }
            RadarDensityTier::CompactCapsules => {
                if sweep_glow > 0.01 {
                    let glow_col = if n.is_offline || !n.issue_tags.is_empty() { ring_col } else { STATE_OK };
                    world_painter.rect_stroke(
                        n_rect.expand(3.4 * z),
                        CornerRadius::same((11.0 * z).clamp(5.0, 14.0) as u8),
                        Stroke::new(
                            1.8_f32,
                            Color32::from_rgba_unmultiplied(
                                glow_col.r(),
                                glow_col.g(),
                                glow_col.b(),
                                (165.0 * sweep_glow) as u8,
                            ),
                        ),
                        StrokeKind::Outside,
                    );
                }

                if is_target_card {
                    let lock_col = Color32::from_rgba_unmultiplied(
                        ACCENT_VIOLET.r(),
                        ACCENT_VIOLET.g(),
                        ACCENT_VIOLET.b(),
                        200,
                    );
                    draw_target_lock_brackets(&world_painter, n_rect.expand(4.0 * z), lock_col, 8.5 * z);
                }
                let card_fill = if is_hov { BG_HOVER } else { BG_CARD };
                let card_stroke = if is_sel || n.is_offline || n.is_shielded || !n.issue_tags.is_empty() {
                    Color32::from_rgba_unmultiplied(ring_col.r(), ring_col.g(), ring_col.b(), 195)
                } else {
                    BORDER_SUBTLE
                };
                world_painter.rect(
                    n_rect,
                    CornerRadius::same((8.5 * z).clamp(4.0, 12.0) as u8),
                    card_fill,
                    Stroke::new(if is_sel { 1.6_f32 } else { 1.0_f32 }, card_stroke),
                    StrokeKind::Inside,
                );
                let lx = n_rect.left() + 9.0 * z;
                world_painter.circle_filled(
                    Pos2::new(lx + 3.0 * z, n_rect.top() + 14.5 * z),
                    (3.0 * z).clamp(2.0, 4.5),
                    ring_col,
                );
                let os_pfx = if n.os_family.trim().is_empty() {
                    String::new()
                } else {
                    let (t, _) = os_tag_style(&n.os_family);
                    if t == "OS" { String::new() } else { format!("{t} ") }
                };
                let th_txt = if n.is_offline {
                    "OFF".to_string()
                } else if n.temp_c > 0 {
                    format!("{}° · {}", n.temp_c, health_text(n))
                } else {
                    health_text(n)
                };
                let title_font = FontId::proportional((11.2 * z).clamp(8.5, 15.0));
                let state_width = world_painter.layout_no_wrap(th_txt.clone(),
                    FontId::new((8.4 * z).clamp(6.4, 11.5), FontFamily::Monospace), TEXT_MUTED).size().x;
                let name = format!("{os_pfx}{}", n.display_name);
                let name = fit_text_to_width(&world_painter, "", &name, &title_font,
                    (n_rect.width() - state_width - 32.0 * z).max(0.0));
                world_painter.text(Pos2::new(lx + 9.5 * z, n_rect.top() + 14.5 * z),
                    Align2::LEFT_CENTER, name, title_font, TEXT_PRIMARY);
                world_painter.text(
                    Pos2::new(n_rect.right() - 7.5 * z, n_rect.top() + 14.5 * z),
                    Align2::RIGHT_CENTER,
                    th_txt,
                    FontId::new((8.4 * z).clamp(6.4, 11.5), FontFamily::Monospace),
                    if n.is_offline { STATE_ERR } else { TEXT_MUTED },
                );
                let bar_w = (n_rect.width() - 62.0 * z).max(28.0);
                let bh = (4.2 * z).clamp(2.5, 5.5);
                let bar_rect =
                    Rect::from_min_size(Pos2::new(lx, n_rect.top() + 31.5 * z), Vec2::new(bar_w, bh));
                world_painter.rect_filled(bar_rect, CornerRadius::same(2), BG_TRACK);
                let fill_frac = if n.is_offline || n.vram_total_gb <= 0.01 {
                    0.0
                } else {
                    (n.vram_usable_pct / 100.0).clamp(0.0, 1.0)
                };
                if fill_frac > 0.005 {
                    world_painter.rect_filled(
                        Rect::from_min_size(bar_rect.min, Vec2::new((bar_w * fill_frac).max(2.0), bh)),
                        CornerRadius::same(2),
                        if n.vram_usable_pct <= 15.0 { STATE_WARN } else { ACCENT_CYAN },
                    );
                }
                let rtt_lbl = if n.is_offline {
                    "LOST".to_string()
                } else {
                    latency_text(n)
                };
                world_painter.text(
                    Pos2::new(n_rect.right() - 7.5 * z, n_rect.top() + 33.5 * z),
                    Align2::RIGHT_CENTER,
                    rtt_lbl,
                    FontId::new((8.2 * z).clamp(6.2, 11.2), FontFamily::Monospace),
                    if n.is_offline { STATE_ERR } else { TEXT_DIM },
                );
                draw_issue_pills_under_card(&world_painter, n_rect, &n.issue_tags, z);
            }
            RadarDensityTier::BlipsAndList => {
                let degraded = n.is_offline || n.is_shielded || n.health_pct.is_some_and(|health| health < 90.0) || !n.issue_tags.is_empty();
                if sweep_glow > 0.01 {
                    let glow_col = if degraded { ring_col } else { STATE_OK };
                    world_painter.circle_stroke(
                        pos,
                        (18.5 * z).clamp(11.0, 24.0),
                        Stroke::new(
                            1.8_f32,
                            Color32::from_rgba_unmultiplied(
                                glow_col.r(),
                                glow_col.g(),
                                glow_col.b(),
                                (185.0 * sweep_glow) as u8,
                            ),
                        ),
                    );
                }

                if degraded {
                    let halo_r = 17.0 * z;
                    let halo_a = 110;
                    world_painter.circle_stroke(
                        pos,
                        halo_r,
                        Stroke::new(
                            1.4_f32,
                            Color32::from_rgba_unmultiplied(
                                ring_col.r(),
                                ring_col.g(),
                                ring_col.b(),
                                halo_a,
                            ),
                        ),
                    );
                }
                if is_target_card {
                    draw_target_lock_brackets(&world_painter, n_rect.expand(3.5 * z), ACCENT_VIOLET, 6.5 * z);
                }
                let r_blip = (12.0 * z).clamp(8.0, 18.0);
                world_painter.circle_filled(
                    pos,
                    r_blip,
                    if is_hov || is_sel { BG_HOVER } else { BG_SURFACE },
                );
                let stroke_a = if is_sel || is_hov || degraded { 230 } else { 155 };
                world_painter.circle_stroke(
                    pos,
                    r_blip,
                    Stroke::new(
                        if is_sel { 2.2_f32 } else { 1.5_f32 },
                        Color32::from_rgba_unmultiplied(
                            ring_col.r(),
                            ring_col.g(),
                            ring_col.b(),
                            stroke_a,
                        ),
                    ),
                );
                world_painter.text(
                    pos,
                    Align2::CENTER_CENTER,
                    format!("{}", slot + 1),
                    FontId::new((8.5 * z).clamp(6.8, 12.0), FontFamily::Monospace),
                    if n.is_offline { STATE_ERR } else { TEXT_PRIMARY },
                );
                if is_hov || is_sel {
                    tier_c_callout = Some((pos, n, ring_col));
                }
            }
        }

        if click_pos.is_some_and(|cp| n_rect.contains(cp)) {
            clicked = Some(node_idx);
        }
    }

    // 3. Draw the ACTUAL PRIMARY HUB AT EXACT WORLD ORIGIN (0, 0) on top of peer links
    if let Some(h_idx) = hub_idx {
        let hub = &nodes[h_idx];
        let is_sel = selected_idx == Some(h_idx);
        let is_hov = hover_pos.is_some_and(|hp| hub_rect.contains(hp));
        if is_hov {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if is_hov { response.clone().on_hover_ui(|ui| node_details(ui, hub)); }
        let is_target = is_node_remediation_target(core, remediation_visually_active, hub);

        let hub_sweep_glow = sweep
            .map(|sw| ((1.0 - sw.progress / 0.25).clamp(0.0, 1.0) * sw.fade).clamp(0.0, 1.0))
            .unwrap_or(0.0);

        match tier {
            RadarDensityTier::FullCards => {
                draw_full_node_card(
                    &world_painter,
                    hub_rect,
                    hub,
                    is_sel,
                    is_hov,
                    is_target,
                    hub_sweep_glow,
                    z,
                );
                if let Some(ref verb) = hub.active_verb {
                    let vcol = node_status_color(hub);
                    let vg = world_painter.layout_no_wrap(
                        verb.clone(),
                        FontId::proportional((9.5 * z).clamp(7.2, 13.0)),
                        vcol,
                    );
                    let vw = (vg.size().x + 14.0 * z).min(hub_rect.width() + 24.0 * z);
                    let vh = (17.0 * z).clamp(13.0, 22.0);
                    let vr = Rect::from_center_size(
                        Pos2::new(center.x, hub_rect.top() - 12.5 * z),
                        Vec2::new(vw, vh),
                    );
                    world_painter.rect(
                        vr,
                        CornerRadius::same((vh * 0.5) as u8),
                        Color32::from_rgba_unmultiplied(BG_INSET.r(), BG_INSET.g(), BG_INSET.b(), 242),
                        Stroke::new(1.0_f32, vcol),
                        StrokeKind::Inside,
                    );
                    world_painter.galley(
                        Pos2::new(
                            vr.center().x - vg.size().x * 0.5,
                            vr.center().y - vg.size().y * 0.5,
                        ),
                        vg,
                        vcol,
                    );
                }
            }
            RadarDensityTier::CompactCapsules => {

                world_painter.rect(
                    hub_rect,
                    CornerRadius::same((9.5 * z).clamp(5.0, 14.0) as u8),
                    BG_CARD_HUB,
                    Stroke::new(
                        if is_sel { 2.0_f32 } else { 1.5_f32 },
                        if hub.is_shielded { STATE_WARN } else { BRAND_COPPER },
                    ),
                    StrokeKind::Inside,
                );
                world_painter.text(
                    Pos2::new(hub_rect.center().x, hub_rect.top() + 17.5 * z),
                    Align2::CENTER_CENTER,
                    format!("HUB · {}", clip_label(&hub.display_name, 14)),
                    FontId::proportional((11.2 * z).clamp(8.0, 15.0)),
                    TEXT_PRIMARY,
                );
                let hsub = if hub.is_offline {
                    "Unavailable".to_string()
                } else {
                    let temperature = if hub.temp_c > 0 { format!(" · {}°C", hub.temp_c) } else { String::new() };
                    format!("{}{temperature}", memory_text(hub))
                };
                world_painter.text(
                    Pos2::new(hub_rect.center().x, hub_rect.top() + 37.5 * z),
                    Align2::CENTER_CENTER,
                    hsub,
                    FontId::new((8.8 * z).clamp(6.8, 12.0), FontFamily::Monospace),
                    ACCENT_CYAN,
                );
                draw_issue_pills_under_card(&world_painter, hub_rect, &hub.issue_tags, z);
            }
            RadarDensityTier::BlipsAndList => {
                world_painter.rect(
                    hub_rect,
                    CornerRadius::same((14.0 * z).clamp(8.0, 20.0) as u8),
                    BG_CARD_HUB,
                    Stroke::new(
                        if is_sel { 2.0_f32 } else { 1.5_f32 },
                        if hub.is_shielded { STATE_WARN } else { BRAND_COPPER },
                    ),
                    StrokeKind::Inside,
                );
                world_painter.text(
                    center,
                    Align2::CENTER_CENTER,
                    "HUB",
                    FontId::new((9.8 * z).clamp(7.5, 13.5), FontFamily::Monospace),
                    TEXT_PRIMARY,
                );
                if is_hov || is_sel {
                    tier_c_callout = Some((center, hub, ACCENT_CYAN));
                }
            }
        }
        if click_pos.is_some_and(|cp| hub_rect.contains(cp)) {
            clicked = Some(h_idx);
        }
    } else {
        let off_rect = Rect::from_center_size(arena.center(), Vec2::new(204.0, 56.0));
        world_painter.rect(
            off_rect,
            CornerRadius::same(5),
            BG_CARD,
            Stroke::new(1.2_f32, if core.online { BORDER_SUBTLE } else { STATE_ERR }),
            StrokeKind::Inside,
        );
        world_painter.text(
            Pos2::new(arena.center().x, arena.center().y - 8.0),
            Align2::CENTER_CENTER,
            if core.online { "HUB CONNECTING" } else { "HUB OFFLINE" },
            FontId::new(10.5, FontFamily::Monospace),
            if core.online { TEXT_PRIMARY } else { STATE_ERR },
        );
        world_painter.text(
            Pos2::new(arena.center().x, arena.center().y + 10.0),
            Align2::CENTER_CENTER,
            if core.online {
                "Waiting for live WebSocket frame"
            } else {
                "Start local Hub or link endpoint"
            },
            FontId::proportional(9.5),
            TEXT_DIM,
        );
    }

    // Floating callout pill for hovered/selected Tier C beacon (in screen space inside arena)
    if let Some((bpos, bn, bcol)) = tier_c_callout {
        let issue_sfx = if bn.issue_tags.is_empty() {
            String::new()
        } else {
            let joined: Vec<&str> = bn.issue_tags.iter().take(2).map(|(s, _)| s.as_str()).collect();
            format!(" · [{}]", joined.join(", "))
        };
        let info = if bn.is_offline {
            format!("{} · Unavailable{issue_sfx}", clip_label(&bn.display_name, 16))
        } else {
            let temperature = if bn.temp_c > 0 { format!(" · {}°C", bn.temp_c) } else { String::new() };
            format!("{} · {} · {}{temperature}{issue_sfx}",
                clip_label(&bn.display_name, 14), memory_text(bn), latency_text(bn))
        };
        let font = FontId::proportional(11.0);
        let info = fit_text_to_width(&painter, "", &info, &font, (arena.width() - 24.0).max(0.0));
        let cg = painter.layout_no_wrap(info, font, TEXT_PRIMARY);
        let cw = cg.size().x + 16.0;
        let cy = if bpos.y - 24.0 >= arena.top() + 10.0 {
            bpos.y - 22.0
        } else {
            bpos.y + 22.0
        };
        let cx = bpos.x.clamp(
            arena.left() + cw * 0.5 + 4.0,
            (arena.right() - cw * 0.5 - 4.0).max(arena.left() + cw * 0.5 + 4.0),
        );
        let crect = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(cw, 20.0));
        painter.rect(
            crect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(BG_INSET.r(), BG_INSET.g(), BG_INSET.b(), 244),
            Stroke::new(1.0_f32, bcol),
            StrokeKind::Inside,
        );
        painter.galley(
            Pos2::new(
                crect.center().x - cg.size().x * 0.5,
                crect.center().y - cg.size().y * 0.5,
            ),
            cg,
            TEXT_PRIMARY,
        );
    }

    // =========================================================================
    // SCREEN-SPACE HUD OVERLAYS (Crisp, fixed, zero overlap with camera world)
    // =========================================================================
    let top_hud_rect = if remediation_visually_active {
        let max_pill_w = (rect.width() - 220.0)
            .clamp(260.0, 760.0)
            .min((rect.width() - 24.0).max(180.0));
        Some(Rect::from_center_size(
            Pos2::new(rect.center().x, rect.top() + 21.0),
            Vec2::new(max_pill_w, 26.0),
        ))
    } else {
        None
    };

    let online_cnt = nodes.iter().filter(|n| core.online && !n.is_offline).count();
    let show_corner_labels = top_hud_rect
        .map(|hr| hr.left() > rect.left() + 180.0)
        .unwrap_or(true);
    if show_corner_labels {
        painter.text(
            Pos2::new(rect.left() + 18.0, rect.top() + 13.0),
            Align2::LEFT_TOP,
            "Fleet health",
            FontId::proportional(15.0),
            TEXT_PRIMARY,
        );
        let cadence = if core.patrol_interval_secs.is_finite() && core.patrol_interval_secs > 0.0 {
            format!("{:.0}s cadence", core.patrol_interval_secs)
        } else { "Cadence unavailable".to_string() };
        let detail = if core.online {
            if core.patrol_sample.is_some() {
                format!("{} nodes · {} completed patrols · {cadence}", nodes.len(), core.patrol_cycles)
            } else {
                format!("{} nodes · {cadence}", nodes.len())
            }
        } else { "Awaiting a live hub connection".to_string() };
        let font = FontId::proportional(10.5);
        let detail = fit_text_to_width(&painter, "", &detail, &font, (rect.width() - 170.0).max(0.0));
        painter.text(Pos2::new(rect.left() + 18.0, rect.top() + 34.0),
            Align2::LEFT_TOP, detail, font, TEXT_DIM);
    }
    let show_right_online = top_hud_rect
        .map(|hr| hr.right() < rect.right() - 108.0)
        .unwrap_or(true);
    if show_right_online {
        let right_status = if !core.online {
            "OFFLINE".to_string()
        } else {
            format!("{online_cnt}/{} ONLINE", nodes.len())
        };
        painter.text(
            Pos2::new(rect.right() - 18.0, rect.top() + 17.0),
            Align2::RIGHT_TOP,
            right_status,
            FontId::new(11.0, FontFamily::Monospace),
            if !core.online {
                STATE_ERR
            } else if online_cnt == nodes.len() && online_cnt > 0 {
                STATE_OK
            } else {
                STATE_WARN
            },
        );
    }

    // Bottom-centre status capsule above the bottom stage bar
    let caption = if sweep.is_some() {
        format!("Patrol sweep · #{}", core.patrol_cycles)
    } else { core.caption.clone() };
    if !caption.is_empty() {
        // Stationary, finite feedback remains visible even while remediation owns the header.
        let caption_color = if sweep.is_some() { STATE_OK } else { core_col };
        let cap_galley = painter.layout_no_wrap(
            fit_text_to_width(&painter, "", &caption, &FontId::proportional(11.0), (arena.width() - 64.0).max(0.0)),
            FontId::proportional(11.0),
            TEXT_PRIMARY,
        );
        let cap_w = (cap_galley.size().x + 30.0).min((arena.width() - 16.0).max(120.0));
        let cap_center = Pos2::new(arena.center().x, safe_bot - 11.0);
        let cap_rect = Rect::from_center_size(cap_center, Vec2::new(cap_w, 20.0));
        painter.rect(
            cap_rect,
            CornerRadius::same(3),
            Color32::from_rgba_unmultiplied(BG_SURFACE.r(), BG_SURFACE.g(), BG_SURFACE.b(), 238),
            Stroke::new(
                0.9_f32,
                Color32::from_rgba_unmultiplied(caption_color.r(), caption_color.g(), caption_color.b(),
                    105 + sweep.map_or(0, |sw| (sw.fade * 100.0) as u8)),
            ),
            StrokeKind::Inside,
        );
        painter.circle_filled(Pos2::new(cap_rect.left() + 10.0, cap_center.y), 2.8, caption_color);
        painter.galley(
            Pos2::new(
                cap_rect.left() + 18.0,
                cap_center.y - cap_galley.size().y * 0.5,
            ),
            cap_galley,
            TEXT_MUTED,
        );
    }

    // Live Autonomous Remediation Action HUD Strip in top 44 px zone whenever active
    if remediation_visually_active {
        let phase_txt = if core.llm_phase.is_empty() {
            "ACTIVE".to_string()
        } else {
            core.llm_phase.clone()
        };
        let raw_action = if core.llm_exact_action.trim().is_empty() {
            "Action details unavailable"
        } else {
            core.llm_exact_action.trim()
        };
        let already_has_step = raw_action.to_ascii_lowercase().starts_with("step ");
        let step_prefix = if !already_has_step && core.llm_step_total > 0 && core.llm_step_index > 0
        {
            format!("Step {}/{} · ", core.llm_step_index, core.llm_step_total)
        } else {
            String::new()
        };
        let hud_prefix = format!("AUTO-REMEDIATION [{phase_txt}]  {step_prefix}");
        let hud_font = FontId::proportional(11.5);
        let pips_w = if core.llm_step_total > 0 {
            (core.llm_step_total.min(8) as f32) * 9.0 + 12.0
        } else {
            0.0
        };
        let max_pill_w = (rect.width() - 220.0)
            .clamp(260.0, 760.0)
            .min((rect.width() - 24.0).max(180.0));
        let max_text_w = (max_pill_w - 36.0 - pips_w).max(80.0);
        let hud_line = fit_text_to_width(&painter, &hud_prefix, raw_action, &hud_font, max_text_w);
        let galley = painter.layout_no_wrap(hud_line, hud_font, TEXT_PRIMARY);
        let hud_w = (galley.size().x + 36.0 + pips_w)
            .max(260.0_f32.min(max_pill_w))
            .min(max_pill_w);
        let hud_rect = Rect::from_center_size(
            Pos2::new(rect.center().x, rect.top() + 21.0),
            Vec2::new(hud_w, 26.0),
        );
        let border_a = 200;
        painter.rect(
            hud_rect,
            CornerRadius::same(5),
            Color32::from_rgba_unmultiplied(BG_CARD.r(), BG_CARD.g(), BG_CARD.b(), 244),
            Stroke::new(
                1.1_f32,
                Color32::from_rgba_unmultiplied(
                    ACCENT_VIOLET.r(),
                    ACCENT_VIOLET.g(),
                    ACCENT_VIOLET.b(),
                    border_a,
                ),
            ),
            StrokeKind::Inside,
        );
        let dot_c = Pos2::new(hud_rect.left() + 13.0, hud_rect.center().y);
        painter.circle_filled(
            dot_c,
            5.5,
            Color32::from_rgba_unmultiplied(
                ACCENT_VIOLET.r(),
                ACCENT_VIOLET.g(),
                ACCENT_VIOLET.b(),
                80,
            ),
        );
        painter.circle_filled(dot_c, 3.0, ACCENT_CYAN);
        painter.galley(
            Pos2::new(
                hud_rect.left() + 24.0,
                hud_rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            TEXT_PRIMARY,
        );
        if core.llm_step_total > 0 {
            let total_pips = core.llm_step_total.min(8);
            let start_x = hud_rect.right() - (total_pips as f32) * 9.0 - 6.0;
            for i in 1..=total_pips {
                let pc = Pos2::new(start_x + ((i - 1) as f32) * 9.0, hud_rect.center().y);
                let col = if i < core.llm_step_index {
                    STATE_OK
                } else if i == core.llm_step_index {
                    ACCENT_CYAN
                } else {
                    BG_TRACK
                };
                painter.circle_filled(pc, 2.8, col);
            }
        }
    }

    // Screen-space top-right Fit | - | 100% | + camera toolbar pill inside `arena`
    let _ = draw_camera_toolbar(
        ui,
        "radar_cam_toolbar",
        toolbar_top_right,
        camera,
        arena,
        content_bounds,
        12.0,
    );

    // Tier C Docked 185 px Scrollable Fleet List on the right side
    if show_tier_c_dock {
        painter.rect(
            dock_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(BG_SURFACE.r(), BG_SURFACE.g(), BG_SURFACE.b(), 240),
            Stroke::new(1.0_f32, BORDER_SUBTLE),
            StrokeKind::Inside,
        );
        painter.text(
            Pos2::new(dock_rect.left() + 9.0, dock_rect.top() + 12.0),
            Align2::LEFT_CENTER,
            format!("FLEET LIST ({})", nodes.len()),
            FontId::new(9.0, FontFamily::Monospace),
            TEXT_DIM,
        );
        painter.line_segment(
            [
                Pos2::new(dock_rect.left() + 6.0, dock_rect.top() + 22.0),
                Pos2::new(dock_rect.right() - 6.0, dock_rect.top() + 22.0),
            ],
            Stroke::new(0.8_f32, BORDER_SUBTLE),
        );
        let list_rect = Rect::from_min_max(
            Pos2::new(dock_rect.left() + 5.0, dock_rect.top() + 25.0),
            Pos2::new(dock_rect.right() - 5.0, dock_rect.bottom() - 5.0),
        );
        let mut child_ui = ui.new_child(egui::UiBuilder::new().max_rect(list_rect));
        ScrollArea::vertical()
            .id_salt("sentinel_tier_c_fleet_scroll")
            .max_height(list_rect.height())
            .auto_shrink([false, false])
            .show(&mut child_ui, |ui| {
                for (idx, n) in nodes.iter().enumerate() {
                    let is_sel = selected_idx == Some(idx);
                    let ncol = node_status_color(n);
                    let row_fill = if is_sel { BG_COPPER_TINT } else { BG_CARD };
                    let row_stroke = if is_sel {
                        Stroke::new(1.0_f32, BRAND_COPPER)
                    } else if n.is_offline {
                        Stroke::new(0.9_f32, STATE_ERR)
                    } else {
                        Stroke::new(0.6_f32, BORDER_SUBTLE)
                    };
                    let sub = if n.is_offline {
                        "Unavailable".to_string()
                    } else {
                        let temperature = if n.temp_c > 0 { format!(" · {}°C", n.temp_c) } else { String::new() };
                        format!("{} · {}{temperature}", memory_text(n), latency_text(n))
                    };
                    let row_resp = Frame::new()
                        .fill(row_fill)
                        .stroke(row_stroke)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(7, 4))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                let (dot_r, _) =
                                    ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                                ui.painter().circle_filled(dot_r.center(), 2.8, ncol);
                                ui.label(
                                    RichText::new(format!(
                                        "{} {}",
                                        if n.is_hub {
                                            "HUB".to_string()
                                        } else {
                                            format!("#{idx}")
                                        },
                                        clip_label(&n.display_name, 13)
                                    ))
                                    .color(TEXT_PRIMARY)
                                    .size(10.5)
                                    .strong(),
                                );
                            });
                            ui.label(
                                RichText::new(sub)
                                    .color(if n.is_offline { STATE_ERR } else { TEXT_DIM })
                                    .monospace()
                                    .size(9.0),
                            );
                        })
                        .response
                        .interact(Sense::click());
                    if row_resp.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    if row_resp.clicked() {
                        clicked = Some(idx);
                    }
                    ui.add_space(2.0);
                }
            });
    }

    crate::canvas_sentinel_hud::draw_sentinel_vision_pipeline_bar(
        &painter,
        rect,
        core,
        remediation_visually_active,
        sweep.is_some(),
    );

    clicked
}

#[cfg(test)]
mod patrol_feedback_tests {
    use super::*;

    #[test]
    fn radar_sweep_requires_fresh_continuous_patrol_increment_and_settles_idle() {
        let start = Instant::now();
        let sample = |cycles, epoch, generation, millis| SentinelPatrolSample {
            cycles,
            emitted_epoch_ms: epoch,
            connection_generation: generation,
            received_at: start + Duration::from_millis(millis),
        };
        let mut scan = RadarScanState::default();
        let first = sample(10, 100, 1, 0);
        assert!(scan.observe(Some(first), start).is_none(), "initial snapshot must not trigger sweep");
        let completed = sample(11, 200, 1, 100);
        let sw0 = scan.observe(Some(completed), completed.received_at).expect("patrol increment triggers sweep");
        assert!(sw0.progress >= 0.0 && sw0.progress < 0.1);
        let sw_mid = scan.observe(Some(completed), completed.received_at + Duration::from_millis(1200)).expect("mid sweep");
        assert!(sw_mid.beam_angle_cw_from_top > 2.5 && sw_mid.beam_angle_cw_from_top < 3.8);
        assert!(node_sweep_illumination(Some(sw_mid), sw_mid.beam_angle_cw_from_top - 0.1) > 0.5);
        assert_eq!(node_sweep_illumination(Some(sw_mid), sw_mid.beam_angle_cw_from_top + 0.2), 0.0);
        assert!(scan.observe(Some(completed), start + Duration::from_secs(3)).is_none(), "idle must settle to zero motion");
        assert!(scan.observe(Some(completed), start + Duration::from_secs(6)).is_none(), "stale data");
        let resumed = sample(12, 300, 1, 6_100);
        assert!(scan.observe(Some(resumed), resumed.received_at).is_none(), "fresh baseline after staleness");
        let reconnected = sample(13, 400, 2, 6_200);
        assert!(scan.observe(Some(reconnected), reconnected.received_at).is_none(), "fast reconnect baseline");
        let next = sample(14, 500, 2, 6_300);
        assert!(scan.observe(Some(next), next.received_at).is_some());
        let reset = sample(1, 600, 2, 6_400);
        assert!(scan.observe(Some(reset), reset.received_at).is_none(), "counter reset");
        assert!(scan.observe(None, reset.received_at).is_none(), "missing or offline telemetry");
    }
}
