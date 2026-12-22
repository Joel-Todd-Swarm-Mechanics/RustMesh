//! Shared 2D interactive camera (`CanvasCamera2D`) for pan/zoom/auto-fit GPU vector maps.

use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Pos2, Rect, Response, Sense, Stroke,
    StrokeKind, Ui, Vec2,
};

use crate::theme::{
    BG_HOVER, BG_SURFACE, BORDER_HOVER, BORDER_STRONG, BORDER_SUBTLE, BRAND_COPPER, TEXT_DIM,
    TEXT_MUTED, TEXT_PRIMARY,
};

pub const MIN_ZOOM: f32 = 0.45;
pub const MAX_ZOOM: f32 = 1.80;

#[derive(Debug, Clone)]
pub struct CanvasCamera2D {
    pub zoom: f32,
    pub pan_world: Vec2,
    pub auto_fit: bool,
    pub last_node_count: usize,
}

impl Default for CanvasCamera2D {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan_world: Vec2::ZERO,
            auto_fit: true,
            last_node_count: 0,
        }
    }
}

impl CanvasCamera2D {
    pub fn world_to_screen(&self, viewport: Rect, world: Pos2) -> Pos2 {
        let c = viewport.center();
        Pos2::new(
            c.x + (world.x - self.pan_world.x) * self.zoom,
            c.y + (world.y - self.pan_world.y) * self.zoom,
        )
    }

    pub fn screen_to_world(&self, viewport: Rect, screen: Pos2) -> Pos2 {
        let c = viewport.center();
        let inv_z = 1.0 / self.zoom.max(0.01);
        Pos2::new(
            (screen.x - c.x) * inv_z + self.pan_world.x,
            (screen.y - c.y) * inv_z + self.pan_world.y,
        )
    }

    pub fn world_rect_to_screen(&self, viewport: Rect, world_rect: Rect) -> Rect {
        Rect::from_min_max(
            self.world_to_screen(viewport, world_rect.min),
            self.world_to_screen(viewport, world_rect.max),
        )
    }

    pub fn fit_bounds(&mut self, viewport: Rect, content_bounds: Rect, margin_px: f32) {
        let avail_w = (viewport.width() - margin_px * 2.0).max(80.0);
        let avail_h = (viewport.height() - margin_px * 2.0).max(80.0);
        let cw = content_bounds.width().max(1.0);
        let ch = content_bounds.height().max(1.0);
        let fit_z = (avail_w / cw).min(avail_h / ch).clamp(MIN_ZOOM, 1.02);
        self.zoom = fit_z;
        self.pan_world = content_bounds.center().to_vec2();
    }

    pub fn zoom_around_screen_pos(&mut self, viewport: Rect, anchor_screen: Pos2, factor: f32) {
        let before = self.screen_to_world(viewport, anchor_screen);
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        let after = self.screen_to_world(viewport, anchor_screen);
        self.pan_world += before - after;
        self.auto_fit = false;
    }

    pub fn pan_by_screen_delta(&mut self, delta_screen: Vec2) {
        self.pan_world -= delta_screen / self.zoom.max(0.01);
        self.auto_fit = false;
    }

    pub fn reset_fit(&mut self) {
        self.auto_fit = true;
    }

    /// Processes cursor-anchored mouse wheel / pinch zoom (consuming wheel delta so the outer tab
    /// `ScrollArea` does not jump), primary-button drag pan, and double-click Fit reset.
    pub fn handle_interaction(
        &mut self,
        ui: &Ui,
        viewport: Rect,
        response: &Response,
        content_bounds: Rect,
        margin_px: f32,
        exclude_rect: Option<Rect>,
    ) {
        let pointer_pos = ui.ctx().pointer_latest_pos();
        let pointer_in_excluded = pointer_pos
            .zip(exclude_rect)
            .is_some_and(|(p, ex)| ex.contains(p));
        let pointer_in_viewport = pointer_pos.is_some_and(|p| viewport.contains(p));

        if !pointer_in_excluded && (response.hovered() || pointer_in_viewport) {
            let mut scroll_y = 0.0_f32;
            let mut pinch_zoom = 1.0_f32;
            ui.ctx().input_mut(|i| {
                let zd = i.zoom_delta();
                if (zd - 1.0).abs() > 0.001 {
                    pinch_zoom = zd;
                    i.smooth_scroll_delta = Vec2::ZERO;
                    i.raw_scroll_delta = Vec2::ZERO;
                } else if i.smooth_scroll_delta.y.abs() > 0.01
                    || i.raw_scroll_delta.y.abs() > 0.01
                {
                    scroll_y = if i.smooth_scroll_delta.y.abs() > 0.01 {
                        i.smooth_scroll_delta.y
                    } else {
                        i.raw_scroll_delta.y
                    };
                    i.smooth_scroll_delta = Vec2::ZERO;
                    i.raw_scroll_delta = Vec2::ZERO;
                }
            });
            let anchor = pointer_pos.unwrap_or_else(|| viewport.center());
            if (pinch_zoom - 1.0).abs() > 0.001 {
                self.zoom_around_screen_pos(viewport, anchor, pinch_zoom);
            } else if scroll_y.abs() > 0.01 {
                let factor = (scroll_y * 0.0022).exp().clamp(0.75, 1.35);
                self.zoom_around_screen_pos(viewport, anchor, factor);
            }
        }

        if !pointer_in_excluded && response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            if delta.length_sq() > 0.0 {
                self.pan_by_screen_delta(delta);
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            }
        }

        if !pointer_in_excluded && response.double_clicked() {
            self.reset_fit();
            self.fit_bounds(viewport, content_bounds, margin_px);
        }
    }
}

/// Renders a sleek screen-space `Fit | - | 100% | +` camera toolbar pill anchored at `top_right`
/// and returns its occupied screen `Rect` so canvas hit-testing ignores clicks on the toolbar.
pub fn draw_camera_toolbar(
    ui: &mut Ui,
    id_salt: &str,
    top_right: Pos2,
    camera: &mut CanvasCamera2D,
    viewport: Rect,
    content_bounds: Rect,
    margin_px: f32,
) -> Rect {
    let pill_w = 138.0_f32;
    let pill_h = 24.0_f32;
    let pill_rect = Rect::from_min_size(
        Pos2::new(top_right.x - pill_w, top_right.y),
        Vec2::new(pill_w, pill_h),
    );
    let painter = ui.painter_at(pill_rect.expand(2.0));
    painter.rect(
        pill_rect,
        CornerRadius::same(7),
        Color32::from_rgba_unmultiplied(BG_SURFACE.r(), BG_SURFACE.g(), BG_SURFACE.b(), 238),
        Stroke::new(1.0_f32, BORDER_STRONG),
        StrokeKind::Inside,
    );

    let zoom_pct = format!("{:.0}%", camera.zoom * 100.0);
    let segments: [(&str, f32); 4] = [
        ("Fit", 34.0),
        ("-", 26.0),
        (zoom_pct.as_str(), 52.0),
        ("+", 26.0),
    ];

    let mut cur_x = pill_rect.left();
    for (idx, (lbl, seg_w)) in segments.iter().enumerate() {
        let seg_rect = Rect::from_min_size(
            Pos2::new(cur_x, pill_rect.top()),
            Vec2::new(*seg_w, pill_h),
        );
        if idx > 0 {
            painter.line_segment(
                [
                    Pos2::new(cur_x, pill_rect.top() + 4.0),
                    Pos2::new(cur_x, pill_rect.bottom() - 4.0),
                ],
                Stroke::new(0.8_f32, BORDER_SUBTLE),
            );
        }
        let seg_resp = ui.interact(
            seg_rect,
            ui.id().with((id_salt, idx as u8)),
            Sense::click(),
        );
        let is_fit_active = idx == 0 && camera.auto_fit;
        if seg_resp.hovered() {
            painter.rect_filled(seg_rect.shrink(1.5), CornerRadius::same(5), BG_HOVER);
            painter.rect_stroke(
                seg_rect.shrink(1.5),
                CornerRadius::same(5),
                Stroke::new(0.8_f32, BORDER_HOVER),
                StrokeKind::Inside,
            );
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let txt_col = if is_fit_active {
            BRAND_COPPER
        } else if seg_resp.hovered() {
            TEXT_PRIMARY
        } else if idx == 2 {
            TEXT_MUTED
        } else {
            TEXT_DIM
        };
        painter.text(
            seg_rect.center(),
            Align2::CENTER_CENTER,
            *lbl,
            FontId::new(if idx == 1 || idx == 3 { 12.5 } else { 9.5 }, FontFamily::Monospace),
            txt_col,
        );

        if seg_resp.clicked() {
            match idx {
                0 => {
                    camera.reset_fit();
                    camera.fit_bounds(viewport, content_bounds, margin_px);
                }
                1 => {
                    camera.zoom_around_screen_pos(viewport, viewport.center(), 1.0 / 1.18);
                }
                2 => {
                    camera.zoom = 1.0;
                    camera.pan_world = content_bounds.center().to_vec2();
                    camera.auto_fit = false;
                }
                3 => {
                    camera.zoom_around_screen_pos(viewport, viewport.center(), 1.18);
                }
                _ => {}
            }
        }
        cur_x += *seg_w;
    }

    pill_rect
}
