//! Bottom Autonomous Remediation Pipeline HUD bar for the Fleet Health Radar canvas.

use egui::{
    Color32, CornerRadius, FontFamily, FontId, Painter, Pos2, Rect, Stroke, StrokeKind, Vec2,
};

use crate::canvas_sentinel::SentinelCoreVisual;
use crate::canvas_topology::clip_label;
use crate::theme::{
    ACCENT_CYAN, BG_SURFACE, BG_TRACK, BORDER_SUBTLE, BRAND_AMBER, BRAND_COPPER, STATE_ERR,
    STATE_OK, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};

pub(crate) fn draw_sentinel_vision_pipeline_bar(
    painter: &Painter,
    rect: Rect,
    core: &SentinelCoreVisual,
    remediation_visually_active: bool,
    sweep_active: bool,
) {
    let active_stage: u8 = if !core.online {
        0
    } else if remediation_visually_active {
        let p_up = core.llm_phase.to_ascii_uppercase();
        if p_up.contains("VERIFY") {
            4
        } else if p_up.contains("EXEC")
            || p_up.contains("GATE")
            || p_up.contains("PRECOND")
            || (core.llm_step_total == 4 && core.llm_step_index == 3)
        {
            3
        } else if p_up.contains("DIAG")
            || p_up.contains("LLM")
            || p_up.contains("REASON")
            || p_up.contains("THINK")
            || (core.llm_step_total == 4 && core.llm_step_index == 2)
        {
            2
        } else if p_up.contains("OBSERV") || (core.llm_step_total == 4 && core.llm_step_index == 1) {
            1
        } else {
            2
        }
    } else {
        0
    };

    let strip_h = 34.0_f32;
    let strip_rect = Rect::from_min_max(
        Pos2::new(rect.left() + 12.0, rect.bottom() - strip_h - 8.0),
        Pos2::new(rect.right() - 12.0, rect.bottom() - 8.0),
    );
    painter.rect(
        strip_rect,
        CornerRadius::same(8),
        Color32::from_rgba_unmultiplied(BG_SURFACE.r(), BG_SURFACE.g(), BG_SURFACE.b(), 242),
        Stroke::new(0.9_f32, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let sy = strip_rect.center().y;
    let narrow_strip = strip_rect.width() < 640.0;

    // Right side of bottom pipeline bar: active diagnostics model + confidence (or offline/deterministic)
    let max_model_chars = ((strip_rect.width() - 480.0) / 6.0).clamp(14.0, 44.0) as usize;
    let right_meta = if !core.online {
        "Hub Offline".to_string()
    } else if !core.llm_enabled {
        "Deterministic Rules".to_string()
    } else {
        match (
            core.llm_model_label.is_empty(),
            core.llm_confidence_pct
                .filter(|v| v.is_finite() && (0.0..=100.0).contains(v)),
        ) {
            (false, Some(conf)) => format!(
                "{} · {:.0}% conf",
                clip_label(&core.llm_model_label, max_model_chars),
                conf
            ),
            (false, None) => clip_label(&core.llm_model_label, max_model_chars + 4),
            (true, Some(conf)) => format!("{:.0}% conf", conf),
            (true, None) => "Model not reported".to_string(),
        }
    };
    let right_col = if !core.online {
        TEXT_DIM
    } else if core.llm_enabled {
        ACCENT_CYAN
    } else {
        TEXT_DIM
    };
    let right_galley = painter.layout_no_wrap(
        right_meta,
        FontId::new(10.0, FontFamily::Monospace),
        right_col,
    );
    let right_w = right_galley.size().x;
    if strip_rect.width() >= right_w + 220.0 {
        painter.galley(
            Pos2::new(
                strip_rect.right() - 10.0 - right_w,
                sy - right_galley.size().y * 0.5,
            ),
            right_galley,
            right_col,
        );
    }

    // Left mode indicator
    let mut sx = strip_rect.left() + 10.0;
    let patrol_active = core.online && (core.patrol_cycles > 0 || core.patrol_sample.is_some());
    let (mode_lbl, vm_col) = if !core.online {
        ("OFFLINE", STATE_ERR)
    } else if remediation_visually_active {
        ("REMEDIATING", BRAND_COPPER)
    } else if sweep_active {
        ("PATROL SWEEP", STATE_OK)
    } else if core.llm_enabled {
        ("DIAGNOSTICS ENABLED", ACCENT_CYAN)
    } else if patrol_active {
        ("OBSERVING", STATE_OK)
    } else {
        ("AUTO-GUARD", TEXT_DIM)
    };
    let vm_galley = painter.layout_no_wrap(
        mode_lbl.to_string(),
        FontId::new(10.0, FontFamily::Monospace),
        vm_col,
    );
    painter.galley(
        Pos2::new(sx, sy - vm_galley.size().y * 0.5),
        vm_galley.clone(),
        vm_col,
    );
    sx += vm_galley.size().x + if narrow_strip { 10.0 } else { 14.0 };

    let right_limit = if strip_rect.width() >= right_w + 220.0 {
        strip_rect.right() - right_w - 18.0
    } else {
        strip_rect.right() - 10.0
    };
    let avail_stages_w = (right_limit - sx).max(0.0);
    let stages: [&str; 4] = if avail_stages_w < 360.0 {
        ["1 OBS", "2 DIAG", "3 GATE", "4 VERIFY"]
    } else {
        ["1 OBSERVE", "2 DIAGNOSE", "3 GATE", "4 VERIFY"]
    };

    let stage_gap = if narrow_strip { 8.0_f32 } else { 12.0_f32 };
    let mut rendered_count = 0usize;
    for (idx, stage_lbl) in stages.iter().enumerate() {
        let remaining_after = stages.len().saturating_sub(idx + 1);
        let overflow_reserve = if remaining_after > 0 { 28.0 } else { 0.0 };
        let step_num = (idx + 1) as u8;

        // Visual state per stage:
        // - Active remediation step: warm copper/amber highlight pill + halo dot
        // - Completed remediation step (< active_stage): emerald green glow
        // - Patrol observing (not remediating): 1 OBSERVE subtly highlights in emerald/cyan
        let (dot_col, txt_col, pill_accent, halo_alpha): (Color32, Color32, Option<Color32>, u8) =
            if !core.online {
                (TEXT_DIM, TEXT_DIM, None, 0)
            } else if remediation_visually_active {
                if step_num < active_stage {
                    (STATE_OK, STATE_OK, Some(STATE_OK), 65)
                } else if step_num == active_stage {
                    (BRAND_AMBER, TEXT_PRIMARY, Some(BRAND_COPPER), 95)
                } else {
                    (BG_TRACK, TEXT_DIM, None, 0)
                }
            } else if step_num == 1 {
                if sweep_active {
                    (STATE_OK, TEXT_PRIMARY, Some(STATE_OK), 90)
                } else if patrol_active {
                    (STATE_OK, ACCENT_CYAN, Some(ACCENT_CYAN), 48)
                } else {
                    (ACCENT_CYAN, TEXT_MUTED, None, 0)
                }
            } else {
                (BG_TRACK, TEXT_DIM, None, 0)
            };

        let g = painter.layout_no_wrap(
            (*stage_lbl).to_string(),
            FontId::new(9.5, FontFamily::Monospace),
            txt_col,
        );
        let pad_x = if pill_accent.is_some() { 8.0 } else { 3.0 };
        let needed_w = pad_x + 11.0 + g.size().x + pad_x;
        let separator_w = if idx > 0 { stage_gap } else { 0.0 };
        if sx + separator_w + needed_w + overflow_reserve > right_limit {
            break;
        }
        if idx > 0 {
            let sep_col = if remediation_visually_active && step_num <= active_stage {
                if step_num < active_stage {
                    Color32::from_rgba_unmultiplied(STATE_OK.r(), STATE_OK.g(), STATE_OK.b(), 150)
                } else {
                    Color32::from_rgba_unmultiplied(
                        BRAND_COPPER.r(),
                        BRAND_COPPER.g(),
                        BRAND_COPPER.b(),
                        160,
                    )
                }
            } else {
                Color32::from_rgba_unmultiplied(TEXT_DIM.r(), TEXT_DIM.g(), TEXT_DIM.b(), 110)
            };
            painter.circle_filled(Pos2::new(sx + stage_gap * 0.5, sy), 1.3, sep_col);
            sx += stage_gap;
        }
        let stage_rect = Rect::from_min_size(Pos2::new(sx, sy - 10.5), Vec2::new(needed_w, 21.0));
        if let Some(accent) = pill_accent {
            let fill_a = if remediation_visually_active && step_num == active_stage {
                34
            } else if sweep_active && step_num == 1 {
                28
            } else {
                18
            };
            let stroke_a = if remediation_visually_active && step_num == active_stage {
                165
            } else if sweep_active && step_num == 1 {
                145
            } else {
                95
            };
            painter.rect(
                stage_rect,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), fill_a),
                Stroke::new(
                    0.9_f32,
                    Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), stroke_a),
                ),
                StrokeKind::Inside,
            );
        }
        let dot_c = Pos2::new(stage_rect.left() + pad_x + 3.5, sy);
        if halo_alpha > 0 {
            painter.circle_filled(
                dot_c,
                5.2,
                Color32::from_rgba_unmultiplied(dot_col.r(), dot_col.g(), dot_col.b(), halo_alpha),
            );
        }
        painter.circle_filled(dot_c, 2.8, dot_col);
        painter.galley(
            Pos2::new(dot_c.x + 6.5, sy - g.size().y * 0.5),
            g,
            txt_col,
        );
        sx += needed_w;
        rendered_count += 1;
    }

    if rendered_count < stages.len() && sx + 22.0 <= right_limit + 6.0 {
        let hidden = stages.len() - rendered_count;
        let plus_txt = format!("+{hidden}");
        let pg = painter.layout_no_wrap(
            plus_txt,
            FontId::new(8.5, FontFamily::Monospace),
            ACCENT_CYAN,
        );
        let pill_rect = Rect::from_min_size(
            Pos2::new(sx + 4.0, sy - 7.5),
            Vec2::new(pg.size().x + 10.0, 15.0),
        );
        painter.rect(
            pill_rect,
            CornerRadius::same(7),
            Color32::from_rgba_unmultiplied(ACCENT_CYAN.r(), ACCENT_CYAN.g(), ACCENT_CYAN.b(), 24),
            Stroke::new(
                0.8_f32,
                Color32::from_rgba_unmultiplied(
                    ACCENT_CYAN.r(),
                    ACCENT_CYAN.g(),
                    ACCENT_CYAN.b(),
                    110,
                ),
            ),
            StrokeKind::Inside,
        );
        painter.galley(
            Pos2::new(
                pill_rect.center().x - pg.size().x * 0.5,
                pill_rect.center().y - pg.size().y * 0.5,
            ),
            pg,
            ACCENT_CYAN,
        );
    }
}
