//! Shared graphite surfaces, typography and interaction states
//! and custom GPU vector painters for RustMesh Studio (`egui` / `eframe`).

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, Sense, Shape,
    Stroke, Ui, Vec2,
};

pub const BG_RAIL: Color32 = Color32::from_rgb(9, 9, 11);
pub const BG_SHELL: Color32 = Color32::from_rgb(11, 12, 15);
pub const BG_VOID: Color32 = Color32::from_rgb(11, 11, 14);
pub const BG_CANVAS: Color32 = Color32::from_rgb(10, 11, 14);
pub const BG_INSET: Color32 = Color32::from_rgb(14, 15, 19);
pub const BG_SURFACE: Color32 = Color32::from_rgb(20, 21, 26);
pub const BG_CARD: Color32 = Color32::from_rgb(16, 17, 21);
pub const BG_CARD_HUB: Color32 = Color32::from_rgb(22, 22, 26);
pub const BG_HOVER: Color32 = Color32::from_rgb(31, 33, 40);
pub const BG_ELEVATED: Color32 = Color32::from_rgb(24, 25, 31);
pub const BG_TRACK: Color32 = Color32::from_rgb(33, 35, 42);
pub const BG_COPPER_TINT: Color32 = Color32::from_rgb(44, 30, 22);
pub const BG_TOAST: Color32 = Color32::from_rgb(21, 22, 27);

pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(32, 35, 43);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(48, 52, 63);
pub const BORDER_HOVER: Color32 = Color32::from_rgb(72, 77, 92);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(241, 243, 245);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(168, 176, 189);
pub const TEXT_DIM: Color32 = Color32::from_rgb(122, 131, 146);

pub const BRAND_COPPER: Color32 = Color32::from_rgb(224, 146, 90);
pub const BRAND_AMBER: Color32 = Color32::from_rgb(232, 176, 130);
pub const BRAND_CORE: Color32 = Color32::from_rgb(248, 238, 216);

pub const ACCENT_CYAN: Color32 = Color32::from_rgb(141, 191, 225);
pub const ACCENT_VIOLET: Color32 = Color32::from_rgb(176, 167, 224);
pub const STATE_OK: Color32 = Color32::from_rgb(103, 206, 167);
pub const STATE_WARN: Color32 = Color32::from_rgb(237, 187, 105);
pub const STATE_ERR: Color32 = Color32::from_rgb(242, 132, 134);

/// Applies native Windows 11 dark immersive titlebar + matte-carbon caption/border color via
/// `dwmapi.dll::DwmSetWindowAttribute` so the desktop window blends seamlessly with the sidebar rail.
#[cfg(target_os = "windows")]
pub fn apply_native_dark_titlebar() {
    #[link(name = "user32")]
    extern "system" {
        fn GetActiveWindow() -> isize;
    }
    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: isize,
            dw_attribute: u32,
            pv_attribute: *const std::ffi::c_void,
            cb_attribute: u32,
        ) -> i32;
    }
    // SAFETY: Standard Win32 calls with valid stack-allocated DWORD pointers and sizes.
    unsafe {
        let hwnd = GetActiveWindow();
        if hwnd == 0 {
            return;
        }
        const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
        const DWMWA_BORDER_COLOR: u32 = 34;
        const DWMWA_CAPTION_COLOR: u32 = 35;
        const DWMWA_TEXT_COLOR: u32 = 36;
        let dark_on: u32 = 1;
        // COLORREF is 0x00BBGGRR: BG_RAIL = rgb(9, 9, 11) -> 0x000B0909
        let caption_rgb: u32 = 0x000B_0909;
        let border_rgb: u32 = 0x002D_2626;
        let text_rgb: u32 = 0x00F6_F4F4;
        let sz = std::mem::size_of::<u32>() as u32;
        let _ = DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, (&dark_on as *const u32).cast(), sz);
        let _ = DwmSetWindowAttribute(hwnd, DWMWA_CAPTION_COLOR, (&caption_rgb as *const u32).cast(), sz);
        let _ = DwmSetWindowAttribute(hwnd, DWMWA_BORDER_COLOR, (&border_rgb as *const u32).cast(), sz);
        let _ = DwmSetWindowAttribute(hwnd, DWMWA_TEXT_COLOR, (&text_rgb as *const u32).cast(), sz);
    }
}

#[cfg(not(target_os = "windows"))]
pub fn apply_native_dark_titlebar() {}

pub fn apply_2027_obsidian_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.dark_mode = true;
    visuals.panel_fill = BG_VOID;
    visuals.window_fill = BG_CARD;
    visuals.extreme_bg_color = Color32::from_rgb(8, 8, 10);
    visuals.faint_bg_color = BG_SURFACE;
    visuals.code_bg_color = Color32::from_rgb(10, 10, 13);

    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(4);

    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);

    visuals.widgets.hovered.bg_fill = BG_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BORDER_HOVER);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(4);

    visuals.widgets.active.bg_fill = BG_COPPER_TINT;
    visuals.widgets.active.weak_bg_fill = BG_COPPER_TINT;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, BRAND_COPPER);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.active.corner_radius = CornerRadius::same(4);

    visuals.widgets.open.bg_fill = BG_SURFACE;
    visuals.widgets.open.weak_bg_fill = BG_SURFACE;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, BRAND_COPPER);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = CornerRadius::same(4);

    // Muted copper-tinted charcoal + crisp warm brushed copper stroke
    visuals.selection.bg_fill = BG_COPPER_TINT;
    visuals.selection.stroke = Stroke::new(1.0_f32, BRAND_COPPER);
    visuals.window_corner_radius = CornerRadius::same(6);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.text_styles.insert(egui::TextStyle::Body, FontId::proportional(13.5));
    style.text_styles.insert(egui::TextStyle::Button, FontId::proportional(12.5));
    style.text_styles.insert(egui::TextStyle::Heading, FontId::proportional(20.0));
    style.spacing.interact_size.y = 26.0;
    style.spacing.item_spacing = Vec2::new(9.0, 7.0);
    style.spacing.button_padding = Vec2::new(10.0, 4.5);
    style.spacing.window_margin = Margin::same(16);
    let mut scroll = egui::style::ScrollStyle::solid();
    scroll.bar_width = 5.0;
    scroll.handle_min_length = 36.0;
    scroll.bar_inner_margin = 3.0;
    scroll.bar_outer_margin = 3.0;
    style.spacing.scroll = scroll;
    ctx.set_style(style);
}

pub fn glass_card(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    let resp = Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        })
        .response;
    let r = resp.rect;
    ui.painter().line_segment(
        [Pos2::new(r.left() + 6.0, r.top() + 0.5), Pos2::new(r.right() - 6.0, r.top() + 0.5)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 14)),
    );
}

pub fn accent_card(ui: &mut Ui, border: Color32, add_contents: impl FnOnce(&mut Ui)) {
    let resp = Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(border.r(), border.g(), border.b(), 95)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        })
        .response;
    let r = resp.rect;
    ui.painter().line_segment(
        [Pos2::new(r.left() + 6.0, r.top() + 0.5), Pos2::new(r.right() - 6.0, r.top() + 0.5)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(border.r(), border.g(), border.b(), 65)),
    );
}

fn humanize_single_word(word: &str) -> String {
    if !word.contains('_') {
        return word.to_string();
    }
    let trimmed_prefix = word.trim_start_matches(['(', '[', '{', '\'', '"']);
    let prefix = &word[..word.len() - trimmed_prefix.len()];
    let core = trimmed_prefix.trim_end_matches([')', ']', '}', ',', ';', ':', '.', '\'', '"']);
    let suffix = &trimmed_prefix[core.len()..];
    let core_low = core.to_ascii_lowercase();
    if core.is_empty()
        || !core.contains('_')
        || core.contains('\\')
        || core.contains('/')
        || core_low.ends_with(".gguf")
        || core_low.ends_with(".ftw")
        || core_low.ends_with(".exe")
        || core_low.ends_with(".json")
        || core_low.ends_with(".toml")
        || core_low.ends_with(".sh")
        || core_low.ends_with(".ps1")
    {
        return word.to_string();
    }
    let clean = match core_low.as_str() {
        "q8_0" => "Q8".to_string(),
        "q4_0" => "Q4".to_string(),
        "q4_1" => "Q4.1".to_string(),
        "q5_0" => "Q5".to_string(),
        "q5_1" => "Q5.1".to_string(),
        "iq4_nl" => "IQ4 NL".to_string(),
        "llama_server" => "Llama Server".to_string(),
        "llama_server_rpc" => "Llama Server RPC".to_string(),
        "rustmesh_native" => "Rust Native".to_string(),
        "freetoken_qstar" => "FreeToken q*".to_string(),
        "magnitude_3tier" => "Magnitude 3-Tier".to_string(),
        _ => core
            .split('_')
            .filter(|w| !w.is_empty())
            .map(|w| {
                let low = w.to_ascii_lowercase();
                match low.as_str() {
                    "cuda" | "rpc" | "mmq" | "fp8" | "fp16" | "bf16" | "fp32" | "int8"
                    | "int4" | "nvfp4" | "mxfp4" | "cpu" | "gpu" | "vram" | "ram" | "uma"
                    | "nvme" | "kv" | "lan" | "wan" | "quic" | "ssh" | "oob" | "nic"
                    | "rocm" | "hip" | "mlx" | "usb" | "api" | "url" | "os" | "io" => {
                        low.to_ascii_uppercase()
                    }
                    "nvidia" => "NVIDIA".to_string(),
                    "amd" => "AMD".to_string(),
                    "rdna3" | "rdna4" | "cdna3" | "cdna4" => low.to_ascii_uppercase(),
                    _ if low.starts_with("sm")
                        && low.len() >= 4
                        && low[2..].chars().all(|c| c.is_ascii_digit()) =>
                    {
                        low.to_ascii_uppercase()
                    }
                    _ if low.ends_with("gb")
                        && low[..low.len() - 2].chars().all(|c| c.is_ascii_digit()) =>
                    {
                        low.to_ascii_uppercase()
                    }
                    _ => {
                        let mut chars = w.chars();
                        match chars.next() {
                            Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                            None => String::new(),
                        }
                    }
                }
            })
            .collect::<Vec<_>>()
            .join(" "),
    };
    format!("{prefix}{clean}{suffix}")
}

/// Formats internal snake_case identifiers for clean human display without touching file paths/names.
pub fn humanize_display_token(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.contains('_') {
        return trimmed.to_string();
    }
    trimmed
        .split_whitespace()
        .map(humanize_single_word)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Architectural 2027 inline status indicator: crisp 5px dot + clean single-line text (zero bubble/pill boxes).
pub fn badge(ui: &mut Ui, text: &str, color: Color32) {
    let display = humanize_display_token(text);
    let is_neutral = color == TEXT_MUTED || color == TEXT_DIM;
    let text_color = if is_neutral { color } else { TEXT_PRIMARY };
    let galley = ui
        .painter()
        .layout_no_wrap(display, FontId::proportional(11.5), text_color);
    let dot_space = if is_neutral { 0.0 } else { 11.0 };
    let size = Vec2::new(galley.size().x + dot_space + 6.0, (galley.size().y + 4.0).max(18.0));
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if !is_neutral {
            let dot_center = Pos2::new(rect.left() + 4.5, rect.center().y);
            p.circle_filled(
                dot_center,
                4.2,
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 36),
            );
            p.circle_filled(dot_center, 2.5, color);
        }
        let text_pos = Pos2::new(
            rect.left() + dot_space + 2.0,
            rect.center().y - galley.size().y * 0.5,
        );
        p.galley(text_pos, galley, text_color);
    }
}

/// Primary action with crisp dark typography on warm brushed titanium-copper.
pub fn primary_button(label: impl Into<String>) -> egui::Button<'static> {
    egui::Button::new(
        RichText::new(label.into())
            .color(BG_RAIL)
            .strong(),
    )
    .fill(BRAND_COPPER)
    .stroke(Stroke::new(1.0_f32, BRAND_COPPER))
    .corner_radius(CornerRadius::same(4))
}

/// Secondary action: matte obsidian surface with crisp light ink and subtle titanium border.
pub fn secondary_button(label: impl Into<String>) -> egui::Button<'static> {
    egui::Button::new(RichText::new(label.into()).color(TEXT_PRIMARY))
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER_STRONG))
        .corner_radius(CornerRadius::same(4))
}

/// Semantic destructive/stop action button: quiet matte obsidian with crisp muted crimson ink.
pub fn danger_button(label: impl Into<String>) -> egui::Button<'static> {
    egui::Button::new(
        RichText::new(label.into())
            .color(STATE_ERR),
    )
    .fill(Color32::from_rgb(28, 17, 19))
    .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(STATE_ERR.r(), STATE_ERR.g(), STATE_ERR.b(), 110)))
    .corner_radius(CornerRadius::same(4))
}

/// Centralized refined monochrome/muted OS badge style (eliminates neon MAC/LNX color clash).
pub fn os_tag_style(os_family: &str) -> (&'static str, Color32) {
    let low = os_family.trim().to_ascii_lowercase();
    if low == "macos" || low == "darwin" {
        ("MAC", Color32::from_rgb(188, 190, 198))
    } else if low == "linux" {
        ("LNX", Color32::from_rgb(166, 180, 194))
    } else if low == "windows" {
        ("WIN", Color32::from_rgb(154, 158, 168))
    } else {
        ("OS", TEXT_DIM)
    }
}

/// Computes responsive column count (`1..=max_cols`) so narrow windows (`960-1180px`) switch cleanly to 2x2 or 1-col grids.
pub fn responsive_cols(available_width: f32, min_card_width: f32, max_cols: usize) -> usize {
    if max_cols <= 1 {
        return 1;
    }
    let fit = (available_width / min_card_width.max(120.0)).floor() as usize;
    fit.clamp(1, max_cols)
}

/// Human-friendly priority/lane label (replaces raw snake_case enum tokens in live activity feeds).
pub fn humanize_lane_label(raw: &str) -> String {
    match raw.trim() {
        "tier0_realtime" => "Tier-0 Realtime".to_string(),
        "tier1_foreground" | "tier1_foreground_project" => "Tier-1 Interactive".to_string(),
        "tier2_background" | "tier2_background_batch" => "Tier-2 Batch".to_string(),
        "" => "Standard".to_string(),
        other => other.replace('_', " "),
    }
}

/// Human-friendly route/execution mode label.
pub fn humanize_route_mode(raw: &str) -> String {
    match raw.trim() {
        "local_hub_direct" | "local_hub" => "Local Hub Direct".to_string(),
        "quic_peer_openai" | "remote_peer" => "Remote Peer QUIC".to_string(),
        "llama_server_rpc" | "cooperative_rpc" => "Cooperative Mesh Split".to_string(),
        "freetoken_qstar" | "freetoken" => "FreeToken q* Hybrid".to_string(),
        "magnitude_3tier" | "magnitude" => "Magnitude 3-Tier NVMe".to_string(),
        "" => "Auto Route".to_string(),
        other => other.replace('_', " "),
    }
}

/// Paints the signature Forged-Copper / Electric-Amber hexagonal mesh brand emblem (`34x34`).
pub fn paint_brand_logo(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(34.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(9), Color32::from_rgb(26, 17, 12));
    p.rect_stroke(
        rect,
        CornerRadius::same(9),
        Stroke::new(1.2_f32, BRAND_COPPER),
        egui::StrokeKind::Inside,
    );
    let c = rect.center();
    p.circle_filled(
        c,
        9.5,
        Color32::from_rgba_unmultiplied(BRAND_COPPER.r(), BRAND_COPPER.g(), BRAND_COPPER.b(), 28),
    );
    let r = 9.2_f32;
    let mut hex = [Pos2::ZERO; 6];
    for (idx, slot) in hex.iter_mut().enumerate() {
        let ang = (idx as f32) * std::f32::consts::TAU / 6.0 - std::f32::consts::FRAC_PI_2;
        *slot = Pos2::new(c.x + r * ang.cos(), c.y + r * ang.sin());
    }
    let link_stroke = Stroke::new(1.25_f32, BRAND_AMBER);
    for idx in 0..6 {
        p.line_segment([hex[idx], hex[(idx + 1) % 6]], link_stroke);
        if idx % 2 == 0 {
            p.line_segment([c, hex[idx]], Stroke::new(1.15_f32, BRAND_COPPER));
        }
    }
    for (idx, pt) in hex.iter().enumerate() {
        let col = if idx % 2 == 0 { BRAND_CORE } else { BRAND_AMBER };
        p.circle_filled(*pt, 1.75, col);
    }
    p.circle_filled(c, 2.7, BRAND_CORE);
}

/// Paints a crisp 15x15 GPU vector navigation icon so the sidebar never relies on OS/font Unicode glyph coverage.
pub fn paint_nav_icon(ui: &mut Ui, icon_id: u8, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(15.0), egui::Sense::hover());
    let p = ui.painter();
    let c = rect.center();
    let st = Stroke::new(1.4_f32, color);
    match icon_id {
        0 => {
            // Cluster & Topology: concentric mesh rings + center hub node
            p.circle_stroke(c, 6.0, st);
            p.circle_stroke(c, 3.2, Stroke::new(1.1_f32, color));
            p.circle_filled(c, 1.5, color);
        }
        1 => {
            // Deploy Node Agents: crisp vector lightning bolt (two convex triangles)
            let top_tri = vec![
                Pos2::new(c.x + 1.4, c.y - 6.5),
                Pos2::new(c.x - 4.4, c.y + 0.6),
                Pos2::new(c.x + 1.0, c.y + 0.6),
            ];
            let bot_tri = vec![
                Pos2::new(c.x - 1.0, c.y - 0.6),
                Pos2::new(c.x + 4.4, c.y - 0.6),
                Pos2::new(c.x - 1.4, c.y + 6.5),
            ];
            p.add(egui::Shape::convex_polygon(top_tri, color, Stroke::NONE));
            p.add(egui::Shape::convex_polygon(bot_tri, color, Stroke::NONE));
        }
        2 => {
            // Models & Hardware: silicon die + IC pins
            let chip = Rect::from_center_size(c, Vec2::splat(8.2));
            p.rect_stroke(chip, CornerRadius::same(2), st, egui::StrokeKind::Middle);
            p.rect_filled(Rect::from_center_size(c, Vec2::splat(3.4)), CornerRadius::same(1), color);
            for offset in [-2.2_f32, 2.2_f32] {
                p.line_segment([Pos2::new(c.x + offset, chip.top() - 2.3), Pos2::new(c.x + offset, chip.top())], st);
                p.line_segment([Pos2::new(c.x + offset, chip.bottom()), Pos2::new(c.x + offset, chip.bottom() + 2.3)], st);
                p.line_segment([Pos2::new(chip.left() - 2.3, c.y + offset), Pos2::new(chip.left(), c.y + offset)], st);
                p.line_segment([Pos2::new(chip.right(), c.y + offset), Pos2::new(chip.right() + 2.3, c.y + offset)], st);
            }
        }
        3 => {
            // Fleet Operator: orbital sentinel radar ring + pulse crosshair
            p.circle_stroke(c, 6.0, st);
            p.circle_filled(c, 2.0, color);
            p.line_segment([c, Pos2::new(c.x + 4.2, c.y - 4.2)], Stroke::new(1.5_f32, color));
            p.circle_filled(Pos2::new(c.x + 4.0, c.y - 4.0), 1.3, color);
        }
        _ => {
            // Config & Audit: 3 crisp horizontal control sliders
            for (dy, knob_x) in [(-4.2_f32, -2.0_f32), (0.0_f32, 2.2_f32), (4.2_f32, -1.0_f32)] {
                let y = c.y + dy;
                p.line_segment([Pos2::new(c.x - 6.0, y), Pos2::new(c.x + 6.0, y)], st);
                p.circle_filled(Pos2::new(c.x + knob_x, y), 1.8, color);
            }
        }
    }
}

pub fn kpi_tile(ui: &mut Ui, label: &str, value: &str, sub: &str, accent: Color32) {
    Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 4.0;
            ui.label(RichText::new(label).color(TEXT_DIM).size(11.5));
            ui.label(RichText::new(value).color(TEXT_PRIMARY).size(22.0).strong());
            ui.label(RichText::new(sub).color(accent).size(11.0));
        });
}

pub(crate) fn measured_rate(value: Option<&serde_json::Value>) -> Option<f64> {
    value.and_then(serde_json::Value::as_f64)
        .filter(|rate| rate.is_finite() && *rate >= 0.0)
}

#[derive(serde::Deserialize)]
pub(crate) struct CompletionWindow {
    pub requests: u64,
    pub output_tokens: u64,
    pub span_ms: f64,
    pub wall_tok_s: f64,
    pub peak_overlap: u64,
    pub length_stops: Option<u64>,
    pub timed_texts: u64,
    pub first_text_p50_ms: Option<f64>,
    pub first_text_p95_ms: Option<f64>,
}

pub(crate) fn worker_window(worker: &serde_json::Value) -> Option<CompletionWindow> {
    use serde::Deserialize;
    let stats = CompletionWindow::deserialize(worker.get("recent_completions")?).ok()?;
    (stats.requests >= 2
        && stats.output_tokens > 0
        && stats.span_ms > 0.0
        && stats.wall_tok_s > 0.0
        && (1..=stats.requests).contains(&stats.peak_overlap)
        && stats.timed_texts <= stats.requests)
        .then_some(stats)
}

pub(crate) struct WorkerPerformance {
    pub prompt_rate: Option<f64>,
    pub decode_rate: Option<f64>,
    pub processing: bool,
    pub status: &'static str,
    pub caption: String,
}

pub(crate) fn worker_performance(
    worker: &serde_json::Value,
    telemetry_fresh: bool,
) -> WorkerPerformance {
    let age = worker.get("metrics_age_ms").and_then(serde_json::Value::as_u64);
    let fresh = telemetry_fresh && age.is_some_and(|age| age < 5_000);
    let alive = worker.get("alive").and_then(serde_json::Value::as_bool);
    let ready = worker.get("ready").and_then(serde_json::Value::as_bool);
    if alive == Some(true) && ready == Some(false) {
        let elapsed = worker.get("readiness_elapsed_ms").and_then(serde_json::Value::as_u64);
        let timeout = worker.get("readiness_timeout_secs").and_then(serde_json::Value::as_u64);
        let (status, caption) = if !telemetry_fresh {
            ("Telemetry unavailable", "Waiting for a current worker report".to_string())
        } else if let (Some(ms), Some(secs)) = (elapsed, timeout) {
            let status = if ms >= secs.saturating_mul(1000) { "Deadline reached" } else { "Starting" };
            (status, format!("Checking engine readiness · {}s of {secs}s", ms / 1000))
        } else {
            let uptime = worker.get("uptime_seconds").and_then(serde_json::Value::as_u64);
            let uptime = uptime.map(|s| format!("Process up {}m {}s · ", s / 60, s % 60))
                .unwrap_or_default();
            ("Not ready", format!("{uptime}No readiness deadline reported"))
        };
        return WorkerPerformance {
            prompt_rate: None,
            decode_rate: None,
            processing: false,
            status,
            caption,
        };
    }
    let requests = worker.get("live_requests_running").and_then(serde_json::Value::as_u64);
    let processing = fresh && alive == Some(true) && ready == Some(true)
        && requests.is_some_and(|count| count > 0);
    let status = if !telemetry_fresh {
        "Telemetry unavailable"
    } else if alive == Some(false) {
        "Stopped"
    } else if ready == Some(false) {
        "Not ready"
    } else if processing {
        "Engine sampled running"
    } else if ready == Some(true) && age.is_none() && requests.is_some_and(|count| count > 0) {
        "Request reported · age unknown"
    } else if fresh && ready == Some(true) && requests == Some(0) {
        "Engine ready"
    } else {
        "Activity unverified"
    };
    // A Prometheus process average and the last reply describe different
    // populations. Never substitute one for the other when a request starts.
    let last = worker.get("last_completion").filter(|v| v.is_object());
    let rate = |key: &str| measured_rate(last.and_then(|v| v.get(key))).filter(|n| *n > 0.0);
    let decode_rate = rate("decode_tok_s");
    let prompt_rate = rate("prompt_tok_s");
    let mut caption = if last.is_some() {
        "Last reply".to_owned()
    } else {
        "Waiting for the first completed reply".to_owned()
    };
    if let Some(ms) = last.and_then(|v| v["age_ms"].as_u64()).filter(|_| telemetry_fresh) {
        if ms < 1_000 {
            caption.push_str(&format!(" · {ms} ms ago"));
        } else {
            caption.push_str(&format!(" · {} s ago", ms / 1000));
        }
    } else if last.is_some() {
        caption.push_str(" · age unavailable");
    }
    if let Some(reply) = last {
        if let (Some(count), Some(ms)) = (reply["output_tokens"].as_u64(), rate("elapsed_ms")) {
            caption.push_str(&format!(" · {count} output in {ms:.1} ms"));
        }
        if let Some(prompt) = reply["prompt_tokens"].as_u64() {
            caption.push_str(&format!(" · {prompt} input"));
            if let Some(cached) = reply["cached_prompt_tokens"].as_u64().filter(|c| *c <= prompt) {
                caption.push_str(&format!(" ({cached} cached)"));
            }
        }
    }
    if rate("output_tok_s").is_some() {
        let first_text = measured_rate(worker.pointer("/last_completion/first_content_ms"));
        if let Some(ms) = measured_rate(worker.pointer("/last_completion/first_output_ms"))
            .filter(|ms| first_text.is_none_or(|text| (text - ms).abs() >= 1.0)) {
            caption.push_str(&format!(" · First output {ms:.0} ms"));
        }
        if worker.pointer("/last_completion/hit_token_limit").and_then(serde_json::Value::as_bool) == Some(true) {
            caption.push_str(if first_text.is_some() {
                " · Token limit reached"
            } else {
                " · Token limit reached before any text"
            });
        }
    }
    WorkerPerformance {
        prompt_rate: prompt_rate.filter(|n| *n > 0.0),
        decode_rate,
        processing,
        status,
        caption,
    }
}

pub(crate) fn performance_reading(
    ui: &mut Ui,
    label: &str,
    value: Option<f64>,
    unit: &str,
    accent: Color32,
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        ui.label(RichText::new(label).color(TEXT_MUTED).size(12.5));
        ui.horizontal_wrapped(|ui| {
            if let Some(value) = value {
                let precision = if unit.is_empty() { 0 } else if value < 1.0 { 3 } else if unit == "ms" { 1 } else { 2 };
                ui.label(RichText::new(format!("{value:.precision$}")).color(accent).size(30.0).strong());
                ui.label(RichText::new(unit).color(TEXT_MUTED).size(13.0));
            } else {
                ui.label(RichText::new("--").color(TEXT_DIM).size(24.0));
            }
        });
    });
}

pub fn section_title(ui: &mut Ui, title: &str, subtitle: &str) {
    ui.label(RichText::new(title).color(TEXT_PRIMARY).size(19.0).strong());
    if !subtitle.is_empty() {
        ui.label(RichText::new(subtitle).color(TEXT_MUTED).size(13.0));
    }
    ui.add_space(5.0);
}

pub fn route_color(route: &str, healthy: bool) -> Color32 {
    if !healthy {
        return STATE_ERR;
    }
    match route {
        "wan_public" | "quic_wan" | "tailscale_encrypted_wan" | "tailscale" => ACCENT_VIOLET,
        "direct_ethernet" => ACCENT_CYAN,
        "home_lan" | "lan" => STATE_OK,
        _ => TEXT_MUTED,
    }
}

pub fn route_label(route: &str) -> &'static str {
    match route {
        "wan_public" | "quic_wan" => "WAN · QUIC",
        "tailscale_encrypted_wan" | "tailscale" => "Tailscale WAN",
        "direct_ethernet" => "Direct Ethernet",
        "home_lan" | "lan" => "Home LAN",
        "local_hub" => "Primary Hub",
        _ => "Encrypted QUIC",
    }
}

/// Extracts a concise, vendor-neutral hardware differentiator from a live `gpu_model` string
/// (for example `"Apple M4"` -> `"M4"`, `"NVIDIA GeForce RTX 3090"` -> `"RTX 3090"`), falling
/// back to a short `node_id` tail if no GPU model is available.
pub fn compact_gpu_differentiator(gpu_model: &str, node_id: &str) -> String {
    let mut s = gpu_model.trim().to_string();
    for prefix in [
        "NVIDIA GeForce ",
        "NVIDIA ",
        "Apple Silicon ",
        "Apple ",
        "AMD Radeon Pro ",
        "AMD Radeon ",
        "AMD ",
        "Intel Arc Pro ",
        "Intel Arc ",
        "Intel ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim().to_string();
            break;
        }
    }
    for suffix in [" Laptop GPU", " Mobile GPU", " Metal GPU", " GPU"] {
        if let Some(rest) = s.strip_suffix(suffix) {
            s = rest.trim().to_string();
        }
    }
    if s.is_empty() || s.eq_ignore_ascii_case("generic") {
        let tail: String = node_id
            .chars()
            .rev()
            .take(4)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if tail.is_empty() {
            "peer".to_string()
        } else {
            format!("#{tail}")
        }
    } else if s.chars().count() > 14 {
        s.chars().take(14).collect::<String>().trim().to_string()
    } else {
        s
    }
}

/// Disambiguates peer display labels when two or more machines share an identical hostname
/// (e.g. duplicate default hostnames become `"Node · GPU A"` and `"Node · GPU B"`).
/// Unique hostnames remain untouched; identical hostname + identical GPU fall back to `#<4-hex>`.
pub fn disambiguate_peer_labels(items: &[(String, String, String)]) -> Vec<String> {
    let mut name_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for (_, base_name, _) in items {
        *name_counts
            .entry(base_name.trim().to_ascii_lowercase())
            .or_insert(0) += 1;
    }

    let mut stage1: Vec<String> = items
        .iter()
        .map(|(nid, base_name, gpu)| {
            let trimmed = base_name.trim();
            if name_counts
                .get(&trimmed.to_ascii_lowercase())
                .copied()
                .unwrap_or(0)
                > 1
            {
                let diff = compact_gpu_differentiator(gpu, nid);
                if trimmed
                    .to_ascii_lowercase()
                    .contains(&diff.to_ascii_lowercase())
                {
                    trimmed.to_string()
                } else {
                    format!("{trimmed} · {diff}")
                }
            } else {
                trimmed.to_string()
            }
        })
        .collect();

    let mut stage1_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for lbl in &stage1 {
        *stage1_counts.entry(lbl.to_ascii_lowercase()).or_insert(0) += 1;
    }
    for (idx, lbl) in stage1.iter_mut().enumerate() {
        if stage1_counts
            .get(&lbl.to_ascii_lowercase())
            .copied()
            .unwrap_or(0)
            > 1
        {
            let nid = &items[idx].0;
            let tail: String = nid
                .chars()
                .rev()
                .take(4)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            if !tail.is_empty() && !lbl.ends_with(&format!("#{tail}")) {
                *lbl = format!("{lbl} #{tail}");
            }
        }
    }
    stage1
}

/// GPU-accelerated 60-sample vector sparkline with translucent gradient area fill.
pub fn paint_sparkline(ui: &mut Ui, title: &str, latest_label: &str, values: &[f32], color: Color32) {
    Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).color(TEXT_MUTED).size(11.5));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(latest_label).color(color).size(12.5).strong());
                });
            });
            let min_w = 100.0_f32.min(ui.available_width().max(64.0));
            let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width().max(min_w), 48.0), Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, CornerRadius::same(3), BG_CANVAS);
            if values.len() < 2 {
                let empty_lbl = if values.is_empty()
                    && (latest_label.eq_ignore_ascii_case("Offline")
                        || latest_label.eq_ignore_ascii_case("Idle")
                        || latest_label.contains("unavailable")
                        || latest_label.starts_with("No "))
                {
                    latest_label
                } else {
                    "Collecting live telemetry..."
                };
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    empty_lbl,
                    FontId::proportional(11.0),
                    TEXT_DIM,
                );
                return;
            }
            let min_v = values.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let span = (max_v - min_v).max(0.01);
            let pad_left = 6.0;
            let right_scale_gutter = 38.0;
            let pad_y = 7.0;
            let plot_right = (rect.right() - right_scale_gutter).max(rect.left() + pad_left + 12.0);
            let w = (plot_right - (rect.left() + pad_left)).max(1.0);
            let h = (rect.height() - pad_y * 2.0).max(1.0);

            let pts: Vec<Pos2> = values
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let t = i as f32 / (values.len() - 1) as f32;
                    let norm = (v - min_v) / span;
                    Pos2::new(rect.left() + pad_left + t * w, rect.bottom() - pad_y - norm * h)
                })
                .collect();

            let base_y = rect.bottom() - pad_y;
            let mid_y = rect.center().y;
            for gy in [rect.top() + pad_y, mid_y, base_y] {
                painter.line_segment(
                    [Pos2::new(rect.left() + 4.0, gy), Pos2::new(plot_right + 4.0, gy)],
                    Stroke::new(0.6_f32, Color32::from_rgba_unmultiplied(244, 244, 246, 20)),
                );
            }
            painter.line_segment(
                [Pos2::new(plot_right + 6.0, rect.top() + 5.0), Pos2::new(plot_right + 6.0, rect.bottom() - 5.0)],
                Stroke::new(0.6_f32, Color32::from_rgba_unmultiplied(244, 244, 246, 24)),
            );
            // Single GPU vertex mesh for translucent gradient area fill (zero per-segment Vec churn)
            if pts.len() >= 2 {
                let mut mesh = egui::epaint::Mesh::default();
                let top_col = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 40);
                let bot_col = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 8);
                for p in &pts {
                    mesh.colored_vertex(*p, top_col);
                    mesh.colored_vertex(Pos2::new(p.x, base_y), bot_col);
                }
                for i in 0..(pts.len() as u32 - 1) {
                    let tl = i * 2;
                    let bl = tl + 1;
                    let tr = tl + 2;
                    let br = tl + 3;
                    mesh.add_triangle(tl, bl, tr);
                    mesh.add_triangle(tr, bl, br);
                }
                painter.add(Shape::mesh(mesh));
            }
            painter.add(Shape::line(pts.clone(), Stroke::new(1.85_f32, color)));
            if let Some(&last) = pts.last() {
                painter.circle_filled(
                    last,
                    5.2,
                    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 52),
                );
                painter.circle_filled(last, 2.6, color);
            }
            // Dedicated non-overlapping min/max scale labels in the right gutter
            let fmt_axis = |v: f32| -> String {
                if span < 0.25 && max_v < 10.0 {
                    format!("{v:.2}")
                } else if max_v < 10.0 || span < 2.0 {
                    format!("{v:.1}")
                } else {
                    format!("{v:.0}")
                }
            };
            painter.text(
                Pos2::new(rect.right() - 5.0, rect.top() + 5.0),
                Align2::RIGHT_TOP,
                fmt_axis(max_v),
                FontId::monospace(8.5),
                Color32::from_rgba_unmultiplied(161, 161, 170, 155),
            );
            painter.text(
                Pos2::new(rect.right() - 5.0, rect.bottom() - 4.0),
                Align2::RIGHT_BOTTOM,
                fmt_axis(min_v),
                FontId::monospace(8.5),
                Color32::from_rgba_unmultiplied(161, 161, 170, 130),
            );
        });
}


pub use crate::canvas_camera::CanvasCamera2D;
pub use crate::canvas_sentinel::{draw_operator_sentinel_canvas, SentinelCoreVisual, SentinelNodeVisual};
pub use crate::canvas_topology::{paint_topology_canvas, TopologyCanvasNode};

#[cfg(test)]
mod display_token_tests {
    use super::humanize_display_token;

    #[test]
    fn humanizes_snake_case_display_tokens_without_touching_filenames_or_paths() {
        assert_eq!(
            humanize_display_token("cuda_sm89_ada_fp8_mmq"),
            "CUDA SM89 Ada FP8 MMQ"
        );
        assert_eq!(humanize_display_token("KV cache · q8_0"), "KV cache · Q8");
        assert_eq!(humanize_display_token("KV Q8_0 · Draft Auto"), "KV Q8 · Draft Auto");
        assert_eq!(
            humanize_display_token("Q4_0 KV · 1048576 tokens"),
            "Q4 KV · 1048576 tokens"
        );
        assert_eq!(humanize_display_token("nvidia_ada_sm89"), "NVIDIA Ada SM89");
        assert_eq!(
            humanize_display_token("nvidia_ampere_desktop_sm86"),
            "NVIDIA Ampere Desktop SM86"
        );
        assert_eq!(
            humanize_display_token("nvidia_ampere_mobile_8gb"),
            "NVIDIA Ampere Mobile 8GB"
        );
        assert_eq!(
            humanize_display_token("llama_server_rpc"),
            "Llama Server RPC"
        );
        assert_eq!(
            humanize_display_token("Hub: b5120 (cuda_sm89)"),
            "Hub: b5120 (CUDA SM89)"
        );
        // Preserve actual file names and OS paths verbatim.
        assert_eq!(
            humanize_display_token("Draft: mtp-model_Q8_0.gguf"),
            "Draft: mtp-model_Q8_0.gguf"
        );
        assert_eq!(
            humanize_display_token("/tmp/my_models/test_q4_0.gguf"),
            "/tmp/my_models/test_q4_0.gguf"
        );
    }
}
