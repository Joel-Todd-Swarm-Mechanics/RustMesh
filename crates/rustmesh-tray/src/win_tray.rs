//! Direct Win32 `Shell_NotifyIconW` system tray icon, 4-state ARGB `HICON` synthesizer, and popup menu.

#[cfg(any(target_os = "windows", test))]
use crate::ws_status::TrayVisualState;
#[cfg(target_os = "windows")]
use crate::ws_status::*;
#[cfg(target_os = "windows")]
use std::time::Duration;

#[cfg(any(target_os = "windows", test))]
pub(crate) const TRAY_ICON_DIM: usize = 32;
#[cfg(any(target_os = "windows", test))]
pub(crate) const TRAY_ICON_BYTES: usize = TRAY_ICON_DIM * TRAY_ICON_DIM * 4;

#[cfg(any(target_os = "windows", test))]
fn procedural_forged_copper_bgra32() -> [u8; TRAY_ICON_BYTES] {
    let mut out = [0u8; TRAY_ICON_BYTES];
    let center = 15.5_f32;
    for y in 0..TRAY_ICON_DIM {
        for x in 0..TRAY_ICON_DIM {
            let dx = (x as f32 - center).abs();
            let dy = (y as f32 - center).abs();
            let max_d = dx.max(dy);
            let corner_d = ((dx - 9.0).max(0.0).hypot((dy - 9.0).max(0.0))) + 9.0;
            if max_d <= 13.5 && corner_d <= 13.5 {
                let idx = (y * TRAY_ICON_DIM + x) * 4;
                let grad = 1.0 - ((x + y) as f32 / 64.0) * 0.35;
                let is_core = (dx + dy) <= 9.5 && (dx + dy) >= 4.5;
                let (r, g, b) = if is_core {
                    (
                        (236.0 * grad) as u8,
                        (142.0 * grad) as u8,
                        (76.0 * grad) as u8,
                    )
                } else {
                    (28u8, 24u8, 22u8)
                };
                out[idx] = b;
                out[idx + 1] = g;
                out[idx + 2] = r;
                out[idx + 3] = 255;
            }
        }
    }
    out
}

#[cfg(any(target_os = "windows", test))]
fn decode_ico_entry_to_bgra32(ico: &[u8], entry_offset: usize) -> Option<[u8; TRAY_ICON_BYTES]> {
    let entry = ico.get(entry_offset..entry_offset + 16)?;
    let src_w = if entry[0] == 0 {
        256usize
    } else {
        entry[0] as usize
    };
    let src_h = if entry[1] == 0 {
        256usize
    } else {
        entry[1] as usize
    };
    if src_w == 0 || src_h == 0 {
        return None;
    }
    let img_offset = u32::from_le_bytes([entry[12], entry[13], entry[14], entry[15]]) as usize;
    let dib_header = ico.get(img_offset..img_offset + 40)?;
    if dib_header.starts_with(b"\x89PNG") {
        return None;
    }
    let dib_size = u32::from_le_bytes([
        dib_header[0],
        dib_header[1],
        dib_header[2],
        dib_header[3],
    ]) as usize;
    let bpp = u16::from_le_bytes([dib_header[14], dib_header[15]]);
    if dib_size < 40 || bpp != 32 {
        return None;
    }
    let px_start = img_offset.checked_add(dib_size)?;
    let row_bytes = src_w.checked_mul(4)?;
    let total_bytes = row_bytes.checked_mul(src_h)?;
    let src_bgra = ico.get(px_start..px_start.checked_add(total_bytes)?)?;

    let mut out = [0u8; TRAY_ICON_BYTES];
    for y in 0..TRAY_ICON_DIM {
        let sy = (y * src_h) / TRAY_ICON_DIM;
        // ICO DIB pixel rows are stored bottom-up.
        let src_row = (src_h - 1 - sy) * row_bytes;
        let dst_row = y * TRAY_ICON_DIM * 4;
        for x in 0..TRAY_ICON_DIM {
            let sx = (x * src_w) / TRAY_ICON_DIM;
            let s = src_row + sx * 4;
            let d = dst_row + x * 4;
            out[d] = src_bgra[s];
            out[d + 1] = src_bgra[s + 1];
            out[d + 2] = src_bgra[s + 2];
            out[d + 3] = src_bgra[s + 3];
        }
    }
    Some(out)
}

#[cfg(any(target_os = "windows", test))]
fn decode_forged_copper_base_bgra32() -> [u8; TRAY_ICON_BYTES] {
    const ICO: &[u8] = include_bytes!("../../../docs/assets/rustmesh-studio.ico");
    if ICO.len() >= 22 && ICO[0] == 0 && ICO[1] == 0 && ICO[2] == 1 && ICO[3] == 0 {
        let count = (u16::from_le_bytes([ICO[4], ICO[5]]) as usize).min(32);
        let mut fallback_any: Option<[u8; TRAY_ICON_BYTES]> = None;
        for idx in 0..count {
            let off = 6 + idx * 16;
            let Some(entry) = ICO.get(off..off + 16) else {
                break;
            };
            let w = if entry[0] == 0 { 256usize } else { entry[0] as usize };
            let h = if entry[1] == 0 { 256usize } else { entry[1] as usize };
            if let Some(decoded) = decode_ico_entry_to_bgra32(ICO, off) {
                if w == TRAY_ICON_DIM && h == TRAY_ICON_DIM {
                    return decoded;
                }
                if fallback_any.is_none() {
                    fallback_any = Some(decoded);
                }
            }
        }
        if let Some(decoded) = fallback_any {
            return decoded;
        }
    }
    procedural_forged_copper_bgra32()
}

#[cfg(any(target_os = "windows", test))]
fn state_badge_rgb(state: TrayVisualState) -> (u8, u8, u8) {
    match state {
        // Emerald dot = Online
        TrayVisualState::Online => (16, 196, 134),
        // Amber dot = Yielded
        TrayVisualState::Yielded => (245, 165, 16),
        // Orange-Red dot = Open Alert
        TrayVisualState::Alert => (250, 72, 36),
        // Muted Slate/Red dot = Offline
        TrayVisualState::Offline => (156, 78, 86),
    }
}

#[cfg(any(target_os = "windows", test))]
fn blend_straight_pixel(dst: &mut [u8], sr: u8, sg: u8, sb: u8, sa: f32) {
    let sa_clamped = sa.clamp(0.0, 1.0);
    if sa_clamped <= 0.0 {
        return;
    }
    let da = dst[3] as f32 / 255.0;
    let out_a = sa_clamped + da * (1.0 - sa_clamped);
    if out_a <= 1e-5 {
        return;
    }
    let db = dst[0] as f32;
    let dg = dst[1] as f32;
    let dr = dst[2] as f32;
    let out_r = ((sr as f32) * sa_clamped + dr * da * (1.0 - sa_clamped)) / out_a;
    let out_g = ((sg as f32) * sa_clamped + dg * da * (1.0 - sa_clamped)) / out_a;
    let out_b = ((sb as f32) * sa_clamped + db * da * (1.0 - sa_clamped)) / out_a;
    dst[0] = out_b.round().clamp(0.0, 255.0) as u8;
    dst[1] = out_g.round().clamp(0.0, 255.0) as u8;
    dst[2] = out_r.round().clamp(0.0, 255.0) as u8;
    dst[3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}

/// Synthesizes a 32x32 32-bpp premultiplied BGRA tray icon for the given `TrayVisualState` by
/// overlaying an anti-aliased corner status badge onto the Forged-Copper RustMesh icon.
#[cfg(any(target_os = "windows", test))]
pub(crate) fn synthesize_tray_icon_bgra32(state: TrayVisualState) -> [u8; TRAY_ICON_BYTES] {
    let mut px = decode_forged_copper_base_bgra32();

    if state == TrayVisualState::Offline {
        for chunk in px.as_chunks_mut::<4>().0 {
            if chunk[3] > 0 {
                let b = chunk[0] as f32;
                let g = chunk[1] as f32;
                let r = chunk[2] as f32;
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                chunk[0] = (luma * 0.48 + b * 0.24).round().clamp(0.0, 255.0) as u8;
                chunk[1] = (luma * 0.48 + g * 0.24).round().clamp(0.0, 255.0) as u8;
                chunk[2] = (luma * 0.48 + r * 0.24).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let (dot_r, dot_g, dot_b) = state_badge_rgb(state);
    let cx = 24.5_f32;
    let cy = 24.5_f32;
    let outer_r = 6.6_f32;
    let inner_r = 4.9_f32;

    for y in 0..TRAY_ICON_DIM {
        for x in 0..TRAY_ICON_DIM {
            let dx = (x as f32 + 0.5) - cx;
            let dy = (y as f32 + 0.5) - cy;
            let dist = dx.hypot(dy);
            let dst = &mut px[(y * TRAY_ICON_DIM + x) * 4..(y * TRAY_ICON_DIM + x + 1) * 4];

            if dist < outer_r + 0.6 {
                let ring_alpha = (outer_r + 0.5 - dist).clamp(0.0, 1.0);
                blend_straight_pixel(dst, 14, 16, 22, ring_alpha);
            }
            if dist < inner_r + 0.6 {
                let dot_alpha = (inner_r + 0.5 - dist).clamp(0.0, 1.0);
                // Subtle top-left specular lift for crisp legibility at 16px-32px taskbar DPI
                let spec = ((-dx - dy) / (inner_r * 2.2)).clamp(0.0, 0.28);
                let sr = (dot_r as f32 + (255.0 - dot_r as f32) * spec).round() as u8;
                let sg = (dot_g as f32 + (255.0 - dot_g as f32) * spec).round() as u8;
                let sb = (dot_b as f32 + (255.0 - dot_b as f32) * spec).round() as u8;
                blend_straight_pixel(dst, sr, sg, sb, dot_alpha);
            }
        }
    }

    // Premultiply RGB by alpha for clean Win32 32-bpp ARGB taskbar compositing.
    for chunk in px.as_chunks_mut::<4>().0 {
        let a = chunk[3] as u16;
        if a < 255 {
            chunk[0] = ((chunk[0] as u16 * a + 127) / 255) as u8;
            chunk[1] = ((chunk[1] as u16 * a + 127) / 255) as u8;
            chunk[2] = ((chunk[2] as u16 * a + 127) / 255) as u8;
        }
    }
    px
}

#[cfg(any(target_os = "windows", test))]
pub(crate) fn build_icon_and_mask_32(bgra: &[u8; TRAY_ICON_BYTES]) -> [u8; 128] {
    let mut mask = [0u8; 128];
    for y in 0..TRAY_ICON_DIM {
        for x in 0..TRAY_ICON_DIM {
            let alpha = bgra[(y * TRAY_ICON_DIM + x) * 4 + 3];
            if alpha == 0 {
                mask[y * 4 + (x / 8)] |= 0x80 >> (x & 7);
            }
        }
    }
    mask
}

#[cfg(target_os = "windows")]
pub(crate) mod win_tray_inner {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    type Hwnd = *mut c_void;
    type Hinstance = *mut c_void;
    type Hicon = *mut c_void;
    type Hmenu = *mut c_void;
    type Hbrush = *mut c_void;
    type Hcursor = *mut c_void;
    type Hbitmap = *mut c_void;
    type Hdc = *mut c_void;
    type Lresult = isize;
    type Wparam = usize;
    type Lparam = isize;
    type Bool = i32;

    const WM_DESTROY: u32 = 0x0002;
    const WM_COMMAND: u32 = 0x0111;
    const WM_RBUTTONUP: u32 = 0x0205;
    const WM_LBUTTONDBLCLK: u32 = 0x0203;
    const WM_USER_TRAY: u32 = 0x0400 + 42;
    const WM_USER_WS_UPDATE: u32 = 0x0400 + 43;
    const WM_USER_BALLOON: u32 = 0x0400 + 44;

    const NIM_ADD: u32 = 0x0000_0000;
    const NIM_MODIFY: u32 = 0x0000_0001;
    const NIM_DELETE: u32 = 0x0000_0002;
    const NIF_MESSAGE: u32 = 0x0000_0001;
    const NIF_ICON: u32 = 0x0000_0002;
    const NIF_TIP: u32 = 0x0000_0004;
    const NIF_INFO: u32 = 0x0000_0010;
    const NIIF_INFO: u32 = 0x0000_0001;
    const NIIF_WARNING: u32 = 0x0000_0002;

    const MF_STRING: u32 = 0x0000_0000;
    const MF_GRAYED: u32 = 0x0000_0001;
    const MF_DISABLED: u32 = 0x0000_0002;
    const MF_SEPARATOR: u32 = 0x0000_0800;
    const TPM_RIGHTBUTTON: u32 = 0x0002;

    const CMD_HEADER_STATUS: usize = 999;
    const CMD_OPEN_STUDIO: usize = 1000;
    const CMD_TOGGLE_YIELD: usize = 1002;
    const CMD_RUN_PATROL: usize = 1003;
    const CMD_EXIT: usize = 1099;

    static LAST_YIELD_STATE: AtomicBool = AtomicBool::new(false);
    static TASKBAR_CREATED_MSG: std::sync::atomic::AtomicU32 =
        std::sync::atomic::AtomicU32::new(0);
    static LATEST_STATUS: OnceLock<Mutex<TrayStatusSummary>> = OnceLock::new();
    static LAST_RENDERED_KEY: OnceLock<Mutex<Option<TrayIconRenderKey>>> = OnceLock::new();
    static PENDING_BALLOON: OnceLock<Mutex<Option<TrayActionFeedback>>> = OnceLock::new();
    static STATE_HICONS: OnceLock<[usize; 4]> = OnceLock::new();

    fn latest_status_cell() -> &'static Mutex<TrayStatusSummary> {
        LATEST_STATUS.get_or_init(|| Mutex::new(TrayStatusSummary::default()))
    }

    fn last_rendered_key_cell() -> &'static Mutex<Option<TrayIconRenderKey>> {
        LAST_RENDERED_KEY.get_or_init(|| Mutex::new(None))
    }

    fn pending_balloon_cell() -> &'static Mutex<Option<TrayActionFeedback>> {
        PENDING_BALLOON.get_or_init(|| Mutex::new(None))
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        w_param: Wparam,
        l_param: Lparam,
        time: u32,
        pt: Point,
        l_private: u32,
    }

    #[repr(C)]
    struct WndClassW {
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam) -> Lresult,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hinstance,
        h_icon: Hicon,
        h_cursor: Hcursor,
        hbr_background: Hbrush,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
    }

    #[repr(C)]
    struct NotifyIconDataW {
        cb_size: u32,
        h_wnd: Hwnd,
        u_id: u32,
        u_flags: u32,
        u_callback_message: u32,
        h_icon: Hicon,
        sz_tip: [u16; 128],
        dw_state: u32,
        dw_state_mask: u32,
        sz_info: [u16; 256],
        u_timeout_or_version: u32,
        sz_info_title: [u16; 64],
        dw_info_flags: u32,
        guid_item: [u8; 16],
        h_balloon_icon: Hicon,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[repr(C)]
    struct IconInfo {
        f_icon: Bool,
        x_hotspot: u32,
        y_hotspot: u32,
        hbm_mask: Hbitmap,
        hbm_color: Hbitmap,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hinstance;
        fn CreateMutexW(attrs: *const c_void, initial_owner: i32, name: *const u16) -> isize;
        fn GetLastError() -> u32;
        fn CloseHandle(h: isize) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateDIBSection(
            hdc: Hdc,
            pbmi: *const BitmapInfo,
            usage: u32,
            ppv_bits: *mut *mut c_void,
            h_section: *mut c_void,
            offset: u32,
        ) -> Hbitmap;
        fn CreateBitmap(
            n_width: i32,
            n_height: i32,
            n_planes: u32,
            n_bit_count: u32,
            lp_bits: *const c_void,
        ) -> Hbitmap;
        fn DeleteObject(ho: *mut c_void) -> Bool;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(lp_wnd_class: *const WndClassW) -> u16;
        fn RegisterWindowMessageW(lp_string: *const u16) -> u32;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: Hwnd,
            h_menu: Hmenu,
            h_instance: Hinstance,
            lp_param: *mut c_void,
        ) -> Hwnd;
        fn DefWindowProcW(hwnd: Hwnd, msg: u32, w: Wparam, l: Lparam) -> Lresult;
        fn GetMessageW(lp_msg: *mut Msg, hwnd: Hwnd, min: u32, max: u32) -> Bool;
        fn TranslateMessage(lp_msg: *const Msg) -> Bool;
        fn DispatchMessageW(lp_msg: *const Msg) -> Lresult;
        fn PostQuitMessage(n_exit_code: i32);
        fn PostMessageW(hwnd: Hwnd, msg: u32, w: Wparam, l: Lparam) -> Bool;
        fn LoadIconW(h_inst: Hinstance, lp_icon_name: *const u16) -> Hicon;
        fn CreateIconIndirect(piconinfo: *const IconInfo) -> Hicon;
        fn CreatePopupMenu() -> Hmenu;
        fn AppendMenuW(
            h_menu: Hmenu,
            u_flags: u32,
            u_id_new_item: usize,
            lp_new_item: *const u16,
        ) -> Bool;
        fn TrackPopupMenu(
            h_menu: Hmenu,
            u_flags: u32,
            x: i32,
            y: i32,
            n_reserved: i32,
            hwnd: Hwnd,
            prc_rect: *const c_void,
        ) -> Bool;
        fn DestroyMenu(h_menu: Hmenu) -> Bool;
        fn GetCursorPos(lp_point: *mut Point) -> Bool;
        fn SetForegroundWindow(hwnd: Hwnd) -> Bool;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn Shell_NotifyIconW(dw_message: u32, lp_data: *const NotifyIconDataW) -> Bool;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn fill_wide_fixed<const N: usize>(buf: &mut [u16; N], text: &str) {
        buf.fill(0);
        let cap = N.saturating_sub(1);
        for (slot, ch) in buf.iter_mut().take(cap).zip(text.encode_utf16()) {
            *slot = ch;
        }
    }

    fn fill_tip(buf: &mut [u16; 128], text: &str) {
        fill_wide_fixed(buf, text);
    }

    fn load_embedded_or_default_icon() -> Hicon {
        unsafe {
            let h_inst = GetModuleHandleW(std::ptr::null());
            let embedded = LoadIconW(h_inst, std::ptr::without_provenance::<u16>(1));
            if !embedded.is_null() {
                embedded
            } else {
                LoadIconW(
                    std::ptr::null_mut(),
                    std::ptr::without_provenance::<u16>(32512),
                )
            }
        }
    }

    fn create_argb32_state_hicon(state: TrayVisualState) -> Hicon {
        let pixels = synthesize_tray_icon_bgra32(state);
        let mask = build_icon_and_mask_32(&pixels);
        let bmi = BitmapInfo {
            bmi_header: BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: TRAY_ICON_DIM as i32,
                // Negative height defines a top-down 32-bpp DIB section.
                bi_height: -(TRAY_ICON_DIM as i32),
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: 0, // BI_RGB
                bi_size_image: TRAY_ICON_BYTES as u32,
                bi_x_pels_per_meter: 0,
                bi_y_pels_per_meter: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            },
            bmi_colors: [0],
        };
        unsafe {
            let mut bits_ptr: *mut c_void = std::ptr::null_mut();
            let hbm_color = CreateDIBSection(
                std::ptr::null_mut(),
                &bmi,
                0,
                &mut bits_ptr,
                std::ptr::null_mut(),
                0,
            );
            if hbm_color.is_null() || bits_ptr.is_null() {
                if !hbm_color.is_null() {
                    let _ = DeleteObject(hbm_color);
                }
                return load_embedded_or_default_icon();
            }
            std::ptr::copy_nonoverlapping(pixels.as_ptr(), bits_ptr.cast::<u8>(), TRAY_ICON_BYTES);
            let hbm_mask = CreateBitmap(
                TRAY_ICON_DIM as i32,
                TRAY_ICON_DIM as i32,
                1,
                1,
                mask.as_ptr().cast::<c_void>(),
            );
            if hbm_mask.is_null() {
                let _ = DeleteObject(hbm_color);
                return load_embedded_or_default_icon();
            }
            let ii = IconInfo {
                f_icon: 1,
                x_hotspot: 0,
                y_hotspot: 0,
                hbm_mask,
                hbm_color,
            };
            let hicon = CreateIconIndirect(&ii);
            let _ = DeleteObject(hbm_color);
            let _ = DeleteObject(hbm_mask);
            if hicon.is_null() {
                load_embedded_or_default_icon()
            } else {
                hicon
            }
        }
    }

    pub(crate) fn cached_state_hicon(state: TrayVisualState) -> Hicon {
        let icons = STATE_HICONS.get_or_init(|| {
            [
                create_argb32_state_hicon(TrayVisualState::Online) as usize,
                create_argb32_state_hicon(TrayVisualState::Yielded) as usize,
                create_argb32_state_hicon(TrayVisualState::Alert) as usize,
                create_argb32_state_hicon(TrayVisualState::Offline) as usize,
            ]
        });
        icons[state as usize] as Hicon
    }

    fn make_nid(hwnd: Hwnd, key: &TrayIconRenderKey) -> NotifyIconDataW {
        let mut nid = NotifyIconDataW {
            cb_size: std::mem::size_of::<NotifyIconDataW>() as u32,
            h_wnd: hwnd,
            u_id: 1,
            u_flags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
            u_callback_message: WM_USER_TRAY,
            h_icon: cached_state_hicon(key.visual_state()),
            sz_tip: [0u16; 128],
            dw_state: 0,
            dw_state_mask: 0,
            sz_info: [0u16; 256],
            u_timeout_or_version: 0,
            sz_info_title: [0u16; 64],
            dw_info_flags: 0,
            guid_item: [0u8; 16],
            h_balloon_icon: std::ptr::null_mut(),
        };
        fill_tip(&mut nid.sz_tip, &key.tooltip);
        nid
    }

    fn apply_cached_tray_icon(hwnd: Hwnd) {
        let status = latest_status_cell()
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        LAST_YIELD_STATE.store(status.yield_enabled, Ordering::Relaxed);
        let next_key = status.render_key();
        if let Ok(mut prev_guard) = last_rendered_key_cell().lock() {
            if prev_guard.as_ref() == Some(&next_key) {
                return;
            }
            *prev_guard = Some(next_key.clone());
        }
        let nid = make_nid(hwnd, &next_key);
        unsafe {
            Shell_NotifyIconW(NIM_MODIFY, &nid);
        }
    }

    fn show_tray_balloon(hwnd: Hwnd, title: &str, info: &str, is_ok: bool) {
        let key = latest_status_cell()
            .lock()
            .map(|g| g.render_key())
            .unwrap_or_else(|_| TrayIconRenderKey {
                tooltip: "RustMesh".to_string(),
                ..Default::default()
            });
        let mut nid = make_nid(hwnd, &key);
        nid.u_flags = NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_INFO;
        fill_wide_fixed(&mut nid.sz_info_title, title);
        fill_wide_fixed(&mut nid.sz_info, info);
        nid.dw_info_flags = if is_ok { NIIF_INFO } else { NIIF_WARNING };
        nid.u_timeout_or_version = 4_000;
        unsafe {
            Shell_NotifyIconW(NIM_MODIFY, &nid);
        }
    }

    fn dispatch_balloon_async(hwnd_raw: usize, feedback: TrayActionFeedback) {
        if let Ok(mut slot) = pending_balloon_cell().lock() {
            *slot = Some(feedback);
        }
        unsafe {
            PostMessageW(hwnd_raw as Hwnd, WM_USER_BALLOON, 0, 0);
        }
    }

    fn launch_studio(hwnd: Hwnd) {
        if let Err(error) = open_studio() {
            show_tray_balloon(hwnd, "RustMesh Studio could not open", &error, false);
        }
    }

    fn spawn_ws_push_listener(hwnd_raw: usize) {
        std::thread::spawn(move || {
            let mut backoff_ms = 1_000u64;
            let mut attempt_idx = 0u64;
            loop {
                if let Some(mut stream) = open_tray_ws_stream() {
                    backoff_ms = 1_000;
                    attempt_idx = 0;
                    let mut consecutive_read_timeouts = 0u32;
                    loop {
                        match read_ws_server_frame(&mut stream) {
                            Some(WsServerFrame::Text(txt)) => {
                                consecutive_read_timeouts = 0;
                                if let Some(summary) = parse_ws_tray_snapshot(&txt) {
                                    let mut changed = true;
                                    if let Ok(mut g) = latest_status_cell().lock() {
                                        changed = g.render_key() != summary.render_key();
                                        *g = summary;
                                    }
                                    if changed {
                                        unsafe {
                                            PostMessageW(hwnd_raw as Hwnd, WM_USER_WS_UPDATE, 0, 0);
                                        }
                                    }
                                }
                            }
                            Some(WsServerFrame::Ping(p)) => {
                                consecutive_read_timeouts = 0;
                                if !write_masked_ws_frame(&mut stream, 0xA, &p) {
                                    break;
                                }
                            }
                            Some(WsServerFrame::Other) => {
                                consecutive_read_timeouts = 0;
                            }
                            Some(WsServerFrame::Close) => break,
                            None => {
                                consecutive_read_timeouts =
                                    consecutive_read_timeouts.saturating_add(1);
                                if consecutive_read_timeouts > 2
                                    || !write_masked_ws_frame(&mut stream, 0x9, &[])
                                {
                                    break;
                                }
                            }
                        }
                    }
                }
                let mut changed = true;
                if let Ok(mut g) = latest_status_cell().lock() {
                    let offline = TrayStatusSummary::default();
                    changed = g.render_key() != offline.render_key();
                    *g = offline;
                }
                if changed {
                    unsafe {
                        PostMessageW(hwnd_raw as Hwnd, WM_USER_WS_UPDATE, 0, 0);
                    }
                }
                attempt_idx = attempt_idx.wrapping_add(1);
                let jitter_ms =
                    ((std::process::id() as u64).wrapping_add(attempt_idx * 137)) % 450;
                std::thread::sleep(Duration::from_millis(backoff_ms.saturating_add(jitter_ms)));
                backoff_ms = (backoff_ms * 2).min(30_000);
            }
        });
    }

    unsafe extern "system" fn wnd_proc(hwnd: Hwnd, msg: u32, w: Wparam, l: Lparam) -> Lresult {
        match msg {
            WM_USER_WS_UPDATE => {
                apply_cached_tray_icon(hwnd);
                0
            }
            WM_USER_BALLOON => {
                let fb_opt = pending_balloon_cell()
                    .lock()
                    .ok()
                    .and_then(|mut g| g.take());
                if let Some(fb) = fb_opt {
                    show_tray_balloon(hwnd, &fb.title, &fb.message, fb.ok);
                }
                0
            }
            WM_USER_TRAY => {
                let ev = (l as u32) & 0xFFFF;
                if ev == WM_LBUTTONDBLCLK {
                    launch_studio(hwnd);
                } else if ev == WM_RBUTTONUP {
                    let hmenu = CreatePopupMenu();
                    if !hmenu.is_null() {
                        let status = latest_status_cell()
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_default();
                        let yield_on = status.yield_enabled;
                        LAST_YIELD_STATE.store(yield_on, Ordering::Relaxed);
                        let action_flags = if status.online {
                            MF_STRING
                        } else {
                            MF_STRING | MF_GRAYED
                        };
                        let s_header = to_wide(&status.format_menu_header());
                        let s_studio = to_wide("Open RustMesh Studio (Desktop App)");
                        let s_yield = to_wide(if yield_on {
                            "Resume Local GPU (Exit Yield Mode)"
                        } else {
                            "Yield Local GPU (ML Training Protection)"
                        });
                        let s_patrol = to_wide("Run Fleet Health Patrol Now");
                        let s_exit = to_wide("Exit Tray Companion (Hub Stays Running)");
                        AppendMenuW(
                            hmenu,
                            MF_STRING | MF_GRAYED | MF_DISABLED,
                            CMD_HEADER_STATUS,
                            s_header.as_ptr(),
                        );
                        AppendMenuW(hmenu, MF_SEPARATOR, 0, std::ptr::null());
                        AppendMenuW(hmenu, MF_STRING, CMD_OPEN_STUDIO, s_studio.as_ptr());
                        AppendMenuW(hmenu, action_flags, CMD_TOGGLE_YIELD, s_yield.as_ptr());
                        AppendMenuW(hmenu, action_flags, CMD_RUN_PATROL, s_patrol.as_ptr());
                        AppendMenuW(hmenu, MF_SEPARATOR, 0, std::ptr::null());
                        AppendMenuW(hmenu, MF_STRING, CMD_EXIT, s_exit.as_ptr());
                        let mut pt = Point { x: 0, y: 0 };
                        GetCursorPos(&mut pt);
                        SetForegroundWindow(hwnd);
                        TrackPopupMenu(
                            hmenu,
                            TPM_RIGHTBUTTON,
                            pt.x,
                            pt.y,
                            0,
                            hwnd,
                            std::ptr::null(),
                        );
                        PostMessageW(hwnd, 0, 0, 0);
                        DestroyMenu(hmenu);
                    }
                }
                0
            }
            WM_COMMAND => {
                match w & 0xFFFF {
                    CMD_OPEN_STUDIO => {
                        launch_studio(hwnd);
                    }
                    CMD_TOGGLE_YIELD => {
                        let cur = LAST_YIELD_STATE.load(Ordering::Relaxed);
                        let hwnd_raw = hwnd as usize;
                        std::thread::spawn(move || {
                            let fb = toggle_yield_local_gpu(cur);
                            dispatch_balloon_async(hwnd_raw, fb);
                        });
                    }
                    CMD_RUN_PATROL => {
                        let hwnd_raw = hwnd as usize;
                        std::thread::spawn(move || {
                            let fb = trigger_patrol_now();
                            dispatch_balloon_async(hwnd_raw, fb);
                        });
                    }
                    CMD_EXIT => {
                        let nid = make_nid(hwnd, &TrayIconRenderKey::default());
                        Shell_NotifyIconW(NIM_DELETE, &nid);
                        PostQuitMessage(0);
                    }
                    _ => {}
                }
                0
            }
            WM_DESTROY => {
                let nid = make_nid(hwnd, &TrayIconRenderKey::default());
                Shell_NotifyIconW(NIM_DELETE, &nid);
                PostQuitMessage(0);
                0
            }
            _ => {
                let tb_msg = TASKBAR_CREATED_MSG.load(Ordering::Relaxed);
                if tb_msg != 0 && msg == tb_msg {
                    let status = latest_status_cell()
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_default();
                    let key = status.render_key();
                    if let Ok(mut prev_guard) = last_rendered_key_cell().lock() {
                        *prev_guard = Some(key.clone());
                    }
                    let nid = make_nid(hwnd, &key);
                    Shell_NotifyIconW(NIM_ADD, &nid);
                    return 0;
                }
                DefWindowProcW(hwnd, msg, w, l)
            }
        }
    }

    pub fn run_tray_loop() {
        const ERROR_ALREADY_EXISTS: u32 = 183;
        let mutex_name = to_wide("Local\\RustMeshTrayCompanionSingleton");
        let mutex_handle = unsafe { CreateMutexW(std::ptr::null(), 1, mutex_name.as_ptr()) };
        if mutex_handle == 0 {
            return;
        }
        if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            unsafe {
                let _ = CloseHandle(mutex_handle);
            }
            return;
        }
        let tb_name = to_wide("TaskbarCreated");
        let tb_id = unsafe { RegisterWindowMessageW(tb_name.as_ptr()) };
        TASKBAR_CREATED_MSG.store(tb_id, Ordering::Relaxed);

        let class_name = to_wide("RustMeshTrayCompanionClass");
        let title = to_wide("RustMesh Tray");
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            let wc = WndClassW {
                style: 0,
                lpfn_wnd_proc: wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: hinst,
                h_icon: std::ptr::null_mut(),
                h_cursor: std::ptr::null_mut(),
                hbr_background: std::ptr::null_mut(),
                lpsz_menu_name: std::ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
            };
            RegisterClassW(&wc);
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                title.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            );
            if hwnd.is_null() {
                return;
            }
            let init = TrayStatusSummary::default();
            LAST_YIELD_STATE.store(init.yield_enabled, Ordering::Relaxed);
            let init_key = init.render_key();
            if let Ok(mut prev_guard) = last_rendered_key_cell().lock() {
                *prev_guard = Some(init_key.clone());
            }
            let nid = make_nid(hwnd, &init_key);
            Shell_NotifyIconW(NIM_ADD, &nid);
            spawn_ws_push_listener(hwnd as usize);
            let mut msg = std::mem::zeroed::<Msg>();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
}
