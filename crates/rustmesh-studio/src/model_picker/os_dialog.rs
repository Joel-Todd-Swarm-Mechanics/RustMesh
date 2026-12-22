//! Zero-C-dependency cross-platform Native OS File & Folder Dialogs plus dynamic OS volume &
//! model-root discovery for Windows (`comdlg32` / `shell32`), macOS (`osascript` Finder), and
//! Linux (`zenity` / `kdialog` / `yad` / `qarma`).
//!
//! Runs strictly on a background OS thread and notifies `egui::Context::request_repaint()` on
//! completion so the 60 FPS Studio render loop never blocks while a native dialog is open.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsDialogMode {
    ModelFile,
    AnyFile,
    Folder,
}

pub type OsDialogReceiver = Receiver<Result<Option<PathBuf>, String>>;

/// Spawns a non-blocking native OS file or folder dialog on a background thread.
pub fn spawn_native_os_dialog(
    mode: OsDialogMode,
    title: String,
    initial_dir: Option<PathBuf>,
    ctx: egui::Context,
) -> OsDialogReceiver {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let start_dir = initial_dir
            .filter(|p| p.exists())
            .map(|p| {
                if p.is_file() {
                    p.parent().map(Path::to_path_buf).unwrap_or(p)
                } else {
                    p
                }
            })
            .or_else(detect_user_home_dir);
        let res = run_blocking_os_dialog(mode, &title, start_dir.as_deref());
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    rx
}

/// Opens a directory in the host operating system's native file manager
/// (`explorer` on Windows, `open` on macOS, `xdg-open` on Linux).
pub fn open_folder_in_os_shell(dir: &Path) -> Result<(), String> {
    let target = if dir.is_file() {
        dir.parent().unwrap_or(dir)
    } else {
        dir
    };
    if !target.exists() {
        return Err(format!("Folder '{}' does not exist.", target.display()));
    }
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer.exe")
            .arg(target)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("Failed to launch Explorer: {e}"))
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("/usr/bin/open")
            .arg(target)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("Failed to launch Finder: {e}"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open")
            .arg(target)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("Failed to launch xdg-open: {e}"))
    }
}

pub fn detect_user_home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

/// Dynamically discovers existing local model directories, user folders, and mounted OS drives/volumes
/// across Windows, Linux, and macOS with zero hardcoded usernames or drive letters.
pub fn discover_dynamic_os_roots(
    hub_shard_dir: Option<&str>,
    extra_dirs: &[String],
) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    let mut push_unique = |label: String, path: PathBuf| {
        if !path.is_dir() {
            return;
        }
        let canon = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        let norm = if cfg!(target_os = "windows") {
            canon.to_string_lossy().to_ascii_lowercase()
        } else {
            canon.to_string_lossy().into_owned()
        };
        if seen.insert(norm) {
            out.push((label, path));
        }
    };

    if let Some(sd) = hub_shard_dir.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique("Hub Models".to_string(), PathBuf::from(sd));
    }
    for env_key in ["RUSTMESH_SHARD_DIR", "RUSTMESH_MODEL_CACHE"] {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                push_unique("Env Models".to_string(), PathBuf::from(trimmed));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(app_root) = exe.parent().and_then(Path::parent) {
            push_unique("App Models".to_string(), app_root.join("models"));
        }
    }

    // Check well-known cross-OS model caches before generic extra_dirs so they get clean names
    // (LM Studio / HuggingFace / Ollama) instead of duplicate generic "models" / "hub" labels.
    if let Some(home) = detect_user_home_dir() {
        push_unique("LM Studio".to_string(), home.join(".lmstudio").join("models"));
        push_unique("LM Studio".to_string(), home.join(".cache").join("lm-studio").join("models"));
        if let Ok(hf) = std::env::var("HF_HOME") {
            push_unique("HuggingFace".to_string(), PathBuf::from(hf.trim()).join("hub"));
        }
        push_unique(
            "HuggingFace".to_string(),
            home.join(".cache").join("huggingface").join("hub"),
        );
        if let Ok(ol) = std::env::var("OLLAMA_MODELS") {
            push_unique("Ollama".to_string(), PathBuf::from(ol.trim()));
        }
        push_unique("Ollama".to_string(), home.join(".ollama").join("models"));
        for d in extra_dirs {
            let trimmed = d.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                let leaf = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Watched Folder");
                push_unique(leaf.to_string(), p);
            }
        }
        push_unique("Downloads".to_string(), home.join("Downloads"));
        push_unique("Home".to_string(), home);
    } else {
        for d in extra_dirs {
            let trimmed = d.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                let leaf = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Watched Folder");
                push_unique(leaf.to_string(), p);
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        for (ch, drive_type) in win32_dialog::list_ready_local_drives() {
            let label = if drive_type == 2 {
                format!("USB {ch}:")
            } else {
                format!("Drive {ch}:")
            };
            push_unique(label, PathBuf::from(format!("{ch}:\\")));
        }
    }
    #[cfg(target_os = "macos")]
    {
        push_unique("Root /".to_string(), PathBuf::from("/"));
        if let Ok(entries) = std::fs::read_dir("/Volumes") {
            for ent in entries.flatten().take(12) {
                let p = ent.path();
                if p.is_dir() {
                    let name = ent.file_name().to_string_lossy().to_string();
                    push_unique(format!("Vol: {name}"), p);
                }
            }
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        push_unique("Root /".to_string(), PathBuf::from("/"));
        for (lbl, p) in collect_linux_mount_roots(
            &[Path::new("/mnt")],
            &[Path::new("/run/media"), Path::new("/media")],
        ) {
            push_unique(lbl, p);
        }
    }

    out
}

/// Scans 1-level `/mnt/*` and 2-level `/run/media/<user>/<vol>` & `/media/<user>/<vol>` mounts on Linux.
#[cfg(any(not(any(target_os = "windows", target_os = "macos")), test))]
pub(crate) fn collect_linux_mount_roots(
    single_level: &[&Path],
    two_level: &[&Path],
) -> Vec<(String, PathBuf)> {
    let mut found = Vec::new();
    for &mp in single_level {
        if let Ok(entries) = std::fs::read_dir(mp) {
            for ent in entries.flatten().take(12) {
                let p = ent.path();
                let name = ent.file_name().to_string_lossy().to_string();
                if !name.starts_with('.') && p.is_dir() {
                    found.push((format!("Mount: {name}"), p));
                }
            }
        }
    }
    for &mp in two_level {
        if let Ok(entries) = std::fs::read_dir(mp) {
            for ent in entries.flatten().take(12) {
                let p1 = ent.path();
                let name1 = ent.file_name().to_string_lossy().to_string();
                if name1.starts_with('.') || !p1.is_dir() {
                    continue;
                }
                let mut pushed_child = false;
                if let Ok(sub_entries) = std::fs::read_dir(&p1) {
                    for sub in sub_entries.flatten().take(16) {
                        let p2 = sub.path();
                        let name2 = sub.file_name().to_string_lossy().to_string();
                        if !name2.starts_with('.') && p2.is_dir() {
                            found.push((format!("Mount: {name2}"), p2));
                            pushed_child = true;
                        }
                    }
                }
                if !pushed_child {
                    found.push((format!("Mount: {name1}"), p1));
                }
            }
        }
    }
    found
}

// ============================================================================
// WINDOWS NATIVE DIALOGS (`comdlg32.dll` GetOpenFileNameW + `shell32.dll` SHBrowseForFolderW)
// ============================================================================
#[cfg(target_os = "windows")]
mod win32_dialog {
    use super::*;
    use core::ffi::c_void;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    #[repr(C)]
    pub(crate) struct OpenFileNameW {
        pub l_struct_size: u32,
        pub hwnd_owner: isize,
        pub h_instance: isize,
        pub lpstr_filter: *const u16,
        pub lpstr_custom_filter: *mut u16,
        pub n_max_cust_filter: u32,
        pub n_filter_index: u32,
        pub lpstr_file: *mut u16,
        pub n_max_file: u32,
        pub lpstr_file_title: *mut u16,
        pub n_max_file_title: u32,
        pub lpstr_initial_dir: *const u16,
        pub lpstr_title: *const u16,
        pub flags: u32,
        pub n_file_offset: u16,
        pub n_file_extension: u16,
        pub lpstr_def_ext: *const u16,
        pub l_cust_data: isize,
        pub lpfn_hook: isize,
        pub lp_template_name: *const u16,
        pub pv_reserved: *mut c_void,
        pub dw_reserved: u32,
        pub flags_ex: u32,
    }

    #[repr(C)]
    pub(crate) struct BrowseInfoW {
        pub hwnd_owner: isize,
        pub pidl_root: *const c_void,
        pub psz_display_name: *mut u16,
        pub lpsz_title: *const u16,
        pub ul_flags: u32,
        pub lpfn: Option<unsafe extern "system" fn(isize, u32, isize, isize) -> i32>,
        pub l_param: isize,
        pub i_image: i32,
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> i32;
        fn CommDlgExtendedError() -> u32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(lpbi: *mut BrowseInfoW) -> *mut c_void;
        fn SHGetPathFromIDListW(pidl: *const c_void, psz_path: *mut u16) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(pv_reserved: *mut c_void, dw_coinit: u32) -> i32;
        fn CoUninitialize();
        fn CoTaskMemFree(pv: *mut c_void);
    }

    #[link(name = "user32")]
    extern "system" {
        fn SendMessageW(hwnd: isize, msg: u32, wparam: usize, lparam: isize) -> isize;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalDrives() -> u32;
        fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
    }

    /// Enumerates mounted local drives (`DRIVE_REMOVABLE=2`, `DRIVE_FIXED=3`, `DRIVE_RAMDISK=6`)
    /// via Win32 bitmask without touching `DRIVE_REMOTE` (disconnected SMB shares) or `DRIVE_CDROM`.
    pub(crate) fn list_ready_local_drives() -> Vec<(char, u32)> {
        const DRIVE_REMOVABLE: u32 = 2;
        const DRIVE_FIXED: u32 = 3;
        const DRIVE_RAMDISK: u32 = 6;
        let mask = unsafe { GetLogicalDrives() };
        let mut drives = Vec::new();
        for bit in 0u32..26 {
            if (mask & (1u32 << bit)) == 0 {
                continue;
            }
            let ch = (b'A' + bit as u8) as char;
            let root_wide: [u16; 4] = [ch as u16, b':' as u16, b'\\' as u16, 0];
            let dtype = unsafe { GetDriveTypeW(root_wide.as_ptr()) };
            if matches!(dtype, DRIVE_REMOVABLE | DRIVE_FIXED | DRIVE_RAMDISK) {
                drives.push((ch, dtype));
            }
        }
        drives
    }

    const OFN_NOCHANGEDIR: u32 = 0x0000_0008;
    const OFN_PATHMUSTEXIST: u32 = 0x0000_0800;
    const OFN_FILEMUSTEXIST: u32 = 0x0000_1000;
    const OFN_EXPLORER: u32 = 0x0008_0000;

    const BIF_RETURNONLYFSDIRS: u32 = 0x0000_0001;
    const BIF_EDITBOX: u32 = 0x0000_0010;
    const BIF_NEWDIALOGSTYLE: u32 = 0x0000_0040;
    const BFFM_INITIALIZED: u32 = 1;
    const BFFM_SETSELECTIONW: u32 = 0x0400 + 103;
    const COINIT_APARTMENTTHREADED: u32 = 0x2;

    fn to_wide_null(s: &str) -> Vec<u16> {
        std::ffi::OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    unsafe extern "system" fn browse_folder_init_cb(
        hwnd: isize,
        u_msg: u32,
        _l_param: isize,
        lp_data: isize,
    ) -> i32 {
        if u_msg == BFFM_INITIALIZED && lp_data != 0 {
            let _ = unsafe { SendMessageW(hwnd, BFFM_SETSELECTIONW, 1, lp_data) };
        }
        0
    }

    pub fn open_win32_dialog(
        mode: OsDialogMode,
        title: &str,
        initial_dir: Option<&Path>,
    ) -> Result<Option<PathBuf>, String> {
        let com_hr = unsafe { CoInitializeEx(core::ptr::null_mut(), COINIT_APARTMENTTHREADED) };
        let should_uninit = com_hr >= 0;
        let result = match mode {
            OsDialogMode::ModelFile | OsDialogMode::AnyFile => {
                open_win32_file(mode == OsDialogMode::ModelFile, title, initial_dir)
            }
            OsDialogMode::Folder => open_win32_folder(title, initial_dir),
        };
        if should_uninit {
            unsafe { CoUninitialize() };
        }
        result
    }

    fn open_win32_file(
        model_filter: bool,
        title: &str,
        initial_dir: Option<&Path>,
    ) -> Result<Option<PathBuf>, String> {
        let filter_raw = if model_filter {
            "Local LLM Models (*.gguf;*.ftw;*.safetensors;*.strata;*.exl2;*.exl3;*.bin)\0*.gguf;*.ftw;*.safetensors;*.strata;*.exl2;*.exl3;*.bin\0GGUF Weights (*.gguf)\0*.gguf\0All Files (*.*)\0*.*\0\0"
        } else {
            "All Files (*.*)\0*.*\0\0"
        };
        let filter_w: Vec<u16> = filter_raw.encode_utf16().collect();
        let title_w = to_wide_null(title);
        let init_w = initial_dir.map(|p| to_wide_null(&p.to_string_lossy()));
        let mut file_buf = vec![0u16; 4096];

        let mut ofn = OpenFileNameW {
            l_struct_size: core::mem::size_of::<OpenFileNameW>() as u32,
            hwnd_owner: 0,
            h_instance: 0,
            lpstr_filter: filter_w.as_ptr(),
            lpstr_custom_filter: core::ptr::null_mut(),
            n_max_cust_filter: 0,
            n_filter_index: 1,
            lpstr_file: file_buf.as_mut_ptr(),
            n_max_file: file_buf.len() as u32,
            lpstr_file_title: core::ptr::null_mut(),
            n_max_file_title: 0,
            lpstr_initial_dir: init_w.as_ref().map_or(core::ptr::null(), |v| v.as_ptr()),
            lpstr_title: title_w.as_ptr(),
            flags: OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
            n_file_offset: 0,
            n_file_extension: 0,
            lpstr_def_ext: core::ptr::null(),
            l_cust_data: 0,
            lpfn_hook: 0,
            lp_template_name: core::ptr::null(),
            pv_reserved: core::ptr::null_mut(),
            dw_reserved: 0,
            flags_ex: 0,
        };

        let ok = unsafe { GetOpenFileNameW(&mut ofn) };
        if ok != 0 {
            let len = file_buf
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(file_buf.len());
            let os_str = std::ffi::OsString::from_wide(&file_buf[..len]);
            Ok(Some(PathBuf::from(os_str)))
        } else {
            let err = unsafe { CommDlgExtendedError() };
            if err == 0 {
                Ok(None)
            } else {
                Err(format!("Windows file dialog error (0x{err:04x})"))
            }
        }
    }

    fn open_win32_folder(
        title: &str,
        initial_dir: Option<&Path>,
    ) -> Result<Option<PathBuf>, String> {
        let title_w = to_wide_null(title);
        let init_w = initial_dir.map(|p| to_wide_null(&p.to_string_lossy()));
        let mut disp_buf = vec![0u16; 520];
        let mut bi = BrowseInfoW {
            hwnd_owner: 0,
            pidl_root: core::ptr::null(),
            psz_display_name: disp_buf.as_mut_ptr(),
            lpsz_title: title_w.as_ptr(),
            ul_flags: BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE | BIF_EDITBOX,
            lpfn: Some(browse_folder_init_cb),
            l_param: init_w.as_ref().map_or(0, |v| v.as_ptr() as isize),
            i_image: 0,
        };

        let pidl = unsafe { SHBrowseForFolderW(&mut bi) };
        if pidl.is_null() {
            return Ok(None);
        }
        let mut path_buf = vec![0u16; 4096];
        let ok = unsafe { SHGetPathFromIDListW(pidl, path_buf.as_mut_ptr()) };
        unsafe { CoTaskMemFree(pidl) };
        if ok != 0 {
            let len = path_buf
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(path_buf.len());
            let os_str = std::ffi::OsString::from_wide(&path_buf[..len]);
            Ok(Some(PathBuf::from(os_str)))
        } else {
            Err("Selected folder could not be resolved to a filesystem path.".to_string())
        }
    }
}

#[cfg(target_os = "windows")]
fn run_blocking_os_dialog(
    mode: OsDialogMode,
    title: &str,
    initial_dir: Option<&Path>,
) -> Result<Option<PathBuf>, String> {
    win32_dialog::open_win32_dialog(mode, title, initial_dir)
}

#[cfg(target_os = "macos")]
pub(crate) fn build_macos_applescript(
    mode: OsDialogMode,
    title: &str,
    initial_dir: Option<&Path>,
) -> String {
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let prompt = esc(title);
    let loc_clause = initial_dir
        .map(|d| format!(" default location (POSIX file \"{}\")", esc(&d.to_string_lossy())))
        .unwrap_or_default();
    match mode {
        OsDialogMode::Folder => {
            format!("POSIX path of (choose folder with prompt \"{prompt}\"{loc_clause})")
        }
        OsDialogMode::ModelFile | OsDialogMode::AnyFile => {
            format!("POSIX path of (choose file with prompt \"{prompt}\"{loc_clause})")
        }
    }
}

#[cfg(target_os = "macos")]
fn run_blocking_os_dialog(
    mode: OsDialogMode,
    title: &str,
    initial_dir: Option<&Path>,
) -> Result<Option<PathBuf>, String> {
    let script = build_macos_applescript(mode, title, initial_dir);
    let out = std::process::Command::new("/usr/bin/osascript")
        .arg("-e")
        .arg(&script)
        .output()
        .map_err(|e| format!("Failed to invoke macOS osascript dialog: {e}"))?;
    if out.status.success() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() {
            Ok(None)
        } else {
            Ok(Some(PathBuf::from(s)))
        }
    } else {
        let err = String::from_utf8_lossy(&out.stderr);
        if err.contains("-128") || err.to_ascii_lowercase().contains("canceled") {
            Ok(None)
        } else {
            Err(format!("macOS dialog error: {}", err.trim()))
        }
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn run_blocking_os_dialog(
    mode: OsDialogMode,
    title: &str,
    initial_dir: Option<&Path>,
) -> Result<Option<PathBuf>, String> {
    let init_slash = initial_dir
        .map(|d| {
            let mut s = d.to_string_lossy().to_string();
            if !s.ends_with('/') {
                s.push('/');
            }
            s
        })
        .unwrap_or_default();

    for tool in ["zenity", "qarma", "yad", "kdialog"] {
        let exists = std::process::Command::new("sh")
            .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !exists {
            continue;
        }
        let mut cmd = std::process::Command::new(tool);
        if tool == "kdialog" {
            cmd.args(["--title", title]);
            match mode {
                OsDialogMode::Folder => {
                    cmd.arg("--getexistingdirectory");
                    if !init_slash.is_empty() {
                        cmd.arg(&init_slash);
                    }
                }
                OsDialogMode::ModelFile => {
                    cmd.arg("--getopenfilename");
                    cmd.arg(if init_slash.is_empty() { "." } else { &init_slash });
                    cmd.arg("*.gguf *.ftw *.safetensors *.strata *.exl2 *.exl3 *.bin");
                }
                OsDialogMode::AnyFile => {
                    cmd.arg("--getopenfilename");
                    cmd.arg(if init_slash.is_empty() { "." } else { &init_slash });
                }
            }
        } else {
            if tool == "yad" {
                cmd.arg("--file");
            } else {
                cmd.arg("--file-selection");
            }
            cmd.arg(format!("--title={title}"));
            if !init_slash.is_empty() {
                cmd.arg(format!("--filename={init_slash}"));
            }
            if mode == OsDialogMode::Folder {
                cmd.arg("--directory");
            } else if mode == OsDialogMode::ModelFile && tool != "yad" {
                cmd.arg("--file-filter=LLM Models | *.gguf *.ftw *.safetensors *.strata *.exl2 *.exl3 *.bin");
                cmd.arg("--file-filter=All Files | *");
            }
        }
        let out = cmd
            .output()
            .map_err(|e| format!("Failed to run Linux file dialog ({tool}): {e}"))?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return if s.is_empty() {
                Ok(None)
            } else {
                Ok(Some(PathBuf::from(s)))
            };
        }
        // Exit code 1 = cancelled in zenity / kdialog / yad / qarma
        if out.status.code() == Some(1) {
            return Ok(None);
        }
    }
    Err("No external Linux desktop portal dialog (zenity/kdialog/yad/qarma) installed; use the built-in Studio Folder & Model Browser.".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_os_roots_discovers_valid_directories_without_hardcoding() {
        let tmp = std::env::temp_dir();
        let tmp_str = tmp.to_string_lossy().to_string();
        let roots = discover_dynamic_os_roots(Some(&tmp_str), std::slice::from_ref(&tmp_str));
        assert!(!roots.is_empty(), "Must discover at least temp/root/drive directories");
        assert!(roots.iter().all(|(_, p)| p.is_dir()));
        assert_eq!(
            roots.iter().filter(|(_, p)| p == &tmp).count(),
            1,
            "Duplicate paths must be deduplicated"
        );
    }

    #[test]
    fn linux_two_level_media_scanner_discovers_user_usb_volumes() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_linux_mount_scan_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let run_media = tmp.join("run_media");
        let media = tmp.join("media");
        let mnt = tmp.join("mnt");
        let usb_vol = run_media.join("operator").join("RUSTMESH_USB");
        let direct_vol = media.join("nvme_scratch");
        let mnt_vol = mnt.join("nas_share");
        std::fs::create_dir_all(&usb_vol).unwrap();
        std::fs::create_dir_all(&direct_vol).unwrap();
        std::fs::create_dir_all(&mnt_vol).unwrap();

        let mounts = collect_linux_mount_roots(&[mnt.as_path()], &[run_media.as_path(), media.as_path()]);
        assert!(mounts.iter().any(|(lbl, p)| lbl == "Mount: RUSTMESH_USB" && p == &usb_vol));
        assert!(mounts.iter().any(|(lbl, p)| lbl == "Mount: nvme_scratch" && p == &direct_vol));
        assert!(mounts.iter().any(|(lbl, p)| lbl == "Mount: nas_share" && p == &mnt_vol));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn win32_dialog_abi_struct_sizes_match_windows_x64_sdk() {
        if core::mem::size_of::<usize>() == 8 {
            assert_eq!(core::mem::size_of::<win32_dialog::OpenFileNameW>(), 152);
            assert_eq!(core::mem::size_of::<win32_dialog::BrowseInfoW>(), 64);
        }
    }
}
