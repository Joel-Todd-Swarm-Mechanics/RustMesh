//! Zero-dependency Windows PE icon resource embedder for `rustmesh-studio`.
//!
//! On Windows targets, locates `rc.exe` (via PATH or Windows Kits) and embeds
//! `docs/assets/rustmesh-studio.ico` as the application's primary executable icon
//! so File Explorer, Start Menu, and the taskbar display it natively even without
//! a custom `.lnk` shortcut. On non-Windows targets (or if `rc.exe` is absent),
//! this script exits cleanly without failing the build.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../docs/assets/rustmesh-studio.ico");
    println!("cargo:rerun-if-changed=build.rs");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }

    let manifest_dir = match std::env::var("CARGO_MANIFEST_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => return,
    };
    let ico_path = manifest_dir
        .join("..")
        .join("..")
        .join("docs")
        .join("assets")
        .join("rustmesh-studio.ico");
    if !ico_path.is_file() {
        return;
    }
    let out_dir = match std::env::var("OUT_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => return,
    };
    let Some(rc_exe) = find_windows_rc_exe() else {
        return;
    };

    let ico_escaped = ico_path
        .canonicalize()
        .unwrap_or(ico_path)
        .display()
        .to_string()
        .trim_start_matches(r"\\?\")
        .replace('\\', "\\\\");
    let rc_file = out_dir.join("rustmesh-studio.rc");
    let res_file = out_dir.join("rustmesh-studio.res");
    let rc_body = format!("1 ICON \"{ico_escaped}\"\n");
    if std::fs::write(&rc_file, rc_body).is_err() {
        return;
    }

    let status = Command::new(rc_exe)
        .arg("/nologo")
        .arg("/fo")
        .arg(&res_file)
        .arg(&rc_file)
        .status();
    if let Ok(s) = status {
        if s.success() && res_file.is_file() {
            println!("cargo:rustc-link-arg-bin=rustmesh-studio={}", res_file.display());
        }
    }
}

fn find_windows_rc_exe() -> Option<PathBuf> {
    if Command::new("rc.exe")
        .arg("/?")
        .output()
        .is_ok()
    {
        return Some(PathBuf::from("rc.exe"));
    }
    let pf86 = std::env::var("ProgramFiles(x86)").ok().or_else(|| {
        std::env::var("SystemDrive")
            .ok()
            .map(|drv| format!("{drv}\\Program Files (x86)"))
    })?;
    let kits_root = PathBuf::from(pf86).join("Windows Kits").join("10").join("bin");
    let entries = std::fs::read_dir(&kits_root).ok()?;
    let mut versions: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    versions.sort();
    for ver_dir in versions.into_iter().rev() {
        let cand = ver_dir.join("x64").join("rc.exe");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}
