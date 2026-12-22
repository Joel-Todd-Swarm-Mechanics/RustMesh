//! Zero-dependency Windows PE icon resource embedder for `rustmesh-tray`.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../docs/assets/rustmesh-studio.ico");
    println!("cargo:rerun-if-changed=build.rs");

    if std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() != "windows" {
        return;
    }
    let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR").map(PathBuf::from) else {
        return;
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
    let Ok(out_dir) = std::env::var("OUT_DIR").map(PathBuf::from) else {
        return;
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
    let rc_file = out_dir.join("rustmesh-tray.rc");
    let res_file = out_dir.join("rustmesh-tray.res");
    if std::fs::write(&rc_file, format!("1 ICON \"{ico_escaped}\"\n")).is_err() {
        return;
    }
    if let Ok(s) = Command::new(rc_exe)
        .args(["/nologo", "/fo"])
        .arg(&res_file)
        .arg(&rc_file)
        .status()
    {
        if s.success() && res_file.is_file() {
            println!("cargo:rustc-link-arg-bin=rustmesh-tray={}", res_file.display());
        }
    }
}

fn find_windows_rc_exe() -> Option<PathBuf> {
    if Command::new("rc.exe").arg("/?").output().is_ok() {
        return Some(PathBuf::from("rc.exe"));
    }
    let pf86 = std::env::var("ProgramFiles(x86)").ok().or_else(|| {
        std::env::var("SystemDrive")
            .ok()
            .map(|drv| format!("{drv}\\Program Files (x86)"))
    })?;
    let kits_root = PathBuf::from(pf86).join("Windows Kits").join("10").join("bin");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&kits_root)
        .ok()?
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
