// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Native macOS `.app` Bundle Packager (`rustmesh-node package-macos-app`).
//!
//! Creates a double-clickable, ad-hoc codesigned `RustMesh Studio.app` bundle containing
//! `rustmesh-studio`, `rustmesh-daemon`, `rustmesh-node`, and `rustmesh-tray` inside
//! `Contents/MacOS/` with a standards-compliant `Contents/Info.plist`.

use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{flag_value, has_flag};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacosAppBundleReport {
    pub ok: bool,
    pub bundle_path: String,
    pub version: String,
    pub binaries_bundled: Vec<String>,
    pub codesigned: bool,
    pub codesign_verified: bool,
    pub message: String,
}

/// Renders a valid Apple `Info.plist` XML manifest for `RustMesh Studio.app`.
pub fn render_macos_info_plist(version: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>RustMesh Studio</string>
    <key>CFBundleExecutable</key>
    <string>rustmesh-studio</string>
    <key>CFBundleIdentifier</key>
    <string>io.swarmmechanics.rustmesh.studio</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>RustMesh Studio</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>{version}</string>
    <key>CFBundleVersion</key>
    <string>{version}</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
</dict>
</plist>
"#
    )
}

/// Builds `RustMesh Studio.app` under `out_dir` by copying release binaries from `source_dir`,
/// writing `Contents/Info.plist`, setting executable permissions, and (on macOS) applying and
/// strictly verifying ad-hoc `codesign --deep --strict`.
pub fn build_macos_app_bundle(
    source_dir: &Path,
    out_dir: &Path,
    version: &str,
    sign_identity: Option<&str>,
) -> Result<MacosAppBundleReport, String> {
    let bundle_dir = out_dir.join("RustMesh Studio.app");
    let contents_dir = bundle_dir.join("Contents");
    let macos_dir = contents_dir.join("MacOS");
    let resources_dir = contents_dir.join("Resources");

    if bundle_dir.exists() {
        std::fs::remove_dir_all(&bundle_dir).map_err(|e| {
            format!(
                "Failed removing previous bundle '{}': {e}",
                bundle_dir.display()
            )
        })?;
    }
    std::fs::create_dir_all(&macos_dir)
        .map_err(|e| format!("Failed creating MacOS bundle dir: {e}"))?;
    std::fs::create_dir_all(&resources_dir)
        .map_err(|e| format!("Failed creating Resources bundle dir: {e}"))?;

    let plist_xml = render_macos_info_plist(version);
    std::fs::write(contents_dir.join("Info.plist"), plist_xml)
        .map_err(|e| format!("Failed writing Info.plist: {e}"))?;

    let mut bundled = Vec::new();
    for bin_name in [
        "rustmesh-studio",
        "rustmesh-daemon",
        "rustmesh-node",
        "rustmesh-tray",
    ] {
        let src = source_dir.join(bin_name);
        if !src.is_file() {
            if bin_name == "rustmesh-studio" {
                return Err(format!(
                    "Primary GUI binary '{}' not found in '{}'. Build `--release --workspace` first.",
                    bin_name,
                    source_dir.display()
                ));
            }
            continue;
        }
        let dst = macos_dir.join(bin_name);
        std::fs::copy(&src, &dst)
            .map_err(|e| format!("Failed copying '{}' into .app bundle: {e}", src.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&dst, std::fs::Permissions::from_mode(0o755))
                .map_err(|e| format!("Failed setting executable mode on '{}': {e}", dst.display()))?;
        }
        bundled.push(bin_name.to_string());
    }

    #[cfg(target_os = "macos")]
    let (codesigned, codesign_verified) = {
        let identity = sign_identity.unwrap_or("-");
        let sign_out = Command::new("codesign")
            .args([
                "--force",
                "--deep",
                "--sign",
                identity,
                &bundle_dir.display().to_string(),
            ])
            .output()
            .map_err(|e| format!("Failed invoking macOS codesign: {e}"))?;
        if !sign_out.status.success() {
            return Err(format!(
                "codesign failed for '{}': {}",
                bundle_dir.display(),
                String::from_utf8_lossy(&sign_out.stderr).trim()
            ));
        }
        let ver_out = Command::new("codesign")
            .args([
                "--verify",
                "--deep",
                "--strict",
                &bundle_dir.display().to_string(),
            ])
            .output()
            .map_err(|e| format!("Failed verifying macOS codesign: {e}"))?;
        let verified = ver_out.status.success();
        if !verified {
            return Err(format!(
                "codesign --verify failed: {}",
                String::from_utf8_lossy(&ver_out.stderr).trim()
            ));
        }
        (true, verified)
    };
    #[cfg(not(target_os = "macos"))]
    let (codesigned, codesign_verified) = {
        let _ = sign_identity;
        (false, false)
    };

    Ok(MacosAppBundleReport {
        ok: true,
        bundle_path: bundle_dir.display().to_string(),
        version: version.to_string(),
        binaries_bundled: bundled.clone(),
        codesigned,
        codesign_verified,
        message: format!(
            "Built '{}' ({} binaries, codesigned={codesigned}, verified={codesign_verified}).",
            bundle_dir.display(),
            bundled.len()
        ),
    })
}

pub fn run_package_macos_app_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let as_json = has_flag(args, "--json");
    let source_dir = flag_value(args, "--source-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(Path::to_path_buf))
                .unwrap_or_else(|| PathBuf::from("target/release"))
        });
    let out_dir = flag_value(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| source_dir.clone());
    let sign_id = flag_value(args, "--apple-identity");
    let report = build_macos_app_bundle(
        &source_dir,
        &out_dir,
        env!("CARGO_PKG_VERSION"),
        sign_id.as_deref(),
    )
    .map_err(std::io::Error::other)?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&json!(report))?);
    } else {
        println!("=== RustMesh macOS .app Bundle Packager ===");
        println!("Bundle   : {}", report.bundle_path);
        println!("Binaries : {}", report.binaries_bundled.join(", "));
        println!(
            "Codesign : signed={} | verified={}",
            report.codesigned, report.codesign_verified
        );
        println!("Result   : {}", report.message);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_app_bundler_creates_valid_bundle_structure_and_plist() {
        let base = std::env::temp_dir().join(format!("rm_macos_app_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let src = base.join("bin");
        let out = base.join("out");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&out).unwrap();

        for name in ["rustmesh-studio", "rustmesh-daemon", "rustmesh-node"] {
            std::fs::write(src.join(name), b"stub-binary-bytes").unwrap();
        }
        // Only run strict codesign test on macOS with real Mach-O; on Windows/Linux verify structure directly
        #[cfg(not(target_os = "macos"))]
        {
            let rep = build_macos_app_bundle(&src, &out, "2.6.0", None).unwrap();
            assert!(rep.ok);
            assert_eq!(rep.binaries_bundled.len(), 3);
            let plist = std::fs::read_to_string(
                out.join("RustMesh Studio.app")
                    .join("Contents")
                    .join("Info.plist"),
            )
            .unwrap();
            assert!(plist.contains("<string>rustmesh-studio</string>"));
            assert!(plist.contains("<string>2.6.0</string>"));
            assert!(out
                .join("RustMesh Studio.app")
                .join("Contents")
                .join("MacOS")
                .join("rustmesh-studio")
                .is_file());
        }
        #[cfg(target_os = "macos")]
        {
            let plist = render_macos_info_plist("2.6.0");
            assert!(plist.contains("io.swarmmechanics.rustmesh.studio"));
            assert!(plist.contains("NSHighResolutionCapable"));
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
