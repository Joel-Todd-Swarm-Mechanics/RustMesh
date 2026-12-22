//! Cross-OS Portable USB Compute-Node Kit Packager (`rustmesh-node build-usb-kit`).
//!
//! Packages `usb-kit/` universal Windows/Linux/macOS launchers, lightweight node binaries
//! (`rustmesh-node` + `rustmesh-tray`), optional WinGet Vulkan `rpc-server.exe` runtime bundle,
//! and fresh multi-route Ed25519 signed `join-ticket.txt` from the local Hub.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::{flag_value, has_flag, loopback_http_json};

const USB_ROOT_LAUNCHERS: &[&str] = &[
    "Join-RustMesh.cmd",
    "Join-RustMesh.ps1",
    "SETUP-ALL-ONE-CLICK.cmd",
    "Setup-Host-Admin-And-RustMesh.ps1",
    "SETUP-LINUX-ONE-CLICK.sh",
    "SETUP-MACOS-ONE-CLICK.command",
    "join-rustmesh.sh",
    "README_USB.txt",
];

const USB_TOOL_SCRIPTS: &[&str] = &[
    "Install-RustMeshAutoStart.ps1",
    "RustMesh-Endpoint-Watchdog.ps1",
    "Endpoint-Diagnostics.ps1",
    "endpoint-diagnostics.sh",
];

pub fn run_build_usb_kit_cli(args: &[String]) -> Result<(), String> {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let repo_root = flag_value(args, "--source")
        .map(PathBuf::from)
        .unwrap_or_else(|| cwd.clone());
    let dest = flag_value(args, "--dest")
        .or_else(|| flag_value(args, "--destination"))
        .or_else(|| std::env::var("RUSTMESH_USB_KIT_DIR").ok().filter(|s| !s.trim().is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root.join("dist").join("usb-kit"));
    let hub_url = flag_value(args, "--hub")
        .or_else(|| std::env::var("RUSTMESH_DAEMON_URL").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| "127.0.0.1:11435".to_string());
    let include_hub = has_flag(args, "--include-hub-app");
    let skip_rpc = has_flag(args, "--skip-rpc-bundle");
    let as_json = has_flag(args, "--json");

    let win_out = dest.join("windows");
    let linux_out = dest.join("linux");
    let macos_out = dest.join("macos");
    let tools_out = dest.join("tools");
    for d in [&win_out, &linux_out, &macos_out, &tools_out] {
        std::fs::create_dir_all(d).map_err(|e| format!("mkdir '{}' failed: {e}", d.display()))?;
    }

    let usb_src = repo_root.join("usb-kit");
    let mut copied_launchers = Vec::new();
    for f in USB_ROOT_LAUNCHERS {
        let src = usb_src.join(f);
        if src.is_file() {
            let dst = dest.join(f);
            copy_usb_script_preserving_unix_lf(&src, &dst, f.ends_with(".sh") || f.ends_with(".command"))
                .map_err(|e| format!("Failed copying '{f}': {e}"))?;
            copied_launchers.push((*f).to_string());
        }
    }
    for tf in USB_TOOL_SCRIPTS {
        let tsrc = usb_src.join("tools").join(tf);
        if tsrc.is_file() {
            let tdst = tools_out.join(tf);
            copy_usb_script_preserving_unix_lf(&tsrc, &tdst, tf.ends_with(".sh") || tf.ends_with(".command"))
                .map_err(|e| format!("Failed copying tools/{tf}: {e}"))?;
        }
    }

    // Copy Windows node binaries (or current OS node binary into linux/ when running on Linux)
    let mut bundled_bins = Vec::new();
    let mut win_targets = vec!["rustmesh-node.exe", "rustmesh-tray.exe"];
    if include_hub {
        win_targets.extend(["rustmesh-studio.exe", "rustmesh-daemon.exe"]);
    } else {
        for hub_only in ["rustmesh-studio.exe", "rustmesh-daemon.exe"] {
            let _ = std::fs::remove_file(win_out.join(hub_only));
        }
    }
    for exe in &win_targets {
        let stem = exe.trim_end_matches(".exe");
        let src_opt = find_release_binary(&repo_root, exe).or_else(|| {
            find_cross_os_staged_binary(
                &repo_root,
                &[
                    format!("{stem}-windows-x86_64.exe"),
                    format!("{stem}-windows-aarch64.exe"),
                ],
            )
        });
        if let Some(src) = src_opt {
            std::fs::copy(&src, win_out.join(exe))
                .map_err(|e| format!("Failed bundling '{exe}': {e}"))?;
            bundled_bins.push(format!("windows/{exe}"));
        }
    }
    let mut unix_targets = vec!["rustmesh-node", "rustmesh-tray"];
    if include_hub {
        unix_targets.extend(["rustmesh-studio", "rustmesh-daemon"]);
    }
    for unix_name in &unix_targets {
        let linux_src = if cfg!(target_os = "linux") {
            find_release_binary(&repo_root, unix_name)
        } else {
            None
        }
        .or_else(|| {
            find_cross_os_staged_binary(
                &repo_root,
                &[
                    format!("{unix_name}-linux-x86_64"),
                    format!("{unix_name}-linux-aarch64"),
                ],
            )
        });
        if let Some(src) = linux_src {
            let dst = linux_out.join(unix_name);
            if std::fs::copy(&src, &dst).is_ok() {
                set_unix_executable_mode(&dst);
                bundled_bins.push(format!("linux/{unix_name}"));
            }
        }
        for arch in ["x86_64", "aarch64"] {
            let tagged = format!("{unix_name}-linux-{arch}");
            if let Some(src) = find_cross_os_staged_binary(&repo_root, &[tagged]) {
                let arch_dst = linux_out.join(format!("{unix_name}-{arch}"));
                if std::fs::copy(&src, &arch_dst).is_ok() {
                    set_unix_executable_mode(&arch_dst);
                }
            }
        }

        let macos_src = if cfg!(target_os = "macos") {
            find_release_binary(&repo_root, unix_name)
        } else {
            None
        }
        .or_else(|| {
            find_cross_os_staged_binary(
                &repo_root,
                &[
                    format!("{unix_name}-macos-aarch64"),
                    format!("{unix_name}-macos-arm64"),
                    format!("{unix_name}-macos-x86_64"),
                ],
            )
        });
        if let Some(src) = macos_src {
            let dst = macos_out.join(unix_name);
            if std::fs::copy(&src, &dst).is_ok() {
                set_unix_executable_mode(&dst);
                bundled_bins.push(format!("macos/{unix_name}"));
            }
        }
        for (tag_arch, out_arch) in [
            ("aarch64", "aarch64"),
            ("arm64", "aarch64"),
            ("x86_64", "x86_64"),
        ] {
            let tagged = format!("{unix_name}-macos-{tag_arch}");
            if let Some(src) = find_cross_os_staged_binary(&repo_root, &[tagged]) {
                let arch_dst = macos_out.join(format!("{unix_name}-{out_arch}"));
                if std::fs::copy(&src, &arch_dst).is_ok() {
                    set_unix_executable_mode(&arch_dst);
                }
            }
        }
    }
    // Ensure any pre-staged Unix binaries or RPC servers in linux/ or macos/ also carry 0o755 mode
    for unix_dir in [&linux_out, &macos_out] {
        for cand_bin in [
            "rustmesh-node",
            "rustmesh-tray",
            "rustmesh-studio",
            "rustmesh-daemon",
            "rpc-server",
            "ggml-rpc-server",
            "llama-server",
        ] {
            let p = unix_dir.join(cand_bin);
            if p.is_file() {
                set_unix_executable_mode(&p);
            }
        }
    }

    let mut rpc_bundled = false;
    if !skip_rpc {
        rpc_bundled = bundle_windows_winget_rpc_if_present(&win_out);
    }

    // Stamp fresh multi-route signed join-ticket.txt if Hub is online
    let mut ticket_routes = 0usize;
    if let Ok((200, val)) = loopback_http_json(
        "GET",
        &hub_url,
        "/v1/rustmesh/mesh/ticket?ttl_secs=2592000",
        None,
        3_000,
    ) {
        if let Some(multi) = val
            .get("multi_route_ticket_file")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            let _ = std::fs::write(dest.join("join-ticket.txt"), multi);
            ticket_routes = val
                .get("all_route_tickets")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(1);
        } else if let Some(single) = val.get("ticket").and_then(Value::as_str) {
            let _ = std::fs::write(dest.join("join-ticket.txt"), single);
            ticket_routes = 1;
        }
    }

    if linux_out.join("rustmesh-node").is_file() {
        let _ = std::fs::remove_file(linux_out.join("HOW_TO_POPULATE_LINUX_BINARY.txt"));
    } else {
        let _ = std::fs::write(
            linux_out.join("HOW_TO_POPULATE_LINUX_BINARY.txt"),
            "Build on Linux or WSL2: cargo build --release -p rustmesh_node && cp target/release/rustmesh-node linux/\n",
        );
    }
    if macos_out.join("rustmesh-node").is_file() {
        let _ = std::fs::remove_file(macos_out.join("HOW_TO_POPULATE_MACOS_BINARY.txt"));
    } else {
        let _ = std::fs::write(
            macos_out.join("HOW_TO_POPULATE_MACOS_BINARY.txt"),
            "Build on macOS (Apple Silicon / Intel): cargo build --release -p rustmesh_node && cp target/release/rustmesh-node macos/\n",
        );
    }

    let total_bytes = sum_dir_bytes(&dest);
    let total_mb = ((total_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
    let rep = json!({
        "ok": true,
        "destination": dest.display().to_string(),
        "launchers": copied_launchers,
        "bundled_binaries": bundled_bins,
        "portable_rpc_bundled": rpc_bundled,
        "stamped_ticket_routes": ticket_routes,
        "total_size_mb": total_mb,
    });
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&rep).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!(
            "[USB Kit] READY at '{}' ({total_mb:.1} MB, {} binary(s), {ticket_routes} signed route(s)).",
            dest.display(),
            bundled_bins.len()
        );
    }
    Ok(())
}

fn find_release_binary(repo_root: &Path, name: &str) -> Option<PathBuf> {
    let mut candidates = vec![repo_root.join("target").join("release").join(name)];
    if let Ok(bdir) = std::env::var("RUSTMESH_BIN_DIR") {
        if !bdir.trim().is_empty() {
            candidates.push(PathBuf::from(bdir).join(name));
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            candidates.push(PathBuf::from(local).join("RustMesh").join("bin").join(name));
        }
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(p) = cur.parent() {
            candidates.push(p.join(name));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn find_cross_os_staged_binary(repo_root: &Path, names: &[String]) -> Option<PathBuf> {
    let mut release_dirs = vec![repo_root.join("releases")];
    if let Ok(rdir) = std::env::var("RUSTMESH_RELEASES_DIR") {
        if !rdir.trim().is_empty() {
            release_dirs.push(PathBuf::from(rdir));
        }
    }
    if let Ok(bdir) = std::env::var("RUSTMESH_BIN_DIR") {
        let bp = PathBuf::from(bdir.trim());
        if !bdir.trim().is_empty() {
            release_dirs.push(bp.join("releases"));
            if let Some(parent) = bp.parent() {
                release_dirs.push(parent.join("releases"));
            }
        }
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(bin_dir) = cur.parent() {
            release_dirs.push(bin_dir.join("releases"));
            if let Some(root) = bin_dir.parent() {
                release_dirs.push(root.join("releases"));
            }
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            release_dirs.push(PathBuf::from(local).join("RustMesh").join("releases"));
        }
    }
    if let Ok(xdata) = std::env::var("XDG_DATA_HOME") {
        if !xdata.trim().is_empty() {
            release_dirs.push(PathBuf::from(xdata).join("rustmesh").join("releases"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            let hp = PathBuf::from(home);
            release_dirs.push(hp.join(".local").join("share").join("rustmesh").join("releases"));
            release_dirs.push(
                hp.join("Library")
                    .join("Application Support")
                    .join("RustMesh")
                    .join("releases"),
            );
        }
    }
    for name in names {
        for dir in &release_dirs {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn bundle_windows_winget_rpc_if_present(win_out: &Path) -> bool {
    let mut candidate_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(cur) = std::env::current_exe() {
        if let Some(p) = cur.parent() {
            candidate_dirs.push(p.join("vulkan"));
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let lp = PathBuf::from(&local);
        candidate_dirs.push(lp.join("RustMesh").join("bin").join("vulkan"));
        let pkg_root = lp.join("Microsoft").join("WinGet").join("Packages");
        if let Ok(entries) = std::fs::read_dir(pkg_root) {
            for e in entries.flatten() {
                if e.file_name()
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .starts_with("ggml.llamacpp")
                {
                    candidate_dirs.push(e.path());
                }
            }
        }
    }
    let Some(llama_dir) = candidate_dirs
        .into_iter()
        .find(|d| d.join("ggml-vulkan.dll").is_file())
    else {
        return false;
    };
    let mut copied_any = false;
    for bf in [
        "ggml-rpc-server.exe",
        "rpc-server.exe",
        "ggml.dll",
        "ggml-base.dll",
        "ggml-rpc.dll",
        "ggml-vulkan.dll",
        "libomp140.x86_64.dll",
    ] {
        let src = llama_dir.join(bf);
        if src.is_file() && std::fs::copy(&src, win_out.join(bf)).is_ok() {
            copied_any = true;
        }
    }
    if let Ok(sub) = std::fs::read_dir(&llama_dir) {
        for ent in sub.flatten() {
            let fn_str = ent.file_name().to_string_lossy().to_string();
            if fn_str.starts_with("ggml-cpu-") && fn_str.ends_with(".dll") {
                let _ = std::fs::copy(ent.path(), win_out.join(fn_str));
            }
        }
    }
    copied_any
}

fn copy_usb_script_preserving_unix_lf(
    src: &Path,
    dst: &Path,
    enforce_unix_lf: bool,
) -> std::io::Result<()> {
    if enforce_unix_lf {
        let raw = std::fs::read(src)?;
        let normalized: Vec<u8> = raw.into_iter().filter(|&b| b != b'\r').collect();
        std::fs::write(dst, normalized)?;
        set_unix_executable_mode(dst);
    } else {
        std::fs::copy(src, dst)?;
    }
    Ok(())
}

fn set_unix_executable_mode(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if path.is_file() {
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755));
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn sum_dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut sum = 0u64;
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_dir() {
            sum = sum.saturating_add(sum_dir_bytes(&p));
        } else if let Ok(m) = ent.metadata() {
            sum = sum.saturating_add(m.len());
        }
    }
    sum
}
