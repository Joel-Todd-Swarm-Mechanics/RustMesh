//! CLI flag parsers and atomic `llama.cpp` engine status/check/upgrade subcommands.

use std::path::{Path, PathBuf};

use serde_json::json;

use crate::local_engines::{node_data_dir, resolve_llama_server_binary, resolve_rpc_server_binary};

pub(crate) fn parse_flag_str(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

pub(crate) fn parse_flag_u8(args: &[String], flag: &str) -> Option<u8> {
    parse_flag_str(args, flag)?.parse().ok()
}

pub(crate) fn parse_flag_u16(args: &[String], flag: &str) -> Option<u16> {
    parse_flag_str(args, flag)?.parse().ok()
}

pub(crate) fn parse_flag_u64(args: &[String], flag: &str) -> Option<u64> {
    parse_flag_str(args, flag)?.parse().ok()
}

pub(crate) fn detect_local_engine_backend() -> String {
    let (gpu_name, _) = rustmesh_hw::detect_best_local_accelerator();
    rustmesh_core::infer_llama_backend_for_gpu(&gpu_name, std::env::consts::OS).to_string()
}

/// Returns `true` when `dir` is a shared OS system prefix (`/usr`, `/opt/homebrew`, `/bin`, `/sbin`),
/// a macOS `.app/Contents/` bundle, or a shared user PATH bin folder (`~/.local/bin`) that must
/// never be renamed or mutated in-place as a dedicated inference engine directory.
pub(crate) fn is_system_or_app_bundle_path(dir: &Path) -> bool {
    let norm = dir
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();
    norm == "/usr"
        || norm.starts_with("/usr/")
        || norm == "/bin"
        || norm.starts_with("/bin/")
        || norm == "/sbin"
        || norm.starts_with("/sbin/")
        || norm == "/opt/homebrew"
        || norm.starts_with("/opt/homebrew/")
        || norm.contains(".app/Contents/")
        || norm.ends_with(".app/Contents")
        || norm.ends_with("/.local/bin")
}

fn is_dir_writable_for_engine(dir: &Path) -> bool {
    let probe_root = if dir.is_dir() {
        Some(dir)
    } else {
        dir.parent().filter(|p| p.is_dir())
    };
    let Some(existing_dir) = probe_root else {
        return false;
    };
    if existing_dir
        .metadata()
        .map(|m| m.permissions().readonly())
        .unwrap_or(true)
    {
        return false;
    }
    let probe_file = existing_dir.join(format!(".rm_engine_write_probe.{}", std::process::id()));
    let writable = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&probe_file)
        .is_ok();
    let _ = std::fs::remove_file(&probe_file);
    writable
}

pub(crate) fn writable_user_engine_dir() -> PathBuf {
    for env_key in ["RUSTMESH_DATA_DIR", "RUSTMESH_NODE_DIR"] {
        if let Ok(v) = std::env::var(env_key) {
            let p = PathBuf::from(v.trim());
            if !p.as_os_str().is_empty() {
                return p.join("engine");
            }
        }
    }
    #[cfg(target_os = "windows")]
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        if !local_app.trim().is_empty() {
            return PathBuf::from(local_app).join("RustMesh").join("engine");
        }
    }
    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("RustMesh")
                .join("engine");
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("rustmesh").join("engine");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("rustmesh")
                    .join("engine");
            }
        }
    }
    node_data_dir().join("engine")
}

pub(crate) fn resolve_engine_install_dir() -> PathBuf {
    let self_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    if let Some(bin) = resolve_llama_server_binary().or_else(resolve_rpc_server_binary) {
        if let Some(parent) = bin.parent() {
            let contains_self_bin = self_dir.as_deref() == Some(parent)
                || parent.join("rustmesh-node.exe").is_file()
                || parent.join("rustmesh-node").is_file()
                || parent.join("rustmesh-daemon.exe").is_file()
                || parent.join("rustmesh-daemon").is_file();
            if !parent.as_os_str().is_empty()
                && parent.is_dir()
                && !contains_self_bin
                && !is_system_or_app_bundle_path(parent)
                && is_dir_writable_for_engine(parent)
            {
                return parent.to_path_buf();
            }
        }
    }
    if let Some(dir) = self_dir {
        if !is_system_or_app_bundle_path(&dir) && is_dir_writable_for_engine(&dir) {
            let bk = detect_local_engine_backend();
            let sub = if bk.starts_with("cuda") { "cuda" } else { "engine" };
            return dir.join(sub);
        }
    }
    writable_user_engine_dir()
}

pub(crate) fn run_engine_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let sub = args.first().map(String::as_str).unwrap_or("status");
    let as_json = args.iter().any(|a| a == "--json");
    let backend = parse_flag_str(args, "--backend")
        .filter(|s| !s.eq_ignore_ascii_case("auto"))
        .unwrap_or_else(detect_local_engine_backend);
    let target_dir = parse_flag_str(args, "--dir")
        .map(PathBuf::from)
        .unwrap_or_else(resolve_engine_install_dir);
    let exe_name = if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let live_bin = target_dir.join(exe_name);
    let installed = if live_bin.is_file() {
        Some(rustmesh_core::probe_llama_binary_version(&live_bin))
    } else {
        resolve_llama_server_binary().map(|p| rustmesh_core::probe_llama_binary_version(&p))
    };
    let gpu_smoke = if live_bin.is_file() {
        Some(rustmesh_core::probe_llama_binary_gpu_devices(&live_bin))
    } else {
        resolve_llama_server_binary().map(|p| rustmesh_core::probe_llama_binary_gpu_devices(&p))
    };

    match sub {
        "status" => {
            let out = json!({
                "ok": true,
                "engine_dir": target_dir.display().to_string(),
                "backend": backend,
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "installed": installed,
                "gpu_device_smoke": gpu_smoke,
            });
            if as_json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!("=== RustMesh Inference Engine Status ===");
                println!("Engine Dir : {}", target_dir.display());
                println!("Backend    : {backend} ({}/{})", std::env::consts::OS, std::env::consts::ARCH);
                match installed {
                    Some(v) => println!(
                        "Installed  : build={} | {} ({})",
                        v.build_number.map(|b| format!("b{b}")).unwrap_or_else(|| "unknown".into()),
                        v.raw_version_line,
                        v.binary_path
                    ),
                    None => println!("Installed  : none (run `rustmesh-node engine upgrade` to install latest)"),
                }
                if let Some(ref gs) = gpu_smoke {
                    let status_lbl = if gs.reports_gpu {
                        "GPU VERIFIED"
                    } else if gs.driver_mismatch_detected {
                        "DRIVER MISMATCH (NO GPU - run `rustmesh-node engine upgrade --backend cuda12 --include-cudart`)"
                    } else {
                        "UNVERIFIED"
                    };
                    println!("GPU Check  : {status_lbl}");
                }
            }
        }
        "check" => {
            if backend.eq_ignore_ascii_case("mlx") {
                let readiness = rustmesh_core::probe_mlx_jaccl_readiness(&target_dir);
                let out = json!({ "ok": true, "engine": "mlx", "readiness": readiness });
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!("=== RustMesh Apple Silicon MLX / JACCL Check ===");
                    println!("Status : {}", readiness.rationale);
                    println!("RDMA   : {:?}", readiness.rdma_interfaces);
                }
                return Ok(());
            }
            if backend.eq_ignore_ascii_case("mistralrs") || backend.eq_ignore_ascii_case("mistral.rs") {
                let releases = rustmesh_core::fetch_mistralrs_releases_json()?;
                let hw_bk = detect_local_engine_backend();
                let plan = rustmesh_core::select_mistralrs_release_assets(
                    &releases,
                    parse_flag_str(args, "--version").as_deref(),
                    std::env::consts::OS,
                    std::env::consts::ARCH,
                    &hw_bk,
                )?;
                let out = json!({ "ok": true, "engine": "mistralrs", "latest_tag": plan.tag_name, "plan": plan });
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!("=== RustMesh mistral.rs Engine Check ===");
                    println!("Latest : {} ({})", plan.tag_name, plan.assets[0].name);
                }
                return Ok(());
            }
            let releases = rustmesh_core::fetch_llama_cpp_releases_json()?;
            let plan = rustmesh_core::select_llama_cpp_release_assets(
                &releases,
                parse_flag_str(args, "--version").as_deref(),
                std::env::consts::OS,
                std::env::consts::ARCH,
                &backend,
                args.iter().any(|a| a == "--include-cudart"),
            )?;
            let cur_b = installed.as_ref().and_then(|v| v.build_number);
            let upg_avail = cur_b.is_none_or(|b| plan.build_number > b);
            let out = json!({
                "ok": true,
                "installed_build": cur_b,
                "latest_tag": plan.tag_name,
                "latest_build": plan.build_number,
                "upgrade_available": upg_avail,
                "plan": plan,
            });
            if as_json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!("=== RustMesh Inference Engine Update Check ===");
                println!(
                    "Installed : {}",
                    cur_b.map(|b| format!("b{b}")).unwrap_or_else(|| "none".into())
                );
                println!("Latest    : {} (published {})", plan.tag_name, plan.published_at);
                println!(
                    "Status    : {}",
                    if upg_avail { "UPGRADE AVAILABLE" } else { "UP TO DATE" }
                );
                for a in &plan.assets {
                    println!(
                        "  Asset   : {} ({:.1} MB, sha256={})",
                        a.name,
                        (a.size_bytes as f64) / 1_048_576.0,
                        a.expected_sha256.as_deref().unwrap_or("none")
                    );
                }
            }
        }
        "upgrade" => {
            let dry_run = args.iter().any(|a| a == "--dry-run");
            if backend.eq_ignore_ascii_case("mlx") {
                let venv_dir = target_dir.join("mlx-venv");
                let rep = rustmesh_core::bootstrap_mlx_isolated_venv(&venv_dir, dry_run)?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    println!("=== RustMesh Apple Silicon MLX Bootstrap ===");
                    println!("Mode   : {}", rep.mode);
                    println!("Target : {}", rep.target_dir);
                    println!("Result : {}", rep.message);
                }
                return Ok(());
            }
            if backend.eq_ignore_ascii_case("mistralrs") || backend.eq_ignore_ascii_case("mistral.rs") {
                let opts = rustmesh_core::EngineUpgradeOptions {
                    target_dir,
                    requested_tag: parse_flag_str(args, "--version"),
                    backend: detect_local_engine_backend(),
                    include_cudart: false,
                    dry_run,
                    stage_only: args.iter().any(|a| a == "--stage-only"),
                    os_family: std::env::consts::OS.to_string(),
                    arch: std::env::consts::ARCH.to_string(),
                };
                let rep = rustmesh_core::execute_atomic_mistralrs_upgrade(&opts)?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    println!("=== RustMesh mistral.rs Engine Upgrade ===");
                    println!("Mode   : {}", rep.mode);
                    println!("Target : {} -> {}", rep.target_tag, rep.target_dir);
                    println!("Result : {}", rep.message);
                }
                return Ok(());
            }
            let opts = rustmesh_core::EngineUpgradeOptions {
                target_dir,
                requested_tag: parse_flag_str(args, "--version"),
                backend,
                include_cudart: args.iter().any(|a| a == "--include-cudart"),
                dry_run,
                stage_only: args.iter().any(|a| a == "--stage-only"),
                os_family: std::env::consts::OS.to_string(),
                arch: std::env::consts::ARCH.to_string(),
            };
            let rep = rustmesh_core::execute_atomic_engine_upgrade(&opts)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!("=== RustMesh Atomic Engine Upgrade ===");
                println!("Mode      : {}", rep.mode);
                println!("Target    : {} -> {}", rep.target_tag, rep.target_dir);
                if let Some(ref v) = rep.smoke_test_version {
                    println!("Verified  : {v}");
                }
                if let Some(ref b) = rep.backup_dir {
                    println!("Backup    : {b}");
                }
                if rep.rolled_back {
                    println!("Rollback  : AUTOMATICALLY ROLLED BACK");
                }
                println!("Result    : {}", rep.message);
            }
        }
        other => {
            return Err(format!("Unknown engine subcommand '{other}'. Use: status | check | upgrade").into());
        }
    }
    Ok(())
}

