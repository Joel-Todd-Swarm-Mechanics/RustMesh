//! Local node readiness doctor, Pascal P40 ECC/CUDA-12 checks, and live operator LLM bench.

mod live_fixer_bench;
pub(crate) use live_fixer_bench::*;

use std::path::PathBuf;

use serde_json::json;

use crate::local_engines::{
    resolve_llama_server_binary, resolve_rpc_server_binary, RpcChildGuard,
};
use crate::probe::{
    binary_available, describe_link_diagnostic, detect_available_engines,
    detect_physical_nic_link_mbps, probe_local_hardware,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use crate::probe::run_windowless_capture;

pub(crate) fn resolve_sibling_or_path_binary(stem: &str) -> Option<PathBuf> {
    let exe_name = if cfg!(target_os = "windows") {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    };
    if let Ok(self_exe) = std::env::current_exe() {
        if let Some(dir) = self_exe.parent() {
            let sib = dir.join(&exe_name);
            if sib.is_file() {
                return Some(sib);
            }
        }
    }
    if binary_available(&exe_name) {
        return Some(PathBuf::from(exe_name));
    }
    None
}

pub(crate) fn engine_install_guidance_for_os(os: &str) -> &'static str {
    match os {
        "windows" => "Install llama.cpp binaries via `winget install ggml.llamacpp` or place `llama-server.exe` + `rpc-server.exe` next to `rustmesh-node.exe`.",
        "macos" => "Install Metal llama.cpp binaries via `rustmesh-node engine upgrade --backend metal` or `brew install llama.cpp` (or install `mlx-lm` / `mistralrs-server` on Apple Silicon).",
        _ => "Install `llama-server` and `rpc-server` from ggml-org/llama.cpp releases (or build with CUDA/ROCm/Vulkan) and add them to PATH.",
    }
}

/// Evaluates Pascal `sm_61` / Tesla P40 specific runtime constraints (CUDA 13 drop,
/// ECC VRAM overhead `23,040 MiB` vs `24,576 MiB`, stock R580 driver, passive blower shroud).
pub(crate) fn evaluate_pascal_p40_doctor_check(
    gpu_model: &str,
    total_vram_mib: u64,
) -> Option<(serde_json::Value, Vec<String>)> {
    let low = gpu_model.to_ascii_lowercase();
    let is_p40 = low.contains("p40") || low.contains("10de:1b38");
    let is_other_pascal = !is_p40
        && (low.contains("p100")
            || low.contains("gtx 10")
            || low.contains("titan xp")
            || low.contains("p102-100")
            || low.contains("p104-100"));
    if !is_p40 && !is_other_pascal {
        return None;
    }
    let mut actions = Vec::new();
    if is_p40 {
        let ecc_likely_on = total_vram_mib > 0 && total_vram_mib <= 23_400;
        let status = if ecc_likely_on { "WARN" } else { "PASS" };
        let ecc_note = if ecc_likely_on {
            actions.push(
                "Tesla P40 ECC appears enabled (~22.5 GiB usable). Run `nvidia-smi -e 0` and reboot to reclaim ~1.5 GiB (full 24 GiB) if ECC is not required.".to_string(),
            );
            format!("ECC likely ON ({total_vram_mib} MiB visible vs 24,576 MiB native)")
        } else {
            format!("ECC OFF / full capacity ({total_vram_mib} MiB visible)")
        };
        actions.push(
            "Pin stock R580 driver + CUDA 12.0-12.4 sm_61 build (or Vulkan); CUDA 13 dropped sm_61 (RustMesh updater hard-blocks CUDA 13 on P40). Verify aftermarket shroud airflow since P40 reports no fan RPM.".to_string(),
        );
        let check = json!({
            "id": "pascal_sm61_safety",
            "status": status,
            "detail": format!(
                "Tesla P40 (sm_61): {ecc_note}; CUDA 13 blocked by RustMesh auto-updater; stay on stock R580 driver (Dec 2026 nvdriver P40 clock issue #1186); passive shroud requires airflow verification."
            ),
        });
        Some((check, actions))
    } else {
        actions.push(
            "Pascal GPU detected: pin CUDA 12.0-12.4 or Vulkan binaries; CUDA 13 dropped sm_60/sm_61 support.".to_string(),
        );
        let check = json!({
            "id": "pascal_sm61_safety",
            "status": "INFO",
            "detail": format!(
                "Pascal GPU ({gpu_model}): RustMesh auto-updater blocks CUDA 13 fallback and pins CUDA 12.x / Vulkan."
            ),
        });
        Some((check, actions))
    }
}

/// Verifies that the installed `llama-server` actually enumerates a GPU via `--list-devices`
/// on GPU-equipped hosts (catches silent CUDA 13.5 vs R595 CUDA 13.2 CPU fallback immediately).
pub(crate) fn evaluate_llama_gpu_device_doctor_check(
    gpu_model: &str,
    total_vram_mib: u64,
    list_devices_output: &str,
    probe_ok: bool,
) -> Option<(serde_json::Value, Vec<String>, bool)> {
    let low = gpu_model.to_ascii_lowercase();
    if total_vram_mib == 0 || low.contains("cpu-only") || low.contains("cpu only") {
        return None;
    }
    let mut actions = Vec::new();
    if rustmesh_core::llama_list_devices_reports_gpu(list_devices_output) {
        let first_dev = list_devices_output
            .lines()
            .map(str::trim)
            .find(|l| rustmesh_core::llama_list_devices_reports_gpu(l))
            .unwrap_or("GPU device detected");
        let check = json!({
            "id": "engine_gpu_device_visibility",
            "status": "PASS",
            "detail": format!("llama-server --list-devices verified active GPU backend ({first_dev})."),
        });
        Some((check, actions, true))
    } else if rustmesh_core::llama_list_devices_indicates_driver_mismatch(list_devices_output) {
        actions.push(
            "llama-server --list-devices reported NO GPU (likely CUDA 13.5 binary on R595 CUDA 13.2 driver). Run `rustmesh-node engine upgrade --backend cuda12 --include-cudart` to switch to universally compatible CUDA 12.8 binaries.".to_string(),
        );
        let check = json!({
            "id": "engine_gpu_device_visibility",
            "status": "FAIL",
            "detail": format!(
                "SILENT CPU FALLBACK RISK on {gpu_model}: `llama-server --list-devices` reported no GPU (possible CUDA 13.5 vs R595 driver mismatch)."
            ),
        });
        Some((check, actions, false))
    } else if !probe_ok {
        let check = json!({
            "id": "engine_gpu_device_visibility",
            "status": "WARN",
            "detail": "Could not verify `llama-server --list-devices` (binary failed or timed out during GPU check).".to_string(),
        });
        Some((check, actions, true))
    } else {
        None
    }
}

/// Builds a 1-command `/Library/LaunchDaemons/com.rustmesh.iogpu-wired.plist` installer so
/// `sysctl iogpu.wired_limit_mb=<mb>` persists across headless macOS reboots.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn macos_iogpu_wired_launchdaemon_one_liner(limit_mb: u64) -> String {
    format!(
        "printf '%s\\n' '<?xml version=\"1.0\" encoding=\"UTF-8\"?><!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\"><plist version=\"1.0\"><dict><key>Label</key><string>com.rustmesh.iogpu-wired</string><key>ProgramArguments</key><array><string>/usr/sbin/sysctl</string><string>iogpu.wired_limit_mb={limit_mb}</string></array><key>RunAtLoad</key><true/></dict></plist>' | sudo tee /Library/LaunchDaemons/com.rustmesh.iogpu-wired.plist >/dev/null && sudo launchctl load -w /Library/LaunchDaemons/com.rustmesh.iogpu-wired.plist"
    )
}

/// Evaluates macOS Apple Silicon / Metal `iogpu.wired_limit_mb` vs total Unified Memory (UMA).
#[cfg(any(target_os = "macos", test))]
pub(crate) fn evaluate_macos_uma_wired_limit_doctor_check(
    total_uma_mib: u64,
    wired_limit_mb: Option<u64>,
) -> (serde_json::Value, Vec<String>) {
    let mut actions = Vec::new();
    let safe_ceiling = total_uma_mib.saturating_sub(4_096);
    if let Some(mb) = wired_limit_mb.filter(|&m| m > 0) {
        if mb > safe_ceiling && safe_ceiling > 0 {
            let persist_cmd = macos_iogpu_wired_launchdaemon_one_liner(safe_ceiling);
            actions.push(format!(
                "Lower `iogpu.wired_limit_mb` to leave at least 4 GiB for macOS: `sudo sysctl iogpu.wired_limit_mb={safe_ceiling}` (reboot persistence: `{persist_cmd}`)."
            ));
            let chk = json!({
                "id": "macos_uma_wired_limit",
                "status": "WARN",
                "detail": format!(
                    "iogpu.wired_limit_mb={mb} MiB leaves <4 GiB for macOS on {total_uma_mib} MiB UMA; RustMesh clamps effective wired budget to {safe_ceiling} MiB (persist across reboots via /Library/LaunchDaemons/com.rustmesh.iogpu-wired.plist)."
                ),
            });
            return (chk, actions);
        }
        let persist_cmd = macos_iogpu_wired_launchdaemon_one_liner(mb);
        let chk = json!({
            "id": "macos_uma_wired_limit",
            "status": "PASS",
            "detail": format!(
                "iogpu.wired_limit_mb={mb} MiB configured (effective budget {mb} / {total_uma_mib} MiB UMA; >=4,096 MiB reserved for macOS; persist across reboots via `{persist_cmd}`)."
            ),
        });
        return (chk, actions);
    }
    let default_75 = ((total_uma_mib as f64) * 0.75).round() as u64;
    let rec_85 = (((total_uma_mib as f64) * 0.85).round() as u64).min(safe_ceiling);
    let detail = if total_uma_mib >= 32_768 && rec_85 > default_75 {
        let persist_cmd = macos_iogpu_wired_launchdaemon_one_liner(rec_85);
        format!(
            "iogpu.wired_limit_mb=0 (stock macOS 75% default -> {default_75} / {total_uma_mib} MiB UMA; optional `sudo sysctl iogpu.wired_limit_mb={rec_85}` unlocks ~85% UMA while protecting >=4 GiB OS RAM; persist across reboots with `{persist_cmd}`)."
        )
    } else {
        let persist_target = rec_85.max(default_75);
        let persist_cmd = macos_iogpu_wired_launchdaemon_one_liner(persist_target);
        format!(
            "iogpu.wired_limit_mb=0 (stock macOS 75% default -> {default_75} / {total_uma_mib} MiB UMA; optional reboot-persistent wired cap via `{persist_cmd}`)."
        )
    };
    let chk = json!({
        "id": "macos_uma_wired_limit",
        "status": "INFO",
        "detail": detail,
    });
    (chk, actions)
}

#[cfg(any(target_os = "macos", test))]
pub(crate) const MACOS_HEADLESS_PMSET_REMEDIATION: &str =
    "sudo pmset -a sleep 0 displaysleep 0 disksleep 0 standby 0 autopoweroff 0 powernap 0 tcpkeepalive 1 womp 1 autorestart 1";

/// Parses `pmset -g` output and warns if headless bare-metal Mac sleep/standby/autopoweroff/tcpkeepalive
/// settings could drop QUIC tunnels or put an unattended Apple Silicon compute node to sleep.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn evaluate_macos_pmset_doctor_check(
    pmset_raw: Option<&str>,
) -> (serde_json::Value, Vec<String>) {
    let mut actions = Vec::new();
    let Some(raw) = pmset_raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (
            json!({
                "id": "macos_headless_power_pmset",
                "status": "INFO",
                "detail": "Could not read `pmset -g` power profile.",
            }),
            actions,
        );
    };

    let mut sleep_val: Option<i64> = None;
    let mut standby_val: Option<i64> = None;
    let mut autopoweroff_val: Option<i64> = None;
    let mut tcpkeepalive_val: Option<i64> = None;

    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let Some(val_tok) = parts.next() else {
            continue;
        };
        let Ok(num) = val_tok.parse::<i64>() else {
            continue;
        };
        match key {
            "sleep" => sleep_val = Some(num),
            "standby" => standby_val = Some(num),
            "autopoweroff" => autopoweroff_val = Some(num),
            "tcpkeepalive" => tcpkeepalive_val = Some(num),
            _ => {}
        }
    }

    let mut issues: Vec<String> = Vec::new();
    if let Some(v) = sleep_val.filter(|&v| v != 0) {
        issues.push(format!("sleep={v} (!= 0)"));
    }
    if let Some(v) = standby_val.filter(|&v| v != 0) {
        issues.push(format!("standby={v} (!= 0)"));
    }
    if let Some(v) = autopoweroff_val.filter(|&v| v != 0) {
        issues.push(format!("autopoweroff={v} (!= 0)"));
    }
    if tcpkeepalive_val == Some(0) {
        issues.push("tcpkeepalive=0 (== 0)".to_string());
    }

    if !issues.is_empty() {
        actions.push(format!(
            "Harden headless macOS power/sleep settings so QUIC/SSH never drop idle: `{MACOS_HEADLESS_PMSET_REMEDIATION}` (or `sudo rustmesh-node harden`)."
        ));
        let chk = json!({
            "id": "macos_headless_power_pmset",
            "status": "WARN",
            "detail": format!(
                "Headless sleep risk detected in `pmset -g` ({}). Remediate with: `{MACOS_HEADLESS_PMSET_REMEDIATION}`.",
                issues.join(", ")
            ),
        });
        (chk, actions)
    } else {
        let chk = json!({
            "id": "macos_headless_power_pmset",
            "status": "PASS",
            "detail": format!(
                "Headless `pmset -g` verified zero-sleep & active TCP keepalive (sleep={}, standby={}, autopoweroff={}, tcpkeepalive={}).",
                sleep_val.unwrap_or(0),
                standby_val.unwrap_or(0),
                autopoweroff_val.unwrap_or(0),
                tcpkeepalive_val.unwrap_or(1)
            ),
        });
        (chk, actions)
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn check_macos_headless_power_pmset() -> (serde_json::Value, Vec<String>) {
    let raw = run_windowless_capture("pmset", &["-g"]);
    evaluate_macos_pmset_doctor_check(raw.as_deref())
}

pub(crate) fn detect_tailscale_cli_installed() -> bool {
    if cfg!(target_os = "windows") {
        binary_available("tailscale.exe")
    } else {
        binary_available("tailscale")
            || std::path::Path::new("/Applications/Tailscale.app/Contents/MacOS/Tailscale").is_file()
            || binary_available("/Applications/Tailscale.app/Contents/MacOS/Tailscale")
    }
}

pub(crate) fn build_local_doctor_report() -> serde_json::Value {
    let hw = probe_local_hardware(85);
    let tuning = rustmesh_hw::synthesize_accelerator_tuning(
        &hw.gpu_model,
        hw.total_vram_or_uma_mib,
        std::env::consts::OS,
    );
    let llama_bin = resolve_llama_server_binary();
    let rpc_bin = resolve_rpc_server_binary();
    let daemon_bin = resolve_sibling_or_path_binary("rustmesh-daemon");
    let studio_bin = resolve_sibling_or_path_binary("rustmesh-studio");
    let engines = detect_available_engines();
    let hub_listening = RpcChildGuard::is_port_listening(11435);
    let rpc_listening = RpcChildGuard::is_port_listening(50052);
    let tailscale_installed = detect_tailscale_cli_installed();

    let mut checks: Vec<serde_json::Value> = Vec::new();
    let mut action_items: Vec<String> = Vec::new();

    let nic_link_mbps = detect_physical_nic_link_mbps();
    let gpu_ok = hw.total_vram_or_uma_mib > 0;
    checks.push(json!({
        "id": "gpu_probe",
        "status": if gpu_ok { "PASS" } else { "WARN" },
        "detail": format!(
            "{} ({} MiB total / {} MiB usable, class={:?}, verification={})",
            hw.gpu_model,
            hw.total_vram_or_uma_mib,
            hw.usable_vram_mib,
            tuning.class,
            tuning.verification_status
        ),
    }));

    let real_engine_present = engines.iter().any(|e| e != "cubecl_or_remote_client");
    let engine_ready = llama_bin.is_some() || rpc_bin.is_some() || real_engine_present;
    checks.push(json!({
        "id": "inference_engines",
        "status": if engine_ready { "PASS" } else { "WARN" },
        "detail": if engine_ready {
            format!(
                "llama-server={} | rpc-server={} | detected={}",
                llama_bin.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "missing".into()),
                rpc_bin.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "missing".into()),
                if engines.is_empty() { "none".into() } else { engines.join(", ") }
            )
        } else {
            "No local inference engine (`llama-server` / `rpc-server` / `mistralrs-server`) found on PATH or beside binaries.".into()
        },
    }));
    if llama_bin.is_none() || rpc_bin.is_none() {
        action_items.push(engine_install_guidance_for_os(std::env::consts::OS).to_string());
    }
    let mut engine_gpu_visibility_ok = true;
    if let Some(ref bin) = llama_bin {
        let gpu_smoke = rustmesh_core::probe_llama_binary_gpu_devices(bin);
        if let Some((gpu_chk, gpu_acts, ok_flag)) = evaluate_llama_gpu_device_doctor_check(
            &hw.gpu_model,
            hw.total_vram_or_uma_mib,
            &gpu_smoke.raw_output,
            gpu_smoke.probe_ok,
        ) {
            engine_gpu_visibility_ok = ok_flag;
            checks.push(gpu_chk);
            action_items.extend(gpu_acts);
        }
    }

    checks.push(json!({
        "id": "rustmesh_binaries",
        "status": if daemon_bin.is_some() && studio_bin.is_some() { "PASS" } else { "INFO" },
        "detail": format!(
            "rustmesh-daemon={} | rustmesh-studio={}",
            daemon_bin.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not_found".into()),
            studio_bin.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not_found".into()),
        ),
    }));

    checks.push(json!({
        "id": "local_services",
        "status": "INFO",
        "detail": format!(
            "hub_127.0.0.1_11435={} | loopback_rpc_50052={} | tailscale_cli={}",
            if hub_listening { "ONLINE" } else { "OFFLINE" },
            if rpc_listening { "LISTENING" } else { "IDLE" },
            if tailscale_installed { "INSTALLED" } else { "NOT_FOUND" }
        ),
    }));
    if !hub_listening {
        action_items.push(
            "Start the local Hub via `rustmesh-studio` (recommended) or `RUSTMESH_ENABLE_LAN_MESH=1 rustmesh-daemon`."
                .to_string(),
        );
    }

    checks.push(json!({
        "id": "network_link",
        "status": if nic_link_mbps.is_some_and(|m| m <= 100) { "WARN" } else { "PASS" },
        "detail": format!(
            "{} (NIC speed={})",
            describe_link_diagnostic(nic_link_mbps),
            nic_link_mbps.map(|m| format!("{m} Mbps")).unwrap_or_else(|| "unknown".into())
        ),
    }));
    if nic_link_mbps.is_some_and(|m| m <= 100) {
        action_items.push("Upgrade the 100 Mbps Ethernet cable/switch port to 1 GbE+ (Cat5e/Cat6) for multi-node splits.".to_string());
    }
    if let Some((p40_check, p40_actions)) =
        evaluate_pascal_p40_doctor_check(&hw.gpu_model, hw.total_vram_or_uma_mib)
    {
        checks.push(p40_check);
        action_items.extend(p40_actions);
    }
    #[cfg(target_os = "macos")]
    {
        let total_uma = if hw.total_vram_or_uma_mib > 0 {
            hw.total_vram_or_uma_mib
        } else {
            rustmesh_hw::detect_host_total_ram_mib()
        };
        let wired_mb = rustmesh_hw::read_macos_iogpu_wired_limit_mb();
        let (uma_chk, uma_acts) = evaluate_macos_uma_wired_limit_doctor_check(total_uma, wired_mb);
        checks.push(uma_chk);
        action_items.extend(uma_acts);

        let (pmset_chk, pmset_acts) = check_macos_headless_power_pmset();
        checks.push(pmset_chk);
        action_items.extend(pmset_acts);
    }
    #[cfg(target_os = "linux")]
    {
        let libgomp_present = [
            "/usr/lib/x86_64-linux-gnu/libgomp.so.1",
            "/usr/lib/aarch64-linux-gnu/libgomp.so.1",
            "/usr/lib64/libgomp.so.1",
            "/lib64/libgomp.so.1",
            "/usr/lib/libgomp.so.1",
        ]
        .iter()
        .any(|p| std::path::Path::new(p).exists())
            || run_windowless_capture("ldconfig", &["-p"])
                .map(|s| s.contains("libgomp.so.1"))
                .unwrap_or(false);
        checks.push(json!({
            "id": "linux_openmp_runtime",
            "status": if libgomp_present { "PASS" } else { "WARN" },
            "detail": if libgomp_present {
                "libgomp.so.1 (OpenMP runtime for llama-server) is installed.".to_string()
            } else {
                "libgomp.so.1 not found; prebuilt Linux llama-server binaries require OpenMP.".to_string()
            },
        }));
        if !libgomp_present {
            action_items.push(
                "Install OpenMP runtime for llama-server: `sudo apt-get install -y libgomp1` (Debian/Ubuntu) or `sudo dnf install -y libgomp` (Rocky/RHEL/Fedora)."
                    .to_string(),
            );
        }
    }

    json!({
        "ok": true,
        "ready_for_local_inference": gpu_ok && engine_ready && engine_gpu_visibility_ok,
        "ready_for_mesh_hub": gpu_ok && daemon_bin.is_some(),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "version": env!("CARGO_PKG_VERSION"),
        "gpu_model": hw.gpu_model,
        "tuning_family": format!("{:?}", tuning.class),
        "verification_status": tuning.verification_status,
        "recommended_backend": tuning.recommended_backend,
        "recommended_kv_quant": tuning.recommended_kv_quant,
        "checks": checks,
        "next_steps": action_items,
    })
}

pub(crate) fn print_local_doctor_report(report: &serde_json::Value) {
    let ver = report.get("version").and_then(|v| v.as_str()).unwrap_or("unknown");
    let os = report.get("os").and_then(|v| v.as_str()).unwrap_or("unknown");
    let arch = report.get("arch").and_then(|v| v.as_str()).unwrap_or("unknown");
    let ready = report
        .get("ready_for_local_inference")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    println!("=== RustMesh Doctor (v{ver} · {os}/{arch}) ===");
    println!(
        "Readiness : {}",
        if ready {
            "READY (GPU + inference engine detected)"
        } else {
            "SETUP NEEDED (see Next Steps below)"
        }
    );
    if let Some(arr) = report.get("checks").and_then(|v| v.as_array()) {
        for c in arr {
            let status = c.get("status").and_then(|v| v.as_str()).unwrap_or("INFO");
            let id = c.get("id").and_then(|v| v.as_str()).unwrap_or("check");
            let detail = c.get("detail").and_then(|v| v.as_str()).unwrap_or("");
            println!("  [{status:4}] {id}: {detail}");
        }
    }
    if let Some(steps) = report.get("next_steps").and_then(|v| v.as_array()) {
        if !steps.is_empty() {
            println!("Next Steps:");
            for (idx, s) in steps.iter().enumerate() {
                if let Some(txt) = s.as_str() {
                    println!("  {}. {txt}", idx + 1);
                }
            }
        }
    }
}

