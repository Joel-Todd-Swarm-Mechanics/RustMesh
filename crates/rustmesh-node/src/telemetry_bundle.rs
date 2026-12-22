//! Verbose cross-OS hardware, firmware, driver, engine, and live mesh telemetry bundle collector
//! (`rustmesh-node telemetry-bundle`) for cloud/multi-OS fleet verification, offline bug hunting,
//! and zero-PII public proof receipts (GitHub Hardware Leaderboard & X demos).

use std::path::Path;
use std::time::{Duration, Instant};

use rustmesh_core::{probe_llama_binary_version, utc_now};
use rustmesh_hw::synthesize_accelerator_tuning;
use serde_json::{json, Value};
use sysinfo::System;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::local_engines::{resolve_llama_server_binary, resolve_rpc_server_binary};
use crate::probe::{binary_available, probe_local_hardware, run_windowless_capture};

/// Runs `rustmesh-node telemetry-bundle [--out <dir>] [--daemon 127.0.0.1:11435] [--concurrency 100] [--model <alias>] [--run-inference] [--json]`.
pub async fn run_telemetry_bundle_cli(
    args: &[String],
    doctor_report: Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = parse_str(args, "--out")
        .unwrap_or_else(|| "rustmesh-telemetry-bundle".to_string());
    let daemon = parse_str(args, "--daemon")
        .unwrap_or_else(|| "127.0.0.1:11435".to_string());
    let daemon_clean = daemon
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/')
        .to_string();
    let concurrency: usize = parse_str(args, "--concurrency")
        .and_then(|s| s.parse().ok())
        .unwrap_or(100)
        .clamp(1, 256);
    let model = parse_str(args, "--model");
    let run_inference = args.iter().any(|a| a == "--run-inference") || model.is_some();
    let as_json = args.iter().any(|a| a == "--json");

    let collected_at = utc_now();
    let os_fingerprint = collect_os_kernel_fingerprint();
    let hw = probe_local_hardware(85);
    let tuning = synthesize_accelerator_tuning(&hw.gpu_model, hw.total_vram_or_uma_mib, &hw.os_family);
    let firmware_dump = collect_firmware_and_driver_dump();
    let engines_dump = collect_engine_versions_dump();

    // Live Hub / Daemon telemetry (optional: works standalone on headless peer nodes too!)
    let daemon_livez = http_get_json(&daemon_clean, "/livez", 2_000).await;
    let daemon_reachable = daemon_livez
        .as_ref()
        .and_then(|v| v.get("ok").and_then(Value::as_bool))
        .unwrap_or(false);

    let (runtime_tel, compute_state, mesh_peers, control_burst, inference_proof) = if daemon_reachable {
        let rt = http_get_json(&daemon_clean, "/v1/rustmesh/telemetry/runtime", 4_000).await;
        let cs = http_get_json(&daemon_clean, "/v1/rustmesh/compute-state", 4_000).await;
        let peers = http_get_json(&daemon_clean, "/v1/rustmesh/mesh/peers", 4_000).await;
        let burst = run_control_plane_burst(&daemon_clean, concurrency).await;
        let inf = if run_inference {
            let mdl = model.as_deref().unwrap_or("rustmesh-auto");
            Some(run_live_inference_proof(&daemon_clean, mdl).await)
        } else {
            None
        };
        (rt, cs, peers, Some(burst), inf)
    } else {
        (None, None, None, None, None)
    };

    let raw_bundle = json!({
        "schema": "rustmesh.telemetry_bundle.v1",
        "version": env!("CARGO_PKG_VERSION"),
        "collected_at_utc": collected_at,
        "os_and_kernel": os_fingerprint,
        "hardware_probe": hw,
        "auto_tuning": tuning,
        "doctor_report": doctor_report,
        "firmware_and_drivers": firmware_dump,
        "engines": engines_dump,
        "daemon_reachable": daemon_reachable,
        "daemon_livez": daemon_livez,
        "daemon_runtime_telemetry": runtime_tel,
        "daemon_compute_state": compute_state,
        "daemon_mesh_peers": mesh_peers,
        "control_plane_burst": control_burst,
        "live_inference_proof": inference_proof,
    });

    let public_receipt = build_zero_pii_public_receipt(&raw_bundle);
    let public_card_md = render_public_proof_card_md(&public_receipt);

    let out_path = Path::new(&out_dir);
    std::fs::create_dir_all(out_path)?;
    let raw_file = out_path.join("raw_telemetry_local.json");
    let pub_json_file = out_path.join("public_proof_receipt.json");
    let pub_md_file = out_path.join("public_proof_card.md");
    std::fs::write(&raw_file, serde_json::to_string_pretty(&raw_bundle)?)?;
    std::fs::write(&pub_json_file, serde_json::to_string_pretty(&public_receipt)?)?;
    std::fs::write(&pub_md_file, &public_card_md)?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": true,
                "out_dir": out_path.display().to_string(),
                "raw_telemetry_local": raw_file.display().to_string(),
                "public_proof_receipt": pub_json_file.display().to_string(),
                "public_proof_card_md": pub_md_file.display().to_string(),
                "public_receipt": public_receipt,
            }))?
        );
    } else {
        println!("{public_card_md}");
        println!("Saved full verbose offline telemetry : {}", raw_file.display());
        println!("Saved zero-PII public proof receipt  : {}", pub_json_file.display());
        println!("Saved shareable Markdown proof card  : {}", pub_md_file.display());
    }
    Ok(())
}

fn parse_str(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

/// Captures exact OS distro, kernel release, architecture, CPU cores, and RAM across Windows/Linux/macOS.
pub fn collect_os_kernel_fingerprint() -> Value {
    let mut sys = System::new_all();
    sys.refresh_memory();
    let total_ram_mib = sys.total_memory() / (1024 * 1024);
    let avail_ram_mib = sys.available_memory() / (1024 * 1024);
    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .unwrap_or_default();
    let logical_cores = sys.cpus().len();
    let os_long = System::long_os_version().unwrap_or_else(|| std::env::consts::OS.to_string());
    let kernel = System::kernel_version().unwrap_or_default();

    let linux_distro_pretty = if cfg!(target_os = "linux") {
        std::fs::read_to_string("/etc/os-release")
            .ok()
            .and_then(|raw| {
                raw.lines()
                    .find(|l| l.starts_with("PRETTY_NAME="))
                    .map(|l| l.trim_start_matches("PRETTY_NAME=").trim_matches('"').to_string())
            })
    } else {
        None
    };

    let macos_sw_vers = if cfg!(target_os = "macos") {
        run_windowless_capture("sw_vers", &[]).map(|s| s.trim().to_string())
    } else {
        None
    };

    json!({
        "os_family": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "os_long_version": os_long,
        "linux_distro_pretty": linux_distro_pretty,
        "macos_sw_vers": macos_sw_vers,
        "kernel_version": kernel,
        "cpu_brand": cpu_brand,
        "logical_cores": logical_cores,
        "total_ram_mib": total_ram_mib,
        "available_ram_mib": avail_ram_mib,
    })
}

/// Captures raw vendor driver, VBIOS/firmware, ECC, ReBAR, ROCm, and Apple Silicon sysctl facts.
pub fn collect_firmware_and_driver_dump() -> Value {
    let nvidia_smi_csv = run_windowless_capture(
        "nvidia-smi",
        &[
            "--query-gpu=index,name,driver_version,vbios_version,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,ecc.mode.current,memory.total,memory.free,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader",
        ],
    )
    .map(|s| {
        s.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect::<Vec<_>>()
    })
    .unwrap_or_default();

    let linux_nvidia_proc = if cfg!(target_os = "linux") {
        std::fs::read_to_string("/proc/driver/nvidia/version")
            .ok()
            .map(|s| s.trim().to_string())
    } else {
        None
    };
    let linux_gsp_param = if cfg!(target_os = "linux") {
        std::fs::read_to_string("/sys/module/nvidia/parameters/NVreg_EnableGpuFirmware")
            .ok()
            .map(|s| s.trim().to_string())
    } else {
        None
    };

    let rocm_version = if cfg!(target_os = "linux") {
        std::fs::read_to_string("/opt/rocm/.info/version")
            .ok()
            .map(|s| s.trim().to_string())
            .or_else(|| run_windowless_capture("amd-smi", &["version"]).map(|s| s.trim().to_string()))
    } else {
        run_windowless_capture("amd-smi", &["version"]).map(|s| s.trim().to_string())
    };
    let rocm_smi_summary = run_windowless_capture(
        "rocm-smi",
        &["--showdriverversion", "--showproductname", "--showvbios", "--json"],
    )
    .and_then(|s| serde_json::from_str::<Value>(&s).ok());

    let intel_xpu_discovery = run_windowless_capture("xpu-smi", &["discovery", "-j"])
        .and_then(|s| serde_json::from_str::<Value>(&s).ok());

    let macos_hw_model = if cfg!(target_os = "macos") {
        run_windowless_capture("sysctl", &["-n", "hw.model"]).map(|s| s.trim().to_string())
    } else {
        None
    };
    let macos_wired_limit_mb = if cfg!(target_os = "macos") {
        run_windowless_capture("sysctl", &["-n", "iogpu.wired_limit_mb"])
            .and_then(|s| s.trim().parse::<u64>().ok())
    } else {
        None
    };
    let macos_thermal_level = if cfg!(target_os = "macos") {
        run_windowless_capture("sysctl", &["-n", "machdep.xcpm.cpu_thermal_level"])
            .and_then(|s| s.trim().parse::<u32>().ok())
    } else {
        None
    };

    json!({
        "nvidia_smi_rows": nvidia_smi_csv,
        "linux_nvidia_proc_version": linux_nvidia_proc,
        "linux_gsp_firmware_param": linux_gsp_param,
        "rocm_version": rocm_version,
        "rocm_smi_summary": rocm_smi_summary,
        "intel_xpu_discovery": intel_xpu_discovery,
        "macos_hw_model": macos_hw_model,
        "macos_iogpu_wired_limit_mb": macos_wired_limit_mb,
        "macos_thermal_level": macos_thermal_level,
    })
}

fn collect_engine_versions_dump() -> Value {
    let llama_info = resolve_llama_server_binary().map(|p| probe_llama_binary_version(&p));
    let rpc_present = resolve_rpc_server_binary().is_some();
    let magnitude_ver = if binary_available("magnitude") {
        run_windowless_capture("magnitude", &["--version"]).map(|s| s.trim().to_string())
    } else {
        None
    };
    json!({
        "llama_server_build": llama_info.as_ref().and_then(|i| i.build_number),
        "llama_server_version_line": llama_info.as_ref().map(|i| i.raw_version_line.clone()),
        "ggml_rpc_server_available": rpc_present,
        "magnitude_version": magnitude_ver,
        "mistralrs_available": binary_available("mistralrs-server"),
        "ik_llama_available": binary_available("ik-llama-server"),
    })
}

async fn http_get_json(daemon: &str, path: &str, timeout_ms: u64) -> Option<Value> {
    let mut stream = tokio::time::timeout(
        Duration::from_millis(timeout_ms),
        TcpStream::connect(daemon),
    )
    .await
    .ok()?
    .ok()?;
    let req = format!("GET {path} HTTP/1.1\r\nHost: {daemon}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.ok()?;
    let mut buf = Vec::with_capacity(8_192);
    let _ = tokio::time::timeout(
        Duration::from_millis(timeout_ms),
        stream.take(2 * 1024 * 1024).read_to_end(&mut buf),
    )
    .await;
    let txt = String::from_utf8_lossy(&buf);
    let body = txt
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .or_else(|| txt.split_once("\n\n").map(|(_, b)| b))?;
    serde_json::from_str::<Value>(body.trim()).ok()
}

async fn run_control_plane_burst(daemon: &str, concurrency: usize) -> Value {
    let livez_before = http_get_json(daemon, "/livez", 2_000)
        .await
        .unwrap_or_else(|| json!({}));
    let stalls_before = livez_before
        .get("event_loop_stalls_over_50ms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let addr = daemon.to_string();
        handles.push(tokio::spawn(async move {
            let s0 = Instant::now();
            let res = http_get_json(&addr, "/livez", 3_000).await;
            let ok = res
                .as_ref()
                .and_then(|v| v.get("ok").and_then(Value::as_bool))
                .unwrap_or(false);
            (ok, s0.elapsed().as_millis() as u64)
        }));
    }
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut latencies = Vec::with_capacity(concurrency);
    for h in handles {
        match h.await {
            Ok((true, ms)) => {
                succeeded += 1;
                latencies.push(ms);
            }
            _ => failed += 1,
        }
    }
    let wall_ms = t0.elapsed().as_millis().max(1) as u64;
    latencies.sort_unstable();
    let pct = |p: usize| -> u64 {
        if latencies.is_empty() {
            0
        } else {
            latencies[((latencies.len().saturating_sub(1)) * p) / 100]
        }
    };
    let livez_after = http_get_json(daemon, "/livez", 2_000)
        .await
        .unwrap_or_else(|| json!({}));
    let stalls_after = livez_after
        .get("event_loop_stalls_over_50ms")
        .and_then(Value::as_u64)
        .unwrap_or(stalls_before);
    let burst_stalls = stalls_after.saturating_sub(stalls_before);
    json!({
        "concurrency": concurrency,
        "succeeded": succeeded,
        "failed": failed,
        "wall_ms": wall_ms,
        "req_per_sec": ((concurrency as f64 / (wall_ms as f64 / 1000.0)) * 10.0).round() / 10.0,
        "p50_ms": pct(50),
        "p95_ms": pct(95),
        "p99_ms": pct(99),
        "livez_max_us": livez_after.get("livez_max_us").and_then(Value::as_u64),
        "event_loop_stalls_during_burst": burst_stalls,
        "event_loop_stalls_lifetime": stalls_after,
        "gate_passed": failed == 0 && burst_stalls == 0,
    })
}

async fn run_live_inference_proof(daemon: &str, model: &str) -> Value {
    let body_str = json!({
        "model": model,
        "messages": [
            {"role": "user", "content": "Reply with one concise sentence confirming distributed inference is operational."}
        ],
        "max_tokens": 48,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let t0 = Instant::now();
    let Ok(Ok(mut stream)) = tokio::time::timeout(
        Duration::from_secs(5),
        TcpStream::connect(daemon),
    )
    .await
    else {
        return json!({"ok": false, "error": "daemon_connect_failed"});
    };
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {daemon}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body_str.len(),
        body_str
    );
    if stream.write_all(req.as_bytes()).await.is_err() {
        return json!({"ok": false, "error": "write_failed"});
    }
    let mut buf = Vec::with_capacity(16_384);
    let _ = tokio::time::timeout(
        Duration::from_secs(120),
        stream.take(2 * 1024 * 1024).read_to_end(&mut buf),
    )
    .await;
    let elapsed_ms = t0.elapsed().as_millis().max(1) as u64;
    let txt = String::from_utf8_lossy(&buf);
    let (hdrs, body) = txt
        .split_once("\r\n\r\n")
        .or_else(|| txt.split_once("\n\n"))
        .unwrap_or((&txt, ""));
    let status_code: u16 = hdrs
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let get_hdr = |key: &str| -> Option<String> {
        let kl = key.to_ascii_lowercase();
        hdrs.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().to_ascii_lowercase() == kl {
                Some(v.trim().to_string())
            } else {
                None
            }
        })
    };
    let parsed = serde_json::from_str::<Value>(body.trim()).unwrap_or_else(|_| json!({}));
    let comp_tokens = parsed
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let tok_s = if comp_tokens > 0 {
        ((comp_tokens as f64 / (elapsed_ms as f64 / 1000.0)) * 100.0).round() / 100.0
    } else {
        0.0
    };
    json!({
        "ok": status_code == 200 && comp_tokens > 0,
        "http_status": status_code,
        "requested_model": model,
        "resolved_model": get_hdr("x-rustmesh-resolved-model"),
        "execution_mode": get_hdr("x-rustmesh-execution-mode"),
        "routed_node_present": get_hdr("x-rustmesh-routed-node").is_some(),
        "completion_tokens": comp_tokens,
        "elapsed_ms": elapsed_ms,
        "effective_tok_s": tok_s,
    })
}

fn scrub_model_identifier_basename(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    Path::new(trimmed)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed)
        .to_string()
}

/// Builds a strictly zero-PII scrubbed public verification receipt (zero hostnames, IPs,
/// MAC addresses, usernames, or filesystem paths) safe for GitHub & X publication.
pub fn build_zero_pii_public_receipt(raw: &Value) -> Value {
    let os_family = raw.pointer("/os_and_kernel/os_family").and_then(Value::as_str).unwrap_or("unknown");
    let arch = raw.pointer("/os_and_kernel/arch").and_then(Value::as_str).unwrap_or("unknown");
    let distro = raw
        .pointer("/os_and_kernel/linux_distro_pretty")
        .and_then(Value::as_str)
        .or_else(|| raw.pointer("/os_and_kernel/os_long_version").and_then(Value::as_str))
        .unwrap_or(os_family);
    let kernel = raw.pointer("/os_and_kernel/kernel_version").and_then(Value::as_str).unwrap_or("");
    let ram_gb = ((raw.pointer("/os_and_kernel/total_ram_mib").and_then(Value::as_f64).unwrap_or(0.0) / 1024.0) * 10.0).round() / 10.0;
    let gpu = raw.pointer("/hardware_probe/gpu_model").and_then(Value::as_str).unwrap_or("unknown");
    let vendor = raw.pointer("/hardware_probe/accelerator_vendor").and_then(Value::as_str).unwrap_or("unknown");
    let vram_gb = ((raw.pointer("/hardware_probe/total_vram_or_uma_mib").and_then(Value::as_f64).unwrap_or(0.0) / 1024.0) * 10.0).round() / 10.0;
    let backend = raw.pointer("/auto_tuning/recommended_backend").and_then(Value::as_str).unwrap_or("unknown");
    let driver_stack = raw
        .pointer("/auto_tuning/recommended_driver_firmware/primary_driver_stack")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let peer_count = raw
        .pointer("/daemon_mesh_peers/peer_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let pooled_vram_gb = ((raw
        .pointer("/daemon_compute_state/total_pooled_healthy_vram_mib")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        / 1024.0)
        * 10.0)
        .round()
        / 10.0;

    // Extract driver + VBIOS version safely from first nvidia-smi CSV row without PCI bus/host PII
    let nvidia_driver_and_vbios = raw
        .pointer("/firmware_and_drivers/nvidia_smi_rows/0")
        .and_then(Value::as_str)
        .map(|row| {
            let cols: Vec<&str> = row.split(',').map(str::trim).collect();
            json!({
                "driver_version": cols.get(2).copied().unwrap_or(""),
                "vbios_version": cols.get(3).copied().unwrap_or(""),
                "pcie_gen": cols.get(5).copied().unwrap_or(""),
                "pcie_width": cols.get(6).copied().unwrap_or(""),
                "ecc_mode": cols.get(7).copied().unwrap_or(""),
            })
        });

    json!({
        "schema": "rustmesh.public_proof_receipt.v1",
        "rustmesh_version": raw.get("version").and_then(Value::as_str).unwrap_or(env!("CARGO_PKG_VERSION")),
        "verified_at_utc": raw.get("collected_at_utc").and_then(Value::as_str).unwrap_or(""),
        "pii_scrubbed": true,
        "platform": {
            "os_family": os_family,
            "arch": arch,
            "distro_or_os": distro,
            "kernel_version": kernel,
            "ram_gb": ram_gb,
        },
        "accelerator": {
            "vendor": vendor,
            "gpu_model": gpu,
            "vram_or_uma_gb": vram_gb,
            "recommended_backend": backend,
            "driver_stack": driver_stack,
            "nvidia_firmware_summary": nvidia_driver_and_vbios,
            "rocm_version": raw.pointer("/firmware_and_drivers/rocm_version"),
            "macos_hw_model": raw.pointer("/firmware_and_drivers/macos_hw_model"),
        },
        "engines": {
            "llama_server_build": raw.pointer("/engines/llama_server_build"),
            "ggml_rpc_server_available": raw.pointer("/engines/ggml_rpc_server_available"),
            "magnitude_version": raw.pointer("/engines/magnitude_version"),
            "mistralrs_available": raw.pointer("/engines/mistralrs_available"),
        },
        "mesh_summary": {
            "daemon_reachable": raw.get("daemon_reachable").and_then(Value::as_bool).unwrap_or(false),
            "connected_peers": peer_count,
            "pooled_healthy_vram_gb": pooled_vram_gb,
        },
        "control_plane_burst": raw.get("control_plane_burst"),
        "live_inference_proof": raw.get("live_inference_proof").map(|inf| {
            let mut clean = inf.clone();
            if let Some(obj) = clean.as_object_mut() {
                for key in ["requested_model", "resolved_model", "model"] {
                    if let Some(val) = obj.get(key).and_then(Value::as_str) {
                        let base = scrub_model_identifier_basename(val);
                        obj.insert(key.to_string(), json!(base));
                    }
                }
            }
            clean
        }),
    })
}

/// Renders a concise, zero-PII Markdown hardware proof card ready for GitHub or X posts.
pub fn render_public_proof_card_md(receipt: &Value) -> String {
    let ver = receipt
        .get("rustmesh_version")
        .and_then(Value::as_str)
        .unwrap_or(env!("CARGO_PKG_VERSION"));
    let os_str = receipt.pointer("/platform/distro_or_os").and_then(Value::as_str).unwrap_or("unknown");
    let arch = receipt.pointer("/platform/arch").and_then(Value::as_str).unwrap_or("unknown");
    let ram_gb = receipt.pointer("/platform/ram_gb").and_then(Value::as_f64).unwrap_or(0.0);
    let gpu = receipt.pointer("/accelerator/gpu_model").and_then(Value::as_str).unwrap_or("unknown");
    let vram_gb = receipt.pointer("/accelerator/vram_or_uma_gb").and_then(Value::as_f64).unwrap_or(0.0);
    let backend = receipt.pointer("/accelerator/recommended_backend").and_then(Value::as_str).unwrap_or("unknown");
    let peers = receipt.pointer("/mesh_summary/connected_peers").and_then(Value::as_u64).unwrap_or(0);
    let pooled = receipt.pointer("/mesh_summary/pooled_healthy_vram_gb").and_then(Value::as_f64).unwrap_or(0.0);
    let fw_summary = if let Some(nv) = receipt.pointer("/accelerator/nvidia_firmware_summary").filter(|v| !v.is_null()) {
        format!(
            "NVIDIA {} (VBIOS {}, PCIe Gen{} x{}, ECC {})",
            nv.get("driver_version").and_then(Value::as_str).unwrap_or("?"),
            nv.get("vbios_version").and_then(Value::as_str).unwrap_or("?"),
            nv.get("pcie_gen").and_then(Value::as_str).unwrap_or("?"),
            nv.get("pcie_width").and_then(Value::as_str).unwrap_or("?"),
            nv.get("ecc_mode").and_then(Value::as_str).unwrap_or("?"),
        )
    } else if let Some(rocm) = receipt.pointer("/accelerator/rocm_version").and_then(Value::as_str) {
        format!("AMD ROCm {rocm}")
    } else if let Some(mac) = receipt.pointer("/accelerator/macos_hw_model").and_then(Value::as_str) {
        format!("Apple Silicon ({mac})")
    } else {
        receipt
            .pointer("/accelerator/driver_stack")
            .and_then(Value::as_str)
            .unwrap_or("generic")
            .to_string()
    };
    let burst_line = if let Some(b) = receipt.get("control_plane_burst").filter(|v| !v.is_null()) {
        let burst_stalls = b
            .get("event_loop_stalls_during_burst")
            .or_else(|| b.get("event_loop_stalls_over_50ms"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        format!(
            "{}/{} OK in {} ms ({} req/s, p99 {} ms, {} burst stalls)",
            b.get("succeeded").and_then(Value::as_u64).unwrap_or(0),
            b.get("concurrency").and_then(Value::as_u64).unwrap_or(0),
            b.get("wall_ms").and_then(Value::as_u64).unwrap_or(0),
            b.get("req_per_sec").and_then(Value::as_f64).unwrap_or(0.0),
            b.get("p99_ms").and_then(Value::as_u64).unwrap_or(0),
            burst_stalls,
        )
    } else {
        "Standalone node probe (no Hub daemon targeted)".to_string()
    };
    let inf_row = if let Some(inf) = receipt.get("live_inference_proof").filter(|v| !v.is_null()) {
        let model = inf
            .get("requested_model")
            .or_else(|| inf.get("model"))
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let ok = inf.get("ok").and_then(Value::as_bool).unwrap_or(false);
        let wall = inf
            .get("elapsed_ms")
            .or_else(|| inf.get("wall_ms"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let tps = inf
            .get("effective_tok_s")
            .or_else(|| inf.get("approx_tok_per_sec"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        format!(
            "| **Inference Proof** | `{model}` ({}, {wall} ms, {tps:.1} tok/s) |\n",
            if ok { "PASS" } else { "FAIL" }
        )
    } else {
        String::new()
    };
    format!(
        "## RustMesh v{ver} Live Hardware & OS Proof Receipt\n\n\
         | Metric | Verified Value |\n\
         | :--- | :--- |\n\
         | **OS / Arch** | {os_str} (`{arch}`, {ram_gb:.1} GB RAM) |\n\
         | **Accelerator** | {gpu} ({vram_gb:.1} GB, backend `{backend}`) |\n\
         | **Driver / Firmware** | {fw_summary} |\n\
         | **Pooled Mesh** | {peers} peer(s), {pooled:.1} GB healthy pooled VRAM |\n\
         | **Stress Gate** | {burst_line} |\n\
         {inf_row}\
         | **Privacy** | Zero-PII scrubbed receipt (no hostnames, IPs, MACs, or local paths) |\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_proof_receipt_strips_pii_and_renders_markdown_card() {
        let raw = json!({
            "version": "2.3.0",
            "collected_at_utc": "2026-12-18T00:00:00Z",
            "os_and_kernel": {
                "os_family": "linux",
                "arch": "x86_64",
                "linux_distro_pretty": "Ubuntu 24.04.2 LTS",
                "kernel_version": "6.8.0-51-generic",
                "total_ram_mib": 65536
            },
            "hardware_probe": {
                "hostname": "SECRET-HOST-99",
                "accelerator_vendor": "amd",
                "gpu_model": "AMD Instinct MI300X",
                "total_vram_or_uma_mib": 196608
            },
            "auto_tuning": {
                "recommended_backend": "rocm",
                "recommended_driver_firmware": {
                    "primary_driver_stack": "ROCm 6.4+"
                }
            },
            "firmware_and_drivers": {
                "nvidia_smi_rows": [],
                "rocm_version": "6.4.2"
            },
            "engines": {
                "llama_server_build": 13360,
                "ggml_rpc_server_available": true
            },
            "daemon_reachable": true,
            "daemon_compute_state": { "total_pooled_healthy_vram_mib": 245760 },
            "daemon_mesh_peers": { "peer_count": 3, "remote_addr": "192.168.1.99:55123" },
            "control_plane_burst": {
                "concurrency": 100,
                "succeeded": 100,
                "failed": 0,
                "wall_ms": 24,
                "req_per_sec": 4166.7,
                "p99_ms": 18,
                "event_loop_stalls_over_50ms": 0,
                "gate_passed": true
            }
        });
        let receipt = build_zero_pii_public_receipt(&raw);
        let serialized = serde_json::to_string(&receipt).unwrap();
        assert!(!serialized.contains("SECRET-HOST-99"));
        assert!(!serialized.contains("192.168.1.99"));
        assert_eq!(receipt["pii_scrubbed"], json!(true));
        let md = render_public_proof_card_md(&receipt);
        assert!(md.contains("Ubuntu 24.04.2 LTS"));
        assert!(md.contains("AMD Instinct MI300X"));
        assert!(md.contains("100/100 OK"));
    }
}
