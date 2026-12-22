//! Deep endpoint chassis/motherboard/BIOS/CPU/RAM/SSD/NIC inventory & hardware bottleneck audit.

use std::path::Path;

use rustmesh_net::{
    discover_local_bind_ipv4s, is_tailscale_cgnat_ip, now_epoch_s, EndpointSystemInventory,
};
use serde_json::{json, Value};
use sysinfo::System;

use crate::local_engines::resolve_llama_server_binary;
use crate::probe::{run_windowless_capture, HardwareProbeSnapshot};
pub fn build_local_bottleneck_audit(hw: &HardwareProbeSnapshot) -> Value {
    let mut findings: Vec<Value> = Vec::new();
    let mut score: i32 = 100;

    // 1. Network link bottleneck (exact tiers for Cat 5, 1GbE, 2.4-2.5G Wi-Fi 6E/2.5GbE, 5-25GbE+)
    match hw.detected_link_mbps {
        Some(m) if m <= 100 => {
            score -= 35;
            findings.push(json!({
                "category": "network",
                "severity": "BOTTLENECK",
                "title": format!("Legacy 100 Mbps Cat 5 link detected ({m} Mbps)"),
                "action": "Swap to Cat 5e/6 (10x faster immediately) or a 10/25GbE SFP+ DAC pair for 100x-250x faster shard sync & RoCEv2 RDMA."
            }));
        }
        Some(m) if m <= 1_200 => {
            score -= 12;
            findings.push(json!({
                "category": "network",
                "severity": "ADVISORY",
                "title": format!("1 Gbps Ethernet link ({m} Mbps): great for local-serve, caps >24GB multi-GPU --rpc splits"),
                "action": "Keep single-GPU models in Local-Serve QUIC OpenAI mode (3x-4x faster than RPC0); upgrade to 10/25GbE SFP+ DAC when ready for 70B+ RDMA."
            }));
        }
        Some(m) if m < 5_000 => {
            score -= 4;
            findings.push(json!({
                "category": "network",
                "severity": "OPTIMAL",
                "title": format!("Multi-gigabit link ({m} Mbps: 2.5GbE / Wi-Fi 6E) ready for fast model sync & local-serve"),
                "action": "Optional: add 10/25GbE SFP+ DAC if doing frequent >40GB multi-GPU --rpc splits."
            }));
        }
        Some(m) => {
            findings.push(json!({
                "category": "network",
                "severity": "OPTIMAL",
                "title": format!("High-bandwidth physical link ({m} Mbps) ready for line-rate model sync & RDMA pipeline splits"),
                "action": "None needed."
            }));
        }
        None => {
            score -= 8;
            findings.push(json!({
                "category": "network",
                "severity": "ADVISORY",
                "title": "Physical Ethernet link speed undetected (likely Wi-Fi or Tailscale remote WAN)",
                "action": "Remote Tailscale uses adaptive MTU 1200+PMTUD automatically; use Local-Serve mode (not --rpc) over Wi-Fi/Tailscale."
            }));
        }
    }

    // 2. PCIe lane width classification (distinguishes laptop x8 wiring & desktop M.2 x8 bifurcation from real <= x4 riser chokes!)
    let low_gpu = hw.gpu_model.to_ascii_lowercase();
    let is_mobile_gpu =
        low_gpu.contains("laptop") || low_gpu.contains("mobile") || low_gpu.contains("max-q");
    if !is_mobile_gpu
        && hw.pcie_width_max >= 8
        && hw.pcie_width_cur > 0
        && hw.pcie_width_cur <= 4
    {
        score -= 15;
        findings.push(json!({
            "category": "pcie",
            "severity": "BOTTLENECK",
            "title": format!("GPU PCIe lanes severely restricted: running x{} (capable of x{} Gen{})", hw.pcie_width_cur, hw.pcie_width_max, hw.pcie_gen_max),
            "action": "Move GPU to the primary CPU-wired PCIe x16 slot or replace x1/x4 riser for 4x faster weight loading & CPU-MoE offload."
        }));
    } else if !is_mobile_gpu
        && hw.pcie_width_max >= 16
        && hw.pcie_width_cur > 0
        && hw.pcie_width_cur < hw.pcie_width_max
    {
        score -= 5;
        findings.push(json!({
            "category": "pcie",
            "severity": "ADVISORY",
            "title": format!("Static motherboard PCIe x{} lane bifurcation (zero stress degradation; max Gen{} x{}, likely shared with CPU M.2 slot)", hw.pcie_width_cur, hw.pcie_gen_max, hw.pcie_width_max),
            "action": "Optional: move secondary M.2 NVMe off CPU-shared PCIe lanes if you want full x16 host-to-GPU DMA bandwidth."
        }));
    } else if hw.pcie_width_max > 0 {
        findings.push(json!({
            "category": "pcie",
            "severity": "OPTIMAL",
            "title": format!("PCIe link width optimal (x{}, active max Gen{}, P8 idle Gen{})", hw.pcie_width_cur, hw.pcie_gen_max, hw.pcie_gen_cur),
            "action": "PCIe generation idles down to Gen1 in P8 power-save when unused and upshifts to max Gen in <100 us under load."
        }));
    }

    // 3. OS VRAM & Tensor Core efficiency (Windows WDDM vs Linux gpu-unlock)
    let is_unlockable_geforce = low_gpu.contains("3090")
        || low_gpu.contains("3080")
        || low_gpu.contains("3070")
        || low_gpu.contains("3060")
        || low_gpu.contains("4090")
        || low_gpu.contains("4080")
        || low_gpu.contains("4070");
    if hw.os_family == "windows" && is_unlockable_geforce {
        score -= 12;
        findings.push(json!({
            "category": "compute_memory",
            "severity": "ADVISORY",
            "title": format!("Windows WDDM overhead + stock GeForce half-rate Tensor cap on {}", hw.gpu_model),
            "action": "Dual-boot Linux + Zagitta/gpu-unlock to gain +25-55% FP16/BF16 Tensor prefill speed and reclaim +2-3 GB WDDM-reserved VRAM (zero VBIOS flash)."
        }));
    } else if hw.fp16_tensor_unlocked {
        findings.push(json!({
            "category": "compute_memory",
            "severity": "OPTIMAL",
            "title": format!("Full-rate FP16/BF16 Tensor Core unlock ACTIVE ({:.1} TFLOPS)", hw.fp16_tflops),
            "action": "Keep GPU <83C; RustMesh Lyapunov thermal guard is protecting clocks automatically."
        }));
    }

    // 4. Native CUDA vs Vulkan backend check
    let has_cuda_llama = resolve_llama_server_binary()
        .map(|p| p.to_string_lossy().to_ascii_lowercase().contains("cuda"))
        .unwrap_or(false);
    if hw.accelerator_vendor == "nvidia" && !has_cuda_llama {
        score -= 10;
        let cuda_sub = if cfg!(target_os = "windows") {
            "windows/cuda/"
        } else {
            "linux/cuda/ (or ~/.local/share/rustmesh/engine/cuda/)"
        };
        findings.push(json!({
            "category": "backend",
            "severity": "ADVISORY",
            "title": "Native CUDA llama-server not found in local cuda/ folder (falling back to Vulkan/RPC)",
            "action": format!("Bundle native CUDA llama-server + ggml-rpc-server in {cuda_sub} for +35-70% higher NVIDIA decode & prefill TPS.")
        }));
    }

    // 5. Thermal & Power limit check
    if hw.gpu_temp_c >= 78 {
        score -= 15;
        findings.push(json!({
            "category": "thermal",
            "severity": "BOTTLENECK",
            "title": format!("High GPU temperature ({}C) approaching 83C throttle ceiling", hw.gpu_temp_c),
            "action": "Increase fan curve, clean dust filters, or apply a slight undervolt (~875 mV) to hold boost clocks continuously."
        }));
    }
    if hw.gpu_power_max_w > 0 && hw.gpu_power_limit_w > 0 && hw.gpu_power_limit_w * 100 < hw.gpu_power_max_w * 75 {
        score -= 8;
        findings.push(json!({
            "category": "power",
            "severity": "ADVISORY",
            "title": format!("GPU power limit capped low ({}W / {}W max)", hw.gpu_power_limit_w, hw.gpu_power_max_w),
            "action": format!("Raise power limit closer to {}W (or 85-95% TDP for peak perf/watt) via nvidia-smi -pl.", hw.gpu_power_max_w)
        }));
    }

    // 6. Memory efficiency tip
    let free_ratio = if hw.total_vram_or_uma_mib > 0 {
        (hw.usable_vram_mib as f64) / (hw.total_vram_or_uma_mib as f64)
    } else {
        0.0
    };
    if free_ratio < 0.55 {
        score -= 10;
        findings.push(json!({
            "category": "memory",
            "severity": "ADVISORY",
            "title": format!("Only {:.0}% of total VRAM ({} / {} MiB) is currently free for RustMesh", free_ratio * 100.0, hw.usable_vram_mib, hw.total_vram_or_uma_mib),
            "action": "Close idle GPU apps or switch KV cache from f16 -> q8_0/q4_0 to recover 50-75% KV memory."
        }));
    }

    json!({
        "ok": true,
        "hostname": hw.hostname,
        "gpu_model": hw.gpu_model,
        "os_family": hw.os_family,
        "efficiency_score": score.clamp(0, 100),
        "usable_vram_mib": hw.usable_vram_mib,
        "total_vram_mib": hw.total_vram_or_uma_mib,
        "pcie_link": if hw.pcie_width_max > 0 {
            format!("Gen{} x{} (max Gen{} x{})", hw.pcie_gen_cur, hw.pcie_width_cur, hw.pcie_gen_max, hw.pcie_width_max)
        } else {
            "n/a".to_string()
        },
        "power_limit": if hw.gpu_power_max_w > 0 {
            format!("{}W / {}W max", hw.gpu_power_limit_w, hw.gpu_power_max_w)
        } else {
            "n/a".to_string()
        },
        "detected_link_mbps": hw.detected_link_mbps,
        "findings": findings,
    })
}

/// Collects deep chassis, motherboard, BIOS, CPU, RAM, OS, disk, GPU driver, power plan,
/// auto-start service, and cached-GGUF-shard inventory directly inside `rustmesh-node` so the
/// Hub can inspect ANY Windows/Linux/macOS peer over 0.38ms encrypted QUIC (zero WinRM/SSH/PsExec!).
pub fn collect_endpoint_system_inventory(models_cache_dir: &Path) -> EndpointSystemInventory {
    let mut sys = System::new_all();
    sys.refresh_memory();
    sys.refresh_cpu_all();

    let cpu_model = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| std::env::consts::ARCH.to_string());
    let cpu_logical_cores = sys.cpus().len() as u32;
    let total_ram_mib = sys.total_memory() / (1024 * 1024);
    let free_ram_mib = sys.available_memory() / (1024 * 1024);
    let uptime_secs = System::uptime();

    let gpu_driver_version = detect_vendor_gpu_driver_version();

    let tailscale_ipv4 = discover_local_bind_ipv4s()
        .into_iter()
        .find(|ip| is_tailscale_cgnat_ip(*ip))
        .map(|ip| ip.to_string());

    let mut cached_gguf_shards = Vec::new();
    if let Ok(entries) = std::fs::read_dir(models_cache_dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_file()
                && p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    cached_gguf_shards.push(name.to_string());
                }
            }
        }
    }
    cached_gguf_shards.sort();

    let mut inv = EndpointSystemInventory {
        manufacturer: "Unknown".to_string(),
        chassis_model: "Unknown".to_string(),
        motherboard_manufacturer: "Unknown".to_string(),
        motherboard_product: "Unknown".to_string(),
        bios_version: "Unknown".to_string(),
        cpu_model,
        cpu_logical_cores,
        total_ram_mib,
        free_ram_mib,
        os_name_and_version: format!(
            "{} {}",
            System::name().unwrap_or_else(|| std::env::consts::OS.to_string()),
            System::os_version().unwrap_or_default()
        )
        .trim()
        .to_string(),
        uptime_secs,
        gpu_driver_version,
        power_plan_and_psu_note: "Unknown".to_string(),
        auto_start_status: "Unknown".to_string(),
        tailscale_ipv4,
        shard_cache_free_gb: 0.0,
        cached_gguf_shards,
        active_nics: Vec::new(),
        collected_at_epoch_s: now_epoch_s(),
    };

    #[cfg(target_os = "windows")]
    {
        let drive_letter = models_cache_dir
            .to_string_lossy()
            .chars()
            .next()
            .filter(|c| c.is_ascii_alphabetic())
            .unwrap_or('C');
        let ps = format!(
            "$cs=Get-CimInstance Win32_ComputerSystem -EA SilentlyContinue; \
             $bb=Get-CimInstance Win32_BaseBoard -EA SilentlyContinue; \
             $bi=Get-CimInstance Win32_BIOS -EA SilentlyContinue; \
             $os=Get-CimInstance Win32_OperatingSystem -EA SilentlyContinue; \
             $psch=(powercfg /getactivescheme 2>$null) -join ' '; \
             $tsk=(Get-ScheduledTask -TaskName 'RustMesh-Node-AutoStart' -EA SilentlyContinue); \
             $tstate=if($tsk){{[string]$tsk.State}}else{{'NotInstalled'}}; \
             $drv=(Get-PSDrive -Name '{drive_letter}' -EA SilentlyContinue); \
             $freeGb=if($drv){{[math]::Round($drv.Free/1GB,1)}}else{{0}}; \
             $nics=@(Get-NetAdapter -Physical -EA SilentlyContinue | Where-Object {{$_.Status -eq 'Up'}} | ForEach-Object {{ \"$($_.Name): $([math]::Round($_.Speed/1000000))Mbps ($($_.InterfaceDescription))\" }}); \
             [pscustomobject]@{{ \
               mfr=$cs.Manufacturer; mdl=$cs.Model; \
               bmfr=$bb.Manufacturer; bprd=$bb.Product; \
               bios=$bi.SMBIOSBIOSVersion; \
               os=\"$($os.Caption) ($($os.Version))\"; \
               pwr=$psch; task=$tstate; free_gb=$freeGb; nics=$nics \
             }} | ConvertTo-Json -Compress"
        );
        if let Some(raw) = run_windowless_capture("powershell", &["-NoProfile", "-Command", &ps]) {
            if let Ok(v) = serde_json::from_str::<Value>(raw.trim()) {
                if let Some(s) = v.get("mfr").and_then(Value::as_str).filter(|x| !x.trim().is_empty()) {
                    inv.manufacturer = s.trim().to_string();
                }
                if let Some(s) = v.get("mdl").and_then(Value::as_str).filter(|x| !x.trim().is_empty()) {
                    inv.chassis_model = s.trim().to_string();
                }
                if let Some(s) = v.get("bmfr").and_then(Value::as_str).filter(|x| !x.trim().is_empty()) {
                    inv.motherboard_manufacturer = s.trim().to_string();
                }
                if let Some(s) = v.get("bprd").and_then(Value::as_str).filter(|x| !x.trim().is_empty()) {
                    inv.motherboard_product = s.trim().to_string();
                }
                if let Some(s) = v.get("bios").and_then(Value::as_str).filter(|x| !x.trim().is_empty()) {
                    inv.bios_version = s.trim().to_string();
                }
                if let Some(s) = v.get("os").and_then(Value::as_str).filter(|x| !x.trim().is_empty()) {
                    inv.os_name_and_version = s.trim().to_string();
                }
                if let Some(s) = v.get("pwr").and_then(Value::as_str).filter(|x| !x.trim().is_empty()) {
                    inv.power_plan_and_psu_note = s.trim().to_string();
                }
                if let Some(s) = v.get("task").and_then(Value::as_str).filter(|x| !x.trim().is_empty()) {
                    inv.auto_start_status = format!("ScheduledTask:{s}");
                }
                if let Some(g) = v.get("free_gb").and_then(Value::as_f64) {
                    inv.shard_cache_free_gb = g;
                }
                if let Some(arr) = v.get("nics").and_then(Value::as_array) {
                    inv.active_nics = arr
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect();
                } else if let Some(single) = v.get("nics").and_then(Value::as_str) {
                    inv.active_nics = vec![single.to_string()];
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let rd = |p: &str| std::fs::read_to_string(p).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        if let Some(s) = rd("/sys/devices/virtual/dmi/id/sys_vendor") { inv.manufacturer = s; }
        if let Some(s) = rd("/sys/devices/virtual/dmi/id/product_name") { inv.chassis_model = s; }
        if let Some(s) = rd("/sys/devices/virtual/dmi/id/board_vendor") { inv.motherboard_manufacturer = s; }
        if let Some(s) = rd("/sys/devices/virtual/dmi/id/board_name") { inv.motherboard_product = s; }
        if let Some(s) = rd("/sys/devices/virtual/dmi/id/bios_version") { inv.bios_version = s; }
        inv.power_plan_and_psu_note = detect_linux_power_supply_note();
        inv.auto_start_status = run_windowless_capture("systemctl", &["--user", "is-active", "rustmesh-node.service"])
            .filter(|s| s.trim() == "active")
            .or_else(|| run_windowless_capture("systemctl", &["is-active", "rustmesh-node.service"]))
            .map(|s| format!("systemd:{}", s.trim()))
            .unwrap_or_else(|| "systemd:NotInstalled".to_string());
        // Populate Linux shard-cache free disk space via unified ancestor-safe probe (handles not-yet-created cache dirs).
        inv.shard_cache_free_gb =
            (crate::hardening::probe_disk_free_gb(models_cache_dir) * 10.0).round() / 10.0;
        if let Ok(entries) = std::fs::read_dir("/sys/class/net") {
            let mut nics = Vec::new();
            for entry in entries.flatten() {
                let iface = entry.file_name().to_string_lossy().to_string();
                if iface == "lo" {
                    continue;
                }
                let oper = rd(&format!("/sys/class/net/{iface}/operstate")).unwrap_or_default();
                if !oper.eq_ignore_ascii_case("up") {
                    continue;
                }
                let speed_mbps = rd(&format!("/sys/class/net/{iface}/speed"))
                    .and_then(|s| s.parse::<i64>().ok())
                    .filter(|&v| v > 0);
                let label = match speed_mbps {
                    Some(mbps) => format!("{iface}: {mbps}Mbps (Linux)"),
                    None => format!("{iface}: up (Linux)"),
                };
                nics.push(label);
            }
            nics.sort();
            inv.active_nics = nics;
        }
    }

    #[cfg(target_os = "macos")]
    {
        inv.manufacturer = "Apple Inc.".to_string();
        if let Some(s) = run_windowless_capture("sysctl", &["-n", "hw.model"]) {
            inv.chassis_model = s.trim().to_string();
        }
        inv.power_plan_and_psu_note = detect_macos_power_source_note();
        inv.auto_start_status = run_windowless_capture("launchctl", &["list", "com.rustmesh.node"])
            .map(|_| "launchd:Active".to_string())
            .unwrap_or_else(|| "launchd:NotInstalled".to_string());
        inv.shard_cache_free_gb =
            (crate::hardening::probe_disk_free_gb(models_cache_dir) * 10.0).round() / 10.0;
        if let Some(raw_ifc) = run_windowless_capture("ifconfig", &[]) {
            inv.active_nics = crate::probe::format_macos_active_nics(&raw_ifc);
        }
    }

    inv
}

fn detect_vendor_gpu_driver_version() -> String {
    if let Some(ver) = run_windowless_capture(
        "nvidia-smi",
        &["--query-gpu=driver_version", "--format=csv,noheader"],
    )
    .and_then(|s| s.lines().next().map(|l| l.trim().to_string()))
    .filter(|s| !s.is_empty())
    {
        return format!("NVIDIA {ver}");
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = std::fs::read_to_string("/proc/driver/nvidia/version") {
            if let Some(line) = raw.lines().next() {
                if let Some(ver) = line
                    .split_whitespace()
                    .find(|tok| tok.chars().next().is_some_and(|c| c.is_ascii_digit()) && tok.contains('.'))
                {
                    return format!("NVIDIA {ver}");
                }
            }
        }
        if let Ok(raw) = std::fs::read_to_string("/opt/rocm/.info/version") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return format!("AMD ROCm {trimmed}");
            }
        }
        if let Some(ver) = run_windowless_capture("rocm-smi", &["--showdriverversion", "--csv"])
            .and_then(|s| {
                s.lines()
                    .skip(1)
                    .find_map(|l| l.split(',').nth(1).map(|v| v.trim().to_string()))
            })
            .filter(|s| !s.is_empty())
        {
            return format!("AMD amdgpu {ver}");
        }
        for (label, path) in [
            ("Intel xe", "/sys/module/xe/version"),
            ("Intel i915", "/sys/module/i915/version"),
        ] {
            if let Ok(raw) = std::fs::read_to_string(path) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    return format!("{label} {trimmed}");
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(ver) = run_windowless_capture("sw_vers", &["-productVersion"])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            format!("Apple Metal (macOS {ver})")
        } else {
            "Apple Metal".to_string()
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        "n/a".to_string()
    }
}

#[cfg(target_os = "linux")]
fn detect_linux_power_supply_note() -> String {
    let Ok(entries) = std::fs::read_dir("/sys/class/power_supply") else {
        return "Unavailable".to_string();
    };
    let mut ac_online: Option<bool> = None;
    let mut battery_note: Option<String> = None;
    for entry in entries.flatten() {
        let dir = entry.path();
        let kind = std::fs::read_to_string(dir.join("type"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if kind == "mains" || kind == "usb" {
            if let Ok(raw) = std::fs::read_to_string(dir.join("online")) {
                let on = raw.trim() == "1";
                ac_online = Some(ac_online.unwrap_or(false) || on);
            }
        } else if kind == "battery" {
            let status = std::fs::read_to_string(dir.join("status"))
                .unwrap_or_default()
                .trim()
                .to_string();
            let cap = std::fs::read_to_string(dir.join("capacity"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let summary = match (status.is_empty(), cap) {
                (false, Some(c)) => format!("Battery ({status}, {c}%)"),
                (false, None) => format!("Battery ({status})"),
                (true, Some(c)) => format!("Battery ({c}%)"),
                (true, None) => "Battery".to_string(),
            };
            battery_note = Some(summary);
        }
    }
    match (ac_online, battery_note) {
        (Some(true), Some(bat)) => format!("AC Power ({bat})"),
        (Some(true), None) => "AC Power".to_string(),
        (Some(false), Some(bat)) => bat,
        (Some(false), None) => "AC Offline".to_string(),
        (None, Some(bat)) => bat,
        (None, None) => "Unavailable".to_string(),
    }
}

#[cfg(target_os = "macos")]
fn detect_macos_power_source_note() -> String {
    let Some(raw) = run_windowless_capture("pmset", &["-g", "ps"]) else {
        return "Unavailable".to_string();
    };
    let mut lines = raw.lines().map(str::trim).filter(|l| !l.is_empty());
    let first = lines.next().unwrap_or("");
    let source = if let Some((_, after)) = first.split_once('\'') {
        if let Some((quoted, _)) = after.split_once('\'') {
            quoted.trim()
        } else {
            first
        }
    } else {
        first
    };
    let bat_detail = lines.next().and_then(|l| {
        l.split('\t')
            .nth(1)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    });
    match (source.is_empty(), bat_detail) {
        (false, Some(det)) => format!("{source} ({det})"),
        (false, None) => source.to_string(),
        _ => "Unavailable".to_string(),
    }
}
