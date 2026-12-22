//! Native AMD GPU & Unified-Memory APU Telemetry Probing (`amd-smi`, `rocm-smi`, Linux sysfs/DRM,
//! and Windows WMI/DXGI/Vulkan fallback).
//!
//! Covers leading 2025-2027 AMD accelerators:
//! - **RDNA 4 (`gfx1201` / `gfx1200`):** Radeon AI PRO R9700 (32 GB), RX 9070 XT (16 GB), RX 9070 (16 GB), RX 9060 XT (16/8 GB)
//! - **Strix Halo / RDNA 3.5 UMA (`gfx1151`):** Ryzen AI Max+ 395 / Radeon 8060S (up to 128 GB LPDDR5X-8000 UMA)
//! - **Strix Point / RDNA 3.5 UMA (`gfx1150`):** Ryzen AI 9 HX 370 / Radeon 890M & 880M (`hip-strixpoint`, 128K context UMA)
//! - **RDNA 3 (`gfx1100` / `gfx1101`):** Radeon RX 7900 XTX (24 GB), RX 7900 XT (20 GB), RX 7900 GRE, PRO W7900 (48 GB)
//! - **CDNA 4 (`gfx950`) & CDNA 3 (`gfx942`):** Instinct MI355X/MI350X (288 GB HBM3e), MI325X (256 GB), MI300X (192 GB)
//! - **CDNA 1 (`gfx908`) & Vega 20 (`gfx906`):** Instinct MI100 (32 GB), MI50/MI60 (32 GB)

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AmdGpuTelemetry {
    pub device_name: String,
    pub gfx_arch: String,
    pub total_vram_mib: u64,
    pub used_vram_mib: u64,
    pub free_vram_mib: u64,
    pub gpu_util_pct: u32,
    pub gpu_temp_c: u32,
    pub gpu_power_w: u32,
    pub gpu_power_limit_w: u32,
    pub is_unified_memory_apu: bool,
    pub rocm_available: bool,
    pub vulkan_preferred_fallback: bool,
    pub mem_bandwidth_gbps: f64,
    pub fp16_tflops: f64,
    pub probe_source: String,
}

fn run_windowless(program: &str, args: &[&str]) -> Option<String> {
    crate::run_cli_probe_with_timeout(program, args, 2_000)
}

/// Maps an AMD marketing name or LLVM `gfx*` target to `(gfx_arch, mem_bw_gbps, fp16_tflops, is_uma)`.
pub fn classify_amd_specs(name_or_gfx: &str, total_ram_mib: u64) -> (&'static str, f64, f64, bool) {
    let low = name_or_gfx.to_ascii_lowercase();
    if low.contains("mi355") || low.contains("mi350") || low.contains("gfx950") {
        ("gfx950_cdna4", 8_000.0, 2_500.0, false)
    } else if low.contains("mi325") {
        ("gfx942_cdna3", 6_000.0, 1_307.0, false)
    } else if low.contains("mi300") || low.contains("gfx942") {
        ("gfx942_cdna3", 5_300.0, 1_307.0, false)
    } else if low.contains("mi250") || low.contains("mi210") || low.contains("gfx90a") {
        ("gfx90a_cdna2", 1_638.0, 383.0, false)
    } else if low.contains("mi100") || low.contains("gfx908") {
        ("gfx908_cdna1", 1_228.0, 184.6, false)
    } else if low.contains("mi50") || low.contains("mi60") || low.contains("gfx906") || low.contains("vega 20") {
        ("gfx906_vega20", 1_024.0, 26.8, false)
    } else if low.contains("8060s")
        || low.contains("8050s")
        || low.contains("ryzen ai max")
        || low.contains("strix halo")
        || low.contains("gfx1151")
    {
        // Strix Halo LPDDR5X-8000 quad-channel unified memory (~256 GB/s), up to 128 GB UMA
        let tflops = if low.contains("8050s") { 46.0 } else { 59.4 };
        let bw = if total_ram_mib >= 90_000 { 256.0 } else { 248.0 };
        ("gfx1151_strix_halo_uma", bw, tflops, true)
    } else if low.contains("890m")
        || low.contains("880m")
        || low.contains("strix point")
        || low.contains("gfx1150")
    {
        // Strix Point RDNA 3.5 LPDDR5X-7500/8000 UMA (Radeon 890M 16 CU / 880M 12 CU)
        let tflops = if low.contains("880m") { 11.2 } else { 14.8 };
        let bw = if low.contains("880m") { 112.0 } else { 120.0 };
        ("gfx1150_strix_point_uma", bw, tflops, true)
    } else if low.contains("r9700") || low.contains("9070 xt") || low.contains("gfx1201") {
        ("gfx1201_rdna4", 640.0, 194.0, false)
    } else if low.contains("9070") {
        ("gfx1201_rdna4", 640.0, 144.0, false)
    } else if low.contains("9060") || low.contains("gfx1200") {
        ("gfx1200_rdna4", 320.0, 102.0, false)
    } else if low.contains("w7900") || low.contains("7900 xtx") || low.contains("gfx1100") {
        ("gfx1100_rdna3", 960.0, 122.8, false)
    } else if low.contains("7900 xt") {
        ("gfx1100_rdna3", 800.0, 103.0, false)
    } else if low.contains("7900 gre") || low.contains("7800 xt") || low.contains("gfx1101") {
        ("gfx1101_rdna3", 624.0, 74.6, false)
    } else if low.contains("7700") || low.contains("7600") || low.contains("gfx1102") {
        ("gfx1102_rdna3", 432.0, 52.0, false)
    } else if low.contains("6950") || low.contains("6900") || low.contains("6800") || low.contains("gfx1030") {
        ("gfx1030_rdna2", 512.0, 46.0, false)
    } else {
        ("amd_radeon_generic", 448.0, 48.0, false)
    }
}

fn parse_json_u64_flexible(v: &serde_json::Value) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    if let Some(f) = v.as_f64() {
        if f.is_finite() && f >= 0.0 {
            return Some(f.round() as u64);
        }
    }
    if let Some(s) = v.as_str() {
        let trimmed = s.trim().trim_end_matches('%').trim();
        if let Ok(n) = trimmed.parse::<u64>() {
            return Some(n);
        }
        if let Ok(f) = trimmed.parse::<f64>() {
            if f.is_finite() && f >= 0.0 {
                return Some(f.round() as u64);
            }
        }
    }
    if let Some(inner) = v.get("value") {
        return parse_json_u64_flexible(inner);
    }
    None
}

fn parse_card_key_order(key: &str) -> Option<u32> {
    let low = key.trim().to_ascii_lowercase();
    let rest = low
        .strip_prefix("card")
        .or_else(|| low.strip_prefix("gpu"))?;
    rest.trim().parse::<u32>().ok()
}

fn compute_amd_safe_vram_mib(
    total_vram_mib: u64,
    used_vram_mib: u64,
    free_vram_mib: u64,
    is_uma: bool,
) -> u64 {
    let cap_mib = if is_uma {
        total_vram_mib
    } else if cfg!(target_os = "windows") {
        let ratio = if total_vram_mib <= 9_000 { 0.78 } else { 0.85 };
        ((total_vram_mib as f64) * ratio).round() as u64
    } else {
        ((total_vram_mib as f64) * 0.92).round() as u64
    };
    cap_mib.saturating_sub(used_vram_mib).min(free_vram_mib)
}

fn parse_single_amd_json_entry(
    index: u32,
    entry: &serde_json::Value,
    total_ram_mib: u64,
    system_driver_version: &str,
) -> Option<crate::GpuDeviceTelemetry> {
    if !entry.is_object() {
        return None;
    }
    let name = entry
        .get("asic")
        .and_then(|a| a.get("market_name"))
        .and_then(|v| v.as_str())
        .or_else(|| entry.get("Card Series").and_then(|v| v.as_str()))
        .or_else(|| entry.get("Card series").and_then(|v| v.as_str()))
        .or_else(|| entry.get("Card Model").and_then(|v| v.as_str()))
        .or_else(|| entry.get("market_name").and_then(|v| v.as_str()))
        .unwrap_or("AMD Radeon / Instinct GPU")
        .trim()
        .to_string();

    let gfx_hint = entry
        .get("asic")
        .and_then(|a| a.get("target_graphics_version"))
        .and_then(|v| v.as_str())
        .or_else(|| entry.get("GFX Version").and_then(|v| v.as_str()))
        .unwrap_or("");
    let combined_hint = format!("{name} {gfx_hint}");
    let (gfx_arch, _bw, _tflops, is_uma) = classify_amd_specs(&combined_hint, total_ram_mib);

    let vram_total_bytes = entry
        .get("VRAM Total Memory (B)")
        .and_then(parse_json_u64_flexible)
        .or_else(|| {
            entry
                .get("vram")
                .and_then(|v| v.get("total_vram").or_else(|| v.get("size")))
                .and_then(parse_json_u64_flexible)
                .map(|mb| mb.saturating_mul(1024 * 1024))
        })
        .or_else(|| {
            entry
                .get("mem_usage")
                .and_then(|v| v.get("total_vram"))
                .and_then(parse_json_u64_flexible)
                .map(|mb| mb.saturating_mul(1024 * 1024))
        })
        .unwrap_or(0);
    let vram_used_bytes = entry
        .get("VRAM Total Used Memory (B)")
        .and_then(parse_json_u64_flexible)
        .or_else(|| {
            entry
                .get("vram")
                .and_then(|v| v.get("used_vram"))
                .and_then(parse_json_u64_flexible)
                .map(|mb| mb.saturating_mul(1024 * 1024))
        })
        .or_else(|| {
            entry
                .get("mem_usage")
                .and_then(|v| v.get("used_vram"))
                .and_then(parse_json_u64_flexible)
                .map(|mb| mb.saturating_mul(1024 * 1024))
        })
        .unwrap_or(0);

    let total_vram_mib = if is_uma && vram_total_bytes / (1024 * 1024) < (total_ram_mib / 2) {
        // Strix Halo exposes unified GTT/UMA pool up to ~75% of system LPDDR5X
        ((total_ram_mib as f64) * 0.75).round() as u64
    } else if vram_total_bytes > 0 {
        vram_total_bytes / (1024 * 1024)
    } else {
        0
    };
    let used_vram_mib = (vram_used_bytes / (1024 * 1024)).min(total_vram_mib);
    let free_vram_mib = total_vram_mib.saturating_sub(used_vram_mib);
    let wddm_safe_mib = compute_amd_safe_vram_mib(total_vram_mib, used_vram_mib, free_vram_mib, is_uma);

    let gpu_temp_c = entry
        .get("Temperature (Sensor edge) (C)")
        .or_else(|| entry.get("Temperature (Sensor junction) (C)"))
        .or_else(|| {
            entry
                .get("temperature")
                .and_then(|t| t.get("edge").or_else(|| t.get("hotspot")))
        })
        .and_then(parse_json_u64_flexible)
        .map(|v| v as u32)
        .unwrap_or(0);

    let gpu_power_w = entry
        .get("Average Graphics Package Power (W)")
        .or_else(|| entry.get("Current Socket Graphics Package Power (W)"))
        .or_else(|| entry.get("power").and_then(|p| p.get("socket_power")))
        .and_then(parse_json_u64_flexible)
        .map(|v| v as u32)
        .unwrap_or(0);

    let power_limit_w = entry
        .get("Max Graphics Package Power (W)")
        .or_else(|| entry.get("power_cap"))
        .or_else(|| entry.get("power").and_then(|p| p.get("power_cap")))
        .and_then(parse_json_u64_flexible)
        .map(|v| v as u32)
        .unwrap_or(0);

    let gpu_util_pct = entry
        .get("GPU use (%)")
        .or_else(|| entry.get("usage").and_then(|u| u.get("gfx_activity")))
        .and_then(parse_json_u64_flexible)
        .map(|n| (n as u32).min(100))
        .unwrap_or(0);

    let utilization_mem_pct = entry
        .get("GPU memory use (%)")
        .or_else(|| entry.get("GPU Memory Allocated (VRAM%)"))
        .or_else(|| {
            entry
                .get("usage")
                .and_then(|u| u.get("umc_activity").or_else(|| u.get("mm_activity")))
        })
        .and_then(parse_json_u64_flexible)
        .map(|n| (n as u32).min(100))
        .unwrap_or_else(|| {
            used_vram_mib
                .saturating_mul(100)
                .checked_div(total_vram_mib)
                .unwrap_or(0) as u32
        });

    let pcie_width = entry
        .get("PCIe Link Width")
        .or_else(|| entry.get("pcie").and_then(|p| p.get("width")))
        .and_then(|v| {
            v.as_str()
                .and_then(|s| s.trim().trim_start_matches('x').parse::<u64>().ok())
                .or_else(|| parse_json_u64_flexible(v))
        })
        .map(|n| n as u32)
        .unwrap_or(0);

    let pcie_gen = entry
        .get("PCIe Link Speed")
        .or_else(|| entry.get("pcie").and_then(|p| p.get("speed")))
        .and_then(|v| {
            if let Some(s) = v.as_str() {
                crate::parse_linux_sysfs_pcie_speed_gen(s)
                    .or_else(|| s.trim().parse::<u32>().ok().filter(|&g| (1..=6).contains(&g)))
            } else {
                parse_json_u64_flexible(v).and_then(|n| {
                    if (1..=6).contains(&n) {
                        Some(n as u32)
                    } else {
                        crate::parse_linux_sysfs_pcie_speed_gen(&format!("{n}"))
                    }
                })
            }
        })
        .unwrap_or(0);

    let driver_version = entry
        .get("Driver version")
        .and_then(|v| v.as_str())
        .or_else(|| {
            entry
                .get("driver")
                .and_then(|d| d.get("version"))
                .and_then(|v| v.as_str())
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| system_driver_version.to_string());

    let explicit_idx = entry
        .get("gpu")
        .and_then(|v| v.as_u64())
        .map(|n| n as u32)
        .unwrap_or(index);

    Some(crate::GpuDeviceTelemetry {
        index: explicit_idx,
        name,
        vendor: "amd".to_string(),
        architecture: gfx_arch.to_string(),
        total_vram_mib,
        used_vram_mib,
        free_vram_mib,
        wddm_safe_mib,
        temperature_c: gpu_temp_c,
        power_draw_w: gpu_power_w,
        power_limit_w,
        utilization_gpu_pct: gpu_util_pct,
        utilization_mem_pct,
        pcie_gen,
        pcie_width,
        driver_version,
        thermal_throttling: gpu_temp_c >= 90,
    })
}

/// Parses ALL AMD GPUs from `amd-smi` JSON arrays/objects or `rocm-smi --json` card maps.
pub fn parse_all_rocm_or_amd_smi_json(
    raw: &str,
    total_ram_mib: u64,
) -> Vec<crate::GpuDeviceTelemetry> {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(arr) = val
        .as_array()
        .or_else(|| val.get("gpu_data").and_then(|g| g.as_array()))
    {
        for (idx, item) in arr.iter().enumerate() {
            if let Some(dev) = parse_single_amd_json_entry(idx as u32, item, total_ram_mib, "") {
                out.push(dev);
            }
        }
        return out;
    }
    if let Some(obj) = val.as_object() {
        let sys_drv = obj
            .get("system")
            .and_then(|s| s.get("Driver version"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let mut items: Vec<(u32, String, &serde_json::Value)> = Vec::new();
        for (pos, (k, v)) in obj.iter().enumerate() {
            if k.eq_ignore_ascii_case("system") || !v.is_object() {
                continue;
            }
            let ord = parse_card_key_order(k).unwrap_or(pos as u32);
            items.push((ord, k.clone(), v));
        }
        items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (idx, (_ord, _k, entry)) in items.into_iter().enumerate() {
            if let Some(mut dev) =
                parse_single_amd_json_entry(idx as u32, entry, total_ram_mib, &sys_drv)
            {
                dev.index = idx as u32;
                out.push(dev);
            }
        }
    }
    out
}

fn aggregate_amd_cards(
    cards: &[crate::GpuDeviceTelemetry],
    total_ram_mib: u64,
    rocm_available: bool,
    probe_source: &str,
) -> Option<AmdGpuTelemetry> {
    let first = cards.first()?;
    let count = cards.len();
    let all_same = cards.iter().all(|c| c.name == first.name);
    let device_name = if count == 1 {
        first.name.clone()
    } else if all_same {
        format!("{count}x {}", first.name)
    } else {
        cards
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>()
            .join(" + ")
    };
    let total_vram_mib: u64 = cards.iter().map(|c| c.total_vram_mib).sum();
    let used_vram_mib: u64 = cards.iter().map(|c| c.used_vram_mib).sum();
    let free_vram_mib: u64 = cards.iter().map(|c| c.free_vram_mib).sum();
    let gpu_util_pct = (cards
        .iter()
        .map(|c| c.utilization_gpu_pct as u64)
        .sum::<u64>()
        / (count as u64)) as u32;
    let gpu_temp_c = cards.iter().map(|c| c.temperature_c).max().unwrap_or(0);
    let gpu_power_w: u32 = cards.iter().map(|c| c.power_draw_w).sum();
    let gpu_power_limit_w: u32 = cards.iter().map(|c| c.power_limit_w).sum();

    let mut max_bw = 0.0_f64;
    let mut sum_tflops = 0.0_f64;
    let mut any_uma = false;
    for c in cards {
        let hint = format!("{} {}", c.name, c.architecture);
        let (_arch, bw, tflops, is_uma) = classify_amd_specs(&hint, total_ram_mib);
        max_bw = max_bw.max(bw);
        sum_tflops += tflops;
        if is_uma || c.architecture.contains("uma") {
            any_uma = true;
        }
    }
    let gfx_arch = if !first.architecture.is_empty() {
        first.architecture.clone()
    } else {
        classify_amd_specs(&first.name, total_ram_mib).0.to_string()
    };
    let vulkan_preferred = !rocm_available || gfx_arch.starts_with("gfx12");

    Some(AmdGpuTelemetry {
        device_name,
        gfx_arch,
        total_vram_mib,
        used_vram_mib,
        free_vram_mib,
        gpu_util_pct,
        gpu_temp_c,
        gpu_power_w,
        gpu_power_limit_w,
        is_unified_memory_apu: any_uma,
        rocm_available,
        vulkan_preferred_fallback: vulkan_preferred,
        mem_bandwidth_gbps: max_bw,
        fp16_tflops: (sum_tflops * 10.0).round() / 10.0,
        probe_source: probe_source.to_string(),
    })
}

/// Parses `amd-smi static --json` / `amd-smi metric --json` or `rocm-smi --showproductname --showmeminfo vram --json` output.
pub fn parse_rocm_or_amd_smi_json(raw: &str, total_ram_mib: u64) -> Option<AmdGpuTelemetry> {
    let cards = parse_all_rocm_or_amd_smi_json(raw, total_ram_mib);
    aggregate_amd_cards(&cards, total_ram_mib, true, "rocm_or_amd_smi")
}

fn read_amd_drm_hwmon(hwmon_dir: &std::path::Path) -> (Option<u32>, Option<u32>, Option<u32>) {
    let Ok(entries) = std::fs::read_dir(hwmon_dir) else {
        return (None, None, None);
    };
    for ent in entries.flatten() {
        let p = ent.path();
        let temp = std::fs::read_to_string(p.join("temp1_input"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|mc| (mc / 1000) as u32);
        let power = std::fs::read_to_string(p.join("power1_average"))
            .or_else(|_| std::fs::read_to_string(p.join("power1_input")))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|uw| (uw / 1_000_000) as u32);
        let cap = std::fs::read_to_string(p.join("power1_cap"))
            .or_else(|_| std::fs::read_to_string(p.join("power1_max")))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|uw| (uw / 1_000_000) as u32);
        if temp.is_some() || power.is_some() || cap.is_some() {
            return (temp, power, cap);
        }
    }
    (None, None, None)
}

/// Enumerates ALL AMD GPUs (`vendor == 0x1002`) under a Linux DRM root (normally `/sys/class/drm`),
/// reading per-card VRAM/GTT, `hwmon` temp/power/cap, `gpu_busy_percent`, `mem_busy_percent`,
/// and `current_link_speed`/`current_link_width`.
pub fn enumerate_amd_drm_from_root(
    drm_root: &std::path::Path,
    total_ram_mib: u64,
) -> Vec<crate::GpuDeviceTelemetry> {
    let Ok(entries) = std::fs::read_dir(drm_root) else {
        return Vec::new();
    };
    let mut cards: Vec<(u32, std::path::PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let fname = entry.file_name().to_string_lossy().to_string();
        if let Some(num_str) = fname.strip_prefix("card") {
            if !num_str.contains('-') {
                if let Ok(idx) = num_str.parse::<u32>() {
                    cards.push((idx, entry.path()));
                }
            }
        }
    }
    cards.sort_by_key(|(idx, _)| *idx);

    let driver_ver = std::fs::read_to_string("/sys/module/amdgpu/version")
        .ok()
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    let mut out = Vec::new();
    for (_card_num, card_path) in cards {
        let dev = card_path.join("device");
        let vendor = std::fs::read_to_string(dev.join("vendor"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if vendor != "0x1002" {
            continue;
        }
        let raw_product_name = std::fs::read_to_string(dev.join("product_name"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let total_bytes = std::fs::read_to_string(dev.join("mem_info_vram_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let gtt_total_mib = std::fs::read_to_string(dev.join("mem_info_gtt_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|b| b / (1024 * 1024))
            .unwrap_or(0);
        let carveout_vram_mib = total_bytes / (1024 * 1024);
        let probe_hint = raw_product_name.as_deref().unwrap_or("");
        let (_, _, _, hint_is_uma) = classify_amd_specs(probe_hint, total_ram_mib);
        // Linux AMD Strix Halo (gfx1151) & Strix Point (gfx1150) often expose a 512 MiB / 1 GiB
        // BIOS VRAM carveout while exposing 64-112 GiB unified memory via `mem_info_gtt_total`!
        let is_uma_drm = hint_is_uma || (carveout_vram_mib < 2_048 && gtt_total_mib >= 8_192);
        let total_vram_mib = if is_uma_drm {
            gtt_total_mib.max(total_ram_mib).max(carveout_vram_mib)
        } else {
            carveout_vram_mib
        };
        if total_vram_mib < 2_048 {
            continue;
        }
        let used_bytes = if is_uma_drm {
            std::fs::read_to_string(dev.join("mem_info_gtt_used"))
                .or_else(|_| std::fs::read_to_string(dev.join("mem_info_vram_used")))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0)
        } else {
            std::fs::read_to_string(dev.join("mem_info_vram_used"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };
        let used_vram_mib = (used_bytes / (1024 * 1024)).min(total_vram_mib);
        let free_vram_mib = total_vram_mib.saturating_sub(used_vram_mib);
        let name = raw_product_name
            .unwrap_or_else(|| format!("AMD Radeon GPU ({} GB)", total_vram_mib / 1024));
        let (gfx_arch, _bw, _tflops, is_uma_class) = classify_amd_specs(&name, total_ram_mib);
        let is_uma = is_uma_class || is_uma_drm;
        let wddm_safe_mib = if is_uma {
            let uma_cap = ((total_vram_mib as f64) * 0.75).round() as u64;
            uma_cap.saturating_sub(used_vram_mib).min(free_vram_mib)
        } else {
            compute_amd_safe_vram_mib(total_vram_mib, used_vram_mib, free_vram_mib, false)
        };
        let (hw_temp, hw_power, hw_cap) = read_amd_drm_hwmon(&dev.join("hwmon"));
        let gpu_busy = std::fs::read_to_string(dev.join("gpu_busy_percent"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|u| u.min(100))
            .unwrap_or(0);
        let mem_busy = std::fs::read_to_string(dev.join("mem_busy_percent"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|u| u.min(100))
            .unwrap_or_else(|| {
                used_vram_mib
                    .saturating_mul(100)
                    .checked_div(total_vram_mib)
                    .unwrap_or(0) as u32
            });
        let pcie_gen = std::fs::read_to_string(dev.join("current_link_speed"))
            .or_else(|_| std::fs::read_to_string(dev.join("max_link_speed")))
            .ok()
            .and_then(|s| crate::parse_linux_sysfs_pcie_speed_gen(&s))
            .unwrap_or(0);
        let pcie_width = std::fs::read_to_string(dev.join("current_link_width"))
            .or_else(|_| std::fs::read_to_string(dev.join("max_link_width")))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let temp_c = hw_temp.unwrap_or(0);
        out.push(crate::GpuDeviceTelemetry {
            index: out.len() as u32,
            name,
            vendor: "amd".to_string(),
            architecture: gfx_arch.to_string(),
            total_vram_mib,
            used_vram_mib,
            free_vram_mib,
            wddm_safe_mib,
            temperature_c: temp_c,
            power_draw_w: hw_power.unwrap_or(0),
            power_limit_w: hw_cap.unwrap_or(0),
            utilization_gpu_pct: gpu_busy,
            utilization_mem_pct: mem_busy,
            pcie_gen,
            pcie_width,
            driver_version: driver_ver.clone(),
            thermal_throttling: temp_c >= 90,
        });
    }
    out
}

#[cfg(any(target_os = "windows", test))]
pub(crate) fn parse_windows_amd_cim_json(
    raw: &str,
    total_ram_mib: u64,
) -> Vec<crate::GpuDeviceTelemetry> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return Vec::new();
    };
    let items: &[serde_json::Value] = if let Some(arr) = v.as_array() {
        arr.as_slice()
    } else if v.is_object() {
        std::slice::from_ref(&v)
    } else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let Some(name) = item
            .get("Name")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let (gfx_arch, _bw, _tflops, is_uma) = classify_amd_specs(name, total_ram_mib);
        // Win32_VideoController.AdapterRAM is uint32 (caps at 4 GiB); infer realistic VRAM from model
        let adapter_mib = item
            .get("AdapterRAM")
            .and_then(|n| n.as_u64())
            .unwrap_or(0)
            / (1024 * 1024);
        let inferred_mib = infer_amd_vram_mib(name, adapter_mib, total_ram_mib, is_uma);
        let used_mib = 0;
        let free_mib = inferred_mib;
        let wddm_safe_mib = compute_amd_safe_vram_mib(inferred_mib, used_mib, free_mib, is_uma);
        let driver_version = item
            .get("DriverVersion")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        let util_mem = 0;
        out.push(crate::GpuDeviceTelemetry {
            index: out.len() as u32,
            name: name.to_string(),
            vendor: "amd".to_string(),
            architecture: gfx_arch.to_string(),
            total_vram_mib: inferred_mib,
            used_vram_mib: used_mib,
            free_vram_mib: free_mib,
            wddm_safe_mib,
            temperature_c: 0,
            power_draw_w: 0,
            power_limit_w: 0,
            utilization_gpu_pct: 0,
            utilization_mem_pct: util_mem,
            pcie_gen: 0,
            pcie_width: 0,
            driver_version,
            thermal_throttling: false,
        });
    }
    out
}

fn probe_all_amd_gpus_with_meta(
    total_ram_mib: u64,
) -> (Vec<crate::GpuDeviceTelemetry>, bool, &'static str) {
    // 1. Classic `rocm-smi` JSON query FIRST because it returns live VRAM-used, temp, power & util
    // (whereas `amd-smi static --json` omits dynamic telemetry).
    if let Some(raw) = run_windowless(
        "rocm-smi",
        &[
            "--showproductname",
            "--showmeminfo",
            "vram",
            "--showtemp",
            "--showpower",
            "--showuse",
            "--json",
        ],
    ) {
        let cards = parse_all_rocm_or_amd_smi_json(&raw, total_ram_mib);
        if !cards.is_empty() {
            return (cards, true, "rocm_or_amd_smi");
        }
    }
    // 2. Modern `amd-smi` (ROCm 6.x / 7.x on Linux & Windows HIP)
    if let Some(raw) = run_windowless("amd-smi", &["metric", "--json"])
        .or_else(|| run_windowless("amd-smi", &["static", "--json"]))
    {
        let cards = parse_all_rocm_or_amd_smi_json(&raw, total_ram_mib);
        if !cards.is_empty() {
            return (cards, true, "rocm_or_amd_smi");
        }
    }
    // 3. Linux `/sys/class/drm` (`vendor == 0x1002`) fallback for Mesa RADV / non-ROCm AMD hosts
    #[cfg(target_os = "linux")]
    {
        let cards = enumerate_amd_drm_from_root(std::path::Path::new("/sys/class/drm"), total_ram_mib);
        if !cards.is_empty() {
            return (cards, false, "linux_drm_sysfs");
        }
    }
    // 4. Windows discrete/APU AMD fallback (enumerates ALL AMD adapters without -First 1 truncation;
    // static CIM inventory cached once so 5s heartbeats never spawn repeated PowerShell processes).
    #[cfg(target_os = "windows")]
    {
        static WIN_AMD_CIM_CACHE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let cached_raw = WIN_AMD_CIM_CACHE.get_or_init(|| {
            let script = r#"Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'AMD|Radeon|Instinct' } | Select-Object -Property Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress"#;
            run_windowless("powershell", &["-NoProfile", "-Command", script])
        });
        if let Some(ref raw) = cached_raw {
            let cards = parse_windows_amd_cim_json(raw, total_ram_mib);
            if !cards.is_empty() {
                return (cards, false, "windows_cim_dxgi");
            }
        }
    }
    (Vec::new(), false, "none")
}

/// Enumerates ALL local AMD discrete GPUs and Strix Halo / Strix Point UMA APUs across
/// `rocm-smi`, `amd-smi`, Linux `/sys/class/drm/card*`, and Windows `Win32_VideoController`.
pub fn probe_all_amd_gpus(total_ram_mib: u64) -> Vec<crate::GpuDeviceTelemetry> {
    probe_all_amd_gpus_with_meta(total_ram_mib).0
}

/// Probes any local AMD discrete GPU or Strix Halo APU across Linux (`rocm-smi` / `amd-smi` / DRM sysfs)
/// and Windows (PowerShell `Win32_VideoController` DXGI fallback), aggregating multi-card hosts.
pub fn probe_amd_gpu(total_ram_mib: u64) -> Option<AmdGpuTelemetry> {
    let (cards, rocm_available, source) = probe_all_amd_gpus_with_meta(total_ram_mib);
    aggregate_amd_cards(&cards, total_ram_mib, rocm_available, source)
}

pub fn infer_amd_vram_mib(name: &str, reported_mib: u64, total_ram_mib: u64, is_uma: bool) -> u64 {
    let low = name.to_ascii_lowercase();
    if is_uma {
        return ((total_ram_mib as f64) * 0.75).round() as u64;
    }
    if reported_mib >= 6_000 {
        return reported_mib;
    }
    if low.contains("mi355") || low.contains("mi350") {
        294_912
    } else if low.contains("mi325") {
        262_144
    } else if low.contains("mi300") {
        196_608
    } else if low.contains("w7900") {
        49_152
    } else if low.contains("mi100") || low.contains("mi50") || low.contains("mi60") {
        32_768
    } else if low.contains("7900 xtx") {
        24_576
    } else if low.contains("7900 xt") {
        20_480
    } else if low.contains("9070") || low.contains("7900 gre") || low.contains("7800") || low.contains("9060 xt 16") {
        16_384
    } else if low.contains("7700") {
        12_288
    } else {
        reported_mib
    }
}
