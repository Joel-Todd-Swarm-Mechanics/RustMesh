//! Pure-Rust multi-GPU Intel Arc (Battlemage B70/B65/B60/B580 & Alchemist A770/A750)
//! enumeration, PCI/sysfs/xpu-smi telemetry parsing, and silicon bandwidth specs.
//!
//! Unlike single-card probes that return on the first `0x8086` device, this module
//! enumerates every discrete Intel GPU on a host (e.g. 3x Arc Pro B65 32 GB = 96 GB
//! or 2x Arc Pro B60 Dual = 4x 24 GB) so RustMesh schedules full aggregate VRAM.

use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct IntelGpuDevice {
    pub card_index: u32,
    pub device_name: String,
    pub pci_device_id: Option<String>,
    pub total_vram_mib: u64,
    pub used_vram_mib: u64,
    pub free_vram_mib: u64,
    pub gpu_temp_c: u32,
    pub gpu_power_w: u32,
    #[serde(default)]
    pub gpu_power_limit_w: u32,
    pub gpu_util_pct: u32,
    #[serde(default)]
    pub pcie_gen: u32,
    #[serde(default)]
    pub pcie_width: u32,
    #[serde(default)]
    pub driver_version: String,
    pub mem_bandwidth_gbps: f64,
    pub fp16_tflops: f64,
    pub int8_tops: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct IntelMultiGpuTopology {
    pub devices: Vec<IntelGpuDevice>,
    pub gpu_count: usize,
    pub display_label: String,
    pub aggregate_total_vram_mib: u64,
    pub aggregate_free_vram_mib: u64,
    pub per_gpu_bandwidth_gbps: f64,
    pub aggregate_fp16_tflops: f64,
    pub max_temp_c: u32,
    pub total_power_w: u32,
    pub avg_util_pct: u32,
}

impl IntelMultiGpuTopology {
    /// Converts every enumerated discrete Intel Arc card into canonical `GpuDeviceTelemetry`
    /// so multi-card workstations (e.g. 3x Arc Pro B65 / B70) preserve per-card metrics.
    pub fn to_gpu_device_telemetry_vec(&self) -> Vec<crate::GpuDeviceTelemetry> {
        let safe_ratio = if cfg!(target_os = "windows") {
            0.85
        } else {
            0.92
        };
        self.devices
            .iter()
            .enumerate()
            .map(|(idx, d)| {
                let low = d.device_name.to_ascii_lowercase();
                let arch = if low.contains("b70")
                    || low.contains("b65")
                    || low.contains("b60")
                    || low.contains("b580")
                    || low.contains("b570")
                    || low.contains("battlemage")
                {
                    "xe2_battlemage"
                } else if low.contains("a770")
                    || low.contains("a750")
                    || low.contains("a580")
                    || low.contains("a380")
                    || low.contains("alchemist")
                {
                    "xe_hpg_alchemist"
                } else {
                    "intel_arc_xe"
                };
                let cap_mib = ((d.total_vram_mib as f64) * safe_ratio).round() as u64;
                let wddm_safe_mib = cap_mib
                    .saturating_sub(d.used_vram_mib)
                    .min(d.free_vram_mib);
                let util_mem = d
                    .used_vram_mib
                    .saturating_mul(100)
                    .checked_div(d.total_vram_mib)
                    .unwrap_or(0) as u32;
                crate::GpuDeviceTelemetry {
                    index: idx as u32,
                    name: d.device_name.clone(),
                    vendor: "intel".to_string(),
                    architecture: arch.to_string(),
                    total_vram_mib: d.total_vram_mib,
                    used_vram_mib: d.used_vram_mib,
                    free_vram_mib: d.free_vram_mib,
                    wddm_safe_mib,
                    temperature_c: d.gpu_temp_c,
                    power_draw_w: d.gpu_power_w,
                    power_limit_w: d.gpu_power_limit_w,
                    utilization_gpu_pct: d.gpu_util_pct,
                    utilization_mem_pct: util_mem,
                    pcie_gen: d.pcie_gen,
                    pcie_width: d.pcie_width,
                    driver_version: d.driver_version.clone(),
                    thermal_throttling: d.gpu_temp_c >= 90,
                }
            })
            .collect()
    }
}

/// Returns `(mem_bandwidth_gbps, fp16_tflops, int8_tops)` for Intel Arc workstation & desktop GPUs.
/// - Arc Pro B70 (32 GB, 32 Xe cores, PCIe 5.0 x16): 608 GB/s, 367 INT8 TOPS
/// - Arc Pro B65 (32 GB, 20 Xe cores, PCIe 5.0 x16): 608 GB/s, 197 INT8 TOPS
/// - Arc Pro B60 Dual (2x24 GB, 40 Xe cores, PCIe 5.0 x8/x8): 456 GB/s per GPU die, 394 INT8 TOPS combined
/// - Arc Pro B60 (24 GB, 20 Xe cores, PCIe 5.0 x8): 456 GB/s, 197 INT8 TOPS
/// - Arc B580 (12 GB): 456 GB/s; Arc B570 (10 GB): 380 GB/s
/// - Arc A770 (16 GB): 560 GB/s; Arc A750 (8 GB): 512 GB/s
pub fn classify_intel_arc_specs(name: &str, vram_mib: u64) -> (f64, f64, f64) {
    let low = name.to_ascii_lowercase();
    if low.contains("b70") {
        (608.0, 91.8, 367.0)
    } else if low.contains("b65") {
        (608.0, 49.3, 197.0)
    } else if low.contains("b60") && low.contains("dual") {
        // Dual card exposes two independent 24 GB dies; when reported as a single adapter label,
        // per-die bandwidth is 456 GB/s and combined compute is 394 INT8 TOPS.
        (456.0, 98.5, 394.0)
    } else if low.contains("b60") {
        (456.0, 49.3, 197.0)
    } else if low.contains("b580") {
        (456.0, 48.0, 233.0)
    } else if low.contains("b570") {
        (380.0, 40.0, 203.0)
    } else if low.contains("a770") {
        (560.0, 39.0, 156.0)
    } else if low.contains("a750") {
        (512.0, 34.0, 136.0)
    } else if vram_mib >= 30_000 {
        // 32 GB discrete Battlemage workstation fallback (B65/B70 class)
        (608.0, 49.3, 197.0)
    } else if vram_mib >= 22_000 {
        // 24 GB discrete Battlemage workstation fallback (B60 class)
        (456.0, 49.3, 197.0)
    } else if vram_mib >= 14_000 {
        (560.0, 39.0, 156.0)
    } else {
        (456.0, 40.0, 160.0)
    }
}

pub fn infer_intel_model_from_vram_or_pci(pci_device_id: Option<&str>, vram_mib: u64) -> String {
    if let Some(id) = pci_device_id.map(|s| s.trim().to_ascii_lowercase()) {
        // Known Intel Arc Battlemage / Alchemist PCI device IDs (e.g. 0xe20b B580, 0xe20c B570,
        // 0xe211/0xe212 Arc Pro B60/B65/B70 workstation family, 0x56a0 A770, 0x56a1 A750).
        if id == "0x56a0" {
            return "Intel Arc A770".to_string();
        }
        if id == "0x56a1" {
            return "Intel Arc A750".to_string();
        }
        if id == "0xe20b" {
            return "Intel Arc B580".to_string();
        }
        if id == "0xe20c" {
            return "Intel Arc B570".to_string();
        }
        if id == "0xe222" {
            return "Intel Arc Pro B65".to_string();
        }
        if id.starts_with("0xe21") || id.starts_with("0xe22") {
            if vram_mib >= 30_000 {
                return "Intel Arc Pro B65/B70 32GB".to_string();
            }
            if vram_mib >= 22_000 {
                return "Intel Arc Pro B60 24GB".to_string();
            }
        }
    }
    if vram_mib >= 30_000 {
        "Intel Arc Pro B65/B70 32GB".to_string()
    } else if vram_mib >= 22_000 {
        "Intel Arc Pro B60 24GB".to_string()
    } else if vram_mib >= 15_000 {
        "Intel Arc A770 16GB".to_string()
    } else if vram_mib >= 11_000 {
        "Intel Arc B580 12GB".to_string()
    } else {
        "Intel Arc Xe GPU".to_string()
    }
}

pub fn is_likely_discrete_intel_arc(name: &str, vram_mib: u64) -> bool {
    let low = name.to_ascii_lowercase();
    if low.contains("uhd graphics")
        || low.contains("hd graphics")
        || low.contains("iris")
        || low.contains("arc(tm) graphics")
        || low.contains("arc graphics")
        || low.contains("140v")
        || low.contains("130v")
        || low.contains("140t")
    {
        return false;
    }
    low.contains("arc")
        || low.contains("b70")
        || low.contains("b65")
        || low.contains("b60")
        || low.contains("b580")
        || low.contains("b570")
        || low.contains("a770")
        || low.contains("a750")
        || low.contains("a580")
        || low.contains("battlemage")
        || low.contains("alchemist")
        || vram_mib >= 6_000
}

pub fn summarize_intel_topology(devices: Vec<IntelGpuDevice>) -> Option<IntelMultiGpuTopology> {
    if devices.is_empty() {
        return None;
    }
    let gpu_count = devices.len();
    let first_name = devices[0].device_name.clone();
    let all_same = devices.iter().all(|d| d.device_name == first_name);
    let display_label = if gpu_count == 1 {
        first_name
    } else if all_same {
        format!("{gpu_count}x {first_name}")
    } else {
        format!("{gpu_count}x Intel Arc ({first_name} + mixed)")
    };

    let aggregate_total_vram_mib = devices.iter().map(|d| d.total_vram_mib).sum();
    let aggregate_free_vram_mib = devices.iter().map(|d| d.free_vram_mib).sum();
    let per_gpu_bandwidth_gbps = devices
        .iter()
        .map(|d| d.mem_bandwidth_gbps)
        .fold(0.0_f64, f64::max);
    let aggregate_fp16_tflops = (devices.iter().map(|d| d.fp16_tflops).sum::<f64>() * 10.0).round() / 10.0;
    let max_temp_c = devices.iter().map(|d| d.gpu_temp_c).max().unwrap_or(0);
    let total_power_w = devices.iter().map(|d| d.gpu_power_w).sum();
    let avg_util_pct = (devices.iter().map(|d| d.gpu_util_pct as u64).sum::<u64>() / gpu_count as u64) as u32;

    Some(IntelMultiGpuTopology {
        devices,
        gpu_count,
        display_label,
        aggregate_total_vram_mib,
        aggregate_free_vram_mib,
        per_gpu_bandwidth_gbps,
        aggregate_fp16_tflops,
        max_temp_c,
        total_power_w,
        avg_util_pct,
    })
}

/// Parses `xpu-smi discovery -j` JSON output and enumerates ALL discrete Intel Arc GPUs.
pub fn parse_xpu_smi_discovery_json(raw: &str) -> Option<IntelMultiGpuTopology> {
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    let list = val.get("device_list")?.as_array()?;
    let mut devices = Vec::new();
    for (idx, item) in list.iter().enumerate() {
        let name = item
            .get("device_name")
            .and_then(|v| v.as_str())
            .unwrap_or("Intel Arc GPU")
            .trim()
            .to_string();
        let pci_id = item
            .get("pci_device_id")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string());
        let mem_raw = item
            .get("memory_physical_size_byte")
            .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok())))
            .map(|b| b / (1024 * 1024))
            .or_else(|| {
                item.get("memory_physical_size_mib")
                    .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok())))
            })
            .unwrap_or(0);
        let total_vram_mib = if mem_raw > 0 {
            mem_raw
        } else {
            infer_vram_mib_from_intel_name(&name)
        };
        if !is_likely_discrete_intel_arc(&name, total_vram_mib) {
            continue;
        }
        let used_vram_mib = item
            .get("memory_used_mib")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let free_vram_mib = total_vram_mib.saturating_sub(used_vram_mib);
        let temp_c = item.get("gpu_temperature_c").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let power_w = item.get("gpu_power_w").and_then(|v| v.as_f64()).map(|w| w.round() as u32).unwrap_or(0);
        let power_limit_w = item
            .get("gpu_power_cap_w")
            .or_else(|| item.get("power_limit_w"))
            .and_then(|v| v.as_f64())
            .map(|w| w.round() as u32)
            .unwrap_or(0);
        let util_pct = item.get("gpu_utilization_pct").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let pcie_gen = item
            .get("pci_current_gen")
            .or_else(|| item.get("pcie_generation"))
            .and_then(|v| v.as_u64())
            .map(|g| g as u32)
            .unwrap_or(0);
        let pcie_width = item
            .get("pci_current_width")
            .or_else(|| item.get("pcie_width"))
            .and_then(|v| v.as_u64())
            .map(|w| w as u32)
            .unwrap_or(0);
        let driver_version = item
            .get("driver_version")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let (bw, tflops, tops) = classify_intel_arc_specs(&name, total_vram_mib);
        let card_index = item
            .get("device_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(idx as u32);
        devices.push(IntelGpuDevice {
            card_index,
            device_name: name,
            pci_device_id: pci_id,
            total_vram_mib,
            used_vram_mib,
            free_vram_mib,
            gpu_temp_c: temp_c,
            gpu_power_w: power_w,
            gpu_power_limit_w: power_limit_w,
            gpu_util_pct: util_pct,
            pcie_gen,
            pcie_width,
            driver_version,
            mem_bandwidth_gbps: bw,
            fp16_tflops: tflops,
            int8_tops: tops,
        });
    }
    summarize_intel_topology(devices)
}

fn infer_vram_mib_from_intel_name(name: &str) -> u64 {
    let low = name.to_ascii_lowercase();
    if low.contains("b60") && low.contains("dual") {
        49_152
    } else if low.contains("b70") || low.contains("b65") {
        32_768
    } else if low.contains("b60") {
        24_576
    } else if low.contains("a770") {
        16_384
    } else if low.contains("b580") {
        12_288
    } else if low.contains("b570") {
        10_240
    } else {
        0
    }
}

/// Enumerates ALL discrete Intel Arc GPUs (`vendor == 0x8086`) under a Linux DRM root
/// (normally `/sys/class/drm`), reading `mem_info_vram_total` or `lmem_total_bytes`
/// plus per-card `hwmon` thermals/power without returning early on card0.
pub fn enumerate_intel_drm_from_root(drm_root: &Path) -> Option<IntelMultiGpuTopology> {
    let entries = std::fs::read_dir(drm_root).ok()?;
    let mut cards: Vec<(u32, std::path::PathBuf)> = Vec::new();
    for ent in entries.flatten() {
        let fname = ent.file_name().to_string_lossy().to_string();
        if let Some(num_str) = fname.strip_prefix("card") {
            if !num_str.contains('-') {
                if let Ok(idx) = num_str.parse::<u32>() {
                    cards.push((idx, ent.path()));
                }
            }
        }
    }
    cards.sort_by_key(|(idx, _)| *idx);

    let mut devices = Vec::new();
    for (card_index, card_path) in cards {
        let dev = card_path.join("device");
        let vendor = std::fs::read_to_string(dev.join("vendor"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if vendor != "0x8086" {
            continue;
        }
        let pci_device_id = std::fs::read_to_string(dev.join("device"))
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());

        let vram_bytes = std::fs::read_to_string(dev.join("mem_info_vram_total"))
            .or_else(|_| std::fs::read_to_string(dev.join("lmem_total_bytes")))
            .or_else(|_| std::fs::read_to_string(dev.join("tile0/memory/vram0/total")))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .or_else(|| std::fs::metadata(dev.join("resource2")).ok().map(|m| m.len()))
            .unwrap_or(0);
        let total_vram_mib = vram_bytes / (1024 * 1024);

        let product_name = std::fs::read_to_string(dev.join("product_name"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| infer_intel_model_from_vram_or_pci(pci_device_id.as_deref(), total_vram_mib));

        // Skip integrated Intel iGPUs (no dedicated VRAM / < 4 GiB) when enumerating discrete compute cards.
        if total_vram_mib < 4_096 && !is_likely_discrete_intel_arc(&product_name, total_vram_mib) {
            continue;
        }
        let effective_total_mib = total_vram_mib;
        let used_bytes = std::fs::read_to_string(dev.join("mem_info_vram_used"))
            .or_else(|_| std::fs::read_to_string(dev.join("lmem_used_bytes")))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let used_vram_mib = (used_bytes / (1024 * 1024)).min(effective_total_mib);
        let free_vram_mib = effective_total_mib.saturating_sub(used_vram_mib);

        let (temp_c, power_w, power_limit_w) = read_drm_hwmon_temp_and_power(&dev.join("hwmon"));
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
        let (bw, tflops, tops) = classify_intel_arc_specs(&product_name, effective_total_mib);
        devices.push(IntelGpuDevice {
            card_index,
            device_name: product_name,
            pci_device_id,
            total_vram_mib: effective_total_mib,
            used_vram_mib,
            free_vram_mib,
            gpu_temp_c: temp_c.unwrap_or(0),
            gpu_power_w: power_w.unwrap_or(0),
            gpu_power_limit_w: power_limit_w.unwrap_or(0),
            gpu_util_pct: 0,
            pcie_gen,
            pcie_width,
            driver_version: String::new(),
            mem_bandwidth_gbps: bw,
            fp16_tflops: tflops,
            int8_tops: tops,
        });
    }
    summarize_intel_topology(devices)
}

fn read_drm_hwmon_temp_and_power(hwmon_dir: &Path) -> (Option<u32>, Option<u32>, Option<u32>) {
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
        let power_cap = std::fs::read_to_string(p.join("power1_cap"))
            .or_else(|_| std::fs::read_to_string(p.join("power1_max")))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|uw| (uw / 1_000_000) as u32);
        if temp.is_some() || power.is_some() || power_cap.is_some() {
            return (temp, power, power_cap);
        }
    }
    (None, None, None)
}

/// Parses CSV lines `"Name,AdapterRAMBytes"` from Windows video controller queries and
/// enumerates ALL discrete Intel Arc GPUs (handling 32-bit AdapterRAM wrap for >= 4 GB cards).
pub fn parse_windows_intel_adapters_csv(raw: &str) -> Option<IntelMultiGpuTopology> {
    let mut devices = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(3, ',');
        let name = parts.next().unwrap_or("").trim().to_string();
        let ram_bytes = parts
            .next()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let driver_version = parts.next().unwrap_or("").trim().to_string();
        let reported_mib = ram_bytes / (1024 * 1024);
        if !name.to_ascii_lowercase().contains("intel") {
            continue;
        }
        if !is_likely_discrete_intel_arc(&name, reported_mib) {
            continue;
        }
        // Win32_VideoController.AdapterRAM saturates at 4 GiB (u32::MAX) on Windows; use silicon VRAM
        // table whenever the reported value is <= 4096 MiB on a known Arc model.
        let total_vram_mib = if reported_mib > 4_096 {
            reported_mib
        } else {
            infer_vram_mib_from_intel_name(&name)
        };
        let used_vram_mib = 0;
        let free_vram_mib = total_vram_mib;
        let (bw, tflops, tops) = classify_intel_arc_specs(&name, total_vram_mib);
        devices.push(IntelGpuDevice {
            card_index: idx as u32,
            device_name: name,
            pci_device_id: None,
            total_vram_mib,
            used_vram_mib,
            free_vram_mib,
            gpu_temp_c: 0,
            gpu_power_w: 0,
            gpu_power_limit_w: 0,
            gpu_util_pct: 0,
            pcie_gen: 0,
            pcie_width: 0,
            driver_version,
            mem_bandwidth_gbps: bw,
            fp16_tflops: tflops,
            int8_tops: tops,
        });
    }
    summarize_intel_topology(devices)
}

fn run_windowless(program: &str, args: &[&str]) -> Option<String> {
    crate::run_cli_probe_with_timeout(program, args, 2_000)
}

/// Probes ALL discrete Intel Arc GPUs on the current host (multi-GPU safe):
/// 1. `xpu-smi discovery -j` (Linux/Windows Intel XPU Manager)
/// 2. Linux `/sys/class/drm` multi-card enumeration (`vendor == 0x8086`)
/// 3. Windows WMI/CIM multi-adapter enumeration (windowless)
pub fn probe_all_intel_gpus() -> Option<IntelMultiGpuTopology> {
    if let Some(raw) = run_windowless("xpu-smi", &["discovery", "-j"]) {
        if let Some(topo) = parse_xpu_smi_discovery_json(&raw) {
            return Some(topo);
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(topo) = enumerate_intel_drm_from_root(Path::new("/sys/class/drm")) {
            return Some(topo);
        }
    }
    #[cfg(target_os = "windows")]
    {
        static WIN_INTEL_CIM_CACHE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let cached_raw = WIN_INTEL_CIM_CACHE.get_or_init(|| {
            run_windowless(
                "powershell",
                &[
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name),$($_.AdapterRAM),$($_.DriverVersion)\" }",
                ],
            )
        });
        if let Some(ref raw) = cached_raw {
            if let Some(topo) = parse_windows_intel_adapters_csv(raw) {
                return Some(topo);
            }
        }
    }
    None
}
