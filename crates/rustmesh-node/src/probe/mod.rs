//! Cross-platform hardware, GPU (NVIDIA / AMD ROCm & Strix Halo / Apple Silicon),
//! PCIe, BAR1 P2P, TB5 RDMA, and physical NIC link telemetry probing for rustmesh-node.

mod hardware_probe;
pub use hardware_probe::*;

use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::local_engines::resolve_rpc_server_binary;

/// Read-only runtime detection of external MIT `nvdriver` (`nvidia_rs.ko` / `nvidia_rs_peermem.ko`
/// on Linux, native `/sys/class/hwmon` `nvdriver` sensors, plus passive `nvdriver_wddm` alpha
/// service check on Windows).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NvdriverRuntimeTelemetry {
    pub linux_nvidia_rs_loaded: bool,
    pub linux_peermem_loaded: bool,
    #[serde(default)]
    pub linux_nvdriver_hwmon_active: bool,
    pub unlock_tensor_fp32_acc: bool,
    pub dyn_bar1_p2p_enabled: bool,
    #[serde(default)]
    pub enable_resizable_bar: bool,
    #[serde(default)]
    pub disable_ecc: bool,
    #[serde(default)]
    pub force_p2p_raw: Option<String>,
    pub v100_hbm_ndiv: Option<u32>,
    #[serde(default)]
    pub v100_p0_gpc_ndiv: Option<u32>,
    pub p100_hbm_ndiv: Option<u32>,
    pub ga100_hbm_ndiv: Option<u32>,
    pub gddr5x_timing_profile: Option<String>,
    #[serde(default)]
    pub hwmon_temp_c: Option<u32>,
    #[serde(default)]
    pub hwmon_power_w: Option<u32>,
    #[serde(default)]
    pub hwmon_gpc_clock_mhz: Option<u32>,
    #[serde(default)]
    pub hwmon_mem_clock_mhz: Option<u32>,
    #[serde(default)]
    pub hwmon_gpu_util_pct: Option<u32>,
    #[serde(default)]
    pub hwmon_mem_util_pct: Option<u32>,
    pub windows_nvdriver_wddm_service: bool,
}

/// Lock-free Linux `/sys/class/hwmon` sensor reading exposed by `nvidia_rs.ko` (`name = nvdriver`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NvdriverHwmonSample {
    pub temp_c: Option<u32>,
    pub power_w: Option<u32>,
    pub gpc_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub gpu_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HardwareProbeSnapshot {
    pub hostname: String,
    pub os_family: String,
    pub arch: String,
    pub accelerator_vendor: String,
    pub gpu_model: String,
    pub total_vram_or_uma_mib: u64,
    pub usable_vram_mib: u64,
    pub gpu_util_pct: u32,
    pub gpu_temp_c: u32,
    pub gpu_power_w: u32,
    pub gpu_power_limit_w: u32,
    pub gpu_power_max_w: u32,
    pub pcie_gen_cur: u32,
    pub pcie_gen_max: u32,
    pub pcie_width_cur: u32,
    pub pcie_width_max: u32,
    pub mem_bandwidth_gbps: f64,
    pub fp16_tflops: f64,
    pub fp16_tensor_unlocked: bool,
    pub supports_bar1_p2p: bool,
    pub supports_tb5_rdma_jaccl: bool,
    pub detected_link_mbps: Option<u64>,
    pub available_engines: Vec<String>,
    pub nvdriver_telemetry: NvdriverRuntimeTelemetry,
    #[serde(default)]
    pub gpus: Vec<rustmesh_core::GpuDeviceTelemetry>,
}

pub fn run_windowless_capture(program: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

/// Pure-Rust PATH lookup (zero `where`/`which` subprocess forks; works in minimal containers).
pub fn binary_available(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let direct = std::path::Path::new(trimmed);
    if direct.is_file() {
        return true;
    }
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    let exts: &[&str] = if cfg!(target_os = "windows") {
        &["", ".exe", ".cmd", ".bat"]
    } else {
        &[""]
    };
    for dir in std::env::split_paths(&path_var) {
        for ext in exts {
            let cand = if ext.is_empty() || trimmed.to_ascii_lowercase().ends_with(ext) {
                dir.join(trimmed)
            } else {
                dir.join(format!("{trimmed}{ext}"))
            };
            if cand.is_file() {
                return true;
            }
        }
    }
    false
}

pub fn detect_available_engines() -> Vec<String> {
    let mut engines = Vec::new();
    if crate::local_engines::resolve_llama_server_binary().is_some() {
        engines.push("llama_server".to_string());
    }
    if resolve_rpc_server_binary().is_some() {
        engines.push("rpc_server".to_string());
    }
    if binary_available("ik-llama-server") {
        engines.push("ik_llama_cpp".to_string());
    }
    if binary_available("mistralrs-server") {
        engines.push("mistral_rs_native".to_string());
    }
    if binary_available("mlx.launch") || binary_available("mlx_lm.server") {
        engines.push("mlx_jaccl_apple_silicon".to_string());
    }
    if binary_available("strata") {
        engines.push("strata".to_string());
    }
    if binary_available("magnitude") {
        engines.push("magnitude".to_string());
    }
    if binary_available("freetoken") || binary_available("ft") {
        engines.push("freetoken".to_string());
    }
    if engines.is_empty() {
        engines.push("cubecl_or_remote_client".to_string());
    }
    engines
}

pub fn estimate_gpu_specs(gpu_model: &str, total_mem_mib: u64) -> (f64, f64) {
    let low = gpu_model.to_ascii_lowercase();
    let is_mobile = low.contains("laptop") || low.contains("mobile") || low.contains("max-q");
    if low.contains("pro 6000") && low.contains("blackwell") {
        (1_792.0, 252.0)
    } else if low.contains("5090") {
        (1_792.0, 209.5)
    } else if low.contains("5080") {
        (960.0, 112.6)
    } else if low.contains("5070 ti") {
        (896.0, 87.9)
    } else if low.contains("5070") {
        (672.0, 61.7)
    } else if low.contains("5060") {
        (448.0, 47.4)
    } else if low.contains("4090") {
        (1_008.0, 165.2)
    } else if low.contains("4080") {
        (716.8, 97.4)
    } else if low.contains("4070 ti") {
        (672.0, 88.2)
    } else if low.contains("100-210") {
        let nv = probe_nvdriver_runtime_telemetry();
        if nv.v100_hbm_ndiv.unwrap_or(0) >= 80 {
            (1_041.7, 112.0)
        } else {
            (900.0, 112.0)
        }
    } else if low.contains("cmp 170hx") || low.contains("170hx") {
        (1_493.0, 290.0)
    } else if low.contains("a100") {
        (1_555.0, 312.0)
    } else if low.contains("mi355") || low.contains("mi350") || low.contains("gfx950") {
        (8_000.0, 2_500.0)
    } else if low.contains("mi325") {
        (6_000.0, 1_307.0)
    } else if low.contains("mi300") || low.contains("gfx942") {
        (5_300.0, 1_307.0)
    } else if low.contains("mi100") {
        (1_228.0, 184.6)
    } else if low.contains("mi50") || low.contains("mi60") || low.contains("gfx906") {
        (1_024.0, 26.8)
    } else if low.contains("r9700") || low.contains("9070 xt") {
        (640.0, 194.0)
    } else if low.contains("9070") {
        (640.0, 144.0)
    } else if low.contains("9060") {
        (320.0, 102.0)
    } else if low.contains("8060s") || low.contains("ryzen ai max") || low.contains("strix halo") || low.contains("gfx1151") {
        (256.0, 59.4)
    } else if low.contains("7900 xtx") || low.contains("w7900") {
        (960.0, 122.8)
    } else if low.contains("7900 xt") {
        (800.0, 103.0)
    } else if low.contains("7900") || low.contains("7800") {
        (624.0, 74.6)
    } else if low.contains("6950") || low.contains("6900") || low.contains("6800") || low.contains("w6800") {
        (512.0, 41.0)
    } else if low.contains("6750") || low.contains("6700") {
        (384.0, 26.0)
    } else if low.contains("b70") {
        (608.0, 91.8)
    } else if low.contains("b65") {
        (608.0, 49.3)
    } else if low.contains("b60") && low.contains("dual") {
        (456.0, 98.5)
    } else if low.contains("b60") {
        (456.0, 49.3)
    } else if low.contains("a770") {
        (560.0, 39.0)
    } else if low.contains("a750") {
        (512.0, 34.0)
    } else if low.contains("b580") {
        (456.0, 48.0)
    } else if low.contains("b570") {
        (380.0, 40.0)
    } else if low.contains("v100") {
        let nv = probe_nvdriver_runtime_telemetry();
        if nv.v100_hbm_ndiv.unwrap_or(0) >= 80 {
            (1_041.7, 125.0)
        } else {
            (900.0, 125.0)
        }
    } else if low.contains("p100") {
        let nv = probe_nvdriver_runtime_telemetry();
        if nv.p100_hbm_ndiv.unwrap_or(0) >= 60 {
            // Verified +22% HBM2 copy bandwidth at p100_hbm_ndiv=62 (837 MHz vs 715 MHz stock).
            (893.0, 21.2)
        } else {
            (732.0, 21.2)
        }
    } else if low.contains("3090") {
        (936.2, 71.0)
    } else if low.contains("3080") {
        (760.0, 59.6)
    } else if low.contains("2080") {
        (616.0, 107.6)
    } else if low.contains("3070") && is_mobile {
        (448.0, 31.8)
    } else if low.contains("3070") {
        (448.0, 40.6)
    } else if low.contains("3060") && is_mobile {
        (336.0, 21.8)
    } else if low.contains("3060") {
        (360.0, 25.4)
    } else if low.contains("1080 ti") || low.contains("titan xp") {
        (484.0, 11.3)
    } else if low.contains("1080") {
        (320.0, 8.9)
    } else if low.contains("cmp 90hx") || low.contains("cmp 100hx") {
        (760.0, 59.6)
    } else if low.contains("cmp 70hx") {
        (448.0, 40.6)
    } else if low.contains("cmp 50hx") || low.contains("cmp 40hx") || low.contains("cmp 30hx") {
        (448.0, 32.0)
    } else if low.contains("p102-100") || low.contains("p104-100") {
        (400.0, 11.5)
    } else if low.contains("p40") {
        // Stock Pascal Tesla P40 (~346 GB/s theoretical / ~291 GB/s effective);
        // under Linux nvdriver (nvidia_rs.ko) in-memory +815 MHz OC reaches 366 GB/s.
        if detect_linux_nvdriver_module() && std::env::var("RUSTMESH_NVDRIVER_P40_OC").as_deref() == Ok("1") {
            (366.0, 13.1)
        } else {
            (346.0, 11.8)
        }
    } else if is_apple_silicon_gpu_label(&low) {
        let perf = rustmesh_hw::estimate_hardware_performance(
            rustmesh_hw::AcceleratorClass::AppleSiliconUma,
            gpu_model,
            total_mem_mib,
            "macos",
        );
        (perf.mem_bandwidth_gbps, perf.fp16_tflops)
    } else if total_mem_mib >= 20_000 {
        (600.0, 30.0)
    } else {
        (256.0, 12.0)
    }
}

pub fn detect_tb5_rdma_from_output(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    low.contains("rdma_en") || (low.contains("thunderbolt") && low.contains("rdma"))
}

pub(crate) fn is_apple_silicon_gpu_label(low: &str) -> bool {
    if low.contains("nvidia")
        || low.contains("tesla")
        || low.contains("geforce")
        || low.contains("quadro")
        || low.contains("amd")
        || low.contains("radeon")
        || low.contains("intel")
    {
        return false;
    }
    if low.contains("apple") || low.contains("metal") {
        return true;
    }
    low.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
        w.strip_prefix('m').is_some_and(|rest| {
            rest.len() == 1 && rest.as_bytes()[0].is_ascii_digit() && rest != "0"
        })
    })
}

#[cfg(any(target_os = "linux", test))]
pub fn parse_sysfs_bool(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "y" | "yes" | "true")
}

/// Parses a single integer or per-BDF `nvdriver` map string (e.g. `"0000:81:00.0=67,82:00.0=82"`)
/// and returns the highest positive value configured.
#[cfg(any(target_os = "linux", test))]
pub fn parse_nvdriver_ndiv_value(global_raw: Option<&str>, map_raw: Option<&str>) -> Option<u32> {
    let global = global_raw
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&v| v > 0);
    let map_max = map_raw.and_then(|s| {
        s.split(',')
            .filter_map(|entry| entry.split('=').nth(1))
            .filter_map(|v| v.trim().parse::<u32>().ok())
            .filter(|&v| v > 0)
            .max()
    });
    match (global, map_max) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[cfg(any(target_os = "linux", test))]
pub fn parse_nvdriver_hex_or_dec(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u32>().ok()
    }
}

/// Scans a Linux `hwmon` root directory (normally `/sys/class/hwmon`) for an `nvdriver` sensor
/// node exposed by `nvidia_rs.ko` (`name = nvdriver`). Lock-free and zero-NVML.
#[cfg(any(target_os = "linux", test))]
pub fn read_nvdriver_hwmon_from_root(hwmon_root: &std::path::Path) -> Option<NvdriverHwmonSample> {
    let entries = std::fs::read_dir(hwmon_root).ok()?;
    for entry in entries.flatten() {
        let dir = entry.path();
        let Ok(name) = std::fs::read_to_string(dir.join("name")) else {
            continue;
        };
        if name.trim() != "nvdriver" {
            continue;
        }
        let read_u64 = |file: &str| -> Option<u64> {
            std::fs::read_to_string(dir.join(file))
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()
        };
        let temp_c = read_u64("temp1_input").map(|mc| (mc / 1000) as u32);
        let power_w = read_u64("power1_average").map(|uw| (uw / 1_000_000) as u32);
        let gpc_clock_mhz = read_u64("gpc_clock_mhz").map(|v| v as u32);
        let mem_clock_mhz = read_u64("mem_clock_mhz").map(|v| v as u32);
        let gpu_util_pct = read_u64("gpu_util_pct").map(|v| (v as u32).min(100));
        let mem_util_pct = read_u64("mem_util_pct").map(|v| (v as u32).min(100));
        return Some(NvdriverHwmonSample {
            temp_c,
            power_w,
            gpc_clock_mhz,
            mem_clock_mhz,
            gpu_util_pct,
            mem_util_pct,
        });
    }
    None
}

#[cfg(target_os = "linux")]
pub fn probe_linux_nvdriver_hwmon() -> Option<NvdriverHwmonSample> {
    read_nvdriver_hwmon_from_root(std::path::Path::new("/sys/class/hwmon"))
}

#[cfg(not(target_os = "linux"))]
pub fn probe_linux_nvdriver_hwmon() -> Option<NvdriverHwmonSample> {
    None
}

/// Parses `nvidia_rs` kernel module parameters from a sysfs parameters directory
/// (normally `/sys/module/nvidia_rs/parameters`) and optional `hwmon` root.
#[cfg(any(target_os = "linux", test))]
pub fn parse_nvdriver_sysfs_dir(
    params_dir: &std::path::Path,
    hwmon_root: Option<&std::path::Path>,
    linux_nvidia_rs_loaded: bool,
    linux_peermem_loaded: bool,
) -> NvdriverRuntimeTelemetry {
    let mut t = NvdriverRuntimeTelemetry {
        linux_nvidia_rs_loaded,
        linux_peermem_loaded,
        ..Default::default()
    };
    let read_param = |name: &str| -> Option<String> {
        std::fs::read_to_string(params_dir.join(name))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };

    // Upstream nvdriver exposes `unlock_ada_tensor` with alias `unlock_tensor_fp32_acc`.
    let unlock_ada = read_param("unlock_ada_tensor").map(|v| parse_sysfs_bool(&v)).unwrap_or(false);
    let unlock_alias = read_param("unlock_tensor_fp32_acc")
        .map(|v| parse_sysfs_bool(&v))
        .unwrap_or(false);
    t.unlock_tensor_fp32_acc = unlock_ada || unlock_alias;

    // Upstream nvdriver exposes Linux module param `dyn_bar1_p2p` (which sets GSP-RM
    // `RMDynBar1P2PEnable=1` internally); check `dyn_bar1_p2p` first, then legacy key,
    // plus non-zero `force_p2p` (e.g. `0x11` Read+Write or `0x211` with PCIe P2P Atomics).
    let force_p2p = read_param("force_p2p");
    let force_p2p_active = force_p2p
        .as_deref()
        .and_then(parse_nvdriver_hex_or_dec)
        .map(|v| v > 0)
        .unwrap_or(false);
    t.force_p2p_raw = force_p2p;
    t.dyn_bar1_p2p_enabled = read_param("dyn_bar1_p2p")
        .or_else(|| read_param("RMDynBar1P2PEnable"))
        .map(|v| parse_sysfs_bool(&v))
        .unwrap_or(false)
        || force_p2p_active;

    t.enable_resizable_bar = read_param("enable_resizable_bar")
        .map(|v| parse_sysfs_bool(&v))
        .unwrap_or(false);
    t.disable_ecc = read_param("disable_ecc")
        .map(|v| parse_sysfs_bool(&v))
        .unwrap_or(false);

    t.v100_hbm_ndiv = parse_nvdriver_ndiv_value(
        read_param("v100_hbm_ndiv").as_deref(),
        read_param("v100_hbm_ndiv_map").as_deref(),
    );
    t.v100_p0_gpc_ndiv = parse_nvdriver_ndiv_value(
        read_param("v100_p0_gpc_ndiv").as_deref(),
        read_param("v100_p0_gpc_ndiv_map").as_deref(),
    );
    t.p100_hbm_ndiv = parse_nvdriver_ndiv_value(
        read_param("p100_hbm_ndiv").as_deref(),
        read_param("p100_hbm_ndiv_map").as_deref(),
    );
    t.ga100_hbm_ndiv = parse_nvdriver_ndiv_value(
        read_param("ga100_hbm_ndiv").as_deref(),
        read_param("ga100_hbm_ndiv_map").as_deref(),
    );
    t.gddr5x_timing_profile = read_param("gddr5x_timing_profile")
        .filter(|s| s != "0")
        .or_else(|| read_param("gddr5x_timing_map"));

    if let Some(root) = hwmon_root {
        if let Some(hw) = read_nvdriver_hwmon_from_root(root) {
            t.linux_nvdriver_hwmon_active = true;
            t.hwmon_temp_c = hw.temp_c;
            t.hwmon_power_w = hw.power_w;
            t.hwmon_gpc_clock_mhz = hw.gpc_clock_mhz;
            t.hwmon_mem_clock_mhz = hw.mem_clock_mhz;
            t.hwmon_gpu_util_pct = hw.gpu_util_pct;
            t.hwmon_mem_util_pct = hw.mem_util_pct;
        }
    }

    t
}

/// Reads optional external MIT `nvdriver` kernel module parameters (Linux sysfs),
/// native `/sys/class/hwmon` (`name = nvdriver`) sensors, and passively checks for the
/// alpha `nvdriver_wddm` service on Windows.
pub fn probe_nvdriver_runtime_telemetry() -> NvdriverRuntimeTelemetry {
    #[cfg(target_os = "linux")]
    {
        let loaded = detect_linux_nvdriver_module();
        let peermem = std::path::Path::new("/sys/module/nvidia_rs_peermem").exists()
            || std::fs::read_to_string("/proc/modules")
                .map(|m| m.lines().any(|l| l.starts_with("nvidia_rs_peermem ")))
                .unwrap_or(false);
        parse_nvdriver_sysfs_dir(
            std::path::Path::new("/sys/module/nvidia_rs/parameters"),
            Some(std::path::Path::new("/sys/class/hwmon")),
            loaded,
            peermem,
        )
    }

    #[cfg(not(target_os = "linux"))]
    {
        #[allow(unused_mut)]
        let mut t = NvdriverRuntimeTelemetry {
            linux_nvidia_rs_loaded: detect_linux_nvdriver_module(),
            ..Default::default()
        };
        #[cfg(target_os = "windows")]
        {
            if let Some(out) = run_windowless_capture("sc", &["query", "nvdriver_wddm"]) {
                if out.contains("RUNNING") {
                    t.windows_nvdriver_wddm_service = true;
                }
            }
        }
        t
    }
}

pub fn detect_linux_tensor_core_unlock() -> bool {
    let env_on = std::env::var("RUSTMESH_TENSOR_UNLOCKED").as_deref() == Ok("1");
    #[cfg(target_os = "linux")]
    {
        if env_on {
            return true;
        }
        if std::path::Path::new("/sys/module/gpu_unlock").exists() {
            return true;
        }
        for param in ["unlock_ada_tensor", "unlock_tensor_fp32_acc"] {
            if let Ok(v) = std::fs::read_to_string(format!("/sys/module/nvidia_rs/parameters/{param}")) {
                if parse_sysfs_bool(&v) {
                    return true;
                }
            }
        }
        if let Ok(mods) = std::fs::read_to_string("/proc/modules") {
            if mods
                .lines()
                .any(|l| l.starts_with("gpu_unlock ") || l.starts_with("gpu-unlock "))
            {
                return true;
            }
        }
    }
    env_on
}

/// Detects the open-source Rust NVIDIA kernel driver (`nvidia_rs.ko` from `nvdriver`) on Linux.
pub fn detect_linux_nvdriver_module() -> bool {
    let env_on = std::env::var("RUSTMESH_NVDRIVER_ACTIVE").as_deref() == Ok("1");
    #[cfg(target_os = "linux")]
    {
        if env_on {
            return true;
        }
        if std::path::Path::new("/sys/module/nvidia_rs").exists() {
            return true;
        }
        if let Ok(mods) = std::fs::read_to_string("/proc/modules") {
            if mods.lines().any(|l| l.starts_with("nvidia_rs ")) {
                return true;
            }
        }
    }
    env_on
}

pub fn detect_bar1_p2p_from_output(text: &str) -> bool {
    text.lines().any(|line| {
        line.trim_start().starts_with("GPU") && (line.contains("OK") || line.contains("NV"))
    })
}

/// Parsed active macOS physical / Thunderbolt / RDMA network interface from `ifconfig`.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacosActiveNic {
    pub name: String,
    pub speed_mbps: Option<u64>,
    pub media_summary: String,
}

/// Maps a macOS `ifconfig` `media:` line (e.g. `autoselect (10Gbase-T <full-duplex>)`,
/// `autoselect (2500Base-T <full-duplex>)`, `1000baseT`, `5000Base-T`, `25G`, `100G`) to Mbps.
#[cfg(any(target_os = "macos", test))]
pub fn parse_macos_media_speed_mbps(media_line: &str) -> Option<u64> {
    let low = media_line.to_ascii_lowercase();
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '-') {
        let clean = tok.trim_matches('-');
        if clean.is_empty() {
            continue;
        }
        if clean.starts_with("100gbase") || clean == "100g" || clean == "100gbps" {
            return Some(100_000);
        }
        if clean.starts_with("50gbase") || clean == "50g" || clean == "50gbps" {
            return Some(50_000);
        }
        if clean.starts_with("40gbase") || clean == "40g" || clean == "40gbps" {
            return Some(40_000);
        }
        if clean.starts_with("25gbase") || clean == "25g" || clean == "25gbps" {
            return Some(25_000);
        }
        if clean.starts_with("10gbase") || clean == "10g" || clean == "10gbps" {
            return Some(10_000);
        }
        if clean.starts_with("5000base") || clean.starts_with("5gbase") {
            return Some(5_000);
        }
        if clean.starts_with("2500base") || clean.starts_with("2.5gbase") {
            return Some(2_500);
        }
        if clean.starts_with("1000base") {
            return Some(1_000);
        }
        if clean.starts_with("100base") {
            return Some(100);
        }
        if clean.starts_with("10base") {
            return Some(10);
        }
    }
    None
}

/// Pure parser extracting active physical Ethernet, Wi-Fi, and Thunderbolt / RDMA interfaces
/// from macOS `ifconfig` output (filtering `status: inactive` and virtual tunnel interfaces).
#[cfg(any(target_os = "macos", test))]
pub fn parse_macos_ifconfig_active_nics(raw: &str) -> Vec<MacosActiveNic> {
    let mut out = Vec::new();
    let mut cur_iface: Option<String> = None;
    let mut cur_flags_up = false;
    let mut cur_status_seen = false;
    let mut cur_status_active = false;
    let mut cur_media = String::new();

    let flush = |iface: Option<String>,
                 flags_up: bool,
                 status_seen: bool,
                 status_active: bool,
                 media: String,
                 dest: &mut Vec<MacosActiveNic>| {
        let Some(name) = iface else {
            return;
        };
        let low = name.to_ascii_lowercase();
        if low.starts_with("lo")
            || low.starts_with("utun")
            || low.starts_with("awdl")
            || low.starts_with("llw")
            || low.starts_with("gif")
            || low.starts_with("stf")
            || low.starts_with("anpi")
            || low.starts_with("ipsec")
            || low.starts_with("p2p")
            || low.starts_with("ap")
            || low.starts_with("vmenet")
        {
            return;
        }
        let is_tb_or_rdma = low.starts_with("bridge")
            || low.starts_with("thunderbolt")
            || low.starts_with("rdma")
            || media.to_ascii_lowercase().contains("thunderbolt");
        let is_active = if low.starts_with("rdma") || low.starts_with("thunderbolt") {
            status_active || (!status_seen && flags_up)
        } else {
            status_active
        };
        if !is_active {
            return;
        }
        let speed_mbps = parse_macos_media_speed_mbps(&media);
        let media_summary = if !media.is_empty() && !media.contains("unknown type") {
            media
        } else if is_tb_or_rdma {
            "Thunderbolt/RDMA".to_string()
        } else {
            "active".to_string()
        };
        dest.push(MacosActiveNic {
            name,
            speed_mbps,
            media_summary,
        });
    };

    for line in raw.lines() {
        let first_non_ws = line.chars().next().is_some_and(|c| !c.is_whitespace());
        if first_non_ws {
            if let Some((hdr_name, rest)) = line.split_once(':') {
                flush(
                    cur_iface.take(),
                    cur_flags_up,
                    cur_status_seen,
                    cur_status_active,
                    std::mem::take(&mut cur_media),
                    &mut out,
                );
                cur_iface = Some(hdr_name.trim().to_string());
                cur_flags_up = rest.contains("<UP,") || rest.contains(",UP,") || rest.contains(",UP>");
                cur_status_seen = false;
                cur_status_active = false;
                continue;
            }
        }
        let trimmed = line.trim();
        if let Some(st) = trimmed.strip_prefix("status:") {
            cur_status_seen = true;
            cur_status_active = st.trim().eq_ignore_ascii_case("active");
        } else if let Some(m) = trimmed.strip_prefix("media:") {
            cur_media = m.trim().to_string();
        }
    }
    flush(
        cur_iface,
        cur_flags_up,
        cur_status_seen,
        cur_status_active,
        cur_media,
        &mut out,
    );
    out
}

/// Returns the fastest active physical / Thunderbolt / RDMA NIC link speed in Mbps from macOS `ifconfig`.
#[cfg(any(target_os = "macos", test))]
pub fn parse_macos_ifconfig_max_link_mbps(raw: &str) -> Option<u64> {
    parse_macos_ifconfig_active_nics(raw)
        .into_iter()
        .filter_map(|n| n.speed_mbps)
        .max()
}

/// Formats active macOS NIC entries for `EndpointSystemInventory.active_nics`.
#[cfg(any(target_os = "macos", test))]
pub fn format_macos_active_nics(raw: &str) -> Vec<String> {
    parse_macos_ifconfig_active_nics(raw)
        .into_iter()
        .map(|n| match n.speed_mbps {
            Some(mbps) => format!("{}: {}Mbps ({}, macOS)", n.name, mbps, n.media_summary),
            None => format!("{}: up ({}, macOS)", n.name, n.media_summary),
        })
        .collect()
}

/// Pure parser extracting the real negotiated media speed in Mbps for the macOS `ifconfig`
/// interface owning `local_ip` (returns `None` when unknown; never fabricates speed).
#[cfg(any(target_os = "macos", test))]
pub fn parse_macos_ifconfig_speed_for_ip(raw: &str, local_ip: &str) -> Option<u64> {
    let mut cur_has_ip = false;
    let mut cur_status_active = false;
    let mut cur_media = String::new();
    let check_block = |has_ip: bool, active: bool, media: &str| -> Option<u64> {
        if has_ip && active {
            parse_macos_media_speed_mbps(media)
        } else {
            None
        }
    };
    for line in raw.lines() {
        let first_non_ws = line.chars().next().is_some_and(|c| !c.is_whitespace());
        if first_non_ws && line.contains(':') {
            if let Some(spd) = check_block(cur_has_ip, cur_status_active, &cur_media) {
                return Some(spd);
            }
            cur_has_ip = false;
            cur_status_active = false;
            cur_media.clear();
            continue;
        }
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("inet ") {
            if rest.split_whitespace().next() == Some(local_ip) {
                cur_has_ip = true;
            }
        } else if let Some(rest) = trimmed.strip_prefix("inet6 ") {
            if let Some(tok) = rest.split_whitespace().next() {
                let ip_part = tok.split('%').next().unwrap_or(tok);
                if ip_part.eq_ignore_ascii_case(local_ip) {
                    cur_has_ip = true;
                }
            }
        } else if let Some(st) = trimmed.strip_prefix("status:") {
            cur_status_active = st.trim().eq_ignore_ascii_case("active");
        } else if let Some(m) = trimmed.strip_prefix("media:") {
            cur_media = m.trim().to_string();
        }
    }
    check_block(cur_has_ip, cur_status_active, &cur_media)
}

fn detect_local_egress_ip(remote_addr: std::net::SocketAddr) -> Option<std::net::IpAddr> {
    let bind_addr: std::net::SocketAddr = if remote_addr.is_ipv6() {
        ([0u16; 8], 0).into()
    } else {
        ([0u8; 4], 0).into()
    };
    let sock = std::net::UdpSocket::bind(bind_addr).ok()?;
    sock.connect(remote_addr).ok()?;
    let local_ip = sock.local_addr().ok()?.ip();
    if local_ip.is_unspecified() || local_ip.is_loopback() {
        None
    } else {
        Some(local_ip)
    }
}

/// Queries the actual OS link speed (in Mbps) of the specific local egress NIC selected by the
/// kernel routing table to reach `remote_addr`. Returns `None` for WAN, Tailscale, loopback, or
/// virtual interfaces without a reported hardware link speed (never guesses from RTT or `.max()`).
pub fn detect_egress_nic_link_mbps(remote_addr: std::net::SocketAddr) -> Option<u64> {
    if remote_addr.ip().is_loopback() || rustmesh_net::is_wan_or_tailscale_addr(remote_addr) {
        return None;
    }
    let local_ip = detect_local_egress_ip(remote_addr)?;
    let ip_str = local_ip.to_string();

    #[cfg(target_os = "linux")]
    {
        if let Some(raw) = run_windowless_capture("ip", &["-o", "addr", "show"]) {
            for line in raw.lines() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() < 4 {
                    continue;
                }
                let iface = parts[1];
                let addr_part = parts[3].split('/').next().unwrap_or("");
                if addr_part.eq_ignore_ascii_case(&ip_str) {
                    let net_dir = std::path::Path::new("/sys/class/net").join(iface);
                    let oper = std::fs::read_to_string(net_dir.join("operstate"))
                        .unwrap_or_default();
                    if oper.trim() != "up" {
                        return None;
                    }
                    let spd = std::fs::read_to_string(net_dir.join("speed")).ok()?;
                    let mbps = spd.trim().parse::<i64>().ok()?;
                    return (mbps > 0).then_some(mbps as u64);
                }
            }
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
        let cmd = format!(
            "$idx = (Get-NetIPAddress -IPAddress '{ip_str}' -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty InterfaceIndex); if ($idx) {{ (Get-NetAdapter -InterfaceIndex $idx -ErrorAction SilentlyContinue | Where-Object {{ $_.Status -eq 'Up' }} | Select-Object -First 1).Speed }}"
        );
        if let Some(out) = run_windowless_capture("powershell", &["-NoProfile", "-Command", &cmd]) {
            if let Ok(bps) = out.trim().parse::<u64>() {
                if bps > 0 {
                    return Some(bps / 1_000_000);
                }
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        run_windowless_capture("ifconfig", &[])
            .and_then(|raw| parse_macos_ifconfig_speed_for_ip(&raw, &ip_str))
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        let _ = ip_str;
        None
    }
}

/// Detects physical NIC link speed in Mbps (e.g. 100 = legacy Cat 5, 1000 = Cat 5e/1GbE, 2500 = 2.5GbE).
pub fn detect_physical_nic_link_mbps() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut best: Option<u64> = None;
        if let Ok(entries) = std::fs::read_dir("/sys/class/net") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name == "lo" || name.starts_with("docker") || name.starts_with("veth") || name.starts_with("tailscale") {
                    continue;
                }
                let oper = std::fs::read_to_string(entry.path().join("operstate")).unwrap_or_default();
                if oper.trim() != "up" {
                    continue;
                }
                if let Ok(spd) = std::fs::read_to_string(entry.path().join("speed")) {
                    if let Ok(mbps) = spd.trim().parse::<i64>() {
                        if mbps > 0 {
                            best = Some(best.map_or(mbps as u64, |b| b.max(mbps as u64)));
                        }
                    }
                }
            }
        }
        best
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(out) = run_windowless_capture(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-NetAdapter -Physical | Where-Object { $_.Status -eq 'Up' } | Measure-Object -Property Speed -Maximum).Maximum",
            ],
        ) {
            if let Ok(bps) = out.trim().parse::<u64>() {
                if bps > 0 {
                    return Some(bps / 1_000_000);
                }
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        run_windowless_capture("ifconfig", &[])
            .and_then(|raw| parse_macos_ifconfig_max_link_mbps(&raw))
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        None
    }
}

pub fn describe_link_diagnostic(mbps: Option<u64>) -> &'static str {
    match mbps {
        Some(m) if m >= 100_000 => "100GbE QSFP28 fabric (sub-5s 40 GB weight sync & multi-node KV transfer; build with --features fast-vaes-tls on Linux/macOS)",
        Some(m) if m >= 25_000 => "25GbE SFP28 link (~13s theoretical 40 GB weight sync; build with --features fast-vaes-tls on Linux/macOS; RDMA/RoCEv2 requires separate validation)",
        Some(m) if m >= 10_000 => "10GbE+ high-speed link (ideal for pipeline split & fast prefill)",
        Some(m) if m >= 2_500 => "2.5GbE link (great for multi-GPU layer split & fast weight sync)",
        Some(m) if m >= 2_000 => "2.4 Gbps Wi-Fi 6/6E / multi-gig link (great for whole-model serving & cached RPC layer splits)",
        Some(m) if m >= 1_000 => "1 Gbps Cat 5e/6 link (good for whole-model routing & 70B layer split with rpc-server -c cache)",
        Some(m) if m >= 100 => "WARNING: 100 Mbps legacy Cat 5 link detected: swap to a Cat 5e/6 cable for 10x faster loads & prefill!",
        _ => "Unknown/virtual link speed",
    }
}

