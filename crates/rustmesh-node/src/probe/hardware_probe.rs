//! Fast 5s GPU heartbeat telemetry sampler and multi-vendor hardware capability probe.

use rustmesh_core::assess_tensor_core_unlock;
use rustmesh_hw::{
    assess_wddm_vram_guard_for_device, probe_all_amd_gpus, probe_all_intel_gpus, probe_amd_gpu,
    sample_all_local_gpus, sample_direct_nvml, GpuDeviceTelemetry,
};
use sysinfo::System;

use super::*;

/// Ultra-lightweight 5-second heartbeat telemetry sampler:
/// prefers zero-subprocess in-process `nvml.dll` (`<50 us`) on single-GPU Windows,
/// aggregates multi-GPU NVIDIA rows via `nvidia-smi`, and falls back to live AMD (`rocm-smi`),
/// Intel (`xpu-smi`/Linux DRM), or Linux `/sys/class/hwmon` (`nvdriver`) telemetry instead of
/// returning static placeholders on non-NVIDIA hosts.
pub fn probe_fast_gpu_telemetry(cap_pct: u8, fallback_free_mib: u64) -> (u64, u32, u32, u32) {
    let cap = cap_pct.clamp(25, 95);
    // Prefer zero-subprocess in-process NVML (`<50 us`, zero `nvidia-smi` fork per 5s heartbeat!).
    if let Some(nv) = sample_direct_nvml(0) {
        let free_eff = if nv.free_vram_mib > 0 {
            nv.free_vram_mib
        } else {
            fallback_free_mib
        };
        let capped = ((free_eff as f64) * (cap as f64 / 100.0)).round() as u64;
        return (
            capped,
            nv.gpu_temp_c,
            nv.gpu_power_w,
            nv.gpu_util_pct,
        );
    }
    if let Some(smi) = run_windowless_capture(
        "nvidia-smi",
        &[
            "--query-gpu=memory.free,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
    ) {
        let mut total_free_mib = 0u64;
        let mut max_temp = 0u32;
        let mut total_power = 0u32;
        let mut util_sum = 0u64;
        let mut count = 0u64;
        for line in smi.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.len() >= 4 {
                total_free_mib = total_free_mib.saturating_add(parts[0].parse::<u64>().unwrap_or(0));
                util_sum = util_sum.saturating_add(parts[1].parse::<u64>().unwrap_or(0));
                max_temp = max_temp.max(parts[2].parse::<u32>().unwrap_or(0));
                total_power = total_power.saturating_add(
                    parts[3].parse::<f64>().map(|w| w.round() as u32).unwrap_or(0),
                );
                count += 1;
            }
        }
        if let Some(avg_util) = util_sum.checked_div(count) {
            let free_eff = if total_free_mib > 0 { total_free_mib } else { fallback_free_mib };
            let capped = ((free_eff as f64) * (cap as f64 / 100.0)).round() as u64;
            return (capped, max_temp, total_power, avg_util as u32);
        }
    }
    let mut sys_mem = System::new();
    sys_mem.refresh_memory();
    let real_total_ram_mib = (sys_mem.total_memory() / (1024 * 1024)).max(4_096);
    if let Some(amd) = probe_amd_gpu(real_total_ram_mib) {
        // Strix Halo / UMA APUs are already bounded to 75% wired UMA inside `probe_amd_gpu`;
        // do not apply a second 0.75x multiplier on top.
        let capped = if amd.is_unified_memory_apu {
            amd.free_vram_mib
        } else {
            ((amd.free_vram_mib as f64) * (cap as f64 / 100.0)).round() as u64
        };
        return (capped, amd.gpu_temp_c, amd.gpu_power_w, amd.gpu_util_pct);
    }
    if let Some(intel) = probe_all_intel_gpus() {
        let capped = ((intel.aggregate_free_vram_mib as f64) * (cap as f64 / 100.0)).round() as u64;
        return (capped, intel.max_temp_c, intel.total_power_w, intel.avg_util_pct);
    }
    // macOS Apple Silicon live UMA memory & thermal-pressure telemetry (zero sudo required; zero fabricated W/°C).
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        if let Some(g) = sample_all_local_gpus(0, cap).into_iter().next() {
            return (g.wddm_safe_mib.max(g.free_vram_mib), g.temperature_c, g.power_draw_w, g.utilization_gpu_pct);
        }
        let avail_mib = sys_mem.available_memory() / (1024 * 1024);
        let max_wired_mib = rustmesh_hw::detect_macos_wired_uma_limit_mib(real_total_ram_mib, cap);
        let free_uma_mib = avail_mib.min(max_wired_mib).max(fallback_free_mib.min(max_wired_mib));
        return (free_uma_mib, 0, 0, 0);
    }
    // Lock-free Linux `/sys/class/hwmon` (`name = nvdriver`) fallback when `nvidia-smi` is absent.
    if let Some(hw) = probe_linux_nvdriver_hwmon() {
        return (
            fallback_free_mib,
            hw.temp_c.unwrap_or(0),
            hw.power_w.unwrap_or(0),
            hw.gpu_util_pct.unwrap_or(0),
        );
    }
    (fallback_free_mib, 0, 0, 0)
}

pub fn probe_local_hardware(polite_vram_cap_pct: u8) -> HardwareProbeSnapshot {
    let cap = polite_vram_cap_pct.clamp(25, 95);
    let mut sys = System::new_all();
    sys.refresh_memory();
    let total_ram_mib = sys.total_memory() / (1024 * 1024);
    let hostname = System::host_name().unwrap_or_else(|| "rustmesh-node".to_string());
    let os_family = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let available_engines = detect_available_engines();
    let detected_link_mbps = detect_physical_nic_link_mbps();

    // 1. NVIDIA CUDA via windowless nvidia-smi (Windows / Linux): enumerates ALL NVIDIA GPUs!
    if let Some(smi) = run_windowless_capture(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,power.max_limit",
            "--format=csv,noheader,nounits",
        ],
    ) {
        let rows: Vec<Vec<&str>> = smi
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| l.split(',').map(str::trim).collect::<Vec<&str>>())
            .filter(|p| p.len() >= 3 && !p[0].is_empty())
            .collect();
        if !rows.is_empty() {
            let gpu_count = rows.len();
            let first_name = rows[0][0].to_string();
            let all_same = rows.iter().all(|p| p[0] == first_name);
            let gpu_model = if gpu_count == 1 {
                first_name.clone()
            } else if all_same {
                format!("{gpu_count}x {first_name}")
            } else {
                format!("{gpu_count}x NVIDIA ({first_name} + mixed)")
            };
            let mut total_mib = 0u64;
            let mut free_mib = 0u64;
            let mut util_sum = 0u64;
            let mut max_temp = 0u32;
            let mut total_power = 0u32;
            let mut total_power_limit = 0u32;
            let mut total_power_max = 0u32;
            let mut max_bw = 0.0_f64;
            let mut total_tflops = 0.0_f64;

            let nvdriver_telemetry = probe_nvdriver_runtime_telemetry();
            let tensor_unlocked =
                detect_linux_tensor_core_unlock() || nvdriver_telemetry.unlock_tensor_fp32_acc;

            for parts in &rows {
                let row_name = parts[0];
                let row_total = parts[1].parse::<u64>().unwrap_or(0);
                let row_free = parts[2].parse::<u64>().unwrap_or(0).min(row_total);
                total_mib = total_mib.saturating_add(row_total);
                free_mib = free_mib.saturating_add(row_free);
                util_sum = util_sum.saturating_add(
                    parts
                        .get(3)
                        .and_then(|s| s.parse::<u64>().ok())
                        .or_else(|| nvdriver_telemetry.hwmon_gpu_util_pct.map(u64::from))
                        .unwrap_or(0),
                );
                max_temp = max_temp.max(
                    parts
                        .get(4)
                        .and_then(|s| s.parse::<u32>().ok())
                        .or(nvdriver_telemetry.hwmon_temp_c)
                        .unwrap_or(0),
                );
                total_power = total_power.saturating_add(
                    parts
                        .get(5)
                        .and_then(|s| s.parse::<f64>().ok())
                        .map(|w| w.round() as u32)
                        .or(nvdriver_telemetry.hwmon_power_w)
                        .unwrap_or(0),
                );
                total_power_limit = total_power_limit.saturating_add(
                    parts
                        .get(10)
                        .and_then(|s| s.parse::<f64>().ok())
                        .map(|w| w.round() as u32)
                        .unwrap_or(0),
                );
                total_power_max = total_power_max.saturating_add(
                    parts
                        .get(11)
                        .and_then(|s| s.parse::<f64>().ok())
                        .map(|w| w.round() as u32)
                        .unwrap_or(0),
                );
                let (row_bw, row_base_tflops) = estimate_gpu_specs(row_name, row_total);
                max_bw = max_bw.max(row_bw);
                let unlock_assess = assess_tensor_core_unlock(row_name, &os_family, tensor_unlocked);
                let row_tflops = if tensor_unlocked {
                    unlock_assess.effective_fp16_tensor_tflops.max(row_base_tflops)
                } else {
                    row_base_tflops
                };
                total_tflops += row_tflops;
            }
            let pcie_gen_cur = rows[0].get(6).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            let pcie_gen_max = rows[0].get(7).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            let pcie_width_cur = rows[0].get(8).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            let pcie_width_max = rows[0].get(9).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            let capped = ((free_mib as f64) * (cap as f64 / 100.0)).round() as u64;
            let has_bar1_p2p = nvdriver_telemetry.dyn_bar1_p2p_enabled
                || nvdriver_telemetry.linux_peermem_loaded
                || run_windowless_capture("nvidia-smi", &["topo", "-p2p", "r"])
                    .map(|t| detect_bar1_p2p_from_output(&t))
                    .unwrap_or(false);
            let mut gpus: Vec<GpuDeviceTelemetry> = sample_direct_nvml(0)
                .map(|nv| nv.devices)
                .filter(|d| !d.is_empty())
                .unwrap_or_default();
            if gpus.len() == rows.len() {
                for (idx, parts) in rows.iter().enumerate() {
                    let row_limit = parts
                        .get(10)
                        .and_then(|s| s.parse::<f64>().ok())
                        .map(|w| w.round() as u32)
                        .unwrap_or(0);
                    if gpus[idx].power_limit_w == 0 && row_limit > 0 {
                        gpus[idx].power_limit_w = row_limit;
                    }
                    if gpus[idx].pcie_gen == 0 {
                        gpus[idx].pcie_gen =
                            parts.get(6).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                    }
                    if gpus[idx].pcie_width == 0 {
                        gpus[idx].pcie_width =
                            parts.get(8).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                    }
                    let budget =
                        ((gpus[idx].total_vram_mib as f64) * (cap as f64 / 100.0)).round() as u64;
                    gpus[idx].wddm_safe_mib = gpus[idx].wddm_safe_mib.min(
                        budget
                            .saturating_sub(gpus[idx].used_vram_mib)
                            .min(gpus[idx].free_vram_mib),
                    );
                }
            } else {
                gpus = rows
                    .iter()
                    .enumerate()
                    .map(|(idx, parts)| {
                        let row_name = parts[0].to_string();
                        let row_total = parts[1].parse::<u64>().unwrap_or(0);
                        let row_free = parts[2]
                            .parse::<u64>()
                            .unwrap_or(0)
                            .min(row_total);
                        let row_used = row_total.saturating_sub(row_free);
                        let row_util = parts
                            .get(3)
                            .and_then(|s| s.parse::<u32>().ok())
                            .or(nvdriver_telemetry.hwmon_gpu_util_pct)
                            .unwrap_or(0);
                        let row_temp = parts
                            .get(4)
                            .and_then(|s| s.parse::<u32>().ok())
                            .or(nvdriver_telemetry.hwmon_temp_c)
                            .unwrap_or(0);
                        let row_power = parts
                            .get(5)
                            .and_then(|s| s.parse::<f64>().ok())
                            .map(|w| w.round() as u32)
                            .or(nvdriver_telemetry.hwmon_power_w)
                            .unwrap_or(0);
                        let row_pcie_gen =
                            parts.get(6).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                        let row_pcie_width =
                            parts.get(8).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                        let row_power_limit = parts
                            .get(10)
                            .and_then(|s| s.parse::<f64>().ok())
                            .map(|w| w.round() as u32)
                            .unwrap_or(0);
                        let base_safe = if cfg!(target_os = "windows") {
                            assess_wddm_vram_guard_for_device(
                                &row_name, row_total, row_used, row_free, row_util, row_power, 0,
                            )
                            .safe_allocatable_mib
                        } else {
                            (((row_total as f64) * 0.92).round() as u64)
                                .saturating_sub(row_used)
                                .min(row_free)
                        };
                        let budget = ((row_total as f64) * (cap as f64 / 100.0)).round() as u64;
                        let wddm_safe = base_safe.min(budget.saturating_sub(row_used).min(row_free));
                        let util_mem = nvdriver_telemetry.hwmon_mem_util_pct.unwrap_or_else(|| {
                            row_used
                                .saturating_mul(100)
                                .checked_div(row_total)
                                .unwrap_or(0) as u32
                        });
                        let arch_str = serde_json::to_value(rustmesh_hw::classify_accelerator(
                            &row_name, row_total, &os_family,
                        ))
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_string))
                        .unwrap_or_else(|| "nvidia_cuda".to_string());
                        GpuDeviceTelemetry {
                            index: idx as u32,
                            name: row_name,
                            vendor: "nvidia".to_string(),
                            architecture: arch_str,
                            total_vram_mib: row_total,
                            used_vram_mib: row_used,
                            free_vram_mib: row_free,
                            wddm_safe_mib: wddm_safe,
                            temperature_c: row_temp,
                            power_draw_w: row_power,
                            power_limit_w: row_power_limit,
                            utilization_gpu_pct: row_util,
                            utilization_mem_pct: util_mem,
                            pcie_gen: row_pcie_gen,
                            pcie_width: row_pcie_width,
                            driver_version: String::new(),
                            thermal_throttling: row_temp >= 84,
                        }
                    })
                    .collect();
            }
            return HardwareProbeSnapshot {
                hostname,
                os_family,
                arch,
                accelerator_vendor: "nvidia".to_string(),
                gpu_model,
                total_vram_or_uma_mib: total_mib,
                usable_vram_mib: capped,
                gpu_util_pct: (util_sum / gpu_count as u64) as u32,
                gpu_temp_c: max_temp,
                gpu_power_w: total_power,
                gpu_power_limit_w: total_power_limit,
                gpu_power_max_w: total_power_max,
                pcie_gen_cur,
                pcie_gen_max,
                pcie_width_cur,
                pcie_width_max,
                mem_bandwidth_gbps: max_bw,
                fp16_tflops: (total_tflops * 10.0).round() / 10.0,
                fp16_tensor_unlocked: tensor_unlocked,
                supports_bar1_p2p: has_bar1_p2p,
                supports_tb5_rdma_jaccl: false,
                detected_link_mbps,
                available_engines,
                nvdriver_telemetry,
                gpus,
            };
        }
    }

    // 2. Leading AMD GPUs & Unified-Memory APUs (RDNA 4 RX 9070 XT, Strix Halo 8060S UMA, RDNA 3 RX 7900 XTX, CDNA 3/4 MI300X/MI355X)
    if let Some(amd) = probe_amd_gpu(total_ram_mib) {
        let mut amd_gpus = probe_all_amd_gpus(total_ram_mib);
        for g in amd_gpus.iter_mut() {
            if !g.architecture.contains("uma") {
                let budget = ((g.total_vram_mib as f64) * (cap as f64 / 100.0)).round() as u64;
                g.wddm_safe_mib = g
                    .wddm_safe_mib
                    .min(budget.saturating_sub(g.used_vram_mib).min(g.free_vram_mib));
            }
        }
        let pcie_gen_cur = amd_gpus.first().map(|g| g.pcie_gen).unwrap_or(0);
        let pcie_width_cur = amd_gpus.first().map(|g| g.pcie_width).unwrap_or(0);
        let capped = if amd.is_unified_memory_apu {
            amd.free_vram_mib
        } else {
            ((amd.free_vram_mib as f64) * (cap as f64 / 100.0)).round() as u64
        };
        return HardwareProbeSnapshot {
            hostname,
            os_family,
            arch,
            accelerator_vendor: "amd".to_string(),
            gpu_model: amd.device_name,
            total_vram_or_uma_mib: amd.total_vram_mib,
            usable_vram_mib: capped,
            gpu_util_pct: amd.gpu_util_pct,
            gpu_temp_c: amd.gpu_temp_c,
            gpu_power_w: amd.gpu_power_w,
            gpu_power_limit_w: amd.gpu_power_limit_w,
            gpu_power_max_w: 0,
            pcie_gen_cur,
            pcie_gen_max: pcie_gen_cur,
            pcie_width_cur,
            pcie_width_max: pcie_width_cur,
            mem_bandwidth_gbps: amd.mem_bandwidth_gbps,
            fp16_tflops: amd.fp16_tflops,
            fp16_tensor_unlocked: false,
            supports_bar1_p2p: false,
            supports_tb5_rdma_jaccl: false,
            detected_link_mbps,
            available_engines,
            nvdriver_telemetry: NvdriverRuntimeTelemetry::default(),
            gpus: amd_gpus,
        };
    }

    // 3. Multi-GPU Intel Arc Pro Workstation & Desktop (B70/B65 32GB @ 608 GB/s, B60/B60 Dual, B580, A770)
    if let Some(intel) = probe_all_intel_gpus() {
        let mut intel_gpus = intel.to_gpu_device_telemetry_vec();
        for g in intel_gpus.iter_mut() {
            let budget = ((g.total_vram_mib as f64) * (cap as f64 / 100.0)).round() as u64;
            g.wddm_safe_mib = g
                .wddm_safe_mib
                .min(budget.saturating_sub(g.used_vram_mib).min(g.free_vram_mib));
        }
        let pcie_gen_cur = intel_gpus.first().map(|g| g.pcie_gen).unwrap_or(0);
        let pcie_width_cur = intel_gpus.first().map(|g| g.pcie_width).unwrap_or(0);
        let power_limit_sum: u32 = intel_gpus.iter().map(|g| g.power_limit_w).sum();
        let capped = ((intel.aggregate_free_vram_mib as f64) * (cap as f64 / 100.0)).round() as u64;
        return HardwareProbeSnapshot {
            hostname,
            os_family,
            arch,
            accelerator_vendor: "intel".to_string(),
            gpu_model: intel.display_label,
            total_vram_or_uma_mib: intel.aggregate_total_vram_mib,
            usable_vram_mib: capped,
            gpu_util_pct: intel.avg_util_pct,
            gpu_temp_c: intel.max_temp_c,
            gpu_power_w: intel.total_power_w,
            gpu_power_limit_w: power_limit_sum,
            gpu_power_max_w: 0,
            pcie_gen_cur,
            pcie_gen_max: pcie_gen_cur,
            pcie_width_cur,
            pcie_width_max: pcie_width_cur,
            mem_bandwidth_gbps: intel.per_gpu_bandwidth_gbps,
            fp16_tflops: intel.aggregate_fp16_tflops,
            fp16_tensor_unlocked: false,
            supports_bar1_p2p: false,
            supports_tb5_rdma_jaccl: false,
            detected_link_mbps,
            available_engines,
            nvdriver_telemetry: NvdriverRuntimeTelemetry::default(),
            gpus: intel_gpus,
        };
    }

    // 4. macOS Apple Silicon Unified Memory + Thunderbolt 5 RDMA JACCL probe (aarch64 ONLY;
    // never misclassify legacy x86_64 Intel Macs as Apple Silicon UMA!)
    if os_family == "macos" && arch == "aarch64" {
        let chip = run_windowless_capture("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"])
            .or_else(|| run_windowless_capture("sysctl", &["-n", "machdep.cpu.brand_string"]))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Apple Silicon Metal GPU".to_string());
        let usable_uma_mib = rustmesh_hw::detect_macos_wired_uma_limit_mib(total_ram_mib, cap);
        let (bw, tflops) = estimate_gpu_specs(&chip, total_ram_mib);
        let rdma_out = run_windowless_capture("ibv_devices", &[])
            .or_else(|| run_windowless_capture("ifconfig", &["-l"]))
            .unwrap_or_default();
        let supports_tb5 = detect_tb5_rdma_from_output(&rdma_out);
        let mut apple_gpus = sample_all_local_gpus(0, cap);
        if apple_gpus.is_empty() {
            let used_uma = total_ram_mib.saturating_sub(usable_uma_mib);
            apple_gpus.push(GpuDeviceTelemetry {
                index: 0,
                name: chip.clone(),
                vendor: "apple".to_string(),
                architecture: "apple_silicon_uma".to_string(),
                total_vram_mib: total_ram_mib,
                used_vram_mib: used_uma,
                free_vram_mib: usable_uma_mib,
                wddm_safe_mib: usable_uma_mib,
                temperature_c: 0,
                power_draw_w: 0,
                power_limit_w: 0,
                utilization_gpu_pct: 0,
                utilization_mem_pct: used_uma
                    .saturating_mul(100)
                    .checked_div(total_ram_mib)
                    .unwrap_or(0) as u32,
                pcie_gen: 0,
                pcie_width: 0,
                driver_version: String::new(),
                thermal_throttling: false,
            });
        }
        let primary_apple_gpu = apple_gpus.first();
        let live_util = primary_apple_gpu
            .map(|g| g.utilization_gpu_pct)
            .unwrap_or(0);
        let live_temp = primary_apple_gpu.map(|g| g.temperature_c).unwrap_or(0);
        let live_power = primary_apple_gpu.map(|g| g.power_draw_w).unwrap_or(0);
        return HardwareProbeSnapshot {
            hostname,
            os_family,
            arch,
            accelerator_vendor: "apple".to_string(),
            gpu_model: chip,
            total_vram_or_uma_mib: total_ram_mib,
            usable_vram_mib: usable_uma_mib,
            gpu_util_pct: live_util,
            gpu_temp_c: live_temp,
            gpu_power_w: live_power,
            gpu_power_limit_w: 0,
            gpu_power_max_w: 0,
            pcie_gen_cur: 0,
            pcie_gen_max: 0,
            pcie_width_cur: 0,
            pcie_width_max: 0,
            mem_bandwidth_gbps: bw,
            fp16_tflops: tflops,
            fp16_tensor_unlocked: false,
            supports_bar1_p2p: false,
            supports_tb5_rdma_jaccl: supports_tb5,
            detected_link_mbps,
            available_engines,
            nvdriver_telemetry: NvdriverRuntimeTelemetry::default(),
            gpus: apple_gpus,
        };
    }

    // 5. Fallback CPU-only contributor: NEVER report host RAM as discrete GPU VRAM.
    let _ = total_ram_mib;
    HardwareProbeSnapshot {
        hostname,
        os_family,
        arch,
        accelerator_vendor: "cpu".to_string(),
        gpu_model: "CPU-Only Node (No Discrete GPU Detected)".to_string(),
        total_vram_or_uma_mib: 0,
        usable_vram_mib: 0,
        gpu_util_pct: 0,
        gpu_temp_c: 0,
        gpu_power_w: 0,
        gpu_power_limit_w: 0,
        gpu_power_max_w: 0,
        pcie_gen_cur: 0,
        pcie_gen_max: 0,
        pcie_width_cur: 0,
        pcie_width_max: 0,
        mem_bandwidth_gbps: 0.0,
        fp16_tflops: 0.0,
        fp16_tensor_unlocked: false,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        detected_link_mbps,
        available_engines,
        nvdriver_telemetry: NvdriverRuntimeTelemetry::default(),
        gpus: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvdriver_sysfs_and_hwmon_parser_handles_upstream_params_and_aliases() {
        let base = std::env::temp_dir().join(format!(
            "rustmesh_nvdriver_probe_test_{}",
            std::process::id()
        ));
        let params = base.join("parameters");
        let hwmon0 = base.join("hwmon").join("hwmon0");
        let hwmon1 = base.join("hwmon").join("hwmon1");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&params).unwrap();
        std::fs::create_dir_all(&hwmon0).unwrap();
        std::fs::create_dir_all(&hwmon1).unwrap();

        // Upstream primary parameter names: dyn_bar1_p2p, unlock_ada_tensor, per-BDF maps, force_p2p=0x211
        std::fs::write(params.join("dyn_bar1_p2p"), "1\n").unwrap();
        std::fs::write(params.join("unlock_ada_tensor"), "Y\n").unwrap();
        std::fs::write(params.join("enable_resizable_bar"), "1\n").unwrap();
        std::fs::write(params.join("disable_ecc"), "1\n").unwrap();
        std::fs::write(params.join("force_p2p"), "0x211\n").unwrap();
        std::fs::write(params.join("v100_hbm_ndiv"), "0\n").unwrap();
        std::fs::write(params.join("v100_hbm_ndiv_map"), "0000:81:00.0=67,82:00.0=82\n").unwrap();
        std::fs::write(params.join("v100_p0_gpc_ndiv"), "172\n").unwrap();
        std::fs::write(params.join("p100_hbm_ndiv"), "62\n").unwrap();
        std::fs::write(params.join("gddr5x_timing_profile"), "0\n").unwrap();
        std::fs::write(params.join("gddr5x_timing_map"), "0000:01:00.0=2\n").unwrap();

        // Unrelated hwmon0 + real nvdriver hwmon1
        std::fs::write(hwmon0.join("name"), "k10temp\n").unwrap();
        std::fs::write(hwmon1.join("name"), "nvdriver\n").unwrap();
        std::fs::write(hwmon1.join("temp1_input"), "54000\n").unwrap();
        std::fs::write(hwmon1.join("power1_average"), "187000000\n").unwrap();
        std::fs::write(hwmon1.join("gpc_clock_mhz"), "1425\n").unwrap();
        std::fs::write(hwmon1.join("mem_clock_mhz"), "1107\n").unwrap();
        std::fs::write(hwmon1.join("gpu_util_pct"), "76\n").unwrap();
        std::fs::write(hwmon1.join("mem_util_pct"), "61\n").unwrap();

        let t = parse_nvdriver_sysfs_dir(&params, Some(&base.join("hwmon")), true, true);
        assert!(t.linux_nvidia_rs_loaded);
        assert!(t.linux_peermem_loaded);
        assert!(t.linux_nvdriver_hwmon_active);
        assert!(t.unlock_tensor_fp32_acc);
        assert!(t.dyn_bar1_p2p_enabled);
        assert!(t.enable_resizable_bar);
        assert!(t.disable_ecc);
        assert_eq!(t.force_p2p_raw.as_deref(), Some("0x211"));
        assert_eq!(t.v100_hbm_ndiv, Some(82));
        assert_eq!(t.v100_p0_gpc_ndiv, Some(172));
        assert_eq!(t.p100_hbm_ndiv, Some(62));
        assert_eq!(t.gddr5x_timing_profile.as_deref(), Some("0000:01:00.0=2"));
        assert_eq!(t.hwmon_temp_c, Some(54));
        assert_eq!(t.hwmon_power_w, Some(187));
        assert_eq!(t.hwmon_gpc_clock_mhz, Some(1425));
        assert_eq!(t.hwmon_mem_clock_mhz, Some(1107));
        assert_eq!(t.hwmon_gpu_util_pct, Some(76));
        assert_eq!(t.hwmon_mem_util_pct, Some(61));

        // Legacy fallback keys still work (RMDynBar1P2PEnable + unlock_tensor_fp32_acc)
        std::fs::remove_file(params.join("dyn_bar1_p2p")).unwrap();
        std::fs::remove_file(params.join("unlock_ada_tensor")).unwrap();
        std::fs::remove_file(params.join("force_p2p")).unwrap();
        std::fs::write(params.join("RMDynBar1P2PEnable"), "1\n").unwrap();
        std::fs::write(params.join("unlock_tensor_fp32_acc"), "1\n").unwrap();
        let legacy = parse_nvdriver_sysfs_dir(&params, None, true, false);
        assert!(legacy.dyn_bar1_p2p_enabled);
        assert!(legacy.unlock_tensor_fp32_acc);
        assert!(!legacy.linux_nvdriver_hwmon_active);

        let _ = std::fs::remove_dir_all(&base);
    }
}
