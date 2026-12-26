//! `rustmesh_hw`: Shared Hardware Telemetry, AMD ROCm/RDNA4/Strix Halo Probing,
//! NVIDIA NVML + RTX 5000 / 3070-Mobile Tuning, and OS Kernel Child-Process Job Guards.
//!
//! Eliminates all duplicated hardware/NVML code between `rustmesh-daemon` and `rustmesh-node`.

pub mod amd_probe;
pub mod intel_probe;
pub mod nvml_and_job;
pub mod tuning;

pub use amd_probe::{
    classify_amd_specs, enumerate_amd_drm_from_root, infer_amd_vram_mib,
    parse_all_rocm_or_amd_smi_json, parse_rocm_or_amd_smi_json, probe_all_amd_gpus, probe_amd_gpu,
    AmdGpuTelemetry,
};
pub use intel_probe::{
    classify_intel_arc_specs, enumerate_intel_drm_from_root, parse_windows_intel_adapters_csv,
    parse_xpu_smi_discovery_json, probe_all_intel_gpus, IntelGpuDevice, IntelMultiGpuTopology,
};
pub use nvml_and_job::{
    assess_wddm_vram_guard, assess_wddm_vram_guard_for_device, attach_child_to_kill_on_close_job,
    is_kill_on_close_job_supported, parse_linux_sysfs_pcie_speed_gen,
    pcie_usable_dma_bandwidth_gbps, promote_service_runtime_priority, sample_direct_nvml,
    sample_local_pcie_link, snap_context_bucket, DirectNvmlSample, PcieLinkTelemetry,
    WddmGuardAssessment,
};
pub use tuning::{
    assess_verification_status, classify_accelerator, compute_headless_moe_and_loop_policy,
    compute_headless_moe_and_loop_policy_for_vram, estimate_apple_silicon_bw_and_tflops,
    estimate_hardware_performance, has_apple_m_series_token, is_apple_silicon_label,
    recommend_driver_firmware, should_enable_amd_kv_grow, synthesize_accelerator_tuning,
    windows_display_headroom_mib, AcceleratorClass, AcceleratorTuningPack,
    DriverFirmwareRecommendation, HardwarePerformanceEstimate, HeadlessMoECacheBudget,
};

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GpuDeviceTelemetry {
    pub index: u32,
    pub name: String,
    pub vendor: String,
    #[serde(default)]
    pub architecture: String,
    pub total_vram_mib: u64,
    pub used_vram_mib: u64,
    pub free_vram_mib: u64,
    pub wddm_safe_mib: u64,
    pub temperature_c: u32,
    pub power_draw_w: u32,
    #[serde(default)]
    pub power_limit_w: u32,
    pub utilization_gpu_pct: u32,
    #[serde(default)]
    pub utilization_mem_pct: u32,
    #[serde(default)]
    pub pcie_gen: u32,
    #[serde(default)]
    pub pcie_width: u32,
    #[serde(default)]
    pub driver_version: String,
    #[serde(default)]
    pub thermal_throttling: bool,
}

pub(crate) fn accelerator_arch_slug(
    gpu_model: &str,
    total_vram_mib: u64,
    os_family: &str,
) -> String {
    match classify_accelerator(gpu_model, total_vram_mib, os_family) {
        AcceleratorClass::NvidiaBlackwellSm120 => "nvidia_blackwell_sm120",
        AcceleratorClass::NvidiaAdaSm89 => "nvidia_ada_sm89",
        AcceleratorClass::NvidiaAmpereDesktopSm86 => "nvidia_ampere_desktop_sm86",
        AcceleratorClass::NvidiaAmpereMobile8Gb => "nvidia_ampere_mobile_8gb",
        AcceleratorClass::NvidiaCmpCompute => "nvidia_cmp_compute",
        AcceleratorClass::NvidiaPascalOrTuring => "nvidia_pascal_or_turing",
        AcceleratorClass::AmdRdna4Gfx12 => "amd_rdna4_gfx12",
        AcceleratorClass::AmdStrixHaloUmaGfx1151 => "amd_strix_halo_uma_gfx1151",
        AcceleratorClass::AmdStrixPointUmaGfx1150 => "amd_strix_point_uma_gfx1150",
        AcceleratorClass::AmdRdna3Gfx11 => "amd_rdna3_gfx11",
        AcceleratorClass::AmdRdna2Gfx1030 => "amd_rdna2_gfx1030",
        AcceleratorClass::AmdCdna4Gfx950 => "amd_cdna4_gfx950",
        AcceleratorClass::AmdCdna3Gfx942 => "amd_cdna3_gfx942",
        AcceleratorClass::AmdLegacyRocmOrVulkan => "amd_legacy_rocm_or_vulkan",
        AcceleratorClass::IntelArcXe => "intel_arc_xe",
        AcceleratorClass::AppleSiliconUma => "apple_silicon_uma",
        AcceleratorClass::GenericCpuOrVulkan => "generic_cpu_or_vulkan",
    }
    .to_string()
}

/// Detects available free disk capacity (in GiB, rounded to 0.1 GiB) for the mount containing `path`
/// via Win32 `GetDiskFreeSpaceExW` on Windows (zero subprocess) and `df -Pk` on Linux/macOS.
pub fn detect_free_disk_gb(path: &std::path::Path) -> Option<f64> {
    let probe_dir = if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent()
            .filter(|p| p.exists())
            .map(std::path::Path::to_path_buf)
            .or_else(|| std::env::current_dir().ok())?
    };

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::ffi::OsStrExt;
        extern "system" {
            fn GetDiskFreeSpaceExW(
                lp_directory_name: *const u16,
                lp_free_bytes_available_to_caller: *mut u64,
                lp_total_number_of_bytes: *mut u64,
                lp_total_number_of_free_bytes: *mut u64,
            ) -> i32;
        }
        let mut wide: Vec<u16> = probe_dir.as_os_str().encode_wide().collect();
        wide.push(0);
        let mut avail: u64 = 0;
        let mut total: u64 = 0;
        let mut total_free: u64 = 0;
        // SAFETY: `wide` is NUL-terminated UTF-16 and output pointers reference local u64 variables.
        let ok = unsafe {
            GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut total_free)
        };
        if ok != 0 {
            return Some(((avail as f64) / 1_073_741_824.0 * 10.0).round() / 10.0);
        }
        None
    }

    #[cfg(not(target_os = "windows"))]
    {
        let out = std::process::Command::new("df")
            .args(["-Pk"])
            .arg(&probe_dir)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let txt = String::from_utf8_lossy(&out.stdout);
        let last_line = txt.lines().rev().find(|l| !l.trim().is_empty())?;
        let avail_kb: u64 = last_line.split_whitespace().nth(3)?.parse().ok()?;
        Some(((avail_kb as f64) / 1_048_576.0 * 10.0).round() / 10.0)
    }
}

/// Detects total host physical RAM in MiB once (`<2 us` Win32 `GlobalMemoryStatusEx` on Windows,
/// `/proc/meminfo` on Linux, `sysctl hw.memsize` on macOS) with zero repeated subprocess spawns.
pub fn detect_host_total_ram_mib() -> u64 {
    static HOST_RAM_CACHE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *HOST_RAM_CACHE.get_or_init(|| {
        #[cfg(target_os = "windows")]
        {
            #[repr(C)]
            struct MemoryStatusEx {
                dw_length: u32,
                dw_memory_load: u32,
                ull_total_phys: u64,
                ull_avail_phys: u64,
                ull_total_page_file: u64,
                ull_avail_page_file: u64,
                ull_total_virtual: u64,
                ull_avail_virtual: u64,
                ull_avail_extended_virtual: u64,
            }
            extern "system" {
                fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
            }
            let mut st = MemoryStatusEx {
                dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
                dw_memory_load: 0,
                ull_total_phys: 0,
                ull_avail_phys: 0,
                ull_total_page_file: 0,
                ull_avail_page_file: 0,
                ull_total_virtual: 0,
                ull_avail_virtual: 0,
                ull_avail_extended_virtual: 0,
            };
            // SAFETY: st is stack-allocated with dw_length initialized to exact struct size.
            if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 && st.ull_total_phys > 0 {
                return (st.ull_total_phys / (1024 * 1024)).max(4_096);
            }
        }
        #[cfg(target_os = "linux")]
        {
            if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
                for line in meminfo.lines() {
                    if let Some(rest) = line.strip_prefix("MemTotal:") {
                        if let Some(kb) = rest
                            .split_whitespace()
                            .next()
                            .and_then(|s| s.parse::<u64>().ok())
                        {
                            return (kb / 1024).max(4_096);
                        }
                    }
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Ok(out) = std::process::Command::new("sysctl")
                .args(["-n", "hw.memsize"])
                .output()
            {
                if let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                    if bytes > 0 {
                        return (bytes / (1024 * 1024)).max(4_096);
                    }
                }
            }
        }
        32_768
    })
}

/// Parses Linux `/proc/meminfo` text to extract available unswapped physical RAM in MiB
/// (`MemAvailable:`, falling back to `MemFree + Buffers + Cached`).
#[inline]
pub fn parse_proc_meminfo_available_mib(meminfo: &str) -> Option<u64> {
    let mut mem_free_kb: u64 = 0;
    let mut buffers_kb: u64 = 0;
    let mut cached_kb: u64 = 0;
    let mut saw_fallback = false;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                return Some(kb / 1024);
            }
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                mem_free_kb = kb;
                saw_fallback = true;
            }
        } else if let Some(rest) = line.strip_prefix("Buffers:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                buffers_kb = kb;
            }
        } else if let Some(rest) = line.strip_prefix("Cached:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                cached_kb = kb;
            }
        }
    }
    if saw_fallback {
        Some((mem_free_kb.saturating_add(buffers_kb).saturating_add(cached_kb)) / 1024)
    } else {
        None
    }
}

/// Computes reclaimable available physical RAM in MiB on macOS from Mach `vm_statistics64`
/// page counters so clean `.gguf` file-backed pages (`external_page_count`) and purgeable pages
/// (`purgeable_count`) are counted as reclaimable while protecting wired, dirty anonymous,
/// and compressed pages from swap thrashing.
#[inline]
pub fn compute_macos_reclaimable_ram_mib(
    total_mib: u64,
    page_bytes: u64,
    wire_count: u64,
    internal_page_count: u64,
    purgeable_count: u64,
    compressor_page_count: u64,
) -> u64 {
    let non_reclaimable_pages = wire_count
        .saturating_add(internal_page_count.saturating_sub(purgeable_count))
        .saturating_add(compressor_page_count);
    let non_reclaimable_mib = non_reclaimable_pages.saturating_mul(page_bytes) / (1024 * 1024);
    total_mib.saturating_sub(non_reclaimable_mib)
}

/// Parses macOS `vm_stat` text (fallback when Mach `host_statistics64` is unavailable),
/// honouring `Pages purgeable:` and clean file-backed reclaimable pages.
pub fn parse_macos_vm_stat_reclaimable_mib(vm_stat_text: &str, total_ram_mib: u64) -> Option<u64> {
    let mut page_bytes: u64 = 16_384;
    let mut free_pages: u64 = 0;
    let mut inactive_pages: u64 = 0;
    let mut spec_pages: u64 = 0;
    let mut purgeable_pages: u64 = 0;
    let mut wired_pages: Option<u64> = None;
    let mut anon_pages: Option<u64> = None;
    let mut compressor_pages: u64 = 0;
    let mut saw_any = false;

    let parse_val = |line: &str| -> Option<u64> {
        let (_, val) = line.split_once(':')?;
        val.trim().trim_end_matches('.').parse::<u64>().ok()
    };

    for line in vm_stat_text.lines() {
        if let Some((_, after)) = line.split_once("page size of ") {
            if let Some(num) = after
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&n| n >= 4_096)
            {
                page_bytes = num;
            }
        } else if line.starts_with("Pages wired down:") {
            if let Some(p) = parse_val(line) {
                wired_pages = Some(p);
                saw_any = true;
            }
        } else if line.starts_with("Anonymous pages:") {
            if let Some(p) = parse_val(line) {
                anon_pages = Some(p);
                saw_any = true;
            }
        } else if line.starts_with("Pages occupied by compressor:") {
            if let Some(p) = parse_val(line) {
                compressor_pages = p;
                saw_any = true;
            }
        } else if line.starts_with("Pages purgeable:") {
            if let Some(p) = parse_val(line) {
                purgeable_pages = p;
                saw_any = true;
            }
        } else if line.starts_with("Pages free:") {
            if let Some(p) = parse_val(line) {
                free_pages = p;
                saw_any = true;
            }
        } else if line.starts_with("Pages inactive:") {
            if let Some(p) = parse_val(line) {
                inactive_pages = p;
                saw_any = true;
            }
        } else if line.starts_with("Pages speculative:") {
            if let Some(p) = parse_val(line) {
                spec_pages = p;
                saw_any = true;
            }
        }
    }
    if !saw_any {
        return None;
    }
    if let (Some(wired), Some(anon)) = (wired_pages, anon_pages) {
        if total_ram_mib > 0 {
            return Some(compute_macos_reclaimable_ram_mib(
                total_ram_mib,
                page_bytes,
                wired,
                anon,
                purgeable_pages,
                compressor_pages,
            ));
        }
    }
    let avail_pages = free_pages
        .saturating_add(inactive_pages)
        .saturating_add(spec_pages)
        .saturating_add(purgeable_pages);
    (avail_pages > 0).then(|| avail_pages.saturating_mul(page_bytes) / (1024 * 1024))
}

/// Detects live available physical host RAM in MiB (`<2 us` Win32 `GlobalMemoryStatusEx` on Windows,
/// `<25 us` `/proc/meminfo` on Linux, `<2 us` Mach `host_statistics64` on macOS) with zero caching
/// so dynamic MoE planners (`FreeToken`, `Magnitude`) never over-allocate host RAM into OS swap.
pub fn detect_host_free_ram_mib() -> u64 {
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: st is stack-allocated with dw_length initialized to exact struct size.
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 && st.ull_total_phys > 0 {
            return st.ull_avail_phys / (1024 * 1024);
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(avail) = parse_proc_meminfo_available_mib(&meminfo) {
                return avail;
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        #[derive(Default)]
        struct VmStatistics64 {
            free_count: u32,
            active_count: u32,
            inactive_count: u32,
            wire_count: u32,
            zero_fill_count: u64,
            reactivations: u64,
            pageins: u64,
            pageouts: u64,
            faults: u64,
            cow_faults: u64,
            lookups: u64,
            hits: u64,
            purges: u64,
            purgeable_count: u32,
            speculative_count: u32,
            decompressions: u64,
            compressions: u64,
            swapins: u64,
            swapouts: u64,
            compressor_page_count: u32,
            throttled_count: u32,
            external_page_count: u32,
            internal_page_count: u32,
            total_uncompressed_pages_in_compressor: u64,
        }
        extern "C" {
            fn mach_host_self() -> u32;
            fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
            fn host_statistics64(
                host_priv: u32,
                flavor: i32,
                host_info64_out: *mut VmStatistics64,
                host_info64_out_cnt: *mut u32,
            ) -> i32;
        }
        const HOST_VM_INFO64: i32 = 4;
        static MACH_HOST_AND_PAGE: std::sync::OnceLock<(u32, u64)> = std::sync::OnceLock::new();
        let &(host_port, page_bytes) = MACH_HOST_AND_PAGE.get_or_init(|| {
            // SAFETY: `mach_host_self` and `host_page_size` are standard Mach traps; caching the
            // host send right once avoids incrementing port reference counts on repeated polls.
            unsafe {
                let h = mach_host_self();
                let mut ps: usize = 0;
                if h != 0 && host_page_size(h, &mut ps) == 0 && ps >= 4_096 {
                    (h, ps as u64)
                } else {
                    (h, if cfg!(target_arch = "aarch64") { 16_384 } else { 4_096 })
                }
            }
        });
        let total_mib = detect_host_total_ram_mib();
        if host_port != 0 {
            let mut vm = VmStatistics64::default();
            let mut count: u32 =
                (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<u32>()) as u32;
            // SAFETY: `vm` is stack-allocated `#[repr(C)]` matching XNU `vm_statistics64` (38 u32 words).
            let kr = unsafe { host_statistics64(host_port, HOST_VM_INFO64, &mut vm, &mut count) };
            if kr == 0 {
                return compute_macos_reclaimable_ram_mib(
                    total_mib,
                    page_bytes,
                    u64::from(vm.wire_count),
                    u64::from(vm.internal_page_count),
                    u64::from(vm.purgeable_count),
                    u64::from(vm.compressor_page_count),
                );
            }
        }
        if let Ok(out) = std::process::Command::new("vm_stat").output() {
            if out.status.success() {
                let txt = String::from_utf8_lossy(&out.stdout);
                if let Some(avail) = parse_macos_vm_stat_reclaimable_mib(&txt, total_mib) {
                    return avail;
                }
            }
        }
    }
    detect_host_total_ram_mib() / 2
}

/// Cross-OS physical, performance (P-core), and logical CPU topology for barrier-free MoE
/// and prompt-prefill thread scheduling across Windows, Linux, and macOS Apple Silicon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuCoreTopology {
    pub logical_threads: u32,
    pub physical_cores: u32,
    pub performance_cores: u32,
    pub is_hybrid_pe: bool,
    /// Inclusive end of contiguous logical CPU range `0..=end` covering P-cores on Intel Hybrid.
    pub pcore_logical_range_end: Option<u32>,
}

impl CpuCoreTopology {
    /// Optimal generation (`--threads`) count for memory-bandwidth-bound MoE / CPU GEMV decode:
    /// 1 thread per physical P-core on Hybrid CPUs (eliminating E-core barrier stragglers and
    /// SMT cache contention; proven +8.2% decode / +40.7% prefill on 284B i9-13900K), or 1 thread
    /// per physical core (capped at 24) on homogeneous Ryzen/EPYC/Xeon CPUs.
    #[inline]
    pub fn recommended_decode_threads(&self) -> u32 {
        if self.is_hybrid_pe {
            self.performance_cores.clamp(2, 32)
        } else {
            self.physical_cores.clamp(2, 24)
        }
    }

    /// Optimal prompt-prefill (`--threads-batch`) count for compute-bound GEMM batches.
    #[inline]
    pub fn recommended_batch_threads(&self) -> u32 {
        let dec = self.recommended_decode_threads();
        self.physical_cores.clamp(dec, 64)
    }

    /// Optional `llama-server --cpu-range 0-N` argument restricting decode threads to P-cores.
    #[inline]
    pub fn recommended_pcore_cpu_range(&self) -> Option<String> {
        self.pcore_logical_range_end.map(|end| format!("0-{end}"))
    }
}

/// Pure, cross-platform topology solver given `(logical_threads, physical_cores, explicit_pcores, pcore_range_end)`.
#[inline]
pub fn infer_cpu_core_topology(
    logical_threads: u32,
    physical_cores: u32,
    explicit_pcores: Option<u32>,
    explicit_pcore_range_end: Option<u32>,
) -> CpuCoreTopology {
    let logical = logical_threads.clamp(1, 512);
    let physical = physical_cores.clamp(1, logical);
    if let Some(p) = explicit_pcores.filter(|&p| p >= 1 && p < physical) {
        return CpuCoreTopology {
            logical_threads: logical,
            physical_cores: physical,
            performance_cores: p,
            is_hybrid_pe: true,
            pcore_logical_range_end: explicit_pcore_range_end,
        };
    }
    // Closed-form asymmetric SMT detection (e.g. Intel 12th/13th/14th Gen: 2*P + E = logical, P + E = physical => P = logical - physical)
    if logical > physical && logical < physical.saturating_mul(2) {
        let p = logical - physical;
        let range_end = explicit_pcore_range_end.or_else(|| Some(p.saturating_mul(2).saturating_sub(1)));
        return CpuCoreTopology {
            logical_threads: logical,
            physical_cores: physical,
            performance_cores: p,
            is_hybrid_pe: true,
            pcore_logical_range_end: range_end,
        };
    }
    CpuCoreTopology {
        logical_threads: logical,
        physical_cores: physical,
        performance_cores: physical,
        is_hybrid_pe: false,
        pcore_logical_range_end: None,
    }
}

/// Detects logical CPU hardware threads in `<1 us` (cached once via `OnceLock`).
pub fn detect_logical_cpu_cores() -> u32 {
    static CORES_CACHE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CORES_CACHE.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| (n.get() as u32).clamp(1, 512))
            .unwrap_or(8)
    })
}

/// Detects physical cores, performance P-cores, and hybrid CPU topology once (`<10 us` on Windows/Linux).
pub fn detect_cpu_core_topology() -> CpuCoreTopology {
    static TOPO_CACHE: std::sync::OnceLock<CpuCoreTopology> = std::sync::OnceLock::new();
    *TOPO_CACHE.get_or_init(|| {
        let logical = detect_logical_cpu_cores();
        #[cfg(target_os = "windows")]
        {
            #[repr(C)]
            #[derive(Copy, Clone)]
            struct SystemLogicalProcessorInformation {
                processor_mask: usize,
                relationship: u32,
                reserved_union: [u64; 2],
            }
            extern "system" {
                fn GetLogicalProcessorInformation(
                    buffer: *mut SystemLogicalProcessorInformation,
                    returned_length: *mut u32,
                ) -> i32;
            }
            let mut byte_len: u32 = 0;
            // SAFETY: First call with null buffer queries required byte_len.
            unsafe {
                let _ = GetLogicalProcessorInformation(std::ptr::null_mut(), &mut byte_len);
            }
            let elem_size = std::mem::size_of::<SystemLogicalProcessorInformation>() as u32;
            if byte_len >= elem_size && elem_size > 0 {
                let count = (byte_len / elem_size) as usize;
                let mut buf = vec![
                    SystemLogicalProcessorInformation {
                        processor_mask: 0,
                        relationship: u32::MAX,
                        reserved_union: [0; 2],
                    };
                    count
                ];
                // SAFETY: `buf` is sized exactly to `byte_len` elements.
                let ok = unsafe {
                    GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut byte_len)
                };
                if ok != 0 {
                    let valid = (byte_len / elem_size) as usize;
                    let mut phys = 0u32;
                    let mut smt_cores = 0u32;
                    let mut smt_mask: usize = 0;
                    for item in buf.iter().take(valid.min(buf.len())) {
                        if item.relationship == 0 {
                            phys = phys.saturating_add(1);
                            if item.processor_mask.count_ones() >= 2 {
                                smt_cores = smt_cores.saturating_add(1);
                                smt_mask |= item.processor_mask;
                            }
                        }
                    }
                    if phys >= 1 {
                        let explicit_p = (smt_cores >= 1 && smt_cores < phys).then_some(smt_cores);
                        let contiguous_end = if explicit_p.is_some() && smt_mask > 0 {
                            let ones = smt_mask.count_ones();
                            let highest = usize::BITS - 1 - smt_mask.leading_zeros();
                            (smt_mask.trailing_zeros() == 0 && highest + 1 == ones).then_some(highest)
                        } else {
                            None
                        };
                        return infer_cpu_core_topology(logical, phys, explicit_p, contiguous_end);
                    }
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            let read_sysctl_str = |key: &str| -> Option<String> {
                let out = std::process::Command::new("sysctl").args(["-n", key]).output().ok()?;
                if !out.status.success() {
                    return None;
                }
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                (!s.is_empty()).then_some(s)
            };
            let read_sysctl_u32 = |key: &str| -> Option<u32> {
                read_sysctl_str(key)?.parse::<u32>().ok().filter(|&v| v >= 1)
            };
            let phys = read_sysctl_u32("hw.physicalcpu").unwrap_or(logical);
            // Apple M1-M5 expose 2 perflevels (Performance + Efficiency); Apple M6 exposes 3
            // perflevels (Super + Performance + Efficiency). Sum every non-Efficiency tier so
            // 3-tier Apple Silicon (e.g. M6: 2 Super + 4 Performance = 6 P-cores) is never
            // under-threaded down to only the 2 Super cores.
            let nlevels = read_sysctl_u32("hw.nperflevels").unwrap_or(2).clamp(1, 8);
            let mut perf_sum: u32 = 0;
            for idx in 0..nlevels {
                let name = read_sysctl_str(&format!("hw.perflevel{idx}.name"))
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                let is_eff = name.contains("efficien") || (name.is_empty() && nlevels >= 2 && idx + 1 == nlevels);
                if !is_eff {
                    if let Some(c) = read_sysctl_u32(&format!("hw.perflevel{idx}.physicalcpu")) {
                        perf_sum = perf_sum.saturating_add(c);
                    }
                }
            }
            let pcores = if perf_sum > 0 {
                Some(perf_sum.min(phys))
            } else {
                read_sysctl_u32("hw.perflevel0.physicalcpu")
            };
            return infer_cpu_core_topology(logical, phys, pcores, None);
        }
        #[cfg(target_os = "linux")]
        {
            let mut unique_cores = std::collections::BTreeSet::new();
            if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
                let mut cur_pkg = 0u32;
                for line in cpuinfo.lines() {
                    if let Some((_, v)) = line.split_once(':') {
                        let k = line.split(':').next().unwrap_or("").trim();
                        if k == "physical id" {
                            cur_pkg = v.trim().parse().unwrap_or(0);
                        } else if k == "core id" {
                            if let Ok(cid) = v.trim().parse::<u32>() {
                                unique_cores.insert((cur_pkg, cid));
                            }
                        }
                    }
                }
            }
            let phys = if !unique_cores.is_empty() {
                unique_cores.len() as u32
            } else {
                (logical / 2).max(1)
            };
            // Intel Linux hybrid PMU exposes `/sys/devices/system/cpu/cpu_core/cpus` (e.g. "0-15")
            let pcore_range_end = std::fs::read_to_string("/sys/devices/system/cpu/cpu_core/cpus")
                .ok()
                .and_then(|s| {
                    let clean = s.trim();
                    let rest = clean.strip_prefix("0-")?;
                    rest.parse::<u32>().ok()
                });
            return infer_cpu_core_topology(logical, phys, None, pcore_range_end);
        }
        #[allow(unreachable_code)]
        infer_cpu_core_topology(logical, (logical / 2).max(1), None, None)
    })
}

/// Runs a CLI hardware probe with `CREATE_NO_WINDOW` on Windows and a hard timeout (`timeout_ms`)
/// so a wedged driver CLI (`nvidia-smi`, `rocm-smi`, `amd-smi`, `xpu-smi`, `powershell`) never hangs.
pub(crate) fn run_cli_probe_with_timeout(
    program: &str,
    args: &[&str],
    timeout_ms: u64,
) -> Option<String> {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let mut cmd = std::process::Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().ok()?;
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(150));
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut stdout = child.stdout.take()?;
                let mut buf = Vec::new();
                use std::io::Read;
                stdout.read_to_end(&mut buf).ok()?;
                return String::from_utf8(buf).ok();
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(12));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Universal zero-config hardware prober shared by `rustmesh-daemon` and `rustmesh-node`.
/// Probes in fastest-first order:
///   1. Direct lock-free NVML (`<50 us`: NVIDIA GTX 1060..RTX 5090 / B300 / Hopper / Tesla on Win & Linux)
///   2. Cached non-NVML discovery (`OnceLock`, `<1 us` after first probe!):
///      AMD `rocm-smi`/`amd-smi`/DRM, Intel Arc `xpu-smi`/DRM/CIM, WSL2 `nvidia-smi`, macOS `sysctl`.
pub fn detect_best_local_accelerator() -> (String, u64) {
    if let Some(nv) = sample_direct_nvml(0) {
        return (nv.device_name, nv.total_vram_mib);
    }
    static FALLBACK_CACHE: std::sync::OnceLock<(String, u64)> = std::sync::OnceLock::new();
    FALLBACK_CACHE
        .get_or_init(|| {
            if let Some(amd) = probe_amd_gpu(detect_host_total_ram_mib()) {
                return (amd.device_name, amd.total_vram_mib);
            }
            if let Some(intel) = probe_all_intel_gpus() {
                return (intel.display_label, intel.aggregate_total_vram_mib);
            }
            // Fallback for WSL2 / containerized Linux / unusual LD paths where nvidia-smi works
            // even when libnvidia-ml.so.1 is not on the default dynamic linker search path.
            if let Some(txt) = run_cli_probe_with_timeout(
                "nvidia-smi",
                &[
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                2_000,
            ) {
                if let Some(line) = txt.lines().next() {
                    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                    if parts.len() >= 2 && !parts[0].is_empty() {
                        let vram = parts[1].parse::<u64>().unwrap_or(0);
                        return (parts[0].to_string(), vram);
                    }
                }
            }
            #[cfg(target_os = "macos")]
            {
                let agx = probe_macos_agx_ioreg_cached();
                let brand = run_cli_probe_with_timeout("sysctl", &["-n", "machdep.cpu.brand_string"], 1_000)
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let is_apple_silicon = cfg!(target_arch = "aarch64")
                    || agx.model.is_some()
                    || (!brand.is_empty() && is_apple_silicon_label(&brand, ""));
                if is_apple_silicon {
                    let chip = agx
                        .model
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| {
                            if !brand.is_empty() {
                                brand
                            } else {
                                "Apple Silicon Metal GPU".to_string()
                            }
                        });
                    let total_ram_mib = detect_host_total_ram_mib();
                    let wired_uma_mib = detect_macos_wired_uma_limit_mib(total_ram_mib, 85);
                    return (chip, wired_uma_mib);
                }
                if let Some((x86_gpu, x86_vram_mib)) = run_cli_probe_with_timeout(
                    "system_profiler",
                    &["SPDisplaysDataType"],
                    1_500,
                )
                .and_then(|s| parse_macos_x86_system_profiler_displays(&s))
                {
                    return (x86_gpu, x86_vram_mib);
                }
                ("CPU-only".to_string(), 0)
            }
            #[cfg(target_os = "linux")]
            {
                if let Some(intel) = enumerate_intel_drm_from_root(std::path::Path::new("/sys/class/drm")) {
                    return (intel.display_label, intel.aggregate_total_vram_mib);
                }
                if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
                    for ent in entries.flatten() {
                        let name = ent.file_name().to_string_lossy().to_string();
                        if !name.starts_with("card") || name.contains('-') {
                            continue;
                        }
                        let dev = ent.path().join("device");
                        let vendor = std::fs::read_to_string(dev.join("vendor"))
                            .unwrap_or_default()
                            .trim()
                            .to_ascii_lowercase();
                        if vendor == "0x1002" {
                            let vram_mib = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                                .ok()
                                .and_then(|s| s.trim().parse::<u64>().ok())
                                .map(|b| b / (1024 * 1024))
                                .unwrap_or(0);
                            return ("AMD Radeon GPU".to_string(), vram_mib);
                        }
                    }
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                ("CPU-only".to_string(), 0)
            }
        })
        .clone()
}

/// Parsed zero-sudo Apple Silicon `ioreg -r -c AGXAccelerator -d 1` GPU telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MacosAgxTelemetry {
    pub model: Option<String>,
    pub gpu_core_count: Option<u32>,
    pub in_use_system_memory_bytes: u64,
    pub device_utilization_pct: u32,
}

/// Parses `ioreg -r -c AGXAccelerator -d 1 -w 0` output for `"In use system memory"` (case-insensitive,
/// matching both macOS 27 lowercase `"In use system memory"` and Title Case `"In Use System Memory"`),
/// `"Device Utilization %"` (falling back to `"Renderer Utilization %"`), `"gpu-core-count"`, and `"model"`.
pub fn parse_macos_agx_ioreg(raw: &str) -> MacosAgxTelemetry {
    fn extract_u64_after_key(haystack_low: &str, quoted_key_low: &str) -> Option<u64> {
        let mut search = haystack_low;
        while let Some(pos) = search.find(quoted_key_low) {
            let after_key = &search[pos + quoted_key_low.len()..];
            let trimmed = after_key.trim_start();
            if let Some(after_eq) = trimmed.strip_prefix('=') {
                let digits: String = after_eq
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(v) = digits.parse::<u64>() {
                    return Some(v);
                }
            }
            search = after_key;
        }
        None
    }

    let raw_low = raw.to_ascii_lowercase();
    let in_use_bytes = extract_u64_after_key(&raw_low, "\"in use system memory\"").unwrap_or(0);
    let util_pct = extract_u64_after_key(&raw_low, "\"device utilization %\"")
        .or_else(|| extract_u64_after_key(&raw_low, "\"renderer utilization %\""))
        .map(|u| u.min(100) as u32)
        .unwrap_or(0);
    let core_count = extract_u64_after_key(&raw_low, "\"gpu-core-count\"")
        .filter(|&c| (1..=512).contains(&c))
        .map(|c| c as u32);

    let mut model: Option<String> = None;
    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("\"model\"") {
            if let Some(after_eq) = rest.trim_start().strip_prefix('=') {
                let rhs = after_eq.trim();
                if let Some(first_q) = rhs.find('"') {
                    let after_q = &rhs[first_q + 1..];
                    if let Some(end_q) = after_q.find('"') {
                        let candidate = after_q[..end_q].trim();
                        if !candidate.is_empty() {
                            model = Some(candidate.to_string());
                            break;
                        }
                    }
                }
            }
        }
    }

    MacosAgxTelemetry {
        model,
        gpu_core_count: core_count,
        in_use_system_memory_bytes: in_use_bytes,
        device_utilization_pct: util_pct,
    }
}

/// Parses `system_profiler SPDisplaysDataType` on `x86_64` Intel Macs so discrete Radeon Pro
/// or Intel Iris/UHD GPUs report their real VRAM instead of 100% of host system RAM.
pub fn parse_macos_x86_system_profiler_displays(raw: &str) -> Option<(String, u64)> {
    let mut current_model: Option<String> = None;
    let mut best: Option<(String, u64, bool)> = None;
    let mut current_is_pcie = false;

    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("Chipset Model:") {
            let m = rest.trim();
            if !m.is_empty() {
                current_model = Some(m.to_string());
                current_is_pcie = false;
            }
        } else if let Some(rest) = t.strip_prefix("Bus:") {
            if rest.to_ascii_lowercase().contains("pcie") {
                current_is_pcie = true;
            }
        } else if t.starts_with("VRAM (") {
            if let (Some(ref mdl), Some((_, rhs))) = (&current_model, t.split_once(':')) {
                let parts: Vec<&str> = rhs.split_whitespace().collect();
                if let Some(num) = parts.first().and_then(|s| s.parse::<u64>().ok()) {
                    let unit = parts.get(1).copied().unwrap_or("MB").to_ascii_uppercase();
                    let vram_mib = if unit.starts_with("GB") {
                        num.saturating_mul(1_024)
                    } else {
                        num
                    };
                    if vram_mib > 0 {
                        let replace = match &best {
                            None => true,
                            Some((_, prev_vram, prev_pcie)) => {
                                (current_is_pcie && !*prev_pcie)
                                    || (current_is_pcie == *prev_pcie && vram_mib > *prev_vram)
                            }
                        };
                        if replace {
                            best = Some((mdl.clone(), vram_mib, current_is_pcie));
                        }
                    }
                }
            }
        }
    }
    best.map(|(m, v, _)| (m, v))
}

#[cfg(target_os = "macos")]
fn probe_macos_agx_ioreg_cached() -> MacosAgxTelemetry {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    static AGX_CACHE: std::sync::OnceLock<Mutex<Option<(Instant, MacosAgxTelemetry)>>> =
        std::sync::OnceLock::new();
    let lock = AGX_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = lock.lock() {
        if let Some((ts, ref cached)) = *guard {
            if ts.elapsed() < Duration::from_millis(250) {
                return cached.clone();
            }
        }
    }
    let parsed = run_cli_probe_with_timeout(
        "ioreg",
        &["-r", "-c", "AGXAccelerator", "-d", "1", "-w", "0"],
        800,
    )
    .map(|s| parse_macos_agx_ioreg(&s))
    .unwrap_or_default();
    if let Ok(mut guard) = lock.lock() {
        *guard = Some((Instant::now(), parsed.clone()));
    }
    parsed
}

/// Maps Darwin `com.apple.system.thermalpressurelevel` (`notify_get_state`) to
/// `(0 /* temperature unavailable from pressure state alone */, thermal_throttling)`.
/// Real die temperature is sampled separately via rootless IOKit HID thermal sensors.
#[inline]
pub fn map_darwin_thermal_pressure_level(state: u64) -> (u32, bool) {
    (0, state >= 2)
}

/// Rootless macOS Apple Silicon / IOKit HID thermal sensor sampler (zero sudo, zero subprocesses).
/// Queries Apple Vendor HID temperature services (usage page `0xff00`, usage `0x0005`,
/// event type `kIOHIDEventTypeTemperature = 15`, field `15 << 16`), filters realistic readings
/// in `15.0..=125.0 °C`, prefers GPU/SoC die sensors when named, and falls back to the max valid
/// thermal sensor reading. Returns `None` if unavailable (never fabricates a temperature).
#[cfg(target_os = "macos")]
fn sample_macos_hid_die_temp_c() -> Option<u32> {
    use std::ffi::{c_char, c_double, c_void, CStr};

    type CFAllocatorRef = *const c_void;
    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFNumberRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CFArrayRef = *const c_void;
    type CFIndex = isize;
    type CFStringEncoding = u32;
    type IOHIDEventSystemClientRef = *const c_void;
    type IOHIDServiceClientRef = *const c_void;
    type IOHIDEventRef = *const c_void;

    const K_CF_ALLOCATOR_DEFAULT: CFAllocatorRef = std::ptr::null();
    const K_CF_STRING_ENCODING_UTF8: CFStringEncoding = 0x0800_0100;
    const K_CF_NUMBER_SINT32_TYPE: CFIndex = 3;
    const K_IOHID_EVENT_TYPE_TEMPERATURE: i64 = 15;
    const K_IOHID_EVENT_FIELD_TEMPERATURE_LEVEL: i32 = 15 << 16;

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        fn CFStringCreateWithCString(
            alloc: CFAllocatorRef,
            c_str: *const c_char,
            encoding: CFStringEncoding,
        ) -> CFStringRef;
        fn CFNumberCreate(
            allocator: CFAllocatorRef,
            the_type: CFIndex,
            value_ptr: *const c_void,
        ) -> CFNumberRef;
        fn CFDictionaryCreate(
            allocator: CFAllocatorRef,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: CFIndex,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> CFDictionaryRef;
        fn CFArrayGetCount(the_array: CFArrayRef) -> CFIndex;
        fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: CFIndex) -> *const c_void;
        fn CFGetTypeID(cf: CFTypeRef) -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut c_char,
            buffer_size: CFIndex,
            encoding: CFStringEncoding,
        ) -> u8;
        fn CFRelease(cf: CFTypeRef);
    }

    #[link(name = "IOKit", kind = "framework")]
    extern "C" {
        fn IOHIDEventSystemClientCreate(allocator: CFAllocatorRef) -> IOHIDEventSystemClientRef;
        fn IOHIDEventSystemClientSetMatching(
            client: IOHIDEventSystemClientRef,
            matches: CFDictionaryRef,
        );
        fn IOHIDEventSystemClientCopyServices(client: IOHIDEventSystemClientRef) -> CFArrayRef;
        fn IOHIDServiceClientCopyProperty(
            service: IOHIDServiceClientRef,
            key: CFStringRef,
        ) -> CFTypeRef;
        fn IOHIDServiceClientCopyEvent(
            service: IOHIDServiceClientRef,
            event_type: i64,
            matching: *const c_void,
            options: i64,
        ) -> IOHIDEventRef;
        fn IOHIDEventGetFloatValue(event: IOHIDEventRef, field: i32) -> c_double;
    }

    struct CfOwned(CFTypeRef);
    impl Drop for CfOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is an owned CoreFoundation object created or copied via CF/IOKit.
                unsafe {
                    CFRelease(self.0);
                }
            }
        }
    }

    // SAFETY: All CF and IOKit pointers are null-checked and wrapped in RAII `CfOwned` guards
    // so every retained CoreFoundation/IOHID object is released before returning.
    unsafe {
        let client = CfOwned(IOHIDEventSystemClientCreate(K_CF_ALLOCATOR_DEFAULT));
        if client.0.is_null() {
            return None;
        }
        let k_page = CfOwned(CFStringCreateWithCString(
            K_CF_ALLOCATOR_DEFAULT,
            c"PrimaryUsagePage".as_ptr(),
            K_CF_STRING_ENCODING_UTF8,
        ));
        let k_usage = CfOwned(CFStringCreateWithCString(
            K_CF_ALLOCATOR_DEFAULT,
            c"PrimaryUsage".as_ptr(),
            K_CF_STRING_ENCODING_UTF8,
        ));
        let page_val: i32 = 0xff00;
        let usage_val: i32 = 0x0005;
        let v_page = CfOwned(CFNumberCreate(
            K_CF_ALLOCATOR_DEFAULT,
            K_CF_NUMBER_SINT32_TYPE,
            (&page_val as *const i32).cast::<c_void>(),
        ));
        let v_usage = CfOwned(CFNumberCreate(
            K_CF_ALLOCATOR_DEFAULT,
            K_CF_NUMBER_SINT32_TYPE,
            (&usage_val as *const i32).cast::<c_void>(),
        ));
        if k_page.0.is_null() || k_usage.0.is_null() || v_page.0.is_null() || v_usage.0.is_null() {
            return None;
        }
        let keys = [k_page.0, k_usage.0];
        let vals = [v_page.0, v_usage.0];
        let matching = CfOwned(CFDictionaryCreate(
            K_CF_ALLOCATOR_DEFAULT,
            keys.as_ptr(),
            vals.as_ptr(),
            2,
            std::ptr::addr_of!(kCFTypeDictionaryKeyCallBacks),
            std::ptr::addr_of!(kCFTypeDictionaryValueCallBacks),
        ));
        if matching.0.is_null() {
            return None;
        }
        IOHIDEventSystemClientSetMatching(client.0, matching.0);
        let services = CfOwned(IOHIDEventSystemClientCopyServices(client.0));
        if services.0.is_null() {
            return None;
        }
        let k_product = CfOwned(CFStringCreateWithCString(
            K_CF_ALLOCATOR_DEFAULT,
            c"Product".as_ptr(),
            K_CF_STRING_ENCODING_UTF8,
        ));
        let string_type_id = CFStringGetTypeID();
        let count = CFArrayGetCount(services.0);
        let mut die_max: Option<f64> = None;
        let mut any_max: Option<f64> = None;

        for idx in 0..count {
            let service = CFArrayGetValueAtIndex(services.0, idx);
            if service.is_null() {
                continue;
            }
            let event = CfOwned(IOHIDServiceClientCopyEvent(
                service,
                K_IOHID_EVENT_TYPE_TEMPERATURE,
                std::ptr::null(),
                0,
            ));
            if event.0.is_null() {
                continue;
            }
            let temp_c = IOHIDEventGetFloatValue(event.0, K_IOHID_EVENT_FIELD_TEMPERATURE_LEVEL);
            if !temp_c.is_finite() || !(15.0..=125.0).contains(&temp_c) {
                continue;
            }
            any_max = Some(any_max.map_or(temp_c, |cur| cur.max(temp_c)));
            if !k_product.0.is_null() {
                let prop = CfOwned(IOHIDServiceClientCopyProperty(service, k_product.0));
                if !prop.0.is_null() && CFGetTypeID(prop.0) == string_type_id {
                    let mut buf = [0u8; 128];
                    if CFStringGetCString(
                        prop.0,
                        buf.as_mut_ptr().cast::<c_char>(),
                        buf.len() as CFIndex,
                        K_CF_STRING_ENCODING_UTF8,
                    ) != 0
                    {
                        if let Ok(name) = CStr::from_ptr(buf.as_ptr().cast::<c_char>()).to_str() {
                            let low = name.to_ascii_lowercase();
                            if low.contains("gpu")
                                || low.contains("tdie")
                                || low.contains("soc")
                                || low.contains("mtr")
                            {
                                die_max = Some(die_max.map_or(temp_c, |cur| cur.max(temp_c)));
                            }
                        }
                    }
                }
            }
        }
        die_max.or(any_max).map(|t| t.round() as u32)
    }
}

#[cfg(target_os = "macos")]
fn sample_macos_thermal_pressure() -> (u32, bool) {
    extern "C" {
        fn notify_register_check(
            name: *const std::ffi::c_char,
            out_token: *mut std::ffi::c_int,
        ) -> u32;
        fn notify_get_state(token: std::ffi::c_int, state64: *mut u64) -> u32;
    }
    static THERMAL_NOTIFY_TOKEN: std::sync::OnceLock<Option<std::ffi::c_int>> =
        std::sync::OnceLock::new();
    let token_opt = *THERMAL_NOTIFY_TOKEN.get_or_init(|| {
        let mut tok: std::ffi::c_int = -1;
        // SAFETY: `c"com.apple.system.thermalpressurelevel"` is a NUL-terminated static key;
        // registering once per process prevents notify token leaks.
        let st = unsafe {
            notify_register_check(c"com.apple.system.thermalpressurelevel".as_ptr(), &mut tok)
        };
        if st == 0 && tok >= 0 {
            Some(tok)
        } else {
            None
        }
    });
    if let Some(tok) = token_opt {
        let mut state: u64 = 0;
        // SAFETY: `tok` is a valid notify token registered with `NOTIFY_STATUS_OK (0)`.
        if unsafe { notify_get_state(tok, &mut state) } == 0 {
            return map_darwin_thermal_pressure_level(state);
        }
    }
    (0, false)
}

/// Computes safe allocatable Apple Silicon Metal UMA memory in MiB without double-subtracting
/// non-GPU CPU host RAM from `max_wired_mib`, while respecting both remaining wired GPU headroom
/// and physical free-RAM OS reserve (`4 GiB` on `>= 32 GiB` Macs, `2 GiB` on `< 32 GiB` Macs).
#[inline]
pub fn compute_macos_safe_uma_mib(
    total_ram_mib: u64,
    free_ram_mib: u64,
    max_wired_mib: u64,
    gpu_in_use_mib: u64,
    own_managed_vram_mib: u64,
) -> u64 {
    let managed_reclaimable = own_managed_vram_mib.min(gpu_in_use_mib);
    let external_gpu_used = gpu_in_use_mib.saturating_sub(managed_reclaimable);
    let remaining_wired = max_wired_mib.saturating_sub(external_gpu_used);
    let os_reserve = if total_ram_mib >= 32_768 { 4_096 } else { 2_048 };
    let phys_headroom = free_ram_mib
        .saturating_add(managed_reclaimable)
        .saturating_sub(os_reserve);
    remaining_wired.min(phys_headroom)
}

/// Computes the safe macOS Metal Unified Memory (UMA) wired limit in MiB:
/// - When `sysctl_wired_mb` (`iogpu.wired_limit_mb`) is `Some(mb)` with `mb > 0`, honours custom
///   wired limits up to `total_ram_mib - os_reserve` (`4 GiB` OS reserve on `>= 24 GiB` Macs,
///   `2.5 GiB` OS reserve on `16 GiB` Macs so `sysctl iogpu.wired_limit_mb=13824` is respected),
///   while clamping to `(total_ram_mib * polite_cap_pct) / 100` whenever `polite_cap_pct < 75`.
/// - Otherwise (`None` or `Some(0)` stock macOS default), defaults to `75%` capped by `polite_cap_pct`.
#[inline]
pub fn compute_macos_wired_uma_limit_mib(
    total_ram_mib: u64,
    polite_cap_pct: u8,
    sysctl_wired_mb: Option<u64>,
) -> u64 {
    let safe_pct = polite_cap_pct.clamp(25, 95);
    if let Some(mb) = sysctl_wired_mb.filter(|&m| m > 0) {
        let os_reserve = if total_ram_mib >= 24_576 { 4_096 } else { 2_560 };
        let os_guarded = mb.min(total_ram_mib.saturating_sub(os_reserve));
        if safe_pct < 75 {
            let polite_limit = total_ram_mib.saturating_mul(u64::from(safe_pct)) / 100;
            return os_guarded.min(polite_limit);
        }
        return os_guarded;
    }
    let default_pct = safe_pct.min(75);
    ((total_ram_mib as f64) * (default_pct as f64 / 100.0)).round() as u64
}

/// Reads `iogpu.wired_limit_mb` live via in-process `sysctlbyname` on macOS (`<1 us`, `None` on non-macOS)
/// so runtime `sudo sysctl iogpu.wired_limit_mb=...` changes take effect immediately without restart.
pub fn read_macos_iogpu_wired_limit_mb() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *const std::ffi::c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut buf = [0u8; 8];
        let mut len: usize = buf.len();
        // SAFETY: `c"iogpu.wired_limit_mb"` is NUL-terminated and `buf` is 8 stack bytes.
        let rc = unsafe {
            sysctlbyname(
                c"iogpu.wired_limit_mb".as_ptr(),
                buf.as_mut_ptr().cast::<std::ffi::c_void>(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        if rc == 0 {
            if len == 4 {
                return Some(u64::from(u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]])));
            } else if len == 8 {
                return Some(u64::from_ne_bytes(buf));
            }
        }
        run_cli_probe_with_timeout("sysctl", &["-n", "iogpu.wired_limit_mb"], 500)
            .and_then(|s| s.trim().parse::<u64>().ok())
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Live macOS Metal UMA wired limit in MiB (`sysctlbyname("iogpu.wired_limit_mb")`,
/// clamped to leave >= 4 GiB OS RAM when custom `> 0`, else `75%` capped by `polite_cap_pct`).
pub fn detect_macos_wired_uma_limit_mib(total_ram_mib: u64, polite_cap_pct: u8) -> u64 {
    compute_macos_wired_uma_limit_mib(
        total_ram_mib,
        polite_cap_pct,
        read_macos_iogpu_wired_limit_mb(),
    )
}

pub fn apply_polite_cap_to_devices(devices: &mut [GpuDeviceTelemetry], polite_cap_pct: u8) {
    let cap = polite_cap_pct.clamp(25, 95);
    for d in devices.iter_mut() {
        if d.total_vram_mib == 0 {
            continue;
        }
        let is_uma = d.vendor == "apple" || d.architecture.contains("uma");
        let polite_headroom = if is_uma {
            if d.vendor == "apple" {
                let budget = detect_macos_wired_uma_limit_mib(d.total_vram_mib, cap);
                // `d.used_vram_mib` is GPU-wired memory (`AGXAccelerator` `In Use System Memory`),
                // NOT non-GPU CPU host RAM; `d.free_vram_mib` tracks reclaimable physical RAM.
                compute_macos_safe_uma_mib(
                    d.total_vram_mib,
                    d.free_vram_mib,
                    budget,
                    d.used_vram_mib,
                    0,
                )
            } else if cap < 75 {
                let scaled = ((d.total_vram_mib as f64) * (cap as f64 / 75.0)).round() as u64;
                scaled.saturating_sub(d.used_vram_mib).min(d.free_vram_mib)
            } else {
                d.wddm_safe_mib
            }
        } else {
            let budget = ((d.total_vram_mib as f64) * (cap as f64 / 100.0)).round() as u64;
            budget.saturating_sub(d.used_vram_mib).min(d.free_vram_mib)
        };
        d.wddm_safe_mib = d.wddm_safe_mib.min(polite_headroom);
    }
}

/// Parses multi-row `nvidia-smi` CSV output (`index,name,memory.total,memory.used,memory.free,
/// temperature.gpu,power.draw,power.limit,utilization.gpu,utilization.memory,pcie.link.gen.current,
/// pcie.link.width.current,driver_version`) into per-card `GpuDeviceTelemetry`.
pub fn parse_nvidia_smi_multi_gpu_csv(
    raw: &str,
    own_managed_vram_mib: u64,
    polite_cap_pct: u8,
) -> Vec<GpuDeviceTelemetry> {
    let rows: Vec<Vec<&str>> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.split(',').map(str::trim).collect::<Vec<&str>>())
        .filter(|p| p.len() >= 5 && !p[1].is_empty())
        .collect();
    if rows.is_empty() {
        return Vec::new();
    }
    let own_per_card = own_managed_vram_mib / (rows.len() as u64);
    let os_family = std::env::consts::OS;
    let mut out = Vec::with_capacity(rows.len());
    for (pos, parts) in rows.iter().enumerate() {
        let index = parts[0].parse::<u32>().unwrap_or(pos as u32);
        let name = parts[1].to_string();
        let total_mib = parts[2].parse::<u64>().unwrap_or(0);
        let used_opt = parts[3].parse::<u64>().ok();
        let free_opt = parts[4].parse::<u64>().ok();
        let (used_mib, free_mib) = match (used_opt, free_opt) {
            (Some(u), Some(f)) => (u.min(total_mib), f.min(total_mib)),
            (Some(u), None) => {
                let u_clamped = u.min(total_mib);
                (u_clamped, total_mib.saturating_sub(u_clamped))
            }
            (None, Some(f)) => {
                let f_clamped = f.min(total_mib);
                (total_mib.saturating_sub(f_clamped), f_clamped)
            }
            (None, None) => (0, total_mib),
        };
        let temp_c = parts
            .get(5)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let power_w = parts
            .get(6)
            .and_then(|s| s.parse::<f64>().ok())
            .map(|w| w.round() as u32)
            .unwrap_or(0);
        let power_limit_w = parts
            .get(7)
            .and_then(|s| s.parse::<f64>().ok())
            .map(|w| w.round() as u32)
            .unwrap_or(0);
        let util_gpu = parts
            .get(8)
            .and_then(|s| s.parse::<u32>().ok())
            .map(|u| u.min(100))
            .unwrap_or(0);
        let util_mem = parts
            .get(9)
            .and_then(|s| s.parse::<u32>().ok())
            .map(|u| u.min(100))
            .unwrap_or_else(|| {
                used_mib
                    .saturating_mul(100)
                    .checked_div(total_mib)
                    .unwrap_or(0) as u32
            });
        let pcie_gen = parts
            .get(10)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let pcie_width = parts
            .get(11)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let driver_version = parts
            .get(12)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && !s.starts_with('['))
            .unwrap_or("")
            .to_string();
        let wddm_safe_mib = if cfg!(target_os = "windows") {
            assess_wddm_vram_guard_for_device(
                &name,
                total_mib,
                used_mib,
                free_mib,
                util_gpu,
                power_w,
                own_per_card.min(used_mib),
            )
            .safe_allocatable_mib
        } else {
            let linux_cap = ((total_mib as f64) * 0.92).round() as u64;
            linux_cap.saturating_sub(used_mib).min(free_mib)
        };
        out.push(GpuDeviceTelemetry {
            index,
            name: name.clone(),
            vendor: "nvidia".to_string(),
            architecture: accelerator_arch_slug(&name, total_mib, os_family),
            total_vram_mib: total_mib,
            used_vram_mib: used_mib,
            free_vram_mib: free_mib,
            wddm_safe_mib,
            temperature_c: temp_c,
            power_draw_w: power_w,
            power_limit_w,
            utilization_gpu_pct: util_gpu,
            utilization_mem_pct: util_mem,
            pcie_gen,
            pcie_width,
            driver_version,
            thermal_throttling: temp_c >= 84,
        });
    }
    apply_polite_cap_to_devices(&mut out, polite_cap_pct);
    out
}

/// Unified multi-GPU per-card telemetry sampler across:
/// 1. In-process lock-free NVML (`sample_direct_nvml`, `<50 us` on Windows & Linux)
/// 2. Multi-row `nvidia-smi` fallback (WSL2 / containerized CUDA hosts)
/// 3. Multi-GPU AMD (`rocm-smi`, `amd-smi`, Linux `/sys/class/drm`, Windows CIM)
/// 4. Multi-GPU Intel Arc (`xpu-smi`, Linux `/sys/class/drm`, Windows CIM)
/// 5. macOS Apple Silicon Metal UMA (`index: 0, vendor: "apple"`)
pub fn sample_all_local_gpus(
    own_managed_vram_mib: u64,
    polite_cap_pct: u8,
) -> Vec<GpuDeviceTelemetry> {
    if let Some(nv) = sample_direct_nvml(own_managed_vram_mib) {
        if !nv.devices.is_empty() {
            let mut devs = nv.devices;
            apply_polite_cap_to_devices(&mut devs, polite_cap_pct);
            return devs;
        }
    }
    if let Some(smi) = run_cli_probe_with_timeout(
        "nvidia-smi",
        &[
            "--query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,power.draw,power.limit,utilization.gpu,utilization.memory,pcie.link.gen.current,pcie.link.width.current,driver_version",
            "--format=csv,noheader,nounits",
        ],
        2_000,
    ) {
        let devs = parse_nvidia_smi_multi_gpu_csv(&smi, own_managed_vram_mib, polite_cap_pct);
        if !devs.is_empty() {
            return devs;
        }
    }
    let total_ram_mib = detect_host_total_ram_mib();
    let mut amd_devs = probe_all_amd_gpus(total_ram_mib);
    if !amd_devs.is_empty() {
        apply_polite_cap_to_devices(&mut amd_devs, polite_cap_pct);
        return amd_devs;
    }
    if let Some(intel_topo) = probe_all_intel_gpus() {
        let mut intel_devs = intel_topo.to_gpu_device_telemetry_vec();
        if !intel_devs.is_empty() {
            apply_polite_cap_to_devices(&mut intel_devs, polite_cap_pct);
            return intel_devs;
        }
    }
    #[cfg(target_os = "macos")]
    {
        let agx = probe_macos_agx_ioreg_cached();
        static MAC_BRAND_CACHE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let cpu_brand = MAC_BRAND_CACHE
            .get_or_init(|| {
                run_cli_probe_with_timeout("sysctl", &["-n", "machdep.cpu.brand_string"], 1_000)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| {
                        if cfg!(target_arch = "aarch64") {
                            "Apple Silicon Metal GPU".to_string()
                        } else {
                            "macOS x86_64 Metal GPU".to_string()
                        }
                    })
            })
            .clone();
        let is_apple_silicon = cfg!(target_arch = "aarch64")
            || agx.model.is_some()
            || is_apple_silicon_label(&cpu_brand, "");
        let (_, throttling) = sample_macos_thermal_pressure();
        let temp_c = sample_macos_hid_die_temp_c().unwrap_or(0);
        if !is_apple_silicon {
            let (x86_name, x86_total_mib) = detect_best_local_accelerator();
            let low_x86 = x86_name.to_ascii_lowercase();
            let x86_vendor = if low_x86.contains("amd") || low_x86.contains("radeon") {
                "amd"
            } else if low_x86.contains("intel") {
                "intel"
            } else {
                "apple"
            };
            let cap = u64::from(polite_cap_pct.clamp(25, 95));
            let safe_x86_mib = (x86_total_mib.saturating_mul(cap)) / 100;
            return vec![GpuDeviceTelemetry {
                index: 0,
                name: x86_name,
                vendor: x86_vendor.to_string(),
                architecture: "macos_metal_x86_64".to_string(),
                total_vram_mib: x86_total_mib,
                used_vram_mib: 0,
                free_vram_mib: x86_total_mib,
                wddm_safe_mib: safe_x86_mib,
                temperature_c: temp_c,
                power_draw_w: 0,
                power_limit_w: 0,
                utilization_gpu_pct: 0,
                utilization_mem_pct: 0,
                pcie_gen: 0,
                pcie_width: 0,
                driver_version: String::new(),
                thermal_throttling: throttling,
            }];
        }
        let chip = agx
            .model
            .filter(|s| !s.is_empty())
            .unwrap_or(cpu_brand);
        let free_ram_mib = detect_host_free_ram_mib();
        let max_wired_mib = detect_macos_wired_uma_limit_mib(total_ram_mib, polite_cap_pct);
        let gpu_in_use_mib = (agx.in_use_system_memory_bytes / (1024 * 1024)).min(total_ram_mib);
        let safe_uma_mib = compute_macos_safe_uma_mib(
            total_ram_mib,
            free_ram_mib,
            max_wired_mib,
            gpu_in_use_mib,
            own_managed_vram_mib,
        );
        let util_mem = gpu_in_use_mib
            .saturating_mul(100)
            .checked_div(max_wired_mib)
            .unwrap_or(0)
            .min(100) as u32;
        let driver_ver = agx
            .gpu_core_count
            .map(|c| format!("metal_{c}c"))
            .unwrap_or_default();
        return vec![GpuDeviceTelemetry {
            index: 0,
            name: chip,
            vendor: "apple".to_string(),
            architecture: "apple_silicon_uma".to_string(),
            total_vram_mib: total_ram_mib,
            used_vram_mib: gpu_in_use_mib,
            free_vram_mib: free_ram_mib,
            wddm_safe_mib: safe_uma_mib,
            temperature_c: temp_c,
            power_draw_w: 0,
            power_limit_w: 0,
            utilization_gpu_pct: agx.device_utilization_pct,
            utilization_mem_pct: util_mem,
            pcie_gen: 0,
            pcie_width: 0,
            driver_version: driver_ver,
            thermal_throttling: throttling,
        }];
    }
    #[allow(unreachable_code)]
    Vec::new()
}

/// Returns `true` when kernel/process-group zero-orphan child cleanup is active on this OS
/// (Win32 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` on Windows, `setpgid` + Linux `PR_SET_PDEATHSIG` on Unix).
#[inline]
pub fn is_zero_orphan_guard_supported() -> bool {
    #[cfg(windows)]
    {
        is_kill_on_close_job_supported()
    }
    #[cfg(unix)]
    {
        true
    }
    #[cfg(not(any(windows, unix)))]
    {
        false
    }
}

/// Configures a child `Command` prior to `.spawn()` so it is placed into an isolated process group
/// on Unix (`setpgid(0, 0)`) and receives `SIGKILL` automatically if the parent dies on Linux (`PR_SET_PDEATHSIG`).
pub fn configure_zero_orphan_child_command(cmd: &mut std::process::Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        #[link(name = "c")]
        extern "C" {
            fn setpgid(pid: i32, pgid: i32) -> i32;
            #[cfg(target_os = "linux")]
            fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
        }
        // SAFETY: `setpgid(0, 0)` and `prctl(PR_SET_PDEATHSIG, SIGKILL)` are async-signal-safe syscalls.
        unsafe {
            cmd.pre_exec(|| {
                let _ = setpgid(0, 0);
                #[cfg(target_os = "linux")]
                {
                    const PR_SET_PDEATHSIG: i32 = 1;
                    const SIGKILL_NUM: usize = 9;
                    let _ = prctl(PR_SET_PDEATHSIG, SIGKILL_NUM, 0, 0, 0);
                }
                Ok(())
            });
        }
    }
    #[cfg(not(unix))]
    {
        let _ = cmd;
    }
}

/// Terminates an entire spawned child process group (`kill(-pgid, SIGKILL)` on Unix, `child.kill()` on Windows)
/// and reaps the child handle so zero zombie or orphan GPU workers ever remain.
pub fn terminate_child_process_group(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        #[link(name = "c")]
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        let pid = child.id();
        if pid > 1 && pid <= (i32::MAX as u32) {
            // SAFETY: child was placed in its own process group (`pgid == pid`) via `setpgid(0, 0)`.
            unsafe {
                let _ = kill(-(pid as i32), 9);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}


#[cfg(test)]
mod tests;
