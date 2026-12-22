//! Modular Hardware Support Matrix, Speed-Hack Synthesis & Hardware-Aware Model Fit API.
//!
//! Endpoints:
//! - `GET /v1/rustmesh/hardware/matrix`: Complete NVIDIA 5000 (SM120) / RTX 3070 Mobile (8 GB) /
//!   AMD RDNA 4 + Strix Halo + RDNA 3 + CDNA 3 & 4 / Apple Silicon support matrix + active hub
//!   accelerator tuning pack (exact env vars & CLI speed hacks).
//! - `GET /v1/rustmesh/models/recommend?gpu=...&vram_mib=...&ram_mib=...`: Matches the 12-model
//!   2026–2027 frontier catalog to any GPU/VRAM/RAM pool (defaulting to the live cluster).

use axum::extract::{Query, State};
use axum::Json;
use rustmesh_core::{
    assess_tensor_core_unlock, plan_tiered_moe_parallel_and_drafting,
    recommend_community_gpu_hacks, recommend_models_for_hardware,
    select_quixicore_hardware_kernel_tuple, v220_hardware_support_matrix,
};
use rustmesh_hw::{detect_best_local_accelerator, synthesize_accelerator_tuning};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::DaemonState;

#[derive(Debug, Deserialize)]
pub struct ModelRecommendQuery {
    pub gpu: Option<String>,
    pub vram_mib: Option<u64>,
    pub ram_mib: Option<u64>,
    pub os: Option<String>,
}

/// `GET /v1/rustmesh/hardware/matrix`
pub async fn hardware_matrix_handler(State(st): State<DaemonState>) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let (hub_gpu, hub_vram_mib) = if !tel.gpu_device_name.trim().is_empty() && tel.total_vram_mib > 0 {
        (tel.gpu_device_name.clone(), tel.total_vram_mib)
    } else {
        tokio::task::spawn_blocking(detect_best_local_accelerator)
            .await
            .unwrap_or_else(|_| ("CPU (x86_64/ARM64)".to_string(), 0))
    };
    let os_family = std::env::consts::OS;
    let active_hub_tuning = synthesize_accelerator_tuning(&hub_gpu, hub_vram_mib, os_family);
    let active_hub_gpus: Vec<Value> = if !tel.local_gpus.is_empty() {
        tel.local_gpus
            .iter()
            .map(|g| {
                let pack = synthesize_accelerator_tuning(&g.name, g.total_vram_mib, os_family);
                let guard = rustmesh_core::vram_guard_label_for_os(
                    os_family,
                    pack.supports_unified_memory_zero_copy,
                );
                json!({
                    "gpu_index": g.index,
                    "gpu_model": g.name,
                    "vendor": g.vendor,
                    "architecture": g.architecture,
                    "os_family": os_family,
                    "total_vram_mib": g.total_vram_mib,
                    "free_vram_mib": g.free_vram_mib,
                    "safe_vram_mib": if g.wddm_safe_mib > 0 { g.wddm_safe_mib } else { g.free_vram_mib },
                    "temperature_c": g.temperature_c,
                    "power_draw_w": g.power_draw_w,
                    "pcie_gen": g.pcie_gen,
                    "pcie_width": g.pcie_width,
                    "vram_guard_label": guard,
                    "tuning_pack": pack,
                })
            })
            .collect()
    } else {
        let guard = rustmesh_core::vram_guard_label_for_os(
            os_family,
            active_hub_tuning.supports_unified_memory_zero_copy,
        );
        vec![json!({
            "gpu_index": 0,
            "gpu_model": hub_gpu,
            "os_family": os_family,
            "total_vram_mib": hub_vram_mib,
            "free_vram_mib": tel.free_vram_mib,
            "safe_vram_mib": tel.wddm_safe_allocatable_mib,
            "vram_guard_label": guard,
            "tuning_pack": active_hub_tuning.clone(),
        })]
    };

    let peers = st.mesh_hub.registry.list_peers();
    let mut peer_tunings: Vec<Value> = Vec::with_capacity(peers.len());
    let mut active_peer_gpus: Vec<Value> = Vec::new();
    for p in &peers {
        let pack = synthesize_accelerator_tuning(
            &p.node.gpu_model,
            p.node.total_vram_or_uma_mib,
            &p.node.os_family,
        );
        peer_tunings.push(json!({
            "node_id": p.node.node_id,
            "hostname": p.node.hostname,
            "gpu_model": p.node.gpu_model,
            "os_family": p.node.os_family,
            "total_vram_mib": p.node.total_vram_or_uma_mib,
            "usable_vram_mib": p.node.usable_vram_mib,
            "gpu_count": p.gpus.len().max(1),
            "tuning_pack": pack,
        }));
        if !p.gpus.is_empty() {
            for g in &p.gpus {
                let g_pack =
                    synthesize_accelerator_tuning(&g.name, g.total_vram_mib, &p.node.os_family);
                let g_guard = rustmesh_core::vram_guard_label_for_os(
                    &p.node.os_family,
                    g_pack.supports_unified_memory_zero_copy,
                );
                active_peer_gpus.push(json!({
                    "node_id": p.node.node_id,
                    "hostname": p.node.hostname,
                    "os_family": p.node.os_family,
                    "gpu_index": g.index,
                    "gpu_model": g.name,
                    "vendor": g.vendor,
                    "architecture": g.architecture,
                    "total_vram_mib": g.total_vram_mib,
                    "free_vram_mib": g.free_vram_mib,
                    "safe_vram_mib": if g.wddm_safe_mib > 0 { g.wddm_safe_mib } else { g.free_vram_mib },
                    "temperature_c": g.temperature_c,
                    "power_draw_w": g.power_draw_w,
                    "vram_guard_label": g_guard,
                    "tuning_pack": g_pack,
                }));
            }
        } else {
            let p_pack = synthesize_accelerator_tuning(
                &p.node.gpu_model,
                p.node.total_vram_or_uma_mib,
                &p.node.os_family,
            );
            let p_guard = rustmesh_core::vram_guard_label_for_os(
                &p.node.os_family,
                p_pack.supports_unified_memory_zero_copy,
            );
            active_peer_gpus.push(json!({
                "node_id": p.node.node_id,
                "hostname": p.node.hostname,
                "os_family": p.node.os_family,
                "gpu_index": 0,
                "gpu_model": p.node.gpu_model,
                "total_vram_mib": p.node.total_vram_or_uma_mib,
                "free_vram_mib": p.node.usable_vram_mib,
                "safe_vram_mib": p.node.usable_vram_mib,
                "temperature_c": p.gpu_temp_c,
                "power_draw_w": p.gpu_power_w,
                "vram_guard_label": p_guard,
                "tuning_pack": p_pack,
            }));
        }
    }

    let matrix = v220_hardware_support_matrix();
    let live_verified_families = matrix
        .iter()
        .filter(|e| e.status == "LIVE_VERIFIED")
        .count();
    let community_welcome_families = matrix.len().saturating_sub(live_verified_families);
    let host_ram_mib = rustmesh_hw::detect_host_total_ram_mib();

    Json(json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "host_ram_mib": host_ram_mib,
        "verification_summary": {
            "total_families": matrix.len(),
            "live_verified_families": live_verified_families,
            "community_verification_welcome_families": community_welcome_families,
            "note": "Only physically benchmarked GPUs report LIVE_VERIFIED; all other families are profiled from silicon specs and welcome community verification via rustmesh-node tune --json."
        },
        "active_hub_tuning": active_hub_tuning,
        "active_hub_gpus": active_hub_gpus,
        "active_peer_tunings": peer_tunings,
        "active_peer_gpus": active_peer_gpus,
        "supported_hardware_matrix": matrix,
    }))
}

/// `GET /v1/rustmesh/hardware/auto-tune?gpu=...&vram_mib=...&os=...`
/// Probes live local GPU (or simulates any named GPU) and returns the exact automatically-applied
/// environment variables, CLI flags, community speed hacks, and tiered MoE + drafting plan.
pub async fn hardware_auto_tune_handler(
    State(st): State<DaemonState>,
    Query(q): Query<ModelRecommendQuery>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let target_model = tel
        .warm_residents
        .first()
        .or_else(|| tel.on_disk_models.first())
        .cloned()
        .unwrap_or_default();
    let (probed_gpu, probed_vram) = if !tel.gpu_device_name.trim().is_empty() && tel.total_vram_mib > 0 {
        (tel.gpu_device_name.clone(), tel.total_vram_mib)
    } else {
        tokio::task::spawn_blocking(detect_best_local_accelerator)
            .await
            .unwrap_or_else(|_| ("CPU-only".to_string(), 0))
    };
    let gpu = q
        .gpu
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&probed_gpu)
        .to_string();
    let vram_mib = q.vram_mib.unwrap_or(probed_vram);
    let ram_mib = q
        .ram_mib
        .unwrap_or_else(rustmesh_hw::detect_host_total_ram_mib);
    let os_family = q.os.as_deref().unwrap_or(std::env::consts::OS);

    let mut tuning = synthesize_accelerator_tuning(&gpu, vram_mib, os_family);
    if let Ok(p) = st.patrol.lock() {
        tuning.soft_thermal_throttle_c = tuning
            .soft_thermal_throttle_c
            .min(p.thresholds.thermal_auto_yield_c);
        tuning.hard_thermal_shed_c = tuning
            .hard_thermal_shed_c
            .min(p.thresholds.thermal_critical_c);
    }
    let hacks = recommend_community_gpu_hacks(&gpu, os_family, false, false);
    let unlock = assess_tensor_core_unlock(&gpu, os_family, false);
    let bw = tuning.performance_estimate.mem_bandwidth_gbps;
    let moe_plan = plan_tiered_moe_parallel_and_drafting(
        &target_model,
        20.5,
        &gpu,
        (vram_mib * u64::from(tuning.max_safe_vram_pct)) / 100,
        ram_mib,
        bw,
        true,
        None,
    );

    Json(json!({
        "ok": true,
        "auto_applied_on_spawn": true,
        "probed_gpu": gpu,
        "total_vram_mib": vram_mib,
        "os_family": os_family,
        "tuning_pack": tuning,
        "community_gpu_hacks": hacks,
        "tensor_core_unlock": unlock,
        "tiered_moe_plan": moe_plan,
    }))
}

/// `GET /v1/rustmesh/models/recommend?gpu=...&vram_mib=...&ram_mib=...&os=...`
pub async fn models_recommend_handler(
    State(st): State<DaemonState>,
    Query(q): Query<ModelRecommendQuery>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let (default_gpu, default_vram) = if !tel.gpu_device_name.trim().is_empty() && tel.total_vram_mib > 0 {
        (tel.gpu_device_name, tel.total_vram_mib)
    } else {
        tokio::task::spawn_blocking(detect_best_local_accelerator)
            .await
            .unwrap_or_else(|_| ("CPU (x86_64/ARM64)".to_string(), 0))
    };
    let pooled_peer_vram: u64 = st
        .mesh_hub
        .registry
        .list_peers()
        .into_iter()
        .map(|p| p.node.usable_vram_mib)
        .sum();
    let gpu = q
        .gpu
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&default_gpu)
        .to_string();
    let vram_mib = q
        .vram_mib
        .unwrap_or_else(|| default_vram.saturating_add(pooled_peer_vram));
    let ram_mib = q
        .ram_mib
        .unwrap_or_else(rustmesh_hw::detect_host_total_ram_mib);
    let os_family = q.os.as_deref().unwrap_or(std::env::consts::OS);

    let mut tuning = synthesize_accelerator_tuning(&gpu, vram_mib, os_family);
    if let Ok(p) = st.patrol.lock() {
        tuning.soft_thermal_throttle_c = tuning
            .soft_thermal_throttle_c
            .min(p.thresholds.thermal_auto_yield_c);
        tuning.hard_thermal_shed_c = tuning
            .hard_thermal_shed_c
            .min(p.thresholds.thermal_critical_c);
    }
    let quixicore = select_quixicore_hardware_kernel_tuple(&gpu);
    let hacks = recommend_community_gpu_hacks(&gpu, os_family, false, false);
    let unlock = assess_tensor_core_unlock(&gpu, os_family, false);
    let recommendations = recommend_models_for_hardware(&gpu, vram_mib, ram_mib);

    Json(json!({
        "ok": true,
        "target_gpu": gpu,
        "usable_vram_mib": vram_mib,
        "host_ram_mib": ram_mib,
        "os_family": os_family,
        "tuning_pack": tuning,
        "quixicore_kernel_tuple": quixicore,
        "community_gpu_hacks": hacks,
        "tensor_core_unlock": unlock,
        "recommended_models_count": recommendations.len(),
        "recommended_models": recommendations,
    }))
}
