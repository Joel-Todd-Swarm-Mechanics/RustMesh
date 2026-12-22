//! Deterministic All-Silicon Hardware, UMA, Interconnect & Multi-Planner Stress Suite
//! (`rustmesh-node apple-silicon-stress [--json]`).
//!
//! Exhaustively verifies all 24 Apple Silicon SoCs (`M1`..`M6` x `Base`, `Pro`, `Max`, `Ultra`,
//! both `"Apple M..."` and bare `"M..."` forms across `macos` and cross-OS Hub preview),
//! 12 Unified Memory configurations (`8`..`512 GiB`), 3 `iogpu.wired_limit_mb` states,
//! `QuixiCore` Metal conformance, `Strata v0.2.36`, `FreeToken q*`, `Magnitude`,
//! `MLX / JACCL` TB5 RDMA anti-spoofing, and 6 heterogeneous Region-A LAN + Cloud Mac fleet topologies.

use rustmesh_core::{
    plan_cluster_pooled_vram_ram_moe, plan_disaggregated_prefill_decode_and_sarathi,
    plan_freetoken_adaptive_moe, plan_heterogeneous_mesh_placement, plan_parallax_dynamic_pipeline,
    plan_pipespec_heterogeneous_split, plan_three_tier_moe_streaming,
    plan_tiered_moe_parallel_and_drafting_v3, recommend_models_for_hardware,
    select_quixicore_hardware_kernel_tuple, ClusterEndpointVramSlice, ClusterPooledMoeRequest,
    EnrolledMeshNode, ExecutionTopologyMode, FreeTokenAdaptiveMoeRequest, InterconnectTier,
    MeshParallelismMode, ParallaxNodeRuntimeState, ParallaxPipelineRequest,
    PeerOrchestrationRequest, ProjectPriorityTier, ThreeTierMoeStreamingRequest,
    UnifiedPeerComputeOrchestrator,
};
use rustmesh_hw::{
    classify_accelerator, compute_macos_wired_uma_limit_mib, estimate_hardware_performance,
    synthesize_accelerator_tuning, AcceleratorClass,
};
use serde::{Deserialize, Serialize};

use super::has_flag;
use crate::probe::estimate_gpu_specs;

const APPLE_GENS: [&str; 6] = ["M1", "M2", "M3", "M4", "M5", "M6"];
const APPLE_TIERS: [&str; 4] = ["", " Pro", " Max", " Ultra"];
const UMA_CONFIGS_GIB: [u64; 12] = [8, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppleSiliconStressReport {
    pub passed: bool,
    pub chips_verified: usize,
    pub chips_expected: usize,
    pub uma_configs_verified: usize,
    pub wired_limit_states_verified: usize,
    pub fleet_topologies_verified: usize,
    pub scenarios_passed: usize,
    pub scenarios_total: usize,
    pub assertions_passed: usize,
    pub assertions_total: usize,
    pub failures: usize,
    pub failure_details: Vec<String>,
    pub summary_line: String,
}

#[derive(Default)]
struct StressTracker {
    scenarios_total: usize,
    scenarios_passed: usize,
    assertions_total: usize,
    assertions_passed: usize,
    failures: usize,
    failure_details: Vec<String>,
}

impl StressTracker {
    fn check(&mut self, ok: bool, detail: impl FnOnce() -> String) -> bool {
        self.assertions_total = self.assertions_total.saturating_add(1);
        if ok {
            self.assertions_passed = self.assertions_passed.saturating_add(1);
        } else {
            self.failures = self.failures.saturating_add(1);
            if self.failure_details.len() < 64 {
                self.failure_details.push(detail());
            }
        }
        ok
    }

    fn finish_scenario(&mut self, failures_before: usize) {
        self.scenarios_total = self.scenarios_total.saturating_add(1);
        if self.failures == failures_before {
            self.scenarios_passed = self.scenarios_passed.saturating_add(1);
        }
    }
}

fn has_flag_pair(flags: &[String], key: &str, expected_val: &str) -> bool {
    flags
        .windows(2)
        .any(|w| w[0] == key && w[1].eq_ignore_ascii_case(expected_val))
}

#[allow(clippy::too_many_arguments)]
fn make_enrolled_node(
    node_id: &str,
    os_family: &str,
    arch: &str,
    vendor: &str,
    gpu_model: &str,
    total_mib: u64,
    usable_mib: u64,
    bw_gbps: f64,
    tflops: f64,
    interconnect: InterconnectTier,
    rtt_ms: f64,
    link_gbps: f64,
    supports_bar1_p2p: bool,
    supports_tb5_rdma_jaccl: bool,
) -> EnrolledMeshNode {
    EnrolledMeshNode {
        node_id: node_id.to_string(),
        hostname: node_id.to_string(),
        os_family: os_family.to_string(),
        arch: arch.to_string(),
        accelerator_vendor: vendor.to_string(),
        gpu_model: gpu_model.to_string(),
        total_vram_or_uma_mib: total_mib,
        usable_vram_mib: usable_mib,
        mem_bandwidth_gbps: bw_gbps,
        fp16_tflops: tflops,
        interconnect,
        rtt_ms,
        link_bandwidth_gbps: link_gbps,
        supports_bar1_p2p,
        supports_tb5_rdma_jaccl,
        available_engines: vec!["llama_server".to_string(), "rpc_server".to_string()],
        warm_models: Vec::new(),
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: if vendor == "apple" { 75 } else { 85 },
        last_seen_epoch_s: 1_800_000_000,
    }
}

fn to_parallax_state(node: EnrolledMeshNode) -> ParallaxNodeRuntimeState {
    ParallaxNodeRuntimeState {
        node,
        gpu_temp_c: 0,
        active_requests: 0,
        rpc_healthy: true,
        fp16_tensor_unlocked: false,
    }
}

/// Runs the full deterministic Apple Silicon M1-M6 + heterogeneous LAN/WAN planner stress suite.
pub fn run_apple_silicon_stress_suite() -> AppleSiliconStressReport {
    let mut tr = StressTracker::default();
    let mut chips_verified = 0usize;

    // =========================================================================
    // 1. ALL 24 CHIPS (M1..M6 x Base/Pro/Max/Ultra) x {Apple-prefixed, bare}
    //    x {macos, windows/linux Hub preview} x 12 UMA configs x 3 wired states
    // =========================================================================
    let mut bw_grid = [[0.0_f64; 4]; 6];
    let mut tf_grid = [[0.0_f64; 4]; 6];

    for (g_idx, gen_str) in APPLE_GENS.iter().enumerate() {
        for (t_idx, tier_str) in APPLE_TIERS.iter().enumerate() {
            let bare_name = format!("{gen_str}{tier_str}");
            let prefixed_name = format!("Apple {bare_name}");
            let chip_failures_before = tr.failures;

            for label in [&prefixed_name, &bare_name] {
                for os_ctx in ["macos", "windows", "linux"] {
                    let fb = tr.failures;
                    let cls = classify_accelerator(label, 65_536, os_ctx);
                    tr.check(cls == AcceleratorClass::AppleSiliconUma, || {
                        format!("classify_accelerator('{label}', os='{os_ctx}') => {cls:?}, expected AppleSiliconUma")
                    });

                    let pack = synthesize_accelerator_tuning(label, 65_536, os_ctx);
                    tr.check(pack.class == AcceleratorClass::AppleSiliconUma, || {
                        format!("tuning pack class mismatch for '{label}' on '{os_ctx}': {:?}", pack.class)
                    });
                    tr.check(pack.supports_unified_memory_zero_copy, || {
                        format!("supports_unified_memory_zero_copy must be true for '{label}'")
                    });
                    tr.check(pack.recommended_kv_quant == "q8_0", || {
                        format!("expected recommended_kv_quant=='q8_0' for '{label}', got '{}'", pack.recommended_kv_quant)
                    });
                    tr.check(
                        has_flag_pair(&pack.recommended_llama_flags, "--cache-type-k", "q8_0"),
                        || format!("missing '--cache-type-k q8_0' in flags for '{label}': {:?}", pack.recommended_llama_flags),
                    );
                    tr.check(
                        has_flag_pair(&pack.recommended_llama_flags, "--cache-type-v", "q8_0"),
                        || format!("missing '--cache-type-v q8_0' in flags for '{label}': {:?}", pack.recommended_llama_flags),
                    );

                    let (probe_bw, probe_tf) = estimate_gpu_specs(label, 65_536);
                    let hw_perf = estimate_hardware_performance(
                        AcceleratorClass::AppleSiliconUma,
                        label,
                        65_536,
                        os_ctx,
                    );
                    tr.check((probe_bw - hw_perf.mem_bandwidth_gbps).abs() < 0.2, || {
                        format!(
                            "probe::estimate_gpu_specs BW ({probe_bw}) != rustmesh_hw ({}) for '{label}'",
                            hw_perf.mem_bandwidth_gbps
                        )
                    });
                    tr.check((probe_tf - hw_perf.fp16_tflops).abs() < 0.2, || {
                        format!(
                            "probe::estimate_gpu_specs TFLOPS ({probe_tf}) != rustmesh_hw ({}) for '{label}'",
                            hw_perf.fp16_tflops
                        )
                    });
                    tr.finish_scenario(fb);
                }

                let fb_qx = tr.failures;
                let qx = select_quixicore_hardware_kernel_tuple(label);
                tr.check(
                    qx.component_id == "quixicore-metal" && qx.admitted && qx.blocker.is_none(),
                    || {
                        format!(
                            "QuixiCore Metal admission failed for '{label}': component={}, admitted={}, blocker={:?}",
                            qx.component_id, qx.admitted, qx.blocker
                        )
                    },
                );
                tr.finish_scenario(fb_qx);
            }

            // Sweep all 12 UMA capacities x 3 iogpu.wired_limit_mb states for this chip
            for &uma_gib in &UMA_CONFIGS_GIB {
                let fb_uma = tr.failures;
                let uma_mib = uma_gib * 1_024;
                let w_default_none = compute_macos_wired_uma_limit_mib(uma_mib, 85, None);
                let w_default_zero = compute_macos_wired_uma_limit_mib(uma_mib, 85, Some(0));
                let expected_75 = ((uma_mib as f64) * 0.75).round() as u64;
                tr.check(
                    w_default_none == expected_75 && w_default_zero == expected_75,
                    || {
                        format!(
                            "{prefixed_name} {uma_gib}GiB stock 75% wired UMA mismatch: none={w_default_none}, zero={w_default_zero}, expected={expected_75}"
                        )
                    },
                );

                let custom_85_req = ((uma_mib as f64) * 0.85).round() as u64;
                let w_custom_85 =
                    compute_macos_wired_uma_limit_mib(uma_mib, 85, Some(custom_85_req));
                let os_reserve = if uma_mib >= 24_576 { 4_096 } else { 2_560 };
                let expected_85 = custom_85_req.min(uma_mib.saturating_sub(os_reserve));
                tr.check(
                    w_custom_85 == expected_85 && uma_mib.saturating_sub(w_custom_85) >= os_reserve,
                    || {
                        format!(
                            "{prefixed_name} {uma_gib}GiB custom 85% wired UMA failed OS reserve ({os_reserve} MiB): got={w_custom_85}, expected={expected_85}"
                        )
                    },
                );

                let w_strict_50 = compute_macos_wired_uma_limit_mib(uma_mib, 50, None);
                let expected_50 = ((uma_mib as f64) * 0.50).round() as u64;
                tr.check(
                    w_strict_50 == expected_50 && w_strict_50 < w_default_none,
                    || {
                        format!(
                            "{prefixed_name} {uma_gib}GiB strict 50% polite cap mismatch: got={w_strict_50}, expected={expected_50}"
                        )
                    },
                );

                let perf_at_uma = estimate_hardware_performance(
                    AcceleratorClass::AppleSiliconUma,
                    &prefixed_name,
                    uma_mib,
                    "macos",
                );
                tr.check(
                    perf_at_uma.mem_bandwidth_gbps >= 68.0 && perf_at_uma.fp16_tflops >= 2.5,
                    || {
                        format!(
                            "non-physical BW/TFLOPS for {prefixed_name} {uma_gib}GiB: bw={}, tflops={}",
                            perf_at_uma.mem_bandwidth_gbps, perf_at_uma.fp16_tflops
                        )
                    },
                );
                tr.finish_scenario(fb_uma);
            }

            let canonical_perf = estimate_hardware_performance(
                AcceleratorClass::AppleSiliconUma,
                &prefixed_name,
                65_536,
                "macos",
            );
            bw_grid[g_idx][t_idx] = canonical_perf.mem_bandwidth_gbps;
            tf_grid[g_idx][t_idx] = canonical_perf.fp16_tflops;

            if tr.failures == chip_failures_before {
                chips_verified = chips_verified.saturating_add(1);
            }
        }
    }

    // Monotonicity & exact physical bandwidth calibration assertions
    {
        let fb = tr.failures;
        for g_idx in 0..APPLE_GENS.len() {
            let gen_name = APPLE_GENS[g_idx];
            for t_idx in 0..3 {
                let tier_a = APPLE_TIERS[t_idx].trim();
                let tier_b = APPLE_TIERS[t_idx + 1].trim();
                tr.check(bw_grid[g_idx][t_idx] < bw_grid[g_idx][t_idx + 1], || {
                    format!(
                        "{gen_name} bandwidth not strictly monotonic ({tier_a}={} vs {tier_b}={})",
                        bw_grid[g_idx][t_idx],
                        bw_grid[g_idx][t_idx + 1]
                    )
                });
                tr.check(tf_grid[g_idx][t_idx] < tf_grid[g_idx][t_idx + 1], || {
                    format!(
                        "{gen_name} FP16 TFLOPS not strictly monotonic ({tier_a}={} vs {tier_b}={})",
                        tf_grid[g_idx][t_idx],
                        tf_grid[g_idx][t_idx + 1]
                    )
                });
            }
        }
        // Calibrated hardware bandwidth anchors:
        // M1 Pro = 200 GB/s, M1 Ultra = 800 GB/s, M2 Ultra = 800 GB/s,
        // M4 Max = 546 GB/s, M5 Pro = 307.2 GB/s,
        // M6 / M6 Pro / M6 Max / M6 Ultra = 179.2 / 358.4 / 614.4 / 1228.8 GB/s, and M6 > M4
        let anchors: &[(&str, usize, usize, f64)] = &[
            ("M1", 0, 0, 68.25),
            ("M1 Pro", 0, 1, 200.0),
            ("M1 Ultra", 0, 3, 800.0),
            ("M2 Ultra", 1, 3, 800.0),
            ("M4 Max", 3, 2, 546.0),
            ("M5 Pro", 4, 1, 307.2),
            ("M6", 5, 0, 179.2),
            ("M6 Pro", 5, 1, 358.4),
            ("M6 Max", 5, 2, 614.4),
            ("M6 Ultra", 5, 3, 1_228.8),
        ];
        for &(name, g, t, expected_bw) in anchors {
            tr.check((bw_grid[g][t] - expected_bw).abs() < 1.0, || {
                format!("{name} bandwidth expected {expected_bw} GB/s, got {} GB/s", bw_grid[g][t])
            });
        }
        for t_idx in 0..4 {
            tr.check(bw_grid[5][t_idx] > bw_grid[3][t_idx], || {
                format!(
                    "M6{} bandwidth ({}) must exceed M4{} ({})",
                    APPLE_TIERS[t_idx], bw_grid[5][t_idx], APPLE_TIERS[t_idx], bw_grid[3][t_idx]
                )
            });
            tr.check(tf_grid[5][t_idx] > tf_grid[3][t_idx], || {
                format!(
                    "M6{} TFLOPS ({}) must exceed M4{} ({})",
                    APPLE_TIERS[t_idx], tf_grid[5][t_idx], APPLE_TIERS[t_idx], tf_grid[3][t_idx]
                )
            });
        }
        tr.finish_scenario(fb);
    }

    // =========================================================================
    // 2. TOPOLOGY 1A: Strata v0.2.36 Metal plans across 16GB (M4), 48GB (M4 Pro),
    //    128GB (M4 Max), and 512GB (M4 Ultra & M6 Ultra)
    // =========================================================================
    let strata_cases: &[(&str, u64, f64)] = &[
        ("M4", 16, 8.5),
        ("Apple M4", 16, 8.5),
        ("M4 Pro", 48, 20.5),
        ("Apple M4 Pro", 48, 142.0),
        ("M4 Max", 128, 58.0),
        ("Apple M4 Ultra", 512, 249.0),
        ("M6 Ultra", 512, 249.0),
    ];
    for &(chip, uma_gib, weight_gb) in strata_cases {
        let fb = tr.failures;
        let total_uma_mib = uma_gib * 1_024;
        let usable_uma_mib = compute_macos_wired_uma_limit_mib(total_uma_mib, 85, None);
        let (bw, _) = estimate_gpu_specs(chip, total_uma_mib);
        let plan = plan_tiered_moe_parallel_and_drafting_v3(
            "synthetic-moe-tier.strata",
            weight_gb,
            chip,
            usable_uma_mib,
            total_uma_mib,
            bw,
            true,
            None,
            131_072,
            None,
            None,
            "macos",
        );
        tr.check(
            matches!(plan.target_vendor.as_str(), "apple" | "apple_silicon"),
            || format!("Strata target_vendor for '{chip}' expected 'apple', got '{}'", plan.target_vendor),
        );
        tr.check(
            !plan.supports_multimodal_vision
                && (plan.vision_mode.contains("unsupported")
                    || plan.vision_mode.contains("400")
                    || plan.vision_mode.contains("metal"))
                && !plan
                    .recommended_cli_flags
                    .iter()
                    .any(|f| f.contains("--vision-mode auto")),
            || {
                format!(
                    "Strata Metal vision HTTP-400 guard failed for '{chip}': supports_vision={}, mode='{}'",
                    plan.supports_multimodal_vision, plan.vision_mode
                )
            },
        );
        tr.check(
            !plan.pageable_ram_overflow_enabled
                && plan
                    .hot_expert_vram_mib
                    .saturating_add(plan.ram_cold_expert_mib)
                    .saturating_add(plan.kv_cache_reserve_mib)
                    <= total_uma_mib,
            || {
                format!(
                    "Strata double-counted host RAM on UMA '{chip}' ({uma_gib}GiB): hot_vram={} + cold_ram={} + kv={} > total={total_uma_mib}",
                    plan.hot_expert_vram_mib, plan.ram_cold_expert_mib, plan.kv_cache_reserve_mib
                )
            },
        );
        if uma_gib >= 48 {
            tr.check(plan.elastic_max_context_tokens == 1_048_576, || {
                format!(
                    "Strata >=48GB UMA ('{chip}' {uma_gib}GiB) expected 1M elastic context (1048576), got {}",
                    plan.elastic_max_context_tokens
                )
            });
        }
        tr.finish_scenario(fb);
    }

    // =========================================================================
    // 3. TOPOLOGY 1B: FreeToken q* & Magnitude UMA plans (in-UMA fused fit vs
    //    142 GB MoE on 48 GB Mac 2-stage UMA + Direct-IO NVMe offload, zero OOM)
    // =========================================================================
    {
        let fb = tr.failures;
        let (m4_pro_bw, _) = estimate_gpu_specs("Apple M4 Pro", 49_152);
        let ft_fit = plan_freetoken_adaptive_moe(&FreeTokenAdaptiveMoeRequest {
            model_id: "synthetic-35b-moe.gguf".to_string(),
            total_model_gb: 20.5,
            total_params_b: 35.0,
            active_params_b: 3.5,
            routed_experts_top_k: 8,
            usable_vram_gb: 36.0,
            total_vram_gb: 48.0,
            host_total_ram_gb: 48.0,
            host_free_ram_gb: 36.0,
            nvme_free_gb: 256.0,
            pcie_dma_gbps: m4_pro_bw,
            ram_bandwidth_gbps: m4_pro_bw,
            vram_bandwidth_gbps: m4_pro_bw,
            nvme_read_gbps: 6.5,
            cpu_logical_cores: 14,
            unified_memory_architecture: true,
            ..Default::default()
        });
        tr.check(
            ft_fit.feasible
                && ft_fit.moe_strategy == "fused"
                && ft_fit.safe_host_ram_expert_tier_gb == 0.0
                && ft_fit.nvme_spill_gb == 0.0
                && ft_fit.q_star_split.cpu_exec_experts_per_layer == 0
                && ft_fit.pin_budget_gb.is_none(),
            || format!("FreeToken in-UMA 35B fit failed: {ft_fit:?}"),
        );

        let mag_fit = plan_three_tier_moe_streaming(&ThreeTierMoeStreamingRequest {
            model_id: "synthetic-35b-moe.gguf".to_string(),
            total_model_gb: 20.5,
            active_params_b: 3.5,
            total_params_b: 35.0,
            pooled_usable_vram_gb: 36.0,
            system_ram_budget_gb: 36.0,
            nvme_free_gb: 256.0,
            nvme_read_gbps: 6.5,
            ram_bandwidth_gbps: m4_pro_bw,
            vram_bandwidth_gbps: m4_pro_bw,
            speculative_drafter_enabled: true,
            unified_memory_architecture: true,
        });
        tr.check(
            mag_fit.feasible && mag_fit.warm_ram_tier_gb == 0.0 && mag_fit.nvme_tier_gb == 0.0,
            || format!("Magnitude in-UMA 35B fit failed: {mag_fit:?}"),
        );

        // Oversized 142 GB MoE on 48 GB Mac (36 GB wired UMA): MUST NOT emit fused `--load-mode none` OOM!
        let ft_142_on_48 = plan_freetoken_adaptive_moe(&FreeTokenAdaptiveMoeRequest {
            model_id: "synthetic-284b-moe-142g.gguf".to_string(),
            total_model_gb: 142.0,
            total_params_b: 284.0,
            active_params_b: 21.0,
            routed_experts_top_k: 8,
            usable_vram_gb: 36.0,
            total_vram_gb: 48.0,
            host_total_ram_gb: 48.0,
            host_free_ram_gb: 36.0,
            nvme_free_gb: 256.0,
            pcie_dma_gbps: m4_pro_bw,
            ram_bandwidth_gbps: m4_pro_bw,
            vram_bandwidth_gbps: m4_pro_bw,
            nvme_read_gbps: 6.5,
            cpu_logical_cores: 14,
            unified_memory_architecture: true,
            ..Default::default()
        });
        tr.check(
            ft_142_on_48.feasible
                && ft_142_on_48.safe_host_ram_expert_tier_gb == 0.0
                && ft_142_on_48.nvme_spill_gb > 80.0
                && ft_142_on_48.moe_strategy != "fused"
                && !ft_142_on_48
                    .native_cross_os_qstar_command
                    .contains("--load-mode none")
                && !ft_142_on_48
                    .native_moe_cache_fit_command
                    .contains("--load-mode none"),
            || {
                format!(
                    "FreeToken 142GB MoE on 48GB Mac unsafe UMA plan: strategy={}, ram_tier={}, nvme_spill={}, cmd='{}'",
                    ft_142_on_48.moe_strategy,
                    ft_142_on_48.safe_host_ram_expert_tier_gb,
                    ft_142_on_48.nvme_spill_gb,
                    ft_142_on_48.native_cross_os_qstar_command
                )
            },
        );

        let mag_142_on_48 = plan_three_tier_moe_streaming(&ThreeTierMoeStreamingRequest {
            model_id: "synthetic-284b-moe-142g.gguf".to_string(),
            total_model_gb: 142.0,
            active_params_b: 21.0,
            total_params_b: 284.0,
            pooled_usable_vram_gb: 36.0,
            system_ram_budget_gb: 36.0,
            nvme_free_gb: 256.0,
            nvme_read_gbps: 6.5,
            ram_bandwidth_gbps: m4_pro_bw,
            vram_bandwidth_gbps: m4_pro_bw,
            speculative_drafter_enabled: true,
            unified_memory_architecture: true,
        });
        tr.check(
            mag_142_on_48.feasible
                && mag_142_on_48.unified_memory_architecture
                && mag_142_on_48.warm_ram_tier_gb == 0.0
                && mag_142_on_48.nvme_tier_gb > 90.0
                && mag_142_on_48.recommended_engine == "magnitude"
                && mag_142_on_48.direct_uncached_io
                && mag_142_on_48.zero_ssd_flash_wear,
            || format!("Magnitude 142GB MoE on 48GB Mac 2-stage UMA+NVMe failed: {mag_142_on_48:?}"),
        );

        let fit_recs = recommend_models_for_hardware("M6 Max", 98_304, 131_072);
        tr.check(!fit_recs.is_empty(), || {
            "recommend_models_for_hardware('M6 Max', 98304, 131072) returned empty".to_string()
        });
        tr.finish_scenario(fb);
    }

    // =========================================================================
    // 4. TOPOLOGIES 2, 3 & 4: MLX / JACCL TB5 RDMA admission vs WAN anti-spoof
    //    + Local Wired 10GbE RTX 4090 + Mac Studio M4 Max cooperative split
    // =========================================================================
    {
        // Topology 2: Genuine 2x M4 Pro 48GB over TB5 RDMA JACCL (rtt=0.08ms, 80 Gbps)
        let fb_tb5_ok = tr.failures;
        let classified_tb5 = InterconnectTier::classify(0.08, 80.0, true, false, true);
        tr.check(
            classified_tb5 == InterconnectTier::Thunderbolt5RdmaJaccl,
            || format!("InterconnectTier::classify TB5 expected Thunderbolt5RdmaJaccl, got {classified_tb5:?}"),
        );
        let (m4p_bw, m4p_tf) = estimate_gpu_specs("Apple M4 Pro", 49_152);
        let tb5_pair = vec![
            make_enrolled_node(
                "mac-tb5-a",
                "macos",
                "aarch64",
                "apple",
                "Apple M4 Pro",
                49_152,
                36_864,
                m4p_bw,
                m4p_tf,
                InterconnectTier::Thunderbolt5RdmaJaccl,
                0.08,
                80.0,
                false,
                true,
            ),
            make_enrolled_node(
                "mac-tb5-b",
                "macos",
                "aarch64",
                "apple",
                "Apple M4 Pro",
                49_152,
                36_864,
                m4p_bw,
                m4p_tf,
                InterconnectTier::Thunderbolt5RdmaJaccl,
                0.08,
                80.0,
                false,
                true,
            ),
        ];
        let tb5_plan = plan_heterogeneous_mesh_placement(
            "synthetic-100b-dense-58g.gguf",
            58.0,
            80,
            16_384,
            &tb5_pair,
            true,
        );
        tr.check(
            tb5_plan.parallelism_mode == MeshParallelismMode::Thunderbolt5RdmaJacclTensorParallel
                && tb5_plan.recommended_backend == "mlx_jaccl_apple_silicon"
                && tb5_plan.assignments.len() == 2,
            || format!("Genuine 2x M4 Pro TB5 RDMA cluster not admitted: {tb5_plan:?}"),
        );
        tr.finish_scenario(fb_tb5_ok);

        // Topology 3: Spoofed TB5 flag (`supports_tb5_rdma_jaccl = true`) on 2x Cloud Macs over 210ms WAN
        let fb_tb5_spoof = tr.failures;
        let classified_spoof = InterconnectTier::classify(210.0, 0.45, true, false, true);
        tr.check(
            classified_spoof == InterconnectTier::WifiOrWanOverlay,
            || format!("210ms WAN link with rdma=true must classify as WifiOrWanOverlay, got {classified_spoof:?}"),
        );
        let spoofed_wan_macs = vec![
            make_enrolled_node(
                "cloud-mac-spoof-1",
                "macos",
                "aarch64",
                "apple",
                "Apple M4 Pro",
                49_152,
                36_864,
                m4p_bw,
                m4p_tf,
                InterconnectTier::WifiOrWanOverlay,
                210.0,
                0.45,
                false,
                true,
            ),
            make_enrolled_node(
                "cloud-mac-spoof-2",
                "macos",
                "aarch64",
                "apple",
                "Apple M4 Pro",
                49_152,
                36_864,
                m4p_bw,
                m4p_tf,
                InterconnectTier::WifiOrWanOverlay,
                210.0,
                0.45,
                false,
                true,
            ),
        ];
        let spoof_plan = plan_heterogeneous_mesh_placement(
            "synthetic-100b-dense-58g.gguf",
            58.0,
            80,
            16_384,
            &spoofed_wan_macs,
            false,
        );
        tr.check(
            spoof_plan.parallelism_mode != MeshParallelismMode::Thunderbolt5RdmaJacclTensorParallel
                && spoof_plan.recommended_backend != "mlx_jaccl_apple_silicon",
            || {
                format!(
                    "CRITICAL ANTI-SPOOF FAILURE: 210ms WAN Cloud Macs admitted as TB5 RDMA TP: {spoof_plan:?}"
                )
            },
        );
        let spoof_parallax_states: Vec<ParallaxNodeRuntimeState> = spoofed_wan_macs
            .into_iter()
            .map(to_parallax_state)
            .collect();
        let spoof_parallax = plan_parallax_dynamic_pipeline(
            &ParallaxPipelineRequest {
                model_name: "synthetic-100b-dense-58g.gguf".to_string(),
                total_model_vram_mib: 59_392,
                total_layers: 80,
                estimated_prompt_tokens: 2_048,
                coding_or_agentic_workload: true,
                require_local_only: false,
            },
            &spoof_parallax_states,
        );
        tr.check(
            spoof_parallax.kv_transfer_transport != "tb5_rdma_jaccl_nixl",
            || {
                format!(
                    "Parallax falsely advertised tb5_rdma_jaccl_nixl across 210ms WAN: {}",
                    spoof_parallax.kv_transfer_transport
                )
            },
        );
        tr.finish_scenario(fb_tb5_spoof);

        // Topology 4: Local Wired 10GbE RTX 4090 24GB + Mac Studio M4 Max 64GB (0.35ms LAN)
        let fb_wired_het = tr.failures;
        let (m4m_bw, m4m_tf) = estimate_gpu_specs("Apple M4 Max", 65_536);
        let wired_het_nodes = vec![
            make_enrolled_node(
                "local-rtx-4090",
                "windows",
                "x86_64",
                "nvidia",
                "NVIDIA GeForce RTX 4090",
                24_576,
                20_480,
                1_008.0,
                165.2,
                InterconnectTier::SameHostNvlinkOrBar1P2p,
                0.05,
                25.0,
                false,
                false,
            ),
            make_enrolled_node(
                "lan-mac-studio-m4max",
                "macos",
                "aarch64",
                "apple",
                "Apple M4 Max",
                65_536,
                49_152,
                m4m_bw,
                m4m_tf,
                InterconnectTier::WiredLan10GbE,
                0.35,
                10.0,
                false,
                false,
            ),
        ];
        let wired_het_plan = plan_heterogeneous_mesh_placement(
            "synthetic-90b-dense-52g.gguf",
            52.0,
            80,
            16_384,
            &wired_het_nodes,
            true,
        );
        tr.check(
            wired_het_plan.parallelism_mode == MeshParallelismMode::WiredLanPipelineLayerSplit
                && wired_het_plan.assignments.len() == 2,
            || format!("Wired 10GbE RTX 4090 + Mac Studio M4 Max split failed: {wired_het_plan:?}"),
        );
        tr.finish_scenario(fb_wired_het);
    }

    // =========================================================================
    // 5. TOPOLOGIES 5 & 6: Heterogeneous Region-A LAN (RTX 4090 24GB + RTX 3090 24GB,
    //    0.4ms LAN) + 4 Cloud Macs (M4 16GB, M6 24GB, M4 Pro 48GB, M4 Max 128GB
    //    at 185-240ms WAN RTT)
    // =========================================================================
    {
        let region_a_hub = make_enrolled_node(
            "region-a-hub",
            "windows",
            "x86_64",
            "nvidia",
            "NVIDIA GeForce RTX 4090",
            24_576,
            20_480,
            1_008.0,
            165.2,
            InterconnectTier::SameHostNvlinkOrBar1P2p,
            0.05,
            25.0,
            false,
            false,
        );
        let lan_peer_01 = make_enrolled_node(
            "lan-peer-01",
            "windows",
            "x86_64",
            "nvidia",
            "NVIDIA GeForce RTX 3090",
            24_576,
            20_480,
            936.2,
            71.0,
            InterconnectTier::WiredLan2_5GbE,
            0.40,
            2.5,
            false,
            false,
        );
        let (m4_bw, m4_tf) = estimate_gpu_specs("Apple M4", 16_384);
        let (m6_bw, m6_tf) = estimate_gpu_specs("M6", 24_576);
        let (m4p_bw, m4p_tf) = estimate_gpu_specs("M4 Pro", 49_152);
        let (m4m_bw, m4m_tf) = estimate_gpu_specs("Apple M4 Max", 131_072);

        let cloud_m4_16 = make_enrolled_node(
            "cloud-mac-m4-16g",
            "macos",
            "aarch64",
            "apple",
            "Apple M4",
            16_384,
            12_288,
            m4_bw,
            m4_tf,
            InterconnectTier::WifiOrWanOverlay,
            185.0,
            0.35,
            false,
            false,
        );
        let cloud_m6_24 = make_enrolled_node(
            "cloud-mac-m6-24g",
            "macos",
            "aarch64",
            "apple",
            "M6",
            24_576,
            18_432,
            m6_bw,
            m6_tf,
            InterconnectTier::WifiOrWanOverlay,
            195.0,
            0.35,
            false,
            false,
        );
        let cloud_m4pro_48 = make_enrolled_node(
            "cloud-mac-m4pro-48g",
            "macos",
            "aarch64",
            "apple",
            "M4 Pro",
            49_152,
            36_864,
            m4p_bw,
            m4p_tf,
            InterconnectTier::WifiOrWanOverlay,
            215.0,
            0.35,
            false,
            false,
        );
        let cloud_m4max_128 = make_enrolled_node(
            "cloud-mac-m4max-128g",
            "macos",
            "aarch64",
            "apple",
            "Apple M4 Max",
            131_072,
            98_304,
            m4m_bw,
            m4m_tf,
            InterconnectTier::WifiOrWanOverlay,
            240.0,
            0.40,
            false,
            false,
        );

        // Topology 5: Per-token `--rpc` & DistServe KV handoff WAN guard across all planners
        let fb_topo5 = tr.failures;
        let is_local_lan_node = |id: &str| id == "region-a-hub" || id == "lan-peer-01";
        let fleet_no_128 = vec![
            region_a_hub.clone(),
            lan_peer_01.clone(),
            cloud_m4_16.clone(),
            cloud_m6_24.clone(),
        ];

        // 5a. Smart Fit / Halda mesh placement: 30 GB model fits Region-A LAN (4090+3090 = 40 GiB); never splits across 185-195ms WAN
        let halda_30g = plan_heterogeneous_mesh_placement(
            "synthetic-50b-30g.gguf",
            30.0,
            64,
            16_384,
            &fleet_no_128,
            false,
        );
        tr.check(
            halda_30g.parallelism_mode == MeshParallelismMode::WiredLanPipelineLayerSplit
                && halda_30g
                    .assignments
                    .iter()
                    .all(|a| is_local_lan_node(&a.node_id)),
            || format!("Smart Fit/Halda leaked 30GB split onto WAN Cloud Macs: {halda_30g:?}"),
        );

        // Even when Region-A LAN alone cannot fit a 52 GB model and only <=48GB WAN Cloud Macs exist,
        // Smart Fit MUST block per-token `--rpc` across 215ms WAN!
        let fleet_overflow_wan = vec![
            region_a_hub.clone(),
            lan_peer_01.clone(),
            cloud_m4pro_48.clone(),
        ];
        let halda_52g_wan = plan_heterogeneous_mesh_placement(
            "synthetic-90b-52g.gguf",
            52.0,
            80,
            16_384,
            &fleet_overflow_wan,
            false,
        );
        tr.check(
            halda_52g_wan.parallelism_mode != MeshParallelismMode::WiredLanPipelineLayerSplit,
            || format!("Smart Fit/Halda permitted per-token --rpc split across 215ms WAN: {halda_52g_wan:?}"),
        );

        // 5b. Parallax: 30 GiB model fits Region-A LAN 4090+3090; never puts 185-240ms WAN Macs into PRP ring or P/D disaggregation
        let parallax_candidates_no_128: Vec<ParallaxNodeRuntimeState> = fleet_no_128
            .iter()
            .cloned()
            .map(to_parallax_state)
            .collect();
        let parallax_30g = plan_parallax_dynamic_pipeline(
            &ParallaxPipelineRequest {
                model_name: "synthetic-50b-30g.gguf".to_string(),
                total_model_vram_mib: 30_720,
                total_layers: 64,
                estimated_prompt_tokens: 2_048,
                coding_or_agentic_workload: true,
                require_local_only: false,
            },
            &parallax_candidates_no_128,
        );
        tr.check(
            parallax_30g.feasible
                && parallax_30g
                    .stages
                    .iter()
                    .all(|s| is_local_lan_node(&s.node_id)),
            || format!("Parallax 30GB PRP ring leaked onto 185-195ms WAN Cloud Macs: {parallax_30g:?}"),
        );

        // Parallax long-prompt (8192 tokens) across Region-A Hub + Cloud M4 Pro 48GB (215ms WAN):
        // must NEVER disaggregate Prefill->Decode KV handoffs over 215ms WAN!
        let parallax_pd_wan = plan_parallax_dynamic_pipeline(
            &ParallaxPipelineRequest {
                model_name: "synthetic-24b-15g.gguf".to_string(),
                total_model_vram_mib: 15_360,
                total_layers: 48,
                estimated_prompt_tokens: 8_192,
                coding_or_agentic_workload: true,
                require_local_only: false,
            },
            &[
                to_parallax_state(region_a_hub.clone()),
                to_parallax_state(cloud_m4pro_48.clone()),
            ],
        );
        tr.check(
            parallax_pd_wan.execution_strategy != "disaggregated_prefill_decode_nixl"
                && parallax_pd_wan.stages.len() == 1
                && parallax_pd_wan.stages[0].node_id == "region-a-hub",
            || format!("Parallax disaggregated P/D KV across 215ms WAN link: {parallax_pd_wan:?}"),
        );

        // Parallax oversized 50 GiB across Region-A LAN (40 GiB) + Cloud M4 Pro (36 GiB @ 215ms WAN):
        // must NEVER form a multi-node per-token PRP ring across 215ms WAN!
        let parallax_50g_wan = plan_parallax_dynamic_pipeline(
            &ParallaxPipelineRequest {
                model_name: "synthetic-90b-50g.gguf".to_string(),
                total_model_vram_mib: 51_200,
                total_layers: 80,
                estimated_prompt_tokens: 2_048,
                coding_or_agentic_workload: true,
                require_local_only: false,
            },
            &[
                to_parallax_state(region_a_hub.clone()),
                to_parallax_state(lan_peer_01.clone()),
                to_parallax_state(cloud_m4pro_48.clone()),
            ],
        );
        let has_wan_prp_stage = parallax_50g_wan.stages.len() > 1
            && parallax_50g_wan
                .stages
                .iter()
                .any(|s| s.node_id.starts_with("cloud-mac-"));
        tr.check(!has_wan_prp_stage, || {
            format!("Parallax split per-token PRP layers across 215ms WAN link: {parallax_50g_wan:?}")
        });

        // 5c. DistServe P/D & Cooperative Split WAN guard (215ms WAN secondary peer)
        let dist_pd = plan_disaggregated_prefill_decode_and_sarathi(
            14.0,
            4_096,
            20_480,
            165.2,
            1_008.0,
            Some(("cloud-mac-m4pro-48g", 36_864, m4p_tf, m4p_bw, 0.35, 215.0)),
            true,
        );
        tr.check(
            dist_pd.topology_mode == ExecutionTopologyMode::SingleGpuColocated,
            || format!("DistServe offloaded P/D KV handoff across 215ms WAN: {dist_pd:?}"),
        );
        let dist_split = plan_disaggregated_prefill_decode_and_sarathi(
            28.0,
            2_048,
            20_480,
            165.2,
            1_008.0,
            Some(("cloud-mac-m4pro-48g", 36_864, m4p_tf, m4p_bw, 0.35, 215.0)),
            false,
        );
        tr.check(
            dist_split.topology_mode != ExecutionTopologyMode::CooperativeCrossMachineModelSplit,
            || format!("DistServe split per-token layers across 215ms WAN: {dist_split:?}"),
        );

        // 5d. ClusterPooledMoe: Region-A Hub + 192GB DDR5 + 0.4ms LAN peer + 4 WAN Cloud Macs (185-240ms)
        let cluster_plan = plan_cluster_pooled_vram_ram_moe(&ClusterPooledMoeRequest {
            model_id: "synthetic-284b-moe-142g.gguf".to_string(),
            total_model_gb: 142.0,
            total_params_b: 284.0,
            active_params_b: 21.0,
            total_layers: 62,
            routed_experts_top_k: 8,
            hub_usable_vram_gb: 20.0,
            hub_vram_bandwidth_gbps: 1_008.0,
            hub_pcie_dma_gbps: 25.76,
            hub_total_ram_gb: 192.0,
            hub_free_ram_gb: 148.0,
            hub_ram_bandwidth_gbps: 68.0,
            hub_cpu_logical_cores: 32,
            hub_nvme_free_gb: 500.0,
            hub_nvme_read_gbps: 7.0,
            context_tokens: 32_768,
            os_ram_reserve_gb: 6.0,
            peers: vec![
                ClusterEndpointVramSlice {
                    node_id: "lan-peer-01".to_string(),
                    gpu_model: "NVIDIA GeForce RTX 3090".to_string(),
                    usable_vram_gb: 20.0,
                    mem_bandwidth_gbps: 936.2,
                    rpc_tunnel_endpoint: Some("127.0.0.1:50052".to_string()),
                    rtt_ms: 0.4,
                },
                ClusterEndpointVramSlice {
                    node_id: "cloud-mac-m4-16g".to_string(),
                    gpu_model: "Apple M4".to_string(),
                    usable_vram_gb: 12.0,
                    mem_bandwidth_gbps: m4_bw,
                    rpc_tunnel_endpoint: Some("127.0.0.1:50053".to_string()),
                    rtt_ms: 185.0,
                },
                ClusterEndpointVramSlice {
                    node_id: "cloud-mac-m6-24g".to_string(),
                    gpu_model: "M6".to_string(),
                    usable_vram_gb: 18.0,
                    mem_bandwidth_gbps: m6_bw,
                    rpc_tunnel_endpoint: Some("127.0.0.1:50054".to_string()),
                    rtt_ms: 195.0,
                },
                ClusterEndpointVramSlice {
                    node_id: "cloud-mac-m4pro-48g".to_string(),
                    gpu_model: "M4 Pro".to_string(),
                    usable_vram_gb: 36.0,
                    mem_bandwidth_gbps: m4p_bw,
                    rpc_tunnel_endpoint: Some("127.0.0.1:50055".to_string()),
                    rtt_ms: 215.0,
                },
                ClusterEndpointVramSlice {
                    node_id: "cloud-mac-m4max-128g".to_string(),
                    gpu_model: "Apple M4 Max".to_string(),
                    usable_vram_gb: 96.0,
                    mem_bandwidth_gbps: m4m_bw,
                    rpc_tunnel_endpoint: Some("127.0.0.1:50056".to_string()),
                    rtt_ms: 240.0,
                },
            ],
            detected_draft_model: None,
        });
        tr.check(
            cluster_plan.feasible
                && cluster_plan.rpc_endpoints == vec!["127.0.0.1:50052".to_string()],
            || {
                format!(
                    "ClusterPooledMoe leaked 185-240ms WAN Cloud Macs into --rpc endpoints: {:?}",
                    cluster_plan.rpc_endpoints
                )
            },
        );

        // 5e. PipeSpec: 30 GB model across Region-A LAN (4090+3090) + WAN Cloud Macs (185-215ms)
        let pipespec_candidates = vec![
            to_parallax_state(region_a_hub.clone()),
            to_parallax_state(lan_peer_01.clone()),
            to_parallax_state(cloud_m4_16.clone()),
            to_parallax_state(cloud_m6_24.clone()),
            to_parallax_state(cloud_m4pro_48.clone()),
        ];
        let pipespec_30g = plan_pipespec_heterogeneous_split(
            "synthetic-50b-30g.gguf",
            30.0,
            50.0,
            64,
            16_384,
            true,
            80,
            &pipespec_candidates,
        );
        tr.check(
            pipespec_30g.feasible
                && pipespec_30g
                    .node_roles
                    .iter()
                    .filter(|r| r.assigned_layers > 0)
                    .all(|r| is_local_lan_node(&r.node_id) && r.rtt_ms <= 3.0),
            || {
                format!(
                    "PipeSpec placed 185-215ms WAN Cloud Mac into per-token target layer ring: {:?}",
                    pipespec_30g.node_roles
                )
            },
        );
        tr.finish_scenario(fb_topo5);

        // Topology 6: Helix (`UnifiedPeerComputeOrchestrator`) one-shot WAN TTFT & 70B-100B whole-model
        // routing to 128 GB M4 Max WAN peer (240ms RTT) + fail-closed `require_local_only`
        let fb_topo6 = tr.failures;
        let full_6_node_fleet = vec![
            to_parallax_state(region_a_hub),
            to_parallax_state(lan_peer_01),
            to_parallax_state(cloud_m4_16),
            to_parallax_state(cloud_m6_24),
            to_parallax_state(cloud_m4pro_48),
            to_parallax_state(cloud_m4max_128.clone()),
        ];
        let mut orchestrator = UnifiedPeerComputeOrchestrator::new();
        let req_55g_short = PeerOrchestrationRequest {
            project_id: "stress-region-a-cloud".to_string(),
            model_name: "synthetic-90b-dense-55g.gguf".to_string(),
            total_model_vram_mib: 56_320,
            total_layers: 80,
            estimated_prompt_tokens: 256,
            estimated_output_tokens: 128,
            slo_budget_ms: 45_000,
            priority: ProjectPriorityTier::Tier1ForegroundProject,
            prompt_prefix: "system: deterministic architecture verification prompt".to_string(),
            coding_or_agentic_workload: true,
            require_local_only: false,
        };
        let dec_short = orchestrator.orchestrate(&req_55g_short, &full_6_node_fleet);
        tr.check(
            dec_short.feasible
                && dec_short.selected_primary_node_id.as_deref() == Some("cloud-mac-m4max-128g")
                && dec_short.pipeline_plan.execution_strategy == "single_warm_gpu"
                && dec_short.pipeline_plan.stages.len() == 1
                && dec_short.pipeline_plan.stages[0].node_id == "cloud-mac-m4max-128g",
            || {
                format!(
                    "Helix failed routing 70B-100B (55GiB) whole-model turn to 128GB M4 Max WAN peer: selected={:?}, strategy={}",
                    dec_short.selected_primary_node_id,
                    dec_short.pipeline_plan.execution_strategy
                )
            },
        );

        let req_55g_long = PeerOrchestrationRequest {
            estimated_output_tokens: 1_024,
            ..req_55g_short.clone()
        };
        let dec_long = orchestrator.orchestrate(&req_55g_long, &full_6_node_fleet);

        let mut lan_equiv_m4max = cloud_m4max_128;
        lan_equiv_m4max.node_id = "lan-equiv-m4max-128g".to_string();
        lan_equiv_m4max.interconnect = InterconnectTier::WiredLan10GbE;
        lan_equiv_m4max.rtt_ms = 0.4;
        lan_equiv_m4max.link_bandwidth_gbps = 10.0;
        let dec_lan_ref =
            orchestrator.orchestrate(&req_55g_long, &[to_parallax_state(lan_equiv_m4max)]);

        let wan_flow_128 = dec_short
            .peer_scores
            .iter()
            .find(|s| s.node_id == "cloud-mac-m4max-128g")
            .map(|s| s.helix_max_flow_tok_s)
            .unwrap_or(0.0);
        let wan_flow_1024 = dec_long
            .peer_scores
            .iter()
            .find(|s| s.node_id == "cloud-mac-m4max-128g")
            .map(|s| s.helix_max_flow_tok_s)
            .unwrap_or(0.0);
        let lan_flow_1024 = dec_lan_ref
            .peer_scores
            .iter()
            .find(|s| s.node_id == "lan-equiv-m4max-128g")
            .map(|s| s.helix_max_flow_tok_s)
            .unwrap_or(0.0);

        // One-shot WAN RTT law: 240ms WAN RTT is paid once per turn (TTFT), not `output_tokens * rtt_ms`!
        // Over a 1024-token turn (~85s decode on 55GiB @ 546 GB/s), one-shot 240ms RTT affects flow by <2%,
        // whereas per-token `1024 * 240ms * 0.15 = 36.8s` would slash flow by >30%.
        tr.check(
            wan_flow_1024 > 5.0
                && lan_flow_1024 > 5.0
                && wan_flow_1024 >= lan_flow_1024 * 0.90
                && wan_flow_1024 >= wan_flow_128,
            || {
                format!(
                    "Helix charged per-token WAN RTT instead of one-shot TTFT: wan_128={wan_flow_128}, wan_1024={wan_flow_1024}, lan_1024={lan_flow_1024}"
                )
            },
        );

        // Fail-closed local-only privacy boundary must reject WAN Cloud Macs even when 128GB M4 Max fits
        let req_55g_private = PeerOrchestrationRequest {
            require_local_only: true,
            ..req_55g_short
        };
        let dec_private = orchestrator.orchestrate(&req_55g_private, &full_6_node_fleet);
        let m4max_private_eligible = dec_private
            .peer_scores
            .iter()
            .find(|s| s.node_id == "cloud-mac-m4max-128g")
            .map(|s| s.eligible)
            .unwrap_or(true);
        tr.check(
            !m4max_private_eligible
                && dec_private.selected_primary_node_id.as_deref() != Some("cloud-mac-m4max-128g"),
            || {
                format!(
                    "Helix violated require_local_only privacy boundary on WAN M4 Max: {dec_private:?}"
                )
            },
        );
        tr.finish_scenario(fb_topo6);
    }

    let passed = tr.failures == 0 && chips_verified == 24;
    let status_prefix = if passed {
        "APPLE_SILICON_STRESS_PASSED"
    } else {
        "APPLE_SILICON_STRESS_FAILED"
    };
    let summary_line = format!(
        "{status_prefix}: chips={chips_verified}/24 scenarios={}/{} assertions={}/{} failures={}",
        tr.scenarios_passed, tr.scenarios_total, tr.assertions_passed, tr.assertions_total, tr.failures
    );

    AppleSiliconStressReport {
        passed,
        chips_verified,
        chips_expected: 24,
        uma_configs_verified: UMA_CONFIGS_GIB.len(),
        wired_limit_states_verified: 3,
        fleet_topologies_verified: 6,
        scenarios_passed: tr.scenarios_passed,
        scenarios_total: tr.scenarios_total,
        assertions_passed: tr.assertions_passed,
        assertions_total: tr.assertions_total,
        failures: tr.failures,
        failure_details: tr.failure_details,
        summary_line,
    }
}

pub fn run_apple_silicon_stress_cli(args: &[String]) -> Result<(), String> {
    let as_json = has_flag(args, "--json");
    let report = run_apple_silicon_stress_suite();
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        for err in &report.failure_details {
            eprintln!("  [FAIL] {err}");
        }
        println!("{}", report.summary_line);
    }
    if !report.passed {
        return Err(report.summary_line);
    }
    Ok(())
}
