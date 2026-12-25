//! Unit tests for Strata clean-room planner, Thinking Guard 220-scenario stress suite, and agent connect.

use super::*;

    #[test]
    fn v320_strata_cleanroom_thinking_guard_220_stress_and_tiered_moe_and_connect() {
        // 1. 220-scenario Zero-Empty Thinking Guard stress suite
        let stress = run_thinking_guard_stress_suite(220);
        assert!(stress.passed, "Thinking guard 220-stress failed: {stress:?}");
        assert_eq!(stress.scenarios_executed, 220);
        assert_eq!(stress.zero_empty_responses, 220);
        assert_eq!(stress.empty_response_failures, 0);
        assert!(stress.swallowed_responses_rescued >= 180);

        // Verify multibyte UTF-8 (Chinese + emoji) thinking tags never panic on slice boundaries
        let utf8_res = sanitize_thinking_response("<think>正在计算 6×7 🚀\nFinal answer: 答案是 42 ✅</think>\n ", None, Some("stop"), true);
        assert!(utf8_res.content.contains("42"));
        assert!(utf8_res.rescued_from_reasoning);

        // Verify Anthropic thinking budget & OpenAI reasoning_effort headroom guard
        let mut anth_req = json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 512,
            "thinking": { "type": "enabled", "budget_tokens": 2048 }
        });
        assert_eq!(normalize_reasoning_request_budget(&mut anth_req), Some("medium"));
        assert!(anth_req["max_tokens"].as_u64().unwrap() >= 2560);

        let mut no_think = json!({ "model": "qwen4-35b-a3b", "reasoning_effort": "none" });
        assert_eq!(normalize_reasoning_request_budget(&mut no_think), Some("none"));
        assert_eq!(no_think["chat_template_kwargs"]["enable_thinking"], json!(false));

        // 2. Tiered Parallel Hot-Expert MoE + Smart Lossless MTP/DFlash2 Selector
        let rtx5070 = plan_tiered_moe_parallel_and_drafting(
            "Qwen4-35B-A3B",
            20.5,
            "NVIDIA GeForce RTX 5070",
            11_200,
            65_536,
            672.0,
            true,
            None,
        );
        assert!(rtx5070.parallel_cpu_gpu_overlap);
        assert_eq!(rtx5070.drafting_mode, DraftingStackMode::DFlash2Nvidia);
        assert_eq!(rtx5070.recommended_engine_route, "strata_main_parallel_hot_expert_engine");
        assert!(rtx5070.hot_expert_vram_mib > 8_000 && rtx5070.ram_cold_expert_mib > 8_000);
        assert_eq!(rtx5070.nvme_spill_mib, 0);

        // Narrow-bus RTX 4060 Ti & Apple M5 Max auto-select lossless MTP!
        let rtx4060ti = plan_tiered_moe_parallel_and_drafting(
            "Qwen4-35B-A3B",
            20.5,
            "NVIDIA GeForce RTX 4060 Ti",
            14_500,
            65_536,
            288.0,
            false,
            None,
        );
        assert_eq!(rtx4060ti.drafting_mode, DraftingStackMode::MtpNative);

        let m5max = plan_tiered_moe_parallel_and_drafting(
            "Qwen4-35B-A3B",
            20.5,
            "Apple M5 Max",
            96_000,
            128_000,
            819.0,
            true,
            None,
        );
        assert_eq!(m5max.drafting_mode, DraftingStackMode::MtpNative);
        assert_eq!(m5max.target_vendor, "apple_silicon");
        assert!(m5max.unified_main_engine);
        assert_eq!(m5max.context_tokens, 131_072);
        assert_eq!(m5max.supported_k_quant_builds.len(), 7);
        assert_eq!(m5max.mtp_draft_steps, 3);
        assert!(m5max.amd_draft_consistency_warning.is_none());
        assert!(!m5max.parallel_cpu_gpu_overlap); // fits 100% in unified memory!

        // Strata v0.2.33: AMD Radeon AI PRO R9700 (RDNA 4) + RX 7900 XT + Strix Halo + RX 6700 XT
        let r9700 = plan_tiered_moe_parallel_and_drafting_v2(
            "Qwen4-35B-A3B",
            20.5,
            "AMD Radeon AI PRO R9700",
            30_000,
            65_536,
            640.0,
            true,
            None,
            16_384,
            Some("GSQ-RCO-Q4_K_S"),
            None,
        );
        assert_eq!(r9700.target_vendor, "amd");
        assert_eq!(r9700.drafting_mode, DraftingStackMode::DFlash2Nvidia);
        assert_eq!(r9700.dflash2_draft_window_tokens, Some(16));
        assert_eq!(r9700.mtp_draft_steps, 4);
        assert!(r9700.bf16_word_table);
        assert!(r9700.supports_multimodal_vision);
        assert!(r9700.recommended_cli_flags.iter().any(|f| f == "--dflash2-window 16"));
        assert!(r9700.amd_draft_consistency_warning.is_some());

        let r9700_ultra = plan_tiered_moe_parallel_and_drafting_v2(
            "Qwen4-35B-A3B",
            20.5,
            "AMD Radeon AI PRO R9700 Ultra",
            30_000,
            65_536,
            640.0,
            false,
            None,
            16_384,
            Some("GSQ-RCO-IQ3_S"),
            None,
        );
        assert_eq!(r9700_ultra.drafting_mode, DraftingStackMode::MtpNative);
        assert_eq!(r9700_ultra.mtp_draft_steps, 4);
        assert!(r9700_ultra.recommended_cli_flags.iter().any(|f| f == "--mtp-steps 4"));
        assert!(r9700_ultra
            .amd_draft_consistency_warning
            .as_deref()
            .unwrap_or("")
            .contains("R9700 Ultra"));

        let rx6700_rdna2 = plan_tiered_moe_parallel_and_drafting_v2(
            "Qwen4-35B-A3B",
            17.0,
            "AMD Radeon RX 6700 XT",
            11_200,
            49_152,
            384.0,
            true,
            None,
            4_096,
            Some("GSQ-RCO-IQ3_S"),
            None,
        );
        assert_eq!(rx6700_rdna2.drafting_mode, DraftingStackMode::DFlash2Nvidia);
        assert_eq!(rx6700_rdna2.dflash2_draft_window_tokens, Some(12));
        assert_eq!(rx6700_rdna2.mtp_draft_steps, 3);
        assert!(rx6700_rdna2.amd_draft_consistency_warning.is_none());

        // Strata v0.2.32: Intel Arc Pro B70 unlocks unified main engine + DFlash2 + multimodal vision
        let arc_b70 = plan_tiered_moe_parallel_and_drafting_v2(
            "Qwen4-35B-A3B",
            19.5,
            "Intel Arc Pro B70",
            30_000,
            65_536,
            456.0,
            true,
            None,
            131_072,
            Some("Q3_K_XL"),
            None,
        );
        assert_eq!(arc_b70.target_vendor, "intel_arc");
        assert!(arc_b70.unified_main_engine);
        assert!(arc_b70.supports_multimodal_vision);
        assert_eq!(arc_b70.drafting_mode, DraftingStackMode::DFlash2Nvidia);
        assert_eq!(arc_b70.drafting_cli_flag, "dflash2");
        assert!(!arc_b70.bf16_word_table);

        // Strata v0.2.32: NVIDIA Q4_K_S auto-enables BF16 full-precision word table (-5.3% KL),
        // while Q3_K_XXS keeps BF16 word table off by default.
        let nv_q4ks = plan_tiered_moe_parallel_and_drafting_v2(
            "Qwen4-35B-A3B",
            21.0,
            "NVIDIA GeForce RTX 4090",
            22_000,
            65_536,
            1008.0,
            true,
            None,
            131_072,
            Some("Q4_K_S"),
            None,
        );
        assert!(nv_q4ks.bf16_word_table);
        assert!((nv_q4ks.bf16_kl_reduction_est_pct - 5.3).abs() < 0.01);
        assert!(nv_q4ks.recommended_cli_flags.iter().any(|f| f == "--word-table-bf16"));

        let nv_q3xxs = plan_tiered_moe_parallel_and_drafting_v2(
            "Qwen4-35B-A3B",
            16.5,
            "NVIDIA GeForce RTX 3090",
            22_000,
            65_536,
            936.2,
            true,
            None,
            131_072,
            Some("Q3_K_XXS"),
            None,
        );
        assert!(!nv_q3xxs.bf16_word_table);
        assert!((nv_q3xxs.bf16_kl_reduction_est_pct - 0.0).abs() < 0.01);

        // Strata v0.2.34: OS-aware AMD --kv-grow, Strix Point 890M (gfx1150) hip-strixpoint + STRATA_PP890_MOE,
        // restored Loop (2 steps) on AMD .strata tiers, --batch 4 multi-chat, and Windows 1,280 MiB headroom.
        let r9700_win = plan_tiered_moe_parallel_and_drafting_v3(
            "Qwen4-35B-A3B.strata",
            20.5,
            "AMD Radeon AI PRO R9700",
            30_000,
            65_536,
            640.0,
            true,
            None,
            131_072,
            Some("Q4_K_S"),
            None,
            "windows",
        );
        assert_eq!(r9700_win.strata_engine_version, "v0.2.36");
        assert_eq!(r9700_win.elastic_max_context_tokens, 1_048_576);
        assert!(r9700_win.recommended_cli_flags.iter().any(|f| f == "--vision-mode auto"));
        assert!(r9700_win.kv_grow_enabled);
        assert!(r9700_win.loop_2_steps_enabled);
        assert_eq!(r9700_win.windows_display_headroom_mib, Some(1_280));
        assert!(r9700_win.recommended_cli_flags.iter().any(|f| f == "--kv-grow"));
        assert!(r9700_win.recommended_cli_flags.iter().any(|f| f == "--batch 4"));
        assert!(r9700_win.recommended_cli_flags.iter().any(|f| f == "--loop 2"));
        assert!(r9700_win.rationale.contains("WMMA"));

        let rx7900_lin = plan_tiered_moe_parallel_and_drafting_v3(
            "Qwen4-35B-A3B.strata",
            20.5,
            "AMD Radeon RX 7900 XT",
            19_000,
            65_536,
            800.0,
            true,
            None,
            131_072,
            Some("Q4_K_S"),
            None,
            "linux",
        );
        assert!(!rx7900_lin.kv_grow_enabled);
        assert!(rx7900_lin.loop_2_steps_enabled);
        assert_eq!(rx7900_lin.windows_display_headroom_mib, None);
        assert!(!rx7900_lin.recommended_cli_flags.iter().any(|f| f == "--kv-grow"));
        assert!(rx7900_lin.kv_grow_rationale.contains("5/30"));
        assert!(rx7900_lin.rationale.contains("+17-29%"));

        let strix_890m = plan_tiered_moe_parallel_and_drafting_v3(
            "Qwen4-35B-A3B.strata",
            17.0,
            "AMD Radeon 890M (gfx1150)",
            24_576,
            65_536,
            120.0,
            true,
            None,
            131_072,
            Some("Q3_K_XL"),
            None,
            "windows",
        );
        assert_eq!(strix_890m.target_vendor, "amd");
        assert_eq!(strix_890m.recommended_engine_route, "strata_main_hip_strixpoint_engine");
        assert!(strix_890m.kv_grow_enabled);
        assert!(strix_890m.loop_2_steps_enabled);
        assert_eq!(strix_890m.recommended_env_vars.get("STRATA_PP890_MOE").map(String::as_str), Some("1"));
        assert!(!strix_890m.recommended_env_vars.contains_key("STRATA_QWEN4_ON_MAIN"));
        assert!(strix_890m.recommended_cli_flags.iter().any(|f| f == "--kv-grow"));
        assert!(strix_890m.rationale.contains("hip-strixpoint"));

        // Strata v0.2.36: 4-tier NemoChonk-95B planning across RTX 4090 (DMTP-5, 512K max),
        // RTX 3070 8 GB (< 40% expert coverage -> auto-disable drafting plain 128K zero-SSD + CPU vision),
        // Intel Arc Pro B70 32 GB (Fast Partial-MTP + 1M elastic context), and Apple M5 Max (Metal vision guard).
        let nc_4090 = plan_tiered_moe_parallel_and_drafting_v3(
            "NemoChonk-Nano-95B-A7B-Compact.strata",
            35.53,
            "NVIDIA GeForce RTX 4090",
            22_500,
            131_072,
            1_008.0,
            true,
            None,
            524_288,
            None,
            None,
            "windows",
        );
        assert_eq!(nc_4090.strata_engine_version, "v0.2.36");
        assert_eq!(nc_4090.drafting_mode, DraftingStackMode::Dmtp5Full512);
        assert_eq!(nc_4090.drafting_cli_flag, "dmtp-5");
        assert_eq!(nc_4090.mtp_draft_steps, 5);
        assert_eq!(nc_4090.elastic_max_context_tokens, 524_288);
        assert_eq!(nc_4090.context_tokens, 524_288);
        assert!(nc_4090.pageable_ram_overflow_enabled);
        assert!(nc_4090.async_expert_promotion);
        assert_eq!(nc_4090.vision_mode, "auto (gpu)");

        let nc_3070_8gb = plan_tiered_moe_parallel_and_drafting_v3(
            "NemoChonk-Nano-95B-A7B-Compact.strata",
            35.53,
            "NVIDIA GeForce RTX 3070 Laptop GPU",
            7_200,
            65_536,
            448.0,
            true,
            None,
            131_072,
            None,
            None,
            "windows",
        );
        assert!(nc_3070_8gb.gpu_expert_coverage_ratio < 0.40);
        assert!(nc_3070_8gb.low_coverage_drafting_disabled);
        assert_eq!(nc_3070_8gb.drafting_mode, DraftingStackMode::PlainAutoLowCoverage);
        assert_eq!(nc_3070_8gb.drafting_cli_flag, "none");
        assert_eq!(nc_3070_8gb.elastic_max_context_tokens, 131_072);
        assert_eq!(nc_3070_8gb.nvme_spill_mib, 0);
        assert_eq!(nc_3070_8gb.vision_mode, "auto (cpu_0mib_vram)");

        let nc_b70_1m = plan_tiered_moe_parallel_and_drafting_v3(
            "NemoChonk-Nano-95B-A7B-Compact.strata",
            35.53,
            "Intel Arc Pro B70",
            30_500,
            131_072,
            608.0,
            true,
            None,
            1_048_576,
            None,
            None,
            "linux",
        );
        assert_eq!(nc_b70_1m.drafting_mode, DraftingStackMode::FastPartialMtp);
        assert_eq!(nc_b70_1m.elastic_max_context_tokens, 1_048_576);
        assert_eq!(nc_b70_1m.context_tokens, 1_048_576);

        let nc_mac = plan_tiered_moe_parallel_and_drafting_v3(
            "NemoChonk-Nano-95B-A7B-Ultra.strata",
            47.22,
            "Apple M5 Max",
            96_000,
            131_072,
            546.0,
            true,
            None,
            1_048_576,
            None,
            None,
            "macos",
        );
        assert!(!nc_mac.supports_multimodal_vision);
        assert_eq!(nc_mac.vision_mode, "unsupported_metal");
        assert_eq!(nc_mac.mtp_draft_steps, 2);

        // Speculative Speed & Parity Micro-Gate (Auto-Disable Negative Drafters) unit proof:
        let v_arc_neg = evaluate_speculative_ab_micro_gate(
            "Intel Arc Pro B60",
            "linux",
            Some(13_525),
            "model-35b-a3b.gguf",
            "draft-dflash2:dflash2.gguf",
            4.62,
            3.77,
            "[{\"invariant\":\"head<=tail\"}]",
            "[{\"invariant\":\"head<=tail\"}]",
            Some(22),
            Some(96),
            DEFAULT_SPEC_MICRO_GATE_MIN_SPEEDUP,
            1_797_800_000,
        );
        assert!(!v_arc_neg.admitted);
        assert!(v_arc_neg
            .disable_reason
            .as_deref()
            .unwrap_or_default()
            .contains("negative_or_subthreshold_speedup"));

        let v_drift = evaluate_speculative_ab_micro_gate(
            "NVIDIA GeForce RTX 4090",
            "windows",
            Some(13_525),
            "model-35b-a3b.gguf",
            "draft-dflash2:broken.gguf",
            60.0,
            110.0,
            "[{\"invariant\":\"head<=tail\"}]",
            "[{\"invariant\":\"CORRUPTED\"}]",
            Some(80),
            Some(96),
            DEFAULT_SPEC_MICRO_GATE_MIN_SPEEDUP,
            1_797_800_001,
        );
        assert!(!v_drift.admitted);
        assert_eq!(
            v_drift.disable_reason.as_deref(),
            Some("greedy_token_drift_detected_vs_plain_reference")
        );

        let v_good = evaluate_speculative_ab_micro_gate(
            "NVIDIA GeForce RTX 4090",
            "windows",
            Some(13_525),
            "model-35b-a3b.gguf",
            "draft-mtp:mtp-sidecar.gguf",
            83.9,
            125.4,
            "[{\"invariant\":\"head<=tail\"}]",
            "[{\"invariant\":\"head<=tail\"}]",
            Some(74),
            Some(96),
            DEFAULT_SPEC_MICRO_GATE_MIN_SPEEDUP,
            1_797_800_002,
        );
        assert!(v_good.admitted);
        assert_eq!(v_good.disable_reason, None);

        let mut ledger = SpeculativeCalibrationLedger::default();
        ledger.record(v_arc_neg.clone());
        ledger.record(v_good.clone());
        let tmp_ledger = std::env::temp_dir().join(format!(
            "rustmesh_spec_ledger_test_{}.json",
            std::process::id()
        ));
        ledger
            .save_atomic_to_path(&tmp_ledger)
            .expect("save atomic spec ledger");
        let reloaded = SpeculativeCalibrationLedger::load_from_path(&tmp_ledger);
        let _ = std::fs::remove_file(&tmp_ledger);
        assert!(reloaded
            .lookup_disabled_reason(&v_arc_neg.calibration_key)
            .is_some());
        assert!(reloaded
            .lookup_disabled_reason(&v_good.calibration_key)
            .is_none());

        let single_low = evaluate_single_probe_speculative_health(
            "Intel Arc Pro B60",
            "linux",
            Some(13_525),
            "model-35b-a3b.gguf",
            "draft-dflash2",
            3.77,
            22,
            96,
            1_797_800_003,
        )
        .expect("verdict for >= 8 offered tokens");
        assert!(!single_low.admitted);

        // 5. Schmitt-trigger thermal hysteresis latch: once tripped (>= 74C), stays strictly locked
        //    at every intermediate temperature (73C, 70C, 65C) until cooling <= 64C!
        let mut patrol = SystemOwnerPatrolEngine::new();
        assert!(!patrol.update_thermal_hysteresis_latch("hub-4090", 68, 74, 64, 100));
        assert!(patrol.update_thermal_hysteresis_latch("hub-4090", 74, 74, 64, 105));
        assert!(patrol.is_node_thermally_latched("hub-4090"));
        assert!(patrol.update_thermal_hysteresis_latch("hub-4090", 73, 74, 64, 110));
        assert!(patrol.update_thermal_hysteresis_latch("hub-4090", 70, 74, 64, 115));
        assert!(patrol.update_thermal_hysteresis_latch("hub-4090", 65, 74, 64, 120));
        assert!(!patrol.update_thermal_hysteresis_latch("hub-4090", 64, 74, 64, 125));
        assert!(!patrol.is_node_thermally_latched("hub-4090"));
        assert!(!patrol.update_thermal_hysteresis_latch("hub-4090", 69, 74, 64, 130));

        // 6. Adversarial thermal loophole checks:
        //    (a) Latched warm node at 69C MUST lose to cool peer at 55C even with warm model & KV hit
        let mut latched_set = std::collections::BTreeSet::new();
        latched_set.insert("hub-4090".to_string());
        let thermal_cands = vec![
            MultiObjectiveRouteCandidate {
                node_id: "hub-4090".into(),
                base_url: "http://127.0.0.1:1234/v1".into(),
                holds_model_warm: true,
                prefix_hit_ratio: 0.90,
                active_in_flight_requests: 0,
                gpu_temp_c: 69,
                gpu_util_pct: 10,
                rtt_ms: 0.05,
                mem_bandwidth_gbps: 1008.0,
                fp16_tflops: 165.0,
                fp16_tensor_unlocked: false,
                observed_ewma_tok_s: 0.0,
                lyapunov_slo_deficit_ms: 0.0,
                lyapunov_pressure_score: 0.0,
                circuit_admitted: true,
            },
            MultiObjectiveRouteCandidate {
                node_id: "peer-3090".into(),
                base_url: "http://127.0.0.1:50001/v1".into(),
                holds_model_warm: false,
                prefix_hit_ratio: 0.0,
                active_in_flight_requests: 0,
                gpu_temp_c: 55,
                gpu_util_pct: 0,
                rtt_ms: 0.5,
                mem_bandwidth_gbps: 936.0,
                fp16_tflops: 71.0,
                fp16_tensor_unlocked: false,
                observed_ewma_tok_s: 0.0,
                lyapunov_slo_deficit_ms: 0.0,
                lyapunov_pressure_score: 0.0,
                circuit_admitted: true,
            },
        ];
        let verdict = select_best_kv_load_thermal_peer_with_limits(
            &thermal_cands,
            512,
            ProjectPriorityTier::Tier1ForegroundProject,
            74,
            70,
            &latched_set,
        )
        .expect("verdict");
        assert_eq!(verdict.chosen_node_id, "peer-3090");
        assert!(verdict.thermal_spill_triggered);

        //    (b) Closed-loop Lyapunov DPP shifts traffic away from silently degraded GPU-A
        //        (12 tok/s + SLO deficit) onto healthy GPU-B (85 tok/s), then heals after idle decay!
        let mut orch = UnifiedPeerComputeOrchestrator::new();
        for _ in 0..4 {
            orch.record_turn_feedback("gpu-a", 4_800.0, 1_500, 11.0, 62, 55.0, None);
            orch.record_turn_feedback("gpu-b", 620.0, 1_500, 86.0, 62, 55.0, None);
        }
        let now_t = Utc::now().timestamp().max(0) as u64;
        let (a_tok, a_slo, a_pres) = orch.peer_lyapunov_signals("gpu-a", now_t);
        let (b_tok, b_slo, b_pres) = orch.peer_lyapunov_signals("gpu-b", now_t);
        assert!(a_slo > 3_000.0 && b_slo < 1.0);
        let empty_latch = std::collections::BTreeSet::new();
        let lyap_cands = vec![
            MultiObjectiveRouteCandidate {
                node_id: "gpu-a".into(),
                base_url: "http://127.0.0.1:1234/v1".into(),
                holds_model_warm: true,
                prefix_hit_ratio: 0.50,
                active_in_flight_requests: 0,
                gpu_temp_c: 62,
                gpu_util_pct: 20,
                rtt_ms: 0.05,
                mem_bandwidth_gbps: 1_008.0,
                fp16_tflops: 165.0,
                fp16_tensor_unlocked: false,
                observed_ewma_tok_s: a_tok,
                lyapunov_slo_deficit_ms: a_slo,
                lyapunov_pressure_score: a_pres,
                circuit_admitted: true,
            },
            MultiObjectiveRouteCandidate {
                node_id: "gpu-b".into(),
                base_url: "http://127.0.0.1:50002/v1".into(),
                holds_model_warm: true,
                prefix_hit_ratio: 0.50,
                active_in_flight_requests: 0,
                gpu_temp_c: 62,
                gpu_util_pct: 20,
                rtt_ms: 0.50,
                mem_bandwidth_gbps: 936.0,
                fp16_tflops: 71.0,
                fp16_tensor_unlocked: false,
                observed_ewma_tok_s: b_tok,
                lyapunov_slo_deficit_ms: b_slo,
                lyapunov_pressure_score: b_pres,
                circuit_admitted: true,
            },
        ];
        let lyap_v = select_best_kv_load_thermal_peer_with_limits(
            &lyap_cands,
            512,
            ProjectPriorityTier::Tier1ForegroundProject,
            74,
            70,
            &empty_latch,
        )
        .expect("lyapunov verdict");
        assert_eq!(lyap_v.chosen_node_id, "gpu-b");
        assert!(lyap_v.lyapunov_dpp_applied);

        // After 6 minutes idle (4 half-lives), GPU-A's SLO deficit decays by >93% so it can recover!
        let (_a_tok_later, a_slo_later, _) = orch.peer_lyapunov_signals("gpu-a", now_t + 360);
        assert!(a_slo_later < a_slo * 0.10, "idle Lyapunov queue must decay cleanly");

        //    (b) AIMD concurrency controller scales down at 74C and REFUSES scale-up at 65C-73C!
        let mut aimd = AimdConcurrencyController::new(4, 1, 8);
        assert_eq!(aimd.observe_completion(100.0, true, 74, 8_192), 3);
        assert_eq!(aimd.observe_completion(100.0, true, 69, 8_192), 3);
        assert_eq!(aimd.observe_completion(100.0, true, 65, 8_192), 3);
        assert_eq!(aimd.observe_completion(100.0, true, 64, 8_192), 4);

        //    (b2) Multi-GPU AIMD floor scales with healthy cluster GPU count so heterogeneous
        //         fast peer (1.2s) + slow Hub (20s) turns never starve peer GPUs!
        let mut multi_aimd = AimdConcurrencyController::default();
        multi_aimd.sync_cluster_gpu_capacity(3);
        assert_eq!(multi_aimd.min_limit, 6);
        assert_eq!(multi_aimd.max_limit, 24);
        for _ in 0..8 {
            assert!(multi_aimd.observe_completion(1_200.0, true, 55, 8_192) >= 6);
            assert!(multi_aimd.observe_completion(20_000.0, true, 74, 8_192) >= 6);
        }
        multi_aimd.sync_cluster_gpu_capacity(1);
        assert_eq!(multi_aimd.min_limit, 2);
        assert_eq!(multi_aimd.max_limit, 16);

        //    (c) Solo Hub (0 peers online) hitting 75C with active local workers retires workers!
        let mut solo_patrol = SystemOwnerPatrolEngine::new();
        solo_patrol.healthy_remote_peer_count = 0;
        solo_patrol.active_local_workers = 1;
        let beliefs = solo_patrol.evaluate_patrol_cycle(
            &[EndpointPatrolObservation {
                node_id: "hub-solo".into(),
                role: "hub".into(),
                os_family: "windows".into(),
                connection_route: "local".into(),
                healthy: true,
                auth_verified: true,
                rtt_ms: 0.05,
                link_gbps: 10.0,
                quic_lost_packets: 0,
                gpu_temp_c: 75,
                usable_vram_mib: 12_000,
                total_vram_mib: 24_564,
                wddm_spill_risk: false,
                pcie_downgraded: false,
                disk_free_gb: Some(200.0),
                has_deep_inventory: true,
                last_tunnel_error: None,
            }],
            200,
        );
        assert_eq!(beliefs[0].recommended_action, "retire_idle_workers");
        assert!(solo_patrol.is_node_thermally_latched("hub-solo"));

        // 3. One-command coding agent connect recipes (Claude Code, Codex, OpenCode, Cursor)
        let recipes = build_agent_connect_recipes("http://127.0.0.1:11435", "rustmesh-auto");
        assert_eq!(recipes.len(), 4);
        assert!(recipes.iter().any(|r| r.tool_id == "claude-code" && r.env_vars["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:11435"));
        assert!(recipes.iter().any(|r| r.tool_id == "codex" && r.config_snippet.contains("http://127.0.0.1:11435/v1")));
        assert!(recipes.iter().any(|r| r.tool_id == "opencode" && r.config_snippet.contains("@ai-sdk/openai-compatible")));

        // 4. Dual-mirror Hugging Face + ModelScope verified URL allowlist
        let ms_url = resolve_model_mirror_url("unsloth/Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-UD-IQ4_XS.gguf", ModelRegistryMirror::ModelScope);
        assert_eq!(ms_url, "https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/Qwen4-35B-A3B-UD-IQ4_XS.gguf");
        assert!(is_allowed_model_pull_url(&ms_url));
        assert!(is_allowed_model_pull_url("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/a.gguf"));
        assert!(!is_allowed_model_pull_url("http://169.254.169.254/latest/meta-data"));
        assert!(!is_allowed_model_pull_url("https://huggingface.co@evil.com/x.gguf"));
    }

    #[test]
    fn apple_uma_planners_wan_rpc_guards_and_canonical_spec_calibration_keys_work() {
        // 1. Strata on Apple M6 (36 GB wired UMA vs 48 GB+ wired UMA, zero OS-reserve encroachment, AMX/NEON)
        let m6_36g = plan_tiered_moe_parallel_and_drafting_v3(
            "Model-80B-A7B.strata",
            60.0,
            "Apple M6 Pro",
            36_000,
            49_152,
            358.4,
            true,
            None,
            65_536,
            None,
            None,
            "windows", // even if called from a Windows host simulator, Apple Silicon must never get Windows display headroom!
        );
        assert_eq!(m6_36g.target_vendor, "apple_silicon");
        assert!(m6_36g.recommended_quant_tier.starts_with("Balanced"));
        assert_eq!(m6_36g.windows_display_headroom_mib, None);
        assert_eq!(m6_36g.ram_cold_expert_mib, 0);
        assert!(m6_36g.nvme_spill_mib > 0);
        assert!(m6_36g.rationale.contains("Apple AMX/NEON"));
        assert!(!m6_36g.rationale.contains("AVX-512"));
        assert!(!m6_36g.rationale.contains("pageable RAM overflow"));

        let m6_64g = plan_tiered_moe_parallel_and_drafting_v3(
            "Model-35B-A3B.strata",
            20.5,
            "Apple M6 Max",
            48_000,
            65_536,
            614.4,
            true,
            None,
            65_536,
            None,
            None,
            "macos",
        );
        assert!(m6_64g.recommended_quant_tier.starts_with("Ultra"));

        // 2. FreeToken q* on UMA when model exceeds wired UMA: 2-stage offload/magnitude, zero --load-mode none
        let ft_uma_spill = plan_freetoken_adaptive_moe(&FreeTokenAdaptiveMoeRequest {
            model_id: "Large-MoE-142GB.gguf".into(),
            total_model_gb: 142.0,
            total_params_b: 284.0,
            active_params_b: 21.0,
            routed_experts_top_k: 8,
            usable_vram_gb: 48.0,
            total_vram_gb: 64.0,
            host_total_ram_gb: 64.0,
            host_free_ram_gb: 52.0,
            nvme_free_gb: 500.0,
            pcie_dma_gbps: 546.0,
            ram_bandwidth_gbps: 546.0,
            vram_bandwidth_gbps: 546.0,
            nvme_read_gbps: 7.4,
            cpu_logical_cores: 16,
            max_context_tokens: 65_536,
            active_context_tokens: 16_384,
            unified_memory_architecture: true,
            loopback_port: 1_919,
            ..Default::default()
        });
        assert!(ft_uma_spill.feasible);
        assert_eq!(ft_uma_spill.moe_strategy, "offload");
        assert_eq!(ft_uma_spill.recommended_engine, "magnitude");
        assert_eq!(ft_uma_spill.safe_host_ram_expert_tier_gb, 0.0);
        assert!(!ft_uma_spill.native_cross_os_qstar_command.contains("--load-mode none"));

        // 3. Hardware matrix & Cluster MoE Pool UMA double-counting prevention + >15ms WAN RPC exclusion
        let uma_64_fits = recommend_models_for_hardware("Apple M6 Max", 48_000, 65_536);
        assert!(
            !uma_64_fits
                .iter()
                .any(|m| m.bundle_id == "capacity-tier-hybrid-ram-moe-280b"
                    && m.fit_tier == "freetoken_q_star_hybrid_cpu_gpu"),
            "64 GB UMA Mac must never double-count 48 GB UMA + 64 GB RAM to claim 142 GB fits in RAM!"
        );

        let uma_cluster = plan_cluster_pooled_vram_ram_moe(&ClusterPooledMoeRequest {
            model_id: "MoE-40GB.gguf".into(),
            total_model_gb: 40.0,
            total_params_b: 70.0,
            active_params_b: 8.0,
            total_layers: 64,
            routed_experts_top_k: 8,
            hub_usable_vram_gb: 48.0,
            hub_vram_bandwidth_gbps: 614.4,
            hub_pcie_dma_gbps: 25.0, // even without pcie_dma >= 120, matching VRAM/RAM BW detects UMA!
            hub_total_ram_gb: 64.0,
            hub_free_ram_gb: 52.0,
            hub_ram_bandwidth_gbps: 614.4,
            hub_cpu_logical_cores: 16,
            hub_nvme_free_gb: 400.0,
            hub_nvme_read_gbps: 7.0,
            context_tokens: 16_384,
            os_ram_reserve_gb: 4.0,
            peers: vec![ClusterEndpointVramSlice {
                node_id: "wan-peer-200ms".into(),
                gpu_model: "NVIDIA GeForce RTX 3090".into(),
                usable_vram_gb: 20.0,
                mem_bandwidth_gbps: 936.2,
                rpc_tunnel_endpoint: Some("127.0.0.1:61999".into()),
                rtt_ms: 210.0,
            }],
            detected_draft_model: None,
        });
        assert_eq!(uma_cluster.endpoint_count, 1, "210ms WAN peer must be excluded when local Hub fits");
        assert_eq!(uma_cluster.tier2_hub_ram_experts_gb, 0.0);
        assert!(!uma_cluster.native_launch_command.contains("--load-mode none"));
        assert!(!uma_cluster.native_launch_command.contains("--rpc"));

        // 4. PipeSpec filters out CPU-only / unencrypted nodes and >15ms WAN drafters
        let mk_ps = |id: &str, vendor: &str, enc: bool, rtt: f64, tier: InterconnectTier| ParallaxNodeRuntimeState {
            node: EnrolledMeshNode {
                node_id: id.into(),
                hostname: id.into(),
                os_family: "linux".into(),
                arch: "x86_64".into(),
                accelerator_vendor: vendor.into(),
                gpu_model: id.into(),
                total_vram_or_uma_mib: 24_576,
                usable_vram_mib: 20_480,
                mem_bandwidth_gbps: 900.0,
                fp16_tflops: 80.0,
                interconnect: tier,
                rtt_ms: rtt,
                link_bandwidth_gbps: 2.5,
                supports_bar1_p2p: false,
                supports_tb5_rdma_jaccl: false,
                available_engines: vec!["rpc_server".into()],
                warm_models: vec![],
                encrypted_tunnel_ready: enc,
                polite_vram_cap_pct: 85,
                last_seen_epoch_s: 1_800_000_000,
            },
            gpu_temp_c: 50,
            active_requests: 0,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        };
        let ps = plan_pipespec_heterogeneous_split(
            "Model-30B",
            30.0,
            8.0,
            64,
            16_384,
            false,
            74,
            &[
                mk_ps("wired-a", "nvidia", true, 0.3, InterconnectTier::WiredLan2_5GbE),
                mk_ps("wired-b", "nvidia", true, 0.4, InterconnectTier::WiredLan2_5GbE),
                mk_ps("cpu-box", "cpu", true, 0.2, InterconnectTier::WiredLan2_5GbE),
                mk_ps("unenc-box", "nvidia", false, 0.5, InterconnectTier::WiredLan2_5GbE),
                mk_ps("wan-edge", "nvidia", true, 180.0, InterconnectTier::WifiOrWanOverlay),
            ],
        );
        assert!(ps.feasible);
        assert!(ps.excluded_nodes.iter().any(|e| e.contains("cpu-box")));
        assert!(ps.excluded_nodes.iter().any(|e| e.contains("unenc-box")));
        assert!(!ps.node_roles.iter().any(|r| r.node_id == "wan-edge"));

        // 5. Canonical speculative calibration keys & bidirectional b0 <-> b<N> lookup
        let k_ngram_bare = build_speculative_calibration_key(
            "Apple M6 Max",
            "macos",
            Some(13_525),
            "operator-small-1.7b-q8_0.gguf",
            "ngram-mod,ngram-map-k4v",
        );
        let k_ngram_prefixed = build_speculative_calibration_key(
            "Apple M6 Max",
            "macos",
            Some(13_525),
            "cache\\models\\operator-small-1.7b-q8_0.gguf",
            "ngram:ngram-mod,ngram-map-k4v",
        );
        assert_eq!(k_ngram_bare, k_ngram_prefixed);

        let k_draft_bare = build_speculative_calibration_key(
            "Apple M6 Max",
            "macos",
            Some(13_525),
            "/var/lib/rustmesh/models/operator-small-1.7b-q8_0.gguf",
            "foo.gguf",
        );
        let k_draft_prefixed = build_speculative_calibration_key(
            "Apple M6 Max",
            "macos",
            Some(13_525),
            "operator-small-1.7b-q8_0.gguf",
            "draft:foo.gguf",
        );
        assert_eq!(k_draft_bare, k_draft_prefixed);

        let mut ledger = SpeculativeCalibrationLedger::default();
        let verdict_b13525 = evaluate_speculative_ab_micro_gate(
            "Apple M6 Max",
            "macos",
            Some(13_525),
            "cache\\models\\operator-small-1.7b-q8_0.gguf",
            "ngram:ngram-mod,ngram-map-k4v",
            92.0,
            78.0,
            "ok",
            "ok",
            Some(10),
            Some(64),
            DEFAULT_SPEC_MICRO_GATE_MIN_SPEEDUP,
            1_800_000_100,
        );
        assert!(!verdict_b13525.admitted);
        assert_eq!(verdict_b13525.model_stem, "operator_small_1_7b_q8_0_gguf");
        ledger.record(verdict_b13525);

        let query_b0 = build_speculative_calibration_key(
            "Apple M6 Max",
            "macos",
            None,
            "operator-small-1.7b-q8_0.gguf",
            "ngram-mod,ngram-map-k4v",
        );
        assert!(
            ledger.lookup_disabled_reason(&query_b0).is_some(),
            "::b0:: query must match recorded ::b13525:: disabled entry"
        );
        assert!((verify_break_even_accept_rate("Apple M6 Max", "linux", "dflash2") - 0.36).abs() < 0.001);
        assert!((verify_break_even_accept_rate("NVIDIA Tesla M40", "linux", "dflash2") - 0.22).abs() < 0.001);
    }

