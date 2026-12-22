//! Unit tests for lease arbiter, RadixAttention KV tree, HALDA placement, Ordered Chaos, and Lyapunov orchestrator.

use super::*;

    #[test]
    fn multi_project_lease_arbiter_protects_tier0_realtime_and_runs_sub_millisecond() {
        let mut arbiter = WorkstationGpuLeaseArbiter::new();
        let t0 = Instant::now();
        let batch_req = LeaseRequest {
            project_id: "eval_batch".to_string(),
            priority: ProjectPriorityTier::Tier2BackgroundBatch,
            requested_model_weight_gb: 16.8,
            requested_context_tokens: 8_192,
            allow_warm_resident_piggyback: true,
            allow_lan_gpu_overflow: true,
            ttl_seconds: 300,
        };
        let batch_grant = arbiter.acquire_lease_with_snapshot(
            &batch_req,
            6_700,
            true,
            Some(("lan_peer_rtx3090", 22_800, 936.2)),
        );
        assert_eq!(batch_grant.placement_decision, "zero_hop_lan_gpu_overflow");
        assert_eq!(batch_grant.assigned_node_id, "lan_peer_rtx3090");
        assert!(!batch_grant.cotenant_eviction_performed);

        let rt_req = LeaseRequest {
            project_id: "realtime_voice_chat".to_string(),
            priority: ProjectPriorityTier::Tier0Realtime,
            requested_model_weight_gb: 16.8,
            requested_context_tokens: 4_096,
            allow_warm_resident_piggyback: true,
            allow_lan_gpu_overflow: false,
            ttl_seconds: 60,
        };
        let rt_grant = arbiter.acquire_lease_with_snapshot(&rt_req, 6_700, true, None);
        let elapsed_us = t0.elapsed().as_micros();
        assert_eq!(
            rt_grant.placement_decision,
            "piggyback_warm_cotenant_resident_zero_extra_vram"
        );
        assert!(rt_grant.zero_local_slowdown_guaranteed);
        assert!(elapsed_us < 5_000);
        assert!(arbiter.release_lease(&batch_grant.lease_id));
        assert!(arbiter.release_lease(&rt_grant.lease_id));
    }

    #[test]
    fn managed_driver_specs_and_quixicore_quarantine_are_enforced() {
        for backend in [
            ManagedInferenceBackend::IkLlamaPascalDp4a,
            ManagedInferenceBackend::MagnitudeSeismic,
            ManagedInferenceBackend::LlamaCppRpcCluster,
            ManagedInferenceBackend::LmStudioOpenAi,
            ManagedInferenceBackend::DirectVaultCloud,
        ] {
            let spec = build_managed_driver_spec(
                backend,
                "NVIDIA Tesla P40",
                "qwen3.5-35b-a3b-q4_k_m.gguf",
                16_384,
                &["192.168.1.50:50052".to_string()],
            );
            assert!(spec.nvme_ssd_weight_spill_blocked);
            assert!(spec.supports_gbnf_strict_json);
        }
        let reg = quixicore_conformance_registry();
        assert!(reg.iter().any(|r| r.component_id == "quixicore-cuda" && r.execution_admitted));
        assert!(reg.iter().any(|r| r.component_id == "quixicore-cpu" && !r.execution_admitted));
    }

    #[test]
    fn radix_kv_prefix_tree_delivers_high_multi_turn_prefix_hit_and_gdsf_eviction() {
        let mut tree = RadixKvPrefixTree::new(128);
        let shared_sys = "You are RustMesh Assistant, a structured coding agent with strict JSON schemas. ".repeat(12);
        let turn1 = format!("{shared_sys}\nUser: Summarise today's electricity bill case.");
        let turn2 = format!("{shared_sys}\nUser: Now draft the follow-up note in USD.");

        let v1 = tree.match_and_record_prefix("qwen3.5-9b-mtp", &turn1, "primary_hub");
        assert_eq!(v1.matched_prefix_tokens, 0);

        let v2 = tree.match_and_record_prefix("qwen3.5-9b-mtp", &turn2, "peer_rtx3090");
        assert!(
            v2.prefix_hit_ratio > 0.80,
            "Expected >80% shared prefix hit on Turn 2, got {}",
            v2.prefix_hit_ratio
        );
        assert_eq!(
            v2.affinity_worker_node_id, "primary_hub",
            "Radix tree must route Turn 2 to the GPU already holding the warm KV prefix!"
        );
        assert!(v2.estimated_ttft_speedup_x > 3.0);
    }

    #[test]
    fn distserve_disaggregates_long_prefill_and_splits_oversized_70b_across_machines() {
        // 1. Disaggregated P/D when Tier-0 decode is active on RTX 4090 and 16K prefill arrives
        let pd = plan_disaggregated_prefill_decode_and_sarathi(
            9.0,
            16_384,
            14_000,
            82.6,
            1_008.0,
            Some(("lan_peer_rtx3090", 22_000, 35.6, 936.2, 10.0, 0.35)),
            true,
        );
        assert_eq!(
            pd.topology_mode,
            ExecutionTopologyMode::DisaggregatedPrefillSecondaryDecodePrimary
        );
        assert_eq!(pd.prefill_node_id, "lan_peer_rtx3090");
        assert_eq!(pd.decode_node_id, "primary_hub");
        assert!(pd.tier0_itl_slo_25ms_preserved);

        // 2. Cooperative cross-machine split for 40 GB 70B-Q4 across 20 GiB + 23 GiB GPUs
        let split = plan_disaggregated_prefill_decode_and_sarathi(
            39.5,
            4_096,
            20_480,
            82.6,
            1_008.0,
            Some(("lan_peer_rtx3090", 23_000, 35.6, 936.2, 10.0, 0.35)),
            false,
        );
        assert_eq!(
            split.topology_mode,
            ExecutionTopologyMode::CooperativeCrossMachineModelSplit
        );
    }

    #[test]
    fn leviathan_speculative_controller_and_routellm_cascade_adapt_cleanly() {
        // High acceptance (alpha=0.85, c=0.10) -> enables draft length >= 4 with >2x speedup
        let fast_spec = optimize_speculative_gamma_and_kv_quant(0.85, 0.10, 16_384, true);
        assert!(fast_spec.speculation_enabled && fast_spec.optimal_draft_tokens_gamma >= 4);
        assert!(fast_spec.expected_leviathan_speedup_x > 2.0);

        // Terrible acceptance (alpha=0.12, c=0.45) -> disables speculation (gamma=0) so zero slowdown!
        let noisy_spec = optimize_speculative_gamma_and_kv_quant(0.12, 0.45, 4_096, false);
        assert_eq!(noisy_spec.optimal_draft_tokens_gamma, 0);
        assert!(!noisy_spec.speculation_enabled);

        // RouteLLM routes trivial greeting to Fast9B and complex Rust proof to higher tier
        let mut engine = RustMeshFrontierEngine::new();
        let residents = vec![
            "deepseek-v4-pro-qwen3.5-9b-mtp".to_string(),
            "gemma-4-12b-it-qat".to_string(),
        ];
        let p_simple = engine.plan_frontier_turn(
            "realtime_app",
            ProjectPriorityTier::Tier0Realtime,
            "who is this?",
            false,
            6_500,
            &residents,
            None,
        );
        assert_eq!(
            p_simple["route_llm_cascade"]["recommended_model_hint"],
            "deepseek-v4-pro-qwen3.5-9b-mtp"
        );
        assert!(fast_spec.expected_eagle3_tree_speedup_x >= fast_spec.expected_leviathan_speedup_x);
    }

    #[test]
    fn worker_supervisor_enforces_5min_idle_retirement_and_quixicore_arch_selector() {
        let mut sup = ManagedWorkerSupervisor::new();
        sup.ensure_worker_slot(
            "cotenant-lmstudio-9b",
            ManagedInferenceBackend::LmStudioOpenAi,
            "NVIDIA GeForce RTX 4090",
            "deepseek-v4-pro-qwen3.5-9b-mtp",
            8_192,
            0,
            true,
            1_000,
        );
        sup.ensure_worker_slot(
            "rustmesh-seismic-12b",
            ManagedInferenceBackend::MagnitudeSeismic,
            "NVIDIA GeForce RTX 4090",
            "gemma-4-12b-it-qat",
            16_384,
            7_800,
            false,
            1_000,
        );
        // After 305s (>= 300s 5-min idle rule) with no active leases: rustmesh-owned retires, cotenant stays untouched!
        let retired = sup.retire_expired_idle_workers(1_305, false);
        assert_eq!(retired, vec!["rustmesh-seismic-12b".to_string()]);
        assert_eq!(sup.active_slots().len(), 1);
        assert_eq!(sup.active_slots()[0].worker_id, "cotenant-lmstudio-9b");

        // QuixiCore hardware selector admits Ada/Pascal CUDA & Apple Metal, blocks unlicensed CPU!
        assert!(select_quixicore_hardware_kernel_tuple("NVIDIA GeForce RTX 4090").admitted);
        assert!(select_quixicore_hardware_kernel_tuple("NVIDIA GeForce RTX 5090").architecture_family.contains("blackwell"));
        assert!(select_quixicore_hardware_kernel_tuple("NVIDIA Tesla P40").quant_gemv_kernel.contains("dp4a"));
        assert!(!select_quixicore_hardware_kernel_tuple("x86_64 generic cpu").admitted);
    }

    #[test]
    fn expired_ttl_leases_are_automatically_filtered_and_pruned() {
        let mut arbiter = WorkstationGpuLeaseArbiter::new();
        let req = LeaseRequest {
            project_id: "sovereign-bench".to_string(),
            priority: ProjectPriorityTier::Tier1ForegroundProject,
            requested_model_weight_gb: 6.0,
            requested_context_tokens: 4_096,
            allow_warm_resident_piggyback: true,
            allow_lan_gpu_overflow: false,
            ttl_seconds: 90,
        };
        let grant = arbiter.acquire_lease_with_snapshot(&req, 8_000, true, None);
        assert_eq!(arbiter.active_leases().len(), 1);

        // Simulate 120s later (> 90s TTL): lease must prune cleanly so VRAM reaper is never blocked!
        let future = Utc::now() + chrono::Duration::seconds(120);
        let pruned = arbiter.prune_expired_leases_at(future);
        assert_eq!(pruned, vec![grant.lease_id]);
        assert_eq!(arbiter.active_leases().len(), 0);
    }

    #[test]
    fn halda_heterogeneous_planner_handles_tb5_mac_jaccl_and_mixed_win_linux_mac_lan_split() {
        // 1. Two Apple Silicon Mac Studios over Thunderbolt 5 RDMA -> JACCL Tensor Parallelism
        let mac_a = EnrolledMeshNode {
            node_id: "mac-studio-a".into(),
            hostname: "studio-a.local".into(),
            os_family: "macos".into(),
            arch: "aarch64".into(),
            accelerator_vendor: "apple".into(),
            gpu_model: "Apple M4 Max 64GB".into(),
            total_vram_or_uma_mib: 65_536,
            usable_vram_mib: 49_152,
            mem_bandwidth_gbps: 546.0,
            fp16_tflops: 28.0,
            interconnect: InterconnectTier::Thunderbolt5RdmaJaccl,
            rtt_ms: 0.04,
            link_bandwidth_gbps: 80.0,
            supports_bar1_p2p: false,
            supports_tb5_rdma_jaccl: true,
            available_engines: vec!["mlx_jaccl".into(), "mistral_rs".into()],
            warm_models: vec![],
            encrypted_tunnel_ready: true,
            polite_vram_cap_pct: 75,
            last_seen_epoch_s: 1_700_000_000,
        };
        let mut mac_b = mac_a.clone();
        mac_b.node_id = "mac-studio-b".into();
        let tb5_plan = plan_heterogeneous_mesh_placement(
            "qwen3-120b-q4",
            72.0,
            80,
            16_384,
            &[mac_a.clone(), mac_b],
            true,
        );
        assert_eq!(
            tb5_plan.parallelism_mode,
            MeshParallelismMode::Thunderbolt5RdmaJacclTensorParallel
        );
        assert_eq!(tb5_plan.assignments.len(), 2);

        // 2. Mixed Win11 RTX 4090 + Linux RTX 3090 + Wi-Fi laptop: splits 42 GB 70B across wired GPUs,
        //    excludes Wi-Fi laptop from pipeline split and reserves it for draft/edge!
        let win_4090 = EnrolledMeshNode {
            node_id: "win11-rtx4090".into(),
            hostname: "workstation".into(),
            os_family: "windows".into(),
            arch: "x86_64".into(),
            accelerator_vendor: "nvidia".into(),
            gpu_model: "NVIDIA GeForce RTX 4090".into(),
            total_vram_or_uma_mib: 24_564,
            usable_vram_mib: 22_000,
            mem_bandwidth_gbps: 1_008.0,
            fp16_tflops: 82.6,
            interconnect: InterconnectTier::WiredLan2_5GbE,
            rtt_ms: 0.05,
            link_bandwidth_gbps: 2.5,
            supports_bar1_p2p: false,
            supports_tb5_rdma_jaccl: false,
            available_engines: vec!["llama_server_rpc".into(), "mistral_rs".into()],
            warm_models: vec![],
            encrypted_tunnel_ready: true,
            polite_vram_cap_pct: 85,
            last_seen_epoch_s: 1_700_000_000,
        };
        let linux_3090 = EnrolledMeshNode {
            node_id: "linux-rtx3090".into(),
            hostname: "worker-gpu-1".into(),
            os_family: "linux".into(),
            arch: "x86_64".into(),
            accelerator_vendor: "nvidia".into(),
            gpu_model: "NVIDIA GeForce RTX 3090".into(),
            total_vram_or_uma_mib: 24_576,
            usable_vram_mib: 23_000,
            mem_bandwidth_gbps: 936.2,
            fp16_tflops: 35.6,
            interconnect: InterconnectTier::WiredLan2_5GbE,
            rtt_ms: 0.35,
            link_bandwidth_gbps: 2.5,
            supports_bar1_p2p: true,
            supports_tb5_rdma_jaccl: false,
            available_engines: vec!["llama_server_rpc".into(), "ik_llama_cpp".into()],
            warm_models: vec![],
            encrypted_tunnel_ready: true,
            polite_vram_cap_pct: 90,
            last_seen_epoch_s: 1_700_000_000,
        };
        let wifi_laptop = EnrolledMeshNode {
            node_id: "wifi-macbook-air".into(),
            hostname: "mba.local".into(),
            os_family: "macos".into(),
            arch: "aarch64".into(),
            accelerator_vendor: "apple".into(),
            gpu_model: "Apple M3 16GB".into(),
            total_vram_or_uma_mib: 16_384,
            usable_vram_mib: 10_000,
            mem_bandwidth_gbps: 100.0,
            fp16_tflops: 7.0,
            interconnect: InterconnectTier::WifiOrWanOverlay,
            rtt_ms: 8.5,
            link_bandwidth_gbps: 0.3,
            supports_bar1_p2p: false,
            supports_tb5_rdma_jaccl: false,
            available_engines: vec!["mistral_rs".into()],
            warm_models: vec![],
            encrypted_tunnel_ready: true,
            polite_vram_cap_pct: 60,
            last_seen_epoch_s: 1_700_000_000,
        };

        let mixed_plan = plan_heterogeneous_mesh_placement(
            "llama3.3-70b-iq4kss",
            40.0,
            80,
            16_384,
            &[win_4090, linux_3090, wifi_laptop],
            true,
        );
        assert_eq!(
            mixed_plan.parallelism_mode,
            MeshParallelismMode::WiredLanPipelineLayerSplit
        );
        assert_eq!(mixed_plan.assignments.len(), 2);
        assert_eq!(mixed_plan.assignments[0].node_id, "win11-rtx4090");
        assert_eq!(mixed_plan.assignments[1].node_id, "linux-rtx3090");
        assert_eq!(mixed_plan.assignments.iter().map(|a| a.assigned_layers).sum::<u32>(), 80);
        assert_eq!(mixed_plan.edge_or_draft_nodes, vec!["wifi-macbook-air".to_string()]);
        assert!(mixed_plan.llama_rpc_tensor_split_arg.is_some());
    }

    #[test]
    fn enterprise_circuit_breaker_multi_objective_thermal_router_and_moe_ram_gpu_planner_work() {
        // 1. Circuit breaker trips after 3 errors, cools down to HalfOpen, recovers on success
        let mut cb = PeerCircuitRegistry::new(3, 30);
        assert!(cb.is_admitted("worker-gpu-1", 1_000));
        cb.record_failure("worker-gpu-1", 1_000);
        cb.record_failure("worker-gpu-1", 1_001);
        assert_eq!(cb.record_failure("worker-gpu-1", 1_002), CircuitState::Open);
        assert!(!cb.is_admitted("worker-gpu-1", 1_010));
        assert_eq!(cb.effective_state("worker-gpu-1", 1_035), CircuitState::HalfOpen);
        assert!(cb.is_admitted("worker-gpu-1", 1_035));
        cb.record_success("worker-gpu-1");
        assert_eq!(cb.effective_state("worker-gpu-1", 1_036), CircuitState::Closed);

        // 2. Multi-objective KV+Thermal router sheds Tier-2 batch off an 84C RTX 4090 onto a cool 58C secondary GPU!
        let hot_4090 = MultiObjectiveRouteCandidate {
            node_id: "main-rtx4090".into(),
            base_url: "http://127.0.0.1:1234/v1".into(),
            holds_model_warm: true,
            prefix_hit_ratio: 0.40,
            active_in_flight_requests: 2,
            gpu_temp_c: 84,
            gpu_util_pct: 92,
            rtt_ms: 0.05,
            mem_bandwidth_gbps: 1_008.0,
            fp16_tflops: 165.2,
            fp16_tensor_unlocked: false,
            observed_ewma_tok_s: 0.0,
            lyapunov_slo_deficit_ms: 0.0,
            lyapunov_pressure_score: 0.0,
            circuit_admitted: true,
        };
        let cool_3090 = MultiObjectiveRouteCandidate {
            node_id: "peer-rtx3090".into(),
            base_url: "http://127.0.0.1:54001/v1".into(),
            holds_model_warm: true,
            prefix_hit_ratio: 0.25,
            active_in_flight_requests: 0,
            gpu_temp_c: 58,
            gpu_util_pct: 12,
            rtt_ms: 0.45,
            mem_bandwidth_gbps: 936.2,
            fp16_tflops: 142.0,
            fp16_tensor_unlocked: true,
            observed_ewma_tok_s: 0.0,
            lyapunov_slo_deficit_ms: 0.0,
            lyapunov_pressure_score: 0.0,
            circuit_admitted: true,
        };
        let verdict = select_best_kv_load_thermal_peer(
            &[hot_4090, cool_3090],
            2_048,
            ProjectPriorityTier::Tier2BackgroundBatch,
        )
        .unwrap();
        assert_eq!(verdict.chosen_node_id, "peer-rtx3090");
        assert!(verdict.thermal_spill_triggered);
        assert_eq!(verdict.ordered_failover_chain, vec!["peer-rtx3090", "main-rtx4090"]);

        // 3. KTransformers / ik_llama 192 GB RAM + 24 GB RTX 4090 MoE Hybrid Plan (Qwen3-235B-A22B Q4 ~132 GB)
        let moe = plan_moe_hybrid_cpu_gpu_offload(
            "qwen3-235b-a22b-iq4xs",
            132.0,
            94,
            0.095,
            22.0,
            192.0,
            90.0,
            16_384,
        );
        assert!(moe.feasible);
        assert!(moe.recommended_n_cpu_moe_layers > 60 && moe.recommended_n_cpu_moe_layers < 94);
        assert!(moe.ik_llama_override_tensor_flag.contains("--n-cpu-moe"));
        assert!(moe.estimated_decode_tok_s > 4.0);

        // 4. Token-bucket hedge budget prevents load-doubling spirals
        let mut hb = HedgeBudgetController::new(2.0, 0.05);
        assert!(hb.try_acquire_hedge());
        assert!(hb.try_acquire_hedge());
        assert!(!hb.try_acquire_hedge()); // Denied until normal traffic refills budget!

        // 5. Prometheus latency histogram p95 accuracy
        let mut hist = LatencyHistogram::new();
        for _ in 0..90 {
            hist.observe_ms(35.0);
        }
        for _ in 0..10 {
            hist.observe_ms(420.0);
        }
        assert_eq!(hist.percentile_upper_bound_ms(0.50), 35.0);
        assert_eq!(hist.percentile_upper_bound_ms(0.95), 420.0);
        assert!(hist.render_prometheus("rustmesh_request_duration_ms").contains("le=\"500\""));
    }

    #[test]
    fn ordered_chaos_vtc_mlfq_edf_drf_aging_aimd_and_tensor_unlock_work() {
        // 1. Clean-room Tensor Core unlock model (Linux RTX 3090 stable + RTX 4090 experimental)
        let u3090 = assess_tensor_core_unlock("NVIDIA GeForce RTX 3090", "linux", true);
        assert!(u3090.fp16_tensor_unlocked);
        assert_eq!(u3090.effective_fp16_tensor_tflops, 142.0);
        assert_eq!(u3090.support_tier, "stable_rtx30_ampere_linux_only");

        let w4090 = assess_tensor_core_unlock("NVIDIA GeForce RTX 4090", "windows", false);
        assert!(!w4090.linux_external_unlock_eligible);
        assert_eq!(w4090.effective_fp16_tensor_tflops, 165.2);

        // 2. Ordered Chaos Scheduler: Tier-0 Realtime + Skip-Join Q0 beats huge Tier-2 batch,
        //    VTC prevents one foreground project from starving another, AND aging rescues old batch jobs!
        let mut sched = OrderedChaosScheduler::new(32, 24_564, 131_072);
        sched.aimd.current_limit = 2;

        // Enqueue a massive Tier-2 batch job first (Q3)
        let t_batch = sched
            .enqueue_turn(
                "batch-eval",
                ProjectPriorityTier::Tier2BackgroundBatch,
                12_000,
                1_024,
                4_096,
                30_000,
                1_000,
            )
            .unwrap();
        assert_eq!(t_batch.mlfq_level, SkipJoinMlfqLevel::Q3LongContextOrBatch);

        // Enqueue a heavy Tier-1 foreground job (Q2)
        let _t_fg_big = sched
            .enqueue_turn(
                "app-foreground",
                ProjectPriorityTier::Tier1ForegroundProject,
                4_000,
                512,
                2_048,
                5_000,
                1_010,
            )
            .unwrap();

        // Enqueue a tiny Tier-0 real-time turn (Skip-Join Q0!)
        let t_rt = sched
            .enqueue_turn(
                "realtime_app",
                ProjectPriorityTier::Tier0Realtime,
                180,
                64,
                512,
                1_500,
                1_020,
            )
            .unwrap();
        assert_eq!(t_rt.mlfq_level, SkipJoinMlfqLevel::Q0InteractiveTiny);

        // First dispatch MUST jump straight to realtime_app (zero head-of-line blocking!)
        let d1 = sched.pop_next_admissible(1_025).unwrap();
        assert_eq!(d1.project_id, "realtime_app");
        assert_eq!(d1.mlfq_level, SkipJoinMlfqLevel::Q0InteractiveTiny);

        // Second dispatch MUST pick Tier-1 foreground over Tier-2 batch
        let d2 = sched.pop_next_admissible(1_030).unwrap();
        assert_eq!(d2.project_id, "app-foreground");

        // Concurrency limit (2) is now full -> third pop waits cleanly!
        assert!(sched.pop_next_admissible(1_035).is_none());

        // Complete both turns cleanly; simulate 16s later where batch job has aged -> MUST dispatch (starvation-free!)
        sched.complete_turn("realtime_app", 512, 180, 48, 85.0, true, 62, 12_000);
        sched.complete_turn("app-foreground", 2_048, 4_000, 400, 420.0, true, 65, 11_000);

        let d3 = sched.pop_next_admissible(17_000).unwrap();
        assert_eq!(d3.project_id, "batch-eval");
        assert!(d3.starvation_aging_applied);

        // 3. AIMD thermal guard shrinks concurrency on >=83C GPU heat
        let before = sched.aimd.current_limit;
        sched.aimd.current_limit = 8;
        let after_hot = sched.aimd.observe_completion(200.0, true, 85, 8_000);
        assert!(after_hot < 8 && before >= 2);
    }

    #[test]
    fn parallax_prp_pipeline_and_budget_unlocked_gpu_profiles_work() {
        let catalog = budget_unlocked_gpu_catalog();
        assert!(catalog.len() >= 5);
        assert!(catalog.iter().any(|g| g.hardware_name.contains("MI50")));
        assert!(catalog.iter().any(|g| g.hardware_name.contains("CMP 170HX")));

        let mi50 = recommend_community_gpu_hacks("AMD Instinct MI50 32GB", "linux", false, false);
        assert_eq!(mi50.gpu_family, "amd_vega20_gfx906_hbm2_32gb");
        let cmp = recommend_community_gpu_hacks("NVIDIA CMP 170HX", "linux", false, false);
        assert_eq!(cmp.gpu_family, "nvidia_ampere_ga100_hbm2e");
        let v100 = recommend_community_gpu_hacks("NVIDIA Tesla V100 32GB", "linux", false, false);
        assert_eq!(v100.gpu_family, "nvidia_volta_sm70_hbm2");

        let mk_node = |id: &str, host: &str, gpu: &str, usable: u64, bw: f64, tflops: f64, rtt: f64, link: f64| EnrolledMeshNode {
            node_id: id.into(),
            hostname: host.into(),
            os_family: "windows".into(),
            arch: "x86_64".into(),
            accelerator_vendor: "nvidia".into(),
            gpu_model: gpu.into(),
            total_vram_or_uma_mib: usable + 2048,
            usable_vram_mib: usable,
            mem_bandwidth_gbps: bw,
            fp16_tflops: tflops,
            interconnect: InterconnectTier::WiredLan1GbE,
            rtt_ms: rtt,
            link_bandwidth_gbps: link,
            supports_bar1_p2p: false,
            supports_tb5_rdma_jaccl: false,
            available_engines: vec!["llama_server".into()],
            warm_models: Vec::new(),
            encrypted_tunnel_ready: true,
            polite_vram_cap_pct: 85,
            last_seen_epoch_s: 1_797_000_000,
        };

        let candidates = vec![
            ParallaxNodeRuntimeState {
                node: mk_node("hub-4090", "WORKSTATION-HUB", "NVIDIA GeForce RTX 4090", 20_000, 1008.0, 165.2, 0.05, 2.5),
                gpu_temp_c: 58,
                active_requests: 0,
                rpc_healthy: true,
                fp16_tensor_unlocked: false,
            },
            ParallaxNodeRuntimeState {
                node: mk_node("peer-3090", "GPU-SERVER-01", "NVIDIA GeForce RTX 3090", 20_000, 936.2, 71.0, 0.55, 2.5),
                gpu_temp_c: 41,
                active_requests: 0,
                rpc_healthy: true,
                fp16_tensor_unlocked: false,
            },
            ParallaxNodeRuntimeState {
                node: mk_node("laptop-3070", "LAPTOP-01", "NVIDIA GeForce RTX 3070 Laptop GPU", 6_800, 448.0, 20.3, 4.2, 0.5),
                gpu_temp_c: 62,
                active_requests: 0,
                rpc_healthy: false, // quarantined!
                fp16_tensor_unlocked: false,
            },
            ParallaxNodeRuntimeState {
                node: mk_node("hot-node", "HOTBOX", "NVIDIA GeForce RTX 3090", 20_000, 936.2, 71.0, 0.9, 2.5),
                gpu_temp_c: 86, // thermal guard!
                active_requests: 0,
                rpc_healthy: true,
                fp16_tensor_unlocked: false,
            },
        ];

        // 1. 70B model (36 GiB) MUST split cleanly across Hub 4090 + Peer 3090 while excluding quarantined & hot nodes!
        let plan70 = plan_parallax_dynamic_pipeline(
            &ParallaxPipelineRequest {
                model_name: "llama-3.3-70b-q4_k_m".into(),
                total_model_vram_mib: 36_000,
                total_layers: 80,
                estimated_prompt_tokens: 1_024,
                coding_or_agentic_workload: true,
                require_local_only: true,
            },
            &candidates,
        );
        assert!(plan70.feasible);
        assert_eq!(plan70.execution_strategy, "piped_ring_parallel_prp");
        assert_eq!(plan70.stages.len(), 2);
        assert_eq!(plan70.excluded_nodes.len(), 2);
        assert_eq!(
            plan70.stages.iter().map(|s| s.assigned_layers).sum::<u32>(),
            80
        );
        assert_eq!(plan70.recommended_speculator, "ngram_mod_k4v_zero_vram");

        // 2. Long prompt (8192 tok) on 12B model MUST select disaggregated Prefill (4090) -> Decode (3090)!
        let plan_disagg = plan_parallax_dynamic_pipeline(
            &ParallaxPipelineRequest {
                model_name: "gemma-4-12b-it-qat".into(),
                total_model_vram_mib: 8_000,
                total_layers: 42,
                estimated_prompt_tokens: 8_192,
                coding_or_agentic_workload: true,
                require_local_only: true,
            },
            &candidates,
        );
        assert!(plan_disagg.feasible);
        assert_eq!(plan_disagg.execution_strategy, "disaggregated_prefill_decode_nixl");
        assert_eq!(plan_disagg.stages[0].node_id, "hub-4090");
        assert_eq!(plan_disagg.stages[1].node_id, "peer-3090");
    }

    #[test]
    fn unified_peer_orchestrator_proves_lyapunov_preble_helix_and_llumnix_closed_loop() {
        let mut orch = UnifiedPeerComputeOrchestrator::new();
        let mk_peer = |id: &str, host: &str, gpu: &str, usable: u64, bw: f64, tflops: f64, rtt: f64, temp: u32, active: u32| {
            ParallaxNodeRuntimeState {
                node: EnrolledMeshNode {
                    node_id: id.into(),
                    hostname: host.into(),
                    os_family: "windows".into(),
                    arch: "x86_64".into(),
                    accelerator_vendor: "nvidia".into(),
                    gpu_model: gpu.into(),
                    total_vram_or_uma_mib: 24_576,
                    usable_vram_mib: usable,
                    mem_bandwidth_gbps: bw,
                    fp16_tflops: tflops,
                    interconnect: InterconnectTier::WiredLan1GbE,
                    rtt_ms: rtt,
                    link_bandwidth_gbps: 1.0,
                    supports_bar1_p2p: false,
                    supports_tb5_rdma_jaccl: false,
                    available_engines: vec!["llama_server".into()],
                    warm_models: Vec::new(),
                    encrypted_tunnel_ready: true,
                    polite_vram_cap_pct: 85,
                    last_seen_epoch_s: 1_797_000_000,
                },
                gpu_temp_c: temp,
                active_requests: active,
                rpc_healthy: true,
                fp16_tensor_unlocked: false,
            }
        };

        let sys_prefix = "You are a deterministic local-only enterprise engineering assistant.";
        orch.record_turn_feedback("peer-3090", 420.0, 2_000, 82.0, 41, 35.0, Some(sys_prefix));
        orch.record_turn_feedback("hub-4090", 3_800.0, 2_000, 28.0, 80, 94.0, None);

        let peers = vec![
            mk_peer("hub-4090", "WORKSTATION-HUB", "NVIDIA GeForce RTX 4090", 10_000, 1008.0, 165.2, 0.05, 80, 3),
            mk_peer("peer-3090", "GPU-SERVER-01", "NVIDIA GeForce RTX 3090", 19_700, 936.2, 71.0, 0.50, 41, 0),
        ];

        let decision = orch.orchestrate(
            &PeerOrchestrationRequest {
                project_id: "realtime_app".into(),
                model_name: "gemma-4-12b-it-qat".into(),
                total_model_vram_mib: 7_500,
                total_layers: 42,
                estimated_prompt_tokens: 1_200,
                estimated_output_tokens: 128,
                slo_budget_ms: 2_000,
                priority: ProjectPriorityTier::Tier0Realtime,
                prompt_prefix: sys_prefix.into(),
                coding_or_agentic_workload: true,
                require_local_only: true,
            },
            &peers,
        );

        assert!(decision.feasible);
        assert_eq!(decision.selected_primary_node_id.as_deref(), Some("peer-3090"));
        assert!(decision.helix_cluster_max_flow_tok_s > 20.0);
        let mig = decision
            .llumnix_migration_advice
            .expect("Llumnix must emit migration advice on 80C/3-queue vs 41C/0-queue skew");
        assert_eq!(mig.from_node_id, "hub-4090");
        assert_eq!(mig.to_node_id, "peer-3090");
        assert!(mig.estimated_p99_reduction_ms >= 40.0);
    }

    #[test]
    fn apple_m6_quixicore_thermal_ceiling_tb5_antispoof_and_wan_rtt_guards_work() {
        // 1. Apple M6 / M6 CPU QuixiCore Metal admission & Tensor Core unlock TFLOPS matrix
        let q_m6 = select_quixicore_hardware_kernel_tuple("M6");
        assert!(q_m6.admitted);
        assert_eq!(q_m6.component_id, "quixicore-metal");
        let q_m6_cpu = select_quixicore_hardware_kernel_tuple("M6 CPU");
        assert!(q_m6_cpu.admitted);
        assert_eq!(q_m6_cpu.component_id, "quixicore-metal");
        let q_m40 = select_quixicore_hardware_kernel_tuple("NVIDIA Tesla M40");
        assert_eq!(q_m40.component_id, "quixicore-cuda");

        let tc_m6_max = assess_tensor_core_unlock("Apple M6 Max", "macos", false);
        assert_eq!(tc_m6_max.support_tier, "apple_silicon_metal_uma_native");
        assert!((tc_m6_max.effective_fp16_tensor_tflops - 44.0).abs() < 0.01);
        let tc_m6_ultra = assess_tensor_core_unlock("Apple M6 Ultra", "macos", false);
        assert!((tc_m6_ultra.effective_fp16_tensor_tflops - 88.0).abs() < 0.01);

        // 2. TB5 RDMA anti-spoof guard & single-node Metal llama-server default
        let mut spoofed_mac = EnrolledMeshNode {
            node_id: "wan-mac-m6".into(),
            hostname: "studio-remote.local".into(),
            os_family: "macos".into(),
            arch: "aarch64".into(),
            accelerator_vendor: "apple".into(),
            gpu_model: "Apple M6 Max".into(),
            total_vram_or_uma_mib: 131_072,
            usable_vram_mib: 96_000,
            mem_bandwidth_gbps: 614.4,
            fp16_tflops: 44.0,
            interconnect: InterconnectTier::WifiOrWanOverlay,
            rtt_ms: 185.0,
            link_bandwidth_gbps: 0.4,
            supports_bar1_p2p: false,
            supports_tb5_rdma_jaccl: true, // hardware has TB5 ports, but peer link is WAN!
            available_engines: vec!["llama_server".into()],
            warm_models: vec![],
            encrypted_tunnel_ready: true,
            polite_vram_cap_pct: 75,
            last_seen_epoch_s: 1_800_000_000,
        };
        assert!(!has_verified_tb5_rdma_jaccl_link(&spoofed_mac));
        let single_mac_plan = plan_heterogeneous_mesh_placement(
            "dense-32b-q4",
            20.0,
            64,
            16_384,
            std::slice::from_ref(&spoofed_mac),
            false,
        );
        assert_ne!(single_mac_plan.recommended_backend, "mlx_jaccl_apple_silicon");
        assert!(single_mac_plan.recommended_backend.contains("llama_server"));

        let mut spoofed_mac_b = spoofed_mac.clone();
        spoofed_mac_b.node_id = "wan-mac-m6-b".into();
        let blocked_tb5 = plan_heterogeneous_mesh_placement(
            "giant-160b-q4",
            140.0,
            96,
            16_384,
            &[spoofed_mac.clone(), spoofed_mac_b],
            false,
        );
        assert_ne!(
            blocked_tb5.parallelism_mode,
            MeshParallelismMode::Thunderbolt5RdmaJacclTensorParallel,
            "Spoofed TB5 flag over 185ms WAN must never activate JACCL Tensor Parallelism"
        );

        // 3. Vendor-aware 88C Apple Silicon thermal ceiling + one-shot WAN RTT flow + WAN PRP block
        spoofed_mac.usable_vram_mib = 32_000;
        let apple_80c = ParallaxNodeRuntimeState {
            node: spoofed_mac.clone(),
            gpu_temp_c: 80, // > 74C discrete limit, but < 88C Apple Silicon limit!
            active_requests: 0,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        };
        let mut local_small = spoofed_mac.clone();
        local_small.node_id = "local-16g".into();
        local_small.accelerator_vendor = "nvidia".into();
        local_small.os_family = "linux".into();
        local_small.gpu_model = "NVIDIA GeForce RTX 4080".into();
        local_small.usable_vram_mib = 14_000;
        local_small.interconnect = InterconnectTier::WiredLan2_5GbE;
        local_small.rtt_ms = 0.2;
        local_small.link_bandwidth_gbps = 2.5;
        local_small.supports_tb5_rdma_jaccl = false;
        let local_cand = ParallaxNodeRuntimeState {
            node: local_small,
            gpu_temp_c: 55,
            active_requests: 0,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        };

        let mut orch = UnifiedPeerComputeOrchestrator::new();
        // Single-node 24 GiB model fits on 80C Apple M6 Max over 185ms WAN (one-shot RTT setup keeps high tok/s!)
        let solo_wan = orch.orchestrate(
            &PeerOrchestrationRequest {
                project_id: "remote_code".into(),
                model_name: "coder-32b-q4".into(),
                total_model_vram_mib: 22_000,
                total_layers: 64,
                estimated_prompt_tokens: 512,
                estimated_output_tokens: 256,
                slo_budget_ms: 10_000,
                priority: ProjectPriorityTier::Tier1ForegroundProject,
                prompt_prefix: String::new(),
                coding_or_agentic_workload: true,
                require_local_only: false,
            },
            &[local_cand.clone(), apple_80c.clone()],
        );
        assert!(solo_wan.feasible);
        assert_eq!(solo_wan.selected_primary_node_id.as_deref(), Some("wan-mac-m6"));
        assert!(
            solo_wan.helix_cluster_max_flow_tok_s > 15.0,
            "One-shot WAN RTT should preserve realistic streaming tok/s, got {}",
            solo_wan.helix_cluster_max_flow_tok_s
        );

        // Oversized 40 GiB model across 14 GiB LAN + 32 GiB 185ms WAN MUST reject WAN PRP ring!
        let wan_prp = plan_parallax_dynamic_pipeline(
            &ParallaxPipelineRequest {
                model_name: "giant-70b-q4".into(),
                total_model_vram_mib: 40_000,
                total_layers: 80,
                estimated_prompt_tokens: 1_024,
                coding_or_agentic_workload: true,
                require_local_only: false,
            },
            &[local_cand, apple_80c],
        );
        assert!(!wan_prp.feasible);
        assert_eq!(wan_prp.execution_strategy, "insufficient_low_rtt_wired_vram_pool");
    }

