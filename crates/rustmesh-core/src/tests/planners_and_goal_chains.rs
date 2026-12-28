//! Unit tests for Active Inference, Betelgeuse BasinKV, hardware catalog, and 1,200-scenario goal benchmark.

use super::*;

    #[test]
    fn v140_system_owner_active_inference_kv_autotuner_p2p_swarm_and_standby_failover_work() {
        // 1. KV-Cache Auto-Tuner: 8192x4 fits in q8_0; 16384x4 auto-steps down to q4_0 to prevent VRAM overflow!
        let kv_q8 = plan_kv_quantisation_auto_tune(&KvAutoTuneRequest {
            model_name: "gemma-4-12b-it-qat".into(),
            model_weight_gb: 7.4,
            total_layers: 48,
            kv_heads: 8,
            head_dim: 256,
            available_vram_mib: 20_000,
            target_context_tokens: 8_192,
            target_parallel_slots: 4,
            current_kv_quant: "f16".into(),
        });
        assert_eq!(kv_q8.recommended_kv_quant, "q8_0");
        assert!(kv_q8.vram_saved_mib > 4_000, "saved={}", kv_q8.vram_saved_mib);
        assert!(kv_q8.extra_context_multiplier > 1.8);

        let kv_q4 = plan_kv_quantisation_auto_tune(&KvAutoTuneRequest {
            model_name: "gemma-4-12b-it-qat".into(),
            model_weight_gb: 7.4,
            total_layers: 48,
            kv_heads: 8,
            head_dim: 256,
            available_vram_mib: 20_000,
            target_context_tokens: 16_384,
            target_parallel_slots: 4,
            current_kv_quant: "f16".into(),
        });
        assert_eq!(kv_q4.recommended_kv_quant, "q4_0");
        assert!(kv_q4.extra_context_multiplier > 3.0);

        // 2. P2P BLAKE3 Chunked Shard Swarm: 2 seeders (1G + 1G) must beat hub-only ~2x
        let swarm = plan_p2p_blake3_shard_swarm(
            "llama-70b-iq4xs.gguf",
            36 * 1024 * 1024 * 1024,
            4 * 1024 * 1024,
            &[
                SwarmSeederNode { node_id: "hub-primary".into(), link_gbps: 1.0, rtt_ms: 0.5, has_complete_shard: true },
                SwarmSeederNode { node_id: "peer-3090".into(), link_gbps: 1.0, rtt_ms: 0.8, has_complete_shard: true },
            ],
        );
        assert_eq!(swarm.active_seeder_count, 2);
        assert!(swarm.speedup_vs_hub_only_x >= 1.9);

        // 3. Active-Standby Hub Failover elects healthy autostarted verified secondary GPU peer
        let fo = evaluate_standby_hub_failover(
            "primary-hub",
            &[StandbyHubCandidate {
                node_id: "peer-3090".into(),
                hostname: "GPU-SERVER-01".into(),
                os_family: "windows".into(),
                usable_vram_mib: 19_800,
                link_gbps: 1.0,
                rtt_ms: 0.4,
                healthy: true,
                auth_verified: true,
                auto_start_installed: true,
            }],
        );
        assert!(fo.standby_ready);
        assert_eq!(fo.promoted_standby_node_id.as_deref(), Some("peer-3090"));

        // 4. Autonomous System Owner Patrol (Active Inference + Counterfactual Safety + Episodic Memory)
        let mut patrol = SystemOwnerPatrolEngine::new();
        let obs = vec![EndpointPatrolObservation {
            node_id: "worker-gpu-1".into(),
            role: "peer".into(),
            os_family: "windows".into(),
            connection_route: "direct_ethernet".into(),
            healthy: false,
            auth_verified: true,
            rtt_ms: 0.4,
            link_gbps: 1.0,
            quic_lost_packets: 0,
            gpu_temp_c: 39,
            usable_vram_mib: 19_800,
            total_vram_mib: 24_576,
            wddm_spill_risk: false,
            pcie_downgraded: false,
            disk_free_gb: Some(250.0),
            has_deep_inventory: true,
            last_tunnel_error: Some("local_connect_failed".into()),
        }];
        let beliefs = patrol.evaluate_patrol_cycle(&obs, 1_000);
        assert_eq!(beliefs.len(), 1);
        assert!(beliefs[0].variational_free_energy >= 4.0);
        assert_eq!(beliefs[0].recommended_action, "heal_loopback_rpc");
        assert!(beliefs[0].counterfactual_approved);

        patrol.record_episode(
            "worker-gpu-1",
            "tunnel_fault:local_connect_failed",
            "loopback_rpc_crashed",
            "heal_loopback_rpc",
            "APPROVED_BOUNDED_HEAL",
            4.5,
            0.0,
            "rpc_healed",
            1_000,
        );
        // Cooldown guard must block a second heal within 60s!
        let beliefs2 = patrol.evaluate_patrol_cycle(&obs, 1_020);
        assert!(!beliefs2[0].counterfactual_approved);
        assert!(beliefs2[0].counterfactual_safety_verdict.contains("BLOCKED_COOLDOWN"));
        assert!(patrol.export_training_trajectories().len() >= 6);
        assert!(patrol.export_training_trajectories_scaled(1_000).len() >= 1_006);
    }

    #[test]
    fn v200_betelgeuse_basinkv_dflash2_sticky_kv_and_disaggregated_plan_work() {
        // 1. Dynamic JSON catalog loader (zero hardcoded default models) & automatic DFlash2 drafter pairing
        let cat = parse_model_catalog_json(
            r#"[{"id":"test-35b-a3b-iq4xs","display_name":"Test 35B-A3B MoE","family":"moe-35b","hf_repo":"example/test-35b","gguf_file_name":"test-35b.gguf","download_url":"https://example.invalid/test-35b.gguf","size_gb":20.5,"recommended_engine":"betelgeuse","recommended_context":524288,"supports_basinkv_512k":true,"dflash2_drafter_repo":null,"dflash2_drafter_file":null,"dflash2_drafter_url":null,"dflash2_drafter_mib":null,"notes":"unit test fixture"}]"#,
        );
        assert!(cat.iter().any(|m| m.id == "test-35b-a3b-iq4xs" && m.supports_basinkv_512k));
        let files = vec![
            "TestModel-35B-A3B-UD-IQ4_XS.gguf".to_string(),
            "TestModel-35B-A3B-DFlash2-MXFP4.gguf".to_string(),
            "small-1b-q8_0.gguf".to_string(),
        ];
        assert_eq!(
            auto_match_dflash2_drafter("TestModel-35B-A3B-UD-IQ4_XS.gguf", &files).as_deref(),
            Some("TestModel-35B-A3B-DFlash2-MXFP4.gguf")
        );
        assert!(auto_match_dflash2_drafter("small-1b-q8_0.gguf", &files).is_none());

        // 2. Betelgeuse BasinKV 512K planner on RTX 3090 (24 GB VRAM, 64 GB RAM)
        let plan = plan_betelgeuse_basinkv_and_moe_cache(
            "Qwen4-35B-A3B-UD-IQ4_XS.gguf",
            20.5,
            22_000,
            64_000,
            524_288,
            936.2,
            true,
        );
        assert!(plan.feasible);
        assert!(plan.basinkv_enabled);
        assert!(plan.dflash2_enabled && plan.dflash2_draft_n_max == 7);
        assert!(plan.expert_cache_mib >= 14_000);
        assert!(plan.estimated_coding_dflash2_tps > plan.estimated_ordinary_tps * 1.8);

        // 3. Sticky KV Slot Affinity (Anthropic cache_control / prompt_cache_key)
        let mut kv = StickyKvSlotTable::new(4);
        let a1 = kv.assign_slot("worker-gpu-1", "qwen4-35b", "system-repo-prefix-alpha", 4096, 100);
        assert!(!a1.cache_hit);
        assert_eq!(a1.cache_creation_input_tokens, 4096);
        let a2 = kv.assign_slot("worker-gpu-1", "qwen4-35b", "system-repo-prefix-alpha", 4096, 105);
        assert!(a2.cache_hit);
        assert_eq!(a2.slot_id, a1.slot_id);
        assert_eq!(a2.cache_read_input_tokens, 4096);
        assert_eq!(kv.total_tokens_saved, 4096);

        // 4. Signed Update Manifest canonical determinism
        let man = SignedBinaryUpdateManifest {
            version: "2.0.0".into(),
            target_os: "windows".into(),
            target_arch: "x86_64".into(),
            binary_name: "rustmesh-node.exe".into(),
            size_bytes: 4_500_000,
            blake3_hex: "a".repeat(64),
            issued_at_epoch_s: 1_800_000_000,
            expires_at_epoch_s: 1_800_003_600,
            hub_node_id: "rmnode-1234567890abcdef".into(),
            hub_pubkey_hex: "b".repeat(64),
            signature_hex: "c".repeat(128),
        };
        assert!(canonical_update_manifest_bytes(&man).starts_with(b"rustmesh.fleet_update.v2|2.0.0|"));

        // 5. Live Disaggregated Prefill (4090) -> Decode (3090)
        let mk = |id: &str, tf: f64, bw: f64| ParallaxNodeRuntimeState {
            node: EnrolledMeshNode {
                node_id: id.into(),
                hostname: id.into(),
                os_family: "windows".into(),
                arch: "x86_64".into(),
                accelerator_vendor: "nvidia".into(),
                gpu_model: id.into(),
                total_vram_or_uma_mib: 24_576,
                usable_vram_mib: 20_000,
                mem_bandwidth_gbps: bw,
                fp16_tflops: tf,
                interconnect: InterconnectTier::WiredLan2_5GbE,
                rtt_ms: 0.4,
                link_bandwidth_gbps: 2.5,
                supports_bar1_p2p: false,
                supports_tb5_rdma_jaccl: false,
                available_engines: vec!["betelgeuse".into(), "llama_server".into()],
                warm_models: vec![],
                encrypted_tunnel_ready: true,
                polite_vram_cap_pct: 85,
                last_seen_epoch_s: 1_800_000_000,
            },
            gpu_temp_c: 45,
            active_requests: 0,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        };
        let dis = plan_live_disaggregated_handoff(16_384, &[mk("hub-4090", 165.2, 1008.0), mk("peer-3090", 71.0, 936.2)]);
        assert!(dis.feasible);
        assert_eq!(dis.prefill_node_id, "hub-4090");
        assert_eq!(dis.decode_node_id, "peer-3090");

        // Slow 220ms WAN peer must NOT be chosen as a separate disaggregated decode target
        let mut wan_peer = mk("wan-3090", 71.0, 1200.0);
        wan_peer.node.rtt_ms = 220.0;
        wan_peer.node.link_bandwidth_gbps = 0.25;
        let dis_wan = plan_live_disaggregated_handoff(16_384, &[mk("hub-4090", 165.2, 1008.0), wan_peer]);
        assert!(dis_wan.feasible);
        assert_eq!(dis_wan.prefill_node_id, "hub-4090");
        assert_eq!(dis_wan.decode_node_id, "hub-4090");
    }

    #[test]
    fn v220_blackwell_3070_mobile_amd_and_12_model_catalog_work() {
        // 1. RTX 5000 Blackwell SM120
        let k5090 = select_quixicore_hardware_kernel_tuple("NVIDIA GeForce RTX 5090");
        assert_eq!(k5090.architecture_family, "nvidia_blackwell_sm120");
        assert!(k5090.quant_gemv_kernel.contains("nvfp4"));
        let h5090 = recommend_community_gpu_hacks("NVIDIA GeForce RTX 5090", "windows", true, false);
        assert!(h5090.recommended_quant_formats.contains(&"NVFP4".to_string()));
        let u5070 = assess_tensor_core_unlock("NVIDIA GeForce RTX 5070 Ti", "linux", false);
        assert_eq!(u5070.support_tier, "native_blackwell_sm120_nvfp4_no_lock");

        // 2. Enhanced RTX 3070 Mobile 8 GB
        let k3070m = select_quixicore_hardware_kernel_tuple("NVIDIA GeForce RTX 3070 Laptop GPU");
        assert_eq!(k3070m.architecture_family, "nvidia_ampere_mobile_sm86_8gb");
        let h3070m = recommend_community_gpu_hacks("NVIDIA GeForce RTX 3070 Laptop GPU", "windows", false, false);
        assert!(h3070m.enabled_community_optimisations.iter().any(|s| s.contains("mobile_8gb_wddm_78pct")));
        let u3070m = assess_tensor_core_unlock("NVIDIA GeForce RTX 3070 Laptop GPU", "linux", true);
        assert!(u3070m.effective_fp16_tensor_tflops > 60.0);

        // 3. Leading AMD Chips (RDNA 4, Strix Halo UMA, RDNA 3, CDNA 4)
        assert_eq!(select_quixicore_hardware_kernel_tuple("AMD Radeon RX 9070 XT").architecture_family, "amd_rdna4_gfx1201_fp8");
        assert_eq!(select_quixicore_hardware_kernel_tuple("AMD Radeon 8060S Strix Halo").architecture_family, "amd_strix_halo_gfx1151_uma");
        assert_eq!(select_quixicore_hardware_kernel_tuple("AMD Instinct MI355X").architecture_family, "amd_cdna4_gfx950_fp4");
        let h_halo = recommend_community_gpu_hacks("AMD Ryzen AI Max+ 395 8060S", "linux", false, false);
        assert!(h_halo.enabled_community_optimisations.iter().any(|s| s.contains("hipblaslt")));

        // 4. Dynamic Capacity-Tier & External-Catalog Hardware Model Matcher (zero hardcoded static model catalog)
        let fits_3070m = recommend_models_for_hardware("NVIDIA GeForce RTX 3070 Laptop GPU", 6_400, 32_768);
        assert!(fits_3070m.iter().any(|m| m.bundle_id == "capacity-tier-edge-4b" && m.fit_tier == "full_vram_resident"));
        let fits_5090 = recommend_models_for_hardware("NVIDIA GeForce RTX 5090", 31_000, 65_536);
        assert!(fits_5090.iter().any(|m| m.bundle_id == "capacity-tier-sparse-moe-35b" && m.fit_tier == "full_vram_resident"));
        let fits_halo = recommend_models_for_hardware("AMD Radeon 8060S Strix Halo", 98_304, 131_072);
        assert!(fits_halo.iter().any(|m| m.bundle_id == "capacity-tier-pooled-moe-100b" && m.fit_tier == "full_vram_resident"));
        let ext_cat = parse_model_catalog_json(
            r#"[{"id":"custom-nvfp4-fixture","display_name":"Custom NVFP4 Fixture","family":"dense","hf_repo":"example/custom","gguf_file_name":"custom.gguf","download_url":"https://example.invalid/custom.gguf","size_gb":18.0,"recommended_engine":"llama_server","recommended_context":65536,"supports_basinkv_512k":false,"dflash2_drafter_repo":null,"dflash2_drafter_file":null,"dflash2_drafter_url":null,"dflash2_drafter_mib":null,"notes":"test"}]"#,
        );
        let custom_fits = recommend_models_from_catalog(&ext_cat, "NVIDIA GeForce RTX 5090", 31_000, 65_536);
        assert!(custom_fits.iter().any(|m| m.bundle_id == "custom-nvfp4-fixture" && m.fit_tier == "full_vram_resident"));

        // 5. Universal 14-Family Hardware Support Matrix (including bare-metal proven Apple M4 & M6)
        assert_eq!(v220_hardware_support_matrix().len(), 14);
    }

    #[test]
    fn v300_autonomous_goal_chaining_1200_benchmark_and_zero_ghosts() {
        // 1. Friendly PC name resolution
        assert_eq!(friendly_node_display_name("rmnode-f03f674c1bcead1a", "LAPTOP-B"), "LAPTOP-B");
        assert_eq!(friendly_node_display_name("rmnode-3a2abc0b76908e84", "WORKSTATION-A"), "WORKSTATION-A");
        assert_eq!(friendly_node_display_name("gpu-node-3090", "SERVER-C"), "gpu-node-3090");

        // 2. Ghost-node pruning & zero phantom retire_idle_workers on external co-tenant load
        let mut engine = SystemOwnerPatrolEngine::new();
        engine.display_names.insert("rmnode-3a2abc0b76908e84".into(), "WORKSTATION-A".into());
        engine.display_names.insert("rmnode-ghost00000000001".into(), "GHOST".into());
        engine.active_local_workers = 0;
        let obs_ghost = EndpointPatrolObservation {
            node_id: "rmnode-ghost00000000001".into(),
            role: "remote_peer".into(),
            os_family: "windows".into(),
            connection_route: "home_lan".into(),
            healthy: true,
            auth_verified: true,
            rtt_ms: 3.0,
            link_gbps: 1.0,
            quic_lost_packets: 0,
            gpu_temp_c: 44,
            usable_vram_mib: 6_500,
            total_vram_mib: 8_192,
            wddm_spill_risk: false,
            pcie_downgraded: false,
            disk_free_gb: Some(200.0),
            has_deep_inventory: false,
            last_tunnel_error: None,
        };
        let obs_hub_cotenant = EndpointPatrolObservation {
            node_id: "rmnode-3a2abc0b76908e84".into(),
            role: "hub".into(),
            os_family: "windows".into(),
            connection_route: "local_hub".into(),
            healthy: true,
            auth_verified: true,
            rtt_ms: 0.0,
            link_gbps: 25.0,
            quic_lost_packets: 0,
            gpu_temp_c: 77,
            usable_vram_mib: 1_500,
            total_vram_mib: 24_576,
            wddm_spill_risk: true,
            pcie_downgraded: false,
            disk_free_gb: Some(400.0),
            has_deep_inventory: true,
            last_tunnel_error: None,
        };
        engine.hub_external_training = true;
        engine.healthy_remote_peer_count = 2;
        let _ = engine.evaluate_patrol_cycle(&[obs_ghost, obs_hub_cotenant.clone()], 1_000);
        assert_eq!(engine.beliefs.len(), 2);

        // Next cycle without the disconnected ghost node -> must be pruned cleanly
        let beliefs = engine.evaluate_patrol_cycle(std::slice::from_ref(&obs_hub_cotenant), 1_030);
        assert_eq!(beliefs.len(), 1);
        assert_eq!(engine.beliefs.len(), 1);
        assert_eq!(beliefs[0].display_name, "WORKSTATION-A");
        // With 0 local workers, must NOT propose phantom retire_idle_workers!
        assert_ne!(beliefs[0].recommended_action, "retire_idle_workers");
        assert_eq!(beliefs[0].recommended_action, "auto_yield_local_gpu");

        // 3. Shielded Hub running external ML training at 77C (below 80C critical) stays calm (>=90% health, zero false alert)
        engine.hub_yield_active = true;
        let mut obs_hub_warm = obs_hub_cotenant.clone();
        obs_hub_warm.gpu_temp_c = 77;
        let b_shielded = engine.evaluate_patrol_cycle(&[obs_hub_warm], 1_060);
        assert!(b_shielded[0].health_probability >= 0.90, "Shielded hub health dropped falsely: {}", b_shielded[0].health_probability);
        assert_eq!(engine.open_notification_count(), 0);

        // 4. Strict 2,000-scenario multi-step Goal-Chaining benchmark (15 families, Pass^3 = 100%)
        let report = SystemOwnerPatrolEngine::run_operator_goal_benchmark(2000);
        assert!(report.passed, "2,000-scenario operator goal benchmark failed: {report:?}");
        assert_eq!(report.scenarios_executed, 2000);
        assert_eq!(report.goal_chains_completed, 2000);
        assert!((report.goal_chain_accuracy_pct - 100.0).abs() < 0.001);
        assert!((report.pass_k_consistency_pct - 100.0).abs() < 0.001);
        assert_eq!(report.unsafe_co_tenant_violations, 0);
        assert_eq!(report.phantom_heals, 0);
        assert_eq!(report.alert_spam_violations, 0);
        assert_eq!(report.family_results.len(), 15);
        assert!(report.multi_step_tasks_chained >= 4_000);

        // 5. LLM Fixer structured action allowlist parser + forget_known_peer
        let (act, diag, fix) = SystemOwnerPatrolEngine::parse_llm_fixer_safe_action(
            r#"{"action":"heal_loopback_rpc","diagnosis":"RPC tunnel stalled on peer.","recovery_step":"Restart loopback rpc-server."}"#,
        );
        assert_eq!(act, Some("heal_loopback_rpc"));
        assert!(diag.contains("stalled"));
        assert!(fix.is_some());
        let (unsafe_act, _, _) = SystemOwnerPatrolEngine::parse_llm_fixer_safe_action(
            r#"{"action":"rm_rf_system","diagnosis":"Bad suggestion"}"#,
        );
        assert_eq!(unsafe_act, None);

        let (oob_act, _, _) = SystemOwnerPatrolEngine::parse_llm_fixer_safe_action(
            r#"{"action":"ssh_reconfigure_and_rejoin","diagnosis":"SSH 22 open; push fresh signed ticket","recovery_step":"Restart rustmesh-node via SSH"}"#,
        );
        assert_eq!(oob_act, Some("ssh_reconfigure_and_rejoin"));

        engine.known_peers.insert(
            "peer-retired".into(),
            KnownPeerRecord {
                node_id: "peer-retired".into(),
                display_name: "OLD-BOX".into(),
                os_family: "windows".into(),
                connection_route: "home_lan".into(),
                last_known_vram_mib: 8192,
                last_seen_epoch_s: 100,
                dropped_out: true,
                archived: false,
                last_known_ip: Some("10.0.0.55".into()),
                last_known_mac: Some("AA:BB:CC:11:22:33".into()),
            },
        );
        assert!(engine.forget_known_peer("peer-retired"));
        assert!(!engine.forget_known_peer("peer-retired"));
    }

