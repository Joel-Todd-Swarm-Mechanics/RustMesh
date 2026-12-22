use super::*;

    use crate::EnrolledMeshNode;

    #[allow(clippy::too_many_arguments)]
    fn mk_node(
        id: &str,
        host: &str,
        gpu: &str,
        usable_mib: u64,
        bw: f64,
        link_gbps: f64,
        rtt_ms: f64,
        interconnect: InterconnectTier,
        temp_c: u32,
    ) -> ParallaxNodeRuntimeState {
        ParallaxNodeRuntimeState {
            node: EnrolledMeshNode {
                node_id: id.into(),
                hostname: host.into(),
                os_family: "windows".into(),
                arch: "x86_64".into(),
                accelerator_vendor: "nvidia".into(),
                gpu_model: gpu.into(),
                total_vram_or_uma_mib: usable_mib + 2_048,
                usable_vram_mib: usable_mib,
                polite_vram_cap_pct: 85,
                fp16_tflops: 71.0,
                mem_bandwidth_gbps: bw,
                interconnect,
                link_bandwidth_gbps: link_gbps,
                rtt_ms,
                supports_tb5_rdma_jaccl: false,
                supports_bar1_p2p: false,
                available_engines: vec!["rpc_server".into()],
                warm_models: vec![],
                encrypted_tunnel_ready: true,
                last_seen_epoch_s: 1_800_000_000,
            },
            gpu_temp_c: temp_c,
            active_requests: 0,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        }
    }

    #[test]
    fn tah_quant_fwht_is_self_inverse_and_preserves_extreme_100x_outliers() {
        // Build a 1024-dim LLM activation vector with extreme 100x outlier channels!
        let mut vec = vec![0.0f32; 1024];
        for (i, v) in vec.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin()) * 0.8;
        }
        vec[17] = 85.0;
        vec[203] = -92.5;
        vec[777] = 104.0;

        // 1. Exact self-inverse check on a 64-element tile
        let mut tile = [0.0f32; TAH_TILE_SIZE];
        tile.copy_from_slice(&vec[..TAH_TILE_SIZE]);
        let orig = tile;
        fwht_tile_64(&mut tile);
        fwht_tile_64(&mut tile);
        let max_err = tile
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "FWHT must be self-inverse, got max_err={max_err}");

        // 2. INT8 TAH-Quant (~2x vs FP16) preserves > 0.998 cosine similarity despite 100x outliers
        let pkt8 = tah_quant_compress_f32(&vec, TahQuantPrecision::Int8Tile);
        assert!(pkt8.wire_bytes() * 100 < pkt8.fp16_baseline_bytes() * 55);
        let rec8 = tah_quant_decompress_f32(&pkt8);
        let cos8 = cosine_similarity_f32(&vec, &rec8);
        assert!(cos8 >= 0.998, "TAH-Quant INT8 cosine must be >= 0.998, got {cos8}");

        // 3. INT4 TAH-Quant (~4x vs FP16) preserves > 0.985 cosine similarity despite 100x outliers
        let pkt4 = tah_quant_compress_f32(&vec, TahQuantPrecision::Int4Tile);
        assert!(pkt4.wire_bytes() * 100 < pkt4.fp16_baseline_bytes() * 30);
        let rec4 = tah_quant_decompress_f32(&pkt4);
        let cos4 = cosine_similarity_f32(&vec, &rec4);
        assert!(cos4 >= 0.985, "TAH-Quant INT4 cosine must be >= 0.985, got {cos4}");

        // 4. Adaptive link selector
        assert_eq!(select_tah_quant_mode(80.0, 0.05), TahQuantPrecision::BypassFp16);
        assert_eq!(select_tah_quant_mode(1.0, 0.58), TahQuantPrecision::Int8Tile);
        assert_eq!(select_tah_quant_mode(0.3, 45.0), TahQuantPrecision::Int4Tile);
    }

    #[test]
    fn pipespec_keeps_wifi_peer_off_critical_path_when_wired_gpus_fit_74b_moe() {
        let cluster = vec![
            mk_node("hub-4090", "WORKSTATION", "RTX 4090", 21_000, 1008.0, 100.0, 0.05, InterconnectTier::SameHostNvlinkOrBar1P2p, 52),
            mk_node("peer-3090", "WORKER-1", "RTX 3090", 20_400, 936.2, 1.0, 0.58, InterconnectTier::WiredLan1GbE, 48),
            mk_node("edge-3070m", "LAPTOP", "RTX 3070 Laptop GPU", 5_800, 448.0, 0.8, 6.3, InterconnectTier::WifiOrWanOverlay, 45),
        ];

        // 36.35 GB Nemotron-3.5-Bolt-74B-A9B + DFlash drafter fits cleanly across wired 4090 + 3090!
        let plan = plan_pipespec_heterogeneous_split(
            "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q3_K_XL",
            36.35,
            9.0,
            64,
            16_384,
            true,
            74,
            &cluster,
        );
        assert!(plan.feasible);
        assert_eq!(plan.strategy, "pipespec_wired_split_plus_asymmetric_draft");
        assert_eq!(plan.tah_quant_mode, TahQuantPrecision::Int8Tile);
        assert!(plan.prefill_8k_transfer_tah_quant_ms < plan.prefill_8k_transfer_raw_fp16_ms * 0.65);
        assert!(plan.estimated_speedup_x >= 2.0);
        // Wi-Fi laptop assigned as asymmetric edge drafter (0 target layers) instead of slowing down target ring!
        let edge_role = plan.node_roles.iter().find(|r| r.node_id == "edge-3070m").unwrap();
        assert_eq!(edge_role.assigned_role, "pipespec_asymmetric_edge_drafter");
        assert_eq!(edge_role.assigned_layers, 0);

        // 41.48 GB Ornith-1.5-122B needs ALL 3 GPUs (including Wi-Fi laptop) -> expands to full 3-GPU ring with INT4 TAH-Quant!
        let big = plan_pipespec_heterogeneous_split(
            "Ornith-1.5-122B-UD-Q2_K_XL",
            41.48,
            24.0,
            80,
            16_384,
            false,
            74,
            &cluster,
        );
        assert!(big.feasible);
        assert_eq!(big.strategy, "full_pool_prp_ring_with_tah_quant");
        assert_eq!(big.tah_quant_mode, TahQuantPrecision::Int4Tile);
        assert_eq!(big.node_roles.iter().filter(|r| r.assigned_layers > 0).count(), 3);
    }

    #[test]
    fn bypass_fp16_encodes_true_2_byte_ieee754_half() {
        let mut input = vec![0.0f32; TAH_TILE_SIZE];
        for (i, v) in input.iter_mut().enumerate() {
            *v = ((i as f32) - 32.0) * 0.375;
        }
        input[0] = 0.0;
        input[1] = -0.0;
        input[2] = 1.0;
        input[3] = -65504.0;
        input[4] = 0.000030517578; // subnormal half

        let pkt = tah_quant_compress_f32(&input, TahQuantPrecision::BypassFp16);
        assert_eq!(pkt.payload.len(), TAH_TILE_SIZE * 2);
        assert_eq!(pkt.wire_bytes(), pkt.fp16_baseline_bytes());

        let decoded = tah_quant_decompress_f32(&pkt);
        assert_eq!(decoded.len(), input.len());
        let max_err = input
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.05, "FP16 roundtrip max_err too large: {max_err}");
        assert_eq!(decoded[2], 1.0);
        assert_eq!(decoded[3], -65504.0);
    }
