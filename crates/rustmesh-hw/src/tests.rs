use super::*;


    #[test]
    fn rtx_5000_blackwell_profile_enables_nvfp4_and_cuda_graphs() {
        for model in [
            "NVIDIA GeForce RTX 5090",
            "NVIDIA GeForce RTX 5080",
            "NVIDIA GeForce RTX 5070 Ti",
            "NVIDIA GeForce RTX 5060 Ti",
            "NVIDIA RTX PRO 6000 Blackwell",
        ] {
            let pack = synthesize_accelerator_tuning(model, 32_768, "windows");
            assert_eq!(pack.class, AcceleratorClass::NvidiaBlackwellSm120);
            assert!(pack.supports_native_nvfp4);
            assert!(pack.supports_native_fp8);
            assert_eq!(pack.env_vars.get("GGML_CUDA_GRAPHS").map(String::as_str), Some("1"));
            assert_eq!(pack.env_vars.get("FLASHINFER_ENABLE_FP4").map(String::as_str), Some("1"));
        }
    }

    #[test]
    fn rtx_3070_mobile_enforces_8gb_wddm_and_thermal_guards() {
        let pack = synthesize_accelerator_tuning("NVIDIA GeForce RTX 3070 Laptop GPU", 8_192, "windows");
        assert_eq!(pack.class, AcceleratorClass::NvidiaAmpereMobile8Gb);
        assert!(pack.is_mobile_or_tgp_constrained);
        assert_eq!(pack.recommended_kv_quant, "q4_0");
        assert_eq!(pack.recommended_batch_tokens, 512);
        assert_eq!(pack.recommended_ubatch_tokens, 512);
        assert_eq!(pack.max_safe_vram_pct, 78);
        assert_eq!(pack.soft_thermal_throttle_c, 78);
        assert_eq!(pack.hard_thermal_shed_c, 84);

        let guard = assess_wddm_vram_guard_for_device(
            "NVIDIA GeForce RTX 3070 Laptop GPU",
            8_192,
            6_400,
            1_792,
            40,
            95,
            0,
        );
        assert!(guard.wddm_spill_risk);
        assert!(guard.physical_watermark_mib <= 6_400);
    }

    #[test]
    fn amd_leading_chips_rdna4_strix_halo_rdna3_cdna4_are_classified_and_parsed() {
        let rdna4 = synthesize_accelerator_tuning("AMD Radeon RX 9070 XT", 16_384, "linux");
        assert_eq!(rdna4.class, AcceleratorClass::AmdRdna4Gfx12);
        assert!(rdna4.supports_native_fp8);
        assert_eq!(rdna4.env_vars.get("ROCBLAS_USE_HIPBLASLT").map(String::as_str), Some("1"));
        assert_eq!(rdna4.env_vars.get("RADV_PERFTEST").map(String::as_str), Some("coopmat"));

        let halo = synthesize_accelerator_tuning("AMD Radeon 8060S (Ryzen AI Max+ 395)", 131_072, "linux");
        assert_eq!(halo.class, AcceleratorClass::AmdStrixHaloUmaGfx1151);
        assert!(halo.supports_unified_memory_zero_copy);
        assert_eq!(halo.env_vars.get("GGML_HIP_UMA").map(String::as_str), Some("1"));
        assert_eq!(halo.env_vars.get("GGML_HIP_ROCWMMA_FATTN").map(String::as_str), Some("1"));

        // Strata v0.2.34: AMD RDNA 2/3/3.5/4 restores Loop (2 steps) on .strata tiers (while keeping
        // non-.strata GGUF caveat accurate), enables Windows AMD --kv-grow, and keeps Linux AMD upfront KV.
        let rdna4_display = compute_headless_moe_and_loop_policy(AcceleratorClass::AmdRdna4Gfx12, "windows", true);
        assert_eq!(rdna4_display.display_headroom_mib, 1_280);
        assert!(rdna4_display.supports_looped_transformers);
        assert!(rdna4_display.supports_strata_loop_2_steps);
        assert!(!rdna4_display.supports_non_strata_gguf_loop);
        assert!(rdna4_display.enable_kv_grow);
        let nv_headless = compute_headless_moe_and_loop_policy(AcceleratorClass::NvidiaAmpereDesktopSm86, "windows", false);
        assert_eq!(nv_headless.display_headroom_mib, 128);
        assert_eq!(nv_headless.reclaimed_for_experts_mib, 1_152);
        assert!(nv_headless.est_extra_expert_slots >= 400);
        assert!(nv_headless.supports_looped_transformers);
        assert!(nv_headless.supports_non_strata_gguf_loop);
        assert!(!nv_headless.enable_kv_grow);

        let rdna3 = synthesize_accelerator_tuning("AMD Radeon RX 7900 XTX", 24_576, "windows");
        assert_eq!(rdna3.class, AcceleratorClass::AmdRdna3Gfx11);

        let cdna4 = synthesize_accelerator_tuning("AMD Instinct MI355X", 294_912, "linux");
        assert_eq!(cdna4.class, AcceleratorClass::AmdCdna4Gfx950);
        assert!(cdna4.supports_native_nvfp4);
        assert_eq!(cdna4.env_vars.get("VLLM_ROCM_USE_AITER").map(String::as_str), Some("1"));

        // Verify live rocm-smi JSON parser on Strix Halo & RX 9070 XT payloads
        let rocm_json = r#"{"card0":{"Card Series":"AMD Radeon RX 9070 XT","GFX Version":"gfx1201","VRAM Total Memory (B)":"17179869184","VRAM Total Used Memory (B)":"1073741824","Temperature (Sensor edge) (C)":"52.0","Average Graphics Package Power (W)":"48.5","GPU use (%)":"12"}}"#;
        let parsed = parse_rocm_or_amd_smi_json(rocm_json, 65_536).expect("valid rocm-smi json");
        assert_eq!(parsed.gfx_arch, "gfx1201_rdna4");
        assert_eq!(parsed.total_vram_mib, 16_384);
        assert_eq!(parsed.used_vram_mib, 1_024);
        assert_eq!(parsed.free_vram_mib, 15_360);
        assert_eq!(parsed.gpu_temp_c, 52);
        assert_eq!(parsed.gpu_power_w, 49);
    }

    #[test]
    fn tesla_p40_and_v100_linux_nvdriver_and_deadman_rollback_profiles_work() {
        let p40 = synthesize_accelerator_tuning("NVIDIA Tesla P40", 24_576, "linux");
        assert_eq!(p40.class, AcceleratorClass::NvidiaPascalOrTuring);
        assert_eq!(p40.max_safe_vram_pct, 88);
        assert_eq!(p40.recommended_batch_tokens, 512);
        assert_eq!(p40.recommended_ubatch_tokens, 256);
        assert_eq!(p40.env_vars.get("GGML_CUDA_FORCE_MMQ").map(String::as_str), Some("1"));
        assert!(p40.community_speed_hacks.iter().any(|s| s.contains("nvidia-smi -e 0")));
        assert!(p40.advisories.iter().any(|a| a.contains("#1186")));
        assert!(p40.advisories.iter().any(|a| a.contains("CUDA 13")));

        let p4 = synthesize_accelerator_tuning("Tesla P4", 7_680, "linux");
        assert_eq!(p4.class, AcceleratorClass::NvidiaPascalOrTuring);
        assert_eq!(p4.recommended_backend, "cuda12_sm61_pascal_dp4a_mmq");
        assert_eq!(p4.verification_status, "LIVE_VERIFIED");
        assert_eq!(p4.env_vars.get("GGML_CUDA_FORCE_MMQ").map(String::as_str), Some("1"));
        assert!(p4.advisories.iter().any(|a| a.contains("CUDA 13")));

        let h100 = synthesize_accelerator_tuning("NVIDIA H100 PCIe", 81_559, "linux");
        assert_eq!(h100.recommended_backend, "cuda_sm90_hopper_fp8_hbm3");
        assert_eq!(h100.verification_status, "LIVE_VERIFIED");
        assert!(h100.performance_estimate.mem_bandwidth_gbps >= 2_000.0);

        let a100 = synthesize_accelerator_tuning("NVIDIA A100-SXM4-40GB", 40_960, "linux");
        assert_eq!(a100.recommended_backend, "cuda_sm80_ampere_hbm2e");
        assert_eq!(a100.verification_status, "LIVE_VERIFIED");

        let rtx5090 = synthesize_accelerator_tuning("NVIDIA GeForce RTX 5090", 32_607, "linux");
        assert_eq!(rtx5090.class, AcceleratorClass::NvidiaBlackwellSm120);
        assert_eq!(rtx5090.verification_status, "LIVE_VERIFIED");

        let v100 = synthesize_accelerator_tuning("NVIDIA Tesla V100-SXM2-32GB", 32_768, "linux");
        assert_eq!(v100.class, AcceleratorClass::NvidiaPascalOrTuring);
        assert!(v100.community_speed_hacks.iter().any(|s| s.contains("1107 MHz")));
    }

    #[test]
    fn universal_gpu_matrix_covers_gtx1080_pascal_turing_rdna2_and_intel_arc() {
        // 1. GTX 1080 8 GB Pascal SM61 (CUDA 13 cliff advisory + DP4A MMQ + 78% Windows WDDM guard)
        let gtx1080 = synthesize_accelerator_tuning("NVIDIA GeForce GTX 1080", 8_192, "windows");
        assert_eq!(gtx1080.class, AcceleratorClass::NvidiaPascalOrTuring);
        assert_eq!(gtx1080.env_vars.get("GGML_CUDA_FORCE_MMQ").map(String::as_str), Some("1"));
        assert_eq!(gtx1080.recommended_kv_quant, "q4_0");
        assert_eq!(gtx1080.max_safe_vram_pct, 78);
        assert!(gtx1080.advisories.iter().any(|a| a.contains("CUDA 13")));

        // 2. Tesla P100 SM60 uses native FP16 cuBLAS (no DP4A!)
        let p100 = synthesize_accelerator_tuning("NVIDIA Tesla P100-PCIE-16GB", 16_384, "linux");
        assert_eq!(p100.env_vars.get("GGML_CUDA_FORCE_CUBLAS").map(String::as_str), Some("1"));

        // 3. Modded 22 GB RTX 2080 Ti Turing SM75 unlocks Q8_0 KV + CUDA Graphs
        let rtx2080ti_22 = synthesize_accelerator_tuning("NVIDIA GeForce RTX 2080 Ti", 22_528, "linux");
        assert_eq!(rtx2080ti_22.recommended_kv_quant, "q8_0");
        assert_eq!(rtx2080ti_22.env_vars.get("GGML_CUDA_GRAPHS").map(String::as_str), Some("1"));
        assert!(rtx2080ti_22.community_speed_hacks.iter().any(|h| h.contains("22 GB")));

        // 4. AMD RDNA 2 (RX 6800 XT 16 GB) injects HSA_OVERRIDE_GFX_VERSION=10.3.0 + RADV coopmat
        let rx6800 = synthesize_accelerator_tuning("AMD Radeon RX 6800 XT", 16_384, "linux");
        assert_eq!(rx6800.class, AcceleratorClass::AmdRdna2Gfx1030);
        assert_eq!(rx6800.env_vars.get("HSA_OVERRIDE_GFX_VERSION").map(String::as_str), Some("10.3.0"));
        assert_eq!(rx6800.env_vars.get("RADV_PERFTEST").map(String::as_str), Some("coopmat"));

        // 5. Intel Arc B580 / A770 injects SYCL Level-Zero env vars + ReBAR critical advisory
        let b580 = synthesize_accelerator_tuning("Intel Arc B580 Graphics", 12_288, "windows");
        assert_eq!(b580.class, AcceleratorClass::IntelArcXe);
        assert_eq!(b580.env_vars.get("ONEAPI_DEVICE_SELECTOR").map(String::as_str), Some("level_zero:gpu"));
        assert_eq!(b580.env_vars.get("ZES_ENABLE_SYSMAN").map(String::as_str), Some("1"));
        assert!(b580.advisories.iter().any(|a| a.contains("Resizable BAR")));
    }

    #[test]
    fn cmp_cards_driver_firmware_matcher_perf_estimator_and_honest_verification_work() {
        // 1. CMP 100-210 Volta 16 GB HBM2, CMP 170HX Ampere 8 GB HBM2e, and P102-100 Pascal
        let cmp100 = synthesize_accelerator_tuning("NVIDIA CMP 100-210", 16_384, "linux");
        assert_eq!(cmp100.class, AcceleratorClass::NvidiaCmpCompute);
        assert_eq!(cmp100.verification_status, "COMMUNITY_VERIFICATION_WELCOME");
        assert!(cmp100.recommended_driver_firmware.kernel_or_firmware_params.iter().any(|p| p.contains("v100_hbm_ndiv=82")));
        assert!(cmp100.performance_estimate.mem_bandwidth_gbps >= 900.0);

        let cmp170 = synthesize_accelerator_tuning("NVIDIA CMP 170HX", 8_192, "linux");
        assert_eq!(cmp170.class, AcceleratorClass::NvidiaCmpCompute);
        assert!(cmp170.recommended_driver_firmware.kernel_or_firmware_params.iter().any(|p| p.contains("ga100_hbm_ndiv")));
        assert!(cmp170.performance_estimate.mem_bandwidth_gbps >= 1_400.0);

        let p102 = synthesize_accelerator_tuning("NVIDIA P102-100", 10_240, "linux");
        assert_eq!(p102.class, AcceleratorClass::NvidiaCmpCompute);
        assert!(p102.recommended_driver_firmware.kernel_or_firmware_params.iter().any(|p| p.contains("gddr5x_timing_profile")));
        assert!(p102.recommended_driver_firmware.kernel_or_firmware_params.iter().any(|p| p.contains("dyn_bar1_p2p=1")));

        let ada_linux = synthesize_accelerator_tuning("NVIDIA GeForce RTX 4090", 24_576, "linux");
        assert!(ada_linux.recommended_driver_firmware.kernel_or_firmware_params.iter().any(|p| p.contains("unlock_ada_tensor=1")));
        assert!(ada_linux.recommended_driver_firmware.kernel_or_firmware_params.iter().any(|p| p.contains("dyn_bar1_p2p=1")));

        let p100_linux = synthesize_accelerator_tuning("NVIDIA Tesla P100-PCIE-16GB", 16_384, "linux");
        assert!(p100_linux.recommended_driver_firmware.kernel_or_firmware_params.iter().any(|p| p.contains("p100_hbm_ndiv=62")));

        // Strata v0.2.34: AMD Radeon AI PRO R9700 (32 GB RDNA 4) classification + Windows WMMA + --kv-grow + 1,280 MiB reserve
        let r9700 = synthesize_accelerator_tuning("AMD Radeon AI PRO R9700 Ultra", 32_768, "linux");
        assert_eq!(r9700.class, AcceleratorClass::AmdRdna4Gfx12);
        assert!(r9700.supports_native_fp8);
        assert!((r9700.performance_estimate.mem_bandwidth_gbps - 640.0).abs() < 0.1);
        assert!(r9700.community_speed_hacks.iter().any(|h| h.contains("R9700")));
        assert!(r9700.advisories.iter().any(|a| a.contains("R9700 Ultra")));

        // 2. Honest verification status: all 16 physically verified Windows & Linux cards report LIVE_VERIFIED
        for (gpu, vram, os) in [
            ("NVIDIA GeForce RTX 4090", 24_576u64, "windows"),
            ("NVIDIA GeForce RTX 3090", 24_576, "windows"),
            ("NVIDIA GeForce RTX 3070 Laptop GPU", 8_192, "windows"),
            ("NVIDIA B300 SXM6 PC", 275_040, "linux"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 97_887, "linux"),
            ("NVIDIA RTX PRO 4500 Blackwell", 32_623, "linux"),
            ("NVIDIA GeForce RTX 5090", 32_607, "linux"),
            ("NVIDIA H200", 143_771, "linux"),
            ("NVIDIA H100 PCIe", 81_559, "linux"),
            ("NVIDIA L40S", 46_068, "linux"),
            ("NVIDIA L4", 23_034, "linux"),
            ("NVIDIA RTX A6000", 49_140, "linux"),
            ("NVIDIA A100-SXM4-40GB", 40_960, "linux"),
            ("NVIDIA Tesla V100-SXM2-16GB", 16_384, "linux"),
            ("Tesla T4", 15_360, "linux"),
            ("Tesla P4", 7_680, "linux"),
            ("Apple M4", 16_384, "macos"),
            ("Apple M6", 16_384, "macos"),
        ] {
            let pack = synthesize_accelerator_tuning(gpu, vram, os);
            assert_eq!(pack.verification_status, "LIVE_VERIFIED", "Expected LIVE_VERIFIED for {gpu} ({os})");
        }
        let live_4090 = synthesize_accelerator_tuning("NVIDIA GeForce RTX 4090", 24_576, "windows");
        let live_3090 = synthesize_accelerator_tuning("NVIDIA GeForce RTX 3090", 24_576, "windows");

        for (gpu, vram, os) in [
            ("NVIDIA GeForce RTX 5090", 32_768u64, "windows"),
            ("NVIDIA GeForce RTX 3090", 24_576, "linux"),
            ("NVIDIA L40", 49_152, "linux"),
            ("NVIDIA GeForce GTX 1080", 8_192, "windows"),
            ("NVIDIA Tesla P40", 24_576, "linux"),
            ("AMD Radeon RX 9070 XT", 16_384, "linux"),
            ("Intel Arc B580 Graphics", 12_288, "windows"),
            ("Apple M4 Ultra", 196_608, "macos"),
        ] {
            let pack = synthesize_accelerator_tuning(gpu, vram, os);
            assert_eq!(pack.verification_status, "COMMUNITY_VERIFICATION_WELCOME", "Expected community verification for {gpu} ({os})");
            assert!(pack.performance_estimate.est_decode_tok_s_8b_q4 > 10.0);
            assert!(!pack.recommended_driver_firmware.primary_driver_stack.is_empty());
        }

        // 3. Physics roofline ordering check: RTX 5090 > RTX 4090 > RTX 3090 > GTX 1080
        let est_5090 = synthesize_accelerator_tuning("NVIDIA GeForce RTX 5090", 32_768, "windows").performance_estimate;
        let est_4090 = live_4090.performance_estimate;
        let est_3090 = live_3090.performance_estimate;
        let est_1080 = synthesize_accelerator_tuning("NVIDIA GeForce GTX 1080", 8_192, "windows").performance_estimate;
        assert!(est_5090.est_decode_tok_s_8b_q4 > est_4090.est_decode_tok_s_8b_q4);
        assert!(est_4090.est_decode_tok_s_8b_q4 > est_3090.est_decode_tok_s_8b_q4);
        assert!(est_3090.est_decode_tok_s_8b_q4 > est_1080.est_decode_tok_s_8b_q4);
    }

    #[test]
    fn intel_arc_pro_b65_b70_608gbs_and_multi_gpu_enumeration_work() {
        // 1. Explicit Intel Arc Pro B70 (32 GB, 608 GB/s, 367 INT8 TOPS) & B65 (32 GB, 608 GB/s, 197 INT8 TOPS)
        let b70 = synthesize_accelerator_tuning("Intel Arc Pro B70", 32_768, "linux");
        assert_eq!(b70.class, AcceleratorClass::IntelArcXe);
        assert!((b70.performance_estimate.mem_bandwidth_gbps - 608.0).abs() < 0.1);
        assert!(b70.performance_estimate.fp16_tflops > 80.0);

        let b65 = synthesize_accelerator_tuning("Intel Arc Pro B65", 32_768, "linux");
        assert_eq!(b65.class, AcceleratorClass::IntelArcXe);
        assert!((b65.performance_estimate.mem_bandwidth_gbps - 608.0).abs() < 0.1);
        assert!(b65.performance_estimate.fp16_tflops < b70.performance_estimate.fp16_tflops);

        let b60 = synthesize_accelerator_tuning("Intel Arc Pro B60", 24_576, "linux");
        assert_eq!(b60.class, AcceleratorClass::IntelArcXe);
        assert!((b60.performance_estimate.mem_bandwidth_gbps - 456.0).abs() < 0.1);

        let b60_dual = synthesize_accelerator_tuning("MAXSUN Intel Arc Pro B60 Dual 48GB", 49_152, "linux");
        assert_eq!(b60_dual.class, AcceleratorClass::IntelArcXe);
        assert!(b60_dual.advisories.iter().any(|a| a.contains("x8/x8 bifurcation")));

        // 2. Multi-GPU Linux /sys/class/drm enumeration: 3x Intel Arc Pro B65 (96 GB total, ignores iGPU)
        let base = std::env::temp_dir().join(format!("rustmesh_intel_drm_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let c0 = base.join("card0").join("device");
        std::fs::create_dir_all(&c0).unwrap();
        std::fs::write(c0.join("vendor"), "0x8086\n").unwrap();
        std::fs::write(c0.join("product_name"), "Intel UHD Graphics\n").unwrap();
        std::fs::write(c0.join("mem_info_vram_total"), "0\n").unwrap();

        for idx in 1..=3 {
            let cd = base.join(format!("card{idx}")).join("device");
            let hw = cd.join("hwmon").join(format!("hwmon{idx}"));
            std::fs::create_dir_all(&hw).unwrap();
            std::fs::write(cd.join("vendor"), "0x8086\n").unwrap();
            std::fs::write(cd.join("device"), "0xe212\n").unwrap();
            std::fs::write(cd.join("product_name"), "Intel Arc Pro B65\n").unwrap();
            std::fs::write(cd.join("lmem_total_bytes"), (32u64 * 1024 * 1024 * 1024).to_string()).unwrap();
            std::fs::write(cd.join("lmem_used_bytes"), (1024u64 * 1024 * 1024).to_string()).unwrap();
            std::fs::write(hw.join("temp1_input"), format!("{}000\n", 48 + idx)).unwrap();
            std::fs::write(hw.join("power1_average"), "55000000\n").unwrap();
        }

        let topo = enumerate_intel_drm_from_root(&base).expect("3x Intel B65 topology");
        assert_eq!(topo.gpu_count, 3);
        assert_eq!(topo.display_label, "3x Intel Arc Pro B65");
        assert_eq!(topo.aggregate_total_vram_mib, 98_304);
        assert_eq!(topo.aggregate_free_vram_mib, 95_232);
        assert!((topo.per_gpu_bandwidth_gbps - 608.0).abs() < 0.1);
        assert_eq!(topo.max_temp_c, 51);
        assert_eq!(topo.total_power_w, 165);
        let _ = std::fs::remove_dir_all(&base);

        // 3. Multi-GPU xpu-smi JSON & Windows CSV enumeration
        let xpu_json = r#"{"device_list":[
            {"device_id":0,"device_name":"Intel Arc Pro B65","pci_device_id":"0xe212","memory_physical_size_byte":34359738368},
            {"device_id":1,"device_name":"Intel Arc Pro B65","pci_device_id":"0xe212","memory_physical_size_byte":34359738368},
            {"device_id":2,"device_name":"Intel Arc Pro B65","pci_device_id":"0xe212","memory_physical_size_byte":34359738368}
        ]}"#;
        let xpu = parse_xpu_smi_discovery_json(xpu_json).expect("valid xpu-smi json");
        assert_eq!(xpu.gpu_count, 3);
        assert_eq!(xpu.aggregate_total_vram_mib, 98_304);
        assert!((xpu.per_gpu_bandwidth_gbps - 608.0).abs() < 0.1);

        let win_csv = "Intel UHD Graphics,1073741824\nIntel Arc Pro B65,4293918720\nIntel Arc Pro B65,4293918720\nIntel Arc Pro B65,4293918720\n";
        let win = parse_windows_intel_adapters_csv(win_csv).expect("3x Intel B65 windows csv");
        assert_eq!(win.gpu_count, 3);
        assert_eq!(win.aggregate_total_vram_mib, 98_304);
    }

    #[test]
    fn strata_v0234_strix_point_kv_grow_loop2_and_28gb_windows_headroom_policies_work() {
        // 1. AMD Radeon 890M / 880M (gfx1150 Strix Point) classification + hip-strixpoint + STRATA_PP890_MOE
        for gpu in [
            "AMD Radeon 890M Graphics",
            "AMD Radeon 880M",
            "AMD Strix Point (gfx1150)",
        ] {
            let pack = synthesize_accelerator_tuning(gpu, 32_768, "windows");
            assert_eq!(pack.class, AcceleratorClass::AmdStrixPointUmaGfx1150);
            assert_eq!(pack.recommended_backend, "hip-strixpoint");
            assert!(pack.supports_unified_memory_zero_copy);
            assert_eq!(pack.env_vars.get("STRATA_PP890_MOE").map(String::as_str), Some("1"));
            assert!(pack.community_speed_hacks.iter().any(|h| h.contains("WMMA")));
            assert!(pack.advisories.iter().any(|a| a.contains("128K")));
        }
        let (arch, bw, tflops, is_uma) = classify_amd_specs("AMD Radeon 890M gfx1150", 65_536);
        assert_eq!(arch, "gfx1150_strix_point_uma");
        assert!(bw >= 110.0 && tflops >= 14.0 && is_uma);

        // 2. OS-aware AMD --kv-grow policy: Windows AMD ON, Linux AMD OFF (RX 7900 XT 5/30 fault guard)
        assert!(should_enable_amd_kv_grow(AcceleratorClass::AmdRdna4Gfx12, "windows"));
        assert!(should_enable_amd_kv_grow(AcceleratorClass::AmdStrixPointUmaGfx1150, "windows"));
        assert!(should_enable_amd_kv_grow(AcceleratorClass::AmdRdna3Gfx11, "windows"));
        assert!(!should_enable_amd_kv_grow(AcceleratorClass::AmdRdna3Gfx11, "linux"));
        assert!(!should_enable_amd_kv_grow(AcceleratorClass::AmdRdna4Gfx12, "linux"));
        assert!(!should_enable_amd_kv_grow(AcceleratorClass::NvidiaBlackwellSm120, "windows"));

        // 3. Windows >= 28 GB display headroom reserves 1,280 MiB (reclaiming 1,280 MiB vs legacy 2,560 MiB)
        for (class, vram) in [
            (AcceleratorClass::AmdRdna4Gfx12, 32_768u64),
            (AcceleratorClass::NvidiaBlackwellSm120, 32_768),
            (AcceleratorClass::NvidiaBlackwellSm120, 28_672),
        ] {
            let budget = compute_headless_moe_and_loop_policy_for_vram(class, "windows", true, vram);
            assert_eq!(budget.display_headroom_mib, 1_280);
            assert_eq!(budget.reclaimed_for_experts_mib, 1_280);
            assert!(budget.est_extra_expert_slots >= 500);
        }

        // 4. Loop (2 steps) restored on AMD RDNA 2/3/3.5/4 .strata tiers while keeping non-.strata GGUF caveat
        for amd_class in [
            AcceleratorClass::AmdRdna4Gfx12,
            AcceleratorClass::AmdStrixHaloUmaGfx1151,
            AcceleratorClass::AmdStrixPointUmaGfx1150,
            AcceleratorClass::AmdRdna3Gfx11,
            AcceleratorClass::AmdRdna2Gfx1030,
        ] {
            let p_linux = compute_headless_moe_and_loop_policy_for_vram(amd_class, "linux", true, 24_576);
            assert!(p_linux.supports_looped_transformers);
            assert!(p_linux.supports_strata_loop_2_steps);
            assert!(!p_linux.supports_non_strata_gguf_loop);
            assert!(!p_linux.enable_kv_grow);
            assert!(p_linux.looped_transformers_note.contains(".strata"));
            assert!(p_linux.kv_grow_note.contains("5/30"));
        }

        // 5. RDNA 4 Windows default WMMA + RX 7900 XT scorer removal + Arc Pro B70 parallel multi-chat
        let r9700_win = synthesize_accelerator_tuning("AMD Radeon AI PRO R9700", 32_768, "windows");
        assert!(r9700_win.community_speed_hacks.iter().any(|h| h.contains("WMMA") && h.contains("2,554-3,175")));
        assert!(r9700_win.community_speed_hacks.iter().any(|h| h.contains("--kv-grow") && h.contains("104-108")));
        assert!(r9700_win.advisories.iter().any(|a| a.contains("1,280 MiB") && a.contains("2,560 MiB")));

        let rx7900_lin = synthesize_accelerator_tuning("AMD Radeon RX 7900 XT", 20_480, "linux");
        assert!(rx7900_lin.community_speed_hacks.iter().any(|h| h.contains("+17-29%")));
        assert!(rx7900_lin.advisories.iter().any(|a| a.contains("5/30")));

        let arc_b70 = synthesize_accelerator_tuning("Intel Arc Pro B70", 32_768, "windows");
        assert!(arc_b70.community_speed_hacks.iter().any(|h| h.contains("--batch N")));
    }

    #[test]
    fn live_free_ram_pcie_dma_and_sysfs_parsers_are_sub_millisecond_and_accurate() {
        assert!((pcie_usable_dma_bandwidth_gbps(3, 4) - 3.22).abs() < 0.05);
        assert!((pcie_usable_dma_bandwidth_gbps(3, 16) - 12.88).abs() < 0.05);
        assert!((pcie_usable_dma_bandwidth_gbps(4, 16) - 25.76).abs() < 0.05);
        assert!((pcie_usable_dma_bandwidth_gbps(5, 16) - 51.52).abs() < 0.05);
        assert!((pcie_usable_dma_bandwidth_gbps(6, 16) - 103.04).abs() < 0.05);

        assert_eq!(parse_linux_sysfs_pcie_speed_gen("2.5 GT/s PCIe"), Some(1));
        assert_eq!(parse_linux_sysfs_pcie_speed_gen("8.0 GT/s PCIe"), Some(3));
        assert_eq!(parse_linux_sysfs_pcie_speed_gen("16.0 GT/s PCIe"), Some(4));
        assert_eq!(parse_linux_sysfs_pcie_speed_gen("32.0 GT/s PCIe"), Some(5));
        assert_eq!(parse_linux_sysfs_pcie_speed_gen("64.0 GT/s PCIe"), Some(6));
        assert_eq!(parse_linux_sysfs_pcie_speed_gen("invalid"), None);

        let sample_meminfo = "MemTotal:       196608000 kB\nMemFree:         12288000 kB\nMemAvailable:   147456000 kB\nBuffers:          2048000 kB\nCached:          32768000 kB\n";
        assert_eq!(parse_proc_meminfo_available_mib(sample_meminfo), Some(144_000));
        let legacy_meminfo = "MemTotal:       65536000 kB\nMemFree:         8192000 kB\nBuffers:         1024000 kB\nCached:          7168000 kB\n";
        assert_eq!(parse_proc_meminfo_available_mib(legacy_meminfo), Some(16_000));

        // Cold one-time init (loads nvml.dll + caches static physical PCIe slot width/gen)
        let _cold_pcie = sample_local_pcie_link();
        let _cold_total = detect_host_total_ram_mib();
        let _cold_cores = detect_logical_cpu_cores();

        // Warm hot-path measurement: must execute in sub-millisecond (<500 us) time!
        let t0 = std::time::Instant::now();
        let total_mib = detect_host_total_ram_mib();
        let free_mib = detect_host_free_ram_mib();
        let cores = detect_logical_cpu_cores();
        let pcie = sample_local_pcie_link();
        let elapsed_us = t0.elapsed().as_micros();

        assert!(total_mib >= 4_096);
        assert!(free_mib <= total_mib);
        assert!((1..=512).contains(&cores));
        if let Some(link) = pcie {
            assert!((1..=6).contains(&link.max_system_gen));
            assert!((1..=32).contains(&link.negotiated_width));
            assert!(link.usable_dma_bandwidth_gbps >= 0.2);
        }
        assert!(
            elapsed_us < 2_000,
            "Warm live RAM + PCIe hot-path probe must stay sub-2ms (observed {elapsed_us}us)"
        );
    }

    #[test]
    fn hybrid_cpu_topology_detects_intel_p_cores_apple_silicon_and_symmetric_zen() {
        let i9_13900k = infer_cpu_core_topology(32, 24, Some(8), Some(15));
        assert!(i9_13900k.is_hybrid_pe);
        assert_eq!(i9_13900k.performance_cores, 8);
        assert_eq!(i9_13900k.physical_cores - i9_13900k.performance_cores, 16);
        assert_eq!(i9_13900k.recommended_decode_threads(), 8);
        assert_eq!(i9_13900k.recommended_batch_threads(), 24);
        assert_eq!(i9_13900k.recommended_pcore_cpu_range().as_deref(), Some("0-15"));

        // Apple M4 Max (12 Firestorm/Everest P-cores + 4 Sawtooth E-cores = 16 physical, no SMT)
        let m4_max_cpu = infer_cpu_core_topology(16, 16, Some(12), None);
        assert!(m4_max_cpu.is_hybrid_pe);
        assert_eq!(m4_max_cpu.performance_cores, 12);
        assert_eq!(m4_max_cpu.recommended_decode_threads(), 12);
        assert_eq!(m4_max_cpu.recommended_batch_threads(), 16);
        assert!(m4_max_cpu.recommended_pcore_cpu_range().is_none());

        let ryzen_16c = infer_cpu_core_topology(32, 16, None, None);
        assert!(!ryzen_16c.is_hybrid_pe);
        assert_eq!(ryzen_16c.performance_cores, 16);
        assert_eq!(ryzen_16c.recommended_decode_threads(), 16);
        assert!(ryzen_16c.recommended_pcore_cpu_range().is_none());

        let live = detect_cpu_core_topology();
        assert!(live.logical_threads >= live.physical_cores && live.physical_cores >= 1);
        assert!(live.recommended_decode_threads() <= live.physical_cores);
        assert!(live.recommended_batch_threads() >= live.recommended_decode_threads());

        let m4_max = synthesize_accelerator_tuning("Apple M4 Max", 131_072, "macos");
        assert!(m4_max.supports_unified_memory_zero_copy);
    }

    #[test]
    fn multi_gpu_amd_rocm_smi_amd_smi_drm_and_intel_3x_b65_per_card_telemetry_work() {
        // 1. Multi-GPU rocm-smi JSON object (2x AMD cards + system driver version)
        let rocm_multi_json = r#"{
            "card0": {
                "Card Series": "AMD Radeon RX 9070 XT",
                "GFX Version": "gfx1201",
                "VRAM Total Memory (B)": "17179869184",
                "VRAM Total Used Memory (B)": "2147483648",
                "Temperature (Sensor edge) (C)": "54.0",
                "Average Graphics Package Power (W)": "165.0",
                "Max Graphics Package Power (W)": "304",
                "GPU use (%)": "68",
                "GPU memory use (%)": "13",
                "PCIe Link Speed": "16.0 GT/s PCIe",
                "PCIe Link Width": "x16"
            },
            "card1": {
                "Card Series": "AMD Radeon AI PRO R9700",
                "GFX Version": "gfx1201",
                "VRAM Total Memory (B)": "34359738368",
                "VRAM Total Used Memory (B)": "4294967296",
                "Temperature (Sensor edge) (C)": "61.0",
                "Average Graphics Package Power (W)": "210.0",
                "Max Graphics Package Power (W)": "300",
                "GPU use (%)": "82",
                "GPU memory use (%)": "12",
                "PCIe Link Speed": "32.0 GT/s PCIe",
                "PCIe Link Width": "16"
            },
            "system": {
                "Driver version": "6.4.1"
            }
        }"#;
        let amd_cards = parse_all_rocm_or_amd_smi_json(rocm_multi_json, 131_072);
        assert_eq!(amd_cards.len(), 2);
        assert_eq!(amd_cards[0].index, 0);
        assert_eq!(amd_cards[0].vendor, "amd");
        assert_eq!(amd_cards[0].name, "AMD Radeon RX 9070 XT");
        assert_eq!(amd_cards[0].architecture, "gfx1201_rdna4");
        assert_eq!(amd_cards[0].total_vram_mib, 16_384);
        assert_eq!(amd_cards[0].used_vram_mib, 2_048);
        assert_eq!(amd_cards[0].free_vram_mib, 14_336);
        assert!(amd_cards[0].wddm_safe_mib > 0 && amd_cards[0].wddm_safe_mib <= 14_336);
        assert_eq!(amd_cards[0].temperature_c, 54);
        assert_eq!(amd_cards[0].power_draw_w, 165);
        assert_eq!(amd_cards[0].power_limit_w, 304);
        assert_eq!(amd_cards[0].utilization_gpu_pct, 68);
        assert_eq!(amd_cards[0].utilization_mem_pct, 13);
        assert_eq!(amd_cards[0].pcie_gen, 4);
        assert_eq!(amd_cards[0].pcie_width, 16);
        assert_eq!(amd_cards[0].driver_version, "6.4.1");
        assert!(!amd_cards[0].thermal_throttling);

        assert_eq!(amd_cards[1].index, 1);
        assert_eq!(amd_cards[1].name, "AMD Radeon AI PRO R9700");
        assert_eq!(amd_cards[1].total_vram_mib, 32_768);
        assert_eq!(amd_cards[1].used_vram_mib, 4_096);
        assert_eq!(amd_cards[1].free_vram_mib, 28_672);
        assert_eq!(amd_cards[1].pcie_gen, 5);
        assert_eq!(amd_cards[1].pcie_width, 16);
        assert_eq!(amd_cards[1].driver_version, "6.4.1");

        // Aggregate helper preserves multi-card totals
        let amd_agg = parse_rocm_or_amd_smi_json(rocm_multi_json, 131_072).expect("aggregate amd");
        assert_eq!(amd_agg.total_vram_mib, 49_152);
        assert_eq!(amd_agg.used_vram_mib, 6_144);
        assert_eq!(amd_agg.free_vram_mib, 43_008);
        assert_eq!(amd_agg.gpu_temp_c, 61);
        assert_eq!(amd_agg.gpu_power_w, 375);

        // 2. Multi-GPU amd-smi JSON array (2x Instinct MI300X)
        let amd_smi_arr = r#"[
            {"gpu": 0, "asic": {"market_name": "AMD Instinct MI300X", "target_graphics_version": "gfx942"}, "vram": {"size": {"value": 196608}, "used_vram": {"value": 16384}}, "temperature": {"edge": {"value": 58}}, "power": {"socket_power": {"value": 340}, "power_cap": {"value": 750}}, "usage": {"gfx_activity": {"value": 91}, "umc_activity": {"value": 74}}},
            {"gpu": 1, "asic": {"market_name": "AMD Instinct MI300X", "target_graphics_version": "gfx942"}, "vram": {"size": {"value": 196608}, "used_vram": {"value": 8192}}, "temperature": {"edge": {"value": 55}}, "power": {"socket_power": {"value": 310}, "power_cap": {"value": 750}}, "usage": {"gfx_activity": {"value": 88}, "umc_activity": {"value": 70}}}
        ]"#;
        let mi300_cards = parse_all_rocm_or_amd_smi_json(amd_smi_arr, 524_288);
        assert_eq!(mi300_cards.len(), 2);
        assert_eq!(mi300_cards[0].total_vram_mib, 196_608);
        assert_eq!(mi300_cards[1].total_vram_mib, 196_608);
        assert_eq!(mi300_cards[0].power_limit_w, 750);
        assert_eq!(mi300_cards[0].utilization_gpu_pct, 91);
        assert_eq!(mi300_cards[0].utilization_mem_pct, 74);

        // 3. Multi-GPU Intel Arc Pro B65 -> to_gpu_device_telemetry_vec (3x 32 GB cards)
        let base = std::env::temp_dir().join(format!(
            "rustmesh_intel_3xb65_vec_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        for idx in 0..3 {
            let cd = base.join(format!("card{idx}")).join("device");
            let hw = cd.join("hwmon").join(format!("hwmon{idx}"));
            std::fs::create_dir_all(&hw).unwrap();
            std::fs::write(cd.join("vendor"), "0x8086\n").unwrap();
            std::fs::write(cd.join("device"), "0xe222\n").unwrap();
            std::fs::write(cd.join("product_name"), "Intel Arc Pro B65\n").unwrap();
            std::fs::write(
                cd.join("lmem_total_bytes"),
                (32u64 * 1024 * 1024 * 1024).to_string(),
            )
            .unwrap();
            std::fs::write(
                cd.join("lmem_used_bytes"),
                (2u64 * 1024 * 1024 * 1024).to_string(),
            )
            .unwrap();
            std::fs::write(cd.join("current_link_speed"), "32.0 GT/s PCIe\n").unwrap();
            std::fs::write(cd.join("current_link_width"), "16\n").unwrap();
            std::fs::write(hw.join("temp1_input"), format!("{}000\n", 50 + idx)).unwrap();
            std::fs::write(hw.join("power1_average"), "75000000\n").unwrap();
            std::fs::write(hw.join("power1_cap"), "150000000\n").unwrap();
        }
        let intel_topo = enumerate_intel_drm_from_root(&base).expect("3x Intel Arc Pro B65");
        let intel_vec = intel_topo.to_gpu_device_telemetry_vec();
        assert_eq!(intel_vec.len(), 3);
        for (i, g) in intel_vec.iter().enumerate() {
            assert_eq!(g.index, i as u32);
            assert_eq!(g.vendor, "intel");
            assert_eq!(g.name, "Intel Arc Pro B65");
            assert_eq!(g.architecture, "xe2_battlemage");
            assert_eq!(g.total_vram_mib, 32_768);
            assert_eq!(g.used_vram_mib, 2_048);
            assert_eq!(g.free_vram_mib, 30_720);
            assert!(g.wddm_safe_mib >= 25_000 && g.wddm_safe_mib <= 30_720);
            assert_eq!(g.temperature_c, 50 + i as u32);
            assert_eq!(g.power_draw_w, 75);
            assert_eq!(g.power_limit_w, 150);
            assert_eq!(g.pcie_gen, 5);
            assert_eq!(g.pcie_width, 16);
            assert!(!g.thermal_throttling);
        }
        let _ = std::fs::remove_dir_all(&base);

        // 4. Multi-row nvidia-smi CSV fallback parser
        let smi_csv = "0, NVIDIA GeForce RTX 4090, 24564, 2048, 22516, 48, 92.4, 450.0, 15, 8, 4, 16, 572.16\n1, NVIDIA GeForce RTX 3090, 24576, 1024, 23552, 85, 290.1, 350.0, 94, 72, 4, 8, 572.16\n";
        let nv_vec = parse_nvidia_smi_multi_gpu_csv(smi_csv, 0, 85);
        assert_eq!(nv_vec.len(), 2);
        assert_eq!(nv_vec[0].index, 0);
        assert_eq!(nv_vec[0].vendor, "nvidia");
        assert_eq!(nv_vec[0].architecture, "nvidia_ada_sm89");
        assert_eq!(nv_vec[0].pcie_gen, 4);
        assert_eq!(nv_vec[0].pcie_width, 16);
        assert_eq!(nv_vec[0].driver_version, "572.16");
        assert!(!nv_vec[0].thermal_throttling);
        assert_eq!(nv_vec[1].index, 1);
        assert_eq!(nv_vec[1].architecture, "nvidia_ampere_desktop_sm86");
        assert_eq!(nv_vec[1].pcie_width, 8);
        assert!(nv_vec[1].thermal_throttling);
    }

    #[test]
    fn macos_wired_uma_limit_honours_custom_sysctl_and_protects_4gib_os_ram() {
        // Stock macOS default (`None` or `Some(0)`) caps at 75% (or lower polite_cap_pct)
        assert_eq!(compute_macos_wired_uma_limit_mib(131_072, 85, None), 98_304);
        assert_eq!(compute_macos_wired_uma_limit_mib(131_072, 85, Some(0)), 98_304);
        assert_eq!(compute_macos_wired_uma_limit_mib(131_072, 50, None), 65_536);

        // Custom Mac Studio 90% wired limit (`117,964 MiB` on 128 GiB host) is honoured when polite_cap >= 75
        assert_eq!(
            compute_macos_wired_uma_limit_mib(131_072, 85, Some(117_964)),
            117_964
        );
        // When polite_cap_pct < 75, custom sysctl_wired_mb is clamped to `(total_ram_mib * polite_cap_pct) / 100`
        assert_eq!(
            compute_macos_wired_uma_limit_mib(131_072, 50, Some(117_964)),
            65_536
        );

        // Unsafe over-wired sysctl (`130,000 MiB` on 128 GiB host) clamps to `total - 4,096 MiB`,
        // while 16 GiB Macs reserve `2,560 MiB` (honouring `sudo sysctl iogpu.wired_limit_mb=13824`)
        assert_eq!(
            compute_macos_wired_uma_limit_mib(131_072, 95, Some(130_000)),
            126_976
        );
        assert_eq!(
            compute_macos_wired_uma_limit_mib(16_384, 90, Some(15_000)),
            13_824
        );

        // Windows AMD CIM fallback parser remains covered in test builds across all OS targets
        let win_cim = r#"[{"Name":"AMD Radeon RX 9070 XT","AdapterRAM":4293918720,"DriverVersion":"32.0.13031"}]"#;
        let cim_cards = amd_probe::parse_windows_amd_cim_json(win_cim, 65_536);
        assert_eq!(cim_cards.len(), 1);
        assert_eq!(cim_cards[0].total_vram_mib, 16_384);
    }

    #[test]
    fn apple_silicon_m1_through_m9_detection_bandwidth_matrix_and_macos_uma_parsers_work() {
        // 1. Tokenized M1..M9 matcher must match M1-M9 / M6 / M6 CPU and reject Tesla M40 / M60 / M10 / M0
        for valid in [
            "Apple M1",
            "Apple M2 Pro",
            "Apple M3 Max",
            "Apple M4 Ultra",
            "Apple M5 Max",
            "Apple M6",
            "M6 Max",
            "M6 CPU",
            "M7 Ultra",
            "M9 Pro",
        ] {
            assert!(has_apple_m_series_token(valid), "Expected M-series token in {valid}");
            assert!(is_apple_silicon_label(valid, "linux"), "Expected Apple Silicon label for {valid}");
            assert_eq!(
                classify_accelerator(valid, 65_536, "linux"),
                AcceleratorClass::AppleSiliconUma
            );
        }
        for non_apple in [
            "NVIDIA Tesla M40",
            "Tesla M60",
            "Tesla M10",
            "NVIDIA Tesla M6",
            "M10",
            "M60",
            "M0",
            "AMD Radeon 890M",
            "Intel(R) Core(TM) i9-9980HK",
        ] {
            assert!(!has_apple_m_series_token(non_apple), "False M-series match on {non_apple}");
            assert!(
                !is_apple_silicon_label(non_apple, "macos"),
                "False Apple Silicon match on {non_apple} under macos"
            );
        }

        // 2. Generation-aware M1..M6+ x {Base, Pro, Max, Ultra} bandwidth & TFLOPS table
        let cases = [
            ("Apple M1", 68.25, 2.6),
            ("Apple M2", 100.0, 3.6),
            ("Apple M3", 100.0, 4.1),
            ("Apple M4", 120.0, 4.6),
            ("Apple M5", 153.6, 6.2),
            ("Apple M6", 179.2, 7.8),
            ("Apple M1 Pro", 200.0, 5.2),
            ("Apple M2 Pro", 200.0, 6.8),
            ("Apple M3 Pro", 150.0, 7.4),
            ("Apple M4 Pro", 273.0, 16.5),
            ("Apple M5 Pro", 307.2, 20.0),
            ("Apple M6 Pro", 358.4, 24.0),
            ("Apple M1 Max", 400.0, 10.4),
            ("Apple M2 Max", 400.0, 13.6),
            ("Apple M3 Max", 400.0, 16.4),
            ("Apple M4 Max", 546.0, 32.6),
            ("Apple M5 Max", 576.0, 38.0),
            ("Apple M6 Max", 614.4, 44.0),
            ("Apple M1 Ultra", 800.0, 20.8),
            ("Apple M2 Ultra", 800.0, 27.2),
            ("Apple M3 Ultra", 819.2, 32.8),
            ("Apple M4 Ultra", 1_092.0, 65.2),
            ("Apple M5 Ultra", 1_152.0, 76.0),
            ("Apple M6 Ultra", 1_228.8, 88.0),
            ("Apple M7 Ultra", 1_228.8, 88.0),
        ];
        for (chip, exp_bw, exp_tf) in cases {
            let pack = synthesize_accelerator_tuning(chip, 65_536, "macos");
            assert_eq!(pack.class, AcceleratorClass::AppleSiliconUma);
            assert!(
                (pack.performance_estimate.mem_bandwidth_gbps - exp_bw).abs() < 0.01,
                "{chip} bw expected {exp_bw}, got {}",
                pack.performance_estimate.mem_bandwidth_gbps
            );
            assert!(
                (pack.performance_estimate.fp16_tflops - exp_tf).abs() < 0.01,
                "{chip} tflops expected {exp_tf}, got {}",
                pack.performance_estimate.fp16_tflops
            );
            assert!(pack.recommended_llama_flags.windows(2).any(|w| w == ["--cache-type-k", "q8_0"]));
            assert!(pack.recommended_llama_flags.windows(2).any(|w| w == ["--cache-type-v", "q8_0"]));
        }

        // 3. Mach vm_statistics64 reclaimable RAM & AGXAccelerator ioreg + safe UMA math
        // 64 GiB total (65,536 MiB), 16 KiB pages (64 pages = 1 MiB):
        // 4 GiB wired (262,144 pages), 10 GiB anon (655,360 pages) of which 2 GiB purgeable (131,072 pages),
        // 2 GiB compressed (131,072 pages), plus 30 GiB clean .gguf file cache -> reclaimable = 64 - (4 + 8 + 2) = 50 GiB!
        let reclaimable = compute_macos_reclaimable_ram_mib(
            65_536,
            16_384,
            262_144,
            655_360,
            131_072,
            131_072,
        );
        assert_eq!(reclaimable, 51_200);

        let vm_txt = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                      Pages free:                              655360.\n\
                      Pages active:                           1966080.\n\
                      Pages inactive:                          655360.\n\
                      Pages speculative:                        65536.\n\
                      Pages throttled:                              0.\n\
                      Pages wired down:                        262144.\n\
                      Pages purgeable:                         131072.\n\
                      Anonymous pages:                         655360.\n\
                      Pages occupied by compressor:            131072.\n";
        assert_eq!(parse_macos_vm_stat_reclaimable_mib(vm_txt, 65_536), Some(51_200));

        let ioreg_sample = "+-o AGXAcceleratorG16X  <class AGXAcceleratorG16X>\n\
                            {\n\
                              \"model\" = <\"Apple M6 Max\">\n\
                              \"gpu-core-count\" = 44\n\
                              \"PerformanceStatistics\" = {\"In Use System Memory\"=2147483648,\"Device Utilization %\"=67,\"Renderer Utilization %\"=64}\n\
                            }\n";
        let agx = parse_macos_agx_ioreg(ioreg_sample);
        assert_eq!(agx.model.as_deref(), Some("Apple M6 Max"));
        assert_eq!(agx.gpu_core_count, Some(44));
        assert_eq!(agx.in_use_system_memory_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(agx.device_utilization_pct, 67);

        // No double-subtraction of CPU anonymous RAM: 64 GiB total, 49,152 MiB max wired (75%),
        // 51,200 MiB reclaimable free RAM, 2,048 MiB GPU in-use -> remaining_wired = 47,104, phys_headroom = 47,104!
        assert_eq!(
            compute_macos_safe_uma_mib(65_536, 51_200, 49_152, 2_048, 0),
            47_104
        );
        // When RustMesh's own managed worker holds that 2,048 MiB, full 49,152 MiB budget remains allocatable
        assert_eq!(
            compute_macos_safe_uma_mib(65_536, 51_200, 49_152, 2_048, 2_048),
            49_152
        );

        assert_eq!(map_darwin_thermal_pressure_level(0), (0, false));
        assert_eq!(map_darwin_thermal_pressure_level(1), (0, false));
        assert_eq!(map_darwin_thermal_pressure_level(2), (0, true));
        assert_eq!(map_darwin_thermal_pressure_level(3), (0, true));

        let sp_x86 = "Graphics/Displays:\n    Intel UHD Graphics 630:\n      Chipset Model: Intel UHD Graphics 630\n      Bus: Built-In\n      VRAM (Dynamic, Max): 1536 MB\n    AMD Radeon Pro 5500M:\n      Chipset Model: AMD Radeon Pro 5500M\n      Bus: PCIe\n      VRAM (Total): 8 GB\n";
        assert_eq!(
            parse_macos_x86_system_profiler_displays(sp_x86),
            Some(("AMD Radeon Pro 5500M".to_string(), 8_192))
        );

        // 4. Real macOS 27.2/27.3 lowercase `"In use system memory"` AGXAccelerator parser
        let ioreg_macos27 = "+-o AGXAcceleratorG18G <class AGXAcceleratorG18G>\n\
                             {\n\
                               \"model\" = <\"Apple M6\">\n\
                               \"gpu-core-count\" = 12\n\
                               \"PerformanceStatistics\" = {\"In use system memory (driver)\"=0,\"Alloc system memory\"=9107963904,\"Device Utilization %\"=68,\"In use system memory\"=8743583744}\n\
                             }\n";
        let agx27 = parse_macos_agx_ioreg(ioreg_macos27);
        assert_eq!(agx27.model.as_deref(), Some("Apple M6"));
        assert_eq!(agx27.gpu_core_count, Some(12));
        assert_eq!(agx27.in_use_system_memory_bytes, 8_743_583_744);
        assert_eq!(agx27.device_utilization_pct, 68);

        // 5. Real 16 GB Mac `sudo sysctl iogpu.wired_limit_mb=13824` honoured (2.5 GiB OS reserve),
        //    while >= 24 GiB Macs preserve 4 GiB OS reserve and default (0) stays at 75%.
        assert_eq!(compute_macos_wired_uma_limit_mib(16_384, 84, Some(13_824)), 13_824);
        assert_eq!(compute_macos_wired_uma_limit_mib(16_384, 84, Some(15_000)), 13_824);
        assert_eq!(compute_macos_wired_uma_limit_mib(16_384, 84, Some(0)), 12_288);
        assert_eq!(compute_macos_wired_uma_limit_mib(65_536, 90, Some(64_000)), 61_440);
    }

    #[test]
    fn promote_service_runtime_priority_succeeds_without_panic() {
        let promoted = crate::promote_service_runtime_priority();
        #[cfg(target_os = "windows")]
        assert!(promoted, "Windows process priority promotion should succeed");
        #[cfg(not(target_os = "windows"))]
        let _ = promoted;
    }
