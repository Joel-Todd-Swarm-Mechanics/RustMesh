//! Hardware kernel capability tuples (`QuixiCore` QAL-001 conformance) and
//! community GPU acceleration / budget unlocked hardware catalogs.

use serde::{Deserialize, Serialize};

/// Maps a hardware accelerator architecture to its admitted `QuixiCore` kernel capability tuple,
/// strictly enforcing `QAL-001` (`quixicore-cpu` unlicensed revision blocked!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuixiCoreKernelTuple {
    pub component_id: String,
    pub architecture_family: String,
    pub admitted: bool,
    pub quant_gemv_kernel: String,
    pub attention_kernel: String,
    pub kv_transfer_format: String,
    pub blocker: Option<String>,
}

pub fn select_quixicore_hardware_kernel_tuple(gpu_or_device_model: &str) -> QuixiCoreKernelTuple {
    let low = gpu_or_device_model.to_ascii_lowercase();
    let is_apple = rustmesh_hw::is_apple_silicon_label(gpu_or_device_model, "")
        || (!low.contains("nvidia")
            && !low.contains("tesla")
            && !low.contains("geforce")
            && !low.contains("amd")
            && low.contains("metal"));
    if low.contains("cpu") && !is_apple {
        return QuixiCoreKernelTuple {
            component_id: "quixicore-cpu".to_string(),
            architecture_family: "x86_64_or_arm64_cpu".to_string(),
            admitted: false,
            quant_gemv_kernel: "blocked".to_string(),
            attention_kernel: "blocked".to_string(),
            kv_transfer_format: "none".to_string(),
            blocker: Some("quixicore_cpu_revision_38df0159_quarantined_missing_root_licence_qal001".to_string()),
        };
    }
    if low.contains("5090")
        || low.contains("5080")
        || low.contains("5070")
        || low.contains("5060")
        || low.contains("pro 6000")
        || low.contains("b200")
        || low.contains("blackwell")
    {
        QuixiCoreKernelTuple {
            component_id: "quixicore-cuda".to_string(),
            architecture_family: "nvidia_blackwell_sm120".to_string(),
            admitted: true,
            quant_gemv_kernel: "flashinfer_cutlass_nvfp4_sm120_v2".to_string(),
            attention_kernel: "flash_attn3_fp8_paged_radix_sm120".to_string(),
            kv_transfer_format: "fp8_e4m3_or_turboquant_3bit".to_string(),
            blocker: None,
        }
    } else if low.contains("4090") || low.contains("4080") || low.contains("4070") || low.contains("l40") || low.contains("ada") {
        QuixiCoreKernelTuple {
            component_id: "quixicore-cuda".to_string(),
            architecture_family: "nvidia_ada_sm89".to_string(),
            admitted: true,
            quant_gemv_kernel: "quixi_sm89_fp8_q4k_mmq_v1".to_string(),
            attention_kernel: "flash_attn2_paged_radix_sm89".to_string(),
            kv_transfer_format: "fp8_e4m3_block64".to_string(),
            blocker: None,
        }
    } else if (low.contains("3070") || low.contains("3060") || low.contains("3080"))
        && (low.contains("laptop") || low.contains("mobile") || low.contains("max-q"))
    {
        QuixiCoreKernelTuple {
            component_id: "quixicore-cuda".to_string(),
            architecture_family: "nvidia_ampere_mobile_sm86_8gb".to_string(),
            admitted: true,
            quant_gemv_kernel: "quixi_sm86_mobile_iq4xs_mmq_v2".to_string(),
            attention_kernel: "flash_attn2_ub512_wddm_guarded_sm86".to_string(),
            kv_transfer_format: "q4_0_or_basinkv_nvfp4".to_string(),
            blocker: None,
        }
    } else if low.contains("3090") || low.contains("3080") || low.contains("3070") || low.contains("3060") || low.contains("a100") || low.contains("ampere") {
        QuixiCoreKernelTuple {
            component_id: "quixicore-cuda".to_string(),
            architecture_family: "nvidia_ampere_sm86_sm80".to_string(),
            admitted: true,
            quant_gemv_kernel: "quixi_sm86_bf16_q4k_mmq_v1".to_string(),
            attention_kernel: "flash_attn2_paged_radix_sm86".to_string(),
            kv_transfer_format: "q8_0_block64".to_string(),
            blocker: None,
        }
    } else if low.contains("p40") || low.contains("p100") || low.contains("1080") || low.contains("pascal") {
        QuixiCoreKernelTuple {
            component_id: "quixicore-cuda".to_string(),
            architecture_family: "nvidia_pascal_sm61_dp4a".to_string(),
            admitted: true,
            quant_gemv_kernel: "ik_dp4a_int8_iq4nl_repack_sm61".to_string(),
            attention_kernel: "tiled_paged_attn_sm61".to_string(),
            kv_transfer_format: "q8_0_block64".to_string(),
            blocker: None,
        }
    } else if is_apple {
        QuixiCoreKernelTuple {
            component_id: "quixicore-metal".to_string(),
            architecture_family: "apple_silicon_metal_uma".to_string(),
            admitted: true,
            quant_gemv_kernel: "quixi_metal_simdgroup_q4k_v1".to_string(),
            attention_kernel: "metal_flash_paged_radix".to_string(),
            kv_transfer_format: "fp16_uma_zero_copy".to_string(),
            blocker: None,
        }
    } else if low.contains("mi355") || low.contains("mi350") || low.contains("gfx950") {
        QuixiCoreKernelTuple {
            component_id: "quixicore-rocm".to_string(),
            architecture_family: "amd_cdna4_gfx950_fp4".to_string(),
            admitted: true,
            quant_gemv_kernel: "aiter_hipblaslt_mfma_fp4_gfx950".to_string(),
            attention_kernel: "ck_flash_attn3_paged_gfx950".to_string(),
            kv_transfer_format: "fp8_e4m3_or_fp4_hbm3e".to_string(),
            blocker: None,
        }
    } else if low.contains("mi325") || low.contains("mi300") || low.contains("gfx942") {
        QuixiCoreKernelTuple {
            component_id: "quixicore-rocm".to_string(),
            architecture_family: "amd_cdna3_gfx942_hbm3".to_string(),
            admitted: true,
            quant_gemv_kernel: "aiter_hipblaslt_mfma_fp8_gfx942".to_string(),
            attention_kernel: "ck_flash_attn_paged_gfx942".to_string(),
            kv_transfer_format: "fp8_e4m3_block64".to_string(),
            blocker: None,
        }
    } else if low.contains("8060s")
        || low.contains("8050s")
        || low.contains("ryzen ai max")
        || low.contains("strix halo")
        || low.contains("gfx1151")
    {
        QuixiCoreKernelTuple {
            component_id: "quixicore-rocm".to_string(),
            architecture_family: "amd_strix_halo_gfx1151_uma".to_string(),
            admitted: true,
            quant_gemv_kernel: "rocm7_hipblaslt_uma_q4k_gfx1151".to_string(),
            attention_kernel: "rocwmma_flash_attn_uma_gfx1151".to_string(),
            kv_transfer_format: "q8_0_uma_zero_copy".to_string(),
            blocker: None,
        }
    } else if low.contains("r9700")
        || low.contains("9070")
        || low.contains("9060")
        || low.contains("gfx120")
        || low.contains("rdna 4")
    {
        QuixiCoreKernelTuple {
            component_id: "quixicore-rocm".to_string(),
            architecture_family: "amd_rdna4_gfx1201_fp8".to_string(),
            admitted: true,
            quant_gemv_kernel: "rocm7_hipblaslt_wmma_fp8_or_vulkan_coopmat_gfx12".to_string(),
            attention_kernel: "rocwmma_or_radv_coopmat_fattn_gfx12".to_string(),
            kv_transfer_format: "fp8_e4m3_or_q8_0".to_string(),
            blocker: None,
        }
    } else if low.contains("7900")
        || low.contains("w7900")
        || low.contains("7800")
        || low.contains("gfx110")
        || low.contains("rocm")
        || low.contains("amd")
        || low.contains("radeon")
    {
        QuixiCoreKernelTuple {
            component_id: "quixicore-rocm".to_string(),
            architecture_family: "amd_rdna3_cdna_hip".to_string(),
            admitted: true,
            quant_gemv_kernel: "hipblaslt_wmma_q4k_mmq_gfx11".to_string(),
            attention_kernel: "rocwmma_flash_paged_radix".to_string(),
            kv_transfer_format: "q8_0_block64".to_string(),
            blocker: None,
        }
    } else if low.contains("intel")
        || low.contains("arc ")
        || low.contains("arc pro")
        || low.contains("battlemage")
        || low.contains("alchemist")
        || low.contains("b580")
        || low.contains("b570")
        || low.contains("b60")
        || low.contains("b65")
        || low.contains("b70")
        || low.contains("a770")
        || low.contains("a750")
        || low.contains("iris xe")
        || low.contains("uhd ")
        || low.contains("xpu")
    {
        QuixiCoreKernelTuple {
            component_id: "quixicore-xpu".to_string(),
            architecture_family: "intel_xe_arc_vulkan_sycl".to_string(),
            admitted: true,
            quant_gemv_kernel: "vulkan_coopmat_or_sycl_xmx_q4k".to_string(),
            attention_kernel: "vulkan_flash_attn_coopmat".to_string(),
            kv_transfer_format: "q8_0_block64".to_string(),
            blocker: None,
        }
    } else {
        QuixiCoreKernelTuple {
            component_id: "quixicore-cuda".to_string(),
            architecture_family: "nvidia_cuda_generic".to_string(),
            admitted: true,
            quant_gemv_kernel: "quixi_cuda_mmq_generic_v1".to_string(),
            attention_kernel: "paged_radix_cuda".to_string(),
            kv_transfer_format: "q8_0_block64".to_string(),
            blocker: None,
        }
    }
}

/// 2027 Community Low-Level GPU Acceleration & Throughput Hack Recommendation.
/// Captures verified, permissively-licensed direct-GPU optimisations per accelerator class
/// (BAR1 P2P DMA, Thunderbolt 5 RDMA JACCL, TurboQuant 3-bit KV, Marlin/FlashInfer NVFP4,
/// EXL3 Viterbi, ik_llama DP4A, mistral.rs ISQ, CubeCL).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunityGpuAccelProfile {
    pub gpu_family: String,
    pub primary_rust_or_lowlevel_engine: String,
    pub recommended_quant_formats: Vec<String>,
    pub kv_compression_mode: String,
    pub speculative_mode: String,
    pub interconnect_hack_or_fastpath: String,
    pub enabled_community_optimisations: Vec<String>,
}

pub fn recommend_community_gpu_hacks(
    gpu_model: &str,
    os_family: &str,
    has_bar1_p2p: bool,
    has_tb5_rdma: bool,
) -> CommunityGpuAccelProfile {
    let low = gpu_model.to_ascii_lowercase();
    let is_mac = rustmesh_hw::is_apple_silicon_label(gpu_model, os_family);

    if is_mac {
        let fastpath = if has_tb5_rdma {
            "thunderbolt5_rdma_jaccl_sub50us_tensor_parallel".to_string()
        } else {
            "iroh_quic_wired_lan_pipeline_or_llama_server_metal".to_string()
        };
        let mut opts = vec![
            "apple_metal_simdgroup_matmul_75pct_uma_guard".to_string(),
            "mistral_rs_native_metal_isq_paged_attn".to_string(),
            "turboquant_polarquant_qjl_3bit_kv_long_context".to_string(),
        ];
        if has_tb5_rdma {
            opts.push("mlx_jaccl_rdma_en_verbs_zero_copy_tp".to_string());
        }
        return CommunityGpuAccelProfile {
            gpu_family: "apple_silicon_uma".to_string(),
            primary_rust_or_lowlevel_engine: if has_tb5_rdma {
                "mlx_jaccl_apple_silicon".to_string()
            } else {
                "llama_server_metal_or_mistral_rs".to_string()
            },
            recommended_quant_formats: vec!["Q4_K_M".into(), "MLX_4BIT_G64".into(), "IQ4_XS".into()],
            kv_compression_mode: "turboquant_polarquant_qjl_3bit".to_string(),
            speculative_mode: "eagle3_or_native_mtp".to_string(),
            interconnect_hack_or_fastpath: fastpath,
            enabled_community_optimisations: opts,
        };
    }

    if low.contains("5090")
        || low.contains("5080")
        || low.contains("5070")
        || low.contains("5060")
        || low.contains("pro 6000")
        || low.contains("blackwell")
    {
        return CommunityGpuAccelProfile {
            gpu_family: "nvidia_blackwell_sm120".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_sm120_or_flashinfer_vllm".to_string(),
            recommended_quant_formats: vec![
                "NVFP4".into(),
                "MXFP4".into(),
                "Unsloth_UD_IQ4_XS".into(),
                "EXL3".into(),
                "FP8_E4M3".into(),
            ],
            kv_compression_mode: "fp8_e4m3_or_q8_0_hybrid_attention_with_nvfp4_weights".to_string(),
            speculative_mode: "dflash2_block_diffusion_or_eagle3_and_ngram_mod".to_string(),
            interconnect_hack_or_fastpath: if has_bar1_p2p {
                "open_gpu_kernel_modules_bar1_p2p_dma_pcie5".to_string()
            } else {
                "quic_bbr_encrypted_rpc_or_nixl_rocev2".to_string()
            },
            enabled_community_optimisations: vec![
                "blackwell_sm120_native_nvfp4_e2m1_tensor_cores_2x_decode".to_string(),
                "hybrid_fp8_or_q8_0_kv_avoids_packed_nvfp4_prefill_unpack_stall".to_string(),
                "cuda_graphs_zero_wddm_launch_stall_ggml_cuda_graphs_1".to_string(),
                "flash_attention_3_cutlass4_grouped_moe_gemm_sm120".to_string(),
                "dflash2_sagittarius_a_and_eagle3_speculative_decoding".to_string(),
                "ik_llama_split_mode_graph_multi_gpu_tensor_parallel".to_string(),
                "no_legacy_gpu_unlock_required_on_blackwell".to_string(),
            ],
        };
    }

    if low.contains("mi355") || low.contains("mi350") || low.contains("gfx950") {
        return CommunityGpuAccelProfile {
            gpu_family: "amd_cdna4_gfx950_hbm3e_288gb".to_string(),
            primary_rust_or_lowlevel_engine: "vllm_rocm_aiter_or_sglang_rocm".to_string(),
            recommended_quant_formats: vec!["FP4_CDNA4".into(), "FP6".into(), "FP8_E4M3".into(), "BF16".into()],
            kv_compression_mode: "fp8_e4m3_hbm3e_8tbs".to_string(),
            speculative_mode: "eagle3_mtp_or_dflash2".to_string(),
            interconnect_hack_or_fastpath: "infinity_fabric_xgmi_or_rocev2_rdma".to_string(),
            enabled_community_optimisations: vec![
                "amd_cdna4_native_fp4_fp6_mfma_288gb_hbm3e".to_string(),
                "vllm_rocm_use_aiter_1_grouped_moe_gemm".to_string(),
                "rocblas_use_hipblaslt_1_and_ck_flash_attention".to_string(),
                "gpu_max_hw_queues_8_multi_stream_overlap".to_string(),
            ],
        };
    }

    if low.contains("mi325") || low.contains("mi300") || low.contains("gfx942") {
        return CommunityGpuAccelProfile {
            gpu_family: "amd_cdna3_gfx942_hbm3_192gb".to_string(),
            primary_rust_or_lowlevel_engine: "vllm_rocm_aiter_or_llama_server_rocm".to_string(),
            recommended_quant_formats: vec!["FP8_E4M3".into(), "BF16".into(), "Unsloth_UD_IQ4_XS".into()],
            kv_compression_mode: "fp8_e4m3_hbm3_5_3tbs".to_string(),
            speculative_mode: "eagle3_or_ngram_mod_k4v".to_string(),
            interconnect_hack_or_fastpath: "infinity_fabric_or_rocev2_rdma".to_string(),
            enabled_community_optimisations: vec![
                "amd_cdna3_192gb_256gb_hbm3_zero_split_frontier_models".to_string(),
                "vllm_rocm_use_aiter_1_and_torch_rocm_aotriton".to_string(),
                "rocblas_use_hipblaslt_1_ggml_hip_mmq_mfma".to_string(),
            ],
        };
    }

    if low.contains("8060s")
        || low.contains("8050s")
        || low.contains("ryzen ai max")
        || low.contains("strix halo")
        || low.contains("gfx1151")
    {
        return CommunityGpuAccelProfile {
            gpu_family: "amd_strix_halo_gfx1151_128gb_uma".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rocm7_hipblaslt_or_vulkan".to_string(),
            recommended_quant_formats: vec!["Unsloth_UD_IQ4_XS".into(), "Q4_K_M".into(), "IQ3_XXS".into()],
            kv_compression_mode: "q8_0_uma_zero_copy_75pct_guard".to_string(),
            speculative_mode: "dflash2_or_ngram_mod_k4v".to_string(),
            interconnect_hack_or_fastpath: "ggml_hip_uma_1_zero_copy_128gb_lpddr5x_8000".to_string(),
            enabled_community_optimisations: vec![
                "strix_halo_golden_stack_rocm72_rocblas_use_hipblaslt_1".to_string(),
                "ggml_hip_rocwmma_fattn_on_prevents_long_ctx_decay".to_string(),
                "ggml_hip_uma_1_and_linux_amdgpu_gttsize_96gb_112gb_unlock".to_string(),
                "single_node_70b_120b_moe_resident_without_lan_split".to_string(),
                "lemonade_sdk_or_vulkan_coopmat_fallback_on_windows".to_string(),
            ],
        };
    }

    if low.contains("r9700")
        || low.contains("9070")
        || low.contains("9060")
        || low.contains("gfx120")
        || low.contains("rdna 4")
    {
        return CommunityGpuAccelProfile {
            gpu_family: "amd_rdna4_gfx1201_fp8".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_vulkan_coopmat_or_rocm7_hip".to_string(),
            recommended_quant_formats: vec!["FP8_E4M3".into(), "Unsloth_UD_IQ4_XS".into(), "Q4_K_M".into()],
            kv_compression_mode: "q8_0_or_q4_0_16gb_budget".to_string(),
            speculative_mode: "ngram_mod_k4v_or_dflash2".to_string(),
            interconnect_hack_or_fastpath: "radv_perftest_coopmat_or_rocm7_hipblaslt_quic".to_string(),
            enabled_community_optimisations: vec![
                "rdna4_native_fp8_int8_int4_wmma_ai_accelerators".to_string(),
                "vulkan_radv_coopmat_avoids_fp32_container_fallback".to_string(),
                "rocm7_hipblaslt_and_rocwmma_fattn_when_hip_available".to_string(),
                "linux_amdgpu_ppfeaturemask_overdrive_mem_clock_boost".to_string(),
                "basinkv_host_backed_nvfp4_for_256k_512k_ctx_on_16gb".to_string(),
            ],
        };
    }

    if low.contains("7900") || low.contains("w7900") || low.contains("7800") || low.contains("gfx110") || low.contains("rdna 3") {
        return CommunityGpuAccelProfile {
            gpu_family: "amd_rdna3_gfx1100".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rocm_hipblaslt_or_vulkan".to_string(),
            recommended_quant_formats: vec!["Unsloth_UD_IQ4_XS".into(), "Q4_K_M".into(), "IQ4_XS".into()],
            kv_compression_mode: "q8_0_or_q4_0".to_string(),
            speculative_mode: "ngram_mod_k4v_or_dflash2".to_string(),
            interconnect_hack_or_fastpath: "rocm_hipblaslt_ggml_hip_graphs_1_or_vulkan_coopmat".to_string(),
            enabled_community_optimisations: vec![
                "rdna3_960gbs_24gb_48gb_rocblas_use_hipblaslt_1".to_string(),
                "ggml_hip_graphs_1_and_rocwmma_flash_attention".to_string(),
                "vulkan_coopmat_zero_rocm_windows_fallback".to_string(),
                "linux_amdgpu_ppfeaturemask_undervolt_mem_boost".to_string(),
            ],
        };
    }

    if low.contains("4090") || low.contains("4080") || low.contains("ada") {
        let mut opts = vec![
            "quixicore_sm89_fp8_q4k_mmq".to_string(),
            "cuda_graphs_zero_wddm_launch_stall".to_string(),
            "flash_attn2_radix_shared_prefix_sarathi_ubatch".to_string(),
            "ngram_mod_k4v_zero_vram_speculative_lf_normalised".to_string(),
            "turboquant_polarquant_qjl_3bit_kv_or_q4_0_long_ctx".to_string(),
            "dflash2_block_diffusion_and_eagle3_mtp_speculative".to_string(),
            "exl3_qtip_viterbi_or_unsloth_dynamic_2_0_gguf".to_string(),
            "no_mmap_anti_windows_standby_page_thrash".to_string(),
        ];
        if has_bar1_p2p {
            opts.push("open_gpu_kernel_modules_bar1_p2p_dma_unlocked".to_string());
        }
        return CommunityGpuAccelProfile {
            gpu_family: "nvidia_ada_sm89".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rpc_or_mistral_rs".to_string(),
            recommended_quant_formats: vec!["FP8_E4M3".into(), "EXL3".into(), "Unsloth_Dynamic_2.0".into(), "IQ4_KSS".into(), "Q4_K_M".into()],
            kv_compression_mode: "q4_0_or_turboquant_3bit_fp8".to_string(),
            speculative_mode: "ngram_mod_k4v_zero_vram_or_dflash2_eagle3".to_string(),
            interconnect_hack_or_fastpath: if has_bar1_p2p {
                "open_gpu_kernel_modules_bar1_p2p_dma".to_string()
            } else {
                "quic_bbr_tcp_nodelay_encrypted_rpc_lan_pool".to_string()
            },
            enabled_community_optimisations: opts,
        };
    }

    if low.contains("cmp 170hx") || low.contains("170hx") || low.contains("ga100") || low.contains("a100") {
        return CommunityGpuAccelProfile {
            gpu_family: "nvidia_ampere_ga100_hbm2e".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rpc_or_vllm_suffix_decoding".to_string(),
            recommended_quant_formats: vec!["BF16".into(), "EXL3".into(), "Unsloth_Dynamic_2.0".into(), "Q4_K_M".into()],
            kv_compression_mode: "fp8_or_q8_0_hbm2e_1_5tbs".to_string(),
            speculative_mode: "ngram_mod_k4v_or_suffix_decoding".to_string(),
            interconnect_hack_or_fastpath: "cmpunlocker_64gb_80gb_resident_pin_bypass_pcie_x4".to_string(),
            enabled_community_optimisations: vec![
                "cmpunlocker_40gb_64gb_hbm2e_firmware_unlock".to_string(),
                "keep_warm_resident_pin_anti_pcie_x4_cold_load".to_string(),
                "flash_attn2_hbm2e_1500gbs_decode".to_string(),
                "ngram_mod_k4v_zero_vram_speculative".to_string(),
            ],
        };
    }

    if low.contains("cmp 50hx") || low.contains("cmp 90hx") || low.contains("cmp 100hx") || low.contains("50hx") || low.contains("90hx") || low.contains("100hx") {
        return CommunityGpuAccelProfile {
            gpu_family: "nvidia_cmp_hx_unlocked".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rpc_or_ik_llama_cpp".to_string(),
            recommended_quant_formats: vec!["Unsloth_Dynamic_2.0".into(), "IQ4_KSS".into(), "Q4_K_M".into()],
            kv_compression_mode: "q4_0_or_q8_0".to_string(),
            speculative_mode: "ngram_mod_k4v_zero_vram".to_string(),
            interconnect_hack_or_fastpath: "feat_ovr_gsp_unlock_or_rust_nvdriver_resident_pin".to_string(),
            enabled_community_optimisations: vec![
                "cmp_feat_ovr_gsp_compute_unlock".to_string(),
                "keep_warm_resident_pin_anti_pcie_gen1_x4_cold_load".to_string(),
                "rpc_server_local_disk_cache_flag_c".to_string(),
                "ngram_mod_k4v_zero_vram_speculative".to_string(),
            ],
        };
    }

    if low.contains("mi100") || low.contains("cdna") {
        return CommunityGpuAccelProfile {
            gpu_family: "amd_cdna1_gfx908_hbm2_32gb".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rpc_rocm_or_vllm".to_string(),
            recommended_quant_formats: vec!["Q4_K_M".into(), "Unsloth_Dynamic_2.0".into(), "FP16".into()],
            kv_compression_mode: "q8_0_hbm2_1228gbs".to_string(),
            speculative_mode: "ngram_mod_k4v_or_suffix_decoding".to_string(),
            interconnect_hack_or_fastpath: "rocm_matrix_cores_quic_bbr_encrypted_rpc".to_string(),
            enabled_community_optimisations: vec![
                "amd_cdna1_native_matrix_cores_32gb_hbm2".to_string(),
                "rocm_hipblaslt_flash_attn_long_ctx".to_string(),
                "ngram_mod_k4v_zero_vram_speculative".to_string(),
            ],
        };
    }

    if low.contains("mi50") || low.contains("mi60") || low.contains("gfx906") || low.contains("vega 20") {
        return CommunityGpuAccelProfile {
            gpu_family: "amd_vega20_gfx906_hbm2_32gb".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rpc_rocm6_or_vulkan".to_string(),
            recommended_quant_formats: vec!["Q4_K_M".into(), "Unsloth_Dynamic_2.0".into(), "IQ4_XS".into()],
            kv_compression_mode: "q4_0_or_q8_0_hbm2_1024gbs".to_string(),
            speculative_mode: "ngram_mod_k4v_zero_vram".to_string(),
            interconnect_hack_or_fastpath: "rocm_6_0_pinned_gfx906_1tbs_hbm2_budget_pool".to_string(),
            enabled_community_optimisations: vec![
                "amd_mi50_32gb_hbm2_1024gbs_ultra_low_cost_per_gb".to_string(),
                "rocm_6_0_x_or_vulkan_gfx906_compat_pin".to_string(),
                "rpc_server_local_disk_cache_flag_c".to_string(),
                "ngram_mod_k4v_zero_vram_speculative".to_string(),
            ],
        };
    }

    if low.contains("v100") || low.contains("volta") {
        return CommunityGpuAccelProfile {
            gpu_family: "nvidia_volta_sm70_hbm2".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rpc_cuda12".to_string(),
            recommended_quant_formats: vec!["FP16".into(), "Q4_K_M".into(), "Unsloth_Dynamic_2.0".into()],
            kv_compression_mode: "f16_or_q8_0_no_bf16".to_string(),
            speculative_mode: "ngram_mod_k4v_zero_vram".to_string(),
            interconnect_hack_or_fastpath: "cuda_12_x_pin_v100s_clock_boost_nvlink_p2p".to_string(),
            enabled_community_optimisations: vec![
                "cuda_12_x_toolkit_pin_for_sm70_volta".to_string(),
                "v100_llm_kit_hbm2_clock_boost_plus26pct".to_string(),
                "fp16_tensor_core_path_no_bf16_fallback".to_string(),
                "ngram_mod_k4v_zero_vram_speculative".to_string(),
            ],
        };
    }

    if low.contains("2080") || low.contains("2070") || low.contains("2060") || low.contains("turing") {
        return CommunityGpuAccelProfile {
            gpu_family: "nvidia_turing_sm75".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rpc_or_exl3".to_string(),
            recommended_quant_formats: vec!["EXL3".into(), "Unsloth_Dynamic_2.0".into(), "Q4_K_M".into()],
            kv_compression_mode: "q4_0_or_q8_0".to_string(),
            speculative_mode: "ngram_mod_k4v_zero_vram".to_string(),
            interconnect_hack_or_fastpath: "turing_unlock_fp16_tensor_boost_22gb_vram_mod".to_string(),
            enabled_community_optimisations: vec![
                "turing_unlock_linux_fp16_tensor_core_2x".to_string(),
                "modded_22gb_2080ti_gddr6_616gbs_support".to_string(),
                "ngram_mod_k4v_zero_vram_speculative".to_string(),
            ],
        };
    }

    if (low.contains("3070") || low.contains("3060") || low.contains("3080"))
        && (low.contains("laptop") || low.contains("mobile") || low.contains("max-q"))
    {
        return CommunityGpuAccelProfile {
            gpu_family: "nvidia_ampere_mobile_sm86_8gb".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_cuda_mobile_8gb_or_ik_llama".to_string(),
            recommended_quant_formats: vec![
                "Unsloth_UD_IQ4_XS".into(),
                "Q4_K_M".into(),
                "IQ3_XXS".into(),
                "Q4_0".into(),
            ],
            kv_compression_mode: "q4_0_mandatory_or_basinkv_host_nvfp4".to_string(),
            speculative_mode: "ngram_mod_k4v_zero_vram_or_draft_proposer".to_string(),
            interconnect_hack_or_fastpath: "optimus_dgpu_pin_78pct_wddm_guard_quic_bbr".to_string(),
            enabled_community_optimisations: vec![
                "mobile_8gb_wddm_78pct_anti_shared_ram_spill_guard".to_string(),
                "compute_buffer_diet_b512_ub512_saves_1_5gb_vram".to_string(),
                "flash_attn_on_plus_ctk_q4_0_ctv_q4_0_quadruples_ctx".to_string(),
                "cuda_device_order_pci_bus_id_optimus_dgpu_pin".to_string(),
                "dynamic_boost_early_thermal_guard_78c_soft_84c_hard".to_string(),
                "physical_pcore_thread_cap_prevents_cuda_sync_bubbles".to_string(),
                "basinkv_host_backed_nvfp4_for_moe_assist".to_string(),
                "linux_boot_gpu_unlock_2x_ampere_sm86_prefill_eligible".to_string(),
            ],
        };
    }

    if low.contains("3090") || low.contains("3080") || low.contains("3070") || low.contains("3060") || low.contains("ampere") {
        return CommunityGpuAccelProfile {
            gpu_family: "nvidia_ampere_sm86".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_cuda_rpc_or_exl3_or_ik_llama".to_string(),
            recommended_quant_formats: vec!["EXL3".into(), "Unsloth_Dynamic_2.0".into(), "Marlin_W4A16".into(), "IQ4_KSS".into(), "Q4_K_M".into()],
            kv_compression_mode: "q4_0_or_turboquant_3bit".to_string(),
            speculative_mode: "ngram_mod_k4v_zero_vram_or_dflash2_eagle3".to_string(),
            interconnect_hack_or_fastpath: if has_bar1_p2p {
                "open_gpu_kernel_modules_bar1_p2p_or_nvlink_112gbps".to_string()
            } else {
                "quic_bbr_tcp_nodelay_rpc_disk_cache_cat5e".to_string()
            },
            enabled_community_optimisations: vec![
                "marlin_w4a16_bandwidth_saturated_gemv".to_string(),
                "cuda_graphs_and_flash_attn2_ampere_sm86".to_string(),
                "ngram_mod_k4v_zero_vram_speculative_lf_normalised".to_string(),
                "turboquant_3bit_or_q4_0_kv_100k_ctx_on_24gb".to_string(),
                "ik_llama_repack_quants_anti_context_decay".to_string(),
                "rpc_server_local_disk_cache_flag_c_for_cat5e".to_string(),
                "linux_boot_gpu_unlock_2x_fp16_bf16_prefill_eligible".to_string(),
            ],
        };
    }

    if low.contains("intel")
        && (low.contains("arc")
            || low.contains("b70")
            || low.contains("b65")
            || low.contains("b60")
            || low.contains("b580")
            || low.contains("a770"))
        || low.contains("arc pro b")
        || low.contains("arc b580")
        || low.contains("arc a770")
    {
        return CommunityGpuAccelProfile {
            gpu_family: "intel_arc_xe_xmx".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_sycl_or_vulkan".to_string(),
            recommended_quant_formats: vec!["UD-IQ4_XS".into(), "IQ4_NL".into(), "Q4_K_M".into()],
            kv_compression_mode: "q8_0_or_q4_0_flash_attn".to_string(),
            speculative_mode: "mtp_or_ngram_mod_k4v".to_string(),
            interconnect_hack_or_fastpath: "rebar_mandatory_sycl_level_zero_immediate_cmdlists".to_string(),
            enabled_community_optimisations: vec![
                "intel_rebar_above_4g_decoding_mandatory_plus50pct".to_string(),
                "sycl_level_zero_immediate_cmdlists_xmx".to_string(),
                "thread_isolation_t8_tb16_prevents_cpu_oversubscription".to_string(),
                "vulkan_prefill_fastpath_option_for_long_context".to_string(),
            ],
        };
    }

    if low.contains("6950") || low.contains("6900") || low.contains("6800") || low.contains("6700") || low.contains("rdna 2") {
        return CommunityGpuAccelProfile {
            gpu_family: "amd_rdna2_gfx1030".to_string(),
            primary_rust_or_lowlevel_engine: "llama_server_rocm_or_vulkan".to_string(),
            recommended_quant_formats: vec!["Q4_K_M".into(), "UD-IQ4_XS".into(), "Q4_0".into()],
            kv_compression_mode: "q8_0_or_q4_0".to_string(),
            speculative_mode: "ngram_mod_k4v_or_mtp".to_string(),
            interconnect_hack_or_fastpath: "hsa_override_gfx_version_10_3_0_or_radv_coopmat".to_string(),
            enabled_community_optimisations: vec![
                "hsa_override_gfx_version_10_3_0_linux_rocm_unlock".to_string(),
                "radv_perftest_coopmat_zero_rocm_windows_vulkan".to_string(),
                "amdgpu_ppfeaturemask_memclk_undervolt_tuning".to_string(),
            ],
        };
    }

    if low.contains("p40") || low.contains("p100") || low.contains("1080") || low.contains("1070") || low.contains("pascal") {
        let mut opts = vec![
            "ik_llama_dp4a_int8_mmq_online_tensor_repack".to_string(),
            "cuda_12_4_pascal_compat_pin_avoid_cuda13_cliff".to_string(),
            "vulkan_backend_option_beats_cuda_on_gtx1080_decode".to_string(),
            "moe_cache_cpu_share_cmoe_doubles_1080ti_moe_speed".to_string(),
            "no_mmap_anti_ssd_spillover_guard".to_string(),
        ];
        if os_family.eq_ignore_ascii_case("linux") && low.contains("p40") {
            opts.push("nvdriver_nvidia_rs_in_memory_vbios_1695mhz_4430mhz_366gbs_no_flash".to_string());
            opts.push("systemd_deadman_auto_rollback_guard_for_experimental_driver".to_string());
        }
        return CommunityGpuAccelProfile {
            gpu_family: "nvidia_pascal_sm61_dp4a".to_string(),
            primary_rust_or_lowlevel_engine: "ik_llama_cpp".to_string(),
            recommended_quant_formats: vec!["IQ4_NL".into(), "Q4_K_R4".into(), "IQ2_XS".into()],
            kv_compression_mode: "q8_0_block64".to_string(),
            speculative_mode: "disabled_pascal_dp4a_priority".to_string(),
            interconnect_hack_or_fastpath: if os_family.eq_ignore_ascii_case("linux") && low.contains("p40") {
                "nvdriver_pcie_p2p_or_iroh_quic_encrypted_rpc".to_string()
            } else {
                "iroh_quic_encrypted_rpc_lan_overflow".to_string()
            },
            enabled_community_optimisations: opts,
        };
    }

    CommunityGpuAccelProfile {
        gpu_family: "heterogeneous_vulkan_rocm_webgpu".to_string(),
        primary_rust_or_lowlevel_engine: "cubecl_wgpu_or_llama_vulkan".to_string(),
        recommended_quant_formats: vec!["Q4_K_M".into(), "Q4_0".into()],
        kv_compression_mode: "q8_0".to_string(),
        speculative_mode: "edge_draft_proposer".to_string(),
        interconnect_hack_or_fastpath: "iroh_quic_functional_and_draft_offload".to_string(),
        enabled_community_optimisations: vec![
            "cubecl_rust_jit_wgpu_vulkan_metal_rocm".to_string(),
            "polite_contributor_vram_and_thermal_cap".to_string(),
        ],
    }
}


#[path = "budget_gpu_catalog.rs"]
pub mod budget_gpu_catalog;
pub use budget_gpu_catalog::*;
