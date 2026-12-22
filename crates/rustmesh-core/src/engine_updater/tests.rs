//! Unit tests for engine_updater.

//! Unit tests for ngine_updater.


    use super::*;
    use serde_json::json;

    #[test]
    fn parses_legacy_and_2026_llama_cpp_version_outputs() {
        assert_eq!(
            parse_llama_cpp_build_number(
                "version: 1.1.1-dev (build 13360, commit ef7927ca1)\nbuilt with Clang 22.1.8"
            ),
            Some(13_360)
        );
        assert_eq!(
            parse_llama_cpp_build_number("version: 9500 (a8f31c2e)\nbuilt with MSVC"),
            Some(9_500)
        );
        assert_eq!(parse_llama_cpp_build_number("b13360"), Some(13_360));
        assert_eq!(parse_llama_cpp_build_number("v1.1.1"), None);
        assert_eq!(
            parse_llama_cpp_build_number(
                "ggml_cuda_init: build type: Release\nversion: 1.1.1-dev (build 13360, commit ef7927ca1)"
            ),
            Some(13_360)
        );
    }

    #[test]
    fn gguf_header_inspector_detects_qwen4exp_ple_and_blocks_old_b9500_binary() {
        // Synthesize a minimal valid GGUF v3 binary header with `general.architecture = "qwen4exp"`
        // and a `per_layer_token_embd.weight` tensor entry.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
        bytes.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        let key = b"general.architecture";
        let val = b"qwen4exp";
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key);
        bytes.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        bytes.extend_from_slice(&(val.len() as u64).to_le_bytes());
        bytes.extend_from_slice(val);
        bytes.extend_from_slice(b"per_layer_token_embd.weight");

        let tmp = std::env::temp_dir().join("rustmesh-test-qwen4exp-header.gguf");
        std::fs::write(&tmp, &bytes).unwrap();
        let insp = inspect_gguf_header_quick(&tmp);
        let _ = std::fs::remove_file(&tmp);

        assert!(insp.inspected_binary_header);
        assert_eq!(insp.gguf_version, Some(3));
        assert_eq!(insp.architecture.as_deref(), Some("qwen4exp"));
        assert!(insp.has_per_layer_token_embd);

        let old_compat = assess_model_engine_compatibility("qwen4-heretic", None, Some(9_500));
        assert!(!old_compat.compatible);
        assert!(old_compat.needs_upgrade);
        assert_eq!(old_compat.recommended_tensor_overrides, vec![PLE_CPU_OFFLOAD_OVERRIDE]);

        let new_compat = assess_model_engine_compatibility("qwen4-heretic", None, Some(13_360));
        assert!(new_compat.compatible);
        assert!(!new_compat.needs_upgrade);
        assert_eq!(new_compat.recommended_tensor_overrides, vec![PLE_CPU_OFFLOAD_OVERRIDE]);
    }

    #[test]
    fn selects_exact_cross_platform_assets_with_sha256_and_detects_fleet_skew() {
        let fake_releases = json!([
            {
                "tag_name": "v1.1.1",
                "published_at": "2026-12-04T08:00:00Z",
                "assets": []
            },
            {
                "tag_name": "b13360",
                "published_at": "2026-12-16T04:34:03Z",
                "assets": [
                    {
                        "name": "llama-b13360-bin-win-cuda-12.4-x64.zip",
                        "browser_download_url": "https://example.invalid/win-cuda12.zip",
                        "size": 370000000,
                        "digest": "sha256:da0c5022470303de354ad5a9d81080499fcdb1169c71da24ae9b408531111111"
                    },
                    {
                        "name": "cudart-llama-bin-win-cuda-12.4-x64.zip",
                        "browser_download_url": "https://example.invalid/cudart-win12.zip",
                        "size": 373000000,
                        "digest": "sha256:8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6a22222222222222"
                    },
                    {
                        "name": "llama-b13360-bin-ubuntu-cuda-12.8-x64.tar.gz",
                        "browser_download_url": "https://example.invalid/ubuntu-cuda12.tar.gz",
                        "size": 230000000,
                        "digest": "sha256:905b2020e33417aca20de639e2f5ede17f7ec9b5dd9b08cc1533333333333333"
                    },
                    {
                        "name": "llama-b13360-bin-macos-arm64.tar.gz",
                        "browser_download_url": "https://example.invalid/macos-arm64.tar.gz",
                        "size": 16800000,
                        "digest": "sha256:489781cbc058763ee5f2b1ff5803c97df63a2d2f513cd7be4844444444444444"
                    },
                    {
                        "name": "llama-b13360-bin-win-vulkan-x64.zip",
                        "browser_download_url": "https://example.invalid/win-vulkan.zip",
                        "size": 29200000,
                        "digest": "sha256:0c9be39224df80994316990d20d42249eea369fd5d106ed32455555555555555"
                    }
                ]
            }
        ]);

        let win_plan =
            select_llama_cpp_release_assets(&fake_releases, None, "windows", "x86_64", "cuda", true)
                .unwrap();
        assert_eq!(win_plan.build_number, 13_360);
        assert_eq!(win_plan.assets.len(), 2);
        assert_eq!(win_plan.assets[0].name, "llama-b13360-bin-win-cuda-12.4-x64.zip");
        assert_eq!(win_plan.assets[1].name, "cudart-llama-bin-win-cuda-12.4-x64.zip");
        assert!(win_plan.assets[0].expected_sha256.is_some());

        let mac_plan =
            select_llama_cpp_release_assets(&fake_releases, None, "macos", "aarch64", "metal", false)
                .unwrap();
        assert_eq!(mac_plan.assets.len(), 1);
        assert_eq!(mac_plan.assets[0].name, "llama-b13360-bin-macos-arm64.tar.gz");

        let skew = assess_fleet_engine_skew(
            Some(13_360),
            &[
                ("peer-1".into(), "WORKER-1".into(), Some(9_500)),
                ("peer-2".into(), "LAPTOP".into(), Some(13_360)),
            ],
        );
        assert!(skew.skew_detected);
        assert_eq!(skew.outdated_nodes, vec!["WORKER-1(b9500)"]);

        // Tightened 10-build RPC skew threshold: diff == 10 is aligned; diff == 11 triggers skew!
        let aligned_10 = assess_fleet_engine_skew(
            Some(13_500),
            &[("peer-1".into(), "NODE-A".into(), Some(13_490))],
        );
        assert!(!aligned_10.skew_detected);
        assert!(aligned_10.outdated_nodes.is_empty());
        let skewed_11 = assess_fleet_engine_skew(
            Some(13_500),
            &[("peer-1".into(), "NODE-A".into(), Some(13_489))],
        );
        assert!(skewed_11.skew_detected);
        assert_eq!(skewed_11.outdated_nodes, vec!["NODE-A(b13489)"]);

        assert!(hub_archive_matches_peer(
            "llama-b13360-bin-win-cuda-12.4-x64.zip",
            "windows",
            "x86_64",
            "cuda"
        ));
        assert!(!hub_archive_matches_peer(
            "llama-b13360-bin-win-cuda-12.4-x64.zip",
            "macos",
            "aarch64",
            "metal"
        ));
        // Pascal / legacy CUDA 12 peers MUST also match `-vulkan-` fallback archives (never CUDA 13!).
        assert!(hub_archive_matches_peer(
            "llama-b14000-bin-win-vulkan-x64.zip",
            "windows",
            "x86_64",
            "cuda12_pascal"
        ));
        assert!(hub_archive_matches_peer(
            "llama-b14000-bin-ubuntu-vulkan-x64.tar.gz",
            "linux",
            "x86_64",
            "cuda12_legacy"
        ));
        assert!(!hub_archive_matches_peer(
            "llama-b14000-bin-win-cuda-13.1-x64.zip",
            "windows",
            "x86_64",
            "cuda12_pascal"
        ));
        // Ensure `backend="auto"` on Windows never selects an Ubuntu Linux archive
        let win_auto =
            select_llama_cpp_release_assets(&fake_releases, None, "windows", "x86_64", "auto", false)
                .unwrap();
        assert!(win_auto.assets[0].name.contains("-bin-win-"));

        // Pascal sm_61 (Tesla P40) MUST NEVER fall back to CUDA 13; when only CUDA 13 + Vulkan exist, pick Vulkan!
        assert_eq!(infer_llama_backend_for_gpu("NVIDIA Tesla P40", "linux"), "cuda12_pascal");
        assert_eq!(infer_llama_backend_for_gpu("Tesla P4", "linux"), "cuda12_pascal");
        assert_eq!(infer_llama_backend_for_gpu("NVIDIA GeForce RTX 4090", "windows"), "cuda12");
        assert_eq!(infer_llama_backend_for_gpu("Intel Arc Pro B65", "linux"), "sycl");
        assert_eq!(infer_llama_backend_for_gpu("AMD Radeon RX 9070 XT", "linux"), "rocm");
        assert_eq!(infer_llama_backend_for_gpu("Apple M4 Max", "macos"), "metal");
        let cuda13_only = json!([{
            "tag_name": "b14000",
            "published_at": "2027-01-01T00:00:00Z",
            "assets": [
                { "name": "llama-b14000-bin-win-cuda-13.1-x64.zip", "browser_download_url": "https://example.invalid/c13.zip", "size": 100, "digest": "sha256:aaaa" },
                { "name": "llama-b14000-bin-win-vulkan-x64.zip", "browser_download_url": "https://example.invalid/vk.zip", "size": 100, "digest": "sha256:bbbb" },
                { "name": "llama-b14000-bin-ubuntu-cuda-13.1-x64.tar.gz", "browser_download_url": "https://example.invalid/uc13.tar.gz", "size": 100, "digest": "sha256:cccc" },
                { "name": "llama-b14000-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://example.invalid/uvk.tar.gz", "size": 100, "digest": "sha256:dddd" },
                { "name": "llama-b14000-bin-macos-arm64.tar.gz", "browser_download_url": "https://example.invalid/mac.tar.gz", "size": 100, "digest": "sha256:eeee" }
            ]
        }]);
        let p40_win = select_llama_cpp_release_assets(&cuda13_only, None, "windows", "x86_64", "cuda12_pascal", true).unwrap();
        assert_eq!(p40_win.assets[0].name, "llama-b14000-bin-win-vulkan-x64.zip");
        let p40_lin = select_llama_cpp_release_assets(&cuda13_only, None, "linux", "x86_64", "cuda12_pascal", false).unwrap();
        assert_eq!(p40_lin.assets[0].name, "llama-b14000-bin-ubuntu-vulkan-x64.tar.gz");

        // B300 Blackwell Ultra live driver finding:
        // Driver 595.112.07 supports max CUDA 13.2, so auto backend MUST pick `cuda12` (cuda-12.8)
        // for B300/B200 (runs natively without `cudaErrorInsufficientDriver`), while explicit
        // `--backend cuda-13.5` still normalizes cleanly to `cuda13` and NEVER falls back to CPU/Vulkan!
        assert_eq!(infer_llama_backend_for_gpu("NVIDIA B300 SXM6 PC", "linux"), "cuda12");
        assert_eq!(infer_llama_backend_for_gpu("NVIDIA B200", "linux"), "cuda12");
        let b300_cu135 = select_llama_cpp_release_assets(&cuda13_only, None, "linux", "x86_64", "cuda-13.5", false).unwrap();
        assert_eq!(b300_cu135.assets[0].name, "llama-b14000-bin-ubuntu-cuda-13.1-x64.tar.gz");
        assert!(llama_list_devices_reports_gpu(
            "Available devices:\n  CUDA0: NVIDIA B300 SXM6 PC (274106 MiB, 273480 MiB free)\n"
        ));
        assert!(!llama_list_devices_reports_gpu("Available devices:\n  (none)\n"));
        assert!(llama_list_devices_indicates_driver_mismatch(
            "Available devices:\n  (none)\n"
        ));
        assert!(llama_list_devices_indicates_driver_mismatch(
            "ggml_cuda_init: failed to initialize CUDA: CUDA driver version is insufficient for CUDA runtime version (cudaErrorInsufficientDriver)"
        ));
        assert!(!llama_list_devices_indicates_driver_mismatch(
            "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB)\n"
        ));
        assert!(is_cuda13_backend_or_archive("cuda-13.5", &[]));
        assert!(is_cuda13_backend_or_archive(
            "cuda",
            &["llama-b13435-bin-ubuntu-cuda-13.5-x64.tar.gz".to_string()]
        ));
        assert!(!is_cuda13_backend_or_archive(
            "cuda12",
            &["llama-b13435-bin-ubuntu-cuda-12.8-x64.tar.gz".to_string()]
        ));

        // MoE-aware speculative helper: dense models get ngram; ultra-sparse MoEs disable it by default.
        assert!(is_ultra_sparse_moe_arch("gemma4", "gemma-4-26B-A4B-it-MXFP4_MOE.gguf"));
        assert!(is_ultra_sparse_moe_arch("qwen4exp", "Qwen4-35B-A3B-UD-Q4_K_M.gguf"));
        assert!(is_ultra_sparse_moe_arch("deepseek41", "DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf"));
        assert!(is_ultra_sparse_moe_arch("llama4", "Llama-4-Scout-17B-16E.gguf"));
        assert!(is_ultra_sparse_moe_arch("deepseek4", "Huihui-DeepSeek-V4-Flash-BF16-abliterated-ds4-Q2.gguf"));
        assert!(!is_ultra_sparse_moe_arch("qwen2", "Qwen2.5-14B-Instruct-Q4_K_M.gguf"));
        assert!(!is_ultra_sparse_moe_arch("llama", "Llama-3.3-70B-Instruct-Q4_K_M.gguf"));
    }

    #[test]
    fn deepseek_v4_flash_284b_footprint_and_staged_engine_inspector_are_accurate() {
        let (gb, tot_b, act_b) = crate::infer_moe_model_footprint(
            "Sparse-MoE-284B-A21B-Q2_K.gguf",
            Some(86_715_400_000),
            (20.5, 35.0, 3.0),
        );
        assert!((gb - 80.8).abs() <= 0.2, "expected ~80.8 GiB, got {gb}");
        assert_eq!(tot_b, 284.0);
        assert_eq!(act_b, 21.0);

        let empty_tmp = std::env::temp_dir().join("rustmesh-no-stage-test-dir").join("cuda");
        assert!(inspect_staged_engine_build(&empty_tmp, "windows", Some(13360)).is_none());
    }

    #[test]
    fn multi_shard_gguf_bytes_and_sidecar_role_classifier_prevent_false_single_gpu_routing() {
        assert_eq!(
            classify_gguf_model_role("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            "primary"
        );
        assert_eq!(
            classify_gguf_model_role("DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf"),
            "draft_sidecar"
        );
        assert_eq!(
            classify_gguf_model_role("Qwen4-35B-A3B-DFlash2-MXFP4.gguf"),
            "draft_sidecar"
        );
        assert_eq!(
            classify_gguf_model_role("mmproj-BF16.gguf"),
            "vision_mmproj"
        );
        assert_eq!(
            classify_gguf_model_role("nomic-embed-text-v2-moe.Q8_0.gguf"),
            "embedding"
        );

        let dir = std::env::temp_dir().join(format!("rustmesh-multishard-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let s1 = dir.join("TestModel-35B-00001-of-00002.gguf");
        let s2 = dir.join("TestModel-35B-00002-of-00002.gguf");
        let unrelated = dir.join("OtherModel-7B.gguf");
        std::fs::write(&s1, vec![0u8; 4_096]).unwrap();
        std::fs::write(&s2, vec![0u8; 3_072]).unwrap();
        std::fs::write(&unrelated, vec![0u8; 8_192]).unwrap();

        assert_eq!(total_gguf_model_bytes(&s1), 7_168);
        assert_eq!(total_gguf_model_bytes(&s2), 7_168);
        assert_eq!(total_gguf_model_bytes(&unrelated), 8_192);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_swap_preserves_unix_relative_symlinks_executable_bits_and_avoids_inplace_overwrite() {
        assert!(is_unix_engine_executable_or_shared_lib("llama-server"));
        assert!(is_unix_engine_executable_or_shared_lib("ggml-rpc-server"));
        assert!(is_unix_engine_executable_or_shared_lib("rpc-server"));
        assert!(is_unix_engine_executable_or_shared_lib("llama-cli"));
        assert!(is_unix_engine_executable_or_shared_lib("llama-bench"));
        assert!(is_unix_engine_executable_or_shared_lib("libllama.so"));
        assert!(is_unix_engine_executable_or_shared_lib("libllama.so.0.9.4"));
        assert!(is_unix_engine_executable_or_shared_lib("libggml.0.dylib"));
        assert!(!is_unix_engine_executable_or_shared_lib("LICENSE.txt"));

        let base = std::env::temp_dir().join(format!(
            "rustmesh-atomic-swap-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let stage_dir = base.join("stage");
        let target_dir = base.join("target");
        std::fs::create_dir_all(&stage_dir).unwrap();
        std::fs::create_dir_all(&target_dir).unwrap();

        std::fs::write(target_dir.join("llama-server"), b"old-engine-v1").unwrap();
        std::fs::write(stage_dir.join("llama-server"), b"new-engine-v2").unwrap();
        std::fs::write(stage_dir.join("libllama.so.0"), b"elf-shared-object").unwrap();
        std::fs::write(stage_dir.join("libggml.0.dylib"), b"macho-dylib").unwrap();

        #[cfg(unix)]
        let old_ino = {
            use std::os::unix::fs::MetadataExt;
            std::os::unix::fs::symlink("libllama.so.0", stage_dir.join("libllama.so")).unwrap();
            std::os::unix::fs::symlink("libggml.0.dylib", stage_dir.join("libggml.dylib")).unwrap();
            std::fs::metadata(target_dir.join("llama-server")).unwrap().ino()
        };

        let swapped = swap_staged_entries_into_dir(&stage_dir, &target_dir, "b13500")
            .expect("atomic swap entries");
        assert!(swapped.iter().any(|f| f == "llama-server"));
        assert_eq!(
            std::fs::read(target_dir.join("llama-server")).unwrap(),
            b"new-engine-v2"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let new_md = std::fs::metadata(target_dir.join("llama-server")).unwrap();
            // Atomic sibling `.rm_swap.<pid>.tmp` + rename MUST create a fresh inode (never overwrite in-place)
            assert_ne!(new_md.ino(), old_ino);
            assert_eq!(new_md.permissions().mode() & 0o777, 0o755);

            let so_md = std::fs::symlink_metadata(target_dir.join("libllama.so")).unwrap();
            assert!(so_md.file_type().is_symlink());
            assert_eq!(
                std::fs::read_link(target_dir.join("libllama.so")).unwrap(),
                PathBuf::from("libllama.so.0")
            );
            let dylib_md = std::fs::symlink_metadata(target_dir.join("libggml.dylib")).unwrap();
            assert!(dylib_md.file_type().is_symlink());
            assert_eq!(
                std::fs::read_link(target_dir.join("libggml.dylib")).unwrap(),
                PathBuf::from("libggml.0.dylib")
            );

            // Escaping relative symlink MUST fail-closed
            let bad_stage = base.join("bad_stage");
            std::fs::create_dir_all(&bad_stage).unwrap();
            std::fs::write(base.join("outside.so"), b"outside").unwrap();
            std::os::unix::fs::symlink("../outside.so", bad_stage.join("escape.so")).unwrap();
            assert!(swap_staged_entries_into_dir(&bad_stage, &target_dir, "b13500").is_err());
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn consolidates_macos_companion_libs_and_shaders_sets_metal_resources_and_splits_x64_vs_arm64() {
        // 1. Companion consolidation from sibling `lib/` and `share/llama.cpp/` into `staged_bin_dir`
        let base = std::env::temp_dir().join(format!(
            "rustmesh-companion-consolidate-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let extract_dir = base.join("extracted");
        let bin_dir = extract_dir.join("build").join("bin");
        let lib_dir = extract_dir.join("build").join("lib");
        let share_dir = extract_dir.join("build").join("share").join("llama.cpp");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&lib_dir).unwrap();
        std::fs::create_dir_all(&share_dir).unwrap();

        std::fs::write(bin_dir.join("llama-server"), b"macho-bin").unwrap();
        std::fs::write(lib_dir.join("libllama.0.dylib"), b"macho-libllama").unwrap();
        std::fs::write(lib_dir.join("libggml-metal.dylib"), b"macho-ggml-metal").unwrap();
        std::fs::write(share_dir.join("default.metallib"), b"metallib-bytecode").unwrap();
        std::fs::write(share_dir.join("ggml-metal.metal"), b"// metal source").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("libllama.0.dylib", lib_dir.join("libllama.dylib")).unwrap();
        }

        consolidate_unix_companion_libs_and_shaders(&extract_dir, &bin_dir);
        assert!(bin_dir.join("libllama.0.dylib").is_file());
        assert!(bin_dir.join("libggml-metal.dylib").is_file());
        assert!(bin_dir.join("default.metallib").is_file());
        assert!(bin_dir.join("ggml-metal.metal").is_file());
        #[cfg(unix)]
        {
            assert!(std::fs::symlink_metadata(bin_dir.join("libllama.dylib"))
                .unwrap()
                .file_type()
                .is_symlink());
        }

        // 2. apply_engine_shared_lib_env sets GGML_METAL_PATH_RESOURCES when default.metallib exists
        let mut cmd = Command::new("llama-server");
        crate::apply_engine_shared_lib_env(&mut cmd, &bin_dir);
        let metal_res = cmd
            .get_envs()
            .find(|(k, _)| *k == std::ffi::OsStr::new("GGML_METAL_PATH_RESOURCES"))
            .and_then(|(_, v)| v);
        assert_eq!(metal_res, Some(bin_dir.as_os_str()));

        // 3. macOS x64 must strictly select `-bin-macos-x64` and NEVER download an arm64 binary!
        let arm64_only_release = json!([{
            "tag_name": "b14100",
            "published_at": "2027-01-02T00:00:00Z",
            "assets": [
                { "name": "llama-b14100-bin-macos-arm64.tar.gz", "browser_download_url": "https://example.invalid/m-arm64.tar.gz", "size": 100, "digest": "sha256:1111" },
                { "name": "llama-b14100-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://example.invalid/u-vk.tar.gz", "size": 100, "digest": "sha256:2222" },
                { "name": "llama-b14100-bin-win-vulkan-x64.zip", "browser_download_url": "https://example.invalid/w-vk.zip", "size": 100, "digest": "sha256:3333" },
                { "name": "llama-b14100-bin-win-cpu-x64.zip", "browser_download_url": "https://example.invalid/w-cpu.zip", "size": 100, "digest": "sha256:4444" },
                { "name": "llama-b14100-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://example.invalid/u-cpu.tar.gz", "size": 100, "digest": "sha256:5555" }
            ]
        }]);
        assert!(select_llama_cpp_release_assets(&arm64_only_release, None, "macos", "aarch64", "metal", false).is_ok());
        assert!(
            select_llama_cpp_release_assets(&arm64_only_release, None, "macos", "x86_64", "metal", false).is_err(),
            "macOS x86_64 must reject arm64-only release instead of downloading incompatible arm64 Mach-O"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    /// Minimal pure-Rust ZIP builder (STORED method 0) with configurable Unix mode bits
    /// (`external_attrs = (mode << 16)`) for deterministic Zip-Slip & symlink-rejection testing.
    fn build_minimal_zip_bytes(entries: &[(&str, &[u8], u16)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data, unix_mode) in entries {
            let local_off = out.len() as u32;
            let name_bytes = name.as_bytes();
            let crc: u32 = 0; // inspection reads Central Directory headers before extraction
            let sz = data.len() as u32;
            // Local file header
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes()); // version needed
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // method = store
            out.extend_from_slice(&0u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0u16.to_le_bytes()); // mod date
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(data);

            // Central directory header
            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&((3u16 << 8) | 20u16).to_le_bytes()); // made by Unix (3)
            cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
            cd.extend_from_slice(&0u16.to_le_bytes()); // flags
            cd.extend_from_slice(&0u16.to_le_bytes()); // method
            cd.extend_from_slice(&0u16.to_le_bytes()); // time
            cd.extend_from_slice(&0u16.to_le_bytes()); // date
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
            cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            let ext_attrs = (unix_mode as u32) << 16;
            cd.extend_from_slice(&ext_attrs.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }
        let cd_off = out.len() as u32;
        let cd_sz = cd.len() as u32;
        out.extend_from_slice(&cd);
        // End of central directory
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    /// Minimal pure-Rust POSIX ustar `.tar` builder supporting regular files (`0`) and symlinks (`2`).
    fn build_minimal_tar_bytes(entries: &[(&str, u8, &str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(name, typeflag, linkname, data) in entries {
            let mut hdr = [0u8; 512];
            let nb = name.as_bytes();
            hdr[0..nb.len().min(100)].copy_from_slice(&nb[..nb.len().min(100)]);
            hdr[100..108].copy_from_slice(b"0000755\0");
            hdr[108..116].copy_from_slice(b"0000000\0");
            hdr[116..124].copy_from_slice(b"0000000\0");
            let sz_oct = format!("{:011o}\0", data.len());
            hdr[124..136].copy_from_slice(sz_oct.as_bytes());
            hdr[136..148].copy_from_slice(b"00000000000\0");
            hdr[148..156].copy_from_slice(b"        ");
            hdr[156] = typeflag;
            let lb = linkname.as_bytes();
            hdr[157..157 + lb.len().min(100)].copy_from_slice(&lb[..lb.len().min(100)]);
            hdr[257..263].copy_from_slice(b"ustar\0");
            hdr[263..265].copy_from_slice(b"00");
            let csum: u32 = hdr.iter().map(|&b| b as u32).sum();
            let csum_str = format!("{csum:06o}\0 ");
            hdr[148..156].copy_from_slice(csum_str.as_bytes());
            out.extend_from_slice(&hdr);
            if !data.is_empty() {
                out.extend_from_slice(data);
                let rem = data.len() % 512;
                if rem != 0 {
                    out.resize(out.len() + (512 - rem), 0);
                }
            }
        }
        out.resize(out.len() + 1024, 0);
        out
    }

    #[test]
    fn archive_safety_blocks_zip_slip_tar_slip_and_symlink_chains_fail_closed() {
        let base = std::env::temp_dir().join(format!(
            "rustmesh-archive-safety-stress-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        // 1. Safe ZIP with regular file passes inspection
        let safe_zip = base.join("safe.zip");
        std::fs::write(&safe_zip, build_minimal_zip_bytes(&[("bin/llama-server", b"ok", 0o100755)])).unwrap();
        assert!(archive_safety::verify_archive_entries_before_extract(&safe_zip, true).is_ok());

        // 2. Zip-Slip (`../escape`) MUST fail closed
        let zip_slip = base.join("zip_slip.zip");
        std::fs::write(&zip_slip, build_minimal_zip_bytes(&[("../evil.dll", b"pwn", 0o100644)])).unwrap();
        let err = archive_safety::verify_archive_entries_before_extract(&zip_slip, true).unwrap_err();
        assert!(err.contains("ARCHIVE_PATH_TRAVERSAL_BLOCKED"), "got: {err}");

        // 3. ZIP Unix symlink (`0o120777` = `S_IFLNK`) MUST fail closed BEFORE extraction
        let zip_sym = base.join("zip_symlink.zip");
        std::fs::write(&zip_sym, build_minimal_zip_bytes(&[("bin/link", b"/etc/passwd", 0o120777)])).unwrap();
        let sym_err = archive_safety::verify_archive_entries_before_extract(&zip_sym, true).unwrap_err();
        assert!(sym_err.contains("ARCHIVE_SYMLINK_ESCAPE_BLOCKED"), "got: {sym_err}");

        // 4. Tar-Slip (`../escape`) MUST fail closed
        let tar_slip = base.join("tar_slip.tar");
        std::fs::write(&tar_slip, build_minimal_tar_bytes(&[("../escape.so", b'0', "", b"pwn")])).unwrap();
        let t_err = archive_safety::verify_archive_entries_before_extract(&tar_slip, false).unwrap_err();
        assert!(t_err.contains("ARCHIVE_PATH_TRAVERSAL_BLOCKED"), "got: {t_err}");

        // 5. Tar symlink escaping staging root (`link -> ../../etc/passwd`) MUST fail closed
        let tar_sym_escape = base.join("tar_sym_escape.tar");
        std::fs::write(&tar_sym_escape, build_minimal_tar_bytes(&[("sub/link", b'2', "../../etc/passwd", b"")])).unwrap();
        let se_err = archive_safety::verify_archive_entries_before_extract(&tar_sym_escape, false).unwrap_err();
        assert!(se_err.contains("ARCHIVE_SYMLINK_ESCAPE_BLOCKED"), "got: {se_err}");

        // 6. Tar symlink-chain (`sub/dirlink -> safe_dir` followed by `sub/dirlink/payload`) MUST fail closed
        let tar_sym_chain = base.join("tar_sym_chain.tar");
        std::fs::write(
            &tar_sym_chain,
            build_minimal_tar_bytes(&[
                ("sub/dirlink", b'2', "target_dir", b""),
                ("sub/dirlink/payload", b'0', "", b"data"),
            ]),
        )
        .unwrap();
        let sc_err = archive_safety::verify_archive_entries_before_extract(&tar_sym_chain, false).unwrap_err();
        assert!(sc_err.contains("ARCHIVE_SYMLINK_CHAIN_BLOCKED"), "got: {sc_err}");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn backend_keyed_staging_avoids_cpu_cuda_collision_enforces_sha256_and_checks_cuda_major() {
        let base = std::env::temp_dir().join(format!(
            "rustmesh-engine-stage-stress-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let target_dir = base.join("engine");
        std::fs::create_dir_all(&target_dir).unwrap();

        // 1. Backend-keyed staging paths for `b13500` MUST be distinct (`b13500-cpu` vs `b13500-cuda12`)
        let cpu_stage = staging_dir_for_tag_and_backend(&target_dir, "b13500", "cpu").unwrap();
        let cuda_stage = staging_dir_for_tag_and_backend(&target_dir, "b13500", "cuda12").unwrap();
        assert_ne!(cpu_stage, cuda_stage);
        assert!(cpu_stage.ends_with("b13500-cpu"));
        assert!(cuda_stage.ends_with("b13500-cuda12"));

        // 2. SHA-256 mismatch in `apply_local_engine_archives` MUST fail closed AND delete the corrupt archive
        let bad_arc = base.join("llama-b13500-bin-win-cuda-12.4-x64.zip");
        std::fs::write(&bad_arc, b"corrupt-archive-bytes").unwrap();
        let bad_sha = "0000000000000000000000000000000000000000000000000000000000000000".to_string();
        let err = apply_local_engine_archives(
            &target_dir,
            "b13500",
            13_500,
            "cuda12",
            "windows",
            true,
            &[(bad_arc.clone(), Some(bad_sha))],
        )
        .unwrap_err();
        assert!(err.contains("SHA-256 verification FAILED"), "got: {err}");
        assert!(!bad_arc.exists(), "corrupt archive MUST be deleted fail-closed on SHA-256 mismatch");

        // 3. `has_existing_cuda_runtime` distinguishes CUDA 12 vs CUDA 13 DLLs accurately
        let cu12_dir = base.join("cu12");
        let cu13_dir = base.join("cu13");
        std::fs::create_dir_all(&cu12_dir).unwrap();
        std::fs::create_dir_all(&cu13_dir).unwrap();
        std::fs::write(cu12_dir.join("cublas64_12.dll"), b"dll").unwrap();
        assert!(!has_existing_cuda_runtime(&cu12_dir, "windows", "cuda12"), "must also require cudart64_12*");
        std::fs::write(cu12_dir.join("cudart64_12.dll"), b"dll").unwrap();
        assert!(has_existing_cuda_runtime(&cu12_dir, "windows", "cuda12"));
        assert!(!has_existing_cuda_runtime(&cu12_dir, "windows", "cuda13"));
        std::fs::write(cu13_dir.join("cublas64_13.dll"), b"dll").unwrap();
        std::fs::write(cu13_dir.join("cudart64_130.dll"), b"dll").unwrap();
        assert!(has_existing_cuda_runtime(&cu13_dir, "windows", "cuda13"));
        assert!(!has_existing_cuda_runtime(&cu13_dir, "windows", "cuda12"));

        // 4. `resolve_extracted_bin_dir` resolves up to depth 3 (`extract/pkg/release/bin/llama-server`)
        let depth3 = base.join("ext_d3");
        let deep_bin = depth3.join("llama-pkg").join("release").join("bin");
        std::fs::create_dir_all(&deep_bin).unwrap();
        std::fs::write(deep_bin.join("llama-server"), b"bin").unwrap();
        let found = archive_safety::resolve_extracted_bin_dir(&depth3, "llama-server").unwrap();
        assert_eq!(found, deep_bin);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn adversarial_zip_gguf_and_archive_path_fuzz_soak_50000_cases() {
        let mut state: u64 = 0xA076_1D64_78BD_642F;
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_engine_fuzz_soak_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let fuzz_zip = tmp.join("fuzz.zip");
        let fuzz_gguf = tmp.join("fuzz.gguf");

        let mut zip_rejected = 0usize;
        let mut path_rejected = 0usize;
        for i in 0..50_000usize {
            match i % 3 {
                0 => {
                    // Fuzz archive entry path safety (traversal, NUL, drive letters, backslashes, UNC)
                    let patterns = [
                        "../evil",
                        "/etc/passwd",
                        "a/../../b",
                        "C:\\Windows\\win.ini",
                        "\\\\server\\share\\x",
                        "safe/dir/\0/bad",
                        "bin/llama-server",
                    ];
                    let base = patterns[(next_u64() as usize) % patterns.len()];
                    let mut candidate = base.to_string();
                    if next_u64() % 3 == 0 {
                        candidate.push_str("/../escape");
                    }
                    if !archive_safety::is_safe_archive_entry_path(&candidate) {
                        path_rejected += 1;
                    }
                }
                1 => {
                    // Fuzz llama.cpp version parser across malformed/huge numeric inputs
                    let s = format!(
                        "version: {} ({:x}) b{} build={}",
                        next_u64(),
                        next_u64(),
                        next_u64() % 99_999,
                        next_u64()
                    );
                    let _ = parse_llama_cpp_build_number(&s);
                }
                _ => {
                    // Hammer ZIP Central Directory & GGUF header parsers on disk (2,000 mutated binaries,
                    // remaining iterations on in-memory path/version fuzzing for sub-second speed)
                    if i < 6_000 {
                        let len = (next_u64() % 256) as usize;
                        let mut buf = Vec::with_capacity(len + 8);
                        if i % 6 == 2 {
                            buf.extend_from_slice(b"GGUF");
                        } else {
                            buf.extend_from_slice(b"PK\x05\x06");
                        }
                        for _ in 0..len {
                            buf.push((next_u64() & 0xFF) as u8);
                        }
                        if i % 6 == 2 {
                            std::fs::write(&fuzz_gguf, &buf).unwrap();
                            let _ = inspect_gguf_header_quick(&fuzz_gguf);
                        } else {
                            std::fs::write(&fuzz_zip, &buf).unwrap();
                            if archive_safety::verify_zip_central_directory_entries(&fuzz_zip).is_err() {
                                zip_rejected += 1;
                            }
                        }
                    } else {
                        let s = format!("../../fuzz-path-{}/../x", next_u64());
                        assert!(!archive_safety::is_safe_archive_entry_path(&s));
                        path_rejected += 1;
                    }
                }
            }
        }
        assert!(path_rejected > 20_000);
        assert!(zip_rejected > 900);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn hub_archive_matches_peer_rejects_traversal_and_unsafe_filenames() {
        assert!(hub_archive_matches_peer(
            "llama-b13360-bin-win-cuda-12.4-x64.zip",
            "windows",
            "x86_64",
            "cuda12"
        ));
        for bad in [
            "../llama-b13360-bin-win-cuda-12.4-x64.zip",
            "sub/llama-b13360-bin-win-cuda-12.4-x64.zip",
            "sub\\llama-b13360-bin-win-cuda-12.4-x64.zip",
            "x:llama-b13360-bin-win-cuda-12.4-x64.zip",
            "llama-b13360..bin-win-cuda-12.4-x64.zip",
            "llama-b13360-bin-win-cuda-12.4-x64.zip\0",
            "llama-b13360-bin-win-cuda-12.4-x64.zip\n",
            "llama-b13360-bin-win-cuda-12.4-x64.zip\r",
            " llama-b13360-bin-win-cuda-12.4-x64.zip",
            "",
            ".",
            "..",
        ] {
            assert!(
                !hub_archive_matches_peer(bad, "windows", "x86_64", "cuda12"),
                "unsafe archive filename '{bad:?}' must be rejected"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn staged_integrity_accepts_library_links_and_rejects_retargeting_and_swaps() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!(
            "rustmesh-staged-library-links-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let bin = base.join("extracted");
        std::fs::create_dir_all(&bin).unwrap();
        for name in ["llama-server", "libengine.so.1.2", "libengine.1.dylib", "libother.so.1"] {
            std::fs::write(bin.join(name), b"library-bytes").unwrap();
        }
        std::fs::create_dir(bin.join("directory.so")).unwrap();
        for (name, target) in [
            ("libengine.so", "libengine.so.1"),
            ("libengine.so.1", "libengine.so.1.2"),
            ("libengine.dylib", "libengine.1.dylib"),
        ] {
            symlink(target, bin.join(name)).unwrap();
        }
        let verify = || atomic_upgrade::verify_pre_staged_dir_integrity(
            &base, &base.join("downloads"), &bin, "b13500", "cpu", &[],
        );
        atomic_upgrade::write_staged_integrity_manifest(&base, &bin, "b13500", "cpu", &[]).unwrap();
        assert!(verify().is_ok());

        // Changed aliases must fail even when both regular targets have identical bytes.
        let alias = bin.join("libengine.so");
        let absolute_target = bin.join("libengine.so.1.2");
        for target in [
            "libother.so.1", "../libengine.so.1.2", "missing.so", "libengine.so",
            "libengine.dylib/../libengine.so.1.2", "llama-server", "directory.so",
            absolute_target.to_str().unwrap(),
        ] {
            std::fs::remove_file(&alias).unwrap();
            symlink(target, &alias).unwrap();
            assert!(verify().is_err(), "accepted changed or unsafe target: {target}");
            if target != "libother.so.1" {
                assert!(archive_safety::validated_staged_library_symlink_target(
                    &bin, "libengine.so",
                ).is_err(), "validated unsafe target: {target}");
            }
        }
        std::fs::remove_file(&alias).unwrap();
        std::fs::write(&alias, b"library-bytes").unwrap();
        assert!(verify().is_err(), "accepted symlink-to-file swap");
        std::fs::remove_file(&alias).unwrap();
        symlink("libengine.so.1", &alias).unwrap();

        let regular = bin.join("libengine.so.1.2");
        std::fs::remove_file(&regular).unwrap();
        symlink("libother.so.1", &regular).unwrap();
        assert!(verify().is_err(), "accepted file-to-symlink swap");
        std::fs::remove_file(&regular).unwrap();
        std::fs::write(&regular, b"tampered").unwrap();
        assert!(verify().is_err(), "accepted changed library bytes");
        std::fs::write(&regular, b"library-bytes").unwrap();
        assert!(verify().is_ok());
        let extra = bin.join("libextra.so");
        symlink("libengine.so.1.2", &extra).unwrap();
        assert!(verify().is_err(), "accepted an added unrecorded link");
        std::fs::remove_file(extra).unwrap();

        // A cached manifest that never recorded its links still requires re-staging.
        let manifest_path = base.join(".staged_verified.json");
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
        manifest.as_object_mut().unwrap().remove("symlink_targets");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify().is_err(), "accepted unrecorded library links");
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn parse_tar_tv_symlink_name_preserves_spaces_for_gnu_and_bsd_tar() {
        let gnu_lhs = "lrwxrwxrwx root/root          0 2026-12-20 12:34 dir with spaces/my link";
        assert_eq!(
            archive_safety::parse_tar_tv_symlink_name(gnu_lhs, &[]).as_deref(),
            Some("dir with spaces/my link")
        );

        let bsd_time_lhs = "lrwxr-xr-x  0 user   staff       0 Dec 20 12:34 ./dir with spaces/my link";
        assert_eq!(
            archive_safety::parse_tar_tv_symlink_name(bsd_time_lhs, &[]).as_deref(),
            Some("dir with spaces/my link")
        );

        let bsd_year_lhs = "lrwxr-xr-x  0 0      0           0 Dec 20  2026 my folder/link name";
        assert_eq!(
            archive_safety::parse_tar_tv_symlink_name(bsd_year_lhs, &[]).as_deref(),
            Some("my folder/link name")
        );

        let entries = vec![
            "other/file".to_string(),
            "dir with spaces/my link".to_string(),
        ];
        assert_eq!(
            archive_safety::parse_tar_tv_symlink_name(bsd_time_lhs, &entries).as_deref(),
            Some("dir with spaces/my link")
        );
    }


