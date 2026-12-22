use super::pair_and_deploy::{check_and_record_pair_code_miss, is_safe_deploy_token};
use super::*;
use crate::RealEngineKind;

    #[test]
    fn adaptive_kv_switches_to_q4_only_on_tight_headroom_ggml_engines() {
        let m70b_bytes = 42_500u64 * 1024 * 1024;
        let m14b_bytes = 8_600u64 * 1024 * 1024;

        // 42.5 GiB 70B on 48 GB L40S (45,460 MiB free -> 93% ratio): auto-switches q8_0 -> q4_0.
        assert_eq!(
            select_adaptive_kv_cache_quant_for_bytes(
                m70b_bytes,
                45_460,
                "q8_0",
                RealEngineKind::LlamaServer
            ),
            "q4_0"
        );
        // Same 70B across 2x24 GB RPC pool (46,000 MiB free -> 92% ratio): auto-switches -> q4_0.
        assert_eq!(
            select_adaptive_kv_cache_quant_for_bytes(
                m70b_bytes,
                46_000,
                "q8_0",
                RealEngineKind::LlamaServerRpc
            ),
            "q4_0"
        );
        // Same 70B on 96 GB RTX PRO 6000 (97,252 MiB free -> 44% ratio): keeps fast q8_0.
        assert_eq!(
            select_adaptive_kv_cache_quant_for_bytes(
                m70b_bytes,
                97_252,
                "q8_0",
                RealEngineKind::LlamaServer
            ),
            "q8_0"
        );
        // 8.6 GiB 14B on 24 GB L4 (22,566 MiB free -> 38% ratio): keeps fast q8_0.
        assert_eq!(
            select_adaptive_kv_cache_quant_for_bytes(
                m14b_bytes,
                22_566,
                "q8_0",
                RealEngineKind::LlamaServer
            ),
            "q8_0"
        );
        // SGLang / vLLM FP8 KV is never rewritten to ggml q4_0.
        assert_eq!(
            select_adaptive_kv_cache_quant_for_bytes(
                m70b_bytes,
                45_460,
                "fp8_e5m2",
                RealEngineKind::WslSglang
            ),
            "fp8_e5m2"
        );
        // Missing/remote-alias model path (0 bytes) keeps planned kv safely.
        assert_eq!(
            select_adaptive_kv_cache_quant_for_bytes(0, 22_566, "q8_0", RealEngineKind::LlamaServer),
            "q8_0"
        );
    }

    #[test]
    fn rpc_build_parity_blocks_skewed_peer_and_allows_aligned_peer() {
        assert!(check_rpc_peer_build_parity(Some(13_360), "gpu-peer-1", Some(13_360)).is_ok());
        assert!(check_rpc_peer_build_parity(Some(13_360), "gpu-peer-1", Some(13_350)).is_ok());
        assert!(check_rpc_peer_build_parity(Some(13_360), "gpu-peer-1", Some(13_349)).is_err());
        assert!(check_rpc_peer_build_parity(None, "gpu-peer-1", Some(9_500)).is_ok());
        let err = check_rpc_peer_build_parity(Some(13_360), "gpu-peer-1", Some(9_500)).unwrap_err();
        assert!(err.contains("b13360") && err.contains("b9500") && err.contains("gpu-peer-1"));
    }

    #[test]
    fn deploy_token_validation_blocks_shell_injection() {
        assert!(is_safe_deploy_token("192.168.1.50"));
        assert!(is_safe_deploy_token("gpu-node-01.local"));
        assert!(is_safe_deploy_token("DOMAIN\\operator"));
        assert!(!is_safe_deploy_token(""));
        assert!(!is_safe_deploy_token("192.168.1.50; rm -rf /"));
        assert!(!is_safe_deploy_token("host$(whoami)"));
    }

    #[test]
    fn auto_rpc_split_excludes_high_rtt_tailscale_wan_but_keeps_low_rtt_direct() {
        assert!(is_auto_rpc_split_latency_eligible("direct_ethernet", 0.4));
        assert!(is_auto_rpc_split_latency_eligible("home_lan", 1.8));
        assert!(is_auto_rpc_split_latency_eligible("tailscale_encrypted_wan", 1.7));
        assert!(is_auto_rpc_split_latency_eligible("tailscale_encrypted_wan", 14.9));
        assert!(!is_auto_rpc_split_latency_eligible("tailscale_encrypted_wan", 15.0));
        assert!(!is_auto_rpc_split_latency_eligible("tailscale_encrypted_wan", 38.2));
        assert!(is_auto_rpc_split_latency_eligible("wan_public", 12.0));
        assert!(!is_auto_rpc_split_latency_eligible("wan_public", 160.0));
    }

    #[test]
    fn pair_code_brute_force_window_throttles_after_20_misses_and_resets() {
        let mut win = (1_000u64, 0u32);
        for _ in 0..20 {
            assert!(check_and_record_pair_code_miss(&mut win, 1_010, true));
        }
        assert!(!check_and_record_pair_code_miss(&mut win, 1_020, false));
        // After 60s window expires, attempts reset cleanly
        assert!(check_and_record_pair_code_miss(&mut win, 1_070, false));
    }

    #[test]
    fn auto_rpc_first_tensor_split_weights_heterogeneous_peers_before_hub_gpus() {
        // 24 GB peer (20,400 MiB safe) + 24 GB Hub (21,200 MiB safe) -> RPC0 first, Hub GPU0 last
        let balanced = build_auto_rpc_first_tensor_split(&[20_400], &[21_200]).unwrap();
        assert_eq!(balanced, "18.8,19.3");

        // Heterogeneous 8 GB laptop peer (6,100 MiB safe) + 24 GB Hub (21,200 MiB safe) -> ~1 : 4 ratio!
        let mixed = build_auto_rpc_first_tensor_split(&[6_100], &[21_200]).unwrap();
        assert_eq!(mixed, "4.8,19.3");

        // Multi-GPU Hub (24 GB + 12 GB local cards) AFTER 2 RPC peers -> [RPC0, RPC1, Hub_GPU0, Hub_GPU1]
        let multi_hub =
            build_auto_rpc_first_tensor_split(&[20_400, 10_800], &[21_200, 11_000]).unwrap();
        assert_eq!(multi_hub, "18.8,9.4,19.3,9.4");

        // Pure remote 2-peer RPC (`RPC0,RPC1`, no local Hub GPUs)
        let remote_only = build_auto_rpc_first_tensor_split(&[20_400, 10_800], &[]).unwrap();
        assert_eq!(remote_only, "18.8,9.4");
    }

    #[test]
    fn one_click_deploy_auto_transport_prefers_winrm_only_on_windows_hubs() {
        assert_eq!(
            select_one_click_transport_order("windows", "auto", None, None, true),
            vec!["winrm", "ssh"]
        );
        assert_eq!(
            select_one_click_transport_order("windows", "auto", Some("/keys/id_ed25519"), None, true),
            vec!["ssh", "winrm"]
        );
        // On non-Windows Hubs (`hub_is_windows = false`), never auto-prepend `"winrm"` even if winrm_cred_path is set!
        assert_eq!(
            select_one_click_transport_order("windows", "auto", None, Some("/tmp/cred.xml"), false),
            vec!["ssh"]
        );
        assert_eq!(
            select_one_click_transport_order("linux", "auto", None, None, true),
            vec!["ssh"]
        );
        assert_eq!(
            select_one_click_transport_order("windows", "winrm", None, None, true),
            vec!["winrm"]
        );
    }

