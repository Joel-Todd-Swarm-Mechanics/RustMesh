use super::*;
use crate::doctor::{
    engine_install_guidance_for_os, evaluate_llama_gpu_device_doctor_check,
    evaluate_macos_pmset_doctor_check, evaluate_macos_uma_wired_limit_doctor_check,
    evaluate_pascal_p40_doctor_check, macos_iogpu_wired_launchdaemon_one_liner,
    MACOS_HEADLESS_PMSET_REMEDIATION,
};
use crate::engine_cli::is_system_or_app_bundle_path;
use crate::hardening::{
    compute_transient_stability_power_cap_w, parse_linux_pcie_aspm_policy,
    windows_nic_and_stability_hardening_script, MACOS_HEADLESS_PMSET_ARGS,
};
use crate::local_engines::parse_openai_models_http_response;
use crate::probe::{
    detect_bar1_p2p_from_output, detect_tb5_rdma_from_output, estimate_gpu_specs,
    format_macos_active_nics, parse_macos_ifconfig_active_nics,
    parse_macos_ifconfig_max_link_mbps, parse_macos_media_speed_mbps,
};
use crate::quic_join_session::{
    encode_powershell_utf16le_base64, is_supervised_env_values,
    launchctl_print_shows_service_active, render_linux_systemd_user_unit,
    render_macos_launchd_plist, validate_autostart_custom_name, validate_autostart_ticket_path,
    xml_escape_plist_str,
};
use crate::upstream::{
    classify_upstream_delta, is_apache2_compatible_spdx, load_upstream_watermark,
    parse_github_repo_snapshot, save_upstream_watermark_atomic, upstream_repo_tier,
    UpstreamSeenEntry, UpstreamWatermarkFile, UPSTREAM_WATCHLIST,
};

#[test]
fn detects_tb5_rdma_jaccl_and_bar1_p2p_dma_outputs_accurately() {
    assert!(detect_tb5_rdma_from_output(
        "device\tnode GUID\nrdma_en4\t001122334455"
    ));
    assert!(!detect_tb5_rdma_from_output("lo0 en0 utun0"));

    assert!(detect_bar1_p2p_from_output(
        "        GPU0    GPU1\nGPU0    X       OK\nGPU1    OK      X\n"
    ));
    assert!(!detect_bar1_p2p_from_output(
        "        GPU0    GPU1\nGPU0    X       NS\nGPU1    NS      X\n"
    ));
}

#[test]
fn link_diagnostics_flag_legacy_cat5_100m_vs_cat5e_1g() {
    assert!(describe_link_diagnostic(Some(100)).contains("WARNING: 100 Mbps"));
    assert!(describe_link_diagnostic(Some(1000)).contains("1 Gbps"));
    assert!(describe_link_diagnostic(Some(2500)).contains("2.5GbE"));
}

#[test]
fn ticket_file_parser_ignores_comments_and_blank_lines() {
    let tmp = std::env::temp_dir().join("rustmesh_test_ticket.txt");
    std::fs::write(&tmp, "# RustMesh USB Ticket\n\n  rustmesh1:abc123  \n").unwrap();
    let parsed = read_ticket_from_file(&tmp).unwrap();
    assert_eq!(parsed, "rustmesh1:abc123");
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn probes_local_workstation_hardware_cleanly() {
    let hw = probe_local_hardware(85);
    assert!(!hw.hostname.is_empty());
    if hw.accelerator_vendor == "cpu" {
        assert_eq!(hw.total_vram_or_uma_mib, 0);
        assert_eq!(hw.usable_vram_mib, 0);
    } else {
        assert!(hw.total_vram_or_uma_mib > 0);
        assert!(hw.usable_vram_mib > 0);
    }
}

#[test]
fn parses_local_openai_models_http_payload_excluding_embeddings() {
    let raw = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n\
        {\"object\":\"list\",\"data\":[{\"id\":\"qwen3-14b\"},{\"id\":\"nomic-embed-text\"}]}";
    let models = parse_openai_models_http_response(raw);
    assert_eq!(models, vec!["qwen3-14b".to_string()]);
}

#[test]
fn upstream_ecosystem_watchlist_and_github_parser_work() {
    assert!(crate::probe::parse_sysfs_bool("Y\n"));
    assert!(crate::probe::parse_sysfs_bool("1"));
    assert!(!crate::probe::parse_sysfs_bool("N"));
    assert!(UPSTREAM_WATCHLIST.len() >= 16);
    assert!(UPSTREAM_WATCHLIST.iter().any(|w| w.repo == "nvdriver/nvdriver"));
    assert!(UPSTREAM_WATCHLIST.iter().any(|w| w.repo == "nvdriver/nvdriver-windows"));
    assert!(UPSTREAM_WATCHLIST.iter().any(|w| w.repo == "intel/compute-runtime"));
    assert!(UPSTREAM_WATCHLIST.iter().any(|w| w.repo == "ggml-org/llama.cpp"));
    assert!(UPSTREAM_WATCHLIST.iter().any(|w| w.repo == "V3sr/chonk.cpp"));
    assert!(UPSTREAM_WATCHLIST.iter().any(|w| w.repo == "joshuaswarren/neuralsplice"));

    let sample = r#"{"stargazers_count":8717,"pushed_at":"2026-12-14T20:15:00Z","default_branch":"master","license":{"spdx_id":"MIT"}}"#;
    let parsed = parse_github_repo_snapshot(sample).expect("valid github repo payload");
    assert_eq!(parsed.0, 8717);
    assert_eq!(parsed.1, "2026-12-14T20:15:00Z");
    assert_eq!(parsed.2, "master");
    assert_eq!(parsed.3, "MIT");

    // Delta tracking & atomic watermark persistence tests
    assert_eq!(classify_upstream_delta(None, true, Some("v0.2.33"), "2026-12-16T10:00:00Z"), "first_seen");
    assert_eq!(classify_upstream_delta(None, false, None, "unreachable"), "unreachable");
    let prev = UpstreamSeenEntry {
        latest_release: Some("v0.2.32".to_string()),
        pushed_at: "2026-12-15T00:00:00Z".to_string(),
        checked_epoch_s: 1_797_000_000,
    };
    assert_eq!(
        classify_upstream_delta(Some(&prev), true, Some("v0.2.32"), "2026-12-15T00:00:00Z"),
        "unchanged"
    );
    assert_eq!(
        classify_upstream_delta(Some(&prev), true, Some("v0.2.33"), "2026-12-16T00:00:00Z"),
        "new_release"
    );
    assert_eq!(
        classify_upstream_delta(Some(&prev), true, Some("v0.2.32"), "2026-12-16T00:00:00Z"),
        "new_commits"
    );
    assert_eq!(upstream_repo_tier("ggml-org/llama.cpp", "inference_engine"), "tier1_runtime_binaries");
    assert_eq!(upstream_repo_tier("intel/compute-runtime", "gpu_driver_intel"), "tier2_drivers_and_patterns");

    let tmp_wm = std::env::temp_dir().join(format!("rustmesh_wm_test_{}.json", std::process::id()));
    let mut wm = UpstreamWatermarkFile {
        updated_epoch_s: 1_797_400_000,
        ..Default::default()
    };
    wm.repos.insert("Niko1221/Strata".to_string(), prev.clone());
    save_upstream_watermark_atomic(&tmp_wm, &wm).expect("atomic save watermark");
    let reloaded = load_upstream_watermark(&tmp_wm);
    assert_eq!(reloaded.repos.get("Niko1221/Strata"), Some(&prev));
    let _ = std::fs::remove_file(&tmp_wm);
}

#[test]
fn doctor_report_has_structured_checks_and_os_guidance() {
    let rep = build_local_doctor_report();
    assert_eq!(rep["ok"], json!(true));
    let checks = rep["checks"].as_array().expect("doctor checks array");
    assert!(checks.len() >= 5);
    assert!(checks.iter().any(|c| c["id"] == "gpu_probe"));
    assert!(checks.iter().any(|c| c["id"] == "inference_engines"));
    assert!(engine_install_guidance_for_os("windows").contains("winget"));
    assert!(engine_install_guidance_for_os("macos").contains("brew"));
    assert!(engine_install_guidance_for_os("macos").contains("rustmesh-node engine upgrade --backend metal"));
    assert!(engine_install_guidance_for_os("linux").contains("llama.cpp"));

    // Verify Tesla P40 ECC-on (23,040 MiB) vs ECC-off (24,576 MiB) doctor checks
    let (ecc_on_chk, ecc_on_acts) =
        evaluate_pascal_p40_doctor_check("NVIDIA Tesla P40", 23_040).expect("P40 check");
    assert_eq!(ecc_on_chk["id"], "pascal_sm61_safety");
    assert_eq!(ecc_on_chk["status"], "WARN");
    assert!(ecc_on_acts.iter().any(|a| a.contains("nvidia-smi -e 0")));
    assert!(ecc_on_acts.iter().any(|a| a.contains("CUDA 13")));

    let (ecc_off_chk, _) =
        evaluate_pascal_p40_doctor_check("NVIDIA Tesla P40", 24_576).expect("P40 check");
    assert_eq!(ecc_off_chk["status"], "PASS");
    assert!(evaluate_pascal_p40_doctor_check("NVIDIA GeForce RTX 4090", 24_564).is_none());

    // Verify live CUDA 13.5 vs R595 driver-mismatch detection in doctor check
    let (gpu_ok_chk, gpu_ok_acts, gpu_ok) = evaluate_llama_gpu_device_doctor_check(
        "NVIDIA B300 SXM6 PC",
        275_040,
        "Available devices:\n  CUDA0: NVIDIA B300 SXM6 PC (274106 MiB)\n",
        true,
    )
    .expect("gpu ok check");
    assert_eq!(gpu_ok_chk["status"], "PASS");
    assert!(gpu_ok_acts.is_empty());
    assert!(gpu_ok);

    let (mismatch_chk, mismatch_acts, mismatch_ok) = evaluate_llama_gpu_device_doctor_check(
        "NVIDIA B300 SXM6 PC",
        275_040,
        "Available devices:\n  (none)\n",
        true,
    )
    .expect("driver mismatch check");
    assert_eq!(mismatch_chk["status"], "FAIL");
    assert!(!mismatch_ok);
    assert!(mismatch_acts.iter().any(|a| a.contains("--backend cuda12")));
    assert!(evaluate_llama_gpu_device_doctor_check("CPU-only", 0, "Available devices:\n  (none)\n", true).is_none());
}

#[test]
fn verified_beacon_filter_accepts_only_exact_pinned_hub_id_and_cert() {
    let hub_id = MeshNodeIdentity::generate();
    let rogue_id = MeshNodeIdentity::generate();
    let cert_hex = "aabbccddeeff00112233445566778899aabbccddeeff00112233445566778899";
    let ticket = MeshJoinTicket::issue(&hub_id, "test-cluster", "192.168.1.10:11436", cert_hex, 3600);
    let legit_src: std::net::SocketAddr = "192.168.1.42:51000".parse().unwrap();
    let spoof_src: std::net::SocketAddr = "192.168.1.99:51000".parse().unwrap();
    let unsigned_src: std::net::SocketAddr = "192.168.1.77:51000".parse().unwrap();

    let mut spoof_cert_beacon = rustmesh_net::LanDiscoveryBeacon {
        magic: "RUSTMESH_LAN_V1".into(),
        cluster_id: "test-cluster".into(),
        hub_node_id: hub_id.node_id.clone(),
        hub_quic_port: 11436,
        hub_cert_sha256_hex: "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".into(),
        emitted_at_epoch_s: now_epoch_s(),
        hub_pubkey_hex: String::new(),
        signature_hex: String::new(),
    };
    spoof_cert_beacon.sign_with(&rogue_id);

    let unsigned_matching_beacon = rustmesh_net::LanDiscoveryBeacon {
        magic: "RUSTMESH_LAN_V1".into(),
        cluster_id: "test-cluster".into(),
        hub_node_id: hub_id.node_id.clone(),
        hub_quic_port: 11436,
        hub_cert_sha256_hex: cert_hex.into(),
        emitted_at_epoch_s: now_epoch_s(),
        hub_pubkey_hex: String::new(),
        signature_hex: String::new(),
    };

    let mut legit_beacon = rustmesh_net::LanDiscoveryBeacon {
        magic: "RUSTMESH_LAN_V1".into(),
        cluster_id: "test-cluster".into(),
        hub_node_id: hub_id.node_id.clone(),
        hub_quic_port: 11436,
        hub_cert_sha256_hex: cert_hex.into(),
        emitted_at_epoch_s: now_epoch_s(),
        hub_pubkey_hex: String::new(),
        signature_hex: String::new(),
    };
    legit_beacon.sign_with(&hub_id);

    let beacons = vec![
        (spoof_src, spoof_cert_beacon),
        (unsigned_src, unsigned_matching_beacon),
        (legit_src, legit_beacon),
    ];
    let matched = filter_verified_beacon_hub_addrs(&[ticket], &beacons);
    assert_eq!(matched, vec!["192.168.1.42:11436".parse().unwrap()]);
}

#[test]
fn os_keep_awake_tick_and_disk_free_probe_succeed() {
    keep_system_awake_tick();
    let free_gb = probe_disk_free_gb(&std::env::temp_dir());
    assert!(free_gb > 0.0, "temp dir disk free probe should report positive GB");
    assert_eq!(compute_transient_stability_power_cap_w(350.0, 100.0, None, true), Some(280));
    assert_eq!(compute_transient_stability_power_cap_w(350.0, 100.0, None, false), None);
    assert_eq!(compute_transient_stability_power_cap_w(130.0, 60.0, None, true), None);
    assert_eq!(compute_transient_stability_power_cap_w(350.0, 100.0, Some(260), false), Some(260));
}

#[test]
fn windows_nic_hardening_script_covers_all_power_crash_fixes_with_zero_hardcodes() {
    let s = windows_nic_and_stability_hardening_script();
    assert!(s.contains("Get-NetAdapter -Physical"), "must enumerate physical NICs dynamically");
    assert!(s.contains("*Idle Power Down*"), "must disable Intel I226-V / I219-LM Idle Power Down");
    assert!(s.contains("*Energy*Efficient*Ethernet*"), "must disable EEE across all vendors");
    assert!(s.contains("*Ultra Low Power*"), "must disable Ultra Low Power mode");
    assert!(s.contains("*Power Saving Mode*"), "must disable NIC Power Saving Mode");
    assert!(s.contains("*Wake on Magic Packet*"), "must enable Wake on Magic Packet");
    assert!(s.contains("TrustedHosts"), "must safely append private ranges when WinRM runs");
    assert!(!s.contains("I226-V"), "must NOT hardcode any single NIC vendor model");
}

#[test]
fn repo_audit_enforces_zero_hardcoded_paths_prices_and_model_ids() {
    let tmp = std::env::temp_dir().join(format!("rustmesh_hardcode_audit_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let src_dir = tmp.join("crates").join("sample").join("src");
    std::fs::create_dir_all(&src_dir).expect("create temp audit dir");
    let bad_file = src_dir.join("lib.rs");
    std::fs::write(
        &bad_file,
        "pub fn bad() -> (&'static str, &'static str, &'static str) {\n\
         \t(\"E:\\\\Models\\\\weights.gguf\", \"~$499\", \"deepseek-ai/DeepSeek-V4\")\n\
         }\n",
    )
    .expect("write synthetic hardcode file");

    let report = crate::cleanroom::run_cleanroom_repo_audit(&tmp);
    assert_eq!(report["passed"], serde_json::json!(false));
    assert!(
        report["hardcode_hits"].as_u64().unwrap_or(0) >= 3,
        "expected >=3 hardcode hits, got: {report}"
    );

    std::fs::write(
        &bad_file,
        "pub fn clean() -> Option<String> {\n\
         \tstd::env::var(\"RUSTMESH_MODELS_DIR\").ok()\n\
         }\n",
    )
    .expect("write clean file");
    let clean_report = crate::cleanroom::run_cleanroom_repo_audit(&tmp);
    assert_eq!(clean_report["passed"], serde_json::json!(true), "clean report failed: {clean_report}");
    assert_eq!(clean_report["hardcode_hits"], serde_json::json!(0));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn macos_ifconfig_nic_speeds_launchd_plist_escaping_and_cross_os_engine_guards_work() {
    assert_eq!(parse_macos_media_speed_mbps("autoselect (1000baseT <full-duplex>)"), Some(1_000));
    assert_eq!(parse_macos_media_speed_mbps("autoselect (2500Base-T <full-duplex>)"), Some(2_500));
    assert_eq!(parse_macos_media_speed_mbps("autoselect (5000Base-T <full-duplex>)"), Some(5_000));
    assert_eq!(
        parse_macos_media_speed_mbps("autoselect (10Gbase-T <full-duplex,flow-control>)"),
        Some(10_000)
    );
    assert_eq!(parse_macos_media_speed_mbps("autoselect (25Gbase-SR <full-duplex>)"), Some(25_000));
    assert_eq!(parse_macos_media_speed_mbps("autoselect (100Gbase-SR4 <full-duplex>)"), Some(100_000));

    let sample_ifconfig = "\
lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384\n\
\tinet 127.0.0.1 netmask 0xff000000\n\
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n\
\tmedia: autoselect (2500Base-T <full-duplex>)\n\
\tstatus: active\n\
en1: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n\
\tmedia: autoselect (10Gbase-T <full-duplex>)\n\
\tstatus: inactive\n\
bridge0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n\
\tmedia: <unknown type>\n\
\tstatus: active\n\
utun2: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1280\n\
\tstatus: active\n";

    let nics = parse_macos_ifconfig_active_nics(sample_ifconfig);
    assert_eq!(nics.len(), 2);
    assert_eq!(nics[0].name, "en0");
    assert_eq!(nics[0].speed_mbps, Some(2_500));
    assert_eq!(nics[1].name, "bridge0");
    assert_eq!(nics[1].speed_mbps, None);
    assert_eq!(parse_macos_ifconfig_max_link_mbps(sample_ifconfig), Some(2_500));
    let formatted = format_macos_active_nics(sample_ifconfig);
    assert!(formatted.iter().any(|s| s.contains("en0: 2500Mbps")));
    assert!(formatted.iter().any(|s| s.contains("bridge0")));
    let ifcfg_with_ip = "\
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 192.0.2.15 netmask 0xffffff00 broadcast 192.0.2.255
\tmedia: autoselect (2500Base-T <full-duplex>)
\tstatus: active
";
    assert_eq!(
        crate::probe::parse_macos_ifconfig_speed_for_ip(ifcfg_with_ip, "192.0.2.15"),
        Some(2_500)
    );
    assert_eq!(
        crate::probe::parse_macos_ifconfig_speed_for_ip(ifcfg_with_ip, "198.51.100.9"),
        None
    );

    // macOS UMA doctor check
    let (uma_stock, acts_stock) = evaluate_macos_uma_wired_limit_doctor_check(131_072, Some(0));
    assert_eq!(uma_stock["status"], "INFO");
    assert!(acts_stock.is_empty());
    let (uma_custom, _) = evaluate_macos_uma_wired_limit_doctor_check(131_072, Some(117_964));
    assert_eq!(uma_custom["status"], "PASS");
    let (uma_over, acts_over) = evaluate_macos_uma_wired_limit_doctor_check(131_072, Some(130_000));
    assert_eq!(uma_over["status"], "WARN");
    assert!(!acts_over.is_empty());

    // Linux PCIe ASPM policy parser
    assert_eq!(
        parse_linux_pcie_aspm_policy("default [performance] powersave powersupersave\n"),
        "performance"
    );
    assert_eq!(parse_linux_pcie_aspm_policy(""), "unavailable");

    // System / .app bundle guard for resolve_engine_install_dir
    assert!(is_system_or_app_bundle_path(Path::new("/usr/local/bin")));
    assert!(is_system_or_app_bundle_path(Path::new("/opt/homebrew/bin")));
    assert!(is_system_or_app_bundle_path(Path::new(
        "/Applications/RustMesh.app/Contents/MacOS"
    )));
    assert!(!is_system_or_app_bundle_path(Path::new(
        "/var/tmp/rustmesh/engine"
    )));

    // LaunchAgent XML plist escaping + RUSTMESH_SUPERVISED + canonical PATH + systemd PATH
    assert_eq!(xml_escape_plist_str("a&b<c>'\"d"), "a&amp;b&lt;c&gt;&apos;&quot;d");
    let plist = render_macos_launchd_plist(
        "/var/tmp/App & Support/RustMesh/start.sh",
        "/var/tmp/rm_home",
        "/var/tmp/App & Support/RustMesh/node.log",
    );
    assert!(plist.contains("<key>RUSTMESH_SUPERVISED</key><string>1</string>"));
    assert!(plist.contains(
        "/var/tmp/rm_home/.local/bin:/var/tmp/rm_home/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin"
    ));
    assert!(plist.contains("App &amp; Support"));

    let unit = render_linux_systemd_user_unit("/var/tmp/rustmesh-node", "join --reconnect");
    assert!(unit.contains("Environment=\"PATH=%h/.local/bin:/usr/local/cuda/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin\""));

    // Supervised fork-bomb guards & launchctl print active detection
    assert!(!is_supervised_env_values(None, None));
    assert!(!is_supervised_env_values(Some("0"), Some("0")));
    assert!(is_supervised_env_values(Some("1"), None));
    assert!(is_supervised_env_values(None, Some("com.rustmesh.node")));
    assert!(launchctl_print_shows_service_active(
        true,
        "com.rustmesh.node = {\n\tstate = running\n\tpid = 4219\n}\n"
    ));
    assert!(!launchctl_print_shows_service_active(
        false,
        "Could not find service \"com.rustmesh.node\" in domain for uid: 501"
    ));
    assert!(!launchctl_print_shows_service_active(
        true,
        "com.rustmesh.node = {\n\tstate = not running\n}\n"
    ));

    // Headless macOS pmset doctor & harden verification + wired UMA LaunchDaemon persistence
    let one_liner = macos_iogpu_wired_launchdaemon_one_liner(111_411);
    assert!(one_liner.contains("/Library/LaunchDaemons/com.rustmesh.iogpu-wired.plist"));
    assert!(one_liner.contains("iogpu.wired_limit_mb=111411"));
    assert_eq!(
        format!("sudo pmset {}", MACOS_HEADLESS_PMSET_ARGS.join(" ")),
        MACOS_HEADLESS_PMSET_REMEDIATION
    );
    let (pm_warn, pm_acts) = evaluate_macos_pmset_doctor_check(Some(
        "System-wide power settings:\nCurrently in use:\n standby              1\n sleep                10 (sleep prevented by coreaudiod)\n autopoweroff         1\n tcpkeepalive         0\n",
    ));
    assert_eq!(pm_warn["status"], "WARN");
    assert!(pm_acts.iter().any(|a| a.contains(MACOS_HEADLESS_PMSET_REMEDIATION)));
    let (pm_ok, pm_ok_acts) = evaluate_macos_pmset_doctor_check(Some(
        "System-wide power settings:\nCurrently in use:\n standby              0\n Sleep On Power Button 1\n sleep                0\n autopoweroff         0\n tcpkeepalive         1\n womp                 1\n",
    ));
    assert_eq!(pm_ok["status"], "PASS");
    assert!(pm_ok_acts.is_empty());

    // Remote verify SSH helper & script checks
    assert!(crate::script_ops::remote_verify::is_safe_env_var_name("RUSTMESH_MAC_PASS"));
    assert!(!crate::script_ops::remote_verify::is_safe_env_var_name("BAD;CMD"));
    assert!(crate::script_ops::remote_verify::is_safe_ssh_pubkey_line(
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB rustmesh-oob"
    ));
    let remote_sh = crate::script_ops::remote_verify::build_remote_verify_sh("macos", false, false);
    assert!(remote_sh.contains("rustmesh-tray"));
    assert!(remote_sh.contains("xcode-select -p"));

    // Direct macOS LaunchDaemon/LaunchAgent plist (no /bin/sh wrapper, HOME preserved for TN3179)
    let direct_plist = crate::quic_join_session::render_macos_launchd_plist_direct(
        &[
            "/var/tmp/rm_home/.local/bin/rustmesh-node".to_string(),
            "join".to_string(),
            "--auto-openai".to_string(),
            "--start-rpc".to_string(),
        ],
        "/var/tmp/rm_home",
        "/var/tmp/rm_home/.rustmesh/logs/rustmesh-node.log",
    );
    assert!(direct_plist.contains("<key>HOME</key><string>/var/tmp/rm_home</string>"));
    assert!(direct_plist.contains("<string>--auto-openai</string>"));
    assert!(!direct_plist.contains("<key>UserName</key>"));

    // Adopted single-client rpc-server liveness via EADDRINUSE (`is_port_bound`)
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("ephemeral bind");
    let bound_port = listener.local_addr().expect("local_addr").port();
    assert!(crate::local_engines::RpcChildGuard::is_port_bound(bound_port));
    drop(listener);
    // Darwin can keep a just-closed listener bound until the kernel finishes
    // disposing of the socket. Require actual release within this short deadline.
    #[cfg(target_os = "macos")]
    {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        while crate::local_engines::RpcChildGuard::is_port_bound(bound_port)
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    assert!(!crate::local_engines::RpcChildGuard::is_port_bound(bound_port));
    assert!(remote_sh.contains("apple-silicon-stress --json"));
    assert!(remote_sh.contains("rustmesh-studio --smoke-test --url"));
    assert!(remote_sh.contains("--requests 160 --concurrency 32"));
    assert!(remote_sh.contains("kill -TERM \"$DPID\""));
}

#[test]
fn all_24_apple_silicon_m1_to_m6_uma_and_heterogeneous_wan_stress_suite_passes() {
    let (m1_ultra_bw, _) = estimate_gpu_specs("Apple M1 Ultra", 131_072);
    assert!((m1_ultra_bw - 800.0).abs() < 1.0, "M1 Ultra expected 800 GB/s, got {m1_ultra_bw}");
    let (m6_ultra_bw, _) = estimate_gpu_specs("M6 Ultra", 524_288);
    assert!((m6_ultra_bw - 1_228.8).abs() < 1.0, "M6 Ultra expected 1228.8 GB/s, got {m6_ultra_bw}");

    let report = crate::script_ops::apple_silicon_stress::run_apple_silicon_stress_suite();
    assert!(
        report.passed && report.failures == 0 && report.chips_verified == 24,
        "Apple Silicon stress suite failed ({}): {:?}",
        report.summary_line,
        report.failure_details
    );
    assert!(report.summary_line.starts_with("APPLE_SILICON_STRESS_PASSED: chips=24/24 "));
}

#[test]
fn claude_provenance_exclusion_and_mitnc_license_quarantine_gates_work() {
    // 1. Upstream SPDX licence compatibility & MITNC-1.0 / NOASSERTION quarantine detector
    assert!(is_apache2_compatible_spdx("MIT"));
    assert!(is_apache2_compatible_spdx("Apache-2.0"));
    assert!(is_apache2_compatible_spdx("BSD-3-Clause"));
    assert!(!is_apache2_compatible_spdx("NOASSERTION"));
    assert!(!is_apache2_compatible_spdx("NOASSERTION (MITNC-1.0)"));
    assert!(!is_apache2_compatible_spdx("LicenseRef-MITNC-1.0"));
    assert!(!is_apache2_compatible_spdx("GPL-3.0-only"));
    assert!(!is_apache2_compatible_spdx("NONE"));

    let mitnc_gh = r#"{"stargazers_count":4200,"pushed_at":"2026-12-20T12:00:00Z","default_branch":"main","license":{"key":"other","name":"MITNC-1.0","spdx_id":"NOASSERTION"}}"#;
    let (_, _, _, parsed_lic) = parse_github_repo_snapshot(mitnc_gh).expect("mitnc github payload");
    assert_eq!(parsed_lic, "NOASSERTION (MITNC-1.0)");
    assert!(!is_apache2_compatible_spdx(&parsed_lic));

    // 2. Git commit provenance scanner catches Claude / Claude Code trailers & Anthropic emails
    let clean_log = concat!(
        "91ce72675a87\tdev@example.org\tdev@example.org\tUpgrade Studio target safety\nSigned-off-by: Dev <dev@example.org>\x1e",
        "bbf6366a1122\tmaint@example.org\tmaint@example.org\tHarden v2.3 runtime\x1e"
    );
    assert!(cleanroom::audit_commit_provenance_log(clean_log).is_empty());

    let tainted_claude_coauthor = format!(
        "deadbeef1234\tuser@example.org\tuser@example.org\tAdd feature\n\n{}: {} <{}>\x1e",
        "Co-Authored-By", "Claude", "noreply@anthropic.com"
    );
    let hits1 = cleanroom::audit_commit_provenance_log(&tainted_claude_coauthor);
    assert_eq!(hits1.len(), 1);
    assert!(hits1[0].contains("prohibited_claude_commit_provenance"));

    let tainted_claude_code = format!(
        "feedface5678\tuser@example.org\tuser@example.org\tRefactor\n\n{} {}\x1e",
        "Generated with", "Claude Code"
    );
    let hits2 = cleanroom::audit_commit_provenance_log(&tainted_claude_code);
    assert_eq!(hits2.len(), 1);

    // 3. File-level repo-audit detector blocks MITNC-1.0 headers, Cargo licences, and Claude markers
    let mitnc_line = format!("// spdx-license-identifier: {}-1.0", "licenseref-mitnc");
    assert_eq!(
        cleanroom::detect_prohibited_claude_or_mitnc_line(&mitnc_line, "lib.rs"),
        Some("prohibited_mitnc_license_contamination")
    );
    let cargo_mitnc = format!("license = \"{}-1.0\"", "mitnc");
    assert_eq!(
        cleanroom::detect_prohibited_claude_or_mitnc_line(&cargo_mitnc, "Cargo.toml"),
        Some("prohibited_mitnc_license_contamination")
    );
    assert_eq!(
        cleanroom::detect_prohibited_claude_or_mitnc_line("license = \"gpl-3.0\"", "Cargo.toml"),
        Some("non_apache2_compatible_cargo_license")
    );
    assert_eq!(
        cleanroom::detect_prohibited_claude_or_mitnc_line("license = \"apache-2.0\"", "Cargo.toml"),
        None
    );
}

#[test]
fn autostart_custom_name_ticket_path_and_powershell_encoding_validation() {
    // 1. Strict custom_name allowlist: [A-Za-z0-9._-], 1..=64 chars, non-leading '-'
    assert_eq!(
        validate_autostart_custom_name("gpu-node_01.lan").unwrap(),
        "gpu-node_01.lan"
    );
    assert_eq!(validate_autostart_custom_name("A").unwrap(), "A");
    let max_len = "a".repeat(64);
    assert_eq!(validate_autostart_custom_name(&max_len).unwrap(), max_len);
    let too_long = "a".repeat(65);
    assert!(validate_autostart_custom_name(&too_long).is_err());

    for bad_name in [
        "",
        "-leading-dash",
        "bad name",
        "node;whoami",
        "node\"quote",
        "node$env",
        "node`id`",
        "node\nExecStart=evil",
        "node\revil",
        "node\0evil",
        "sub/node",
        "sub\\node",
    ] {
        assert!(
            validate_autostart_custom_name(bad_name).is_err(),
            "unsafe custom_name '{bad_name:?}' must be rejected"
        );
    }

    // 2. Autostart ticket path injection rejection
    assert!(validate_autostart_ticket_path(Path::new("join-ticket.txt")).is_ok());
    assert!(validate_autostart_ticket_path(Path::new("subdir/my folder/join-ticket.txt")).is_ok());
    for bad_path in [
        "",
        "ticket\nExecStart=/bin/sh",
        "ticket\rbad",
        "ticket\0bad",
        "ticket\"quote",
        "ticket$HOME",
        "ticket`whoami`",
    ] {
        assert!(
            validate_autostart_ticket_path(Path::new(bad_path)).is_err(),
            "unsafe ticket_path '{bad_path:?}' must be rejected"
        );
    }

    // 3. UTF-16LE Base64 encoding for Windows PowerShell -EncodedCommand
    assert_eq!(encode_powershell_utf16le_base64("a"), "YQA=");
    assert_eq!(encode_powershell_utf16le_base64("hi"), "aABpAA==");
    assert_eq!(encode_powershell_utf16le_base64("abc"), "YQBiAGMA");

    // 4. Single safe filename enforcement for hub archives and release manifest binaries
    assert!(rustmesh_core::engine_updater::is_safe_single_filename("rustmesh-node.exe"));
    assert!(rustmesh_core::engine_updater::is_safe_single_filename("rustmesh-daemon"));
    for bad_bin in ["", ".", "..", "../evil.exe", "dir/bin", "dir\\bin", "x:bin", "bin\0", "bin\n"] {
        assert!(
            !rustmesh_core::engine_updater::is_safe_single_filename(bad_bin),
            "unsafe binary filename '{bad_bin:?}' must be rejected"
        );
    }
}
