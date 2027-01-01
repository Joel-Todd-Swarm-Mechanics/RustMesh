use super::*;
use std::time::Instant;
use rustmesh_core::{EnrolledMeshNode, InterconnectTier};
use tokio::net::TcpStream;

#[test]
fn signed_join_ticket_roundtrip_and_tamper_and_expiry_rejection() {
    let hub_id = MeshNodeIdentity::generate();
    let (_, _, fp) = generate_self_signed_quic_cert(&hub_id.node_id).unwrap();
    let ticket = MeshJoinTicket::issue(&hub_id, "rustmesh-home-mesh", "127.0.0.1:11436", &fp, 600);
    let encoded = ticket.encode().unwrap();
    assert!(encoded.starts_with(RUSTMESH_TICKET_PREFIX));

    let decoded = MeshJoinTicket::decode_and_verify(&encoded, now_epoch_s()).unwrap();
    assert_eq!(decoded.payload.hub_node_id, hub_id.node_id);
    assert_eq!(decoded.payload.hub_cert_sha256_hex, fp);

    // Tamper with payload -> signature must fail
    let mut tampered = decoded.clone();
    tampered.payload.hub_quic_addr = "10.0.0.99:9999".to_string();
    let tampered_enc = tampered.encode().unwrap();
    assert!(MeshJoinTicket::decode_and_verify(&tampered_enc, now_epoch_s()).is_err());

    // Expired clock -> must reject
    let expired_now = decoded.payload.expires_at_epoch_s + 10;
    assert!(MeshJoinTicket::decode_and_verify(&encoded, expired_now).is_err());
}

#[tokio::test]
async fn encrypted_quic_hub_peer_registration_rtt_and_localhost_rpc_tunnel_end_to_end() {
    // 1. Start mock localhost-only rpc-server echo listener (echoes multiple frames on one open socket)
    let mock_rpc = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let mock_rpc_port = mock_rpc.local_addr().unwrap().port();
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = mock_rpc.accept().await {
            let mut buf = [0u8; 256];
            while let Ok(n) = sock.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                let _ = sock.write_all(&buf[..n]).await;
            }
        }
    });

    // 2. Start QUIC TLS 1.3 Mesh Hub
    let hub_identity = MeshNodeIdentity::generate();
    let hub = MeshQuicHub::bind("127.0.0.1:0".parse().unwrap(), hub_identity, "test-mesh")
        .unwrap();
    let ticket = hub.issue_join_ticket(None, 300);

    // 3. Peer joins using signed + fingerprint-pinned ticket
    let client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    client.spawn_rpc_tunnel_responder(Some(mock_rpc_port));

    let rtt_ms = client.measure_rtt_ms().await.unwrap();
    assert!((0.0..250.0).contains(&rtt_ms));

    let peer_node = EnrolledMeshNode {
        node_id: "rmnode-mac-studio-test".into(),
        hostname: "mac-studio.local".into(),
        os_family: "macos".into(),
        arch: "aarch64".into(),
        accelerator_vendor: "apple".into(),
        gpu_model: "Apple M4 Max 64GB".into(),
        total_vram_or_uma_mib: 65_536,
        usable_vram_mib: 49_152,
        mem_bandwidth_gbps: 546.0,
        fp16_tflops: 28.0,
        interconnect: InterconnectTier::Thunderbolt5RdmaJaccl,
        rtt_ms,
        link_bandwidth_gbps: 80.0,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: true,
        available_engines: vec!["mlx_jaccl".into(), "mistral_rs".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 75,
        last_seen_epoch_s: now_epoch_s(),
    };

    let reply = client
        .register_node(peer_node, Some(mock_rpc_port))
        .await
        .unwrap();
    let tunnel_addr = match reply {
        MeshStreamReply::Registered {
            assigned_local_rpc_tunnel: Some(addr),
            ..
        } => addr,
        other => panic!("Expected Registered with tunnel endpoint, got {other:?}"),
    };

    // 4. Verify hub's loopback tunnel forwards multiple sequential ping-pong frames with ZERO stall!
    let mut hub_tcp = TcpStream::connect(&tunnel_addr).await.unwrap();
    let _ = hub_tcp.set_nodelay(true);
    for payload in [
        b"GGML_TENSOR_FRAME_1_TOKEN_DECODE".as_slice(),
        b"GGML_TENSOR_FRAME_2_NEXT_TOKEN__".as_slice(),
    ] {
        hub_tcp.write_all(payload).await.unwrap();
        let mut echoed = vec![0u8; payload.len()];
        hub_tcp.read_exact(&mut echoed).await.unwrap();
        assert_eq!(echoed.as_slice(), payload);
    }

    // 5. Confirm peer appears live in hub registry
    let peers = hub.registry.list_peers();
    assert_eq!(peers.len(), 1);
    assert_eq!(peers[0].node.node_id, "rmnode-mac-studio-test");

    client.close();
    hub.close();
}

#[tokio::test]
async fn dual_encrypted_quic_tunnels_forward_openai_http_and_reject_unauthorized_ports() {
    // 1. Mock localhost OpenAI HTTP server on peer
    let mock_oai = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let mock_oai_port = mock_oai.local_addr().unwrap().port();
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = mock_oai.accept().await {
            let mut buf = [0u8; 512];
            let _ = sock.read(&mut buf).await;
            let resp = b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
            let _ = sock.write_all(resp).await;
            let _ = sock.shutdown().await;
        }
    });

    // 2. Start QUIC Hub & peer with ONLY OpenAI port authorized (no RPC port)
    let hub = MeshQuicHub::bind(
        "127.0.0.1:0".parse().unwrap(),
        MeshNodeIdentity::generate(),
        "dual-tunnel-test",
    )
    .unwrap();
    let ticket = hub.issue_join_ticket(None, 300);
    let client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    client.spawn_dual_tunnel_responder(None, Some(mock_oai_port));

    let peer_node = EnrolledMeshNode {
        node_id: "rmnode-worker-1".into(),
        hostname: "worker-gpu-1".into(),
        os_family: "windows".into(),
        arch: "x86_64".into(),
        accelerator_vendor: "nvidia".into(),
        gpu_model: "NVIDIA GeForce RTX 3090".into(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 21_500,
        mem_bandwidth_gbps: 936.2,
        fp16_tflops: 35.6,
        interconnect: InterconnectTier::WiredLan1GbE,
        rtt_ms: 0.45,
        link_bandwidth_gbps: 1.0,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec!["qwen3-14b-q4".into()],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };

    let reply = client
        .register_node_full(peer_node, None, Some(mock_oai_port), 58, 110, 12)
        .await
        .unwrap();
    let oai_base = match reply {
        MeshStreamReply::Registered {
            assigned_local_openai_tunnel: Some(url),
            assigned_local_rpc_tunnel: None,
            ..
        } => url,
        other => panic!("Expected OpenAI tunnel only, got {other:?}"),
    };
    assert!(oai_base.starts_with("http://127.0.0.1:") && oai_base.ends_with("/v1"));

    // 3. Real HTTP request over hub's encrypted loopback tunnel -> peer mock OpenAI server
    let host_port = oai_base
        .trim_start_matches("http://")
        .trim_end_matches("/v1");
    let mut tcp = TcpStream::connect(host_port).await.unwrap();
    tcp.write_all(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut resp = String::new();
    tcp.read_to_string(&mut resp).await.unwrap();
    assert!(resp.contains("200 OK") && resp.contains("{\"ok\":true}"), "resp={resp}");

    // 4. Verify live thermal telemetry & OpenAI tunnel listing on hub registry
    let peers = hub.registry.openai_tunnel_peers();
    assert_eq!(peers.len(), 1);
    assert_eq!(peers[0].2.gpu_temp_c, 58);
    assert_eq!(peers[0].2.gpu_power_w, 110);

    // 5. Verify bound_addrs and clean shutdown
    assert!(!hub.bound_addrs().is_empty());
    assert!(!discover_local_bind_ipv4s().is_empty());
    client.close();
    hub.close();
}

#[tokio::test]
async fn resumable_blake3_verified_p2p_shard_streaming_over_quic_bbr_and_traversal_rejection() {
    let tmp_root = std::env::temp_dir().join(format!("rustmesh_shard_test_{}", now_epoch_s()));
    let src_dir = tmp_root.join("hub_shards");
    let dst_dir = tmp_root.join("peer_shards");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::create_dir_all(&dst_dir).unwrap();

    // Create a 640 KiB synthetic model shard (> 2x 256 KiB chunk size)
    let shard_name = "test-model-q4.gguf";
    let shard_path = src_dir.join(shard_name);
    let payload: Vec<u8> = (0..(640 * 1024)).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    std::fs::write(&shard_path, &payload).unwrap();
    let expected_digest = compute_file_blake3(&shard_path).unwrap();

    let hub = MeshQuicHub::bind(
        "127.0.0.1:0".parse().unwrap(),
        MeshNodeIdentity::generate(),
        "shard-sync-test",
    )
    .unwrap();
    hub.registry.set_shard_dir(src_dir.clone());
    let ticket = hub.issue_join_ticket(None, 300);
    let client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();

    // 1. Fresh download over QUIC BBR + BLAKE3 verify
    let dest_fresh = dst_dir.join("fresh.gguf");
    let got_fresh = client
        .pull_shard_verified(shard_name, &dest_fresh)
        .await
        .unwrap();
    assert_eq!(got_fresh.blake3_hex, expected_digest.blake3_hex);
    assert_eq!(got_fresh.size_bytes, payload.len() as u64);

    // 2. Resumable download from truncated partial file (first 200 KiB already on disk)
    let dest_resume = dst_dir.join("resumed.gguf");
    std::fs::write(&dest_resume, &payload[..(200 * 1024)]).unwrap();
    let got_resume = client
        .pull_shard_verified(shard_name, &dest_resume)
        .await
        .unwrap();
    assert_eq!(got_resume.blake3_hex, expected_digest.blake3_hex);
    assert_eq!(std::fs::read(&dest_resume).unwrap(), payload);

    // 3. Corrupt same-size file on disk MUST auto-heal via clean full re-fetch (v1.5.0)!
    let dest_corrupt = dst_dir.join("corrupt_same_size.gguf");
    std::fs::write(&dest_corrupt, vec![0xAAu8; payload.len()]).unwrap();
    let got_healed = client
        .pull_shard_verified(shard_name, &dest_corrupt)
        .await
        .expect("Corrupt shard on disk must auto-heal via clean retry");
    assert_eq!(got_healed.blake3_hex, expected_digest.blake3_hex);
    assert_eq!(std::fs::read(&dest_corrupt).unwrap(), payload);

    // 4. Path traversal attempts MUST be rejected fail-closed!
    let bad = client
        .pull_shard_verified("../secret.key", &dst_dir.join("bad.key"))
        .await;
    assert!(bad.is_err());

    client.close();
    hub.close();
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[tokio::test]
async fn happy_eyeballs_parallel_route_race_beats_blackhole_routes_subsecond() {
    let hub_id = MeshNodeIdentity::generate();
    let hub = MeshQuicHub::bind("127.0.0.1:0".parse().unwrap(), hub_id, "race-cluster").unwrap();

    // Put two dead/blackhole routes BEFORE the real live hub address!
    let dead1 = hub.issue_join_ticket(Some("192.0.2.1:11436"), 300);
    let dead2 = hub.issue_join_ticket(Some("198.51.100.1:11436"), 300);
    let live = hub.issue_join_ticket(None, 300);

    let t0 = Instant::now();
    let (client, winner_addr) = MeshQuicPeerClient::connect_fastest_ticket(
        &[dead1, dead2, live],
        Duration::from_secs(3),
    )
    .await
    .expect("Happy-Eyeballs race must connect to live route despite blackhole routes");
    let elapsed_ms = t0.elapsed().as_millis();
    assert_eq!(winner_addr, hub.local_addr.to_string());
    assert!(
        elapsed_ms < 1_500,
        "Happy-Eyeballs should connect sub-second without waiting on dead routes (got {elapsed_ms}ms)"
    );

    client.close();
    hub.close();
}

#[test]
fn tailscale_cgnat_classifier_and_adaptive_quic_mtu_transport() {
    // Tailscale RFC 6598 CGNAT range 100.64.0.0/10
    assert!(is_tailscale_cgnat_ip(Ipv4Addr::new(100, 64, 10, 1)));
    assert!(is_tailscale_cgnat_ip(Ipv4Addr::new(100, 64, 0, 1)));
    assert!(is_tailscale_cgnat_ip(Ipv4Addr::new(100, 127, 255, 254)));
    assert!(!is_tailscale_cgnat_ip(Ipv4Addr::new(100, 63, 255, 254)));
    assert!(!is_tailscale_cgnat_ip(Ipv4Addr::new(192, 168, 1, 10)));
    assert!(!is_tailscale_cgnat_ip(Ipv4Addr::new(169, 254, 10, 1)));

    // WAN / Tailscale vs LAN classification
    assert!(is_wan_or_tailscale_addr("100.64.10.1:11436".parse().unwrap()));
    assert!(is_wan_or_tailscale_addr("8.8.8.8:11436".parse().unwrap()));
    assert!(!is_wan_or_tailscale_addr("192.168.1.10:11436".parse().unwrap()));
    assert!(!is_wan_or_tailscale_addr("169.254.10.1:11436".parse().unwrap()));
    assert!(!is_wan_or_tailscale_addr("127.0.0.1:11436".parse().unwrap()));

    // Both LAN and Tailscale/WAN adaptive transport configs must construct cleanly
    assert!(configure_quic_transport(false).is_ok());
    assert!(configure_quic_transport(true).is_ok());
    assert!(configure_hub_quic_transport().is_ok());

    // Route classification for topology map & diagnostics
    assert_eq!(classify_connection_route("100.64.10.1:11436".parse().unwrap()), "tailscale_encrypted_wan");
    assert_eq!(classify_connection_route("169.254.10.2:55555".parse().unwrap()), "direct_ethernet");
    assert_eq!(classify_connection_route("192.168.1.42:55555".parse().unwrap()), "home_lan");
    assert_eq!(classify_connection_route("127.0.0.1:55555".parse().unwrap()), "loopback");
}

#[tokio::test]
async fn signed_quic_fleet_binary_update_verifies_ed25519_blake3_and_rejects_tamper() {
    let hub_id = MeshNodeIdentity::generate();
    let rogue_id = MeshNodeIdentity::generate();
    let tmp_bin = std::env::temp_dir().join(format!("rustmesh_upd_test_{}.bin", now_epoch_s()));
    let fake_exe = vec![0x4Du8, 0x5A, 0x90, 0x00, 0xAB, 0xCD, 0xEF, 0x12];
    std::fs::write(&tmp_bin, &fake_exe).unwrap();
    let digest = compute_file_blake3(&tmp_bin).unwrap();

    // 1. Valid Hub-signed manifest verifies cleanly; tampered & rogue-signed reject fail-closed!
    let valid = hub_id.sign_binary_update_manifest(
        "2.0.0",
        std::env::consts::OS,
        std::env::consts::ARCH,
        "rustmesh-node.exe",
        digest.size_bytes,
        &digest.blake3_hex,
        300,
    );
    assert!(verify_binary_update_manifest(&valid, &hub_id.pubkey_hex, now_epoch_s()).is_ok());
    assert!(verify_binary_update_manifest(&valid, &rogue_id.pubkey_hex, now_epoch_s()).is_err());

    let mut tampered = valid.clone();
    tampered.version = "9.9.9".to_string();
    assert!(verify_binary_update_manifest(&tampered, &hub_id.pubkey_hex, now_epoch_s()).is_err());

    // 2. End-to-end encrypted QUIC push_signed_binary_update -> peer verifies Ed25519+BLAKE3!
    let hub = MeshQuicHub::bind("127.0.0.1:0".parse().unwrap(), hub_id, "upd-cluster").unwrap();
    let ticket = hub.issue_join_ticket(None, 300);
    let client = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    client.spawn_full_peer_responder(None, Arc::new(Mutex::new(None)), Some(tx));
    tokio::spawn(async move {
        while let Some((hdr, rep_tx)) = rx.recv().await {
            if let MeshStreamHeader::ApplyVerifiedBinaryUpdate { manifest, staged_path } = hdr {
                let exists = Path::new(&staged_path).is_file();
                let _ = std::fs::remove_file(&staged_path);
                let _ = rep_tx.send(MeshStreamReply::BinaryUpdateResult {
                    ok: exists,
                    version: manifest.version,
                    blake3_hex: manifest.blake3_hex,
                    restart_scheduled: false,
                    message: "verified_and_staged".to_string(),
                });
            }
        }
    });
    let node = EnrolledMeshNode {
        node_id: "peer-upd-1".into(),
        hostname: "peer".into(),
        os_family: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        accelerator_vendor: "nvidia".into(),
        gpu_model: "RTX 3090".into(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 20_000,
        mem_bandwidth_gbps: 936.2,
        fp16_tflops: 71.0,
        interconnect: rustmesh_core::InterconnectTier::WiredLan1GbE,
        rtt_ms: 0.4,
        link_bandwidth_gbps: 1.0,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };
    client.register_node(node, None).await.unwrap();
    let (ok, ver, b3, _, msg) = hub
        .registry
        .push_signed_binary_update("peer-upd-1", valid, &tmp_bin)
        .await
        .unwrap();
    assert!(ok && ver == "2.0.0" && b3 == digest.blake3_hex && msg == "verified_and_staged");

    let _ = std::fs::remove_file(&tmp_bin);
    client.close();
    hub.close();
}

#[test]
fn tls13_prioritizes_hardware_accelerated_aes128_gcm_first() {
    let provider = crate::tls::ring_crypto_provider();
    assert_eq!(provider.cipher_suites.len(), 3);
    assert_eq!(
        provider.cipher_suites[0].suite(),
        rustls::CipherSuite::TLS13_AES_128_GCM_SHA256
    );
    assert_eq!(
        provider.cipher_suites[1].suite(),
        rustls::CipherSuite::TLS13_CHACHA20_POLY1305_SHA256
    );
    assert_eq!(
        provider.cipher_suites[2].suite(),
        rustls::CipherSuite::TLS13_AES_256_GCM_SHA384
    );
}

#[test]
fn adapts_to_10_172_192_apipa_and_tailscale_subnets_without_reconfiguring_network() {
    let locals = vec![
        Ipv4Addr::new(127, 0, 0, 1),
        Ipv4Addr::new(10, 0, 0, 42),
        Ipv4Addr::new(172, 16, 8, 15),
        Ipv4Addr::new(192, 168, 50, 9),
        Ipv4Addr::new(169, 254, 12, 34),
        Ipv4Addr::new(100, 88, 4, 2),
    ];

    // 10.0.0.0/8 user LAN
    assert_eq!(
        classify_connection_route("10.0.0.99:11436".parse().unwrap()),
        "home_lan"
    );
    assert!(!is_wan_or_tailscale_addr("10.0.0.99:11436".parse().unwrap()));
    assert_eq!(
        pick_matching_local_ipv4(Ipv4Addr::new(10, 0, 0, 99), &locals),
        Some(Ipv4Addr::new(10, 0, 0, 42))
    );
    assert_eq!(
        pick_matching_local_ipv4(Ipv4Addr::new(10, 44, 1, 7), &locals),
        Some(Ipv4Addr::new(10, 0, 0, 42))
    );

    // 172.16.0.0/12 corporate/homelab VLAN
    assert_eq!(
        classify_connection_route("172.16.8.200:11436".parse().unwrap()),
        "home_lan"
    );
    assert_eq!(
        pick_matching_local_ipv4(Ipv4Addr::new(172, 16, 8, 200), &locals),
        Some(Ipv4Addr::new(172, 16, 8, 15))
    );

    // 192.168.0.0/16 home LAN
    assert_eq!(
        pick_matching_local_ipv4(Ipv4Addr::new(192, 168, 50, 77), &locals),
        Some(Ipv4Addr::new(192, 168, 50, 9))
    );

    // Direct Ethernet link-local & Tailscale CGNAT
    assert_eq!(
        pick_matching_local_ipv4(Ipv4Addr::new(169, 254, 99, 1), &locals),
        Some(Ipv4Addr::new(169, 254, 12, 34))
    );
    assert_eq!(
        pick_matching_local_ipv4(Ipv4Addr::new(100, 101, 5, 6), &locals),
        Some(Ipv4Addr::new(100, 88, 4, 2))
    );

    // Unspecified 0.0.0.0 hub bind automatically advertises a real 10.x LAN IP, never 0.0.0.0
    let bound = vec![
        "127.0.0.1:11436".parse().unwrap(),
        "10.0.0.42:11436".parse().unwrap(),
        "100.88.4.2:11436".parse().unwrap(),
    ];
    assert_eq!(
        pick_preferred_advertised_addr_with_interfaces(&bound, &[], "0.0.0.0:11436".parse().unwrap()),
        "10.0.0.42:11436"
    );

    // Windows ipconfig: commercial VPN adapter (ProtonVPN 10.2.0.2) and VMware VMnet8 are
    // deprioritized by OS adapter name, NOT by blocking 10.x IP prefixes!
    let win_ipconfig = r#"
Unknown adapter ProtonVPN:
   IPv4 Address. . . . . . . . . . . : 10.2.0.2

Ethernet adapter VMware Network Adapter VMnet8:
   IPv4 Address. . . . . . . . . . . : 192.168.137.1

Wireless LAN adapter Wi-Fi:
   IPv4 Address. . . . . . . . . . . : 192.168.1.10
"#;
    let win_ifaces = parse_windows_ipconfig_interfaces(win_ipconfig);
    let vpn_plus_lan = vec![
        "10.2.0.2:11436".parse().unwrap(),
        "192.168.137.1:11436".parse().unwrap(),
        "100.88.4.2:11436".parse().unwrap(),
        "169.254.12.34:11436".parse().unwrap(),
        "192.168.1.10:11436".parse().unwrap(),
    ];
    assert_eq!(
        pick_preferred_advertised_addr_with_interfaces(
            &vpn_plus_lan,
            &win_ifaces,
            "0.0.0.0:11436".parse().unwrap()
        ),
        "192.168.1.10:11436"
    );

    // Any custom internal 10.x subnet (INCLUDING 10.2.0.x or 10.8.0.x!) on a physical NIC
    // receives #1 LAN priority with zero hardcoded subnet restrictions!
    let custom_corp_10_ipconfig = r#"
Ethernet adapter Ethernet:
   IPv4 Address. . . . . . . . . . . : 10.2.0.50

Unknown adapter Tailscale:
   IPv4 Address. . . . . . . . . . . : 100.88.4.2
"#;
    let corp_ifaces = parse_windows_ipconfig_interfaces(custom_corp_10_ipconfig);
    let corp_bound = vec![
        "10.2.0.50:11436".parse().unwrap(),
        "100.88.4.2:11436".parse().unwrap(),
    ];
    assert_eq!(
        pick_preferred_advertised_addr_with_interfaces(
            &corp_bound,
            &corp_ifaces,
            "0.0.0.0:11436".parse().unwrap()
        ),
        "10.2.0.50:11436"
    );

    // Linux `ip -4 -o addr show` with WireGuard (wg0) + Docker (docker0) + custom physical 10.8.0.15
    let linux_ip_out = "\
1: lo    inet 127.0.0.1/8 scope host lo\n\
2: wg0    inet 10.2.0.2/32 scope global wg0\n\
3: docker0    inet 172.17.0.1/16 scope global docker0\n\
4: enp4s0    inet 10.8.0.15/24 brd 10.8.0.255 scope global enp4s0\n";
    let linux_ifaces = parse_unix_ip_addr_interfaces(linux_ip_out);
    let linux_bound = vec![
        "10.2.0.2:11436".parse().unwrap(),
        "172.17.0.1:11436".parse().unwrap(),
        "10.8.0.15:11436".parse().unwrap(),
    ];
    assert_eq!(
        pick_preferred_advertised_addr_with_interfaces(
            &linux_bound,
            &linux_ifaces,
            "0.0.0.0:11436".parse().unwrap()
        ),
        "10.8.0.15:11436"
    );

    // macOS `ifconfig` with utun3 VPN + en0 physical 10.0.1.25
    let mac_ifconfig = "\
utun3: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1280\n\
\tinet 10.2.0.2 --> 10.2.0.2 netmask 0xffffffff\n\
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n\
\tinet 10.0.1.25 netmask 0xffffff00 broadcast 10.0.1.255\n";
    let mac_ifaces = parse_unix_ip_addr_interfaces(mac_ifconfig);
    let mac_bound = vec![
        "10.2.0.2:11436".parse().unwrap(),
        "10.0.1.25:11436".parse().unwrap(),
    ];
    assert_eq!(
        pick_preferred_advertised_addr_with_interfaces(
            &mac_bound,
            &mac_ifaces,
            "0.0.0.0:11436".parse().unwrap()
        ),
        "10.0.1.25:11436"
    );

    // Adapter-aware source binding: physical Ethernet MUST win over VMware VMnet1 even when
    // VMnet1 has a numerically lower 169.254.x.x address, and VPN 10.2.0.2 must not shadow
    // physical 10.20.1.5, while peers on VMnet8 or Tailscale still fall back cleanly!
    let mixed_ifaces = vec![
        LocalIpv4Interface {
            ip: Ipv4Addr::new(169, 254, 10, 1),
            adapter_name: "Ethernet adapter VMware Network Adapter VMnet1".into(),
            is_virtual_or_vpn: true,
        },
        LocalIpv4Interface {
            ip: Ipv4Addr::new(169, 254, 200, 5),
            adapter_name: "Ethernet adapter Ethernet".into(),
            is_virtual_or_vpn: false,
        },
        LocalIpv4Interface {
            ip: Ipv4Addr::new(10, 2, 0, 2),
            adapter_name: "Unknown adapter ProtonVPN".into(),
            is_virtual_or_vpn: true,
        },
        LocalIpv4Interface {
            ip: Ipv4Addr::new(10, 20, 1, 5),
            adapter_name: "Wireless LAN adapter Wi-Fi".into(),
            is_virtual_or_vpn: false,
        },
        LocalIpv4Interface {
            ip: Ipv4Addr::new(192, 168, 137, 1),
            adapter_name: "Ethernet adapter VMware Network Adapter VMnet8".into(),
            is_virtual_or_vpn: true,
        },
        LocalIpv4Interface {
            ip: Ipv4Addr::new(100, 88, 4, 2),
            adapter_name: "Unknown adapter Tailscale".into(),
            is_virtual_or_vpn: true,
        },
    ];
    assert_eq!(
        pick_matching_local_ipv4_with_interfaces(Ipv4Addr::new(169, 254, 99, 1), &mixed_ifaces),
        Some(Ipv4Addr::new(169, 254, 200, 5))
    );
    assert_eq!(
        pick_matching_local_ipv4_with_interfaces(Ipv4Addr::new(10, 20, 1, 99), &mixed_ifaces),
        Some(Ipv4Addr::new(10, 20, 1, 5))
    );
    assert_eq!(
        pick_matching_local_ipv4_with_interfaces(Ipv4Addr::new(192, 168, 137, 50), &mixed_ifaces),
        Some(Ipv4Addr::new(192, 168, 137, 1))
    );
    assert_eq!(
        pick_matching_local_ipv4_with_interfaces(Ipv4Addr::new(100, 88, 5, 6), &mixed_ifaces),
        Some(Ipv4Addr::new(100, 88, 4, 2))
    );
}

#[test]
fn multi_root_shard_resolver_finds_extra_dirs_and_blocks_traversal() {
    let base = std::env::temp_dir().join(format!(
        "rustmesh_shard_roots_{}",
        std::process::id()
    ));
    let root_a = base.join("root_a");
    let root_b = base.join("root_b").join("nested");
    let _ = std::fs::create_dir_all(&root_a);
    let _ = std::fs::create_dir_all(&root_b);
    let file_a = root_a.join("alpha-8b.gguf");
    let file_b = root_b.join("beta-14b.gguf");
    std::fs::write(&file_a, b"gguf-alpha").unwrap();
    std::fs::write(&file_b, b"gguf-beta").unwrap();

    let reg = MeshHubRegistry::new();
    reg.set_shard_dir(root_a.clone());
    reg.add_shard_dir(base.join("root_b"));
    assert!(reg.shard_dirs().len() >= 2);
    assert_eq!(
        resolve_safe_shard_path(&reg, "alpha-8b.gguf"),
        Some(file_a.clone())
    );
    assert_eq!(
        resolve_safe_shard_path(&reg, "beta-14b.gguf"),
        Some(file_b.clone())
    );
    assert_eq!(resolve_safe_shard_path(&reg, "../secret.gguf"), None);
    assert_eq!(resolve_safe_shard_path(&reg, "sub/alpha-8b.gguf"), None);
    assert_eq!(resolve_safe_shard_path(&reg, "sub\\alpha-8b.gguf"), None);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn case_sensitive_unix_shard_dir_dedup_and_unified_25s_stale_threshold() {
    assert_eq!(rustmesh_core::PEER_HEARTBEAT_STALE_SECS, 25);

    let upper = Path::new("/data/Models");
    let lower = Path::new("/data/models");
    let sub_upper = Path::new("/data/Models/tier1");

    // Case-sensitive Unix semantics: `/data/Models` and `/data/models` stay distinct
    assert!(!MeshHubRegistry::same_dir_path_with_case(upper, lower, false));
    assert!(MeshHubRegistry::same_dir_path_with_case(
        Path::new("/data/Models/"),
        upper,
        false
    ));
    assert!(!MeshHubRegistry::is_same_or_sub_dir_with_case(sub_upper, lower, false));
    assert!(MeshHubRegistry::is_same_or_sub_dir_with_case(sub_upper, upper, false));

    // Case-insensitive Windows semantics: folded ASCII matches
    assert!(MeshHubRegistry::same_dir_path_with_case(upper, lower, true));
    assert!(MeshHubRegistry::is_same_or_sub_dir_with_case(sub_upper, lower, true));

    #[cfg(not(target_os = "windows"))]
    {
        assert!(!MeshHubRegistry::same_dir_path(upper, lower));
        assert!(!MeshHubRegistry::is_same_or_sub_dir(sub_upper, lower));
    }
}

#[tokio::test]
async fn hub_outbound_reverse_dial_authenticates_enrols_rejects_wrong_pubkey_and_tunnels_rpc() {
    // 1. Start local echo TCP service representing a peer's loopback rpc-server
    let mock_rpc = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let mock_rpc_port = mock_rpc.local_addr().unwrap().port();
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = mock_rpc.accept().await {
            let mut buf = [0u8; 256];
            while let Ok(n) = sock.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                let _ = sock.write_all(&buf[..n]).await;
            }
        }
    });

    // 2. Start real Hub + rogue Hub + ReversePeerListener pinned strictly to real Hub's Ed25519 pubkey
    let hub_identity = MeshNodeIdentity::generate();
    let allowed_hub_pubkey = hub_identity.pubkey_hex.clone();
    let hub = MeshQuicHub::bind("127.0.0.1:0".parse().unwrap(), hub_identity, "reverse-mesh")
        .unwrap();
    let rogue_hub = MeshQuicHub::bind(
        "127.0.0.1:0".parse().unwrap(),
        MeshNodeIdentity::generate(),
        "rogue-mesh",
    )
    .unwrap();

    let cert_dir = std::env::temp_dir().join(format!(
        "rustmesh_reverse_listener_cert_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cert_dir);
    let pre_pin =
        ReversePeerListener::ensure_persistent_cert_pin("cloud-peer-m4", &cert_dir).unwrap();
    assert!(cert_dir.join("reverse_listener_cert.der").is_file());
    assert!(cert_dir.join("reverse_listener_key.der").is_file());

    let listener = Arc::new(
        ReversePeerListener::bind_persistent(
            "127.0.0.1:0".parse().unwrap(),
            "cloud-peer-m4",
            &cert_dir,
        )
        .unwrap(),
    );
    assert_eq!(listener.cert_sha256_hex, pre_pin);
    let peer_addr = listener.local_addr;
    let peer_pin_full = listener.cert_sha256_hex.clone();
    let peer_pin_prefix = peer_pin_full[..16].to_string();

    // 3. Wrong certificate pin MUST fail at TLS handshake before any stream is opened
    let wrong_pin = "0".repeat(64);
    let wrong_pin_res = hub
        .connect_outbound_peer(peer_addr, &wrong_pin, Duration::from_secs(3))
        .await;
    assert!(wrong_pin_res.is_err(), "wrong TLS pin must be rejected");

    // 4. Rogue Hub (valid cert pin, wrong Ed25519 pubkey) MUST be rejected by accept_verified_hub
    let listener_rogue = Arc::clone(&listener);
    let allowed_pk_rogue = allowed_hub_pubkey.clone();
    let accept_rogue_task = tokio::spawn(async move {
        listener_rogue.accept_verified_hub(&allowed_pk_rogue).await
    });
    let rogue_dial = rogue_hub
        .connect_outbound_peer(peer_addr, &peer_pin_full, Duration::from_secs(3))
        .await;
    let rogue_accept = accept_rogue_task.await.unwrap();
    assert!(rogue_dial.is_err(), "rogue hub dial must be rejected");
    assert!(rogue_accept.is_err(), "listener must reject unauthorized hub pubkey");

    // 5. Authorized Hub dials outbound using 16-hex prefix pin -> mutual Ed25519 auth succeeds
    let listener_ok = Arc::clone(&listener);
    let allowed_pk_ok = allowed_hub_pubkey.clone();
    let accept_ok_task = tokio::spawn(async move {
        listener_ok.accept_verified_hub(&allowed_pk_ok).await
    });
    let hub_conn = hub
        .connect_outbound_peer(peer_addr, &peer_pin_prefix, Duration::from_secs(5))
        .await
        .expect("authorized hub reverse-dial must succeed");
    let (client, verified_ticket, _hub_remote) = accept_ok_task
        .await
        .unwrap()
        .expect("listener must accept authorized hub");
    assert_eq!(verified_ticket.payload.hub_pubkey_hex, allowed_hub_pubkey);

    // 6. Peer enrolls, spawns RPC tunnel responder, sends heartbeat, and tunnels RPC frames
    client.spawn_rpc_tunnel_responder(Some(mock_rpc_port));
    let rtt_ms = client.measure_rtt_ms().await.unwrap();
    assert!((0.0..500.0).contains(&rtt_ms));

    let peer_node = EnrolledMeshNode {
        node_id: "rmnode-cloud-reverse-01".into(),
        hostname: "cloud-gpu-01".into(),
        os_family: "linux".into(),
        arch: "x86_64".into(),
        accelerator_vendor: "nvidia".into(),
        gpu_model: "Test GPU".into(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 22_000,
        mem_bandwidth_gbps: 900.0,
        fp16_tflops: 150.0,
        interconnect: InterconnectTier::WifiOrWanOverlay,
        rtt_ms,
        link_bandwidth_gbps: 0.0,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec!["test-model".into()],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };
    let reg_reply = client
        .register_node(peer_node, Some(mock_rpc_port))
        .await
        .unwrap();
    match reg_reply {
        MeshStreamReply::Registered {
            assigned_local_rpc_tunnel: Some(hub_tunnel_addr),
            ..
        } => {
            // Confirm peer is registered and authenticated inside MeshHubRegistry
            let peers = hub.registry.list_peers();
            assert_eq!(peers.len(), 1);
            assert_eq!(peers[0].node.node_id, "rmnode-cloud-reverse-01");
            assert!(peers[0].auth_verified);
            assert_eq!(
                hub.registry.node_id_for_conn(hub_conn.stable_id()).as_deref(),
                Some("rmnode-cloud-reverse-01")
            );

            // Heartbeat passes over the reverse-dialed connection
            let hb = client
                .send_heartbeat(
                    "rmnode-cloud-reverse-01",
                    21_500,
                    vec!["test-model".into()],
                    Some(mock_rpc_port),
                )
                .await
                .unwrap();
            assert!(matches!(hb, MeshStreamReply::HeartbeatAck { ok: true, .. }));

            // RPC loopback tunnel relays multiple frames cleanly over the outbound QUIC connection
            let mut tcp = TcpStream::connect(&hub_tunnel_addr).await.unwrap();
            for payload in [b"reverse-rpc-frame-1".as_slice(), b"reverse-rpc-frame-2".as_slice()] {
                tcp.write_all(payload).await.unwrap();
                let mut echoed = vec![0u8; payload.len()];
                tcp.read_exact(&mut echoed).await.unwrap();
                assert_eq!(echoed.as_slice(), payload);
            }
        }
        other => panic!("unexpected registration reply: {other:?}"),
    }

    // 7. Closing the peer client session MUST NOT close ReversePeerListener's persistent endpoint
    client.close();
    assert!(!listener.adapt_after_disconnect(&client.connection).unwrap());
    assert!(!listener.limit_fragmented_streams("connection lost").unwrap());
    // Replay the receive error observed in an authenticated WAN session. The
    // next connection must still authenticate with the existing pin.
    assert!(listener
        .limit_fragmented_streams("too many gaps in stream buffer")
        .unwrap());
    tokio::time::sleep(Duration::from_millis(50)).await;
    let listener_re = Arc::clone(&listener);
    let allowed_pk_re = allowed_hub_pubkey.clone();
    let accept_re_task = tokio::spawn(async move {
        listener_re.accept_verified_hub(&allowed_pk_re).await
    });
    let hub_conn2 = hub
        .connect_outbound_peer(peer_addr, &peer_pin_full, Duration::from_secs(5))
        .await
        .expect("hub reconnect to persistent ReversePeerListener must succeed");
    let (client2, _, _) = accept_re_task
        .await
        .unwrap()
        .expect("listener must accept reconnect after previous session closed");

    let spec = hub.upsert_outbound_peer(OutboundPeerSpec {
        id: String::new(),
        peer_addr: peer_addr.to_string(),
        cert_pin_hex: peer_pin_full.clone(),
        label: String::new(),
        created_at_epoch_s: now_epoch_s(),
    }).unwrap();
    hub.record_outbound_peer_connected(&spec.id, hub_conn2.clone());
    let baseline = hub_conn2.stats().udp_rx.datagrams;
    let mut sample = None;
    let start = Instant::now();
    let later = start + Duration::from_secs(rustmesh_core::PEER_HEARTBEAT_STALE_SECS + 1);
    assert!(OutboundPeerEntry::observe_rx(&mut sample, baseline, start));
    assert!(!OutboundPeerEntry::observe_rx(&mut sample, baseline, later));

    // Exercise flow control by carrying more than the reduced stream window.
    let mut sender = hub_conn2.open_uni().await.unwrap();
    let payload = peer_pin_full.as_bytes().repeat((1024 * 1024) / peer_pin_full.len() + 1);
    assert!(payload.len() > 1024 * 1024);
    let transfer = async {
        let send = async {
            sender.write_all(&payload).await.unwrap();
            sender.finish().unwrap();
        };
        let receive = async {
            let mut stream = client2.connection.accept_uni().await.unwrap();
            assert_eq!(stream.read_to_end(payload.len()).await.unwrap(), payload);
        };
        tokio::join!(send, receive);
    };
    tokio::time::timeout(Duration::from_secs(15), transfer).await.unwrap();
    let received = hub_conn2.stats().udp_rx.datagrams;
    assert!(received > baseline);
    assert!(OutboundPeerEntry::observe_rx(&mut sample, received, later));
    assert!(hub.outbound_peers_needing_reconnect().is_empty());
    assert!(hub.list_outbound_peers()[0].connected);
    client2.close();
    tokio::time::timeout(Duration::from_secs(5), hub_conn2.closed()).await.unwrap();
    assert_eq!(hub.outbound_peers_needing_reconnect()[0].id, spec.id);
    assert!(!hub.list_outbound_peers()[0].connected);
    listener.close();
    hub.close();
    rogue_hub.close();
    let _ = std::fs::remove_dir_all(&cert_dir);
}

#[test]
fn adversarial_quic_wire_ticket_and_reverse_hello_fuzz_soak_50000_cases() {
    let hub_id = MeshNodeIdentity::generate();
    let valid_ticket = MeshJoinTicket::issue(
        &hub_id,
        "fuzz-cluster",
        "192.0.2.10:11436",
        &"a".repeat(64),
        3600,
    )
    .encode()
    .unwrap();
    let valid_hello = sign_hub_reverse_hello(&hub_id, &valid_ticket);
    let (h_nid, h_pk, h_ts, h_sig, h_tkt) = match valid_hello {
        MeshStreamHeader::HubReverseHello {
            hub_node_id,
            hub_pubkey_hex,
            issued_at_epoch_s,
            signature_hex,
            join_ticket,
        } => (hub_node_id, hub_pubkey_hex, issued_at_epoch_s, signature_hex, join_ticket),
        _ => unreachable!(),
    };
    assert!(verify_hub_reverse_hello(&h_nid, &h_pk, h_ts, &h_sig, &h_tkt, &hub_id.pubkey_hex, h_ts).is_ok());

    // Deterministic XorShift64 PRNG so every run executes the exact 50,000-case adversarial corpus.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut rejected_tickets = 0usize;
    let mut rejected_hellos = 0usize;
    let mut rejected_frames = 0usize;
    let mut rejected_pins = 0usize;

    for i in 0..50_000usize {
        match i % 4 {
            0 => {
                // Mutate or randomize join ticket encodings
                let mut bytes = valid_ticket.as_bytes().to_vec();
                if i % 8 == 0 {
                    let len = (next_u64() % 192) as usize;
                    bytes = (0..len).map(|_| (next_u64() & 0xFF) as u8).collect();
                } else if !bytes.is_empty() {
                    let pos = (next_u64() as usize) % bytes.len();
                    bytes[pos] ^= 1u8.wrapping_shl((next_u64() % 8) as u32);
                }
                let s = String::from_utf8_lossy(&bytes);
                if MeshJoinTicket::decode_and_verify(&s, h_ts).is_err() {
                    rejected_tickets += 1;
                }
            }
            1 => {
                // Mutate Ed25519 signature, timestamp skew, pubkey, or ticket in HubReverseHello
                let mut sig_bytes = h_sig.as_bytes().to_vec();
                let mut ts = h_ts;
                let mut pk = h_pk.clone();
                match (next_u64() % 4) as u8 {
                    0 if !sig_bytes.is_empty() => {
                        let p = (next_u64() as usize) % sig_bytes.len();
                        sig_bytes[p] = if sig_bytes[p] == b'a' { b'b' } else { b'a' };
                    }
                    1 => ts = h_ts.saturating_add(301 + (next_u64() % 100_000)),
                    2 => pk = format!("{:064x}", next_u64()),
                    _ => sig_bytes.truncate((next_u64() % 120) as usize),
                }
                let sig_s = String::from_utf8_lossy(&sig_bytes);
                if verify_hub_reverse_hello(&h_nid, &pk, ts, &sig_s, &h_tkt, &hub_id.pubkey_hex, h_ts)
                    .is_err()
                {
                    rejected_hellos += 1;
                }
            }
            2 => {
                // Fuzz MeshStreamHeader & MeshStreamReply JSON wire deserialization
                let len = (next_u64() % 256) as usize;
                let mut buf = Vec::with_capacity(len);
                for _ in 0..len {
                    buf.push((next_u64() & 0xFF) as u8);
                }
                if serde_json::from_slice::<MeshStreamHeader>(&buf).is_err()
                    && serde_json::from_slice::<MeshStreamReply>(&buf).is_err()
                {
                    rejected_frames += 1;
                }
            }
            _ => {
                // Fuzz certificate pin validator with odd lengths, non-hex, traversal, and oversized strings
                let len = (next_u64() % 96) as usize;
                let pin: String = (0..len)
                    .map(|_| {
                        const ALPH: &[u8] = b"0123456789abcdefABCDEFgxz!@#$%^&*../\\ \n\t";
                        ALPH[(next_u64() as usize) % ALPH.len()] as char
                    })
                    .collect();
                if validate_cert_pin_hex(&pin).is_err() {
                    rejected_pins += 1;
                }
            }
        }
    }

    assert!(rejected_tickets >= 12_000, "mutated tickets must fail closed");
    assert_eq!(rejected_hellos, 12_500, "every mutated HubReverseHello MUST fail closed");
    assert_eq!(rejected_frames, 12_500, "random wire bytes must never parse as protocol frames");
    assert!(rejected_pins >= 12_000, "invalid cert pins must fail closed");
}

#[tokio::test]
async fn read_frame_incremental_bounded_prevents_preauth_oom_and_rejects_truncation() {
    // 1. Valid small frame roundtrip
    let (mut writer, mut reader) = tokio::io::duplex(64 * 1024);
    let ping = MeshStreamHeader::LinkProbePing { nonce: 0x1234_5678 };
    write_frame(&mut writer, &ping).await.unwrap();
    drop(writer);
    let decoded: MeshStreamHeader = read_frame(&mut reader).await.unwrap();
    match decoded {
        MeshStreamHeader::LinkProbePing { nonce } => assert_eq!(nonce, 0x1234_5678),
        other => panic!("Unexpected frame: {other:?}"),
    }

    // 2. Oversized and zero length prefixes fail immediately
    let mut oversized_cursor = std::io::Cursor::new(((MAX_CONTROL_FRAME_BYTES as u32) + 1).to_be_bytes());
    let oversized_err = read_frame::<_, MeshStreamHeader>(&mut oversized_cursor)
        .await
        .unwrap_err();
    assert!(oversized_err.contains("invalid control frame length"), "err={oversized_err}");

    let mut zero_cursor = std::io::Cursor::new(0u32.to_be_bytes());
    let zero_err = read_frame::<_, MeshStreamHeader>(&mut zero_cursor)
        .await
        .unwrap_err();
    assert!(zero_err.contains("invalid control frame length"), "err={zero_err}");

    // 3. Pre-auth OOM DoS: 512 KiB length prefix with only 12 payload bytes must fail with truncation
    let mut truncated_bytes = Vec::with_capacity(16);
    truncated_bytes.extend_from_slice(&(MAX_CONTROL_FRAME_BYTES as u32).to_be_bytes());
    truncated_bytes.extend_from_slice(b"{\"partial\":1");
    let mut trunc_cursor = std::io::Cursor::new(truncated_bytes);
    let trunc_err = read_frame::<_, MeshStreamHeader>(&mut trunc_cursor)
        .await
        .unwrap_err();
    assert!(trunc_err.contains("truncated frame"), "err={trunc_err}");

    // 4. Multi-chunk frame larger than initial 4 KiB capacity decodes cleanly
    let (mut writer2, mut reader2) = tokio::io::duplex(2048);
    let large_msg = MeshStreamReply::Error {
        message: "x".repeat(12_000),
    };
    let send_task = tokio::spawn(async move {
        write_frame(&mut writer2, &large_msg).await.unwrap();
        let _ = writer2.shutdown().await;
    });
    let got_large: MeshStreamReply = read_frame(&mut reader2).await.unwrap();
    send_task.await.unwrap();
    match got_large {
        MeshStreamReply::Error { message } => assert_eq!(message.len(), 12_000),
        other => panic!("Unexpected large reply: {other:?}"),
    }
}

#[test]
fn registry_set_shard_dir_rejects_unsafe_and_blake3_cache_hits_and_invalidates() {
    let base = std::env::temp_dir().join(format!(
        "rustmesh-net-blake3-cache-test-{}-{}",
        std::process::id(),
        now_epoch_s()
    ));
    let safe_dir = base.join("models");
    let unsafe_key_dir = base.join("secrets");
    let unsafe_ssh_dir = base.join(".ssh");
    std::fs::create_dir_all(&safe_dir).unwrap();
    std::fs::create_dir_all(&unsafe_key_dir).unwrap();
    std::fs::create_dir_all(&unsafe_ssh_dir).unwrap();
    std::fs::write(unsafe_key_dir.join("hub_identity.key"), b"deadbeef").unwrap();

    let reg = MeshHubRegistry::new();
    // Unsafe dirs must be ignored by set_shard_dir
    reg.set_shard_dir(unsafe_key_dir.clone());
    assert!(reg.shard_dirs().is_empty());
    reg.set_shard_dir(unsafe_ssh_dir.clone());
    assert!(reg.shard_dirs().is_empty());

    // Safe dir is accepted
    reg.set_shard_dir(safe_dir.clone());
    assert_eq!(reg.shard_dirs().len(), 1);

    // Populate BLAKE3 cache and verify cache hit + invalidation on file size change
    let shard = safe_dir.join("unit-test.gguf");
    std::fs::write(&shard, b"rustmesh-shard-payload-v1").unwrap();
    let expected_v1 = compute_file_blake3(&shard).unwrap();
    let cached_v1 = reg.cached_file_blake3(&shard).unwrap();
    assert_eq!(cached_v1.blake3_hex, expected_v1.blake3_hex);
    assert_eq!(cached_v1.size_bytes, expected_v1.size_bytes);
    {
        let mut cache = reg.shard_blake3_cache.lock().unwrap();
        assert_eq!(cache.len(), 1);
        for val in cache.values_mut() {
            *val = "sentinel_cached_digest_hit".to_string();
        }
    }
    // Same (canonical_path, size_bytes, mtime_epoch_s) must return cached value without re-hashing
    let hit = reg.cached_file_blake3(&shard).unwrap();
    assert_eq!(hit.blake3_hex, "sentinel_cached_digest_hit");

    // Mutating file size must invalidate cache and recompute fresh BLAKE3
    std::fs::write(&shard, b"rustmesh-shard-payload-v2-extended-bytes").unwrap();
    let expected_v2 = compute_file_blake3(&shard).unwrap();
    let refreshed_v2 = reg.cached_file_blake3(&shard).unwrap();
    assert_eq!(refreshed_v2.blake3_hex, expected_v2.blake3_hex);
    assert_eq!(refreshed_v2.size_bytes, expected_v2.size_bytes);
    assert_eq!(reg.shard_blake3_cache.lock().unwrap().len(), 1);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn wan_flight_preserves_full_budget_and_tracks_bbr_through_loss() {
    let mut path = hub_streams::WanFlight::new();
    let full = quic_transport_profile(true).send_window_bytes;
    let mib = 1024 * 1024;
    assert_eq!(path.observe(0, 0, 0), full);
    assert_eq!(path.observe(32, 1, mib), full);
    assert_eq!(path.observe(mib, 5, mib), 4 * mib);
    assert_eq!(path.observe(mib + 32, 5, mib), 4 * mib);
    assert_eq!(path.observe(2 * mib, 5, 8 * mib), 32 * mib);
    assert_eq!(path.observe(8 * mib, 9, 24 * mib), 96 * mib);
    assert_eq!(path.observe(104 * mib, 9, 24 * mib), full);
    assert!(path.observe(105 * mib, 13, 0) > 0);
    assert_eq!(path.observe(0, 0, 0), full);
    assert_eq!(path.observe(mib, 6, u64::MAX), full);

    let mut retry = hub_streams::WanFlight::new();
    let safe = retry.recover();
    assert!(safe < full);
    assert_eq!(retry.observe(safe, 1, mib), safe);
    assert_eq!(retry.observe(safe * 4, 1, mib), safe);
    assert_eq!(retry.observe(safe * 5, 1, mib), safe * 2);
    assert_eq!(retry.observe(safe * 6, 2, mib), safe);
    let reg = MeshHubRegistry::new();
    let local = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
    let other = std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST);
    assert!(reg.fragmented_path("first", local, true));
    assert!(!reg.fragmented_path("second", local, false));
    assert!(!reg.fragmented_path("first", other, false));
    assert!(reg.fragmented_path("first", local, false));
    assert!(!reg.fragmented_path("first", local, false));
}

#[test]
fn configure_quic_transport_wan_and_lan_profiles_match_durable_bdp_settings() {
    let wan_profile = quic_transport_profile(true);
    assert_eq!(wan_profile.max_idle_timeout_secs, 300);
    assert_eq!(wan_profile.keep_alive_interval_secs, 3);
    assert_eq!(wan_profile.initial_rtt_ms, 35);
    assert_eq!(wan_profile.initial_mtu, 1200);
    assert_eq!(wan_profile.stream_receive_window_bytes, 64 * 1024 * 1024);
    assert_eq!(wan_profile.receive_window_bytes, 128 * 1024 * 1024);
    assert_eq!(wan_profile.send_window_bytes, 128 * 1024 * 1024);

    let lan_profile = quic_transport_profile(false);
    assert_eq!(lan_profile.max_idle_timeout_secs, 120);
    assert_eq!(lan_profile.keep_alive_interval_secs, 3);
    assert_eq!(lan_profile.initial_rtt_ms, 5);
    assert_eq!(lan_profile.initial_mtu, 1200);
    assert_eq!(lan_profile.stream_receive_window_bytes, 64 * 1024 * 1024);
    assert_eq!(lan_profile.receive_window_bytes, 128 * 1024 * 1024);
    assert_eq!(lan_profile.send_window_bytes, 128 * 1024 * 1024);

    // Guard against the 4-packet min_cwnd vs 5-packet delayed-ACK deadlock (~372 KB/s on Windows):
    // ack_eliciting_threshold MUST stay <= 1 (immediate ACK every <= 2 packets < 4-packet min_cwnd).
    const { assert!(QUIC_SAFE_ACK_ELICITING_THRESHOLD <= 1) };
    assert!(configure_quic_transport(true).is_ok());
    assert!(configure_quic_transport(false).is_ok());
    assert!(configure_hub_quic_transport().is_ok());
}

#[tokio::test]
async fn relay_stream_activity_aware_updates_last_activity_ms_on_transfer() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let payload: Vec<u8> = (0..(192 * 1024))
        .map(|i| ((i * 17 + 3) % 251) as u8)
        .collect();
    let (mut src_write, mut src_read) = tokio::io::duplex(32 * 1024);
    let (mut dst_write, mut dst_read) = tokio::io::duplex(32 * 1024);

    let last_activity_ms = Arc::new(AtomicU64::new(0));
    let payload_send = payload.clone();
    let writer_task = tokio::spawn(async move {
        src_write.write_all(&payload_send).await.unwrap();
        let _ = src_write.shutdown().await;
    });

    let relay_act = Arc::clone(&last_activity_ms);
    let relay_task = tokio::spawn(async move {
        relay_stream_activity_aware(&mut src_read, &mut dst_write, relay_act).await;
        let _ = dst_write.shutdown().await;
    });

    let mut received = Vec::with_capacity(payload.len());
    dst_read.read_to_end(&mut received).await.unwrap();
    writer_task.await.unwrap();
    relay_task.await.unwrap();

    assert_eq!(received, payload);
    assert!(
        last_activity_ms.load(Ordering::Relaxed) > 0,
        "relay_stream_activity_aware must update last_activity_ms on transfer"
    );

    // Verify backwards-compatible relay_stream_256k wrapper delegates cleanly.
    let (mut w2, mut r2) = tokio::io::duplex(16 * 1024);
    let (mut ow2, mut or2) = tokio::io::duplex(16 * 1024);
    let compat_payload = b"rustmesh-relay-compat-check".to_vec();
    let compat_send = compat_payload.clone();
    let t1 = tokio::spawn(async move {
        w2.write_all(&compat_send).await.unwrap();
        let _ = w2.shutdown().await;
    });
    let t2 = tokio::spawn(async move {
        relay_stream_256k(&mut r2, &mut ow2).await;
        let _ = ow2.shutdown().await;
    });
    let mut got_compat = Vec::new();
    or2.read_to_end(&mut got_compat).await.unwrap();
    t1.await.unwrap();
    t2.await.unwrap();
    assert_eq!(got_compat, compat_payload);
}

#[tokio::test]
async fn hub_loopback_tunnel_survives_peer_connection_replacement_without_changing_port() {
    // 1. Local multi-accept echo service representing a peer's loopback RPC service.
    let echo_listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let echo_port = echo_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = echo_listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 512];
                while let Ok(n) = sock.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    if sock.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                }
            });
        }
    });

    // 2. Start Hub and connect initial peer session #1.
    let hub = MeshQuicHub::bind(
        "127.0.0.1:0".parse().unwrap(),
        MeshNodeIdentity::generate(),
        "durable-loopback-test",
    )
    .unwrap();
    let ticket = hub.issue_join_ticket(None, 300);

    let make_peer_node = |node_id: &str| EnrolledMeshNode {
        node_id: node_id.into(),
        hostname: "durable-peer".into(),
        os_family: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        accelerator_vendor: "nvidia".into(),
        gpu_model: "Test Accelerator".into(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 20_000,
        mem_bandwidth_gbps: 900.0,
        fp16_tflops: 100.0,
        interconnect: InterconnectTier::WifiOrWanOverlay,
        rtt_ms: 15.0,
        link_bandwidth_gbps: 1.0,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };

    let node_id = "rmnode-durable-reconnect-peer";
    let client1 = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    client1.spawn_rpc_tunnel_responder(Some(echo_port));
    let reg1 = client1
        .register_node(make_peer_node(node_id), Some(echo_port))
        .await
        .unwrap();
    let original_tunnel_addr = match reg1 {
        MeshStreamReply::Registered {
            assigned_local_rpc_tunnel: Some(addr),
            ..
        } => addr,
        other => panic!("Expected Registered with RPC tunnel addr, got {other:?}"),
    };
    let conn1_stable_id = hub
        .registry
        .connections
        .lock()
        .unwrap()
        .get(node_id)
        .expect("conn1 must be registered")
        .stable_id();

    // Verify traffic flows over the initial Hub loopback port.
    {
        let mut tcp = TcpStream::connect(&original_tunnel_addr).await.unwrap();
        let _ = tcp.set_nodelay(true);
        let msg = b"BEFORE_CONN_SWAP_FRAME";
        tcp.write_all(msg).await.unwrap();
        let mut echoed = vec![0u8; msg.len()];
        tcp.read_exact(&mut echoed).await.unwrap();
        assert_eq!(echoed.as_slice(), msg);
    }

    // Transfer real payload bytes in both directions over the authenticated compressed QUIC
    // RPC tunnel: first verify lossless compression on Cargo.lock, then push >1.1 MiB of
    // high-entropy BLAKE3-streamed bytes so wire throughput also crosses QuicMeter's 1 MiB floor.
    assert_eq!(hub.registry.list_peers()[0].quic_rates, Default::default());
    {
        let mut tcp = TcpStream::connect(&original_tunnel_addr).await.unwrap();
        let bytes = include_bytes!("../../../Cargo.lock").as_slice();
        let mut received = vec![0; bytes.len()];
        for _ in 0..3 {
            tcp.write_all(bytes).await.unwrap();
            tcp.read_exact(&mut received).await.unwrap();
            assert_eq!(received, bytes);
        }
        let mut high_entropy = vec![0u8; 64 * 1024];
        blake3::Hasher::new()
            .update(b"rustmesh-wire-rate-probe")
            .finalize_xof()
            .fill(&mut high_entropy);
        let mut echoed_hi = vec![0u8; high_entropy.len()];
        for _ in 0..20 {
            tcp.write_all(&high_entropy).await.unwrap();
            tcp.read_exact(&mut echoed_hi).await.unwrap();
            assert_eq!(echoed_hi, high_entropy);
        }
    }
    tokio::time::sleep(Duration::from_millis(260)).await;
    client1.send_heartbeat(node_id, make_peer_node(node_id).usable_vram_mib, vec![], Some(echo_port))
        .await.unwrap();
    let measured = hub.registry.list_peers().pop().unwrap();
    assert!(measured.rpc_compression.active, "compressed RPC tunnel should be active");
    assert!(measured.rpc_compression.frames_compressed > 0, "Cargo.lock frames should compress");
    assert!(measured.rpc_compression.frames_bypassed_raw > 0, "high-entropy frames should bypass raw");
    let sent = measured.quic_non_probe_packets.unwrap();
    assert!(sent > 0);
    assert_eq!(measured.packet_loss_ratio, Some(measured.quic_lost_packets as f64 / sent as f64));
    assert!(measured.quic_rates.tx_bps.is_some_and(|n| n > 0));
    assert!(measured.quic_rates.rx_bps.is_some_and(|n| n > 0));
    let expiry = std::time::Instant::now() + Duration::from_secs(rustmesh_core::PEER_HEARTBEAT_STALE_SECS);
    assert_eq!(measured.quic_meter.fresh_at(expiry), Default::default());
    assert!(measured.quic_flow_bytes_per_second.is_some_and(|v| v > 0));
    assert_eq!(measured.quic_meter.flow_at(expiry), None);
    let (tx, rx) = measured.quic_rates.directional_gbps(0.0);
    assert_eq!(tx, measured.quic_rates.tx_bps.unwrap() as f64 / 1e9);
    assert_eq!(rx, measured.quic_rates.rx_bps.unwrap() as f64 / 1e9);

    // 3. Connect replacement peer session #2 for the same node_id so `registry.connections` swaps
    //    to conn2 and closes conn1.
    let client2 = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    client2.spawn_rpc_tunnel_responder(Some(echo_port));
    let reg2 = client2
        .register_node(make_peer_node(node_id), Some(echo_port))
        .await
        .unwrap();
    assert!(matches!(
        reg2,
        MeshStreamReply::Registered { assigned_local_rpc_tunnel: Some(ref addr), .. }
            if *addr == original_tunnel_addr
    ), "replacement registration must publish the same loopback endpoint");
    let conn2_stable_id = hub
        .registry
        .connections
        .lock()
        .unwrap()
        .get(node_id)
        .expect("conn2 must replace conn1")
        .stable_id();
    assert_ne!(conn1_stable_id, conn2_stable_id);
    assert_eq!(hub.registry.list_peers()[0].quic_rates, Default::default());

    // Explicitly close client1 and allow conn1.closed() notifications to settle.
    client1.close();
    tokio::time::sleep(Duration::from_millis(80)).await;

    // 4. Connect to the EXACT SAME original Hub loopback port: listener must still be alive
    //    and forward seamlessly over replacement conn2!
    {
        let mut tcp = TcpStream::connect(&original_tunnel_addr).await.unwrap();
        let _ = tcp.set_nodelay(true);
        let msg = b"AFTER_CONN_SWAP_SAME_PORT";
        tcp.write_all(msg).await.unwrap();
        let mut echoed = vec![0u8; msg.len()];
        tcp.read_exact(&mut echoed).await.unwrap();
        assert_eq!(echoed.as_slice(), msg);
    }

    // 5. Simulate a transient mid-reconnect gap where `registry.connections` is briefly empty
    //    before the fresh connection arrives; listener must wait and succeed without dropping!
    let saved_conn2 = hub
        .registry
        .connections
        .lock()
        .unwrap()
        .remove(node_id)
        .expect("conn2 present before transient gap");
    let reg_reinsert = hub.registry.clone();
    let nid_reinsert = node_id.to_string();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        reg_reinsert
            .connections
            .lock()
            .unwrap()
            .insert(nid_reinsert, saved_conn2);
    });
    {
        let mut tcp = TcpStream::connect(&original_tunnel_addr).await.unwrap();
        let _ = tcp.set_nodelay(true);
        let msg = b"MID_RECONNECT_GAP_SURVIVED";
        tcp.write_all(msg).await.unwrap();
        let mut echoed = vec![0u8; msg.len()];
        tcp.read_exact(&mut echoed).await.unwrap();
        assert_eq!(echoed.as_slice(), msg);
    }

    // A restarted peer may use a different loopback port. Validate the actual
    // destination, not just another connection to the original echo socket.
    let previous = hub.registry.connections.lock().unwrap()[node_id].clone();
    client2.close();
    tokio::time::timeout(Duration::from_secs(3), previous.closed()).await.unwrap();
    assert!(hub.registry.list_peers().is_empty());
    let replacement = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = replacement.local_addr().unwrap().port();
    let client3 = MeshQuicPeerClient::connect_with_ticket(&ticket).await.unwrap();
    client3.spawn_dual_tunnel_responder(Some(port), Some(echo_port));
    let reply = client3.register_node_full(
        make_peer_node(node_id), Some(port), Some(echo_port), 0, 0, 0,
    ).await.unwrap();
    let MeshStreamReply::Registered {
        assigned_local_rpc_tunnel: Some(addr),
        assigned_local_openai_tunnel: Some(http),
        ..
    } = reply else { panic!("missing loopback services") };
    assert_eq!(addr, original_tunnel_addr);
    assert_ne!(http, format!("http://{addr}/v1"));
    assert_eq!(hub.registry.loopbacks.lock().unwrap().len(), 2);
    hub.registry.record_tunnel_result(
        node_id, &previous, false, echo_port, Some(previous.closed().await.to_string()),
    );
    assert!(hub.registry.list_peers()[0].last_rpc_tunnel_error.is_none());
    let mut tcp = TcpStream::connect(&addr).await.unwrap();
    let payload = usize::from(port).to_be_bytes();
    tcp.write_all(&payload).await.unwrap();
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let (mut accepted, _) = replacement.accept().await.unwrap();
            let mut buf = [0; std::mem::size_of::<usize>()];
            // The independent readiness probe opens a stream without request bytes.
            if accepted.read_exact(&mut buf).await.is_ok() {
                assert_eq!(buf, payload);
                break;
            }
        }
    }).await.unwrap();
    let node = make_peer_node(node_id);
    client3.send_heartbeat(node_id, node.usable_vram_mib, vec![], None).await.unwrap();
    let after = hub.registry.list_peers().pop().unwrap();
    assert!(after.local_rpc_tunnel_endpoint.is_none());
    assert!(after.local_openai_tunnel_base_url.is_none());
    let mut disabled = TcpStream::connect(&addr).await.unwrap();
    let read = tokio::time::timeout(Duration::from_secs(2), disabled.read_u8()).await.unwrap();
    assert!(read.is_err());
    client3.send_heartbeat(node_id, node.usable_vram_mib, vec![], Some(port)).await.unwrap();
    assert_eq!(hub.registry.rpc_tunnel_endpoints(), vec![addr]);
    client3.close();
    hub.close();
}

#[test]
fn tuned_quic_udp_socket_enlarges_os_buffers_cleanly() {
    let sock = bind_tuned_quic_udp_socket(SocketAddr::from(([127, 0, 0, 1], 0)))
        .expect("tuned QUIC UDP socket binds cleanly on loopback");
    let local = sock.local_addr().expect("bound local addr");
    assert_ne!(local.port(), 0);
    let s2 = socket2::SockRef::from(&sock);
    let rcv = s2.recv_buffer_size().expect("recv_buffer_size");
    let snd = s2.send_buffer_size().expect("send_buffer_size");
    // Must cleanly exceed the legacy 64 KiB Windows default UDP ring size.
    assert!(rcv >= 256 * 1024, "expected tuned SO_RCVBUF >= 256 KiB, got {rcv}");
    assert!(snd >= 256 * 1024, "expected tuned SO_SNDBUF >= 256 KiB, got {snd}");
}

#[tokio::test]
async fn rpc_tunnel_closes_remote_tcp_immediately_without_180s_half_close_hang() {
    let hub = MeshQuicHub::bind(
        "127.0.0.1:0".parse().unwrap(),
        MeshNodeIdentity::generate(),
        "rpc-close-test",
    )
    .expect("bind hub");
    let ticket = hub.issue_join_ticket(None, 300);

    // Mock single-client ggml-rpc-server that holds its TCP connection open while waiting
    // for the client to send bytes (never writing back first), then signals when EOF arrives.
    let rpc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_port = rpc_listener.local_addr().unwrap().port();
    let (eof_tx, eof_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let mut eof_tx = Some(eof_tx);
        loop {
            let Ok((mut sock, _)) = rpc_listener.accept().await else {
                break;
            };
            let mut buf = [0u8; 32];
            match sock.read(&mut buf).await {
                Ok(n) if n > 0 => {
                    // Hold open reading until client drops; must receive EOF immediately.
                    while matches!(sock.read(&mut buf).await, Ok(m) if m > 0) {}
                    if let Some(tx) = eof_tx.take() {
                        let _ = tx.send(());
                    }
                    break;
                }
                _ => {
                    // Ignore readiness probes that connect without payload bytes.
                }
            }
        }
    });

    let peer_node = EnrolledMeshNode {
        node_id: "rmnode-rpc-fast-close".to_string(),
        hostname: "rpc-fast-close".to_string(),
        os_family: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        accelerator_vendor: "nvidia".to_string(),
        gpu_model: "Test Accelerator".to_string(),
        total_vram_or_uma_mib: 24_576,
        usable_vram_mib: 20_000,
        mem_bandwidth_gbps: 900.0,
        fp16_tflops: 100.0,
        interconnect: InterconnectTier::WifiOrWanOverlay,
        rtt_ms: 0.4,
        link_bandwidth_gbps: 1.0,
        supports_bar1_p2p: false,
        supports_tb5_rdma_jaccl: false,
        available_engines: vec!["llama_server".into()],
        warm_models: vec![],
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    };

    let client = MeshQuicPeerClient::connect_with_ticket(&ticket)
        .await
        .expect("peer connects");
    client.spawn_rpc_tunnel_responder(Some(rpc_port));

    let reply = client
        .register_node(peer_node, Some(rpc_port))
        .await
        .expect("register");
    let MeshStreamReply::Registered {
        assigned_local_rpc_tunnel: Some(tunnel_addr),
        ..
    } = reply
    else {
        panic!("expected RPC tunnel endpoint");
    };

    let mut tcp = TcpStream::connect(&tunnel_addr).await.unwrap();
    tcp.write_all(b"rpc-op-start").await.unwrap();
    // Give the frame a moment to arrive at the mock RPC server, then abruptly drop the client.
    tokio::time::sleep(Duration::from_millis(80)).await;
    drop(tcp);

    // Peer's local TCP to ggml-rpc-server MUST close well under 2s (never hang for 180s!).
    tokio::time::timeout(Duration::from_secs(2), eof_rx)
        .await
        .expect("remote ggml-rpc-server TCP must close immediately on Hub worker death")
        .expect("eof channel");

    client.close();
    hub.close();
}

#[tokio::test]
async fn quic_transport_bbr_ack_mtu_and_loopback_tcp_tuning_succeed() {
    assert!(configure_quic_transport(false).is_ok());
    assert!(configure_quic_transport(true).is_ok());

    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let accept_task = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        crate::tune_loopback_tcp_stream(&stream);
        assert!(stream.nodelay().unwrap_or(false));
    });
    let client = TcpStream::connect(addr).await.unwrap();
    crate::tune_loopback_tcp_stream(&client);
    assert!(client.nodelay().unwrap_or(false));
    accept_task.await.unwrap();
}
