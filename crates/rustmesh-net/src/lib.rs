//! `rustmesh-net`: Pure-Rust Encrypted P2P Mesh Transport, Discovery & Authenticated RPC Tunnel.
//!
//! Modular layout:
//! - `protocol.rs`: Ed25519 identities, signed expiring join tickets, wire frames & SafeAdminAction
//! - `tls.rs`: Persistent TLS 1.3 certificate generation & strict SHA-256 fingerprint pinning
//! - `discovery.rs`: Zero-config LAN UDP multicast beacons & BLAKE3 model shard hashing
//! - `registry.rs`: `ConnectedPeerRecord` & `MeshHubRegistry`
//! - `net_routes.rs`: Cross-OS interface discovery, VPN filtering & Tailscale route classification
//! - `peer_client.rs`: `MeshQuicPeerClient`, Happy-Eyeballs dialer & peer-side reverse tunnels
//! - `lib.rs`: `MeshQuicHub`, QUIC transport tuning & Hub-side encrypted tunnels

pub mod compressed_rpc;
pub mod discovery;
pub mod multipath;
pub mod net_routes;
pub mod peer_client;
pub mod protocol;
pub mod registry;
pub mod tls;

pub use compressed_rpc::{
    byte_shuffle_into, byte_unshuffle_into, decode_rpc_frame_payload, encode_rpc_frame,
    lz4_compress_block, lz4_decompress_block, relay_compress_to_quic, relay_decompress_from_quic,
    run_live_compressed_rpc_benchmark, CompressedRpcBenchReceipt, FrameEncoding,
    RpcCompressionCounters, RpcCompressionSnapshot, RpcWireCodec,
};
pub use discovery::{
    compute_file_blake3, expand_multishard_gguf_names, listen_for_lan_beacons,
    spawn_lan_beacon_broadcaster, spawn_signed_lan_beacon_broadcaster, LanDiscoveryBeacon,
    ModelShardDigest,
};
pub use multipath::{
    classify_multipath_medium, compute_multipath_stripe_plan, discover_live_multipath_plan,
    MultipathMedium, MultipathNicCandidate, MultipathStripePlan, PathHealthState,
};
pub use net_routes::{
    classify_connection_route, discover_local_bind_ipv4s, discover_local_ipv4_interfaces,
    is_tailscale_cgnat_ip, is_virtual_or_vpn_adapter_name, is_wan_or_tailscale_addr,
    parse_unix_ip_addr_interfaces, parse_windows_ipconfig_interfaces, pick_matching_local_ipv4,
    pick_matching_local_ipv4_with_interfaces, pick_preferred_advertised_addr,
    pick_preferred_advertised_addr_with_interfaces, LocalIpv4Interface,
};
pub use peer_client::{MeshQuicPeerClient, RedeemedPairTicket, ReversePeerListener};
pub use protocol::{
    now_epoch_s, sign_hub_reverse_hello, verify_binary_update_manifest,
    verify_ed25519_hex_signature, verify_hub_reverse_hello, EndpointSystemInventory,
    MeshJoinTicket, MeshJoinTicketPayload, MeshNodeIdentity, MeshStreamHeader, MeshStreamReply,
    SafeAdminAction, HUB_REVERSE_HELLO_MAX_SKEW_SECS,
};
pub use registry::{
    ConnectedPeerRecord, MeshHubRegistry, OutboundPeerSpec, OutboundPeerStatus, PairCodeRedeemFn,
    PairCodeRedeemResult,
};
pub use tls::{
    generate_self_signed_quic_cert, load_or_create_persistent_quic_cert,
    load_or_create_persistent_quic_cert_named, validate_cert_pin_hex,
};

use std::collections::{BTreeMap, BTreeSet};
use std::io::SeekFrom;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use quinn::{ClientConfig, Endpoint, ServerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use net_routes::select_client_bind_addr;
use protocol::{read_frame, write_frame};
use tls::{ensure_ring_provider, ring_crypto_provider, PinnedPrefixSha256CertVerifier};

pub const RUSTMESH_ALPN: &[u8] = b"rustmesh-mesh/1";
pub const RUSTMESH_TICKET_PREFIX: &str = "rustmesh1:";
pub const RUSTMESH_LAN_MULTICAST_ADDR: Ipv4Addr = Ipv4Addr::new(239, 255, 114, 35);
pub const RUSTMESH_LAN_DISCOVERY_PORT: u16 = 11437;
pub(crate) const MAX_CONTROL_FRAME_BYTES: usize = 512 * 1024;
pub(crate) const MAX_CONCURRENT_HUB_QUIC_CONNS: usize = 256;

struct OutboundPeerEntry {
    spec: OutboundPeerSpec,
    active_conn: Option<quinn::Connection>,
    rx_progress: Option<(u64, Instant)>,
    last_attempt_epoch_s: Option<u64>,
    last_connected_epoch_s: Option<u64>,
    last_error: Option<String>,
    reconnect_attempts: u64,
}

impl OutboundPeerEntry {
    // The peer may restart without sending a QUIC close. Keepalives elicit
    // ACKs even when a long transfer delays application-level heartbeats.
    // Count incoming datagrams only. Our own retries cannot prove liveness.
    fn receiving(&mut self) -> bool {
        let Some(conn) = self.active_conn.as_ref().filter(|c| c.close_reason().is_none()) else {
            return false;
        };
        let received = conn.stats().udp_rx.datagrams;
        Self::observe_rx(&mut self.rx_progress, received, Instant::now())
    }

    fn observe_rx(progress: &mut Option<(u64, Instant)>, received: u64, now: Instant) -> bool {
        if let Some((last, since)) = *progress {
            if last == received {
                return now.saturating_duration_since(since)
                    <= Duration::from_secs(rustmesh_core::PEER_HEARTBEAT_STALE_SECS);
            }
        }
        *progress = Some((received, now));
        true
    }
}

pub struct MeshQuicHub {
    pub identity: MeshNodeIdentity,
    pub cluster_id: String,
    pub local_addr: SocketAddr,
    pub cert_sha256_hex: String,
    pub registry: MeshHubRegistry,
    endpoints: Arc<Mutex<Vec<Endpoint>>>,
    bound_addrs: Arc<Mutex<Vec<SocketAddr>>>,
    outbound_endpoints: Arc<Mutex<BTreeMap<usize, Endpoint>>>,
    outbound_peers: Arc<Mutex<BTreeMap<String, OutboundPeerEntry>>>,
    outbound_peers_path: Arc<Mutex<Option<PathBuf>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QuicTransportProfile {
    pub max_idle_timeout_secs: u64,
    pub keep_alive_interval_secs: u64,
    pub initial_rtt_ms: u64,
    pub initial_mtu: u16,
    pub stream_receive_window_bytes: u32,
    pub receive_window_bytes: u32,
    pub send_window_bytes: u64,
}

pub(crate) fn quic_transport_profile(wan_or_tailscale: bool) -> QuicTransportProfile {
    let (max_idle_timeout_secs, initial_rtt_ms) = if wan_or_tailscale {
        (300u64, 35u64)
    } else {
        (120u64, 5u64)
    };
    QuicTransportProfile {
        max_idle_timeout_secs,
        // Keep proactive 3s keepalives on ALL routes (LAN + WAN) so NAT bindings and BBR pacing stay warm.
        keep_alive_interval_secs: 3u64,
        initial_rtt_ms,
        // Start at RFC 9000 safe 1200-byte initial MTU on all routes so RFC1918 WireGuard/IPsec
        // VPNs, PPPoE (1492), and IPv6 tunnels never blackhole Initial packets; Quinn DPLPMTUD
        // automatically scales upward to 1452+ bytes on native 1500/9000-MTU Ethernet within RTTs.
        initial_mtu: 1200u16,
        // 64 MiB stream / 128 MiB connection receive & send windows saturate high-BDP WAN pipes
        // (185ms+ RTT x 1-2.5 Gbps) and multi-GbE LAN bursts without flow-control stalls.
        stream_receive_window_bytes: 64 * 1024 * 1024,
        receive_window_bytes: 128 * 1024 * 1024,
        send_window_bytes: 128 * 1024 * 1024,
    }
}

/// Maximum ACK-eliciting packets a peer may defer before sending an immediate QUIC ACK.
///
/// MUST remain strictly below `min_cwnd` (`4` packets) - RFC 9000 uses `1` (ACK every 2
/// packets). Setting `>= 4` (`5` packets) deadlocks against a `4`-packet congestion window
/// (`ProbeRtt` / loss recovery) so every burst stalls for the OS delayed-ACK timer tick
/// (`~15.6 ms` on Windows -> `~372 KB/s` collapse over 1 GbE!).
pub const QUIC_SAFE_ACK_ELICITING_THRESHOLD: u32 = 1;

/// Adaptive QUIC CUBIC transport configuration:
/// - `wan_or_tailscale == true` (Tailscale WireGuard MTU 1280 / remote WAN): starts at RFC 9000
///   1200-byte initial MTU with automatic PMTUD (preventing WireGuard fragmentation blackholes),
///   35ms initial RTT, 300s idle timeout, 3s keepalives, and 64/128 MiB BDP windows.
/// - `wan_or_tailscale == false` (Direct LAN / Cat 5e / APIPA): starts at safe 1200-byte initial
///   MTU with automatic PMTUD scaling upward on Ethernet, 5ms initial RTT (66x faster PTO recovery),
///   120s idle timeout, 3s keepalives, and 64/128 MiB BDP windows.
pub fn configure_quic_transport(wan_or_tailscale: bool) -> Result<quinn::TransportConfig, String> {
    let profile = quic_transport_profile(wan_or_tailscale);
    let mut transport = quinn::TransportConfig::default();
    transport.max_idle_timeout(Some(
        Duration::from_secs(profile.max_idle_timeout_secs)
            .try_into()
            .map_err(|e| format!("idle timeout error: {e}"))?,
    ));
    transport.keep_alive_interval(Some(Duration::from_secs(profile.keep_alive_interval_secs)));
    // RFC 9438 CUBIC with 64 KiB initial window: avoids experimental Quinn BBR's periodic
    // 200 ms `ProbeRtt` 4-packet drops and asymmetric `bw_estimation` collapse on RPC return
    // paths (`Peer -> Hub` activations after 40s `Hub -> Peer` weight uploads), while ramping
    // immediately to full 1 GbE / Wi-Fi / Tailscale line rate without overflowing NIC RX rings.
    let mut cubic = quinn::congestion::CubicConfig::default();
    cubic.initial_window(64 * 1024);
    transport.congestion_controller_factory(Arc::new(cubic));
    let mut ack_freq = quinn::AckFrequencyConfig::default();
    // ACK every 2 packets (`threshold = 1`, strictly < 4-packet min_cwnd) with 1ms LAN / 2ms WAN
    // max_ack_delay so sub-millisecond RPC decode & prefill bursts never hit Windows 15.6ms timer ticks.
    ack_freq
        .ack_eliciting_threshold(quinn::VarInt::from_u32(QUIC_SAFE_ACK_ELICITING_THRESHOLD))
        .max_ack_delay(Some(Duration::from_millis(if wan_or_tailscale { 2 } else { 1 })))
        .reordering_threshold(quinn::VarInt::from_u32(2));
    transport.ack_frequency_config(Some(ack_freq));
    let mut mtu_disc = quinn::MtuDiscoveryConfig::default();
    mtu_disc
        .upper_bound(1452)
        .black_hole_cooldown(Duration::from_secs(15))
        .interval(Duration::from_secs(300));
    transport.mtu_discovery_config(Some(mtu_disc));
    transport.initial_rtt(Duration::from_millis(profile.initial_rtt_ms));
    transport.initial_mtu(profile.initial_mtu);
    transport.max_concurrent_bidi_streams(quinn::VarInt::from_u32(256));
    transport.max_concurrent_uni_streams(quinn::VarInt::from_u32(64));
    // Fair stream scheduling ensures bulk GGUF shard pulls never starve low-latency
    // heartbeat, OpenAI inference, or RPC decode streams sharing the same QUIC connection.
    transport.send_fairness(true);
    transport.stream_receive_window(quinn::VarInt::from_u32(profile.stream_receive_window_bytes));
    transport.receive_window(quinn::VarInt::from_u32(profile.receive_window_bytes));
    transport.send_window(profile.send_window_bytes);
    Ok(transport)
}

/// Hub server transport uses safe 1200-byte initial MTU + Quinn Path MTU Discovery so BOTH
/// Tailscale WireGuard (`MTU 1280`) remote peers AND LAN Ethernet (`MTU 1500` -> discovered 1452)
/// local peers connect simultaneously on the same hub without packet blackholes.
fn configure_hub_quic_transport() -> Result<quinn::TransportConfig, String> {
    let mut transport = configure_quic_transport(true)?;
    transport.initial_rtt(Duration::from_millis(10));
    Ok(transport)
}

/// Preferred OS UDP socket buffer ladder (`8 MiB -> 4 MiB -> 2 MiB -> 1 MiB`) for bulk QUIC
/// `ggml-rpc` tensor transfers and P2P GGUF shard streams. Eliminates the 64 KiB Windows
/// default UDP ring overflow (`39K+` dropped packets on 1 Gbps Direct Ethernet) while stepping
/// down cleanly on Linux/macOS hosts with lower `rmem_max` / `maxsockbuf` ceilings.
const QUIC_UDP_SOCKET_BUF_TIERS: [usize; 4] = [
    8 * 1024 * 1024,
    4 * 1024 * 1024,
    2 * 1024 * 1024,
    1024 * 1024,
];

const LOOPBACK_TCP_SOCKET_BUF_TIERS: [usize; 3] = [
    4 * 1024 * 1024,
    2 * 1024 * 1024,
    1024 * 1024,
];

/// Tunes a loopback TCP tunnel socket (`llama-server` <-> Hub or Peer <-> `ggml-rpc-server`)
/// with `TCP_NODELAY` plus multi-MiB kernel send/receive buffers so bulk tensor loads and
/// sub-millisecond decode activations never stall on Windows's 64 KiB default TCP buffer.
pub(crate) fn tune_loopback_tcp_stream(stream: &tokio::net::TcpStream) {
    let _ = stream.set_nodelay(true);
    let sock_ref = socket2::SockRef::from(stream);
    for &bytes in &LOOPBACK_TCP_SOCKET_BUF_TIERS {
        if sock_ref.set_recv_buffer_size(bytes).is_ok() {
            break;
        }
    }
    for &bytes in &LOOPBACK_TCP_SOCKET_BUF_TIERS {
        if sock_ref.set_send_buffer_size(bytes).is_ok() {
            break;
        }
    }
}

pub(crate) fn bind_tuned_quic_udp_socket(bind_addr: SocketAddr) -> Result<std::net::UdpSocket, String> {
    let domain = match bind_addr {
        SocketAddr::V4(_) => socket2::Domain::IPV4,
        SocketAddr::V6(_) => socket2::Domain::IPV6,
    };
    let sock = socket2::Socket::new(domain, socket2::Type::DGRAM, Some(socket2::Protocol::UDP))
        .map_err(|e| format!("UDP socket create error for {bind_addr}: {e}"))?;
    if bind_addr.is_ipv6() {
        let _ = sock.set_only_v6(true);
    }
    for &bytes in &QUIC_UDP_SOCKET_BUF_TIERS {
        if sock.set_recv_buffer_size(bytes).is_ok() {
            break;
        }
    }
    for &bytes in &QUIC_UDP_SOCKET_BUF_TIERS {
        if sock.set_send_buffer_size(bytes).is_ok() {
            break;
        }
    }
    sock.bind(&socket2::SockAddr::from(bind_addr))
        .map_err(|e| format!("UDP socket bind error on {bind_addr}: {e}"))?;
    let std_udp: std::net::UdpSocket = sock.into();
    std_udp
        .set_nonblocking(true)
        .map_err(|e| format!("UDP set_nonblocking error on {bind_addr}: {e}"))?;
    Ok(std_udp)
}

pub(crate) fn bind_tuned_quic_server(
    server_config: ServerConfig,
    bind_addr: SocketAddr,
) -> Result<Endpoint, String> {
    let std_udp = bind_tuned_quic_udp_socket(bind_addr)?;
    Endpoint::new(
        quinn::EndpointConfig::default(),
        Some(server_config),
        std_udp,
        Arc::new(quinn::TokioRuntime),
    )
    .map_err(|e| format!("QUIC server endpoint error on {bind_addr}: {e}"))
}

pub(crate) fn bind_tuned_quic_client(bind_addr: SocketAddr) -> Result<Endpoint, String> {
    let std_udp = bind_tuned_quic_udp_socket(bind_addr)?;
    Endpoint::new(
        quinn::EndpointConfig::default(),
        None,
        std_udp,
        Arc::new(quinn::TokioRuntime),
    )
    .map_err(|e| format!("QUIC client endpoint error on {bind_addr}: {e}"))
}

impl MeshQuicHub {
    pub fn bind(
        bind_addr: SocketAddr,
        identity: MeshNodeIdentity,
        cluster_id: impl Into<String>,
    ) -> Result<Self, String> {
        Self::bind_internal(bind_addr, identity, cluster_id, None)
    }

    pub fn bind_persistent(
        bind_addr: SocketAddr,
        identity: MeshNodeIdentity,
        cluster_id: impl Into<String>,
        cert_dir: &Path,
    ) -> Result<Self, String> {
        Self::bind_internal(bind_addr, identity, cluster_id, Some(cert_dir))
    }

    fn bind_internal(
        bind_addr: SocketAddr,
        identity: MeshNodeIdentity,
        cluster_id: impl Into<String>,
        cert_dir: Option<&Path>,
    ) -> Result<Self, String> {
        ensure_ring_provider();
        let (cert_der, key_der, cert_sha256_hex) = match cert_dir {
            Some(dir) => load_or_create_persistent_quic_cert(&identity.node_id, dir)?,
            None => generate_self_signed_quic_cert(&identity.node_id)?,
        };

        let mut tls_cfg = rustls::ServerConfig::builder_with_provider(Arc::new(
            ring_crypto_provider(),
        ))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("rustls protocol versions error: {e}"))?
        .with_no_client_auth()
        .with_single_cert(vec![cert_der], key_der)
        .map_err(|e| format!("rustls server cert error: {e}"))?;
        tls_cfg.alpn_protocols = vec![RUSTMESH_ALPN.to_vec()];

        let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls_cfg)
            .map_err(|e| format!("quinn server crypto config error: {e}"))?;
        let mut server_config = ServerConfig::with_crypto(Arc::new(quic_crypto));
        server_config.transport_config(Arc::new(configure_hub_quic_transport()?));

        let registry = MeshHubRegistry::new();
        let endpoints = Arc::new(Mutex::new(Vec::<Endpoint>::new()));
        let bound_addrs = Arc::new(Mutex::new(Vec::<SocketAddr>::new()));
        let bound_ipv4s = Arc::new(Mutex::new(BTreeSet::<Ipv4Addr>::new()));
        let conn_semaphore = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_HUB_QUIC_CONNS));

        let spawn_endpoint_accept = |ep: Endpoint, reg: MeshHubRegistry, hub_id: String, hub_pk: String| {
            let sem = Arc::clone(&conn_semaphore);
            tokio::spawn(async move {
                while let Some(incoming) = ep.accept().await {
                    let Ok(permit) = Arc::clone(&sem).try_acquire_owned() else {
                        incoming.refuse();
                        continue;
                    };
                    let reg_c = reg.clone();
                    let hub_c = hub_id.clone();
                    let pk_c = hub_pk.clone();
                    tokio::spawn(async move {
                        let _permit = permit;
                        if let Ok(conn) = incoming.await {
                            handle_hub_peer_connection(conn, reg_c, hub_c, pk_c).await;
                        }
                    });
                }
            });
        };

        let local_addr = if bind_addr.ip().is_unspecified()
            && bind_addr.is_ipv4()
            && bind_addr.port() != 0
        {
            let port = bind_addr.port();
            let ips = discover_local_bind_ipv4s();
            let mut bound_any = false;
            for ip in ips {
                let candidate = SocketAddr::V4(SocketAddrV4::new(ip, port));
                if let Ok(ep) = bind_tuned_quic_server(server_config.clone(), candidate) {
                    if let Ok(actual) = ep.local_addr() {
                        bound_addrs
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .push(actual);
                    }
                    bound_ipv4s
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert(ip);
                    spawn_endpoint_accept(ep.clone(), registry.clone(), identity.node_id.clone(), identity.pubkey_hex.clone());
                    endpoints
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push(ep);
                    bound_any = true;
                }
            }
            if !bound_any {
                let ep = bind_tuned_quic_server(server_config.clone(), bind_addr)
                    .map_err(|e| format!("QUIC hub bind failed on {bind_addr}: {e}"))?;
                let actual = ep
                    .local_addr()
                    .map_err(|e| format!("QUIC local_addr error: {e}"))?;
                bound_addrs
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(actual);
                spawn_endpoint_accept(ep.clone(), registry.clone(), identity.node_id.clone(), identity.pubkey_hex.clone());
                endpoints
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(ep);
                actual
            } else {
                // Dynamically watch for newly appearing NICs (e.g., Ethernet cable or Tailscale
                // coming online later) and bind per-interface QUIC sockets automatically.
                let watch_cfg = server_config.clone();
                let watch_reg = registry.clone();
                let watch_hub_id = identity.node_id.clone();
                let watch_hub_pk = identity.pubkey_hex.clone();
                let watch_eps = Arc::clone(&endpoints);
                let watch_addrs = Arc::clone(&bound_addrs);
                let watch_ips = Arc::clone(&bound_ipv4s);
                let watch_sem = Arc::clone(&conn_semaphore);
                tokio::spawn(async move {
                    let mut interval = tokio::time::interval(Duration::from_secs(15));
                    interval.tick().await;
                    loop {
                        interval.tick().await;
                        let discovered = tokio::task::spawn_blocking(discover_local_bind_ipv4s)
                            .await
                            .unwrap_or_default();
                        // Prune vanished DHCP/VPN/Hotspot NICs so UDP sockets never leak and
                        // stale dead IPs are never injected into freshly minted join tickets.
                        let live_set: std::collections::BTreeSet<Ipv4Addr> =
                            discovered.iter().copied().collect();
                        if !live_set.is_empty() {
                            let stale_ips: Vec<Ipv4Addr> = watch_ips
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .iter()
                                .copied()
                                .filter(|ip| !live_set.contains(ip))
                                .collect();
                            if !stale_ips.is_empty() {
                                {
                                    let mut ips_g = watch_ips.lock().unwrap_or_else(|p| p.into_inner());
                                    for ip in &stale_ips {
                                        ips_g.remove(ip);
                                    }
                                }
                                {
                                    let mut addrs_g = watch_addrs.lock().unwrap_or_else(|p| p.into_inner());
                                    addrs_g.retain(|sa| match sa {
                                        SocketAddr::V4(v4) => !stale_ips.contains(v4.ip()),
                                        SocketAddr::V6(_) => true,
                                    });
                                }
                                let mut to_close = Vec::new();
                                {
                                    let mut eps_g = watch_eps.lock().unwrap_or_else(|p| p.into_inner());
                                    let mut kept = Vec::with_capacity(eps_g.len());
                                    for ep in eps_g.drain(..) {
                                        let is_stale = ep.local_addr().ok().is_some_and(|sa| match sa {
                                            SocketAddr::V4(v4) => stale_ips.contains(v4.ip()),
                                            SocketAddr::V6(_) => false,
                                        });
                                        if is_stale {
                                            to_close.push(ep);
                                        } else {
                                            kept.push(ep);
                                        }
                                    }
                                    *eps_g = kept;
                                }
                                for ep in to_close {
                                    ep.close(0u32.into(), b"nic_removed");
                                }
                            }
                        }
                        for ip in discovered {
                            let already = watch_ips
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .contains(&ip);
                            if already {
                                continue;
                            }
                            let cand = SocketAddr::V4(SocketAddrV4::new(ip, port));
                            if let Ok(ep) = bind_tuned_quic_server(watch_cfg.clone(), cand) {
                                if let Ok(actual) = ep.local_addr() {
                                    watch_addrs
                                        .lock()
                                        .unwrap_or_else(|p| p.into_inner())
                                        .push(actual);
                                }
                                watch_ips
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner())
                                    .insert(ip);
                                let ep_c = ep.clone();
                                let reg_c = watch_reg.clone();
                                let hid_c = watch_hub_id.clone();
                                let hpk_c = watch_hub_pk.clone();
                                let sem_c = Arc::clone(&watch_sem);
                                tokio::spawn(async move {
                                    while let Some(incoming) = ep_c.accept().await {
                                        let Ok(permit) = Arc::clone(&sem_c).try_acquire_owned() else {
                                            incoming.refuse();
                                            continue;
                                        };
                                        let r = reg_c.clone();
                                        let h = hid_c.clone();
                                        let pk = hpk_c.clone();
                                        tokio::spawn(async move {
                                            let _permit = permit;
                                            if let Ok(conn) = incoming.await {
                                                handle_hub_peer_connection(conn, r, h, pk).await;
                                            }
                                        });
                                    }
                                });
                                watch_eps
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner())
                                    .push(ep);
                            }
                        }
                    }
                });
                SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), port)
            }
        } else {
            let ep = bind_tuned_quic_server(server_config, bind_addr)
                .map_err(|e| format!("QUIC hub bind failed on {bind_addr}: {e}"))?;
            let actual = ep
                .local_addr()
                .map_err(|e| format!("QUIC local_addr error: {e}"))?;
            bound_addrs
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(actual);
            spawn_endpoint_accept(ep.clone(), registry.clone(), identity.node_id.clone(), identity.pubkey_hex.clone());
            endpoints
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(ep);
            actual
        };

        Ok(Self {
            identity,
            cluster_id: cluster_id.into(),
            local_addr,
            cert_sha256_hex,
            registry,
            endpoints,
            bound_addrs,
            outbound_endpoints: Arc::new(Mutex::new(BTreeMap::new())),
            outbound_peers: Arc::new(Mutex::new(BTreeMap::new())),
            outbound_peers_path: Arc::new(Mutex::new(None)),
        })
    }

    pub fn bound_addrs(&self) -> Vec<SocketAddr> {
        self.bound_addrs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub fn issue_join_ticket(&self, advertised_addr: Option<&str>, ttl_secs: u64) -> MeshJoinTicket {
        let addr_str = advertised_addr
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let bound = self.bound_addrs();
                pick_preferred_advertised_addr(&bound, self.local_addr)
            });
        MeshJoinTicket::issue(
            &self.identity,
            &self.cluster_id,
            &addr_str,
            &self.cert_sha256_hex,
            ttl_secs,
        )
    }

    /// Dials outbound from a (potentially NATted) local Hub over TLS 1.3 + Ed25519 QUIC to a
    /// listening compute peer (`rustmesh-node listen`), verifies the peer's SHA-256 certificate
    /// pin, authenticates the Hub via signed `MeshStreamHeader::HubReverseHello` carrying a fresh
    /// join ticket, and hands the live connection directly to `handle_hub_peer_connection`.
    pub async fn connect_outbound_peer(
        &self,
        peer_addr: SocketAddr,
        peer_cert_pin_hex: &str,
        timeout: Duration,
    ) -> Result<quinn::Connection, String> {
        ensure_ring_provider();
        let pin_clean = validate_cert_pin_hex(peer_cert_pin_hex)?;
        let verifier = Arc::new(PinnedPrefixSha256CertVerifier::new(&pin_clean)?);

        let mut tls_cfg = rustls::ClientConfig::builder_with_provider(Arc::new(
            ring_crypto_provider(),
        ))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("rustls outbound client protocol error: {e}"))?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
        tls_cfg.alpn_protocols = vec![RUSTMESH_ALPN.to_vec()];

        let quic_crypto = quinn::crypto::rustls::QuicClientConfig::try_from(tls_cfg)
            .map_err(|e| format!("quinn outbound client crypto error: {e}"))?;
        let mut client_cfg = ClientConfig::new(Arc::new(quic_crypto));
        // Always use WAN-tuned transport (5s keepalive, 45s idle, 1200-byte initial MTU + PMTUD,
        // BBR) so NAT bindings stay warm indefinitely across residential/corporate firewalls.
        client_cfg.transport_config(Arc::new(configure_quic_transport(true)?));

        let bind_addr = select_client_bind_addr(peer_addr);
        let mut endpoint = bind_tuned_quic_client(bind_addr)
            .map_err(|e| format!("QUIC outbound client bind error on {bind_addr}: {e}"))?;
        endpoint.set_default_client_config(client_cfg);

        let connecting = endpoint
            .connect(peer_addr, "rustmesh.local")
            .map_err(|e| {
                endpoint.close(0u32.into(), b"connect_init_err");
                format!("QUIC outbound connect error to {peer_addr}: {e}")
            })?;
        let conn = match tokio::time::timeout(timeout, connecting).await {
            Ok(Ok(c)) => c,
            Ok(Err(e)) => {
                endpoint.close(0u32.into(), b"tls_handshake_err");
                return Err(format!(
                    "QUIC outbound TLS handshake failed for {peer_addr} (check cert_pin_hex): {e}"
                ));
            }
            Err(_) => {
                endpoint.close(0u32.into(), b"connect_timeout");
                return Err(format!("Timed out dialing outbound peer at {peer_addr}."));
            }
        };

        let (mut send, mut recv) = match tokio::time::timeout(timeout, conn.open_bi()).await {
            Ok(Ok(streams)) => streams,
            Ok(Err(e)) => {
                conn.close(0u32.into(), b"open_bi_err");
                endpoint.close(0u32.into(), b"open_bi_err");
                return Err(format!("Failed opening HubReverseHello stream to {peer_addr}: {e}"));
            }
            Err(_) => {
                conn.close(0u32.into(), b"open_bi_timeout");
                endpoint.close(0u32.into(), b"open_bi_timeout");
                return Err(format!("Timed out opening HubReverseHello stream to {peer_addr}."));
            }
        };

        let join_ticket = self.issue_join_ticket(None, 86_400 * 7).encode()?;
        let hello = sign_hub_reverse_hello(&self.identity, &join_ticket);
        if let Err(e) = write_frame(&mut send, &hello).await {
            conn.close(0u32.into(), b"hello_write_err");
            endpoint.close(0u32.into(), b"hello_write_err");
            return Err(format!("Failed writing HubReverseHello to {peer_addr}: {e}"));
        }
        let _ = send.finish();

        let reply: MeshStreamReply = match tokio::time::timeout(timeout, read_frame(&mut recv)).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                conn.close(0u32.into(), b"hello_ack_err");
                endpoint.close(0u32.into(), b"hello_ack_err");
                return Err(format!("Failed reading HubReverseHelloAck from {peer_addr}: {e}"));
            }
            Err(_) => {
                conn.close(0u32.into(), b"hello_ack_timeout");
                endpoint.close(0u32.into(), b"hello_ack_timeout");
                return Err(format!("Timed out awaiting HubReverseHelloAck from {peer_addr}."));
            }
        };

        match reply {
            MeshStreamReply::HubReverseHelloAck { ok: true, .. } => {}
            MeshStreamReply::HubReverseHelloAck { ok: false, message } => {
                conn.close(0u32.into(), b"hello_rejected");
                endpoint.close(0u32.into(), b"hello_rejected");
                return Err(format!("Peer {peer_addr} rejected HubReverseHello: {message}"));
            }
            MeshStreamReply::Error { message } => {
                conn.close(0u32.into(), b"hello_peer_error");
                endpoint.close(0u32.into(), b"hello_peer_error");
                return Err(format!("Peer {peer_addr} returned error during reverse hello: {message}"));
            }
            other => {
                conn.close(0u32.into(), b"hello_unexpected");
                endpoint.close(0u32.into(), b"hello_unexpected");
                return Err(format!("Unexpected reply from {peer_addr} to HubReverseHello: {other:?}"));
            }
        }

        let conn_id = conn.stable_id();
        self.registry.mark_conn_authenticated(conn_id);
        self.outbound_endpoints
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(conn_id, endpoint);

        let conn_bg = conn.clone();
        let reg_bg = self.registry.clone();
        let hub_id_bg = self.identity.node_id.clone();
        let hub_pk_bg = self.identity.pubkey_hex.clone();
        let out_eps_bg = Arc::clone(&self.outbound_endpoints);
        tokio::spawn(async move {
            handle_hub_peer_connection(conn_bg, reg_bg, hub_id_bg, hub_pk_bg).await;
            let removed_ep = out_eps_bg
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&conn_id);
            if let Some(ep) = removed_ep {
                ep.close(0u32.into(), b"outbound_peer_closed");
            }
        });

        Ok(conn)
    }

    pub fn set_outbound_peers_file(&self, path: PathBuf) {
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(specs) = serde_json::from_str::<Vec<OutboundPeerSpec>>(&raw) {
                let mut map = self.outbound_peers.lock().unwrap_or_else(|p| p.into_inner());
                for spec in specs {
                    let id = spec.id.trim().to_string();
                    if id.is_empty()
                        || spec.peer_addr.trim().is_empty()
                        || validate_cert_pin_hex(&spec.cert_pin_hex).is_err()
                    {
                        continue;
                    }
                    map.entry(id).or_insert_with(|| OutboundPeerEntry {
                        spec,
                        active_conn: None,
                        rx_progress: None,
                        last_attempt_epoch_s: None,
                        last_connected_epoch_s: None,
                        last_error: None,
                        reconnect_attempts: 0,
                    });
                }
            }
        }
        *self.outbound_peers_path.lock().unwrap_or_else(|p| p.into_inner()) = Some(path);
    }

    fn persist_outbound_peers_specs(&self, specs: &[OutboundPeerSpec]) -> Result<(), String> {
        let path_opt = self
            .outbound_peers_path
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let Some(path) = path_opt else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let body = serde_json::to_string_pretty(specs)
            .map_err(|e| format!("Failed serializing outbound peers: {e}"))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, &body)
            .map_err(|e| format!("Failed writing outbound peers staging file: {e}"))?;
        if std::fs::rename(&tmp, &path).is_err() {
            std::fs::write(&path, &body)
                .map_err(|e| format!("Failed writing outbound peers file: {e}"))?;
            let _ = std::fs::remove_file(&tmp);
        }
        Ok(())
    }

    pub fn upsert_outbound_peer(&self, mut spec: OutboundPeerSpec) -> Result<OutboundPeerSpec, String> {
        spec.peer_addr = spec.peer_addr.trim().to_string();
        if spec.peer_addr.is_empty() {
            return Err("peer_addr must not be empty.".to_string());
        }
        spec.cert_pin_hex = validate_cert_pin_hex(&spec.cert_pin_hex)?;
        spec.label = spec.label.trim().to_string();
        if spec.created_at_epoch_s == 0 {
            spec.created_at_epoch_s = now_epoch_s();
        }

        let (saved_spec, snapshot, old_conn) = {
            let mut map = self.outbound_peers.lock().unwrap_or_else(|p| p.into_inner());
            let resolved_id = if !spec.id.trim().is_empty() {
                spec.id.trim().to_string()
            } else if let Some((existing_id, _)) = map
                .iter()
                .find(|(_, e)| e.spec.peer_addr.eq_ignore_ascii_case(&spec.peer_addr))
            {
                existing_id.clone()
            } else {
                let hash = blake3::hash(spec.peer_addr.to_ascii_lowercase().as_bytes())
                    .to_hex()
                    .to_string();
                format!("outpeer-{}", &hash[..12])
            };
            spec.id = resolved_id.clone();

            let mut old_conn = None;
            if let Some(existing) = map.get_mut(&resolved_id) {
                let changed = !existing.spec.peer_addr.eq_ignore_ascii_case(&spec.peer_addr)
                    || !existing.spec.cert_pin_hex.eq_ignore_ascii_case(&spec.cert_pin_hex);
                spec.created_at_epoch_s = existing.spec.created_at_epoch_s;
                existing.spec = spec.clone();
                if changed {
                    old_conn = existing.active_conn.take();
                }
            } else {
                map.insert(
                    resolved_id,
                    OutboundPeerEntry {
                        spec: spec.clone(),
                        active_conn: None,
                        rx_progress: None,
                        last_attempt_epoch_s: None,
                        last_connected_epoch_s: None,
                        last_error: None,
                        reconnect_attempts: 0,
                    },
                );
            }
            let snapshot: Vec<OutboundPeerSpec> = map.values().map(|e| e.spec.clone()).collect();
            (spec, snapshot, old_conn)
        };
        if let Some(c) = old_conn {
            c.close(0u32.into(), b"outbound_peer_updated");
        }
        self.persist_outbound_peers_specs(&snapshot)?;
        Ok(saved_spec)
    }

    pub fn record_outbound_peer_connected(&self, id: &str, conn: quinn::Connection) {
        let now = now_epoch_s();
        let old_conn = {
            let mut map = self.outbound_peers.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = map.get_mut(id) {
                entry.rx_progress = Some((conn.stats().udp_rx.datagrams, Instant::now()));
                let prev = entry.active_conn.replace(conn);
                entry.last_attempt_epoch_s = Some(now);
                entry.last_connected_epoch_s = Some(now);
                entry.last_error = None;
                entry.reconnect_attempts = 0;
                prev
            } else {
                None
            }
        };
        if let Some(prev) = old_conn {
            prev.close(0u32.into(), b"outbound_peer_replaced");
        }
    }

    pub fn record_outbound_peer_error(&self, id: &str, err: String) {
        let now = now_epoch_s();
        let mut map = self.outbound_peers.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = map.get_mut(id) {
            entry.last_attempt_epoch_s = Some(now);
            entry.last_error = Some(err);
            entry.reconnect_attempts = entry.reconnect_attempts.saturating_add(1);
            if entry
                .active_conn
                .as_ref()
                .is_some_and(|c| c.close_reason().is_some())
            {
                entry.active_conn = None;
            }
        }
    }

    pub fn list_outbound_peers(&self) -> Vec<OutboundPeerStatus> {
        let mut map = self.outbound_peers.lock().unwrap_or_else(|p| p.into_inner());
        map.values_mut()
            .map(|entry| {
                let receiving = entry.receiving();
                let live_conn = entry.active_conn.as_ref().filter(|_| receiving);
                let connected_node_id =
                    live_conn.and_then(|c| self.registry.node_id_for_conn(c.stable_id()));
                OutboundPeerStatus {
                    id: entry.spec.id.clone(),
                    peer_addr: entry.spec.peer_addr.clone(),
                    cert_pin_hex: entry.spec.cert_pin_hex.clone(),
                    label: entry.spec.label.clone(),
                    created_at_epoch_s: entry.spec.created_at_epoch_s,
                    connected: live_conn.is_some(),
                    connected_node_id,
                    last_attempt_epoch_s: entry.last_attempt_epoch_s,
                    last_connected_epoch_s: entry.last_connected_epoch_s,
                    last_error: entry.last_error.clone(),
                    reconnect_attempts: entry.reconnect_attempts,
                }
            })
            .collect()
    }

    pub fn remove_outbound_peer(&self, id: &str) -> Result<bool, String> {
        let (removed, snapshot) = {
            let mut map = self.outbound_peers.lock().unwrap_or_else(|p| p.into_inner());
            let removed = map.remove(id);
            let snapshot: Vec<OutboundPeerSpec> = map.values().map(|e| e.spec.clone()).collect();
            (removed, snapshot)
        };
        if let Some(entry) = removed {
            if let Some(c) = entry.active_conn {
                c.close(0u32.into(), b"outbound_peer_removed");
            }
            self.persist_outbound_peers_specs(&snapshot)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn outbound_peers_needing_reconnect(&self) -> Vec<OutboundPeerSpec> {
        let mut map = self.outbound_peers.lock().unwrap_or_else(|p| p.into_inner());
        map.values_mut()
            .filter_map(|entry| (!entry.receiving()).then(|| entry.spec.clone()))
            .collect()
    }

    pub fn close(&self) {
        let eps = self.endpoints.lock().unwrap_or_else(|p| p.into_inner());
        for ep in eps.iter() {
            ep.close(0u32.into(), b"hub_shutdown");
        }
        let out_eps = self
            .outbound_endpoints
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for ep in out_eps.values() {
            ep.close(0u32.into(), b"hub_shutdown");
        }
        let out_peers = self.outbound_peers.lock().unwrap_or_else(|p| p.into_inner());
        for entry in out_peers.values() {
            if let Some(c) = &entry.active_conn {
                c.close(0u32.into(), b"hub_shutdown");
            }
        }
    }
}


mod hub_streams;
mod hub_tunnels;

pub(crate) use hub_streams::handle_hub_peer_connection;
#[allow(unused_imports)]
pub(crate) use hub_tunnels::{
    now_activity_ms, relay_stream_256k, relay_stream_activity_aware, resolve_safe_shard_path,
    spawn_active_rpc_tunnel_probe, spawn_hub_loopback_tunnel, wait_until_idle,
    STREAM_INACTIVITY_TIMEOUT_MS,
};

#[cfg(test)]
mod tests;
