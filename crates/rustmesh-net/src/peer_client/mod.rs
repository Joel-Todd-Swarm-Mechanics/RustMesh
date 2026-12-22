//! Encrypted QUIC peer client (`MeshQuicPeerClient`) with Happy-Eyeballs multi-route
//! dialing, Mutual-Ed25519 registration, reverse RPC/OpenAI tunnels, and BLAKE3 shard pulls.

use std::io::SeekFrom;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use quinn::{ClientConfig, Endpoint, ServerConfig};
use rustmesh_core::{EnrolledMeshNode, GpuDeviceTelemetry};
use tokio::io::{AsyncSeekExt, AsyncWriteExt, BufWriter};
use tokio::net::TcpStream;

use crate::{bind_tuned_quic_client, bind_tuned_quic_server};
use crate::discovery::{compute_file_blake3, ModelShardDigest};
use crate::net_routes::{
    discover_local_bind_ipv4s, is_tailscale_cgnat_ip, is_wan_or_tailscale_addr,
    select_client_bind_addr,
};
use crate::protocol::{
    now_epoch_s, read_frame, verify_binary_update_manifest, verify_hub_reverse_hello, write_frame,
    MeshJoinTicket, MeshStreamHeader, MeshStreamReply,
};
use crate::tls::{
    ensure_ring_provider, generate_self_signed_quic_cert,
    load_or_create_persistent_quic_cert_named, ring_crypto_provider,
    PinnedPrefixSha256CertVerifier, PinnedSha256CertVerifier,
};
use crate::{
    configure_quic_transport, now_activity_ms, relay_stream_activity_aware, wait_until_idle,
    RUSTMESH_ALPN, STREAM_INACTIVITY_TIMEOUT_MS,
};

// ============================================================================
// 5. QUIC PEER CLIENT (FOR `rustmesh-node` JOINING A HUB)
// ============================================================================

#[derive(Debug, Clone)]
pub struct RedeemedPairTicket {
    pub ticket_file: String,
    pub primary_ticket: MeshJoinTicket,
    pub all_tickets: Vec<MeshJoinTicket>,
    pub max_vram_pct: u8,
    pub start_rpc: bool,
    pub auto_openai: bool,
    pub install_autostart: bool,
}

#[derive(Clone)]
pub struct MeshQuicPeerClient {
    pub connection: quinn::Connection,
    endpoint: Endpoint,
    owns_endpoint: bool,
    verified_ticket_token: Option<String>,
    pinned_hub_pubkey_hex: String,
}

/// Persistent TLS 1.3 QUIC server bound on a cloud/public compute peer (`rustmesh-node listen`)
/// so a NATted local Hub can dial outbound and authenticate via Ed25519 `HubReverseHello` without
/// router port-forwarding or VPN credentials on the cloud host.
pub struct ReversePeerListener {
    pub local_addr: SocketAddr,
    pub cert_sha256_hex: String,
    endpoint: Endpoint,
    server_config: ServerConfig,
    receive_window: Mutex<ReverseReceiveWindow>,
}

const RECEIVE_WINDOW_PROBE_DELAY: Duration = Duration::from_secs(60);
const RECEIVE_WINDOW_HEALTHY_PERIOD: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ReverseReceiveWindow {
    #[default]
    Normal,
    Automatic {
        probe_at: Instant,
        healthy_since: Option<Instant>,
    },
    OperatorBounded,
}

impl ReverseReceiveWindow {
    fn after_gap(self, now: Instant) -> Self {
        if self == Self::OperatorBounded {
            return self;
        }
        Self::Automatic {
            probe_at: now + RECEIVE_WINDOW_PROBE_DELAY,
            healthy_since: None,
        }
    }

    fn after_delivery(self, now: Instant, healthy: bool) -> Self {
        let Self::Automatic {
            probe_at,
            healthy_since,
        } = self else {
            return self;
        };
        let healthy_since = healthy.then_some(healthy_since.unwrap_or(now));
        if healthy_since.is_some_and(|since| {
            now.saturating_duration_since(since) >= RECEIVE_WINDOW_HEALTHY_PERIOD
        }) {
            Self::Normal
        } else {
            Self::Automatic {
                probe_at,
                healthy_since,
            }
        }
    }

    fn after_probe_time(self, now: Instant) -> Self {
        if self.probe_at().is_some_and(|at| now >= at) {
            Self::Normal
        } else {
            self
        }
    }

    fn probe_at(self) -> Option<Instant> {
        match self {
            Self::Automatic { probe_at, .. } => Some(probe_at),
            _ => None,
        }
    }
}

impl ReversePeerListener {
    pub fn bind(bind_addr: SocketAddr, node_id: &str) -> Result<Self, String> {
        Self::bind_internal(bind_addr, node_id, None)
    }

    pub fn bind_persistent(
        bind_addr: SocketAddr,
        node_id: &str,
        cert_dir: &Path,
    ) -> Result<Self, String> {
        Self::bind_internal(bind_addr, node_id, Some(cert_dir))
    }

    /// Loads or generates the persisted reverse-listener TLS 1.3 cert/key (`reverse_listener_cert.der`
    /// and `0600` `reverse_listener_key.der`) in `cert_dir` and returns its 64-char SHA-256 hex pin
    /// without binding a UDP socket.
    pub fn ensure_persistent_cert_pin(node_id: &str, cert_dir: &Path) -> Result<String, String> {
        let (_cert, _key, pin) =
            load_or_create_persistent_quic_cert_named(node_id, cert_dir, "reverse_listener")?;
        Ok(pin)
    }

    fn bind_internal(
        bind_addr: SocketAddr,
        node_id: &str,
        cert_dir: Option<&Path>,
    ) -> Result<Self, String> {
        ensure_ring_provider();
        let (cert_der, key_der, cert_sha256_hex) = match cert_dir {
            Some(dir) => load_or_create_persistent_quic_cert_named(node_id, dir, "reverse_listener")?,
            None => generate_self_signed_quic_cert(node_id)?,
        };

        let mut tls_cfg = rustls::ServerConfig::builder_with_provider(Arc::new(
            ring_crypto_provider(),
        ))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("rustls reverse listener protocol error: {e}"))?
        .with_no_client_auth()
        .with_single_cert(vec![cert_der], key_der)
        .map_err(|e| format!("rustls reverse listener cert error: {e}"))?;
        tls_cfg.alpn_protocols = vec![RUSTMESH_ALPN.to_vec()];

        let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls_cfg)
            .map_err(|e| format!("quinn reverse listener crypto error: {e}"))?;
        let mut server_config = ServerConfig::with_crypto(Arc::new(quic_crypto));
        server_config.transport_config(Arc::new(configure_quic_transport(true)?));

        let endpoint = bind_tuned_quic_server(server_config.clone(), bind_addr)
            .map_err(|e| format!("ReversePeerListener bind failed on {bind_addr}: {e}"))?;
        let local_addr = endpoint
            .local_addr()
            .map_err(|e| format!("ReversePeerListener local_addr error: {e}"))?;
        Ok(Self {
            local_addr,
            cert_sha256_hex,
            endpoint,
            server_config,
            receive_window: Mutex::new(ReverseReceiveWindow::Normal),
        })
    }

    /// Accepts the next incoming QUIC connection, requires a valid Ed25519-signed
    /// `MeshStreamHeader::HubReverseHello` from `allowed_hub_pubkey_hex` within the 300s skew
    /// window, acknowledges it, and wraps the connection directly into `MeshQuicPeerClient`.
    pub async fn accept_verified_hub(
        &self,
        allowed_hub_pubkey_hex: &str,
    ) -> Result<(MeshQuicPeerClient, MeshJoinTicket, SocketAddr), String> {
        // Loop past failed pre-TLS handshakes (wrong-pin probes or internet UDP scanners) so a
        // rejected TLS attempt can never poison the accept queue for the next authorized Hub dial.
        let conn = loop {
            // A timed probe changes only future handshakes, never an active stream.
            // Waiting here creates no additional traffic or background worker.
            let probe_at = {
                let mut window = self.receive_window.lock().unwrap_or_else(|p| p.into_inner());
                let next = window.after_probe_time(Instant::now());
                if *window != next {
                    self.apply_receive_window(next)?;
                    *window = next;
                }
                window.probe_at()
            };
            let incoming = if let Some(at) = probe_at {
                tokio::select! {
                    _ = tokio::time::sleep_until(at.into()) => continue,
                    incoming = self.endpoint.accept() => incoming,
                }
            } else {
                self.endpoint.accept().await
            };
            let Some(incoming) = incoming else {
                return Err("ReversePeerListener endpoint closed.".to_string());
            };
            match tokio::time::timeout(Duration::from_secs(12), incoming).await {
                Ok(Ok(c)) => break c,
                Ok(Err(_)) | Err(_) => continue,
            }
        };
        let remote_addr = conn.remote_address();

        let (mut send, mut recv) =
            match tokio::time::timeout(Duration::from_secs(10), conn.accept_bi()).await {
                Ok(Ok(streams)) => streams,
                Ok(Err(e)) => {
                    conn.close(0u32.into(), b"hello_stream_err");
                    return Err(format!(
                        "Failed accepting HubReverseHello stream from {remote_addr}: {e}"
                    ));
                }
                Err(_) => {
                    conn.close(0u32.into(), b"hello_timeout");
                    return Err(format!(
                        "Timed out awaiting HubReverseHello stream from {remote_addr}."
                    ));
                }
            };

        let header: MeshStreamHeader =
            match tokio::time::timeout(Duration::from_secs(10), read_frame(&mut recv)).await {
                Ok(Ok(h)) => h,
                Ok(Err(e)) => {
                    conn.close(0u32.into(), b"hello_decode_err");
                    return Err(format!("Invalid HubReverseHello frame from {remote_addr}: {e}"));
                }
                Err(_) => {
                    conn.close(0u32.into(), b"hello_read_timeout");
                    return Err(format!(
                        "Timed out reading HubReverseHello frame from {remote_addr}."
                    ));
                }
            };

        let (hub_node_id, hub_pubkey_hex, issued_at_epoch_s, signature_hex, join_ticket) =
            match header {
                MeshStreamHeader::HubReverseHello {
                    hub_node_id,
                    hub_pubkey_hex,
                    issued_at_epoch_s,
                    signature_hex,
                    join_ticket,
                } => (
                    hub_node_id,
                    hub_pubkey_hex,
                    issued_at_epoch_s,
                    signature_hex,
                    join_ticket,
                ),
                _ => {
                    let msg = "AUTH_REJECTED: expected signed HubReverseHello as first stream."
                        .to_string();
                    let _ = write_frame(
                        &mut send,
                        &MeshStreamReply::HubReverseHelloAck {
                            ok: false,
                            message: msg.clone(),
                        },
                    )
                    .await;
                    let _ = send.finish();
                    let _ = tokio::time::timeout(Duration::from_millis(150), send.stopped()).await;
                    conn.close(0u32.into(), b"unexpected_header");
                    return Err(msg);
                }
            };

        let verified_ticket = match verify_hub_reverse_hello(
            &hub_node_id,
            &hub_pubkey_hex,
            issued_at_epoch_s,
            &signature_hex,
            &join_ticket,
            allowed_hub_pubkey_hex,
            now_epoch_s(),
        ) {
            Ok(tkt) => tkt,
            Err(err) => {
                let _ = write_frame(
                    &mut send,
                    &MeshStreamReply::HubReverseHelloAck {
                        ok: false,
                        message: err.clone(),
                    },
                )
                .await;
                let _ = send.finish();
                let _ = tokio::time::timeout(Duration::from_millis(150), send.stopped()).await;
                conn.close(0u32.into(), b"reverse_hello_rejected");
                return Err(err);
            }
        };

        write_frame(
            &mut send,
            &MeshStreamReply::HubReverseHelloAck {
                ok: true,
                message: "accepted".to_string(),
            },
        )
        .await?;
        let _ = send.finish();

        let client = MeshQuicPeerClient::from_accepted_hub(
            conn,
            self.endpoint.clone(),
            join_ticket,
            verified_ticket.payload.hub_pubkey_hex.clone(),
        );
        Ok((client, verified_ticket, remote_addr))
    }

    /// Inspect only a local transport failure from the previously authenticated
    /// session. Remote application close messages must not trigger adaptation.
    pub fn adapt_after_disconnect(&self, session: &quinn::Connection) -> Result<bool, String> {
        if matches!(session.close_reason(), Some(quinn::ConnectionError::TransportError(err))
            if self.limit_fragmented_streams(&err.reason)?) {
            return Ok(true);
        }
        self.observe_receive_delivery(false)?;
        Ok(false)
    }

    pub(crate) fn limit_fragmented_streams(&self, reason: &str) -> Result<bool, String> {
        if reason != "too many gaps in stream buffer" {
            return Ok(false);
        }
        let mut window = self.receive_window.lock().unwrap_or_else(|p| p.into_inner());
        let next = window.after_gap(Instant::now());
        self.apply_receive_window(next)?;
        *window = next;
        Ok(true)
    }

    /// Explicit operator override. Automatic recovery never clears this setting.
    pub fn use_bounded_receive_window(&self) -> Result<(), String> {
        let mut window = self.receive_window.lock().unwrap_or_else(|p| p.into_inner());
        self.apply_receive_window(ReverseReceiveWindow::OperatorBounded)?;
        *window = ReverseReceiveWindow::OperatorBounded;
        Ok(())
    }

    /// Report existing authenticated application acknowledgements, without extra
    /// probes. A timeout or unexpected reply interrupts the healthy interval.
    /// Restoration affects only later handshakes, leaving current streams intact.
    pub fn observe_receive_delivery(&self, healthy: bool) -> Result<bool, String> {
        let mut window = self.receive_window.lock().unwrap_or_else(|p| p.into_inner());
        let next = window.after_delivery(Instant::now(), healthy);
        let restored = next == ReverseReceiveWindow::Normal && *window != next;
        if restored {
            self.apply_receive_window(next)?;
        }
        *window = next;
        Ok(restored)
    }

    fn apply_receive_window(&self, window: ReverseReceiveWindow) -> Result<(), String> {
        // Quinn rejects a stream after 1024 disjoint receive chunks. Bound
        // outstanding data to less than that many full MTU-sized packets on
        // subsequent handshakes. Smaller fragments can still exhaust the limit.
        // Keep the listener, TLS pin, congestion control and other streams intact.
        let mut transport = configure_quic_transport(true)?;
        if window != ReverseReceiveWindow::Normal {
            transport.stream_receive_window(quinn::VarInt::from_u32(1024 * 1024));
        }
        let mut config = self.server_config.clone();
        config.transport_config(Arc::new(transport));
        self.endpoint.set_server_config(Some(config));
        Ok(())
    }

    pub fn close(&self) {
        self.endpoint.close(0u32.into(), b"peer_listener_shutdown");
    }
}

impl MeshQuicPeerClient {
    pub async fn connect_with_ticket(ticket: &MeshJoinTicket) -> Result<Self, String> {
        Self::connect_with_ticket_opts(ticket, None, Duration::from_secs(5)).await
    }

    pub async fn connect_with_ticket_opts(
        ticket: &MeshJoinTicket,
        bind_override: Option<SocketAddr>,
        connect_timeout: Duration,
    ) -> Result<Self, String> {
        let addr: SocketAddr = ticket
            .payload
            .hub_quic_addr
            .parse()
            .map_err(|e| format!("Invalid hub_quic_addr '{}': {e}", ticket.payload.hub_quic_addr))?;
        Self::connect_with_ticket_to_addr(ticket, addr, bind_override, connect_timeout).await
    }

    /// Connects to `addr` using the pinned Ed25519 identity and TLS 1.3 SHA-256 certificate from
    /// `ticket` (preserving the original signed ticket token so verified LAN-beacon DHCP IP
    /// updates reconnect seamlessly without re-issuing tickets).
    pub async fn connect_with_ticket_to_addr(
        ticket: &MeshJoinTicket,
        addr: SocketAddr,
        bind_override: Option<SocketAddr>,
        connect_timeout: Duration,
    ) -> Result<Self, String> {
        ensure_ring_provider();

        let verifier = Arc::new(PinnedSha256CertVerifier::new(
            &ticket.payload.hub_cert_sha256_hex,
        )?);
        let mut tls_cfg = rustls::ClientConfig::builder_with_provider(Arc::new(
            ring_crypto_provider(),
        ))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("rustls client protocol error: {e}"))?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
        tls_cfg.alpn_protocols = vec![RUSTMESH_ALPN.to_vec()];

        let quic_crypto = quinn::crypto::rustls::QuicClientConfig::try_from(tls_cfg)
            .map_err(|e| format!("quinn client crypto error: {e}"))?;
        let mut client_cfg = ClientConfig::new(Arc::new(quic_crypto));
        client_cfg.transport_config(Arc::new(configure_quic_transport(
            is_wan_or_tailscale_addr(addr),
        )?));

        let bind_addr = bind_override.unwrap_or_else(|| select_client_bind_addr(addr));
        let mut endpoint = bind_tuned_quic_client(bind_addr)
            .map_err(|e| format!("QUIC client bind error on {bind_addr}: {e}"))?;
        endpoint.set_default_client_config(client_cfg);

        let connecting = endpoint
            .connect(addr, "rustmesh.local")
            .map_err(|e| format!("QUIC connect error: {e}"))?;
        let connection = tokio::time::timeout(connect_timeout, connecting)
            .await
            .map_err(|_| format!("Timed out connecting to RustMesh hub at {addr}"))?
            .map_err(|e| format!("QUIC TLS handshake failed: {e}"))?;

        Ok(Self {
            connection,
            endpoint,
            owns_endpoint: true,
            verified_ticket_token: ticket.encode().ok(),
            pinned_hub_pubkey_hex: ticket.payload.hub_pubkey_hex.clone(),
        })
    }

    pub(crate) fn from_accepted_hub(
        connection: quinn::Connection,
        endpoint: Endpoint,
        verified_ticket_token: String,
        pinned_hub_pubkey_hex: String,
    ) -> Self {
        Self {
            connection,
            endpoint,
            owns_endpoint: false,
            verified_ticket_token: Some(verified_ticket_token),
            pinned_hub_pubkey_hex,
        }
    }

    /// Redeems a short 6-digit one-time pair code directly over TLS 1.3 QUIC 11436 using
    /// the Hub's SHA-256 certificate pin prefix (`>= 16` hex chars), then verifies the
    /// Ed25519 signature and certificate pin on every returned `rustmesh1:` join ticket.
    pub async fn redeem_pair_code_over_quic(
        addr: SocketAddr,
        cert_pin_hex: &str,
        code: &str,
        timeout: Duration,
    ) -> Result<RedeemedPairTicket, String> {
        ensure_ring_provider();
        let pin_clean = cert_pin_hex.trim().to_ascii_lowercase();
        let verifier = Arc::new(PinnedPrefixSha256CertVerifier::new(&pin_clean)?);
        let mut tls_cfg = rustls::ClientConfig::builder_with_provider(Arc::new(
            ring_crypto_provider(),
        ))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("rustls client protocol error: {e}"))?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
        tls_cfg.alpn_protocols = vec![RUSTMESH_ALPN.to_vec()];

        let quic_crypto = quinn::crypto::rustls::QuicClientConfig::try_from(tls_cfg)
            .map_err(|e| format!("quinn client crypto error: {e}"))?;
        let mut client_cfg = ClientConfig::new(Arc::new(quic_crypto));
        client_cfg.transport_config(Arc::new(configure_quic_transport(
            is_wan_or_tailscale_addr(addr),
        )?));

        let bind_addr = select_client_bind_addr(addr);
        let mut endpoint = bind_tuned_quic_client(bind_addr)
            .map_err(|e| format!("QUIC client bind error on {bind_addr}: {e}"))?;
        endpoint.set_default_client_config(client_cfg);

        let connecting = endpoint
            .connect(addr, "rustmesh.local")
            .map_err(|e| format!("QUIC connect error: {e}"))?;
        let conn = tokio::time::timeout(timeout, connecting)
            .await
            .map_err(|_| format!("Timed out connecting to RustMesh Hub at {addr} for pair code"))?
            .map_err(|e| format!("QUIC TLS handshake failed (verify --pin matches Hub): {e}"))?;

        let (mut send, mut recv) = conn
            .open_bi()
            .await
            .map_err(|e| format!("Failed opening QUIC pair-code stream: {e}"))?;
        write_frame(
            &mut send,
            &MeshStreamHeader::RedeemPairCode {
                code: code.trim().to_string(),
            },
        )
        .await?;
        let _ = send.finish();

        let reply: MeshStreamReply = tokio::time::timeout(timeout, read_frame(&mut recv))
            .await
            .map_err(|_| "Timed out waiting for Hub pair-code response.".to_string())??;
        conn.close(0u32.into(), b"pair_redeemed");

        match reply {
            MeshStreamReply::PairCodeRedeemed {
                ok: true,
                ticket_file,
                max_vram_pct,
                start_rpc,
                auto_openai,
                install_autostart,
                ..
            } => {
                let now = now_epoch_s();
                let mut verified = Vec::new();
                for line in ticket_file.lines() {
                    let trimmed = line.trim();
                    if trimmed.starts_with("rustmesh1:") {
                        let tkt = MeshJoinTicket::decode_and_verify(trimmed, now)?;
                        if !tkt
                            .payload
                            .hub_cert_sha256_hex
                            .to_ascii_lowercase()
                            .starts_with(&pin_clean)
                        {
                            return Err(
                                "Redeemed ticket hub_cert_sha256_hex does not match pinned TLS certificate."
                                    .to_string(),
                            );
                        }
                        verified.push(tkt);
                    }
                }
                let primary = verified
                    .first()
                    .cloned()
                    .ok_or_else(|| "Hub returned empty join ticket bundle.".to_string())?;
                Ok(RedeemedPairTicket {
                    ticket_file,
                    primary_ticket: primary,
                    all_tickets: verified,
                    max_vram_pct,
                    start_rpc,
                    auto_openai,
                    install_autostart,
                })
            }
            MeshStreamReply::PairCodeRedeemed {
                ok: false, message, ..
            } => Err(format!("Pair code rejected: {message}")),
            MeshStreamReply::Error { message } => Err(format!("Hub error: {message}")),
            other => Err(format!("Unexpected pair-code reply: {other:?}")),
        }
    }

    /// Happy-Eyeballs parallel multi-route + multi-NIC QUIC dialer:
    /// races EVERY candidate ticket (and for link-local `169.254.x.x` targets, every local
    /// link-local NIC + wildcard bind) concurrently and returns the fastest verified TLS 1.3
    /// winner immediately, eliminating 30–60s sequential dead-route stalls.
    pub async fn connect_fastest_ticket(
        tickets: &[MeshJoinTicket],
        per_route_timeout: Duration,
    ) -> Result<(Self, String), String> {
        Self::connect_fastest_ticket_with_extra_addrs(tickets, &[], per_route_timeout).await
    }

    /// Same as `connect_fastest_ticket`, plus races any cryptographically-pinned LAN beacon
    /// `extra_addrs` (matching exact `hub_node_id` + `hub_cert_sha256_hex`) so nodes automatically
    /// survive Hub router DHCP IP changes without manual ticket re-stamping.
    pub async fn connect_fastest_ticket_with_extra_addrs(
        tickets: &[MeshJoinTicket],
        extra_addrs: &[SocketAddr],
        per_route_timeout: Duration,
    ) -> Result<(Self, String), String> {
        if tickets.is_empty() {
            return Err("No candidate hub tickets provided.".to_string());
        }
        let discovered_local_ips = discover_local_bind_ipv4s();
        let local_link_locals: Vec<Ipv4Addr> = discovered_local_ips
            .iter()
            .copied()
            .filter(|ip| ip.is_link_local())
            .collect();
        let local_tailscales: Vec<Ipv4Addr> = discovered_local_ips
            .iter()
            .copied()
            .filter(|ip| is_tailscale_cgnat_ip(*ip))
            .collect();

        let mut join_set: tokio::task::JoinSet<Result<(MeshQuicPeerClient, String), String>> =
            tokio::task::JoinSet::new();

        if let Some(primary_ticket) = tickets.first() {
            for &extra in extra_addrs {
                let t_clone = primary_ticket.clone();
                let a_clone = extra.to_string();
                join_set.spawn(async move {
                    let c = MeshQuicPeerClient::connect_with_ticket_to_addr(
                        &t_clone,
                        extra,
                        None,
                        per_route_timeout,
                    )
                    .await?;
                    Ok((c, a_clone))
                });
            }
        }

        // Tiered Happy-Eyeballs head-start: Direct Ethernet (169.254.x.x) & LAN beacons start at 0ms,
        // private LAN (192.168.x.x / 10.x / 172.16-31.x) at 35ms, and Tailscale/WAN at 220ms
        // so same-home devices NEVER accidentally latch onto a 50-65ms DERP relay when local Wi-Fi is 3ms!
        let has_local_lan_candidate = !extra_addrs.is_empty()
            || tickets.iter().any(|t| {
                t.payload
                    .hub_quic_addr
                    .parse::<SocketAddr>()
                    .ok()
                    .and_then(|sa| match sa {
                        SocketAddr::V4(v4) => Some(*v4.ip()),
                        SocketAddr::V6(_) => None,
                    })
                    .is_some_and(|ip| ip.is_link_local() || ip.is_private() || ip.is_loopback())
            });
        let route_stagger = |parsed: Option<Ipv4Addr>| -> Duration {
            if !has_local_lan_candidate {
                return Duration::ZERO;
            }
            match parsed {
                Some(ip) if ip.is_loopback() || ip.is_link_local() => Duration::ZERO,
                Some(ip) if ip.is_private() => Duration::from_millis(35),
                Some(ip) if is_tailscale_cgnat_ip(ip) => Duration::from_millis(220),
                _ => Duration::from_millis(220),
            }
        };

        for ticket in tickets {
            let addr_str = ticket.payload.hub_quic_addr.clone();
            let parsed_v4 = addr_str.parse::<SocketAddr>().ok().and_then(|sa| match sa {
                SocketAddr::V4(v4) => Some(*v4.ip()),
                SocketAddr::V6(_) => None,
            });
            let stagger = route_stagger(parsed_v4);
            if parsed_v4.is_some_and(|ip| ip.is_link_local()) && !local_link_locals.is_empty() {
                for ll_ip in &local_link_locals {
                    let t_clone = ticket.clone();
                    let a_clone = addr_str.clone();
                    let bind = SocketAddr::V4(SocketAddrV4::new(*ll_ip, 0));
                    join_set.spawn(async move {
                        let c = MeshQuicPeerClient::connect_with_ticket_opts(
                            &t_clone,
                            Some(bind),
                            per_route_timeout,
                        )
                        .await?;
                        Ok((c, a_clone))
                    });
                }
            }
            if parsed_v4.is_some_and(is_tailscale_cgnat_ip) && !local_tailscales.is_empty() {
                for ts_ip in &local_tailscales {
                    let t_clone = ticket.clone();
                    let a_clone = addr_str.clone();
                    let bind = SocketAddr::V4(SocketAddrV4::new(*ts_ip, 0));
                    join_set.spawn(async move {
                        if !stagger.is_zero() {
                            tokio::time::sleep(stagger).await;
                        }
                        let c = MeshQuicPeerClient::connect_with_ticket_opts(
                            &t_clone,
                            Some(bind),
                            per_route_timeout,
                        )
                        .await?;
                        Ok((c, a_clone))
                    });
                }
            }
            let t_clone = ticket.clone();
            let a_clone = addr_str.clone();
            let wildcard_bind = if addr_str.parse::<SocketAddr>().is_ok_and(|s| s.is_ipv6()) {
                SocketAddr::from(([0u16; 8], 0))
            } else {
                SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
            };
            join_set.spawn(async move {
                if !stagger.is_zero() {
                    tokio::time::sleep(stagger).await;
                }
                let c = MeshQuicPeerClient::connect_with_ticket_opts(
                    &t_clone,
                    Some(wildcard_bind),
                    per_route_timeout,
                )
                .await?;
                Ok((c, a_clone))
            });
        }

        let mut errors = Vec::new();
        while let Some(joined) = join_set.join_next().await {
            match joined {
                Ok(Ok(winner)) => {
                    join_set.abort_all();
                    return Ok(winner);
                }
                Ok(Err(e)) => errors.push(e),
                Err(e) => errors.push(format!("dial task panicked: {e}")),
            }
        }
        Err(format!(
            "All {} hub route attempt(s) failed: {}",
            errors.len(),
            errors.into_iter().take(3).collect::<Vec<_>>().join(" | ")
        ))
    }

    pub async fn measure_rtt_ms(&self) -> Result<f64, String> {
        let t0 = Instant::now();
        let (mut send, mut recv) = self
            .connection
            .open_bi()
            .await
            .map_err(|e| format!("open_bi failed: {e}"))?;
        let nonce = now_epoch_s();
        write_frame(&mut send, &MeshStreamHeader::LinkProbePing { nonce }).await?;
        let _ = send.finish();
        let reply: MeshStreamReply = read_frame(&mut recv).await?;
        match reply {
            MeshStreamReply::LinkProbePong { nonce: r, .. } if r == nonce => {
                Ok((t0.elapsed().as_secs_f64() * 1_000.0 * 100.0).round() / 100.0)
            }
            other => Err(format!("Unexpected ping reply: {other:?}")),
        }
    }

    pub async fn register_node(
        &self,
        node: EnrolledMeshNode,
        local_rpc_port: Option<u16>,
    ) -> Result<MeshStreamReply, String> {
        self.register_node_full(node, local_rpc_port, None, 0, 0, 0).await
    }

    pub async fn register_node_full(
        &self,
        node: EnrolledMeshNode,
        local_rpc_port: Option<u16>,
        local_openai_port: Option<u16>,
        gpu_temp_c: u32,
        gpu_power_w: u32,
        gpu_util_pct: u32,
    ) -> Result<MeshStreamReply, String> {
        self.register_node_extended(
            node,
            local_rpc_port,
            local_openai_port,
            gpu_temp_c,
            gpu_power_w,
            gpu_util_pct,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn register_node_extended(
        &self,
        node: EnrolledMeshNode,
        local_rpc_port: Option<u16>,
        local_openai_port: Option<u16>,
        gpu_temp_c: u32,
        gpu_power_w: u32,
        gpu_util_pct: u32,
        pcie_gen_cur: u32,
        pcie_gen_max: u32,
        pcie_width_cur: u32,
        pcie_width_max: u32,
        gpu_power_limit_w: u32,
        gpu_power_max_w: u32,
    ) -> Result<MeshStreamReply, String> {
        self.register_node_with_gpus(
            node,
            local_rpc_port,
            local_openai_port,
            gpu_temp_c,
            gpu_power_w,
            gpu_util_pct,
            pcie_gen_cur,
            pcie_gen_max,
            pcie_width_cur,
            pcie_width_max,
            gpu_power_limit_w,
            gpu_power_max_w,
            Vec::new(),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn register_node_with_gpus(
        &self,
        node: EnrolledMeshNode,
        local_rpc_port: Option<u16>,
        local_openai_port: Option<u16>,
        gpu_temp_c: u32,
        gpu_power_w: u32,
        gpu_util_pct: u32,
        pcie_gen_cur: u32,
        pcie_gen_max: u32,
        pcie_width_cur: u32,
        pcie_width_max: u32,
        gpu_power_limit_w: u32,
        gpu_power_max_w: u32,
        gpus: Vec<GpuDeviceTelemetry>,
    ) -> Result<MeshStreamReply, String> {
        let (mut send, mut recv) = self
            .connection
            .open_bi()
            .await
            .map_err(|e| format!("open_bi failed: {e}"))?;
        // Preempt bulk RPC tensor streams and GGUF shard pulls so heartbeats never starve under load.
        let _ = send.set_priority(1);
        write_frame(
            &mut send,
            &MeshStreamHeader::RegisterNode {
                node: Box::new(node),
                local_rpc_port,
                local_openai_port,
                gpu_temp_c,
                gpu_power_w,
                gpu_util_pct,
                join_ticket: self.verified_ticket_token.clone(),
                pcie_gen_cur,
                pcie_gen_max,
                pcie_width_cur,
                pcie_width_max,
                gpu_power_limit_w,
                gpu_power_max_w,
                gpus,
            },
        )
        .await?;
        let _ = send.finish();
        read_frame(&mut recv).await
    }

    pub async fn send_heartbeat(
        &self,
        node_id: &str,
        usable_vram_mib: u64,
        warm_models: Vec<String>,
        local_rpc_port: Option<u16>,
    ) -> Result<MeshStreamReply, String> {
        self.send_heartbeat_full(node_id, usable_vram_mib, warm_models, local_rpc_port, None, 0, 0, 0, 0, None)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn send_heartbeat_full(
        &self,
        node_id: &str,
        usable_vram_mib: u64,
        warm_models: Vec<String>,
        local_rpc_port: Option<u16>,
        local_openai_port: Option<u16>,
        gpu_temp_c: u32,
        gpu_power_w: u32,
        gpu_util_pct: u32,
        active_requests: u32,
        llama_cpp_build: Option<u64>,
    ) -> Result<MeshStreamReply, String> {
        self.send_heartbeat_with_shards(
            node_id,
            usable_vram_mib,
            warm_models,
            local_rpc_port,
            local_openai_port,
            gpu_temp_c,
            gpu_power_w,
            gpu_util_pct,
            active_requests,
            llama_cpp_build,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn send_heartbeat_with_shards(
        &self,
        node_id: &str,
        usable_vram_mib: u64,
        warm_models: Vec<String>,
        local_rpc_port: Option<u16>,
        local_openai_port: Option<u16>,
        gpu_temp_c: u32,
        gpu_power_w: u32,
        gpu_util_pct: u32,
        active_requests: u32,
        llama_cpp_build: Option<u64>,
        cached_gguf_shards: Option<Vec<String>>,
    ) -> Result<MeshStreamReply, String> {
        self.send_heartbeat_with_gpus(
            node_id,
            usable_vram_mib,
            warm_models,
            local_rpc_port,
            local_openai_port,
            gpu_temp_c,
            gpu_power_w,
            gpu_util_pct,
            active_requests,
            llama_cpp_build,
            cached_gguf_shards,
            Vec::new(),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn send_heartbeat_with_gpus(
        &self,
        node_id: &str,
        usable_vram_mib: u64,
        warm_models: Vec<String>,
        local_rpc_port: Option<u16>,
        local_openai_port: Option<u16>,
        gpu_temp_c: u32,
        gpu_power_w: u32,
        gpu_util_pct: u32,
        active_requests: u32,
        llama_cpp_build: Option<u64>,
        cached_gguf_shards: Option<Vec<String>>,
        gpus: Vec<GpuDeviceTelemetry>,
    ) -> Result<MeshStreamReply, String> {
        let (mut send, mut recv) = self
            .connection
            .open_bi()
            .await
            .map_err(|e| format!("open_bi failed: {e}"))?;
        // Preempt bulk RPC tensor streams and GGUF shard pulls so heartbeats never starve under load.
        let _ = send.set_priority(1);
        write_frame(
            &mut send,
            &MeshStreamHeader::Heartbeat {
                node_id: node_id.to_string(),
                usable_vram_mib,
                warm_models,
                local_rpc_port,
                local_openai_port,
                gpu_temp_c,
                gpu_power_w,
                gpu_util_pct,
                active_requests,
                llama_cpp_build,
                cached_gguf_shards,
                gpus,
            },
        )
        .await?;
        let _ = send.finish();
        read_frame(&mut recv).await
    }

}

mod responder_and_shards;

#[cfg(test)]
mod receive_window_tests {
    use super::*;

    #[test]
    fn automatic_window_recovers_after_healthy_application_delivery() {
        let now = Instant::now();
        let bounded = ReverseReceiveWindow::Normal.after_gap(now);
        let healthy = bounded.after_delivery(now, true);
        assert_ne!(healthy, ReverseReceiveWindow::Normal);
        assert_eq!(
            healthy.after_delivery(now + RECEIVE_WINDOW_HEALTHY_PERIOD, true),
            ReverseReceiveWindow::Normal,
        );
    }

    #[test]
    fn failed_delivery_interrupts_the_healthy_interval() {
        let now = Instant::now();
        let bounded = ReverseReceiveWindow::Normal.after_gap(now);
        let interrupted = bounded
            .after_delivery(now, true)
            .after_delivery(now + RECEIVE_WINDOW_HEALTHY_PERIOD, false);
        assert_ne!(
            interrupted.after_delivery(now + RECEIVE_WINDOW_HEALTHY_PERIOD, true),
            ReverseReceiveWindow::Normal,
        );
    }

    #[test]
    fn timed_handshake_probe_waits_and_repeated_gaps_restart_it() {
        let now = Instant::now();
        let bounded = ReverseReceiveWindow::Normal.after_gap(now);
        assert_eq!(bounded.after_probe_time(now), bounded);
        assert_eq!(
            bounded.after_probe_time(now + RECEIVE_WINDOW_PROBE_DELAY),
            ReverseReceiveWindow::Normal,
        );
        let repeated = bounded.after_gap(now + RECEIVE_WINDOW_PROBE_DELAY);
        assert_eq!(
            repeated.after_probe_time(now + RECEIVE_WINDOW_PROBE_DELAY),
            repeated,
        );
    }

    #[test]
    fn explicit_operator_window_never_automatically_recovers() {
        let now = Instant::now();
        let bounded = ReverseReceiveWindow::OperatorBounded.after_gap(now);
        assert_eq!(bounded.probe_at(), None);
        assert_eq!(
            bounded
                .after_delivery(now, true)
                .after_delivery(now + RECEIVE_WINDOW_HEALTHY_PERIOD, true)
                .after_probe_time(now + RECEIVE_WINDOW_PROBE_DELAY),
            ReverseReceiveWindow::OperatorBounded,
        );
    }
}
