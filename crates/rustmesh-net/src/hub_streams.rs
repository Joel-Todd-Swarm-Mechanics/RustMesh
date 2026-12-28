//! Hub-side incoming peer QUIC bidirectional stream dispatcher.

use super::*;

/// Use Quinn's full send budget on a healthy connection. Under repeated loss,
/// avoid building up a large ordered suffix behind missing packets. The guard
/// follows BBR's live congestion window, so even a long-RTT path can grow while
/// loss persists. It never adjusts BBR itself or the peer's receive window.
pub(super) struct WanFlight {
    bytes: u64,
    anchor: u64,
    losses: u64,
    recovering: bool,
}

impl WanFlight {
    pub(super) fn new() -> Self {
        Self { bytes: quic_transport_profile(true).send_window_bytes, anchor: 0, losses: 0, recovering: false }
    }

    // Older Quinn receivers can abort a stream when they have more than
    // 1024 disjoint chunks. Leave room for short frames on a diagnosed path.
    // A clean connection never starts here.
    pub(super) fn recover(&mut self) -> u64 {
        self.bytes = u64::from(quic_transport_profile(true).initial_mtu) * 768;
        self.recovering = true;
        self.bytes
    }

    pub(super) fn observe(&mut self, sent: u64, losses: u64, cwnd: u64) -> u64 {
        let limit = quic_transport_profile(true).send_window_bytes;
        let headroom = cwnd.saturating_mul(4).clamp(512 * 1024, limit);
        if sent < self.anchor || losses < self.losses {
            self.bytes = limit;
            self.anchor = sent;
            self.recovering = false;
        } else if self.recovering {
            if losses > self.losses {
                self.anchor = sent;
                self.recover();
            } else if sent - self.anchor >= self.bytes * 4 {
                // Probe upwards on clean bulk traffic only. Heartbeats and
                // time spent idle are not evidence of a recovered path.
                self.bytes = (self.bytes * 2).min(limit);
                self.recovering = self.bytes < limit;
                self.anchor = sent;
            }
        } else if losses - self.losses >= 4 {
            // Isolated losses are already handled by QUIC. Only shorten the
            // pending queue for a burst, with room for several flights.
            self.bytes = headroom;
            self.anchor = sent;
        } else if self.bytes < limit {
            let transmitted = sent - self.anchor;
            if transmitted >= self.bytes {
                self.bytes = limit;
            } else {
                self.bytes = self.bytes.max(headroom);
            }
        }
        self.losses = losses;
        self.bytes
    }
}

pub(crate) async fn handle_hub_peer_connection(
    conn: quinn::Connection,
    registry: MeshHubRegistry,
    hub_node_id: String,
    hub_pubkey_hex: String,
) {
    let remote_sa = conn.remote_address();
    let remote_addr = remote_sa.to_string();
    let connection_route = classify_connection_route(remote_sa).to_string();
    // Keep WanFlight strictly on WAN/Tailscale links (>=15 ms RTT); LAN & home_lan Wi-Fi
    // achieve 586-841 Mbps with 8 MiB OS UDP buffers + native Quinn BBR without 5s window
    // oscillation fighting BBR pacing.
    let wan = (connection_route.contains("wan") || conn.rtt() >= Duration::from_millis(15))
        .then(|| Arc::new(Mutex::new(WanFlight::new())));
    loop {
        let (send, recv) = match conn.accept_bi().await {
            Ok(streams) => streams,
            Err(_) => break,
        };
        // Incoming control streams already arrive during transfers. No extra timers or probes.
        if let Some(state) = &wan {
            let stats = conn.stats();
            let mut flight = state.lock().unwrap_or_else(|p| p.into_inner());
            let previous = flight.bytes;
            let bytes = flight.observe(stats.udp_tx.bytes, stats.path.lost_packets, stats.path.cwnd);
            if bytes != previous {
                conn.set_send_window(bytes);
                drop(flight);
                if let Some(id) = registry.node_id_for_conn(conn.stable_id()) {
                    registry.with_current_peer(&id, &conn, |p| p.quic_send_window_bytes = Some(bytes));
                }
            }
        }
        let conn_s = conn.clone();
        let registry_s = registry.clone();
        let hub_node_id_s = hub_node_id.clone();
        let hub_pubkey_hex_s = hub_pubkey_hex.clone();
        let remote_addr_s = remote_addr.clone();
        let connection_route_s = connection_route.clone();
        let flight = wan.clone();
        tokio::spawn(async move {
            handle_hub_peer_stream(
                conn_s,
                send,
                recv,
                registry_s,
                hub_node_id_s,
                hub_pubkey_hex_s,
                remote_addr_s,
                connection_route_s,
                flight,
            )
            .await;
        });
    }
    // Clean up this connection's peer/connection registry entries on disconnect,
    // matching `stable_id()` so a newer reconnect from the same peer is never evicted.
    let dead_id = conn.stable_id();
    let fragmented = wan.is_some() && matches!(conn.close_reason(),
        Some(quinn::ConnectionError::ConnectionClosed(close))
            if close.error_code == quinn::TransportErrorCode::INTERNAL_ERROR
            && close.reason.as_ref() == b"too many gaps in stream buffer");
    // A simultaneous UI snapshot can already have pruned the closed peer.
    // Session authentication and the bound identity live until this point.
    if fragmented && registry.is_conn_authenticated(dead_id) {
        if let Some(id) = registry.node_id_for_conn(dead_id) {
            registry.fragmented_path(&id, conn.remote_address().ip(), true);
        }
    }
    registry.release_conn_tracking(dead_id);
    let removed = {
        let mut peers = registry.peers.lock().unwrap_or_else(|p| p.into_inner());
        let mut conns = registry.connections.lock().unwrap_or_else(|p| p.into_inner());
        let before = conns.len();
        conns.retain(|nid, c| {
            if c.stable_id() == dead_id {
                peers.remove(nid);
                return false;
            }
            true
        });
        conns.len() != before
    };
    if removed {
        registry.notify_changed();
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_hub_peer_stream(
    conn: quinn::Connection,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
    registry: MeshHubRegistry,
    hub_node_id: String,
    hub_pubkey_hex: String,
    remote_addr: String,
    connection_route: String,
    flight: Option<Arc<Mutex<WanFlight>>>,
) {
    let header: MeshStreamHeader =
        match tokio::time::timeout(Duration::from_secs(15), read_frame(&mut recv)).await {
            Ok(Ok(h)) => h,
            _ => return,
        };

    match header {
            MeshStreamHeader::RegisterNode {
                node,
                local_rpc_port,
                local_openai_port,
                gpu_temp_c,
                gpu_power_w,
                gpu_util_pct,
                join_ticket,
                pcie_gen_cur,
                pcie_gen_max,
                pcie_width_cur,
                pcie_width_max,
                gpu_power_limit_w,
                gpu_power_max_w,
                gpus,
            } => {
                let now = now_epoch_s();
                // Zero-trust mutual authentication by default across ALL routes (LAN, link-local,
                // Tailscale, and WAN) so unauthenticated devices on shared Wi-Fi / LANs can NEVER
                // enrol tunnels, intercept prompts, or replace active peer IDs. Operators may only
                // opt out explicitly in isolated lab tests via `RUSTMESH_ALLOW_UNVERIFIED_LAN_JOIN=1`
                // on private LAN routes (where `auth_verified` still stays `false` and blocked from tunnels).
                let allow_legacy_unverified_lan = std::env::var("RUSTMESH_ALLOW_UNVERIFIED_LAN_JOIN")
                    .as_deref()
                    == Ok("1")
                    && connection_route != "tailscale_encrypted_wan"
                    && connection_route != "wan_public";
                let auth_verified = match join_ticket.as_deref() {
                    Some(tkt_str) if !tkt_str.trim().is_empty() => {
                        match MeshJoinTicket::decode_and_verify(tkt_str, now) {
                            Ok(t)
                                if t.payload.hub_node_id == hub_node_id
                                    && t.payload.hub_pubkey_hex == hub_pubkey_hex =>
                            {
                                registry.mark_conn_authenticated(conn.stable_id());
                                true
                            }
                            Ok(_) => {
                                let _ = write_frame(
                                    &mut send,
                                    &MeshStreamReply::Error {
                                        message: "AUTH_REJECTED: join ticket was signed by a different hub.".to_string(),
                                    },
                                )
                                .await;
                                let _ = send.finish();
                                return;
                            }
                            Err(e) => {
                                let _ = write_frame(
                                    &mut send,
                                    &MeshStreamReply::Error {
                                        message: format!("AUTH_REJECTED: {e}"),
                                    },
                                )
                                .await;
                                let _ = send.finish();
                                return;
                            }
                        }
                    }
                    _ => {
                        if !allow_legacy_unverified_lan {
                            let _ = write_frame(
                                &mut send,
                                &MeshStreamReply::Error {
                                    message: "AUTH_REJECTED: peer must present a valid Hub-signed rustmesh1: join ticket.".to_string(),
                                },
                            )
                            .await;
                            let _ = send.finish();
                            return;
                        }
                        false
                    }
                };
                let mut node = *node;
                node.last_seen_epoch_s = now;
                node.encrypted_tunnel_ready = auth_verified;
                let node_id = node.node_id.clone();
                let Ok(is_first_reg_on_conn) =
                    registry.check_or_bind_conn_node_id(conn.stable_id(), &node_id)
                else {
                    let _ = write_frame(
                        &mut send,
                        &MeshStreamReply::Error {
                            message: "DUPLICATE_REGISTRATION_REJECTED: connection cannot register multiple distinct node_ids.".to_string(),
                        },
                    )
                    .await;
                    let _ = send.finish();
                    return;
                };
                // Consistent lock order with registry snapshots and teardown. The
                // listener has a peer/service identity, independent of QUIC sessions.
                let registered = (|| -> Result<_, String> {
                    let mut peers = registry.peers.lock().unwrap_or_else(|p| p.into_inner());
                    let mut conns = registry.connections.lock().unwrap_or_else(|p| p.into_inner());
                    let prior = peers.get(&node_id);
                    if !auth_verified && prior.is_some_and(|r| r.auth_verified) {
                        return Err("AUTH_REJECTED: unverified peer cannot replace an authenticated node_id.".into());
                    }
                    if conn.close_reason().is_some() || (!is_first_reg_on_conn
                        && conns.get(&node_id).is_none_or(|c| c.stable_id() != conn.stable_id()))
                    {
                        return Err("Peer registration was superseded".into());
                    }
                    let prior = prior.filter(|_| !is_first_reg_on_conn);
                    let listener = |port: Option<u16>, http| {
                        if auth_verified && port.is_some() {
                            spawn_hub_loopback_tunnel(http, registry.clone(), node_id.clone()).map(Some)
                        } else {
                            Ok(None)
                        }
                    };
                    let tunnel_endpoint = listener(local_rpc_port, false)?;
                    let openai_tunnel_base = listener(local_openai_port, true)?
                        .map(|addr| format!("http://{addr}/v1"));
                    let rpc_error = prior.filter(|p| p.remote_rpc_port == local_rpc_port)
                        .and_then(|p| p.last_rpc_tunnel_error.clone());
                    let http_error = prior.filter(|p| p.remote_openai_port == local_openai_port)
                        .and_then(|p| p.last_http_tunnel_error.clone());
                    let mut send_window = quic_transport_profile(true).send_window_bytes;
                    if let Some(state) = &flight {
                        let mut flight = state.lock().unwrap_or_else(|p| p.into_inner());
                        if is_first_reg_on_conn && auth_verified
                            && registry.fragmented_path(&node_id, conn.remote_address().ip(), false)
                        {
                            conn.set_send_window(flight.recover());
                        }
                        send_window = flight.bytes;
                    }
                    let mut record = ConnectedPeerRecord {
                        node,
                        remote_addr: remote_addr.clone(),
                        connection_route: connection_route.clone(),
                        auth_verified,
                        local_rpc_tunnel_endpoint: tunnel_endpoint.clone(),
                        local_openai_tunnel_base_url: openai_tunnel_base.clone(),
                        remote_rpc_port: local_rpc_port,
                        remote_openai_port: local_openai_port,
                        gpu_temp_c,
                        gpu_power_w,
                        gpu_util_pct,
                        pcie_gen_cur,
                        pcie_gen_max,
                        pcie_width_cur,
                        pcie_width_max,
                        gpu_power_limit_w,
                        gpu_power_max_w,
                        quic_cwnd_bytes: 0,
                        quic_send_window_bytes: Some(send_window),
                        quic_lost_packets: 0,
                        quic_non_probe_packets: None,
                        quic_flow_bytes_per_second: None,
                        packet_loss_ratio: None,
                        quic_rates: Default::default(),
                        quic_meter: prior.filter(|p| p.auth_verified == auth_verified && p.connection_route == connection_route)
                            .map(|p| p.quic_meter.clone()).unwrap_or_default(),
                        quic_congestion_events: 0,
                        quic_sent_bytes: 0,
                        quic_recv_bytes: 0,
                        rpc_compression: Default::default(),
                        active_requests: prior.map_or(0, |p| p.active_requests),
                        connected_at_epoch_s: prior.map_or(now, |p| p.connected_at_epoch_s),
                        last_heartbeat_epoch_s: now,
                        last_tunnel_error: rpc_error.clone().or_else(|| http_error.clone()),
                        last_rpc_tunnel_error: rpc_error,
                        last_http_tunnel_error: http_error,
                        system_inventory: prior.and_then(|p| p.system_inventory.clone()),
                        llama_cpp_build: prior.and_then(|p| p.llama_cpp_build),
                        gpus: if gpus.is_empty() {
                            prior.map(|p| p.gpus.clone()).unwrap_or_default()
                        } else {
                            gpus
                        },
                        heartbeat_age_s: 0,
                        stale: false,
                    };
                    record.observe_transport(&conn);
                    peers.insert(node_id.clone(), record);
                    let replaced = conns.insert(node_id.clone(), conn.clone());
                    Ok((tunnel_endpoint, openai_tunnel_base, replaced))
                })();
                let (tunnel_endpoint, openai_tunnel_base, replaced) = match registered {
                    Ok(route) => route,
                    Err(message) => {
                        let _ = write_frame(&mut send, &MeshStreamReply::Error { message }).await;
                        let _ = send.finish();
                        return;
                    }
                };
                if let Some(old) = replaced.filter(|c| c.stable_id() != conn.stable_id()) {
                    old.close(0u32.into(), b"peer_replaced");
                }
                registry.notify_changed();

                // Eagerly fetch full hardware/OS inventory on first registration so the console
                // never stalls on "Syncing..." waiting for the next background patrol cycle.
                if is_first_reg_on_conn && auth_verified {
                    let reg_inv = registry.clone();
                    let nid_inv = node_id.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                        let _ = reg_inv.query_peer_system_inventory(&nid_inv).await;
                    });
                }

                if is_first_reg_on_conn && auth_verified {
                    spawn_active_rpc_tunnel_probe(conn.clone(), registry.clone(), node_id.clone());
                }

                let _ = write_frame(
                    &mut send,
                    &MeshStreamReply::Registered {
                        hub_node_id: hub_node_id.clone(),
                        assigned_local_rpc_tunnel: tunnel_endpoint,
                        assigned_local_openai_tunnel: openai_tunnel_base,
                        accepted_at_epoch_s: now,
                    },
                )
                .await;
                let _ = send.finish();
            }
            MeshStreamHeader::Heartbeat {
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
                gpus,
            } => {
                // Give the heartbeat reply precedence over long model transfers.
                let _ = send.set_priority(1);
                let now = now_epoch_s();
                let ok = registry.with_current_peer(&node_id, &conn, |rec| {
                    rec.node.usable_vram_mib = usable_vram_mib;
                    rec.node.warm_models = warm_models;
                    rec.node.last_seen_epoch_s = now;
                    rec.last_heartbeat_epoch_s = now;
                    rec.heartbeat_age_s = 0;
                    rec.stale = false;
                    rec.gpu_temp_c = gpu_temp_c;
                    rec.gpu_power_w = gpu_power_w;
                    rec.gpu_util_pct = gpu_util_pct;
                    rec.active_requests = active_requests;
                    if !gpus.is_empty() {
                        rec.gpus = gpus;
                    }
                    if llama_cpp_build.is_some() {
                        rec.llama_cpp_build = llama_cpp_build;
                    }
                    if let Some(live_shards) = cached_gguf_shards {
                        if let Some(inv) = rec.system_inventory.as_mut() {
                            inv.cached_gguf_shards = live_shards;
                        }
                    }
                    // Zero-packet live smoothed RTT + Quinn QUIC transport counters refresh!
                    let live_rtt = (conn.rtt().as_secs_f64() * 1_000.0 * 100.0).round() / 100.0;
                    if live_rtt > 0.0 && live_rtt < 10_000.0 {
                        rec.node.rtt_ms = live_rtt;
                    }
                    rec.observe_transport(&conn);
                    if rec.auth_verified {
                        if rec.remote_rpc_port != local_rpc_port {
                            rec.remote_rpc_port = local_rpc_port;
                            rec.update_tunnel_error(false, local_rpc_port.is_none()
                                .then(|| "peer_rpc_unavailable".to_string()));
                        }
                        if rec.remote_openai_port != local_openai_port {
                            rec.remote_openai_port = local_openai_port;
                            rec.update_tunnel_error(true, None);
                        }
                        if local_rpc_port.is_some() && rec.local_rpc_tunnel_endpoint.is_none() {
                            rec.local_rpc_tunnel_endpoint = spawn_hub_loopback_tunnel(
                                false, registry.clone(), node_id.clone(),
                            ).ok();
                        }
                        if local_rpc_port.is_none() {
                            rec.local_rpc_tunnel_endpoint = None;
                        }
                        if local_openai_port.is_some() && rec.local_openai_tunnel_base_url.is_none() {
                            rec.local_openai_tunnel_base_url = spawn_hub_loopback_tunnel(
                                true, registry.clone(), node_id.clone(),
                            ).ok().map(|addr| format!("http://{addr}/v1"));
                        }
                        if local_openai_port.is_none() {
                            rec.local_openai_tunnel_base_url = None;
                        }
                    }
                }).is_some();
                if ok {
                    registry.notify_changed();
                }
                let _ = write_frame(
                    &mut send,
                    &MeshStreamReply::HeartbeatAck {
                        ok,
                        server_epoch_s: now,
                    },
                )
                .await;
                let _ = send.finish();
            }
            MeshStreamHeader::LinkProbePing { nonce } => {
                let _ = write_frame(
                    &mut send,
                    &MeshStreamReply::LinkProbePong {
                        nonce,
                        server_epoch_s: now_epoch_s(),
                    },
                )
                .await;
                let _ = send.finish();
            }
            MeshStreamHeader::ShardManifestRequest {
                file_name,
                join_ticket,
            } => {
                if !verify_shard_stream_access(
                    &conn,
                    &registry,
                    join_ticket.as_deref(),
                    &hub_node_id,
                    &hub_pubkey_hex,
                ) {
                    let _ = write_frame(
                        &mut send,
                        &MeshStreamReply::ShardManifestReply {
                            present: false,
                            size_bytes: 0,
                            blake3_hex: String::new(),
                        },
                    )
                    .await;
                    let _ = send.finish();
                    return;
                }
                let reg_clone = registry.clone();
                let reply = tokio::task::spawn_blocking(move || {
                    match resolve_safe_shard_path(&reg_clone, &file_name) {
                        Some(path) => match reg_clone.cached_file_blake3(&path) {
                            Ok(d) => MeshStreamReply::ShardManifestReply {
                                present: true,
                                size_bytes: d.size_bytes,
                                blake3_hex: d.blake3_hex,
                            },
                            Err(_) => MeshStreamReply::ShardManifestReply {
                                present: false,
                                size_bytes: 0,
                                blake3_hex: String::new(),
                            },
                        },
                        None => MeshStreamReply::ShardManifestReply {
                            present: false,
                            size_bytes: 0,
                            blake3_hex: String::new(),
                        },
                    }
                })
                .await
                .unwrap_or_else(|_| MeshStreamReply::ShardManifestReply {
                    present: false,
                    size_bytes: 0,
                    blake3_hex: String::new(),
                });
                let _ = write_frame(&mut send, &reply).await;
                let _ = send.finish();
            }
            MeshStreamHeader::StreamShardRange {
                file_name,
                offset,
                length,
                join_ticket,
            } => {
                if !verify_shard_stream_access(
                    &conn,
                    &registry,
                    join_ticket.as_deref(),
                    &hub_node_id,
                    &hub_pubkey_hex,
                ) {
                    let _ = write_frame(
                        &mut send,
                        &MeshStreamReply::ShardStreamReady {
                            ok: false,
                            bytes_to_follow: 0,
                            error: Some("AUTH_REQUIRED: valid Hub-signed join ticket required".to_string()),
                        },
                    )
                    .await;
                    let _ = send.finish();
                    return;
                }
                let reg_c = registry.clone();
                let fn_c = file_name.clone();
                let resolved_path = tokio::task::spawn_blocking(move || {
                    resolve_safe_shard_path(&reg_c, &fn_c)
                })
                .await
                .ok()
                .flatten();
                if let Some(path) = resolved_path {
                    if let Ok(mut file) = tokio::fs::File::open(&path).await {
                        let total_len = file.metadata().await.map(|m| m.len()).unwrap_or(0);
                        let start = offset.min(total_len);
                        let max_rem = total_len.saturating_sub(start);
                        let to_send = if length == 0 { max_rem } else { length.min(max_rem) };
                        if tokio::io::AsyncSeekExt::seek(&mut file, SeekFrom::Start(start))
                            .await
                            .is_ok()
                        {
                            let _ = write_frame(
                                &mut send,
                                &MeshStreamReply::ShardStreamReady {
                                    ok: true,
                                    bytes_to_follow: to_send,
                                    error: None,
                                },
                            )
                            .await;
                            let mut reader = tokio::io::BufReader::with_capacity(1024 * 1024, file);
                            let mut rem = to_send;
                            let mut buf = vec![0u8; 512 * 1024];
                            while rem > 0 {
                                let want = (rem as usize).min(buf.len());
                                match reader.read(&mut buf[..want]).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(n) => {
                                        if send.write_all(&buf[..n]).await.is_err() {
                                            break;
                                        }
                                        rem = rem.saturating_sub(n as u64);
                                    }
                                }
                            }
                            let _ = send.finish();
                            return;
                        }
                    }
                }
                let _ = write_frame(
                    &mut send,
                    &MeshStreamReply::ShardStreamReady {
                        ok: false,
                        bytes_to_follow: 0,
                        error: Some("shard_not_found".to_string()),
                    },
                )
                .await;
                let _ = send.finish();
            }
            MeshStreamHeader::RedeemPairCode { code } => {
                let remote_ip = conn.remote_address().ip().to_string();
                let reply = match registry.redeem_pair_code(&code, &remote_ip) {
                    Ok((ticket_file, max_vram_pct, start_rpc, auto_openai, install_autostart)) => {
                        MeshStreamReply::PairCodeRedeemed {
                            ok: true,
                            ticket_file,
                            max_vram_pct,
                            start_rpc,
                            auto_openai,
                            install_autostart,
                            message: "One-time pair code redeemed over cert-pinned QUIC.".to_string(),
                        }
                    }
                    Err(err) => MeshStreamReply::PairCodeRedeemed {
                        ok: false,
                        ticket_file: String::new(),
                        max_vram_pct: 88,
                        start_rpc: true,
                        auto_openai: true,
                        install_autostart: false,
                        message: err,
                    },
                };
                let _ = write_frame(&mut send, &reply).await;
                let _ = send.finish();
            }
            _ => {
                let _ = write_frame(
                    &mut send,
                    &MeshStreamReply::Error {
                        message: "unsupported_hub_stream_header".to_string(),
                    },
                )
                .await;
                let _ = send.finish();
            }
        }
}

fn verify_shard_stream_access(
    conn: &quinn::Connection,
    registry: &MeshHubRegistry,
    supplied_ticket: Option<&str>,
    hub_node_id: &str,
    hub_pubkey_hex: &str,
) -> bool {
    if registry.is_conn_authenticated(conn.stable_id()) {
        return true;
    }
    if let Some(tkt_str) = supplied_ticket.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(t) = MeshJoinTicket::decode_and_verify(tkt_str, now_epoch_s()) {
            if t.payload.hub_node_id == hub_node_id && t.payload.hub_pubkey_hex == hub_pubkey_hex {
                registry.mark_conn_authenticated(conn.stable_id());
                return true;
            }
        }
    }
    false
}


