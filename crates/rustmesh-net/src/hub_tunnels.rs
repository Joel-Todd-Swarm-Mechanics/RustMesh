//! Activity-aware zero-drop stream relay, shard-root sandbox guards, and durable Hub loopback tunnels.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use super::*;

pub(crate) const STREAM_INACTIVITY_TIMEOUT_MS: u64 = 180_000;
const STREAM_INACTIVITY_POLL_INTERVAL: Duration = Duration::from_secs(5);
const LOOPBACK_RECONNECT_WAIT_SECS: u64 = 12;
const LOOPBACK_RECONNECT_POLL_MS: u64 = 150;
const LOOPBACK_PEER_ABSENT_EXIT_SECS: u64 = 30;

pub(crate) fn now_activity_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    // Offset by 1ms so any recorded activity timestamp is strictly non-zero.
    (start.elapsed().as_millis() as u64).saturating_add(1)
}

pub(crate) async fn relay_stream_activity_aware<R, W>(
    reader: &mut R,
    writer: &mut W,
    last_activity_ms: Arc<AtomicU64>,
) where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    relay_metered(reader, writer, last_activity_ms, None).await
}

async fn relay_metered<R: AsyncReadExt + Unpin, W: AsyncWriteExt + Unpin>(
    reader: &mut R,
    writer: &mut W,
    last_activity_ms: Arc<AtomicU64>,
    counter: Option<&AtomicU64>,
) {
    // Allow large tensor transfers to fill 512 KiB chunks while read_buf only
    // touches bytes that actually arrive (zero extra work on tiny decode frames).
    let mut buf = Vec::with_capacity(512 * 1024);
    loop {
        buf.clear();
        match reader.read_buf(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                last_activity_ms.store(now_activity_ms(), Ordering::Relaxed);
                let mut pending = &buf[..n];
                while !pending.is_empty() {
                    let Ok(written) = writer.write(pending).await else { return };
                    if written == 0 { return; }
                    if let Some(bytes) = counter {
                        bytes.fetch_add(written as u64, Ordering::Relaxed);
                    }
                    pending = &pending[written..];
                    last_activity_ms.store(now_activity_ms(), Ordering::Relaxed);
                }
            }
        }
    }
}

#[allow(dead_code)]
pub(crate) async fn relay_stream_256k<R, W>(reader: &mut R, writer: &mut W)
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    let last_activity_ms = Arc::new(AtomicU64::new(now_activity_ms()));
    relay_stream_activity_aware(reader, writer, last_activity_ms).await;
}

pub(crate) async fn wait_until_idle<F>(
    fut: F,
    last_activity_ms: Arc<AtomicU64>,
    max_idle_ms: u64,
    poll_interval: Duration,
) where
    F: std::future::Future<Output = ()>,
{
    tokio::pin!(fut);
    let mut ticker = tokio::time::interval(poll_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Consume immediate first tick so we check after a full poll interval.
    ticker.tick().await;
    loop {
        tokio::select! {
            biased;
            _ = &mut fut => break,
            _ = ticker.tick() => {
                let last = last_activity_ms.load(Ordering::Relaxed);
                if now_activity_ms().saturating_sub(last) >= max_idle_ms {
                    break;
                }
            }
        }
    }
}

fn is_allowed_shard_extension(file_name: &str) -> bool {
    let low = file_name.to_ascii_lowercase();
    [
        ".gguf",
        ".strata",
        ".safetensors",
        ".bin",
        ".zip",
        ".tar.gz",
        ".tgz",
    ]
    .iter()
    .any(|ext| low.ends_with(ext))
}

fn verify_inside_shard_root(root: &Path, candidate: &Path) -> Option<PathBuf> {
    let canon_root = std::fs::canonicalize(root).ok()?;
    let canon_cand = std::fs::canonicalize(candidate).ok()?;
    if canon_cand.starts_with(&canon_root) && canon_cand.is_file() {
        Some(candidate.to_path_buf())
    } else {
        None
    }
}

fn find_file_recursive_bounded(
    root: &Path,
    dir: &Path,
    target_lower: &str,
    depth: usize,
) -> Option<PathBuf> {
    if depth == 0 {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        // Reject symlinks during shard discovery so model folders cannot escape their root.
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_file() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if name.eq_ignore_ascii_case(target_lower) {
                    if let Some(safe) = verify_inside_shard_root(root, &path) {
                        return Some(safe);
                    }
                }
            }
        } else if ft.is_dir() {
            if let Some(found) = find_file_recursive_bounded(root, &path, target_lower, depth - 1) {
                return Some(found);
            }
        }
    }
    None
}

pub(crate) fn resolve_safe_shard_path(registry: &MeshHubRegistry, file_name: &str) -> Option<PathBuf> {
    let trimmed = file_name.trim();
    if trimmed.is_empty()
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || !is_allowed_shard_extension(trimmed)
    {
        return None;
    }
    let dirs = registry.shard_dirs();
    for dir in &dirs {
        let cand = dir.join(trimmed);
        if let Ok(md) = std::fs::symlink_metadata(&cand) {
            if md.is_file() && !md.file_type().is_symlink() {
                if let Some(safe) = verify_inside_shard_root(dir, &cand) {
                    return Some(safe);
                }
            }
        }
    }
    let needle = trimmed.to_ascii_lowercase();
    for dir in &dirs {
        if let Some(found) = find_file_recursive_bounded(dir, dir, &needle, 5) {
            return Some(found);
        }
    }
    None
}

/// Traffic-aware, RTT-adaptive probe of a peer's loopback `rpc-server` over an authenticated QUIC
/// bi-stream on join and every 20 seconds while quarantined so dead/crashed remote `rpc-server`s
/// are quarantined and auto-recovered without interrupting active traffic or falsely timing out WAN peers.
pub(crate) fn spawn_active_rpc_tunnel_probe(
    conn: quinn::Connection,
    registry: MeshHubRegistry,
    node_id: String,
) {
    tokio::spawn(async move {
        // Brief initial grace so the peer finishes registering its responder & reading Registered.
        // We probe ONCE on join (unless real traffic is already flowing cleanly), and then ONLY
        // re-probe while quarantined (`last_rpc_tunnel_error` is Some) so we never open extra
        // probe sockets against a healthy single-client `rpc-server` actively streaming tensors.
        tokio::time::sleep(Duration::from_millis(250)).await;
        let mut previous_port = None;
        let init_stats = conn.stats();
        let mut prev_quic_bytes = init_stats
            .udp_tx
            .bytes
            .saturating_add(init_stats.udp_rx.bytes);
        let mut interval = tokio::time::interval(Duration::from_secs(20));
        loop {
            interval.tick().await;
            if conn.close_reason().is_some() {
                break;
            }
            let cur_stats = conn.stats();
            let cur_quic_bytes = cur_stats
                .udp_tx
                .bytes
                .saturating_add(cur_stats.udp_rx.bytes);
            let bytes_moved = cur_quic_bytes > prev_quic_bytes;
            prev_quic_bytes = cur_quic_bytes;

            let Some((target, quarantined, active_requests, recorded_rtt_ms)) =
                registry.with_current_peer(&node_id, &conn, |r| {
                    (r.remote_rpc_port, r.last_rpc_tunnel_error.is_some(), r.active_requests, r.node.rtt_ms)
                })
            else {
                break;
            };
            let Some(target_local_port) = target else {
                previous_port = None;
                continue;
            };
            let first_run = previous_port.replace(target_local_port) != Some(target_local_port);
            if active_requests > 0 || (!quarantined && (!first_run || bytes_moved)) {
                continue;
            }

            let conn_rtt_ms = conn.rtt().as_secs_f64() * 1_000.0;
            let peer_rtt_ms = {
                let rec = if recorded_rtt_ms.is_finite() && recorded_rtt_ms > 0.0 {
                    recorded_rtt_ms
                } else {
                    0.0
                };
                let live = if conn_rtt_ms.is_finite() && conn_rtt_ms > 0.0 {
                    conn_rtt_ms
                } else {
                    0.0
                };
                rec.max(live)
            };
            let probe_timeout =
                Duration::from_secs_f64((5.0 + peer_rtt_ms * 0.06).clamp(5.0, 20.0));
            let probe = tokio::time::timeout(probe_timeout, async {
                let (mut q_send, mut q_recv) = conn
                    .open_bi()
                    .await
                    .map_err(|e| format!("open_bi_failed:{e}"))?;
                write_frame(
                    &mut q_send,
                    &MeshStreamHeader::OpenRpcTunnel { target_local_port },
                )
                .await?;
                let reply: MeshStreamReply = read_frame(&mut q_recv).await?;
                let _ = q_send.finish();
                Ok::<MeshStreamReply, String>(reply)
            })
            .await;

            // Update byte baseline after our own probe so probe traffic is not counted as workload.
            let after_stats = conn.stats();
            prev_quic_bytes = after_stats
                .udp_tx
                .bytes
                .saturating_add(after_stats.udp_rx.bytes);

            let error = match probe {
                Ok(Ok(MeshStreamReply::TunnelReady { ok: true, .. })) => None,
                Ok(Ok(MeshStreamReply::TunnelReady { ok: false, error })) => {
                    Some(error.unwrap_or_else(|| "tunnel_refused".to_string()))
                }
                Ok(Ok(other)) => Some(format!("unexpected_probe_reply:{other:?}")),
                Ok(Err(e)) => Some(e),
                Err(_) => Some("rpc_probe_timeout".to_string()),
            };
            registry.record_tunnel_result(&node_id, &conn, false, target_local_port, error);
        }
    });
}

// Resolve both halves of a route together for each *new* TCP stream. Never replay
// bytes from an interrupted stateful RPC session on a replacement connection.
async fn resolve_live_peer_connection(
    registry: &MeshHubRegistry,
    node_id: &str,
    http: bool,
) -> Option<(quinn::Connection, u16)> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(LOOPBACK_RECONNECT_WAIT_SECS);
    loop {
        {
            let peers = registry.peers.lock().unwrap_or_else(|p| p.into_inner());
            let conns = registry.connections.lock().unwrap_or_else(|p| p.into_inner());
            if let (Some(peer), Some(conn)) = (peers.get(node_id), conns.get(node_id)) {
                if !peer.auth_verified {
                    return None;
                }
                if conn.close_reason().is_none() {
                    return Some((conn.clone(), peer.service_port(http)?));
                }
            }
        }
        if tokio::time::Instant::now() >= deadline {
            return None;
        }
        tokio::time::sleep(Duration::from_millis(LOOPBACK_RECONNECT_POLL_MS)).await;
    }
}

/// One loopback listener per enrolled peer and service. Call while holding the
/// peer registry lock so registration cannot race listener retirement.
pub(crate) fn spawn_hub_loopback_tunnel(
    is_openai_http: bool,
    registry: MeshHubRegistry,
    node_id: String,
) -> Result<String, String> {
    let key = (node_id.clone(), is_openai_http);
    let mut listeners = registry.loopbacks.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(addr) = listeners.get(&key) {
        return Ok(addr.to_string());
    }
    let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .and_then(|socket| {
            socket.set_nonblocking(true)?;
            TcpListener::from_std(socket)
        })
        .map_err(|e| format!("Failed to bind loopback tunnel listener: {e}"))?;
    let local_addr = listener.local_addr().map_err(|e| format!("Loopback address: {e}"))?;
    listeners.insert(key.clone(), local_addr);
    drop(listeners);

    tokio::spawn(async move {
        let mut absent_since = None;
        let mut liveness = tokio::time::interval(Duration::from_secs(2));
        liveness.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            let accept_res = tokio::select! {
                res = listener.accept() => res,
                _ = liveness.tick() => {
                    let peers = registry.peers.lock().unwrap_or_else(|p| p.into_inner());
                    if peers.get(&node_id).is_some_and(|r| {
                        r.auth_verified && r.service_port(is_openai_http).is_some()
                    }) {
                        absent_since = None;
                    } else if absent_since.get_or_insert_with(tokio::time::Instant::now).elapsed()
                        >= Duration::from_secs(LOOPBACK_PEER_ABSENT_EXIT_SECS)
                    {
                        registry.loopbacks.lock().unwrap_or_else(|p| p.into_inner()).remove(&key);
                        break;
                    }
                    continue;
                }
            };
            let (mut tcp, _) = match accept_res {
                Ok(pair) => pair,
                Err(_) => {
                    tokio::time::sleep(Duration::from_millis(LOOPBACK_RECONNECT_POLL_MS)).await;
                    continue;
                }
            };
            crate::tune_loopback_tcp_stream(&tcp);
            let reg_c = registry.clone();
            let nid_c = node_id.clone();
            tokio::spawn(async move {
                let Some((peer_conn, target_local_port)) =
                    resolve_live_peer_connection(&reg_c, &nid_c, is_openai_http).await
                else {
                    return;
                };
                let report = |error| {
                    reg_c.record_tunnel_result(
                        &nid_c, &peer_conn, is_openai_http, target_local_port, error,
                    );
                };
                let peer_rtt_ms = {
                    let recorded = {
                        let peers = reg_c.peers.lock().unwrap_or_else(|p| p.into_inner());
                        peers
                            .get(&nid_c)
                            .map(|r| r.node.rtt_ms)
                            .filter(|v| v.is_finite() && *v > 0.0)
                            .unwrap_or(0.0)
                    };
                    let live = peer_conn.rtt().as_secs_f64() * 1_000.0;
                    let live = if live.is_finite() && live > 0.0 {
                        live
                    } else {
                        0.0
                    };
                    recorded.max(live)
                };
                let handshake_timeout =
                    Duration::from_secs_f64((10.0 + peer_rtt_ms * 0.12).clamp(10.0, 45.0));

                let prefer_compressed_rpc = !is_openai_http
                    && std::env::var("RUSTMESH_RPC_WIRE_COMPRESS").as_deref() != Ok("0");
                let selected_codec = crate::compressed_rpc::RpcWireCodec::AdaptiveByteShuffleLz4;

                let open_tunnel_stream = |use_compressed: bool| {
                    let conn_c = peer_conn.clone();
                    async move {
                        let (mut q_send, mut q_recv) =
                            match tokio::time::timeout(handshake_timeout, conn_c.open_bi()).await {
                                Ok(Ok(s)) => s,
                                Ok(Err(e)) => return Err((false, format!("open_bi_failed:{e}"))),
                                Err(_) => return Err((false, "open_bi_timeout".to_string())),
                            };
                        let hdr = if is_openai_http {
                            MeshStreamHeader::OpenOpenAiTunnel { target_local_port }
                        } else if use_compressed {
                            MeshStreamHeader::OpenCompressedRpcTunnel {
                                target_local_port,
                                codec: selected_codec,
                            }
                        } else {
                            MeshStreamHeader::OpenRpcTunnel { target_local_port }
                        };
                        if let Err(e) =
                            tokio::time::timeout(handshake_timeout, write_frame(&mut q_send, &hdr))
                                .await
                                .map_err(|_| "timeout".to_string())
                                .and_then(|r| r)
                        {
                            return Err((false, format!("write_hdr_failed:{e}")));
                        }
                        let reply: MeshStreamReply =
                            match tokio::time::timeout(handshake_timeout, read_frame(&mut q_recv)).await {
                                Ok(Ok(r)) => r,
                                Ok(Err(e)) => {
                                    // Older v2.5.x peers drop unknown JSON enum tags with read EOF/err
                                    return Err((use_compressed, format!("read_ready_failed:{e}")));
                                }
                                Err(_) => return Err((false, "read_ready_timeout".to_string())),
                            };
                        match reply {
                            MeshStreamReply::TunnelReady { ok: true, .. } => {
                                Ok((q_send, q_recv, use_compressed))
                            }
                            MeshStreamReply::TunnelReady { ok: false, error } => {
                                let msg = error.unwrap_or_else(|| "tunnel_refused".to_string());
                                let can_fallback = use_compressed && msg.contains("unsupported");
                                Err((can_fallback, msg))
                            }
                            MeshStreamReply::Error { message } => {
                                Err((use_compressed, message))
                            }
                            other => Err((false, format!("unexpected_tunnel_reply:{other:?}"))),
                        }
                    }
                };

                let (mut q_send, mut q_recv, compressed_active) =
                    match open_tunnel_stream(prefer_compressed_rpc).await {
                        Ok(ok) => {
                            report(None);
                            ok
                        }
                        Err((true, _fallback_reason)) => match open_tunnel_stream(false).await {
                            Ok(ok) => {
                                report(None);
                                ok
                            }
                            Err((_, err)) => {
                                report(Some(err));
                                return;
                            }
                        },
                        Err((false, err)) => {
                            report(Some(err));
                            return;
                        }
                    };
                let Some((counters, comp_counters)) =
                    reg_c.with_current_peer(&nid_c, &peer_conn, |rec| {
                        (
                            rec.quic_meter.tunnel_counters(),
                            rec.quic_meter.rpc_compression_counters(),
                        )
                    })
                else {
                    return;
                };
                let last_activity_ms = Arc::new(AtomicU64::new(now_activity_ms()));
                let mut stop_recv = false;
                let mut reset_send = false;
                {
                    let (mut tcp_r, mut tcp_w) = tcp.split();
                    let c2s = async {
                        if compressed_active {
                            crate::compressed_rpc::relay_compress_to_quic(
                                &mut tcp_r,
                                &mut q_send,
                                selected_codec,
                                Arc::clone(&last_activity_ms),
                                Some(&counters[0]),
                                Some(&comp_counters),
                            )
                            .await;
                        } else {
                            relay_metered(
                                &mut tcp_r,
                                &mut q_send,
                                Arc::clone(&last_activity_ms),
                                Some(&counters[0]),
                            )
                            .await;
                        }
                        let _ = q_send.finish();
                    };
                    let s2c = async {
                        if compressed_active {
                            crate::compressed_rpc::relay_decompress_from_quic(
                                &mut q_recv,
                                &mut tcp_w,
                                Arc::clone(&last_activity_ms),
                                Some(&counters[1]),
                                Some(&comp_counters),
                            )
                            .await;
                        } else {
                            relay_metered(
                                &mut q_recv,
                                &mut tcp_w,
                                Arc::clone(&last_activity_ms),
                                Some(&counters[1]),
                            )
                            .await;
                        }
                        let _ = tcp_w.shutdown().await;
                    };
                    tokio::pin!(c2s);
                    tokio::pin!(s2c);
                    tokio::select! {
                        _ = &mut c2s => {
                            if is_openai_http {
                                // HTTP clients often half-close their write side right after sending the
                                // request body; allow long LLM streaming responses to finish cleanly
                                // for as long as bytes keep flowing (180s true-silence watchdog).
                                last_activity_ms.store(now_activity_ms(), Ordering::Relaxed);
                                wait_until_idle(
                                    &mut s2c,
                                    Arc::clone(&last_activity_ms),
                                    STREAM_INACTIVITY_TIMEOUT_MS,
                                    STREAM_INACTIVITY_POLL_INTERVAL,
                                )
                                .await;
                            } else {
                                // Binary ggml-rpc-server never half-closes: when the Hub worker dies or
                                // closes TCP, immediately stop the QUIC stream so the remote peer drops
                                // its local ggml-rpc-server socket and frees CUDA VRAM without waiting 180s.
                                stop_recv = true;
                            }
                        }
                        _ = &mut s2c => {
                            if is_openai_http {
                                let _ = tokio::time::timeout(Duration::from_secs(5), &mut c2s).await;
                            } else {
                                reset_send = true;
                            }
                        }
                    }
                }
                if stop_recv {
                    let _ = q_recv.stop(0u32.into());
                }
                if reset_send {
                    let _ = q_send.reset(0u32.into());
                }
            });
        }
    });

    Ok(local_addr.to_string())
}


