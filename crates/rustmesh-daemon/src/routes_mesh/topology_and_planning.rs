//! QUIC ticket minting, peer topology, MoE/mesh planners, orchestrator, and hardware profiles.

use crate::*;

#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct MeshTicketQuery {
    addr: Option<String>,
    ttl_secs: Option<u64>,
}

pub(crate) async fn mesh_ticket_handler(
    State(st): State<DaemonState>,
    Query(q): Query<MeshTicketQuery>,
) -> Json<Value> {
    let adv_addr = q
        .addr
        .as_deref()
        .map(str::trim)
        .filter(|s| s.parse::<SocketAddr>().is_ok())
        .map(str::to_string)
        .or_else(|| std::env::var("RUSTMESH_MESH_ADVERTISE_ADDR").ok());
    let ttl_secs = q.ttl_secs.unwrap_or(2_592_000).clamp(300, 2_592_000);
    let hub = std::sync::Arc::clone(&st.mesh_hub);
    // Run NIC enumeration & Ed25519 multi-route ticket minting on blocking pool so OS
    // interface queries (`ipconfig` / `getifaddrs`) can NEVER stall the Tokio event loop!
    let body = tokio::task::spawn_blocking(move || {
        let ticket = hub.issue_join_ticket(adv_addr.as_deref(), ttl_secs);
        let actual_ttl_secs = ticket
            .payload
            .expires_at_epoch_s
            .saturating_sub(ticket.payload.issued_at_epoch_s);
        let encoded = ticket.encode().unwrap_or_default();

        // Auto-enumerate ALL active hub IPv4 routes (LAN, Direct Cat 5e/6 Ethernet, AND Tailscale
        // 100.64.0.0/10 for devices joining outside the home LAN!).
        let hub_port = hub.local_addr.port();
        let mut candidate_ips: Vec<std::net::Ipv4Addr> = hub
            .bound_addrs()
            .into_iter()
            .filter_map(|sa| match sa {
                SocketAddr::V4(v4) => Some(*v4.ip()),
                SocketAddr::V6(_) => None,
            })
            .filter(|ip| !ip.is_loopback() && !ip.is_unspecified())
            .collect();
        let local_ifaces = rustmesh_net::discover_local_ipv4_interfaces();
        if candidate_ips.is_empty() {
            for iface in &local_ifaces {
                if !iface.ip.is_loopback() && !iface.ip.is_unspecified() {
                    candidate_ips.push(iface.ip);
                }
            }
        }
        // Always ensure the primary advertised address is represented first
        let mut seen_addrs = std::collections::BTreeSet::<String>::new();
        let mut all_route_tickets: Vec<Value> = Vec::new();
        let mut tailscale_quic_addr: Option<String> = None;
        let mut tailscale_ticket: Option<String> = None;
        let mut tailscale_join_command: Option<String> = None;
        let mut ticket_file_lines: Vec<String> = vec![
            "# RustMesh v1.2.0 Universal Multi-Route Signed Join Tickets (Ed25519 + Persistent TLS 1.3 SHA-256 Pin)".to_string(),
            "# Valid 30 days. Auto-races LAN Wi-Fi/Router, Direct Cat 5e/6 Ethernet, and Remote Tailscale (MTU 1280 safe)!".to_string(),
        ];

        let mut ordered_routes: Vec<(&'static str, String)> = Vec::new();
        if let Ok(SocketAddr::V4(v4)) = ticket.payload.hub_quic_addr.parse::<SocketAddr>() {
            let ip = *v4.ip();
            let rtype = if is_tailscale_cgnat_ip(ip) {
                "tailscale_remote"
            } else if ip.is_link_local() {
                "direct_ethernet"
            } else if ip.is_private() {
                "lan"
            } else {
                "custom"
            };
            ordered_routes.push((rtype, ticket.payload.hub_quic_addr.clone()));
        }
        let is_virtual_ip = |ip: std::net::Ipv4Addr| -> bool {
            local_ifaces
                .iter()
                .find(|i| i.ip == ip)
                .map(|i| i.is_virtual_or_vpn)
                .unwrap_or(false)
        };
        for ip in &candidate_ips {
            if ip.is_private() && !is_virtual_ip(*ip) {
                ordered_routes.push(("lan", format!("{ip}:{hub_port}")));
            }
        }
        for ip in &candidate_ips {
            if ip.is_link_local() && !is_virtual_ip(*ip) {
                ordered_routes.push(("direct_ethernet", format!("{ip}:{hub_port}")));
            }
        }
        for ip in &candidate_ips {
            if !ip.is_private() && !ip.is_link_local() && !is_tailscale_cgnat_ip(*ip) && !is_virtual_ip(*ip) {
                ordered_routes.push(("routable", format!("{ip}:{hub_port}")));
            }
        }
        for ip in &candidate_ips {
            if is_tailscale_cgnat_ip(*ip) {
                ordered_routes.push(("tailscale_remote", format!("{ip}:{hub_port}")));
            }
        }
        for ip in &candidate_ips {
            ordered_routes.push(("secondary", format!("{ip}:{hub_port}")));
        }

        for (rtype, addr_s) in ordered_routes {
            if !seen_addrs.insert(addr_s.clone()) {
                continue;
            }
            let rt_tkt = hub.issue_join_ticket(Some(&addr_s), ttl_secs);
            let rt_enc = rt_tkt.encode().unwrap_or_default();
            let rt_cmd = format!("rustmesh-node join {rt_enc} --start-rpc --auto-openai --reconnect");
            if rtype == "tailscale_remote" && tailscale_quic_addr.is_none() {
                tailscale_quic_addr = Some(addr_s.clone());
                tailscale_ticket = Some(rt_enc.clone());
                tailscale_join_command = Some(rt_cmd.clone());
            }
            ticket_file_lines.push(format!("# Route: {rtype} -> {addr_s} (Hub: {})", hub.identity.node_id));
            ticket_file_lines.push(rt_enc.clone());
            all_route_tickets.push(json!({
                "route_type": rtype,
                "hub_quic_addr": addr_s,
                "ticket": rt_enc,
                "join_command": rt_cmd,
            }));
        }

        json!({
            "ok": true,
            "cluster_id": hub.cluster_id,
            "hub_node_id": hub.identity.node_id,
            "hub_pubkey_hex": hub.identity.pubkey_hex,
            "hub_quic_addr": ticket.payload.hub_quic_addr,
            "hub_cert_sha256_hex": ticket.payload.hub_cert_sha256_hex,
            "ttl_seconds": actual_ttl_secs,
            "expires_at_epoch_s": ticket.payload.expires_at_epoch_s,
            "ticket": encoded,
            "join_command": format!("rustmesh-node join {encoded} --start-rpc --auto-openai --reconnect"),
            "tailscale_quic_addr": tailscale_quic_addr,
            "tailscale_ticket": tailscale_ticket,
            "tailscale_join_command": tailscale_join_command,
            "all_route_tickets": all_route_tickets,
            "multi_route_ticket_file": ticket_file_lines.join("\n"),
        })
    })
    .await
    .unwrap_or_else(|e| json!({ "ok": false, "error": format!("Ticket minting task failed: {e}") }));

    Json(body)
}

pub(crate) async fn mesh_peers_handler(State(st): State<DaemonState>) -> Json<Value> {
    let peers = st.mesh_hub.registry.list_peers();
    let stale_peer_count = peers.iter().filter(|p| p.stale).count();
    let rpc_tunnels = st.mesh_hub.registry.rpc_tunnel_endpoints();
    let openai_tunnels: Vec<String> = peers
        .iter()
        .filter_map(|p| p.local_openai_tunnel_base_url.clone())
        .collect();
    Json(json!({
        "ok": true,
        "emitted_at_epoch_ms": crate::now_epoch_ms(),
        "hub_node_id": st.mesh_hub.identity.node_id,
        "hub_pubkey_hex": st.mesh_hub.identity.pubkey_hex,
        "peer_count": peers.len(),
        "stale_peer_count": stale_peer_count,
        "encrypted_rpc_tunnel_endpoints": rpc_tunnels,
        "encrypted_openai_tunnel_endpoints": openai_tunnels,
        "peers": peers,
        "checked_at_utc": utc_now(),
    }))
}

/// Dials outbound from the local Hub over TLS 1.3 + Ed25519 QUIC to a remote/cloud peer running
/// `rustmesh-node listen`, persists it in `outbound_peers.json` for automatic reconnects, and
/// emits a live WebSocket notification.
pub(crate) async fn mesh_connect_peer_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let peer_addr_raw = payload
        .get("peer_addr")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let Some(peer_addr_raw) = peer_addr_raw else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Missing required 'peer_addr' (host:port).",
            })),
        );
    };
    let cert_pin_raw = payload
        .get("cert_pin_hex")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let Some(cert_pin_raw) = cert_pin_raw else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Missing required 'cert_pin_hex' (peer's SHA-256 certificate pin, 16..=64 hex chars).",
            })),
        );
    };
    let cert_pin_clean = match rustmesh_net::validate_cert_pin_hex(&cert_pin_raw) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": e,
                })),
            );
        }
    };
    let label = payload
        .get("label")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    let save_if_offline = payload
        .get("save_if_offline")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let timeout_secs = payload
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(10)
        .clamp(2, 30);

    let resolved_sa = match tokio::net::lookup_host(peer_addr_raw.as_str()).await {
        Ok(addrs) => {
            let all: Vec<SocketAddr> = addrs.collect();
            all.iter()
                .copied()
                .find(|a| a.is_ipv4())
                .or_else(|| all.first().copied())
        }
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "peer_addr": peer_addr_raw,
                    "connected": false,
                    "error": format!("Failed resolving peer_addr '{peer_addr_raw}': {e}"),
                })),
            );
        }
    };
    let Some(resolved_sa) = resolved_sa else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "peer_addr": peer_addr_raw,
                "connected": false,
                "error": format!("No socket address resolved for peer_addr '{peer_addr_raw}'."),
            })),
        );
    };

    let spec = rustmesh_net::OutboundPeerSpec {
        id: String::new(),
        peer_addr: peer_addr_raw.clone(),
        cert_pin_hex: cert_pin_clean.clone(),
        label: label.clone(),
        created_at_epoch_s: now_epoch_s(),
    };

    match st
        .mesh_hub
        .connect_outbound_peer(resolved_sa, &cert_pin_clean, Duration::from_secs(timeout_secs))
        .await
    {
        Ok(conn) => {
            let saved = match st.mesh_hub.upsert_outbound_peer(spec) {
                Ok(s) => s,
                Err(e) => {
                    conn.close(0u32.into(), b"persist_err");
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({
                            "ok": false,
                            "peer_addr": peer_addr_raw,
                            "connected": false,
                            "error": e,
                        })),
                    );
                }
            };
            st.mesh_hub.record_outbound_peer_connected(&saved.id, conn);
            let _ = st.ws_notify.send(());
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "id": saved.id,
                    "peer_addr": saved.peer_addr,
                    "resolved_addr": resolved_sa.to_string(),
                    "label": saved.label,
                    "connected": true,
                    "checked_at_utc": utc_now(),
                })),
            )
        }
        Err(err) => {
            let mut saved_id: Option<String> = None;
            if save_if_offline {
                if let Ok(saved) = st.mesh_hub.upsert_outbound_peer(spec) {
                    st.mesh_hub.record_outbound_peer_error(&saved.id, err.clone());
                    saved_id = Some(saved.id);
                    let _ = st.ws_notify.send(());
                }
            }
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "ok": false,
                    "id": saved_id,
                    "peer_addr": peer_addr_raw,
                    "resolved_addr": resolved_sa.to_string(),
                    "label": label,
                    "connected": false,
                    "error": err,
                    "checked_at_utc": utc_now(),
                })),
            )
        }
    }
}

pub(crate) async fn mesh_outbound_peers_list_handler(State(st): State<DaemonState>) -> Json<Value> {
    let peers = st.mesh_hub.list_outbound_peers();
    Json(json!({
        "ok": true,
        "hub_node_id": st.mesh_hub.identity.node_id,
        "hub_pubkey_hex": st.mesh_hub.identity.pubkey_hex,
        "count": peers.len(),
        "outbound_peers": peers,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn mesh_outbound_peer_delete_handler(
    State(st): State<DaemonState>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> impl IntoResponse {
    match st.mesh_hub.remove_outbound_peer(id.trim()) {
        Ok(true) => {
            let _ = st.ws_notify.send(());
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "removed": true,
                    "id": id,
                    "checked_at_utc": utc_now(),
                })),
            )
        }
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "removed": false,
                "id": id,
                "error": "Outbound peer id not found.",
            })),
        ),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "ok": false,
                "removed": false,
                "id": id,
                "error": e,
            })),
        ),
    }
}

pub(crate) async fn moe_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let model_id = payload
        .get("model_id")
        .and_then(Value::as_str)
        .unwrap_or("local-large-moe-profile");
    let total_model_gb = payload
        .get("total_model_gb")
        .and_then(Value::as_f64)
        .unwrap_or(118.0);
    let total_layers = payload
        .get("total_layers")
        .and_then(Value::as_u64)
        .unwrap_or(94) as u32;
    let active_ratio = payload
        .get("active_params_ratio")
        .and_then(Value::as_f64)
        .unwrap_or(0.094);
    let avail_vram_gb = payload
        .get("available_vram_gb")
        .and_then(Value::as_f64)
        .unwrap_or((tel.total_vram_mib as f64) / 1_024.0);
    let avail_ram_gb = match payload
        .get("available_system_ram_gb")
        .and_then(Value::as_f64)
    {
        Some(gb) => gb,
        None => tokio::task::spawn_blocking(|| {
            let free_mib = rustmesh_hw::detect_host_free_ram_mib();
            let eff_mib = if free_mib > 0 {
                free_mib
            } else {
                rustmesh_hw::detect_host_total_ram_mib()
            };
            (eff_mib as f64) / 1_024.0
        })
        .await
        .unwrap_or(0.0),
    };
    let ddr_bw = payload
        .get("system_ddr_bandwidth_gbps")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let ctx = payload
        .get("context_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(32_768) as u32;

    let plan = plan_moe_hybrid_cpu_gpu_offload(
        model_id,
        total_model_gb,
        total_layers,
        active_ratio,
        avail_vram_gb,
        avail_ram_gb,
        ddr_bw,
        ctx,
    );
    Json(json!({
        "ok": true,
        "plan": plan,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn scheduler_handler(State(st): State<DaemonState>) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let snap = {
        let eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        eng.ordered_chaos.status_snapshot()
    };
    let tensor_unlock = assess_tensor_core_unlock(&tel.gpu_device_name, std::env::consts::OS, false);
    Json(json!({
        "ok": true,
        "scheduler": snap,
        "local_tensor_core_unlock": tensor_unlock,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn circuits_handler(State(st): State<DaemonState>) -> Json<Value> {
    let now_s = now_epoch_s();
    let eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
    let (hedges_granted, hedges_denied, hedge_tokens) = eng.hedge_budget.stats();
    Json(json!({
        "ok": true,
        "open_circuits": eng.circuit_breakers.open_count(now_s),
        "peer_failovers_total": eng.peer_failovers_total,
        "circuits": eng.circuit_breakers.snapshot(now_s),
        "hedge_budget": {
            "hedges_granted": hedges_granted,
            "hedges_denied": hedges_denied,
            "available_tokens": hedge_tokens,
        },
        "latency_ms": {
            "p50": eng.latency_histogram.percentile_upper_bound_ms(0.50),
            "p95": eng.latency_histogram.percentile_upper_bound_ms(0.95),
            "p99": eng.latency_histogram.percentile_upper_bound_ms(0.99),
        },
        "checked_at_utc": utc_now(),
    }))
}

fn resolve_dynamic_active_model(
    st: &DaemonState,
    tel: &CachedWorkstationTelemetry,
) -> Option<String> {
    if let Ok(mut sup) = st.supervisor.lock() {
        for w in sup.list_workers() {
            if !w.ready {
                continue;
            }
            if !w.served_model_alias.trim().is_empty() {
                return Some(w.served_model_alias);
            }
            if !w.resolved_model.trim().is_empty() {
                return Some(w.resolved_model);
            }
        }
    }
    if let Some(warm) = tel.warm_residents.iter().find(|m| !m.trim().is_empty()) {
        return Some(warm.clone());
    }
    for peer in st.mesh_hub.registry.list_peers() {
        if let Some(m) = peer.node.warm_models.iter().find(|m| !m.trim().is_empty()) {
            return Some(m.clone());
        }
    }
    None
}

/// Size-only clients may serialise an integral number as a JSON float.
/// Reserve a full MiB for any fraction. Never replace a bad value with a smaller model.
fn placement_geometry(payload: &Value) -> Result<(u64, u32), &'static str> {
    let mib = if let Some(value) = payload.get("total_model_vram_mib") {
        value.as_f64()
    } else {
        payload.get("model_weight_gb").and_then(Value::as_f64).map(|gib| gib * 1024.0)
    }
    .filter(|v| v.is_finite() && *v > 0.0 && *v <= (1_u64 << f64::MANTISSA_DIGITS) as f64)
    .ok_or("Supply a positive total_model_vram_mib or model_weight_gb, or use model_path for file placement.")?;
    let layers = payload.get("total_layers").and_then(Value::as_f64)
        .filter(|n| n.fract() == 0.0 && *n >= 1.0 && *n <= u32::MAX as f64)
        .ok_or("Supply a positive whole total_layers, or use model_path for file placement.")?;
    Ok((mib.ceil() as u64, layers as u32))
}

#[test]
fn placement_never_silently_downsizes_float_or_missing_geometry() {
    let whole = json!({"total_model_vram_mib":42471.0, "total_layers":50.0});
    assert_eq!(placement_geometry(&whole), Ok((42471, 50)));
    assert_eq!(placement_geometry(&json!({"total_model_vram_mib":42471.1, "total_layers":50})), Ok((42472, 50)));
    for invalid in [json!(null), json!(0), json!(-1), json!("42471"), json!(u64::MAX)] {
        assert!(placement_geometry(&json!({"total_model_vram_mib":invalid,"total_layers":50})).is_err());
    }
    assert!(placement_geometry(&json!({"model_weight_gb":1.0,"total_layers":2.5})).is_err());
}

fn eligible_pipeline_peers(st: &DaemonState) -> Vec<ParallaxNodeRuntimeState> {
    let occupied = st.supervisor.lock().unwrap_or_else(|p| p.into_inner()).occupied_rpc_endpoints();
    st.mesh_hub.registry.list_peers().into_iter().filter_map(|mut peer| {
        if !peer.auth_verified || peer.stale
            || peer.heartbeat_age_s >= rustmesh_core::PEER_HEARTBEAT_STALE_SECS
            || (peer.last_tunnel_error.is_some() && peer.last_http_tunnel_error.is_none())
            || peer.last_rpc_tunnel_error.is_some()
            || peer.local_rpc_tunnel_endpoint.as_ref()
                .is_some_and(|ep| occupied.contains(&ep.trim().to_ascii_lowercase())) {
            return None;
        }
        if let [gpu] = peer.gpus.as_slice() {
            peer.node.usable_vram_mib = peer.node.usable_vram_mib
                .min(gpu.free_vram_mib).min(gpu.wddm_safe_mib);
        }
        Some(ParallaxNodeRuntimeState {
            node: peer.node,
            gpu_temp_c: peer.gpu_temp_c,
            active_requests: peer.active_requests,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        })
    }).collect()
}

pub(crate) async fn mesh_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let tel = st.telemetry_rx.borrow().clone();
    let model_id = match payload
        .get("model_id")
        .or_else(|| payload.get("model_name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| resolve_dynamic_active_model(&st, &tel))
    {
        Some(m) => m,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "Missing required 'model_id' (no live loaded/warm model discovered on Hub or peers).",
                })),
            );
        }
    };
    let (total_model_vram_mib, total_layers) = match placement_geometry(&payload) {
        Ok(values) => values,
        Err(error) => return (StatusCode::BAD_REQUEST, Json(json!({"ok":false,"error":error}))),
    };
    let weight_gb = total_model_vram_mib as f64 / 1024.0;
    let ctx = payload
        .get("context_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(16_384) as u32;
    let local_only = payload
        .get("require_local_only")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let mut nodes = Vec::new();
    let include_local = payload
        .get("include_local_hub")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if include_local {
        nodes.push(local_workstation_mesh_node(&st.mesh_hub.identity.node_id, &tel));
    }
    if payload.get("extra_nodes").is_some() {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok":false,"error":"Only enrolled peers can be placed."})));
    }
    nodes.extend(eligible_pipeline_peers(&st).into_iter().map(|p| p.node));

    let plan = plan_heterogeneous_mesh_placement(
        &model_id,
        weight_gb,
        total_layers,
        ctx,
        &nodes,
        local_only,
    );
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "evaluated_node_count": nodes.len(),
            "plan": plan,
            "checked_at_utc": utc_now(),
        })),
    )
}

pub(crate) async fn mesh_pipeline_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let tel = st.telemetry_rx.borrow().clone();
    let model_name = match payload
        .get("model_name")
        .or_else(|| payload.get("model_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| resolve_dynamic_active_model(&st, &tel))
    {
        Some(m) => m,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "Missing required 'model_name' (no live loaded/warm model discovered on Hub or peers).",
                })),
            );
        }
    };
    let (total_model_vram_mib, total_layers) = match placement_geometry(&payload) {
        Ok(values) => values,
        Err(error) => return (StatusCode::BAD_REQUEST, Json(json!({"ok":false,"error":error}))),
    };
    let estimated_prompt_tokens = payload
        .get("estimated_prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(1_024) as u32;
    let coding_or_agentic_workload = payload
        .get("coding_or_agentic_workload")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let require_local_only = payload
        .get("require_local_only")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_local = payload
        .get("include_local_hub")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let mut candidates: Vec<ParallaxNodeRuntimeState> = Vec::new();
    if include_local {
        let local_node = local_workstation_mesh_node(&st.mesh_hub.identity.node_id, &tel);
        let local_active = st
            .engine
            .lock()
            .map(|e| e.ordered_chaos.active_in_flight as u32)
            .unwrap_or(0);
        candidates.push(ParallaxNodeRuntimeState {
            node: local_node,
            gpu_temp_c: tel.gpu_temp_c,
            active_requests: local_active,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        });
    }
    candidates.extend(eligible_pipeline_peers(&st));

    let req = ParallaxPipelineRequest {
        model_name,
        total_model_vram_mib,
        total_layers,
        estimated_prompt_tokens,
        coding_or_agentic_workload,
        require_local_only,
    };
    let plan = plan_parallax_dynamic_pipeline(&req, &candidates);
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "evaluated_node_count": candidates.len(),
            "pipeline": plan,
            "checked_at_utc": utc_now(),
        })),
    )
}

pub(crate) async fn mesh_split_research_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let Some(model_id) = payload.get("model_id").or_else(|| payload.get("model_name"))
        .and_then(Value::as_str).map(str::trim).filter(|id| !id.is_empty()) else {
        return Json(json!({"ok":false, "error":"Supply a model_id for the research plan."}));
    };
    let Some(active_params_b) = payload.get("active_params_b")
        .and_then(Value::as_f64).filter(|n| n.is_finite() && *n > 0.0) else {
        return Json(json!({"ok":false, "error":"Supply the active parameter count in billions."}));
    };
    let (mib, total_layers) = match placement_geometry(&payload) {
        Ok(values) => values,
        Err(error) => return Json(json!({"ok":false, "error":error})),
    };
    let model_weight_gb = mib as f64 / 1024.0;
    let context_tokens = payload
        .get("context_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(16_384) as u32;
    let has_dflash_drafter = payload
        .get("has_dflash_drafter")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_local = payload
        .get("include_local_hub")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let thermal_limit_c = payload
        .get("thermal_limit_c")
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .unwrap_or_else(|| {
            st.patrol
                .lock()
                .map(|p| p.thresholds.thermal_auto_yield_c)
                .unwrap_or(74)
        });

    let mut candidates: Vec<ParallaxNodeRuntimeState> = Vec::new();
    if include_local {
        let local_node = local_workstation_mesh_node(&st.mesh_hub.identity.node_id, &tel);
        let local_active = st
            .engine
            .lock()
            .map(|e| e.ordered_chaos.active_in_flight as u32)
            .unwrap_or(0);
        candidates.push(ParallaxNodeRuntimeState {
            node: local_node,
            gpu_temp_c: tel.gpu_temp_c,
            active_requests: local_active,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        });
    }
    candidates.extend(eligible_pipeline_peers(&st));
    if let Some(extra) = payload.get("extra_nodes").and_then(Value::as_array) {
        for item in extra {
            if let Ok(parsed) = serde_json::from_value::<ParallaxNodeRuntimeState>(item.clone()) {
                candidates.push(parsed);
            }
        }
    }

    let plan = rustmesh_core::plan_pipespec_heterogeneous_split(
        model_id,
        model_weight_gb,
        active_params_b,
        total_layers,
        context_tokens,
        has_dflash_drafter,
        thermal_limit_c,
        &candidates,
    );
    Json(json!({
        "ok": true,
        "research_only": true,
        "includes_user_supplied_nodes": payload.get("extra_nodes").is_some(),
        "evaluated_node_count": candidates.len(),
        "thermal_limit_c": thermal_limit_c,
        "plan": plan,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn peer_orchestrate_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let project_id = payload
        .get("project_id")
        .and_then(Value::as_str)
        .or_else(|| {
            headers
                .get("x-rustmesh-project")
                .and_then(|v| v.to_str().ok())
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("rustmesh-client")
        .to_string();
    let (default_priority, default_slo_ms) = resolve_project_default_policy(&project_id);
    let priority = payload
        .get("priority")
        .and_then(Value::as_str)
        .or_else(|| {
            headers
                .get("x-rustmesh-priority")
                .and_then(|v| v.to_str().ok())
        })
        .map(ProjectPriorityTier::from_str_lossy)
        .unwrap_or(default_priority);
    let slo_budget_ms = payload
        .get("slo_budget_ms")
        .or_else(|| payload.get("slo_ms"))
        .and_then(Value::as_u64)
        .or_else(|| {
            headers
                .get("x-rustmesh-slo-ms")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<u64>().ok())
        })
        .map(|ms| ms.clamp(250, 120_000))
        .unwrap_or(default_slo_ms);
    let model_name = payload
        .get("model_name")
        .or_else(|| payload.get("model_id"))
        .and_then(Value::as_str)
        .unwrap_or("rustmesh-auto")
        .to_string();
    let estimated_prompt_tokens = payload
        .get("estimated_prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(1_024) as u32;
    let estimated_output_tokens = payload
        .get("estimated_output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(256) as u32;
    let prompt_prefix = payload
        .get("prompt_prefix")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let coding_or_agentic_workload = payload
        .get("coding_or_agentic_workload")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let require_local_only = super::workers_and_deploy::local_only_header(&headers)
        || payload
        .get("require_local_only")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_local = payload
        .get("include_local_hub")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let mut candidates: Vec<ParallaxNodeRuntimeState> = Vec::new();
    if include_local {
        let local_node = local_workstation_mesh_node(&st.mesh_hub.identity.node_id, &tel);
        let local_active = st
            .engine
            .lock()
            .map(|e| e.ordered_chaos.active_in_flight as u32)
            .unwrap_or(0);
        candidates.push(ParallaxNodeRuntimeState {
            node: local_node,
            gpu_temp_c: tel.gpu_temp_c,
            active_requests: local_active,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        });
    }
    candidates.extend(eligible_pipeline_peers(&st));

    // A wired, synchronous ring and a layer split over encrypted RPC have
    // different eligibility rules. A supplied model path selects the same
    // directory reader and partitioner as /plan-split and /workers/spawn.
    // Keep the size-only orchestrator contract for existing clients.
    let file_plan = if payload.get("model_path").is_some() {
        let Ok(split) = serde_json::from_value::<super::workers_and_deploy::SplitPlanRequest>(
            payload.clone(),
        ) else {
            return Json(json!({"ok":false, "error":"Invalid model placement settings."}));
        };
        let (policy, mut work) = split.settings();
        let Some(model) = split.model_path.filter(|p| !p.trim().is_empty()) else {
            return Json(json!({"ok":false, "error":"A local model path is required."}));
        };
        if payload.get("estimated_prompt_tokens").is_some() {
            work.prompt_tokens = Some(estimated_prompt_tokens);
        }
        if payload.get("estimated_output_tokens").is_some() {
            work.output_tokens = Some(estimated_output_tokens);
        }
        let mut devices = super::workers_and_deploy::build_live_split_candidates(&st);
        devices.retain(|d| {
            if d.is_hub {
                return include_local;
            }
            candidates.iter().any(|c| {
                d.node_id == c.node.node_id
                    && c.node.encrypted_tunnel_ready
                    && c.rpc_healthy
                    && (!require_local_only
                        || (!matches!(c.node.interconnect, InterconnectTier::WifiOrWanOverlay)
                            && !rustmesh_core::wan_split_planner::is_wan_candidate(d)))
            })
        });
        let plan = match super::workers_and_deploy::compute_file_split(model, devices, policy, work).await {
            Ok(p) => p,
            Err(e) => return Json(json!({"ok":false, "error":e})),
        };
        Some(plan)
    } else {
        None
    };
    let (total_model_vram_mib, total_layers) = if let Some(plan) = &file_plan {
        ((plan.required_vram_gib * 1024.0).ceil() as u64,
            plan.layout.as_ref().map_or(0, |layout| layout.positions as u32))
    } else {
        match placement_geometry(&payload) {
            Ok(values) => values,
            Err(error) => return Json(json!({"ok":false, "error":error})),
        }
    };
    let mut req = PeerOrchestrationRequest {
        project_id,
        model_name,
        total_model_vram_mib,
        total_layers,
        estimated_prompt_tokens,
        estimated_output_tokens,
        slo_budget_ms,
        priority,
        prompt_prefix,
        coding_or_agentic_workload,
        require_local_only,
    };

    if let Some(plan) = &file_plan {
        if let Some(layout) = &plan.layout {
            req.estimated_prompt_tokens = layout.workload.prompt_tokens.unwrap_or(estimated_prompt_tokens);
            req.estimated_output_tokens = layout.workload.output_tokens.unwrap_or(estimated_output_tokens);
        }
    }
    let decision = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        eng.peer_orchestrator.orchestrate(&req, &candidates)
    };
    if let Some(plan) = file_plan {
        // Never publish the wired ring's score or primary as an RPC result.
        let feasible = plan.ok && plan.fits_in_selected_vram && !plan.stages.is_empty();
        let primary = plan.stages.iter().find(|s| s.is_hub).or_else(|| plan.stages.first());
        let mode = if !feasible {
            "no_feasible_layout"
        } else if plan.rpc_peers_ordered.is_empty() {
            "local_layer_split"
        } else {
            "encrypted_rpc_layer_split"
        };
        return Json(json!({
            "ok":true, "evaluated_node_count":candidates.len(), "checked_at_utc":utc_now(),
            "decision":{
                "contract":"rustmesh.model_split.v1",
                "feasible":feasible, "selected_execution_mode":mode,
                "selected_primary_node_id":primary.map(|s| if s.is_hub {
                    &st.mesh_hub.identity.node_id
                } else { &s.node_id }),
                "rationale":plan.rationale, "project_id":decision.project_id,
                "peer_scores":decision.peer_scores,
                "pipeline_plan":{
                    "feasible":feasible, "execution_strategy":mode, "stages":plan.stages,
                    "recommended_tensor_split_arg":plan.rpc_first_tensor_split,
                    "rationale":plan.rationale
                },
                "split_plan":plan
            }
        }));
    }
    Json(json!({
        "ok": true,
        "evaluated_node_count": candidates.len(),
        "decision": decision,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn peer_orchestrator_state_handler(State(st): State<DaemonState>) -> Json<Value> {
    let snapshot = {
        let eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        eng.peer_orchestrator.state_snapshot()
    };
    Json(json!({
        "ok": true,
        "orchestrator": snapshot,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn peer_orchestrator_feedback_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let mut missing: Vec<&'static str> = Vec::new();
    let node_id = payload
        .get("node_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if node_id.is_none() {
        missing.push("node_id");
    }
    let observed_latency_ms = payload
        .get("observed_latency_ms")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0);
    if observed_latency_ms.is_none() {
        missing.push("observed_latency_ms");
    }
    let slo_budget_ms = payload
        .get("slo_budget_ms")
        .and_then(Value::as_u64)
        .filter(|v| *v > 0);
    if slo_budget_ms.is_none() {
        missing.push("slo_budget_ms");
    }
    let observed_tok_s = payload
        .get("observed_tok_s")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0);
    if observed_tok_s.is_none() {
        missing.push("observed_tok_s");
    }
    let gpu_temp_c = payload
        .get("gpu_temp_c")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    if gpu_temp_c.is_none() {
        missing.push("gpu_temp_c");
    }
    let vram_util_pct = payload
        .get("vram_util_pct")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && (0.0..=100.0).contains(v));
    if vram_util_pct.is_none() {
        missing.push("vram_util_pct");
    }
    let (
        Some(node_id),
        Some(observed_latency_ms),
        Some(slo_budget_ms),
        Some(observed_tok_s),
        Some(gpu_temp_c),
        Some(vram_util_pct),
    ) = (
        node_id,
        observed_latency_ms,
        slo_budget_ms,
        observed_tok_s,
        gpu_temp_c,
        vram_util_pct,
    )
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": format!(
                    "Missing or invalid required orchestrator feedback field(s): {}",
                    missing.join(", ")
                ),
            })),
        );
    };
    let prompt_prefix = payload.get("prompt_prefix").and_then(Value::as_str);

    let snapshot = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        eng.peer_orchestrator.record_turn_feedback(
            node_id,
            observed_latency_ms,
            slo_budget_ms,
            observed_tok_s,
            gpu_temp_c,
            vram_util_pct,
            prompt_prefix,
        );
        eng.peer_orchestrator.state_snapshot()
    };
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "recorded_node_id": node_id,
            "orchestrator": snapshot,
            "checked_at_utc": utc_now(),
        })),
    )
}

pub(crate) async fn hardware_profiles_handler(State(st): State<DaemonState>) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let local_profile =
        recommend_community_gpu_hacks(&tel.gpu_device_name, std::env::consts::OS, false, false);
    Json(json!({
        "ok": true,
        "local_hub_profile": local_profile,
        "budget_unlocked_gpu_catalog_2026": budget_unlocked_gpu_catalog(),
        "recommended_interconnect_upgrade": {
            "name": "Dual Mellanox ConnectX-4 Lx 10GbE/25GbE SFP28 + Passive DAC",
            "benefit": "Up to 10x-25x faster raw model transfer vs 1GbE (theoretical link rate; end-to-end tok/s also depends on compute and encryption) + RoCEv2 RDMA capable hardware",
        },
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn gpu_hacks_handler(State(st): State<DaemonState>) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let local_profile = recommend_community_gpu_hacks(&tel.gpu_device_name, std::env::consts::OS, false, false);
    let peer_profiles: Vec<Value> = st
        .mesh_hub
        .registry
        .enrolled_nodes()
        .into_iter()
        .map(|n| {
            json!({
                "node_id": n.node_id,
                "gpu_model": n.gpu_model,
                "os_family": n.os_family,
                "quixicore_tuple": select_quixicore_hardware_kernel_tuple(&n.gpu_model),
                "accel_profile": recommend_community_gpu_hacks(
                    &n.gpu_model,
                    &n.os_family,
                    n.supports_bar1_p2p,
                    n.supports_tb5_rdma_jaccl,
                ),
            })
        })
        .collect();
    Json(json!({
        "ok": true,
        "local_gpu": tel.gpu_device_name,
        "local_quixicore_tuple": select_quixicore_hardware_kernel_tuple(&tel.gpu_device_name),
        "local_gpu_accel_profile": local_profile,
        "enrolled_peer_profiles": peer_profiles,
        "checked_at_utc": utc_now(),
    }))
}

/// `GET /v1/rustmesh/mesh/multipath`: Live Multi-NIC QUIC path discovery, weighted stream
/// striping plan, and automatic failover status across active physical interfaces.
pub(crate) async fn mesh_multipath_handler(State(st): State<DaemonState>) -> Json<Value> {
    let peers = st.mesh_hub.registry.list_peers();
    let total_comp_raw: u64 = peers.iter().map(|p| p.rpc_compression.raw_bytes).sum();
    let total_comp_wire: u64 = peers.iter().map(|p| p.rpc_compression.wire_bytes).sum();
    let total_comp_frames: u64 = peers.iter().map(|p| p.rpc_compression.frames_compressed).sum();
    let total_bypass_frames: u64 = peers.iter().map(|p| p.rpc_compression.frames_bypassed_raw).sum();
    let rpc_wire_compress_enabled =
        std::env::var("RUSTMESH_RPC_WIRE_COMPRESS").as_deref() != Ok("0");
    let plan = tokio::task::spawn_blocking(move || {
        rustmesh_net::discover_live_multipath_plan(&[], 8)
    })
    .await
    .ok();
    let savings_pct = if total_comp_raw > 0 && total_comp_wire > 0 {
        (((total_comp_raw.saturating_sub(total_comp_wire) as f64) / (total_comp_raw as f64))
            * 100.0
            * 10.0)
            .round()
            / 10.0
    } else {
        0.0
    };
    Json(json!({
        "ok": plan.is_some(),
        "multipath": plan,
        "compressed_rpc_tunnel": {
            "enabled": rpc_wire_compress_enabled,
            "codec": "adaptive_byte_shuffle_zipnn_lz4",
            "total_raw_bytes": total_comp_raw,
            "total_wire_bytes": total_comp_wire,
            "savings_pct": savings_pct,
            "frames_compressed": total_comp_frames,
            "frames_bypassed_raw": total_bypass_frames,
        },
        "checked_at_utc": utc_now(),
    }))
}

/// `POST /v1/rustmesh/mesh/compressed-rpc/bench`: Executes a live pure-Rust CPU benchmark of the
/// `ByteShuffle + ZipNN + LZ4 + EntropyBypass` QUIC RPC wire codec on real tensor buffers.
pub(crate) async fn compressed_rpc_bench_handler(
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tensor_kib = payload
        .get("tensor_kib")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(64, 4096))
        .unwrap_or(512);
    let receipt = tokio::task::spawn_blocking(move || {
        rustmesh_net::run_live_compressed_rpc_benchmark(tensor_kib)
    })
    .await;
    match receipt {
        Ok(r) => {
            let msg = format!(
                "Compressed QUIC RPC verified: BF16 {:.2}x ({:.2} GB/s enc, {:.2} GB/s dec via {}) | FP32 {:.2}x | Q4 raw bypass {:.1} us | est 1GbE effective {:.2} Gbps",
                r.fp16_compression_ratio_x,
                r.fp16_encode_gb_s,
                r.fp16_decode_gb_s,
                r.fp16_encoding_selected,
                r.fp32_compression_ratio_x,
                r.random_q4_bypass_us,
                r.estimated_1gbe_effective_gbps
            );
            Json(json!({
                "ok": r.ok,
                "receipt": r,
                "message": msg,
                "checked_at_utc": utc_now(),
            }))
        }
        Err(e) => Json(json!({ "ok": false, "error": format!("Compressed RPC bench failed: {e}") })),
    }
}

/// `GET /v1/rustmesh/engines/mlx-readiness`: Probes live Apple Silicon `MLX` + Thunderbolt 5
/// `JACCL` RDMA (`rdma_en*`) readiness on the active host.
pub(crate) async fn mlx_readiness_handler() -> Json<Value> {
    let root = crate::runtime_dir_path().join("engines");
    let info = tokio::task::spawn_blocking(move || rustmesh_core::probe_mlx_jaccl_readiness(&root))
        .await;
    match info {
        Ok(readiness) => Json(json!({
            "ok": true,
            "readiness": readiness,
            "checked_at_utc": utc_now(),
        })),
        Err(e) => Json(json!({ "ok": false, "error": format!("MLX readiness probe failed: {e}") })),
    }
}

/// `GET /v1/rustmesh/speculative/candidates`: Scans discovered local GGUF models and returns
/// header-verified `EAGLE-3.1` / `MTP` / `DFlash2` / compact draft-head pairings.
pub(crate) async fn speculative_candidates_handler(State(st): State<DaemonState>) -> Json<Value> {
    let st_c = st.clone();
    let res = tokio::task::spawn_blocking(move || {
        let local = v2_features::discover_local_gguf_files(&st_c);
        let paths: Vec<std::path::PathBuf> = local.into_iter().map(|(_, p, _)| p).collect();
        let total_models = paths.len();
        let candidates = rustmesh_core::discover_verified_speculative_candidates(&paths);
        (total_models, candidates)
    })
    .await;
    match res {
        Ok((total_models, candidates)) => Json(json!({
            "ok": true,
            "scanned_models": total_models,
            "verified_pair_count": candidates.len(),
            "supported_draft_types": ["draft-eagle3", "draft-dflash2", "draft-dflash", "draft-mtp", "draft-dspark", "draft"],
            "candidates": candidates,
            "checked_at_utc": utc_now(),
        })),
        Err(e) => Json(json!({ "ok": false, "error": format!("Speculative scan failed: {e}") })),
    }
}
