//! Real-time WebSocket push telemetry hub (`GET /v1/rustmesh/ws`).
//!
//! Replaces client-side HTTP polling across native RustMesh Studio (`?scope=studio`)
//! and system tray (`?scope=tray`). Clients receive an initial snapshot on upgrade
//! and reactive push frames whenever Hub telemetry, Orbital Sentinel
//! patrol state, or operator mutations change.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::broadcast::error::RecvError;

use crate::{
    cluster_diagnostics_handler, engines_updates_handler, global_compute_state_handler,
    hardware_api, horizon_kv_status_handler, kv_sessions_list_handler, mesh_peers_handler,
    oob_profiles_get_handler, operator_notifications_handler, patrol_state_handler,
    peers_inventory_handler, v2_features, DaemonState, EngineUpdatesQuery, InventoryQuery,
};

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct WsStreamQuery {
    #[serde(default)]
    scope: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum WsTelemetryScope {
    Studio,
    Tray,
}

impl WsTelemetryScope {
    fn from_param(raw: Option<&str>) -> Option<Self> {
        match raw.unwrap_or("studio").trim().to_ascii_lowercase().as_str() {
            "studio" => Some(Self::Studio),
            "tray" => Some(Self::Tray),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Studio => "studio",
            Self::Tray => "tray",
        }
    }
}

pub(crate) async fn ws_telemetry_handler(
    ws: WebSocketUpgrade,
    State(st): State<DaemonState>,
    Query(q): Query<WsStreamQuery>,
) -> Response {
    let Some(scope) = WsTelemetryScope::from_param(q.scope.as_deref()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "Unknown telemetry scope. Use studio or tray."})),
        )
            .into_response();
    };
    ws.on_upgrade(move |socket| serve_ws_client(socket, st, scope))
        .into_response()
}

const WS_SLOW_SECTION_TTL: Duration = Duration::from_secs(3);

#[derive(Clone)]
struct WsTtlSlot {
    captured_at: Instant,
    value: Value,
}

#[derive(Default)]
struct WsHubSlowSectionCache {
    engine_updates: Option<WsTtlSlot>,
    hardware_matrix: Option<WsTtlSlot>,
    horizon_kv: Option<WsTtlSlot>,
    kv_sessions: Option<WsTtlSlot>,
}

fn ws_slow_section_cache() -> &'static Mutex<HashMap<String, WsHubSlowSectionCache>> {
    static CACHE: OnceLock<Mutex<HashMap<String, WsHubSlowSectionCache>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn invalidate_ws_slow_section_cache(hub_node_id: &str) {
    if let Ok(mut guard) = ws_slow_section_cache().lock() {
        guard.remove(hub_node_id);
    }
    if let Ok(mut snap_guard) = ws_snapshot_cache().lock() {
        snap_guard.retain(|(id, _), _| id != hub_node_id);
    }
}

/// Clears only the short-lived WS snapshot coalescing cache so live state changes
/// (such as request start/completion changing `active_in_flight`) push fresh frames immediately
/// without evicting the slower disk/hardware section caches.
pub(crate) fn invalidate_ws_snapshot_cache() {
    if let Ok(mut snap_guard) = ws_snapshot_cache().lock() {
        snap_guard.clear();
    }
}

async fn cached_hardware_matrix_ws(st: &DaemonState) -> Value {
    let hub_id = st.mesh_hub.identity.node_id.clone();
    if let Ok(guard) = ws_slow_section_cache().lock() {
        if let Some(slot) = guard.get(&hub_id).and_then(|c| c.hardware_matrix.as_ref()) {
            if slot.captured_at.elapsed() < WS_SLOW_SECTION_TTL {
                return slot.value.clone();
            }
        }
    }
    let fresh = hardware_api::hardware_matrix_handler(State(st.clone())).await.0;
    if let Ok(mut guard) = ws_slow_section_cache().lock() {
        guard.entry(hub_id).or_default().hardware_matrix = Some(WsTtlSlot {
            captured_at: Instant::now(),
            value: fresh.clone(),
        });
    }
    fresh
}

async fn cached_engine_updates_ws(st: &DaemonState) -> Value {
    let hub_id = st.mesh_hub.identity.node_id.clone();
    if let Ok(guard) = ws_slow_section_cache().lock() {
        if let Some(slot) = guard.get(&hub_id).and_then(|c| c.engine_updates.as_ref()) {
            if slot.captured_at.elapsed() < Duration::from_secs(12) {
                return slot.value.clone();
            }
        }
    }
    let fresh = engines_updates_handler(
        State(st.clone()),
        Query(EngineUpdatesQuery {
            offline: Some("1".to_string()),
            backend: None,
        }),
    )
    .await
    .0;
    if let Ok(mut guard) = ws_slow_section_cache().lock() {
        guard.entry(hub_id).or_default().engine_updates = Some(WsTtlSlot {
            captured_at: Instant::now(),
            value: fresh.clone(),
        });
    }
    fresh
}

async fn cached_horizon_kv_ws(st: &DaemonState) -> Value {
    let hub_id = st.mesh_hub.identity.node_id.clone();
    if let Ok(guard) = ws_slow_section_cache().lock() {
        if let Some(slot) = guard.get(&hub_id).and_then(|c| c.horizon_kv.as_ref()) {
            if slot.captured_at.elapsed() < WS_SLOW_SECTION_TTL {
                return slot.value.clone();
            }
        }
    }
    let fresh = horizon_kv_status_handler(State(st.clone())).await.0;
    if let Ok(mut guard) = ws_slow_section_cache().lock() {
        guard.entry(hub_id).or_default().horizon_kv = Some(WsTtlSlot {
            captured_at: Instant::now(),
            value: fresh.clone(),
        });
    }
    fresh
}

async fn cached_kv_sessions_ws(st: &DaemonState) -> Value {
    let hub_id = st.mesh_hub.identity.node_id.clone();
    if let Ok(guard) = ws_slow_section_cache().lock() {
        if let Some(slot) = guard.get(&hub_id).and_then(|c| c.kv_sessions.as_ref()) {
            if slot.captured_at.elapsed() < WS_SLOW_SECTION_TTL {
                return slot.value.clone();
            }
        }
    }
    let fresh = kv_sessions_list_handler(State(st.clone())).await.0;
    if let Ok(mut guard) = ws_slow_section_cache().lock() {
        guard.entry(hub_id).or_default().kv_sessions = Some(WsTtlSlot {
            captured_at: Instant::now(),
            value: fresh.clone(),
        });
    }
    fresh
}

async fn build_ws_snapshot_json(st: &DaemonState, scope: WsTelemetryScope) -> Value {
    match scope {
        WsTelemetryScope::Tray => {
            let cs = global_compute_state_handler(State(st.clone())).await.0;
            json!({
                "type": "snapshot",
                "scope": scope.as_str(),
                "emitted_at_epoch_ms": crate::now_epoch_ms(),
                "compute_state": cs,
            })
        }
        WsTelemetryScope::Studio => {
            // Stream live engine build + skew state directly on WS alongside real-time telemetry;
            // raw signed join tickets remain on-demand from /v1/rustmesh/mesh/ticket.
            let (cs, diag, peers, patrol, inv, notifs, bench, skv, hw_mat, oob_prof, fleet_models, eng_upd, hkv, kv_sess) = tokio::join!(
                global_compute_state_handler(State(st.clone())),
                cluster_diagnostics_handler(State(st.clone())),
                mesh_peers_handler(State(st.clone())),
                patrol_state_handler(State(st.clone())),
                peers_inventory_handler(State(st.clone()), Query(InventoryQuery::default())),
                operator_notifications_handler(State(st.clone())),
                v2_features::cluster_benchmark_last_handler(State(st.clone())),
                v2_features::sticky_kv_slots_handler(State(st.clone())),
                cached_hardware_matrix_ws(st),
                oob_profiles_get_handler(State(st.clone())),
                v2_features::models_fleet_handler(State(st.clone())),
                cached_engine_updates_ws(st),
                cached_horizon_kv_ws(st),
                cached_kv_sessions_ws(st),
            );
            json!({
                "type": "snapshot",
                "scope": scope.as_str(),
                "emitted_at_epoch_ms": crate::now_epoch_ms(),
                "compute_state": cs.0,
                "diagnostics": diag.0,
                "peers": peers.0,
                "ticket_endpoint": "/v1/rustmesh/mesh/ticket",
                "patrol": patrol.0,
                "inventory": inv.0,
                "notifications": notifs.0,
                "benchmark": bench.0,
                "sticky_kv": skv.0,
                "horizon_kv": hkv,
                "kv_sessions": kv_sess,
                "hardware_matrix": hw_mat,
                "oob_profiles": oob_prof.0,
                "fleet_models": fleet_models.0,
                "engine_updates": eng_upd,
                "runtime_telemetry": st.runtime_telemetry.full_report_json(),
            })
        }
    }
}

type WsSnapshotCacheMap = HashMap<(String, WsTelemetryScope), (Instant, String)>;

fn ws_snapshot_cache() -> &'static Mutex<WsSnapshotCacheMap> {
    static CACHE: OnceLock<Mutex<WsSnapshotCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

type WsSingleflightMap = HashMap<(String, WsTelemetryScope), std::sync::Arc<tokio::sync::Mutex<()>>>;

fn ws_snapshot_singleflight(
    key: &(String, WsTelemetryScope),
) -> std::sync::Arc<tokio::sync::Mutex<()>> {
    static FLIGHTS: OnceLock<Mutex<WsSingleflightMap>> = OnceLock::new();
    let map = FLIGHTS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() > 64 {
        guard.retain(|_, lock| std::sync::Arc::strong_count(lock) > 1);
    }
    guard
        .entry(key.clone())
        .or_insert_with(|| std::sync::Arc::new(tokio::sync::Mutex::new(())))
        .clone()
}

async fn build_coalesced_snapshot_text(
    st: &DaemonState,
    scope: WsTelemetryScope,
    bypass_cache: bool,
) -> Option<String> {
    let key = (st.mesh_hub.identity.node_id.clone(), scope);
    if !bypass_cache {
        if let Ok(guard) = ws_snapshot_cache().lock() {
            if let Some((ts, cached)) = guard.get(&key) {
                if ts.elapsed() < Duration::from_millis(50) {
                    return Some(cached.clone());
                }
            }
        }
    }
    let flight_lock = ws_snapshot_singleflight(&key);
    let _singleflight = flight_lock.lock().await;
    if !bypass_cache {
        if let Ok(guard) = ws_snapshot_cache().lock() {
            if let Some((ts, cached)) = guard.get(&key) {
                if ts.elapsed() < Duration::from_millis(50) {
                    return Some(cached.clone());
                }
            }
        }
    }
    let payload = build_ws_snapshot_json(st, scope).await;
    let txt = serde_json::to_string(&payload).ok()?;
    if let Ok(mut guard) = ws_snapshot_cache().lock() {
        if guard.len() > 32 {
            guard.retain(|_, (ts, _)| ts.elapsed() < Duration::from_secs(10));
        }
        guard.insert(key, (Instant::now(), txt.clone()));
    }
    Some(txt)
}

async fn send_snapshot(
    socket: &mut WebSocket,
    st: &DaemonState,
    scope: WsTelemetryScope,
    bypass_cache: bool,
) -> bool {
    let Some(txt) = build_coalesced_snapshot_text(st, scope, bypass_cache).await else {
        return true;
    };
    socket.send(Message::Text(txt.into())).await.is_ok()
}

async fn serve_ws_client(mut socket: WebSocket, st: DaemonState, scope: WsTelemetryScope) {
    let mut tel_rx = st.telemetry_rx.clone();
    let _ = tel_rx.borrow_and_update();
    let mut ws_rx = st.ws_notify.subscribe();

    if !send_snapshot(&mut socket, &st, scope, false).await {
        return;
    }

    let mut live_tick = tokio::time::interval(std::time::Duration::from_millis(250));
    live_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    live_tick.tick().await; // consume immediate tick (initial snapshot already pushed above)

    let mut ping_tick = tokio::time::interval(std::time::Duration::from_secs(10));
    ping_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ping_tick.tick().await;
    let mut last_client_refresh: Option<Instant> = None;

    loop {
        tokio::select! {
            _ = live_tick.tick() => {
                if !send_snapshot(&mut socket, &st, scope, false).await {
                    break;
                }
            }
            _ = ping_tick.tick() => {
                if socket.send(Message::Ping(Vec::new().into())).await.is_err() {
                    break;
                }
            }
            changed = tel_rx.changed() => {
                if changed.is_err() {
                    break;
                }
                // Share a recent snapshot across subscribers to avoid repeating
                // diagnostics and model inventory work for the same telemetry tick.
                if !send_snapshot(&mut socket, &st, scope, false).await {
                    break;
                }
            }
            notified = ws_rx.recv() => {
                match notified {
                    Ok(()) | Err(RecvError::Lagged(_)) => {
                        // Peer heartbeats, worker samples and request progress share
                        // this bus. They never change the staged engine on disk.
                        // Coalesce simultaneous notifications across subscribers.
                        if !send_snapshot(&mut socket, &st, scope, false).await {
                            break;
                        }
                    }
                    Err(RecvError::Closed) => break,
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Text(txt))) => {
                        let trimmed = txt.trim();
                        if trimmed.eq_ignore_ascii_case("refresh") || trimmed.contains("refresh") {
                            let allow_bypass = last_client_refresh
                                .is_none_or(|ts| ts.elapsed() >= Duration::from_millis(250));
                            if allow_bypass {
                                last_client_refresh = Some(Instant::now());
                                invalidate_ws_slow_section_cache(&st.mesh_hub.identity.node_id);
                                crate::v2_features::invalidate_local_gguf_scan_cache();
                                crate::process_supervisor::invalidate_freetoken_sidecar_caches();
                            }
                            if !send_snapshot(&mut socket, &st, scope, allow_bypass).await {
                                break;
                            }
                        }
                    }
                    Some(Ok(Message::Ping(bytes))) => {
                        if socket.send(Message::Pong(bytes)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(_)) => {}
                    Some(Err(_)) => break,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message as ClientMsg;

    #[tokio::test]
    async fn ws_push_streams_live_snapshots_for_studio_and_tray() {
        let (addr, _client, _hub) = crate::tests_spawn_ws_server().await;
        for (scope, required_key) in [("studio", "oob_profiles"), ("tray", "compute_state")] {
            let url = format!("ws://{addr}/v1/rustmesh/ws?scope={scope}");
            let (mut ws, _) = tokio_tungstenite::connect_async(&url)
                .await
                .expect("connect ws telemetry stream");
            let first = ws
                .next()
                .await
                .expect("initial pushed snapshot frame")
                .expect("valid ws text message");
            let first_val: Value =
                serde_json::from_str(&first.into_text().expect("text frame")).expect("valid json");
            assert_eq!(first_val["type"], json!("snapshot"));
            assert_eq!(first_val["scope"], json!(scope));
            assert!(
                first_val.get(required_key).is_some(),
                "scope={scope} missing key={required_key}"
            );

            ws.send(ClientMsg::Text("refresh".into()))
                .await
                .expect("send refresh command");
            let second = ws
                .next()
                .await
                .expect("refresh pushed snapshot frame")
                .expect("valid refresh message");
            let second_val: Value =
                serde_json::from_str(&second.into_text().expect("text frame")).expect("valid json");
            assert_eq!(second_val["type"], json!("snapshot"));
            assert_eq!(second_val["scope"], json!(scope));
            let _ = ws.close(None).await;
        }
    }

    #[tokio::test]
    async fn ws_rejects_unsupported_scopes_before_upgrade() {
        let (addr, _client, _hub) = crate::tests_spawn_ws_server().await;
        for scope in ["console", "unknown", ""] {
            let url = format!("ws://{addr}/v1/rustmesh/ws?scope={scope}");
            let result = tokio::time::timeout(
                Duration::from_secs(3), tokio_tungstenite::connect_async(&url),
            ).await.expect("scope rejected before timeout");
            match result {
                Err(tokio_tungstenite::tungstenite::Error::Http(response)) => {
                    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                    let body: Value = serde_json::from_slice(
                        response.body().as_deref().expect("scope error body"),
                    )
                        .expect("scope error JSON");
                    assert_eq!(body["error"], "Unknown telemetry scope. Use studio or tray.");
                }
                other => panic!("Unsupported scope unexpectedly upgraded or failed without HTTP 400: {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn ws_push_automatically_streams_periodic_live_updates_without_refresh() {
        let (addr, _client, _hub) = crate::tests_spawn_ws_server().await;
        let url = format!("ws://{addr}/v1/rustmesh/ws?scope=studio");
        let (mut ws, _) = tokio_tungstenite::connect_async(&url)
            .await
            .expect("connect ws telemetry stream");

        let first = tokio::time::timeout(std::time::Duration::from_secs(3), ws.next())
            .await
            .expect("initial frame arrived in time")
            .expect("initial frame exists")
            .expect("initial frame ok");
        let first_val: Value =
            serde_json::from_str(&first.into_text().expect("text")).expect("json");
        assert_eq!(first_val["type"], json!("snapshot"));

        // Do NOT send "refresh": the daemon must push a fresh snapshot automatically within 3.5s
        let second = tokio::time::timeout(std::time::Duration::from_secs(4), ws.next())
            .await
            .expect("automatic periodic snapshot pushed without refresh")
            .expect("periodic frame exists")
            .expect("periodic frame ok");
        let second_val: Value =
            serde_json::from_str(&second.into_text().expect("text")).expect("json");
        assert_eq!(second_val["type"], json!("snapshot"));
        assert_ne!(
            first_val["compute_state"]["checked_at_utc"],
            second_val["compute_state"]["checked_at_utc"],
            "periodic push must advance compute_state.checked_at_utc automatically"
        );
        let _ = ws.close(None).await;
    }
}
