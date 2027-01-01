//! Non-blocking WebSocket push telemetry client & local `rustmesh-daemon` lifecycle controller
//! for RustMesh Studio (`tokio-tungstenite` persistent `/v1/rustmesh/ws?scope=studio` stream ->
//! `std::sync::Mutex` snapshot + audit log + live in-flight action progress & outcome banners).

mod actions;

pub use actions::{
    compute_live_in_flight, open_github_release_url, receive_one_ws_snapshot, AppUpdateInfo,
};
#[cfg(test)]
pub use actions::{
    apply_ws_snapshot, build_ws_url_with_key, is_safe_github_release_url, select_action_timeout,
};

use std::collections::VecDeque;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio_tungstenite::tungstenite::Message as WsMessage;

use crate::deploy::DaemonLaunchConfig;
use actions::{
    apply_fresh_ws_snapshot, connect_authenticated_ws, execute_check_app_updates,
    execute_check_engine_updates_quiet, execute_post_action, execute_usb_kit_sync, mark_offline,
    push_audit, read_effective_api_key, request_ui_repaint, set_outcome, set_toast,
};

#[derive(Debug, Clone)]
pub struct AuditLogEntry {
    pub timestamp_utc: String,
    pub method: String,
    pub path: String,
    pub status: String,
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct InFlightAction {
    pub id: u64,
    pub label: String,
    pub path: String,
    pub started_at: Instant,
}

#[derive(Debug, Clone)]
pub struct ActionOutcomeBanner {
    pub label: String,
    pub path: String,
    pub ok: bool,
    pub verified_state: String, // "verified" | "dispatched_pending" | "failed"
    pub message: String,
    pub finished_at: Instant,
}

#[derive(Debug, Clone, Default)]
pub struct ClusterLiveSnapshot {
    pub online: bool,
    pub last_sync_utc: String,
    pub last_ws_frame_at: Option<Instant>,
    pub last_ws_epoch_ms: Option<u64>,
    /// Changes at every successful stream connection, including fast reconnects.
    pub ws_connection_generation: u64,
    pub last_error: Option<String>,
    pub compute_state: Value,
    pub diagnostics: Value,
    pub peers: Value,
    pub ticket: Value,
    pub patrol: Value,
    pub inventory: Value,
    pub notifications: Value,
    pub benchmark: Value,
    pub sticky_kv: Value,
    pub horizon_kv: Value,
    pub kv_sessions: Value,
    pub hardware_matrix: Value,
    pub oob_profiles: Value,
    pub fleet_models: Value,
    pub engine_updates: Value,
    pub app_updates: Value,
    pub runtime_telemetry: Value,
    pub moe_plan: Value,
    pub last_pair_code: Value,
    pub last_minted_token: Value,
    pub last_usb_sync: Option<String>,
    /// Current accepted measurements. Histories contain previous valid samples only.
    pub current_vram_gb: Option<f32>,
    pub current_ram_gb: Option<f32>,
    pub current_power_w: Option<f32>,
    pub current_rtt_ms: Option<f32>,
    pub current_decode_tok_s: Option<f32>,
    pub current_in_flight: Option<u64>,
    pub current_hub_temp_c: Option<f32>,
    pub current_hub_gpu_util_pct: Option<u64>,
    pub current_mesh_traffic_kbps: Option<f32>,
    pub vram_history_gb: Vec<f32>,
    pub ram_history_gb: Vec<f32>,
    pub power_history_w: Vec<f32>,
    pub rtt_history_ms: Vec<f32>,
    pub decode_tok_s_history: Vec<f32>,
    pub in_flight_history: Vec<f32>,
    pub hub_temp_history_c: Vec<f32>,
    pub mesh_traffic_history_kbps: Vec<f32>,
    pub peer_prev_quic_bytes: std::collections::BTreeMap<String, (u64, Instant)>,
    pub peer_live_bps: std::collections::BTreeMap<String, f64>,
}

#[derive(Debug, Clone)]
pub enum StudioAction {
    SilentRefresh,
    ReconnectWs,
    CheckEngineUpdatesQuiet,
    CheckAppUpdates {
        force: bool,
    },
    SyncUsbKit {
        raw_ticket: String,
        custom_dir: Option<String>,
    },
    PostJson {
        label: String,
        path: String,
        body: Value,
        headers: Vec<(String, String)>,
    },
}

#[derive(Debug)]
enum InternalAction {
    Public(StudioAction, Option<u64>),
}

#[derive(Clone)]
struct Completion {
    path: String,
    label: String,
    started: Instant,
    ok: bool,
    state: String,
}

type Recent = Arc<Mutex<VecDeque<Completion>>>;

fn finish_operation(
    local: &Mutex<Option<ActionOutcomeBanner>>,
    banner: &Mutex<Option<ActionOutcomeBanner>>,
    recent: &Recent,
    pending: &Mutex<Vec<InFlightAction>>,
    id: Option<u64>,
) {
    let Some(result) = local.lock().ok().and_then(|mut value| value.take()) else { return };
    let started = pending.lock().ok().and_then(|ops| {
        ops.iter().find(|op| Some(op.id) == id).map(|op| op.started_at)
    });
    if let (Some(started), Ok(mut list)) = (started, recent.lock()) {
        list.push_front(Completion {
            path: result.path.clone(), label: result.label.clone(), started,
            ok: result.ok, state: result.verified_state.clone(),
        });
        list.truncate(32);
    }
    if let Ok(mut latest) = banner.lock() {
        *latest = Some(result);
    }
}

pub struct StudioBackend {
    pub base_url: String,
    base_url_live: Arc<Mutex<String>>,
    ui_ctx: Arc<OnceLock<egui::Context>>,
    pub(crate) tasks: Arc<OnceLock<tokio::runtime::Handle>>,
    pub snapshot: Arc<Mutex<Arc<ClusterLiveSnapshot>>>,
    pub audit_log: Arc<Mutex<VecDeque<AuditLogEntry>>>,
    pub last_toast: Arc<Mutex<Option<(String, Instant)>>>,
    pub in_flight: Arc<Mutex<Vec<InFlightAction>>>,
    pub last_outcome: Arc<Mutex<Option<ActionOutcomeBanner>>>,
    recent: Recent,
    pub session_api_key: Arc<Mutex<Option<String>>>,
    next_op_id: AtomicU64,
    action_tx: tokio::sync::mpsc::UnboundedSender<InternalAction>,
    owned_daemon: Mutex<Option<Child>>,
}

impl StudioBackend {
    pub(crate) fn egui_context(&self) -> Option<egui::Context> {
        self.ui_ctx.get().cloned()
    }

    #[cfg(test)]
    pub fn start_inert(base_url: String) -> Self {
        let (action_tx, _rx) = tokio::sync::mpsc::unbounded_channel::<InternalAction>();
        let clean = base_url.trim_end_matches('/').to_string();
        Self {
            base_url,
            base_url_live: Arc::new(Mutex::new(clean)),
            ui_ctx: Arc::new(OnceLock::new()),
            tasks: Arc::new(OnceLock::new()),
            snapshot: Arc::new(Mutex::new(Arc::new(ClusterLiveSnapshot::default()))),
            audit_log: Arc::new(Mutex::new(VecDeque::with_capacity(16))),
            last_toast: Arc::new(Mutex::new(None)),
            in_flight: Arc::new(Mutex::new(Vec::new())),
            last_outcome: Arc::new(Mutex::new(None)),
            recent: Default::default(),
            session_api_key: Arc::new(Mutex::new(None)),
            next_op_id: AtomicU64::new(1),
            action_tx,
            owned_daemon: Mutex::new(None),
        }
    }

    pub fn attach_egui_context(&self, ctx: egui::Context) {
        let _ = self.ui_ctx.set(ctx);
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn set_base_url(&mut self, new_base_url: String) {
        let cleaned = new_base_url.trim().trim_end_matches('/').to_string();
        if cleaned.is_empty() {
            return;
        }
        self.base_url = cleaned.clone();
        if let Ok(mut g) = self.base_url_live.lock() {
            *g = cleaned;
        }
        // Immediately clear stale state from the previous Hub so nodes never bleed across endpoints
        if let Ok(mut s) = self.snapshot.lock() {
            *s = Arc::new(ClusterLiveSnapshot::default());
        }
        let _ = self
            .action_tx
            .send(InternalAction::Public(StudioAction::ReconnectWs, None));
        request_ui_repaint(&self.ui_ctx);
    }

    pub fn start(base_url: String) -> Self {
        let snapshot = Arc::new(Mutex::new(Arc::new(ClusterLiveSnapshot::default())));
        let audit_log = Arc::new(Mutex::new(VecDeque::with_capacity(64)));
        let last_toast = Arc::new(Mutex::new(None));
        let in_flight = Arc::new(Mutex::new(Vec::new()));
        let last_outcome = Arc::new(Mutex::new(None));
        let recent = Recent::default();
        let receipts = recent.clone();
        let initial_env_key = std::env::var("RUSTMESH_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let session_api_key = Arc::new(Mutex::new(initial_env_key));
        let base_url_live = Arc::new(Mutex::new(base_url.trim_end_matches('/').to_string()));
        let ui_ctx = Arc::new(OnceLock::new());
        let tasks = Arc::new(OnceLock::new());
        let runtime = Arc::clone(&tasks);
        let (action_tx, mut action_rx) = tokio::sync::mpsc::unbounded_channel::<InternalAction>();
        let action_tx_loop = action_tx.clone();

        let snap_c = Arc::clone(&snapshot);
        let log_c = Arc::clone(&audit_log);
        let inflight_c = Arc::clone(&in_flight);
        let outcome_c = Arc::clone(&last_outcome);
        let key_c = Arc::clone(&session_api_key);
        let base_live_c = Arc::clone(&base_url_live);
        let ctx_c = Arc::clone(&ui_ctx);

        std::thread::spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
            else {
                return;
            };
            let _ = runtime.set(rt.handle().clone());
            rt.block_on(async move {
                let client = reqwest::Client::builder()
                    .connect_timeout(Duration::from_secs(4))
                    .timeout(Duration::from_secs(900))
                    .build()
                    .unwrap_or_else(|_| reqwest::Client::new());

                let mut backoff_ms = 1_000u64;
                let mut passive_app_update_checked_base: Option<String> = None;

                loop {
                    let base_c = base_live_c
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_else(|_| "http://127.0.0.1:11435".to_string());
                    let active_key = read_effective_api_key(&key_c);
                    match tokio::time::timeout(
                        Duration::from_secs(4),
                        connect_authenticated_ws(&base_c, "studio", active_key.as_deref()),
                    )
                    .await
                    {
                        Ok(Ok(ws_stream)) => {
                            backoff_ms = 500;
                            if let Ok(mut guard) = snap_c.lock() {
                                let snapshot = Arc::make_mut(&mut *guard);
                                snapshot.ws_connection_generation =
                                    snapshot.ws_connection_generation.wrapping_add(1);
                            }
                            {
                                let t_client = client.clone();
                                let t_url = format!("{base_c}/v1/rustmesh/mesh/ticket");
                                let t_snap = Arc::clone(&snap_c);
                                let t_key = Arc::clone(&key_c);
                                let t_ctx = Arc::clone(&ctx_c);
                                let e_client = client.clone();
                                let e_base = base_c.clone();
                                let e_snap = Arc::clone(&snap_c);
                                let e_key = Arc::clone(&key_c);
                                let e_ctx = Arc::clone(&ctx_c);
                                tokio::spawn(async move {
                                    let mut req = t_client.get(&t_url).timeout(Duration::from_secs(5));
                                    if let Some(key) = read_effective_api_key(&t_key) {
                                        req = req.header("x-api-key", key);
                                    }
                                    if let Ok(resp) = req.send().await {
                                        if let Ok(val) = resp.json::<Value>().await {
                                            if let Ok(mut s) = t_snap.lock() {
                                                Arc::make_mut(&mut *s).ticket = val;
                                            }
                                            request_ui_repaint(&t_ctx);
                                        }
                                    }
                                });
                                tokio::spawn(async move {
                                    execute_check_engine_updates_quiet(
                                        &e_client, &e_base, &e_snap, &e_key,
                                    )
                                    .await;
                                    request_ui_repaint(&e_ctx);
                                });
                                if passive_app_update_checked_base.as_deref() != Some(base_c.as_str()) {
                                    passive_app_update_checked_base = Some(base_c.clone());
                                    let u_client = client.clone();
                                    let u_base = base_c.clone();
                                    let u_snap = Arc::clone(&snap_c);
                                    let u_key = Arc::clone(&key_c);
                                    let u_ctx = Arc::clone(&ctx_c);
                                    tokio::spawn(async move {
                                        execute_check_app_updates(
                                            &u_client, &u_base, &u_snap, None, None, &u_key, false,
                                        )
                                        .await;
                                        request_ui_repaint(&u_ctx);
                                    });
                                }
                            }
                            let (mut ws_sink, mut ws_read) = ws_stream.split();
                            let mut last_frame_at = tokio::time::Instant::now();
                            let mut last_snapshot_at = tokio::time::Instant::now();
                            let mut watchdog = tokio::time::interval(Duration::from_secs(1));
                            watchdog.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                            watchdog.tick().await;
                            loop {
                                tokio::select! {
                                    _ = watchdog.tick() => {
                                        if last_snapshot_at.elapsed() >= Duration::from_secs(15) {
                                            mark_offline(&snap_c, "Telemetry stalled; reconnecting".to_string());
                                            request_ui_repaint(&ctx_c);
                                            break;
                                        }
                                        let idle = last_frame_at.elapsed();
                                        if idle >= Duration::from_secs(45) {
                                            mark_offline(&snap_c, "Live stream stalled; auto-reconnecting".to_string());
                                            request_ui_repaint(&ctx_c);
                                            break;
                                        }
                                        if idle >= Duration::from_secs(25)
                                            && ws_sink.send(WsMessage::Ping(Vec::new().into())).await.is_err()
                                        {
                                            mark_offline(&snap_c, "Live stream unreachable; auto-reconnecting".to_string());
                                            request_ui_repaint(&ctx_c);
                                            break;
                                        }
                                    }
                                    incoming = ws_read.next() => {
                                        match incoming {
                                            Some(Ok(WsMessage::Text(txt))) => {
                                                last_frame_at = tokio::time::Instant::now();
                                                if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                                                    if base_live_c.lock().is_ok_and(|base| *base != base_c) {
                                                        break;
                                                    }
                                                    if apply_fresh_ws_snapshot(&snap_c, &v) {
                                                        last_snapshot_at = tokio::time::Instant::now();
                                                    }
                                                    request_ui_repaint(&ctx_c);
                                                }
                                            }
                                            Some(Ok(WsMessage::Ping(bytes))) => {
                                                last_frame_at = tokio::time::Instant::now();
                                                if ws_sink.send(WsMessage::Pong(bytes)).await.is_err() {
                                                    break;
                                                }
                                            }
                                            Some(Ok(WsMessage::Pong(_))) => {
                                                last_frame_at = tokio::time::Instant::now();
                                            }
                                            Some(Ok(WsMessage::Close(_))) | None | Some(Err(_)) => {
                                                mark_offline(&snap_c, "WebSocket stream closed; reconnecting".to_string());
                                                request_ui_repaint(&ctx_c);
                                                break;
                                            }
                                            Some(Ok(_)) => {
                                                last_frame_at = tokio::time::Instant::now();
                                            }
                                        }
                                    }
                                    Some(InternalAction::Public(act, op_id)) = action_rx.recv() => {
                                        match act {
                                            StudioAction::SilentRefresh => {
                                                if ws_sink.send(WsMessage::Text("refresh".into())).await.is_err() {
                                                    break;
                                                }
                                            }
                                            StudioAction::ReconnectWs => {
                                                let _ = ws_sink.close().await;
                                                break;
                                            }
                                            StudioAction::CheckEngineUpdatesQuiet => {
                                                let c = client.clone();
                                                let b = base_c.clone();
                                                let s = Arc::clone(&snap_c);
                                                let k = Arc::clone(&key_c);
                                                let cx = Arc::clone(&ctx_c);
                                                tokio::spawn(async move {
                                                    execute_check_engine_updates_quiet(&c, &b, &s, &k).await;
                                                    request_ui_repaint(&cx);
                                                });
                                            }
                                            StudioAction::CheckAppUpdates { force } => {
                                                let c = client.clone();
                                                let b = base_c.clone();
                                                let s = Arc::clone(&snap_c);
                                                let l = Arc::clone(&log_c);
                                                let inf = Arc::clone(&inflight_c);
                                                let banner = Arc::clone(&outcome_c);
                                                let recent = Arc::clone(&receipts);
                                                let out = Arc::new(Mutex::new(None));
                                                let k = Arc::clone(&key_c);
                                                let cx = Arc::clone(&ctx_c);
                                                tokio::spawn(async move {
                                                    execute_check_app_updates(
                                                        &c,
                                                        &b,
                                                        &s,
                                                        if force { Some(&l) } else { None },
                                                        if force { Some(&out) } else { None },
                                                        &k,
                                                        force,
                                                    )
                                                    .await;
                                                    if force {
                                                        finish_operation(&out, &banner, &recent, &inf, op_id);
                                                    }
                                                    clear_in_flight(&inf, op_id);
                                                    request_ui_repaint(&cx);
                                                });
                                            }
                                            StudioAction::SyncUsbKit { raw_ticket, custom_dir } => {
                                                let s = Arc::clone(&snap_c);
                                                let l = Arc::clone(&log_c);
                                                let inf = Arc::clone(&inflight_c);
                                                let out = Arc::clone(&outcome_c);
                                                let cx = Arc::clone(&ctx_c);
                                                tokio::spawn(async move {
                                                    execute_usb_kit_sync(raw_ticket, custom_dir, &s, &l, &out).await;
                                                    clear_in_flight(&inf, op_id);
                                                    request_ui_repaint(&cx);
                                                });
                                            }
                                            StudioAction::PostJson { label, path, body, headers } => {
                                                let c = client.clone();
                                                let b = base_c.clone();
                                                let s = Arc::clone(&snap_c);
                                                let l = Arc::clone(&log_c);
                                                let inf = Arc::clone(&inflight_c);
                                                let banner = Arc::clone(&outcome_c);
                                                let recent = Arc::clone(&receipts);
                                                let out = Arc::new(Mutex::new(None));
                                                let k = Arc::clone(&key_c);
                                                let tx_after = action_tx_loop.clone();
                                                let cx = Arc::clone(&ctx_c);
                                                tokio::spawn(async move {
                                                    let is_eng_upg = path == "/v1/rustmesh/engines/upgrade";
                                                    let adopted_admin_key = execute_post_action(
                                                        &c,
                                                        &b,
                                                        &s,
                                                        &l,
                                                        &out,
                                                        &k,
                                                        &label,
                                                        &path,
                                                        body,
                                                        headers,
                                                    )
                                                    .await;
                                                    finish_operation(&out, &banner, &recent, &inf, op_id);
                                                    clear_in_flight(&inf, op_id);
                                                    request_ui_repaint(&cx);
                                                    if adopted_admin_key {
                                                        let _ = tx_after.send(InternalAction::Public(
                                                            StudioAction::ReconnectWs,
                                                            None,
                                                        ));
                                                    } else {
                                                        let _ = tx_after.send(InternalAction::Public(
                                                            StudioAction::SilentRefresh,
                                                            None,
                                                        ));
                                                    }
                                                    if is_eng_upg {
                                                        let _ = tx_after.send(InternalAction::Public(
                                                            StudioAction::CheckEngineUpdatesQuiet,
                                                            None,
                                                        ));
                                                    }
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                            if snap_c.lock().is_ok_and(|s| s.online) {
                                mark_offline(&snap_c, "Telemetry disconnected; reconnecting".to_string());
                                request_ui_repaint(&ctx_c);
                            }
                        }
                        other => {
                            let err_msg = match other {
                                Ok(Err(e)) => format!("WebSocket offline ({e})"),
                                _ => "WebSocket connect timed out; retrying".to_string(),
                            };
                            mark_offline(&snap_c, err_msg);
                            request_ui_repaint(&ctx_c);
                            let sleep = tokio::time::sleep(Duration::from_millis(backoff_ms));
                            tokio::pin!(sleep);
                            tokio::select! {
                                _ = &mut sleep => {
                                    backoff_ms = (backoff_ms * 2).min(8_000);
                                }
                                Some(InternalAction::Public(act, op_id)) = action_rx.recv() => {
                                    match act {
                                        StudioAction::SilentRefresh | StudioAction::ReconnectWs => {
                                            backoff_ms = 250;
                                        }
                                        StudioAction::CheckEngineUpdatesQuiet => {
                                            let c = client.clone();
                                            let b = base_c.clone();
                                            let s = Arc::clone(&snap_c);
                                            let k = Arc::clone(&key_c);
                                            let cx = Arc::clone(&ctx_c);
                                            tokio::spawn(async move {
                                                execute_check_engine_updates_quiet(&c, &b, &s, &k).await;
                                                request_ui_repaint(&cx);
                                            });
                                        }
                                        StudioAction::CheckAppUpdates { force } => {
                                            let c = client.clone();
                                            let b = base_c.clone();
                                            let s = Arc::clone(&snap_c);
                                            let l = Arc::clone(&log_c);
                                            let inf = Arc::clone(&inflight_c);
                                            let banner = Arc::clone(&outcome_c);
                                            let recent = Arc::clone(&receipts);
                                            let out = Arc::new(Mutex::new(None));
                                            let k = Arc::clone(&key_c);
                                            let cx = Arc::clone(&ctx_c);
                                            tokio::spawn(async move {
                                                execute_check_app_updates(
                                                    &c,
                                                    &b,
                                                    &s,
                                                    if force { Some(&l) } else { None },
                                                    if force { Some(&out) } else { None },
                                                    &k,
                                                    force,
                                                )
                                                .await;
                                                if force {
                                                    finish_operation(&out, &banner, &recent, &inf, op_id);
                                                }
                                                clear_in_flight(&inf, op_id);
                                                request_ui_repaint(&cx);
                                            });
                                        }
                                        StudioAction::SyncUsbKit { raw_ticket, custom_dir } => {
                                            let s = Arc::clone(&snap_c);
                                            let l = Arc::clone(&log_c);
                                            let inf = Arc::clone(&inflight_c);
                                            let out = Arc::clone(&outcome_c);
                                            let cx = Arc::clone(&ctx_c);
                                            tokio::spawn(async move {
                                                execute_usb_kit_sync(raw_ticket, custom_dir, &s, &l, &out).await;
                                                clear_in_flight(&inf, op_id);
                                                request_ui_repaint(&cx);
                                            });
                                        }
                                        StudioAction::PostJson { label, path, body, headers } => {
                                            let c = client.clone();
                                            let b = base_c.clone();
                                            let s = Arc::clone(&snap_c);
                                            let l = Arc::clone(&log_c);
                                            let inf = Arc::clone(&inflight_c);
                                            let banner = Arc::clone(&outcome_c);
                                            let recent = Arc::clone(&receipts);
                                            let out = Arc::new(Mutex::new(None));
                                            let k = Arc::clone(&key_c);
                                            let cx = Arc::clone(&ctx_c);
                                            tokio::spawn(async move {
                                                let _ = execute_post_action(
                                                    &c,
                                                    &b,
                                                    &s,
                                                    &l,
                                                    &out,
                                                    &k,
                                                    &label,
                                                    &path,
                                                    body,
                                                    headers,
                                                )
                                                .await;
                                                finish_operation(&out, &banner, &recent, &inf, op_id);
                                                clear_in_flight(&inf, op_id);
                                                request_ui_repaint(&cx);
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        });

        Self {
            base_url,
            base_url_live,
            ui_ctx,
            tasks,
            snapshot,
            audit_log,
            last_toast,
            in_flight,
            last_outcome,
            recent,
            session_api_key,
            next_op_id: AtomicU64::new(1),
            action_tx,
            owned_daemon: Mutex::new(None),
        }
    }

    pub fn dispatch(&self, action: StudioAction) {
        let tracked_meta: Option<(String, String)> = match &action {
            StudioAction::SyncUsbKit { .. } => {
                Some(("Write Portable USB Kit".to_string(), "usb-kit-sync".to_string()))
            }
            StudioAction::PostJson { label, path, .. } => Some((label.clone(), path.clone())),
            StudioAction::CheckAppUpdates { force } => {
                if *force {
                    Some((
                        "Check for App Updates".to_string(),
                        "/v1/rustmesh/app/updates".to_string(),
                    ))
                } else {
                    None
                }
            }
            StudioAction::SilentRefresh
            | StudioAction::ReconnectWs
            | StudioAction::CheckEngineUpdatesQuiet => None,
        };
        let op_id = tracked_meta.map(|(label, path)| {
            let id = self.next_op_id.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut g) = self.in_flight.lock() {
                g.push(InFlightAction {
                    id,
                    label,
                    path,
                    started_at: Instant::now(),
                });
            }
            id
        });
        if self
            .action_tx
            .send(InternalAction::Public(action, op_id))
            .is_err()
        {
            clear_in_flight(&self.in_flight, op_id);
        } else {
            request_ui_repaint(&self.ui_ctx);
        }
    }

    pub(crate) fn completion_since(&self, path: &str, label: &str, start: Instant) -> Option<(bool, String)> {
        self.recent.lock().ok()?.iter()
            .find(|entry| entry.path == path && entry.label == label && entry.started >= start)
            .map(|entry| (entry.ok, entry.state.clone()))
    }

    pub fn in_flight_snapshot(&self) -> Vec<InFlightAction> {
        self.in_flight
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn is_path_in_flight(&self, path: &str) -> bool {
        self.in_flight
            .lock()
            .map(|g| g.iter().any(|item| item.path == path))
            .unwrap_or(false)
    }

    pub fn last_outcome_snapshot(&self, max_age: Duration) -> Option<ActionOutcomeBanner> {
        self.last_outcome.lock().ok().and_then(|g| {
            g.as_ref()
                .filter(|b| b.finished_at.elapsed() < max_age)
                .cloned()
        })
    }

    pub fn dismiss_last_outcome(&self) {
        if let Ok(mut g) = self.last_outcome.lock() {
            *g = None;
        }
    }

    pub fn clear_last_minted_token(&self) {
        if let Ok(mut guard) = self.snapshot.lock() {
            Arc::make_mut(&mut *guard).last_minted_token = Value::Null;
        }
        request_ui_repaint(&self.ui_ctx);
    }

    pub fn set_session_api_key(&self, key: Option<String>) {
        let cleaned = key
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let has_key = cleaned.is_some();
        if let Ok(mut g) = self.session_api_key.lock() {
            *g = cleaned;
        }
        set_toast(
            &self.last_toast,
            if has_key {
                "Applied Studio Admin API key and reconnecting authenticated session"
            } else {
                "Cleared Studio session API key"
            },
        );
        let _ = self
            .action_tx
            .send(InternalAction::Public(StudioAction::ReconnectWs, None));
    }

    pub fn effective_api_key(&self) -> Option<String> {
        read_effective_api_key(&self.session_api_key)
    }

    pub fn report_ui_error(&self, path: &str, err: &str) {
        push_audit(&self.audit_log, "ERR", path, "FAILED", err);
        set_outcome(&self.last_outcome, "UI Error", path, false, err);
    }

    pub fn record_local_action(&self, label: &str, path: &str, ok: bool, message: &str) {
        push_audit(
            &self.audit_log,
            "APP",
            path,
            if ok { "OK" } else { "FAILED" },
            &format!("{label}: {message}"),
        );
        set_outcome(&self.last_outcome, label, path, ok, message);
        request_ui_repaint(&self.ui_ctx);
    }

    pub fn show_toast(&self, msg: &str) {
        set_toast(&self.last_toast, msg);
        request_ui_repaint(&self.ui_ctx);
    }

    pub fn toast_snapshot(&self, max_age: Duration) -> Option<String> {
        self.last_toast.lock().ok().and_then(|g| {
            g.as_ref()
                .filter(|(_, ts)| ts.elapsed() < max_age)
                .map(|(m, _)| m.clone())
        })
    }

    pub fn start_local_daemon_explicit(&mut self, cfg: &DaemonLaunchConfig) -> Result<u32, String> {
        let resolved_bin = crate::deploy::resolve_hub_binary_path(
            "rustmesh-daemon",
            Some(cfg.binary_path.trim()),
        )
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| cfg.binary_path.trim().to_string());
        let mut cmd = Command::new(&resolved_bin);
        for (k, v) in cfg.env_preview_lines() {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed launching '{}': {e}", resolved_bin))?;
        let pid = child.id();
        if let Ok(mut g) = self.owned_daemon.lock() {
            if let Some(mut old) = g.replace(child) {
                let _ = old.kill();
                let _ = old.wait();
            }
        }
        let bind_trimmed = cfg.http_bind.trim();
        if !bind_trimmed.is_empty() {
            let new_url = if bind_trimmed.starts_with("http://") || bind_trimmed.starts_with("https://") {
                bind_trimmed.to_string()
            } else {
                format!("http://{bind_trimmed}")
            };
            self.set_base_url(new_url);
        }
        push_audit(
            &self.audit_log,
            "PROC",
            &resolved_bin,
            "STARTED",
            &format!("PID {pid} on {} (QUIC {})", cfg.http_bind, cfg.quic_bind),
        );
        set_outcome(
            &self.last_outcome,
            "Start Local Hub",
            &resolved_bin,
            true,
            &format!("Started local Hub daemon (PID {pid})"),
        );
        self.dispatch(StudioAction::SilentRefresh);
        Ok(pid)
    }

    pub fn stop_owned_daemon(&self) -> String {
        if let Ok(mut g) = self.owned_daemon.lock() {
            if let Some(mut child) = g.take() {
                let pid = child.id();
                let _ = child.kill();
                let _ = child.wait();
                push_audit(
                    &self.audit_log,
                    "PROC",
                    "rustmesh-daemon",
                    "STOPPED",
                    &format!("Stopped studio-owned PID {pid}"),
                );
                set_outcome(
                    &self.last_outcome,
                    "Stop Local Hub",
                    "rustmesh-daemon",
                    true,
                    &format!("Stopped studio-owned daemon PID {pid}"),
                );
                return format!("Stopped PID {pid}");
            }
        }
        "Hub is managed externally (Scheduled Task / service).".to_string()
    }

    pub fn has_owned_daemon(&self) -> bool {
        self.owned_daemon
            .lock()
            .ok()
            .and_then(|mut g| g.as_mut().map(|c| matches!(c.try_wait(), Ok(None))))
            .unwrap_or(false)
    }
}

impl Drop for StudioBackend {
    fn drop(&mut self) {
        // Detach cleanly when closing the Studio GUI window so active Hub inference workloads
        // and enrolled QUIC peers stay alive; explicit "Stop Studio-Owned Hub" remains available.
        if let Ok(mut g) = self.owned_daemon.lock() {
            let _ = g.take();
        }
    }
}

fn clear_in_flight(list: &Arc<Mutex<Vec<InFlightAction>>>, op_id: Option<u64>) {
    if let Some(id) = op_id {
        if let Ok(mut g) = list.lock() {
            g.retain(|item| item.id != id);
        }
    }
}
