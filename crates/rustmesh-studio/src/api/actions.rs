//! Async HTTP POST/GET execution, WebSocket snapshot reducer, and USB kit sync helpers for Studio.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use chrono::Local;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message as WsMessage;

use super::{ActionOutcomeBanner, AuditLogEntry, ClusterLiveSnapshot};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AppUpdateInfo {
    pub status: String,
    pub current_version: String,
    pub latest_version: String,
    pub latest_tag: String,
    pub update_available: bool,
    pub release_url: String,
    pub asset_name: String,
    pub message: String,
    pub checked_at_utc: String,
}

impl AppUpdateInfo {
    pub fn from_json(val: &Value) -> Option<Self> {
        let obj = val.as_object()?;
        let has_signal = obj.contains_key("status")
            || obj.contains_key("update_available")
            || obj.contains_key("current_version")
            || obj.contains_key("latest_tag")
            || obj.contains_key("latest_version");
        if !has_signal {
            return None;
        }
        let get_str = |key: &str| -> String {
            obj.get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or_default()
                .to_string()
        };
        let current_raw = get_str("current_version");
        let current_version = if current_raw.is_empty() {
            env!("CARGO_PKG_VERSION").to_string()
        } else {
            current_raw
        };
        let latest_version = get_str("latest_version");
        let latest_tag = get_str("latest_tag");
        let update_available = obj
            .get("update_available")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Some(Self {
            status: get_str("status"),
            current_version,
            latest_version,
            latest_tag,
            update_available,
            release_url: get_str("release_url"),
            asset_name: get_str("asset_name"),
            message: get_str("message"),
            checked_at_utc: get_str("checked_at_utc"),
        })
    }

    pub fn display_current_version(&self) -> String {
        let ver = if self.current_version.trim().is_empty() {
            env!("CARGO_PKG_VERSION")
        } else {
            self.current_version.trim()
        };
        format!("v{}", ver.trim_start_matches(['v', 'V']))
    }

    pub fn display_latest_label(&self) -> Option<String> {
        let tag = self.latest_tag.trim();
        if !tag.is_empty() {
            if tag.starts_with('v') || tag.starts_with('V') {
                return Some(format!("v{}", tag.trim_start_matches(['v', 'V'])));
            }
            return Some(tag.to_string());
        }
        let ver = self.latest_version.trim();
        if !ver.is_empty() {
            return Some(format!("v{}", ver.trim_start_matches(['v', 'V'])));
        }
        None
    }

    pub fn has_safe_github_release_url(&self) -> bool {
        is_safe_github_release_url(&self.release_url)
    }
}

pub fn is_safe_github_release_url(url: &str) -> bool {
    let trimmed = url.trim();
    const PREFIX: &str = "https://github.com/";
    if !trimmed.starts_with(PREFIX) || trimmed.len() <= PREFIX.len() || trimmed.len() > 2048 {
        return false;
    }
    trimmed.bytes().all(|b| {
        b.is_ascii_graphic()
            && !matches!(
                b,
                b'"' | b'\'' | b'<' | b'>' | b'`' | b'\\' | b'^' | b'|' | b';' | b'$' | b'&' | b'(' | b')'
            )
    })
}

pub fn open_github_release_url(url: &str) -> Result<(), String> {
    let trimmed = url.trim();
    if !is_safe_github_release_url(trimmed) {
        return Err("Refused to open release URL outside https://github.com/.".to_string());
    }
    open_url_in_os_browser(trimmed)
}

#[cfg(target_os = "windows")]
fn open_url_in_os_browser(url: &str) -> Result<(), String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: isize,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> isize;
    }

    let op: Vec<u16> = OsStr::new("open").encode_wide().chain(Some(0)).collect();
    let target: Vec<u16> = OsStr::new(url).encode_wide().chain(Some(0)).collect();
    // SAFETY: Standard Win32 ShellExecuteW call with null-terminated UTF-16 strings.
    let rc = unsafe {
        ShellExecuteW(
            0,
            op.as_ptr(),
            target.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            1,
        )
    };
    if rc > 32 {
        Ok(())
    } else {
        Err(format!(
            "Could not launch browser for release notes (ShellExecuteW code {rc})."
        ))
    }
}

#[cfg(target_os = "macos")]
fn open_url_in_os_browser(url: &str) -> Result<(), String> {
    std::process::Command::new("/usr/bin/open")
        .arg(url)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not launch browser for release notes: {e}"))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn open_url_in_os_browser(url: &str) -> Result<(), String> {
    std::process::Command::new("xdg-open")
        .arg(url)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not launch browser for release notes: {e}"))
}

pub(super) fn request_ui_repaint(ctx_cell: &Arc<OnceLock<egui::Context>>) {
    if let Some(ctx) = ctx_cell.get() {
        ctx.request_repaint();
    }
}

pub(super) async fn connect_authenticated_ws(
    base: &str,
    scope: &str,
    api_key: Option<&str>,
) -> Result<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
    tokio_tungstenite::tungstenite::Error,
> {
    let clean_url = build_ws_url_with_key(base, scope, None);
    let mut req = clean_url.into_client_request()?;
    if let Some(key) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(hv) = HeaderValue::from_str(key) {
            req.headers_mut().insert("x-api-key", hv);
        }
    }
    let (stream, _) = tokio_tungstenite::connect_async(req).await?;
    Ok(stream)
}

pub(super) fn read_effective_api_key(session_key: &Arc<Mutex<Option<String>>>) -> Option<String> {
    if let Ok(guard) = session_key.lock() {
        if let Some(ref k) = *guard {
            if !k.trim().is_empty() {
                return Some(k.trim().to_string());
            }
        }
    }
    std::env::var("RUSTMESH_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn build_ws_url_with_key(base: &str, scope: &str, api_key: Option<&str>) -> String {
    let trimmed = base.trim().trim_end_matches('/');
    let ws_base = if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else if trimmed.starts_with("ws://") || trimmed.starts_with("wss://") {
        trimmed.to_string()
    } else {
        format!("ws://{trimmed}")
    };
    if let Some(key) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
        format!("{ws_base}/v1/rustmesh/ws?scope={scope}&api_key={key}")
    } else {
        format!("{ws_base}/v1/rustmesh/ws?scope={scope}")
    }
}

/// Connects to `/v1/rustmesh/ws?scope=studio`, ingests a single pushed snapshot frame,
/// and closes cleanly (used by `--smoke-test` to verify end-to-end WebSocket telemetry).
pub async fn receive_one_ws_snapshot(
    base: &str,
    snap_arc: &Arc<Mutex<Arc<ClusterLiveSnapshot>>>,
) {
    let env_key = std::env::var("RUSTMESH_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let connect_res = tokio::time::timeout(
        Duration::from_secs(3),
        connect_authenticated_ws(base, "studio", env_key.as_deref()),
    )
    .await;
    let Ok(Ok(mut ws_stream)) = connect_res else {
        mark_offline(snap_arc, "WebSocket hub unreachable".to_string());
        return;
    };
    if let Ok(Some(Ok(WsMessage::Text(txt)))) =
        tokio::time::timeout(Duration::from_secs(3), ws_stream.next()).await
    {
        if let Ok(v) = serde_json::from_str::<Value>(&txt) {
            apply_ws_snapshot(snap_arc, &v);
        }
    }
    let _ = ws_stream.close(None).await;
}

pub fn select_action_timeout(path: &str) -> Duration {
    if matches!(
        path,
        "/v1/rustmesh/engines/upgrade"
            | "/v1/rustmesh/operator/advisor/prove"
            | "/v1/rustmesh/operator/advisor/test"
            | "/v1/rustmesh/operator/benchmark"
            | "/v1/rustmesh/operator/chaos-gauntlet"
            | "/v1/rustmesh/benchmark/run"
            | "/v1/rustmesh/models/sync"
            | "/v1/rustmesh/models/hot-swap"
            | "/v1/rustmesh/workers/spawn"
            | "/v1/rustmesh/engines/freetoken/serve"
            | "/v1/rustmesh/engines/magnitude/serve"
            | "/v1/rustmesh/engines/high-concurrency/serve"
            | "/v1/rustmesh/deploy/one-click"
            | "/v1/rustmesh/peers/serve"
            | "/v1/rustmesh/fleet/update"
            | "/v1/rustmesh/mesh/connect-peer"
            | "/v1/rustmesh/app/updates/stage"
            | "/v1/rustmesh/horizon-kv/bench"
    ) {
        Duration::from_secs(900)
    } else {
        Duration::from_secs(180)
    }
}

fn decode_post_action_response(
    code: u16,
    bytes: &[u8],
) -> Result<(Value, &'static str), String> {
    let val: Value = serde_json::from_slice(bytes).map_err(|_| {
        format!("Invalid JSON action response (HTTP {code}). Completion is unconfirmed.")
    })?;
    if val.as_object().is_none_or(|obj| obj.is_empty()) {
        return Err(format!(
            "Missing action result (HTTP {code}). Completion is unconfirmed."
        ));
    }
    let status = val
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let verification = val.pointer("/verification/state").and_then(Value::as_str);
    let has_error = val.get("error").is_some_and(|error| match error {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::String(value) => !value.trim().is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
        Value::Number(_) => true,
    });
    let failed = !(200..300).contains(&code)
        || val.get("ok").and_then(Value::as_bool) != Some(true)
        || has_error
        || matches!(verification, Some("failed_postcondition" | "failed"))
        || status.starts_with("fail")
        || status.starts_with("error")
        || matches!(
            status.as_str(),
            "rejected" | "denied" | "cancelled" | "canceled" | "timeout" | "timed_out"
        );
    let pending = val.get("handshake_verified").and_then(Value::as_bool) == Some(false)
        || matches!(
            status.as_str(),
            "accepted" | "queued" | "scheduled" | "submitted" | "downloading" | "loading"
                | "starting" | "verifying_async" | "pending" | "in_progress" | "dry_run"
        );
    let state = if failed {
        "failed"
    } else if !pending
        && verification == Some("verified")
        && val.pointer("/verification/verified").and_then(Value::as_bool) == Some(true)
    {
        "verified"
    } else {
        "dispatched_pending"
    };
    Ok((val, state))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_post_action(
    client: &reqwest::Client,
    base_c: &str,
    snap_c: &Arc<Mutex<Arc<ClusterLiveSnapshot>>>,
    log_c: &Arc<Mutex<VecDeque<AuditLogEntry>>>,
    outcome_c: &Arc<Mutex<Option<ActionOutcomeBanner>>>,
    session_key_c: &Arc<Mutex<Option<String>>>,
    label: &str,
    path: &str,
    body: Value,
    headers: Vec<(String, String)>,
) -> bool {
    let url = format!("{base_c}{path}");
    let req_timeout = select_action_timeout(path);
    let mut req = client.post(&url).timeout(req_timeout).json(&body);
    if let Some(key) = read_effective_api_key(session_key_c) {
        req = req.header("x-api-key", key);
    }
    for (k, v) in headers {
        req = req.header(k, v);
    }
    let mut adopted_admin_key = false;
    match req.send().await {
        Ok(resp) => {
            let code = resp.status().as_u16();
            let decoded = match resp.bytes().await {
                Ok(bytes) => decode_post_action_response(code, &bytes),
                Err(_) => Err(format!(
                    "Could not read action response (HTTP {code}). Completion is unconfirmed."
                )),
            };
            let (val, verified_state) = match decoded {
                Ok(result) => result,
                Err(detail) => {
                    push_audit(log_c, "POST", path, &format!("HTTP {code}"), &format!("{label}: {detail}"));
                    set_outcome(outcome_c, label, path, false, &detail);
                    return false;
                }
            };
            let ok_flag = verified_state != "failed";
            if path == "/v1/rustmesh/benchmark/run" && ok_flag {
                if let Ok(mut guard) = snap_c.lock() {
                    Arc::make_mut(&mut *guard).benchmark =
                        json!({"ok": true, "last_benchmark": val});
                }
            } else if (path == "/v1/rustmesh/moe/freetoken-plan"
                || path == "/v1/rustmesh/moe/three-tier-plan")
                && ok_flag
            {
                if let Ok(mut guard) = snap_c.lock() {
                    Arc::make_mut(&mut *guard).moe_plan = val.clone();
                }
            } else if path == "/v1/rustmesh/horizon-kv/plan" && ok_flag {
                if let Some(plan_val) = val.get("plan").cloned() {
                    if let Ok(mut guard) = snap_c.lock() {
                        let s = Arc::make_mut(&mut *guard);
                        if !s.horizon_kv.is_object() {
                            s.horizon_kv = json!({});
                        }
                        if let Some(obj) = s.horizon_kv.as_object_mut() {
                            obj.insert("last_plan".into(), plan_val);
                        }
                    }
                }
            } else if path == "/v1/rustmesh/horizon-kv/bench" && ok_flag {
                if let Some(rec_val) = val.get("receipt").cloned() {
                    if let Ok(mut guard) = snap_c.lock() {
                        let s = Arc::make_mut(&mut *guard);
                        if !s.horizon_kv.is_object() {
                            s.horizon_kv = json!({});
                        }
                        if let Some(obj) = s.horizon_kv.as_object_mut() {
                            obj.insert("last_bench".into(), rec_val);
                        }
                    }
                }
            } else if path == "/v1/rustmesh/mesh/pair-code" && ok_flag {
                if let Ok(mut guard) = snap_c.lock() {
                    Arc::make_mut(&mut *guard).last_pair_code = val.clone();
                }
            } else if path == "/v1/rustmesh/security/rbac/tokens" && ok_flag {
                if let Some(raw_tok) = val
                    .get("token")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    if let Ok(mut guard) = snap_c.lock() {
                        Arc::make_mut(&mut *guard).last_minted_token = val.clone();
                    }
                    if val.get("scope").and_then(Value::as_str) == Some("operator_admin") {
                        if let Ok(mut kg) = session_key_c.lock() {
                            *kg = Some(raw_tok.to_string());
                            adopted_admin_key = true;
                        }
                    }
                }
            }
            let error = (!ok_flag).then(|| val.get("error")).flatten();
            let detail = error
                .and_then(|e| e.as_str().or_else(|| e.get("message").and_then(Value::as_str)))
                .filter(|s| !s.trim().is_empty())
                .or_else(|| val.get("message").and_then(Value::as_str))
                .or_else(|| val.pointer("/verification/detail").and_then(Value::as_str))
                .or_else(|| val.pointer("/hub/message").and_then(Value::as_str))
                .map(str::to_string)
                .unwrap_or_else(|| {
                    if path == "/v1/rustmesh/security/rbac/tokens" && ok_flag {
                        if let Some(enf) = val.get("auth_enforced").and_then(Value::as_bool) {
                            if val.get("token").is_some() {
                                return format!(
                                    "Minted scoped token (RBAC enforcement={})",
                                    if enf { "ON" } else { "OFF" }
                                );
                            }
                            return format!(
                                "RBAC enforcement {}",
                                if enf { "ENABLED" } else { "DISABLED" }
                            );
                        }
                    }
                    if verified_state == "verified" {
                        format!("Completed and verified (HTTP {code})")
                    } else if ok_flag {
                        format!("Accepted (HTTP {code})")
                    } else if val.get("ok").and_then(Value::as_bool).is_none() {
                        format!("Action response did not acknowledge success (HTTP {code})")
                    } else {
                        format!("Failed (HTTP {code})")
                    }
                });
            let detail = if verified_state == "dispatched_pending" {
                format!("{detail} · Awaiting postcondition verification.")
            } else {
                detail
            };
            push_audit(
                log_c,
                "POST",
                path,
                &format!("HTTP {code}"),
                &format!("{label}: {detail}"),
            );
            set_outcome_with_state(outcome_c, label, path, ok_flag, verified_state, &detail);
        }
        Err(e) => {
            let err_s = e.to_string();
            push_audit(log_c, "POST", path, "ERR", &format!("{label}: {err_s}"));
            set_outcome(outcome_c, label, path, false, &err_s);
        }
    }
    adopted_admin_key
}

pub(super) fn mark_offline(snap_arc: &Arc<Mutex<Arc<ClusterLiveSnapshot>>>, reason: String) {
    if let Ok(mut guard) = snap_arc.lock() {
        let s = Arc::make_mut(&mut *guard);
        s.online = false;
        s.last_error = Some(reason);
        s.compute_state = Value::Null;
        s.diagnostics = Value::Null;
        s.peers = Value::Null;
        s.patrol = Value::Null;
        s.inventory = Value::Null;
        s.runtime_telemetry = Value::Null;
        s.current_vram_gb = None;
        s.current_ram_gb = None;
        s.current_power_w = None;
        s.current_rtt_ms = None;
        s.current_decode_tok_s = None;
        s.current_in_flight = None;
        s.current_hub_temp_c = None;
        s.current_hub_gpu_util_pct = None;
        s.current_mesh_traffic_kbps = None;
        s.peer_live_bps.clear();
        s.peer_prev_quic_bytes.clear();
    }
}

/// Computes the true live gateway in-flight request count from `/compute-state` JSON by taking
/// the maximum of daemon-reported active counts (`live_workloads.active_count`,
/// `live_workloads.active_jobs.len()`, `active_in_flight`, `in_flight`,
/// `scheduler.active_in_flight`, `active_workloads`) and summed `live_requests_running` across
/// alive `managed_os_workers`. Returns `None` if no real workload telemetry field is present.
pub fn compute_live_in_flight(cs: &Value) -> Option<u64> {
    let mut best: Option<u64> = None;
    let mut observe = |v: Option<u64>| {
        if let Some(n) = v {
            best = Some(best.map_or(n, |cur| cur.max(n)));
        }
    };
    observe(cs.pointer("/live_workloads/active_count").and_then(Value::as_u64));
    observe(
        cs.pointer("/live_workloads/active_jobs")
            .and_then(Value::as_array)
            .map(|a| a.len() as u64),
    );
    observe(cs.get("active_in_flight").and_then(Value::as_u64));
    observe(cs.get("in_flight").and_then(Value::as_u64));
    observe(cs.pointer("/scheduler/active_in_flight").and_then(Value::as_u64));
    observe(cs.get("active_workloads").and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_array().map(|a| a.len() as u64))
    }));
    if let Some(workers) = cs.get("managed_os_workers").and_then(Value::as_array) {
        let mut saw_worker_metric = false;
        let mut worker_sum = 0u64;
        for w in workers {
            if w.get("alive").and_then(Value::as_bool) == Some(false) {
                continue;
            }
            if let Some(running) = w.get("live_requests_running").and_then(Value::as_u64) {
                saw_worker_metric = true;
                worker_sum = worker_sum.saturating_add(running);
            }
        }
        if saw_worker_metric {
            observe(Some(worker_sum));
        }
    }
    best
}

fn extract_live_decode_tok_s(cs: &Value) -> Option<f32> {
    let worker_rate = cs
        .get("managed_os_workers")
        .and_then(Value::as_array)
        .and_then(|workers| {
            workers
                .iter()
                .filter(|w| w.get("alive").and_then(Value::as_bool) != Some(false))
                .filter_map(|w| {
                    let rate = w
                        .pointer("/last_completion/decode_tok_s")
                        .or_else(|| w.pointer("/last_completion/output_tok_s"))
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite() && *v > 0.0 && *v <= f32::MAX as f64)?;
                    let running = w
                        .get("live_requests_running")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                        > 0;
                    let age = w
                        .pointer("/last_completion/age_ms")
                        .and_then(Value::as_u64)
                        .unwrap_or(u64::MAX);
                    Some((running, std::cmp::Reverse(age), rate as f32))
                })
                .max_by_key(|(running, rev_age, _)| (*running, *rev_age))
                .map(|(_, _, rate)| rate)
        });
    if worker_rate.is_some() {
        return worker_rate;
    }
    cs.pointer("/live_workloads/recent_jobs")
        .and_then(Value::as_array)
        .and_then(|jobs| {
            jobs.iter().find_map(|j| {
                j.get("tok_per_s")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite() && *v > 0.0 && *v <= f32::MAX as f64)
                    .map(|v| v as f32)
            })
        })
}

pub fn apply_ws_snapshot(snap_arc: &Arc<Mutex<Arc<ClusterLiveSnapshot>>>, msg: &Value) {
    apply_fresh_ws_snapshot(snap_arc, msg);
}

/// Transport keepalives and malformed or repeated snapshots cannot renew telemetry.
pub(super) fn apply_fresh_ws_snapshot(
    snap_arc: &Arc<Mutex<Arc<ClusterLiveSnapshot>>>,
    msg: &Value,
) -> bool {
    let Some(cs) = msg
        .get("compute_state")
        .filter(|v| v.as_object().is_some_and(|o| !o.is_empty()))
    else {
        return false;
    };
    if let Ok(mut guard) = snap_arc.lock() {
        let s = Arc::make_mut(&mut *guard);
        let epoch = msg
            .get("emitted_at_epoch_ms")
            .or_else(|| cs.get("emitted_at_epoch_ms"))
            .and_then(Value::as_u64);
        if s.online
            && epoch
                .zip(s.last_ws_epoch_ms)
                .is_some_and(|(next, previous)| next <= previous)
        {
            return false;
        }
        s.online = true;
        s.last_error = None;
        s.last_sync_utc = Local::now().format("%H:%M:%S").to_string();
        s.last_ws_frame_at = Some(Instant::now());
        s.last_ws_epoch_ms = epoch;
        let measurement = |value: Option<&Value>| {
            value
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0 && *v <= f32::MAX as f64)
                .map(|v| v as f32)
        };
        let local_fresh = cs
            .get("local_gpu_sample_age_ms")
            .or_else(|| cs.pointer("/local_gpu/sample_age_ms"))
            .and_then(Value::as_u64)
            .is_none_or(|age| age < 15_000);
        s.current_vram_gb =
            measurement(cs.get("total_pooled_healthy_vram_mib")).map(|v| v / 1024.0);
        s.current_ram_gb = measurement(
            cs.get("pooled_elastic_moe_free_ram_mib")
                .or_else(|| cs.pointer("/local_host/elastic_moe_safe_free_ram_mib")),
        )
        .map(|v| v / 1024.0);
        s.current_power_w = local_fresh
            .then(|| measurement(cs.pointer("/local_gpu/power_draw_w")))
            .flatten();
        s.current_hub_temp_c = local_fresh
            .then(|| {
                measurement(
                    cs.pointer("/local_gpu/temperature_c")
                        .or_else(|| cs.pointer("/local_gpu/temp_c")),
                )
                .filter(|&t| t > 0.0)
            })
            .flatten();
        s.current_hub_gpu_util_pct = local_fresh
            .then(|| {
                cs.pointer("/local_gpu/utilization_pct")
                    .or_else(|| cs.pointer("/local_gpu/util_pct"))
                    .or_else(|| cs.pointer("/local_gpu/utilization_gpu_pct"))
                    .and_then(Value::as_u64)
                    .filter(|&u| u <= 100)
            })
            .flatten();
        s.current_in_flight = compute_live_in_flight(cs);
        s.current_decode_tok_s = extract_live_decode_tok_s(cs);
        s.current_mesh_traffic_kbps = None;
        s.current_rtt_ms = None;
        s.compute_state = cs.clone();
        let previous_counters = std::mem::take(&mut s.peer_prev_quic_bytes);
        s.peer_live_bps.clear();
        if let Some(v) = msg.get("diagnostics") {
            let now_inst = Instant::now();
            if let Some(nodes) = v.get("topology_nodes").and_then(Value::as_array) {
                for n in nodes {
                    if n.get("role").and_then(Value::as_str) == Some("hub") {
                        if local_fresh {
                            if s.current_hub_temp_c.is_none() {
                                s.current_hub_temp_c = measurement(n.get("gpu_temp_c")).filter(|&t| t > 0.0);
                            }
                            if s.current_hub_gpu_util_pct.is_none() {
                                s.current_hub_gpu_util_pct = n
                                    .get("gpu_util_pct_observed")
                                    .or_else(|| n.get("gpu_util_pct"))
                                    .and_then(Value::as_u64)
                                    .filter(|&u| u <= 100);
                            }
                        }
                        continue;
                    }
                    let Some(nid) = n.get("node_id").and_then(Value::as_str) else {
                        continue;
                    };
                    if n.get("stale").and_then(Value::as_bool) == Some(true)
                        || n.get("healthy").and_then(Value::as_bool) == Some(false)
                    {
                        continue;
                    }
                    // A hub window uses the monotonic interval between actual
                    // counter samples, independent of WebSocket refresh rate.
                    if let Some(flow) = n.get("quic_flow_bytes_per_second") {
                        if let Some(bytes) = flow.as_u64() {
                            s.peer_live_bps.insert(nid.to_string(), bytes as f64);
                        }
                        continue;
                    }
                    if let Some(pair) = n
                        .get("quic_live_tx_rx_bytes_per_second")
                        .or_else(|| n.get("tunnel_tx_rx_bytes_per_second"))
                        .and_then(Value::as_array)
                        .and_then(|arr| Some(arr.first()?.as_u64()?.saturating_add(arr.get(1)?.as_u64()?)))
                    {
                        s.peer_live_bps.insert(nid.to_string(), pair as f64);
                        continue;
                    }
                    // Older hubs repeat the same counters on each frame. Keep
                    // the baseline until a genuinely new reading arrives.
                    let Some(total_bytes) = n
                        .get("quic_sent_bytes")
                        .and_then(Value::as_u64)
                        .zip(n.get("quic_recv_bytes").and_then(Value::as_u64))
                        .map(|(tx, rx)| tx.saturating_add(rx))
                    else {
                        continue;
                    };
                    if let Some(&(prev_bytes, prev_ts)) = previous_counters.get(nid) {
                        let dt = now_inst.saturating_duration_since(prev_ts).as_secs_f64();
                        if total_bytes >= prev_bytes {
                            if total_bytes == prev_bytes || dt < 0.1 {
                                s.peer_prev_quic_bytes.insert(nid.to_string(), (prev_bytes, prev_ts));
                                continue;
                            }
                            let bps = (total_bytes - prev_bytes) as f64 / dt;
                            s.peer_live_bps.insert(nid.to_string(), bps);
                        }
                    }
                    s.peer_prev_quic_bytes
                        .insert(nid.to_string(), (total_bytes, now_inst));
                }
            }
            s.diagnostics = v.clone();
        } else {
            s.diagnostics = Value::Null;
        }
        if let Some(v) = msg.get("peers") {
            let best_rtt_opt = v.get("peers").and_then(Value::as_array).and_then(|arr| {
                arr.iter()
                    .filter(|p| p.get("last_tunnel_error").is_none_or(Value::is_null))
                    .filter(|p| p.get("stale").and_then(Value::as_bool) != Some(true))
                    .filter(|p| p.get("auth_verified").and_then(Value::as_bool) != Some(false))
                    .filter_map(|p| p.pointer("/node/rtt_ms").and_then(Value::as_f64))
                    .filter(|&ms| ms.is_finite() && ms > 0.0 && ms <= f32::MAX as f64)
                    .reduce(f64::min)
            });
            if let Some(best_rtt) = best_rtt_opt {
                s.current_rtt_ms = Some(best_rtt as f32);
            }
            s.peers = v.clone();
        } else {
            s.peers = Value::Null;
        }
        if !s.peer_live_bps.is_empty() {
            let total_bps: f64 = s
                .peer_live_bps
                .values()
                .copied()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .sum();
            let kbps = total_bps / 1024.0;
            if kbps.is_finite() && kbps >= 0.0 && kbps <= f32::MAX as f64 {
                s.current_mesh_traffic_kbps = Some(kbps as f32);
            }
        }
        if let Some(value) = s.current_vram_gb {
            push_sample(&mut s.vram_history_gb, value);
        }
        if let Some(value) = s.current_ram_gb {
            push_sample(&mut s.ram_history_gb, value);
        }
        if let Some(value) = s.current_power_w {
            push_sample(&mut s.power_history_w, value);
        }
        if let Some(value) = s.current_rtt_ms {
            push_sample(&mut s.rtt_history_ms, value);
        }
        if let Some(value) = s.current_decode_tok_s {
            push_sample(&mut s.decode_tok_s_history, value);
        }
        if let Some(value) = s.current_in_flight {
            push_sample(&mut s.in_flight_history, value as f32);
        }
        if let Some(value) = s.current_hub_temp_c {
            push_sample(&mut s.hub_temp_history_c, value);
        }
        if let Some(value) = s.current_mesh_traffic_kbps {
            push_sample(&mut s.mesh_traffic_history_kbps, value);
        }
        if let Some(v) = msg.get("ticket") {
            s.ticket = v.clone();
        }
        if let Some(v) = msg.get("patrol") {
            s.patrol = v.clone();
        }
        if let Some(v) = msg.get("inventory") {
            s.inventory = v.clone();
        }
        if let Some(v) = msg.get("notifications") {
            s.notifications = v.clone();
        }
        if let Some(v) = msg.get("benchmark") {
            s.benchmark = v.clone();
        }
        if let Some(v) = msg.get("sticky_kv") {
            s.sticky_kv = v.clone();
        }
        if let Some(v) = msg.get("horizon_kv") {
            s.horizon_kv = v.clone();
        }
        if let Some(v) = msg.get("kv_sessions") {
            s.kv_sessions = v.clone();
        }
        if let Some(v) = msg.get("hardware_matrix") {
            s.hardware_matrix = v.clone();
        }
        if let Some(v) = msg.get("oob_profiles") {
            s.oob_profiles = v.clone();
        }
        if let Some(v) = msg.get("fleet_models") {
            s.fleet_models = v.clone();
        }
        if let Some(v) = msg.get("engine_updates") {
            let mut merged = v.clone();
            // Preserve upstream latest_build / upgrade_available discovered by background release check
            if merged.get("latest_build").is_none_or(Value::is_null) {
                if let Some(prev_obj) = s.engine_updates.as_object() {
                    if let Some(m_obj) = merged.as_object_mut() {
                        for k in ["latest_build", "latest_tag", "upgrade_available"] {
                            if let Some(val) = prev_obj.get(k) {
                                if !val.is_null() {
                                    m_obj.insert(k.to_string(), val.clone());
                                }
                            }
                        }
                    }
                }
            }
            s.engine_updates = merged;
        }
        if let Some(v) = msg.get("runtime_telemetry") {
            s.runtime_telemetry = v.clone();
        }
        return true;
    }
    false
}

pub(super) fn push_audit(
    log: &Arc<Mutex<VecDeque<AuditLogEntry>>>,
    method: &str,
    path: &str,
    status: &str,
    summary: &str,
) {
    if let Ok(mut q) = log.lock() {
        q.push_front(AuditLogEntry {
            timestamp_utc: Local::now().format("%H:%M:%S").to_string(),
            method: method.to_string(),
            path: path.to_string(),
            status: status.to_string(),
            summary: summary.to_string(),
        });
        while q.len() > 80 {
            q.pop_back();
        }
    }
}

pub(super) fn set_toast(toast: &Arc<Mutex<Option<(String, Instant)>>>, msg: &str) {
    if let Ok(mut g) = toast.lock() {
        *g = Some((msg.to_string(), Instant::now()));
    }
}

pub(super) fn set_outcome(
    outcome: &Arc<Mutex<Option<ActionOutcomeBanner>>>,
    label: &str,
    path: &str,
    ok: bool,
    message: &str,
) {
    let state = if ok { "verified" } else { "failed" };
    set_outcome_with_state(outcome, label, path, ok, state, message);
}

pub(super) fn set_outcome_with_state(
    outcome: &Arc<Mutex<Option<ActionOutcomeBanner>>>,
    label: &str,
    path: &str,
    ok: bool,
    verified_state: &str,
    message: &str,
) {
    if let Ok(mut g) = outcome.lock() {
        *g = Some(ActionOutcomeBanner {
            label: label.to_string(),
            path: path.to_string(),
            ok,
            verified_state: verified_state.to_string(),
            message: message.to_string(),
            finished_at: Instant::now(),
        });
    }
}

pub(super) async fn execute_usb_kit_sync(
    raw_ticket: String,
    custom_dir: Option<String>,
    snap_c: &Arc<Mutex<Arc<ClusterLiveSnapshot>>>,
    log_c: &Arc<Mutex<VecDeque<AuditLogEntry>>>,
    outcome_c: &Arc<Mutex<Option<ActionOutcomeBanner>>>,
) {
    if let Ok(mut guard) = snap_c.lock() {
        Arc::make_mut(&mut *guard).last_usb_sync = None;
    }
    let res = tokio::task::spawn_blocking(move || {
        crate::deploy::sync_portable_usb_kit(&raw_ticket, custom_dir.as_deref())
    })
    .await;
    let status_line = match res {
        Ok(Ok(rep)) => {
            let oob_note = if rep.oob_pubkey_included {
                " + zero-password OOB SSH key"
            } else {
                ""
            };
            let msg = format!(
                "Synced {} ({}{}) -> {}",
                rep.synced_items.len(),
                rep.synced_items.join(", "),
                oob_note,
                rep.target_dir
            );
            push_audit(log_c, "USB", &rep.target_dir, "OK", &msg);
            set_outcome(outcome_c, "Write Portable USB Kit", &rep.target_dir, true, &msg);
            msg
        }
        Ok(Err(err)) => {
            let m = format!("USB sync skipped: {err}");
            push_audit(log_c, "USB", "usb-kit-sync", "ERR", &err);
            set_outcome(outcome_c, "Write Portable USB Kit", "usb-kit-sync", false, &m);
            m
        }
        Err(e) => {
            let msg = format!("USB sync skipped: worker error: {e}");
            push_audit(log_c, "USB", "usb-kit-sync", "ERR", &msg);
            set_outcome(outcome_c, "Write Portable USB Kit", "usb-kit-sync", false, &msg);
            msg
        }
    };
    if let Ok(mut guard) = snap_c.lock() {
        Arc::make_mut(&mut *guard).last_usb_sync = Some(status_line);
    }
}

pub(super) async fn execute_check_engine_updates_quiet(
    client: &reqwest::Client,
    base_url: &str,
    snap_c: &Arc<Mutex<Arc<ClusterLiveSnapshot>>>,
    session_key_c: &Arc<Mutex<Option<String>>>,
) {
    let url = format!("{base_url}/v1/rustmesh/engines/updates");
    let mut req = client.get(&url).timeout(Duration::from_secs(20));
    if let Some(key) = read_effective_api_key(session_key_c) {
        req = req.header("x-api-key", key);
    }
    if let Ok(resp) = req.send().await {
        if let Ok(val) = resp.json::<Value>().await {
            if let Ok(mut guard) = snap_c.lock() {
                Arc::make_mut(&mut *guard).engine_updates = val;
            }
        }
    }
}

pub(super) async fn execute_check_app_updates(
    client: &reqwest::Client,
    base_url: &str,
    snap_c: &Arc<Mutex<Arc<ClusterLiveSnapshot>>>,
    log_c: Option<&Arc<Mutex<VecDeque<AuditLogEntry>>>>,
    outcome_c: Option<&Arc<Mutex<Option<ActionOutcomeBanner>>>>,
    session_key_c: &Arc<Mutex<Option<String>>>,
    force: bool,
) {
    let path = if force {
        "/v1/rustmesh/app/updates?force=true"
    } else {
        "/v1/rustmesh/app/updates"
    };
    let url = format!("{base_url}{path}");
    let mut req = client.get(&url).timeout(Duration::from_secs(25));
    if let Some(key) = read_effective_api_key(session_key_c) {
        req = req.header("x-api-key", key);
    }
    match req.send().await {
        Ok(resp) => {
            let code = resp.status().as_u16();
            match resp.json::<Value>().await {
                Ok(val) => {
                    let parsed = AppUpdateInfo::from_json(&val);
                    if parsed.is_some() {
                        if let Ok(mut guard) = snap_c.lock() {
                            Arc::make_mut(&mut *guard).app_updates = val.clone();
                        }
                    }
                    let status_low = val
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase();
                    let has_error = val.get("error").is_some_and(|error| match error {
                        Value::Null => false,
                        Value::Bool(value) => *value,
                        Value::String(value) => !value.trim().is_empty(),
                        Value::Array(value) => !value.is_empty(),
                        Value::Object(value) => !value.is_empty(),
                        Value::Number(_) => true,
                    });
                    let ok_flag = (200..300).contains(&code)
                        && val.get("ok").and_then(Value::as_bool) != Some(false)
                        && !has_error
                        && !status_low.starts_with("fail")
                        && !status_low.starts_with("error")
                        && status_low != "check_failed"
                        && status_low != "offline_or_unreachable";
                    let detail = if !ok_flag {
                        val.get("error")
                            .and_then(|e| {
                                e.as_str()
                                    .or_else(|| e.get("message").and_then(Value::as_str))
                            })
                            .filter(|s| !s.trim().is_empty())
                            .or_else(|| {
                                val.get("message")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.trim().is_empty())
                            })
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("App update check failed (HTTP {code})"))
                    } else if let Some(msg) = val
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        msg.to_string()
                    } else if let Some(info) = parsed {
                        if info.update_available {
                            let latest = info
                                .display_latest_label()
                                .unwrap_or_else(|| "newer release".to_string());
                            format!("RustMesh {latest} is available")
                        } else if status_low == "no_release_published_yet" {
                            "No public GitHub release published yet.".to_string()
                        } else {
                            format!(
                                "RustMesh {} is up to date.",
                                info.display_current_version()
                            )
                        }
                    } else {
                        format!("Checked GitHub Releases (HTTP {code})")
                    };
                    if let Some(log) = log_c {
                        push_audit(
                            log,
                            "GET",
                            path,
                            &format!("HTTP {code}"),
                            &format!("Check for App Updates: {detail}"),
                        );
                    }
                    if let Some(out) = outcome_c {
                        set_outcome(
                            out,
                            "Check for App Updates",
                            "/v1/rustmesh/app/updates",
                            ok_flag,
                            &detail,
                        );
                    }
                }
                Err(err) => {
                    let detail = format!("Invalid JSON response from hub (HTTP {code}): {err}");
                    if let Some(log) = log_c {
                        push_audit(
                            log,
                            "GET",
                            path,
                            &format!("HTTP {code}"),
                            &format!("Check for App Updates: {detail}"),
                        );
                    }
                    if let Some(out) = outcome_c {
                        set_outcome(
                            out,
                            "Check for App Updates",
                            "/v1/rustmesh/app/updates",
                            false,
                            &detail,
                        );
                    }
                }
            }
        }
        Err(err) => {
            let detail = err.to_string();
            if let Some(log) = log_c {
                push_audit(
                    log,
                    "GET",
                    path,
                    "ERR",
                    &format!("Check for App Updates: {detail}"),
                );
            }
            if let Some(out) = outcome_c {
                set_outcome(
                    out,
                    "Check for App Updates",
                    "/v1/rustmesh/app/updates",
                    false,
                    &detail,
                );
            }
        }
    }
}

fn push_sample(vec: &mut Vec<f32>, val: f32) {
    vec.push(val);
    if vec.len() > 60 {
        vec.remove(0);
    }
}

#[cfg(test)]
mod action_response_tests {
    use super::decode_post_action_response;
    use serde_json::json;

    #[test]
    fn malformed_or_missing_action_results_cannot_be_accepted() {
        for bytes in [
            b"".as_slice(),
            b"<html>Gateway error</html>",
            b"{",
            b"{}",
            b"[]",
            b"null",
            b"true",
            br#""ok""#,
        ] {
            assert!(decode_post_action_response(200, bytes).is_err());
        }
    }

    #[test]
    fn dispatch_acknowledgement_does_not_verify_completion() {
        for val in [
            json!({"ok": true}),
            json!({"ok": true, "status": "new_async_status"}),
            json!({"ok": true, "verification": {"state": "verified"}}),
            json!({"ok": true, "verification": {"state": "verified", "verified": false}}),
            json!({"ok": true, "verification": {"state": "unknown", "verified": true}}),
            json!({"ok": true, "status": "loading", "verification": {"state": "verified", "verified": true}}),
            json!({"ok": true, "handshake_verified": false, "verification": {"state": "verified", "verified": true}}),
        ] {
            let bytes = serde_json::to_vec(&val).expect("serializable action result");
            assert_eq!(
                decode_post_action_response(200, &bytes).unwrap().1,
                "dispatched_pending"
            );
        }
    }

    #[test]
    fn negative_results_override_completion_claims() {
        let verified = json!({"state": "verified", "verified": true});
        for val in [
            json!({"ok": false, "verification": verified}),
            json!({"message": "Unacknowledged", "verification": verified}),
            json!({"ok": "true", "verification": verified}),
            json!({"ok": true, "error": "Failed", "verification": verified}),
            json!({"ok": true, "error": {"message": "Failed"}, "verification": verified}),
            json!({"ok": true, "status": "FAILED_ASYNC", "verification": verified}),
            json!({"ok": true, "verification": {"state": "failed_postcondition", "verified": true}}),
        ] {
            let bytes = serde_json::to_vec(&val).expect("serializable action result");
            assert_eq!(decode_post_action_response(200, &bytes).unwrap().1, "failed");
        }
        let bytes = serde_json::to_vec(&json!({"ok": true, "verification": verified})).unwrap();
        for code in [199, 300, 401, 503] {
            assert_eq!(decode_post_action_response(code, &bytes).unwrap().1, "failed");
        }
        for code in [200, 201] {
            assert_eq!(decode_post_action_response(code, &bytes).unwrap().1, "verified");
        }
    }
}
