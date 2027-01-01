//! Verbose daemon runtime telemetry: Tokio event-loop lag detector, `/livez` microsecond latency
//! tracker, and bounded ring buffer of slow HTTP requests (>500 ms) so event-loop wedges and
//! blocking-I/O regressions are caught immediately in live operation.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::State;
use axum::http::Request;
use axum::middleware::Next;
use axum::response::Response;
use serde::Serialize;
use serde_json::{json, Value};

const SLOW_REQUEST_THRESHOLD_MS: u64 = 500;
const EVENT_LOOP_STALL_THRESHOLD_MS: u64 = 50;
const EVENT_LOOP_WEDGE_THRESHOLD_MS: u64 = 250;
const MAX_SLOW_REQUEST_RECORDS: usize = 25;

#[derive(Debug, Clone, Serialize)]
pub struct SlowHttpRecord {
    pub timestamp_epoch_s: u64,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub duration_ms: u64,
}

pub struct RuntimeTelemetry {
    started_at: Instant,
    http_requests_total: AtomicU64,
    http_slow_requests_total: AtomicU64,
    livez_requests_total: AtomicU64,
    livez_max_us: AtomicU64,
    event_loop_ticks: AtomicU64,
    event_loop_stalls_over_50ms: AtomicU64,
    event_loop_wedges_over_250ms: AtomicU64,
    event_loop_lag_max_ms: AtomicU64,
    event_loop_lag_last_ms: AtomicU64,
    slow_requests: Mutex<VecDeque<SlowHttpRecord>>,
}

impl RuntimeTelemetry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            started_at: Instant::now(),
            http_requests_total: AtomicU64::new(0),
            http_slow_requests_total: AtomicU64::new(0),
            livez_requests_total: AtomicU64::new(0),
            livez_max_us: AtomicU64::new(0),
            event_loop_ticks: AtomicU64::new(0),
            event_loop_stalls_over_50ms: AtomicU64::new(0),
            event_loop_wedges_over_250ms: AtomicU64::new(0),
            event_loop_lag_max_ms: AtomicU64::new(0),
            event_loop_lag_last_ms: AtomicU64::new(0),
            slow_requests: Mutex::new(VecDeque::with_capacity(MAX_SLOW_REQUEST_RECORDS)),
        })
    }

    pub fn record_event_loop_lag(&self, lag_ms: u64) {
        self.event_loop_ticks.fetch_add(1, Ordering::Relaxed);
        self.event_loop_lag_last_ms.store(lag_ms, Ordering::Relaxed);
        self.event_loop_lag_max_ms
            .fetch_max(lag_ms, Ordering::Relaxed);
        if lag_ms > EVENT_LOOP_STALL_THRESHOLD_MS {
            self.event_loop_stalls_over_50ms
                .fetch_add(1, Ordering::Relaxed);
            if lag_ms >= EVENT_LOOP_WEDGE_THRESHOLD_MS {
                self.event_loop_wedges_over_250ms
                    .fetch_add(1, Ordering::Relaxed);
            }
            eprintln!(
                "[rustmesh-telemetry EVENT_LOOP_LAG] lag_ms={lag_ms} (> {EVENT_LOOP_STALL_THRESHOLD_MS}ms threshold)"
            );
            rustmesh_core::record_flight_event(
                "runtime",
                "event_loop_lag",
                if lag_ms >= EVENT_LOOP_WEDGE_THRESHOLD_MS { "error" } else { "warn" },
                json!({ "lag_ms": lag_ms }),
            );
        }
    }

    pub fn record_http_request(&self, method: &str, path: &str, status: u16, elapsed: Duration) {
        self.http_requests_total.fetch_add(1, Ordering::Relaxed);
        let dur_us = elapsed.as_micros().min(u64::MAX as u128) as u64;
        let dur_ms = elapsed.as_millis().min(u64::MAX as u128) as u64;
        if path == "/livez" {
            self.livez_requests_total.fetch_add(1, Ordering::Relaxed);
            self.livez_max_us.fetch_max(dur_us, Ordering::Relaxed);
        }
        // Exclude inherently multi-second external WAN / LLM / OTA / active OOB probe / WebSocket endpoints
        // so `zero_wedge_healthy` strictly flags real local control-plane stalls and event-loop wedges.
        let is_long_lived = path == "/v1/rustmesh/ws"
            || path == "/v1/chat/completions"
            || path == "/v1/messages"
            || path == "/v1/embeddings"
            || path == "/v1/rustmesh/workers/spawn"
            || path == "/v1/meshborne/workers/spawn"
            || path == "/v1/rustmesh/workers/stop"
            || path == "/v1/rustmesh/workers/ensure"
            || path == "/v1/rustmesh/telemetry/export-bundle"
            || path == "/v1/rustmesh/telemetry/flight-report"
            || path == "/v1/rustmesh/engines/freetoken/serve"
            || path == "/v1/rustmesh/engines/magnitude/serve"
            || path == "/v1/rustmesh/engines/high-concurrency/serve"
            || path == "/v1/rustmesh/models/delete"
            || path == "/v1/rustmesh/models/pull"
            || path == "/v1/rustmesh/models/hot-swap"
            || path == "/v1/rustmesh/security/alert-webhook/test"
            || path == "/v1/rustmesh/patrol/run"
            || path == "/v1/rustmesh/benchmark/run"
            || path == "/v1/rustmesh/horizon-kv/bench"
            || path == "/v1/rustmesh/horizon-kv/turboquant-bench"
            || path == "/v1/rustmesh/kv-sessions/save"
            || path == "/v1/rustmesh/kv-sessions/restore"
            || path == "/v1/rustmesh/disaggregated/execute"
            || path == "/v1/rustmesh/mesh/connect-peer"
            || path == "/v1/rustmesh/mesh/compressed-rpc/bench"
            || path == "/v1/rustmesh/engines/upgrade"
            || path == "/v1/rustmesh/engines/updates"
            || path == "/v1/rustmesh/app/updates"
            || path == "/v1/rustmesh/app/updates/stage"
            || path == "/v1/rustmesh/fleet/update"
            || path == "/v1/rustmesh/peers/admin"
            || path == "/v1/rustmesh/peers/serve"
            || path == "/v1/rustmesh/peers/stop"
            || path == "/v1/rustmesh/models/sync"
            || path == "/v1/rustmesh/operator/oob-test"
            || path == "/v1/rustmesh/operator/advisor/test"
            || path == "/v1/rustmesh/operator/advisor/prove"
            || path == "/v1/rustmesh/deploy/one-click"
            || path == "/v1/rustmesh/operator/reset-circuit"
            || path == "/v1/rustmesh/operator/benchmark"
            || path == "/v1/rustmesh/operator/chaos-gauntlet";
        if !is_long_lived && dur_ms >= SLOW_REQUEST_THRESHOLD_MS {
            self.http_slow_requests_total
                .fetch_add(1, Ordering::Relaxed);
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            eprintln!(
                "[rustmesh-telemetry SLOW_HTTP] {method} {path} -> {status} in {dur_ms}ms"
            );
            rustmesh_core::record_flight_event(
                "runtime",
                "slow_http",
                if dur_ms >= 2_000 { "error" } else { "warn" },
                json!({
                    "method": method,
                    "path": path,
                    "status": status,
                    "duration_ms": dur_ms,
                }),
            );
            if let Ok(mut q) = self.slow_requests.lock() {
                if q.len() >= MAX_SLOW_REQUEST_RECORDS {
                    q.pop_front();
                }
                q.push_back(SlowHttpRecord {
                    timestamp_epoch_s: ts,
                    method: method.to_string(),
                    path: path.to_string(),
                    status,
                    duration_ms: dur_ms,
                });
            }
        }
    }

    pub fn summary_json(&self) -> Value {
        json!({
            "uptime_secs": self.started_at.elapsed().as_secs(),
            "http_requests_total": self.http_requests_total.load(Ordering::Relaxed),
            "http_slow_control_requests_total": self.http_slow_requests_total.load(Ordering::Relaxed),
            "livez_requests_total": self.livez_requests_total.load(Ordering::Relaxed),
            "livez_max_us": self.livez_max_us.load(Ordering::Relaxed),
            "event_loop_ticks": self.event_loop_ticks.load(Ordering::Relaxed),
            "event_loop_lag_last_ms": self.event_loop_lag_last_ms.load(Ordering::Relaxed),
            "event_loop_lag_max_ms": self.event_loop_lag_max_ms.load(Ordering::Relaxed),
            "event_loop_stalls_over_50ms": self.event_loop_stalls_over_50ms.load(Ordering::Relaxed),
            "event_loop_wedges_over_250ms": self.event_loop_wedges_over_250ms.load(Ordering::Relaxed),
        })
    }

    pub fn full_report_json(&self) -> Value {
        let slow: Vec<SlowHttpRecord> = self
            .slow_requests
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default();
        let wedges = self.event_loop_wedges_over_250ms.load(Ordering::Relaxed);
        let slow_cnt = self.http_slow_requests_total.load(Ordering::Relaxed);
        json!({
            "ok": true,
            "zero_wedge_healthy": wedges == 0 && slow_cnt == 0,
            "summary": self.summary_json(),
            "slow_control_plane_requests": slow,
            "flight_recorder": rustmesh_core::global_flight_recorder_status(),
            "thresholds": {
                "slow_http_ms": SLOW_REQUEST_THRESHOLD_MS,
                "event_loop_stall_ms": EVENT_LOOP_STALL_THRESHOLD_MS,
                "event_loop_wedge_ms": EVENT_LOOP_WEDGE_THRESHOLD_MS,
            }
        })
    }
}

/// Spawns a lightweight 500 ms Tokio event-loop lag monitor that detects worker-thread starvation.
pub fn spawn_event_loop_lag_monitor(telemetry: Arc<RuntimeTelemetry>) {
    tokio::spawn(async move {
        let interval = Duration::from_millis(500);
        loop {
            let expected = Instant::now() + interval;
            tokio::time::sleep(interval).await;
            let now = Instant::now();
            let lag_ms = now
                .saturating_duration_since(expected)
                .as_millis()
                .min(u64::MAX as u128) as u64;
            telemetry.record_event_loop_lag(lag_ms);
        }
    });
}

/// Axum middleware that records latency for every HTTP request and flags slow control-plane paths.
pub async fn runtime_telemetry_middleware(
    State(telemetry): State<Arc<RuntimeTelemetry>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let method = req.method().as_str().to_string();
    let path = req.uri().path().to_string();
    let started = Instant::now();
    let resp = next.run(req).await;
    let status = resp.status().as_u16();
    telemetry.record_http_request(&method, &path, status, started.elapsed());
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_telemetry_tracks_livez_slow_control_and_event_loop_lag() {
        let rt = RuntimeTelemetry::new();
        rt.record_http_request("GET", "/livez", 200, Duration::from_micros(320));
        rt.record_http_request("GET", "/health", 200, Duration::from_millis(620));
        // Long-lived chat stream and explicit NVMe/GPU benchmark routes should NOT count as slow control-plane wedges
        rt.record_http_request("POST", "/v1/chat/completions", 200, Duration::from_secs(12));
        rt.record_http_request("POST", "/v1/rustmesh/horizon-kv/bench", 200, Duration::from_millis(1200));
        rt.record_event_loop_lag(4);
        rt.record_event_loop_lag(75);

        let report = rt.full_report_json();
        assert_eq!(report["summary"]["livez_requests_total"], 1);
        assert_eq!(report["summary"]["livez_max_us"], 320);
        assert_eq!(report["summary"]["http_slow_control_requests_total"], 1);
        assert_eq!(report["summary"]["event_loop_stalls_over_50ms"], 1);
        assert_eq!(report["summary"]["event_loop_lag_max_ms"], 75);
        assert_eq!(report["zero_wedge_healthy"], false);
        assert_eq!(
            report["slow_control_plane_requests"].as_array().unwrap().len(),
            1
        );
    }
}
