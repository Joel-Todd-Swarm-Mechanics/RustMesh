//! Persistent Black-Box Flight Recorder & 100% Offline Telemetry/Weakness Analyser.
//!
//! Writes structured, rotated JSONL telemetry from every RustMesh subsystem (`runtime`,
//! `inference`, `quic_mesh`, `supervisor`, `hardware`, `sentinel`, `peer_node`) via a
//! non-blocking bounded channel (`< 500 ns` hot-path overhead, zero Tokio blocking).
//!
//! The companion offline analyser ingests rotated JSONL flight logs, daemon/node text logs,
//! and worker stderr logs even when RustMesh is completely shut down, producing a
//! severity-ranked weakness and tuning report.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const FLIGHT_ROTATE_MAX_BYTES: u64 = 8 * 1024 * 1024;
const FLIGHT_ROTATE_KEEP_SEGMENTS: usize = 3;
const FLIGHT_CHANNEL_CAPACITY: usize = 2048;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlightRecord {
    pub ts_ms: u64,
    pub source: String,
    pub subsystem: String,
    pub event: String,
    pub severity: String,
    #[serde(default)]
    pub fields: Value,
}

pub struct FlightRecorder {
    path: PathBuf,
    source: String,
    tx: SyncSender<String>,
    dropped_events: AtomicU64,
    written_events: AtomicU64,
}

static GLOBAL_FLIGHT_RECORDER: OnceLock<Arc<FlightRecorder>> = OnceLock::new();

fn now_epoch_ms_u64() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

fn rotate_flight_log_if_needed(path: &Path) {
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    if meta.len() < FLIGHT_ROTATE_MAX_BYTES {
        return;
    }
    for idx in (1..=FLIGHT_ROTATE_KEEP_SEGMENTS).rev() {
        let dst = segment_path(path, idx);
        let src = if idx == 1 {
            path.to_path_buf()
        } else {
            segment_path(path, idx - 1)
        };
        if src.exists() {
            let _ = fs::remove_file(&dst);
            let _ = fs::rename(&src, &dst);
        }
    }
}

fn segment_path(base: &Path, idx: usize) -> PathBuf {
    let mut os = base.as_os_str().to_os_string();
    os.push(format!(".{idx}"));
    PathBuf::from(os)
}

impl FlightRecorder {
    pub fn open(path: PathBuf, source: impl Into<String>) -> Arc<Self> {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let (tx, rx) = mpsc::sync_channel::<String>(FLIGHT_CHANNEL_CAPACITY);
        let writer_path = path.clone();
        let _ = std::thread::Builder::new()
            .name("rustmesh-flight-recorder".to_string())
            .spawn(move || {
                while let Ok(line) = rx.recv() {
                    rotate_flight_log_if_needed(&writer_path);
                    if let Ok(mut f) = OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&writer_path)
                    {
                        let _ = writeln!(f, "{line}");
                    }
                }
            });
        Arc::new(Self {
            path,
            source: source.into(),
            tx,
            dropped_events: AtomicU64::new(0),
            written_events: AtomicU64::new(0),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn dropped_events(&self) -> u64 {
        self.dropped_events.load(Ordering::Relaxed)
    }

    pub fn written_events(&self) -> u64 {
        self.written_events.load(Ordering::Relaxed)
    }

    pub fn record(&self, subsystem: &str, event: &str, severity: &str, fields: Value) {
        let rec = FlightRecord {
            ts_ms: now_epoch_ms_u64(),
            source: self.source.clone(),
            subsystem: subsystem.to_string(),
            event: event.to_string(),
            severity: severity.to_string(),
            fields,
        };
        if let Ok(line) = serde_json::to_string(&rec) {
            match self.tx.try_send(line) {
                Ok(()) => {
                    self.written_events.fetch_add(1, Ordering::Relaxed);
                }
                Err(_) => {
                    self.dropped_events.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

/// Initializes the process-wide Black-Box Flight Recorder once per daemon or node process.
pub fn init_global_flight_recorder(path: PathBuf, source: impl Into<String>) -> Arc<FlightRecorder> {
    GLOBAL_FLIGHT_RECORDER
        .get_or_init(|| FlightRecorder::open(path, source))
        .clone()
}

/// Emits a structured non-blocking flight-recorder event if the global recorder is active.
pub fn record_flight_event(subsystem: &str, event: &str, severity: &str, fields: Value) {
    if let Some(rec) = GLOBAL_FLIGHT_RECORDER.get() {
        rec.record(subsystem, event, severity, fields);
    }
}

pub fn global_flight_recorder_status() -> Value {
    match GLOBAL_FLIGHT_RECORDER.get() {
        Some(rec) => json!({
            "active": true,
            "path": rec.path().display().to_string(),
            "written_events": rec.written_events(),
            "dropped_events": rec.dropped_events(),
        }),
        None => json!({
            "active": false,
            "path": null,
            "written_events": 0,
            "dropped_events": 0,
        }),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFlightStats {
    pub model: String,
    pub total_requests: u64,
    pub ok_requests: u64,
    pub aborted_requests: u64,
    pub error_requests: u64,
    pub length_stop_requests: u64,
    pub p50_decode_tok_s: Option<f64>,
    pub p95_decode_tok_s: Option<f64>,
    pub p50_prefill_tok_s: Option<f64>,
    pub p50_ttft_ms: Option<f64>,
    pub p95_ttft_ms: Option<f64>,
    pub p95_wall_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerFlightStats {
    pub node_id: String,
    pub disconnects: u64,
    pub heartbeat_timeouts: u64,
    pub max_rtt_ms: f64,
    pub max_lost_packets: u64,
    pub max_congestion_events: u64,
    pub tunnel_errors: u64,
    pub peak_temp_c: u32,
    pub peak_power_w: u32,
    pub min_usable_vram_mib: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeaknessFinding {
    pub severity: String,
    pub category: String,
    pub title: String,
    pub evidence: String,
    pub recommendation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineTelemetryReport {
    pub analyzed_at_epoch_ms: u64,
    pub window_hours: Option<u64>,
    pub scanned_roots: Vec<String>,
    pub jsonl_files_parsed: usize,
    pub text_logs_parsed: usize,
    pub worker_stderr_logs_parsed: usize,
    pub total_flight_events: u64,
    pub events_by_subsystem: BTreeMap<String, u64>,
    pub runtime_health: Value,
    pub inference_summary: Value,
    pub per_model_stats: Vec<ModelFlightStats>,
    pub per_peer_stats: Vec<PeerFlightStats>,
    pub supervisor_summary: Value,
    pub worker_stderr_signatures: BTreeMap<String, u64>,
    #[serde(default)]
    pub legacy_text_log_summary: Value,
    pub weaknesses: Vec<WeaknessFinding>,
}

fn percentile_f64(vals: &mut [f64], p: f64) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = (((vals.len() - 1) as f64) * p.clamp(0.0, 1.0)).round() as usize;
    Some((vals[idx] * 100.0).round() / 100.0)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn collect_files_bounded(root: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 || !root.exists() {
        return;
    }
    if root.is_file() {
        out.push(root.to_path_buf());
        return;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_file() {
            out.push(p);
        } else if p.is_dir() {
            let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
            // Never recurse into archived `exports` bundles so previous snapshots are never double-counted.
            if name == "exports" {
                continue;
            }
            if matches!(
                name.as_str(),
                "telemetry" | "logs" | "runtime" | "node"
            ) || depth == 0
            {
                collect_files_bounded(&p, depth + 1, out);
            }
        }
    }
}

fn parse_trailing_u64(line: &str, key: &str) -> Option<u64> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    let digits: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u64>().ok()
}

/// Discovers standard cross-OS RustMesh log and telemetry roots without any hardcoded paths.
pub fn discover_default_telemetry_roots() -> Vec<PathBuf> {
    let mut roots = BTreeSet::new();
    for env_key in ["RUSTMESH_DATA_DIR", "RUSTMESH_RUNTIME_DIR", "RUSTMESH_NODE_DIR"] {
        if let Ok(val) = std::env::var(env_key) {
            let p = PathBuf::from(val.trim());
            if !p.as_os_str().is_empty() && p.exists() {
                roots.insert(p);
            }
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let p = PathBuf::from(local_app).join("RustMesh");
        if p.exists() {
            roots.insert(p);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let p = PathBuf::from(xdg).join("rustmesh");
        if p.exists() {
            roots.insert(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let hp = PathBuf::from(home);
        for cand in [
            hp.join("Library").join("Application Support").join("RustMesh"),
            hp.join(".local").join("share").join("rustmesh"),
            hp.join(".rustmesh"),
        ] {
            if cand.exists() {
                roots.insert(cand);
            }
        }
    }
    roots.into_iter().collect()
}

/// Analyses persisted flight-recorder JSONL streams, daemon/node text logs, and worker stderr
/// logs completely offline (requires zero running daemon or network connectivity).
pub fn analyze_offline_telemetry(
    roots: &[PathBuf],
    since_hours: Option<u64>,
) -> OfflineTelemetryReport {
    let now_ms = now_epoch_ms_u64();
    let cutoff_ms = since_hours.map(|h| now_ms.saturating_sub(h.saturating_mul(3_600_000)));

    let mut files = Vec::new();
    for r in roots {
        collect_files_bounded(r, 0, &mut files);
    }
    files.sort();
    files.dedup();

    let mut jsonl_files_parsed = 0usize;
    let mut text_logs_parsed = 0usize;
    let mut worker_stderr_logs_parsed = 0usize;
    let mut total_flight_events = 0u64;
    let mut events_by_subsystem: BTreeMap<String, u64> = BTreeMap::new();

    // Only fold untimestamped legacy text logs into active weakness metrics when no structured
    // JSONL flight logs exist AND no time window (`--hours`) was requested. Otherwise preserve
    // their counts in `legacy_text_log_summary` so pre-fix history never pollutes fresh windows.
    let has_structured_jsonl = files.iter().any(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("flight-recorder.jsonl")
    });
    let fold_legacy_text_logs = !has_structured_jsonl && cutoff_ms.is_none();
    let mut legacy_text_stalls = 0u64;
    let mut legacy_text_wedges = 0u64;
    let mut legacy_text_slow_http = 0u64;
    let mut legacy_text_hb_timeouts = 0u64;
    let mut legacy_text_non_zero_restarts = 0u64;

    // Runtime accumulators
    let mut lag_samples: Vec<f64> = Vec::new();
    let mut lag_stalls_50 = 0u64;
    let mut lag_wedges_250 = 0u64;
    let mut slow_http_by_route: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut daemon_restarts = 0u64;

    // Inference accumulators
    #[derive(Default)]
    struct ModelAcc {
        total: u64,
        ok: u64,
        aborted: u64,
        err: u64,
        len_stops: u64,
        decode: Vec<f64>,
        prefill: Vec<f64>,
        ttft: Vec<f64>,
        wall: Vec<f64>,
    }
    let mut models: BTreeMap<String, ModelAcc> = BTreeMap::new();

    // Peer / QUIC accumulators
    #[derive(Default)]
    struct PeerAcc {
        disconnects: u64,
        hb_timeouts: u64,
        max_rtt: f64,
        max_lost: u64,
        max_cong: u64,
        tunnel_errors: u64,
        peak_temp: u32,
        peak_power: u32,
        min_usable_vram: Option<u64>,
    }
    let mut peers: BTreeMap<String, PeerAcc> = BTreeMap::new();

    // Supervisor accumulators
    let mut spawns_total = 0u64;
    let mut spawns_failed = 0u64;
    let mut spawn_ready_ms: Vec<f64> = Vec::new();
    let mut early_exits = 0u64;
    let mut hub_peak_temp_c = 0u32;
    let mut hub_wddm_spill_events = 0u64;
    let mut patrol_actions = 0u64;

    // Worker stderr signatures
    let mut stderr_sigs: BTreeMap<String, u64> = BTreeMap::new();

    for path in &files {
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if fname.contains("flight-recorder.jsonl") {
            let Ok(raw) = fs::read_to_string(path) else {
                continue;
            };
            jsonl_files_parsed += 1;
            for line in raw.lines() {
                let Ok(rec) = serde_json::from_str::<FlightRecord>(line) else {
                    continue;
                };
                if cutoff_ms.is_some_and(|c| rec.ts_ms < c) {
                    continue;
                }
                total_flight_events += 1;
                *events_by_subsystem.entry(rec.subsystem.clone()).or_insert(0) += 1;
                let f = &rec.fields;
                match (rec.subsystem.as_str(), rec.event.as_str()) {
                    ("runtime", "event_loop_lag") => {
                        if let Some(ms) = f.get("lag_ms").and_then(Value::as_u64) {
                            lag_samples.push(ms as f64);
                            if ms > 50 {
                                lag_stalls_50 += 1;
                            }
                            if ms >= 250 {
                                lag_wedges_250 += 1;
                            }
                        }
                    }
                    ("runtime", "slow_http") => {
                        let method = f.get("method").and_then(Value::as_str).unwrap_or("GET");
                        let route = f.get("path").and_then(Value::as_str).unwrap_or("/");
                        if let Some(ms) = f.get("duration_ms").and_then(Value::as_u64) {
                            slow_http_by_route
                                .entry(format!("{method} {route}"))
                                .or_default()
                                .push(ms as f64);
                        }
                    }
                    ("runtime", "daemon_boot") => {
                        daemon_restarts += 1;
                    }
                    ("inference", "completion") => {
                        let model = f
                            .get("model")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown")
                            .to_string();
                        let acc = models.entry(model).or_default();
                        acc.total += 1;
                        if f.get("ok").and_then(Value::as_bool).unwrap_or(false) {
                            acc.ok += 1;
                        } else if f.get("client_aborted").and_then(Value::as_bool).unwrap_or(false) {
                            acc.aborted += 1;
                        } else {
                            acc.err += 1;
                        }
                        if f.get("hit_token_limit").and_then(Value::as_bool).unwrap_or(false) {
                            acc.len_stops += 1;
                        }
                        if let Some(v) = f.get("decode_tok_s").and_then(Value::as_f64) {
                            if v > 0.0 {
                                acc.decode.push(v);
                            }
                        }
                        if let Some(v) = f.get("prefill_tok_s").and_then(Value::as_f64) {
                            if v > 0.0 {
                                acc.prefill.push(v);
                            }
                        }
                        if let Some(v) = f.get("ttft_ms").and_then(Value::as_f64) {
                            if v > 0.0 {
                                acc.ttft.push(v);
                            }
                        }
                        if let Some(v) = f.get("wall_ms").and_then(Value::as_f64) {
                            if v > 0.0 {
                                acc.wall.push(v);
                            }
                        }
                    }
                    ("quic_mesh", "peer_sample") | ("peer_node", "session_sample") => {
                        let nid = f
                            .get("node_id")
                            .and_then(Value::as_str)
                            .unwrap_or("peer")
                            .to_string();
                        let acc = peers.entry(nid).or_default();
                        if let Some(rtt) = f.get("rtt_ms").and_then(Value::as_f64) {
                            acc.max_rtt = acc.max_rtt.max(rtt);
                        }
                        if let Some(lost) = f.get("quic_lost_packets").and_then(Value::as_u64) {
                            acc.max_lost = acc.max_lost.max(lost);
                        }
                        if let Some(cong) = f.get("quic_congestion_events").and_then(Value::as_u64) {
                            acc.max_cong = acc.max_cong.max(cong);
                        }
                        if f.get("tunnel_error")
                            .and_then(Value::as_str)
                            .is_some_and(|s| {
                                let t = s.trim();
                                !t.is_empty() && t != "peer_gpu_reserved_for_idle_model"
                            })
                        {
                            acc.tunnel_errors += 1;
                        }
                        if let Some(t) = f.get("gpu_temp_c").and_then(Value::as_u64) {
                            acc.peak_temp = acc.peak_temp.max(t as u32);
                        }
                        if let Some(w) = f.get("gpu_power_w").and_then(Value::as_u64) {
                            acc.peak_power = acc.peak_power.max(w as u32);
                        }
                        if let Some(v) = f.get("usable_vram_mib").and_then(Value::as_u64) {
                            if v > 0 {
                                acc.min_usable_vram = Some(
                                    acc.min_usable_vram.map_or(v, |prev| prev.min(v)),
                                );
                            }
                        }
                    }
                    ("quic_mesh", "peer_disconnect") | ("peer_node", "session_ended") => {
                        let nid = f
                            .get("node_id")
                            .and_then(Value::as_str)
                            .unwrap_or("peer")
                            .to_string();
                        let acc = peers.entry(nid).or_default();
                        acc.disconnects += 1;
                        let reason = f.get("reason").and_then(Value::as_str).unwrap_or("");
                        if reason.to_ascii_lowercase().contains("heartbeat") {
                            acc.hb_timeouts += 1;
                        }
                    }
                    ("supervisor", "worker_spawn") | ("peer_node", "remote_serve_ready") => {
                        spawns_total += 1;
                        if let Some(ms) = f.get("ready_ms").and_then(Value::as_u64) {
                            spawn_ready_ms.push(ms as f64);
                        }
                    }
                    ("supervisor", "worker_spawn_failed") | ("peer_node", "remote_serve_failed") => {
                        let err_txt = f.get("error").and_then(Value::as_str).unwrap_or("");
                        if !err_txt.contains("stopped_by_operator_or_yield") {
                            spawns_total += 1;
                            spawns_failed += 1;
                            if f.get("early_exit").and_then(Value::as_bool).unwrap_or(false) {
                                early_exits += 1;
                            }
                        }
                    }
                    ("hardware", "hub_sample") => {
                        if let Some(t) = f.get("gpu_temp_c").and_then(Value::as_u64) {
                            hub_peak_temp_c = hub_peak_temp_c.max(t as u32);
                        }
                        if f.get("wddm_spill_risk").and_then(Value::as_bool).unwrap_or(false) {
                            hub_wddm_spill_events += 1;
                        }
                    }
                    ("sentinel", "patrol_action") => {
                        patrol_actions += 1;
                    }
                    _ => {}
                }
            }
        } else if fname == "rustmesh-daemon.log" || fname == "rustmesh-node.log" {
            let Ok(raw) = fs::read_to_string(path) else {
                continue;
            };
            text_logs_parsed += 1;
            for line in raw.lines() {
                if line.contains("EVENT_LOOP_LAG") {
                    if let Some(ms) = parse_trailing_u64(line, "lag_ms=") {
                        if ms > 50 {
                            legacy_text_stalls += 1;
                        }
                        if ms >= 250 {
                            legacy_text_wedges += 1;
                        }
                        if fold_legacy_text_logs {
                            lag_samples.push(ms as f64);
                            if ms > 50 {
                                lag_stalls_50 += 1;
                            }
                            if ms >= 250 {
                                lag_wedges_250 += 1;
                            }
                        }
                    }
                } else if line.contains("SLOW_HTTP") {
                    if let Some(pos) = line.find("SLOW_HTTP]") {
                        let tail = line[pos + "SLOW_HTTP]".len()..].trim();
                        let parts: Vec<&str> = tail.split_whitespace().collect();
                        if parts.len() >= 6 {
                            let route_key = format!("{} {}", parts[0], parts[1]);
                            let ms_str = parts[5].trim_end_matches("ms");
                            if let Ok(ms) = ms_str.parse::<u64>() {
                                legacy_text_slow_http += 1;
                                if fold_legacy_text_logs {
                                    slow_http_by_route
                                        .entry(route_key)
                                        .or_default()
                                        .push(ms as f64);
                                }
                            }
                        }
                    }
                } else if line.contains("heartbeat timed out") {
                    legacy_text_hb_timeouts += 1;
                    if fold_legacy_text_logs {
                        let acc = peers.entry("peer-log".to_string()).or_default();
                        acc.disconnects += 1;
                        acc.hb_timeouts += 1;
                    }
                } else if line.contains("exited (exit code:") && !line.contains("exit code: 0") {
                    legacy_text_non_zero_restarts += 1;
                    if fold_legacy_text_logs {
                        daemon_restarts += 1;
                    }
                }
            }
        } else if fname.ends_with("stderr.log") {
            if let Some(c) = cutoff_ms {
                let mtime_ms = fs::metadata(path)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
                    .unwrap_or(now_ms);
                if mtime_ms < c {
                    continue;
                }
            }
            let Ok(raw) = fs::read_to_string(path) else {
                continue;
            };
            worker_stderr_logs_parsed += 1;
            let checks = [
                ("ggml_assert_crash", "GGML_ASSERT"),
                ("speculative_draft_mismatch", "failed to initialize speculative decoding"),
                ("slot_prompt_sharing_needs_kv_unified", "it needs --kv-unified"),
                ("slot_prompt_sharing_cache_reuse_conflict", "not compatible with --cache-reuse"),
                ("cache_reuse_unsupported", "cache_reuse is not supported"),
                ("cuda_out_of_memory", "out of memory"),
                ("llama_context_init_failed", "failed to initialize the context"),
            ];
            for (sig, needle) in checks {
                let cnt = raw.lines().filter(|l| l.contains(needle)).count() as u64;
                if cnt > 0 {
                    *stderr_sigs.entry(sig.to_string()).or_insert(0) += cnt;
                }
            }
        }
    }

    let mut per_model_stats: Vec<ModelFlightStats> = models
        .into_iter()
        .map(|(model, mut acc)| ModelFlightStats {
            model,
            total_requests: acc.total,
            ok_requests: acc.ok,
            aborted_requests: acc.aborted,
            error_requests: acc.err,
            length_stop_requests: acc.len_stops,
            p50_decode_tok_s: percentile_f64(&mut acc.decode, 0.50),
            p95_decode_tok_s: percentile_f64(&mut acc.decode, 0.95),
            p50_prefill_tok_s: percentile_f64(&mut acc.prefill, 0.50),
            p50_ttft_ms: percentile_f64(&mut acc.ttft, 0.50),
            p95_ttft_ms: percentile_f64(&mut acc.ttft, 0.95),
            p95_wall_ms: percentile_f64(&mut acc.wall, 0.95),
        })
        .collect();
    per_model_stats.sort_by_key(|b| std::cmp::Reverse(b.total_requests));

    let per_peer_stats: Vec<PeerFlightStats> = peers
        .into_iter()
        .map(|(node_id, acc)| PeerFlightStats {
            node_id,
            disconnects: acc.disconnects,
            heartbeat_timeouts: acc.hb_timeouts,
            max_rtt_ms: round2(acc.max_rtt),
            max_lost_packets: acc.max_lost,
            max_congestion_events: acc.max_cong,
            tunnel_errors: acc.tunnel_errors,
            peak_temp_c: acc.peak_temp,
            peak_power_w: acc.peak_power,
            min_usable_vram_mib: acc.min_usable_vram,
        })
        .collect();

    let slow_routes_json: BTreeMap<String, Value> = slow_http_by_route
        .iter()
        .map(|(route, samples)| {
            let mut s = samples.clone();
            (
                route.clone(),
                json!({
                    "count": s.len(),
                    "p50_ms": percentile_f64(&mut s, 0.50),
                    "p95_ms": percentile_f64(&mut s, 0.95),
                    "max_ms": s.iter().copied().reduce(f64::max).map(round2),
                }),
            )
        })
        .collect();

    // Synthesize ranked weaknesses & actionable tuning recommendations
    let mut weaknesses: Vec<WeaknessFinding> = Vec::new();
    let max_lag_ms = lag_samples.iter().copied().reduce(f64::max).unwrap_or(0.0);
    if lag_wedges_250 > 0 {
        weaknesses.push(WeaknessFinding {
            severity: "CRITICAL".to_string(),
            category: "event_loop".to_string(),
            title: format!("Tokio event-loop wedges detected ({lag_wedges_250} >= 250 ms, max {max_lag_ms:.0} ms)"),
            evidence: format!("{lag_stalls_50} stalls > 50 ms across {} sampled events", lag_samples.len()),
            recommendation: "Audit synchronous filesystem/subprocess calls on Tokio handlers; offload all disk/probe work to cached background tasks or spawn_blocking.".to_string(),
        });
    } else if lag_stalls_50 > 0 {
        weaknesses.push(WeaknessFinding {
            severity: "MEDIUM".to_string(),
            category: "event_loop".to_string(),
            title: format!("Minor Tokio event-loop lag spikes ({lag_stalls_50} > 50 ms, max {max_lag_ms:.0} ms)"),
            evidence: "No >= 250 ms wedges observed.".to_string(),
            recommendation: "Monitor during heavy multi-GB GGUF loads and keep lock scopes under 1 ms.".to_string(),
        });
    }

    for (route, samples) in &slow_http_by_route {
        let max_ms = samples.iter().copied().reduce(f64::max).unwrap_or(0.0);
        weaknesses.push(WeaknessFinding {
            severity: if max_ms >= 2_000.0 { "CRITICAL" } else { "HIGH" }.to_string(),
            category: "control_plane_latency".to_string(),
            title: format!("Slow control-plane endpoint `{route}` ({} slow calls, max {max_ms:.0} ms)", samples.len()),
            evidence: format!("Exceeded 500 ms threshold {} time(s).", samples.len()),
            recommendation: "Eliminate uncached filesystem scans, subprocess calls, or long mutex holds along this route.".to_string(),
        });
    }

    for peer in &per_peer_stats {
        if peer.heartbeat_timeouts > 0 {
            weaknesses.push(WeaknessFinding {
                severity: "HIGH".to_string(),
                category: "quic_stability".to_string(),
                title: format!("Peer '{}' dropped {} time(s) on heartbeat timeout", peer.node_id, peer.heartbeat_timeouts),
                evidence: format!("Total disconnects: {}, max RTT: {:.2} ms, max lost packets: {}", peer.disconnects, peer.max_rtt_ms, peer.max_lost_packets),
                recommendation: "Keep bidirectional QUIC priority=1 on heartbeat streams, throttle peer model-dir rescans, and ensure Hub event-loop lag stays < 50 ms.".to_string(),
            });
        }
        if peer.max_lost_packets > 100 {
            weaknesses.push(WeaknessFinding {
                severity: "MEDIUM".to_string(),
                category: "network_loss".to_string(),
                title: format!("Peer '{}' observed {} lost QUIC packets", peer.node_id, peer.max_lost_packets),
                evidence: format!("Congestion events: {}, max RTT: {:.2} ms", peer.max_congestion_events, peer.max_rtt_ms),
                recommendation: "Prefer wired Ethernet over Wi-Fi for multi-node tensor splits or tune Wi-Fi power saving / router QoS.".to_string(),
            });
        }
        if peer.peak_temp_c >= 80 {
            weaknesses.push(WeaknessFinding {
                severity: "HIGH".to_string(),
                category: "thermal".to_string(),
                title: format!("Peer '{}' reached {}C peak GPU temperature", peer.node_id, peer.peak_temp_c),
                evidence: format!("Peak draw: {}W", peer.peak_power_w),
                recommendation: "Increase fan curve or lower peer power limit / thermal warn threshold to avoid boost clock throttling.".to_string(),
            });
        }
    }

    if spawns_failed > 0 || stderr_sigs.contains_key("ggml_assert_crash") {
        weaknesses.push(WeaknessFinding {
            severity: "CRITICAL".to_string(),
            category: "worker_stability".to_string(),
            title: format!("Worker startup failures or crashes detected ({spawns_failed} failed spawns, {} GGML asserts)", stderr_sigs.get("ggml_assert_crash").copied().unwrap_or(0)),
            evidence: format!("Early exits: {early_exits}; stderr signatures: {stderr_sigs:?}"),
            recommendation: "Inspect exact stderr tail for mismatched drafter flags, VRAM ceiling breaches, or engine version skew.".to_string(),
        });
    }

    if let Some(&cnt) = stderr_sigs.get("slot_prompt_sharing_needs_kv_unified") {
        weaknesses.push(WeaknessFinding {
            severity: "MEDIUM".to_string(),
            category: "inference_tuning".to_string(),
            title: format!("Multi-slot unified KV disabled in {cnt} worker log(s)"),
            evidence: "llama-server reported: it needs --kv-unified".to_string(),
            recommendation: "Pass --kv-unified when --parallel > 1 so concurrent requests share unified context and cached prompt prefixes.".to_string(),
        });
    }

    for m in &per_model_stats {
        if m.error_requests > 0 {
            weaknesses.push(WeaknessFinding {
                severity: "HIGH".to_string(),
                category: "inference_reliability".to_string(),
                title: format!("Model '{}' had {}/{} failed requests", m.model, m.error_requests, m.total_requests),
                evidence: format!("p95 wall latency: {:?} ms", m.p95_wall_ms),
                recommendation: "Check timeout budgets, KV cache headroom, and concurrent slot limits for this model.".to_string(),
            });
        }
    }

    let sev_rank = |s: &str| match s {
        "CRITICAL" => 0u8,
        "HIGH" => 1,
        "MEDIUM" => 2,
        _ => 3,
    };
    weaknesses.sort_by_key(|a| sev_rank(&a.severity));

    let total_inf: u64 = per_model_stats.iter().map(|m| m.total_requests).sum();
    let total_inf_err: u64 = per_model_stats.iter().map(|m| m.error_requests).sum();

    OfflineTelemetryReport {
        analyzed_at_epoch_ms: now_ms,
        window_hours: since_hours,
        scanned_roots: roots.iter().map(|p| p.display().to_string()).collect(),
        jsonl_files_parsed,
        text_logs_parsed,
        worker_stderr_logs_parsed,
        total_flight_events,
        events_by_subsystem,
        runtime_health: json!({
            "event_loop_stalls_over_50ms": lag_stalls_50,
            "event_loop_wedges_over_250ms": lag_wedges_250,
            "event_loop_p95_lag_ms": percentile_f64(&mut lag_samples, 0.95),
            "event_loop_max_lag_ms": round2(max_lag_ms),
            "non_zero_restarts": daemon_restarts,
            "slow_http_routes": slow_routes_json,
            "hub_peak_temp_c": hub_peak_temp_c,
            "hub_wddm_spill_events": hub_wddm_spill_events,
            "patrol_actions_recorded": patrol_actions,
        }),
        inference_summary: json!({
            "total_requests": total_inf,
            "error_requests": total_inf_err,
            "success_rate_pct": if total_inf > 0 { round2(((total_inf - total_inf_err) as f64 / total_inf as f64) * 100.0) } else { 100.0 },
        }),
        per_model_stats,
        per_peer_stats,
        supervisor_summary: json!({
            "spawns_total": spawns_total,
            "spawns_failed": spawns_failed,
            "early_exits": early_exits,
            "p50_ready_ms": percentile_f64(&mut spawn_ready_ms, 0.50),
            "p95_ready_ms": percentile_f64(&mut spawn_ready_ms, 0.95),
        }),
        worker_stderr_signatures: stderr_sigs,
        legacy_text_log_summary: json!({
            "folded_into_window": fold_legacy_text_logs,
            "text_logs_parsed": text_logs_parsed,
            "event_loop_stalls_legacy": legacy_text_stalls,
            "event_loop_wedges_legacy": legacy_text_wedges,
            "slow_http_lines_legacy": legacy_text_slow_http,
            "heartbeat_timeouts_legacy": legacy_text_hb_timeouts,
            "non_zero_restarts_legacy": legacy_text_non_zero_restarts,
        }),
        weaknesses,
    }
}

impl OfflineTelemetryReport {
    pub fn render_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str("# RustMesh Offline Telemetry & Weakness Report\n\n");
        md.push_str(&format!(
            "- **Files parsed:** {} flight-recorder JSONL, {} daemon/node logs, {} worker stderr logs ({} structured events)\n",
            self.jsonl_files_parsed,
            self.text_logs_parsed,
            self.worker_stderr_logs_parsed,
            self.total_flight_events
        ));
        md.push_str(&format!(
            "- **Runtime health:** {} stalls (>50 ms), {} wedges (>=250 ms), max lag {} ms\n",
            self.runtime_health["event_loop_stalls_over_50ms"],
            self.runtime_health["event_loop_wedges_over_250ms"],
            self.runtime_health["event_loop_max_lag_ms"]
        ));
        md.push_str(&format!(
            "- **Inference:** {} total requests ({}% success)\n\n",
            self.inference_summary["total_requests"],
            self.inference_summary["success_rate_pct"]
        ));

        md.push_str("## Ranked Weaknesses & Tuning Actions\n\n");
        if self.weaknesses.is_empty() {
            md.push_str("No weaknesses detected in the analysed telemetry window.\n\n");
        } else {
            for w in &self.weaknesses {
                md.push_str(&format!(
                    "- **[{}] ({}) {}**\n  - Evidence: {}\n  - Action: {}\n",
                    w.severity, w.category, w.title, w.evidence, w.recommendation
                ));
            }
            md.push('\n');
        }

        if !self.per_model_stats.is_empty() {
            md.push_str("## Per-Model Inference Telemetry\n\n");
            md.push_str("| Model | Reqs | Err | LenStop | p50 Decode tok/s | p50 Prefill tok/s | p50 TTFT ms | p95 Wall ms |\n");
            md.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
            for m in &self.per_model_stats {
                let fmt_opt = |v: Option<f64>| v.map(|x| format!("{x:.2}")).unwrap_or_else(|| "--".to_string());
                md.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
                    m.model,
                    m.total_requests,
                    m.error_requests,
                    m.length_stop_requests,
                    fmt_opt(m.p50_decode_tok_s),
                    fmt_opt(m.p50_prefill_tok_s),
                    fmt_opt(m.p50_ttft_ms),
                    fmt_opt(m.p95_wall_ms)
                ));
            }
            md.push('\n');
        }

        if !self.per_peer_stats.is_empty() {
            md.push_str("## Per-Peer QUIC & Thermal Stability\n\n");
            md.push_str("| Peer | Disconnects | HB Timeouts | Max RTT ms | Max Lost Pkts | Congestion | Tunnel Errs | Peak Temp C |\n");
            md.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
            for p in &self.per_peer_stats {
                md.push_str(&format!(
                    "| {} | {} | {} | {:.2} | {} | {} | {} | {} |\n",
                    p.node_id,
                    p.disconnects,
                    p.heartbeat_timeouts,
                    p.max_rtt_ms,
                    p.max_lost_packets,
                    p.max_congestion_events,
                    p.tunnel_errors,
                    p.peak_temp_c
                ));
            }
            md.push('\n');
        }

        md
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_for_jsonl_lines(path: &Path, expected_lines: usize) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            if let Ok(raw) = fs::read_to_string(path) {
                if raw.lines().filter(|l| !l.trim().is_empty()).count() >= expected_lines {
                    return;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn offline_analyser_ingests_jsonl_text_and_stderr_and_ranks_weaknesses() {
        let dir = std::env::temp_dir().join(format!(
            "rustmesh_flight_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let tel_dir = dir.join("runtime").join("telemetry");
        let log_dir = dir.join("logs");
        let wlog_dir = dir.join("runtime").join("logs");
        fs::create_dir_all(&tel_dir).unwrap();
        fs::create_dir_all(&log_dir).unwrap();
        fs::create_dir_all(&wlog_dir).unwrap();

        let rec = FlightRecorder::open(tel_dir.join("hub-flight-recorder.jsonl"), "hub");
        rec.record("runtime", "event_loop_lag", "warn", json!({ "lag_ms": 320 }));
        rec.record(
            "runtime",
            "slow_http",
            "warn",
            json!({ "method": "GET", "path": "/v1/rustmesh/diagnostics", "duration_ms": 2400 }),
        );
        rec.record(
            "inference",
            "completion",
            "info",
            json!({
                "model": "test-model-12b",
                "ok": true,
                "decode_tok_s": 120.5,
                "prefill_tok_s": 880.0,
                "ttft_ms": 140.0,
                "wall_ms": 950.0,
                "hit_token_limit": false
            }),
        );
        rec.record(
            "quic_mesh",
            "peer_disconnect",
            "warn",
            json!({ "node_id": "peer-a", "reason": "heartbeat timed out" }),
        );
        drop(rec);
        wait_for_jsonl_lines(&tel_dir.join("hub-flight-recorder.jsonl"), 4);

        fs::write(
            wlog_dir.join("rustmesh_worker_test.stderr.log"),
            "prompt sharing between slots is disabled: it needs --kv-unified\n",
        )
        .unwrap();

        let report = analyze_offline_telemetry(std::slice::from_ref(&dir), None);
        assert_eq!(report.jsonl_files_parsed, 1);
        assert_eq!(report.worker_stderr_logs_parsed, 1);
        assert_eq!(report.total_flight_events, 4);
        assert_eq!(report.per_model_stats.len(), 1);
        assert_eq!(report.per_model_stats[0].p50_decode_tok_s, Some(120.5));
        assert!(report.weaknesses.iter().any(|w| w.category == "event_loop" && w.severity == "CRITICAL"));
        assert!(report.weaknesses.iter().any(|w| w.category == "quic_stability"));
        assert!(report.weaknesses.iter().any(|w| w.category == "inference_tuning"));
        assert!(report.render_markdown().contains("Ranked Weaknesses"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn windowed_analysis_ignores_legacy_text_logs_and_archived_exports() {
        let dir = std::env::temp_dir().join(format!(
            "rustmesh_flight_window_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let tel_dir = dir.join("runtime").join("telemetry");
        let export_peer_dir = tel_dir
            .join("exports")
            .join("fleet-bundle-old")
            .join("peers")
            .join("old-peer")
            .join("telemetry");
        let log_dir = dir.join("logs");
        fs::create_dir_all(&tel_dir).unwrap();
        fs::create_dir_all(&export_peer_dir).unwrap();
        fs::create_dir_all(&log_dir).unwrap();

        let rec = FlightRecorder::open(tel_dir.join("hub-flight-recorder.jsonl"), "hub");
        rec.record(
            "inference",
            "completion",
            "info",
            json!({ "model": "clean-model", "ok": true, "decode_tok_s": 140.0, "wall_ms": 400.0 }),
        );
        drop(rec);
        wait_for_jsonl_lines(&tel_dir.join("hub-flight-recorder.jsonl"), 1);

        // Put a fake archived export bundle with a critical lag event inside `exports/`
        let old_rec = FlightRecorder::open(
            export_peer_dir.join("node-flight-recorder.jsonl"),
            "old-peer",
        );
        old_rec.record("runtime", "event_loop_lag", "error", json!({ "lag_ms": 9999 }));
        drop(old_rec);
        wait_for_jsonl_lines(&export_peer_dir.join("node-flight-recorder.jsonl"), 1);

        // Put an untimestamped historical daemon log with pre-fix errors
        fs::write(
            log_dir.join("rustmesh-daemon.log"),
            "[rustmesh-telemetry EVENT_LOOP_LAG] lag_ms=4200 (> 50ms threshold)\n\
             [rustmesh-telemetry SLOW_HTTP] GET /health -> 200 in 29889ms\n",
        )
        .unwrap();

        let report = analyze_offline_telemetry(std::slice::from_ref(&dir), Some(1));
        assert_eq!(report.jsonl_files_parsed, 1);
        assert_eq!(report.total_flight_events, 1);
        assert!(
            report.weaknesses.is_empty(),
            "Legacy text logs and archived exports must not pollute windowed structured reports: {:?}",
            report.weaknesses
        );
        assert_eq!(report.legacy_text_log_summary["folded_into_window"], false);
        assert_eq!(report.legacy_text_log_summary["event_loop_wedges_legacy"], 1);
        assert_eq!(report.legacy_text_log_summary["slow_http_lines_legacy"], 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn intentional_idle_model_reservation_is_not_counted_as_tunnel_error() {
        let dir = std::env::temp_dir().join(format!(
            "rustmesh_flight_idle_res_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let tel_dir = dir.join("runtime").join("telemetry");
        fs::create_dir_all(&tel_dir).unwrap();

        let rec = FlightRecorder::open(tel_dir.join("hub-flight-recorder.jsonl"), "hub");
        rec.record(
            "quic_mesh",
            "peer_sample",
            "info",
            json!({
                "node_id": "peer-reserved",
                "rtt_ms": 0.5,
                "quic_lost_packets": 0,
                "quic_congestion_events": 0,
                "tunnel_error": "peer_gpu_reserved_for_idle_model"
            }),
        );
        rec.record(
            "quic_mesh",
            "peer_sample",
            "warn",
            json!({
                "node_id": "peer-real-err",
                "rtt_ms": 0.5,
                "quic_lost_packets": 0,
                "quic_congestion_events": 0,
                "tunnel_error": "local_rpc_connect_failed"
            }),
        );
        drop(rec);
        wait_for_jsonl_lines(&tel_dir.join("hub-flight-recorder.jsonl"), 2);

        let report = analyze_offline_telemetry(std::slice::from_ref(&dir), Some(1));
        let reserved = report
            .per_peer_stats
            .iter()
            .find(|p| p.node_id == "peer-reserved")
            .expect("peer-reserved row missing");
        let real_err = report
            .per_peer_stats
            .iter()
            .find(|p| p.node_id == "peer-real-err")
            .expect("peer-real-err row missing");
        assert_eq!(reserved.tunnel_errors, 0);
        assert_eq!(real_err.tunnel_errors, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn intentional_spawn_cancel_is_not_counted_as_worker_crash() {
        let dir = std::env::temp_dir().join(format!(
            "rustmesh_fr_cancel_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let tel_dir = dir.join("runtime").join("telemetry");
        fs::create_dir_all(&tel_dir).unwrap();

        let rec = FlightRecorder::open(tel_dir.join("hub-flight-recorder.jsonl"), "hub");
        rec.record(
            "supervisor",
            "worker_spawn_failed",
            "error",
            json!({
                "worker_id": "w-cancelled",
                "error": "Worker exited before becoming ready. stderr tail: stopped_by_operator_or_yield",
                "early_exit": false
            }),
        );
        drop(rec);
        wait_for_jsonl_lines(&tel_dir.join("hub-flight-recorder.jsonl"), 1);

        let report = analyze_offline_telemetry(std::slice::from_ref(&dir), Some(1));
        assert_eq!(report.supervisor_summary["spawns_failed"], 0);
        assert!(
            !report
                .weaknesses
                .iter()
                .any(|w| w.category == "worker_stability"),
            "intentional operator/yield cancellations must not emit CRITICAL worker_stability"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
