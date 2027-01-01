//! Cross-engine Prometheus metrics parsing, TCP RPC peer probing, and worker readiness checks.

use std::net::{SocketAddr, TcpStream};

use super::*;

/// (`vLLM`, `SGLang`, `mistral.rs`, `llama.cpp`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct WorkerLiveMetricsSnapshot {
    pub prompt_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub kv_cache_usage_pct: Option<f64>,
    pub requests_running: Option<u64>,
    pub requests_waiting: Option<u64>,
    pub prefix_cache_hit_pct: Option<f64>,
}

impl WorkerLiveMetricsSnapshot {
    pub fn has_any(&self) -> bool {
        self.prompt_tok_s.is_some()
            || self.decode_tok_s.is_some()
            || self.kv_cache_usage_pct.is_some()
            || self.requests_running.is_some()
            || self.requests_waiting.is_some()
            || self.prefix_cache_hit_pct.is_some()
    }
}

enum MetricSampleFetch {
    Ok(String),
    NotFoundOrError,
    TimedOut,
}

/// Fetch a bounded response from a managed engine. Do not interpret error pages as metrics,
/// and distinguish timeouts from HTTP 404 so busy RPC workers never receive redundant fallback probes.
async fn fetch_sample(client: &reqwest::Client, port: u16, path: &str) -> MetricSampleFetch {
    const LIMIT: usize = 4 * 1024 * 1024;
    let response = match client
        .get(format!("http://127.0.0.1:{port}/{path}"))
        .header(reqwest::header::CONNECTION, "close")
        .timeout(Duration::from_millis(2500))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) if e.is_timeout() => return MetricSampleFetch::TimedOut,
        Err(_) => return MetricSampleFetch::NotFoundOrError,
    };
    if !response.status().is_success() {
        return MetricSampleFetch::NotFoundOrError;
    }
    match bounded_text(response, LIMIT).await {
        Some(body) => MetricSampleFetch::Ok(body),
        None => MetricSampleFetch::NotFoundOrError,
    }
}

async fn bounded_text(mut response: reqwest::Response, limit: usize) -> Option<String> {
    if response.content_length().is_some_and(|n| n > limit as u64) {
        return None;
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if chunk.len() > limit - body.len() {
            return None;
        }
        body.extend_from_slice(&chunk);
    }
    String::from_utf8(body).ok()
}

pub(crate) enum ScrapeOutcome {
    Updated(String, u16, WorkerLiveMetricsSnapshot),
    TimedOut(String),
    NoMetrics,
}

/// Fast replicas publish independently, without holding the supervisor lock over I/O.
pub(crate) async fn scrape_worker(
    client: &reqwest::Client,
    supervisor: &std::sync::Mutex<RealProcessSupervisor>,
    target: (String, u16, Instant),
) -> ScrapeOutcome {
    let (id, port, started) = target;
    let sampled = Instant::now();
    let mut snap = match fetch_sample(client, port, "metrics").await {
        MetricSampleFetch::Ok(body) => parse_cross_engine_prometheus_metrics(&body),
        MetricSampleFetch::TimedOut => return ScrapeOutcome::TimedOut(id),
        MetricSampleFetch::NotFoundOrError => WorkerLiveMetricsSnapshot::default(),
    };
    if !snap.has_any() {
        match fetch_sample(client, port, "v1/stats").await {
            MetricSampleFetch::Ok(body) => snap = parse_freetoken_stats_json(&body),
            MetricSampleFetch::TimedOut => return ScrapeOutcome::TimedOut(id),
            MetricSampleFetch::NotFoundOrError => {}
        }
    }
    if !snap.has_any() {
        return ScrapeOutcome::NoMetrics;
    }
    let Ok(mut sup) = supervisor.try_lock() else {
        return ScrapeOutcome::NoMetrics;
    };
    let Some(worker) = sup.workers.get_mut(&id) else {
        return ScrapeOutcome::NoMetrics;
    };
    if !worker.ready
        || worker.port != port
        || worker.started_at != started
        || worker.metrics_updated_at.is_some_and(|at| at >= sampled)
    {
        return ScrapeOutcome::NoMetrics;
    }
    worker.apply_metrics(&snap, sampled);
    ScrapeOutcome::Updated(id, port, snap)
}

/// Parses live Prometheus `/metrics` expositions from `vLLM`, `SGLang`, `mistral.rs`, and `llama.cpp`
/// into normalized KV-cache utilization (0..100%), running/waiting queue depth, prefix hit rate,
/// and prompt/decode throughput.
pub fn parse_cross_engine_prometheus_metrics(body: &str) -> WorkerLiveMetricsSnapshot {
    let mut snap = WorkerLiveMetricsSnapshot::default();
    let mut run_sum: u64 = 0;
    let mut run_seen = false;
    let mut wait_sum: u64 = 0;
    let mut wait_seen = false;

    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(end) = line.find(|c: char| c == '{' || c.is_ascii_whitespace()) else {
            continue;
        };
        let (metric, rest) = line.split_at(end);
        let values = if rest.starts_with('{') {
            let Some((_, tail)) = rest.rsplit_once('}') else { continue };
            tail
        } else {
            rest
        };
        let Some(val_str) = values.split_ascii_whitespace().next() else {
            continue;
        };
        let Ok(val) = val_str.parse::<f64>() else {
            continue;
        };
        if !val.is_finite() || val < 0.0 {
            continue;
        }
        match metric {
            // KV cache utilization across vLLM, SGLang, llama.cpp, mistral.rs
            "vllm:gpu_cache_usage_perc"
            | "vllm:kv_cache_usage_perc"
            | "sglang:token_usage"
            | "llamacpp:kv_cache_usage_ratio"
            | "mistralrs_kv_cache_usage_ratio" => {
                let pct = if val <= 1.0 { val * 100.0 } else { val.min(100.0) };
                let pct = (pct * 10.0).round() / 10.0;
                snap.kv_cache_usage_pct = Some(snap.kv_cache_usage_pct.map_or(pct, |v| v.max(pct)));
            }
            "mistralrs_kv_cache_usage_pct" => {
                let pct = (val.min(100.0) * 10.0).round() / 10.0;
                snap.kv_cache_usage_pct = Some(snap.kv_cache_usage_pct.map_or(pct, |v| v.max(pct)));
            }
            // Active running requests
            "vllm:num_requests_running"
            | "rustmesh_native_requests_running"
            | "sglang:num_running_reqs"
            | "llamacpp:requests_processing"
            | "mistralrs_requests_running" => {
                run_sum = run_sum.saturating_add(val.round() as u64);
                run_seen = true;
            }
            // Queued / waiting requests
            "vllm:num_requests_waiting"
            | "rustmesh_native_requests_waiting"
            | "sglang:num_queue_reqs"
            | "llamacpp:requests_deferred"
            | "mistralrs_requests_waiting" => {
                wait_sum = wait_sum.saturating_add(val.round() as u64);
                wait_seen = true;
            }
            // Prefix cache hit rate
            "vllm:gpu_prefix_cache_hit_rate"
            | "vllm:prefix_cache_hit_rate"
            | "sglang:cache_hit_rate"
            | "mistralrs_prefix_cache_hit_rate" => {
                let pct = if val <= 1.0 { val * 100.0 } else { val.min(100.0) };
                snap.prefix_cache_hit_pct = Some((pct * 10.0).round() / 10.0);
            }
            // Prompt / decode throughput
            "llamacpp:prompt_tokens_seconds"
            | "rustmesh_native_prompt_tok_s"
            | "mistralrs_prompt_tok_s"
            | "sglang:prefill_throughput" => {
                snap.prompt_tok_s = Some((val * 100.0).round() / 100.0);
            }
            "llamacpp:predicted_tokens_seconds"
            | "rustmesh_native_decode_tok_s"
            | "mistralrs_decode_tok_s"
            | "sglang:gen_throughput" => {
                snap.decode_tok_s = Some((val * 100.0).round() / 100.0);
            }
            _ => {}
        }
    }
    if run_seen {
        snap.requests_running = Some(run_sum);
    }
    if wait_seen {
        snap.requests_waiting = Some(wait_sum);
    }
    snap
}

#[test]
fn native_metrics_keep_unmeasured_rates_unknown() {
    let idle = parse_cross_engine_prometheus_metrics(
        "rustmesh_native_requests_running 0\nrustmesh_native_requests_waiting 0\n",
    );
    assert_eq!(idle.requests_running, Some(0));
    assert_eq!(idle.requests_waiting, Some(0));
    assert_eq!(idle.prompt_tok_s, None);
    assert_eq!(idle.decode_tok_s, None);
    let measured = parse_cross_engine_prometheus_metrics(
        "rustmesh_native_prompt_tok_s 2.5\nrustmesh_native_decode_tok_s 1.25\n",
    );
    assert_eq!(measured.prompt_tok_s, Some(2.5));
    assert_eq!(measured.decode_tok_s, Some(1.25));
}

/// Parses FreeToken v0.2.5 JSON telemetry (`GET /v1/stats` and `/v1/cache/status`) into
/// `WorkerLiveMetricsSnapshot` so RustMesh's KV-pressure router and Studio UI track live
/// FreeToken throughput, active/queued requests, KV utilization, and expert/prefix cache hit rates.
pub fn parse_freetoken_stats_json(body: &str) -> WorkerLiveMetricsSnapshot {
    let mut snap = WorkerLiveMetricsSnapshot::default();
    let Ok(val) = serde_json::from_str::<Value>(body) else {
        return snap;
    };
    let num_at = |keys: &[&str]| -> Option<f64> {
        for k in keys {
            let found = if k.starts_with('/') {
                val.pointer(k)
            } else {
                val.get(*k)
            };
            if let Some(n) = found.and_then(Value::as_f64).filter(|x| x.is_finite() && *x >= 0.0) {
                return Some(n);
            }
        }
        None
    };
    if let Some(run) = num_at(&[
        "running_requests",
        "requests_running",
        "active_requests",
        "/scheduler/running",
        "/requests/running",
    ]) {
        snap.requests_running = Some(run.round() as u64);
    }
    if let Some(wait) = num_at(&[
        "waiting_requests",
        "requests_waiting",
        "queued_requests",
        "/scheduler/waiting",
        "/requests/waiting",
    ]) {
        snap.requests_waiting = Some(wait.round() as u64);
    }
    if let Some(kv) = num_at(&[
        "kv_cache_usage_pct",
        "kv_usage_ratio",
        "kv_cache_usage",
        "/memory/kv_usage_pct",
        "/kv_cache/usage_ratio",
    ]) {
        let pct = if kv <= 1.0 { kv * 100.0 } else { kv.min(100.0) };
        snap.kv_cache_usage_pct = Some((pct * 10.0).round() / 10.0);
    }
    if let Some(hit) = num_at(&[
        "expert_cache_hit_rate",
        "moe_cache_hit_rate",
        "prefix_cache_hit_rate",
        "cache_hit_rate",
        "/moe_cache/hit_rate",
    ]) {
        let pct = if hit <= 1.0 { hit * 100.0 } else { hit.min(100.0) };
        snap.prefix_cache_hit_pct = Some((pct * 10.0).round() / 10.0);
    }
    if let Some( dec_tps ) = num_at(&[
        "decode_tps",
        "decode_tok_s",
        "predicted_per_second",
        "generation_throughput_tps",
        "/throughput/decode_tok_s",
    ]) {
        snap.decode_tok_s = Some((dec_tps * 100.0).round() / 100.0);
    }
    if let Some( pre_tps ) = num_at(&[
        "prefill_tps",
        "prompt_tok_s",
        "prompt_per_second",
        "/throughput/prefill_tok_s",
    ]) {
        snap.prompt_tok_s = Some((pre_tps * 100.0).round() / 100.0);
    }
    snap
}

/// Connects to `addr` with bounded backoff retries specifically when the host OS reports
/// transient `ErrorKind::AddrInUse` (e.g. Windows `WSAEADDRINUSE` / `os error 10048` during
/// co-tenant ephemeral TCP port bursts), never misclassifying a healthy peer as dead.
fn connect_rpc_probe_with_addr_in_use_retry(
    addr: &SocketAddr,
    timeout: Duration,
) -> std::io::Result<TcpStream> {
    let backoffs_ms = [300u64, 600, 1_200, 2_000, 3_000];
    let mut last_err = None;
    for attempt in 0..=backoffs_ms.len() {
        match TcpStream::connect_timeout(addr, timeout) {
            Ok(s) => return Ok(s),
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && attempt < backoffs_ms.len() => {
                last_err = Some(e);
                std::thread::sleep(Duration::from_millis(backoffs_ms[attempt]));
            }
            Err(e) => return Err(e),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AddrInUse,
            "local OS ephemeral TCP port exhaustion (AddrInUse)",
        )
    }))
}

/// Probes real TCP reachability and measured RTT (ms) to one or more `rpc-server` peers.
pub fn probe_rpc_peers(peers: &[String], timeout_ms: u64) -> Vec<RpcPeerProbeResult> {
    let timeout = Duration::from_millis(timeout_ms.clamp(100, 5_000));
    peers
        .iter()
        .map(|ep| {
            let trimmed = ep.trim();
            let t0 = Instant::now();
            match trimmed.parse::<SocketAddr>() {
                Ok(addr) => match connect_rpc_probe_with_addr_in_use_retry(&addr, timeout) {
                    Ok(_) => RpcPeerProbeResult {
                        endpoint: trimmed.to_string(),
                        reachable: true,
                        rtt_ms: Some((t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0),
                        error: None,
                    },
                    Err(e) => RpcPeerProbeResult {
                        endpoint: trimmed.to_string(),
                        reachable: false,
                        rtt_ms: None,
                        error: Some(e.to_string()),
                    },
                },
                Err(_) => {
                    use std::net::ToSocketAddrs;
                    match trimmed.to_socket_addrs().ok().and_then(|mut it| it.next()) {
                        Some(addr) => match connect_rpc_probe_with_addr_in_use_retry(&addr, timeout) {
                            Ok(_) => RpcPeerProbeResult {
                                endpoint: trimmed.to_string(),
                                reachable: true,
                                rtt_ms: Some(
                                    (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                                ),
                                error: None,
                            },
                            Err(e) => RpcPeerProbeResult {
                                endpoint: trimmed.to_string(),
                                reachable: false,
                                rtt_ms: None,
                                error: Some(e.to_string()),
                            },
                        },
                        None => RpcPeerProbeResult {
                            endpoint: trimmed.to_string(),
                            reachable: false,
                            rtt_ms: None,
                            error: Some("DNS/address resolution failed".to_string()),
                        },
                    }
                }
            }
        })
        .collect()
}

/// Clamps requested worker readiness timeout into `[2, 1800]` seconds so cold multi-GB
/// WAN and multi-shard 33B-74B RPC spawns have full transfer headroom without timing out early.
pub(crate) fn clamp_worker_ready_timeout_secs(timeout_secs: u64) -> u64 {
    timeout_secs.clamp(2, 1_800)
}

// Health and model discovery carry different promises. A model catalogue
// must never overrule an engine explicitly reporting a loading or error state.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Probe {
    Ready,
    Waiting,
    Unsupported,
}

fn readiness_payload(health: bool, text: &str) -> Probe {
    let body = text.trim();
    if health && (body.is_empty() || body.eq_ignore_ascii_case("ok")) {
        // vLLM and SGLang can acknowledge /health with an empty HTTP 200.
        return Probe::Ready;
    }
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return Probe::Unsupported;
    };
    if value.get("error").is_some_and(|err| !err.is_null())
        || ["ready", "ok", "healthy"].iter().any(|key| value[*key] == false)
    {
        return Probe::Waiting;
    }
    if let Some(status) = value.get("status").and_then(Value::as_str) {
        if !["ok", "ready", "healthy", "success"].iter().any(|s| status.eq_ignore_ascii_case(s)) {
            return Probe::Waiting;
        }
        if health {
            return Probe::Ready;
        }
    }
    if health {
        return if ["ready", "ok", "healthy"].iter().any(|key| value[*key] == true) {
            Probe::Ready
        } else {
            Probe::Unsupported
        };
    }
    if value.get("data").and_then(Value::as_array).is_some_and(|models| {
        models.iter().any(|model| model.get("id").and_then(Value::as_str)
            .is_some_and(|id| !id.trim().is_empty()))
    }) {
        Probe::Ready
    } else {
        Probe::Unsupported
    }
}

async fn readiness_probe(client: &reqwest::Client, url: &str, deadline: Instant, health: bool) -> Probe {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Probe::Waiting;
    }
    let Ok(response) = client
        .get(url)
        .header(reqwest::header::CONNECTION, "close")
        .timeout(remaining.min(Duration::from_secs(2)))
        .send()
        .await
    else {
        return Probe::Waiting;
    };
    if response.url().as_str() != url {
        return Probe::Unsupported;
    }
    match response.status().as_u16() {
        404 | 405 | 501 => return Probe::Unsupported,
        200 => {}
        _ => return Probe::Waiting,
    }
    if response.headers().get(reqwest::header::CONTENT_TYPE)
        .and_then(|h| h.to_str().ok()).is_some_and(|s| s.to_ascii_lowercase().contains("text/html"))
    {
        return Probe::Unsupported;
    }
    match bounded_text(response, 4 * 1024 * 1024).await {
        Some(body) => readiness_payload(health, &body),
        None => Probe::Waiting,
    }
}

pub async fn wait_for_worker_ready_async<F, Fut>(
    client: &reqwest::Client,
    port: u16,
    timeout_secs: u64,
    mut check_alive_and_stderr: F,
) -> Result<(), String>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = (bool, String)>,
{
    let effective_timeout_secs = clamp_worker_ready_timeout_secs(timeout_secs);
    let started = Instant::now();
    let deadline = started + Duration::from_secs(effective_timeout_secs);
    let health_url = format!("http://127.0.0.1:{port}/health");
    let models_url = format!("http://127.0.0.1:{port}/v1/models");
    let magnitude_models_url = format!("http://127.0.0.1:{port}/inference/v1/models");
    while Instant::now() < deadline {
        let mut ready = false;
        for url in [&health_url, &models_url, &magnitude_models_url] {
            match readiness_probe(client, url, deadline, url == &health_url).await {
                Probe::Ready => {
                    ready = true;
                    break;
                }
                Probe::Waiting => break,
                Probe::Unsupported => continue,
            }
        }
        let (alive, stderr_tail) = check_alive_and_stderr().await;
        if !alive {
            return Err(format!(
                "Worker on 127.0.0.1:{port} exited before becoming ready. stderr tail: {}",
                stderr_tail.trim()
            ));
        }
        if ready && Instant::now() <= deadline {
            invalidate_loopback_port_probe_cache(port);
            return Ok(());
        }
        // Adaptive poll backoff: fast 250ms polling during initial 2s for quick 2B-9B startups,
        // easing to 600ms (2-8s) and 1,250ms (>8s) on large 30B-122B RPC splits so `503 Loading`
        // responses from `cpp-httplib` (Connection: close) cut Windows TIME_WAIT socket churn by ~3.5x.
        let elapsed = started.elapsed();
        let poll_interval = if elapsed < Duration::from_secs(2) {
            Duration::from_millis(250)
        } else if elapsed < Duration::from_secs(8) {
            Duration::from_millis(600)
        } else {
            Duration::from_millis(1_250)
        };
        tokio::time::sleep(poll_interval.min(deadline.saturating_duration_since(Instant::now()))).await;
    }
    let (_, stderr_tail) = check_alive_and_stderr().await;
    Err(format!(
        "Worker on 127.0.0.1:{port} did not confirm readiness within {effective_timeout_secs}s. stderr tail: {}",
        stderr_tail.trim()
    ))
}

/// Short-lived (2.5s) negative-probe cache for offline loopback engine ports (`1919`, `10100`, etc.)
/// so repeated `/status` and `/moe/*-plan` calls return in `<10 us` instead of waiting 25ms per call
/// on Windows TCP SYN refusals. Invalidated immediately on `serve` / `stop`.
fn offline_port_cache() -> &'static std::sync::Mutex<BTreeMap<u16, Instant>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<BTreeMap<u16, Instant>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(BTreeMap::new()))
}

pub fn invalidate_loopback_port_probe_cache(port: u16) {
    if let Ok(mut g) = offline_port_cache().lock() {
        g.remove(&port);
    }
}

fn is_port_recently_offline(port: u16) -> bool {
    if let Ok(g) = offline_port_cache().lock() {
        if let Some(ts) = g.get(&port) {
            if ts.elapsed() < Duration::from_millis(2_500) {
                return true;
            }
        }
    }
    false
}

fn record_port_offline(port: u16) {
    if let Ok(mut g) = offline_port_cache().lock() {
        if g.len() > 64 {
            g.clear();
        }
        g.insert(port, Instant::now());
    }
}

/// Probes a loopback Magnitude server (`http://127.0.0.1:<port>/inference/v1/models`, default `10100`)
/// and returns its loaded model IDs when healthy.
pub async fn probe_loopback_magnitude_server(
    client: &reqwest::Client,
    port: u16,
) -> Option<Vec<String>> {
    if is_port_recently_offline(port) {
        return None;
    }
    let sock_ready = tokio::time::timeout(
        Duration::from_millis(18),
        tokio::net::TcpStream::connect(("127.0.0.1", port)),
    )
    .await
    .map(|r| r.is_ok())
    .unwrap_or(false);
    if !sock_ready {
        record_port_offline(port);
        return None;
    }
    let url = format!("http://127.0.0.1:{port}/inference/v1/models");
    let resp = client
        .get(&url)
        .timeout(Duration::from_millis(900))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body: Value = resp.json().await.ok()?;
    let models = body
        .get("data")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Some(models)
}

/// Queries a freshly ready loopback Magnitude server (`http://127.0.0.1:<port>/inference/v1/models`),
/// waiting briefly if folder indexing is still populating `data`, and selects the best `local:...`
/// model ID matching `requested_model` (by exact ID, stem/name, or indexed folder + quant suffix).
pub async fn select_best_magnitude_model_id(
    client: &reqwest::Client,
    port: u16,
    requested_model: Option<&str>,
) -> (Vec<String>, Option<String>) {
    invalidate_loopback_port_probe_cache(port);
    let url = format!("http://127.0.0.1:{port}/inference/v1/models");
    let req_opt = requested_model.map(str::trim).filter(|s| !s.is_empty());
    let req_low = req_opt.unwrap_or("").to_ascii_lowercase();
    let req_path = std::path::Path::new(req_opt.unwrap_or(""));
    let stem_low = req_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(req_opt.unwrap_or(""))
        .to_ascii_lowercase();
    let norm_stem: String = stem_low.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let parent_low = req_path
        .parent()
        .and_then(|p| p.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|s| !s.is_empty());
    let quant_tag = [
        "q8_0", "q6_k", "q5_k_m", "q5_k_s", "q4_k_xl", "q4_k_m", "q4_k_s", "q4_0", "q3_k_xl",
        "q3_k_m", "q2_k_xl", "q2_k", "iq4_xs", "bf16", "f16",
    ]
    .into_iter()
    .find(|q| stem_low.contains(q));

    let score_entry = |m: &Value| -> Option<(i32, String)> {
        let id = m.get("id").and_then(Value::as_str)?;
        if req_opt.is_none() {
            return Some((10, id.to_string()));
        }
        let id_low = id.to_ascii_lowercase();
        let name_low = m
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let desc_low = m
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let norm_id: String = id_low.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        let norm_name: String = name_low.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        let prefix = &norm_stem[..norm_stem.len().min(14)];
        let mut score = 0i32;
        if id_low == req_low {
            score = 100;
        } else if !prefix.is_empty() && (norm_id.contains(prefix) || norm_name.contains(prefix)) {
            score = 85;
        } else if let Some(ref pdir) = parent_low {
            if desc_low.contains(pdir) {
                score = if quant_tag.is_some_and(|q| id_low.contains(q)) {
                    65
                } else {
                    40
                };
            }
        }
        Some((score, id.to_string()))
    };

    let mut entries: Vec<Value> = Vec::new();
    let mut best_match: Option<(i32, String)> = None;
    for attempt in 0..8 {
        if let Ok(resp) = client
            .get(&url)
            .timeout(Duration::from_millis(1_200))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(body) = resp.json::<Value>().await {
                    if let Some(arr) = body.get("data").and_then(Value::as_array) {
                        if !arr.is_empty() {
                            entries = arr.clone();
                            best_match = entries
                                .iter()
                                .filter_map(&score_entry)
                                .max_by_key(|(sc, _)| *sc);
                            if req_opt.is_none() || best_match.as_ref().is_some_and(|(sc, _)| *sc > 0) {
                                break;
                            }
                        }
                    }
                }
            }
        }
        if attempt < 7 {
            tokio::time::sleep(Duration::from_millis(450)).await;
        }
    }
    let ids: Vec<String> = entries
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
        .collect();
    let chosen = best_match.map(|(_, id)| id).or_else(|| ids.first().cloned());
    (ids, chosen)
}

/// A generic health or models endpoint is insufficient to identify FreeToken.
/// Require loaded models and the serving statistics contract on the same port.
pub async fn probe_loopback_freetoken_server(
    client: &reqwest::Client,
    port: u16,
) -> Option<Vec<String>> {
    if is_port_recently_offline(port) {
        return None;
    }
    let sock_ready = tokio::time::timeout(
        Duration::from_millis(18),
        tokio::net::TcpStream::connect(("127.0.0.1", port)),
    )
    .await
    .map(|r| r.is_ok())
    .unwrap_or(false);
    if !sock_ready {
        record_port_offline(port);
        return None;
    }
    let get = |resource: &'static str| async move {
        let url = format!("http://127.0.0.1:{port}/v1/{resource}");
        let response = client.get(&url).timeout(Duration::from_millis(750)).send().await.ok()?;
        if !response.status().is_success() || response.url().as_str() != url {
            return None;
        }
        response.json::<Value>().await.ok()
    };
    let (models, stats) = tokio::join!(get("models"), get("stats"));
    let stats = stats?;
    if !stats.get("requests").is_some_and(Value::is_object)
        || !(stats.get("model").is_some_and(Value::is_object)
            || stats.get("pools").is_some_and(Value::is_object))
    {
        return None;
    }
    let names: Vec<_> = models?.get("data")?.as_array()?.iter()
        .filter_map(|m| m.get("id")?.as_str().map(str::trim))
        .filter(|id| !id.is_empty())
        .map(str::to_owned).collect();
    (!names.is_empty()).then_some(names)
}

pub(super) fn sanitize_llama_kv_type(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "f16" | "fp16" | "fp16_lossless" => "f16",
        "f8_e4m3" | "fp8_e4m3" | "ocp_fp8" => "f8_e4m3",
        "q4_0" | "q4" | "q4_0_high_density" | "q4_0_grouped" | "turboquant" | "turboquant_polarquant_qjl_3bit" => "q4_0",
        "q8_0" | "q8" | "fp8" | "fp8_e5m2" | "q8_0_fp8_e4m3" => "q8_0",
        _ => "q8_0",
    }
}

pub(crate) fn is_safe_host_port(s: &str) -> bool {
    if let Some((host, port_str)) = s.rsplit_once(':') {
        let first_ok = host
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '[');
        let ipv6_brackets_ok = if host.starts_with('[') {
            host.ends_with(']')
                && host.len() > 2
                && host[1..host.len() - 1].parse::<std::net::Ipv6Addr>().is_ok()
        } else {
            !host.contains('[') && !host.contains(']') && !host.contains(':')
        };
        let host_ok = !host.is_empty()
            && first_ok
            && ipv6_brackets_ok
            && !host.starts_with('-')
            && host
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '[' | ']' | ':'));
        let port_ok = port_str.parse::<u16>().is_ok_and(|p| p > 0);
        host_ok && port_ok
    } else {
        false
    }
}

pub(crate) fn is_safe_wsl_distro(distro: &str) -> bool {
    let d = distro.trim();
    !d.is_empty()
        && d.len() <= 64
        && !d.starts_with('-')
        && d.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

pub(crate) fn validate_safe_cli_value_arg(label: &str, raw: &str) -> Result<(), String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(format!("Invalid empty {label} argument."));
    }
    if s.starts_with('-') {
        return Err(format!(
            "Refusing {label} argument starting with '-' (option injection protection)."
        ));
    }
    if s.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(format!(
            "Refusing {label} argument containing control characters."
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readiness_requires_engine_evidence() {
        assert!(readiness_payload(true, r#"{"status":"ok"}"#) == Probe::Ready);
        assert!(readiness_payload(true, r#"{"status":"loading"}"#) == Probe::Waiting);
        assert!(readiness_payload(true, r#"{"ok":false,"status":"ok"}"#) == Probe::Waiting);
        assert!(readiness_payload(true, r#"{"error":{"code":503}}"#) == Probe::Waiting);
        for body in ["", "{}", "<html>", r#"{"data":[]}"#] {
            assert!(readiness_payload(false, body) != Probe::Ready);
        }
    }

    #[tokio::test]
    async fn ready_worker_clears_negative_port_cache_and_resolves_magnitude_local_id() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        // Simulate pre-spawn negative probe cache poisoning
        record_port_offline(port);
        assert!(is_port_recently_offline(port));

        tokio::spawn(async move {
            for _ in 0..4 {
                if let Ok((mut sock, _)) = listener.accept().await {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buf = [0u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    let body = r#"{"object":"list","data":[{"id":"local:merged-hf-q8_0:4f8d888b36a2","name":"Merged Hf","description":"Found in /srv/models"},{"id":"local:nemotron-74b-q3_k_m:13ccac","name":"Nemotron 74B","description":"Found in /srv/models"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });

        let client = reqwest::Client::new();
        wait_for_worker_ready_async(&client, port, 5, || async { (true, String::new()) })
            .await
            .expect("ready");
        assert!(!is_port_recently_offline(port));

        let (ids, best) = select_best_magnitude_model_id(
            &client,
            port,
            Some("/srv/models/sentinel-prime-gemma4-e4b-q8_0.gguf"),
        )
        .await;
        assert_eq!(ids.len(), 2);
        assert_eq!(best.as_deref(), Some("local:merged-hf-q8_0:4f8d888b36a2"));
    }

    #[test]
    fn worker_ready_timeout_clamp_allows_up_to_1800s_for_cold_wan_and_large_rpc_spawns() {
        assert_eq!(clamp_worker_ready_timeout_secs(0), 2);
        assert_eq!(clamp_worker_ready_timeout_secs(1), 2);
        assert_eq!(clamp_worker_ready_timeout_secs(180), 180);
        assert_eq!(clamp_worker_ready_timeout_secs(480), 480);
        assert_eq!(clamp_worker_ready_timeout_secs(900), 900);
        assert_eq!(clamp_worker_ready_timeout_secs(1_800), 1_800);
        assert_eq!(clamp_worker_ready_timeout_secs(2_400), 1_800);
    }

    #[test]
    fn is_safe_host_port_rejects_leading_dash_ssh_option_injection_and_validates_wsl_and_cli_args() {
        assert!(is_safe_host_port("127.0.0.1:50052"));
        assert!(is_safe_host_port("[::1]:50052"));
        assert!(is_safe_host_port("gpu-node-01.local:50052"));
        assert!(!is_safe_host_port("-oProxyCommand=id:50052"));
        assert!(!is_safe_host_port("-Jattacker:22"));
        assert!(!is_safe_host_port("127.0.0.1:0"));
        assert!(!is_safe_host_port("::1:50052"));
        assert!(!is_safe_host_port("host;rm:50052"));

        assert!(is_safe_wsl_distro("Ubuntu-24.04"));
        assert!(is_safe_wsl_distro("Debian"));
        assert!(!is_safe_wsl_distro(""));
        assert!(!is_safe_wsl_distro("-e"));
        assert!(!is_safe_wsl_distro("Ubuntu;id"));
        assert!(!is_safe_wsl_distro(&"a".repeat(65)));

        assert!(validate_safe_cli_value_arg("model", "qwen4-q8_0.gguf").is_ok());
        assert!(validate_safe_cli_value_arg("model", "--evil-option").is_err());
        assert!(validate_safe_cli_value_arg("draft_model_path", "-f").is_err());
        assert!(validate_safe_cli_value_arg("served_model_alias", "bad\nline").is_err());
    }
}
