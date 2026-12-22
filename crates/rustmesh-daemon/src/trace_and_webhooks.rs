//! W3C `traceparent` Distributed Trace Context Propagation & RFC-2104 HMAC-SHA256
//! Signed Outbound Alert Webhook Sink (`X-RustMesh-Signature-256`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use axum::http::HeaderValue;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::*;

#[derive(Debug, Clone)]
pub(crate) struct W3cTraceContext {
    pub(crate) trace_id: String,
    pub(crate) span_id: String,
    pub(crate) trace_flags: String,
}

impl W3cTraceContext {
    pub(crate) fn format_traceparent(&self) -> String {
        format!("00-{}-{}-{}", self.trace_id, self.span_id, self.trace_flags)
    }
}

/// Parses an incoming W3C `traceparent` (`00-<32-hex-trace-id>-<16-hex-span-id>-<2-hex-flags>`)
/// and mints a fresh child `span_id` for this Hub hop, or mints a new root trace when absent.
pub(crate) fn parse_or_mint_w3c_traceparent(headers: &HeaderMap) -> W3cTraceContext {
    let new_span = &Uuid::new_v4().simple().to_string()[..16];
    if let Some(raw) = headers.get("traceparent").and_then(|v| v.to_str().ok()) {
        let parts: Vec<&str> = raw.trim().split('-').collect();
        if parts.len() == 4
            && parts[0].len() == 2
            && parts[0] != "ff"
            && is_valid_nonzero_lower_hex(parts[1], 32)
            && is_valid_nonzero_lower_hex(parts[2], 16)
            && parts[3].len() == 2
            && parts[3].chars().all(|c| c.is_ascii_hexdigit())
        {
            return W3cTraceContext {
                trace_id: parts[1].to_ascii_lowercase(),
                span_id: new_span.to_string(),
                trace_flags: parts[3].to_ascii_lowercase(),
            };
        }
    }
    W3cTraceContext {
        trace_id: Uuid::new_v4().simple().to_string(),
        span_id: new_span.to_string(),
        trace_flags: "01".to_string(),
    }
}

fn is_valid_nonzero_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.chars().all(|c| c.is_ascii_hexdigit())
        && s.chars().any(|c| c != '0')
}

/// Axum middleware attaching W3C `traceparent` + `x-rustmesh-trace-id` onto every request
/// and returning them in every HTTP response for OpenTelemetry / OTLP correlation.
pub(crate) async fn w3c_trace_context_middleware(
    mut req: axum::http::Request<Body>,
    next: axum::middleware::Next,
) -> Response {
    let trace_ctx = parse_or_mint_w3c_traceparent(req.headers());
    let tp_header = trace_ctx.format_traceparent();
    if let Ok(hv) = HeaderValue::from_str(&tp_header) {
        req.headers_mut().insert("traceparent", hv);
    }
    req.extensions_mut().insert(trace_ctx.clone());

    let mut resp = next.run(req).await;
    if let Ok(hv) = HeaderValue::from_str(&tp_header) {
        resp.headers_mut().insert("traceparent", hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&trace_ctx.trace_id) {
        resp.headers_mut().insert("x-rustmesh-trace-id", hv);
    }
    resp
}

// ============================================================================
// RFC-2104 HMAC-SHA256 SIGNED ALERT WEBHOOK SINK
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub(crate) struct AlertWebhookConfig {
    pub(crate) enabled: bool,
    pub(crate) url: String,
    #[serde(default)]
    pub(crate) hmac_secret: Option<String>,
    #[serde(default = "default_cooldown_60")]
    pub(crate) dedup_cooldown_secs: u64,
}

fn default_cooldown_60() -> u64 {
    60
}

pub(crate) struct AlertWebhookSink {
    config_path: PathBuf,
    cfg: Mutex<AlertWebhookConfig>,
    dedup_last_sent: Mutex<BTreeMap<String, u64>>,
    pub(crate) delivered_total: AtomicU64,
    pub(crate) failed_total: AtomicU64,
}

impl AlertWebhookSink {
    pub(crate) fn new(runtime_dir: &Path) -> Arc<Self> {
        let config_path = runtime_dir.join("alert_webhook.json");
        let mut cfg: AlertWebhookConfig = std::fs::read_to_string(&config_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        if let Ok(env_url) = std::env::var("RUSTMESH_ALERT_WEBHOOK_URL") {
            let trimmed = env_url.trim();
            if !trimmed.is_empty() && validate_webhook_url(trimmed).is_ok() {
                cfg.url = trimmed.to_string();
                cfg.enabled = true;
            }
        }
        if let Ok(env_sec) = std::env::var("RUSTMESH_ALERT_WEBHOOK_SECRET") {
            let trimmed = env_sec.trim();
            if !trimmed.is_empty() {
                cfg.hmac_secret = Some(trimmed.to_string());
            }
        }
        if cfg.dedup_cooldown_secs == 0 {
            cfg.dedup_cooldown_secs = 60;
        }

        Arc::new(Self {
            config_path,
            cfg: Mutex::new(cfg),
            dedup_last_sent: Mutex::new(BTreeMap::new()),
            delivered_total: AtomicU64::new(0),
            failed_total: AtomicU64::new(0),
        })
    }

    pub(crate) fn status_json(&self) -> Value {
        let (enabled, url, has_secret, cooldown) = self
            .cfg
            .lock()
            .map(|c| {
                (
                    c.enabled,
                    mask_webhook_url_secrets(&c.url),
                    c.hmac_secret.as_ref().is_some_and(|s| !s.is_empty()),
                    c.dedup_cooldown_secs,
                )
            })
            .unwrap_or((false, String::new(), false, 60));
        json!({
            "ok": true,
            "enabled": enabled,
            "url": url,
            "hmac_secret_configured": has_secret,
            "dedup_cooldown_secs": cooldown,
            "delivered_total": self.delivered_total.load(Ordering::Relaxed),
            "failed_total": self.failed_total.load(Ordering::Relaxed),
        })
    }

    pub(crate) fn update_config(
        &self,
        enabled: bool,
        url: &str,
        hmac_secret: Option<String>,
        dedup_cooldown_secs: Option<u64>,
    ) -> Result<Value, String> {
        let clean_url = url.trim().to_string();
        // Publish a configuration only after the replacement is on disk. The lock
        // serialises writers using the same sibling file, including on Windows.
        let mut live = self
            .cfg
            .lock()
            .map_err(|_| "webhook config lock poisoned".to_string())?;
        let mut c = live.clone();
        let serialized = {
            let preserve_existing_url = !c.url.is_empty()
                && clean_url == mask_webhook_url_secrets(&c.url);
            let effective_url = if preserve_existing_url {
                c.url.clone()
            } else if clean_url.contains("***") {
                return Err(
                    "Webhook URL contains masked '***' placeholder; provide the full unmasked webhook URL."
                        .to_string(),
                );
            } else {
                clean_url
            };
            if enabled || !effective_url.is_empty() {
                validate_webhook_url(&effective_url)?;
            }
            c.enabled = enabled && !effective_url.is_empty();
            c.url = effective_url;
            if let Some(sec) = hmac_secret {
                let t = sec.trim().to_string();
                if t.contains("***") {
                    return Err("Provide the actual key or leave the key field untouched.".into());
                }
                c.hmac_secret = if t.is_empty() { None } else { Some(t) };
            }
            if let Some(cd) = dedup_cooldown_secs {
                c.dedup_cooldown_secs = cd.clamp(5, 3600);
            }
            serde_json::to_string_pretty(&c)
                .map_err(|e| format!("serialize webhook config failed: {e}"))?
        };
        let tmp = self
            .config_path
            .with_extension(format!("tmp.{}", std::process::id()));
        #[cfg(unix)]
        {
            use std::io::Write as _;
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)
                .map_err(|e| format!("open webhook config temp failed: {e}"))?;
            f.write_all(serialized.as_bytes())
                .map_err(|e| format!("write webhook config failed: {e}"))?;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        #[cfg(not(unix))]
        {
            std::fs::write(&tmp, serialized.as_bytes())
                .map_err(|e| format!("write webhook config failed: {e}"))?;
        }
        std::fs::rename(&tmp, &self.config_path)
            .map_err(|e| format!("rename webhook config failed: {e}"))?;
        *live = c;
        drop(live);
        let mut result = self.status_json();
        result["verification"] = json!({
            "state": "verified", "verified": true, "method": "persisted_webhook_config"
        });
        Ok(result)
    }

    pub(crate) fn notify_background(
        self: &Arc<Self>,
        client: &reqwest::Client,
        event_type: &str,
        dedup_key: &str,
        detail: Value,
    ) {
        let (url, secret, cooldown) = match self.cfg.lock() {
            Ok(c) if c.enabled && !c.url.is_empty() => {
                (c.url.clone(), c.hmac_secret.clone(), c.dedup_cooldown_secs)
            }
            _ => return,
        };
        let now_s = now_epoch_s();
        if let Ok(mut map) = self.dedup_last_sent.lock() {
            if map.len() >= 256 {
                map.retain(|_, ts| now_s.saturating_sub(*ts) < cooldown.max(60));
                if map.len() >= 256 {
                    if let Some(oldest) = map.iter().min_by_key(|(_, ts)| **ts).map(|(k, _)| k.clone()) {
                        map.remove(&oldest);
                    }
                }
            }
            if let Some(&prev) = map.get(dedup_key) {
                if now_s.saturating_sub(prev) < cooldown {
                    return;
                }
            }
            map.insert(dedup_key.to_string(), now_s);
        }
        let sink = Arc::clone(self);
        let http = client.clone();
        let ev = event_type.to_string();
        tokio::spawn(async move {
            let _ = sink.deliver_now(&http, &url, secret.as_deref(), &ev, detail).await;
        });
    }

    pub(crate) async fn deliver_now(
        &self,
        _client: &reqwest::Client,
        url: &str,
        secret: Option<&str>,
        event_type: &str,
        detail: Value,
    ) -> Result<u16, String> {
        let (host, resolved_addrs) = validate_webhook_url_and_resolved_ips(url).await?;
        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(4))
            .timeout(Duration::from_secs(6));
        if !resolved_addrs.is_empty() && host.parse::<std::net::IpAddr>().is_err() {
            builder = builder.resolve_to_addrs(&host, &resolved_addrs);
        }
        let no_redirect_client = builder
            .build()
            .map_err(|e| format!("build no-redirect webhook client failed: {e}"))?;
        let body = serde_json::to_string(&json!({
            "service": "rustmesh-daemon",
            "version": env!("CARGO_PKG_VERSION"),
            "event": event_type,
            "timestamp_utc": utc_now(),
            "detail": detail,
        }))
        .map_err(|e| format!("serialize webhook payload failed: {e}"))?;

        let mut req = no_redirect_client
            .post(url)
            .timeout(Duration::from_secs(6))
            .header(header::CONTENT_TYPE, "application/json")
            .header("X-RustMesh-Event", event_type);
        if let Some(sec) = secret.filter(|s| !s.is_empty()) {
            let sig = hmac_sha256_hex(sec.as_bytes(), body.as_bytes());
            req = req.header("X-RustMesh-Signature-256", format!("sha256={sig}"));
        }
        match req.body(body).send().await {
            Ok(resp) if resp.status().is_success() => {
                self.delivered_total.fetch_add(1, Ordering::Relaxed);
                Ok(resp.status().as_u16())
            }
            Ok(resp) => {
                self.failed_total.fetch_add(1, Ordering::Relaxed);
                Err(format!("Webhook returned HTTP {}", resp.status().as_u16()))
            }
            Err(e) => {
                self.failed_total.fetch_add(1, Ordering::Relaxed);
                Err(format!("Webhook delivery failed: {e}"))
            }
        }
    }
}

pub(crate) fn is_blocked_ssrf_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            let is_cgnat = o[0] == 100 && (64..=127).contains(&o[1]);
            v4.is_unspecified()
                || v4.is_private()
                || is_cgnat
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_multicast()
                || o[0] == 0
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped_v4) = v6.to_ipv4_mapped() {
                return is_blocked_ssrf_ip(std::net::IpAddr::V4(mapped_v4));
            }
            let segs = v6.segments();
            // IPv6 Unique Local Address (`fc00::/7`, covers AWS EC2 IPv6 IMDS `fd00:ec2::254`)
            let is_ula = (segs[0] & 0xfe00) == 0xfc00;
            v6.is_unspecified()
                || v6.is_multicast()
                || (segs[0] & 0xffc0) == 0xfe80
                || is_ula
        }
    }
}

/// Masks path tokens and query secrets in Slack/Discord/PagerDuty webhook URLs on `GET` responses
/// while keeping scheme, host, and port visible to the operator.
pub(crate) fn mask_webhook_url_secrets(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let Ok(parsed) = reqwest::Url::parse(trimmed) else {
        return "[invalid-url]".to_string();
    };
    let scheme = parsed.scheme();
    let host = parsed.host_str().unwrap_or("");
    let port_part = parsed.port().map(|p| format!(":{p}")).unwrap_or_default();
    let path = parsed.path();
    let masked_path = if path.is_empty() || path == "/" {
        path.to_string()
    } else {
        let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        if segs.len() <= 1 {
            "/***".to_string()
        } else {
            format!("/{}/***", segs[0])
        }
    };
    let query_part = if parsed.query().is_some() { "?***" } else { "" };
    format!("{scheme}://{host}{port_part}{masked_path}{query_part}")
}

/// Validates webhook URL against cloud metadata SSRF (`169.254.0.0/16`, `::ffff:169.254.169.254`,
/// `fd00:ec2::254`) and non-HTTPS public hosts.
pub(crate) fn validate_webhook_url(raw: &str) -> Result<(), String> {
    let parsed = reqwest::Url::parse(raw.trim())
        .map_err(|e| format!("Invalid webhook URL: {e}"))?;
    let scheme = parsed.scheme();
    if !matches!(scheme, "http" | "https") {
        return Err("Webhook URL scheme must be https:// (or http:// for private/loopback collectors).".to_string());
    }
    let Some(host) = parsed.host_str() else {
        return Err("Webhook URL must include a valid host.".to_string());
    };
    let stripped = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = stripped.parse::<std::net::IpAddr>() {
        if is_blocked_ssrf_ip(ip) {
            return Err("Refusing link-local/IMDS/unspecified IP webhook target (SSRF protection).".to_string());
        }
    }
    if scheme == "http" && !is_loopback_or_private_url(raw) {
        return Err("External public webhook endpoints must use https://.".to_string());
    }
    Ok(())
}

/// Performs `validate_webhook_url` PLUS live DNS resolution verification and returns the
/// validated `(host, Vec<SocketAddr>)` so callers pin those exact socket addresses in reqwest
/// (`resolve_to_addrs`), preventing DNS-rebinding TOCTOU between validation and connect.
async fn validate_webhook_url_and_resolved_ips(
    raw: &str,
) -> Result<(String, Vec<std::net::SocketAddr>), String> {
    validate_webhook_url(raw)?;
    let parsed = reqwest::Url::parse(raw.trim()).map_err(|e| format!("Invalid webhook URL: {e}"))?;
    let Some(host) = parsed.host_str() else {
        return Err("Webhook URL missing host.".to_string());
    };
    let stripped = host.trim_start_matches('[').trim_end_matches(']');
    let port = parsed.port_or_known_default().unwrap_or(443);
    if let Ok(ip) = stripped.parse::<std::net::IpAddr>() {
        return Ok((stripped.to_string(), vec![std::net::SocketAddr::new(ip, port)]));
    }
    if stripped.eq_ignore_ascii_case("localhost") {
        let lookup_target = format!("localhost:{port}");
        let loopbacks: Vec<std::net::SocketAddr> = tokio::net::lookup_host(&lookup_target)
            .await
            .map(|iter| iter.filter(|sa| sa.ip().is_loopback()).collect())
            .unwrap_or_default();
        let pinned = if loopbacks.is_empty() {
            vec![std::net::SocketAddr::from(([127, 0, 0, 1], port))]
        } else {
            loopbacks
        };
        return Ok((stripped.to_string(), pinned));
    }
    let lookup_target = format!("{stripped}:{port}");
    let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host(&lookup_target)
        .await
        .map_err(|e| format!("Webhook DNS resolution failed: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err("Webhook DNS resolved to zero addresses.".to_string());
    }
    for sa in &addrs {
        let ip = sa.ip();
        // A DNS hostname (non-literal, non-`localhost`) must NEVER resolve to loopback or SSRF-blocked ranges!
        if is_blocked_ssrf_ip(ip) || ip.is_loopback() {
            return Err(format!(
                "Refusing webhook DNS target resolving to restricted IP {ip} (DNS-rebinding SSRF protection)."
            ));
        }
    }
    Ok((stripped.to_string(), addrs))
}

/// Pure-Rust RFC-2104 HMAC-SHA256 implementation over `sha2::Sha256` (`64`-byte block size).
pub(crate) fn hmac_sha256_hex(key: &[u8], message: &[u8]) -> String {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let digest = Sha256::digest(key);
        key_block[..32].copy_from_slice(&digest);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(message);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    hex::encode(outer.finalize())
}

// ============================================================================
// HTTP HANDLERS
// ============================================================================

pub(crate) async fn alert_webhook_get_handler(State(st): State<DaemonState>) -> Json<Value> {
    Json(st.alert_webhook.status_json())
}

pub(crate) async fn alert_webhook_post_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let enabled = payload.get("enabled").and_then(Value::as_bool).unwrap_or(true);
    let url = payload.get("url").and_then(Value::as_str).unwrap_or("");
    let secret = payload
        .get("hmac_secret")
        .and_then(Value::as_str)
        .map(str::to_string);
    let cooldown = payload.get("dedup_cooldown_secs").and_then(Value::as_u64);
    match st
        .alert_webhook
        .update_config(enabled, url, secret, cooldown)
    {
        Ok(val) => {
            let _ = st.ws_notify.send(());
            (StatusCode::OK, Json(val))
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
        ),
    }
}

pub(crate) async fn alert_webhook_test_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let (raw_cfg_url, raw_cfg_secret) = st
        .alert_webhook
        .cfg
        .lock()
        .map(|c| (c.url.clone(), c.hmac_secret.clone()))
        .unwrap_or_default();
    let target_url = payload
        .get("url")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty() && !s.contains("***"))
        .map(str::to_string)
        .unwrap_or(raw_cfg_url);
    if let Err(e) = validate_webhook_url(&target_url) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
        );
    }
    let secret_opt = payload
        .get("hmac_secret")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| raw_cfg_secret.filter(|s| !s.trim().is_empty()));
    let masked_url = mask_webhook_url_secrets(&target_url);
    match st
        .alert_webhook
        .deliver_now(
            &st.http_client,
            &target_url,
            secret_opt.as_deref(),
            "sentinel.webhook_test",
            json!({
                "hub_node_id": st.mesh_hub.identity.node_id,
                "message": "RustMesh Sentinel signed alert webhook verification event."
            }),
        )
        .await
    {
        Ok(code) => (
            StatusCode::OK,
            Json(json!({ "ok": true, "delivered_http_status": code, "url": masked_url })),
        ),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "error": e, "url": masked_url })),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saving_masked_webhook_url_preserves_unmasked_url_on_disk() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "rustmesh_webhook_mask_test_{}_{}",
            std::process::id(),
            Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp webhook dir");

        let real_url =
            "https://hooks.example.com/services/T000111/B222333/SecretWebhookTokenXYZ?token=hidden";
        let sink = AlertWebhookSink::new(&tmp_dir);
        let st1 = sink
            .update_config(true, real_url, Some("signing-key-1".to_string()), Some(90))
            .expect("initial unmasked webhook save");
        let masked_url = st1["url"].as_str().expect("masked url string").to_string();
        assert!(masked_url.contains("***"), "masked url should contain ***: {masked_url}");
        assert!(
            !masked_url.contains("SecretWebhookTokenXYZ"),
            "masked url must not leak path token"
        );

        // Save again while the UI passes back the masked URL (changing cooldown + toggling enabled).
        let st2 = sink
            .update_config(true, &masked_url, None, Some(180))
            .expect("update while masked must succeed");
        assert_eq!(st2["enabled"], json!(true));
        assert_eq!(st2["dedup_cooldown_secs"], json!(180));
        assert_eq!(st2["hmac_secret_configured"], json!(true));

        // Verify persisted JSON on disk still holds the exact unmasked webhook URL.
        let disk_raw = std::fs::read_to_string(tmp_dir.join("alert_webhook.json"))
            .expect("read persisted alert_webhook.json");
        let disk_cfg: AlertWebhookConfig =
            serde_json::from_str(&disk_raw).expect("parse persisted alert_webhook.json");
        assert_eq!(disk_cfg.url, real_url);
        assert_eq!(disk_cfg.hmac_secret.as_deref(), Some("signing-key-1"));
        assert_eq!(disk_cfg.dedup_cooldown_secs, 180);

        // Reject saving a masked placeholder when no real URL exists yet.
        let empty_dir = tmp_dir.join("empty");
        std::fs::create_dir_all(&empty_dir).expect("create empty dir");
        let empty_sink = AlertWebhookSink::new(&empty_dir);
        assert!(empty_sink
            .update_config(true, "https://hooks.example.com/services/***", None, None)
            .is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn webhook_ssrf_blocks_private_cgnat_ula_and_masks_url_secrets() {
        for blocked_ip in [
            "10.0.0.1",
            "172.16.0.5",
            "172.31.255.254",
            "192.168.1.50",
            "100.64.0.1",
            "100.100.42.9",
            "169.254.169.254",
            "fc00::1",
            "fd00:ec2::254",
            "fd12:3456:789a::1",
            "::ffff:10.0.0.1",
            "::ffff:100.64.0.1",
            "::ffff:192.168.1.1",
        ] {
            let ip: std::net::IpAddr = blocked_ip.parse().expect("valid ip literal");
            assert!(
                is_blocked_ssrf_ip(ip),
                "Expected SSRF guard to block restricted IP {blocked_ip}"
            );
        }
        assert!(validate_webhook_url("https://10.0.0.1/hook").is_err());
        assert!(validate_webhook_url("https://172.16.0.5/hook").is_err());
        assert!(validate_webhook_url("https://192.168.1.10/hook").is_err());
        assert!(validate_webhook_url("https://100.64.0.1/hook").is_err());
        assert!(validate_webhook_url("https://[fc00::1]/hook").is_err());
        assert!(validate_webhook_url("https://[fd00:ec2::254]/latest").is_err());
        assert!(validate_webhook_url("http://127.0.0.1:9876/local-collector").is_ok());
        assert!(validate_webhook_url("https://hooks.example.com/services/T1/B2/SECRET").is_ok());

        let masked =
            mask_webhook_url_secrets("https://hooks.example.com/services/T1/B2/SECRET_TOKEN?key=abc");
        assert_eq!(masked, "https://hooks.example.com/services/***?***");
        assert!(!masked.contains("SECRET_TOKEN"));
        assert!(!masked.contains("abc"));
    }
}
