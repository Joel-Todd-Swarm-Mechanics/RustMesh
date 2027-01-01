//! Constant-time auth, scoped RBAC enforcement, loopback DNS-rebinding/CSRF guards,
//! health probes, and Axum Router.

use crate::*;

/// Length-hiding constant-time comparison over fixed 32-byte BLAKE3 digests (`P1-12` fix):
/// never leaks secret length via early `a.len() != b.len()` branch.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let ha = blake3::hash(a);
    let hb = blake3::hash(b);
    let mut diff = 0u8;
    for (&x, &y) in ha.as_bytes().iter().zip(hb.as_bytes().iter()) {
        diff |= x ^ y;
    }
    diff == 0 && a.len() == b.len()
}

pub(crate) fn verify_optional_api_key(st: &DaemonState, headers: &HeaderMap) -> Result<(), Box<Response>> {
    if !st.security.is_auth_enforced() {
        return Ok(());
    }
    let supplied = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
        .map(str::trim)
        .unwrap_or("");
    if st.security.is_valid_token_any_scope(supplied) {
        Ok(())
    } else {
        Err(Box::new(
            (
                StatusCode::UNAUTHORIZED,
                Json(json!({
                    "ok": false,
                    "error": "UNAUTHORIZED: valid Bearer token or x-api-key required.",
                })),
            )
                .into_response(),
        ))
    }
}

pub(crate) fn resolve_request_id(headers: &HeaderMap) -> String {
    headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 96
                && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':'))
        })
        .map(str::to_string)
        .unwrap_or_else(|| format!("req_mb_{}", uuid::Uuid::new_v4()))
}

pub(crate) fn configured_lan_gpu_peers() -> Vec<String> {
    std::env::var("RUSTMESH_LAN_RPC_PEERS")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

pub(crate) fn is_local_only_requested(headers: &HeaderMap) -> bool {
    ["x-rustmesh-privacy", "x-meshborne-privacy"].iter().any(|key| {
        headers.get_all(*key).iter().any(|v| {
            v.to_str().map_or(true, |raw| {
                raw.split(',').any(|value| {
                    let value = value.trim();
                    value.eq_ignore_ascii_case("local-only")
                        || value.eq_ignore_ascii_case("local_only")
                        || value.eq_ignore_ascii_case("strict-local")
                })
            })
        })
    })
}

/// Decodes RFC 3986 / `encodeURIComponent` `%XX` hex escape sequences in query values
/// so WebSocket `?api_key=` authentication succeeds for secrets containing `+`, `/`, `=`, `@`, `:`, `%`.
pub(crate) fn percent_decode_query_val(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    match String::from_utf8(out) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }
}

pub(crate) async fn optional_api_key_middleware(
    State(st): State<DaemonState>,
    mut req: axum::http::Request<Body>,
    next: axum::middleware::Next,
) -> Response {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let Some(required_scope) = rbac_and_audit::required_scope_for_route(&path) else {
        return next.run(req).await;
    };
    let header_secret = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .or_else(|| req.headers().get("x-api-key").and_then(|v| v.to_str().ok()))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let query_secret = if header_secret.is_none() && path == "/v1/rustmesh/ws" {
        req.uri().query().and_then(|q| {
            q.split('&')
                .find_map(|pair| pair.strip_prefix("api_key="))
                .map(|s| percent_decode_query_val(s.trim()))
                .filter(|s| !s.is_empty())
        })
    } else {
        None
    };
    let supplied = header_secret.or(query_secret).unwrap_or_default();

    match st.security.authenticate_and_authorize(&supplied, required_scope) {
        Ok(caller) => {
            req.extensions_mut().insert(caller.clone());
            let resp = next.run(req).await;
            let status_u16 = resp.status().as_u16();
            if rbac_and_audit::should_audit_request(&method, &path, status_u16) {
                st.security.record_audit_event(
                    caller.scope.as_str(),
                    &caller.token_id,
                    method.as_str(),
                    &path,
                    status_u16,
                );
            }
            resp
        }
        Err((status, err_code, msg)) => {
            st.security.record_audit_event(
                "denied",
                if supplied.is_empty() { "anonymous" } else { "invalid_or_under_scoped" },
                method.as_str(),
                &path,
                status.as_u16(),
            );
            let mut resp = (
                status,
                Json(json!({
                    "ok": false,
                    "error": err_code,
                    "message": msg,
                    "required_scope": required_scope.as_str(),
                })),
            )
                .into_response();
            if status == StatusCode::TOO_MANY_REQUESTS {
                resp.headers_mut().insert(
                    header::RETRY_AFTER,
                    axum::http::HeaderValue::from_static("60"),
                );
            }
            resp
        }
    }
}

/// Validates the HTTP `Host` header against DNS-rebinding attacks (`Host: evil.example:11435`),
/// permitting only loopback names (`localhost`, `127.0.0.1`, `[::1]`) or private/Tailscale IP literals.
pub(crate) fn is_safe_daemon_host_header(raw_host: &str) -> bool {
    let trimmed = raw_host.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return false;
    }
    let host_only = if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else if trimmed.matches(':').count() == 1 {
        trimmed.split(':').next().unwrap_or(trimmed)
    } else {
        trimmed
    };
    if host_only.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host_only.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => {
            let o = ip.octets();
            let is_cgnat_tailscale = o[0] == 100 && (64..=127).contains(&o[1]);
            ip.is_loopback() || ip.is_private() || ip.is_link_local() || is_cgnat_tailscale
        }
        Ok(std::net::IpAddr::V6(ip)) => {
            let seg0 = ip.segments()[0];
            let is_ula = (seg0 & 0xfe00) == 0xfc00;
            let is_link_local = (seg0 & 0xffc0) == 0xfe80;
            ip.is_loopback() || is_ula || is_link_local
        }
        Err(_) => false,
    }
}

fn extract_host_and_port(raw_host: &str) -> Option<(String, Option<u16>)> {
    let trimmed = raw_host.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let (ip, after) = rest.split_once(']')?;
        let port = if after.is_empty() {
            None
        } else {
            let p = after.strip_prefix(':')?;
            Some(p.parse::<u16>().ok()?)
        };
        Some((ip.to_ascii_lowercase(), port))
    } else if let Some((h, p)) = trimmed.rsplit_once(':') {
        if h.contains(':') {
            Some((trimmed.to_ascii_lowercase(), None))
        } else {
            Some((h.to_ascii_lowercase(), Some(p.parse::<u16>().ok()?)))
        }
    } else {
        Some((trimmed.to_ascii_lowercase(), None))
    }
}

/// Blocks browser-based DNS-rebinding (`Host: attacker.com`), missing HTTP/1.0 and HTTP/1.1 `Host`
/// headers, `Sec-Fetch-Site: cross-site`, and cross-origin / cross-port browser CSRF or WebSocket
/// hijacking (CSWSH) against the daemon.
/// Non-browser SDK/CLI/Studio/Tray clients omit `Origin` and pass straight through with zero friction.
pub(crate) async fn loopback_dns_rebinding_and_origin_guard(
    req: axum::http::Request<Body>,
    next: axum::middleware::Next,
) -> Response {
    if let Some(sfs) = req
        .headers()
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
    {
        if sfs.trim().eq_ignore_ascii_case("cross-site") {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "ok": false,
                    "error": "FORBIDDEN_CROSS_SITE_FETCH: rejected browser request with Sec-Fetch-Site: cross-site.",
                })),
            )
                .into_response();
        }
    }
    let req_host_port = match req.headers().get(header::HOST) {
        Some(host_val) => {
            let Ok(raw_h) = host_val.to_str() else {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({ "ok": false, "error": "FORBIDDEN_HOST_HEADER: invalid Host header." })),
                )
                    .into_response();
            };
            if !is_safe_daemon_host_header(raw_h) {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({
                        "ok": false,
                        "error": "FORBIDDEN_HOST_HEADER: rejected non-local/non-private Host header (DNS-rebinding protection).",
                    })),
                )
                    .into_response();
            }
            extract_host_and_port(raw_h)
        }
        None => {
            if matches!(
                req.version(),
                axum::http::Version::HTTP_10 | axum::http::Version::HTTP_11
            ) {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": "MISSING_HOST_HEADER: HTTP/1.0 and HTTP/1.1 requests require a valid Host header.",
                    })),
                )
                    .into_response();
            }
            req.uri()
                .authority()
                .map(|a| a.as_str())
                .filter(|a| is_safe_daemon_host_header(a))
                .and_then(extract_host_and_port)
        }
    };
    if let Some(origin_val) = req.headers().get(header::ORIGIN) {
        let origin_ok = origin_val
            .to_str()
            .ok()
            .map(str::trim)
            .is_some_and(|o| {
                if o.is_empty() || o == "null" || !is_loopback_or_private_url(o) {
                    return false;
                }
                let Ok(parsed) = reqwest::Url::parse(o) else {
                    return false;
                };
                let Some(oh) = parsed.host_str() else {
                    return false;
                };
                let oh_clean = oh
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .to_ascii_lowercase();
                let origin_port = parsed.port_or_known_default();
                let Some((ref rh, rp)) = req_host_port else {
                    return false;
                };
                let eff_host_port = rp.or_else(|| match parsed.scheme() {
                    "https" => Some(443),
                    "http" => Some(80),
                    _ => None,
                });
                // Strictly require BOTH host AND port to match the request `Host` header so rogue
                // web pages on another localhost port (e.g. `http://127.0.0.1:3000`) cannot execute
                // cross-port CSRF or Cross-Site WebSocket Hijacking (CSWSH) against `127.0.0.1:11435`.
                rh == &oh_clean && origin_port == eff_host_port
            });
        if !origin_ok {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "ok": false,
                    "error": "FORBIDDEN_CROSS_ORIGIN: browser Origin host and port must strictly match Host.",
                })),
            )
                .into_response();
        }
    }
    let mut response = next.run(req).await;
    let headers = response.headers_mut();
    headers.insert(header::X_CONTENT_TYPE_OPTIONS, header::HeaderValue::from_static("nosniff"));
    headers.insert(header::X_FRAME_OPTIONS, header::HeaderValue::from_static("DENY"));
    headers.insert(header::REFERRER_POLICY, header::HeaderValue::from_static("no-referrer"));
    headers.insert(header::CONTENT_SECURITY_POLICY, header::HeaderValue::from_static(
        "default-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    ));
    response
}

pub(crate) fn is_loopback_or_private_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let stripped = host.trim_start_matches('[').trim_end_matches(']');
    match stripped.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => {
            let o = ip.octets();
            let is_cgnat_tailscale = o[0] == 100 && (64..=127).contains(&o[1]);
            ip.is_loopback() || ip.is_private() || ip.is_link_local() || is_cgnat_tailscale
        }
        Ok(std::net::IpAddr::V6(ip)) => {
            let seg0 = ip.segments()[0];
            let is_ula = (seg0 & 0xfe00) == 0xfc00;
            let is_link_local = (seg0 & 0xffc0) == 0xfe80;
            ip.is_loopback() || is_ula || is_link_local
        }
        Err(_) => false,
    }
}

#[derive(Debug, Clone, Copy)]
struct LocalHostMeshCaps {
    pcie_dma_gbps: f64,
    supports_bar1_p2p: bool,
    supports_tb5_rdma_jaccl: bool,
}

fn probe_local_host_mesh_caps() -> LocalHostMeshCaps {
    let pcie_dma_gbps = rustmesh_hw::sample_local_pcie_link()
        .map(|l| l.usable_dma_bandwidth_gbps)
        .unwrap_or(0.0);
    let supports_bar1_p2p = {
        #[cfg(target_os = "linux")]
        {
            let dyn_p2p = std::fs::read_to_string("/sys/module/nvidia_rs/parameters/dyn_bar1_p2p")
                .or_else(|_| std::fs::read_to_string("/sys/module/nvdriver/parameters/dyn_bar1_p2p"))
                .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "y" | "yes" | "true"))
                .unwrap_or(false);
            let peermem = std::path::Path::new("/sys/module/nvidia_rs_peermem").exists()
                || std::path::Path::new("/sys/module/nvidia_peermem").exists();
            dyn_p2p || peermem
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    };
    let supports_tb5_rdma_jaccl = {
        #[cfg(target_os = "macos")]
        {
            Command::new("ifconfig")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| {
                    let raw = String::from_utf8_lossy(&o.stdout).to_ascii_lowercase();
                    raw.contains("rdma_en") && raw.contains("status: active")
                })
                .unwrap_or(false)
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    };
    LocalHostMeshCaps {
        pcie_dma_gbps,
        supports_bar1_p2p,
        supports_tb5_rdma_jaccl,
    }
}

fn cached_local_host_mesh_caps() -> LocalHostMeshCaps {
    static CAPS: std::sync::OnceLock<LocalHostMeshCaps> = std::sync::OnceLock::new();
    *CAPS.get_or_init(probe_local_host_mesh_caps)
}

pub(crate) fn warm_local_host_mesh_capabilities() {
    let _ = cached_local_host_mesh_caps();
    let _ = refresh_live_local_engine_names_sync();
    let _ = rustmesh_net::discover_local_ipv4_interfaces();
}

fn engine_names_cache() -> &'static std::sync::Mutex<Option<(std::time::Instant, Vec<String>)>> {
    type EngineNameCache = std::sync::Mutex<Option<(std::time::Instant, Vec<String>)>>;
    static ENGINE_NAMES_CACHE: std::sync::OnceLock<EngineNameCache> = std::sync::OnceLock::new();
    ENGINE_NAMES_CACHE.get_or_init(|| std::sync::Mutex::new(None))
}

fn engine_names_refresh_in_flight() -> &'static std::sync::atomic::AtomicBool {
    static IN_FLIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    &IN_FLIGHT
}

fn refresh_live_local_engine_names_sync() -> Vec<String> {
    let discovered = RealProcessSupervisor::discover_available_engines_fast();
    let mut engines = Vec::new();
    if let Some(obj) = discovered.as_object() {
        for key in [
            "llama_server",
            "rpc_server",
            "magnitude",
            "freetoken",
            "betelgeuse",
            "strata",
            "tundra",
            "warpgrid",
            "ik_llama_cpp",
            "mistral_rs",
            "vllm_rs",
            "mlx_jaccl",
        ] {
            if obj
                .get(key)
                .and_then(|v| v.get("available"))
                .and_then(Value::as_bool)
                == Some(true)
            {
                engines.push(key.to_string());
            }
        }
    }
    if let Ok(mut guard) = engine_names_cache().lock() {
        *guard = Some((std::time::Instant::now(), engines.clone()));
    }
    engines
}

fn discover_live_local_engine_names() -> Vec<String> {
    let cache = engine_names_cache();
    let mut stale_or_cold = true;
    let mut cached_names: Vec<String> = Vec::new();
    if let Ok(guard) = cache.lock() {
        if let Some((ts, ref names)) = *guard {
            cached_names = names.clone();
            if ts.elapsed() < Duration::from_secs(30) {
                stale_or_cold = false;
            }
        }
    }
    // Never run synchronous PATH/WinGet/LOCALAPPDATA filesystem scans on a Tokio worker thread:
    // return the cached engine list immediately and refresh on a single-flight background thread.
    if stale_or_cold
        && engine_names_refresh_in_flight()
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
    {
        let _ = std::thread::Builder::new()
            .name("rustmesh-engine-names-refresh".into())
            .spawn(|| {
                let _ = refresh_live_local_engine_names_sync();
                engine_names_refresh_in_flight().store(false, std::sync::atomic::Ordering::Release);
            });
    }
    cached_names
}

pub(crate) fn local_workstation_mesh_node(
    hub_node_id: &str,
    tel: &CachedWorkstationTelemetry,
) -> EnrolledMeshNode {
    // Single source of truth via rustmesh-hw across NVIDIA, AMD, Intel Arc Pro, and Apple Silicon (H2 fix).
    let class = rustmesh_hw::classify_accelerator(
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let est = rustmesh_hw::estimate_hardware_performance(
        class,
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
    );
    let is_uma = matches!(
        class,
        rustmesh_hw::AcceleratorClass::AppleSiliconUma
            | rustmesh_hw::AcceleratorClass::AmdStrixHaloUmaGfx1151
            | rustmesh_hw::AcceleratorClass::AmdStrixPointUmaGfx1150
    );
    let caps = cached_local_host_mesh_caps();
    let link_bandwidth_gbps = if is_uma {
        est.mem_bandwidth_gbps
    } else {
        caps.pcie_dma_gbps
    };
    let vendor = match class {
        rustmesh_hw::AcceleratorClass::NvidiaBlackwellSm120
        | rustmesh_hw::AcceleratorClass::NvidiaAdaSm89
        | rustmesh_hw::AcceleratorClass::NvidiaAmpereDesktopSm86
        | rustmesh_hw::AcceleratorClass::NvidiaAmpereMobile8Gb
        | rustmesh_hw::AcceleratorClass::NvidiaCmpCompute
        | rustmesh_hw::AcceleratorClass::NvidiaPascalOrTuring => "nvidia",
        rustmesh_hw::AcceleratorClass::AmdCdna4Gfx950
        | rustmesh_hw::AcceleratorClass::AmdCdna3Gfx942
        | rustmesh_hw::AcceleratorClass::AmdStrixHaloUmaGfx1151
        | rustmesh_hw::AcceleratorClass::AmdStrixPointUmaGfx1150
        | rustmesh_hw::AcceleratorClass::AmdRdna4Gfx12
        | rustmesh_hw::AcceleratorClass::AmdRdna3Gfx11
        | rustmesh_hw::AcceleratorClass::AmdRdna2Gfx1030
        | rustmesh_hw::AcceleratorClass::AmdLegacyRocmOrVulkan => "amd",
        rustmesh_hw::AcceleratorClass::IntelArcXe => "intel",
        rustmesh_hw::AcceleratorClass::AppleSiliconUma => "apple",
        rustmesh_hw::AcceleratorClass::GenericCpuOrVulkan => {
            if tel.total_vram_mib > 0 && !tel.gpu_device_name.to_ascii_lowercase().contains("cpu") {
                "generic_gpu"
            } else {
                "cpu"
            }
        }
    };
    let real_hostname = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "rustmesh-hub".to_string());
    EnrolledMeshNode {
        node_id: hub_node_id.to_string(),
        hostname: real_hostname,
        os_family: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        accelerator_vendor: vendor.to_string(),
        gpu_model: tel.gpu_device_name.clone(),
        total_vram_or_uma_mib: tel.total_vram_mib,
        usable_vram_mib: tel.free_vram_mib,
        mem_bandwidth_gbps: est.mem_bandwidth_gbps,
        fp16_tflops: est.fp16_tflops,
        interconnect: InterconnectTier::SameHostNvlinkOrBar1P2p,
        rtt_ms: 0.0,
        link_bandwidth_gbps,
        supports_bar1_p2p: caps.supports_bar1_p2p,
        supports_tb5_rdma_jaccl: caps.supports_tb5_rdma_jaccl,
        available_engines: discover_live_local_engine_names(),
        warm_models: tel.warm_residents.clone(),
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: 85,
        last_seen_epoch_s: now_epoch_s(),
    }
}

pub(crate) async fn livez_handler(State(st): State<DaemonState>) -> Json<Value> {
    let rt = st.runtime_telemetry.summary_json();
    Json(json!({
        "ok": true,
        "status": "alive",
        "service": "rustmesh-daemon",
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_secs": rt["uptime_secs"],
        "livez_max_us": rt["livez_max_us"],
        "event_loop_stalls_over_50ms": rt["event_loop_stalls_over_50ms"],
    }))
}

pub(crate) async fn runtime_telemetry_handler(State(st): State<DaemonState>) -> Json<Value> {
    Json(st.runtime_telemetry.full_report_json())
}

pub(crate) async fn flight_report_handler(
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Json<Value> {
    let hours = params
        .get("hours")
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|h| *h > 0);
    let report = tokio::task::spawn_blocking(move || {
        let mut roots = rustmesh_core::discover_default_telemetry_roots();
        let rt_dir = runtime_dir_path();
        if let Some(parent) = rt_dir.parent() {
            if !roots.iter().any(|r| r == parent) {
                roots.push(parent.to_path_buf());
            }
        }
        rustmesh_core::analyze_offline_telemetry(&roots, hours)
    })
    .await
    .ok();
    match report {
        Some(rep) => Json(serde_json::to_value(rep).unwrap_or_else(|_| json!({"ok": false}))),
        None => Json(json!({"ok": false, "error": "flight report analysis task failed"})),
    }
}

pub(crate) async fn export_fleet_telemetry_bundle_handler(
    State(st): State<DaemonState>,
    body: Option<Json<Value>>,
) -> Json<Value> {
    let hours = body
        .as_ref()
        .and_then(|Json(v)| v.get("hours"))
        .and_then(Value::as_u64)
        .filter(|h| *h > 0);
    let peers = st.mesh_hub.registry.list_peers();
    let mut collected_peers: Vec<(String, String, String)> = Vec::new();
    let mut peer_errors: Vec<String> = Vec::new();
    for p in peers {
        let nid = p.node.node_id.clone();
        match st.mesh_hub.registry.fetch_peer_flight_logs(&nid, 262_144).await {
            Ok((flight, stderr)) => collected_peers.push((nid, flight, stderr)),
            Err(e) => peer_errors.push(format!("{nid}: {e}")),
        }
    }
    let peers_collected_count = collected_peers.len();
    let export_res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let rt_dir = runtime_dir_path();
        let ts = now_epoch_s();
        let export_dir = rt_dir.join("telemetry").join("exports");
        let bundle_dir = export_dir.join(format!("fleet-bundle-{ts}"));
        std::fs::create_dir_all(&bundle_dir)
            .map_err(|e| format!("Failed creating bundle directory: {e}"))?;

        let mut scan_roots = rustmesh_core::discover_default_telemetry_roots();
        if let Some(parent) = rt_dir.parent() {
            if !scan_roots.iter().any(|r| r == parent) {
                scan_roots.push(parent.to_path_buf());
            }
        }
        for (nid, flight, stderr) in collected_peers {
            let safe_nid: String = nid
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                .collect();
            let peer_dir = bundle_dir.join("peers").join(&safe_nid);
            let tel_dir = peer_dir.join("telemetry");
            let _ = std::fs::create_dir_all(&tel_dir);
            if !flight.is_empty() {
                let _ = std::fs::write(tel_dir.join("node-flight-recorder.jsonl"), flight);
            }
            if !stderr.is_empty() {
                let _ = std::fs::write(peer_dir.join("llama-server-stderr.log"), stderr);
            }
            scan_roots.push(peer_dir);
        }

        let report = rustmesh_core::analyze_offline_telemetry(&scan_roots, hours);
        let md_text = report.render_markdown();
        let json_text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed serializing fleet report: {e}"))?;
        let md_path = bundle_dir.join("fleet-telemetry-report.md");
        let json_path = bundle_dir.join("fleet-telemetry-report.json");
        let latest_md = export_dir.join("latest-fleet-telemetry-report.md");
        std::fs::write(&md_path, &md_text)
            .map_err(|e| format!("Failed writing markdown report: {e}"))?;
        std::fs::write(&json_path, &json_text)
            .map_err(|e| format!("Failed writing JSON report: {e}"))?;
        let _ = std::fs::write(&latest_md, &md_text);

        Ok(json!({
            "ok": true,
            "bundle_dir": bundle_dir.display().to_string(),
            "markdown_report_path": md_path.display().to_string(),
            "json_report_path": json_path.display().to_string(),
            "latest_markdown_path": latest_md.display().to_string(),
            "peers_collected": peers_collected_count,
            "peer_errors": peer_errors,
            "total_flight_events": report.total_flight_events,
            "weaknesses_count": report.weaknesses.len(),
            "weaknesses": report.weaknesses,
            "message": format!(
                "Exported fleet telemetry ({} events, {} peer(s), {} weakness(es)) to {}",
                report.total_flight_events,
                peers_collected_count,
                report.weaknesses.len(),
                md_path.display()
            ),
        }))
    })
    .await;

    match export_res {
        Ok(Ok(val)) => Json(val),
        Ok(Err(e)) => Json(json!({ "ok": false, "error": e })),
        Err(e) => Json(json!({ "ok": false, "error": format!("Export task failed: {e}") })),
    }
}

pub(crate) async fn readyz_handler(State(st): State<DaemonState>) -> impl IntoResponse {
    let tel = st.telemetry_rx.borrow().clone();
    let sup_arc = Arc::clone(&st.supervisor);
    let ready_workers = tokio::task::spawn_blocking(move || {
        let mut sup = sup_arc.lock().unwrap_or_else(|p| p.into_inner());
        sup.list_workers().into_iter().filter(|w| w.ready).count()
    })
    .await
    .unwrap_or(0);
    let openai_peers = st.mesh_hub.registry.openai_tunnel_peers().len();
    let mut upstream_reachable = !tel.warm_residents.is_empty();
    if !upstream_reachable && ready_workers == 0 && openai_peers == 0 {
        upstream_reachable = st
            .http_client
            .get(format!("{}/models", st.upstream_openai_base.trim_end_matches('/')))
            .timeout(Duration::from_millis(250))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
    }
    let ready = upstream_reachable || ready_workers > 0 || openai_peers > 0;
    let code = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        Json(json!({
            "ok": ready,
            "status": if ready { "ready" } else { "degraded_no_backend" },
            "upstream_reachable": upstream_reachable,
            "warm_cotenant_models": tel.warm_residents.len(),
            "managed_workers_ready": ready_workers,
            "enrolled_openai_peers": openai_peers,
            "checked_at_utc": utc_now(),
        })),
    )
}

pub(crate) async fn health_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
) -> Json<Value> {
    let caller_authenticated = !st.security.is_auth_enforced()
        || headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
            .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
            .is_some_and(|tok| st.security.is_valid_token_any_scope(tok));
    let tel = st.telemetry_rx.borrow().clone();
    let sup_arc = Arc::clone(&st.supervisor);
    let managed_os_workers: Vec<Value> = tokio::task::spawn_blocking(move || {
        let mut sup = sup_arc.lock().unwrap_or_else(|p| p.into_inner());
        sup.list_workers()
            .into_iter()
            .map(|mut w| {
                if !caller_authenticated {
                    w.pid = 0;
                    w.served_model_alias = std::path::Path::new(&w.served_model_alias)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&w.served_model_alias)
                        .to_string();
                    w.resolved_model = std::path::Path::new(&w.resolved_model)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&w.resolved_model)
                        .to_string();
                    w.rpc_peers = vec!["[redacted]".to_string(); w.rpc_peers.len()];
                }
                serde_json::to_value(w).unwrap_or_else(|_| json!({}))
            })
            .collect()
    })
    .await
    .unwrap_or_default();
    let (active_leases, radix_hit_ratio, radix_blocks, completed_reqs, failovers, open_circuits, p50_ms, p95_ms, p99_ms) = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let _ = eng.lease_arbiter.prune_expired_leases();
        let now_s = now_epoch_s();
        (
            eng.lease_arbiter.active_leases().len(),
            eng.radix_kv_tree.global_hit_ratio(),
            eng.radix_kv_tree.cached_block_count(),
            eng.completed_requests,
            eng.peer_failovers_total,
            eng.circuit_breakers.open_count(now_s),
            eng.latency_histogram.percentile_upper_bound_ms(0.50),
            eng.latency_histogram.percentile_upper_bound_ms(0.95),
            eng.latency_histogram.percentile_upper_bound_ms(0.99),
        )
    };
    let enrolled_peers = st.mesh_hub.registry.list_peers();
    let openai_peers = st.mesh_hub.registry.openai_tunnel_peers().len();
    let mut available_engines: Value = RealProcessSupervisor::discover_available_engines_async().await;
    if let Ok(patrol) = st.patrol.lock() {
        RealProcessSupervisor::describe_freetoken_route(&mut available_engines, &patrol.thresholds.freetoken);
    }
    if !caller_authenticated {
        if let Some(obj) = available_engines.as_object_mut() {
            for (_, entry) in obj.iter_mut() {
                if let Some(sub) = entry.as_object_mut() {
                    for k in ["binary_path", "resolved_path"] {
                        if sub.get(k).is_some_and(|v| !v.is_null()) {
                            sub.insert(k.to_string(), json!("[redacted]"));
                        }
                    }
                }
            }
        }
    }
    let runtime_tel = st.runtime_telemetry.summary_json();
    Json(json!({
        "ok": true,
        "service": "rustmesh-daemon",
        "version": env!("CARGO_PKG_VERSION"),
        "endpoint": RUSTMESH_DEFAULT_DAEMON_URL,
        "mesh_hub_node_id": st.mesh_hub.identity.node_id,
        "hub_pubkey_hex": st.mesh_hub.identity.pubkey_hex,
        "mesh_quic_addr": st.mesh_hub.local_addr.to_string(),
        "mesh_quic_bound_addrs": st
            .mesh_hub
            .bound_addrs()
            .into_iter()
            .map(|a| a.to_string())
            .collect::<Vec<_>>(),
        "enrolled_quic_peers": enrolled_peers.len(),
        "enrolled_openai_tunnel_peers": openai_peers,
        "api_key_auth_enabled": st.api_key.is_some() || st.security.is_auth_enforced(),
        "uptime_seconds": st.started_at.elapsed().as_secs(),
        "runtime_telemetry": runtime_tel,
        "upstream_openai_base": st.upstream_openai_base,
        "warm_cotenant_residents": tel.warm_residents,
        "managed_os_workers": managed_os_workers,
        "available_engines": available_engines,
        "gpu_vram": {
            "device": tel.gpu_device_name,
            "total_mib": tel.total_vram_mib,
            "used_mib": tel.used_vram_mib,
            "free_mib": tel.free_vram_mib,
            "utilization_pct": tel.gpu_util_pct,
            "temperature_c": tel.gpu_temp_c,
            "power_draw_w": tel.gpu_power_w,
            "telemetry_source": tel.telemetry_source,
            "thermal_throttling": tel.thermal_throttling,
            "power_capped": tel.power_capped,
            "external_vram_mib": tel.external_vram_mib,
            "wddm_spill_risk": tel.wddm_spill_risk,
            "external_heavy_load": tel.external_heavy_load,
            "wddm_watermark_mib": tel.wddm_watermark_mib,
            "wddm_safe_allocatable_mib": tel.wddm_safe_allocatable_mib,
            "wddm_guard_reason": tel.wddm_guard_reason,
            "win32_job_object_zero_orphan_guard": tel.win32_job_object_active,
            "cotenant_eviction_policy": "never_evict_external_residents",
        },
        "response_cache": {
            "entries": st.response_cache.lock().map(|c| c.entries.len()).unwrap_or(0),
            "hits": st.response_cache.lock().map(|c| c.hits).unwrap_or(0),
            "misses": st.response_cache.lock().map(|c| c.misses).unwrap_or(0),
        },
        "yield_local_gpu": st.yield_state.lock().map(|y| y.clone()).unwrap_or_default(),
        "sticky_kv": st.sticky_kv_slots.lock().map(|s| s.snapshot()).unwrap_or_else(|_| json!({})),
        "enterprise_reliability": {
            "multi_objective_kv_load_thermal_router": true,
            "peer_circuit_breakers_open": open_circuits,
            "peer_failovers_total": failovers,
            "latency_p50_ms": p50_ms,
            "latency_p95_ms": p95_ms,
            "latency_p99_ms": p99_ms,
            "resumable_blake3_shard_sync": st.mesh_hub.registry.shard_dir().is_some(),
        },
        "frontier_subsystems": {
            "radix_kv_prefix_tree": {
                "cached_blocks": radix_blocks,
                "global_hit_ratio": (radix_hit_ratio * 10_000.0).round() / 10_000.0,
            },
            "active_leases": active_leases,
            "lease_ttl_auto_sweep": true,
            "sse_streaming_enabled": true,
            "embeddings_and_anthropic_api_enabled": true,
            "local_only_privacy_fail_closed": true,
            "cached_async_gpu_telemetry": true,
            "encrypted_quic_p2p_mesh": true,
            "completed_requests": completed_reqs,
            "distserve_disaggregated_pd": true,
            "sarathi_stall_free_chunked_prefill": true,
            "leviathan_and_eagle3_tree_speculative": true,
            "routellm_thompson_cascade": true,
            "managed_worker_5min_idle_supervisor": true,
            "real_os_process_supervisor": true,
            "horizon_kv_o1_vram_direct_io_l4": true,
        },
        "quixicore_host_kernel_tuple": select_quixicore_hardware_kernel_tuple(&tel.gpu_device_name),
        "community_gpu_accel_profile": recommend_community_gpu_hacks(&tel.gpu_device_name, std::env::consts::OS, false, false),
        "quixicore_conformance": quixicore_conformance_registry(),
        "checked_at_utc": utc_now(),
    }))
}

async fn compute_state_with_hub_identity_handler(State(st): State<DaemonState>) -> Json<Value> {
    let Json(mut val) = global_compute_state_handler(State(st.clone())).await;
    if let Some(obj) = val.as_object_mut() {
        obj.entry("hub_pubkey_hex".to_string())
            .or_insert_with(|| json!(st.mesh_hub.identity.pubkey_hex));
        obj.entry("hub_node_id".to_string())
            .or_insert_with(|| json!(st.mesh_hub.identity.node_id));
        obj.entry("hub_cert_sha256_hex".to_string())
            .or_insert_with(|| json!(st.mesh_hub.cert_sha256_hex));
    }
    Json(val)
}

pub(crate) fn build_router(state: DaemonState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/healthz", get(health_handler))
        .route("/livez", get(livez_handler))
        .route("/readyz", get(readyz_handler))
        .route("/v1/models", get(v1_models_handler))
        .route("/v1/rustmesh/models/local", get(local_gguf_catalog_handler))
        .route(
            "/v1/chat/completions",
            post(v1_chat_completions_handler).layer(DefaultBodyLimit::max(32 * 1024 * 1024)),
        )
        .route(
            "/v1/embeddings",
            post(v1_embeddings_handler).layer(DefaultBodyLimit::max(8 * 1024 * 1024)),
        )
        .route(
            "/v1/messages",
            post(v1_anthropic_messages_handler).layer(DefaultBodyLimit::max(32 * 1024 * 1024)),
        )
        .route("/v1/rustmesh/compute-state", get(compute_state_with_hub_identity_handler))
        .route("/v1/meshborne/compute-state", get(compute_state_with_hub_identity_handler))
        .route("/v1/rustmesh/ws", get(ws_stream::ws_telemetry_handler))
        .route("/mcp", get(mcp_http_get_handler).post(mcp_http_post_handler))
        .route("/v1/rustmesh/endpoints", get(endpoints_catalog_handler))
        .route("/v1/rustmesh/openapi.json", get(openapi_spec_handler))
        .route("/v1/rustmesh/diagnostics", get(cluster_diagnostics_handler))
        .route("/v1/rustmesh/diagnostics/advisories/dismiss", post(advisories_dismiss_handler))
        .route("/v1/rustmesh/diagnostics/advisories/restore", post(advisories_restore_handler))
        .route("/v1/rustmesh/operator/oob-profiles", get(oob_profiles_get_handler).post(oob_profiles_post_handler))
        .route("/v1/rustmesh/patrol/state", get(patrol_state_handler))
        .route("/v1/rustmesh/patrol/run", post(patrol_run_handler))
        .route("/v1/rustmesh/patrol/training-export", get(patrol_training_export_handler))
        .route("/v1/rustmesh/operator/config", get(operator_config_get_handler).post(operator_config_post_handler))
        .route("/v1/rustmesh/operator/device-training-overrides", get(device_training_overrides_get_handler).post(device_training_overrides_post_handler))
        .route("/v1/rustmesh/moe/three-tier-plan", post(three_tier_moe_plan_handler))
        .route("/v1/rustmesh/moe/freetoken-plan", post(freetoken_moe_plan_handler))
        .route("/v1/rustmesh/smart-fit/plan", post(smart_fit_plan_handler))
        .route("/v1/rustmesh/plan/split", post(plan_split_handler))
        .route("/v1/rustmesh/operator/advisor/test", post(operator_advisor_test_handler))
        .route("/v1/rustmesh/operator/advisor/prove", post(operator_advisor_prove_handler))
        .route("/v1/rustmesh/operator/traces/clear", post(operator_traces_clear_handler))
        .route("/v1/rustmesh/telemetry/export-anonymous", post(telemetry_export_anonymous_handler))
        .route("/v1/rustmesh/operator/notifications", get(operator_notifications_handler))
        .route("/v1/rustmesh/operator/notifications/resolve", post(operator_notification_resolve_handler))
        .route("/v1/rustmesh/operator/chaos-gauntlet", post(operator_chaos_gauntlet_handler))
        .route("/v1/rustmesh/operator/benchmark", post(operator_goal_benchmark_handler))
        .route("/v1/rustmesh/operator/known-peers/forget", post(operator_known_peer_forget_handler))
        .route("/v1/rustmesh/operator/reset-circuit", post(operator_reset_circuit_handler))
        .route("/v1/rustmesh/operator/oob-test", post(operator_oob_test_handler))
        .route("/v1/rustmesh/peers/inventory", get(peers_inventory_handler))
        .route("/v1/rustmesh/peers/admin", post(peers_safe_admin_handler))
        .route("/v1/rustmesh/swarm/plan", post(swarm_plan_handler))
        .route("/v1/rustmesh/kv/autotune", post(kv_autotune_handler))
        .route("/v1/rustmesh/yield", get(v2_features::yield_status_handler).post(v2_features::yield_toggle_handler))
        .route("/v1/rustmesh/kv/slots", get(v2_features::sticky_kv_slots_handler))
        .route("/v1/rustmesh/horizon-kv/status", get(horizon_kv_status_handler))
        .route("/v1/rustmesh/horizon-kv/plan", post(horizon_kv_plan_handler))
        .route("/v1/rustmesh/horizon-kv/bench", post(horizon_kv_bench_handler))
        .route(
            "/v1/rustmesh/horizon-kv/turboquant-bench",
            post(horizon_kv_turboquant_bench_handler),
        )
        .route(
            "/v1/rustmesh/horizon-kv/sessions/delete",
            post(horizon_kv_session_delete_handler),
        )
        .route("/v1/rustmesh/kv-sessions", get(kv_sessions_list_handler))
        .route("/v1/rustmesh/kv-sessions/save", post(kv_sessions_save_handler))
        .route(
            "/v1/rustmesh/kv-sessions/restore",
            post(kv_sessions_restore_handler),
        )
        .route(
            "/v1/rustmesh/kv-sessions/delete",
            post(kv_sessions_delete_handler),
        )
        .route("/v1/rustmesh/betelgeuse/plan", post(v2_features::betelgeuse_plan_handler))
        .route("/v1/rustmesh/strata/plan", post(v2_features::strata_plan_handler))
        .route("/v1/rustmesh/connect", get(v2_features::agent_connect_handler))
        .route("/v1/rustmesh/fleet/update", post(v2_features::fleet_signed_update_handler))
        .route("/v1/rustmesh/models/catalog", get(v2_features::models_catalog_handler))
        .route("/v1/rustmesh/models/pull", post(v2_features::models_pull_handler))
        .route("/v1/rustmesh/models/pulls", get(v2_features::models_pulls_status_handler))
        .route("/v1/rustmesh/models/fleet", get(v2_features::models_fleet_handler))
        .route("/v1/rustmesh/models/register-dir", post(v2_features::models_register_dir_handler))
        .route("/v1/rustmesh/models/unregister-dir", post(v2_features::models_unregister_dir_handler))
        .route("/v1/rustmesh/models/delete", post(v2_features::models_delete_handler))
        .route("/v1/rustmesh/models/hot-swap", post(v2_features::models_hot_swap_handler))
        .route("/v1/rustmesh/models/sync", post(v2_features::models_sync_handler))
        .route("/v1/rustmesh/models/sync/policy", post(v2_features::models_sync_policy_handler))
        .route("/v1/rustmesh/benchmark/run", post(v2_features::cluster_benchmark_run_handler))
        .route("/v1/rustmesh/benchmark/last", get(v2_features::cluster_benchmark_last_handler))
        .route("/v1/rustmesh/disaggregated/plan", post(v2_features::disaggregated_plan_handler))
        .route("/v1/rustmesh/disaggregated/execute", post(v2_features::disaggregated_execute_handler))
        .route("/v1/rustmesh/roadmap", get(roadmap_status_handler))
        .route("/v1/rustmesh/peers/serve", post(peers_remote_serve_handler))
        .route("/v1/rustmesh/peers/stop", post(peers_remote_stop_handler))
        .route("/v1/rustmesh/leases", get(list_leases_handler))
        .route("/v1/rustmesh/engines", get(engines_discovery_handler))
        .route("/v1/rustmesh/engines/mlx-readiness", get(mlx_readiness_handler))
        .route(
            "/v1/rustmesh/engines/bootstrap",
            get(engines_bootstrap_status_handler).post(engines_bootstrap_trigger_handler),
        )
        .route("/v1/rustmesh/engines/updates", get(engines_updates_handler))
        .route("/v1/rustmesh/engines/upgrade", post(engines_upgrade_handler))
        .route("/v1/rustmesh/app/updates", get(app_updates_handler))
        .route("/v1/rustmesh/app/updates/stage", post(app_updates_stage_handler))
        .route("/v1/rustmesh/engines/magnitude/status", get(magnitude_status_handler))
        .route("/v1/rustmesh/engines/magnitude/serve", post(magnitude_serve_handler))
        .route("/v1/rustmesh/engines/magnitude/stop", post(magnitude_stop_handler))
        .route("/v1/rustmesh/engines/freetoken/status", get(freetoken_status_handler))
        .route(
            "/v1/rustmesh/engines/freetoken/config",
            get(freetoken_config_get_handler).post(freetoken_config_post_handler),
        )
        .route("/v1/rustmesh/engines/freetoken/serve", post(freetoken_serve_handler))
        .route("/v1/rustmesh/engines/freetoken/stop", post(freetoken_stop_handler))
        .route(
            "/v1/rustmesh/engines/high-concurrency/serve",
            post(high_concurrency_serve_handler),
        )
        .route(
            "/v1/rustmesh/workers/metrics/refresh",
            post(workers_metrics_refresh_handler),
        )
        .route(
            "/v1/rustmesh/workers/spec-gate",
            get(workers_spec_gate_get_handler).post(workers_spec_gate_post_handler),
        )
        .route(
            "/v1/rustmesh/speculative/candidates",
            get(speculative_candidates_handler),
        )
        .route("/v1/rustmesh/gpu-hacks", get(gpu_hacks_handler))
        .route("/v1/rustmesh/hardware/matrix", get(hardware_api::hardware_matrix_handler))
        .route("/v1/rustmesh/hardware/auto-tune", get(hardware_api::hardware_auto_tune_handler))
        .route("/v1/rustmesh/models/recommend", get(hardware_api::models_recommend_handler))
        .route("/v1/rustmesh/hardware-profiles", get(hardware_profiles_handler))
        .route("/v1/rustmesh/circuits", get(circuits_handler))
        .route("/v1/rustmesh/scheduler", get(scheduler_handler))
        .route("/v1/rustmesh/moe-plan", post(moe_plan_handler))
        .route("/v1/rustmesh/mesh/ticket", get(mesh_ticket_handler))
        .route("/v1/rustmesh/mesh/pair-code", post(mesh_pair_code_handler))
        .route("/v1/rustmesh/deploy/one-click", post(deploy_one_click_handler))
        .route(
            "/v1/rustmesh/releases/{os}/{arch}/rustmesh-node",
            get(hub_release_node_binary_handler),
        )
        .route("/join/{code}", get(mesh_join_bootstrap_handler))
        .route("/v1/rustmesh/mesh/peers", get(mesh_peers_handler))
        .route("/v1/rustmesh/mesh/multipath", get(mesh_multipath_handler))
        .route(
            "/v1/rustmesh/mesh/compressed-rpc/bench",
            post(compressed_rpc_bench_handler),
        )
        .route("/v1/rustmesh/mesh/connect-peer", post(mesh_connect_peer_handler))
        .route("/v1/rustmesh/mesh/outbound-peers", get(mesh_outbound_peers_list_handler))
        .route(
            "/v1/rustmesh/mesh/outbound-peers/{id}",
            axum::routing::delete(mesh_outbound_peer_delete_handler),
        )
        .route("/v1/rustmesh/mesh/plan", post(mesh_plan_handler))
        .route("/v1/rustmesh/mesh/pipeline", post(mesh_pipeline_handler))
        .route(
            "/v1/rustmesh/mesh/split-research-plan",
            post(mesh_split_research_plan_handler),
        )
        .route("/v1/rustmesh/orchestrate", post(peer_orchestrate_handler))
        .route("/v1/meshborne/orchestrate", post(peer_orchestrate_handler))
        .route(
            "/v1/rustmesh/orchestrator/state",
            get(peer_orchestrator_state_handler),
        )
        .route(
            "/v1/rustmesh/orchestrator/feedback",
            post(peer_orchestrator_feedback_handler),
        )
        .route("/v1/rustmesh/rpc/probe", post(rpc_probe_handler))
        .route("/v1/rustmesh/leases/acquire", post(acquire_lease_handler))
        .route("/v1/rustmesh/leases/release", post(release_lease_handler))
        .route("/v1/rustmesh/plan-advanced", post(plan_advanced_handler))
        .route("/v1/rustmesh/workers", get(workers_status_handler))
        .route("/v1/rustmesh/workers/ensure", post(workers_ensure_handler))
        .route("/v1/rustmesh/workers/spawn", post(workers_spawn_handler))
        .route("/v1/meshborne/workers/spawn", post(workers_spawn_handler))
        .route("/v1/rustmesh/workers/stop", post(workers_stop_handler))
        .route("/v1/meshborne/workers/stop", post(workers_stop_handler))
        .route("/v1/rustmesh/workers/pin", post(workers_pin_handler))
        .route(
            "/v1/rustmesh/workers/retire-idle",
            post(workers_retire_idle_handler),
        )
        .route("/v1/rustmesh/telemetry/runtime", get(runtime_telemetry_handler))
        .route("/v1/rustmesh/telemetry/flight-report", get(flight_report_handler))
        .route(
            "/v1/rustmesh/telemetry/export-bundle",
            post(export_fleet_telemetry_bundle_handler),
        )
        .route("/v1/rustmesh/security/rbac", get(rbac_and_audit::security_rbac_get_handler))
        .route("/v1/rustmesh/security/rbac/tokens", post(rbac_and_audit::security_rbac_mint_handler))
        .route("/v1/rustmesh/security/rbac/revoke", post(rbac_and_audit::security_rbac_revoke_handler))
        .route("/v1/rustmesh/security/audit", get(rbac_and_audit::security_audit_get_handler))
        .route(
            "/v1/rustmesh/security/alert-webhook",
            get(trace_and_webhooks::alert_webhook_get_handler)
                .post(trace_and_webhooks::alert_webhook_post_handler),
        )
        .route(
            "/v1/rustmesh/security/alert-webhook/test",
            post(trace_and_webhooks::alert_webhook_test_handler),
        )
        .route("/metrics", get(metrics_handler))
        .layer(DefaultBodyLimit::max(2 * 1024 * 1024))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            optional_api_key_middleware,
        ))
        .layer(axum::middleware::from_fn(
            loopback_dns_rebinding_and_origin_guard,
        ))
        .layer(axum::middleware::from_fn(
            trace_and_webhooks::w3c_trace_context_middleware,
        ))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state.runtime_telemetry),
            runtime_telemetry::runtime_telemetry_middleware,
        ))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    #[test]
    fn percent_decode_query_val_handles_special_api_key_chars() {
        let raw_encoded = "rmk_adm_a%2Bb%2Fc%3Dd%40e%3Af%25g";
        assert_eq!(
            percent_decode_query_val(raw_encoded),
            "rmk_adm_a+b/c=d@e:f%g"
        );
        // Unencoded '+' or trailing malformed '%' sequences pass through safely without panic
        assert_eq!(percent_decode_query_val("plain+key%ZZ%"), "plain+key%ZZ%");
    }

    #[tokio::test]
    async fn ws_query_api_key_accepts_percent_encoded_special_characters() {
        let special_key = "rmk_special+key/with=chars@host:99%ok";
        let (addr, _client, _hub) = crate::tests::spawn_test_daemon_opts(
            "http://127.0.0.1:1/v1".to_string(),
            Some(special_key.to_string()),
        )
        .await;
        let encoded_key = "rmk_special%2Bkey%2Fwith%3Dchars%40host%3A99%25ok";
        let ws_url = format!("ws://{addr}/v1/rustmesh/ws?scope=tray&api_key={encoded_key}");
        let (mut ws, _) = tokio_tungstenite::connect_async(&ws_url)
            .await
            .expect("ws upgrade with percent-encoded api_key must succeed");
        let first = ws
            .next()
            .await
            .expect("initial snapshot frame")
            .expect("valid ws frame");
        let parsed: Value =
            serde_json::from_str(&first.into_text().expect("text")).expect("json");
        assert_eq!(parsed["type"], json!("snapshot"));
        let _ = ws.close(None).await;
    }
}
