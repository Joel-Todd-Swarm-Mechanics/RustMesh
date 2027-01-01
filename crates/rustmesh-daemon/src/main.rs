#![recursion_limit = "256"]
//! `rustmesh-daemon`: Workstation & Encrypted QUIC P2P Central Inference Hub (`127.0.0.1:11435`).
//!
//! Serves:
//! - Unified OpenAI-compatible API (`/v1/models`, `/v1/chat/completions` with **real SSE streaming**,
//!   `/v1/embeddings`) + Anthropic Messages compatibility (`/v1/messages`).
//! - Strict `x-rustmesh-privacy: local-only` fail-closed privacy boundary.
//! - Live **Pure-Rust QUIC TLS 1.3 Mesh Hub** (`rustmesh-net`: signed join tickets at
//!   `/v1/rustmesh/mesh/ticket`, enrolled peers & encrypted localhost RPC tunnels at
//!   `/v1/rustmesh/mesh/peers`, 2027 Halda/Helix multi-device placement at
//!   `/v1/rustmesh/mesh/plan`, and 2027 community GPU hack profiles at `/v1/rustmesh/gpu-hacks`).
//! - Real multi-engine OS worker supervision (`/v1/rustmesh/engines`, `/v1/rustmesh/rpc/probe`,
//!   `/v1/rustmesh/workers/spawn`, `/v1/rustmesh/workers/stop`, TTL-swept leases).
//! - Native Studio and tray telemetry with Prometheus `/metrics`.
//!
//! Security boundary: HTTP binds strictly to loopback `127.0.0.1:11435` by default (never public WAN),
//! QUIC mesh binds loopback `127.0.0.1:11436` by default unless `RUSTMESH_ENABLE_LAN_MESH=1` is set,
//! and external co-tenant resident models are never evicted.

mod attached_endpoints;
mod hardware_api;
mod native_worker;
mod oob_recovery;
mod persistence;
mod process_supervisor;
mod rbac_and_audit;
mod routes_diagnostics;
mod routes_inference;
mod routes_mesh;
mod runtime_telemetry;
mod security_and_router;
mod telemetry_and_cache;
mod trace_and_webhooks;
mod v2_features;
mod ws_stream;

pub(crate) use security_and_router::*;
pub(crate) use telemetry_and_cache::*;

pub(crate) use persistence::*;
pub(crate) use routes_diagnostics::*;
pub(crate) use routes_inference::*;
pub(crate) use routes_mesh::*;

pub(crate) use std::collections::BTreeMap;
pub(crate) use std::net::SocketAddr;
pub(crate) use std::path::PathBuf;
pub(crate) use std::process::Command;
pub(crate) use std::sync::{Arc, Mutex};
pub(crate) use std::time::{Duration, Instant};

pub(crate) use axum::body::Body;
pub(crate) use axum::extract::{DefaultBodyLimit, Query, State};
pub(crate) use axum::http::{header, HeaderMap, StatusCode};
pub(crate) use axum::response::{IntoResponse, Response};
pub(crate) use axum::routing::{get, post};
pub(crate) use axum::{Json, Router};
pub(crate) use futures_util::StreamExt;
pub(crate) use process_supervisor::{
    probe_rpc_peers, RealEngineKind, RealProcessSupervisor, SpawnWorkerRequest,
};
pub(crate) use rustmesh_core::{
    assess_tensor_core_unlock, budget_unlocked_gpu_catalog, evaluate_standby_hub_failover,
    plan_heterogeneous_mesh_placement, plan_kv_quantisation_auto_tune,
    plan_moe_hybrid_cpu_gpu_offload, plan_p2p_blake3_shard_swarm, plan_parallax_dynamic_pipeline,
    quixicore_conformance_registry, recommend_community_gpu_hacks, resolve_project_default_policy,
    select_best_kv_load_thermal_peer_with_limits, select_quixicore_hardware_kernel_tuple, utc_now,
    EndpointPatrolObservation, EnrolledMeshNode, InterconnectTier, KvAutoTuneRequest, LeaseRequest,
    LocalGpuYieldState, ManagedInferenceBackend, MultiObjectiveRouteCandidate,
    OrderedChaosDispatchDecision, ParallaxNodeRuntimeState, ParallaxPipelineRequest,
    PeerOrchestrationRequest, ProjectPriorityTier, RustMeshFrontierEngine, StandbyHubCandidate,
    StickyKvSlotTable, SwarmSeederNode, SystemOwnerPatrolEngine, RUSTMESH_DEFAULT_DAEMON_URL,
};
#[cfg(test)]
pub(crate) use rustmesh_hw::assess_wddm_vram_guard;
pub(crate) use rustmesh_hw::{is_kill_on_close_job_supported, sample_direct_nvml};
pub(crate) use rustmesh_net::{
    is_tailscale_cgnat_ip, now_epoch_s, spawn_signed_lan_beacon_broadcaster, MeshNodeIdentity,
    MeshQuicHub, SafeAdminAction,
};
pub(crate) use serde_json::{json, Value};
pub(crate) use tokio::sync::watch;
pub(crate) use uuid::Uuid;

pub(crate) fn resolve_runtime_dir_for_env(
    is_macos: bool,
    runtime_override: Option<&str>,
    local_app_data: Option<&str>,
    xdg_data_home: Option<&str>,
    home: Option<&str>,
) -> PathBuf {
    if let Some(v) = runtime_override.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(v);
    }
    if is_macos {
        if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
            return PathBuf::from(h)
                .join("Library")
                .join("Application Support")
                .join("RustMesh")
                .join("runtime");
        }
    }
    if let Some(d) = local_app_data.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(d).join("RustMesh").join("runtime");
    }
    if let Some(xdg) = xdg_data_home.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(xdg).join("rustmesh").join("runtime");
    }
    if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(h)
            .join(".local")
            .join("share")
            .join("rustmesh")
            .join("runtime");
    }
    std::env::temp_dir().join("rustmesh-runtime")
}

pub(crate) fn runtime_dir_path() -> PathBuf {
    let rt_env = std::env::var("RUSTMESH_RUNTIME_DIR").ok();
    let local_app = std::env::var("LOCALAPPDATA").ok();
    let xdg_data = std::env::var("XDG_DATA_HOME").ok();
    let home = std::env::var("HOME").ok();
    resolve_runtime_dir_for_env(
        cfg!(target_os = "macos"),
        rt_env.as_deref(),
        local_app.as_deref(),
        xdg_data.as_deref(),
        home.as_deref(),
    )
}

fn format_macos_lsof_bind_diagnostics(port: u16) -> String {
    if !cfg!(target_os = "macos") || port == 0 {
        return String::new();
    }
    let Ok(out) = Command::new("lsof")
        .args(["-nP", &format!("-iTCP:{port}"), "-sTCP:LISTEN"])
        .output()
    else {
        return String::new();
    };
    let txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if txt.is_empty() {
        String::new()
    } else {
        format!("\nActive macOS listener(s) on TCP port {port} (`lsof -nP -iTCP:{port} -sTCP:LISTEN`):\n{txt}")
    }
}

fn preprobe_daemon_bind_conflict(bind_addr: SocketAddr) -> Result<(), String> {
    let port = bind_addr.port();
    if port == 0 {
        return Ok(());
    }
    let probe_target = if bind_addr.ip().is_unspecified() {
        if bind_addr.is_ipv6() {
            SocketAddr::new(std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST), port)
        } else {
            SocketAddr::new(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST), port)
        }
    } else {
        bind_addr
    };
    if std::net::TcpStream::connect_timeout(&probe_target, Duration::from_millis(40)).is_ok() {
        let diag = format_macos_lsof_bind_diagnostics(port);
        return Err(format!(
            "Refusing HTTP bind on {bind_addr}: another process is already actively listening on TCP port {port} (BSD SO_REUSEADDR collision guard).{diag}"
        ));
    }
    Ok(())
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = sigterm.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// A reverse proxy uses a downstream and an upstream socket per stream.
/// Keep the process-local soft limit within the inherited hard limit.
#[cfg(target_os = "macos")]
fn prepare_stream_descriptors() -> std::io::Result<()> {
    let mut limits = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: limits is a writable, correctly aligned rlimit for the duration of the call.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limits) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let desired = limits.rlim_max.min(1024);
    if limits.rlim_cur < desired {
        limits.rlim_cur = desired;
        // SAFETY: limits came from getrlimit, and only the soft limit changed.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limits) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    if limits.rlim_cur < 512 {
        eprintln!(
            "Low file descriptor limit ({}) may restrict simultaneous streams",
            limits.rlim_cur
        );
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Escape Windows Task Scheduler's default BelowNormal (Priority 7) + EcoQoS E-core throttling
    // so the Tokio control plane and encrypted QUIC RPC tunnels stay sub-millisecond under load.
    let _ = rustmesh_hw::promote_service_runtime_priority();
    let mut args = std::env::args_os().skip(1);
    let first_arg = args.next();
    if matches!(
        first_arg.as_deref().and_then(|s| s.to_str()),
        Some("--version" | "-V")
    ) {
        println!("rustmesh-daemon {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if matches!(
        first_arg.as_deref().and_then(|s| s.to_str()),
        Some("--help" | "-h")
    ) {
        println!(
            "rustmesh-daemon {}\n\nUsage: rustmesh-daemon [--version | --help]\n\nEnvironment:\n  RUSTMESH_BIND                 HTTP/WS listen address (default 127.0.0.1:11435)\n  RUSTMESH_MESH_QUIC_BIND       QUIC mesh listen address (default 127.0.0.1:11436)\n  RUSTMESH_ENABLE_LAN_MESH=1    Enable LAN QUIC binding and signed mDNS/UDP discovery\n  RUSTMESH_RUNTIME_DIR          Override runtime state/key/telemetry directory",
            env!("CARGO_PKG_VERSION")
        );
        return Ok(());
    }
    if first_arg.as_deref() == Some(std::ffi::OsStr::new("--native-worker")) {
        let model = PathBuf::from(args.next().ok_or("Missing model path")?);
        let mut next = || {
            args.next()
                .and_then(|s| s.into_string().ok())
                .ok_or("Invalid native worker launch arguments")
        };
        let alias = next()?;
        let port: u16 = next()?.parse()?;
        let context = next()?.parse()?;
        let threads = next()?.parse()?;
        let mut cuda_mib: Option<u64> = None;
        let mut kv_quant_override: Option<String> = None;
        while let Some(flag) = args.next() {
            if flag == "--cuda-mib" {
                let mib = args
                    .next()
                    .and_then(|value| value.into_string().ok())
                    .ok_or("Missing native CUDA budget")?
                    .parse::<u64>()?;
                if !process_supervisor::native_cuda_supported()
                    || !(1_024..=u64::MAX / (1 << 20)).contains(&mib)
                {
                    return Err("Invalid native CUDA budget or unsupported host".into());
                }
                cuda_mib = Some(mib);
            } else if flag == "--kv-quant" {
                let raw = args
                    .next()
                    .and_then(|value| value.into_string().ok())
                    .ok_or("Missing native KV quant value")?;
                let parsed = rustmesh_core::native::KvCacheQuant::parse(&raw)?;
                kv_quant_override = Some(parsed.as_str().to_string());
            } else {
                return Err("Unknown native worker option".into());
            }
        }
        if port < 1024
            || alias.is_empty()
            || alias.chars().any(char::is_control)
        {
            return Err("Invalid native worker arguments".into());
        }
        if let Some(kvq) = kv_quant_override {
            return native_worker::run_with_kv_quant(model, alias, port, context, threads, cuda_mib, kvq).await;
        }
        return native_worker::run(model, alias, port, context, threads, cuda_mib).await;
    }
    #[cfg(target_os = "macos")]
    if let Err(err) = prepare_stream_descriptors() {
        eprintln!("Unable to reserve sockets for concurrent streams: {err}");
    }
    let bind_addr: SocketAddr = std::env::var("RUSTMESH_BIND")
        .unwrap_or_else(|_| "127.0.0.1:11435".to_string())
        .parse()?;
    // Security guardrail: refuse public 0.0.0.0 HTTP bind unless explicitly overridden via env flag.
    if bind_addr.ip().is_unspecified()
        && std::env::var("RUSTMESH_ALLOW_UNSPECIFIED_BIND").as_deref() != Ok("1")
    {
        return Err(
            "Refusing 0.0.0.0 public HTTP bind per RustMesh security boundary (use 127.0.0.1:11435)."
                .into(),
        );
    }
    preprobe_daemon_bind_conflict(bind_addr)?;

    let upstream = std::env::var("RUSTMESH_UPSTREAM_OPENAI_BASE")
        .unwrap_or_else(|_| "http://127.0.0.1:1234/v1".to_string());

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(4))
        .pool_idle_timeout(Duration::from_secs(15))
        .pool_max_idle_per_host(32)
        .tcp_keepalive(Some(Duration::from_secs(15)))
        .tcp_nodelay(true)
        .build()?;

    let rt_dir = runtime_dir_path();
    let hub_identity = MeshNodeIdentity::load_or_create(&rt_dir.join("hub_identity.key"))?;
    let lan_mesh_enabled = std::env::var("RUSTMESH_ENABLE_LAN_MESH").as_deref() == Ok("1");
    let mesh_bind_default = if lan_mesh_enabled {
        "0.0.0.0:11436"
    } else {
        "127.0.0.1:11436"
    };
    let mesh_bind: SocketAddr = std::env::var("RUSTMESH_MESH_QUIC_BIND")
        .unwrap_or_else(|_| mesh_bind_default.to_string())
        .parse()?;
    let cluster_id =
        std::env::var("RUSTMESH_CLUSTER_ID").unwrap_or_else(|_| "rustmesh-private-lan".to_string());

    // Bind encrypted QUIC TLS 1.3 Mesh Hub with PERSISTENT TLS cert so USB tickets & --reconnect
    // peers automatically survive hub restarts and reboots with the exact same SHA-256 pin!
    let mesh_hub = Arc::new(
        MeshQuicHub::bind_persistent(mesh_bind, hub_identity.clone(), cluster_id.clone(), &rt_dir)
            .or_else(|_| {
                MeshQuicHub::bind_persistent(
                    SocketAddr::from(([127, 0, 0, 1], 0)),
                    hub_identity.clone(),
                    cluster_id.clone(),
                    &rt_dir,
                )
            })?,
    );
    mesh_hub
        .registry
        .set_pair_code_redeemer(Arc::new(routes_mesh::redeem_pair_code_quic));
    mesh_hub.set_outbound_peers_file(rt_dir.join("outbound_peers.json"));
    let mut shard_dir_candidates: Vec<PathBuf> = Vec::new();
    for env_key in ["RUSTMESH_SHARD_DIR", "RUSTMESH_MODEL_CACHE"] {
        if let Ok(v) = std::env::var(env_key) {
            let t = v.trim();
            if !t.is_empty() {
                shard_dir_candidates.push(PathBuf::from(t));
            }
        }
    }
    if let Some(app_root) = rt_dir.parent() {
        shard_dir_candidates.push(app_root.join("models"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(|p| p.parent()) {
            shard_dir_candidates.push(root.join("models"));
        }
    }
    if let Some(home) = std::env::var("USERPROFILE")
        .ok()
        .or_else(|| std::env::var("HOME").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        let h = PathBuf::from(home);
        shard_dir_candidates.push(h.join(".cache").join("lm-studio").join("models"));
        shard_dir_candidates.push(h.join(".lmstudio").join("models"));
        shard_dir_candidates.push(h.join(".cache").join("huggingface").join("hub"));
    }
    if let Ok(extra_env) = std::env::var("RUSTMESH_EXTRA_MODEL_DIRS") {
        for p in std::env::split_paths(&extra_env) {
            if !p.as_os_str().is_empty() {
                shard_dir_candidates.push(p);
            }
        }
    }
    let excluded_dirs = v2_features::load_persisted_excluded_model_dirs(&rt_dir);
    for persisted_dir in v2_features::load_persisted_registered_model_dirs(&rt_dir) {
        shard_dir_candidates.push(persisted_dir);
    }
    let mut primary_shard_set = false;
    for dir in shard_dir_candidates {
        if dir.is_dir()
            && !excluded_dirs
                .iter()
                .any(|ex| rustmesh_net::MeshHubRegistry::is_same_or_sub_dir(&dir, ex))
        {
            if !primary_shard_set {
                mesh_hub.registry.set_shard_dir(dir.clone());
                primary_shard_set = true;
            }
            mesh_hub.registry.add_shard_dir(dir);
        }
    }

    let api_key = std::env::var("RUSTMESH_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    if lan_mesh_enabled {
        spawn_signed_lan_beacon_broadcaster(
            cluster_id,
            mesh_hub.identity.node_id.clone(),
            mesh_hub.local_addr.port(),
            mesh_hub.cert_sha256_hex.clone(),
            Some(mesh_hub.identity.clone()),
        );
    }

    let engine = Arc::new(Mutex::new(RustMeshFrontierEngine::new()));
    let supervisor = Arc::new(Mutex::new(RealProcessSupervisor::new()));

    // Restore persisted counters & Lyapunov virtual queues across daemon restarts (v1.0.0)
    let state_snapshot_path = rt_dir.join("rustmesh_state_snapshot.json");
    restore_engine_state_snapshot(&engine, &state_snapshot_path);

    // A slow or absent model server must never delay a hardware sample.
    let initial_tel = sample_workstation_telemetry_with_cap(0, 85).await;
    {
        let hw_probe = tokio::task::spawn_blocking(|| {
            let (gpu_name, total_vram_mib) = rustmesh_hw::detect_best_local_accelerator();
            let perf = rustmesh_hw::synthesize_accelerator_tuning(
                &gpu_name,
                total_vram_mib,
                std::env::consts::OS,
            )
            .performance_estimate;
            (
                gpu_name,
                total_vram_mib,
                perf.fp16_tflops,
                perf.mem_bandwidth_gbps,
            )
        })
        .await
        .ok();
        if let Ok(mut eng) = engine.lock() {
            if let Some((gpu_name, total_vram_mib, fp16_tflops, mem_bw_gbps)) = hw_probe {
                eng.configure_host_hardware(&gpu_name, fp16_tflops, mem_bw_gbps, total_vram_mib);
            } else {
                eng.configure_host_hardware(
                    &initial_tel.gpu_device_name,
                    0.0,
                    0.0,
                    initial_tel.total_vram_mib,
                );
            }
        }
    }
    let patrol = Arc::new(Mutex::new(SystemOwnerPatrolEngine::new()));
    let (telemetry_tx, telemetry_rx) = watch::channel(initial_tel);
    {
        let poll_client = client.clone();
        let poll_upstream = upstream.clone();
        let catalogue_tx = telemetry_tx.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(2_000));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            while !catalogue_tx.is_closed() {
                interval.tick().await;
                let (warm, disk) =
                    discover_upstream_model_inventory(&poll_client, &poll_upstream).await;
                catalogue_tx.send_if_modified(move |snapshot| {
                    if snapshot.warm_residents == warm && snapshot.on_disk_models == disk {
                        return false;
                    }
                    snapshot.warm_residents = warm;
                    snapshot.on_disk_models = disk;
                    true
                });
            }
        });
        let poll_sup = Arc::clone(&supervisor);
        let poll_patrol = Arc::clone(&patrol);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(1_000));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                let own_vram_mib = {
                    let sup = Arc::clone(&poll_sup);
                    tokio::task::spawn_blocking(move || {
                        sup.lock()
                            .map(|s| s.active_local_estimated_vram_mib())
                            .unwrap_or(0)
                    })
                    .await
                    .unwrap_or(0)
                };
                let shield_pct = poll_patrol
                    .lock()
                    .map(|p| p.thresholds.hub_vram_shield_pct)
                    .unwrap_or(85);
                let mut fresh =
                    sample_workstation_telemetry_with_cap(own_vram_mib, shield_pct).await;
                // Merge the latest inventory under the same lock. A catalogue
                // update never changes the physical sample timestamp.
                telemetry_tx.send_modify(move |snapshot| {
                    fresh.warm_residents = std::mem::take(&mut snapshot.warm_residents);
                    fresh.on_disk_models = std::mem::take(&mut snapshot.on_disk_models);
                    *snapshot = fresh;
                });
            }
        });
    }

    let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(128);
    {
        let reg_ws = ws_notify.clone();
        mesh_hub.registry.set_change_notifier(Arc::new(move || {
            let _ = reg_ws.send(());
        }));
    }

    // Supervised outbound reverse-dial QUIC reconnect loop for persisted remote/cloud peers
    // (allows a NATted local Hub to keep persistent encrypted QUIC links to public GPU peers).
    {
        let out_hub = Arc::clone(&mesh_hub);
        let out_ws = ws_notify.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(10));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                let pending = out_hub.outbound_peers_needing_reconnect();
                if pending.is_empty() {
                    continue;
                }
                let mut any_changed = false;
                for spec in pending {
                    let resolved = match tokio::net::lookup_host(spec.peer_addr.as_str()).await {
                        Ok(addrs) => {
                            let all: Vec<SocketAddr> = addrs.collect();
                            all.iter()
                                .copied()
                                .find(|a| a.is_ipv4())
                                .or_else(|| all.first().copied())
                        }
                        Err(e) => {
                            out_hub.record_outbound_peer_error(
                                &spec.id,
                                format!("DNS resolution failed for '{}': {e}", spec.peer_addr),
                            );
                            any_changed = true;
                            continue;
                        }
                    };
                    let Some(sa) = resolved else {
                        out_hub.record_outbound_peer_error(
                            &spec.id,
                            format!("No socket addresses resolved for '{}'.", spec.peer_addr),
                        );
                        any_changed = true;
                        continue;
                    };
                    match out_hub
                        .connect_outbound_peer(sa, &spec.cert_pin_hex, Duration::from_secs(8))
                        .await
                    {
                        Ok(conn) => {
                            out_hub.record_outbound_peer_connected(&spec.id, conn);
                            any_changed = true;
                        }
                        Err(err) => {
                            out_hub.record_outbound_peer_error(&spec.id, err);
                            any_changed = true;
                        }
                    }
                }
                if any_changed {
                    let _ = out_ws.send(());
                }
            }
        });
    }

    // Background managed worker `/metrics` scraper (streams real-time prompt/decode tok/s over WebSockets).
    // Sleeps 1.5s *after* each scrape wave finishes so slow multi-node RPC prefill steps NEVER cause
    // back-to-back zero-delay `/metrics` timeout storms against `llama-server`'s task queue.
    {
        let scrape_client = client.clone();
        let scrape_sup = Arc::clone(&supervisor);
        let scrape_ws = ws_notify.clone();
        tokio::spawn(async move {
            let mut backoff_until: std::collections::HashMap<String, Instant> =
                std::collections::HashMap::new();
            loop {
                tokio::time::sleep(Duration::from_millis(1500)).await;
                let now = Instant::now();
                backoff_until.retain(|_, until| *until > now);
                // Never block a Tokio worker thread waiting on `supervisor` during worker spawns/kills;
                // a busy lock simply skips this scrape tick and retries cleanly on the next tick.
                let targets: Vec<_> = match scrape_sup.try_lock() {
                    Ok(s) => s
                        .active_worker_metrics_targets()
                        .into_iter()
                        .filter(|(id, _, _)| !backoff_until.contains_key(id))
                        .collect(),
                    Err(_) => continue,
                };
                if targets.is_empty() {
                    continue;
                }
                let samples = futures_util::stream::iter(targets)
                    .map(|target| {
                        process_supervisor::scrape_worker(&scrape_client, &scrape_sup, target)
                    })
                    .buffer_unordered(8);
                futures_util::pin_mut!(samples);
                // Signal once per scrape wave. A slow worker never holds back the
                // first successful sample. Busy RPC workers that time out back off for 12s
                // so `llama-server` is never spammed with `cancel task` lines mid-prefill.
                let mut notified = false;
                while let Some(outcome) = samples.next().await {
                    match outcome {
                        process_supervisor::ScrapeOutcome::Updated(..) => {
                            if !notified {
                                let _ = scrape_ws.send(());
                                notified = true;
                            }
                        }
                        process_supervisor::ScrapeOutcome::TimedOut(id) => {
                            backoff_until.insert(id, Instant::now() + Duration::from_secs(12));
                        }
                        process_supervisor::ScrapeOutcome::NoMetrics => {}
                    }
                }
            }
        });
    }

    // Background 30-second atomic non-blocking state snapshot persistence
    {
        let snap_engine = Arc::clone(&engine);
        let snap_path = state_snapshot_path.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(30));
            interval.tick().await;
            loop {
                interval.tick().await;
                let e = Arc::clone(&snap_engine);
                let p = snap_path.clone();
                let _ =
                    tokio::task::spawn_blocking(move || save_engine_state_snapshot(&e, &p)).await;
            }
        });
    }

    // Background 15-second autonomous idle VRAM reaper + expired lease TTL sweep
    {
        let reaper_engine = Arc::clone(&engine);
        let reaper_sup = Arc::clone(&supervisor);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(15));
            loop {
                interval.tick().await;
                let has_leases = {
                    let mut eng = reaper_engine.lock().unwrap_or_else(|p| p.into_inner());
                    let _ = eng.lease_arbiter.prune_expired_leases();
                    let active = !eng.lease_arbiter.active_leases().is_empty();
                    let _ = eng
                        .worker_supervisor
                        .retire_expired_idle_workers(current_epoch_s(), active);
                    active
                };
                let sup_bg = Arc::clone(&reaper_sup);
                let _ = tokio::task::spawn_blocking(move || {
                    let mut sup = sup_bg.lock().unwrap_or_else(|p| p.into_inner());
                    let _ = sup.retire_idle_workers(has_leases);
                })
                .await;
            }
        });
    }

    let patrol_ep_path = rt_dir.join("system_owner_episodes.json");
    if let Ok(raw) = std::fs::read_to_string(&patrol_ep_path) {
        if let Ok(mut restored) = serde_json::from_str::<SystemOwnerPatrolEngine>(&raw) {
            // Preserve user-customized thermal thresholds across restarts;
            // only populate unset zero fields with safe defaults.
            let defs = rustmesh_core::OperatorThresholds::default();
            if restored.thresholds.thermal_warn_c == 0 {
                restored.thresholds.thermal_warn_c = defs.thermal_warn_c;
            }
            if restored.thresholds.thermal_auto_yield_c == 0 {
                restored.thresholds.thermal_auto_yield_c = defs.thermal_auto_yield_c;
            }
            if restored.thresholds.thermal_resume_c == 0 {
                restored.thresholds.thermal_resume_c = defs.thermal_resume_c;
            }
            if restored.thresholds.thermal_critical_c == 0 {
                restored.thresholds.thermal_critical_c = defs.thermal_critical_c;
            }
            for n in &mut restored.notifications {
                if (n.category == "thermal_emergency"
                    || n.category == "specialist_advisor_escalation")
                    && n.status == "OPEN"
                {
                    n.status = "AUTO_RESOLVED".to_string();
                }
            }
            // Clear stale phantom beliefs from earlier test probes; next patrol repopulates live nodes only
            restored.beliefs.clear();
            // Deduplicate legacy repeated goal chains so timeline stays clean across restarts
            let mut dedup_chains = Vec::new();
            for c in restored.recent_goal_chains.drain(..) {
                dedup_chains.retain(|e: &rustmesh_core::GoalChainPlan| {
                    !(e.node_id == c.node_id && e.goal_name == c.goal_name)
                });
                dedup_chains.push(c);
            }
            restored.recent_goal_chains = dedup_chains;
            // Reset legacy phantom heal inflation caused by earlier 0-worker retire sweeps
            let real_heals = restored
                .episodes
                .iter()
                .filter(|e| e.reward_delta > 0.0 && !e.outcome.contains("Swept 0"))
                .count() as u64;
            if restored.total_autonomous_heals > real_heals + 20 {
                restored.total_autonomous_heals = real_heals;
            }
            if let Ok(mut p) = patrol.lock() {
                *p = restored;
            }
        }
    }

    let hub_pcie_power = Arc::new(
        tokio::task::spawn_blocking(HubPciePowerSnapshot::probe_once)
            .await
            .unwrap_or_default(),
    );

    let shutdown_sup = Arc::clone(&supervisor);
    let shutdown_hub = Arc::clone(&mesh_hub);
    let shutdown_engine = Arc::clone(&engine);
    let shutdown_patrol = Arc::clone(&patrol);
    let shutdown_patrol_path = patrol_ep_path.clone();
    let shutdown_snap = state_snapshot_path;
    let oob_config_path = oob_recovery::OobRecoveryStore::config_path(&rt_dir);
    let oob_store = Arc::new(Mutex::new(oob_recovery::OobRecoveryStore::load(
        &oob_config_path,
    )));
    // Seed Orbital Sentinel's known_peers from operator OOB profiles so previously registered
    // machines are NEVER forgotten across Hub restarts or clean state files - while preventing
    // duplicate ghost entries when an OOB profile is keyed by hostname alias instead
    // of the peer's QUIC ID (`rmnode-...`), and honoring a 45s post-boot startup grace window.
    if let (Ok(store), Ok(mut p)) = (oob_store.lock(), patrol.lock()) {
        let now_seed = now_epoch_s();
        p.configure_startup_grace(now_seed, 45);
        for prof in store.profiles.values() {
            let prof_ip = prof
                .host_ip
                .as_deref()
                .or(prof.tailscale_ip.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let already_tracked = p.known_peers.contains_key(&prof.node_id)
                || p.known_peers.values().any(|kp| {
                    kp.display_name.eq_ignore_ascii_case(&prof.node_id)
                        || prof_ip.is_some_and(|ip| {
                            kp.last_known_ip.as_deref().map(str::trim) == Some(ip)
                        })
                });
            if !already_tracked {
                p.known_peers.insert(
                    prof.node_id.clone(),
                    rustmesh_core::KnownPeerRecord {
                        node_id: prof.node_id.clone(),
                        display_name: prof.node_id.clone(),
                        os_family: prof
                            .os_family
                            .clone()
                            .unwrap_or_else(|| "unknown".to_string()),
                        connection_route: if prof.tailscale_ip.is_some() {
                            "tailscale_encrypted_wan".to_string()
                        } else {
                            "lan".to_string()
                        },
                        last_known_ip: prof.host_ip.clone().or_else(|| prof.tailscale_ip.clone()),
                        last_known_mac: prof.mac_address.clone(),
                        last_known_vram_mib: 0,
                        last_seen_epoch_s: now_seed,
                        dropped_out: false,
                        archived: false,
                    },
                );
            }
        }
    }
    preprobe_daemon_bind_conflict(bind_addr)?;
    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .map_err(|e| {
            let diag = format_macos_lsof_bind_diagnostics(bind_addr.port());
            format!("Failed binding HTTP listener on {bind_addr}: {e}{diag}")
        })?;
    let resolved_http_bind = listener.local_addr().unwrap_or(bind_addr);
    let state = DaemonState {
        engine,
        patrol: Arc::clone(&patrol),
        supervisor,
        mesh_hub: Arc::clone(&mesh_hub),
        telemetry_rx,
        ws_notify,
        hub_pcie_power,
        queue_waiters: Arc::new(Mutex::new(BTreeMap::new())),
        response_cache: Arc::new(Mutex::new(DeterministicResponseCache::default())),
        sticky_kv_slots: Arc::new(Mutex::new(StickyKvSlotTable::new(4))),
        yield_state: {
            let restored_yield = patrol
                .lock()
                .map(|p| (p.hub_yield_active, p.hub_auto_yielded_by_operator))
                .unwrap_or((false, false));
            Arc::new(Mutex::new(LocalGpuYieldState {
                enabled: restored_yield.0,
                reason: if restored_yield.0 {
                    if restored_yield.1 {
                        "restored_thermal_or_operator_auto_yield".to_string()
                    } else {
                        "restored_persisted_hub_gpu_yield".to_string()
                    }
                } else {
                    String::new()
                },
                enabled_at_utc: if restored_yield.0 {
                    Some(utc_now())
                } else {
                    None
                },
                drained_local_workers: 0,
            }))
        },
        workloads: Arc::new(Mutex::new(persistence::LiveWorkloadTracker::default())),
        pull_jobs: Arc::new(Mutex::new(BTreeMap::new())),
        model_sync: Arc::new(Mutex::new(v2_features::ClusterModelSyncState::default())),
        last_benchmark: Arc::new(Mutex::new(None)),
        oob_store,
        oob_config_path,
        patrol_run_lock: Arc::new(tokio::sync::Mutex::new(())),
        persist_lock: Arc::new(tokio::sync::Mutex::new(())),
        runtime_telemetry: {
            let _ = rustmesh_core::init_global_flight_recorder(
                rt_dir.join("telemetry").join("hub-flight-recorder.jsonl"),
                "hub",
            );
            rustmesh_core::record_flight_event(
                "runtime",
                "daemon_boot",
                "info",
                json!({
                    "version": env!("CARGO_PKG_VERSION"),
                    "http_bind": resolved_http_bind.to_string(),
                }),
            );
            let rt = runtime_telemetry::RuntimeTelemetry::new();
            runtime_telemetry::spawn_event_loop_lag_monitor(Arc::clone(&rt));
            // Pre-warm cached engine discovery, binary paths, and static PCIe slot link topology
            // off the HTTP hot path so even the very first T=0s control-plane call runs in <2ms.
            tokio::spawn(async {
                let _ = tokio::task::spawn_blocking(|| {
                    let _ = process_supervisor::resolve_freetoken_binary_path();
                    let _ = process_supervisor::resolve_magnitude_binary_path_cached();
                    let _ = rustmesh_hw::sample_local_pcie_link();
                    warm_local_host_mesh_capabilities();
                    warm_horizon_kv_accelerator();
                })
                .await;
                let _ = RealProcessSupervisor::discover_available_engines_async().await;
            });
            rt
        },
        engine_bootstrap: Arc::new(Mutex::new(EngineBootstrapStatus::default())),
        security: rbac_and_audit::EnterpriseSecurityManager::new(&rt_dir, api_key.clone()),
        alert_webhook: trace_and_webhooks::AlertWebhookSink::new(&rt_dir),
        http_client: client,
        configured_http_bind: resolved_http_bind.to_string(),
        upstream_openai_base: upstream,
        api_key,
        started_at: Instant::now(),
    };

    // Background 10-second persistent Black-Box Flight Recorder sampler (Hub hardware + per-peer QUIC links)
    {
        let tel_rx = state.telemetry_rx.clone();
        let hub_ref = Arc::clone(&state.mesh_hub);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(10));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                let tel = tel_rx.borrow().clone();
                rustmesh_core::record_flight_event(
                    "hardware",
                    "hub_sample",
                    if tel.wddm_spill_risk || tel.gpu_temp_c >= 80 { "warn" } else { "info" },
                    json!({
                        "gpu_model": tel.gpu_device_name,
                        "gpu_temp_c": tel.gpu_temp_c,
                        "gpu_power_w": tel.gpu_power_w,
                        "gpu_util_pct": tel.gpu_util_pct,
                        "free_vram_mib": tel.free_vram_mib,
                        "total_vram_mib": tel.total_vram_mib,
                        "external_vram_mib": tel.external_vram_mib,
                        "wddm_spill_risk": tel.wddm_spill_risk,
                    }),
                );
                for p in hub_ref.registry.list_peers() {
                    let has_real_tunnel_err = p.last_tunnel_error.as_deref().is_some_and(|e| {
                        !routes_diagnostics::is_intentional_rpc_reservation(Some(e))
                    });
                    let sev = if has_real_tunnel_err || p.stale || p.gpu_temp_c >= 80 {
                        "warn"
                    } else {
                        "info"
                    };
                    rustmesh_core::record_flight_event(
                        "quic_mesh",
                        "peer_sample",
                        sev,
                        json!({
                            "node_id": p.node.node_id,
                            "route": p.connection_route,
                            "rtt_ms": p.node.rtt_ms,
                            "quic_lost_packets": p.quic_lost_packets,
                            "quic_congestion_events": p.quic_congestion_events,
                            "heartbeat_age_s": p.heartbeat_age_s,
                            "stale": p.stale,
                            "tunnel_error": p.last_tunnel_error,
                            "gpu_temp_c": p.gpu_temp_c,
                            "gpu_power_w": p.gpu_power_w,
                            "gpu_util_pct": p.gpu_util_pct,
                            "usable_vram_mib": p.node.usable_vram_mib,
                        }),
                    );
                }
            }
        });
    }

    // Automatic First-Run Engine Bootstrap (Zero-Hunt Onboarding):
    // When a brand-new user launches RustMesh Hub with no `llama-server` or `ggml-rpc-server`
    // present, automatically download & SHA-256 verify the exact backend build for their GPU
    // (blocking CUDA 13 on Pascal sm_61) in the background without delaying Hub startup.
    {
        let auto_boot_enabled = !matches!(
            std::env::var("RUSTMESH_AUTO_BOOTSTRAP_ENGINE")
                .unwrap_or_else(|_| "1".into())
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "off" | "no"
        );
        if auto_boot_enabled {
            let boot_state = state.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(2)).await;
                let st = run_first_run_engine_bootstrap(&boot_state, false).await;
                if st.state != "already_installed" {
                    eprintln!(
                        "[rustmesh-daemon] engine bootstrap ({}): {}",
                        st.state, st.message
                    );
                }
            });
        }
    }

    // Proactive Threshold-Driven Autonomous Fleet Operator Loop (runs continuously without human triggers)
    {
        let patrol_state = state.clone();
        let persist_patrol = Arc::clone(&patrol);
        let persist_path = patrol_ep_path;
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(3)).await;
            let mut last_persisted_hash: Option<[u8; 32]> = None;
            loop {
                if patrol_state.patrol_run_lock.try_lock().is_ok() {
                    // Release immediately - execute_patrol_cycle_async acquires the canonical single-flight lock
                } else {
                    tokio::time::sleep(Duration::from_secs(3)).await;
                    continue;
                }
                let _ = execute_patrol_cycle_async(&patrol_state).await;
                v2_features::maybe_trigger_auto_sync_fit_models(&patrol_state).await;
                let _ = patrol_state.ws_notify.send(());
                let (patrol_clone, next_secs) = persist_patrol
                    .lock()
                    .map(|p| (Some(p.clone()), p.thresholds.patrol_interval_secs.clamp(5, 300)))
                    .unwrap_or((None, 15));
                if let Some(snapshot) = patrol_clone {
                    let _guard = patrol_state.persist_lock.lock().await;
                    let p_path = persist_path.clone();
                    let prev_hash = last_persisted_hash;
                    if let Ok(Some(new_hash)) = tokio::task::spawn_blocking(move || {
                        let txt = serde_json::to_string_pretty(&snapshot).ok()?;
                        let h = *blake3::hash(txt.as_bytes()).as_bytes();
                        if prev_hash == Some(h) {
                            return Some(h);
                        }
                        let tmp = p_path.with_extension(format!("json.{}.tmp", std::process::id()));
                        if std::fs::write(&tmp, txt).is_ok() {
                            let _ = std::fs::rename(&tmp, &p_path);
                            return Some(h);
                        }
                        None
                    })
                    .await
                    {
                        last_persisted_hash = Some(new_hash);
                    }
                }
                tokio::time::sleep(Duration::from_secs(next_secs)).await;
            }
        });
    }

    let app = build_router(state);
    write_workstation_discovery_manifests(
        resolved_http_bind,
        mesh_hub.local_addr,
        &mesh_hub.identity.node_id,
    );
    println!(
        "rustmesh-daemon listening on http://{resolved_http_bind} (QUIC mesh hub {} on {}, per-NIC sockets: {:?})",
        mesh_hub.identity.node_id,
        mesh_hub.local_addr,
        mesh_hub.bound_addrs()
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            wait_for_shutdown_signal().await;
            save_engine_state_snapshot(&shutdown_engine, &shutdown_snap);
            if let Ok(p) = shutdown_patrol.lock() {
                if let Ok(txt) = serde_json::to_string_pretty(&*p) {
                    let _ = std::fs::write(&shutdown_patrol_path, txt);
                }
            }
            shutdown_hub.close();
            let mut sup = shutdown_sup.lock().unwrap_or_else(|p| p.into_inner());
            sup.kill_all();
        })
        .await?;
    Ok(())
}

#[cfg(test)]
pub(crate) async fn tests_spawn_ws_server() -> (SocketAddr, reqwest::Client, Arc<MeshQuicHub>) {
    tests::spawn_test_daemon_opts("http://127.0.0.1:1/v1".to_string(), None).await
}

#[cfg(test)]
mod tests;
