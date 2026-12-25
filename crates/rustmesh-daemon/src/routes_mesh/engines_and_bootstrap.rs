//! Engine discovery, first-run bootstrap, Magnitude/high-concurrency supervision, and atomic upgrades.

use crate::*;

pub(crate) async fn engines_discovery_handler(State(st): State<DaemonState>) -> Json<Value> {
    let mut engines = RealProcessSupervisor::discover_available_engines_async().await;
    let config = st.patrol.lock().ok().map(|p| p.thresholds.freetoken.clone());
    if let Some(config) = config {
        if cfg!(windows) && config.wsl_bridge_enabled && config.wsl_distro.trim() != "Ubuntu" {
            let distro = config.wsl_distro.clone();
            let check_ft = config.experimental_enabled;
            let warpgrid_wsl_ready = tokio::task::spawn_blocking(move || {
                let wsl = process_supervisor::resolve_wsl_binary_path_cached();
                if check_ft {
                    let _ = process_supervisor::probe_wsl2_freetoken_cli_ready(
                        wsl.as_deref(),
                        &distro,
                    );
                }
                process_supervisor::probe_wsl2_cli_ready(wsl.as_deref(), &distro, "warpgrid")
            })
            .await
            .unwrap_or(false);
            if warpgrid_wsl_ready {
                if let Some(wg) = engines.get_mut("warpgrid").and_then(Value::as_object_mut) {
                    wg.insert("wsl2_cuda_bridge_ready".into(), json!(true));
                    wg.insert("available".into(), json!(true));
                }
            }
        }
        RealProcessSupervisor::describe_freetoken_route(&mut engines, &config);
    }
    Json(json!({
        "ok": true,
        "engines": engines,
        "checked_at_utc": utc_now(),
    }))
}

#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct EngineUpdatesQuery {
    pub(crate) offline: Option<String>,
    pub(crate) backend: Option<String>,
}

pub(crate) fn compute_adaptive_worker_ready_timeout_secs_for_bytes(
    total_bytes: u64,
    rpc_peer_count: usize,
    explicit: Option<u64>,
) -> u64 {
    if let Some(secs) = explicit {
        return secs.clamp(15, 1_800);
    }
    let file_gib = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    // 120s base covers cold CUDA JIT + SSD load; +6s/GiB + 60s/RPC peer covers 32B-120B splits.
    let dynamic = 120u64
        .saturating_add((file_gib * 6.0).ceil() as u64)
        .saturating_add((rpc_peer_count as u64).saturating_mul(60));
    dynamic.clamp(120, 1_800)
}

#[cfg(test)]
pub(crate) fn compute_adaptive_worker_ready_timeout_secs(
    model_path: &str,
    rpc_peer_count: usize,
    explicit: Option<u64>,
) -> u64 {
    if let Some(secs) = explicit {
        return secs.clamp(15, 1_800);
    }
    let total_bytes = {
        let gguf_total = rustmesh_core::total_gguf_model_bytes(std::path::Path::new(model_path));
        if gguf_total > 0 {
            gguf_total
        } else {
            std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0)
        }
    };
    compute_adaptive_worker_ready_timeout_secs_for_bytes(total_bytes, rpc_peer_count, explicit)
}

pub(super) fn resolve_writable_user_engine_dir() -> std::path::PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app.trim();
            if !trimmed.is_empty() {
                return std::path::PathBuf::from(trimmed).join("RustMesh").join("engine");
            }
        }
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let trimmed = profile.trim();
            if !trimmed.is_empty() {
                return std::path::PathBuf::from(trimmed)
                    .join("AppData")
                    .join("Local")
                    .join("RustMesh")
                    .join("engine");
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return std::path::PathBuf::from(trimmed)
                    .join("Library")
                    .join("Application Support")
                    .join("RustMesh")
                    .join("engine");
            }
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg_data) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg_data.trim();
            if !trimmed.is_empty() {
                return std::path::PathBuf::from(trimmed).join("rustmesh").join("engine");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return std::path::PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("rustmesh")
                    .join("engine");
            }
        }
    }
    crate::runtime_dir_path().join("engine")
}

pub(super) fn is_readonly_or_system_engine_dir(dir: &std::path::Path) -> bool {
    let norm = dir.to_string_lossy().replace('\\', "/");
    if norm == "/usr"
        || norm.starts_with("/usr/")
        || norm == "/bin"
        || norm.starts_with("/bin/")
        || norm == "/sbin"
        || norm.starts_with("/sbin/")
        || norm == "/opt/homebrew"
        || norm.starts_with("/opt/homebrew/")
        || norm.contains(".app/Contents/")
        || norm.ends_with(".app/Contents")
    {
        return true;
    }
    #[cfg(target_os = "windows")]
    {
        let low = norm.to_ascii_lowercase();
        for env_key in ["ProgramFiles", "ProgramFiles(x86)", "SystemRoot"] {
            if let Ok(sys_root) = std::env::var(env_key) {
                let pfx = sys_root.trim().replace('\\', "/").to_ascii_lowercase();
                if !pfx.is_empty() && (low == pfx || low.starts_with(&format!("{pfx}/"))) {
                    return true;
                }
            }
        }
    }
    let probe_base = if dir.is_dir() {
        Some(dir)
    } else {
        dir.parent().filter(|p| p.is_dir())
    };
    let Some(base) = probe_base else {
        return true;
    };
    let probe_file = base.join(format!(".rustmesh_write_probe_{}", std::process::id()));
    match std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&probe_file)
    {
        Ok(f) => {
            drop(f);
            let _ = std::fs::remove_file(&probe_file);
            false
        }
        Err(_) => true,
    }
}

pub(super) fn resolve_hub_engine_dir() -> std::path::PathBuf {
    if let Ok(explicit_dir) = std::env::var("RUSTMESH_ENGINE_DIR") {
        let trimmed = explicit_dir.trim();
        if !trimmed.is_empty() {
            return std::path::PathBuf::from(trimmed);
        }
    }
    if let Ok(explicit) = std::env::var("RUSTMESH_LLAMA_SERVER_BIN") {
        let p = std::path::PathBuf::from(explicit.trim());
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() && !is_readonly_or_system_engine_dir(parent) {
                return parent.to_path_buf();
            }
        }
    }
    if let Some(found) = crate::process_supervisor::resolve_binary_path("RUSTMESH_LLAMA_SERVER_BIN", "llama-server") {
        let p = std::path::PathBuf::from(found);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty()
                && parent.is_dir()
                && !is_readonly_or_system_engine_dir(parent)
            {
                return parent.to_path_buf();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if !is_readonly_or_system_engine_dir(dir) {
                let cuda_dir = dir.join("cuda");
                if cuda_dir.is_dir() && !is_readonly_or_system_engine_dir(&cuda_dir) {
                    return cuda_dir;
                }
                let eng_dir = dir.join("engine");
                if !is_readonly_or_system_engine_dir(&eng_dir) {
                    return eng_dir;
                }
            }
        }
    }
    resolve_writable_user_engine_dir()
}

pub(super) fn detect_hub_engine_backend(gpu_device_name: &str) -> String {
    rustmesh_core::infer_llama_backend_for_gpu(gpu_device_name, std::env::consts::OS).to_string()
}

/// Live state of first-run automatic `llama-server` / `ggml-rpc-server` Hub bootstrap.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct EngineBootstrapStatus {
    pub state: String,
    pub backend: String,
    pub target_dir: String,
    pub llama_server_available: bool,
    pub rpc_server_available: bool,
    pub target_tag: Option<String>,
    pub message: String,
    pub updated_at_utc: String,
}

impl Default for EngineBootstrapStatus {
    fn default() -> Self {
        Self {
            state: "idle".to_string(),
            backend: "auto".to_string(),
            target_dir: resolve_hub_engine_dir().display().to_string(),
            llama_server_available: false,
            rpc_server_available: false,
            target_tag: None,
            message: "Checking local inference engines...".to_string(),
            updated_at_utc: utc_now(),
        }
    }
}

/// Automatically ensures `llama-server` and `ggml-rpc-server` are present on first Hub launch
/// (SHA-256 verified, Pascal `sm_61` CUDA 13 blocked, non-blocking on failure/offline).
pub(crate) async fn run_first_run_engine_bootstrap(st: &DaemonState, force: bool) -> EngineBootstrapStatus {
    let engines = RealProcessSupervisor::discover_available_engines_async().await;
    let llama_ok = engines
        .get("llama_server")
        .and_then(|v| v.get("available"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let rpc_ok = engines
        .get("rpc_server")
        .and_then(|v| v.get("available"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let tel = st.telemetry_rx.borrow().clone();
    let backend = detect_hub_engine_backend(&tel.gpu_device_name);
    let target_dir = resolve_hub_engine_dir();

    if llama_ok && rpc_ok && !force {
        let status = EngineBootstrapStatus {
            state: "already_installed".to_string(),
            backend,
            target_dir: target_dir.display().to_string(),
            llama_server_available: true,
            rpc_server_available: true,
            target_tag: None,
            message: "llama-server and ggml-rpc-server are already installed and ready.".to_string(),
            updated_at_utc: utc_now(),
        };
        if let Ok(mut b) = st.engine_bootstrap.lock() {
            *b = status.clone();
        }
        return status;
    }

    let downloading = EngineBootstrapStatus {
        state: "bootstrapping".to_string(),
        backend: backend.clone(),
        target_dir: target_dir.display().to_string(),
        llama_server_available: llama_ok,
        rpc_server_available: rpc_ok,
        target_tag: None,
        message: format!(
            "First-run bootstrap downloading SHA-256 verified llama.cpp ({backend}) into {}...",
            target_dir.display()
        ),
        updated_at_utc: utc_now(),
    };
    if let Ok(mut b) = st.engine_bootstrap.lock() {
        *b = downloading;
    }
    let _ = st.ws_notify.send(());

    let include_cudart = backend.starts_with("cuda");
    let opts = rustmesh_core::EngineUpgradeOptions {
        target_dir: target_dir.clone(),
        requested_tag: None,
        backend: backend.clone(),
        include_cudart,
        dry_run: false,
        stage_only: false,
        os_family: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
    };
    let result = tokio::task::spawn_blocking(move || rustmesh_core::execute_atomic_engine_upgrade(&opts)).await;
    RealProcessSupervisor::invalidate_engine_discovery_cache();
    let after = RealProcessSupervisor::discover_available_engines_async().await;
    let llama_after = after
        .get("llama_server")
        .and_then(|v| v.get("available"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let rpc_after = after
        .get("rpc_server")
        .and_then(|v| v.get("available"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let final_status = match result {
        Ok(Ok(rep)) => {
            if let Some(ref dl_dir) = rep.downloads_dir {
                st.mesh_hub.registry.add_shard_dir(std::path::PathBuf::from(dl_dir));
            }
            EngineBootstrapStatus {
                state: "ready".to_string(),
                backend,
                target_dir: rep.target_dir,
                llama_server_available: llama_after || rep.ok,
                rpc_server_available: rpc_after || rep.rpc_server_present,
                target_tag: Some(rep.target_tag),
                message: rep.message,
                updated_at_utc: utc_now(),
            }
        }
        Ok(Err(e)) => {
            let (state, message) = if e.contains("libgomp.so.1") {
                (
                    "missing_system_lib_libgomp".to_string(),
                    format!("Automatic engine bootstrap downloaded llama-server, but Linux OpenMP runtime 'libgomp.so.1' is missing ({e}). Install it once (Ubuntu/Debian: 'sudo apt-get install -y libgomp1'; Rocky/RHEL/Fedora: 'sudo dnf install -y libgomp'; Arch: 'sudo pacman -S gcc-libs') and retry POST /v1/rustmesh/engines/bootstrap."),
                )
            } else if e.contains("GLIBCXX_") {
                (
                    "distro_libstdcxx_too_old_for_prebuilt".to_string(),
                    format!("Upstream prebuilt Linux llama-server requires a newer libstdc++ than this distro ships ({e}). On RHEL 9 / Rocky 9 / Alma 9, build llama.cpp locally with `cmake` (or run via a newer container/gcc-toolset) and place `llama-server` on PATH."),
                )
            } else if e.contains("GLIBC_") {
                (
                    "distro_glibc_too_old_for_prebuilt".to_string(),
                    format!("Upstream prebuilt Linux llama-server requires a newer glibc than this distro ships ({e}). On Ubuntu 22.04 / Debian 12 / Rocky 9, run in an Ubuntu 24.04+ environment or build llama.cpp locally with `cmake -DGGML_CUDA=ON` and set RUSTMESH_LLAMA_SERVER_BIN."),
                )
            } else {
                (
                    "offline_manual_required".to_string(),
                    format!("Automatic first-run engine bootstrap could not complete ({e}). Connect to the internet and retry POST /v1/rustmesh/engines/bootstrap or place llama-server on PATH."),
                )
            };
            EngineBootstrapStatus {
                state,
                backend,
                target_dir: target_dir.display().to_string(),
                llama_server_available: llama_after,
                rpc_server_available: rpc_after,
                target_tag: None,
                message,
                updated_at_utc: utc_now(),
            }
        }
        Err(e) => EngineBootstrapStatus {
            state: "error".to_string(),
            backend,
            target_dir: target_dir.display().to_string(),
            llama_server_available: llama_after,
            rpc_server_available: rpc_after,
            target_tag: None,
            message: format!("Bootstrap task failed: {e}"),
            updated_at_utc: utc_now(),
        },
    };
    if let Ok(mut b) = st.engine_bootstrap.lock() {
        *b = final_status.clone();
    }
    let _ = st.ws_notify.send(());
    final_status
}

pub(crate) async fn engines_bootstrap_status_handler(State(st): State<DaemonState>) -> Json<Value> {
    let status = st
        .engine_bootstrap
        .lock()
        .map(|b| b.clone())
        .unwrap_or_default();
    Json(json!({
        "ok": true,
        "auto_bootstrap_enabled": !matches!(
            std::env::var("RUSTMESH_AUTO_BOOTSTRAP_ENGINE").unwrap_or_else(|_| "1".into()).trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        "bootstrap": status,
    }))
}

pub(crate) async fn engines_bootstrap_trigger_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let force = payload.get("force").and_then(Value::as_bool).unwrap_or(false);
    let status = run_first_run_engine_bootstrap(&st, force).await;
    Json(json!({
        "ok": matches!(status.state.as_str(), "ready" | "already_installed"),
        "bootstrap": status,
    }))
}

/// Live Magnitude 3-tier MoE (`GPU VRAM + System RAM + read-only NVMe SSD`) status endpoint.
pub(crate) async fn magnitude_status_handler(State(st): State<DaemonState>) -> Json<Value> {
    let binary_path = process_supervisor::resolve_magnitude_binary_path_cached();
    let default_port: u16 = std::env::var("RUSTMESH_MAGNITUDE_PORT")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(10_100);
    let supervised_workers: Vec<process_supervisor::ManagedWorkerSummary> = st
        .supervisor
        .lock()
        .map(|mut s| {
            s.list_workers()
                .into_iter()
                .filter(|w| w.engine == RealEngineKind::Magnitude)
                .collect()
        })
        .unwrap_or_default();
    let probe_port = supervised_workers
        .first()
        .map(|w| w.port)
        .unwrap_or(default_port);
    let live_models = process_supervisor::probe_loopback_magnitude_server(&st.http_client, probe_port).await;
    let loopback_alive = live_models.is_some();
    let install_cmd = if cfg!(target_os = "windows") {
        "irm https://magnitude.dev/install.ps1 | iex"
    } else {
        "curl -fsSL https://magnitude.dev/install.sh | sh"
    };
    Json(json!({
        "ok": true,
        "engine": "magnitude",
        "license": "Apache-2.0",
        "installed": binary_path.is_some(),
        "binary_path": binary_path,
        "loopback_port": probe_port,
        "loopback_base_url": format!("http://127.0.0.1:{probe_port}/inference/v1"),
        "loopback_alive": loopback_alive,
        "loaded_models": live_models.unwrap_or_default(),
        "supervised_workers": supervised_workers,
        "install_command": install_cmd,
        "checked_at_utc": utc_now(),
    }))
}

/// Shared Hub GPU spawn guard enforced across all local-GPU worker launch endpoints
/// (`magnitude_serve_handler`, `high_concurrency_serve_handler`, `workers_spawn_handler`).
pub(super) fn check_hub_gpu_spawn_guard(
    st: &DaemonState,
    uses_local_gpu: bool,
) -> Result<CachedWorkstationTelemetry, (StatusCode, Json<Value>)> {
    let tel = st.telemetry_rx.borrow().clone();
    if !uses_local_gpu {
        return Ok(tel);
    }
    let hub_yielded = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
    if hub_yielded {
        return Err((
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "error": "HUB_GPU_YIELDED: Hub GPU is yielded to external training; disable Yield Local GPU or target a remote peer worker instead.",
            })),
        ));
    }
    let local_hub_id = st.mesh_hub.identity.node_id.clone();
    let now_s = now_epoch_s();
    let (op_thresh, hub_thermal_latched) = st
        .patrol
        .lock()
        .map(|mut p| {
            let th = p.thresholds.clone();
            let l1 = p.update_thermal_hysteresis_latch(
                &local_hub_id,
                tel.gpu_temp_c,
                th.thermal_auto_yield_c,
                th.thermal_resume_c,
                now_s,
            );
            let l2 = p.is_node_thermally_latched("hub-local");
            (th, l1 || l2)
        })
        .unwrap_or_else(|_| (rustmesh_core::OperatorThresholds::default(), false));
    if hub_thermal_latched
        || tel.gpu_temp_c >= op_thresh.thermal_auto_yield_c
        || tel.thermal_throttling
    {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "ok": false,
                "error": format!(
                    "THERMAL_COOLDOWN_BLOCK: Hub GPU at {}C (yield {}C, latched={}) must cool <= {}C before spawning local GPU workers.",
                    tel.gpu_temp_c, op_thresh.thermal_auto_yield_c, hub_thermal_latched, op_thresh.thermal_resume_c
                ),
                "hub_gpu_temp_c": tel.gpu_temp_c,
                "thermal_cooldown_latched": hub_thermal_latched,
                "thermal_resume_c": op_thresh.thermal_resume_c,
            })),
        ));
    }
    Ok(tel)
}

/// Starts a RustMesh-supervised `magnitude serve` loopback worker OR attaches an already-running
/// loopback Magnitude server (`127.0.0.1:10100/inference/v1`) into RustMesh's OpenAI/Anthropic
/// gateway behind thermal & co-tenant VRAM safety.
pub(crate) async fn magnitude_serve_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let worker_id = payload
        .get("worker_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("magnitude-3tier")
        .to_string();
    // Never force a hardcoded model name: let the user specify a model or dynamically adopt
    // whatever model Magnitude is actually serving on `/inference/v1/models`.
    let requested_model = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let port: u16 = payload
        .get("port")
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok())
        .unwrap_or_else(|| {
            std::env::var("RUSTMESH_MAGNITUDE_PORT")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(10_100)
        });
    let attach_existing = payload
        .get("attach_existing")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let estimated_vram_mib = payload
        .get("estimated_vram_mib")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    // 1. Check if Magnitude is already alive on loopback (attaching an already-running server is
    // read-only and does not allocate new GPU VRAM).
    process_supervisor::invalidate_loopback_port_probe_cache(port);
    if attach_existing {
        if super::high_concurrency_routes::is_self_daemon_loopback_port(&st.http_client, port).await {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "SELF_ATTACH_FORBIDDEN: cannot attach rustmesh-daemon's own HTTP port as a Magnitude upstream worker."
                })),
            );
        }
        if let Some(models) = process_supervisor::probe_loopback_magnitude_server(&st.http_client, port).await {
            let alias = if let Some(ref req_m) = requested_model {
                if models.iter().any(|m| m.eq_ignore_ascii_case(req_m)) {
                    req_m.clone()
                } else {
                    models.first().cloned().unwrap_or_else(|| req_m.clone())
                }
            } else {
                models
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "magnitude-3tier".to_string())
            };
            let attached = st.supervisor.lock().map_err(|_| "supervisor lock poisoned".to_string()).and_then(|mut s| {
                s.attach_external_magnitude_worker(&worker_id, port, &alias, estimated_vram_mib)
            });
            return match attached {
                Ok(summary) => {
                    let _ = st.ws_notify.send(());
                    (
                        StatusCode::OK,
                        Json(json!({
                            "ok": true,
                            "mode": "attached_loopback",
                            "worker": summary,
                            "loaded_models": models,
                            "prefetch_mode": "magnitude_builtin_predictive_expert_prefetch",
                            "draft_sidecar_policy": "Magnitude uses built-in predictive expert prefetch; external GGUF draft sidecars apply to FreeToken and llama-server.",
                            "verification": {
                                "verified": true,
                                "state": "verified",
                                "method": "loopback_magnitude_models_probe",
                                "port": port,
                                "verified_at_epoch_ms": now_epoch_ms(),
                            },
                            "message": format!("Attached live loopback Magnitude server on 127.0.0.1:{port}/inference/v1 serving '{alias}' behind RustMesh (built-in predictive expert prefetch)."),
                        })),
                    )
                }
                Err(e) => (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": e,
                        "verification": {
                            "verified": false,
                            "state": "failed_postcondition",
                            "method": "loopback_magnitude_models_probe",
                            "port": port,
                            "verified_at_epoch_ms": now_epoch_ms(),
                        },
                    })),
                ),
            };
        }
    }

    let tel = match check_hub_gpu_spawn_guard(&st, true) {
        Ok(t) => t,
        Err(resp) => return resp,
    };

    let Some(mag_bin) = process_supervisor::resolve_binary_path("RUSTMESH_MAGNITUDE_BIN", "magnitude") else {
        let install_cmd = if cfg!(target_os = "windows") {
            "irm https://magnitude.dev/install.ps1 | iex"
        } else {
            "curl -fsSL https://magnitude.dev/install.sh | sh"
        };
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": "MAGNITUDE_NOT_INSTALLED",
                "install_command": install_cmd,
                "message": format!("Magnitude binary not found on PATH or standard install dirs. Install Apache-2.0 Magnitude via `{install_cmd}`, then retry."),
            })),
        );
    };

    let model = requested_model
        .clone()
        .unwrap_or_else(|| "magnitude-3tier".to_string());

    // On Windows with Hyper-V/WSL2, TCP port 10100 can fall inside an OS-excluded port range
    // (WinSock WSAEACCES) even when no process listens on it. Verify bindability and fall back
    // to a free loopback port automatically so `magnitude serve` always succeeds on the first click.
    let spawn_port = if port >= 1024 && process_supervisor::is_loopback_port_available(port) {
        port
    } else {
        std::net::TcpListener::bind(("127.0.0.1", 0))
            .ok()
            .and_then(|l| l.local_addr().ok().map(|a| a.port()))
            .unwrap_or(10_188)
    };

    let caller_supplied_draft = payload
        .get("draft_model_path")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());

    let spawn_req = SpawnWorkerRequest {
        worker_id: worker_id.clone(),
        engine: "magnitude".to_string(),
        model: model.clone(),
        served_model_alias: Some(model.clone()),
        context_tokens: payload.get("context_tokens").and_then(Value::as_u64).map(|v| v as u32),
        parallel_slots: payload.get("parallel_slots").and_then(Value::as_u64).map(|v| v as u32),
        chunked_prefill_tokens: None,
        kv_cache_quant: None,
        n_gpu_layers: None,
        // Magnitude uses built-in predictive expert prefetch rather than external GGUF draft sidecars.
        draft_model_path: None,
        speculative_draft_max: None,
        spec_type: None,
        keep_warm: Some(true),
        rpc_peers: Vec::new(),
        device: None,
        tensor_split: None,
        estimated_vram_mib: Some(estimated_vram_mib),
        no_mmap: None,
        port: Some(spawn_port),
        wsl_distro: None,
        gpu_memory_fraction: None,
        wait_ready: Some(true),
        idle_ttl_secs: Some(0),
        ready_timeout_secs: Some(payload.get("ready_timeout_secs").and_then(Value::as_u64).unwrap_or(60)),
        expert_cache_mib: None,
        basinkv_hot_kv_mib: None,
        enable_basinkv: None,
        bf16_word_table: None,
        kv_grow: None,
        loop_steps: None,
        target_gpu_model: None,
        tensor_overrides: Vec::new(),
        auto_cpu_offload_ple: None,
        ..Default::default()
    };
    let ready_timeout = spawn_req.ready_timeout_secs.unwrap_or(60).clamp(5, 600);
    let sup_spawn = Arc::clone(&st.supervisor);
    let safe_vram_mib = tel.wddm_safe_allocatable_mib;
    let effective_est_vram_mib = if estimated_vram_mib > 0 {
        estimated_vram_mib
    } else {
        safe_vram_mib.saturating_sub(1_536)
    };
    let mut req_spawn = spawn_req.clone();
    req_spawn.estimated_vram_mib = Some(effective_est_vram_mib);
    let spawned = tokio::task::spawn_blocking(move || {
        RealProcessSupervisor::spawn_worker_lock_minimized(&sup_spawn, &req_spawn, safe_vram_mib)
    })
    .await
    .unwrap_or_else(|e| Err(format!("spawn_blocking join error: {e}")));
    let (mut summary, _, pending_guard) = match spawned {
        Ok(res) => res,
        Err(e) => {
            let status = if e.starts_with("VRAM_SAFETY_BLOCK") {
                StatusCode::INSUFFICIENT_STORAGE
            } else {
                StatusCode::BAD_REQUEST
            };
            return (
                status,
                Json(json!({ "ok": false, "error": e })),
            );
        }
    };
    let ready_res = pending_guard.wait(&st.http_client, ready_timeout)
    .await;
    if let Err(e) = ready_res {
        drop(pending_guard);
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "ok": false,
                "error": e,
                "verification": {
                    "verified": false,
                    "state": "failed_postcondition",
                    "method": "loopback_http_health_and_process_alive",
                    "port": summary.port,
                    "verified_at_epoch_ms": now_epoch_ms(),
                },
            })),
        );
    }
    // Auto-index the target GGUF parent folder into Magnitude v0.3.41+ when the user selects a local
    // `.gguf` file or folder in Studio so 1-click Magnitude launches discover local models immediately.
    if let Some(ref req_m) = requested_model {
        let req_path = std::path::Path::new(req_m.trim());
        let folder_opt = if req_path.is_dir() {
            Some(req_path.to_path_buf())
        } else {
            req_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
                .map(std::path::Path::to_path_buf)
        };
        if let Some(folder) = folder_opt {
            crate::v2_features::register_and_persist_model_dir(&st, folder.clone());
            let mag_bin_clone = mag_bin.clone();
            let port_s = summary.port.to_string();
            let _ = tokio::task::spawn_blocking(move || {
                let mut cmd = std::process::Command::new(&mag_bin_clone);
                cmd.args(["models", "folders", "add"])
                    .arg(&folder)
                    .env("MAGNITUDE_HOST", "127.0.0.1")
                    .env("MAGNITUDE_PORT", &port_s)
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null());
                #[cfg(target_os = "windows")]
                {
                    use std::os::windows::process::CommandExt;
                    cmd.creation_flags(0x0800_0000);
                }
                let _ = cmd.status();
            })
            .await;
            tokio::time::sleep(std::time::Duration::from_millis(1_200)).await;
        }
    }
    let (loaded, chosen_alias) = process_supervisor::select_best_magnitude_model_id(
        &st.http_client,
        summary.port,
        requested_model.as_deref(),
    )
    .await;
    if !pending_guard.mark_ready_and_disarm(chosen_alias.as_deref()) {
        return (
            StatusCode::CONFLICT,
            Json(json!({"ok": false, "error": "Worker exited or was replaced during startup."})),
        );
    }
    if let Some(real_alias) = chosen_alias {
        summary.served_model_alias = real_alias;
    }
    summary.ready = true;
    let _ = st.ws_notify.send(());
    let draft_note = if caller_supplied_draft {
        " (Note: Magnitude uses built-in predictive expert prefetch; external GGUF draft sidecars apply to FreeToken and llama-server.)"
    } else {
        ""
    };
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "mode": "supervised_child",
            "worker": summary,
            "loaded_models": loaded,
            "prefetch_mode": "magnitude_builtin_predictive_expert_prefetch",
            "draft_sidecar_policy": "Magnitude uses built-in predictive expert prefetch; external GGUF draft sidecars apply to FreeToken and llama-server.",
            "verification": {
                "verified": true,
                "state": "verified",
                "method": "loopback_http_health_and_process_alive",
                "port": summary.port,
                "verified_at_epoch_ms": now_epoch_ms(),
            },
            "message": format!("Started RustMesh-supervised Magnitude 3-tier MoE worker on 127.0.0.1:{}/inference/v1.{draft_note}", summary.port),
        })),
    )
}

pub(crate) async fn magnitude_stop_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let explicit_id = payload
        .get("worker_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let stopped_list = st
        .supervisor
        .lock()
        .map_err(|_| "supervisor lock poisoned".to_string())
        .and_then(|mut s| {
            let out = if let Some(ref wid) = explicit_id {
                if let Ok(sum) = s.stop_worker(wid) {
                    vec![sum]
                } else if wid != "magnitude-3tier" {
                    return Err(format!("No active Magnitude worker matching '{wid}'."));
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let out = if !out.is_empty() {
                out
            } else {
                let matching_ids: Vec<String> = s
                    .list_workers()
                    .into_iter()
                    .filter(|w| {
                        w.engine == process_supervisor::RealEngineKind::Magnitude
                            || w.worker_id == "magnitude-3tier"
                            || w.worker_id.starts_with("gui-mag")
                            || w.worker_id.starts_with("magnitude")
                    })
                    .map(|w| w.worker_id)
                    .collect();
                if matching_ids.is_empty() {
                    return Err("No active Magnitude 3-tier MoE workers are currently running.".to_string());
                }
                let mut acc = Vec::new();
                for id in matching_ids {
                    if let Ok(sum) = s.stop_worker(&id) {
                        acc.push(sum);
                    }
                }
                acc
            };
            let stopped_ids: std::collections::BTreeSet<String> =
                out.iter().map(|w| w.worker_id.clone()).collect();
            let still_present = s
                .list_workers()
                .into_iter()
                .any(|w| stopped_ids.contains(&w.worker_id) && w.alive);
            Ok((out, still_present))
        });
    match stopped_list {
        Ok((workers, still_present)) => {
            let _ = st.ws_notify.send(());
            let ids: Vec<String> = workers.iter().map(|w| w.worker_id.clone()).collect();
            let ids_joined = ids.join(", ");
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "stopped": ids,
                    "stopped_count": workers.len(),
                    "worker": workers.first(),
                    "workers": workers,
                    "verification": {
                        "verified": !still_present,
                        "state": if !still_present { "verified" } else { "failed_postcondition" },
                        "method": "supervisor_process_reaped_and_unregistered",
                        "verified_at_epoch_ms": now_epoch_ms(),
                    },
                    "message": format!("Stopped Magnitude 3-tier MoE worker(s) [{ids_joined}] cleanly."),
                })),
            )
        }
        Err(e) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": e,
                "verification": {
                    "verified": false,
                    "state": "failed_postcondition",
                    "method": "supervisor_process_reaped_and_unregistered",
                    "verified_at_epoch_ms": now_epoch_ms(),
                },
            })),
        ),
    }
}

