use crate::*;
use super::engines_and_bootstrap::{detect_hub_engine_backend, resolve_hub_engine_dir, EngineUpdatesQuery};

static ENGINE_UPGRADE_IN_FLIGHT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

struct EngineUpgradeInFlightGuard;
impl EngineUpgradeInFlightGuard {
    fn try_acquire() -> Option<Self> {
        ENGINE_UPGRADE_IN_FLIGHT
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            )
            .ok()
            .map(|_| Self)
    }
}
impl Drop for EngineUpgradeInFlightGuard {
    fn drop(&mut self) {
        ENGINE_UPGRADE_IN_FLIGHT.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Canonicalizes `path` even when leaf subdirectories do not yet exist by canonicalizing the
/// nearest existing ancestor and re-appending trailing normal components. Resolves Unix parent
/// symlinks cleanly AND keeps Windows `\\?\` verbatim prefixes consistent on both sides.
pub(crate) fn canonicalize_with_nearest_ancestor(
    path: &std::path::Path,
) -> Result<std::path::PathBuf, String> {
    if let Ok(c) = std::fs::canonicalize(path) {
        return Ok(c);
    }
    let mut missing_tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = path.to_path_buf();
    loop {
        if cursor.exists() {
            let mut canon = std::fs::canonicalize(&cursor)
                .map_err(|e| format!("Failed canonicalizing ancestor '{}': {e}", cursor.display()))?;
            for seg in missing_tail.into_iter().rev() {
                canon.push(seg);
            }
            return Ok(canon);
        }
        let Some(fname) = cursor.file_name().map(std::ffi::OsStr::to_os_string) else {
            return Err(format!(
                "No existing ancestor found for path '{}'",
                path.display()
            ));
        };
        missing_tail.push(fname);
        if !cursor.pop() {
            return Err(format!(
                "No existing ancestor found for path '{}'",
                path.display()
            ));
        }
    }
}

/// Resolves whether Hub should cache and relay companion `cudart-llama-*` runtime archives
/// for a target backend across ALL OSes (Linux and Windows CUDA peers alike), honoring any
/// explicit `include_cudart` override while never requesting cudart for non-CUDA backends.
pub(crate) fn should_cache_relay_cudart(
    explicit_include_cudart: Option<bool>,
    backend: &str,
) -> bool {
    let is_cuda = backend.trim().to_ascii_lowercase().starts_with("cuda");
    explicit_include_cudart.unwrap_or(is_cuda) && is_cuda
}

/// Parses a peer's actual reported `llama.cpp` build number from `SafeAdminResult::after_state`
/// (e.g. `"b13500 (upgraded)"` or `"version: 1.1.1-dev (build 13500)"`) rather than assuming Hub build.
pub(crate) fn parse_peer_reported_build(after_state: &str) -> Option<u64> {
    if let Some(b) = rustmesh_core::parse_llama_cpp_build_number(after_state) {
        if b > 0 {
            return Some(b);
        }
    }
    for tok in after_state.split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | ',' | ';')) {
        if let Some(b) = rustmesh_core::parse_llama_cpp_build_number(tok) {
            if b > 0 {
                return Some(b);
            }
        }
    }
    None
}

/// Immediately scrapes Prometheus `/metrics` (`vLLM`, `SGLang`, `mistral.rs`, `llama.cpp`) across
/// all ready managed/attached workers and updates live KV-cache & queue-depth routing state.
pub(crate) async fn workers_metrics_refresh_handler(State(st): State<DaemonState>) -> Json<Value> {
    let targets = st
        .supervisor
        .lock()
        .map(|s| s.active_worker_metrics_targets())
        .unwrap_or_default();
    let mut updated = Vec::new();
    let samples = futures_util::stream::iter(targets)
        .map(|target| process_supervisor::scrape_worker(&st.http_client, &st.supervisor, target))
        .buffer_unordered(8);
    futures_util::pin_mut!(samples);
    while let Some(sample) = samples.next().await {
        if let process_supervisor::ScrapeOutcome::Updated(wid, port, snap) = sample {
            updated.push(json!({ "worker_id": wid, "port": port, "metrics": snap }));
            let _ = st.ws_notify.send(());
        }
    }
    Json(json!({
        "ok": true,
        "scraped_workers": updated.len(),
        "updates": updated,
        "refreshed_at_utc": utc_now(),
    }))
}

pub(crate) async fn engines_updates_handler(
    State(st): State<DaemonState>,
    Query(q): Query<EngineUpdatesQuery>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let offline = q
        .offline
        .as_deref()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let backend = q
        .backend
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .map(str::to_string)
        .unwrap_or_else(|| detect_hub_engine_backend(&tel.gpu_device_name));
    let target_dir = resolve_hub_engine_dir();
    let exe_name = if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let live_bin = target_dir.join(exe_name);
    let hub_ver = if live_bin.is_file() {
        let probe_path = live_bin.clone();
        tokio::task::spawn_blocking(move || rustmesh_core::probe_llama_binary_version(&probe_path))
            .await
            .ok()
    } else {
        None
    };
    let hub_build = hub_ver.as_ref().and_then(|v| v.build_number);
    let target_dir_staged = target_dir.clone();
    let staged_engine = tokio::task::spawn_blocking(move || {
        rustmesh_core::inspect_staged_engine_build(
            &target_dir_staged,
            std::env::consts::OS,
            hub_build,
        )
    })
    .await
    .ok()
    .flatten();
    let staged_build = staged_engine.as_ref().map(|s| s.build_number);
    let staged_tag = staged_engine.as_ref().map(|s| s.tag_name.clone());

    // Inspect local GGUFs against installed build + automatic PLE offload recommendations
    let st_models = st.clone();
    let model_compat = tokio::task::spawn_blocking(move || {
        v2_features::discover_local_gguf_files(&st_models)
            .iter()
            .take(24)
            .map(|(name, path, _)| {
                rustmesh_core::assess_model_engine_compatibility(name, Some(path.as_path()), hub_build)
            })
            .collect::<Vec<_>>()
    })
    .await
    .unwrap_or_default();
    let incompatible_models: Vec<String> = model_compat
        .iter()
        .filter(|c| c.needs_upgrade)
        .map(|c| format!("{} (needs >= b{})", c.model_hint, c.min_required_build))
        .collect();

    let (latest_plan, upstream_error) = if offline {
        (None, None)
    } else {
        let bk_clone = backend.clone();
        match tokio::task::spawn_blocking(move || {
            let rel = rustmesh_core::fetch_llama_cpp_releases_json()?;
            rustmesh_core::select_llama_cpp_release_assets(
                &rel,
                None,
                std::env::consts::OS,
                std::env::consts::ARCH,
                &bk_clone,
                false,
            )
        })
        .await
        {
            Ok(Ok(plan)) => (Some(plan), None),
            Ok(Err(e)) => (None, Some(e)),
            Err(e) => (None, Some(format!("task join error: {e}"))),
        }
    };

    let latest_build = latest_plan.as_ref().map(|p| p.build_number);
    let upgrade_available = match (hub_build, latest_build) {
        (Some(cur), Some(lat)) => lat > cur,
        (None, Some(_)) => true,
        _ => false,
    };

    let peers = st.mesh_hub.registry.list_peers();
    let peer_build_tuples: Vec<(String, String, Option<u64>)> = peers
        .iter()
        .map(|p| (p.node.node_id.clone(), p.node.hostname.clone(), p.llama_cpp_build))
        .collect();
    let fleet_skew = rustmesh_core::assess_fleet_engine_skew(hub_build, &peer_build_tuples);
    let peer_builds_json: Vec<Value> = peers
        .iter()
        .map(|p| {
            json!({
                "node_id": p.node.node_id,
                "hostname": p.node.hostname,
                "os_family": p.node.os_family,
                "llama_cpp_build": p.llama_cpp_build,
            })
        })
        .collect();
    let active_workers = st
        .supervisor
        .lock()
        .map(|mut s| s.list_workers().len())
        .unwrap_or(0);
    let active_leases = st
        .engine
        .lock()
        .map(|mut e| {
            let _ = e.lease_arbiter.prune_expired_leases();
            e.lease_arbiter.active_leases().len()
        })
        .unwrap_or(0);
    let active_requests = st
        .workloads
        .lock()
        .map(|w| w.in_flight.len())
        .unwrap_or(0);
    let gpu_busy = active_workers > 0
        || active_leases > 0
        || active_requests > 0
        || (tel.external_vram_mib > 4_096 && tel.gpu_util_pct >= 25);

    Json(json!({
        "ok": true,
        "hub_engine_dir": target_dir.display().to_string(),
        "hub_backend": backend,
        "hub_version": hub_ver,
        "hub_build": hub_build,
        "staged_engine": staged_engine,
        "staged_build": staged_build,
        "staged_tag": staged_tag,
        "latest_release": latest_plan,
        "latest_build": latest_build,
        "upgrade_available": upgrade_available,
        "upstream_error": upstream_error,
        "gpu_busy_recommend_stage_only": gpu_busy,
        "connected_peer_count": peers.len(),
        "fleet_skew": fleet_skew,
        "peer_builds": peer_builds_json,
        "incompatible_model_count": incompatible_models.len(),
        "incompatible_models": incompatible_models,
        "model_compatibility": model_compat,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn engines_upgrade_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let Some(_upgrade_guard) = EngineUpgradeInFlightGuard::try_acquire() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "error": "ENGINE_UPGRADE_IN_FLIGHT: Another inference engine upgrade is already in progress. Wait for it to finish before starting another.",
            })),
        );
    };
    let tel = st.telemetry_rx.borrow().clone();
    let dry_run = payload.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
    let stage_only = payload.get("stage_only").and_then(Value::as_bool).unwrap_or(false);
    let include_peers = payload.get("include_peers").and_then(Value::as_bool).unwrap_or(true);
    let explicit_include_cudart = payload.get("include_cudart").and_then(Value::as_bool);
    let include_cudart = explicit_include_cudart.unwrap_or(false);
    let requested_tag = payload
        .get("tag")
        .or_else(|| payload.get("version"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let backend = payload
        .get("backend")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .map(str::to_string)
        .unwrap_or_else(|| detect_hub_engine_backend(&tel.gpu_device_name));
    let default_engine_dir = resolve_hub_engine_dir();
    let target_dir = if let Some(custom) = payload
        .get("target_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let cand = std::path::PathBuf::from(custom);
        if cand.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "INVALID_ENGINE_TARGET_DIR: parent '..' path traversal is forbidden."
                })),
            );
        }
        let allowed_parent = default_engine_dir
            .parent()
            .map(std::path::Path::to_path_buf)
            .unwrap_or_else(|| default_engine_dir.clone());
        let canon_allowed = match canonicalize_with_nearest_ancestor(&allowed_parent) {
            Ok(p) => p,
            Err(e) => {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({
                        "ok": false,
                        "error": format!("FORBIDDEN_ENGINE_TARGET_DIR: failed resolving allowed engine root: {e}")
                    })),
                );
            }
        };
        let canon_cand = match canonicalize_with_nearest_ancestor(&cand) {
            Ok(p) => p,
            Err(e) => {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({
                        "ok": false,
                        "error": format!("FORBIDDEN_ENGINE_TARGET_DIR: failed resolving target_dir: {e}")
                    })),
                );
            }
        };
        if !canon_cand.starts_with(&canon_allowed) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "ok": false,
                    "error": format!(
                        "FORBIDDEN_ENGINE_TARGET_DIR: engine upgrades are confined under '{}'.",
                        canon_allowed.display()
                    )
                })),
            );
        }
        cand
    } else {
        default_engine_dir
    };

    // Safety guard: never disrupt active GPU workers, in-flight requests, or active ML training unless dry_run or stage_only!
    if !dry_run && !stage_only {
        let active_workers = st
            .supervisor
            .lock()
            .map(|mut s| s.list_workers().len())
            .unwrap_or(0);
        let active_leases = st
            .engine
            .lock()
            .map(|mut e| {
                let _ = e.lease_arbiter.prune_expired_leases();
                e.lease_arbiter.active_leases().len()
            })
            .unwrap_or(0);
        let active_requests = st
            .workloads
            .lock()
            .map(|w| w.in_flight.len())
            .unwrap_or(0);
        if active_workers > 0
            || active_leases > 0
            || active_requests > 0
            || (tel.external_vram_mib > 4_096 && tel.gpu_util_pct >= 25)
        {
            return (
                StatusCode::CONFLICT,
                Json(json!({
                    "ok": false,
                    "error": "GPU_BUSY_SAFETY_GUARD: Active workers, in-flight inference requests, GPU lease, or external training detected. Retry when GPU is idle, or pass stage_only=true to download and verify in staging without touching live binaries.",
                    "active_workers": active_workers,
                    "active_leases": active_leases,
                    "active_requests": active_requests,
                    "external_vram_mib": tel.external_vram_mib,
                    "gpu_util_pct": tel.gpu_util_pct,
                })),
            );
        }
    }

    let opts = rustmesh_core::EngineUpgradeOptions {
        target_dir,
        requested_tag: requested_tag.clone(),
        backend: backend.clone(),
        include_cudart,
        dry_run,
        stage_only,
        os_family: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
    };
    let hub_res = tokio::task::spawn_blocking(move || rustmesh_core::execute_atomic_engine_upgrade(&opts)).await;
    let mut hub_report = match hub_res {
        Ok(Ok(rep)) => rep,
        Ok(Err(e)) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "ok": false, "error": e, "checked_at_utc": utc_now() })),
            );
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": format!("Upgrade worker panicked: {e}") })),
            );
        }
    };

    let mut peer_results = Vec::new();
    if include_peers && !dry_run && hub_report.ok {
        let relay_dir = std::path::PathBuf::from(&hub_report.target_dir);
        let hub_relay_cudart = should_cache_relay_cudart(explicit_include_cudart, &backend);
        // If Hub was already on the latest build (`already_current`), ensure verified archives
        // are cached locally so air-gapped / Direct-Ethernet peers can pull over QUIC BBR!
        if hub_report.downloads_dir.is_none() || hub_report.downloaded_archives.is_empty() {
            let tdir_c = relay_dir.clone();
            let tag_c = hub_report.target_tag.clone();
            let bk_c = backend.clone();
            if let Ok(Ok((dl_dir, names, shas))) = tokio::task::spawn_blocking(move || {
                rustmesh_core::ensure_hub_engine_archives_cached(
                    &tdir_c,
                    &tag_c,
                    std::env::consts::OS,
                    std::env::consts::ARCH,
                    &bk_c,
                    hub_relay_cudart,
                )
            })
            .await
            {
                hub_report.downloads_dir = Some(dl_dir.display().to_string());
                hub_report.downloaded_archives = names;
                hub_report.verified_sha256s = shas;
            }
        }
        if let Some(ref dl_dir) = hub_report.downloads_dir {
            st.mesh_hub.registry.add_shard_dir(std::path::PathBuf::from(dl_dir));
        }

        type PlatformTupleKey = (String, String, String);
        type ArchiveNameAndShaPair = (Vec<String>, Vec<String>);
        let peers = st.mesh_hub.registry.list_peers();
        let mut platform_archives: std::collections::BTreeMap<
            PlatformTupleKey,
            ArchiveNameAndShaPair,
        > = std::collections::BTreeMap::new();
        if !hub_report.downloaded_archives.is_empty() {
            platform_archives.insert(
                (
                    std::env::consts::OS.to_ascii_lowercase(),
                    std::env::consts::ARCH.to_ascii_lowercase(),
                    backend.to_ascii_lowercase(),
                ),
                (
                    hub_report.downloaded_archives.clone(),
                    hub_report.verified_sha256s.clone(),
                ),
            );
        }

        // Pre-cache matching SHA-256 release archives in `relay_dir` for EVERY distinct enrolled
        // peer `(os_family, arch, peer_backend)` tuple (including peers with `last_tunnel_error`,
        // which are often the exact peers needing a fixed `ggml-rpc-server`!) so heterogeneous
        // fleets can pull their exact platform archives directly from Hub over encrypted QUIC.
        let mut distinct_peer_tuples: std::collections::BTreeSet<(String, String, String)> =
            std::collections::BTreeSet::new();
        for peer in &peers {
            let os_norm = peer.node.os_family.trim().to_ascii_lowercase();
            let arch_norm = peer.node.arch.trim().to_ascii_lowercase();
            let peer_backend =
                rustmesh_core::infer_llama_backend_for_gpu(&peer.node.gpu_model, &os_norm)
                    .to_ascii_lowercase();
            let tuple = (os_norm.clone(), arch_norm, peer_backend.clone());
            let wants_cudart = should_cache_relay_cudart(explicit_include_cudart, &peer_backend);
            let needs_cache = match platform_archives.get(&tuple) {
                None => true,
                Some((names, _)) if wants_cudart => !names
                    .iter()
                    .any(|n| n.to_ascii_lowercase().starts_with("cudart-llama")),
                Some(_) => false,
            };
            if needs_cache {
                distinct_peer_tuples.insert(tuple);
            }
        }
        for (p_os, p_arch, p_bk) in distinct_peer_tuples {
            let rdir_c = relay_dir.clone();
            let tag_c = hub_report.target_tag.clone();
            let os_c = p_os.clone();
            let arch_c = p_arch.clone();
            let bk_c = p_bk.clone();
            let peer_cudart = should_cache_relay_cudart(explicit_include_cudart, &bk_c);
            if let Ok(Ok((dl_dir, names, shas))) = tokio::task::spawn_blocking(move || {
                rustmesh_core::ensure_hub_engine_archives_cached(
                    &rdir_c,
                    &tag_c,
                    &os_c,
                    &arch_c,
                    &bk_c,
                    peer_cudart,
                )
            })
            .await
            {
                st.mesh_hub.registry.add_shard_dir(dl_dir);
                platform_archives.insert((p_os, p_arch, p_bk), (names, shas));
            }
        }

        RealProcessSupervisor::invalidate_engine_discovery_cache();
        let pin_tag = Some(hub_report.target_tag.clone());
        for peer in peers {
            let os_norm = peer.node.os_family.trim().to_ascii_lowercase();
            let arch_norm = peer.node.arch.trim().to_ascii_lowercase();
            let peer_backend =
                rustmesh_core::infer_llama_backend_for_gpu(&peer.node.gpu_model, &os_norm)
                    .to_ascii_lowercase();
            let (hub_archive_names, expected_sha256s) = platform_archives
                .get(&(os_norm, arch_norm, peer_backend))
                .cloned()
                .unwrap_or_default();
            let act = SafeAdminAction::UpgradeInferenceEngine {
                tag: pin_tag.clone(),
                backend: None,
                stage_only,
                hub_archive_names,
                expected_sha256s,
            };
            match st.mesh_hub.registry.execute_peer_safe_admin(&peer.node.node_id, act).await {
                Ok((peer_ok, act_name, peer_msg, before_st, after_st)) => {
                    if peer_ok && !stage_only {
                        if let Some(reported_build) = parse_peer_reported_build(&after_st) {
                            st.mesh_hub.registry.update_peer_llama_build(
                                &peer.node.node_id,
                                Some(reported_build),
                            );
                        }
                    }
                    peer_results.push(json!({
                        "node_id": peer.node.node_id,
                        "hostname": peer.node.hostname,
                        "ok": peer_ok,
                        "action": act_name,
                        "message": peer_msg,
                        "before_state": before_st,
                        "after_state": after_st,
                    }));
                }
                Err(e) => peer_results.push(json!({
                    "node_id": peer.node.node_id,
                    "hostname": peer.node.hostname,
                    "ok": false,
                    "error": e,
                })),
            }
        }
    }

    let peer_total = peer_results.len();
    let peer_ok_cnt = peer_results
        .iter()
        .filter(|r| r.get("ok").and_then(Value::as_bool).unwrap_or(false))
        .count();
    let peer_failures: Vec<String> = peer_results
        .iter()
        .filter(|r| !r.get("ok").and_then(Value::as_bool).unwrap_or(false))
        .map(|r| {
            let nid = r.get("node_id").and_then(Value::as_str).unwrap_or("peer");
            let err = r
                .get("message")
                .or_else(|| r.get("error"))
                .and_then(Value::as_str)
                .unwrap_or("failed");
            format!("{nid}: {err}")
        })
        .collect();
    let overall_ok = hub_report.ok && peer_failures.is_empty();
    let summary_msg = if peer_total == 0 {
        hub_report.message.clone()
    } else if peer_failures.is_empty() {
        format!(
            "{} Peers synced: {peer_ok_cnt}/{peer_total} on b{}.",
            hub_report.message, hub_report.target_build
        )
    } else {
        format!(
            "{} Peer sync issues ({peer_ok_cnt}/{peer_total} ok): {}",
            hub_report.message,
            peer_failures.join("; ")
        )
    };

    crate::ws_stream::invalidate_ws_slow_section_cache(&st.mesh_hub.identity.node_id);
    let _ = st.ws_notify.send(());
    (
        StatusCode::OK,
        Json(json!({
            "ok": overall_ok,
            "message": summary_msg,
            "hub": hub_report,
            "peer_results": peer_results,
            "checked_at_utc": utc_now(),
        })),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_target_dir_confinement_handles_nonexistent_child_and_parses_peer_builds() {
        let base = std::env::temp_dir().join(format!(
            "rm_eng_confine_test_{}",
            crate::Uuid::new_v4().simple()
        ));
        let allowed = base.join("allowed_root");
        std::fs::create_dir_all(&allowed).unwrap();
        let nonexistent_child = allowed.join("engine").join("cuda-new");
        let canon_allowed = canonicalize_with_nearest_ancestor(&allowed).unwrap();
        let canon_child = canonicalize_with_nearest_ancestor(&nonexistent_child).unwrap();
        assert!(
            canon_child.starts_with(&canon_allowed),
            "non-existent child under allowed root must pass confinement consistently (even with Windows \\\\?\\ prefix)"
        );

        let outside = base.join("outside").join("engine");
        let canon_outside = canonicalize_with_nearest_ancestor(&outside).unwrap();
        assert!(!canon_outside.starts_with(&canon_allowed));

        assert_eq!(parse_peer_reported_build("b13500 (upgraded)"), Some(13_500));
        assert_eq!(
            parse_peer_reported_build("version: 1.1.1-dev (build 13440, commit abcdef)"),
            Some(13_440)
        );
        assert_eq!(parse_peer_reported_build("unchanged"), None);
        assert_eq!(parse_peer_reported_build("b0 (rolled_back)"), None);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn relay_cudart_defaults_on_for_all_cuda_oses_and_caches_linux_cudart_archive() {
        // Default (`None`) enables cudart for all CUDA backends across ALL OSes (Linux & Windows).
        assert!(should_cache_relay_cudart(None, "cuda"));
        assert!(should_cache_relay_cudart(None, "cuda12"));
        assert!(should_cache_relay_cudart(None, "cuda12_pascal"));
        assert!(should_cache_relay_cudart(None, "cuda13"));
        assert!(should_cache_relay_cudart(None, "CUDA12"));

        // Non-CUDA backends never request cudart even if explicitly set true.
        assert!(!should_cache_relay_cudart(None, "rocm"));
        assert!(!should_cache_relay_cudart(None, "vulkan"));
        assert!(!should_cache_relay_cudart(None, "sycl"));
        assert!(!should_cache_relay_cudart(None, "metal"));
        assert!(!should_cache_relay_cudart(None, "cpu"));
        assert!(!should_cache_relay_cudart(Some(true), "vulkan"));

        // Explicit `Some(false)` disables cudart relay for CUDA peers when operator opts out.
        assert!(!should_cache_relay_cudart(Some(false), "cuda12"));
        assert!(should_cache_relay_cudart(Some(true), "cuda12"));

        // End-to-end verification: Linux CUDA peer receives BOTH primary + Linux cudart tarball!
        let fake_rel = json!([{
            "tag_name": "b13633",
            "published_at": "2026-12-22T00:00:00Z",
            "assets": [
                {
                    "name": "llama-b13633-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    "browser_download_url": "https://example.invalid/u-c12.tar.gz",
                    "size": 220000000,
                    "digest": format!("sha256:{}", "1".repeat(64))
                },
                {
                    "name": "cudart-llama-b13633-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    "browser_download_url": "https://example.invalid/u-cudart12.tar.gz",
                    "size": 190000000,
                    "digest": format!("sha256:{}", "2".repeat(64))
                },
                {
                    "name": "llama-b13633-bin-ubuntu-vulkan-x64.tar.gz",
                    "browser_download_url": "https://example.invalid/u-vk.tar.gz",
                    "size": 30000000,
                    "digest": format!("sha256:{}", "3".repeat(64))
                },
                {
                    "name": "llama-b13633-bin-win-vulkan-x64.zip",
                    "browser_download_url": "https://example.invalid/w-vk.zip",
                    "size": 30000000,
                    "digest": format!("sha256:{}", "4".repeat(64))
                },
                {
                    "name": "llama-b13633-bin-macos-arm64.tar.gz",
                    "browser_download_url": "https://example.invalid/m-arm64.tar.gz",
                    "size": 20000000,
                    "digest": format!("sha256:{}", "5".repeat(64))
                }
            ]
        }]);
        let include_linux_cudart = should_cache_relay_cudart(None, "cuda12");
        let plan = rustmesh_core::select_llama_cpp_release_assets(
            &fake_rel,
            None,
            "linux",
            "x86_64",
            "cuda12",
            include_linux_cudart,
        )
        .expect("linux cuda12 release plan must resolve");
        assert_eq!(plan.assets.len(), 2);
        assert_eq!(
            plan.assets[1].name,
            "cudart-llama-b13633-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
    }
}
