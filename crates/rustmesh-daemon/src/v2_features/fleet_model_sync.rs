use std::collections::BTreeMap;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use rustmesh_core::utc_now;
use rustmesh_net::now_epoch_s;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::*;
use crate::{verify_optional_api_key, DaemonState};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FleetModelSyncJob {
    pub sync_id: String,
    pub model_file: String,
    pub node_id: String,
    pub peer_name: String,
    pub status: String, // "syncing" | "completed" | "already_cached" | "failed"
    pub size_bytes: u64,
    pub elapsed_ms: u64,
    pub speed_mb_s: f64,
    pub blake3_hex: Option<String>,
    pub message: String,
    pub started_at_utc: String,
    pub updated_at_utc: String,
}

#[derive(Debug, Clone, Default)]
pub struct ClusterModelSyncState {
    pub auto_sync_fit_models: bool,
    pub active_jobs: BTreeMap<String, FleetModelSyncJob>,
    pub recent_jobs: Vec<FleetModelSyncJob>,
}

impl ClusterModelSyncState {
    pub fn job_key(model_file: &str, node_id: &str) -> String {
        format!("{node_id}::{model_file}")
    }

    pub fn is_peer_busy(&self, node_id: &str) -> bool {
        self.active_jobs.values().any(|j| j.node_id == node_id)
    }

    pub fn is_syncing(&self, model_file: &str, node_id: &str) -> bool {
        self.active_jobs
            .contains_key(&Self::job_key(model_file, node_id))
    }

    pub fn record_finished(&mut self, key: &str, job: FleetModelSyncJob) {
        self.active_jobs.remove(key);
        self.recent_jobs.insert(0, job);
        if self.recent_jobs.len() > 24 {
            self.recent_jobs.truncate(24);
        }
    }
}

/// Builds the live cluster-wide model replication matrix across Hub + all enrolled peers.
pub async fn models_fleet_handler(State(st): State<DaemonState>) -> Json<Value> {
    let st_clone = st.clone();
    let local_files = tokio::task::spawn_blocking(move || discover_local_gguf_files(&st_clone))
        .await
        .unwrap_or_default();
    let peers = st.mesh_hub.registry.list_peers();
    let (auto_sync, active_jobs, recent_jobs) = st
        .model_sync
        .lock()
        .map(|s| {
            (
                s.auto_sync_fit_models,
                s.active_jobs.values().cloned().collect::<Vec<_>>(),
                s.recent_jobs.clone(),
            )
        })
        .unwrap_or_default();

    let peer_summaries: Vec<Value> = peers
        .iter()
        .map(|p| {
            let cached_cnt = p
                .system_inventory
                .as_ref()
                .map(|i| i.cached_gguf_shards.len())
                .unwrap_or(0);
            let free_disk_gb = p
                .system_inventory
                .as_ref()
                .map(|i| i.shard_cache_free_gb)
                .unwrap_or(0.0);
            json!({
                "node_id": p.node.node_id,
                "display_name": rustmesh_core::friendly_node_display_name(&p.node.node_id, &p.node.hostname),
                "gpu_model": p.node.gpu_model,
                "total_vram_mib": p.node.total_vram_or_uma_mib,
                "usable_vram_mib": p.node.usable_vram_mib,
                "free_disk_gb": (free_disk_gb * 10.0).round() / 10.0,
                "cached_model_count": cached_cnt,
                "healthy": p.last_tunnel_error.is_none(),
            })
        })
        .collect();

    let min_disk_gb = st
        .patrol
        .lock()
        .map(|p| p.thresholds.disk_low_gb.max(5.0))
        .unwrap_or(20.0);
    let registered_dir_paths = st.mesh_hub.registry.shard_dirs();
    let mut primary_model_count = 0usize;
    let mut sidecar_model_count = 0usize;
    let mut models_out: Vec<Value> = Vec::with_capacity(local_files.len());
    let mut sorted_files = local_files;
    sorted_files.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

    for (name, path, size_bytes) in sorted_files {
        let size_gb = (size_bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
        let needed_vram_mib = ((size_bytes as f64 * 1.18) / (1024.0 * 1024.0)).round() as u64;
        let name_low = name.to_ascii_lowercase();
        let mut synced_count = 0usize;
        let mut fit_missing_count = 0usize;
        let mut peer_states: Vec<Value> = Vec::with_capacity(peers.len());

        for p in &peers {
            let has_model = p
                .system_inventory
                .as_ref()
                .map(|inv| {
                    inv.cached_gguf_shards
                        .iter()
                        .any(|s| s.to_ascii_lowercase() == name_low)
                })
                .unwrap_or(false);
            let is_syncing = active_jobs
                .iter()
                .any(|j| j.node_id == p.node.node_id && j.model_file.eq_ignore_ascii_case(&name));
            let fits_single_vram = p.node.total_vram_or_uma_mib >= needed_vram_mib;
            // Distinguish uncollected inventory (unknown -> allow) from a real
            // collected inventory reporting 0.0 GB free disk (full disk -> disk_low).
            let fits_disk = match p.system_inventory.as_ref() {
                Some(inv) if inv.collected_at_epoch_s > 0 => {
                    inv.shard_cache_free_gb >= (size_gb + min_disk_gb)
                }
                _ => true,
            };
            let status = if is_syncing {
                "syncing"
            } else if has_model {
                synced_count += 1;
                "synced"
            } else if !fits_disk {
                "disk_low"
            } else if fits_single_vram {
                fit_missing_count += 1;
                "missing_fit"
            } else {
                "split_only"
            };
            peer_states.push(json!({
                "node_id": p.node.node_id,
                "display_name": rustmesh_core::friendly_node_display_name(&p.node.node_id, &p.node.hostname),
                "status": status,
                "fits_single_vram": fits_single_vram,
                "fits_disk": fits_disk,
            }));
        }

        let role = rustmesh_core::classify_gguf_model_role(&name);
        if role == "primary" {
            primary_model_count += 1;
        } else {
            sidecar_model_count += 1;
        }
        let matched_root = registered_dir_paths
            .iter()
            .filter(|d| path.starts_with(d))
            .max_by_key(|d| d.as_os_str().len())
            .cloned()
            .or_else(|| path.parent().map(std::path::Path::to_path_buf))
            .unwrap_or_default();
        let source_label = compact_folder_badge(&matched_root);
        models_out.push(json!({
            "file_name": name,
            "full_path": path.display().to_string(),
            "source_dir": matched_root.display().to_string(),
            "source_label": source_label,
            "role": role,
            "size_bytes": size_bytes,
            "size_gb": size_gb,
            "needed_vram_mib": needed_vram_mib,
            "synced_peers": synced_count,
            "total_peers": peers.len(),
            "fit_missing_peers": fit_missing_count,
            "peer_states": peer_states,
        }));
    }

    let mut active_hub_shards = std::collections::BTreeSet::<String>::new();
    for m in &models_out {
        if let Some(fnm) = m.get("file_name").and_then(Value::as_str) {
            for exp in rustmesh_net::expand_multishard_gguf_names(fnm) {
                active_hub_shards.insert(exp.to_ascii_lowercase());
            }
        }
    }
    let peer_orphan_shard_count: usize = peers
        .iter()
        .filter_map(|p| p.system_inventory.as_ref())
        .map(|inv| {
            inv.cached_gguf_shards
                .iter()
                .filter(|s| {
                    let low = s.to_ascii_lowercase();
                    low.ends_with(".gguf") && !active_hub_shards.contains(&low)
                })
                .count()
        })
        .sum();

    // Collapse redundant child directories already scanned within depth <= 3 of a watched parent folder
    // so the `Watched Folders` bar stays clean and unwatching a parent root behaves intuitively.
    let mut clean_roots: Vec<std::path::PathBuf> = Vec::new();
    for d in &registered_dir_paths {
        let covered_by_parent = registered_dir_paths.iter().any(|other| {
            !rustmesh_net::MeshHubRegistry::same_dir_path(d, other)
                && rustmesh_net::MeshHubRegistry::is_same_or_sub_dir(d, other)
        });
        if !covered_by_parent
            && !clean_roots
                .iter()
                .any(|existing| rustmesh_net::MeshHubRegistry::same_dir_path(existing, d))
        {
            clean_roots.push(d.clone());
        }
    }
    let registered_dirs: Vec<String> = clean_roots
        .into_iter()
        .map(|d| d.display().to_string())
        .collect();
    let pull_jobs: Vec<ModelPullJobState> = st
        .pull_jobs
        .lock()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default();

    Json(json!({
        "ok": true,
        "transport": "encrypted_quic_bbr_blake3",
        "auto_sync_fit_models": auto_sync,
        "registered_dirs": registered_dirs,
        "hub_model_count": models_out.len(),
        "primary_model_count": primary_model_count,
        "sidecar_model_count": sidecar_model_count,
        "peer_count": peers.len(),
        "peer_orphan_shard_count": peer_orphan_shard_count,
        "active_sync_count": active_jobs.len(),
        "peers": peer_summaries,
        "models": models_out,
        "pull_jobs": pull_jobs,
        "active_sync_jobs": active_jobs,
        "recent_sync_jobs": recent_jobs,
        "checked_at_utc": utc_now(),
    }))
}

fn compact_folder_badge(dir: &std::path::Path) -> String {
    let comps: Vec<String> = dir
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(os) => Some(os.to_string_lossy().to_string()),
            _ => None,
        })
        .collect();
    match comps.as_slice() {
        [] => dir.display().to_string(),
        [only] => only.clone(),
        many => format!("{}/{}", many[many.len() - 2], many[many.len() - 1]),
    }
}

/// Dispatches non-blocking encrypted QUIC BBR + BLAKE3 model sync from the Hub to one peer or `all_fit`.
pub async fn dispatch_fleet_model_sync(
    st: &DaemonState,
    model_file: &str,
    target_node: &str,
    force_split_ok: bool,
) -> Result<Vec<FleetModelSyncJob>, (StatusCode, String)> {
    let clean = model_file.trim();
    if clean.is_empty() || clean.contains("..") || clean.contains('/') || clean.contains('\\') {
        return Err((
            StatusCode::BAD_REQUEST,
            "model_file must be a valid GGUF basename with no path separators.".to_string(),
        ));
    }
    let st_bg = st.clone();
    let local_files = tokio::task::spawn_blocking(move || discover_local_gguf_files(&st_bg))
        .await
        .unwrap_or_default();
    let Some((exact_name, _path, size_bytes)) = local_files
        .into_iter()
        .find(|(n, _, _)| n.eq_ignore_ascii_case(clean))
    else {
        return Err((
            StatusCode::NOT_FOUND,
            format!("Model '{clean}' was not found in any Hub model directory."),
        ));
    };
    let size_gb = size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let needed_vram_mib = ((size_bytes as f64 * 1.18) / (1024.0 * 1024.0)).round() as u64;
    let peers = st.mesh_hub.registry.list_peers();
    if peers.is_empty() {
        return Err((
            StatusCode::CONFLICT,
            "No online compute peers are currently enrolled on this Hub.".to_string(),
        ));
    }

    let min_disk_gb = st
        .patrol
        .lock()
        .map(|p| p.thresholds.disk_low_gb.max(5.0))
        .unwrap_or(20.0);
    let targets: Vec<_> = if target_node.eq_ignore_ascii_case("all_fit")
        || target_node.eq_ignore_ascii_case("all")
        || target_node.trim().is_empty()
    {
        peers
            .into_iter()
            .filter(|p| {
                let already = p
                    .system_inventory
                    .as_ref()
                    .map(|inv| {
                        inv.cached_gguf_shards
                            .iter()
                            .any(|s| s.eq_ignore_ascii_case(&exact_name))
                    })
                    .unwrap_or(false);
                let fits = force_split_ok
                    || target_node.eq_ignore_ascii_case("all")
                    || p.node.total_vram_or_uma_mib >= needed_vram_mib;
                let disk_ok = match p.system_inventory.as_ref() {
                    Some(i) if i.collected_at_epoch_s > 0 || i.shard_cache_free_gb > 0.0 => {
                        i.shard_cache_free_gb >= (size_gb + min_disk_gb)
                    }
                    _ => true,
                };
                !already && fits && disk_ok
            })
            .collect()
    } else {
        peers
            .into_iter()
            .filter(|p| {
                p.node.node_id == target_node
                    || p.node.hostname.eq_ignore_ascii_case(target_node)
            })
            .collect()
    };

    if targets.is_empty() {
        return Ok(Vec::new());
    }

    let mut launched = Vec::new();
    for p in targets {
        let nid = p.node.node_id.clone();
        let peer_name = rustmesh_core::friendly_node_display_name(&nid, &p.node.hostname);
        let key = ClusterModelSyncState::job_key(&exact_name, &nid);
        {
            let mut guard = st.model_sync.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_syncing(&exact_name, &nid) || guard.is_peer_busy(&nid) {
                continue;
            }
            let job = FleetModelSyncJob {
                sync_id: format!("sync-{}-{}", now_epoch_s(), launched.len() + 1),
                model_file: exact_name.clone(),
                node_id: nid.clone(),
                peer_name: peer_name.clone(),
                status: "syncing".to_string(),
                size_bytes,
                elapsed_ms: 0,
                speed_mb_s: 0.0,
                blake3_hex: None,
                message: format!(
                    "Streaming {:.2} GB to '{peer_name}' over encrypted QUIC BBR...",
                    size_gb
                ),
                started_at_utc: utc_now(),
                updated_at_utc: utc_now(),
            };
            guard.active_jobs.insert(key.clone(), job.clone());
            launched.push(job.clone());

            let st_bg = st.clone();
            let model_bg = exact_name.clone();
            let key_bg = key;
            let mut job_bg = job;
            tokio::spawn(async move {
                let _ = st_bg.ws_notify.send(());
                let res = st_bg
                    .mesh_hub
                    .registry
                    .sync_shard_to_peer(&nid, model_bg.clone(), min_disk_gb)
                    .await;
                match res {
                    Ok((sz, elapsed_ms, blake3_hex, already_cached, message)) => {
                        let secs = (elapsed_ms as f64 / 1000.0).max(0.01);
                        job_bg.status = if already_cached {
                            "already_cached".to_string()
                        } else {
                            "completed".to_string()
                        };
                        job_bg.size_bytes = sz;
                        job_bg.elapsed_ms = elapsed_ms;
                        // Report 0.0 MB/s on local cache hit instead of dividing
                        // full file size by elapsed hash verification time.
                        job_bg.speed_mb_s = if already_cached {
                            0.0
                        } else {
                            (((sz as f64 / (1024.0 * 1024.0)) / secs) * 10.0).round() / 10.0
                        };
                        job_bg.blake3_hex = Some(blake3_hex);
                        job_bg.message = message;
                        job_bg.updated_at_utc = utc_now();
                        // Immediately refresh peer inventory so Studio flips to SYNCED!
                        let _ = st_bg.mesh_hub.registry.query_peer_system_inventory(&nid).await;
                    }
                    Err(err) => {
                        job_bg.status = "failed".to_string();
                        job_bg.message = err;
                        job_bg.updated_at_utc = utc_now();
                    }
                }
                if let Ok(mut g) = st_bg.model_sync.lock() {
                    g.record_finished(&key_bg, job_bg);
                }
                let _ = st_bg.ws_notify.send(());
            });
        }
    }
    let _ = st.ws_notify.send(());
    Ok(launched)
}

pub async fn models_sync_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let model_file = payload
        .get("model_file")
        .and_then(Value::as_str)
        .unwrap_or("");
    let target_node = payload
        .get("node_id")
        .and_then(Value::as_str)
        .unwrap_or("all_fit");
    let force_split_ok = payload
        .get("force_split_ok")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    match dispatch_fleet_model_sync(&st, model_file, target_node, force_split_ok).await {
        Ok(jobs) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "ok": true,
                "launched_count": jobs.len(),
                "jobs": jobs,
                "message": if jobs.is_empty() {
                    format!("All eligible peers already hold '{model_file}' or are busy syncing.")
                } else {
                    format!("Started encrypted QUIC BBR + BLAKE3 sync of '{model_file}' to {} peer(s).", jobs.len())
                }
            })),
        )
            .into_response(),
        Err((code, msg)) => (code, Json(json!({ "ok": false, "error": msg }))).into_response(),
    }
}

pub async fn models_sync_policy_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let auto_sync = payload
        .get("auto_sync_fit_models")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Ok(mut g) = st.model_sync.lock() {
        g.auto_sync_fit_models = auto_sync;
    }
    let _ = st.ws_notify.send(());
    if auto_sync {
        let st_bg = st.clone();
        tokio::spawn(async move {
            maybe_trigger_auto_sync_fit_models(&st_bg).await;
        });
    }
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "auto_sync_fit_models": auto_sync,
            "message": if auto_sync {
                "Autonomous QUIC P2P model sync ENABLED for VRAM-fit peers."
            } else {
                "Autonomous QUIC P2P model sync paused (manual 1-click sync remains available)."
            }
        })),
    )
        .into_response()
}

/// Polite autonomous background sweep: when `auto_sync_fit_models` is enabled, syncs at most one
/// missing VRAM-fit model (<= 10 GB) per idle healthy peer without saturating active inference.
pub async fn maybe_trigger_auto_sync_fit_models(st: &DaemonState) {
    let enabled = st
        .model_sync
        .lock()
        .map(|g| g.auto_sync_fit_models && g.active_jobs.is_empty())
        .unwrap_or(false);
    if !enabled {
        return;
    }
    let active_inf = st
        .workloads
        .lock()
        .map(|w| !w.in_flight.is_empty())
        .unwrap_or(false);
    if active_inf {
        return;
    }
    let st_clone = st.clone();
    let local_files = tokio::task::spawn_blocking(move || discover_local_gguf_files(&st_clone))
        .await
        .unwrap_or_default();
    let mut compact: Vec<_> = local_files
        .into_iter()
        .filter(|(_, _, sz)| *sz > 0 && *sz <= 10 * 1024 * 1024 * 1024)
        .collect();
    compact.sort_by_key(|(_, _, sz)| *sz);
    for (name, _, _) in compact {
        if let Ok(jobs) = dispatch_fleet_model_sync(st, &name, "all_fit", false).await {
            if !jobs.is_empty() {
                break;
            }
        }
    }
}

/// Dynamically adds a local model folder (or a model file's parent folder) to the running Hub's
/// model discovery & P2P QUIC shard registry without restarting the daemon.
pub async fn models_register_dir_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let raw = payload
        .get("dir")
        .or_else(|| payload.get("path"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if raw.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Provide a non-empty 'dir' folder path.",
            })),
        );
    }
    let candidate = PathBuf::from(raw);
    let target_dir = if candidate.is_dir() {
        candidate
    } else if candidate.is_file() {
        match candidate.parent() {
            Some(p) if p.is_dir() => p.to_path_buf(),
            _ => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": format!("Could not resolve parent directory for '{}'.", raw),
                    })),
                );
            }
        }
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": format!("Directory '{}' does not exist on this host.", raw),
            })),
        );
    };

    if !rustmesh_net::MeshHubRegistry::is_safe_shard_directory(&target_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "ok": false,
                "error": format!(
                    "UNSAFE_MODEL_DIRECTORY: refusing to expose root, system, credential, or runtime directory '{}' to QUIC shard indexing.",
                    target_dir.display()
                ),
            })),
        );
    }

    super::register_and_persist_model_dir(&st, target_dir.clone());
    let st_scan = st.clone();
    let discovered = tokio::task::spawn_blocking(move || discover_local_gguf_files(&st_scan))
        .await
        .unwrap_or_default();
    let _ = st.ws_notify.send(());

    let dirs: Vec<String> = st
        .mesh_hub
        .registry
        .shard_dirs()
        .into_iter()
        .map(|d| d.display().to_string())
        .collect();
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "registered_dir": target_dir.display().to_string(),
            "registered_dirs": dirs,
            "hub_model_count": discovered.len(),
            "message": format!(
                "Registered model folder '{}' ({} Hub model(s) indexed).",
                target_dir.display(),
                discovered.len()
            ),
        })),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_multishard_ggufs_sums_total_footprint_onto_shard_one() {
        let raw = vec![
            (
                "Model-35B-Q4_K_XL-00002-of-00002.gguf".to_string(),
                PathBuf::from("/models/Model-35B-Q4_K_XL-00002-of-00002.gguf"),
                10_730_000_000u64,
            ),
            (
                "Model-35B-Q4_K_XL-00001-of-00002.gguf".to_string(),
                PathBuf::from("/models/Model-35B-Q4_K_XL-00001-of-00002.gguf"),
                23_020_000_000u64,
            ),
            (
                "Standalone-74B-Q3_K_XL.gguf".to_string(),
                PathBuf::from("/models/Standalone-74B-Q3_K_XL.gguf"),
                36_350_000_000u64,
            ),
        ];

        let agg = aggregate_multishard_ggufs(raw);
        assert_eq!(agg.len(), 2);
        let sharded = agg
            .iter()
            .find(|(n, _, _)| n == "Model-35B-Q4_K_XL-00001-of-00002.gguf")
            .expect("shard 1 must represent combined multi-shard model");
        assert_eq!(sharded.2, 33_750_000_000u64);
        assert!(
            !agg.iter().any(|(n, _, _)| n.contains("00002-of-00002")),
            "secondary shard must not appear as a separate partial model"
        );
    }
}
