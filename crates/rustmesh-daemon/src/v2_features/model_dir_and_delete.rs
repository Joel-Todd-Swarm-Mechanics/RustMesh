//! Dynamic watched-folder unregistration (`POST /v1/rustmesh/models/unregister-dir`) and
//! safe Hub + peer GGUF model deletion (`POST /v1/rustmesh/models/delete`).

use std::path::{Path, PathBuf};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use rustmesh_net::{expand_multishard_gguf_names, SafeAdminAction};
use serde_json::{json, Value};

use super::{discover_local_gguf_files, invalidate_local_gguf_scan_cache, unregister_and_persist_model_dir};
use crate::{verify_optional_api_key, DaemonState};

/// Removes a watched model folder from the running Hub immediately and persists the exclusion
/// in `excluded_model_dirs.json` so auto-discovered startup folders stay unwatched across restarts.
pub async fn models_unregister_dir_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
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
                "error": "Provide a non-empty 'dir' folder path to unwatch.",
            })),
        )
            .into_response();
    }
    let target = PathBuf::from(raw);
    let removed = unregister_and_persist_model_dir(&st, &target);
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
    let primary_cnt = discovered
        .iter()
        .filter(|(n, _, _)| rustmesh_core::classify_gguf_model_role(n) == "primary")
        .count();

    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "removed": removed,
            "unregistered_dir": raw,
            "registered_dirs": dirs,
            "hub_model_count": discovered.len(),
            "primary_model_count": primary_cnt,
            "message": format!(
                "Stopped watching '{}' ({} primary Hub model(s) active; files on disk were not deleted).",
                raw, primary_cnt
            ),
        })),
    )
        .into_response()
}

pub(crate) fn path_is_inside_watched_dirs(candidate: &Path, watched_dirs: &[PathBuf]) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(candidate) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return false;
    }
    let Ok(canon_file) = std::fs::canonicalize(candidate) else {
        return false;
    };
    watched_dirs.iter().any(|d| {
        std::fs::canonicalize(d)
            .map(|cd| canon_file.starts_with(&cd))
            .unwrap_or(false)
    })
}

pub(crate) fn resolve_safe_delete_target_canonical(
    target_path: &Path,
    expected_basename: &str,
    watched_dirs: &[PathBuf],
) -> Result<PathBuf, (StatusCode, String)> {
    let meta = std::fs::symlink_metadata(target_path).map_err(|_| {
        (
            StatusCode::NOT_FOUND,
            format!("Model '{expected_basename}' is no longer present on Hub disk."),
        )
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err((
            StatusCode::FORBIDDEN,
            "Refusing to delete symlink or non-regular model file.".to_string(),
        ));
    }
    let matches_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case(expected_basename));
    if !matches_name {
        return Err((
            StatusCode::BAD_REQUEST,
            "Target path file name does not match requested model file_name.".to_string(),
        ));
    }
    if !path_is_inside_watched_dirs(target_path, watched_dirs) {
        return Err((
            StatusCode::FORBIDDEN,
            "Refusing to delete file outside registered Hub model directories.".to_string(),
        ));
    }
    std::fs::canonicalize(target_path).map_err(|_| {
        (
            StatusCode::FORBIDDEN,
            "Failed to canonicalize model delete target.".to_string(),
        )
    })
}

/// Safely deletes a GGUF model (including all multi-shard siblings) from the Hub watched folder,
/// a specific peer's shard cache, or across the whole cluster (`scope: "hub" | "peer" | "all"`).
pub async fn models_delete_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let scope = payload
        .get("scope")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "hub".to_string());
    let req_file_name = payload
        .get("file_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    let req_full_path = payload
        .get("full_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    let target_peer_id = payload
        .get("node_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();

    if scope == "prune_peer_orphans" {
        let st_scan = st.clone();
        let hub_files = tokio::task::spawn_blocking(move || discover_local_gguf_files(&st_scan))
            .await
            .unwrap_or_default();
        let mut active_hub_shards = std::collections::BTreeSet::<String>::new();
        for (fname, _, _) in hub_files {
            for expanded in expand_multishard_gguf_names(&fname) {
                active_hub_shards.insert(expanded.to_ascii_lowercase());
            }
        }
        let peers = st.mesh_hub.registry.list_peers();
        let mut removed_total = 0usize;
        let mut peer_reports = Vec::new();
        for p in peers {
            if !target_peer_id.is_empty()
                && !target_peer_id.eq_ignore_ascii_case("all")
                && p.node.node_id != target_peer_id
                && !p.node.hostname.eq_ignore_ascii_case(&target_peer_id)
            {
                continue;
            }
            let Some(ref inv) = p.system_inventory else {
                continue;
            };
            let orphans: Vec<String> = inv
                .cached_gguf_shards
                .iter()
                .filter(|s| {
                    let low = s.to_ascii_lowercase();
                    low.ends_with(".gguf") && !active_hub_shards.contains(&low)
                })
                .cloned()
                .collect();
            let mut peer_deleted = 0usize;
            for orphan in orphans {
                if let Ok((true, _, _, _, _)) = st
                    .mesh_hub
                    .registry
                    .execute_peer_safe_admin(
                        &p.node.node_id,
                        SafeAdminAction::DeleteCachedShard { file_name: orphan },
                    )
                    .await
                {
                    peer_deleted += 1;
                    removed_total += 1;
                }
            }
            if peer_deleted > 0 {
                let _ = st
                    .mesh_hub
                    .registry
                    .query_peer_system_inventory(&p.node.node_id)
                    .await;
            }
            peer_reports.push(json!({
                "node_id": p.node.node_id,
                "hostname": p.node.hostname,
                "orphans_deleted": peer_deleted,
            }));
        }
        let _ = st.ws_notify.send(());
        return (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "scope": "prune_peer_orphans",
                "orphans_deleted_total": removed_total,
                "peer_results": peer_reports,
                "message": if removed_total > 0 {
                    format!("Pruned {removed_total} orphaned GGUF cache file(s) across remote peers.")
                } else {
                    "All remote peer caches are already clean (0 orphaned GGUF files).".to_string()
                },
            })),
        )
            .into_response();
    }

    if req_file_name.is_empty() && req_full_path.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Provide 'file_name' or 'full_path'." })),
        )
            .into_response();
    }

    let base_name = if !req_file_name.is_empty() {
        req_file_name.clone()
    } else {
        rustmesh_core::cross_os_file_name(&req_full_path).to_string()
    };
    if base_name.is_empty()
        || !base_name.to_ascii_lowercase().ends_with(".gguf")
        || base_name.contains("..")
        || base_name.contains('/')
        || base_name.contains('\\')
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Invalid GGUF model file name." })),
        )
            .into_response();
    }

    let mut hub_removed_files = 0usize;
    let mut hub_freed_mib = 0u64;
    let mut peer_results: Vec<Value> = Vec::new();

    if scope == "hub" || scope == "all" {
        // Refuse deletion if an active supervised worker on the Hub is currently serving this model
        let stem_low = base_name
            .trim_end_matches(".gguf")
            .to_ascii_lowercase();
        let active_conflict = st.supervisor.lock().ok().and_then(|mut sup| {
            sup.list_workers().into_iter().find(|w| {
                let res_low = w.resolved_model.to_ascii_lowercase();
                let alias_low = w.served_model_alias.to_ascii_lowercase();
                res_low.contains(&base_name.to_ascii_lowercase())
                    || (!stem_low.is_empty() && alias_low == stem_low)
            })
        });
        if let Some(w) = active_conflict {
            return (
                StatusCode::CONFLICT,
                Json(json!({
                    "ok": false,
                    "error": format!(
                        "Model '{}' is currently loaded by active worker '{}'. Click 'Unload / Stop' first before deleting from disk.",
                        base_name, w.worker_id
                    ),
                })),
            )
                .into_response();
        }

        let st_scan = st.clone();
        let req_fp = req_full_path.clone();
        let bn_for_hub = base_name.clone();
        let watched_dirs = st.mesh_hub.registry.shard_dirs();
        let del_res = tokio::task::spawn_blocking(move || -> Result<(usize, u64), (StatusCode, String)> {
            let discovered = discover_local_gguf_files(&st_scan);
            let target_path = if !req_fp.is_empty() {
                let p = PathBuf::from(&req_fp);
                if let Ok(meta) = std::fs::symlink_metadata(&p) {
                    if meta.file_type().is_symlink() {
                        return Err((
                            StatusCode::FORBIDDEN,
                            "Refusing to delete symlink model target.".to_string(),
                        ));
                    }
                    if meta.file_type().is_file() {
                        p
                    } else {
                        return Err((
                            StatusCode::FORBIDDEN,
                            "Refusing to delete non-regular model target.".to_string(),
                        ));
                    }
                } else {
                    discovered
                        .into_iter()
                        .find(|(n, _, _)| n.eq_ignore_ascii_case(&bn_for_hub))
                        .map(|(_, p, _)| p)
                        .ok_or_else(|| {
                            (
                                StatusCode::NOT_FOUND,
                                format!("Model '{bn_for_hub}' is no longer present on Hub disk."),
                            )
                        })?
                }
            } else {
                discovered
                    .into_iter()
                    .find(|(n, _, _)| n.eq_ignore_ascii_case(&bn_for_hub))
                    .map(|(_, p, _)| p)
                    .ok_or_else(|| {
                        (
                            StatusCode::NOT_FOUND,
                            format!("Model '{bn_for_hub}' is no longer present on Hub disk."),
                        )
                    })?
            };

            let canon_target =
                resolve_safe_delete_target_canonical(&target_path, &bn_for_hub, &watched_dirs)?;
            let parent = canon_target.parent().ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    "Invalid model parent directory.".to_string(),
                )
            })?;
            let shard_names = expand_multishard_gguf_names(&bn_for_hub);
            let mut removed = 0usize;
            let mut freed_bytes = 0u64;
            if let Ok(entries) = std::fs::read_dir(parent) {
                for ent in entries.flatten() {
                    let p = ent.path();
                    if let Some(nm) = p.file_name().and_then(|n| n.to_str()) {
                        if shard_names.iter().any(|s| s.eq_ignore_ascii_case(nm)) {
                            let Ok(smeta) = std::fs::symlink_metadata(&p) else {
                                continue;
                            };
                            if smeta.file_type().is_symlink()
                                || !smeta.file_type().is_file()
                                || !path_is_inside_watched_dirs(&p, &watched_dirs)
                            {
                                continue;
                            }
                            let sz = smeta.len();
                            if std::fs::remove_file(&p).is_ok() {
                                removed += 1;
                                freed_bytes = freed_bytes.saturating_add(sz);
                            }
                        }
                    }
                }
            }
            if removed == 0 {
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Failed deleting '{}' (file may be locked by another process).", target_path.display()),
                ));
            }
            invalidate_local_gguf_scan_cache();
            crate::process_supervisor::invalidate_freetoken_sidecar_caches();
            Ok((removed, freed_bytes / (1024 * 1024)))
        })
        .await
        .unwrap_or_else(|e| Err((StatusCode::INTERNAL_SERVER_ERROR, format!("Delete task join error: {e}"))));

        match del_res {
            Ok((cnt, mib)) => {
                hub_removed_files = cnt;
                hub_freed_mib = mib;
            }
            Err((code, msg)) if scope == "hub" => {
                let _ = st.ws_notify.send(());
                return (code, Json(json!({ "ok": false, "error": msg }))).into_response();
            }
            Err((_, msg)) => {
                peer_results.push(json!({ "target": "hub", "ok": false, "message": msg }));
            }
        }
    }

    if scope == "peer" || scope == "peers" || scope == "all" {
        let peers = st.mesh_hub.registry.list_peers();
        for p in peers {
            if !target_peer_id.is_empty()
                && !target_peer_id.eq_ignore_ascii_case("all")
                && p.node.node_id != target_peer_id
                && !p.node.hostname.eq_ignore_ascii_case(&target_peer_id)
            {
                continue;
            }
            let nid = p.node.node_id.clone();
            match st
                .mesh_hub
                .registry
                .execute_peer_safe_admin(
                    &nid,
                    SafeAdminAction::DeleteCachedShard {
                        file_name: base_name.clone(),
                    },
                )
                .await
            {
                Ok((ok, _, msg, _, _)) => {
                    let _ = st.mesh_hub.registry.query_peer_system_inventory(&nid).await;
                    peer_results.push(json!({ "node_id": nid, "ok": ok, "message": msg }));
                }
                Err(err) => {
                    peer_results.push(json!({ "node_id": nid, "ok": false, "message": err }));
                }
            }
        }
    }

    invalidate_local_gguf_scan_cache();
    let _ = st.ws_notify.send(());
    let summary = match scope.as_str() {
        "peer" | "peers" => format!(
            "Cleared cached shard '{}' on {} peer(s).",
            base_name,
            peer_results.iter().filter(|r| r.get("ok").and_then(Value::as_bool) == Some(true)).count()
        ),
        "all" => format!(
            "Deleted '{}' from Hub ({} file(s), {} MiB freed) and cleared {} peer cache(s).",
            base_name,
            hub_removed_files,
            hub_freed_mib,
            peer_results.iter().filter(|r| r.get("ok").and_then(Value::as_bool) == Some(true)).count()
        ),
        _ => format!(
            "Deleted '{}' from Hub ({} file(s), {} MiB freed).",
            base_name, hub_removed_files, hub_freed_mib
        ),
    };

    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "file_name": base_name,
            "scope": scope,
            "hub_removed_files": hub_removed_files,
            "hub_freed_mib": hub_freed_mib,
            "peer_results": peer_results,
            "message": summary,
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delete_guard_rejects_symlinks_basename_mismatch_and_outside_watched_dirs() {
        let base = std::env::temp_dir().join(format!(
            "rustmesh_del_guard_test_{}_{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        let watched = base.join("watched");
        let outside = base.join("outside");
        std::fs::create_dir_all(&watched).expect("create watched dir");
        std::fs::create_dir_all(&outside).expect("create outside dir");

        let legit = watched.join("model-a.gguf");
        let victim = outside.join("victim.gguf");
        std::fs::write(&legit, b"GGUF").expect("write legit model");
        std::fs::write(&victim, b"SECRET").expect("write outside victim");

        // Regular file inside watched dir with matching basename is accepted.
        assert!(path_is_inside_watched_dirs(&legit, std::slice::from_ref(&watched)));
        assert!(resolve_safe_delete_target_canonical(
            &legit,
            "model-a.gguf",
            std::slice::from_ref(&watched)
        )
        .is_ok());

        // Mismatched basename is rejected with BAD_REQUEST.
        let mismatch = resolve_safe_delete_target_canonical(
            &legit,
            "other.gguf",
            std::slice::from_ref(&watched),
        );
        assert!(matches!(mismatch, Err((StatusCode::BAD_REQUEST, _))));

        // Outside watched dir is rejected with FORBIDDEN.
        assert!(!path_is_inside_watched_dirs(&victim, std::slice::from_ref(&watched)));
        let outside_res = resolve_safe_delete_target_canonical(
            &victim,
            "victim.gguf",
            std::slice::from_ref(&watched),
        );
        assert!(matches!(outside_res, Err((StatusCode::FORBIDDEN, _))));

        // Directory (non-regular file) inside watched dir is rejected with FORBIDDEN.
        let sub_dir = watched.join("fake.gguf");
        std::fs::create_dir_all(&sub_dir).expect("create subdir");
        assert!(!path_is_inside_watched_dirs(&sub_dir, std::slice::from_ref(&watched)));
        assert!(matches!(
            resolve_safe_delete_target_canonical(
                &sub_dir,
                "fake.gguf",
                std::slice::from_ref(&watched)
            ),
            Err((StatusCode::FORBIDDEN, _))
        ));

        // Symlink inside watched dir pointing to outside victim must be rejected with FORBIDDEN.
        let sym_link = watched.join("victim.gguf");
        #[cfg(unix)]
        let sym_created = std::os::unix::fs::symlink(&victim, &sym_link).is_ok();
        #[cfg(windows)]
        let sym_created = std::os::windows::fs::symlink_file(&victim, &sym_link).is_ok();
        if sym_created {
            assert!(
                !path_is_inside_watched_dirs(&sym_link, std::slice::from_ref(&watched)),
                "Symlink target must be rejected by path_is_inside_watched_dirs"
            );
            let sym_res = resolve_safe_delete_target_canonical(
                &sym_link,
                "victim.gguf",
                std::slice::from_ref(&watched),
            );
            assert!(
                matches!(sym_res, Err((StatusCode::FORBIDDEN, _))),
                "Symlink target must be rejected with FORBIDDEN, got: {sym_res:?}"
            );
            assert!(victim.is_file(), "Outside victim file must remain untouched");
        }

        let _ = std::fs::remove_dir_all(&base);
    }
}
