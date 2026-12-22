use crate::*;
use rustmesh_core::friendly_node_display_name;

#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct TrainingExportQuery {
    synthetic_count: Option<usize>,
    format: Option<String>,
}

pub(crate) async fn patrol_training_export_handler(
    State(st): State<DaemonState>,
    Query(q): Query<TrainingExportQuery>,
) -> Response {
    let syn_n = q.synthetic_count.unwrap_or(1_000).min(10_000);
    let patrol_clone = st.patrol.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let trajectories = tokio::task::spawn_blocking(move || {
        patrol_clone.export_training_trajectories_scaled(syn_n)
    })
    .await
    .unwrap_or_default();
    if q.format.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("jsonl")) {
        let mut out = String::with_capacity(trajectories.len() * 420);
        for row in &trajectories {
            if let Ok(line) = serde_json::to_string(row) {
                out.push_str(&line);
                out.push('\n');
            }
        }
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")],
            out,
        )
            .into_response();
    }
    Json(json!({
        "ok": true,
        "contract": "rustmesh.system_owner_training_export.v1",
        "synthetic_count_requested": syn_n,
        "total_trajectories": trajectories.len(),
        "trajectories": trajectories,
        "exported_at_utc": utc_now(),
    }))
    .into_response()
}

#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct InventoryQuery {
    refresh: Option<u8>,
}

/// Non-blocking `<1 ms` peer inventory snapshot by default (never stalls 4s Dashboard refresh
/// on slow/legacy peers!). Pass `?refresh=1` to force an on-demand encrypted QUIC sync.
pub(crate) async fn peers_inventory_handler(
    State(st): State<DaemonState>,
    Query(q): Query<InventoryQuery>,
) -> Json<Value> {
    if q.refresh == Some(1) {
        let peers = st.mesh_hub.registry.list_peers();
        for p in &peers {
            let _ = st
                .mesh_hub
                .registry
                .query_peer_system_inventory(&p.node.node_id)
                .await;
        }
    }
    let refreshed = st.mesh_hub.registry.list_peers();
    let entries: Vec<Value> = refreshed
        .into_iter()
        .map(|p| {
            json!({
                "node_id": p.node.node_id,
                "display_name": friendly_node_display_name(&p.node.node_id, &p.node.hostname),
                "hostname": p.node.hostname,
                "remote_addr": p.remote_addr,
                "connection_route": p.connection_route,
                "auth_verified": p.auth_verified,
                "gpu_model": p.node.gpu_model,
                "usable_vram_mib": p.node.usable_vram_mib,
                "total_vram_mib": p.node.total_vram_or_uma_mib,
                "os_family": p.node.os_family,
                "pcie_link": if p.pcie_width_max > 0 {
                    format!("Gen{} x{} (max Gen{} x{})", p.pcie_gen_cur, p.pcie_width_cur, p.pcie_gen_max, p.pcie_width_max)
                } else if p.node.os_family.eq_ignore_ascii_case("macos") {
                    "Apple Metal UMA".to_string()
                } else {
                    "n/a".to_string()
                },
                "power_limit": if p.gpu_power_limit_w > 0 && p.gpu_power_max_w > 0 {
                    format!("{}W / {}W max", p.gpu_power_limit_w, p.gpu_power_max_w)
                } else if p.gpu_power_max_w > 0 {
                    format!("Max {}W", p.gpu_power_max_w)
                } else if p.node.os_family.eq_ignore_ascii_case("macos") {
                    "Apple UMA SoC".to_string()
                } else {
                    "n/a".to_string()
                },
                "system_inventory": p.system_inventory,
            })
        })
        .collect();
    Json(json!({
        "ok": true,
        "transport": "mutual_ed25519_encrypted_quic_11436_zero_winrm_zero_ssh",
        "peer_count": entries.len(),
        "peers": entries,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn peers_safe_admin_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let node_id = payload
        .get("node_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("");
    let action_name = payload
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if node_id.is_empty() || action_name.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Both 'node_id' and allowlisted 'action' are required (refresh_inventory | heal_loopback_rpc | prune_stale_shard_cache | verify_power_and_nic_hygiene | flush_idle_local_serve)."
            })),
        );
    }
    let parsed_action = match action_name {
        "refresh_inventory" | "refresh_system_inventory" => SafeAdminAction::RefreshInventory,
        "heal_loopback_rpc" => SafeAdminAction::HealLoopbackRpc,
        "prune_stale_shard_cache" => SafeAdminAction::PruneStaleShardCache {
            keep_recent: payload
                .get("keep_recent")
                .and_then(Value::as_u64)
                .unwrap_or(2) as usize,
        },
        "verify_power_and_nic_hygiene" => SafeAdminAction::VerifyPowerAndNicHygiene,
        "flush_idle_local_serve" => SafeAdminAction::FlushIdleLocalServe,
        "upgrade_inference_engine" => SafeAdminAction::UpgradeInferenceEngine {
            tag: payload.get("tag").and_then(Value::as_str).map(str::to_string),
            backend: payload.get("backend").and_then(Value::as_str).map(str::to_string),
            stage_only: payload.get("stage_only").and_then(Value::as_bool).unwrap_or(false),
            hub_archive_names: Vec::new(),
            expected_sha256s: Vec::new(),
        },
        other => {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "ok": false,
                    "error": format!("COUNTERFACTUAL_SAFETY_BLOCK: action '{other}' is not in the strictly allowlisted SafeAdminAction enum.")
                })),
            );
        }
    };

    if matches!(parsed_action, SafeAdminAction::RefreshInventory) {
        if node_id.eq_ignore_ascii_case("all") {
            let peers = st.mesh_hub.registry.list_peers();
            let mut ok_cnt = 0usize;
            let mut fail_cnt = 0usize;
            let mut per_peer = Vec::new();
            for p in &peers {
                match st.mesh_hub.registry.query_peer_system_inventory(&p.node.node_id).await {
                    Ok(inv) => {
                        ok_cnt += 1;
                        per_peer.push(json!({
                            "node_id": p.node.node_id,
                            "ok": true,
                            "shard_cache_free_gb": inv.shard_cache_free_gb,
                        }));
                    }
                    Err(e) => {
                        fail_cnt += 1;
                        per_peer.push(json!({
                            "node_id": p.node.node_id,
                            "ok": false,
                            "error": e,
                        }));
                    }
                }
            }
            let _ = st.ws_notify.send(());
            return (
                StatusCode::OK,
                Json(json!({
                    "ok": fail_cnt == 0,
                    "node_id": "all",
                    "action": "refresh_inventory",
                    "refreshed": ok_cnt,
                    "failed": fail_cnt,
                    "results": per_peer,
                    "message": format!("Refreshed hardware specs across {ok_cnt}/{} connected peer(s).", peers.len()),
                })),
            );
        }
        return match st.mesh_hub.registry.query_peer_system_inventory(node_id).await {
            Ok(inv) => {
                let _ = st.ws_notify.send(());
                (
                    StatusCode::OK,
                    Json(json!({
                        "ok": true,
                        "node_id": node_id,
                        "action": "refresh_inventory",
                        "message": format!("Refreshed specs for '{node_id}': {} {} ({:.1} GB free).", inv.manufacturer, inv.chassis_model, inv.shard_cache_free_gb),
                        "inventory": inv,
                    })),
                )
            }
            Err(e) => (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "ok": false, "node_id": node_id, "error": e })),
            ),
        };
    }

    match super::patrol::guarded_peer_admin(&st, node_id, parsed_action).await {
        Err(e) if e.starts_with("RPC_PEER_BUSY") => (
            StatusCode::CONFLICT,
            Json(json!({"ok":false,"error":e})),
        ),
        Ok((ok, action, message, before_state, after_state)) => {
            if let Ok(mut patrol) = st.patrol.lock() {
                patrol.record_episode(
                    node_id,
                    "operator_requested_safe_admin",
                    "explicit_allowlisted_action",
                    &action,
                    "APPROVED_ALLOWLISTED_SAFE_ADMIN",
                    1.0,
                    if ok { 0.0 } else { 1.0 },
                    &message,
                    now_epoch_s(),
                );
            }
            (
                StatusCode::OK,
                Json(json!({
                    "ok": ok,
                    "node_id": node_id,
                    "action": action,
                    "message": message,
                    "before_state": before_state,
                    "after_state": after_state,
                })),
            )
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "node_id": node_id, "error": e })),
        ),
    }
}

pub(crate) async fn swarm_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel_fallback_shard = st
        .telemetry_rx
        .borrow()
        .on_disk_models
        .first()
        .cloned()
        .unwrap_or_else(|| "model.gguf".to_string());
    let file_name = payload
        .get("file_name")
        .or_else(|| payload.get("model_file_name"))
        .and_then(Value::as_str)
        .unwrap_or(&tel_fallback_shard);
    let shard_dir_opt = st.mesh_hub.registry.shard_dir();
    let file_name_probe = file_name.to_string();
    let (hub_has_shard, hub_file_bytes) = tokio::task::spawn_blocking(move || {
        let trimmed = file_name_probe.trim();
        if trimmed.is_empty() {
            return (false, None);
        }
        let is_plain_name = !trimmed.contains('/')
            && !trimmed.contains('\\')
            && !trimmed.contains("..");
        if is_plain_name {
            if let Some(ref sdir) = shard_dir_opt {
                let cand = sdir.join(trimmed);
                if cand.is_file() {
                    let bytes = rustmesh_core::total_gguf_model_bytes(&cand);
                    let meta_len = std::fs::metadata(&cand).ok().map(|m| m.len()).unwrap_or(0);
                    let sz = bytes.max(meta_len);
                    return (true, if sz > 0 { Some(sz) } else { None });
                }
            }
        }
        if let Ok(resolved) = process_supervisor::resolve_gguf_model_path(trimmed) {
            let p = std::path::Path::new(&resolved);
            if p.is_file() {
                let bytes = rustmesh_core::total_gguf_model_bytes(p);
                let meta_len = std::fs::metadata(p).ok().map(|m| m.len()).unwrap_or(0);
                let sz = bytes.max(meta_len);
                return (true, if sz > 0 { Some(sz) } else { None });
            }
        }
        (false, None)
    })
    .await
    .unwrap_or((false, None));

    let size_bytes = payload
        .get("size_bytes")
        .and_then(Value::as_u64)
        .or_else(|| {
            payload
                .get("size_gb")
                .and_then(Value::as_f64)
                .map(|gb| (gb * 1024.0 * 1024.0 * 1024.0).round() as u64)
        })
        .or(hub_file_bytes)
        .unwrap_or(0);
    let chunk_bytes = payload
        .get("chunk_size_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(4 * 1024 * 1024);

    let mut seeders = vec![SwarmSeederNode {
        node_id: st.mesh_hub.identity.node_id.clone(),
        link_gbps: 1.0,
        rtt_ms: 0.0,
        has_complete_shard: hub_has_shard,
    }];
    for p in st.mesh_hub.registry.list_peers() {
        let has_it = p
            .system_inventory
            .as_ref()
            .is_some_and(|i| i.cached_gguf_shards.iter().any(|f| f.eq_ignore_ascii_case(file_name)));
        seeders.push(SwarmSeederNode {
            node_id: p.node.node_id,
            link_gbps: p.node.link_bandwidth_gbps.max(0.1),
            rtt_ms: p.node.rtt_ms,
            has_complete_shard: has_it,
        });
    }
    let plan = plan_p2p_blake3_shard_swarm(file_name, size_bytes, chunk_bytes, &seeders);
    Json(json!({
        "ok": true,
        "swarm_plan": plan,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn kv_autotune_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let fallback_model = tel
        .warm_residents
        .first()
        .or_else(|| tel.on_disk_models.first())
        .cloned()
        .unwrap_or_else(|| "default-local-model".to_string());
    let req = KvAutoTuneRequest {
        model_name: payload
            .get("model_name")
            .and_then(Value::as_str)
            .unwrap_or(&fallback_model)
            .to_string(),
        model_weight_gb: payload.get("model_weight_gb").and_then(Value::as_f64).unwrap_or(7.4),
        total_layers: payload.get("total_layers").and_then(Value::as_u64).unwrap_or(48) as u32,
        kv_heads: payload.get("kv_heads").and_then(Value::as_u64).unwrap_or(8) as u32,
        head_dim: payload.get("head_dim").and_then(Value::as_u64).unwrap_or(256) as u32,
        available_vram_mib: payload
            .get("available_vram_mib")
            .and_then(Value::as_u64)
            .unwrap_or(tel.total_vram_mib),
        target_context_tokens: payload
            .get("target_context_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(16_384) as u32,
        target_parallel_slots: payload
            .get("target_parallel_slots")
            .and_then(Value::as_u64)
            .unwrap_or(4) as u32,
        current_kv_quant: payload
            .get("current_kv_quant")
            .and_then(Value::as_str)
            .unwrap_or("f16")
            .to_string(),
    };
    let plan = plan_kv_quantisation_auto_tune(&req);
    Json(json!({
        "ok": true,
        "kv_plan": plan,
        "checked_at_utc": utc_now(),
    }))
}

pub(crate) async fn advisories_dismiss_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let mut dismissed_now = 0usize;
    {
        let mut patrol = st.patrol.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(id) = payload.get("advisory_id").and_then(Value::as_str) {
            patrol.dismiss_advisory(id);
            dismissed_now += 1;
        }
        if let Some(arr) = payload.get("advisory_ids").and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.as_str() {
                    patrol.dismiss_advisory(id);
                    dismissed_now += 1;
                }
            }
        }
    }
    let _ = st.ws_notify.send(());
    Json(json!({
        "ok": true,
        "dismissed_count": dismissed_now,
        "message": format!("Archived {dismissed_now} static hardware tip(s). Live incidents remain active and auto-clear when resolved."),
    }))
}

pub(crate) async fn advisories_restore_handler(State(st): State<DaemonState>) -> Json<Value> {
    let now_s = now_epoch_s();
    {
        let mut patrol = st.patrol.lock().unwrap_or_else(|p| p.into_inner());
        patrol.restore_all_advisories(now_s);
    }
    let _ = st.ws_notify.send(());
    Json(json!({
        "ok": true,
        "message": "Restored all hardware and upgrade notes.",
    }))
}

pub(crate) async fn oob_profiles_get_handler(State(st): State<DaemonState>) -> Json<Value> {
    let profiles: Vec<Value> = st
        .oob_store
        .lock()
        .map(|s| s.profiles.values().map(|p| p.redacted_json()).collect())
        .unwrap_or_default();
    let vault_dir = oob_recovery::default_oob_vault_dir(&st.oob_config_path);
    Json(json!({
        "ok": true,
        "profile_count": profiles.len(),
        "profiles": profiles,
        "secret_vault": oob_recovery::secret_vault_status_json(&vault_dir),
        "available_oob_tools": [
            "reset_local_network_adapter",
            "discover_peer_new_ip",
            "probe_reachability",
            "wake_on_lan",
            "tailscale_ping_and_route_refresh",
            "ssh_reconfigure_and_rejoin",
            "winrm_reconfigure_and_rejoin"
        ],
    }))
}

pub(crate) async fn oob_profiles_post_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    if payload.get("remove").and_then(Value::as_bool) == Some(true) {
        let node_id = payload
            .get("node_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if node_id.is_empty() {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "'node_id' is required to remove an OOB profile." })),
            );
        }
        let (existed, removed_prof, store_clone) = {
            let mut store = st.oob_store.lock().unwrap_or_else(|p| p.into_inner());
            let removed_prof = store.profiles.remove(node_id);
            let existed = removed_prof.is_some();
            (existed, removed_prof, if existed { Some(store.clone()) } else { None })
        };
        if let Some(ref prof) = removed_prof {
            let vault_dir = oob_recovery::default_oob_vault_dir(&st.oob_config_path);
            let refs: Vec<String> = [
                prof.ssh_key_vault_ref.clone(),
                prof.winrm_cred_vault_ref.clone(),
            ]
            .into_iter()
            .flatten()
            .collect();
            if !refs.is_empty() {
                let _ = tokio::task::spawn_blocking(move || {
                    for r in refs {
                        oob_recovery::delete_oob_secret(&vault_dir, &r);
                    }
                })
                .await;
            }
        }
        let save_res = if let Some(cloned) = store_clone {
            let path = st.oob_config_path.clone();
            let _guard = st.persist_lock.lock().await;
            match tokio::task::spawn_blocking(move || cloned.save(&path)).await {
                Ok(Ok(())) => Ok(existed),
                Ok(Err(e)) => Err(e),
                Err(e) => Err(format!("OOB save task failed: {e}")),
            }
        } else {
            Ok(false)
        };
        return match save_res {
            Ok(existed) => {
                let _ = st.ws_notify.send(());
                (
                    StatusCode::OK,
                    Json(json!({
                        "ok": true,
                        "removed": existed,
                        "message": if existed {
                            format!("Removed out-of-band recovery profile for '{node_id}'.")
                        } else {
                            format!("No out-of-band recovery profile existed for '{node_id}'.")
                        },
                    })),
                )
            }
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": e })),
            ),
        };
    }

    let mut profile: oob_recovery::OobPeerProfile = match serde_json::from_value(payload) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": format!("Invalid OOB profile payload: {e}") })),
            );
        }
    };
    if profile.node_id.trim().is_empty() || !oob_recovery::is_safe_ident(profile.node_id.trim()) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "'node_id' must start with an ASCII letter/digit and contain only safe identifier characters." })),
        );
    }
    if let Some(hip) = profile.host_ip.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !oob_recovery::is_safe_host_or_ip(hip) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "Invalid 'host_ip': must be a valid IP literal or hostname." })),
            );
        }
    }
    if let Some(tip) = profile.tailscale_ip.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !oob_recovery::is_safe_host_or_ip(tip) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "Invalid 'tailscale_ip': must be a valid IP literal or hostname." })),
            );
        }
    }
    if let Some(su) = profile.ssh_user.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !oob_recovery::is_safe_ssh_user(su) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "Invalid 'ssh_user': must start with alphanumeric and contain only [A-Za-z0-9._-]." })),
            );
        }
    }
    if let Some(wu) = profile.winrm_user.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !oob_recovery::is_safe_ident(wu) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "Invalid 'winrm_user': must start with alphanumeric and contain only safe identifier characters." })),
            );
        }
    }
    if let Some(kp) = profile.ssh_key_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !oob_recovery::is_safe_local_cred_file_path(kp) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "Invalid 'ssh_key_path': UNC paths, parent '..' traversal, and quotes are forbidden." })),
            );
        }
    }
    if let Some(cp) = profile.winrm_cred_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !oob_recovery::is_safe_local_cred_file_path(cp) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "Invalid 'winrm_cred_path': UNC paths, parent '..' traversal, and quotes are forbidden." })),
            );
        }
    }
    // Seal configured local SSH/WinRM credential references into the OS Credential Vault
    // (Windows DPAPI, macOS Keychain, or Linux Secret Service) before persisting oob_recovery.json.
    {
        let vault_dir = oob_recovery::default_oob_vault_dir(&st.oob_config_path);
        let nid_owned = profile.node_id.trim().to_string();
        let ssh_to_seal = profile
            .ssh_key_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let winrm_to_seal = profile
            .winrm_cred_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if ssh_to_seal.is_some() || winrm_to_seal.is_some() {
            if let Ok((ssh_ref, winrm_ref)) = tokio::task::spawn_blocking(move || {
                let s_ref = ssh_to_seal.and_then(|val| {
                    oob_recovery::oob_vault_key_id(&nid_owned, "ssh_key")
                        .ok()
                        .and_then(|k| oob_recovery::store_oob_secret(&vault_dir, &k, &val).ok())
                });
                let w_ref = winrm_to_seal.and_then(|val| {
                    oob_recovery::oob_vault_key_id(&nid_owned, "winrm_cred")
                        .ok()
                        .and_then(|k| oob_recovery::store_oob_secret(&vault_dir, &k, &val).ok())
                });
                (s_ref, w_ref)
            })
            .await
            {
                if ssh_ref.is_some() {
                    profile.ssh_key_vault_ref = ssh_ref;
                }
                if winrm_ref.is_some() {
                    profile.winrm_cred_vault_ref = winrm_ref;
                }
            }
        }
    }

    let (redacted, store_clone) = {
        let mut store = st.oob_store.lock().unwrap_or_else(|p| p.into_inner());
        // Preserve already-configured local credential paths & vault refs when updating non-secret fields from Studio
        if let Some(existing) = store.profiles.get(&profile.node_id) {
            if profile
                .ssh_key_path
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
            {
                profile.ssh_key_path = existing.ssh_key_path.clone();
            }
            if profile.ssh_key_vault_ref.is_none() {
                profile.ssh_key_vault_ref = existing.ssh_key_vault_ref.clone();
            }
            if profile
                .winrm_cred_path
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
            {
                profile.winrm_cred_path = existing.winrm_cred_path.clone();
            }
            if profile.winrm_cred_vault_ref.is_none() {
                profile.winrm_cred_vault_ref = existing.winrm_cred_vault_ref.clone();
            }
        }
        let redacted = profile.redacted_json();
        store.profiles.insert(profile.node_id.clone(), profile);
        (redacted, store.clone())
    };
    let save_res = {
        let path = st.oob_config_path.clone();
        let _guard = st.persist_lock.lock().await;
        match tokio::task::spawn_blocking(move || store_clone.save(&path)).await {
            Ok(Ok(())) => Ok(redacted),
            Ok(Err(e)) => Err(e),
            Err(e) => Err(format!("OOB save task failed: {e}")),
        }
    };
    match save_res {
        Ok(redacted) => {
            let _ = st.ws_notify.send(());
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "message": "Saved out-of-band recovery profile locally.",
                    "profile": redacted,
                })),
            )
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        ),
    }
}

