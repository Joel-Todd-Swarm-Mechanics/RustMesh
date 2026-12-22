use crate::*;
use super::patrol::persist_patrol_state_async;

pub(crate) async fn operator_config_get_handler(State(st): State<DaemonState>) -> Json<Value> {
    let cfg = st
        .patrol
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .thresholds
        .clone();
    Json(json!({ "ok": true, "thresholds": cfg }))
}

pub(crate) async fn operator_config_post_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let updated = {
        let mut p = st.patrol.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = payload.get("patrol_interval_secs").and_then(Value::as_u64) {
            p.thresholds.patrol_interval_secs = v.clamp(5, 300);
        }
        if let Some(v) = payload.get("thermal_warn_c").and_then(Value::as_u64) {
            p.thresholds.thermal_warn_c = (v as u32).clamp(40, 92);
        }
        if let Some(v) = payload.get("thermal_auto_yield_c").and_then(Value::as_u64) {
            p.thresholds.thermal_auto_yield_c = (v as u32).clamp(p.thresholds.thermal_warn_c + 1, 95);
        } else if p.thresholds.thermal_auto_yield_c <= p.thresholds.thermal_warn_c {
            p.thresholds.thermal_auto_yield_c = (p.thresholds.thermal_warn_c + 1).min(95);
        }
        if let Some(v) = payload.get("thermal_resume_c").and_then(Value::as_u64) {
            p.thresholds.thermal_resume_c = (v as u32).clamp(30, p.thresholds.thermal_auto_yield_c.saturating_sub(2));
        } else if p.thresholds.thermal_resume_c > p.thresholds.thermal_auto_yield_c.saturating_sub(2) {
            p.thresholds.thermal_resume_c = p.thresholds.thermal_auto_yield_c.saturating_sub(2).max(30);
        }
        if let Some(v) = payload.get("thermal_critical_c").and_then(Value::as_u64) {
            p.thresholds.thermal_critical_c = (v as u32).clamp(p.thresholds.thermal_auto_yield_c + 2, 99);
        } else if p.thresholds.thermal_critical_c < p.thresholds.thermal_auto_yield_c + 2 {
            p.thresholds.thermal_critical_c = (p.thresholds.thermal_auto_yield_c + 2).min(99);
        }
        if let Some(v) = payload.get("disk_low_gb").and_then(Value::as_f64) {
            p.thresholds.disk_low_gb = v.clamp(5.0, 1_000.0);
        }
        if let Some(v) = payload.get("disk_critical_gb").and_then(Value::as_f64) {
            p.thresholds.disk_critical_gb = v.clamp(2.0, p.thresholds.disk_low_gb);
        } else if p.thresholds.disk_critical_gb > p.thresholds.disk_low_gb {
            p.thresholds.disk_critical_gb = p.thresholds.disk_low_gb;
        }
        if let Some(v) = payload.get("quic_loss_warn_packets").and_then(Value::as_u64) {
            p.thresholds.quic_loss_warn_packets = v.clamp(1, 5_000);
        }
        if let Some(v) = payload.get("rtt_warn_ms").and_then(Value::as_f64) {
            p.thresholds.rtt_warn_ms = v.clamp(1.0, 2_000.0);
        }
        if let Some(v) = payload.get("auto_heal_cooldown_secs").and_then(Value::as_u64) {
            p.thresholds.auto_heal_cooldown_secs = v.clamp(10, 3_600);
        }
        if let Some(v) = payload.get("hub_vram_shield_pct").and_then(Value::as_u64) {
            p.thresholds.hub_vram_shield_pct = (v as u8).clamp(50, 95);
        }
        if let Some(v) = payload.get("escalate_after_failed_heals").and_then(Value::as_u64) {
            p.thresholds.escalate_after_failed_heals = (v as u32).clamp(1, 10);
        }
        if let Some(v) = payload.get("notification_snooze_secs").and_then(Value::as_u64) {
            p.thresholds.notification_snooze_secs = v.clamp(60, 86_400);
        }
        if let Some(v) = payload.get("auto_self_heal_enabled").and_then(Value::as_bool) {
            p.thresholds.auto_self_heal_enabled = v;
        }
        if let Some(v) = payload.get("divert_training_from_hub").and_then(Value::as_bool) {
            p.thresholds.divert_training_from_hub = v;
        }
        if let Some(v) = payload.get("mesh_advisor_enabled").and_then(Value::as_bool) {
            p.thresholds.mesh_advisor_enabled = v;
        }
        if let Some(v) = payload.get("fixer_trace_capture_enabled").and_then(Value::as_bool) {
            p.thresholds.fixer_trace_capture_enabled = v;
        }
        if let Some(v) = payload.get("mesh_advisor_model").and_then(Value::as_str) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                p.thresholds.mesh_advisor_model = trimmed.to_string();
            }
        }
        // Optional embedded `freetoken` experimental settings update
        if let Some(ft_obj) = payload.get("freetoken") {
            apply_freetoken_config_patch(&mut p.thresholds.freetoken, ft_obj);
        }
        // Reset Hub action cooldown on explicit operator guardrail update so new thermal/VRAM rules enforce immediately.
        p.last_action_epoch_by_node.remove(&st.mesh_hub.identity.node_id);
        let serialized = serde_json::to_string_pretty(&*p).ok();
        (p.thresholds.clone(), serialized)
    };
    if let Some(txt) = updated.1 {
        persist_patrol_state_async(&st, txt).await;
    }
    let updated = updated.0;
    let _ = st.ws_notify.send(());
    // Immediately re-evaluate patrol rules so updated thresholds enforce within milliseconds!
    let st_bg = st.clone();
    tokio::spawn(async move {
        let _ = execute_patrol_cycle_async(&st_bg).await;
        let _ = st_bg.ws_notify.send(());
    });
    Json(json!({
        "ok": true,
        "message": format!("Enforced Fleet Operator guardrails (patrol={}s, auto_self_heal={}, divert_training={}, vram_shield={}%, thermal={}/{}/{}/{}C, disk={}/{}GB)",
            updated.patrol_interval_secs, updated.auto_self_heal_enabled, updated.divert_training_from_hub, updated.hub_vram_shield_pct, updated.thermal_warn_c, updated.thermal_auto_yield_c, updated.thermal_resume_c, updated.thermal_critical_c, updated.disk_low_gb, updated.disk_critical_gb),
        "thresholds": updated
    }))
}

pub(crate) fn apply_freetoken_config_patch(
    cfg: &mut rustmesh_core::FreeTokenExperimentalConfig,
    patch: &Value,
) {
    if let Some(v) = patch.get("experimental_enabled").and_then(Value::as_bool) {
        cfg.experimental_enabled = v;
    }
    if let Some(v) = patch.get("default_moe_strategy").and_then(Value::as_str) {
        cfg.default_moe_strategy = v.trim().to_string();
    }
    if let Some(v) = patch.get("memory_ratio").and_then(Value::as_f64) {
        cfg.memory_ratio = v as f32;
    }
    if let Some(v) = patch.get("host_ram_reserve_gb").and_then(Value::as_f64) {
        cfg.host_ram_reserve_gb = v as f32;
    }
    if let Some(v) = patch.get("kv_reserve_tokens").and_then(Value::as_u64) {
        cfg.kv_reserve_tokens = v as u32;
    }
    if let Some(v) = patch.get("loopback_port").and_then(Value::as_u64) {
        if let Ok(p) = u16::try_from(v) {
            cfg.loopback_port = p;
        }
    }
    if let Some(v) = patch.get("wsl_bridge_enabled").and_then(Value::as_bool) {
        cfg.wsl_bridge_enabled = v;
    }
    if let Some(v) = patch.get("wsl_distro").and_then(Value::as_str) {
        cfg.wsl_distro = v.trim().to_string();
    }
    if let Some(v) = patch.get("auto_spec_sidecar").and_then(Value::as_bool) {
        cfg.auto_spec_sidecar = v;
    }
    if let Some(v) = patch.get("auto_host_embed_low_vram").and_then(Value::as_bool) {
        cfg.auto_host_embed_low_vram = v;
    }
    if let Some(v) = patch.get("enable_prefill_hit_d2d").and_then(Value::as_bool) {
        cfg.enable_prefill_hit_d2d = v;
    }
    if let Some(v) = patch.get("enable_timings_and_cache_report").and_then(Value::as_bool) {
        cfg.enable_timings_and_cache_report = v;
    }
    if let Some(v) = patch.get("release_stage").and_then(Value::as_str) {
        cfg.release_stage = v.trim().to_ascii_lowercase();
    }
    if let Some(v) = patch.get("kv_cache_dtype").and_then(Value::as_str) {
        cfg.kv_cache_dtype = v.trim().to_ascii_lowercase();
    }
    if let Some(v) = patch.get("tp_size").and_then(Value::as_u64) {
        cfg.tp_size = v as u8;
    }
    if let Some(v) = patch.get("native_windows_qstar_fallback").and_then(Value::as_bool) {
        cfg.native_windows_qstar_fallback = v;
    }
    cfg.clamp_safe();
}

pub(crate) async fn freetoken_config_get_handler(State(st): State<DaemonState>) -> Json<Value> {
    let cfg = st
        .patrol
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .thresholds
        .freetoken
        .clone();
    let is_exp = cfg.release_stage != "ga";
    Json(json!({
        "ok": true,
        "experimental": is_exp,
        "release_stage": cfg.release_stage,
        "notice": if is_exp {
            "Experimental integration (FlashML-org/FreeToken, Apache-2.0, arXiv:2608.16157). Notice will be removed after community hardware sign-off."
        } else {
            "General Availability (GA) active for FreeToken q* bandwidth-adaptive MoE co-execution."
        },
        "config": cfg,
    }))
}

pub(crate) async fn freetoken_config_post_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let (cfg, serialized) = {
        let mut p = st.patrol.lock().unwrap_or_else(|e| e.into_inner());
        if payload.get("reset_to_default").and_then(Value::as_bool) == Some(true) {
            p.thresholds.freetoken = rustmesh_core::FreeTokenExperimentalConfig::default();
        } else {
            let patch = payload.get("config").unwrap_or(&payload);
            apply_freetoken_config_patch(&mut p.thresholds.freetoken, patch);
        }
        let ser = serde_json::to_string_pretty(&*p).ok();
        (p.thresholds.freetoken.clone(), ser)
    };
    if let Some(txt) = serialized {
        persist_patrol_state_async(&st, txt).await;
    }
    let _ = st.ws_notify.send(());
    let is_exp = cfg.release_stage != "ga";
    Json(json!({
        "ok": true,
        "experimental": is_exp,
        "release_stage": cfg.release_stage,
        "message": format!(
            "Saved FreeToken settings (stage={}, enabled={}, strategy={}, ratio={:.2}, ram_reserve={:.1} GB, kv_dtype={}, tp={})",
            cfg.release_stage,
            cfg.experimental_enabled,
            cfg.default_moe_strategy,
            cfg.memory_ratio,
            cfg.host_ram_reserve_gb,
            cfg.kv_cache_dtype,
            cfg.tp_size
        ),
        "config": cfg,
    }))
}

pub(crate) async fn device_training_overrides_get_handler(State(st): State<DaemonState>) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let peers = st.mesh_hub.registry.list_peers();
    let op_thresh = st
        .patrol
        .lock()
        .map(|p| p.thresholds.clone())
        .unwrap_or_default();
    let hub_pol = rustmesh_core::resolve_device_training_policy(
        &op_thresh,
        &st.mesh_hub.identity.node_id,
        &tel.gpu_device_name,
        tel.total_vram_mib,
        std::env::consts::OS,
        true,
    );
    let mut devices = vec![json!({
        "node_id": st.mesh_hub.identity.node_id,
        "display_name": "Primary Hub",
        "role": "hub",
        "gpu_model": tel.gpu_device_name,
        "total_vram_mib": tel.total_vram_mib,
        "policy": hub_pol,
    })];
    for p in peers {
        let pol = rustmesh_core::resolve_device_training_policy(
            &op_thresh,
            &p.node.node_id,
            &p.node.gpu_model,
            p.node.total_vram_or_uma_mib,
            &p.node.os_family,
            false,
        );
        devices.push(json!({
            "node_id": p.node.node_id,
            "display_name": rustmesh_core::friendly_node_display_name(&p.node.node_id, &p.node.hostname),
            "role": "peer",
            "gpu_model": p.node.gpu_model,
            "total_vram_mib": p.node.total_vram_or_uma_mib,
            "policy": pol,
        }));
    }
    Json(json!({
        "ok": true,
        "divert_training_from_hub": op_thresh.divert_training_from_hub,
        "stored_overrides": op_thresh.device_training_overrides,
        "effective_devices": devices,
    }))
}

pub(crate) async fn device_training_overrides_post_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Response {
    let node_id = payload
        .get("node_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if node_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "node_id is required"})),
        )
            .into_response();
    }
    let reset = payload
        .get("reset_to_default")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let (target_gpu_model, target_vram_mib, target_os_family) = if node_id == st.mesh_hub.identity.node_id || node_id.eq_ignore_ascii_case("hub") {
        let tel = st.telemetry_rx.borrow().clone();
        (tel.gpu_device_name, tel.total_vram_mib, std::env::consts::OS.to_string())
    } else if let Some(peer) = st
        .mesh_hub
        .registry
        .list_peers()
        .into_iter()
        .find(|p| p.node.node_id == node_id)
    {
        (
            peer.node.gpu_model,
            peer.node.total_vram_or_uma_mib,
            peer.node.os_family,
        )
    } else {
        (String::new(), 0, std::env::consts::OS.to_string())
    };
    let (result_json, serialized_opt) = {
        let mut p = st.patrol.lock().unwrap_or_else(|e| e.into_inner());
        if reset {
            p.thresholds.device_training_overrides.remove(&node_id);
            let serialized = serde_json::to_string_pretty(&*p).ok();
            (
                json!({
                    "ok": true,
                    "node_id": node_id,
                    "reset_to_default": true,
                    "message": format!("Cleared custom training override for '{node_id}'; hardware-safe default restored."),
                }),
                serialized,
            )
        } else {
            let mut pol = p
                .thresholds
                .device_training_overrides
                .get(&node_id)
                .cloned()
                .unwrap_or_else(|| {
                    rustmesh_core::default_device_training_policy(
                        &node_id,
                        &target_gpu_model,
                        target_vram_mib,
                        &target_os_family,
                    )
                });
            if let Some(v) = payload.get("allow_training").and_then(Value::as_bool) {
                pol.allow_training = v;
            }
            if let Some(v) = payload.get("max_training_vram_pct").and_then(Value::as_u64) {
                pol.max_training_vram_pct = v as u8;
            }
            if let Some(v) = payload.get("thermal_pause_c").and_then(Value::as_u64) {
                pol.thermal_pause_c = v as u32;
            }
            if let Some(v) = payload.get("thermal_resume_c").and_then(Value::as_u64) {
                pol.thermal_resume_c = v as u32;
            }
            if let Some(v) = payload.get("overnight_only").and_then(Value::as_bool) {
                pol.overnight_only = v;
            }
            if let Some(v) = payload.get("max_batch_size_override").and_then(Value::as_u64) {
                pol.max_batch_size_override = Some(v as u32);
            }
            if let Some(v) = payload.get("notes").and_then(Value::as_str) {
                pol.notes = v.trim().to_string();
            }
            pol.node_id = node_id.clone();
            pol.user_overridden = true;
            pol.clamp_safe();
            p.thresholds
                .device_training_overrides
                .insert(node_id.clone(), pol.clone());
            let serialized = serde_json::to_string_pretty(&*p).ok();
            (
                json!({
                    "ok": true,
                    "node_id": node_id,
                    "policy": pol,
                    "message": format!(
                        "Saved per-device training override for '{}': allow={}, max_vram={}%, thermal={}/{}C",
                        pol.node_id, pol.allow_training, pol.max_training_vram_pct, pol.thermal_pause_c, pol.thermal_resume_c
                    ),
                }),
                serialized,
            )
        }
    };
    if let Some(txt) = serialized_opt {
        persist_patrol_state_async(&st, txt).await;
    }
    let _ = st.ws_notify.send(());
    (StatusCode::OK, Json(result_json)).into_response()
}

