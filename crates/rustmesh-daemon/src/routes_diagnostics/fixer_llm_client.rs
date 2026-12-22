use crate::*;

/// Mints a fresh multi-route signed join ticket file across all active Hub IPv4 interfaces
/// (LAN, Direct Ethernet, Tailscale, custom subnets) so OOB recovery can reconfigure & rejoin peers.
pub(crate) fn build_fresh_multi_route_ticket_file(st: &DaemonState) -> String {
    let port = st.mesh_hub.local_addr.port();
    let mut lines = vec![
        "# RustMesh auto-refreshed multi-route signed join ticket (minted by Fleet Health Monitor)".to_string(),
    ];
    let mut seen = std::collections::BTreeSet::<String>::new();
    for sa in st.mesh_hub.bound_addrs() {
        if let SocketAddr::V4(v4) = sa {
            if !v4.ip().is_loopback() && !v4.ip().is_unspecified() {
                let s = format!("{}:{port}", v4.ip());
                if seen.insert(s.clone()) {
                    if let Ok(enc) = st.mesh_hub.issue_join_ticket(Some(&s), 2_592_000).encode() {
                        lines.push(enc);
                    }
                }
            }
        }
    }
    if lines.len() == 1 {
        if let Ok(enc) = st.mesh_hub.issue_join_ticket(None, 2_592_000).encode() {
            lines.push(enc);
        }
    }
    lines.join("\n")
}

/// Extracts approximate parameter count in billions (e.g. `"1.7b"` -> `Some(1.7)`, `"35b"` -> `Some(35.0)`)
/// dynamically from any model identifier without hardcoding vendor or model family names.
fn extract_dynamic_param_billions(low: &str) -> Option<f32> {
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric() && c != '.') {
        if let Some(num_str) = tok.strip_suffix('b') {
            if !num_str.is_empty() && num_str.chars().all(|c| c.is_ascii_digit() || c == '.') {
                if let Ok(val) = num_str.parse::<f32>() {
                    if (0.1..=2000.0).contains(&val) {
                        return Some(val);
                    }
                }
            }
        }
    }
    None
}

/// Ranks candidate models for the Autonomous Fleet Fixer purely by dynamic role & parameter-size
/// metadata (zero hardcoded vendor/brand lists; lower score = higher priority; prefers compact
/// `<4B` low-VRAM models ahead of heavy `12B+` models when `"auto"` is selected).
pub(crate) fn rank_fixer_model_priority(model: &str, configured_model: &str) -> u8 {
    let low = model.to_ascii_lowercase();
    let cfg = configured_model.trim().to_ascii_lowercase();
    let cfg_is_auto = cfg.is_empty() || cfg == "auto" || cfg == "rustmesh-auto";
    if !cfg_is_auto && low == cfg {
        return 0;
    }
    if low.contains("operator-small") || low.contains("rustmesh-operator") {
        return 1;
    }
    let is_uncensored_chat_tune = low.contains("uncensored")
        || low.contains("aggressive")
        || low.contains("heretic")
        || low.contains("abliterated")
        || low.contains("roleplay");
    if is_uncensored_chat_tune {
        return 6;
    }
    match extract_dynamic_param_billions(&low) {
        Some(b) if b <= 4.2 => 2,  // Compact low-VRAM models (0.5B - 4B) preferred first!
        Some(b) if b <= 10.0 => 3, // Medium 4B - 10B models
        Some(_) => 4,              // Larger 12B+ models (used only if already warm)
        None => 4,
    }
}

/// Collects an ordered failover list of `(chat_completions_url, node_id, model_id)` targets
/// across healthy remote peers, managed RustMesh workers, and local upstream residents.
pub(super) fn collect_fixer_llm_targets(
    st: &DaemonState,
    exclude_node_id: Option<&str>,
    configured_model: &str,
) -> Vec<(String, String, String)> {
    let mut ranked: Vec<(u8, u8, String, String, String)> = Vec::new();
    let peers = st.mesh_hub.registry.list_peers();
    for p in &peers {
        if exclude_node_id.is_some_and(|ex| ex == p.node.node_id) {
            continue;
        }
        if p.last_http_tunnel_error.is_some() {
            continue;
        }
        let Some(base) = p.local_openai_tunnel_base_url.as_deref() else {
            continue;
        };
        let url = format!("{}/chat/completions", base.trim_end_matches('/'));
        for m in &p.node.warm_models {
            if m.to_ascii_lowercase().contains("embed") {
                continue;
            }
            let score = rank_fixer_model_priority(m, configured_model);
            ranked.push((score, 0, url.clone(), p.node.node_id.clone(), m.clone()));
        }
    }
    let hub_shielded = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false)
        || st
            .patrol
            .lock()
            .map(|p| p.is_node_thermally_latched(&st.mesh_hub.identity.node_id))
            .unwrap_or(false);
    if let Ok(mut sup) = st.supervisor.lock() {
        for w in sup.list_workers() {
            if hub_shielded && w.uses_local_hub_gpu {
                continue;
            }
            if w.ready && w.alive && !w.served_model_alias.to_ascii_lowercase().contains("embed") {
                let url = format!("{}/chat/completions", w.base_url.trim_end_matches('/'));
                let selected = configured_model.trim();
                let file_matches = std::path::Path::new(&w.resolved_model)
                    .file_name().and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(selected));
                let score = if w.resolved_model.eq_ignore_ascii_case(selected) || file_matches {
                    0
                } else {
                    rank_fixer_model_priority(&w.served_model_alias, configured_model)
                };
                ranked.push((score, 1, url, w.worker_id, w.served_model_alias));
            }
        }
    }
    if !hub_shielded {
        let tel = st.telemetry_rx.borrow().clone();
        let hub_url = format!("{}/chat/completions", st.upstream_openai_base.trim_end_matches('/'));
        for m in &tel.warm_residents {
            if m.to_ascii_lowercase().contains("embed") {
                continue;
            }
            let score = rank_fixer_model_priority(m, configured_model);
            ranked.push((
                score,
                2,
                hub_url.clone(),
                st.mesh_hub.identity.node_id.clone(),
                m.clone(),
            ));
        }
    }
    ranked.sort_by_key(|(model_pri, loc_pri, _, _, _)| (*model_pri, *loc_pri));
    let cfg_trim = configured_model.trim().to_ascii_lowercase();
    let has_exact_pin = !cfg_trim.is_empty()
        && cfg_trim != "auto"
        && cfg_trim != "rustmesh-auto";
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for (pri, _, url, nid, mdl) in ranked {
        if has_exact_pin && pri > 0 {
            continue;
        }
        if seen.insert((url.clone(), mdl.clone())) {
            out.push((url, nid, mdl));
            if out.len() >= 3 {
                break;
            }
        }
    }
    out
}

/// Resolves warm Fixer targets or wakes a compact (`<= 8B`, up to `9.0 GiB` e.g. `1.7B`, `4B`, or `8B`)
/// local GGUF on demand with a short `180s` (3-minute) idle TTL so the AI Fixer consumes **`0 MiB` VRAM**
/// during normal healthy cluster operation and NEVER hijacks a heavy `26B+` chat model unless the user
/// explicitly pinned that `26B+` model.
pub(crate) async fn collect_or_wake_fixer_llm_targets(
    st: &DaemonState,
    exclude_node_id: Option<&str>,
    configured_model: &str,
) -> Vec<(String, String, String)> {
    let warm = collect_fixer_llm_targets(st, exclude_node_id, configured_model);
    let cfg_trim = configured_model.trim().to_string();
    let is_auto = cfg_trim.is_empty()
        || cfg_trim.eq_ignore_ascii_case("auto")
        || cfg_trim.eq_ignore_ascii_case("rustmesh-auto");

    // Check whether `warm` already satisfies the request WITHOUT hijacking a heavy >10B (e.g. 26B) model:
    // - Explicit pin (`!is_auto`): return immediately ONLY if that exact pinned model is already warm (`pri == 0`).
    // - Auto (`is_auto`): return immediately ONLY if a compact `<= 9B` model (`pri <= 3`) is already warm;
    //   if only a massive `12B-284B` model is warm, try waking a compact `1.7B-8B` specialist first!
    let warm_satisfies_without_heavy_hijack = if !is_auto {
        // Explicit selections were already filtered by alias or resolved file.
        !warm.is_empty()
    } else {
        warm.iter()
            .any(|(_, _, m)| rank_fixer_model_priority(m, "auto") <= 3)
    };
    if warm_satisfies_without_heavy_hijack {
        return warm;
    }

    let hub_shielded = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false)
        || st
            .patrol
            .lock()
            .map(|p| p.is_node_thermally_latched(&st.mesh_hub.identity.node_id))
            .unwrap_or(false);
    if hub_shielded {
        return warm;
    }
    let safe_vram_mib = st.telemetry_rx.borrow().wddm_safe_allocatable_mib;
    if safe_vram_mib < 2_100 {
        return warm;
    }

    let cfg_for_lookup = cfg_trim.clone();
    let candidate_gguf = tokio::task::spawn_blocking(move || -> Option<(String, u64, String)> {
        // Max on-demand wake budget: 9,216 MiB (~9.0 GiB) covers 1.7B Q8_0 (2.0 GiB), 4B Q4/Q8 (2.9-7.8 GiB), and 8B Q4/Q6 (4.7-7.2 GiB).
        const MAX_ON_DEMAND_FIXER_MIB: u64 = 9_216;
        if !is_auto {
            if let Ok(resolved) = crate::process_supervisor::resolve_gguf_model_path(&cfg_for_lookup) {
                let sz_mib = (std::fs::metadata(&resolved).ok()?.len() / 1_048_576)
                    .saturating_add(380);
                if sz_mib <= MAX_ON_DEMAND_FIXER_MIB {
                    return Some((resolved, sz_mib, cfg_for_lookup));
                }
            }
            // An unavailable explicit selection must never wake a different
            // model while advertising the requested alias.
            return None;
        }
        for preset in [
            "rustmesh-operator-small",
            "rustmesh-operator-4b",
            "rustmesh-operator-8b",
        ] {
            if let Ok(resolved) = crate::process_supervisor::resolve_gguf_model_path(preset) {
                let sz_mib = std::fs::metadata(&resolved)
                    .map(|m| (m.len() / 1_048_576).saturating_add(380))
                    .unwrap_or(2_048);
                if sz_mib <= MAX_ON_DEMAND_FIXER_MIB {
                    return Some((resolved, sz_mib, preset.to_string()));
                }
            }
        }
        None
    })
    .await
    .ok()
    .flatten();

    let Some((gguf_path, est_vram_mib, resolved_alias)) = candidate_gguf else {
        return warm;
    };
    if safe_vram_mib < est_vram_mib.saturating_add(512) {
        return warm;
    }

    let alias = if is_auto { resolved_alias } else { cfg_trim };
    let req = crate::process_supervisor::SpawnWorkerRequest {
        worker_id: "rustmesh-ephemeral-fixer".to_string(),
        engine: "llama_server".to_string(),
        model: gguf_path,
        served_model_alias: Some(alias.clone()),
        context_tokens: Some(4_096),
        parallel_slots: Some(1),
        n_gpu_layers: Some(999),
        estimated_vram_mib: Some(est_vram_mib),
        idle_ttl_secs: Some(180), // Auto-unloads back to 0 MiB VRAM after 3 min idle!
        keep_warm: Some(false),
        wait_ready: Some(true),
        ready_timeout_secs: Some(25),
        ..Default::default()
    };
    let sup = Arc::clone(&st.supervisor);
    let spawned = tokio::task::spawn_blocking(move || {
        crate::process_supervisor::RealProcessSupervisor::spawn_worker_lock_minimized(
            &sup,
            &req,
            safe_vram_mib,
        )
    })
    .await
    .ok()
    .and_then(|r| r.ok());

    if let Some((summary, _, pending_guard)) = spawned {
        if pending_guard.wait(&st.http_client, 25)
        .await
        .is_ok() && pending_guard.mark_ready_and_disarm(None)
        {
            let url = format!("{}/chat/completions", summary.base_url.trim_end_matches('/'));
            return vec![(url, summary.worker_id, summary.served_model_alias)];
        }
        // `pending_guard` drops here on timeout/error and cleans up the unready fixer process!
    }
    warm
}

pub(super) enum FixerLlmCallResult {
    ValidJson {
        raw: String,
        model: String,
        node_id: String,
        elapsed_ms: u64,
    },
    UnstructuredReply {
        raw: String,
        model: String,
        node_id: String,
        elapsed_ms: u64,
    },
    HttpErr(u16, String),
    Unreachable,
}

pub(super) async fn invoke_fixer_llm_structured(
    client: &reqwest::Client,
    targets: &[(String, String, String)],
    prompt: &str,
    max_tokens: u32,
) -> FixerLlmCallResult {
    if max_tokens == 0 {
        return FixerLlmCallResult::Unreachable;
    }
    let mut last_unstructured: Option<(String, String, String, u64)> = None;
    let mut last_http: Option<(u16, String)> = None;
    let overall_deadline = Instant::now() + Duration::from_secs(40);

    for (target_url, target_node, chosen_model) in targets {
        if Instant::now() >= overall_deadline {
            break;
        }
        for use_json_mode in [true, false] {
            let remaining = overall_deadline.saturating_duration_since(Instant::now());
            if remaining < Duration::from_secs(2) {
                break;
            }
            let req_timeout = remaining.min(Duration::from_secs(20));
            let mut body = json!({
                "model": chosen_model,
                "messages": [
                    {"role": "system", "content": rustmesh_core::OPERATOR_FIXER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "chat_template_kwargs": { "enable_thinking": false },
                "reasoning_effort": "none"
            });
            if use_json_mode {
                if let Some(obj) = body.as_object_mut() {
                    obj.insert("response_format".into(), json!({"type": "json_object"}));
                }
            }
            let t0 = Instant::now();
            let resp = client
                .post(target_url)
                .timeout(req_timeout)
                .header("x-rustmesh-project", "rustmesh-fleet-operator")
                .header("x-rustmesh-priority", "tier0_realtime")
                .header("x-rustmesh-no-cache", "1")
                .json(&body)
                .send()
                .await;
            match resp {
                Ok(r) if r.status().is_success() => {
                    if let Ok(val) = r.json::<Value>().await {
                        let elapsed_ms = t0.elapsed().as_millis() as u64;
                        if val.get("error").is_some_and(|v| !v.is_null())
                            || val.pointer("/choices/0/finish_reason").and_then(Value::as_str) != Some("stop")
                        {
                            // A truncated or rejected response cannot authorise
                            // a repair, even when its prefix contains valid JSON.
                            last_http = Some((502, chosen_model.clone()));
                            break;
                        }
                        let raw_content = val
                            .pointer("/choices/0/message/content")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty());
                        if let Some(raw) = raw_content {
                            let bounded: String = raw.chars().take(4_096).collect();
                            let has_structured = SystemOwnerPatrolEngine::parse_llm_fixer_safe_action(&bounded).0.is_some()
                                || SystemOwnerPatrolEngine::parse_llm_fixer_explicit_abstain(&bounded);
                            if has_structured {
                                return FixerLlmCallResult::ValidJson {
                                    raw: bounded,
                                    model: chosen_model.clone(),
                                    node_id: target_node.clone(),
                                    elapsed_ms,
                                };
                            }
                            let already_valid_json = serde_json::from_str::<Value>(&bounded).is_ok();
                            last_unstructured = Some((
                                bounded.chars().take(600).collect(),
                                chosen_model.clone(),
                                target_node.clone(),
                                elapsed_ms,
                            ));
                            // Bounded 1-shot JSON repair turn: if a general-purpose local model
                            // replied in prose instead of compact JSON, ask it once to format its
                            // own diagnosis into the exact schema before falling back.
                            if !already_valid_json
                                && overall_deadline.saturating_duration_since(Instant::now()) >= Duration::from_secs(6)
                            {
                                let repair_timeout = overall_deadline
                                    .saturating_duration_since(Instant::now())
                                    .min(Duration::from_secs(10));
                                let repair_body = json!({
                                    "model": chosen_model,
                                    "messages": [
                                        {"role": "system", "content": rustmesh_core::OPERATOR_FIXER_SYSTEM_PROMPT},
                                        {"role": "user", "content": prompt},
                                        {"role": "assistant", "content": bounded.chars().take(800).collect::<String>()},
                                        {"role": "user", "content": "Format your answer above as ONE compact JSON object ONLY with keys \"action\", \"diagnosis\", \"recovery_step\", and \"confidence\" (0.0-1.0). No markdown, no extra words."}
                                    ],
                                    "max_tokens": max_tokens.min(256),
                                    "temperature": 0.0,
                                    "chat_template_kwargs": { "enable_thinking": false },
                                    "reasoning_effort": "none"
                                });
                                if let Ok(rep_r) = client
                                    .post(target_url)
                                    .timeout(repair_timeout)
                                    .header("x-rustmesh-project", "rustmesh-fleet-operator")
                                    .header("x-rustmesh-priority", "tier0_realtime")
                                    .header("x-rustmesh-no-cache", "1")
                                    .json(&repair_body)
                                    .send()
                                    .await
                                {
                                    if rep_r.status().is_success() {
                                        if let Ok(rv) = rep_r.json::<Value>().await {
                                            if rv.get("error").is_some_and(|v| !v.is_null())
                                                || rv.pointer("/choices/0/finish_reason").and_then(Value::as_str) != Some("stop")
                                            {
                                                last_http = Some((502, chosen_model.clone()));
                                                break;
                                            }
                                            if let Some(rep_raw) = rv
                                                .pointer("/choices/0/message/content")
                                                .and_then(Value::as_str)
                                                .map(str::trim)
                                                .filter(|s| !s.is_empty())
                                            {
                                                let rep_bounded: String = rep_raw.chars().take(4_096).collect();
                                                let rep_ok = SystemOwnerPatrolEngine::parse_llm_fixer_safe_action(&rep_bounded).0.is_some()
                                                    || SystemOwnerPatrolEngine::parse_llm_fixer_explicit_abstain(&rep_bounded);
                                                if rep_ok {
                                                    return FixerLlmCallResult::ValidJson {
                                                        raw: rep_bounded,
                                                        model: chosen_model.clone(),
                                                        node_id: target_node.clone(),
                                                        elapsed_ms: t0.elapsed().as_millis() as u64,
                                                    };
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            // Only retry plain mode if the model failed to emit valid JSON at all;
                            // if it emitted valid JSON with an unrecognized action name, stop wasting calls.
                            if use_json_mode && !already_valid_json {
                                continue;
                            }
                        } else if use_json_mode {
                            continue;
                        }
                    } else if use_json_mode {
                        continue;
                    }
                    break;
                }
                Ok(r) => {
                    let code = r.status().as_u16();
                    last_http = Some((code, chosen_model.clone()));
                    if use_json_mode && (code == 400 || code == 422) {
                        continue;
                    }
                    break;
                }
                Err(_) => {
                    break;
                }
            }
        }
    }

    if let Some((raw, model, node_id, elapsed_ms)) = last_unstructured {
        FixerLlmCallResult::UnstructuredReply {
            raw,
            model,
            node_id,
            elapsed_ms,
        }
    } else if let Some((code, model)) = last_http {
        FixerLlmCallResult::HttpErr(code, model)
    } else {
        FixerLlmCallResult::Unreachable
    }
}

/// Closed-loop post-action verification: after dispatching an OOB recovery action
/// (SSH, WinRM, Wake-on-LAN, local NIC reset, Tailscale refresh), verify whether the
/// peer ACTUALLY rejoined the encrypted QUIC mesh cleanly with usable VRAM and zero
/// tunnel errors - never trusting remote stdout echo alone!
pub(super) async fn verify_peer_rejoined_within(st: &DaemonState, node_id: &str, max_wait_ms: u64) -> bool {
    let deadline = Instant::now() + Duration::from_millis(max_wait_ms);
    loop {
        let is_back = st
            .mesh_hub
            .registry
            .list_peers()
            .iter()
            .any(|p| {
                p.node.node_id == node_id
                    && p.last_tunnel_error.is_none()
                    && p.last_rpc_tunnel_error.is_none()
                    && p.last_http_tunnel_error.is_none()
                    && (p.node.total_vram_or_uma_mib == 0 || p.node.usable_vram_mib > 0)
            });
        if is_back {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(1000)).await;
    }
}

/// Selects the next eligible endpoint needing LLM Fixer intervention, filtering out nodes
/// currently inside their per-node backoff window BEFORE ranking so one long-offline peer
/// (e.g. a turned-off laptop on 30-min backoff) can NEVER starve another peer that just dropped.
pub(crate) fn select_next_fixer_candidate<'a>(
    beliefs: &'a [rustmesh_core::ActiveInferenceEndpointBelief],
    patrol: &SystemOwnerPatrolEngine,
    now_s: u64,
) -> Option<&'a rustmesh_core::ActiveInferenceEndpointBelief> {
    let advisor_enabled = patrol.thresholds.mesh_advisor_enabled;
    beliefs
        .iter()
        .filter(|b| {
            let is_dropout =
                b.role == "peer_offline" || b.recommended_action == "trigger_llm_dropout_fixer";
            let is_stalled = b
                .surprise_drivers
                .iter()
                .any(|d| d == "endpoint_stopped_contributing");
            let is_dropout_or_stall = is_dropout
                || is_stalled
                || b.surprise_drivers
                    .iter()
                    .any(|d| d.starts_with("endpoint_dropped_out:"));
            let is_unresolved_fault = b.variational_free_energy >= 2.5
                && !b.counterfactual_approved
                && !b.counterfactual_safety_verdict.contains("BLOCKED_COOLDOWN");
            if !(is_dropout_or_stall || is_unresolved_fault) {
                return false;
            }
            if !advisor_enabled && !is_dropout {
                return false;
            }
            let prior_fails = patrol
                .failed_heals_by_node
                .get(&b.node_id)
                .copied()
                .unwrap_or(0);
            let base_cooldown_s: u64 = if is_dropout || is_stalled { 90 } else { 120 };
            let backoff_mult = 1u64.checked_shl(prior_fails.min(5)).unwrap_or(32);
            let cooldown_s = base_cooldown_s.saturating_mul(backoff_mult).min(1800);
            if let Some(&last_s) = patrol.last_advisor_epoch_by_node.get(&b.node_id) {
                if now_s.saturating_sub(last_s) < cooldown_s {
                    return false;
                }
            }
            true
        })
        .max_by(|a, b| {
            let fa = patrol.failed_heals_by_node.get(&a.node_id).copied().unwrap_or(0);
            let fb = patrol.failed_heals_by_node.get(&b.node_id).copied().unwrap_or(0);
            let la = patrol.last_advisor_epoch_by_node.get(&a.node_id).copied().unwrap_or(0);
            let lb = patrol.last_advisor_epoch_by_node.get(&b.node_id).copied().unwrap_or(0);
            a.variational_free_energy
                .total_cmp(&b.variational_free_energy)
                .then_with(|| fb.cmp(&fa)) // fewer prior fails wins (fresh dropout first)
                .then_with(|| lb.cmp(&la)) // oldest advisor run wins (round-robin fairness)
        })
}

