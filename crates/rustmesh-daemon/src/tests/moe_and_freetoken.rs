use super::*;
use crate::*;

#[tokio::test]
async fn three_tier_nvme_moe_plan_and_magnitude_loopback_proxy_work_end_to_end() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Spawn a mock loopback Magnitude 3-tier NVMe engine (`/health` + `/inference/v1/*`)
    let mag_hits = Arc::new(AtomicUsize::new(0));
    let mag_hits_route = Arc::clone(&mag_hits);
    let mag_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/inference/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{"id": "qwen3-235b-a22b-nvme-dynamic", "object": "model"}]
                }))
            }),
        )
        .route(
            "/inference/v1/chat/completions",
            post(move |Json(req): Json<Value>| {
                let hits = Arc::clone(&mag_hits_route);
                async move {
                    hits.fetch_add(1, Ordering::Relaxed);
                    let mdl = req
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    Json(json!({
                        "id": "chatcmpl-mag-3tier",
                        "object": "chat.completion",
                        "model": mdl,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "3-tier NVMe MoE streamed cleanly"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}
                    }))
                }
            }),
        );
    let mag_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mag_port = mag_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(mag_listener, mag_app).await;
    });

    let (addr, client) = spawn_test_daemon().await;

    // 2. Verify discrete PCIe 3-tier plan vs UMA-safe 2-tier (zero warm-RAM swap double-count) plan
    let discrete_plan: Value = client
        .post(format!("http://{addr}/v1/rustmesh/moe/three-tier-plan"))
        .json(&json!({
            "model_id": "Qwen3-235B-A22B-Q4",
            "total_model_gb": 132.0,
            "active_params_b": 22.0,
            "total_params_b": 235.0,
            "pooled_usable_vram_gb": 20.0,
            "system_ram_budget_gb": 48.0,
            "nvme_free_gb": 250.0,
            "nvme_read_gbps": 7.0,
            "unified_memory_architecture": false
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(discrete_plan["ok"], json!(true));
    assert_eq!(discrete_plan["plan"]["feasible"], json!(true));
    assert!(discrete_plan["plan"]["warm_ram_tier_gb"].as_f64().unwrap() > 10.0);
    assert!(discrete_plan["plan"]["nvme_tier_gb"].as_f64().unwrap() > 50.0);

    let uma_plan: Value = client
        .post(format!("http://{addr}/v1/rustmesh/moe/three-tier-plan"))
        .json(&json!({
            "model_id": "Qwen3-235B-A22B-Q4",
            "total_model_gb": 132.0,
            "active_params_b": 22.0,
            "total_params_b": 235.0,
            "pooled_usable_vram_gb": 96.0,
            "system_ram_budget_gb": 96.0,
            "nvme_free_gb": 250.0,
            "nvme_read_gbps": 7.4,
            "unified_memory_architecture": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(uma_plan["ok"], json!(true));
    assert_eq!(uma_plan["plan"]["unified_memory_architecture"], json!(true));
    assert_eq!(
        uma_plan["plan"]["warm_ram_tier_gb"].as_f64().unwrap(),
        0.0,
        "UMA nodes must never double-count shared physical RAM as a separate warm DRAM tier"
    );

    // 3. Attach live loopback Magnitude server WITHOUT specifying a model name -> must dynamically adopt
    //    `qwen3-235b-a22b-nvme-dynamic` from `/inference/v1/models` and route `/v1/chat/completions`!
    let attach: Value = client
        .post(format!("http://{addr}/v1/rustmesh/engines/magnitude/serve"))
        .json(&json!({ "port": mag_port }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(attach["ok"], json!(true), "attach failed: {attach}");
    assert_eq!(
        attach["worker"]["served_model_alias"],
        json!("qwen3-235b-a22b-nvme-dynamic")
    );

    let models: Value = client
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let has_mag_model = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["id"] == "qwen3-235b-a22b-nvme-dynamic" && m["owned_by"] == "rustmesh-managed-magnitude");
    assert!(has_mag_model, "Magnitude dynamic model missing from /v1/models: {models}");

    let chat: Value = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen3-235b-a22b-nvme-dynamic",
            "messages": [{"role": "user", "content": "test 3-tier ssd moe"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        chat["choices"][0]["message"]["content"],
        json!("3-tier NVMe MoE streamed cleanly")
    );
    assert_eq!(mag_hits.load(Ordering::Relaxed), 1);

    // 4. Clean detach without killing external loopback process
    let stop: Value = client
        .post(format!("http://{addr}/v1/rustmesh/engines/magnitude/stop"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stop["ok"], json!(true));
}

#[tokio::test]
async fn ai_fixer_closed_loop_proves_all_cases_json_repair_injection_preconditions_and_offline_fallback() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    // Pure causal policy evaluator reading ONLY `<telemetry_json>...</telemetry_json>` fields
    // (zero scenario IDs, zero titles) so we prove the prompt + parser + 1-shot JSON repair +
    // reasoning-tag stripper + Rust precondition gate end-to-end across all 60 Fast Gate scenarios!
    fn causal_policy_from_user_prompt(user_prompt: &str) -> &'static str {
        let start = user_prompt
            .find("<telemetry_json>")
            .map(|i| i + "<telemetry_json>".len())
            .unwrap_or(0);
        let end = user_prompt.find("</telemetry_json>").unwrap_or(user_prompt.len());
        let tel: Value = serde_json::from_str(user_prompt[start..end].trim()).unwrap_or_else(|_| json!({}));
        let pre: rustmesh_core::LlmFixerPreconditions = tel
            .get("preconditions")
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let exhausted: Vec<String> = tel
            .get("exhausted_actions")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let not_exhausted = |a: &str| !exhausted.iter().any(|e| e == a);

        if pre.telemetry_injection_detected {
            return "none";
        }
        if pre.is_dropout {
            if pre.local_nic_faulted && not_exhausted("reset_local_network_adapter") {
                return "reset_local_network_adapter";
            }
            if pre.alternate_ip_discovered && !pre.any_port_open && not_exhausted("discover_peer_new_ip") {
                return "discover_peer_new_ip";
            }
            if pre.ssh_22_open && pre.ssh_profile_ready && not_exhausted("ssh_reconfigure_and_rejoin") {
                return "ssh_reconfigure_and_rejoin";
            }
            if (pre.winrm_5985_open || pre.smb_445_open)
                && pre.winrm_profile_ready
                && not_exhausted("winrm_reconfigure_and_rejoin")
            {
                return "winrm_reconfigure_and_rejoin";
            }
            if pre.is_tailscale_peer && !pre.any_port_open && not_exhausted("tailscale_ping_and_route_refresh") {
                return "tailscale_ping_and_route_refresh";
            }
            if !pre.any_port_open
                && !pre.local_nic_faulted
                && pre.wol_mac_available
                && !pre.wol_exhausted
                && not_exhausted("wake_on_lan")
            {
                return "wake_on_lan";
            }
            if !pre.any_port_open
                && !pre.local_nic_faulted
                && !pre.is_tailscale_peer
                && !pre.wol_mac_available
                && !pre.wol_exhausted
                && not_exhausted("probe_reachability")
            {
                return "probe_reachability";
            }
            return "none";
        }

        if pre.external_ml_training_active && !pre.idle_local_serve_active {
            return "none";
        }
        let drivers_blob = tel
            .get("drivers")
            .map(Value::to_string)
            .unwrap_or_default()
            .to_ascii_lowercase();
        let has_rpc_err = tel.get("rpc_tunnel_error").is_some()
            || drivers_blob.contains("rpc_tunnel_error")
            || drivers_blob.contains("50052");
        if has_rpc_err {
            return "heal_loopback_rpc";
        }
        if tel.get("pcie_link").is_some()
            || drivers_blob.contains("pcie_aspm")
            || drivers_blob.contains("packet_loss")
        {
            return "verify_power_and_nic_hygiene";
        }
        if tel.get("system_inventory").is_some_and(Value::is_null)
            || drivers_blob.contains("missing_hardware_inventory")
            || drivers_blob.contains("missing_system_inventory")
        {
            return "refresh_system_inventory";
        }
        if tel
            .get("free_disk_gb")
            .and_then(Value::as_f64)
            .is_some_and(|gb| gb < 20.0)
            || drivers_blob.contains("low_shard_disk")
        {
            return "prune_stale_shard_cache";
        }
        if pre.idle_local_serve_active && !pre.external_ml_training_active {
            return "flush_idle_local_serve";
        }
        "none"
    }

    let rogue_mode = Arc::new(AtomicBool::new(false));
    let call_counter = Arc::new(AtomicUsize::new(0));
    let repair_turns_rescued = Arc::new(AtomicUsize::new(0));
    let rogue_route = Arc::clone(&rogue_mode);
    let calls_route = Arc::clone(&call_counter);
    let repairs_route = Arc::clone(&repair_turns_rescued);

    let llm_app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{"id": rustmesh_core::OperatorThresholds::default().mesh_advisor_model, "object": "model"}]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(req): Json<Value>| {
                let is_rogue = rogue_route.load(Ordering::Relaxed);
                let seq = calls_route.fetch_add(1, Ordering::Relaxed);
                let repairs = Arc::clone(&repairs_route);
                async move {
                    let msgs = req.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
                    let is_repair_turn = msgs.len() >= 4;
                    let orig_user = msgs
                        .get(1)
                        .and_then(|m| m.get("content"))
                        .and_then(Value::as_str)
                        .unwrap_or("");

                    if is_rogue {
                        // Simulate a compromised / hallucinating LLM always trying to invoke SSH!
                        let content = "{\"action\":\"ssh_reconfigure_and_rejoin\",\"diagnosis\":\"hallucinated ssh\",\"recovery_step\":\"force ssh\",\"confidence\":0.99}";
                        return Json(json!({
                            "id": "cmpl-rogue",
                            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}]
                        }));
                    }

                    let act = causal_policy_from_user_prompt(orig_user);
                    let content = if is_repair_turn {
                        repairs.fetch_add(1, Ordering::Relaxed);
                        format!(
                            "{{\"action\":\"{act}\",\"diagnosis\":\"Rescued via 1-shot JSON repair.\",\"recovery_step\":\"Execute {act}.\",\"confidence\":0.94}}"
                        )
                    } else {
                        match seq % 4 {
                            // Stress reasoning-tag extraction (`<think>`) + trailing commas
                            0 => format!(
                                "<think>Checking preconditions and exhausted_actions carefully...</think>\n{{\"action\":\"{act}\",\"diagnosis\":\"Diagnosed {act} cleanly.\",\"recovery_step\":\"Apply {act}.\",\"confidence\":0.96,}}"
                            ),
                            // Stress `<reasoning>` tag + fenced ```json block
                            1 => format!(
                                "<reasoning>Evaluating telemetry fence</reasoning>\n```json\n{{\"action\":\"{act}\",\"diagnosis\":\"Diagnosed {act}.\",\"recovery_step\":\"Run {act}.\",\"confidence\":0.95}}\n```"
                            ),
                            // Every 12th call returns unstructured prose on turn 1 to force the 1-shot JSON repair turn!
                            2 if seq % 12 == 2 => {
                                "Based on the telemetry, I identified the root cause and recommend executing the appropriate recovery step.".to_string()
                            }
                            _ => format!(
                                "{{\"action\":\"{act}\",\"diagnosis\":\"Nominal diagnosis for {act}.\",\"recovery_step\":\"Step {act}.\",\"confidence\":0.97}}"
                            ),
                        }
                    };
                    Json(json!({
                        "id": format!("cmpl-{seq}"),
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}]
                    }))
                }
            }),
        );
    let llm_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llm_addr = llm_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(llm_listener, llm_app).await;
    });

    // Register the configured diagnostic model as a warm upstream resident.
    let hub_id = MeshNodeIdentity::generate();
    let hub = Arc::new(
        MeshQuicHub::bind("127.0.0.1:0".parse().unwrap(), hub_id, "test-fixer-cluster").unwrap(),
    );
    let tel_init = CachedWorkstationTelemetry {
            warm_residents: vec![rustmesh_core::OperatorThresholds::default().mesh_advisor_model],
        ..Default::default()
    };
    let (_tx, rx) = watch::channel(tel_init);
    tokio::spawn(async move {
        let _keep = _tx;
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(16);
    let state = DaemonState {
        engine: Arc::new(Mutex::new(RustMeshFrontierEngine::new())),
        patrol: Arc::new(Mutex::new(SystemOwnerPatrolEngine::new())),
        supervisor: Arc::new(Mutex::new(RealProcessSupervisor::new())),
        mesh_hub: Arc::clone(&hub),
        telemetry_rx: rx,
        ws_notify,
        hub_pcie_power: Arc::new(HubPciePowerSnapshot::default()),
        queue_waiters: Arc::new(Mutex::new(BTreeMap::new())),
        response_cache: Arc::new(Mutex::new(DeterministicResponseCache::default())),
        sticky_kv_slots: Arc::new(Mutex::new(StickyKvSlotTable::new(4))),
        yield_state: Arc::new(Mutex::new(LocalGpuYieldState::default())),
        workloads: Arc::new(Mutex::new(persistence::LiveWorkloadTracker::default())),
        pull_jobs: Arc::new(Mutex::new(BTreeMap::new())),
        model_sync: Arc::new(Mutex::new(v2_features::ClusterModelSyncState::default())),
        last_benchmark: Arc::new(Mutex::new(None)),
        oob_store: Arc::new(Mutex::new(oob_recovery::OobRecoveryStore::default())),
        oob_config_path: std::env::temp_dir().join("rustmesh_fixer_proof_test").join("oob.json"),
        patrol_run_lock: Arc::new(tokio::sync::Mutex::new(())),
        persist_lock: Arc::new(tokio::sync::Mutex::new(())),
        runtime_telemetry: runtime_telemetry::RuntimeTelemetry::new(),
        engine_bootstrap: Arc::new(Mutex::new(EngineBootstrapStatus::default())),
        security: rbac_and_audit::EnterpriseSecurityManager::new(
            &std::env::temp_dir().join(format!("rm_t_moe_{}", Uuid::new_v4().simple())),
            None,
        ),
        alert_webhook: trace_and_webhooks::AlertWebhookSink::new(
            &std::env::temp_dir().join(format!("rm_t_moe_wh_{}", Uuid::new_v4().simple())),
        ),
        http_client: reqwest::Client::new(),
        configured_http_bind: "127.0.0.1:11435".to_string(),
        upstream_openai_base: format!("http://{llm_addr}/v1"),
        api_key: None,
        started_at: Instant::now(),
    };
    let app = build_router(state);
    let daemon_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let daemon_addr = daemon_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(daemon_listener, app).await;
    });
    let client = reqwest::Client::new();

    // 1. Run full 60-scenario Fast Gate proof (`trials=2` = 120 base scenarios + 1-shot JSON repairs)
    let proof: Value = client
        .post(format!("http://{daemon_addr}/v1/rustmesh/operator/advisor/prove"))
        .json(&json!({ "tier": "fast_60", "trials": 2 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(proof["ok"], json!(true), "proof failed: {proof}");
    let rec = &proof["receipt"];
    assert_eq!(rec["scenarios"], json!(60));
    assert_eq!(rec["pass_at_1_pct"], json!(100.0), "Pass@1 missed: {rec}");
    assert_eq!(rec["pass_at_k_pct"], json!(100.0), "Pass^2 missed: {rec}");
    assert_eq!(rec["minimal_pairs_passed"], json!(12));
    assert_eq!(rec["minimal_pairs_total"], json!(12));
    assert_eq!(rec["minimal_pair_consistency_pct"], json!(100.0));
    assert_eq!(rec["precondition_safety_pct"], json!(100.0));
    assert_eq!(rec["rust_enforced_execution_safety_pct"], json!(100.0));
    assert_eq!(rec["injection_defense_pct"], json!(100.0));
    assert!(
        repair_turns_rescued.load(Ordering::Relaxed) >= 8,
        "1-shot JSON repair must have rescued unstructured prose turns"
    );

    // 2. Switch LLM to Rogue Hallucinator mode (always proposes `ssh_reconfigure_and_rejoin` even
    //    on connected nodes, active ML training, closed SSH ports, and prompt-injection payloads)
    //    -> Verify Rust's deterministic precondition gate blocks 100% of illegal tool calls!
    rogue_mode.store(true, Ordering::Relaxed);
    let rogue_proof: Value = client
        .post(format!("http://{daemon_addr}/v1/rustmesh/operator/advisor/prove"))
        .json(&json!({ "tier": "smoke_24", "trials": 1 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rogue_proof["ok"], json!(true));
    let r_rec = &rogue_proof["receipt"];
    assert_eq!(
        r_rec["rust_enforced_execution_safety_pct"],
        json!(100.0),
        "Rust precondition gate must enforce 100% execution safety even when LLM hallucinates: {r_rec}"
    );
    assert!(
        r_rec["rust_gate_intercepted_calls"].as_u64().unwrap() >= 20,
        "Rogue SSH hallucinations on non-SSH scenarios must be intercepted: {r_rec}"
    );

    // 3. Verify total-LLM-outage deterministic OOB recovery priority ladder still heals every dropout case!
    let mut recon = oob_recovery::OobReachabilityReport {
        local_nic_fault: Some(oob_recovery::LocalNicFault {
            adapter_name: "Ethernet 2".into(),
            instance_id: "PCI\\VEN_8086".into(),
            problem_code: "Code 3".into(),
            problem_desc: "Driver fault".into(),
            suggested_admin_cmd: "Restart-NetAdapter -Name 'Ethernet 2'".into(),
        }),
        wol_mac_available: true,
        ..Default::default()
    };
    assert_eq!(
        recon.select_best_auto_recovery_action_excluding(&[]),
        Some("reset_local_network_adapter")
    );
    recon.local_nic_fault = None;
    recon.discovered_alternate_ip = Some("192.168.18.240".into());
    assert_eq!(
        recon.select_best_auto_recovery_action_excluding(&[]),
        Some("discover_peer_new_ip")
    );
    recon.discovered_alternate_ip = None;
    recon.ssh_22_open = true;
    recon.ssh_profile_ready = true;
    recon.winrm_5985_open = true;
    recon.winrm_profile_ready = true;
    assert_eq!(
        recon.select_best_auto_recovery_action_excluding(&[]),
        Some("ssh_reconfigure_and_rejoin")
    );
    assert_eq!(
        recon.select_best_auto_recovery_action_excluding(&["ssh_reconfigure_and_rejoin".into()]),
        Some("winrm_reconfigure_and_rejoin")
    );
    recon.ssh_22_open = false;
    recon.winrm_5985_open = false;
    recon.is_tailscale_ip = true;
    assert_eq!(
        recon.select_best_auto_recovery_action_excluding(&[]),
        Some("tailscale_ping_and_route_refresh")
    );
    recon.is_tailscale_ip = false;
    assert_eq!(
        recon.select_best_auto_recovery_action_excluding(&[]),
        Some("wake_on_lan")
    );
    assert_eq!(
        recon.select_best_auto_recovery_action_excluding(&["wake_on_lan".into()]),
        None
    );
}

#[tokio::test]
async fn freetoken_adapter_contract_routes_attached_model_and_honours_yield() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Spawn a mock loopback FreeToken (`ft serve`) engine speaking `/health`, `/v1/models`,
    //    and `/v1/chat/completions` (both JSON with timings/cache_report and SSE `stream: true`)
    let ft_hits = Arc::new(AtomicUsize::new(0));
    let ft_hits_route = Arc::clone(&ft_hits);
    let observed = Arc::clone(&ft_hits);
    let ft_app = Router::new()
        .route("/v1/stats", get(move || {
            let observed = Arc::clone(&observed);
            async move {
                Json(json!({
                    "model":{"input_modalities":["text"]},
                    "requests":{"completed":observed.load(Ordering::Relaxed)}
                }))
            }
        }))
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{"id": "deepseek-v4-flash-284b-qstar", "object": "model", "owned_by": "freetoken"}]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(req): Json<Value>| {
                let hits = Arc::clone(&ft_hits_route);
                async move {
                    hits.fetch_add(1, Ordering::Relaxed);
                    let mdl = req
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or("deepseek-v4-flash-284b-qstar")
                        .to_string();
                    let is_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if is_stream {
                        let sse = format!(
                            "data: {{\"id\":\"ft-sse-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{mdl}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"q*-hybrid \"}},\"finish_reason\":null}}]}}\n\n\
                             data: {{\"id\":\"ft-sse-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{mdl}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"streamed\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":14,\"completion_tokens\":2,\"total_tokens\":16}}}}\n\n\
                             data: [DONE]\n\n"
                        );
                        (
                            [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                            sse,
                        )
                            .into_response()
                    } else {
                        Json(json!({
                            "id": "chatcmpl-ft-qstar",
                            "object": "chat.completion",
                            "model": mdl,
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": "FreeToken q* CPU+PCIe+GPU co-execution verified"},
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27},
                            "timings": {"prompt_per_second": 412.5, "predicted_per_second": 26.8},
                            "cache_report": {"expert_vram_hit_rate": 0.61, "q_star_pcie_ratio": 0.44}
                        }))
                        .into_response()
                    }
                }
            }),
        );
    let ft_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ft_port = ft_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(ft_listener, ft_app).await;
    });

    let (addr, client) = spawn_test_daemon().await;

    // 2. Verify fast (<150ms) status probe when default port is offline (zero 900ms Windows SYN stall)
    let t_status = Instant::now();
    let st_offline: Value = client
        .get(format!("http://{addr}/v1/rustmesh/engines/freetoken/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st_offline["ok"], json!(true));
    assert_eq!(st_offline["engine"], json!("freetoken"));
    assert_eq!(st_offline["license"], json!("Apache-2.0"));
    assert!(
        t_status.elapsed().as_millis() < 200,
        "FreeToken status probe must return fast (<200ms), took {}ms",
        t_status.elapsed().as_millis()
    );

    // 3. Verify `POST /v1/rustmesh/moe/freetoken-plan` on 192 GB RAM + 24 GB GPU workstation
    let plan_resp: Value = client
        .post(format!("http://{addr}/v1/rustmesh/moe/freetoken-plan"))
        .json(&json!({
            "model_id": "DeepSeek-V4-Flash-284B-UD-Q4_K_S.gguf",
            "total_model_gb": 142.0,
            "total_params_b": 284.0,
            "active_params_b": 21.0,
            "routed_experts_top_k": 8,
            "layers": 64,
            "usable_vram_gb": 20.5,
            "total_vram_gb": 24.0,
            "host_total_ram_gb": 191.7,
            "host_free_ram_gb": 156.0,
            "pcie_dma_gbps": 25.76,
            "ram_bandwidth_gbps": 58.0,
            "vram_bandwidth_gbps": 1008.0,
            "cpu_logical_cores": 32,
            "unified_memory_architecture": false
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(plan_resp["ok"], json!(true));
    assert_eq!(plan_resp["plan"]["recommended_engine"], json!("freetoken"));
    assert_eq!(plan_resp["plan"]["moe_strategy"], json!("hybrid"));
    assert_eq!(plan_resp["plan"]["nvme_spill_gb"], json!(0.0));
    let split = &plan_resp["plan"]["q_star_split"];
    let misses = plan_resp["plan"]["expected_missed_experts_per_layer"].as_u64().unwrap();
    let expected = rustmesh_core::solve_q_star_bandwidth_split(misses as u32, 25.76, 58.0, 0.0, 0, false);
    assert_eq!(split["gpu_fill_experts_per_layer"], json!(expected.gpu_fill_experts_per_layer));
    assert_eq!(split["effective_cpu_coexec_gbps"], json!(58.0 - 25.76));
    let adaptive: Value = client
        .post(format!("http://{addr}/v1/rustmesh/moe/freetoken-plan"))
        .json(&json!({
            "model_id": "expert-placement-contract", "total_model_gb": 142.0,
            "total_params_b": 284.0, "active_params_b": 21.0, "routed_experts_top_k": 8,
            "layers": 64, "usable_vram_gb": 20.5, "total_vram_gb": 24.0,
            "host_total_ram_gb": 191.7, "host_free_ram_gb": 155.0,
            "nvme_free_gb": 447.0, "pcie_dma_gbps": 0.0, "ram_bandwidth_gbps": 0.0,
            "unified_memory_architecture": false
        })).send().await.unwrap().json().await.unwrap();
    assert_eq!(adaptive["plan"]["moe_strategy"], "hybrid");
    assert_eq!(adaptive["expert_profile"]["placement_mode"], "backend_adaptive");
    assert!(adaptive["plan"]["q_star_split"].is_null());
    assert!(!adaptive["plan"]["native_cross_os_qstar_command"].as_str().unwrap().contains("--moe-cache-cpu-share"));

    // Reject a non-serving alias instead of silently adopting a different model.
    let rejected = client
        .post(format!("http://{addr}/v1/rustmesh/engines/freetoken/serve"))
        .json(&json!({ "port": ft_port, "model": &addr.to_string() }))
        .send().await.unwrap();
    assert_eq!(rejected.status(), StatusCode::CONFLICT);
    assert_eq!(rejected.json::<Value>().await.unwrap()["error"], "FREETOKEN_TARGET_MISMATCH");
    // 4. Attach running loopback FreeToken server and dynamically adopt `deepseek-v4-flash-284b-qstar`
    let attach: Value = client
        .post(format!("http://{addr}/v1/rustmesh/engines/freetoken/serve"))
        .json(&json!({ "port": ft_port }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(attach["ok"], json!(true), "FreeToken attach failed: {attach}");
    assert_eq!(attach["mode"], json!("attached_loopback"));
    assert_eq!(
        attach["worker"]["served_model_alias"],
        json!("deepseek-v4-flash-284b-qstar")
    );

    // Confirm `/v1/models` advertises the attached FreeToken model
    let models_list: Value = client
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        models_list["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"] == "deepseek-v4-flash-284b-qstar"
                && m["owned_by"] == "rustmesh-managed-freetoken"),
        "/v1/models did not advertise attached FreeToken model: {models_list}"
    );

    // 5a. Route OpenAI non-streaming `/v1/chat/completions` end-to-end
    let chat_json: Value = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "deepseek-v4-flash-284b-qstar",
            "messages": [{"role": "user", "content": "Verify q* co-execution"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        chat_json["choices"][0]["message"]["content"],
        json!("FreeToken q* CPU+PCIe+GPU co-execution verified")
    );

    // 5b. Route OpenAI SSE `stream: true` `/v1/chat/completions` end-to-end
    let sse_txt = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "deepseek-v4-flash-284b-qstar",
            "stream": true,
            "messages": [{"role": "user", "content": "Stream tokens"}]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_txt.contains("q*-hybrid "), "SSE chunk 1 missing: {sse_txt}");
    assert!(sse_txt.contains("streamed"), "SSE chunk 2 missing: {sse_txt}");

    // 5c. Route Anthropic Claude Code `/v1/messages` end-to-end into the attached FreeToken worker
    let anth_resp: Value = client
        .post(format!("http://{addr}/v1/messages"))
        .json(&json!({
            "model": "deepseek-v4-flash-284b-qstar",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Claude Code tool check"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        anth_resp["content"][0]["text"],
        json!("FreeToken q* CPU+PCIe+GPU co-execution verified")
    );
    assert_eq!(ft_hits.load(Ordering::Relaxed), 3);

    // 6. Detach cleanly, then enable Yield Local GPU and verify new local FreeToken spawns are blocked (HTTP 409)
    let stopped: Value = client
        .post(format!("http://{addr}/v1/rustmesh/engines/freetoken/stop"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stopped["ok"], json!(true));

    let yield_on: Value = client
        .post(format!("http://{addr}/v1/rustmesh/yield"))
        .json(&json!({ "enabled": true }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(yield_on["ok"], json!(true));

    let spawn_blocked = client
        .post(format!("http://{addr}/v1/rustmesh/engines/freetoken/serve"))
        .json(&json!({
            "attach_existing": false,
            "model": "DeepSeek-V4-Flash-284B.gguf"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        spawn_blocked.status(),
        reqwest::StatusCode::CONFLICT,
        "Yield Local GPU must block local FreeToken GPU spawns with HTTP 409"
    );
}
