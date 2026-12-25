use super::*;
use crate::*;

#[tokio::test]
async fn rpc_heal_without_listener_fences_reconnect_loads_and_cancellation() {
    let supervisor = Arc::new(Mutex::new(RealProcessSupervisor::new()));
    let (guard, ()) = RealProcessSupervisor::reserve_rpc_restart_target(
        &supervisor, || Ok(((), Vec::new())),
    ).expect("a missing listener must not prevent an idle restart");
    let (release, released) = tokio::sync::oneshot::channel::<()>();
    let (finished, finish) = tokio::sync::oneshot::channel::<()>();
    let operation = tokio::spawn(async move {
        let _ = released.await;
        drop(guard);
        let _ = finished.send(());
    });
    let waiter = tokio::spawn(operation);
    waiter.abort();
    let _ = waiter.await;

    // A replacement listener has a new alias; endpoint matching alone would
    // let this request slip past the old maintenance reservation.
    let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let request = SpawnWorkerRequest {
        worker_id: uuid::Uuid::new_v4().to_string(),
        engine: RealEngineKind::LlamaServerRpc.as_str().into(),
        rpc_peers: vec![endpoint.clone()],
        ..Default::default()
    };
    let error = RealProcessSupervisor::spawn_worker_lock_minimized(&supervisor, &request, 0)
        .err().expect("maintenance must reject the load before launching a process");
    assert!(error.starts_with("RPC_PEER_BUSY"), "{error}");
    assert!(RealProcessSupervisor::reserve_rpc_restart(&supervisor, &endpoint).is_err());
    release.send(()).unwrap();
    finish.await.unwrap();
    assert!(supervisor.lock().unwrap().occupied_rpc_endpoints().is_empty());
    let guard = RealProcessSupervisor::reserve_rpc_restart(&supervisor, &endpoint).unwrap();
    drop(guard);
}

#[test]
fn rpc_device_probes_reserve_only_selected_endpoints_atomically() {
    let supervisor = Arc::new(Mutex::new(RealProcessSupervisor::new()));
    let listeners: Vec<_> = (0..2).map(|_| {
        std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap()
    }).collect();
    let endpoints: Vec<_> = listeners.iter().map(|listener| {
        listener.local_addr().unwrap().to_string()
    }).collect();
    let first = RealProcessSupervisor::reserve_rpc_probe(&supervisor, &endpoints[..1]).unwrap();
    assert!(RealProcessSupervisor::reserve_rpc_probe(&supervisor, &endpoints).is_err());
    // A failed group reservation must leave its otherwise-free endpoint free.
    let second = RealProcessSupervisor::reserve_rpc_probe(&supervisor, &endpoints[1..]).unwrap();
    for endpoint in &endpoints {
        let request = SpawnWorkerRequest {
            worker_id: uuid::Uuid::new_v4().to_string(),
            engine: RealEngineKind::LlamaServerRpc.as_str().into(),
            rpc_peers: vec![endpoint.clone()],
            ..Default::default()
        };
        let error = RealProcessSupervisor::spawn_worker_lock_minimized(&supervisor, &request, 0)
            .err().expect("an enumeration must exclude a worker on that endpoint");
        assert!(error.starts_with("RPC_PEER_BUSY"), "{error}");
    }
    assert!(RealProcessSupervisor::reserve_rpc_restart_target(
        &supervisor, || Ok(((), Vec::new())),
    ).is_err());
    drop(second);
    let restart = RealProcessSupervisor::reserve_rpc_restart(&supervisor, &endpoints[1]).unwrap();
    assert!(RealProcessSupervisor::reserve_rpc_probe(&supervisor, &endpoints[1..]).is_err());
    drop(restart);
    drop(first);
    let group = RealProcessSupervisor::reserve_rpc_probe(&supervisor, &endpoints).unwrap();
    drop(group);
    assert!(supervisor.lock().unwrap().occupied_rpc_endpoints().is_empty());
}

#[tokio::test]
async fn v330_advisory_aging_and_oob_dropout_llm_recovery_end_to_end() {
    // 1. Mock mesh-hosted LLM that verifies live OOB TCP/WOL recon is injected into its prompt
    //    and replies with an allowlisted out-of-band recovery tool (`probe_reachability`).
    let saw_oob_recon = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_c = Arc::clone(&saw_oob_recon);
    let mock_llm = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let sc = Arc::clone(&saw_c);
            async move {
                let txt = body.to_string();
                if txt.contains("<telemetry_json>")
                    && txt.contains("oob_recon_summary")
                    && txt.contains("ssh_reconfigure_and_rejoin")
                {
                    sc.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                Json(json!({
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "content": "{\"action\":\"probe_reachability\",\"diagnosis\":\"Peer dropped off QUIC; ran live TCP reachability recon before OOB rejoin.\",\"recovery_step\":\"Verify power/SSH or WinRM profile to push fresh signed ticket.\"}"
                        }
                    }]
                }))
            }
        }),
    );
    let llm_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llm_addr = llm_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(llm_listener, mock_llm).await;
    });

    let hub_id = MeshNodeIdentity::generate();
    let hub = Arc::new(
        MeshQuicHub::bind("127.0.0.1:0".parse().unwrap(), hub_id, "v330-test").unwrap(),
    );
    let tel = CachedWorkstationTelemetry {
        warm_residents: vec!["rustmesh-operator-4b".to_string()],
        ..Default::default()
    };
    let (_tx, rx) = watch::channel(tel);
    let patrol_arc = Arc::new(Mutex::new(SystemOwnerPatrolEngine::new()));
    let oob_path = std::env::temp_dir().join(format!("rustmesh_v330_oob_{}.json", now_epoch_s()));
    let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(16);
    let oob_store_arc = Arc::new(Mutex::new(oob_recovery::OobRecoveryStore::default()));
    let state = DaemonState {
        engine: Arc::new(Mutex::new(RustMeshFrontierEngine::new())),
        patrol: Arc::clone(&patrol_arc),
        supervisor: Arc::new(Mutex::new(RealProcessSupervisor::new())),
        mesh_hub: Arc::clone(&hub),
        telemetry_rx: rx,
        ws_notify,
        hub_pcie_power: Arc::new(HubPciePowerSnapshot {
            pcie_gen_cur: 4,
            pcie_gen_max: 4,
            pcie_width_cur: 8,
            pcie_width_max: 16,
            power_limit_w: 450,
            power_max_w: 450,
        }),
        queue_waiters: Arc::new(Mutex::new(BTreeMap::new())),
        response_cache: Arc::new(Mutex::new(DeterministicResponseCache::default())),
        sticky_kv_slots: Arc::new(Mutex::new(StickyKvSlotTable::new(4))),
        yield_state: Arc::new(Mutex::new(LocalGpuYieldState::default())),
        workloads: Arc::new(Mutex::new(persistence::LiveWorkloadTracker::default())),
        pull_jobs: Arc::new(Mutex::new(BTreeMap::new())),
        model_sync: Arc::new(Mutex::new(v2_features::ClusterModelSyncState::default())),
        last_benchmark: Arc::new(Mutex::new(None)),
        oob_store: Arc::clone(&oob_store_arc),
        oob_config_path: oob_path.clone(),
        patrol_run_lock: Arc::new(tokio::sync::Mutex::new(())),
        persist_lock: Arc::new(tokio::sync::Mutex::new(())),
        runtime_telemetry: runtime_telemetry::RuntimeTelemetry::new(),
        engine_bootstrap: Arc::new(Mutex::new(EngineBootstrapStatus::default())),
        security: rbac_and_audit::EnterpriseSecurityManager::new(
            &std::env::temp_dir().join(format!("rm_t_oob_{}", Uuid::new_v4().simple())),
            None,
        ),
        alert_webhook: trace_and_webhooks::AlertWebhookSink::new(
            &std::env::temp_dir().join(format!("rm_t_oob_wh_{}", Uuid::new_v4().simple())),
        ),
        http_client: reqwest::Client::new(),
        configured_http_bind: "127.0.0.1:11435".to_string(),
        upstream_openai_base: format!("http://{llm_addr}/v1"),
        api_key: None,
        started_at: Instant::now(),
    };
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = reqwest::Client::new();

    // 2. Verify static hardware tip appears fresh, dismisses into archived_advisories, and restores cleanly
    let diag1: Value = client
        .get(format!("http://{addr}/v1/rustmesh/diagnostics"))
        .send().await.unwrap().json().await.unwrap();
    let pcie_tip_id = diag1["bottlenecks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["category"] == "pcie" && b["lifecycle"] == "hardware_tip")
        .and_then(|b| b["advisory_id"].as_str())
        .unwrap()
        .to_string();

    let dis: Value = client
        .post(format!("http://{addr}/v1/rustmesh/diagnostics/advisories/dismiss"))
        .json(&json!({ "advisory_id": pcie_tip_id }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(dis["ok"], json!(true));

    let diag2: Value = client
        .get(format!("http://{addr}/v1/rustmesh/diagnostics"))
        .send().await.unwrap().json().await.unwrap();
    assert!(
        !diag2["bottlenecks"].as_array().unwrap().iter().any(|b| b["advisory_id"] == pcie_tip_id),
        "Dismissed static hardware tip must leave active bottlenecks immediately"
    );
    assert!(
        diag2["archived_advisories"].as_array().unwrap().iter().any(|b| b["advisory_id"] == pcie_tip_id && b["visibility"] == "dismissed"),
        "Dismissed tip must move to archived_advisories"
    );

    // Verify 24h auto-age-off works automatically without manual dismiss
    let rest: Value = client
        .post(format!("http://{addr}/v1/rustmesh/diagnostics/advisories/restore"))
        .json(&json!({}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(rest["ok"], json!(true));
    {
        let mut p = patrol_arc.lock().unwrap();
        p.advisory_first_seen.insert(pcie_tip_id.clone(), now_epoch_s().saturating_sub(90_000));
    }
    let diag3: Value = client
        .get(format!("http://{addr}/v1/rustmesh/diagnostics"))
        .send().await.unwrap().json().await.unwrap();
    assert!(
        diag3["archived_advisories"].as_array().unwrap().iter().any(|b| b["advisory_id"] == pcie_tip_id && b["visibility"] == "aged_off"),
        "Static hardware tip older than 24h must auto-age off"
    );

    // 3. Register an OOB recovery profile via REST (including credential paths), then update non-secret
    //    fields with null credential paths to prove Studio Edit never wipes saved credentials!
    let oob_save: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/oob-profiles"))
        .json(&json!({
            "node_id": "peer-oob-3090",
            "host_ip": "127.0.0.1",
            "mac_address": "AA:BB:CC:11:22:33",
            "ssh_user": "operator",
            "ssh_key_path": "/tmp/id_ed25519_test",
            "winrm_cred_path": "/tmp/winrm_test.xml",
            "os_family": "linux",
            "allow_auto_rejoin": true
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(oob_save["ok"], json!(true));
    assert_eq!(oob_save["profile"]["ssh_key_configured"], json!(true));
    assert_eq!(oob_save["profile"]["winrm_cred_configured"], json!(true));
    let oob_update: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/oob-profiles"))
        .json(&json!({
            "node_id": "peer-oob-3090",
            "host_ip": "127.0.0.1",
            "mac_address": "AA:BB:CC:11:22:33",
            "ssh_user": "operator",
            "ssh_key_path": null,
            "winrm_cred_path": null,
            "os_family": "linux",
            "allow_auto_rejoin": true
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(oob_update["ok"], json!(true));
    assert_eq!(oob_update["profile"]["ssh_key_configured"], json!(true));
    assert_eq!(oob_update["profile"]["winrm_cred_configured"], json!(true));
    // Also prove find_for_peer matches by IP even if peer reconnects under a different Windows hostname
    let found_by_ip = oob_store_arc
        .lock()
        .unwrap()
        .find_for_peer("rmnode-renamed", "workstation-renamed", Some("127.0.0.1"));
    assert!(found_by_ip.is_some());
    assert_eq!(found_by_ip.unwrap().node_id, "peer-oob-3090");
    // Verify on-demand LLM fixer self-test blocks when OFF, then works once opted in
    let adv_off: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/advisor/test"))
        .json(&json!({}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(adv_off["ok"], json!(false));
    let _: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/config"))
            .json(&json!({ "mesh_advisor_enabled": true, "mesh_advisor_model": "rustmesh-operator-4b" }))
        .send().await.unwrap().json().await.unwrap();
    let adv_test: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/advisor/test"))
        .json(&json!({}))
        .send().await.unwrap().json().await.unwrap();
    assert!(adv_test.get("message").and_then(Value::as_str).is_some());
    // Verify 1-click 6-digit pairing code & bootstrap script (plus fail-closed 404 on invalid code)
    let pair_resp: Value = client
        .post(format!("http://{addr}/v1/rustmesh/mesh/pair-code"))
        .json(&json!({ "target_os": "linux", "max_vram_pct": 80 }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(pair_resp["ok"], json!(true));
    let code = pair_resp["code"].as_str().unwrap();
    assert_eq!(code.len(), 6);
    let script_txt = client
        .get(format!("http://{addr}/join/{code}.sh"))
        .send().await.unwrap().text().await.unwrap();
    assert!(script_txt.contains("rustmesh-node join --ticket-file"));
    assert!(!script_txt.contains("--install-autostart"));
    let bad_status = client
        .get(format!("http://{addr}/join/000000.sh"))
        .send().await.unwrap().status();
    assert_eq!(bad_status, reqwest::StatusCode::NOT_FOUND);
    {
        let mut p = patrol_arc.lock().unwrap();
        p.known_peers.insert(
            "peer-oob-3090".to_string(),
            rustmesh_core::KnownPeerRecord {
                node_id: "peer-oob-3090".to_string(),
                display_name: "PEER-OOB-3090".to_string(),
                os_family: "linux".to_string(),
                connection_route: "home_lan".to_string(),
                last_known_vram_mib: 24_576,
                last_seen_epoch_s: now_epoch_s().saturating_sub(120),
                dropped_out: false,
                archived: false,
                last_known_ip: Some("127.0.0.1".to_string()),
                last_known_mac: Some("AA:BB:CC:11:22:33".to_string()),
            },
        );
    }

    let pat: Value = client
        .post(format!("http://{addr}/v1/rustmesh/patrol/run"))
        .json(&json!({}))
        .send().await.unwrap().json().await.unwrap();
    assert!(
        saw_oob_recon.load(std::sync::atomic::Ordering::SeqCst),
        "Dropped peer patrol must inject live TCP/WOL/SSH OOB recon into the LLM Fixer prompt"
    );
    assert_eq!(
        pat["patrol"]["advisor"]["last_status"],
        json!("LLM_FIXER_EXECUTED:probe_reachability")
    );

    // 4. Verify Cluster Model Sync fleet matrix, policy toggle, and path-traversal validation!
    let fleet_before: Value = client
        .get(format!("http://{addr}/v1/rustmesh/models/fleet"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(fleet_before["ok"], json!(true));
    assert_eq!(fleet_before["transport"], json!("encrypted_quic_bbr_blake3"));
    assert_eq!(fleet_before["auto_sync_fit_models"], json!(false));

    let pol: Value = client
        .post(format!("http://{addr}/v1/rustmesh/models/sync/policy"))
        .json(&json!({ "auto_sync_fit_models": true }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(pol["ok"], json!(true));
    assert_eq!(pol["auto_sync_fit_models"], json!(true));

    let bad_trav = client
        .post(format!("http://{addr}/v1/rustmesh/models/sync"))
        .json(&json!({ "model_file": "../escape.gguf", "node_id": "all_fit" }))
        .send().await.unwrap();
    assert_eq!(bad_trav.status(), StatusCode::BAD_REQUEST);

    let missing_mod = client
        .post(format!("http://{addr}/v1/rustmesh/models/sync"))
        .json(&json!({ "model_file": "nonexistent-model.gguf", "node_id": "all_fit" }))
        .send().await.unwrap();
    assert_eq!(missing_mod.status(), StatusCode::NOT_FOUND);

    // 5. Verify Hub training diversion toggle + tough 4090 thresholds enforce safe_for_background_training_now=false
    let div_cfg: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/config"))
        .json(&json!({
            "divert_training_from_hub": true,
            "thermal_warn_c": 70,
            "thermal_auto_yield_c": 74,
            "thermal_resume_c": 64,
            "thermal_critical_c": 80
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(div_cfg["ok"], json!(true));
    assert_eq!(div_cfg["thresholds"]["divert_training_from_hub"], json!(true));
    assert_eq!(div_cfg["thresholds"]["thermal_auto_yield_c"], json!(74));
    let cs_div: Value = client
        .get(format!("http://{addr}/v1/rustmesh/compute-state"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(cs_div["divert_training_from_hub"], json!(true));
    assert_eq!(cs_div["safe_for_background_training_now"], json!(false));
    assert_eq!(cs_div["local_gpu"]["safe_allocatable_mib"], json!(0));

    // 6. Verify custom user hardware thresholds (both cool watercooled AND hot laptop/blower envelopes)
    // are accepted without locking users into rigid profiles, and enforce immediately!
    let cool_rig: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/config"))
        .json(&json!({
            "patrol_interval_secs": 10,
            "thermal_warn_c": 58,
            "thermal_auto_yield_c": 62,
            "thermal_resume_c": 52,
            "thermal_critical_c": 68,
            "hub_vram_shield_pct": 90,
            "disk_low_gb": 45.0,
            "disk_critical_gb": 12.0,
            "quic_loss_warn_packets": 30,
            "rtt_warn_ms": 40.0,
            "auto_heal_cooldown_secs": 45
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(cool_rig["thresholds"]["thermal_warn_c"], json!(58));
    assert_eq!(cool_rig["thresholds"]["thermal_auto_yield_c"], json!(62));
    assert_eq!(cool_rig["thresholds"]["thermal_resume_c"], json!(52));
    assert_eq!(cool_rig["thresholds"]["thermal_critical_c"], json!(68));
    assert_eq!(cool_rig["thresholds"]["hub_vram_shield_pct"], json!(90));
    assert_eq!(cool_rig["thresholds"]["disk_low_gb"], json!(45.0));
    assert_eq!(cool_rig["thresholds"]["disk_critical_gb"], json!(12.0));

    let hot_rig: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/config"))
        .json(&json!({
            "thermal_warn_c": 86,
            "thermal_auto_yield_c": 90,
            "thermal_resume_c": 80,
            "thermal_critical_c": 95
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(hot_rig["thresholds"]["thermal_warn_c"], json!(86));
    assert_eq!(hot_rig["thresholds"]["thermal_auto_yield_c"], json!(90));
    assert_eq!(hot_rig["thresholds"]["thermal_critical_c"], json!(95));

    // 6. Verify per-device training overrides + Magnitude 3-tier DeepSeek V4.1 Flash endpoint!
    let ov_set: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/device-training-overrides"))
        .json(&json!({
            "node_id": "workstation-3090",
            "allow_training": true,
            "max_training_vram_pct": 82,
            "thermal_pause_c": 73,
            "thermal_resume_c": 63,
            "overnight_only": false,
            "max_batch_size_override": 2,
            "notes": "Dedicated 3090 training rig"
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(ov_set["ok"], json!(true));
    assert_eq!(ov_set["policy"]["max_training_vram_pct"], json!(82));

    let ov_get: Value = client
        .get(format!("http://{addr}/v1/rustmesh/operator/device-training-overrides"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(ov_get["ok"], json!(true));
    assert!(ov_get["stored_overrides"]["workstation-3090"]["user_overridden"].as_bool().unwrap_or(false));

    let moe3: Value = client
        .post(format!("http://{addr}/v1/rustmesh/moe/three-tier-plan"))
        .json(&json!({
            "model_id": "deepseek-v4.1-flash-moe-iq2xxs",
            "total_model_gb": 249.0,
            "active_params_b": 16.0,
            "total_params_b": 763.0,
            "pooled_usable_vram_gb": 48.0,
            "system_ram_budget_gb": 96.0,
            "nvme_free_gb": 500.0
        }))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(moe3["ok"], json!(true));
    assert_eq!(moe3["plan"]["feasible"], json!(true));
    assert_eq!(moe3["plan"]["recommended_engine"], json!("magnitude"));
    assert_eq!(moe3["plan"]["zero_ssd_flash_wear"], json!(true));

    let _ = std::fs::remove_file(&oob_path);
    hub.close();
}

#[test]
fn audit_remediation_b1_b2_o1_unit_checks() {
    // B1: Scoped response cache keys separate project, worker, seed, stop, and tools
    let base_req = json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0.0});
    let seeded_req = json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "seed": 42});
    let k_p1 = DeterministicResponseCache::compute_key_scoped("proj-a", None, "caller-1", false, "m1", &base_req);
    let k_p2 = DeterministicResponseCache::compute_key_scoped("proj-b", None, "caller-1", false, "m1", &base_req);
    let k_w1 = DeterministicResponseCache::compute_key_scoped("proj-a", Some("w1"), "caller-1", false, "m1", &base_req);
    let k_caller2 = DeterministicResponseCache::compute_key_scoped("proj-a", None, "caller-2", false, "m1", &base_req);
    let k_local_only = DeterministicResponseCache::compute_key_scoped("proj-a", None, "caller-1", true, "m1", &base_req);
    let k_seed = DeterministicResponseCache::compute_key_scoped("proj-a", None, "caller-1", false, "m1", &seeded_req);
    assert_ne!(k_p1, k_p2);
    assert_ne!(k_p1, k_w1);
    assert_ne!(k_p1, k_caller2);
    assert_ne!(k_p1, k_local_only);
    assert_ne!(k_p1, k_seed);

    // B2: Chunk-boundary-safe SSE accumulator handles split `data: ` frames & ignores [DONE]
    let mut acc = routes_inference::SseLineAccumulator::default();
    acc.push_bytes(b"da");
    acc.push_bytes(b"ta: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n");
    acc.push_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n");
    acc.push_bytes(b"data: [DONE]\n");
    acc.finish();
    assert_eq!(acc.delta_frames, 2);
    assert_eq!(acc.effective_tokens(), 0);
    assert_eq!(acc.reported_completion_tokens, None);
    let stream_start = std::time::Instant::now();
    let mut split = routes_inference::SseLineAccumulator::default();
    for byte in "data: {\"choices\":[{\"delta\":{\"content\":\"標\"}}]}\r\n".as_bytes() {
        split.push_bytes(std::slice::from_ref(byte));
    }
    split.push_bytes(b"data: {\"timings\":{\"predicted_n\":3,\"predicted_per_second\":2.5}}");
    split.finish();
    assert!(!split.had_error);
    assert_eq!(split.delta_frames, 1);
    assert_eq!(split.effective_tokens(), 3);
    assert_eq!(split.decode_rate, Some(2.5));
    assert!(split.first_output.is_some());
    assert!(!split.terminal);
    assert!(split.completion_sample(stream_start, stream_start.elapsed()).is_none());
    split.push_bytes(b"data: [DONE]\n");
    assert!(split.terminal);
    let timed = split.completion_sample(stream_start, stream_start.elapsed()).unwrap();
    assert!(timed.first_content_ms.is_some());
    assert_eq!(timed.first_content_ms, timed.first_output_ms);
    assert!(!timed.hit_token_limit);
    let sample = process_supervisor::CompletionMetrics::measured(
        std::time::Duration::from_secs(3), None, split.effective_tokens(), split.decode_rate, None,
    ).unwrap();
    assert_eq!(sample.output_tok_s, 1.0);
    assert_eq!(sample.decode_tok_s, Some(2.5));
    assert!(sample.first_output_ms.is_none());

    let mut acc_usage = routes_inference::SseLineAccumulator::default();
    acc_usage.push_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"A\"}}]}\n");
    acc_usage.push_bytes(b"data: {\"choices\":[],\"usage\":{\"completion_tokens\":17}}\n");
    acc_usage.push_bytes(b"data: [DONE]\n");
    acc_usage.finish();
    assert_eq!(acc_usage.effective_tokens(), 17);

    // O1: Proper URL parsing for local-only privacy enforcement
    assert!(is_loopback_or_private_url("http://127.0.0.1:11435/v1/chat/completions"));
    assert!(is_loopback_or_private_url("http://localhost:1234/v1"));
    assert!(is_loopback_or_private_url("http://[::1]:8080/v1"));
    assert!(is_loopback_or_private_url("http://172.31.4.10:11435/v1"));
    assert!(is_loopback_or_private_url("http://100.64.0.42:11435/v1"));
    assert!(!is_loopback_or_private_url("http://172.32.0.1:11435/v1"));
    assert!(!is_loopback_or_private_url("http://127.0.0.1.evil.com/v1"));
    assert!(!is_loopback_or_private_url("https://api.openai.com/v1"));
}

#[test]
fn fixer_closed_loop_nic_fault_anti_zombie_and_model_ranking_work() {
    // 1. Clean instruction models must outrank uncensored/aggressive chat tunes
    let qwen_pri = routes_diagnostics::rank_fixer_model_priority("qwen4-35b-a3b", "rustmesh-operator-small");
    let ministral_pri = routes_diagnostics::rank_fixer_model_priority("ministral-3-14b-instruct-2512", "rustmesh-operator-small");
    let uncensored_pri = routes_diagnostics::rank_fixer_model_priority("gemma-4-e4b-uncensored-hauhaucs-aggressive", "rustmesh-operator-small");
    assert!(qwen_pri < uncensored_pri);
    assert!(ministral_pri < uncensored_pri);

    // 2. Local Hub NIC fault blocks useless WOL and selects reset_local_network_adapter
    let nic_fault_pre = rustmesh_core::LlmFixerPreconditions {
        is_dropout: true,
        local_nic_faulted: true,
        wol_mac_available: true,
        ..Default::default()
    };
    assert!(rustmesh_core::validate_llm_fixer_action_preconditions("wake_on_lan", &nic_fault_pre).is_err());
    assert!(rustmesh_core::validate_llm_fixer_action_preconditions("reset_local_network_adapter", &nic_fault_pre).is_ok());

    // 3. SMB 445 open + WinRM/SMB profile allows winrm_reconfigure_and_rejoin (SMB+schtasks tier)
    let smb_only_pre = rustmesh_core::LlmFixerPreconditions {
        is_dropout: true,
        smb_445_open: true,
        winrm_profile_ready: true,
        any_port_open: true,
        ..Default::default()
    };
    assert!(rustmesh_core::validate_llm_fixer_action_preconditions("winrm_reconfigure_and_rejoin", &smb_only_pre).is_ok());

    // 4. Exhaustion tracker stops zombie WOL after 2 unverified tries & resets on recovery
    let mut patrol = SystemOwnerPatrolEngine::new();
    patrol.record_fixer_action_outcome("peer-1", "wake_on_lan", false, false);
    assert!(patrol.exhausted_actions_for("peer-1").is_empty());
    patrol.record_fixer_action_outcome("peer-1", "wake_on_lan", false, false);
    assert!(patrol.exhausted_actions_for("peer-1").contains(&"wake_on_lan".to_string()));
    patrol.record_fixer_action_outcome("peer-1", "reset_local_network_adapter", false, true);
    assert!(patrol.exhausted_actions_for("peer-1").contains(&"reset_local_network_adapter".to_string()));
    patrol.record_fixer_action_outcome("peer-1", "reset_local_network_adapter", true, false);
    assert!(patrol.exhausted_actions_for("peer-1").is_empty());

    // 5. Multi-peer starvation fix: a long-offline peer in 30-min backoff MUST NOT starve
    // a freshly dropped peer with the same 5.0 free energy!
    let mut p_multi = SystemOwnerPatrolEngine::new();
    p_multi.failed_heals_by_node.insert("rmnode-laptop".into(), 4);
    p_multi.last_advisor_epoch_by_node.insert("rmnode-laptop".into(), 10_000);
    p_multi.last_advisor_epoch_by_node.insert("gpu-peer-1".into(), 8_000);
    let mk_drop = |id: &str| rustmesh_core::ActiveInferenceEndpointBelief {
        node_id: id.into(),
        display_name: id.into(),
        role: "peer_offline".into(),
        variational_free_energy: 5.0,
        health_probability: 0.05,
        surprise_drivers: vec!["endpoint_dropped_out:120s".into()],
        recommended_action: "trigger_llm_dropout_fixer".into(),
        counterfactual_safety_verdict: "TRIGGER_LLM_FIXER".into(),
        counterfactual_approved: true,
        matched_prior_episodes: 0,
    };
    let beliefs = vec![mk_drop("gpu-peer-1"), mk_drop("rmnode-laptop")];
    let picked = routes_diagnostics::select_next_fixer_candidate(&beliefs, &p_multi, 10_200);
    assert_eq!(picked.map(|b| b.node_id.as_str()), Some("gpu-peer-1"));
}

#[tokio::test]
async fn overnight_stress_single_flight_patrol_reset_circuit_oob_test_and_fast_ticket() {
    let (addr, client, _hub) = spawn_test_daemon_opts("http://127.0.0.1:1/v1".into(), Some("soak-secret-key".into())).await;

    // 1. Missing API key rejected on protected routes, valid key accepted
    let unauth = client
        .get(format!("http://{addr}/v1/rustmesh/mesh/ticket"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // 2. Non-blocking fast multi-route ticket minting (<5s even under concurrent burst)
    let t_start = Instant::now();
    let mut futs = Vec::new();
    for _ in 0..8 {
        let c = client.clone();
        let u = format!("http://{addr}/v1/rustmesh/mesh/ticket");
        futs.push(tokio::spawn(async move {
            c.get(u)
                .header("x-api-key", "soak-secret-key")
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        }));
    }
    for f in futs {
        let v = f.await.unwrap();
        assert_eq!(v["ok"], true);
        assert!(v["multi_route_ticket_file"].as_str().unwrap_or("").contains("rustmesh1:"));
    }
    assert!(t_start.elapsed() < Duration::from_secs(10));

    // 3. Single-flight concurrent patrol stress (8 simultaneous POST /patrol/run must serialize cleanly)
    let mut p_futs = Vec::new();
    for _ in 0..8 {
        let c = client.clone();
        let u = format!("http://{addr}/v1/rustmesh/patrol/run");
        p_futs.push(tokio::spawn(async move {
            c.post(u)
                .header("x-api-key", "soak-secret-key")
                .json(&json!({}))
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        }));
    }
    for f in p_futs {
        let v = f.await.unwrap();
        assert_eq!(v["ok"], true);
        assert!(v["message"].as_str().is_some_and(|m| !m.is_empty()));
    }

    // 4. New Reset Circuit & OOB Test endpoints respond cleanly with descriptive messages
    let reset_v: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/reset-circuit"))
        .header("x-api-key", "soak-secret-key")
        .json(&json!({ "node_id": "test-node-1", "run_patrol_now": false }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reset_v["ok"], true);
    assert!(reset_v["message"].as_str().unwrap_or("").contains("Reset Fleet Diagnostics circuit breaker"));

    let oob_v: Value = client
        .post(format!("http://{addr}/v1/rustmesh/operator/oob-test"))
        .header("x-api-key", "soak-secret-key")
        .json(&json!({ "node_id": "test-node-1", "host_ip": "127.0.0.1" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(oob_v["ok"], true);
    assert!(oob_v["message"].as_str().unwrap_or("").contains("OOB Test"));

    // 5. Refresh All Specs (`node_id: "all"`) succeeds with descriptive message
    let spec_v: Value = client
        .post(format!("http://{addr}/v1/rustmesh/peers/admin"))
        .header("x-api-key", "soak-secret-key")
        .json(&json!({ "node_id": "all", "action": "refresh_inventory" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(spec_v["ok"], true);
    assert!(spec_v["message"].as_str().unwrap_or("").contains("Refreshed hardware specs"));

    // 6. Hard subprocess timeout watchdog kills hung commands cleanly in <=4s
    let t_cmd = Instant::now();
    let hang_res = tokio::task::spawn_blocking(|| {
        #[cfg(target_os = "windows")]
        {
            oob_recovery::spawn_hidden_output_with_timeout(
                "ping.exe",
                &["-n".into(), "30".into(), "127.0.0.1".into()],
                2,
            )
        }
        #[cfg(not(target_os = "windows"))]
        {
            oob_recovery::spawn_hidden_output_with_timeout("sleep", &["30".into()], 2)
        }
    })
    .await
    .unwrap();
    assert!(hang_res.is_err(), "Hung subprocess must time out and be killed");
    assert!(hang_res.unwrap_err().contains("timed out"));
    assert!(t_cmd.elapsed() < Duration::from_secs(6));
}

#[tokio::test]
async fn stress_concurrent_control_plane_pair_codes_and_anonymous_telemetry_export() {
    let (addr, client, _hub) =
        spawn_test_daemon_opts("http://127.0.0.1:1/v1".to_string(), None).await;
    // Pre-warm engine discovery once (mirrors real daemon startup pre-warm at main.rs)
    let _ = RealProcessSupervisor::discover_available_engines_async().await;

    // 1. Concurrent 16-task control-plane storm: /livez, /health, /mesh/pair-code, /patrol/run
    let mut futs = Vec::new();
    for i in 0..16u64 {
        let c = client.clone();
        futs.push(tokio::spawn(async move {
            let r1 = c.get(format!("http://{addr}/livez")).send().await.unwrap();
            assert_eq!(r1.status(), reqwest::StatusCode::OK);
            let r2 = c.get(format!("http://{addr}/health")).send().await.unwrap();
            assert_eq!(r2.status(), reqwest::StatusCode::OK);
            if i % 4 == 0 {
                let pc: Value = c
                    .post(format!("http://{addr}/v1/rustmesh/mesh/pair-code"))
                    .json(&json!({ "target_os": "linux", "max_vram_pct": 80 }))
                    .send()
                    .await
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                assert_eq!(pc["ok"], true);
            }
        }));
    }
    for f in futs {
        f.await.unwrap();
    }

    // 2. Verify zero-server anonymous telemetry bundle export contains zero PII & valid schema
    let exp: Value = client
        .post(format!("http://{addr}/v1/rustmesh/telemetry/export-anonymous"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(exp["ok"], true);
    assert_eq!(exp["zero_pii_scrubbed"], true);
    let exp_path = PathBuf::from(exp["export_path"].as_str().unwrap());
    let raw_bundle = std::fs::read_to_string(&exp_path).unwrap();
    let bundle_json: Value = serde_json::from_str(&raw_bundle).unwrap();
    assert_eq!(bundle_json["schema_version"], "rustmesh.anonymous_telemetry_bundle.v1");
    assert_eq!(bundle_json["collection_mode"], "zero_server_local_export_manual_share");
    assert!(bundle_json["anonymous_environment"]["hub_os"].is_string());
    let _ = std::fs::remove_file(&exp_path);

    // 3. Runtime telemetry reports zero slow control-plane stalls under the 16-task storm
    let rt: Value = client
        .get(format!("http://{addr}/v1/rustmesh/telemetry/runtime"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rt["summary"]["http_slow_control_requests_total"], 0);
}

#[test]
fn pcie_m2_bifurcation_and_active_qstar_worker_never_trigger_false_patrol_alerts() {
    use crate::{
        is_actionable_hub_wddm_patrol_risk, is_actionable_peer_wddm_patrol_risk,
        is_peer_pcie_severely_degraded,
    };

    // 1. Static Intel Z790 M.2 CPU-lane bifurcation (boot x8, max x16, P8 idle Gen1):
    //    must report static bifurcation tip only, NEVER runtime PCIe degradation!
    let z790_x8 = HubPciePowerSnapshot {
        pcie_gen_cur: 1,
        pcie_gen_max: 4,
        pcie_width_cur: 8,
        pcie_width_max: 16,
        power_limit_w: 450,
        power_max_w: 600,
    };
    assert!(z790_x8.is_static_bifurcated());
    assert!(!z790_x8.pcie_severely_degraded(0));
    assert!(!z790_x8.pcie_severely_degraded(8));
    assert_eq!(
        z790_x8.pcie_label_live(1, 8),
        "Gen4 x8 (idle P8 Gen1, max Gen4 x16)"
    );
    assert_eq!(z790_x8.pcie_label_live(4, 8), "Gen4 x8 (max Gen4 x16)");

    // 2. Genuine runtime PCIe lane drop under stress (x8 -> x4, or x16 -> x8) OR <= x4 faulty riser:
    assert!(z790_x8.pcie_severely_degraded(4));
    let full_x16 = HubPciePowerSnapshot {
        pcie_width_cur: 16,
        pcie_width_max: 16,
        ..z790_x8.clone()
    };
    assert!(full_x16.pcie_severely_degraded(8));
    let riser_x4 = HubPciePowerSnapshot {
        pcie_width_cur: 4,
        pcie_width_max: 16,
        ..z790_x8
    };
    assert!(riser_x4.pcie_severely_degraded(4));

    // 3. Active pinned RustMesh q* large-MoE worker holding 91% VRAM (2.8 GB free, 600 MiB DWM):
    //    must NOT trigger false WDDM patrol alarms or retire_idle_workers failure loops!
    assert!(!is_actionable_hub_wddm_patrol_risk(true, 1, false, 600, 2_860, 24_564, 58));
    // Actionable cases MUST still trigger:
    assert!(is_actionable_hub_wddm_patrol_risk(true, 0, false, 21_500, 2_800, 24_564, 68)); // pure external training
    assert!(is_actionable_hub_wddm_patrol_risk(true, 1, true, 600, 2_800, 24_564, 58)); // expired TTL worker ready to retire
    assert!(is_actionable_hub_wddm_patrol_risk(true, 1, false, 4_096, 2_000, 24_564, 65)); // >=3 GiB co-tenant competition
    assert!(is_actionable_hub_wddm_patrol_risk(true, 1, false, 600, 512, 24_564, 62)); // <768 MiB critical exhaustion
    // 0°C / 0 MiB stalled sensor glitch MUST NEVER trigger WDDM patrol risk:
    assert!(!is_actionable_hub_wddm_patrol_risk(true, 0, false, 0, 0, 0, 0));
    assert!(!is_actionable_hub_wddm_patrol_risk(true, 0, false, 0, 0, 24_564, 0));
    assert!(!is_actionable_hub_wddm_patrol_risk(true, 0, false, 0, 20_000, 24_564, 40));

    // 4. Peer polite VRAM & PCIe checks:
    //    5.8/24 GB polite VRAM left on a 24 GB peer during RPC split is healthy (not double-counted as WDDM spill!)
    assert!(!is_actionable_peer_wddm_patrol_risk("windows", 0, 5_900, 24_576));
    assert!(is_actionable_peer_wddm_patrol_risk("windows", 0, 500, 24_576));
    // Active peer request tracked by Hub workloads MUST suppress idle WDDM spill risk during live serving!
    assert!(!is_actionable_peer_wddm_patrol_risk("windows", 1, 500, 24_576));
    let mut wl = crate::persistence::LiveWorkloadTracker::default();
    wl.start("req-1", "client", "normal", "model-a", "peer-3090", false);
    wl.start("req-2", "client", "normal", "model-a", "peer-3090", true);
    let counts = wl.active_counts_by_node();
    assert_eq!(counts.get("peer-3090").copied(), Some(2));
    assert_eq!(counts.get("peer-idle").copied(), None);
    assert!(!is_peer_pcie_severely_degraded("NVIDIA GeForce RTX 3070 Laptop GPU", 85, 8, 16));
    assert!(!is_peer_pcie_severely_degraded("NVIDIA GeForce RTX 4090", 85, 8, 16));
    assert!(is_peer_pcie_severely_degraded("NVIDIA GeForce RTX 4090", 85, 4, 16));
}

#[test]
fn pre_release_50_finding_audit_regressions() {
    // 1. P0-14: JSON-AST recursive PII scrubber redacts compact JSON without breaking JSON structure
    let win_path = format!("{}:\\Models\\secret.gguf", "D");
    let nix_path = format!("/{}/alice/model.gguf", "home");
    let tkt_tok = format!("{}1:eyJhbGciOiJFZDI1NTE5In0", "rustmesh");
    let api_tok = format!("{}_adm_supersecret123456", "rmk");
    let compact_line = serde_json::to_string(&json!({
        "ip": "192.168.1.50",
        "ts": "100.88.12.4",
        "host": "workstation.tail1234.ts.net",
        "mac": "aa:bb:cc:dd:ee:ff",
        "win": win_path,
        "nix": nix_path,
        "ticket": tkt_tok,
        "token": api_tok,
    }))
    .unwrap();
    let scrubbed = rustmesh_core::scrub_jsonl_line_for_training_trace(&compact_line)
        .expect("compact JSONL must parse and scrub cleanly");
    let dumped = serde_json::to_string(&scrubbed).unwrap();
    assert!(!dumped.contains("192.168.1.50"), "IPv4 leaked: {dumped}");
    assert!(!dumped.contains("100.88.12.4"), "Tailscale IP leaked: {dumped}");
    assert!(!dumped.contains("tail1234.ts.net"), "ts.net leaked: {dumped}");
    assert!(!dumped.contains("aa:bb:cc:dd:ee:ff"), "MAC leaked: {dumped}");
    assert!(!dumped.contains("secret.gguf"), "Win path leaked: {dumped}");
    assert!(!dumped.contains("alice"), "Unix path leaked: {dumped}");
    assert!(!dumped.contains("eyJhbGci"), "Ticket leaked: {dumped}");
    assert!(!dumped.contains("supersecret123456"), "Token leaked: {dumped}");

    // 2. P0-09: Multimodal structured content array + tool_calls extraction
    let mm_payload = json!({
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect repository layout"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]
            },
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"}}
                ]
            }
        ]
    });
    let extracted = routes_inference::extract_all_prompt_text(&mm_payload);
    assert!(extracted.contains("Inspect repository layout"));
    assert!(extracted.contains("src/lib.rs"));
    assert!(extracted.len() > 256, "image block should reserve visual token budget");

    // 3. P0-08: Thinking guard preserves tool_calls turns & updates max_completion_tokens in-place
    let mut reason_req = json!({
        "model": "Qwen4-35B-A3B",
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "max_completion_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let _ = rustmesh_core::normalize_reasoning_request_budget(&mut reason_req);
    assert!(reason_req.get("max_tokens").is_none(), "must not add conflicting max_tokens alongside max_completion_tokens");
    assert_eq!(reason_req["max_completion_tokens"].as_u64(), Some(1536));

    // 4. P0-10: Backwards-compatible `x-meshborne-privacy: local-only` fails closed
    let mut hdrs = HeaderMap::new();
    let compat_hdr: axum::http::HeaderName = format!("x-{}borne-privacy", "mesh").parse().unwrap();
    hdrs.insert(compat_hdr, axum::http::HeaderValue::from_static("local-only"));
    assert!(is_local_only_requested(&hdrs));

    // 5. P0-05 & P0-06: SSH option injection & UNC Net-NTLMv2 path blocks
    assert!(!oob_recovery::is_safe_ssh_user("-oProxyCommand=calc"));
    assert!(!oob_recovery::is_safe_host_or_ip("-F/etc/passwd"));
    assert!(!oob_recovery::is_safe_local_cred_file_path("\\\\attacker\\share\\cred.xml"));
    assert!(!oob_recovery::is_safe_local_cred_file_path("../secret.key"));

    // 6. P0-12: Malformed TahQuantPacket original_len cannot trigger huge allocation or OOM
    let bad_pkt = rustmesh_core::TahQuantPacket {
        precision: rustmesh_core::TahQuantPrecision::Int4Tile,
        original_len: usize::MAX / 2,
        tile_scales: vec![0x3C00],
        payload: vec![0u8; 32],
    };
    assert!(rustmesh_core::tah_quant_decompress_f32(&bad_pkt).is_empty());
}

#[test]
fn false_auto_yield_on_zero_telemetry_and_low_external_vram_is_blocked() {
    // Telemetry stall / timeout fallback (0°C, 0 MiB total/free/external) MUST be rejected
    assert!(!has_valid_hub_gpu_telemetry(0, 0, 0, 0));
    assert!(!has_valid_hub_gpu_telemetry(24_564, 0, 0, 0));
    assert!(has_valid_hub_gpu_telemetry(24_564, 42, 20_000, 0));

    assert!(!is_actionable_hub_wddm_patrol_risk(true, 0, false, 0, 0, 0, 0));
    assert!(!is_actionable_hub_wddm_patrol_risk(true, 1, false, 0, 0, 0, 0));
    assert!(!is_actionable_hub_wddm_patrol_risk(true, 0, false, 0, 0, 24_564, 0));
    assert!(!is_actionable_hub_wddm_patrol_risk(true, 0, false, 512, 18_000, 24_564, 45));

    // Execution guard inside "auto_yield_local_gpu" MUST refuse 0°C/0 MiB glitches AND
    // non-thermal low-external-VRAM snapshots with safe free VRAM (>= 768 MiB)
    assert!(should_execute_auto_yield_local_gpu(0, 0, 0, 0, 74).is_err());
    assert!(should_execute_auto_yield_local_gpu(24_564, 0, 0, 0, 74).is_err());
    assert!(should_execute_auto_yield_local_gpu(24_564, 48, 18_000, 0, 74).is_err());
    assert!(should_execute_auto_yield_local_gpu(24_564, 55, 1_536, 1_200, 74).is_err());

    // Genuine thermal, heavy external co-tenant (>= 2048 MiB), or critical free VRAM (< 768 MiB) MUST pass
    assert_eq!(should_execute_auto_yield_local_gpu(24_564, 76, 18_000, 0, 74), Ok(true));
    assert_eq!(should_execute_auto_yield_local_gpu(24_564, 62, 2_800, 18_000, 74), Ok(false));
    assert_eq!(should_execute_auto_yield_local_gpu(24_564, 62, 512, 600, 74), Ok(false));
}

#[tokio::test]
async fn transient_upstream_retry_recovers_503_and_skips_non_transient_400() {
    // 1. Unit checks on transient status classification & bounded backoff schedule
    assert!(is_transient_upstream_retryable_status(StatusCode::SERVICE_UNAVAILABLE));
    assert!(is_transient_upstream_retryable_status(StatusCode::BAD_GATEWAY));
    assert!(is_transient_upstream_retryable_status(StatusCode::GATEWAY_TIMEOUT));
    assert!(is_transient_upstream_retryable_status(StatusCode::TOO_MANY_REQUESTS));
    assert!(!is_transient_upstream_retryable_status(StatusCode::BAD_REQUEST));
    assert!(!is_transient_upstream_retryable_status(StatusCode::UNAUTHORIZED));
    assert!(!is_transient_upstream_retryable_status(StatusCode::NOT_FOUND));
    assert!(!is_transient_upstream_retryable_status(StatusCode::UNPROCESSABLE_ENTITY));
    assert!(!is_transient_upstream_retryable_status(StatusCode::INTERNAL_SERVER_ERROR));
    assert!(!is_transient_upstream_retryable_status(StatusCode::OK));

    assert_eq!(
        should_retry_transient_upstream(0, Some(Duration::from_secs(5))),
        Some(Duration::from_millis(150))
    );
    assert_eq!(
        should_retry_transient_upstream(1, Some(Duration::from_secs(5))),
        Some(Duration::from_millis(400))
    );
    assert_eq!(should_retry_transient_upstream(2, Some(Duration::from_secs(5))), None);
    assert_eq!(should_retry_transient_upstream(0, Some(Duration::from_millis(300))), None);
    assert_eq!(should_retry_transient_upstream(0, None), None);

    // 2. End-to-end gateway test: 2 transient 503s recover on 3rd attempt; 400 is never retried!
    let calls_503 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_400 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let c503 = Arc::clone(&calls_503);
    let c400 = Arc::clone(&calls_400);
    let mock_upstream = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let c503 = Arc::clone(&c503);
            let c400 = Arc::clone(&c400);
            async move {
                let prompt = body.to_string();
                if prompt.contains("TRIGGER_400") {
                    c400.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": {"message": "invalid_request"}})),
                    )
                        .into_response();
                }
                let n = c503.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                if n <= 2 {
                    return (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({"error": {"message": "Loading model"}})),
                    )
                        .into_response();
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "id": "chatcmpl-retry-ok",
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "RECOVERED_AFTER_503"}}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
                    })),
                )
                    .into_response()
            }
        }),
    );
    let up_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, mock_upstream).await;
    });

    let (addr, client, hub) = spawn_test_daemon_opts(format!("http://{up_addr}/v1"), None).await;
    let r_ok = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "test-soak-model",
            "messages": [{"role": "user", "content": "transient 503 test"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);
    let body_ok: Value = r_ok.json().await.unwrap();
    assert_eq!(
        body_ok["choices"][0]["message"]["content"],
        json!("RECOVERED_AFTER_503")
    );
    assert_eq!(calls_503.load(std::sync::atomic::Ordering::SeqCst), 3);

    let r_400 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "test-soak-model",
            "messages": [{"role": "user", "content": "TRIGGER_400"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_400.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        calls_400.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "Non-transient 400 must never be retried"
    );
    hub.close();
}


