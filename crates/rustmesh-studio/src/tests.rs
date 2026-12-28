use super::*;

#[test]
#[ignore = "requires RUSTMESH_ENDPOINT and a running authenticated gateway with live Studio telemetry"]
fn live_native_page_navigation_and_shortcuts() {
    // This exercises production page controls with real telemetry. It does not
    // dispatch settings, lifecycle or inference actions, or certify those actions.
    fn frame(
        app: &mut RustMeshStudioApp,
        ctx: &egui::Context,
        size: egui::Vec2,
        events: Vec<egui::Event>,
        modifiers: egui::Modifiers,
    ) -> (egui::FullOutput, egui::Rect) {
        let snap = app.backend.snapshot.lock().expect("snapshot lock").clone();
        assert!(snap.online, "live gateway disconnected during native navigation");
        assert!(
            snap.last_ws_frame_at.is_some_and(|t| t.elapsed() < Duration::from_secs(5)),
            "fresh live telemetry is required for every native test frame"
        );
        let mut nav_rect = egui::Rect::NOTHING;
        let output = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                events,
                modifiers,
                ..Default::default()
            },
            |ctx| {
                app.handle_global_keyboard_shortcuts(ctx);
                nav_rect = egui::TopBottomPanel::top("live_native_navigation")
                    .show(ctx, |ui| app.render_page_navigation(ui))
                    .response.rect;
                egui::CentralPanel::default().show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        let elapsed = app.started_at.elapsed().as_secs_f64();
                        match app.active_tab {
                            NavTab::Topology => app.render_topology_tab(ui, &snap, elapsed),
                            NavTab::DeployNodes => app.render_deploy_nodes_tab(ui, &snap),
                            NavTab::HardwareAndBench => {
                                if app.page(NavTab::HardwareAndBench) == Page::Trial {
                                    app.trial.render(ui, &app.backend, &snap);
                                } else {
                                    app.render_hardware_and_bench_tab(ui, &snap);
                                }
                            }
                            NavTab::FleetOperator => app.render_fleet_operator_tab(ui, &snap, elapsed),
                            NavTab::ConfigAndAudit => app.render_config_and_audit_tab(ui, &snap),
                        }
                    });
                });
                app.render_shortcuts_modal_if_open(ctx);
            },
        );
        assert!(app.backend.in_flight_snapshot().is_empty(), "navigation dispatched an action");
        assert!(
            app.backend.audit_log.lock().expect("audit lock").iter()
                .all(|event| !matches!(event.method.as_str(), "POST" | "PUT" | "PATCH" | "DELETE")),
            "navigation issued a mutating gateway request"
        );
        (output, nav_rect)
    }

    fn label_centre(shape: &egui::epaint::Shape, label: &str, visible: egui::Rect) -> Option<egui::Pos2> {
        match shape {
            egui::epaint::Shape::Vec(shapes) => shapes.iter().find_map(|s| label_centre(s, label, visible)),
            egui::epaint::Shape::Text(text) if text.galley.text() == label => {
                let rect = egui::Rect::from_min_size(text.pos, text.galley.size());
                let centre = rect.center();
                visible.contains(centre).then_some(centre)
            }
            _ => None,
        }
    }

    fn click(app: &mut RustMeshStudioApp, ctx: &egui::Context, size: egui::Vec2, at: egui::Pos2) {
        for pressed in [true, false] {
            let _ = frame(app, ctx, size, vec![
                egui::Event::PointerMoved(at),
                egui::Event::PointerButton {
                    pos: at,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ], egui::Modifiers::NONE);
        }
    }

    fn key(app: &mut RustMeshStudioApp, ctx: &egui::Context, size: egui::Vec2,
        key: egui::Key, modifiers: egui::Modifiers) {
        for pressed in [true, false] {
            let _ = frame(app, ctx, size, vec![egui::Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            }], modifiers);
        }
    }

    let endpoint = std::env::var("RUSTMESH_ENDPOINT")
        .expect("set RUSTMESH_ENDPOINT to the authorised gateway");
    let parsed = reqwest::Url::parse(endpoint.trim()).expect("valid gateway URL");
    assert!(matches!(parsed.scheme(), "http" | "https"));
    assert!(parsed.username().is_empty() && parsed.password().is_none());
    assert!(matches!(parsed.path(), "" | "/"), "use the gateway origin, without /v1");
    let mut app = RustMeshStudioApp::new(endpoint.trim().trim_end_matches('/').to_string());
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let ready = app.backend.snapshot.lock().expect("snapshot lock")
            .last_ws_frame_at.is_some_and(|at| at.elapsed() < Duration::from_secs(5));
        if ready {
            break;
        }
        assert!(Instant::now() < deadline, "no fresh native telemetry within 20 seconds");
        std::thread::sleep(Duration::from_millis(40));
    }
    assert!(NavTab::HardwareAndBench.pages().iter().any(|&(p, _)| p == Page::Trial));
    let keys = [egui::Key::Num1, egui::Key::Num2, egui::Key::Num3,
        egui::Key::Num4, egui::Key::Num5];
    let command = egui::Modifiers {
        command: true,
        ctrl: !cfg!(target_os = "macos"),
        mac_cmd: cfg!(target_os = "macos"),
        ..Default::default()
    };
    let mut pages_visited = 0;
    for size in [egui::vec2(980.0, 640.0), egui::vec2(1380.0, 860.0), egui::vec2(1920.0, 1080.0)] {
        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        for (tab, shortcut) in NavTab::ALL.into_iter().zip(keys) {
            let (_, nav) = frame(&mut app, &ctx, size, Vec::new(), egui::Modifiers::NONE);
            // Clicking unused navigation background releases a previous focus
            // through the real input path before the global keyboard shortcut.
            click(&mut app, &ctx, size, egui::pos2(nav.right() - 2.0, nav.center().y));
            key(&mut app, &ctx, size, shortcut, command);
            assert_eq!(app.active_tab, tab, "workspace keyboard shortcut");
            for &(page, label) in tab.pages() {
                let _ = frame(&mut app, &ctx, size, Vec::new(), egui::Modifiers::NONE);
                let (paint, nav) = frame(&mut app, &ctx, size, Vec::new(), egui::Modifiers::NONE);
                let at = paint.shapes.iter().find_map(|clipped| {
                    label_centre(&clipped.shape, label, clipped.clip_rect.intersect(nav))
                }).unwrap_or_else(|| panic!("native page control is not visible: {label}"));
                click(&mut app, &ctx, size, at);
                assert_eq!(app.page(tab), page, "native page click: {label}");
                let (paint, _) = frame(&mut app, &ctx, size, Vec::new(), egui::Modifiers::NONE);
                let meshes = ctx.tessellate(paint.shapes, paint.pixels_per_point);
                assert!(!meshes.is_empty(), "page produced no native geometry: {label}");
                for mesh in meshes {
                    if let egui::epaint::Primitive::Mesh(mesh) = mesh.primitive {
                        assert!(mesh.vertices.iter().all(|v| v.pos.is_finite() && v.uv.is_finite()),
                            "non-finite native geometry: {label}");
                    }
                }
                pages_visited += 1;
            }
            println!("Native navigation {} at {}x{}", tab.title(), size.x, size.y);
        }
        let (_, nav) = frame(&mut app, &ctx, size, Vec::new(), egui::Modifiers::NONE);
        click(&mut app, &ctx, size, egui::pos2(nav.right() - 2.0, nav.center().y));
        key(&mut app, &ctx, size, egui::Key::F1, egui::Modifiers::NONE);
        assert!(app.show_shortcuts_modal, "F1 must open native shortcuts");
        key(&mut app, &ctx, size, egui::Key::Escape, egui::Modifiers::NONE);
        assert!(!app.show_shortcuts_modal, "Escape must dismiss native shortcuts");
    }
    let expected = NavTab::ALL.iter().map(|tab| tab.pages().len()).sum::<usize>() * 3;
    assert_eq!(pages_visited, expected);
    println!("Validated {pages_visited} live native page visits, 15 workspace shortcuts and 3 help open/close cycles; action and native graphics acceptance remain separate.");
}

#[test]
#[ignore = "requires a current enrolled peer snapshot from the authenticated hub"]
fn live_peer_readiness_needs_evidence() {
    use crate::smart_fit::extract_peer_fit_summaries;
    let data = std::env::var("RUSTMESH_TEST_PEERS").unwrap();
    let mut rows: Vec<serde_json::Value> = serde_json::from_str(&data).unwrap();
    let inventory = |list: &[serde_json::Value]| {
        extract_peer_fit_summaries(&serde_json::Value::Array(list.to_vec()))
    };
    let current = inventory(&rows);
    assert_eq!(current.len(), rows.len());
    assert!(current.iter().any(|p| p.is_cooperative_rpc_eligible()));
    for peer in &current {
        if peer.warm_models.is_empty() || peer.openai_endpoint.is_none() {
            assert!(!peer.remote_serving());
        }
    }
    if let Ok(state) = std::env::var("RUSTMESH_TEST_COMPUTE") {
        let compute: serde_json::Value = serde_json::from_str(&state).unwrap();
        let available = crate::smart_fit::placement_peers(
            &serde_json::Value::Array(rows.clone()),
            &compute,
        );
        let mut held = 0;
        for row in &available {
            if row.rpc_reserved {
                held += 1;
                assert!(!row.is_cooperative_rpc_eligible());
            }
        }
        for worker in compute["managed_os_workers"].as_array().unwrap() {
            for rpc in worker["rpc_peers"].as_array().unwrap() {
                if let Some(row) = available.iter().find(|p| p.rpc_endpoint.as_deref() == rpc.as_str()) {
                    assert!(row.rpc_reserved);
                }
            }
        }
        println!("Live RPC inventory: {held} reserved, {} eligible",
            available.iter().filter(|r| r.is_cooperative_rpc_eligible()).count());
    }
    // Loss of evidence must not manufacture access, freshness or LAN speed.
    for p in &mut rows {
        let row = p.as_object_mut().unwrap();
        for field in ["auth_verified", "heartbeat_age_s", "heartbeat_age_secs", "stale",
            "last_heartbeat_epoch_s", "rtt_ms", "os_family", "system_inventory"] {
            row.remove(field);
        }
        let node = row.get_mut("node").unwrap().as_object_mut().unwrap();
        for field in ["rtt_ms", "os_family", "last_seen_epoch_s"] {
            node.remove(field);
        }
    }
    for peer in inventory(&rows) {
        assert!(peer.stale && !peer.healthy);
        assert!(!peer.is_cooperative_rpc_eligible() && !peer.remote_serving());
        assert_eq!(peer.rtt_label(), "RTT unavailable");
        assert_eq!(peer.os_family, "unknown");
    }
}

#[test]
#[ignore = "requires a local GGUF, a feasible workload and current authenticated peer and hub reports"]
fn live_cooperative_payload_matches_selected_gpus() {
    use crate::smart_fit::build_smart_fit_execution_plan_with_workload;
    use crate::views_hardware_loader::cooperative_split_payload;
    use rustmesh_core::wan_split_planner::SplitWorkload;
    let read = |key| serde_json::from_str::<serde_json::Value>(&std::env::var(key).unwrap()).unwrap();
    let work: SplitWorkload = serde_json::from_value(read("RUSTMESH_TEST_WORKLOAD")).unwrap();
    let file = std::env::var("RUSTMESH_TEST_GGUF").unwrap();
    let bytes = rustmesh_core::total_gguf_model_bytes(std::path::Path::new(&file));
    let alias = rustmesh_core::cross_os_file_name(&file);
    let kv = match work.kv_bits {
        4 => "q4_0",
        8 => "q8_0",
        16 => "f16",
        _ => panic!("Unsupported cache precision"),
    };
    let plan = build_smart_fit_execution_plan_with_workload(
        &file, bytes, &LoadTargetScope::CooperativeMesh, "auto", work.context_tokens, kv,
        &read("RUSTMESH_TEST_COMPUTE"), &read("RUSTMESH_TEST_PEERS"),
        &read("RUSTMESH_TEST_CATALOGUE"), false, Some(&work), true,
    );
    assert!(plan.blocking_error.is_none(), "{:?}", plan.blocking_error);
    let body = cooperative_split_payload(&plan, false, alias, &file, alias);
    let peers = plan.target_devices.iter().filter(|d| d.is_remote).count();
    assert!(peers > 0 && plan.target_devices.len() >= 2);
    assert_eq!(peers, body["rpc_peers"].as_array().unwrap().len());
    assert_eq!(body["parallel_slots"], work.parallel_slots);
    assert_eq!(body["context_tokens"], work.context_tokens);
    assert_eq!(body["tensor_split"].as_str().unwrap().split(',').count(), plan.target_devices.len());
    let remote_only = peers == plan.target_devices.len();
    if remote_only {
        let expected = (0..peers).map(|i| format!("RPC{i}")).collect::<Vec<_>>().join(",");
        assert_eq!(body["device"], expected);
    } else {
        assert!(body.get("device").is_none());
    }
    println!("Live payload verified, {peers} peers, remote GPUs only = {remote_only}");
}

#[test]
#[ignore = "requires the current compute state and a local GGUF with enough free RAM"]
fn live_cpu_plan_and_launch_arguments() {
    use crate::smart_fit::build_smart_fit_execution_plan;
    use crate::views_hardware_loader::cpu_payload;

    let path = std::env::var("RUSTMESH_TEST_GGUF").unwrap();
    let bytes = rustmesh_core::total_gguf_model_bytes(std::path::Path::new(&path));
    assert!(bytes > 0);
    let compute: serde_json::Value =
        serde_json::from_str(&std::env::var("RUSTMESH_TEST_COMPUTE").unwrap()).unwrap();
    let plan = |state: &serde_json::Value| {
        build_smart_fit_execution_plan(
            &path, bytes, &LoadTargetScope::LocalHubOnly, "local_cpu", 4096, "auto",
            state, state, state, false,
        )
    };
    let accepted = plan(&compute);
    assert!(accepted.blocking_error.is_none(), "{:?}", accepted.blocking_error);
    assert!(accepted.split_rpc_endpoints.is_empty() && !accepted.uses_wan_peers);
    assert_eq!(accepted.total_vram_needed_gib, 0.0);
    let required = accepted.target_devices[0].assigned_gib;
    assert!(required > accepted.weights_gib && required <= accepted.host_ram_safe_ceiling_gib);
    let alias = rustmesh_core::cross_os_file_name(&path);
    let body = cpu_payload(&accepted, &path, alias);
    assert_eq!(body["model"], path);
    assert_eq!(body["served_model_alias"], alias);
    assert_eq!(body["device"], "none");
    assert_eq!(body["n_gpu_layers"], 0);
    assert_eq!(body["kv_cache_quant"], "q8_0");
    assert_eq!(body["context_tokens"], accepted.context_tokens);
    assert_eq!(body["parallel_slots"], 1);
    assert_eq!(body["spec_type"], "none");
    assert!(body.get("rpc_peers").is_none());
    println!("CPU estimate {required:.3} GiB against {:.3} GiB budget", accepted.host_ram_safe_ceiling_gib);
    let mut missing = compute;
    missing["local_host"].as_object_mut().unwrap().remove("free_ram_mib");
    assert!(plan(&missing).blocking_error.is_some());
}

#[test]
fn cooperative_model_metadata_failure_blocks_launch() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let model = std::env::temp_dir().join(format!(
        "rustmesh_studio_invalid_layout_{}_{nonce}.gguf",
        std::process::id()
    ));
    std::fs::write(&model, b"GGUF").unwrap();
    let compute_state = serde_json::json!({
        "local_gpu_sample_age_ms": 0,
        "local_gpu": {
            "name": "local-device",
            "free_mib": 16_384,
            "wddm_safe_allocatable_mib": 16_384
        }
    });
    let peers = serde_json::json!({
        "enrolled_quic_mesh_peers": [{
            "auth_verified": true,
            "gpus": [{"index": 0}],
            "rpc_endpoint": "127.0.0.1:1",
            "heartbeat_age_s": 0,
            "stale": false,
            "node": {
                "node_id": "remote-device",
                "hostname": "remote-device",
                "wddm_safe_mib": 8_192,
                "total_vram_or_uma_mib": 8_192,
                "rtt_ms": 1.0
            }
        }]
    });
    let result = crate::smart_fit::build_smart_fit_execution_plan(
        model.to_str().unwrap(),
        4,
        &LoadTargetScope::CooperativeMesh,
        "auto",
        8_192,
        "q8_0",
        &compute_state,
        &peers,
        &serde_json::json!({}),
        false,
    );
    std::fs::remove_file(model).unwrap();
    assert!(result.blocking_error.is_some());
    assert!(result.split_rpc_endpoints.is_empty());
}


    #[test]
    fn node_agent_join_command_builder_respects_os_route_and_vram_cap() {
        let mut spec = NodeAgentDeploySpec {
            target_os: "windows".into(),
            max_vram_pct: 78,
            ..Default::default()
        };
        let cmd = spec.build_join_command(
            "rustmesh-node join rustmesh1:abc --start-rpc --auto-openai",
            "rustmesh-node join rustmesh1:ts --start-rpc --auto-openai",
        );
        assert!(cmd.starts_with("rustmesh-node.exe join rustmesh1:abc"));
        assert!(cmd.contains("--max-vram-pct 78"));

        spec.target_os = "linux".into();
        spec.route_mode = "tailscale".into();
        spec.start_rpc = false;
        let ts_cmd = spec.build_join_command(
            "rustmesh-node join rustmesh1:abc --start-rpc --auto-openai --max-vram-pct 90",
            "rustmesh-node join rustmesh1:ts --start-rpc --auto-openai --max-vram-pct 90",
        );
        assert!(ts_cmd.starts_with("./rustmesh-node join rustmesh1:ts"));
        assert!(!ts_cmd.contains("--start-rpc"));
        assert_eq!(ts_cmd.matches("--max-vram-pct").count(), 1);
        assert!(ts_cmd.ends_with("--max-vram-pct 78"));

        // Offline message must NOT be corrupted with CLI flags
        let offline = spec.build_join_command("Hub offline. Start the local Hub.", "");
        assert_eq!(offline, "Hub offline. Start the local Hub.");
    }

    #[test]
    fn daemon_launch_config_exposes_all_explicit_env_vars() {
        let cfg = DaemonLaunchConfig::detect_explicit_defaults();
        let envs = cfg.env_preview_lines();
        assert!(envs.iter().any(|(k, _)| k == "RUSTMESH_BIND"));
        assert!(envs.iter().any(|(k, _)| k == "RUSTMESH_ENABLE_LAN_MESH"));
        assert!(envs.iter().any(|(k, _)| k == "RUSTMESH_SHARD_DIR"));
    }

    #[test]
    fn headless_egui_renders_all_five_studio_tabs_without_panic() {
        let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
        let snap = ClusterLiveSnapshot {
            online: true,
            last_sync_utc: "12:00:00 UTC".to_string(),
            compute_state: serde_json::json!({
                "version": "2.3.0",
                "total_pooled_healthy_vram_mib": 40960,
                "total_cluster_vram_mib": 57344,
                "healthy_quic_peer_count": 2,
                "latency_p50_ms": 12,
                "latency_p95_ms": 34,
                "completed_requests": 42,
                "open_notification_count": 0,
                "local_gpu": { "free_mib": 18000, "power_draw_w": 115, "util_pct": 42, "external_cotenant_used_mib": 6144 },
                "yield_local_gpu": { "enabled": false },
                "live_workloads": {
                    "active_count": 1,
                    "active_jobs": [
                        {
                            "request_id": "rm-test-1",
                            "client_tag": "workspace-alpha",
                            "priority": "tier1_foreground_project",
                            "model": "qwen3-32b-q4",
                            "routed_node": "hub-1",
                            "streaming": true,
                            "elapsed_ms": 420
                        }
                    ],
                    "recent_jobs": [
                        {
                            "request_id": "rm-test-0",
                            "client_tag": "workspace-beta",
                            "priority": "tier0_realtime",
                            "model": "qwen3-8b-q4",
                            "routed_node": "hub-1",
                            "status": "OK",
                            "latency_ms": 310,
                            "completion_tokens": 48,
                            "tok_per_s": 154.8,
                            "completed_at_utc": "2026-12-15T12:00:00Z"
                        }
                    ]
                }
            }),
            diagnostics: serde_json::json!({
                "cluster_totals": { "memory_efficiency_score": 92 },
                "topology_nodes": [
                    {
                        "node_id": "hub-1", "display_name": "Primary Hub", "role": "hub",
                        "gpu_model": "RTX 4090", "remote_addr": "127.0.0.1", "connection_route": "local_hub",
                        "healthy": true, "auth_verified": true, "usable_vram_mib": 20000,
                        "vram_share_pct": 50.0, "tflops_share_pct": 60.0, "gpu_temp_c": 52,
                        "gpu_power_w": 110, "rtt_ms": 0.01, "link_gbps": 64.0, "pcie_link": "Gen4 x16",
                        "quic_lost_packets": 0
                    },
                    {
                        "node_id": "peer-1", "display_name": "workstation-peer", "role": "peer",
                        "gpu_model": "RTX 3090", "remote_addr": "192.0.2.15:11436", "connection_route": "lan",
                        "healthy": true, "auth_verified": true, "usable_vram_mib": 20000,
                        "vram_share_pct": 50.0, "tflops_share_pct": 40.0, "gpu_temp_c": 44,
                        "gpu_power_w": 90, "rtt_ms": 0.45, "link_gbps": 1.0, "pcie_link": "Gen3 x16",
                        "quic_lost_packets": 0
                    }
                ],
                "bottlenecks": []
            }),
            patrol: serde_json::json!({
                "patrol": {
                    "total_patrol_cycles": 12,
                    "total_autonomous_heals": 2,
                    "proactive_routines": [
                        {"id": "R1_ThermalAndVramGuard", "cadence": "Every 15s", "trigger": "Warn 76C · Auto-Yield 79C · Auto-Resume 70C", "status": "ACTIVE"}
                    ],
                    "thresholds": {
                        "patrol_interval_secs": 15, "thermal_warn_c": 76, "thermal_auto_yield_c": 79,
                        "thermal_resume_c": 70, "thermal_critical_c": 86,
                        "disk_low_gb": 20.0, "mesh_advisor_enabled": true, "mesh_advisor_model": "rustmesh-operator-small"
                    },
                    "advisor": {
                        "invocations": 1, "model_used": "rustmesh-operator-small", "routed_node": "peer-1",
                        "latency_ms": 140, "last_diagnosis": "All nodes nominal.", "last_status": "LIVE_MESH_INFERENCE_OK"
                    },
                    "endpoint_beliefs": [
                        {"node_id": "hub-1", "variational_free_energy": 0.0, "health_probability": 1.0, "recommended_action": "none", "counterfactual_safety_verdict": "NOMINAL"}
                    ]
                },
                "standby_hub_failover": { "promoted_standby_node_id": "peer-1" }
            }),
            fleet_models: serde_json::json!({
                "ok": true,
                "transport": "encrypted_quic_bbr_blake3",
                "auto_sync_fit_models": false,
                "hub_model_count": 1,
                "peer_count": 1,
                "active_sync_count": 0,
                "models": [
                    {
                        "file_name": "demo-8b-q4_k_m.gguf",
                        "size_bytes": 5_000_000_000u64,
                        "size_gb": 4.66,
                        "needed_vram_mib": 5625,
                        "synced_peers": 0,
                        "total_peers": 1,
                        "fit_missing_peers": 1,
                        "peer_states": [
                            {
                                "node_id": "peer-1",
                                "display_name": "workstation-peer",
                                "status": "missing_fit",
                                "fits_single_vram": true,
                                "fits_disk": true
                            }
                        ]
                    }
                ],
                "active_sync_jobs": [],
                "recent_sync_jobs": []
            }),
            ..Default::default()
        };

        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        for &(w, h) in &[(980.0f32, 640.0f32), (1380.0f32, 860.0f32), (1920.0f32, 1080.0f32)] {
            for (tab, page) in NavTab::ALL.into_iter().flat_map(|tab|
                tab.pages().iter().map(move |&(page, _)| (tab, page))) {
                app.open_page(tab, page);
                assert_eq!(app.page(app.active_tab), page);
                let raw = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(w, h))),
                    ..Default::default()
                };
                let _ = ctx.run(raw, |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        app.render_page_navigation(ui);
                        app.render_top_header(ui, &snap);
                        match tab {
                            NavTab::Topology => app.render_topology_tab(ui, &snap, 1.5),
                            NavTab::DeployNodes => app.render_deploy_nodes_tab(ui, &snap),
                            NavTab::HardwareAndBench => app.render_hardware_and_bench_tab(ui, &snap),
                            NavTab::FleetOperator => app.render_fleet_operator_tab(ui, &snap, 1.5),
                            NavTab::ConfigAndAudit => app.render_config_and_audit_tab(ui, &snap),
                        }
                    });
                });
            }
        }
        assert_eq!(NavTab::DeployNodes.title(), "Add nodes");
        assert_eq!(NavTab::HardwareAndBench.title(), "Models & hardware");
        assert_eq!(NavTab::FleetOperator.title(), "Fleet health");
        let extracted = RustMeshStudioApp::extract_topology_nodes(&snap);
        assert_eq!(extracted.len(), 2);
        assert_eq!(extracted[0].display_name, "Primary Hub");
        assert_eq!(extracted[1].display_name, "workstation-peer");
        // A URL on loopback alone cannot establish where a catalogue file lives.
        let mut state = snap;
        let bound = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = bound.local_addr().unwrap();
        app.daemon_cfg.http_bind = address.to_string();
        app.backend.base_url = format!("http://{address}");
        state.compute_state["os_family"] = serde_json::json!(std::env::consts::OS);
        assert!(app.hub_files_are_local(&state));
        state.compute_state["os_family"] = serde_json::Value::Null;
        assert!(!app.hub_files_are_local(&state));
        state.compute_state["os_family"] = serde_json::json!(std::env::consts::OS);
        app.daemon_cfg.http_bind = std::net::SocketAddr::new(address.ip(), 0).to_string();
        assert!(!app.hub_files_are_local(&state));
    }

    #[test]
    fn studio_guardrail_edits_and_auto_sync_resist_stale_ws_clobber_and_render_offline() {
        let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
        app.op_thermal_warn_c = 62;
        app.op_thermal_yield_c = 67;
        app.op_hub_vram_shield_pct = 90;
        app.op_thresholds_dirty = true;
        app.op_auto_sync_fit_models = true;
        app.auto_sync_saving_until = Some(Instant::now() + Duration::from_secs(2));

        let stale_snap = ClusterLiveSnapshot {
            online: true,
            compute_state: serde_json::json!({
                "latency_p50_ms": 100.0,
                "latency_p95_ms": 145.4,
                "yield_local_gpu": { "enabled": false }
            }),
            patrol: serde_json::json!({
                "patrol": {
                    "thresholds": {
                        "thermal_warn_c": 70,
                        "thermal_auto_yield_c": 74,
                        "hub_vram_shield_pct": 80
                    }
                }
            }),
            fleet_models: serde_json::json!({
                "auto_sync_fit_models": false,
                "models": []
            }),
            ..Default::default()
        };

        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 800.0))),
            ..Default::default()
        };
        let _ = ctx.run(raw.clone(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_topology_tab(ui, &stale_snap, 0.5);
                app.render_hardware_and_bench_tab(ui, &stale_snap);
                app.render_fleet_operator_tab(ui, &stale_snap, 0.5);
            });
        });
        // Unsaved guardrail edits and in-flight Auto-Sync toggle MUST NOT be clobbered by stale WS frames
        assert_eq!(app.op_thermal_warn_c, 62);
        assert_eq!(app.op_thermal_yield_c, 67);
        assert_eq!(app.op_hub_vram_shield_pct, 90);
        assert!(app.op_auto_sync_fit_models);

        // Saving-in-flight guard (after clicking Save) also protects against stale frames
        app.op_thresholds_dirty = false;
        let draft = app.operator_settings_payload();
        app.op_save.begin(&app.backend, "/v1/rustmesh/operator/config", "Save operator settings", draft, true);
        let _ = ctx.run(raw.clone(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_fleet_operator_tab(ui, &stale_snap, 0.6);
            });
        });
        assert_eq!(app.op_thermal_warn_c, 62);
        assert_eq!(app.op_hub_vram_shield_pct, 90);

        // Offline rendering across all 5 tabs must never panic
        let offline_snap = ClusterLiveSnapshot::default();
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_top_header(ui, &offline_snap);
                app.render_topology_tab(ui, &offline_snap, 1.0);
                app.render_deploy_nodes_tab(ui, &offline_snap);
                app.render_hardware_and_bench_tab(ui, &offline_snap);
                app.render_fleet_operator_tab(ui, &offline_snap, 1.0);
                app.render_config_and_audit_tab(ui, &offline_snap);
            });
        });
    }

    #[test]
    fn embedded_studio_ico_decodes_to_valid_rgba_icon() {
        let icon = decode_embedded_studio_icon().expect("embedded studio icon should decode");
        assert_eq!(icon.width, 32);
        assert_eq!(icon.height, 32);
        assert_eq!(icon.rgba.len(), 32 * 32 * 4);
    }

    #[test]
    fn recent_activity_timestamp_formats_rfc3339_to_local_hhmm() {
        let formatted = views_operator::format_local_hhmm("2026-12-15T08:29:00+00:00");
        assert_eq!(formatted.len(), 5);
        assert_eq!(&formatted[2..3], ":");
        assert_eq!(views_operator::format_local_hhmm(""), "");
    }

    #[test]
    fn studio_swaps_a_verified_binary_and_recovers_when_it_exits_without_a_frame() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_studio_swap_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir(&tmp).unwrap();
        let name = format!("rustmesh-studio{}", std::env::consts::EXE_SUFFIX);
        let exe = tmp.join(&name);
        let staged = tmp.join(format!("{name}.staged"));
        let sidecar = tmp.join(format!("{name}.staged.blake3"));
        let stale_old = tmp.join(format!("{name}.old.99999"));
        std::fs::write(&exe, b"old-binary").unwrap();
        // A real native executable that exits cleanly without drawing Studio cannot be promoted.
        let native = std::env::current_exe().unwrap();
        std::fs::copy(&native, &staged).unwrap();
        std::fs::write(&stale_old, b"stale").unwrap();

        // Must fail-closed when cryptographic sidecar is absent (`P0-03`)
        assert!(apply_pending_studio_staged_update(&exe).is_none());
        assert_eq!(std::fs::read(&exe).unwrap(), b"old-binary");

        let digest = blake3::hash(&std::fs::read(native).unwrap()).to_hex().to_string();
        std::fs::write(&sidecar, &digest).unwrap();
        let update = apply_pending_studio_staged_update(&exe).expect("verified native swap");
        // On macOS, fresh-inode ad-hoc codesigning mutates LC_CODE_SIGNATURE after verifying the
        // staged BLAKE3 digest and recomputes `expected_hash_hex()`; on Windows/Linux it matches verbatim.
        assert_eq!(
            blake3::hash(&std::fs::read(&exe).unwrap()).to_hex().as_str(),
            update.expected_hash_hex()
        );
        #[cfg(not(target_os = "macos"))]
        assert_eq!(update.expected_hash_hex(), digest);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_ne!(std::fs::metadata(&exe).unwrap().permissions().mode() & 0o100, 0);
        }
        assert!(!staged.exists());
        assert!(!sidecar.exists());
        assert_eq!(std::fs::read(&stale_old).unwrap(), b"stale");
        let activated = update.launch(&exe, &[
            "--exact".into(), "tests::embedded_studio_ico_decodes_to_valid_rgba_icon".into(),
        ]).expect("rollback after early exit");
        assert!(!activated);
        assert_eq!(std::fs::read(&exe).unwrap(), b"old-binary");
        assert_eq!(std::fs::read(&stale_old).unwrap(), b"stale");
        let _ = std::fs::remove_dir_all(&tmp);
    }


    #[test]
    fn portable_usb_kit_sync_writes_ticket_and_rejects_invalid_ticket() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_usb_sync_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let dir_str = tmp.to_string_lossy().to_string();

        assert!(deploy::sync_portable_usb_kit("", Some(&dir_str)).is_err());
        let rep = deploy::sync_portable_usb_kit("rustmesh1:testpayload", Some(&dir_str))
            .expect("valid ticket sync must succeed");
        assert!(rep.synced_items.contains(&"join-ticket.txt".to_string()));
        let saved = std::fs::read_to_string(tmp.join("join-ticket.txt")).unwrap();
        assert!(saved.contains("rustmesh1:testpayload"));
        let _ = std::fs::remove_dir_all(&tmp);
    }


    #[test]
    fn badge_never_wraps_character_by_character_even_in_narrow_container() {
        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        let mut badge_height = 0.0f32;
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(48.0, 600.0),
            )),
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.set_max_width(24.0);
                let before_y = ui.cursor().top();
                theme::badge(ui, "FREETOKEN: EXPERIMENTAL", theme::STATE_WARN);
                badge_height = ui.cursor().top() - before_y;
            });
        });
        assert!(
            badge_height > 0.0 && badge_height <= 36.0,
            "badge wrapped vertically across lines (height={badge_height}px)"
        );
    }

    #[test]
    fn hub_binary_resolver_finds_explicit_path_and_never_uses_desktop_parent_models() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_hub_resolve_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let bin_name = if cfg!(windows) {
            "rustmesh-daemon.exe"
        } else {
            "rustmesh-daemon"
        };
        let fake_bin = tmp.join(bin_name);
        std::fs::write(&fake_bin, b"stub-daemon").unwrap();

        let resolved = deploy::resolve_hub_binary_path(
            "rustmesh-daemon",
            Some(&fake_bin.to_string_lossy()),
        )
        .expect("explicit binary path must resolve");
        assert_eq!(resolved, fake_bin);

        let cfg = DaemonLaunchConfig::detect_explicit_defaults();
        assert!(
            !cfg.shard_dir.to_ascii_lowercase().contains("desktop\\.."),
            "shard_dir must never resolve relative to Desktop: {}",
            cfg.shard_dir
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }


    #[test]
    fn all_studio_dispatched_routes_exist_in_daemon_router() {
        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let studio_src = manifest_dir.join("src");
        let router_rs = manifest_dir
            .parent()
            .unwrap()
            .join("rustmesh-daemon")
            .join("src")
            .join("security_and_router.rs");
        let router_text = std::fs::read_to_string(&router_rs)
            .expect("security_and_router.rs must be readable");

        let mut studio_files = Vec::new();
        let mut stack = vec![studio_src];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|s| s.to_str()) == Some("rs")
                    && p.file_name().and_then(|s| s.to_str()) != Some("tests.rs")
                {
                    studio_files.push(p);
                }
            }
        }

        let mut checked = 0usize;
        for file in studio_files {
            let content = std::fs::read_to_string(&file).unwrap();
            for line in content.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("path: \"") {
                    if let Some(route) = rest.split('"').next() {
                        assert!(
                            router_text.contains(&format!("\"{route}\"")),
                            "Studio dispatches unregistered daemon route '{route}' in {}",
                            file.display()
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(
            checked >= 50,
            "expected >= 50 Studio action route bindings, found {checked}"
        );
    }

    #[test]
    fn keyboard_shortcuts_switch_tabs_and_toggle_accessibility_legend() {
        let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        assert_eq!(app.active_tab, NavTab::Topology);
        assert!(!app.show_shortcuts_modal);

        let mods = egui::Modifiers {
            command: true,
            ctrl: true,
            ..Default::default()
        };
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 800.0))),
            modifiers: mods,
            events: vec![
                egui::Event::Key {
                    key: egui::Key::Num4,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: mods,
                },
                egui::Event::Key {
                    key: egui::Key::F1,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            app.handle_global_keyboard_shortcuts(ctx);
            app.render_shortcuts_modal_if_open(ctx);
        });
        assert_eq!(app.active_tab, NavTab::FleetOperator);
        assert!(app.show_shortcuts_modal);
    }

    #[test]
    fn cross_os_model_picker_scans_multishard_bundles_renders_modal_and_wires_all_targets() {
        use crate::model_picker::{
            scan_directory_for_picker, CompletedPick, PickerTarget,
        };

        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_picker_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let sub = tmp.join("sub_models");
        let ftw_dir = tmp.join("DeepSeek-284B.ftw");
        let hf_dir = tmp.join("hf-qwen-safetensors");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&ftw_dir).unwrap();
        std::fs::create_dir_all(&hf_dir).unwrap();

        let shard1 = tmp.join("Big-MoE-UD-Q4_K_XL-00001-of-00002.gguf");
        let shard2 = tmp.join("Big-MoE-UD-Q4_K_XL-00002-of-00002.gguf");
        let draft = tmp.join("Qwen4-35B-DFlash2-MXFP4.gguf");
        let fixer_gguf = sub.join("rustmesh-operator-small-1.7b-q8_0.gguf");
        std::fs::write(&shard1, vec![0u8; 4096]).unwrap();
        std::fs::write(&shard2, vec![0u8; 2048]).unwrap();
        std::fs::write(&draft, vec![0u8; 1024]).unwrap();
        std::fs::write(&fixer_gguf, vec![0u8; 1536]).unwrap();
        std::fs::write(ftw_dir.join("weights.bin"), vec![0u8; 512]).unwrap();
        std::fs::write(hf_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(hf_dir.join("model.safetensors"), vec![0u8; 2048]).unwrap();
        std::fs::write(tmp.join("readme.txt"), b"ignore me").unwrap();

        let entries = scan_directory_for_picker(&tmp, false).expect("scan must succeed");
        // Secondary shard 00002 and readme.txt must be hidden by default; Shard 00001 sums 4096+2048=6144
        assert!(!entries.iter().any(|e| e.name.contains("00002-of-00002")));
        assert!(!entries.iter().any(|e| e.name == "readme.txt"));
        let s1 = entries
            .iter()
            .find(|e| e.name.contains("00001-of-00002"))
            .expect("primary shard 1 must be listed");
        assert_eq!(s1.size_bytes, 6144);
        assert_eq!(s1.shard_badge.as_deref(), Some("SHARD 1/2 (2 PARTS)"));
        assert_eq!(s1.quant_or_role_badge.as_deref(), Some("UD-Q4_K_XL"));
        assert!(entries.iter().any(|e| e.name == "DeepSeek-284B.ftw" && e.is_model_bundle_dir));
        assert!(entries.iter().any(|e| e.name == "hf-qwen-safetensors" && e.is_model_bundle_dir));
        let d_ent = entries.iter().find(|e| e.name.contains("DFlash2")).unwrap();
        assert_eq!(d_ent.quant_or_role_badge.as_deref(), Some("SIDECAR: DFLASH2"));

        // Headless egui modal render + multi-target selection wiring + drag-and-drop
        let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
        let snap = ClusterLiveSnapshot::default();
        let tmp_str = tmp.display().to_string();
        app.model_picker
            .open_browser(PickerTarget::LoadLocalModelPrimary, &tmp_str, &tmp_str, &snap);
        assert!(app.model_picker.open);

        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 820.0))),
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            let sd = app.daemon_cfg.shard_dir.clone();
            let _ = app.model_picker.poll_and_render(ctx, &sd, &snap, &mut |_| {});
        });

        // Navigate into subfolder via background worker channel and verify every PickerTarget routes cleanly
        app.model_picker.navigate_to(&sub);
        app.model_picker.flush_pending_scan_for_test();
        assert!(app.model_picker.entries.iter().any(|e| e.name.contains("1.7b-q8_0.gguf")));

        for (tgt, path) in [
            (PickerTarget::LoadLocalModelPrimary, shard1.clone()),
            (PickerTarget::LoadLocalDraftSidecar, draft.clone()),
            (PickerTarget::LoadLocalControlVector, fixer_gguf.clone()),
            (PickerTarget::AiFixerCustomModel, fixer_gguf.clone()),
            (PickerTarget::HubShardCacheDir, sub.clone()),
            (PickerTarget::UsbKitTargetDir, tmp.clone()),
        ] {
            app.apply_completed_picker_selection(
                CompletedPick {
                    target: tgt,
                    selected_path: path,
                    load_immediately: false,
                },
                &snap,
            );
        }
        assert_eq!(app.local_load_model_path, shard1.display().to_string());
        assert_eq!(app.local_load_draft_path, draft.display().to_string());
        assert_eq!(app.local_load_cvec_path, fixer_gguf.display().to_string());
        assert_eq!(app.op_advisor_model, fixer_gguf.display().to_string());
        assert_eq!(app.daemon_cfg.shard_dir, sub.display().to_string());
        assert_eq!(app.usb_sync_target, tmp.display().to_string());

        // Verify drag-and-drop onto closed Studio window selects dropped GGUF automatically
        app.model_picker.open = false;
        app.local_load_model_path.clear();
        let drop_raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 820.0))),
            dropped_files: vec![egui::DroppedFile {
                path: Some(fixer_gguf.clone()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut drop_pick = None;
        let _ = ctx.run(drop_raw, |ctx| {
            let sd = app.daemon_cfg.shard_dir.clone();
            drop_pick = app.model_picker.poll_and_render(ctx, &sd, &snap, &mut |_| {});
        });
        let dp = drop_pick.expect("dropped GGUF must produce CompletedPick");
        app.apply_completed_picker_selection(dp, &snap);
        assert_eq!(app.local_load_model_path, fixer_gguf.display().to_string());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn smart_fit_emits_rpc_first_tensor_split_yielded_hub_override_and_strict_safe_vram_gates() {
        let compute_state = serde_json::json!({
            "local_gpu_sample_age_ms": 0,
            "os_family": "linux",
            "local_gpu": {
                "name": "Dual Accelerator Node",
                "free_mib": 23_000,
                "safe_allocatable_mib": 18_432
            },
            "local_gpus": [
                {
                    "index": 0,
                    "name": "Hub Card 0",
                    "vendor": "nvidia",
                    "total_vram_mib": 24_576,
                    "used_vram_mib": 2_048,
                    "free_vram_mib": 22_528,
                    "wddm_safe_mib": 18_432,
                    "utilization_gpu_pct": 14
                },
                {
                    "index": 1,
                    "name": "Hub Card 1",
                    "vendor": "nvidia",
                    "total_vram_mib": 12_288,
                    "used_vram_mib": 1_024,
                    "free_vram_mib": 11_264,
                    "wddm_safe_mib": 10_240,
                    "utilization_gpu_pct": 7
                }
            ],
            "local_host": {
                "total_ram_mib": 131_072,
                "free_ram_mib": 98_304,
                "elastic_moe_safe_free_ram_mib": 90_112
            },
            "yield_local_gpu": { "enabled": false }
        });
        let peers = serde_json::json!({
            "peers": [
                {
                    "auth_verified": true,
                    "gpus": [{"index": 0}],
                    "rpc_endpoint": "127.0.0.1:50052",
                    "heartbeat_age_s": 4,
                    "stale": false,
                    "node": {
                        "node_id": "peer-rpc-0",
                        "hostname": "peer-rpc-0",
                        "os_family": "linux",
                        "gpu_model": "Remote Card 0",
                        "wddm_safe_mib": 12_288,
                        "total_vram_or_uma_mib": 16_384,
                        "rtt_ms": 0.6,
                        "warm_models": ["synthetic-mesh-30b.gguf"]
                    }
                }
            ]
        });
        let fleet_models = serde_json::json!({ "models": [] });

        // 1. RPC-first [RPC0, Hub_GPU0, Hub_GPU1] ordering via traffic-aware planner
        let twenty_gib = 20_u64 * 1_073_741_824;
        let coop_plan = crate::smart_fit::build_smart_fit_execution_plan(
            r"\\nas-models\WatchModels\synthetic-mesh-30b.gguf",
            twenty_gib,
            &LoadTargetScope::CooperativeMesh,
            "auto",
            16_384,
            "q8_0",
            &compute_state,
            &peers,
            &fleet_models,
            false,
        );
        assert!(coop_plan.blocking_error.is_none());
        assert_eq!(coop_plan.device_override, None);
        assert!(!coop_plan.uses_wan_peers);
        assert_eq!(coop_plan.wan_peer_count, 0);
        assert_eq!(
            coop_plan.split_rpc_endpoints,
            vec!["127.0.0.1:50052".to_string()]
        );
        let coop_weights: Vec<f64> = coop_plan
            .rpc_first_tensor_split
            .split(',')
            .map(|s| s.parse::<f64>().expect("valid numeric tensor split weight"))
            .collect();
        assert_eq!(coop_weights.len(), 3);
        assert!(coop_weights[1] > coop_weights[0] && coop_weights[0] > coop_weights[2]);
        assert_eq!(coop_plan.target_devices.len(), 3);
        assert!(coop_plan.target_devices[0].is_remote);
        assert!(!coop_plan.target_devices[1].is_remote);
        assert!(!coop_plan.target_devices[2].is_remote);
        assert_eq!(coop_plan.safe_vram_guard_label, "DRM-Safe VRAM");

        // 2. Strict Safe-VRAM Gate on Pure Local GPU: 19.5 GiB total > 18.0 GiB safe (even though raw free is 22.46 GiB!)
        let nineteen_gib = 19_u64 * 1_073_741_824;
        let pure_local = crate::smart_fit::build_smart_fit_execution_plan(
            "synthetic-dense-19g.gguf",
            nineteen_gib,
            &LoadTargetScope::LocalHubOnly,
            "local_gpu",
            16_384,
            "q8_0",
            &compute_state,
            &peers,
            &fleet_models,
            false,
        );
        assert!(
            pure_local.blocking_error.is_some(),
            "Pure Local GPU must block strictly above hub_safe_gib + 0.05"
        );
        assert!(pure_local.why_chosen.contains("DRM-Safe VRAM"));

        // 3. Strict Safe-VRAM Gate on RemotePeer: 13 GiB > 12 GiB safe (even though total VRAM is 16 GiB!)
        let thirteen_gib = 13_u64 * 1_073_741_824;
        let remote_over_safe = crate::smart_fit::build_smart_fit_execution_plan(
            r"\\nas-models\WatchModels\synthetic-mesh-30b.gguf",
            thirteen_gib,
            &LoadTargetScope::RemotePeer("peer-rpc-0".to_string()),
            "auto",
            16_384,
            "q8_0",
            &compute_state,
            &peers,
            &fleet_models,
            false,
        );
        assert!(
            remote_over_safe.peer_has_synced_model,
            "cross_os_file_name must match Windows backslash path against warm_models"
        );
        assert!(
            remote_over_safe.blocking_error.is_some(),
            "RemotePeer must block strictly above peer.safe_vram_gib + 0.05"
        );

        // 4. Unified 25s staleness threshold (`PEER_HEARTBEAT_STALE_SECS`)
        let stale_peer_val = serde_json::json!({ "heartbeat_age_s": 26, "stale": false });
        let (is_stale_26, _) = crate::smart_fit::compute_peer_staleness(&stale_peer_val);
        assert!(is_stale_26);
        let fresh_peer_val = serde_json::json!({ "heartbeat_age_s": 25, "stale": false });
        let (is_stale_25, _) = crate::smart_fit::compute_peer_staleness(&fresh_peer_val);
        assert!(!is_stale_25);

        // 5. Hub Yielded in CooperativeMesh: blocks with <2 RPC peers (suggesting Single Remote Machine),
        //    and succeeds with >=2 RPC peers using `device_override = Some("RPC0,RPC1")`!
        let mut yielded_cs = compute_state.clone();
        yielded_cs["yield_local_gpu"]["enabled"] = serde_json::json!(true);
        let yielded_one_peer = crate::smart_fit::build_smart_fit_execution_plan(
            "synthetic-mesh-10b.gguf",
            8_u64 * 1_073_741_824,
            &LoadTargetScope::CooperativeMesh,
            "auto",
            16_384,
            "q8_0",
            &yielded_cs,
            &peers,
            &fleet_models,
            false,
        );
        assert!(yielded_one_peer.blocking_error.is_some());
        assert!(yielded_one_peer
            .cross_scope_suggestion
            .as_deref()
            .is_some_and(|s| s.contains("Single Remote Machine")));

        let two_peers = serde_json::json!({
            "peers": [
                {
                    "auth_verified": true,
                    "gpus": [{"index": 0}],
                    "rpc_endpoint": "127.0.0.1:50052",
                    "heartbeat_age_s": 3,
                    "node": {
                        "node_id": "peer-rpc-0",
                        "hostname": "peer-rpc-0",
                        "os_family": "linux",
                        "gpu_model": "Remote Card 0",
                        "wddm_safe_mib": 12_288,
                        "total_vram_or_uma_mib": 16_384,
                        "rtt_ms": 0.6
                    }
                },
                {
                    "auth_verified": true,
                    "gpus": [{"index": 0}],
                    "rpc_endpoint": "127.0.0.1:50053",
                    "heartbeat_age_s": 3,
                    "node": {
                        "node_id": "peer-rpc-1",
                        "hostname": "peer-rpc-1",
                        "os_family": "macos",
                        "gpu_model": "Apple M3 Max",
                        "wddm_safe_mib": 36_864,
                        "total_vram_or_uma_mib": 49_152,
                        "rtt_ms": 0.9
                    }
                }
            ]
        });
        let yielded_two_peers = crate::smart_fit::build_smart_fit_execution_plan(
            "synthetic-mesh-30b.gguf",
            twenty_gib,
            &LoadTargetScope::CooperativeMesh,
            "auto",
            16_384,
            "q8_0",
            &yielded_cs,
            &two_peers,
            &fleet_models,
            false,
        );
        assert!(yielded_two_peers.blocking_error.is_none());
        assert_eq!(
            yielded_two_peers.engine_badge,
            "llama-server --rpc (2 Remote Peers · Hub Yielded)"
        );
        assert_eq!(
            yielded_two_peers.device_override.as_deref(),
            Some("RPC0,RPC1")
        );
        assert_eq!(
            yielded_two_peers.split_rpc_endpoints,
            vec!["127.0.0.1:50053".to_string(), "127.0.0.1:50052".to_string()]
        );
        let yielded_weights: Vec<f64> = yielded_two_peers
            .rpc_first_tensor_split
            .split(',')
            .map(|s| s.parse::<f64>().expect("valid yielded split weight"))
            .collect();
        assert_eq!(yielded_weights.len(), 2);
        assert!(yielded_weights[0] > yielded_weights[1] && yielded_weights[1] > 0.0);
    }

    #[test]
    fn gpu_device_telemetry_parses_wddm_safe_mib_utilization_gpu_pct_and_os_labels() {
        assert_eq!(
            rustmesh_core::cross_os_file_name(r"\\nas-models\Models\Sub\alpha-7b.gguf"),
            "alpha-7b.gguf"
        );
        assert_eq!(
            rustmesh_core::cross_os_file_name("/var/models/beta-8b.gguf"),
            "beta-8b.gguf"
        );

        let topo_node = serde_json::json!({
            "node_id": "node-1",
            "os_family": "linux",
            "pcie_link": "Gen4 x16"
        });
        let cs = serde_json::json!({
            "os_family": "linux",
            "local_gpus": [
                {
                    "index": 0,
                    "name": "Linux Accelerator",
                    "vendor": "amd",
                    "total_vram_mib": 24_576,
                    "used_vram_mib": 2_048,
                    "free_vram_mib": 22_528,
                    "wddm_safe_mib": 19_456,
                    "utilization_gpu_pct": 63,
                    "temperature_c": 57,
                    "power_draw_w": 210,
                    "power_limit_w": 350
                },
                {
                    "index": 1,
                    "name": "Apple M4 Max",
                    "vendor": "apple",
                    "total_vram_mib": 65_536,
                    "used_vram_mib": 8_192,
                    "free_vram_mib": 57_344,
                    "wddm_safe_mib": 49_152,
                    "utilization_gpu_pct": 88
                }
            ]
        });
        let cards = views_hardware::extract_machine_gpus(&topo_node, "hub", &cs, None, None);
        assert_eq!(cards.len(), 2);
        assert_eq!(cards[0].safe_label, "DRM-Safe");
        assert!((cards[0].safe_alloc_gib - 19.0).abs() < 0.05);
        assert_eq!(cards[0].util_pct, Some(63));
        assert_eq!(cards[1].safe_label, "Metal Wired");
        assert!((cards[1].safe_alloc_gib - 48.0).abs() < 0.05);
        assert_eq!(cards[1].util_pct, Some(88));

        let win_slice = views_cluster::parse_gpu_slice(
            &serde_json::json!({
                "index": 0,
                "name": "Workstation GPU",
                "vendor": "nvidia",
                "total_vram_mib": 24_576,
                "used_vram_mib": 4_096,
                "free_vram_mib": 20_480,
                "wddm_safe_mib": 16_384,
                "utilization_gpu_pct": 77
            }),
            0,
            "GPU",
            "windows",
            24_576.0,
            20_480.0,
            50,
            150,
            0,
            "Gen4 x16",
        );
        assert_eq!(win_slice.safe_label, "WDDM-Safe");
        assert!(win_slice.safe_vram_gb.is_some_and(|v| (v - 16.0).abs() < 0.05));
        assert_eq!(win_slice.util_pct, Some(77));
    }

    #[test]
    fn blank_usb_sync_stamps_cross_os_launchers_and_selects_single_writable_mount() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_blank_usb_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let stick_a = tmp.join("stick_a");
        let stick_b = tmp.join("stick_b");
        std::fs::create_dir_all(&stick_a).unwrap();

        // Exactly 1 writable mount -> selected unambiguously
        assert_eq!(
            deploy::select_single_writable_blank_usb_mount(std::slice::from_ref(&stick_a)),
            Some(stick_a.clone())
        );
        // 2 writable mounts -> refuses ambiguous guess
        std::fs::create_dir_all(&stick_b).unwrap();
        assert_eq!(
            deploy::select_single_writable_blank_usb_mount(&[stick_a.clone(), stick_b.clone()]),
            None
        );
        assert!(deploy::is_macos_system_volume_name("Macintosh HD"));
        assert!(deploy::is_macos_system_volume_name("Recovery"));
        assert!(!deploy::is_macos_system_volume_name("RUSTMESH_USB"));

        let stick_a_str = stick_a.to_string_lossy().to_string();
        let rep = deploy::sync_portable_usb_kit("rustmesh1:usbtestpayload", Some(&stick_a_str))
            .expect("blank USB sync must stamp launchers and ticket");
        for expected in [
            "join-ticket.txt",
            "join-rustmesh.sh",
            "SETUP-LINUX-ONE-CLICK.sh",
            "SETUP-MACOS-ONE-CLICK.command",
            "Join-RustMesh.cmd",
            "README_USB.txt",
        ] {
            assert!(
                stick_a.join(expected).is_file(),
                "expected stamped file '{expected}' on blank USB stick"
            );
            assert!(rep.synced_items.iter().any(|s| s == expected));
        }
        let join_sh = std::fs::read_to_string(stick_a.join("join-rustmesh.sh")).unwrap();
        assert!(join_sh.contains("codesign --verify --strict"));
        assert!(!join_sh.contains("codesign --force --sign -"));
        assert!(!join_sh.contains("xattr -dr"));
        assert!(join_sh.contains("macos/$ARCH_NORM"));
        assert!(join_sh.contains("linux/$ARCH_NORM"));
        let windows = std::fs::read_to_string(stick_a.join("Join-RustMesh.cmd")).unwrap();
        assert!(windows.contains("PROCESSOR_ARCHITEW6432"));
        assert!(windows.contains(r"windows\%ARCH%\rustmesh-node.exe"));
        let platforms = std::fs::read_to_string(stick_a.join("BUNDLED_PLATFORMS.txt")).unwrap();
        for os in ["linux", "macos", "windows"] {
            for arch in ["x86_64", "aarch64"] {
                let file = if os == "windows" { "rustmesh-node.exe" } else { "rustmesh-node" };
                let expected = if stick_a.join(os).join(arch).join(file).is_file() { "PRESENT" } else { "MISSING" };
                assert!(platforms.contains(&format!("{os}/{arch}: {expected}")));
            }
        }
        assert!(join_sh.contains("/Applications/Tailscale.app/Contents/MacOS"));
        assert!(join_sh.contains("$HOME/.cargo/bin"));
        let macos_cmd =
            std::fs::read_to_string(stick_a.join("SETUP-MACOS-ONE-CLICK.command")).unwrap();
        assert!(macos_cmd.contains("/Applications/Tailscale.app/Contents/MacOS"));
        assert!(!macos_cmd.contains("xattr -dr"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn deploy_one_click_splits_host_port_and_forwards_ssh_port_and_ephemeral_password() {
        let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
        assert_eq!(app.deploy_ssh_port, 22);
        assert!(app.deploy_ssh_password.is_empty());

        // 1. Convenience host:port auto-split for IPv4 / hostname + valid u16 port
        app.deploy_host = "  203.0.113.10:2222  ".to_string();
        app.deploy_username = "operator".to_string();
        app.node_spec.target_os = "macos".to_string();
        app.deploy_transport = "ssh".to_string();
        assert!(app.is_deploy_host_valid());

        let payload_no_pw = app.build_one_click_deploy_payload(true);
        assert_eq!(app.deploy_host, "203.0.113.10");
        assert_eq!(app.deploy_ssh_port, 2222);
        assert_eq!(payload_no_pw["host"], serde_json::json!("203.0.113.10"));
        assert_eq!(payload_no_pw["ssh_port"], serde_json::json!(2222));
        assert_eq!(payload_no_pw["username"], serde_json::json!("operator"));
        assert_eq!(payload_no_pw["os_family"], serde_json::json!("macos"));
        assert!(
            payload_no_pw.get("ssh_password").is_none(),
            "empty deploy_ssh_password must not be sent in payload"
        );

        // 2. Optional ephemeral SSH password forwarded verbatim when non-empty
        app.deploy_host = "mac-studio-node.local:22022".to_string();
        app.deploy_ssh_password = "ephemeral-init-pass-99".to_string();
        let payload_with_pw = app.build_one_click_deploy_payload(false);
        assert_eq!(app.deploy_host, "mac-studio-node.local");
        assert_eq!(app.deploy_ssh_port, 22022);
        assert_eq!(
            payload_with_pw["host"],
            serde_json::json!("mac-studio-node.local")
        );
        assert_eq!(payload_with_pw["ssh_port"], serde_json::json!(22022));
        assert_eq!(
            payload_with_pw["ssh_password"],
            serde_json::json!("ephemeral-init-pass-99")
        );

        // 3. IPv6 literals (>1 ':') and invalid port suffixes are never mangled
        let (ipv6_host, ipv6_port, ipv6_split) =
            views_deploy_onboarding::split_deploy_host_and_port("2001:db8::42", 22);
        assert!(!ipv6_split);
        assert_eq!(ipv6_host, "2001:db8::42");
        assert_eq!(ipv6_port, 22);

        let (_, p0, split_zero) =
            views_deploy_onboarding::split_deploy_host_and_port("203.0.113.10:0", 22);
        assert!(!split_zero);
        assert_eq!(p0, 22);

        let (_, p_big, split_big) =
            views_deploy_onboarding::split_deploy_host_and_port("203.0.113.10:70000", 22);
        assert!(!split_big);
        assert_eq!(p_big, 22);

        app.deploy_host = "203.0.113.10:70000".to_string();
        assert!(!app.is_deploy_host_valid());
        app.deploy_host = "2001:db8::42".to_string();
        assert!(app.is_deploy_host_valid());

        // 4. Headless egui render exercises DragValue(deploy_ssh_port) + password TextEdit(deploy_ssh_password)
        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        let snap = ClusterLiveSnapshot {
            online: true,
            ..Default::default()
        };
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_deploy_nodes_tab(ui, &snap);
            });
        });
    }

    #[test]
    fn hardware_arch_tag_recognizes_apple_silicon_m1_through_m9_without_matching_tesla_m40() {
        for apple_gpu in [
            "Apple M1",
            "Apple M4 Max",
            "M5",
            "M6",
            "M6 Pro",
            "M6 Max",
            "M6 Ultra",
            "M9 Ultra",
        ] {
            assert_eq!(
                views_hardware::infer_gpu_arch_tag(apple_gpu),
                "Apple UMA",
                "expected 'Apple UMA' for '{apple_gpu}'"
            );
        }
        for non_apple in ["Tesla M40", "NVIDIA Tesla M10", "Radeon M0", "M0"] {
            assert_ne!(
                views_hardware::infer_gpu_arch_tag(non_apple),
                "Apple UMA",
                "must NOT classify '{non_apple}' as Apple UMA"
            );
        }
    }

    #[test]
    fn canvas_camera_2d_clamps_zoom_preserves_cursor_anchor_and_fits_bounds() {
        use crate::canvas_camera::{CanvasCamera2D, MAX_ZOOM, MIN_ZOOM};

        let viewport = egui::Rect::from_min_size(egui::pos2(100.0, 50.0), egui::vec2(1000.0, 500.0));
        let mut cam = CanvasCamera2D::default();
        assert!(cam.auto_fit);

        // Cursor-anchored zoom must keep the world coordinate under the cursor invariant
        let anchor = egui::pos2(720.0, 210.0);
        let world_before = cam.screen_to_world(viewport, anchor);
        cam.zoom_around_screen_pos(viewport, anchor, 1.35);
        let world_after = cam.screen_to_world(viewport, anchor);
        assert!((world_before.x - world_after.x).abs() < 1e-3);
        assert!((world_before.y - world_after.y).abs() < 1e-3);
        assert!(!cam.auto_fit);

        // Zoom clamping bounds
        cam.zoom_around_screen_pos(viewport, anchor, 100.0);
        assert!((cam.zoom - MAX_ZOOM).abs() < 1e-5);
        cam.zoom_around_screen_pos(viewport, anchor, 0.001);
        assert!((cam.zoom - MIN_ZOOM).abs() < 1e-5);

        // Panning moves world center by -delta / zoom
        let before_pan = cam.pan_world;
        cam.pan_by_screen_delta(egui::vec2(45.0, -18.0));
        assert!((cam.pan_world.x - (before_pan.x - 45.0 / MIN_ZOOM)).abs() < 1e-3);
        assert!((cam.pan_world.y - (before_pan.y + 18.0 / MIN_ZOOM)).abs() < 1e-3);

        // Fit bounds centers content and reset_fit re-enables auto_fit
        let content = egui::Rect::from_center_size(egui::pos2(20.0, -10.0), egui::vec2(900.0, 420.0));
        cam.reset_fit();
        assert!(cam.auto_fit);
        cam.fit_bounds(viewport, content, 24.0);
        assert!((cam.pan_world.x - 20.0).abs() < 1e-3);
        assert!((cam.pan_world.y + 10.0).abs() < 1e-3);
        assert!(cam.zoom >= MIN_ZOOM && cam.zoom <= 1.02);
    }

    #[test]
    fn smart_fit_offline_zero_fabrications_and_macos_uma_zero_double_count() {
        // Offline / empty snapshot must return exact 0.0 (never fabricated 16 GiB / 32 GiB!)
        let (safe_vram, raw_free, host_ram, yielded) =
            crate::smart_fit::extract_hub_memory_ceilings_gib(&serde_json::Value::Null);
        assert_eq!(safe_vram, 0.0);
        assert_eq!(raw_free, 0.0);
        assert_eq!(host_ram, 0.0);
        assert!(!yielded);

        // macOS Apple Silicon UMA with elastic_moe_safe_free_ram_mib == 0 must NOT double-count UMA as Host RAM
        let mac_uma_state = serde_json::json!({
            "os_family": "macos",
            "local_gpu": {
                "name": "Apple M4 Max",
                "vendor": "apple",
                "free_mib": 98_304,
                "safe_allocatable_mib": 90_112
            },
            "local_host": {
                "os_family": "macos",
                "total_ram_mib": 131_072,
                "free_ram_mib": 98_304,
                "elastic_moe_safe_free_ram_mib": 0
            },
            "yield_local_gpu": { "enabled": false }
        });
        let (mac_safe, mac_free, mac_host_ram, _) =
            crate::smart_fit::extract_hub_memory_ceilings_gib(&mac_uma_state);
        assert!((mac_safe - 88.0).abs() < 0.05);
        assert!((mac_free - 96.0).abs() < 0.05);
        assert_eq!(
            mac_host_ram, 0.0,
            "Apple Silicon UMA must never double-count unified memory as separate Host RAM"
        );
    }

    #[test]
    fn bilateral_five_node_topology_remediating_radar_and_cloud_reverse_dial_render_cleanly() {
        let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
        app.deploy_mode = 3; // Mode 4: Connect Cloud Peer (Reverse Dial)

        let snap = ClusterLiveSnapshot {
            online: true,
            last_sync_utc: "12:00:00".to_string(),
            compute_state: serde_json::json!({
                "os_family": "windows",
                "total_pooled_healthy_vram_mib": 160_000,
                "total_cluster_vram_mib": 196_000,
                "healthy_quic_peer_count": 4,
                "latency_p50_ms": 18,
                "latency_p95_ms": 1420,
                "completed_requests": 24,
                "yield_local_gpu": { "enabled": false }
            }),
            diagnostics: serde_json::json!({
                "topology_nodes": [
                    {
                        "node_id": "hub-win", "display_name": "Primary Hub", "role": "hub",
                        "os_family": "windows", "gpu_model": "RTX 4090", "connection_route": "local_hub",
                        "healthy": true, "usable_vram_mib": 20_000, "total_vram_mib": 24_576,
                        "gpu_temp_c": 46, "gpu_power_w": 75, "rtt_ms": 0.0, "link_gbps": 0.0
                    },
                    {
                        "node_id": "lan-win-1", "display_name": "LAN-Workstation-1", "role": "peer",
                        "os_family": "windows", "gpu_model": "RTX 3090", "connection_route": "direct_ethernet",
                        "healthy": true, "usable_vram_mib": 21_000, "total_vram_mib": 24_576,
                        "gpu_temp_c": 41, "gpu_power_w": 60, "rtt_ms": 0.42, "link_gbps": 10.0
                    },
                    {
                        "node_id": "lan-win-2", "display_name": "LAN-Workstation-2", "role": "peer",
                        "os_family": "windows", "gpu_model": "RTX 4080", "connection_route": "home_lan",
                        "healthy": false, "usable_vram_mib": 12_000, "total_vram_mib": 16_384,
                        "gpu_temp_c": 82, "gpu_power_w": 220, "rtt_ms": 1.15, "link_gbps": 2.5,
                        "last_tunnel_error": "rpc loopback timeout", "quic_lost_packets": 22
                    },
                    {
                        "node_id": "cloud-mac-1", "display_name": "Cloud-Mac-Studio-1", "role": "peer",
                        "os_family": "macos", "gpu_model": "Apple M4 Max", "connection_route": "wan_public",
                        "healthy": true, "usable_vram_mib": 48_000, "total_vram_mib": 65_536,
                        "gpu_temp_c": 0, "gpu_power_w": 0, "rtt_ms": 26.4, "link_gbps": 1.0
                    },
                    {
                        "node_id": "cloud-mac-2", "display_name": "Cloud-Mac-Studio-2", "role": "peer",
                        "os_family": "macos", "gpu_model": "Apple M3 Ultra", "connection_route": "wan_public",
                        "healthy": true, "usable_vram_mib": 96_000, "total_vram_mib": 131_072,
                        "gpu_temp_c": 0, "gpu_power_w": 0, "rtt_ms": 31.8, "link_gbps": 1.0
                    }
                ]
            }),
            patrol: serde_json::json!({
                "patrol": {
                    "total_patrol_cycles": 11,
                    "thresholds": {
                        "patrol_interval_secs": 20,
                        "auto_self_heal_enabled": true,
                        "mesh_advisor_enabled": false
                    },
                    "pending_verifications": {
                        "lan-win-2": { "action": "heal_loopback_rpc" }
                    },
                    "endpoint_beliefs": [
                        {
                            "node_id": "lan-win-2",
                            "health_probability": 0.42,
                            "recommended_action": "heal_loopback_rpc",
                            "surprise_drivers": ["thermal_warn:82C", "quic_loss:22"]
                        }
                    ]
                }
            }),
            ..Default::default()
        };

        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1440.0, 900.0),
            )),
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_topology_tab(ui, &snap, 2.4);
                app.render_deploy_nodes_tab(ui, &snap);
                app.render_fleet_operator_tab(ui, &snap, 2.4);
            });
        });
        assert_eq!(app.topo_camera.last_node_count, 5);
        assert_eq!(app.radar_camera.last_node_count, 5);
        assert_eq!(theme::route_label("wan_public"), "WAN · QUIC");
        assert_eq!(theme::route_color("wan_public", true), theme::ACCENT_VIOLET);

        // Duplicate hostname disambiguation keeps unique names intact and distinguishes multi-Macs
        let dis = theme::disambiguate_peer_labels(&[
            ("hub-1".into(), "WORKSTATION".into(), "NVIDIA GeForce RTX 4090".into()),
            ("rmnode-af4681ee".into(), "Mac-mini".into(), "Apple M4".into()),
            ("rmnode-fa190e47".into(), "Mac-mini".into(), "Apple M6".into()),
        ]);
        assert_eq!(dis, vec!["WORKSTATION", "Mac-mini · M4", "Mac-mini · M6"]);

        let same_gpu = theme::disambiguate_peer_labels(&[
            ("rmnode-aaaa1111".into(), "Mac-mini".into(), "Apple M4".into()),
            ("rmnode-bbbb2222".into(), "Mac-mini".into(), "Apple M4".into()),
        ]);
        assert_eq!(same_gpu, vec!["Mac-mini · M4 #1111", "Mac-mini · M4 #2222"]);
    }

    #[test]
    fn peer_fit_summaries_disambiguate_duplicate_macs_and_check_peer_has_model_never_cross_matches() {
        let peers = serde_json::json!({
            "peers": [
                {
                    "heartbeat_age_s": 2,
                    "node": {
                        "node_id": "rmnode-af4681ee",
                        "hostname": "Mac-mini",
                        "os_family": "macos",
                        "gpu_model": "Apple M4",
                        "wddm_safe_mib": 16_384,
                        "total_vram_or_uma_mib": 24_576,
                        "rtt_ms": 0.65
                    }
                },
                {
                    "heartbeat_age_s": 2,
                    "node": {
                        "node_id": "rmnode-fa190e47",
                        "hostname": "Mac-mini",
                        "os_family": "macos",
                        "gpu_model": "Apple M6",
                        "wddm_safe_mib": 49_152,
                        "total_vram_or_uma_mib": 65_536,
                        "rtt_ms": 0.72
                    }
                },
                {
                    "heartbeat_age_s": 2,
                    "node": {
                        "node_id": "rmnode-linux01",
                        "hostname": "rack-worker-1",
                        "os_family": "linux",
                        "gpu_model": "NVIDIA GeForce RTX 3090",
                        "wddm_safe_mib": 20_480,
                        "total_vram_or_uma_mib": 24_576,
                        "rtt_ms": 0.45
                    }
                }
            ]
        });

        let summaries = crate::smart_fit::extract_peer_fit_summaries(&peers);
        assert_eq!(summaries.len(), 3);
        assert_eq!(summaries[0].display_name, "Mac-mini · M4");
        assert_eq!(summaries[1].display_name, "Mac-mini · M6");
        assert_eq!(summaries[2].display_name, "rack-worker-1");

        // Model synced ONLY to M4 must never falsely report cached on M6 even if display_name collides
        let fleet_models = serde_json::json!({
            "models": [
                {
                    "file_name": "synthetic-7b-q4.gguf",
                    "full_path": "/models/synthetic-7b-q4.gguf",
                    "peer_states": [
                        {
                            "node_id": "rmnode-af4681ee",
                            "display_name": "Mac-mini · M6",
                            "status": "synced"
                        },
                        {
                            "node_id": "rmnode-fa190e47",
                            "display_name": "Mac-mini",
                            "status": "missing_fit"
                        }
                    ]
                },
                {
                    "file_name": "fallback-display-only.gguf",
                    "full_path": "/models/fallback-display-only.gguf",
                    "peer_states": [
                        {
                            "node_id": "",
                            "display_name": "Mac-mini · M6",
                            "status": "synced"
                        }
                    ]
                }
            ]
        });

        assert!(crate::smart_fit::check_peer_has_model(
            "synthetic-7b-q4.gguf",
            &summaries[0],
            &fleet_models,
        ));
        assert!(
            !crate::smart_fit::check_peer_has_model(
                "synthetic-7b-q4.gguf",
                &summaries[1],
                &fleet_models,
            ),
            "twin Mac-mini M6 must NEVER falsely match M4's synced model"
        );
        // Empty node_id still falls back to exact display_name match
        assert!(crate::smart_fit::check_peer_has_model(
            "fallback-display-only.gguf",
            &summaries[1],
            &fleet_models,
        ));
        assert!(!crate::smart_fit::check_peer_has_model(
            "fallback-display-only.gguf",
            &summaries[0],
            &fleet_models,
        ));

        // StudioBackend::clear_last_minted_token wipes displayed token from memory immediately
        let backend = crate::api::StudioBackend::start_inert("http://127.0.0.1:1".to_string());
        {
            let mut g = backend.snapshot.lock().unwrap();
            std::sync::Arc::make_mut(&mut *g).last_minted_token = serde_json::json!({
                "token": "rmk_ephemeral_test",
                "scope": "inference"
            });
        }
        assert!(backend
            .snapshot
            .lock()
            .unwrap()
            .last_minted_token
            .get("token")
            .is_some());
        backend.clear_last_minted_token();
        assert!(backend.snapshot.lock().unwrap().last_minted_token.is_null());
    }

    #[test]
    fn smart_fit_cooperative_mesh_stays_on_lan_for_small_model_and_auto_expands_wan_for_55gb() {
        let compute_state = serde_json::json!({
            "local_gpu_sample_age_ms": 0,
            "os_family": "windows",
            "local_gpu": {
                "name": "NVIDIA GeForce RTX 4090",
                "total_mib": 24_576,
                "free_mib": 22_528,
                "wddm_safe_mib": 20_992,
                "mem_bandwidth_gbps": 1008.0,
                "fp16_tflops": 82.6,
                "temperature_c": 52,
                "util_pct": 5
            },
            "local_host": {
                "total_ram_mib": 131_072,
                "free_ram_mib": 98_304,
                "elastic_moe_safe_free_ram_mib": 90_112
            },
            "yield_local_gpu": { "enabled": false }
        });
        let peers = serde_json::json!({
            "hub_node_id": "hub-rtx4090",
            "peers": [
                {
                    "auth_verified": true,
                    "gpus": [{"index": 0}],
                    "rpc_endpoint": "127.0.0.1:50052",
                    "remote_addr": "192.0.2.2:50052",
                    "connection_route": "direct_ethernet",
                    "heartbeat_age_s": 2,
                    "stale": false,
                    "gpu_temp_c": 55,
                    "gpu_util_pct": 8,
                    "active_requests": 0,
                    "node": {
                        "node_id": "lan-rtx3090",
                        "hostname": "lan-rtx3090",
                        "os_family": "linux",
                        "gpu_model": "NVIDIA GeForce RTX 3090",
                        "wddm_safe_mib": 20_992,
                        "total_vram_or_uma_mib": 24_576,
                        "mem_bandwidth_gbps": 936.0,
                        "fp16_tflops": 71.0,
                        "link_bandwidth_gbps": 2.5,
                        "rtt_ms": 0.4
                    }
                },
                {
                    "auth_verified": true,
                    "gpus": [{"index": 0}],
                    "rpc_endpoint": "127.0.0.1:50053",
                    "remote_addr": "192.0.2.3:50053",
                    "connection_route": "home_lan",
                    "heartbeat_age_s": 2,
                    "stale": false,
                    "gpu_temp_c": 61,
                    "gpu_util_pct": 10,
                    "active_requests": 0,
                    "node": {
                        "node_id": "lan-rtx3070m",
                        "hostname": "lan-rtx3070m",
                        "os_family": "windows",
                        "gpu_model": "NVIDIA GeForce RTX 3070 Laptop GPU",
                        "wddm_safe_mib": 6_656,
                        "total_vram_or_uma_mib": 8_192,
                        "mem_bandwidth_gbps": 448.0,
                        "fp16_tflops": 31.0,
                        "link_bandwidth_gbps": 1.0,
                        "rtt_ms": 2.1
                    }
                },
                {
                    "auth_verified": true,
                    "gpus": [{"index": 0}],
                    "rpc_endpoint": "127.0.0.1:50054",
                    "remote_addr": "203.0.113.10:50054",
                    "connection_route": "wan_public",
                    "heartbeat_age_s": 3,
                    "stale": false,
                    "gpu_temp_c": 58,
                    "gpu_util_pct": 4,
                    "active_requests": 0,
                    "node": {
                        "node_id": "wan-mac-m4",
                        "hostname": "wan-mac-m4",
                        "os_family": "macos",
                        "gpu_model": "Apple M4",
                        "wddm_safe_mib": 18_432,
                        "total_vram_or_uma_mib": 24_576,
                        "mem_bandwidth_gbps": 120.0,
                        "fp16_tflops": 8.5,
                        "link_bandwidth_gbps": 0.5,
                        "rtt_ms": 175.0
                    }
                },
                {
                    "auth_verified": true,
                    "gpus": [{"index": 0}],
                    "rpc_endpoint": "127.0.0.1:50055",
                    "remote_addr": "203.0.113.11:50055",
                    "connection_route": "tailscale_encrypted_wan",
                    "heartbeat_age_s": 3,
                    "stale": false,
                    "gpu_temp_c": 54,
                    "gpu_util_pct": 6,
                    "active_requests": 0,
                    "node": {
                        "node_id": "wan-mac-m6",
                        "hostname": "wan-mac-m6",
                        "os_family": "macos",
                        "gpu_model": "Apple M6 Max",
                        "wddm_safe_mib": 18_432,
                        "total_vram_or_uma_mib": 24_576,
                        "mem_bandwidth_gbps": 400.0,
                        "fp16_tflops": 28.0,
                        "link_bandwidth_gbps": 0.5,
                        "rtt_ms": 178.0
                    }
                }
            ]
        });
        let fleet_models = serde_json::json!({ "models": [] });

        // Verify LAN vs WAN RPC eligibility helpers no longer hide healthy WAN peers.
        let summaries = crate::smart_fit::extract_peer_fit_summaries(&peers);
        assert_eq!(summaries.len(), 4);
        assert!(summaries[0].is_lan_rpc_eligible());
        assert!(!summaries[0].is_wan_rpc_eligible());
        assert!(summaries[0].is_cooperative_rpc_eligible());
        assert!(!summaries[3].is_lan_rpc_eligible());
        assert!(summaries[3].is_wan_rpc_eligible());
        assert!(summaries[3].is_cooperative_rpc_eligible());

        // 1. Small 15 GB model in CooperativeMesh (include_wan_rpc = false) stays strictly on LAN.
        let small_15gib = 15_u64 * 1_073_741_824;
        let small_plan = crate::smart_fit::build_smart_fit_execution_plan(
            "synthetic-small-15g.gguf",
            small_15gib,
            &LoadTargetScope::CooperativeMesh,
            "auto",
            16_384,
            "auto",
            &compute_state,
            &peers,
            &fleet_models,
            false,
        );
        assert!(small_plan.blocking_error.is_none());
        assert!(!small_plan.uses_wan_peers);
        assert_eq!(small_plan.wan_peer_count, 0);
        assert!(small_plan.wan_amortization_note.is_none());
        assert!(!small_plan.split_rpc_endpoints.is_empty());
        assert!(small_plan
            .split_rpc_endpoints
            .iter()
            .all(|ep| ep != "127.0.0.1:50054" && ep != "127.0.0.1:50055"));

        // 2. Giant 55 GB model in CooperativeMesh (include_wan_rpc = false) automatically pulls in
        //    both clustered WAN Macs in contiguous locality order (M6 before M4 by BW desc).
        let giant_55gib = 55_u64 * 1_073_741_824;
        let giant_plan = crate::smart_fit::build_smart_fit_execution_plan(
            "synthetic-frontier-55g.gguf",
            giant_55gib,
            &LoadTargetScope::CooperativeMesh,
            "auto",
            16_384,
            "auto",
            &compute_state,
            &peers,
            &fleet_models,
            false,
        );
        assert!(giant_plan.blocking_error.is_none());
        assert!(giant_plan.uses_wan_peers);
        assert_eq!(giant_plan.wan_peer_count, 2);
        assert_eq!(
            giant_plan.split_rpc_endpoints,
            vec![
                "127.0.0.1:50052".to_string(),
                "127.0.0.1:50053".to_string(),
                "127.0.0.1:50055".to_string(),
                "127.0.0.1:50054".to_string(),
            ]
        );
        let giant_weights: Vec<f64> = giant_plan
            .rpc_first_tensor_split
            .split(',')
            .map(|s| s.parse::<f64>().expect("valid numeric weight"))
            .collect();
        assert_eq!(giant_weights.len(), 5);
        assert!(giant_weights.iter().all(|&w| w > 0.0));
        assert_eq!(giant_plan.target_devices.len(), 5);
        assert!(!giant_plan.target_devices[4].is_remote);
        assert!(giant_plan
            .wan_amortization_note
            .as_deref()
            .is_some_and(|n| n.contains("reported maximum RTT") && n.contains("runtime validation")));
        assert_eq!(giant_plan.node_score_summary.len(), 5);
        let workload = giant_plan.split_workload.as_ref().expect("cooperative workload");
        assert!(workload.cooperative);
        assert_eq!(workload.context_tokens, giant_plan.context_tokens);
        let payload = crate::views_hardware_loader::cooperative_split_payload(
            &giant_plan,
            false,
            "test-worker",
            "synthetic-frontier-55g.gguf",
            "test-alias",
        );
        assert_eq!(payload["split_workload"], serde_json::to_value(workload).unwrap());
        assert_eq!(payload["parallel_slots"], workload.parallel_slots);
        assert_eq!(payload["context_tokens"], giant_plan.context_tokens);
        assert_eq!(payload["kv_cache_quant"], giant_plan.resolved_kv_quant);
        assert_eq!(payload["rpc_peers"], serde_json::json!(giant_plan.split_rpc_endpoints));
        assert_eq!(payload["tensor_split"], giant_plan.rpc_first_tensor_split);
        assert_eq!(payload["split_policy"], "auto_traffic_aware");
        assert!(payload.get("wan_amortize").is_none());
        for (mode, _, expected) in crate::smart_fit::SPLIT_MODES {
            let plan = crate::smart_fit::build_smart_fit_execution_plan(
                "", giant_55gib, &LoadTargetScope::CooperativeMesh, mode, 16_384,
                "q8_0", &compute_state, &peers, &fleet_models, false,
            );
            let body = crate::views_hardware_loader::cooperative_split_payload(
                &plan, false, "worker", "", "alias",
            );
            assert_eq!(body["split_workload"]["goal"], serde_json::json!(expected));
            let slots = if matches!(mode, "rpc_interactive" | "rpc_prefill") { 1 } else { 4 };
            assert_eq!(body["parallel_slots"], slots);
        }

        // 3. Explicit IncludeWanPool checkbox (`include_wan_rpc = true`) pulls in both WAN Macs
        //    even for the small 15 GB model, and headless UI renders cleanly with the WAN pill.
        let explicit_wan_plan = crate::smart_fit::build_smart_fit_execution_plan(
            "synthetic-small-15g.gguf",
            small_15gib,
            &LoadTargetScope::CooperativeMesh,
            "auto",
            16_384,
            "auto",
            &compute_state,
            &peers,
            &fleet_models,
            true,
        );
        assert!(explicit_wan_plan.blocking_error.is_none());
        assert!(explicit_wan_plan.uses_wan_peers);
        assert_eq!(explicit_wan_plan.wan_peer_count, 2);
        assert_eq!(explicit_wan_plan.split_rpc_endpoints.len(), 4);
        assert!(explicit_wan_plan.wan_amortization_note.is_some());
        let forced_payload = crate::views_hardware_loader::cooperative_split_payload(
            &explicit_wan_plan,
            true,
            "test-forced-worker",
            "synthetic-small-15g.gguf",
            "test-alias",
        );
        assert_eq!(forced_payload["split_policy"], "include_wan_pool");

        let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
        app.load_target_scope = LoadTargetScope::CooperativeMesh;
        app.load_include_wan_rpc = true;
        app.local_load_model_path = "synthetic-frontier-55g.gguf".to_string();
        let snap = ClusterLiveSnapshot {
            online: true,
            compute_state,
            peers,
            fleet_models: serde_json::json!({
                "models": [
                    {
                        "file_name": "synthetic-frontier-55g.gguf",
                        "full_path": "/models/synthetic-frontier-55g.gguf",
                        "role": "primary",
                        "size_bytes": giant_55gib,
                        "size_gb": 55.0
                    }
                ]
            }),
            ..Default::default()
        };
        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1400.0, 900.0),
            )),
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_hardware_and_bench_tab(ui, &snap);
            });
        });
    }

    #[test]
    fn overview_and_trends_insights_sparklines_in_flight_and_radar_framing_work() {
        // 1. Sub-navigation uses "Trends & insights" (never "advice")
        let topo_pages = NavTab::Topology.pages();
        assert!(
            topo_pages.iter().any(|&(p, lbl)| p == Page::Trends && lbl == "Trends & insights"),
            "expected Trends & insights sub-tab label"
        );
        assert!(
            topo_pages
                .iter()
                .all(|&(_, lbl)| !lbl.to_ascii_lowercase().contains("advice")),
            "no navigation label may still say advice"
        );

        // 2. compute_live_in_flight takes the max of daemon counts and summed alive workers
        assert_eq!(crate::api::compute_live_in_flight(&serde_json::json!({})), None);
        let worker_dominant = serde_json::json!({
            "live_workloads": { "active_count": 0, "active_jobs": [] },
            "active_in_flight": 1,
            "managed_os_workers": [
                { "alive": true, "live_requests_running": 2 },
                { "alive": true, "live_requests_running": 1 },
                { "alive": false, "live_requests_running": 9 }
            ]
        });
        assert_eq!(crate::api::compute_live_in_flight(&worker_dominant), Some(3));
        let daemon_dominant = serde_json::json!({
            "active_in_flight": 4,
            "in_flight": 2,
            "active_workloads": ["a", "b"],
            "managed_os_workers": [{ "alive": true, "live_requests_running": 1 }]
        });
        assert_eq!(crate::api::compute_live_in_flight(&daemon_dominant), Some(4));

        // 3. Real WS snapshot ingestion fills all 8 live sparkline history buffers
        let snap_arc = std::sync::Arc::new(std::sync::Mutex::new(std::sync::Arc::new(
            ClusterLiveSnapshot::default(),
        )));
        for step in 1u64..=3 {
            let msg = serde_json::json!({
                "emitted_at_epoch_ms": 1_700_000_000_000u64 + step * 1000,
                "compute_state": {
                    "local_gpu_sample_age_ms": 120,
                    "total_pooled_healthy_vram_mib": 32_768 + step * 512,
                    "total_cluster_vram_mib": 49_152,
                    "pooled_elastic_moe_free_ram_mib": 40_960,
                    "healthy_quic_peer_count": 2,
                    "local_gpu": {
                        "power_draw_w": 110 + step * 5,
                        "temperature_c": 58 + step,
                        "utilization_pct": 35 + step * 10
                    },
                    "live_workloads": { "active_count": step, "active_jobs": [], "recent_jobs": [] },
                    "managed_os_workers": [
                        {
                            "alive": true,
                            "ready": true,
                            "metrics_age_ms": 150,
                            "live_requests_running": step,
                            "served_model_alias": "test-alias",
                            "last_completion": {
                                "decode_tok_s": 42.5 + step as f64,
                                "output_tokens": 120,
                                "elapsed_ms": 2400.0,
                                "age_ms": 500
                            }
                        }
                    ]
                },
                "diagnostics": {
                    "topology_nodes": [
                        {
                            "node_id": "hub-node",
                            "role": "hub",
                            "display_name": "hub-host",
                            "gpu_model": "RTX 4090",
                            "healthy": true,
                            "auth_verified": true,
                            "usable_vram_mib": 20_480,
                            "total_vram_mib": 24_576,
                            "gpu_temp_c": 58 + step,
                            "gpu_power_w": 110 + step * 5,
                            "gpu_util_pct": 35 + step * 10
                        },
                        {
                            "node_id": "peer-a",
                            "role": "peer",
                            "display_name": "peer-desktop",
                            "gpu_model": "RTX 3090",
                            "connection_route": "home_lan",
                            "healthy": true,
                            "auth_verified": true,
                            "stale": false,
                            "usable_vram_mib": 18_432,
                            "total_vram_mib": 24_576,
                            "rtt_ms": 1.2,
                            "gpu_temp_c": 52,
                            "quic_flow_bytes_per_second": 204_800 * step
                        },
                        {
                            "node_id": "peer-b",
                            "role": "peer",
                            "display_name": "peer-laptop",
                            "gpu_model": "NVIDIA GeForce RTX 3070 Laptop GPU",
                            "connection_route": "home_lan",
                            "healthy": true,
                            "auth_verified": true,
                            "stale": false,
                            "usable_vram_mib": 5_120,
                            "total_vram_mib": 8_192,
                            "rtt_ms": 2.4,
                            "gpu_temp_c": 61,
                            "quic_flow_bytes_per_second": 102_400 * step
                        }
                    ],
                    "bottlenecks": []
                },
                "peers": {
                    "peers": [
                        { "stale": false, "auth_verified": true, "node": { "node_id": "peer-a", "rtt_ms": 1.2 } },
                        { "stale": false, "auth_verified": true, "node": { "node_id": "peer-b", "rtt_ms": 2.4 } }
                    ]
                },
                "patrol": {
                    "patrol": {
                        "completed_patrol_cycles": step,
                        "patrol_interval_secs": 15,
                        "beliefs": {}
                    }
                }
            });
            crate::api::apply_ws_snapshot(&snap_arc, &msg);
        }
        let snap = snap_arc.lock().unwrap().clone();
        assert_eq!(snap.vram_history_gb.len(), 3);
        assert_eq!(snap.ram_history_gb.len(), 3);
        assert_eq!(snap.power_history_w.len(), 3);
        assert_eq!(snap.rtt_history_ms.len(), 3);
        assert_eq!(snap.decode_tok_s_history.len(), 3);
        assert_eq!(snap.in_flight_history.len(), 3);
        assert_eq!(snap.hub_temp_history_c.len(), 3);
        assert_eq!(snap.mesh_traffic_history_kbps.len(), 3);
        assert_eq!(snap.current_in_flight, Some(3));
        assert_eq!(snap.current_hub_gpu_util_pct, Some(65));
        assert!(snap.current_mesh_traffic_kbps.unwrap_or(0.0) > 800.0);

        // 4. Headless render verifies top header, Overview (4 sparklines), Trends & insights,
        //    and crisp Fleet Health Radar framing (>= 78% zoom for 3-5 nodes, never tiny 46%)
        let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
        let ctx = egui::Context::default();
        apply_2027_obsidian_theme(&ctx);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1380.0, 860.0),
            )),
            ..Default::default()
        };
        let _ = ctx.run(raw.clone(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_top_header(ui, &snap);
                app.open_page(NavTab::Topology, Page::Map);
                app.render_topology_tab(ui, &snap, 1.5);
                app.open_page(NavTab::Topology, Page::Trends);
                app.render_topology_tab(ui, &snap, 1.5);
                app.open_page(NavTab::FleetOperator, Page::Health);
                app.render_fleet_operator_tab(ui, &snap, 1.5);
            });
        });
        assert!(
            app.radar_camera.zoom >= 0.78,
            "3-node radar fit zoom should fill comfortably (>= 0.78), got {:.2}",
            app.radar_camera.zoom
        );
    }

