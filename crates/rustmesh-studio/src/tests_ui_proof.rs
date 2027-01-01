//! Native routing, action decoder and layout regression tests for RustMesh Studio.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

use serde_json::json;

use crate::api::StudioAction;
use super::*;

fn collect_route_strings_from_source(src: &str) -> BTreeSet<String> {
    let mut routes = BTreeSet::new();
    for needle in ["\"/v1/", "'/v1/"] {
        let quote = needle.chars().next().unwrap_or('"');
        let mut rest = src;
        while let Some(idx) = rest.find(needle) {
            let after_quote = &rest[idx + 1..];
            if let Some(end_idx) = after_quote.find(quote) {
                let raw = &after_quote[..end_idx];
                let path_only = raw.split('?').next().unwrap_or(raw).trim();
                // Ignore dynamic JS template suffix fragments or bare prefix checks
                let clean = path_only.split("${").next().unwrap_or(path_only);
                if clean.len() > 4 && !clean.ends_with('/') {
                    routes.insert(clean.to_string());
                }
                rest = &after_quote[end_idx + 1..];
            } else {
                break;
            }
        }
    }
    routes
}

#[test]
fn zero_dead_mocks_every_studio_and_tray_route_exists_in_daemon_router(
) -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .ok_or("missing workspace root")?;
    let router_path = workspace_root
        .join("crates")
        .join("rustmesh-daemon")
        .join("src")
        .join("security_and_router.rs");
    let router_src = std::fs::read_to_string(&router_path)?;
    let daemon_routes = collect_route_strings_from_source(&router_src);
    assert!(
        daemon_routes.len() >= 65,
        "expected >=65 registered daemon routes, got {}",
        daemon_routes.len()
    );

    let mut client_routes = BTreeSet::new();
    let studio_src_dir = manifest_dir.join("src");
    for entry in walk_rs_files(&studio_src_dir) {
        if entry.file_name().is_some_and(|n| n.to_string_lossy().starts_with("tests")) {
            continue;
        }
        let content = std::fs::read_to_string(&entry)?;
        client_routes.extend(collect_route_strings_from_source(&content));
    }

    let tray_ws = workspace_root
        .join("crates")
        .join("rustmesh-tray")
        .join("src")
        .join("ws_status.rs");
    client_routes.extend(collect_route_strings_from_source(&std::fs::read_to_string(
        &tray_ws,
    )?));

    let mut missing = Vec::new();
    for route in &client_routes {
        if !daemon_routes.contains(route) {
            missing.push(route.clone());
        }
    }
    assert!(
        missing.is_empty(),
        "ZERO-DEAD-MOCKS VIOLATION: UI references unregistered daemon route(s): {missing:?}"
    );
    Ok(())
}

fn walk_rs_files(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                out.extend(walk_rs_files(&p));
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    out
}

#[test]
fn dispatch_registers_in_flight_immediately_and_preserves_outcome_banner(
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    // Bind a real ephemeral loopback HTTP listener so WS connect rejects in <1ms (HTTP 404)
    // and POST /v1/rustmesh/engines/upgrade returns a deterministic JSON payload in <5ms!
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    std::thread::spawn(move || {
        for stream in listener.incoming().take(6).flatten() {
            let mut s = stream;
            let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap_or(0);
            let req_head = String::from_utf8_lossy(&buf[..n]);
            if req_head.starts_with("POST ") {
                let body = r#"{"ok":true,"hub":{"message":"Verified & smoke-tested b13506 in staging"}}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            } else {
                let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        }
    });

    let live_backend = StudioBackend::start(format!("http://{addr}"));
    // Allow initial WS 404 to enter the instant action_rx select branch
    std::thread::sleep(Duration::from_millis(40));

    live_backend.dispatch(StudioAction::PostJson {
        label: "Stage Engine Upgrade".to_string(),
        path: "/v1/rustmesh/engines/upgrade".to_string(),
        body: json!({"stage_only": true}),
        headers: vec![],
    });

    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    let mut observed_outcome = None;
    while std::time::Instant::now() < deadline {
        if let Some(out) = live_backend.last_outcome_snapshot(Duration::from_secs(18)) {
            observed_outcome = Some(out);
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    let banner = observed_outcome.ok_or("outcome banner must be recorded and not clobbered")?;
    assert_eq!(banner.label, "Stage Engine Upgrade");
    assert_eq!(banner.path, "/v1/rustmesh/engines/upgrade");
    assert!(banner.ok);
    assert_eq!(banner.verified_state, "dispatched_pending");
    assert!(banner.message.contains("b13506"));

    // SilentRefresh must NEVER clobber the outcome banner
    live_backend.dispatch(StudioAction::SilentRefresh);
    std::thread::sleep(Duration::from_millis(40));
    assert!(
        live_backend
            .last_outcome_snapshot(Duration::from_secs(18))
            .is_some(),
        "SilentRefresh must never overwrite last_outcome banner"
    );

    live_backend.dismiss_last_outcome();
    assert!(live_backend
        .last_outcome_snapshot(Duration::from_secs(18))
        .is_none());
    Ok(())
}

#[test]
fn deploy_join_command_forwards_install_autostart_and_session_api_key_binds() {
    let mut spec = NodeAgentDeploySpec {
        target_os: "windows".into(),
        route_mode: "lan".into(),
        max_vram_pct: 85,
        start_rpc: true,
        auto_openai: true,
        install_autostart: true,
    };
    let cmd_on = spec.build_join_command(
        "rustmesh-node join rustmesh1:abc --start-rpc --auto-openai",
        "",
    );
    assert!(cmd_on.contains("--install-autostart"));
    assert!(cmd_on.ends_with("--max-vram-pct 85"));

    spec.install_autostart = false;
    let cmd_off = spec.build_join_command(&cmd_on, "");
    assert!(!cmd_off.contains("--install-autostart"));

    let backend = StudioBackend::start_inert("http://127.0.0.1:11435".to_string());
    backend.set_session_api_key(Some("rmk_adm_testkey123".to_string()));
    assert_eq!(
        backend.effective_api_key().as_deref(),
        Some("rmk_adm_testkey123")
    );
    let ws = api::build_ws_url_with_key(
        "http://127.0.0.1:11435",
        "studio",
        backend.effective_api_key().as_deref(),
    );
    assert!(ws.contains("api_key=rmk_adm_testkey123"));
    backend.set_session_api_key(None);
}

#[test]
fn headless_egui_renders_staged_engine_pair_code_and_outcome_banners() {
    let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
    app.deploy_mode = 1;
    app.backend
        .set_session_api_key(Some("rmk_adm_demo123".to_string()));
    app.backend
        .report_ui_error("/v1/rustmesh/engines/upgrade", "Simulated banner check");

    let snap = ClusterLiveSnapshot {
        online: true,
        last_sync_utc: "23:15:00".to_string(),
        engine_updates: json!({
            "ok": true,
            "hub_backend": "cuda12",
            "hub_build": 13360,
            "staged_build": 13506,
            "staged_tag": "b13506",
            "staged_engine": {
                "tag_name": "b13506",
                "build_number": 13506,
                "staged_dir": ".engine-upgrade-staging/b13506/extracted",
                "rpc_server_present": true
            },
            "latest_build": 13506,
            "upgrade_available": true,
            "gpu_busy_recommend_stage_only": false,
            "incompatible_model_count": 0
        }),
        last_pair_code: json!({
            "ok": true,
            "code": "482910",
            "code_display": "482-910",
            "join_command": ".\\rustmesh-node.exe join --code 482-910 --hub 192.0.2.10:11436 --pin a1b2c3d4e5f60718 --install-autostart"
        }),
        last_minted_token: json!({
            "ok": true,
            "token": "rmk_adm_test999",
            "scope": "operator_admin"
        }),
        ..Default::default()
    };

    let ctx = egui::Context::default();
    theme::apply_2027_obsidian_theme(&ctx);
    for tab in [
        NavTab::Topology,
        NavTab::DeployNodes,
        NavTab::HardwareAndBench,
        NavTab::FleetOperator,
        NavTab::ConfigAndAudit,
    ] {
        app.active_tab = tab;
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1400.0, 900.0),
            )),
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            egui::TopBottomPanel::top("hdr_test").show(ctx, |ui| {
                app.render_top_header(ui, &snap);
            });
            egui::CentralPanel::default().show(ctx, |ui| match app.active_tab {
                NavTab::Topology => app.render_topology_tab(ui, &snap, 1.0),
                NavTab::DeployNodes => app.render_deploy_nodes_tab(ui, &snap),
                NavTab::HardwareAndBench => app.render_hardware_and_bench_tab(ui, &snap),
                NavTab::FleetOperator => app.render_fleet_operator_tab(ui, &snap, 1.0),
                NavTab::ConfigAndAudit => {
                    app.render_config_and_audit_tab(ui, &snap);
                    app.render_mcp_agents_page(ui, &snap);
                }
            });
        });
    }
}

#[test]
fn zero_corny_labels_or_dummy_models_and_realtime_model_controls_render(
) -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let banned = [
        "Fleet Endpoint Command Deck",
        "SENTINEL RADAR",
        "AI VISION LIVE",
        "AI VISION READY",
        "AUTONOMOUS AI FIXER & VISION",
        "RustMesh Mission Control",
        "Open Web Mission Control",
        "Run Active Inference Patrol Now",
        "Prove Fixer (60 Fast Gate)",
        "Release Gate (240",
        "antares-1b-q8_0.gguf",
        "--capture-demo",
        "build_sanitized_showcase_snapshot",
        "Re-check Status",
        "Check Engine Updates",
        "Refresh All Specs",
        "Refresh Hardware Specs",
        "AI Fixer",
        "AI FIXER",
        "LLM Fixer",
        "LLM FIXER",
        "AI fixer",
    ];

    for entry in walk_rs_files(&manifest_dir.join("src")) {
        if entry
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("tests"))
        {
            continue;
        }
        let src = std::fs::read_to_string(&entry)?;
        for phrase in banned {
            assert!(
                !src.contains(phrase),
                "Banned corny or dummy UI string '{phrase}' found in {}",
                entry.display()
            );
        }
    }

    // Verify clear_selected_model_if_matches clears matching slots when a model is deleted
    let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
    app.local_load_model_path = "/models/Test-8B-Q4_K_M.gguf".to_string();
    app.pending_delete_model = Some("Test-8B-Q4_K_M.gguf".to_string());

    let snap_no_fixer = ClusterLiveSnapshot {
        online: true,
        last_sync_utc: "12:00:00".to_string(),
        patrol: json!({
            "specialist_1p7b_installed": false,
            "patrol": {
                "advisor": { "trace_records_captured": 12 },
                "thresholds": { "mesh_advisor_model": "rustmesh-operator-small" }
            }
        }),
        fleet_models: json!({
            "ok": true,
            "registered_dirs": ["/models"],
            "hub_model_count": 2,
            "primary_model_count": 1,
            "sidecar_model_count": 1,
            "peer_orphan_shard_count": 3,
            "peer_count": 1,
            "models": [
                {
                    "file_name": "Test-8B-Q4_K_M.gguf",
                    "full_path": "/models/Test-8B-Q4_K_M.gguf",
                    "source_label": "models",
                    "role": "primary",
                    "size_gb": 4.90,
                    "synced_peers": 1,
                    "peer_states": [
                        { "node_id": "peer-1", "display_name": "peer-1", "status": "synced" }
                    ]
                }
            ]
        }),
        ..Default::default()
    };

    let ctx = egui::Context::default();
    theme::apply_2027_obsidian_theme(&ctx);
    for tab in [NavTab::HardwareAndBench, NavTab::FleetOperator] {
        app.active_tab = tab;
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1400.0, 900.0),
            )),
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| match app.active_tab {
                NavTab::HardwareAndBench => app.render_hardware_and_bench_tab(ui, &snap_no_fixer),
                NavTab::FleetOperator => app.render_fleet_operator_tab(ui, &snap_no_fixer, 1.0),
                _ => {}
            });
        });
    }

    app.clear_selected_model_if_matches("Test-8B-Q4_K_M.gguf", "/models/Test-8B-Q4_K_M.gguf");
    assert!(app.local_load_model_path.is_empty());
    Ok(())
}

#[test]
fn all_freetoken_webhook_worker_and_picker_controls_forward_every_input_and_resist_ws_clobber(
) -> Result<(), Box<dyn std::error::Error>> {
    use std::path::PathBuf;
    use crate::model_picker::{CompletedPick, PickerTarget};

    let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());

    // 1. Verify all 15+ FreeToken controls forward into payload and resist 1Hz WS clobber when dirty
    app.ft_moe_strategy = "offload".to_string();
    app.ft_memory_ratio = 0.71;
    app.ft_host_ram_reserve_gb = 12.5;
    app.ft_kv_reserve_tokens = 32_768;
    app.ft_loopback_port = 2_919;
    app.ft_wsl_bridge_enabled = false;
    app.ft_wsl_distro = "Debian".to_string();
    app.ft_auto_spec_sidecar = false;
    app.ft_auto_host_embed_low_vram = false;
    app.ft_enable_prefill_hit_d2d = false;
    app.ft_enable_timings_report = false;
    app.ft_kv_cache_dtype = "fp8".to_string();
    app.ft_tp_size = 2;
    app.ft_native_qstar_fallback = false;
    app.ft_dirty = true;

    let ft_payload = app.build_freetoken_payload_base();
    assert_eq!(ft_payload["port"], json!(2_919));
    assert_eq!(ft_payload["loopback_port"], json!(2_919));
    assert_eq!(ft_payload["moe_strategy"], json!("offload"));
    assert_eq!(ft_payload["kv_reserve_tokens"], json!(32_768));
    assert_eq!(ft_payload["kv_cache_dtype"], json!("fp8"));
    assert_eq!(ft_payload["tp_size"], json!(2));
    assert_eq!(ft_payload["wsl_bridge_enabled"], json!(false));
    assert_eq!(ft_payload["wsl_distro"], json!("Debian"));
    assert_eq!(ft_payload["auto_spec_sidecar"], json!(false));
    assert_eq!(ft_payload["auto_host_embed_low_vram"], json!(false));
    assert_eq!(ft_payload["enable_prefill_hit_d2d"], json!(false));
    assert_eq!(ft_payload["enable_timings_and_cache_report"], json!(false));
    assert_eq!(ft_payload["native_windows_qstar_fallback"], json!(false));
    assert!((ft_payload["host_ram_reserve_gb"].as_f64().unwrap_or(0.0) - 12.5).abs() < 0.01);
    assert!((ft_payload["memory_ratio"].as_f64().unwrap_or(0.0) - 0.71).abs() < 0.01);

    // 2. Verify dirty webhook & dirty FreeToken sliders are NOT clobbered by 1Hz WS snapshot
    app.webhook_enabled = true;
    app.webhook_url = "https://hooks.example.org/editing".to_string();
    app.webhook_dirty = true;

    let ws_snap = ClusterLiveSnapshot {
        online: true,
        compute_state: json!({
            "managed_os_workers": [
                {
                    "worker_id": "gui-qwen3-8b",
                    "served_model_alias": "qwen3-8b",
                    "engine": "llama_server",
                    "port": 11901,
                    "ready": true,
                    "live_prompt_tok_s": 1340.5,
                    "live_decode_tok_s": 122.4
                }
            ],
            "security_summary": {
                "alert_webhook": {
                    "enabled": false,
                    "url": "https://hooks.example.org/old-server-value"
                }
            }
        }),
        patrol: json!({
            "patrol": {
                "thresholds": {
                    "freetoken": {
                        "default_moe_strategy": "auto",
                        "host_ram_reserve_gb": 4.5,
                        "loopback_port": 1919
                    }
                }
            }
        }),
        ..Default::default()
    };

    let ctx = egui::Context::default();
    theme::apply_2027_obsidian_theme(&ctx);
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(1400.0, 900.0),
        )),
        ..Default::default()
    };
    let _ = ctx.run(raw.clone(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            app.render_hardware_and_bench_tab(ui, &ws_snap);
            app.render_config_and_audit_tab(ui, &ws_snap);
        });
    });

    assert_eq!(app.ft_moe_strategy, "offload");
    assert_eq!(app.ft_loopback_port, 2_919);
    assert!(app.webhook_enabled);
    assert_eq!(app.webhook_url, "https://hooks.example.org/editing");

    // A clean model form may hydrate again. A pending webhook must retain
    // its draft even after the first refresh and any elapsed UI timer.
    app.ft_dirty = false;
    let draft = app.alert_webhook_payload();
    app.webhook_save.begin(&app.backend, "/v1/rustmesh/security/alert-webhook", "Save Signed Alert Webhook", draft, true);
    let _ = ctx.run(raw, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            app.render_config_and_audit_tab(ui, &ws_snap);
        });
    });
    assert_eq!(app.ft_moe_strategy, "auto");
    assert_eq!(app.ft_loopback_port, 1_919);
    assert!(app.webhook_enabled && app.webhook_save.pending());
    assert_eq!(app.webhook_url, "https://hooks.example.org/editing");
    app.webhook_save.abandon();
    app.webhook_dirty = false;
    app.webhook_url.clear();
    app.sync_webhook_settings(&ws_snap);
    assert!(!app.webhook_enabled);
    assert_eq!(app.webhook_url, "https://hooks.example.org/old-server-value");

    // 3. Verify all PickerTarget completions route into their exact form fields
    let offline_snap = ClusterLiveSnapshot::default();
    for (target, p_str) in [
        (PickerTarget::LoadLocalModelPrimary, "/m/primary.gguf"),
        (PickerTarget::LoadLocalDraftSidecar, "/m/draft1.gguf"),
        (PickerTarget::AiFixerCustomModel, "/m/fixer1p7b.gguf"),
        (PickerTarget::HubShardCacheDir, "/m/shards"),
        (PickerTarget::HubBinaryFile, "/m/rustmesh-daemon"),
        (PickerTarget::UsbKitTargetDir, "/m/usb"),
        (PickerTarget::DeployCredentialFile { winrm: true }, "/m/winrm.xml"),
        (PickerTarget::DeployCredentialFile { winrm: false }, "/m/id_ed25519"),
        (PickerTarget::OobSshKeyFile, "/m/oob_ed25519"),
        (PickerTarget::OobWinrmCredFile, "/m/oob_winrm.xml"),
    ] {
        app.apply_completed_picker_selection(
            CompletedPick {
                target,
                selected_path: PathBuf::from(p_str),
                load_immediately: false,
            },
            &offline_snap,
        );
    }
    assert_eq!(app.local_load_model_path, "/m/primary.gguf");
    assert_eq!(app.local_load_draft_path, "/m/draft1.gguf");
    assert_eq!(app.op_advisor_model, "/m/fixer1p7b.gguf");
    assert_eq!(app.daemon_cfg.shard_dir, "/m/shards");
    assert_eq!(app.daemon_cfg.binary_path, "/m/rustmesh-daemon");
    assert_eq!(app.usb_sync_target, "/m/usb");
    assert_eq!(app.deploy_winrm_cred_path, "/m/winrm.xml");
    assert_eq!(app.deploy_ssh_key_path, "/m/id_ed25519");
    assert_eq!(app.oob_ssh_key_path, "/m/oob_ed25519");
    assert_eq!(app.oob_winrm_cred_path, "/m/oob_winrm.xml");

    Ok(())
}

#[test]
fn priorities_1_to_6_target_safety_smart_fit_multi_gpu_and_scalable_radar_work() {
    use std::path::PathBuf;
    use crate::model_picker::{CompletedPick, PickerTarget};

    let mut app = RustMeshStudioApp::new("http://127.0.0.1:11435".to_string());
    assert_eq!(app.load_target_scope, crate::LoadTargetScope::LocalHubOnly);

    // Priority 1: Selecting a model for PeerRemoteServeModel with `load_immediately == false`
    // stages onto `remote_peer_model_path` WITHOUT clobbering `local_load_model_path` or dispatching a POST!
    app.local_load_model_path = "/local/hub-keep-me.gguf".to_string();
    let mut snap = ClusterLiveSnapshot {
        online: true,
        compute_state: serde_json::json!({
            "local_gpu_sample_age_ms": 0,
            "local_gpu": {
                "name": "NVIDIA GeForce RTX 4090",
                "total_mib": 24_564,
                "free_mib": 22_500,
                "safe_allocatable_mib": 18_900,
                "wddm_safe_allocatable_mib": 18_900,
                "gpus": [
                    { "index": 0, "name": "GPU A", "vendor": "nvidia", "total_vram_mib": 24_564, "used_vram_mib": 2_000, "free_vram_mib": 22_564, "wddm_safe_mib": 18_900, "temperature_c": 48, "power_draw_w": 65, "power_limit_w": 450, "utilization_gpu_pct": 12, "pcie_gen": 4, "pcie_width": 16 },
                    { "index": 1, "name": "GPU B", "vendor": "nvidia", "total_vram_mib": 24_564, "used_vram_mib": 1_500, "free_vram_mib": 23_064, "wddm_safe_mib": 19_400, "temperature_c": 44, "power_draw_w": 40, "power_limit_w": 450, "utilization_gpu_pct": 5, "pcie_gen": 4, "pcie_width": 16 }
                ]
            },
            "local_host": {
                "total_ram_mib": 196_608,
                "free_ram_mib": 150_000,
                "elastic_moe_safe_free_ram_mib": 135_000
            }
        }),
        peers: serde_json::json!({
            "peers": [
                {
                    "auth_verified": true,
                    "gpus": [{"index": 0}],
                    "rpc_endpoint": "127.0.0.1:50052",
                    "heartbeat_age_s": 2,
                    "stale": false,
                    "gpu_temp_c": 35,
                    "node": {
                        "node_id": "peer-alpha",
                        "hostname": "peer-alpha",
                        "gpu_model": "RTX 3090",
                        "usable_vram_mib": 18_000,
                        "total_vram_or_uma_mib": 24_576,
                        "rtt_ms": 0.5,
                        "warm_models": ["remote-warm-7b.gguf"]
                    }
                }
            ]
        }),
        ..Default::default()
    };

    app.open_page(crate::NavTab::HardwareAndBench, crate::Page::Library);
    app.apply_completed_picker_selection(
        CompletedPick {
            target: PickerTarget::PeerRemoteServeModel {
                node_id: "peer-alpha".to_string(),
                display_name: "peer-alpha".to_string(),
            },
            selected_path: PathBuf::from("/remote/peer-staged.gguf"),
            load_immediately: false,
        },
        &snap,
    );
    assert_eq!(app.page(crate::NavTab::HardwareAndBench), crate::Page::Load);
    assert_eq!(app.local_load_model_path, "/local/hub-keep-me.gguf");
    assert_eq!(app.remote_peer_model_path, "/remote/peer-staged.gguf");
    assert_eq!(
        app.load_target_scope,
        crate::LoadTargetScope::RemotePeer("peer-alpha".to_string())
    );
    assert!(app.backend.in_flight_snapshot().is_empty());

    // Priority 2: Smart Fit respects WDDM safe ceiling, never spills onto remote peers in LocalHubOnly,
    // and suggests Cooperative Mesh Split when Hub + wired peer VRAM fits!
    let oversized_22gib = 22_u64 * 1_073_741_824;
    let plan_local = crate::smart_fit::build_smart_fit_execution_plan(
        "synthetic-model-35b.gguf",
        oversized_22gib,
        &crate::LoadTargetScope::LocalHubOnly,
        "auto",
        32_768,
        "auto",
        &snap.compute_state,
        &snap.peers,
        &snap.fleet_models,
        false,
    );
    assert!(plan_local.target_devices.iter().all(|d| !d.is_remote));
    assert!(!plan_local.why_chosen.is_empty());
    assert!(plan_local.mode_alternatives.len() >= 3);
    assert!(plan_local.cross_scope_suggestion.is_some());

    let plan_coop = crate::smart_fit::build_smart_fit_execution_plan(
        "synthetic-model-35b.gguf",
        oversized_22gib,
        &crate::LoadTargetScope::CooperativeMesh,
        "auto",
        16_384,
        "auto",
        &snap.compute_state,
        &snap.peers,
        &snap.fleet_models,
        false,
    );
    assert_eq!(plan_coop.resolved_engine_id, "llama_server_rpc");
    assert!(plan_coop.target_devices.iter().any(|d| d.is_remote));

    // Priority 4, 5 & 6: Headless egui render across multi-GPU Hub, 12-node Tier-C Sentinel radar,
    // narrow 980px responsive viewport, and active repair timeline without panic!
    let mut many_peers = Vec::new();
    for idx in 0..12 {
        many_peers.push(serde_json::json!({
            "heartbeat_age_s": if idx == 11 { 35 } else { 2 },
            "stale": idx == 11,
            "gpu_temp_c": 42 + (idx as u32),
            "node": {
                "node_id": format!("peer-{idx:02}"),
                "hostname": format!("node-{idx:02}"),
                "gpu_model": "Accelerator 24G",
                "usable_vram_mib": 18_000,
                "total_vram_or_uma_mib": 24_576,
                "rtt_ms": if idx < 6 { 0.8 } else { 14.0 },
                "link_bandwidth_gbps": 10.0,
                "warm_models": []
            }
        }));
    }
    snap.peers = serde_json::json!({ "peers": many_peers });
    snap.last_ws_frame_at = Some(Instant::now());
    app.load_target_scope = crate::LoadTargetScope::LocalHubOnly;

    let ctx = egui::Context::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::Vec2::new(980.0, 720.0),
        )),
        ..Default::default()
    };
    let _ = ctx.run(raw, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            app.render_top_header(ui, &snap);
            app.render_topology_tab(ui, &snap, 5.0);
            app.render_hardware_and_bench_tab(ui, &snap);
            app.render_fleet_operator_tab(ui, &snap, 5.0);
            app.render_deploy_nodes_tab(ui, &snap);
            app.render_config_and_audit_tab(ui, &snap);
        });
    });
}

fn collect_painted_texts(shape: &egui::epaint::Shape, out: &mut Vec<String>) {
    match shape {
        egui::epaint::Shape::Vec(shapes) => {
            for s in shapes {
                collect_painted_texts(s, out);
            }
        }
        egui::epaint::Shape::Text(text) => {
            out.push(text.galley.text().to_string());
        }
        _ => {}
    }
}

fn find_text_center(shape: &egui::epaint::Shape, needle: &str) -> Option<egui::Pos2> {
    match shape {
        egui::epaint::Shape::Vec(shapes) => shapes.iter().find_map(|s| find_text_center(s, needle)),
        egui::epaint::Shape::Text(text) if text.galley.text() == needle => {
            Some(egui::Rect::from_min_size(text.pos, text.galley.size()).center())
        }
        _ => None,
    }
}

#[test]
fn app_update_info_json_parsing_and_release_url_safety() -> Result<(), Box<dyn std::error::Error>> {
    use crate::api::{is_safe_github_release_url, AppUpdateInfo};

    let avail_json = json!({
        "ok": true,
        "status": "update_available",
        "current_version": "2.3.0",
        "latest_version": "2.4.0",
        "latest_tag": "v2.4.0",
        "update_available": true,
        "release_url": "https://github.com/joel-todd/RustMesh/releases/tag/v2.4.0",
        "asset_name": "rustmesh-v2.4.0-windows-x86_64.zip",
        "message": "RustMesh v2.4.0 is available.",
        "checked_at_utc": "2026-12-22T21:15:00Z"
    });
    let info = AppUpdateInfo::from_json(&avail_json).ok_or("expected parsed AppUpdateInfo")?;
    assert_eq!(info.status, "update_available");
    assert_eq!(info.current_version, "2.3.0");
    assert_eq!(info.latest_version, "2.4.0");
    assert_eq!(info.latest_tag, "v2.4.0");
    assert!(info.update_available);
    assert_eq!(
        info.release_url,
        "https://github.com/joel-todd/RustMesh/releases/tag/v2.4.0"
    );
    assert_eq!(info.asset_name, "rustmesh-v2.4.0-windows-x86_64.zip");
    assert_eq!(info.message, "RustMesh v2.4.0 is available.");
    assert_eq!(info.checked_at_utc, "2026-12-22T21:15:00Z");
    assert_eq!(info.display_current_version(), "v2.3.0");
    assert_eq!(info.display_latest_label().as_deref(), Some("v2.4.0"));
    assert!(info.has_safe_github_release_url());

    let no_rel_json = json!({
        "ok": true,
        "status": "no_release_published_yet",
        "current_version": "2.3.0",
        "latest_version": null,
        "latest_tag": null,
        "update_available": false,
        "release_url": null,
        "asset_name": null,
        "message": "No GitHub Release published yet.",
        "checked_at_utc": "2026-12-22T21:16:00Z"
    });
    let no_rel = AppUpdateInfo::from_json(&no_rel_json).ok_or("expected no_release AppUpdateInfo")?;
    assert_eq!(no_rel.status, "no_release_published_yet");
    assert!(!no_rel.update_available);
    assert!(no_rel.display_latest_label().is_none());
    assert!(!no_rel.has_safe_github_release_url());

    assert!(AppUpdateInfo::from_json(&json!({})).is_none());
    assert!(AppUpdateInfo::from_json(&serde_json::Value::Null).is_none());

    assert!(is_safe_github_release_url(
        "https://github.com/joel-todd/RustMesh/releases/tag/v2.4.0"
    ));
    assert!(!is_safe_github_release_url("https://github.com/"));
    assert!(!is_safe_github_release_url(
        "http://github.com/joel-todd/RustMesh/releases/tag/v2.4.0"
    ));
    assert!(!is_safe_github_release_url(
        "https://evil.example/joel-todd/RustMesh"
    ));
    assert!(!is_safe_github_release_url(
        "https://github.com/joel-todd/RustMesh&calc.exe"
    ));
    assert!(!is_safe_github_release_url("javascript:alert(1)"));
    Ok(())
}

#[test]
fn app_updates_actions_fetch_update_and_stage_with_banners(
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    std::thread::spawn(move || {
        for stream in listener.incoming().take(12).flatten() {
            let mut s = stream;
            let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap_or(0);
            let req_head = String::from_utf8_lossy(&buf[..n]);
            if req_head.starts_with("GET /v1/rustmesh/app/updates?force=true ") {
                let body = r#"{"ok":true,"status":"update_available","current_version":"2.3.0","latest_version":"2.4.0","latest_tag":"v2.4.0","update_available":true,"release_url":"https://github.com/joel-todd/RustMesh/releases/tag/v2.4.0","asset_name":"rustmesh-v2.4.0-windows-x86_64.zip","message":"RustMesh v2.4.0 is ready to stage.","checked_at_utc":"2026-12-22T21:20:00Z"}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            } else if req_head.starts_with("POST /v1/rustmesh/app/updates/stage ") {
                let body = r#"{"ok":true,"status":"staged","message":"Staged RustMesh v2.4.0 cleanly; restart Studio to swap.","verification":{"state":"verified","verified":true}}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            } else {
                let _ = s.write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
        }
    });

    let live_backend = StudioBackend::start(format!("http://{addr}"));
    std::thread::sleep(Duration::from_millis(40));

    live_backend.dispatch(StudioAction::CheckAppUpdates { force: true });
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    let mut check_banner = None;
    while std::time::Instant::now() < deadline {
        if let Some(out) = live_backend.last_outcome_snapshot(Duration::from_secs(18)) {
            if out.path == "/v1/rustmesh/app/updates" {
                check_banner = Some(out);
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    let check_banner = check_banner.ok_or("expected Check for App Updates outcome banner")?;
    assert!(check_banner.ok);
    assert_eq!(check_banner.verified_state, "verified");
    assert!(check_banner.message.contains("v2.4.0"));

    let snap = live_backend
        .snapshot
        .lock()
        .map(|g| std::sync::Arc::clone(&*g))
        .map_err(|_| "snapshot lock poisoned")?;
    let parsed = crate::api::AppUpdateInfo::from_json(&snap.app_updates)
        .ok_or("expected snapshot.app_updates to be populated")?;
    assert!(parsed.update_available);
    assert_eq!(parsed.latest_tag, "v2.4.0");

    live_backend.dispatch(StudioAction::PostJson {
        label: "Download & Stage Update".to_string(),
        path: "/v1/rustmesh/app/updates/stage".to_string(),
        body: json!({
            "tag": "v2.4.0",
            "version": "2.4.0",
            "asset_name": "rustmesh-v2.4.0-windows-x86_64.zip"
        }),
        headers: vec![],
    });
    let stage_deadline = std::time::Instant::now() + Duration::from_secs(3);
    let mut stage_banner = None;
    while std::time::Instant::now() < stage_deadline {
        if let Some(out) = live_backend.last_outcome_snapshot(Duration::from_secs(18)) {
            if out.path == "/v1/rustmesh/app/updates/stage" {
                stage_banner = Some(out);
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    let stage_banner = stage_banner.ok_or("expected Download & Stage Update outcome banner")?;
    assert!(stage_banner.ok);
    assert_eq!(stage_banner.verified_state, "verified");
    assert!(stage_banner.message.contains("Staged RustMesh v2.4.0"));
    Ok(())
}

#[test]
fn headless_egui_renders_app_updates_states_and_top_bar_indicator(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
    let ctx = egui::Context::default();
    theme::apply_2027_obsidian_theme(&ctx);

    let run_scene = |app: &mut RustMeshStudioApp, snap: &ClusterLiveSnapshot| -> Vec<String> {
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1400.0, 900.0),
            )),
            ..Default::default()
        };
        let out = ctx.run(raw, |ctx| {
            egui::TopBottomPanel::top("top_hdr_updates_test").show(ctx, |ui| {
                app.render_top_header_bar(ui, snap);
            });
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_config_and_audit_tab(ui, snap);
            });
        });
        let mut texts = Vec::new();
        for clipped in &out.shapes {
            collect_painted_texts(&clipped.shape, &mut texts);
        }
        texts
    };

    app.open_page(NavTab::ConfigAndAudit, Page::Hub);

    // 1. up_to_date state: top-bar indicator must remain hidden, no Download & Stage button
    let snap_up_to_date = ClusterLiveSnapshot {
        online: true,
        last_sync_utc: "21:10:00".to_string(),
        app_updates: json!({
            "ok": true,
            "status": "up_to_date",
            "current_version": "2.3.0",
            "latest_version": "2.3.0",
            "latest_tag": "v2.3.0",
            "update_available": false,
            "release_url": "https://github.com/joel-todd/RustMesh/releases/tag/v2.3.0",
            "asset_name": "",
            "message": "RustMesh v2.3.0 is up to date.",
            "checked_at_utc": "2026-12-22T21:10:00Z"
        }),
        ..Default::default()
    };
    let texts_up = run_scene(&mut app, &snap_up_to_date);
    assert!(texts_up.iter().any(|t| t == "RustMesh App Updates"));
    assert!(texts_up.iter().any(|t| t == "Up to date"));
    assert!(texts_up.iter().any(|t| t == "Check for App Updates"));
    assert!(!texts_up.iter().any(|t| t.starts_with("Update available")));
    assert!(!texts_up.iter().any(|t| t == "Download & Stage Update"));

    // 2. no_release_published_yet state: clean status, no top-bar indicator or stage button
    let snap_no_release = ClusterLiveSnapshot {
        online: true,
        last_sync_utc: "21:12:00".to_string(),
        app_updates: json!({
            "ok": true,
            "status": "no_release_published_yet",
            "current_version": "2.3.0",
            "latest_version": null,
            "latest_tag": null,
            "update_available": false,
            "release_url": null,
            "asset_name": null,
            "message": "No GitHub Release published yet.",
            "checked_at_utc": "2026-12-22T21:12:00Z"
        }),
        ..Default::default()
    };
    let texts_none = run_scene(&mut app, &snap_no_release);
    assert!(texts_none.iter().any(|t| t == "RustMesh App Updates"));
    assert!(texts_none.iter().any(|t| t == "No release published yet"));
    assert!(texts_none.iter().any(|t| t == "Check for App Updates"));
    assert!(!texts_none.iter().any(|t| t.starts_with("Update available")));
    assert!(!texts_none.iter().any(|t| t == "Download & Stage Update"));
    assert!(!texts_none.iter().any(|t| t == "Open Release Notes"));

    // 3. update_available state: top-bar indicator AND Download & Stage + Open Release Notes visible
    let snap_avail = ClusterLiveSnapshot {
        online: true,
        last_sync_utc: "21:15:00".to_string(),
        app_updates: json!({
            "ok": true,
            "status": "update_available",
            "current_version": "2.3.0",
            "latest_version": "2.4.0",
            "latest_tag": "v2.4.0",
            "update_available": true,
            "release_url": "https://github.com/joel-todd/RustMesh/releases/tag/v2.4.0",
            "asset_name": "rustmesh-v2.4.0-windows-x86_64.zip",
            "message": "A newer RustMesh release is available.",
            "checked_at_utc": "2026-12-22T21:15:00Z"
        }),
        ..Default::default()
    };
    let texts_avail = run_scene(&mut app, &snap_avail);
    assert!(texts_avail.iter().any(|t| t == "RustMesh App Updates"));
    assert!(texts_avail.iter().any(|t| t == "Update available (v2.4.0)"));
    assert!(texts_avail.iter().any(|t| t == "Check for App Updates"));
    assert!(texts_avail.iter().any(|t| t == "Download & Stage Update"));
    assert!(texts_avail.iter().any(|t| t == "Open Release Notes"));

    // 4. Clicking the top-bar "Update available (v2.4.0)" jumps from Topology to Settings & audit > Local hub
    app.open_page(NavTab::Topology, Page::Map);
    assert_eq!(app.active_tab, NavTab::Topology);
    let raw_locate = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(1400.0, 900.0),
        )),
        ..Default::default()
    };
    let locate_out = ctx.run(raw_locate, |ctx| {
        egui::TopBottomPanel::top("top_hdr_click_test").show(ctx, |ui| {
            app.render_top_header_bar(ui, &snap_avail);
        });
    });
    let btn_pos = locate_out
        .shapes
        .iter()
        .find_map(|c| find_text_center(&c.shape, "Update available (v2.4.0)"))
        .ok_or("expected top-bar Update available button geometry")?;
    for pressed in [true, false] {
        let raw_click = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1400.0, 900.0),
            )),
            events: vec![
                egui::Event::PointerMoved(btn_pos),
                egui::Event::PointerButton {
                    pos: btn_pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = ctx.run(raw_click, |ctx| {
            egui::TopBottomPanel::top("top_hdr_click_test").show(ctx, |ui| {
                app.render_top_header_bar(ui, &snap_avail);
            });
        });
    }
    assert_eq!(app.active_tab, NavTab::ConfigAndAudit);
    assert_eq!(app.page(NavTab::ConfigAndAudit), Page::Hub);
    Ok(())
}

#[test]
fn vision_projector_mode_forwards_mmproj_and_renders_live_vision_and_turboquant_gauges() {
    use crate::views_hardware_loader::{
        apply_vision_mode_to_spawn_payload, resolve_matched_mmproj_for_model,
    };

    let snap = ClusterLiveSnapshot {
        online: true,
        last_sync_utc: "12:00:00".to_string(),
        compute_state: json!({
            "os_family": "windows",
            "local_gpu_sample_age_ms": 100,
            "local_gpu": {
                "device": "Test CUDA GPU",
                "total_mib": 24564,
                "free_mib": 20480,
                "safe_allocatable_mib": 19000,
                "sample_age_ms": 100
            },
            "local_host": {
                "total_ram_mib": 65536,
                "free_ram_mib": 48000
            },
            "vision_lifecycle": {
                "mode": "on_demand_zero_vram",
                "detected_mmproj_count": 1,
                "active_vision_workers": 0,
                "retained_vision_vram_mib": 0
            }
        }),
        fleet_models: json!({
            "ok": true,
            "models": [
                {
                    "file_name": "Alpha4-26B-A4B-IQ4_XS.gguf",
                    "full_path": "/models/Alpha4-26B-A4B-IQ4_XS.gguf",
                    "role": "primary",
                    "size_gb": 14.2
                },
                {
                    "file_name": "mmproj-Alpha4-26B-A4B-BF16.gguf",
                    "full_path": "/models/mmproj-Alpha4-26B-A4B-BF16.gguf",
                    "role": "vision_mmproj",
                    "size_gb": 0.82
                }
            ]
        }),
        horizon_kv: json!({
            "ok": true,
            "accelerator": {
                "backend": "cuda_ptx_sm75",
                "device_name": "Test CUDA GPU"
            },
            "os_direct_io_mode": "windows_file_flag_no_buffering",
            "session_count": 0,
            "kv_slot_sessions_count": 0,
            "total_nvme_mib": 0.0,
            "last_turboquant_bench": {
                "ok": true,
                "tokens_benchmarked": 4096,
                "head_dim": 128,
                "outlier_channel_magnitude": 25.0,
                "accelerator_backend": "cuda_ptx_sm75",
                "device_name": "Test CUDA GPU",
                "fp16_mib": 1.0,
                "compressed_mib": 0.2031,
                "fp16_mib_saved": 0.7969,
                "cpu_score_queries_per_sec": 320.0,
                "gpu_speedup_x": 4.25,
                "profiles": [
                    { "profile": "polar3_3.25b", "compression_ratio_vs_fp16": 4.92, "mean_cosine_similarity": 0.976, "top1_needle_recall_pct": 100.0 },
                    { "profile": "polar4_4.25b", "compression_ratio_vs_fp16": 3.76, "mean_cosine_similarity": 0.994, "top1_needle_recall_pct": 100.0 },
                    { "profile": "turbo3_qjl_4.50b", "compression_ratio_vs_fp16": 3.56, "mean_cosine_similarity": 0.976, "top1_needle_recall_pct": 100.0 },
                    { "profile": "turbo4_qjl_5.50b", "compression_ratio_vs_fp16": 2.91, "mean_cosine_similarity": 0.996, "top1_needle_recall_pct": 100.0 }
                ]
            }
        }),
        ..Default::default()
    };

    let matched = resolve_matched_mmproj_for_model("/models/Alpha4-26B-A4B-IQ4_XS.gguf", &snap);
    assert_eq!(matched.as_deref(), Some("/models/mmproj-Alpha4-26B-A4B-BF16.gguf"));

    // 1. Default On-demand 0 VRAM omits mmproj_path
    let mut body_od = json!({"engine": "llama_server"});
    apply_vision_mode_to_spawn_payload(&mut body_od, "on_demand_zero_vram", matched.as_deref());
    assert!(body_od.get("mmproj_path").is_none());

    // 2. CPU offload forwards mmproj_path + no_mmproj_offload=true
    let mut body_cpu = json!({"engine": "llama_server"});
    apply_vision_mode_to_spawn_payload(&mut body_cpu, "cpu_offload", matched.as_deref());
    assert_eq!(body_cpu["mmproj_path"], json!("/models/mmproj-Alpha4-26B-A4B-BF16.gguf"));
    assert_eq!(body_cpu["no_mmproj_offload"], json!(true));

    // 3. Pin on GPU forwards mmproj_path + no_mmproj_offload=false
    let mut body_gpu = json!({"engine": "llama_server"});
    apply_vision_mode_to_spawn_payload(&mut body_gpu, "pinned_gpu", matched.as_deref());
    assert_eq!(body_gpu["mmproj_path"], json!("/models/mmproj-Alpha4-26B-A4B-BF16.gguf"));
    assert_eq!(body_gpu["no_mmproj_offload"], json!(false));

    // 4. Headless render verifies live Vision VRAM badge + TurboQuant KV Compression Gauge
    let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
    app.local_load_model_path = "/models/Alpha4-26B-A4B-IQ4_XS.gguf".to_string();
    app.advanced_engine_open = true;
    app.open_page(NavTab::HardwareAndBench, Page::Load);
    let ctx = egui::Context::default();
    theme::apply_2027_obsidian_theme(&ctx);
    let out = ctx.run(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1400.0, 2600.0),
            )),
            ..Default::default()
        },
        |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_local_model_loader_card(ui, &snap);
            });
        },
    );
    let mut texts = Vec::new();
    for c in &out.shapes {
        collect_painted_texts(&c.shape, &mut texts);
    }
    assert!(
        texts.iter().any(|t| t.contains("VISION: ON-DEMAND (0 MiB IDLE)")),
        "expected Vision VRAM badge in loader card, got: {texts:?}"
    );
    assert!(
        texts
            .iter()
            .any(|t| t.contains("CUDA PTX SM75") || t.contains("CUDA_PTX_SM75")),
        "expected live TurboQuant CUDA PTX SM75 badge, got: {texts:?}"
    );
    assert!(
        texts.iter().any(|t| t.contains("GPU 4.25x vs CPU")),
        "expected live TurboQuant GPU speedup badge"
    );
    assert!(
        texts.iter().any(|t| t.contains("On-demand 0 VRAM")),
        "expected Vision projector mode selector"
    );
}

#[test]
fn kv_sessions_hotswap_ws_decode_timeout_and_headless_render() {
    assert_eq!(
        api::select_action_timeout("/v1/rustmesh/models/hot-swap"),
        Duration::from_secs(900),
        "cluster hot-swap must use the 900s long-running action timeout"
    );

    let snap_arc = std::sync::Arc::new(std::sync::Mutex::new(std::sync::Arc::new(
        ClusterLiveSnapshot::default(),
    )));
    let ws_frame = json!({
        "emitted_at_epoch_ms": 1_798_700_000_000u64,
        "compute_state": {
            "managed_os_workers": [
                {
                    "worker_id": "w-hot-1",
                    "engine": "llama_server",
                    "served_model_alias": "Sample-Model-A",
                    "base_url": "http://127.0.0.1:11501/v1",
                    "ready": true,
                    "alive": true,
                    "keep_warm": true,
                    "applied_optimisations": ["swa_full_slot_retention=on"]
                }
            ]
        },
        "sticky_kv": {
            "total_hits": 9,
            "total_misses": 1,
            "hit_ratio": 0.9,
            "total_prompt_tokens_saved": 18_432
        },
        "kv_sessions": {
            "ok": true,
            "session_count": 1,
            "total_compressed_mib": 14.25,
            "aggregate_compression_ratio_x": 3.4,
            "sessions": [
                {
                    "session_id": "autoswap-sample-model-a-12345678",
                    "model": "Sample-Model-A",
                    "slot_id": 0,
                    "tokens_saved": 8_192,
                    "raw_bytes": 50_855_936,
                    "compressed_bytes": 14_942_208,
                    "compression_ratio_x": 3.4,
                    "encoding": "byte_shuffle2_lz4",
                    "save_ms": 12.4,
                    "last_cold_resume_ms": 9.8
                }
            ]
        }
    });
    api::apply_ws_snapshot(&snap_arc, &ws_frame);
    let snap = snap_arc
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    assert_eq!(snap.kv_sessions["session_count"], json!(1));
    assert_eq!(snap.sticky_kv["total_prompt_tokens_saved"], json!(18_432));

    let mut app = RustMeshStudioApp::new("http://127.0.0.1:1".to_string());
    app.open_page(NavTab::HardwareAndBench, Page::Load);
    let ctx = egui::Context::default();
    theme::apply_2027_obsidian_theme(&ctx);
    let out = ctx.run(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1400.0, 2600.0),
            )),
            ..Default::default()
        },
        |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.render_local_model_loader_card(ui, &snap);
            });
        },
    );
    let mut texts = Vec::new();
    for c in &out.shapes {
        collect_painted_texts(&c.shape, &mut texts);
    }
    for expected in [
        "PINNED",
        "SWA-FULL",
        "Save KV",
        "Saved KV Sessions & Hot-Swap Cache",
        "1 SAVED",
        "STICKY KV 90.0% · 18432 TOK SAVED",
        "autoswap-sample-model-a-12345678",
        "RESUMED 9.8 ms",
        "Cold Resume",
        "Hot-Swap & Resume",
    ] {
        assert!(
            texts.iter().any(|t| t.contains(expected)),
            "expected '{expected}' in rendered Studio loader UI, got: {texts:?}"
        );
    }
}
