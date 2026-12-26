#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
//! `rustmesh-tray`: Zero-bloat (<3 MB RAM) Pure-Rust System Tray Companion, Cross-OS CLI Status/Watch
//! Tool & Windowless Background Supervisor for RustMesh.
//!
//! Uses direct Win32 `Shell_NotifyIconW` + dynamic 32-bpp ARGB state `HICON`s on Windows and full
//! cross-OS CLI parity (`--status`, `--json`, `--watch`, `--yield`, `--resume`, `--toggle-yield`,
//! `--patrol`, `--open-studio`, `--supervise-hidden`, `--launch-hidden`) across
//! Windows, Linux, and macOS.

mod hidden_supervisor;
mod win_tray;
mod ws_status;

use hidden_supervisor::*;
use ws_status::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TrayCliMode {
    SuperviseHidden,
    LaunchHidden,
    Status { json: bool },
    Watch { json: bool },
    YieldGpu { json: bool },
    ResumeGpu { json: bool },
    ToggleYield { json: bool },
    Patrol { json: bool },
    OpenStudio,
    Version,
    Help,
    DefaultTrayUi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrimaryCliAction {
    Status,
    Watch,
    YieldGpu,
    ResumeGpu,
    ToggleYield,
    Patrol,
    OpenStudio,
}

pub(crate) fn parse_tray_cli_mode(args: &[String]) -> Result<TrayCliMode, String> {
    if args.iter().any(|a| a == "--supervise-hidden") {
        return Ok(TrayCliMode::SuperviseHidden);
    }
    if args.iter().any(|a| a == "--launch-hidden") {
        return Ok(TrayCliMode::LaunchHidden);
    }

    let mut json = false;
    let mut action: Option<PrimaryCliAction> = None;
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => return Ok(TrayCliMode::Help),
            "-V" | "--version" => return Ok(TrayCliMode::Version),
            "--json" => json = true,
            "--status" => action = Some(PrimaryCliAction::Status),
            "--watch" => action = Some(PrimaryCliAction::Watch),
            "--yield" => action = Some(PrimaryCliAction::YieldGpu),
            "--resume" => action = Some(PrimaryCliAction::ResumeGpu),
            "--toggle-yield" => action = Some(PrimaryCliAction::ToggleYield),
            "--patrol" => action = Some(PrimaryCliAction::Patrol),
            "--open-studio" => action = Some(PrimaryCliAction::OpenStudio),
            other => {
                return Err(format!(
                    "Unknown rustmesh-tray option '{other}'. Run with --help for usage."
                ));
            }
        }
    }

    Ok(match action {
        Some(PrimaryCliAction::Status) => TrayCliMode::Status { json },
        Some(PrimaryCliAction::Watch) => TrayCliMode::Watch { json },
        Some(PrimaryCliAction::YieldGpu) => TrayCliMode::YieldGpu { json },
        Some(PrimaryCliAction::ResumeGpu) => TrayCliMode::ResumeGpu { json },
        Some(PrimaryCliAction::ToggleYield) => TrayCliMode::ToggleYield { json },
        Some(PrimaryCliAction::Patrol) => TrayCliMode::Patrol { json },
        Some(PrimaryCliAction::OpenStudio) => TrayCliMode::OpenStudio,
        None if json => TrayCliMode::Status { json: true },
        None => TrayCliMode::DefaultTrayUi,
    })
}

fn format_help_text() -> String {
    format!(
        "rustmesh-tray v{} - RustMesh System Tray, Cross-OS CLI & Background Supervisor\n\
         Commands & Flags\n  \
           rustmesh-tray                     Start Windows system tray icon (or print Hub status on Unix)\n  \
           rustmesh-tray --status [--json]   Print one-shot Hub status summary\n  \
           rustmesh-tray --watch [--json]    Stream live WebSocket status updates until Ctrl-C\n  \
           rustmesh-tray --yield [--json]    Yield local Hub GPU to remote peers\n  \
           rustmesh-tray --resume [--json]   Resume local Hub GPU in Hybrid Compute Pool\n  \
           rustmesh-tray --toggle-yield [--json] Toggle live Yield Local GPU mode\n  \
           rustmesh-tray --patrol [--json]   Trigger an immediate Fleet Health Patrol cycle\n  \
           rustmesh-tray --open-studio       Launch the native RustMesh Studio application\n  \
           rustmesh-tray --supervise-hidden <exe> [--env-file <f>] [--log-file <f>] [--health-url <u>] [-- <args>]\n  \
           rustmesh-tray --launch-hidden <exe> [--env-file <f>] [--log-file <f>] [-- <args>]",
        env!("CARGO_PKG_VERSION")
    )
}

fn emit_feedback_and_exit_if_failed(fb: &TrayActionFeedback, json: bool) {
    let out = if json {
        fb.to_json_line()
    } else {
        fb.format_cli_line()
    };
    write_status_safely(&out);
    if !fb.ok {
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = match parse_tray_cli_mode(&args[1..]) {
        Ok(m) => m,
        Err(err) => {
            write_status_safely(&format!("[ERROR] {err}"));
            std::process::exit(2);
        }
    };

    match mode {
        TrayCliMode::SuperviseHidden => {
            let code = run_supervise_hidden(&args[1..]);
            if code != 0 {
                std::process::exit(code);
            }
        }
        TrayCliMode::LaunchHidden => {
            let code = run_launch_hidden(&args[1..]);
            if code != 0 {
                std::process::exit(code);
            }
        }
        TrayCliMode::Version => {
            write_status_safely(&format!("rustmesh-tray {}", env!("CARGO_PKG_VERSION")));
        }
        TrayCliMode::Help => {
            write_status_safely(&format_help_text());
        }
        TrayCliMode::Status { json } => {
            let st = fetch_hub_status_via_ws();
            let line = if json {
                st.to_json_line()
            } else {
                st.format_tooltip()
            };
            write_status_safely(&line);
        }
        TrayCliMode::Watch { json } => {
            let code = watch_hub_status_stream(json);
            if code != 0 {
                std::process::exit(code);
            }
        }
        TrayCliMode::YieldGpu { json } => {
            let fb = set_yield_local_gpu(true, "tray_cli_yield");
            emit_feedback_and_exit_if_failed(&fb, json);
        }
        TrayCliMode::ResumeGpu { json } => {
            let fb = set_yield_local_gpu(false, "tray_cli_resume");
            emit_feedback_and_exit_if_failed(&fb, json);
        }
        TrayCliMode::ToggleYield { json } => {
            let fb = toggle_yield_from_live_state();
            emit_feedback_and_exit_if_failed(&fb, json);
        }
        TrayCliMode::Patrol { json } => {
            let fb = trigger_patrol_now();
            emit_feedback_and_exit_if_failed(&fb, json);
        }
        TrayCliMode::OpenStudio => {
            if let Err(err) = open_studio() {
                write_status_safely(&format!("[ERROR] {err}"));
                std::process::exit(1);
            }
        }
        TrayCliMode::DefaultTrayUi => {
            #[cfg(target_os = "windows")]
            {
                win_tray::win_tray_inner::run_tray_loop();
            }
            #[cfg(not(target_os = "windows"))]
            {
                write_status_safely(&fetch_hub_status_via_ws().format_tooltip());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn parses_compute_state_and_formats_hybrid_and_yield_tooltips() {
        let sample = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"ok\":true,\"version\":\"2.0.0\",\"total_pooled_healthy_vram_mib\":45056,\"healthy_quic_peer_count\":1,\"yield_local_gpu\":{\"enabled\":false}}";
        let st = parse_compute_state_body(sample);
        assert!(st.online);
        assert_eq!(st.version, "2.0.0");
        assert_eq!(st.healthy_peers, 1);
        assert!((st.pooled_free_gb - 44.0).abs() < 0.2);
        assert!(st.format_tooltip().contains("Hybrid Pool"));

        let yielded = "HTTP/1.1 200 OK\r\n\r\n{\"ok\":true,\"version\":\"2.0.0\",\"total_pooled_healthy_vram_mib\":24576,\"healthy_quic_peer_count\":1,\"yield_local_gpu\":{\"enabled\":true}}";
        let sy = parse_compute_state_body(yielded);
        assert!(sy.yield_enabled);
        assert!(sy.format_tooltip().contains("YIELDED"));
    }

    #[test]
    fn parses_env_file_ignoring_comments_and_quotes() {
        let sample = "# RustMesh Hub config\nRUSTMESH_ENABLE_LAN_MESH=1\nRUSTMESH_BIND=\"127.0.0.1:11435\"\n; comment\nexport RUSTMESH_MESH_QUIC_BIND='0.0.0.0:11436'\n";
        let pairs = parse_env_file_contents(sample);
        assert_eq!(pairs.len(), 3);
        assert_eq!(pairs[0], ("RUSTMESH_ENABLE_LAN_MESH".into(), "1".into()));
        assert_eq!(pairs[1], ("RUSTMESH_BIND".into(), "127.0.0.1:11435".into()));
        assert_eq!(
            pairs[2],
            ("RUSTMESH_MESH_QUIC_BIND".into(), "0.0.0.0:11436".into())
        );
    }

    #[test]
    fn decodes_rfc6455_ws_text_and_extended_frames_without_polling() {
        let json_payload = r#"{"type":"snapshot","scope":"tray","compute_state":{"ok":true,"version":"2.3.0","total_pooled_healthy_vram_mib":24576,"healthy_quic_peer_count":2,"yield_local_gpu":{"enabled":false},"open_notification_count":0}}"#;
        let bytes = json_payload.as_bytes();
        let mut frame = Vec::new();
        frame.push(0x81); // FIN + Text
        frame.push(126); // 16-bit extended payload length
        frame.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
        frame.extend_from_slice(bytes);

        let mut cursor = std::io::Cursor::new(frame);
        let decoded = read_ws_server_frame(&mut cursor).expect("ws frame decode");
        match decoded {
            WsServerFrame::Text(txt) => {
                let st = parse_ws_tray_snapshot(&txt).expect("tray snapshot");
                assert!(st.online);
                assert_eq!(st.version, "2.3.0");
                assert_eq!(st.healthy_peers, 2);
                assert!((st.pooled_free_gb - 24.0).abs() < 0.2);
            }
            other => panic!("unexpected ws frame: {other:?}"),
        }
    }

    #[test]
    fn parses_supervise_hidden_spec_with_health_url_and_child_args() {
        let argv: Vec<String> = vec![
            "--supervise-hidden",
            "rustmesh-daemon.exe",
            "--env-file",
            "hub.env",
            "--log-file",
            "hub.log",
            "--health-url",
            "http://127.0.0.1:11435/livez",
            "--",
            "--flag",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let spec = parse_hidden_launch_spec(&argv).expect("valid supervise spec");
        assert_eq!(spec.target_exe, "rustmesh-daemon.exe");
        assert_eq!(spec.env_file.as_deref(), Some("hub.env"));
        assert_eq!(spec.log_file.as_deref(), Some("hub.log"));
        assert_eq!(
            spec.health_url.as_deref(),
            Some("http://127.0.0.1:11435/livez")
        );
        assert_eq!(spec.pass_args, vec!["--flag".to_string()]);
    }

    #[test]
    fn parses_custom_hub_daemon_url_and_bind_addresses() {
        assert_eq!(
            parse_hub_addr_from_str("http://127.0.0.1:19435/"),
            Some("127.0.0.1:19435".to_string())
        );
        assert_eq!(
            parse_hub_addr_from_str("127.0.0.1:18435"),
            Some("127.0.0.1:18435".to_string())
        );
        assert_eq!(
            parse_hub_addr_from_str("http://localhost:17435/v1"),
            Some("127.0.0.1:17435".to_string())
        );
        assert_eq!(
            parse_hub_addr_from_str("LOCALHOST:11435"),
            Some("127.0.0.1:11435".to_string())
        );
        assert_eq!(
            parse_hub_addr_from_str("0.0.0.0:19435"),
            Some("127.0.0.1:19435".to_string())
        );
        assert_eq!(
            parse_hub_addr_from_str("http://0.0.0.0:18435/"),
            Some("127.0.0.1:18435".to_string())
        );
        assert_eq!(
            parse_hub_addr_from_str("[::]:16435"),
            Some("[::1]:16435".to_string())
        );
        assert_eq!(
            parse_hub_addr_from_str("http://[::]:16435/"),
            Some("[::1]:16435".to_string())
        );
        assert_eq!(parse_hub_addr_from_str("not-an-addr"), None);
        assert_eq!(parse_hub_addr_from_str("localhost:0"), None);
    }

    #[test]
    fn resolves_hub_addr_from_env_file_pairs_and_formats_menu_header_and_feedback() {
        let env_raw = "# Hub env\nRUSTMESH_BIND=\"0.0.0.0:19435\"\nRUSTMESH_API_KEY=test-key\n";
        let pairs = parse_env_file_contents(env_raw);
        assert_eq!(
            resolve_hub_addr_from_env_pairs(&pairs),
            Some("127.0.0.1:19435".to_string())
        );

        let env_url_first =
            "RUSTMESH_DAEMON_URL=http://localhost:15435\nRUSTMESH_BIND=0.0.0.0:19435\n";
        let pairs2 = parse_env_file_contents(env_url_first);
        assert_eq!(
            resolve_hub_addr_from_env_pairs(&pairs2),
            Some("127.0.0.1:15435".to_string())
        );

        let offline = TrayStatusSummary::default();
        assert_eq!(offline.format_menu_header(), "RustMesh Hub: Offline");
        assert_eq!(offline.render_key().visual_state(), TrayVisualState::Offline);

        let online_two = TrayStatusSummary {
            online: true,
            version: "2.4.0".to_string(),
            pooled_free_gb: 42.0,
            healthy_peers: 2,
            yield_enabled: false,
            open_notifications: 0,
        };
        assert_eq!(
            online_two.format_menu_header(),
            "RustMesh Hub: Online \u{00B7} 2 Peers"
        );
        assert_eq!(online_two.render_key().visual_state(), TrayVisualState::Online);

        let mut yielded_state = online_two.clone();
        yielded_state.yield_enabled = true;
        assert_eq!(
            yielded_state.render_key().visual_state(),
            TrayVisualState::Yielded
        );

        let mut online_alert = yielded_state.clone();
        online_alert.open_notifications = 1;
        assert_eq!(
            online_alert.render_key().visual_state(),
            TrayVisualState::Alert
        );
        assert_ne!(online_two.render_key(), online_alert.render_key());

        let json_line = online_alert.to_json_line();
        let parsed: serde_json::Value = serde_json::from_str(&json_line).unwrap();
        assert_eq!(parsed["visual_state"], "alert");
        assert_eq!(parsed["healthy_peers"], 2);

        let ok_fb = interpret_tray_http_action(
            "Fleet Health Patrol",
            "RustMesh: Fleet Patrol Complete",
            "Done",
            Ok((
                200,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"ok\":true,\"message\":\"Patrol healed 1 peer.\"}".to_string(),
            )),
        );
        assert!(ok_fb.ok);
        assert_eq!(ok_fb.status_code, Some(200));
        assert_eq!(ok_fb.message, "Patrol healed 1 peer.");
        assert!(ok_fb.to_json_line().contains("\"ok\":true"));

        let auth_fb = interpret_tray_http_action(
            "Yield Local GPU",
            "RustMesh: Local GPU Yielded",
            "Done",
            Ok((
                401,
                "HTTP/1.1 401 Unauthorized\r\n\r\n{\"ok\":false,\"error\":\"UNAUTHORIZED\"}"
                    .to_string(),
            )),
        );
        assert!(!auth_fb.ok);
        assert_eq!(auth_fb.status_code, Some(401));
        assert!(auth_fb.title.contains("Authentication Required"));
    }

    #[test]
    fn supervisor_restart_flag_candidates_and_consume_work() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_tray_flag_test_{}",
            std::process::id()
        ));
        let bin_dir = tmp.join("windows");
        let _ = std::fs::create_dir_all(&bin_dir);
        let exe_path = bin_dir.join("rustmesh-node-live.exe");
        let cands = restart_flag_candidates(&exe_path.display().to_string());
        assert_eq!(cands.len(), 2);
        let root_flag = tmp.join("restart-now.flag");
        assert!(cands.contains(&root_flag));
        assert!(consume_restart_flag(&cands).is_none());
        std::fs::write(&root_flag, b"restart\n").unwrap();
        assert_eq!(consume_restart_flag(&cands), Some(root_flag.clone()));
        assert!(!root_flag.exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resolves_xdg_linux_macos_and_windows_hub_env_candidates_in_priority_order() {
        let root = std::env::temp_dir().join("rm_env_test");
        let exe_dir = root.join("exe_bin");
        let local_app = root.join("local_app");
        let xdg_cfg = root.join("xdg_cfg");
        let xdg_data = root.join("xdg_data");
        let home_dir = root.join("acct_root");

        let cands = hub_env_file_candidates_from_env(
            Some(&exe_dir),
            Some(&local_app.to_string_lossy()),
            Some(&xdg_cfg.to_string_lossy()),
            Some(&xdg_data.to_string_lossy()),
            Some(&home_dir.to_string_lossy()),
        );

        assert_eq!(cands.len(), 9);
        assert_eq!(cands[0], exe_dir.join("rustmesh-hub.env"));
        assert_eq!(
            cands[1],
            local_app.join("RustMesh").join("bin").join("rustmesh-hub.env")
        );
        assert_eq!(cands[2], xdg_cfg.join("rustmesh").join("rustmesh-hub.env"));
        assert_eq!(
            cands[3],
            home_dir
                .join(".config")
                .join("rustmesh")
                .join("rustmesh-hub.env")
        );
        assert_eq!(cands[4], xdg_data.join("rustmesh").join("rustmesh-hub.env"));
        assert_eq!(
            cands[5],
            home_dir
                .join(".local")
                .join("share")
                .join("rustmesh")
                .join("rustmesh-hub.env")
        );
        assert_eq!(
            cands[6],
            home_dir
                .join("Library")
                .join("Application Support")
                .join("RustMesh")
                .join("rustmesh-hub.env")
        );
        assert_eq!(
            cands[7],
            home_dir
                .join("Library")
                .join("Application Support")
                .join("RustMesh")
                .join("bin")
                .join("rustmesh-hub.env")
        );
        assert_eq!(
            cands[8],
            home_dir
                .join("Library")
                .join("Application Support")
                .join("RustMesh")
                .join("runtime")
                .join("rustmesh-hub.env")
        );

        let studio_cands = studio_executable_candidates_from_env(
            Some(&exe_dir),
            None,
            None,
            None,
            Some(&home_dir.to_string_lossy()),
            None,
        );
        let sys_app_macos = PathBuf::from("/Applications")
            .join("RustMesh Studio.app")
            .join("Contents")
            .join("MacOS");
        let user_app_macos = home_dir
            .join("Applications")
            .join("RustMesh Studio.app")
            .join("Contents")
            .join("MacOS");
        assert!(studio_cands.contains(&sys_app_macos.join("rustmesh-studio")));
        assert!(studio_cands.contains(&sys_app_macos.join("RustMesh Studio")));
        assert!(studio_cands.contains(&user_app_macos.join("rustmesh-studio")));
        assert!(studio_cands.contains(&user_app_macos.join("RustMesh Studio")));
    }

    #[test]
    fn parses_all_cross_os_tray_cli_flags_and_json_combinations() {
        let to_vec = |items: &[&str]| -> Vec<String> {
            items.iter().map(|s| (*s).to_string()).collect()
        };
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&[])),
            Ok(TrayCliMode::DefaultTrayUi)
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--status"])),
            Ok(TrayCliMode::Status { json: false })
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--json"])),
            Ok(TrayCliMode::Status { json: true })
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--status", "--json"])),
            Ok(TrayCliMode::Status { json: true })
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--watch"])),
            Ok(TrayCliMode::Watch { json: false })
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--watch", "--json"])),
            Ok(TrayCliMode::Watch { json: true })
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--yield", "--json"])),
            Ok(TrayCliMode::YieldGpu { json: true })
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--resume"])),
            Ok(TrayCliMode::ResumeGpu { json: false })
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--toggle-yield", "--json"])),
            Ok(TrayCliMode::ToggleYield { json: true })
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--patrol", "--json"])),
            Ok(TrayCliMode::Patrol { json: true })
        );
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--open-studio"])),
            Ok(TrayCliMode::OpenStudio)
        );
        assert!(parse_tray_cli_mode(&to_vec(&["--open-console"])).is_err());
        assert_eq!(
            parse_tray_cli_mode(&to_vec(&["--help"])),
            Ok(TrayCliMode::Help)
        );
        assert!(parse_tray_cli_mode(&to_vec(&["--bogus-flag"])).is_err());
    }

    fn synthesize_valid_host_executable_bytes(fill: u8) -> Vec<u8> {
        let mut buf = vec![fill; 4096];
        #[cfg(target_os = "windows")]
        {
            buf[0..2].copy_from_slice(b"MZ");
            buf[0x3C..0x40].copy_from_slice(&64u32.to_le_bytes());
            buf[64..68].copy_from_slice(b"PE\0\0");
            buf[68..70].copy_from_slice(&0x8664u16.to_le_bytes());
            buf[86..88].copy_from_slice(&0x0002u16.to_le_bytes()); // IMAGE_FILE_EXECUTABLE_IMAGE (not DLL)
        }
        #[cfg(target_os = "linux")]
        {
            buf[0..4].copy_from_slice(b"\x7fELF");
            buf[4] = 2; // ELFCLASS64
            buf[5] = 1; // ELFDATA2LSB
            buf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
            buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // x86_64
        }
        #[cfg(target_os = "macos")]
        {
            buf[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
            buf[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
        }
        buf
    }

    fn synthesize_wrong_os_executable_bytes() -> Vec<u8> {
        let mut buf = vec![0xA5u8; 4096];
        #[cfg(target_os = "windows")]
        {
            // Linux ELF on Windows MUST be rejected
            buf[0..4].copy_from_slice(b"\x7fELF");
            buf[4] = 2;
            buf[5] = 1;
            buf[16..18].copy_from_slice(&3u16.to_le_bytes());
            buf[18..20].copy_from_slice(&62u16.to_le_bytes());
        }
        #[cfg(not(target_os = "windows"))]
        {
            // Windows PE on Linux/macOS MUST be rejected
            buf[0..2].copy_from_slice(b"MZ");
            buf[0x3C..0x40].copy_from_slice(&64u32.to_le_bytes());
            buf[64..68].copy_from_slice(b"PE\0\0");
            buf[68..70].copy_from_slice(&0x8664u16.to_le_bytes());
            buf[86..88].copy_from_slice(&0x0002u16.to_le_bytes());
        }
        buf
    }

    #[test]
    fn atomic_staged_binary_swap_verifies_blake3_sha256_host_os_magic_and_quarantines_rejects() {

        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_tray_swap_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let target = tmp.join("rustmesh-node-test.bin");
        let staged = PathBuf::from(format!("{}.staged", target.display()));
        let rejected = PathBuf::from(format!("{}.rejected", staged.display()));
        let b3_sidecar = PathBuf::from(format!("{}.blake3", staged.display()));
        std::fs::write(&target, b"old-binary-v1").unwrap();

        let valid_host_bin = synthesize_valid_host_executable_bytes(0xA5);

        // 1. Missing sidecar MUST fail closed and quarantine `.staged` -> `.staged.rejected`
        std::fs::write(&staged, &valid_host_bin).unwrap();
        assert!(apply_staged_binary_swap(&target.to_string_lossy()).is_none());
        assert_eq!(std::fs::read(&target).unwrap(), b"old-binary-v1");
        assert!(!staged.exists());
        assert!(rejected.is_file(), "unsigned .staged must be quarantined to .rejected");
        let _ = std::fs::remove_file(&rejected);

        // 2. Wrong-OS executable magic MUST be rejected even with a valid BLAKE3 digest!
        let wrong_os = synthesize_wrong_os_executable_bytes();
        std::fs::write(&staged, &wrong_os).unwrap();
        std::fs::write(&b3_sidecar, blake3::hash(&wrong_os).to_hex().as_str()).unwrap();
        assert!(apply_staged_binary_swap(&target.to_string_lossy()).is_none());
        assert_eq!(std::fs::read(&target).unwrap(), b"old-binary-v1");
        assert!(rejected.is_file(), "wrong-OS .staged must be quarantined");
        let _ = std::fs::remove_file(&rejected);

        // 3. Mismatched BLAKE3 digest MUST be rejected & quarantined
        std::fs::write(&staged, &valid_host_bin).unwrap();
        std::fs::write(
            &b3_sidecar,
            "0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();
        assert!(apply_staged_binary_swap(&target.to_string_lossy()).is_none());
        assert_eq!(std::fs::read(&target).unwrap(), b"old-binary-v1");
        assert!(rejected.is_file());
        let _ = std::fs::remove_file(&rejected);

        #[cfg(not(target_os = "macos"))]
        {
            use sha2::{Digest, Sha256};
            let sha_sidecar = PathBuf::from(format!("{}.sha256", staged.display()));
            let prev_backup = PathBuf::from(format!("{}.prev", target.display()));
            // 4. Valid BLAKE3 sidecar swaps cleanly AND retains `<target>.prev` backup!
            std::fs::write(&staged, &valid_host_bin).unwrap();
            let digest = blake3::hash(&valid_host_bin).to_hex().to_string();
            std::fs::write(&b3_sidecar, &digest).unwrap();
            let outcome = apply_staged_binary_swap_with_backup(&target.to_string_lossy())
                .expect("valid BLAKE3 swap must succeed");
            assert_eq!(outcome.backup_path.as_deref(), Some(prev_backup.as_path()));
            assert_eq!(std::fs::read(&target).unwrap(), valid_host_bin);
            assert_eq!(std::fs::read(&prev_backup).unwrap(), b"old-binary-v1");
            assert!(!staged.exists());
            assert!(!b3_sidecar.exists());

            // 5. `.staged.sha256` parity swaps cleanly as well!
            let valid_host_bin_v3 = synthesize_valid_host_executable_bytes(0x5B);
            std::fs::write(&staged, &valid_host_bin_v3).unwrap();
            let sha_hex = format!("{:x}", Sha256::digest(&valid_host_bin_v3));
            std::fs::write(&sha_sidecar, &sha_hex).unwrap();
            assert!(apply_staged_binary_swap(&target.to_string_lossy()).is_some());
            assert_eq!(std::fs::read(&target).unwrap(), valid_host_bin_v3);
            assert!(!staged.exists());
            assert!(!sha_sidecar.exists());
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn supervisor_post_swap_crash_automatically_rolls_back_to_healthy_backup() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_tray_crash_rb_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let exe_name = if cfg!(target_os = "windows") {
            "rustmesh-node-rollback.exe"
        } else {
            "rustmesh-node-rollback"
        };
        let target = tmp.join(exe_name);
        let staged = PathBuf::from(format!("{}.staged", target.display()));
        let sidecar = PathBuf::from(format!("{}.blake3", staged.display()));

        let healthy_backup_marker = b"HEALTHY-PREVIOUS-EXECUTABLE-BACKUP-V1";
        std::fs::write(&target, healthy_backup_marker).unwrap();

        // Copy the real compiled test binary (valid native host PE64/ELF64/Mach-O64 executable!)
        // as the newly staged binary, then launch it with an invalid CLI flag so it exits non-zero
        // immediately inside the crash-detection window.
        let host_exe = std::env::current_exe().expect("current_exe");
        std::fs::copy(&host_exe, &staged).expect("copy host exe to staged");
        let staged_bytes = std::fs::read(&staged).expect("read staged");
        std::fs::write(&sidecar, blake3::hash(&staged_bytes).to_hex().as_str()).unwrap();

        let outcome = apply_staged_binary_swap_with_backup(&target.to_string_lossy())
            .expect("staged swap of real native host executable must succeed");
        let backup = outcome
            .backup_path
            .expect("prev backup must be retained across spawn");
        assert!(backup.is_file());
        assert_eq!(std::fs::read(&backup).unwrap(), healthy_backup_marker);

        let spec = HiddenLaunchSpec {
            target_exe: target.to_string_lossy().to_string(),
            env_file: None,
            log_file: None,
            health_url: None,
            pass_args: vec!["--definitely-invalid-flag-for-crash-rollback-test".to_string()],
        };
        let rb_err = spawn_and_verify_swapped_child(
            &spec,
            &backup,
            std::time::Duration::from_secs(3),
            std::time::Duration::from_secs(3),
        )
        .unwrap_err();
        assert!(
            rb_err.contains("POST-SWAP CRASH ROLLBACK"),
            "expected post-swap crash rollback, got: {rb_err}"
        );
        assert_eq!(
            std::fs::read(&target).unwrap(),
            healthy_backup_marker,
            "healthy backup MUST be restored automatically over the crashing swapped binary!"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ws_handshake_key_and_frame_masks_use_fresh_random_nonces() {
        let k1 = generate_random_ws_key();
        let k2 = generate_random_ws_key();
        assert_eq!(k1.len(), 24);
        assert_eq!(k2.len(), 24);
        assert_ne!(k1, "dGhlIHNhbXBsZSBub25jZQ==");
        assert_ne!(k1, k2, "consecutive Sec-WebSocket-Key nonces must be random");

        let mut frame1 = Vec::new();
        let mut frame2 = Vec::new();
        assert!(write_masked_ws_frame(&mut frame1, 0xA, b"ping"));
        assert!(write_masked_ws_frame(&mut frame2, 0xA, b"ping"));
        assert_ne!(&frame1[2..6], &[0x52, 0x4D, 0x57, 0x53]);
        assert_ne!(&frame1[2..6], &frame2[2..6]);
    }

    #[cfg(unix)]
    #[test]
    fn unix_flock_enforces_single_instance_exclusivity() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_tray_flock_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let lock_path = tmp.join("sup.lock");

        let lock_a = try_acquire_unix_flock_at(&lock_path).expect("first flock must succeed");
        assert!(
            try_acquire_unix_flock_at(&lock_path).is_none(),
            "second concurrent flock on same inode must fail immediately with LOCK_NB"
        );
        drop(lock_a);
        let _lock_b =
            try_acquire_unix_flock_at(&lock_path).expect("flock must succeed after drop");

        let mut sleeper = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("sleep child should spawn");
        terminate_supervised_child(&mut sleeper);
        assert!(
            sleeper.try_wait().unwrap().is_some(),
            "terminate_supervised_child must reap supervised Unix child cleanly via SIGTERM"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn synthesizes_four_distinct_32bpp_argb_state_icons() {
        let online = win_tray::synthesize_tray_icon_bgra32(TrayVisualState::Online);
        let yielded = win_tray::synthesize_tray_icon_bgra32(TrayVisualState::Yielded);
        let alert = win_tray::synthesize_tray_icon_bgra32(TrayVisualState::Alert);
        let offline = win_tray::synthesize_tray_icon_bgra32(TrayVisualState::Offline);

        assert_ne!(online, yielded);
        assert_ne!(online, alert);
        assert_ne!(online, offline);
        assert_ne!(yielded, alert);
        assert_ne!(alert, offline);

        // Inspect badge center pixel (24, 24) in BGRA order:
        let badge_off = (24 * win_tray::TRAY_ICON_DIM + 24) * 4;
        assert_eq!(online[badge_off + 3], 255);
        // Emerald: G > R
        assert!(online[badge_off + 1] > online[badge_off + 2]);
        // Amber: R > B and G > B
        assert!(yielded[badge_off + 2] > yielded[badge_off]);
        assert!(yielded[badge_off + 1] > yielded[badge_off]);
        // Alert Orange-Red: R > G > B
        assert!(alert[badge_off + 2] > alert[badge_off + 1]);

        let mask = win_tray::build_icon_and_mask_32(&online);
        assert_eq!(mask.len(), 128);

        #[cfg(target_os = "windows")]
        {
            let h_on = win_tray::win_tray_inner::cached_state_hicon(TrayVisualState::Online);
            let h_yi = win_tray::win_tray_inner::cached_state_hicon(TrayVisualState::Yielded);
            let h_al = win_tray::win_tray_inner::cached_state_hicon(TrayVisualState::Alert);
            let h_of = win_tray::win_tray_inner::cached_state_hicon(TrayVisualState::Offline);
            assert!(!h_on.is_null());
            assert!(!h_yi.is_null());
            assert!(!h_al.is_null());
            assert!(!h_of.is_null());
            assert_ne!(h_on, h_yi);
            assert_ne!(h_on, h_al);
            assert_ne!(h_on, h_of);
        }
    }
}
