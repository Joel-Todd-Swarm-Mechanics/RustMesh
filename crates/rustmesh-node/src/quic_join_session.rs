//! Signed join-ticket reconnect loop, Happy-Eyeballs route racing, and 5s QUIC heartbeat session.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rustmesh_core::{EnrolledMeshNode, InterconnectTier};
use rustmesh_net::{
    is_wan_or_tailscale_addr, now_epoch_s, MeshJoinTicket, MeshNodeIdentity, MeshQuicPeerClient,
    MeshStreamReply, ReversePeerListener,
};

use crate::engine_cli::{parse_flag_str, parse_flag_u16, parse_flag_u8};
use crate::hardening::{
    apply_nvidia_transient_power_stability_cap, keep_system_awake_tick, start_os_keep_awake_guard,
};
use crate::local_engines::{
    node_data_dir, probe_local_llama_active_slots, probe_local_openai_models,
    resolve_active_openai_port, resolve_llama_server_binary, resolve_rpc_server_binary,
    LocalServeChildGuard, RpcChildGuard,
};
use crate::probe::{
    describe_link_diagnostic, detect_egress_nic_link_mbps, probe_fast_gpu_telemetry,
    probe_local_hardware,
};
use crate::quic_ctrl_handlers::handle_peer_ctrl_message;
use crate::read_tickets_from_file;

/// Installs one persistent process-wide `SIGINT + SIGTERM` listener backed by a latched `watch`
/// channel so `tokio::select!` loops NEVER drop/re-register Unix signal handlers between ticks
/// and `RpcChildGuard` / `LocalServeChildGuard` always terminate child `rpc-server`/`llama-server`
/// process groups cleanly with zero leaked GPU/UMA orphans.
fn shutdown_signal_rx() -> tokio::sync::watch::Receiver<bool> {
    static SHUTDOWN_RX: std::sync::OnceLock<tokio::sync::watch::Receiver<bool>> =
        std::sync::OnceLock::new();
    SHUTDOWN_RX
        .get_or_init(|| {
            let (tx, rx) = tokio::sync::watch::channel(false);
            tokio::spawn(async move {
                #[cfg(unix)]
                {
                    match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                        Ok(mut sigterm) => {
                            tokio::select! {
                                _ = tokio::signal::ctrl_c() => {}
                                _ = sigterm.recv() => {}
                            }
                        }
                        Err(_) => {
                            let _ = tokio::signal::ctrl_c().await;
                        }
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = tokio::signal::ctrl_c().await;
                }
                let _ = tx.send(true);
            });
            rx
        })
        .clone()
}

async fn wait_for_shutdown_signal() {
    let mut rx = shutdown_signal_rx();
    if *rx.borrow() {
        return;
    }
    let _ = rx.wait_for(|&signaled| signaled).await;
}

fn write_private_ticket_file(path: &Path, content: &str) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        f.write_all(content.as_bytes())?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, content)
    }
}

pub(crate) fn validate_autostart_custom_name(raw: &str) -> Result<String, String> {
    if raw.is_empty() || raw.len() > 64 {
        return Err("Custom node name must be 1..=64 ASCII characters.".to_string());
    }
    if raw.starts_with('-') {
        return Err("Custom node name must not start with '-'.".to_string());
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(
            "Custom node name may contain only ASCII letters, digits, '.', '_', and '-'."
                .to_string(),
        );
    }
    Ok(raw.to_string())
}

pub(crate) fn validate_autostart_ticket_path(path: &Path) -> Result<String, String> {
    let s = path
        .to_str()
        .ok_or_else(|| "Autostart path contains invalid non-UTF-8 characters.".to_string())?;
    if s.is_empty() {
        return Err("Autostart path must not be empty.".to_string());
    }
    if s.chars().any(|c| {
        matches!(c, '\r' | '\n' | '\0' | '"' | '$' | '`') || c.is_control()
    }) {
        return Err(
            "Autostart path contains forbidden control, quote, or shell expansion characters."
                .to_string(),
        );
    }
    Ok(s.to_string())
}

#[cfg(any(target_os = "windows", test))]
pub(crate) fn encode_powershell_utf16le_base64(script: &str) -> String {
    const ALPH: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(script.len() * 2);
    for unit in script.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let (chunks, remainder) = bytes.as_chunks::<3>();
    for c in chunks {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(ALPH[((n >> 18) & 0x3f) as usize] as char);
        out.push(ALPH[((n >> 12) & 0x3f) as usize] as char);
        out.push(ALPH[((n >> 6) & 0x3f) as usize] as char);
        out.push(ALPH[(n & 0x3f) as usize] as char);
    }
    match remainder {
        [b0] => {
            let n = u32::from(*b0) << 16;
            out.push(ALPH[((n >> 18) & 0x3f) as usize] as char);
            out.push(ALPH[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [b0, b1] => {
            let n = (u32::from(*b0) << 16) | (u32::from(*b1) << 8);
            out.push(ALPH[((n >> 18) & 0x3f) as usize] as char);
            out.push(ALPH[((n >> 12) & 0x3f) as usize] as char);
            out.push(ALPH[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

pub(crate) async fn run_join_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
            let _shutdown_armed = shutdown_signal_rx();
            let _ = rustmesh_hw::promote_service_runtime_priority();
            let mut auto_reconnect = args.iter().any(|a| a == "--reconnect");
            let mut ticket_file_path = parse_flag_str(args, "--ticket-file");
            let pair_code_opt = parse_flag_str(args, "--code");
            let mut redeemed_defaults: Option<(u8, bool, bool, bool)> = None;
            let data_dir = node_data_dir();
            std::fs::create_dir_all(&data_dir)?;

            let mut tickets: Vec<MeshJoinTicket> = if let Some(ref raw_code) = pair_code_opt {
                let hub_opt = parse_flag_str(args, "--hub");
                let pin_opt = parse_flag_str(args, "--pin");
                let (hub_addr, cert_pin): (std::net::SocketAddr, String) =
                    match (hub_opt, pin_opt) {
                        (Some(h), Some(p)) => {
                            let sa: std::net::SocketAddr = h
                                .parse()
                                .map_err(|e| format!("Invalid --hub SocketAddr '{h}': {e}"))?;
                            (sa, p)
                        }
                        (h_partial, p_partial) => {
                            println!(
                                "[rustmesh-node] Auto-discovering Hub via LAN beacon for pair code {}...",
                                raw_code
                            );
                            let beacons =
                                rustmesh_net::listen_for_lan_beacons(Duration::from_millis(2200))
                                    .await;
                            let (sender_sa, beacon) = beacons.first().ok_or_else(|| {
                                "No Hub LAN beacon detected; pass --hub <ip:11436> --pin <16-hex> explicitly."
                                    .to_string()
                            })?;
                            let sa: std::net::SocketAddr = match h_partial {
                                Some(h) => h
                                    .parse()
                                    .map_err(|e| format!("Invalid --hub SocketAddr '{h}': {e}"))?,
                                None => std::net::SocketAddr::new(sender_sa.ip(), beacon.hub_quic_port),
                            };
                            let pin = p_partial.unwrap_or_else(|| beacon.hub_cert_sha256_hex.clone());
                            (sa, pin)
                        }
                    };
                let redeemed = MeshQuicPeerClient::redeem_pair_code_over_quic(
                    hub_addr,
                    &cert_pin,
                    raw_code,
                    Duration::from_secs(8),
                )
                .await?;
                let saved_path = data_dir.join("join-ticket.txt");
                write_private_ticket_file(&saved_path, &redeemed.ticket_file)?;
                println!(
                    "[rustmesh-node] Redeemed 6-digit pair code over cert-pinned TLS 1.3 QUIC ({} signed routes saved to '{}').",
                    redeemed.all_tickets.len(),
                    saved_path.display()
                );
                ticket_file_path = Some(saved_path.display().to_string());
                auto_reconnect = true;
                redeemed_defaults = Some((
                    redeemed.max_vram_pct,
                    redeemed.start_rpc,
                    redeemed.auto_openai,
                    redeemed.install_autostart,
                ));
                redeemed.all_tickets
            } else {
                loop {
                    let load_res: Result<Vec<MeshJoinTicket>, String> = (|| {
                        let ticket_strings: Vec<String> = if let Some(ref tf) = ticket_file_path {
                            read_tickets_from_file(Path::new(tf))?
                        } else if let Some(pos_tkt) =
                            args.iter().skip(1).find(|a| a.starts_with("rustmesh1:"))
                        {
                            vec![pos_tkt.clone()]
                        } else {
                            return Err(
                                "Provide a 'rustmesh1:...' ticket, '--ticket-file <path>', or '--code <6-digits> --hub <ip:11436> --pin <hex>'."
                                    .into(),
                            );
                        };
                        let now_s = now_epoch_s();
                        let mut parsed = Vec::new();
                        let mut last_err = String::new();
                        for ts in &ticket_strings {
                            match MeshJoinTicket::decode_and_verify(ts, now_s) {
                                Ok(t) => parsed.push(t),
                                Err(e) => last_err = e,
                            }
                        }
                        if parsed.is_empty() {
                            Err(format!("All tickets failed verification: {last_err}"))
                        } else {
                            Ok(parsed)
                        }
                    })();
                    match load_res {
                        Ok(valid) => break valid,
                        Err(e) if auto_reconnect && ticket_file_path.is_some() => {
                            eprintln!(
                                "[rustmesh-node] Waiting for valid ticket file ({e}); retrying in 3s..."
                            );
                            tokio::select! {
                                _ = wait_for_shutdown_signal() => return Ok(()),
                                _ = tokio::time::sleep(Duration::from_secs(3)) => {}
                            }
                        }
                        Err(e) => return Err(e.into()),
                    }
                }
            };

            let (auto_gpu, auto_vram) = rustmesh_hw::detect_best_local_accelerator();
            let auto_pack = rustmesh_hw::synthesize_accelerator_tuning(
                &auto_gpu,
                auto_vram,
                std::env::consts::OS,
            );
            let cap = parse_flag_u8(args, "--max-vram-pct")
                .or_else(|| parse_flag_u8(args, "--vram-cap-pct"))
                .or_else(|| redeemed_defaults.map(|d| d.0))
                .unwrap_or(auto_pack.max_safe_vram_pct);
            let rpc_port = parse_flag_u16(args, "--rpc-port");
            let explicit_openai_port = parse_flag_u16(args, "--openai-port");
            let auto_openai = args.iter().any(|a| a == "--auto-openai" || a == "--start-openai")
                || redeemed_defaults.is_some_and(|d| d.2);
            let start_rpc = args.iter().any(|a| a == "--start-rpc")
                || redeemed_defaults.is_some_and(|d| d.1);
            let install_autostart = args.iter().any(|a| a == "--install-autostart")
                || redeemed_defaults.is_some_and(|d| d.3);
            let force_foreground = args.iter().any(|a| a == "--foreground");
            let custom_name = parse_flag_str(args, "--name");

            if install_autostart {
                let persisted_ticket = if let Some(ref tf) = ticket_file_path {
                    std::path::PathBuf::from(tf)
                } else {
                    let saved = data_dir.join("join-ticket.txt");
                    let body: String = tickets
                        .iter()
                        .filter_map(|t| t.encode().ok())
                        .collect::<Vec<_>>()
                        .join("\n");
                    write_private_ticket_file(&saved, &format!("{body}\n"))?;
                    ticket_file_path = Some(saved.display().to_string());
                    saved
                };
                match register_node_boot_autostart(
                    &data_dir,
                    &persisted_ticket,
                    cap,
                    rpc_port,
                    start_rpc,
                    auto_openai,
                    custom_name.as_deref(),
                ) {
                    Ok(outcome) => {
                        println!(
                            "[rustmesh-node] Boot auto-start & watchdog enabled: {}",
                            outcome.summary
                        );
                        if outcome.handed_off_to_launchd && !force_foreground {
                            println!("Handed off cleanly to launchd supervisor com.rustmesh.node");
                            return Ok(());
                        }
                    }
                    Err(e) => {
                        eprintln!("[rustmesh-node] WARNING: boot auto-start registration skipped: {e}")
                    }
                }
            }

            let cache_dir = data_dir.join("rpc-cache");
            let identity = MeshNodeIdentity::load_or_create(&data_dir.join("node_identity.key"))?;
            let node_id = custom_name.unwrap_or_else(|| identity.node_id.clone());

            let mut active_rpc_port = if start_rpc {
                Some(rpc_port.unwrap_or(50052))
            } else {
                rpc_port
            };
            let active_openai_port =
                resolve_active_openai_port(explicit_openai_port, auto_openai).await;
            let mut rpc_guard = RpcChildGuard::new(None);
            let local_serve = Arc::new(tokio::sync::Mutex::new(LocalServeChildGuard::new(18080)));
            if let Some(p) = active_rpc_port {
                if start_rpc {
                    match rpc_guard.ensure_running(p, &cache_dir) {
                        Ok(_) => {
                            println!(
                                "[rustmesh-node] Started & verified localhost-only rpc-server on 127.0.0.1:{p} (local cache: {})",
                                cache_dir.display()
                            );
                        }
                        Err(e) => {
                            eprintln!(
                                "[rustmesh-node] WARNING: loopback rpc-server unavailable ({e}); continuing in OpenAI/telemetry peer mode."
                            );
                            if resolve_rpc_server_binary().is_none() {
                                active_rpc_port = None;
                            }
                        }
                    }
                }
            }

            let hw_init = probe_local_hardware(cap);
            println!(
                "[rustmesh-node] Hardware: {} ({} MiB usable, {:.1} GB/s, {}C/{}W) | OpenAI tunnel port: {:?} | Candidate hub routes: {} | Network: {}",
                hw_init.gpu_model,
                hw_init.usable_vram_mib,
                hw_init.mem_bandwidth_gbps,
                hw_init.gpu_temp_c,
                hw_init.gpu_power_w,
                active_openai_port,
                tickets.len(),
                describe_link_diagnostic(hw_init.detected_link_mbps)
            );

            let mut backoff_secs = 1u64;
            let mut consecutive_failures = 0u32;
            let mut discovered_hub_addrs: Vec<std::net::SocketAddr> = Vec::new();
            loop {
                // Hot-reload --ticket-file on every reconnect attempt so refreshed Hub tickets
                // pushed via OOB recovery or USB take effect immediately with zero restarts.
                if let Some(ref tf) = ticket_file_path {
                    if let Ok(raw_list) = read_tickets_from_file(Path::new(tf)) {
                        let now_reload = now_epoch_s();
                        let refreshed: Vec<MeshJoinTicket> = raw_list
                            .iter()
                            .filter_map(|ts| MeshJoinTicket::decode_and_verify(ts, now_reload).ok())
                            .collect();
                        if !refreshed.is_empty() {
                            tickets = refreshed;
                        }
                    }
                }
                // After 2+ consecutive connect failures (e.g. Hub router DHCP IP changed), listen
                // briefly for cryptographically-pinned LAN beacons matching exact hub_node_id +
                // TLS cert SHA-256 so nodes self-heal across DHCP changes automatically.
                if consecutive_failures >= 2 {
                    let beacons =
                        rustmesh_net::listen_for_lan_beacons(Duration::from_millis(1200)).await;
                    let matched = filter_verified_beacon_hub_addrs(&tickets, &beacons);
                    if !matched.is_empty() {
                        println!(
                            "[rustmesh-node] Auto-discovered verified Hub route(s) via LAN beacon: {:?}",
                            matched
                        );
                        discovered_hub_addrs = matched;
                    }
                }
                if start_rpc {
                    if let Some(p) = active_rpc_port {
                        if let Err(e) = rpc_guard.ensure_running(p, &cache_dir) {
                            eprintln!("[rustmesh-node] rpc-server health warning: {e}");
                        }
                    }
                }
                println!(
                    "[rustmesh-node] Happy-Eyeballs racing {} ticket route(s) (+{} verified beacon route(s))...",
                    tickets.len(),
                    discovered_hub_addrs.len()
                );
                let session_started = std::time::Instant::now();
                match run_connected_session(
                    &tickets,
                    &discovered_hub_addrs,
                    &node_id,
                    cap,
                    active_rpc_port,
                    active_openai_port,
                    start_rpc,
                    &mut rpc_guard,
                    &local_serve,
                    &cache_dir,
                )
                .await
                {
                    Ok(SessionExit::CtrlC) | Ok(SessionExit::OtaRespawn(_)) => {
                        println!("[rustmesh-node] Clean shutdown complete.");
                        break;
                    }
                    Ok(SessionExit::Disconnected(reason)) | Err(reason) => {
                        eprintln!("[rustmesh-node] Session ended: {reason}");
                        #[cfg(target_os = "macos")]
                        if is_running_under_supervisor()
                            && consecutive_failures >= 1
                            && reason.contains("Timed out connecting")
                        {
                            eprintln!(
                                "[rustmesh-node] HINT (macOS Local Network Privacy / Apple TN3179): macOS 15+ silently blocks LAN UDP from non-root LaunchAgents. Run `sudo rustmesh-node join --ticket-file ... --install-autostart` (installs TN3179-exempt /Library/LaunchDaemons/com.rustmesh.node.plist) or allow rustmesh-node in System Settings -> Privacy & Security -> Local Network."
                            );
                        }
                        if !auto_reconnect {
                            return Err(reason.into());
                        }
                        if session_started.elapsed() >= Duration::from_secs(30) {
                            backoff_secs = 1;
                            consecutive_failures = 0;
                        } else {
                            consecutive_failures = consecutive_failures.saturating_add(1);
                        }
                        let wait_s = backoff_secs;
                        backoff_secs = (backoff_secs * 2).min(8);
                        // Spread peer reconnects with per-node jitter (100-750ms) so a fleet
                        // recovering after a Hub restart never thundering-herds the QUIC listener.
                        let jitter_seed = node_id
                            .bytes()
                            .fold(0u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64))
                            .wrapping_add(consecutive_failures as u64 * 137);
                        let jitter_ms = 100 + (jitter_seed % 650);
                        let wait_dur = Duration::from_secs(wait_s) + Duration::from_millis(jitter_ms);
                        println!(
                            "[rustmesh-node] Re-racing all hub routes in {:.2}s (Ctrl-C to exit)...",
                            wait_dur.as_secs_f64()
                        );
                        tokio::select! {
                            _ = wait_for_shutdown_signal() => {
                                println!("[rustmesh-node] Clean shutdown complete.");
                                break;
                            }
                            _ = tokio::time::sleep(wait_dur) => {}
                        }
                    }
                }
            }
    Ok(())
}

/// Runs a persistent TLS 1.3 QUIC reverse-dial listener on a public/cloud compute peer so a
/// NATted local Hub can dial outbound and authenticate strictly via Ed25519 `HubReverseHello`.
pub(crate) async fn run_listen_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let _shutdown_armed = shutdown_signal_rx();
    let _ = rustmesh_hw::promote_service_runtime_priority();
    let data_dir = node_data_dir();
    std::fs::create_dir_all(&data_dir)?;
    let identity = MeshNodeIdentity::load_or_create(&data_dir.join("node_identity.key"))?;
    let node_id = parse_flag_str(args, "--node-id")
        .or_else(|| parse_flag_str(args, "--name"))
        .unwrap_or_else(|| identity.node_id.clone());

    if args.iter().any(|a| a == "--print-cert-pin") {
        let pin = ReversePeerListener::ensure_persistent_cert_pin(&node_id, &data_dir)?;
        println!("RUSTMESH_REVERSE_CERT_PIN={pin}");
        let _ = std::io::stdout().flush();
        return Ok(());
    }

    let allowed_hub_pubkey = parse_flag_str(args, "--allow-hub-pubkey")
        .ok_or("Missing required --allow-hub-pubkey <64-hex> flag (copy hub_pubkey_hex from your Hub).")?
        .trim()
        .to_ascii_lowercase();
    if allowed_hub_pubkey.len() != 64 || hex::decode(&allowed_hub_pubkey).is_err() {
        return Err(
            "Invalid --allow-hub-pubkey: expected a 64-character hex Ed25519 public key.".into(),
        );
    }

    let bind_raw = parse_flag_str(args, "--bind").unwrap_or_else(|| "0.0.0.0:11437".to_string());
    let bind_addr: std::net::SocketAddr = bind_raw
        .parse()
        .map_err(|e| format!("Invalid --bind SocketAddr '{bind_raw}': {e}"))?;

    let (auto_gpu, auto_vram) = rustmesh_hw::detect_best_local_accelerator();
    let auto_pack = rustmesh_hw::synthesize_accelerator_tuning(
        &auto_gpu,
        auto_vram,
        std::env::consts::OS,
    );
    let cap = parse_flag_u8(args, "--max-vram-pct")
        .or_else(|| parse_flag_u8(args, "--vram-cap-pct"))
        .unwrap_or(auto_pack.max_safe_vram_pct);
    let rpc_port = parse_flag_u16(args, "--rpc-port");
    let explicit_openai_port = parse_flag_u16(args, "--openai-port");
    let auto_openai = args.iter().any(|a| a == "--auto-openai" || a == "--start-openai");
    let start_rpc = args.iter().any(|a| a == "--start-rpc");

    let cache_dir = data_dir.join("rpc-cache");
    let mut active_rpc_port = if start_rpc {
        Some(rpc_port.unwrap_or(50052))
    } else {
        rpc_port
    };
    let active_openai_port = resolve_active_openai_port(explicit_openai_port, auto_openai).await;
    let mut rpc_guard = RpcChildGuard::new(None);
    let local_serve = Arc::new(tokio::sync::Mutex::new(LocalServeChildGuard::new(18080)));
    if let Some(p) = active_rpc_port {
        if start_rpc {
            match rpc_guard.ensure_running(p, &cache_dir) {
                Ok(_) => {
                    println!(
                        "[rustmesh-node] Started & verified localhost-only rpc-server on 127.0.0.1:{p} (local cache: {})",
                        cache_dir.display()
                    );
                }
                Err(e) => {
                    eprintln!(
                        "[rustmesh-node] WARNING: loopback rpc-server unavailable ({e}); continuing in OpenAI/telemetry peer mode."
                    );
                    if resolve_rpc_server_binary().is_none() {
                        active_rpc_port = None;
                    }
                }
            }
        }
    }

    let limit_quic_reordering = args.iter().any(|arg| arg == "--limit-quic-reordering");
    let mut listener_opt = Some(ReversePeerListener::bind_persistent(
        bind_addr, &node_id, &data_dir,
    )?);
    if limit_quic_reordering {
        if let Some(ref listener) = listener_opt {
            listener.use_bounded_receive_window()?;
        }
        eprintln!("[rustmesh-node] Starting with a 1 MiB QUIC stream receive window.");
    }
    let hw_init = probe_local_hardware(cap);
    if let Some(ref listener) = listener_opt {
        println!("CERT_SHA256_PIN={}", listener.cert_sha256_hex);
        println!("RUSTMESH_REVERSE_CERT_PIN={}", listener.cert_sha256_hex);
        println!("LISTEN_ADDR={}", listener.local_addr);
    }
    println!(
        "[rustmesh-node] Reverse-dial QUIC listener ready | node_id={} | allow_hub={}... | Hardware: {} ({} MiB usable, {:.1} GB/s, {}C/{}W)",
        node_id,
        &allowed_hub_pubkey[..16],
        hw_init.gpu_model,
        hw_init.usable_vram_mib,
        hw_init.mem_bandwidth_gbps,
        hw_init.gpu_temp_c,
        hw_init.gpu_power_w,
    );
    let _ = std::io::stdout().flush();

    loop {
        if start_rpc {
            if let Some(p) = active_rpc_port {
                if let Err(e) = rpc_guard.ensure_running(p, &cache_dir) {
                    eprintln!("[rustmesh-node] rpc-server health warning: {e}");
                }
            }
        }
        let accept_opt = {
            let Some(listener) = listener_opt.as_ref() else {
                break;
            };
            tokio::select! {
                _ = wait_for_shutdown_signal() => None,
                res = listener.accept_verified_hub(&allowed_hub_pubkey) => Some(res),
            }
        };
        let Some(accept_res) = accept_opt else {
            let _ = local_serve.lock().await.stop();
            if let Some(l) = listener_opt.take() {
                l.close();
            }
            println!("[rustmesh-node] Clean shutdown complete.");
            break;
        };
        match accept_res {
            Ok((client, verified_ticket, hub_remote)) => {
                println!(
                    "[rustmesh-node] Verified outbound Hub '{}' from {} (cluster={}); entering live session...",
                    verified_ticket.payload.hub_node_id,
                    hub_remote,
                    verified_ticket.payload.cluster_id
                );
                let route_label = hub_remote.to_string();
                let session = client.connection.clone();
                let session_res = {
                    let listener_ref = listener_opt.as_ref();
                    run_established_session(
                        client,
                        &route_label,
                        &node_id,
                        cap,
                        active_rpc_port,
                        active_openai_port,
                        start_rpc,
                        &mut rpc_guard,
                        &local_serve,
                        &cache_dir,
                        listener_ref,
                    )
                    .await
                };
                match session_res {
                    Ok(SessionExit::CtrlC) => {
                        if let Some(l) = listener_opt.take() {
                            l.close();
                        }
                        println!("[rustmesh-node] Clean shutdown complete.");
                        break;
                    }
                    Ok(SessionExit::OtaRespawn(plan)) => {
                        drop(session);
                        let cli_args: Vec<String> = std::env::args().skip(1).collect();
                        match execute_reverse_listener_ota_respawn(
                            &mut listener_opt,
                            bind_addr,
                            &plan,
                            |exe| async move {
                                crate::quic_shard_and_ota::spawn_and_verify_ota_child(
                                    &exe,
                                    &cli_args,
                                    Duration::from_millis(800),
                                )
                                .await
                            },
                        )
                        .await
                        {
                            Ok(()) => {
                                println!(
                                    "[rustmesh-node] OTA respawn verified healthy on released listener {bind_addr}; exiting old process."
                                );
                                break;
                            }
                            Err(err_msg) => {
                                eprintln!(
                                    "[rustmesh-node] {err_msg} Re-binding reverse listener on {bind_addr}."
                                );
                                if let Some(p) = active_rpc_port {
                                    let _ = rpc_guard.ensure_running(p, &cache_dir);
                                }
                                let mut rebound = None;
                                for attempt in 0..5u8 {
                                    match ReversePeerListener::bind_persistent(
                                        bind_addr, &node_id, &data_dir,
                                    ) {
                                        Ok(l) => {
                                            rebound = Some(l);
                                            break;
                                        }
                                        Err(e) if attempt == 4 => {
                                            return Err(format!(
                                                "OTA rollback completed but failed re-binding reverse listener on {bind_addr}: {e}"
                                            )
                                            .into());
                                        }
                                        Err(_) => {
                                            tokio::time::sleep(Duration::from_millis(200)).await
                                        }
                                    }
                                }
                                if let Some(l) = rebound {
                                    if limit_quic_reordering {
                                        l.use_bounded_receive_window()?;
                                    }
                                    listener_opt = Some(l);
                                }
                            }
                        }
                    }
                    Ok(SessionExit::Disconnected(reason)) | Err(reason) => {
                        if let Some(listener) = listener_opt.as_ref() {
                            match listener.adapt_after_disconnect(&session) {
                                Ok(true) => eprintln!(
                                    "[rustmesh-node] QUIC receive gaps exceeded the stream limit. Using a 1 MiB stream window on reconnect."
                                ),
                                Err(error) => {
                                    eprintln!("[rustmesh-node] QUIC window adjustment failed: {error}")
                                }
                                Ok(false) => {}
                            }
                            eprintln!(
                                "[rustmesh-node] Hub session ended ({reason}); listening for Hub reconnect on {}...",
                                listener.local_addr
                            );
                        }
                    }
                }
            }
            Err(err) => {
                eprintln!("[rustmesh-node] Rejected/failed incoming Hub dial: {err}");
            }
        }
    }
    Ok(())
}

pub(crate) struct OtaRespawnPlan {
    pub new_exe_path: PathBuf,
    pub active_backup: Option<PathBuf>,
    pub version: String,
    pub blake3_hex: String,
    pub message: String,
    pub rep_tx: Option<tokio::sync::oneshot::Sender<MeshStreamReply>>,
}

pub(crate) enum SessionExit {
    CtrlC,
    Disconnected(String),
    OtaRespawn(Box<OtaRespawnPlan>),
}

pub(crate) async fn wait_for_udp_socket_release(
    addr: std::net::SocketAddr,
    timeout: Duration,
) -> bool {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Ok(probe) = std::net::UdpSocket::bind(addr) {
            drop(probe);
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

pub(crate) async fn release_reverse_listener_for_ota(
    listener_opt: &mut Option<ReversePeerListener>,
    fallback_addr: std::net::SocketAddr,
    timeout: Duration,
) -> (std::net::SocketAddr, bool) {
    let bound_addr = listener_opt
        .as_ref()
        .map(|l| l.local_addr)
        .unwrap_or(fallback_addr);
    if let Some(listener) = listener_opt.take() {
        listener.close();
        drop(listener);
    }
    let released = wait_for_udp_socket_release(bound_addr, timeout).await;
    (bound_addr, released)
}

pub(crate) async fn execute_reverse_listener_ota_respawn<F, Fut>(
    listener_opt: &mut Option<ReversePeerListener>,
    fallback_addr: std::net::SocketAddr,
    plan: &OtaRespawnPlan,
    spawn_and_verify: F,
) -> Result<(), String>
where
    F: FnOnce(PathBuf) -> Fut,
    Fut: std::future::Future<Output = Result<(), String>>,
{
    let (bound_addr, released) = release_reverse_listener_for_ota(
        listener_opt,
        fallback_addr,
        Duration::from_millis(1_500),
    )
    .await;
    if !released {
        eprintln!(
            "[rustmesh-node] WARNING: reverse-dial UDP socket {bound_addr} still busy before OTA respawn; attempting handoff anyway."
        );
    }
    match spawn_and_verify(plan.new_exe_path.clone()).await {
        Ok(()) => Ok(()),
        Err(reason) => {
            let rb_note = if let Some(ref b) = plan.active_backup {
                let new_p = plan.new_exe_path.clone();
                let bak_p = b.clone();
                match tokio::task::spawn_blocking(move || {
                    crate::quic_shard_and_ota::restore_exe_backup_blocking(&new_p, &bak_p)
                })
                .await
                {
                    Ok(Ok(())) => "automatically rolled back previous executable".to_string(),
                    Ok(Err(re)) => format!("rollback warning: {re}"),
                    Err(je) => format!("rollback task error: {je}"),
                }
            } else {
                "no backup available to restore".to_string()
            };
            Err(format!(
                "Updated binary {} failed startup after releasing {bound_addr} ({reason}); {rb_note}.",
                plan.new_exe_path.display()
            ))
        }
    }
}

/// Extracts verified Hub QUIC socket addresses from LAN discovery beacons ONLY when the beacon
/// carries a valid Ed25519 signature for `hub_node_id` AND both `hub_node_id` and
/// `hub_cert_sha256_hex` match our signed join ticket verbatim (zero spoofing).
pub(crate) fn filter_verified_beacon_hub_addrs(
    tickets: &[MeshJoinTicket],
    beacons: &[(std::net::SocketAddr, rustmesh_net::LanDiscoveryBeacon)],
) -> Vec<std::net::SocketAddr> {
    let mut out = Vec::new();
    for (src, b) in beacons {
        if !b.verify_signed_identity() {
            continue;
        }
        let matches_pinned = tickets.iter().any(|t| {
            t.payload.hub_node_id == b.hub_node_id
                && t.payload
                    .hub_cert_sha256_hex
                    .eq_ignore_ascii_case(&b.hub_cert_sha256_hex)
        });
        if matches_pinned && b.hub_quic_port > 0 {
            let cand = std::net::SocketAddr::new(src.ip(), b.hub_quic_port);
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn run_connected_session(
    tickets: &[MeshJoinTicket],
    extra_hub_addrs: &[std::net::SocketAddr],
    node_id: &str,
    cap: u8,
    active_rpc_port: Option<u16>,
    active_openai_port: Option<u16>,
    start_rpc: bool,
    rpc_guard: &mut RpcChildGuard,
    local_serve: &Arc<tokio::sync::Mutex<LocalServeChildGuard>>,
    cache_dir: &Path,
) -> Result<SessionExit, String> {
    let (client, winning_route) = MeshQuicPeerClient::connect_fastest_ticket_with_extra_addrs(
        tickets,
        extra_hub_addrs,
        Duration::from_secs(5),
    )
    .await?;
    run_established_session(
        client,
        &winning_route,
        node_id,
        cap,
        active_rpc_port,
        active_openai_port,
        start_rpc,
        rpc_guard,
        local_serve,
        cache_dir,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_established_session(
    client: MeshQuicPeerClient,
    winning_route: &str,
    node_id: &str,
    cap: u8,
    active_rpc_port: Option<u16>,
    active_openai_port: Option<u16>,
    start_rpc: bool,
    rpc_guard: &mut RpcChildGuard,
    local_serve: &Arc<tokio::sync::Mutex<LocalServeChildGuard>>,
    cache_dir: &Path,
    reverse_listener: Option<&ReversePeerListener>,
) -> Result<SessionExit, String> {
    let hw = tokio::task::spawn_blocking(move || probe_local_hardware(cap))
        .await
        .map_err(|e| format!("hardware probe task error: {e}"))?;
    let initial_usable_mib = hw.usable_vram_mib;
    // Preserve warm remote-served model across brief network reconnects (v1.2.0)!
    let (effective_openai_port, existing_alias) = {
        let mut ls = local_serve.lock().await;
        let port = if ls.is_running() {
            Some(ls.port)
        } else {
            active_openai_port
        };
        (port, ls.served_alias.clone())
    };
    let mut warm_models = match effective_openai_port {
        Some(p) => probe_local_openai_models(p).await.unwrap_or_default(),
        None => Vec::new(),
    };
    if let Some(ref alias) = existing_alias {
        if !warm_models.iter().any(|m| m.eq_ignore_ascii_case(alias)) {
            warm_models.push(alias.clone());
        }
    }
    let shared_openai_port = Arc::new(Mutex::new(effective_openai_port));
    let (ctrl_tx, mut ctrl_rx) = tokio::sync::mpsc::unbounded_channel();
    client.spawn_full_peer_responder(
        active_rpc_port,
        Arc::clone(&shared_openai_port),
        Some(ctrl_tx),
    );
    let models_cache_dir = node_data_dir().join("models");

    let rtt_ms = tokio::time::timeout(Duration::from_secs(6), client.measure_rtt_ms())
        .await
        .map_err(|_| "Timed out measuring initial hub RTT".to_string())??;
    let remote_sa = client.connection.remote_address();
    let via_wan_or_tailscale = is_wan_or_tailscale_addr(remote_sa);
    // Never guess link bandwidth from RTT or pretend local datacenter NIC speed applies over WAN/Tailscale.
    let link_gbps = if via_wan_or_tailscale || remote_sa.ip().is_loopback() {
        0.0
    } else {
        tokio::task::spawn_blocking(move || detect_egress_nic_link_mbps(remote_sa))
            .await
            .ok()
            .flatten()
            .map(|mbps| (mbps as f64) / 1_000.0)
            .unwrap_or(0.0)
    };
    let interconnect = InterconnectTier::classify(
        rtt_ms,
        link_gbps,
        !via_wan_or_tailscale && hw.supports_tb5_rdma_jaccl,
        false,
        !via_wan_or_tailscale && hw.os_family == "macos" && hw.supports_tb5_rdma_jaccl,
    );
    let node = EnrolledMeshNode {
        node_id: node_id.to_string(),
        hostname: hw.hostname,
        os_family: hw.os_family,
        arch: hw.arch,
        accelerator_vendor: hw.accelerator_vendor,
        gpu_model: hw.gpu_model,
        total_vram_or_uma_mib: hw.total_vram_or_uma_mib,
        usable_vram_mib: hw.usable_vram_mib,
        mem_bandwidth_gbps: hw.mem_bandwidth_gbps,
        fp16_tflops: hw.fp16_tflops,
        interconnect,
        rtt_ms,
        link_bandwidth_gbps: link_gbps,
        supports_bar1_p2p: hw.supports_bar1_p2p,
        supports_tb5_rdma_jaccl: hw.supports_tb5_rdma_jaccl,
        available_engines: hw.available_engines,
        warm_models,
        encrypted_tunnel_ready: true,
        polite_vram_cap_pct: cap,
        last_seen_epoch_s: now_epoch_s(),
    };

    let init_gpus = if !hw.gpus.is_empty() {
        hw.gpus
    } else {
        let cap_init = cap;
        tokio::task::spawn_blocking(move || rustmesh_hw::sample_all_local_gpus(0, cap_init))
            .await
            .unwrap_or_default()
    };
    let reply = tokio::time::timeout(
        Duration::from_secs(12),
        client.register_node_with_gpus(
            node,
            active_rpc_port,
            effective_openai_port,
            hw.gpu_temp_c,
            hw.gpu_power_w,
            hw.gpu_util_pct,
            hw.pcie_gen_cur,
            hw.pcie_gen_max,
            hw.pcie_width_cur,
            hw.pcie_width_max,
            hw.gpu_power_limit_w,
            hw.gpu_power_max_w,
            init_gpus,
        ),
    )
    .await
    .map_err(|_| "Timed out awaiting hub registration reply".to_string())??;
    match reply {
        MeshStreamReply::Registered {
            hub_node_id,
            assigned_local_rpc_tunnel,
            assigned_local_openai_tunnel,
            ..
        } => {
            let route_tag = if via_wan_or_tailscale {
                "WAN/Tailscale + QUIC TLS 1.3"
            } else {
                "QUIC TLS 1.3"
            };
            println!(
                "[rustmesh-node] ONLINE -> hub '{hub_node_id}' via {winning_route} ({route_tag}, rtt={rtt_ms:.2}ms, link={link_gbps:.2}Gbps, rpc_tunnel={assigned_local_rpc_tunnel:?}, openai_tunnel={assigned_local_openai_tunnel:?})"
            );
        }
        other => {
            client.close();
            return Err(format!("Hub rejected registration: {other:?}"));
        }
    }

    // Prevent Windows/macOS idle sleep while this compute node is actively serving the cluster.
    let _awake_guard = start_os_keep_awake_guard();
    // Run transient-spike GPU power stabilization asynchronously in a background OS thread
    // (never block the Tokio reconnect/heartbeat reactor!).
    static POWER_CAP_INIT: std::sync::Once = std::sync::Once::new();
    POWER_CAP_INIT.call_once(|| {
        std::thread::spawn(|| {
            let _ = apply_nvidia_transient_power_stability_cap(false);
        });
    });
    let _ = rustmesh_core::init_global_flight_recorder(
        crate::local_engines::node_data_dir()
            .join("telemetry")
            .join("node-flight-recorder.jsonl"),
        format!("node:{node_id}"),
    );
    // Real-time 1-second QUIC heartbeat + live in-session loopback rpc-server self-healing watchdog:
    // streams live peer GPU temp/watts/VRAM/util/RTT at 1 Hz over the already-open QUIC link.
    let mut hb = tokio::time::interval(Duration::from_secs(1));
    hb.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    hb.tick().await; // consume immediate first tick
    let mut consecutive_hb_timeouts: u32 = 0;
    let mut hb_tick_count: u64 = 0;
    let mut cached_llama_build: Option<u64> = resolve_llama_server_binary()
        .or_else(resolve_rpc_server_binary)
        .map(|p| rustmesh_core::probe_llama_binary_version(&p))
        .and_then(|v| v.build_number);
    loop {
        tokio::select! {
            _ = wait_for_shutdown_signal() => {
                let _ = local_serve.lock().await.stop();
                rpc_guard.stop();
                client.close();
                return Ok(SessionExit::CtrlC);
            }
            ctrl_msg = ctrl_rx.recv() => {
                let Some((ctrl_hdr, rep_tx)) = ctrl_msg else {
                    client.close();
                    return Ok(SessionExit::Disconnected(
                        "hub QUIC connection closed; re-racing routes immediately".to_string(),
                    ));
                };
                if let Some(exit) = handle_peer_ctrl_message(
                    ctrl_hdr,
                    rep_tx,
                    &client,
                    &models_cache_dir,
                    local_serve,
                    &shared_openai_port,
                    active_openai_port,
                    active_rpc_port,
                    rpc_guard,
                    cache_dir,
                    &mut cached_llama_build,
                )
                .await
                {
                    match exit {
                        SessionExit::OtaRespawn(mut plan) => {
                            if reverse_listener.is_some() {
                                // Reverse-dial (`listen`) mode: flush the Hub reply BEFORE tearing
                                // down the QUIC session, then return `OtaRespawn` so `run_listen_cli`
                                // closes and drops `ReversePeerListener` before spawning the new child.
                                if let Some(tx) = plan.rep_tx.take() {
                                    let _ = tx.send(MeshStreamReply::BinaryUpdateResult {
                                        ok: true,
                                        version: plan.version.clone(),
                                        blake3_hex: plan.blake3_hex.clone(),
                                        restart_scheduled: true,
                                        message: format!(
                                            "{} (releasing reverse-dial listener before respawn)",
                                            plan.message
                                        ),
                                    });
                                }
                                tokio::time::sleep(Duration::from_millis(400)).await;
                                client.close();
                                return Ok(SessionExit::OtaRespawn(plan));
                            }
                            // Unsupervised `join` mode: spawn and verify while QUIC stays open so
                            // immediate startup failure rolls back and reports `ok: false` live.
                            let cli_args: Vec<String> = std::env::args().skip(1).collect();
                            match crate::quic_shard_and_ota::spawn_and_verify_ota_child(
                                &plan.new_exe_path,
                                &cli_args,
                                Duration::from_millis(800),
                            )
                            .await
                            {
                                Ok(()) => {
                                    if let Some(tx) = plan.rep_tx.take() {
                                        let _ = tx.send(MeshStreamReply::BinaryUpdateResult {
                                            ok: true,
                                            version: plan.version,
                                            blake3_hex: plan.blake3_hex,
                                            restart_scheduled: true,
                                            message: plan.message,
                                        });
                                    }
                                    tokio::time::sleep(Duration::from_millis(400)).await;
                                    client.close();
                                    return Ok(SessionExit::CtrlC);
                                }
                                Err(reason) => {
                                    let rb_note = if let Some(ref b) = plan.active_backup {
                                        let new_p = plan.new_exe_path.clone();
                                        let bak_p = b.clone();
                                        match tokio::task::spawn_blocking(move || {
                                            crate::quic_shard_and_ota::restore_exe_backup_blocking(
                                                &new_p, &bak_p,
                                            )
                                        })
                                        .await
                                        {
                                            Ok(Ok(())) => {
                                                "automatically rolled back previous executable"
                                                    .to_string()
                                            }
                                            Ok(Err(re)) => format!("rollback warning: {re}"),
                                            Err(je) => format!("rollback task error: {je}"),
                                        }
                                    } else {
                                        "no backup available to restore".to_string()
                                    };
                                    if let Some(p) = active_rpc_port {
                                        let _ = rpc_guard.ensure_running(p, cache_dir);
                                    }
                                    if let Some(tx) = plan.rep_tx.take() {
                                        let _ = tx.send(MeshStreamReply::BinaryUpdateResult {
                                            ok: false,
                                            version: plan.version,
                                            blake3_hex: plan.blake3_hex,
                                            restart_scheduled: false,
                                            message: format!(
                                                "Updated binary {} failed startup ({reason}); {rb_note} and keeping current session alive.",
                                                plan.new_exe_path.display()
                                            ),
                                        });
                                    }
                                }
                            }
                        }
                        other => return Ok(other),
                    }
                }
            }
            _ = hb.tick() => {
                hb_tick_count = hb_tick_count.saturating_add(1);
                keep_system_awake_tick();
                let mut healthy_rpc_port = active_rpc_port;
                if let Some(p) = active_rpc_port {
                    if !rpc_guard.is_running(p) {
                        if start_rpc {
                            match rpc_guard.ensure_running(p, cache_dir) {
                                Ok(true) => {
                                    println!("[rustmesh-node] Auto-healed loopback rpc-server on 127.0.0.1:{p}!");
                                    rustmesh_core::record_flight_event(
                                        "peer_node",
                                        "rpc_auto_heal",
                                        "warn",
                                        serde_json::json!({ "node_id": node_id, "port": p, "ok": true }),
                                    );
                                    healthy_rpc_port = if rpc_guard.is_running(p) { Some(p) } else { None };
                                }
                                Ok(false) => {
                                    healthy_rpc_port = Some(p);
                                }
                                Err(e) => {
                                    eprintln!("[rustmesh-node] rpc-server auto-heal failed on 127.0.0.1:{p}: {e}");
                                    rustmesh_core::record_flight_event(
                                        "peer_node",
                                        "rpc_auto_heal",
                                        "error",
                                        serde_json::json!({ "node_id": node_id, "port": p, "ok": false, "error": e }),
                                    );
                                    healthy_rpc_port = None;
                                }
                            }
                        } else {
                            healthy_rpc_port = None;
                        }
                    }
                }
                let scan_shards_now = hb_tick_count == 1 || hb_tick_count.is_multiple_of(10);
                let mdir_for_hb = models_cache_dir.clone();
                let ((usable_mib, temp_c, power_w, util_pct), live_shards, live_gpus) = tokio::time::timeout(
                    Duration::from_secs(4),
                    tokio::task::spawn_blocking(move || {
                        let gpus = rustmesh_hw::sample_all_local_gpus(0, cap);
                        let tel = if !gpus.is_empty() {
                            let sum_free: u64 = gpus.iter().map(|g| g.free_vram_mib).sum();
                            let capped_usable = if gpus
                                .iter()
                                .any(|g| g.vendor == "apple" || g.architecture.contains("uma"))
                            {
                                sum_free
                            } else if sum_free > 0 {
                                ((sum_free as f64) * (cap.clamp(25, 95) as f64 / 100.0)).round()
                                    as u64
                            } else {
                                initial_usable_mib
                            };
                            let max_t = gpus.iter().map(|g| g.temperature_c).max().unwrap_or(0);
                            let sum_p: u32 = gpus.iter().map(|g| g.power_draw_w).sum();
                            let avg_u = (gpus
                                .iter()
                                .map(|g| g.utilization_gpu_pct as u64)
                                .sum::<u64>()
                                / (gpus.len() as u64))
                                as u32;
                            (capped_usable, max_t, sum_p, avg_u)
                        } else {
                            probe_fast_gpu_telemetry(cap, initial_usable_mib)
                        };
                        let shards_opt = if scan_shards_now {
                            let mut shards = Vec::new();
                            if let Ok(entries) = std::fs::read_dir(&mdir_for_hb) {
                                for ent in entries.flatten() {
                                    let p = ent.path();
                                    if p.is_file()
                                        && p.extension()
                                            .and_then(|e| e.to_str())
                                            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                                    {
                                        if let Some(nm) = p.file_name().and_then(|n| n.to_str()) {
                                            shards.push(nm.to_string());
                                        }
                                    }
                                }
                            }
                            shards.sort();
                            Some(shards)
                        } else {
                            None
                        };
                        (tel, shards_opt, gpus)
                    }),
                )
                .await
                .ok()
                .and_then(|r| r.ok())
                .unwrap_or(((initial_usable_mib, 0, 0, 0), None, Vec::new()));
                if hb_tick_count.is_multiple_of(30) {
                    rustmesh_core::record_flight_event(
                        "peer_node",
                        "session_sample",
                        if temp_c >= 80 { "warn" } else { "info" },
                        serde_json::json!({
                            "node_id": node_id,
                            "usable_vram_mib": usable_mib,
                            "gpu_temp_c": temp_c,
                            "gpu_power_w": power_w,
                            "gpu_util_pct": util_pct,
                        }),
                    );
                }
                let current_oai_port = *shared_openai_port.lock().unwrap_or_else(|p| p.into_inner());
                let mut fresh_models = match current_oai_port {
                    Some(p) => probe_local_openai_models(p).await.unwrap_or_default(),
                    None => Vec::new(),
                };
                if let Ok(ls) = local_serve.try_lock() {
                    if let Some(ref alias) = ls.served_alias {
                        if !fresh_models.iter().any(|m| m.eq_ignore_ascii_case(alias)) {
                            fresh_models.push(alias.clone());
                        }
                    }
                }
                let active_reqs = match current_oai_port {
                    Some(p) => probe_local_llama_active_slots(p).await,
                    None => 0,
                };
                let hb_res = tokio::time::timeout(
                    Duration::from_secs(10),
                    client.send_heartbeat_with_gpus(
                        node_id,
                        usable_mib,
                        fresh_models,
                        healthy_rpc_port,
                        current_oai_port,
                        temp_c,
                        power_w,
                        util_pct,
                        active_reqs,
                        cached_llama_build,
                        live_shards,
                        live_gpus,
                    ),
                )
                .await;
                match hb_res {
                    Ok(Ok(MeshStreamReply::HeartbeatAck { ok: false, .. })) => {
                        rustmesh_core::record_flight_event(
                            "peer_node",
                            "session_ended",
                            "warn",
                            serde_json::json!({ "node_id": node_id, "reason": "hub_reported_unregistered" }),
                        );
                        client.close();
                        return Ok(SessionExit::Disconnected(
                            "hub reported peer unregistered; re-registering immediately".to_string(),
                        ));
                    }
                    Ok(Ok(reply)) => {
                        consecutive_hb_timeouts = 0;
                        if let Some(listener) = reverse_listener {
                            match listener.observe_receive_delivery(matches!(reply, MeshStreamReply::HeartbeatAck { ok: true, .. })) {
                                Ok(true) => eprintln!("[rustmesh-node] Healthy QUIC delivery restored the normal stream window for later handshakes."),
                                Err(error) => eprintln!("[rustmesh-node] QUIC window recovery failed: {error}"),
                                Ok(false) => {}
                            }
                        }
                    }
                    Ok(Err(e)) => {
                        rustmesh_core::record_flight_event(
                            "peer_node",
                            "session_ended",
                            "warn",
                            serde_json::json!({ "node_id": node_id, "reason": format!("heartbeat_lost:{e}") }),
                        );
                        client.close();
                        return Ok(SessionExit::Disconnected(format!("heartbeat lost: {e}")));
                    }
                    Err(_) => {
                        if let Some(listener) = reverse_listener {
                            let _ = listener.observe_receive_delivery(false);
                        }
                        consecutive_hb_timeouts = consecutive_hb_timeouts.saturating_add(1);
                        if consecutive_hb_timeouts >= 3 {
                            rustmesh_core::record_flight_event(
                                "peer_node",
                                "session_ended",
                                "error",
                                serde_json::json!({ "node_id": node_id, "reason": "heartbeat timed out (3 consecutive >10s misses)" }),
                            );
                            client.close();
                            return Ok(SessionExit::Disconnected(
                                "heartbeat timed out (3 consecutive >10s misses)".to_string(),
                            ));
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AutostartRegistrationOutcome {
    pub summary: String,
    pub handed_off_to_launchd: bool,
}

pub(crate) fn is_supervised_env_values(
    rustmesh_supervised: Option<&str>,
    xpc_service_name: Option<&str>,
) -> bool {
    if rustmesh_supervised.map(str::trim) == Some("1") {
        return true;
    }
    // macOS login/SSH shells set XPC_SERVICE_NAME="0" for non-service terminals, whereas launchd
    // sets XPC_SERVICE_NAME to the active job label (e.g. "com.rustmesh.node").
    if let Some(xpc) = xpc_service_name.map(str::trim) {
        if !xpc.is_empty() && xpc != "0" {
            return true;
        }
    }
    false
}

pub(crate) fn is_running_under_supervisor() -> bool {
    let sup = std::env::var("RUSTMESH_SUPERVISED").ok();
    let xpc = std::env::var_os("XPC_SERVICE_NAME").map(|v| v.to_string_lossy().into_owned());
    is_supervised_env_values(sup.as_deref(), xpc.as_deref())
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn launchctl_print_shows_service_active(exit_ok: bool, stdout: &str) -> bool {
    if !exit_ok {
        return false;
    }
    let low = stdout.to_ascii_lowercase();
    if low.contains("state = running") || low.contains("state = spawn scheduled") {
        return true;
    }
    low.lines().any(|line| {
        line.trim()
            .strip_prefix("pid =")
            .and_then(|rest| rest.trim().parse::<u32>().ok())
            .is_some_and(|pid| pid > 0)
    })
}

pub(crate) fn register_node_boot_autostart(
    data_dir: &Path,
    ticket_path: &Path,
    max_vram_pct: u8,
    rpc_port: Option<u16>,
    start_rpc: bool,
    auto_openai: bool,
    custom_name: Option<&str>,
) -> Result<AutostartRegistrationOutcome, String> {
    if is_running_under_supervisor() {
        return Ok(AutostartRegistrationOutcome {
            summary: "already running under service supervisor (skipped duplicate registration)"
                .to_string(),
            handed_off_to_launchd: false,
        });
    }
    let exe_path = std::env::current_exe()
        .map_err(|e| format!("Failed resolving rustmesh-node binary path: {e}"))?;
    let exe_str = validate_autostart_ticket_path(&exe_path)?;
    let ticket_str = validate_autostart_ticket_path(ticket_path)?;
    let validated_name = match custom_name {
        Some(raw) => Some(validate_autostart_custom_name(raw)?),
        None => None,
    };
    let mut cli_args = format!(
        "join --ticket-file \"{ticket_str}\" --max-vram-pct {max_vram_pct} --reconnect"
    );
    if let Some(p) = rpc_port {
        cli_args.push_str(&format!(" --rpc-port {p}"));
    }
    if start_rpc {
        cli_args.push_str(" --start-rpc");
    }
    if auto_openai {
        cli_args.push_str(" --auto-openai");
    }
    if let Some(ref nm) = validated_name {
        cli_args.push_str(&format!(" --name \"{nm}\""));
    }

    #[cfg(not(target_os = "windows"))]
    let _ = data_dir;
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        // Remove any legacy visible `.cmd` Startup script or old hyphen-less Scheduled Task.
        let _ = std::process::Command::new("schtasks")
            .args(["/Delete", "/TN", "RustMeshNodeAutoStart", "/F"])
            .creation_flags(0x0800_0000)
            .output();
        if let Ok(appdata) = std::env::var("APPDATA") {
            let legacy_startup = std::path::PathBuf::from(appdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs")
                .join("Startup")
                .join("RustMeshNodeAutoStart.cmd");
            let _ = std::fs::remove_file(legacy_startup);
        }

        let log_file = data_dir.join("logs").join("rustmesh-node.log");
        if let Some(parent) = log_file.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let log_str = validate_autostart_ticket_path(&log_file)?;
        let tray_candidate = exe_path
            .parent()
            .map(|p| p.join("rustmesh-tray.exe"))
            .filter(|p| p.is_file());
        let esc_ps = |s: &str| s.replace('\'', "''");
        let (exec_bin, exec_args) = if let Some(ref tray) = tray_candidate {
            (
                validate_autostart_ticket_path(tray)?,
                format!(
                    "--supervise-hidden \"{exe_str}\" --log-file \"{log_str}\" -- {cli_args}"
                ),
            )
        } else {
            let ps_guard = format!(
                "if (-not (Get-Process -Name 'rustmesh-node' -ErrorAction SilentlyContinue)) {{ Start-Process -FilePath '{}' -ArgumentList '{}' -WindowStyle Hidden }}",
                esc_ps(&exe_str),
                esc_ps(&cli_args)
            );
            let encoded_guard = encode_powershell_utf16le_base64(&ps_guard);
            (
                "powershell.exe".to_string(),
                format!(
                    "-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand {encoded_guard}"
                ),
            )
        };
        let ps_reg = format!(
            "$ErrorActionPreference='Stop'; \
             $a = New-ScheduledTaskAction -Execute '{}' -Argument '{}'; \
             $t1 = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME; \
             $t2 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1) -RepetitionDuration (New-TimeSpan -Days 3650); \
             $s = New-ScheduledTaskSettingsSet -Hidden -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable; \
             Register-ScheduledTask -TaskName 'RustMesh-Node-AutoStart' -Action $a -Trigger @($t1, $t2) -Settings $s -Description 'RustMesh 99.9% uptime windowless GPU Node service.' -Force | Out-Null",
            esc_ps(&exec_bin),
            esc_ps(&exec_args)
        );
        let encoded_reg = encode_powershell_utf16le_base64(&ps_reg);
        let out = std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-EncodedCommand", &encoded_reg])
            .creation_flags(0x0800_0000)
            .output();
        if let Ok(o) = out {
            if o.status.success() {
                return Ok(AutostartRegistrationOutcome {
                    summary: format!(
                        "Windows hidden Task Scheduler task 'RustMesh-Node-AutoStart' -> {}",
                        exec_bin
                    ),
                    handed_off_to_launchd: false,
                });
            }
            let err = String::from_utf8_lossy(&o.stderr).trim().to_string();
            return Err(format!(
                "Failed registering hidden task 'RustMesh-Node-AutoStart': {err}"
            ));
        }
        Err("Failed invoking PowerShell to register hidden Task Scheduler autostart.".to_string())
    }

    #[cfg(target_os = "linux")]
    {
        let home = std::env::var("HOME")
            .map_err(|_| "HOME not set for systemd --user unit.".to_string())?;
        let unit_dir = std::path::PathBuf::from(home)
            .join(".config")
            .join("systemd")
            .join("user");
        std::fs::create_dir_all(&unit_dir)
            .map_err(|e| format!("Failed creating '{}': {e}", unit_dir.display()))?;
        let unit_path = unit_dir.join("rustmesh-node.service");
        let unit_body = render_linux_systemd_user_unit(&exe_str, &cli_args);
        std::fs::write(&unit_path, unit_body)
            .map_err(|e| format!("Failed writing '{}': {e}", unit_path.display()))?;
        let _ = std::process::Command::new("systemctl")
            .args(["--user", "daemon-reload"])
            .output();
        let _ = std::process::Command::new("systemctl")
            .args(["--user", "enable", "--now", "rustmesh-node.service"])
            .output();
        if let Ok(user) = std::env::var("USER") {
            let _ = std::process::Command::new("loginctl")
                .args(["enable-linger", &user])
                .output();
        }
        Ok(AutostartRegistrationOutcome {
            summary: format!("systemd user unit '{}'", unit_path.display()),
            handed_off_to_launchd: false,
        })
    }

    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::PermissionsExt;
        #[link(name = "c")]
        extern "C" {
            fn geteuid() -> u32;
        }
        // SAFETY: `geteuid()` takes no arguments and returns the calling process effective UID.
        let uid = unsafe { geteuid() };
        let home = if uid == 0 {
            std::env::var("SUDO_USER")
                .ok()
                .map(|u| u.trim().to_string())
                .filter(|u| !u.is_empty() && u != "root" && !u.contains('/'))
                .map(|u| {
                    std::path::PathBuf::from(std::path::MAIN_SEPARATOR_STR)
                        .join("Users")
                        .join(u)
                })
                .filter(|p| p.is_dir())
                .map(|p| p.display().to_string())
                .or_else(|| {
                    std::env::var("HOME")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                })
                .unwrap_or_else(|| "/var/root".to_string())
        } else {
            std::env::var("HOME")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "HOME not set for macOS launchd plist.".to_string())?
        };

        let (plist_dir, domain_label) = if uid == 0 {
            (
                std::path::PathBuf::from("/Library/LaunchDaemons"),
                "LaunchDaemon",
            )
        } else {
            (
                std::path::PathBuf::from(&home)
                    .join("Library")
                    .join("LaunchAgents"),
                "LaunchAgent",
            )
        };
        std::fs::create_dir_all(&plist_dir)
            .map_err(|e| format!("Failed creating '{}': {e}", plist_dir.display()))?;

        // Clean up legacy io.rustmesh.node.plist if present so unified com.rustmesh.node runs cleanly.
        let legacy_plist = plist_dir.join("io.rustmesh.node.plist");
        if legacy_plist.is_file() {
            let _ = std::process::Command::new("launchctl")
                .args(["unload", &legacy_plist.display().to_string()])
                .output();
            let _ = std::fs::remove_file(&legacy_plist);
        }

        let plist_path = plist_dir.join("com.rustmesh.node.plist");
        let log_file = data_dir.join("logs").join("rustmesh-node.log");
        if let Some(parent) = log_file.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut direct_args: Vec<String> = vec![
            exe_str,
            "join".to_string(),
            "--ticket-file".to_string(),
            ticket_str,
            "--max-vram-pct".to_string(),
            max_vram_pct.to_string(),
        ];
        if let Some(p) = rpc_port {
            direct_args.push("--rpc-port".to_string());
            direct_args.push(p.to_string());
        }
        if start_rpc {
            direct_args.push("--start-rpc".to_string());
        }
        if auto_openai {
            direct_args.push("--auto-openai".to_string());
        }
        if let Some(nm) = validated_name {
            direct_args.push("--name".to_string());
            direct_args.push(nm);
        }
        direct_args.push("--reconnect".to_string());
        let plist_body = render_macos_launchd_plist_direct(
            &direct_args,
            &home,
            &log_file.display().to_string(),
        );
        std::fs::write(&plist_path, plist_body)
            .map_err(|e| format!("Failed writing '{}': {e}", plist_path.display()))?;
        let _ = std::fs::set_permissions(&plist_path, std::fs::Permissions::from_mode(0o644));

        let plist_str = plist_path.display().to_string();
        let print_targets: Vec<String> = if uid == 0 {
            let _ = std::process::Command::new("launchctl")
                .args(["bootout", "system/com.rustmesh.node"])
                .output();
            let _ = std::process::Command::new("launchctl")
                .args(["unload", &plist_str])
                .output();
            let bootstrapped = std::process::Command::new("launchctl")
                .args(["bootstrap", "system", &plist_str])
                .output()
                .is_ok_and(|o| o.status.success());
            if !bootstrapped {
                let _ = std::process::Command::new("launchctl")
                    .args(["load", "-w", &plist_str])
                    .output();
            }
            let _ = std::process::Command::new("launchctl")
                .args(["enable", "system/com.rustmesh.node"])
                .output();
            vec!["system/com.rustmesh.node".to_string()]
        } else {
            let gui_domain = format!("gui/{uid}");
            let user_domain = format!("user/{uid}");
            let gui_svc = format!("gui/{uid}/com.rustmesh.node");
            let user_svc = format!("user/{uid}/com.rustmesh.node");
            let _ = std::process::Command::new("launchctl")
                .args(["bootout", &gui_svc])
                .output();
            let _ = std::process::Command::new("launchctl")
                .args(["bootout", &user_svc])
                .output();
            let _ = std::process::Command::new("launchctl")
                .args(["unload", &plist_str])
                .output();

            // Headless-safe cascade: gui/<uid> -> user/<uid> -> load -w (never crashes when Aqua GUI is absent).
            let gui_ok = std::process::Command::new("launchctl")
                .args(["bootstrap", &gui_domain, &plist_str])
                .output()
                .is_ok_and(|o| o.status.success());
            if !gui_ok {
                let user_ok = std::process::Command::new("launchctl")
                    .args(["bootstrap", &user_domain, &plist_str])
                    .output()
                    .is_ok_and(|o| o.status.success());
                if !user_ok {
                    let _ = std::process::Command::new("launchctl")
                        .args(["load", "-w", &plist_str])
                        .output();
                }
            }
            vec![gui_svc, user_svc]
        };

        let mut verified_active = false;
        for attempt in 0..8 {
            for target in &print_targets {
                if let Ok(out) = std::process::Command::new("launchctl")
                    .args(["print", target])
                    .output()
                {
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    if launchctl_print_shows_service_active(out.status.success(), &stdout) {
                        verified_active = true;
                        break;
                    }
                }
            }
            if verified_active {
                break;
            }
            if attempt + 1 < 8 {
                std::thread::sleep(Duration::from_millis(125));
            }
        }

        Ok(AutostartRegistrationOutcome {
            summary: format!(
                "macOS {domain_label} '{}' (launchd_active={verified_active})",
                plist_path.display()
            ),
            handed_off_to_launchd: verified_active,
        })
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = (data_dir, exe_path, cli_args);
        Err("Boot autostart registration is not implemented for this OS.".to_string())
    }
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn xml_escape_plist_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn build_macos_canonical_launchd_path(home_dir: &str) -> String {
    let clean_home = home_dir.trim_end_matches('/');
    format!(
        "{clean_home}/.local/bin:{clean_home}/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin"
    )
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn render_macos_launchd_plist_direct(
    program_args: &[String],
    home_dir: &str,
    log_path: &str,
) -> String {
    let env_path = build_macos_canonical_launchd_path(home_dir);
    let args_xml: String = program_args
        .iter()
        .map(|a| format!("<string>{}</string>", xml_escape_plist_str(a)))
        .collect();
    let home_esc = xml_escape_plist_str(home_dir);
    let path_esc = xml_escape_plist_str(&env_path);
    let log_esc = xml_escape_plist_str(log_path);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\"><dict>\n  <key>Label</key><string>com.rustmesh.node</string>\n  <key>ProgramArguments</key><array>{args_xml}</array>\n  <key>EnvironmentVariables</key>\n  <dict>\n    <key>HOME</key><string>{home_esc}</string>\n    <key>RUSTMESH_SUPERVISED</key><string>1</string>\n    <key>PATH</key><string>{path_esc}</string>\n  </dict>\n  <key>RunAtLoad</key><true/>\n  <key>KeepAlive</key><true/>\n  <key>ThrottleInterval</key><integer>3</integer>\n  <key>StandardOutPath</key><string>{log_esc}</string>\n  <key>StandardErrorPath</key><string>{log_esc}</string>\n</dict></plist>\n"
    )
}

#[cfg(test)]
pub(crate) fn render_macos_launchd_plist(
    launcher_path: &str,
    home_dir: &str,
    log_path: &str,
) -> String {
    render_macos_launchd_plist_direct(&[launcher_path.to_string()], home_dir, log_path)
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn render_linux_systemd_user_unit(exe_path: &str, cli_args: &str) -> String {
    format!(
        "[Unit]\nDescription=RustMesh Encrypted GPU Mesh Node Agent\nAfter=network-online.target\nStartLimitIntervalSec=0\n\n[Service]\nEnvironment=\"RUSTMESH_SUPERVISED=1\"\nEnvironment=\"PATH=%h/.local/bin:/usr/local/cuda/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin\"\nExecStart=\"{exe_path}\" {cli_args}\nRestart=always\nRestartSec=3\n\n[Install]\nWantedBy=default.target\n"
    )
}

#[cfg(test)]
mod reverse_ota_respawn_tests {
    use super::*;

    #[tokio::test]
    async fn reverse_listener_ota_respawn_releases_udp_socket_before_child_bind() {
        let listener =
            ReversePeerListener::bind("127.0.0.1:0".parse().expect("loopback addr"), "ota-parent")
                .expect("bind reverse listener");
        let bound_addr = listener.local_addr;
        // Confirm exclusive UDP port ownership while listener is active (reproduces EADDRINUSE).
        assert!(std::net::UdpSocket::bind(bound_addr).is_err());

        let mut listener_opt = Some(listener);
        let plan = OtaRespawnPlan {
            new_exe_path: PathBuf::from("rustmesh-node"),
            active_backup: None,
            version: "2.3.0".to_string(),
            blake3_hex: "abcd".to_string(),
            message: "swapped".to_string(),
            rep_tx: None,
        };

        let res = execute_reverse_listener_ota_respawn(
            &mut listener_opt,
            bound_addr,
            &plan,
            |_exe| async move {
                let child_listener = ReversePeerListener::bind(bound_addr, "ota-child")?;
                child_listener.close();
                Ok(())
            },
        )
        .await;
        assert!(res.is_ok(), "child bind after listener release failed: {res:?}");
        assert!(listener_opt.is_none());
    }

    #[tokio::test]
    async fn reverse_listener_ota_respawn_rolls_back_binary_and_allows_rebind_on_child_failure() {
        let tmp = std::env::temp_dir().join(format!("rm_ota_rb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp rollback dir");
        let exe_path = tmp.join("rustmesh-node.bin");
        let backup_path = tmp.join("rustmesh-node.bin.prev");
        std::fs::write(&exe_path, b"broken-new-binary").expect("write new exe");
        std::fs::write(&backup_path, b"good-old-binary").expect("write backup exe");

        let listener =
            ReversePeerListener::bind("127.0.0.1:0".parse().expect("loopback addr"), "ota-parent")
                .expect("bind reverse listener");
        let bound_addr = listener.local_addr;
        let mut listener_opt = Some(listener);
        let plan = OtaRespawnPlan {
            new_exe_path: exe_path.clone(),
            active_backup: Some(backup_path),
            version: "2.3.0".to_string(),
            blake3_hex: "abcd".to_string(),
            message: "swapped".to_string(),
            rep_tx: None,
        };

        let err = execute_reverse_listener_ota_respawn(
            &mut listener_opt,
            bound_addr,
            &plan,
            |_exe| async move {
                // Socket must already be released when spawn runs.
                let probe = std::net::UdpSocket::bind(bound_addr)
                    .map_err(|e| format!("port still locked: {e}"))?;
                drop(probe);
                Err("stopped immediately after respawn (exit code 1)".to_string())
            },
        )
        .await
        .expect_err("failed child must trigger rollback error");

        assert!(err.contains("automatically rolled back previous executable"));
        assert_eq!(std::fs::read(&exe_path).expect("read restored exe"), b"good-old-binary");

        // Listener must be cleanly re-bindable on the same port after rollback.
        let rebound =
            ReversePeerListener::bind(bound_addr, "ota-rebound").expect("rebind after rollback");
        rebound.close();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
