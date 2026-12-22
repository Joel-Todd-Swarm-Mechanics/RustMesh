//! Hub-dispatched P2P QUIC BBR shard sync and Ed25519 + BLAKE3 verified OTA self-update handlers.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use rustmesh_net::{
    compute_file_blake3, expand_multishard_gguf_names, MeshQuicPeerClient, MeshStreamHeader,
    MeshStreamReply,
};
use tokio::sync::oneshot;

use crate::hardening::probe_disk_free_gb;
use crate::local_engines::{LocalServeChildGuard, RpcChildGuard};
use crate::quic_join_session::{OtaRespawnPlan, SessionExit};

static PEER_OTA_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

struct PeerOtaGuard;
impl PeerOtaGuard {
    fn try_acquire() -> Option<Self> {
        PEER_OTA_IN_FLIGHT
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| Self)
    }
}
impl Drop for PeerOtaGuard {
    fn drop(&mut self) {
        PEER_OTA_IN_FLIGHT.store(false, Ordering::SeqCst);
    }
}

pub(crate) fn is_running_under_systemd_or_launchd() -> bool {
    std::env::var("INVOCATION_ID").is_ok()
        || std::env::var("XPC_SERVICE_NAME")
            .ok()
            .is_some_and(|v| !v.is_empty() && v != "0")
}

/// Returns `true` ONLY when supervised by `rustmesh-tray --supervise-hidden` (or the Windows
/// watchdog/tray supervisor), which knows how to swap `<exe>.staged` + `.staged.blake3` on restart.
/// `systemd` and `launchd` do NOT swap `.staged` files and must use direct atomic binary swap.
pub(crate) fn is_running_under_tray_supervisor() -> bool {
    if std::env::var("RUSTMESH_SUPERVISED_BY_TRAY")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return true;
    }
    if is_running_under_systemd_or_launchd() {
        return false;
    }
    cfg!(target_os = "windows")
        && std::env::var("RUSTMESH_SUPERVISED")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

pub(crate) fn is_running_under_supervisor() -> bool {
    is_running_under_tray_supervisor()
        || is_running_under_systemd_or_launchd()
        || std::env::var("RUSTMESH_SUPERVISED")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

#[cfg(target_os = "macos")]
fn prepare_macos_ota_binary(path: &Path) -> Result<(), String> {
    let _ = Command::new("xattr")
        .args(["-dr", "com.apple.quarantine"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let valid_sig = Command::new("codesign")
        .args(["--verify", "--strict"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if valid_sig {
        if let Ok(info) = Command::new("codesign")
            .args(["-dv"])
            .arg(path)
            .stdin(Stdio::null())
            .output()
        {
            let stderr_txt = String::from_utf8_lossy(&info.stderr);
            let has_team = stderr_txt.lines().any(|l| {
                let t = l.trim();
                t.starts_with("TeamIdentifier=") && t != "TeamIdentifier=not set"
            });
            if has_team {
                return Ok(());
            }
        }
    }
    let out = Command::new("codesign")
        .args(["--force", "--sign", "-"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("macOS codesign spawn failed for '{}': {e}", path.display()))?;
    if !out.status.success() {
        return Err(format!(
            "macOS codesign failed ({}) for '{}': {}",
            out.status,
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

fn smoke_check_ota_binary_with_timeout(path: &Path, timeout: Duration) -> Result<(), String> {
    let mut smoke = Command::new(path);
    smoke
        .arg("--help")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        smoke.creation_flags(0x0800_0000);
    }
    let mut child = smoke
        .spawn()
        .map_err(|e| format!("Failed spawning `--help` smoke check on '{}': {e}", path.display()))?;
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => {
                return Err(format!(
                    "Staged binary failed `--help` pre-flight smoke check ({status}); aborted swap."
                ));
            }
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "Staged binary `--help` pre-flight smoke check timed out after {}s; aborted swap.",
                    timeout.as_secs()
                ));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Staged binary `--help` wait error: {e}"));
            }
        }
    }
}

fn write_text_file_atomic(path: &Path, content: &str) -> Result<(), String> {
    let tmp = PathBuf::from(format!("{}.tmp.{}", path.display(), std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    std::fs::write(&tmp, content.as_bytes())
        .map_err(|e| format!("Failed writing '{}': {e}", tmp.display()))?;
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("Failed committing '{}': {e}", path.display())
    })
}

pub(crate) fn restore_exe_backup_blocking(new_exe_path: &Path, backup_path: &Path) -> Result<(), String> {
    let bad_tmp = PathBuf::from(format!(
        "{}.crashed.{}",
        new_exe_path.display(),
        std::process::id()
    ));
    let _ = std::fs::remove_file(&bad_tmp);
    let _ = std::fs::rename(new_exe_path, &bad_tmp).or_else(|_| std::fs::remove_file(new_exe_path));
    for attempt in 0..5 {
        match std::fs::rename(backup_path, new_exe_path) {
            Ok(()) => {
                let _ = std::fs::remove_file(&bad_tmp);
                return Ok(());
            }
            Err(e) if attempt == 4 => {
                return Err(format!("Failed restoring backup '{}': {e}", backup_path.display()));
            }
            Err(_) => std::thread::sleep(Duration::from_millis(80 * (attempt + 1))),
        }
    }
    Err("Failed restoring backup after retries".to_string())
}

pub(crate) async fn spawn_and_verify_ota_child(
    new_exe_path: &Path,
    cli_args: &[String],
    survival_window: Duration,
) -> Result<(), String> {
    let mut respawn = Command::new(new_exe_path);
    respawn
        .args(cli_args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        respawn.creation_flags(0x0800_0000 | 0x0000_0008); // CREATE_NO_WINDOW | DETACHED_PROCESS
    }
    let mut child = respawn
        .spawn()
        .map_err(|spawn_err| format!("spawn failed: {spawn_err}"))?;
    tokio::time::sleep(survival_window).await;
    match child.try_wait() {
        Ok(None) => Ok(()),
        Ok(Some(status)) => Err(format!("stopped immediately after respawn ({status})")),
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(format!("cannot verify startup status: {error}"))
        }
    }
}

fn ota_slots_idle(value: &serde_json::Value) -> Option<bool> {
    value.as_array()?.iter().try_fold(true, |idle, slot| {
        let processing = match (slot.get("is_processing"), slot.get("state")) {
            (Some(flag), Some(state)) => flag.as_bool()? || state.as_u64()? > 0,
            (Some(flag), None) => flag.as_bool()?,
            (None, Some(state)) => state.as_u64()? > 0,
            (None, None) => return None,
        };
        Some(idle && !processing)
    })
}

/// Unknown engine state cannot authorise terminating a running local worker.
/// HTTP/1.0 requests a bounded, unchunked close-delimited status response.
async fn require_ota_local_idle(serve: &mut LocalServeChildGuard) -> Result<(), &'static str> {
    if !serve.is_running() { return Ok(()); }
    let result = tokio::time::timeout(Duration::from_secs(2), async {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let address = std::net::SocketAddr::from(([127, 0, 0, 1], serve.port));
        let mut stream = tokio::net::TcpStream::connect(address).await.ok()?;
        stream.write_all(b"GET /slots HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n").await.ok()?;
        let mut response = Vec::new();
        stream.take(262_145).read_to_end(&mut response).await.ok()?;
        if response.len() > 262_144 { return None; }
        let text = std::str::from_utf8(&response).ok()?;
        let (head, body) = text.split_once("\r\n\r\n")?;
        if head.lines().next()?.split_whitespace().nth(1)? != "200" { return None; }
        for header in head.lines().skip(1) {
            let (name, value) = header.split_once(':')?;
            if name.eq_ignore_ascii_case("transfer-encoding") { return None; }
            if name.eq_ignore_ascii_case("content-length")
                && value.trim().parse::<usize>().ok()? != body.len() { return None; }
        }
        ota_slots_idle(&serde_json::from_str::<serde_json::Value>(body).ok()?)
    }).await;
    match result {
        Ok(Some(true)) => Ok(()),
        Ok(Some(false)) => Err("PEER_INFERENCE_BUSY: update deferred while the local worker serves a request."),
        _ => Err("UPDATE_STATE_UNAVAILABLE: cannot confirm that the local worker is idle; retry after it drains."),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn handle_shard_or_ota_ctrl(
    ctrl_hdr: MeshStreamHeader,
    rep_tx: oneshot::Sender<MeshStreamReply>,
    client: &MeshQuicPeerClient,
    models_cache_dir: &Path,
    local_serve: &Arc<tokio::sync::Mutex<LocalServeChildGuard>>,
    active_rpc_port: Option<u16>,
    rpc_guard: &mut RpcChildGuard,
    _cache_dir: &Path,
) -> Option<SessionExit> {
    match ctrl_hdr {

                    MeshStreamHeader::SyncShardFromHub {
                        model_file_name,
                        min_free_disk_gb,
                    } => {
                        let safe_name = model_file_name.trim().to_string();
                        if safe_name.is_empty()
                            || safe_name.contains("..")
                            || safe_name.contains('/')
                            || safe_name.contains('\\')
                        {
                            let _ = rep_tx.send(MeshStreamReply::ShardSyncResult {
                                ok: false,
                                file_name: safe_name,
                                size_bytes: 0,
                                elapsed_ms: 0,
                                blake3_hex: String::new(),
                                already_cached: false,
                                message: "Invalid model_file_name (basename only).".to_string(),
                            });
                            return None;
                        }
                        let mdir = models_cache_dir.to_path_buf();
                        let sync_client = client.clone();
                        tokio::spawn(async move {
                            let t0 = std::time::Instant::now();
                            let _ = std::fs::create_dir_all(&mdir);
                            let dest = mdir.join(&safe_name);
                            let existed_before = dest.is_file();
                            let free_gb = probe_disk_free_gb(&mdir);
                            if !existed_before && free_gb > 0.0 && free_gb < min_free_disk_gb {
                                let _ = rep_tx.send(MeshStreamReply::ShardSyncResult {
                                    ok: false,
                                    file_name: safe_name,
                                    size_bytes: 0,
                                    elapsed_ms: t0.elapsed().as_millis() as u64,
                                    blake3_hex: String::new(),
                                    already_cached: false,
                                    message: format!(
                                        "Insufficient free disk space ({free_gb:.1} GB free < {min_free_disk_gb:.1} GB guard)."
                                    ),
                                });
                                return;
                            }
                            println!(
                                "[rustmesh-node] P2P QUIC BBR Model Sync: verifying/pulling '{safe_name}' into {}...",
                                dest.display()
                            );
                            // Expand multi-shard GGUF sets and compute cache-hit
                            // and wire throughput strictly from actual newly transferred wire bytes!
                            let shards = expand_multishard_gguf_names(&safe_name);
                            let mut total_size_bytes = 0u64;
                            let mut total_wire_bytes = 0u64;
                            let mut last_blake3 = String::new();
                            let mut pull_err: Option<String> = None;
                            for shard_name in &shards {
                                let shard_dest = mdir.join(shard_name);
                                match sync_client.pull_shard_verified(shard_name, &shard_dest).await {
                                    Ok(d) => {
                                        total_size_bytes = total_size_bytes.saturating_add(d.size_bytes);
                                        total_wire_bytes = total_wire_bytes.saturating_add(d.bytes_transferred);
                                        last_blake3 = d.blake3_hex;
                                    }
                                    Err(e) => {
                                        pull_err = Some(format!("{shard_name}: {e}"));
                                        break;
                                    }
                                }
                            }
                            match pull_err {
                                None => {
                                    let elapsed_ms = t0.elapsed().as_millis() as u64;
                                    let already_cached = total_wire_bytes == 0;
                                    let mb_s = if elapsed_ms > 0 && total_wire_bytes > 0 {
                                        (total_wire_bytes as f64 / (1024.0 * 1024.0))
                                            / (elapsed_ms as f64 / 1000.0)
                                    } else {
                                        0.0
                                    };
                                    let msg = if already_cached {
                                        format!(
                                            "Already cached & BLAKE3-verified ({:.2} GB across {} shard(s), 0 wire bytes).",
                                            total_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                            shards.len()
                                        )
                                    } else {
                                        format!(
                                            "Synced & BLAKE3-verified {:.2} GB ({:.2} GB wire bytes across {} shard(s)) over encrypted QUIC BBR ({:.1} MB/s).",
                                            total_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                            total_wire_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                            shards.len(),
                                            mb_s
                                        )
                                    };
                                    println!("[rustmesh-node] P2P MODEL SYNC OK: '{safe_name}' -> {msg}");
                                    let _ = rep_tx.send(MeshStreamReply::ShardSyncResult {
                                        ok: true,
                                        file_name: safe_name,
                                        size_bytes: total_size_bytes,
                                        elapsed_ms,
                                        blake3_hex: last_blake3,
                                        already_cached,
                                        message: msg,
                                    });
                                }
                                Some(e) => {
                                    let _ = rep_tx.send(MeshStreamReply::ShardSyncResult {
                                        ok: false,
                                        file_name: safe_name,
                                        size_bytes: 0,
                                        elapsed_ms: t0.elapsed().as_millis() as u64,
                                        blake3_hex: String::new(),
                                        already_cached: false,
                                        message: format!("P2P QUIC shard sync failed: {e}"),
                                    });
                                }
                            }
                        });
                    }
                    MeshStreamHeader::ApplyVerifiedBinaryUpdate {
                        manifest,
                        staged_path,
                    } => {
                        let staged = PathBuf::from(&staged_path);
                        let Some(_ota_guard) = PeerOtaGuard::try_acquire() else {
                            let _ = std::fs::remove_file(&staged);
                            let _ = rep_tx.send(MeshStreamReply::BinaryUpdateResult {
                                ok: false,
                                version: manifest.version,
                                blake3_hex: manifest.blake3_hex,
                                restart_scheduled: false,
                                message: "UPDATE_BUSY: Another OTA self-update is already in progress on this peer.".to_string(),
                            });
                            return None;
                        };
                        let mut serving = local_serve.lock().await;
                        if let Err(message) = require_ota_local_idle(&mut serving).await {
                            let _ = std::fs::remove_file(&staged);
                            let _ = rep_tx.send(MeshStreamReply::BinaryUpdateResult {
                                ok: false, version: manifest.version, blake3_hex: manifest.blake3_hex,
                                restart_scheduled: false, message: message.into(),
                            });
                            return None;
                        }

                        enum PeerOtaApplyOutcome {
                            AlreadyRunning { message: String },
                            Swapped {
                                new_exe_path: PathBuf,
                                active_backup: Option<PathBuf>,
                                final_blake3_hex: String,
                                staged_for_tray: bool,
                                message: String,
                            },
                        }

                        let staged_c = staged.clone();
                        let manifest_ver = manifest.version.clone();
                        let manifest_b3 = manifest.blake3_hex.clone();
                        let under_tray_sup = is_running_under_tray_supervisor();
                        let apply_join = tokio::task::spawn_blocking(move || -> Result<PeerOtaApplyOutcome, String> {
                            // Fast-path idempotency: if running binary already has identical bytes, skip swap & restart.
                            if let Ok(cur_exe) = std::env::current_exe() {
                                if let (Ok(cur_bytes), Ok(staged_bytes)) =
                                    (std::fs::read(&cur_exe), std::fs::read(&staged_c))
                                {
                                    if cur_bytes == staged_bytes {
                                        let _ = std::fs::remove_file(&staged_c);
                                        return Ok(PeerOtaApplyOutcome::AlreadyRunning {
                                            message: format!(
                                                "Already running verified v{} (BLAKE3 {}..); no restart needed.",
                                                manifest_ver,
                                                &manifest_b3[..12.min(manifest_b3.len())]
                                            ),
                                        });
                                    }
                                }
                            }
                            // Re-verify BLAKE3 digest BEFORE codesign/swap to eliminate any TOCTOU window.
                            match compute_file_blake3(&staged_c) {
                                Ok(ref d) if d.blake3_hex.eq_ignore_ascii_case(&manifest_b3) => {}
                                Ok(d) => {
                                    let _ = std::fs::remove_file(&staged_c);
                                    return Err(format!(
                                        "Pre-swap BLAKE3 verification failed (got {}); rejected staged binary.",
                                        d.blake3_hex
                                    ));
                                }
                                Err(e) => {
                                    let _ = std::fs::remove_file(&staged_c);
                                    return Err(format!("Pre-swap BLAKE3 read failed: {e}"));
                                }
                            }
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::PermissionsExt;
                                std::fs::set_permissions(&staged_c, std::fs::Permissions::from_mode(0o755))
                                    .map_err(|e| format!("chmod 0755 on staged binary failed: {e}"))?;
                            }
                            #[cfg(target_os = "macos")]
                            {
                                if let Err(e) = prepare_macos_ota_binary(&staged_c) {
                                    let _ = std::fs::remove_file(&staged_c);
                                    return Err(e);
                                }
                            }
                            if let Err(e) = smoke_check_ota_binary_with_timeout(&staged_c, Duration::from_secs(15)) {
                                let _ = std::fs::remove_file(&staged_c);
                                return Err(e);
                            }

                            let cur_exe = std::env::current_exe()
                                .map_err(|e| format!("current_exe failed: {e}"))?;
                            // Clean up any stale backup binaries from earlier updates before renaming
                            if let Some(dir) = cur_exe.parent() {
                                if let Some(base_name) = cur_exe.file_name().and_then(|s| s.to_str()) {
                                    let prefix = format!("{base_name}.old.");
                                    if let Ok(entries) = std::fs::read_dir(dir) {
                                        for ent in entries.flatten() {
                                            if ent.file_name().to_str().is_some_and(|n| n.starts_with(&prefix)) {
                                                let _ = std::fs::remove_file(ent.path());
                                            }
                                        }
                                    }
                                }
                            }
                            let backup = PathBuf::from(format!("{}.prev", cur_exe.display()));
                            let _ = std::fs::remove_file(&backup);
                            let active_backup = if std::fs::rename(&cur_exe, &backup).is_ok() {
                                Some(backup)
                            } else {
                                // Windows can hold a lock on an older `.prev` file; fall back to a unique PID-stamped backup
                                let alt = PathBuf::from(format!("{}.old.{}", cur_exe.display(), std::process::id()));
                                let _ = std::fs::remove_file(&alt);
                                if std::fs::rename(&cur_exe, &alt).is_ok() {
                                    Some(alt)
                                } else {
                                    // ONLY drop `<cur_exe>.staged` + post-codesign `.staged.blake3` when supervised by
                                    // `rustmesh-tray` / Windows watchdog (`systemd` & `launchd` never swap `.staged` files!).
                                    if under_tray_sup {
                                        let sup_staged = PathBuf::from(format!("{}.staged", cur_exe.display()));
                                        let sup_tmp = PathBuf::from(format!(
                                            "{}.staged.tmp.{}",
                                            cur_exe.display(),
                                            std::process::id()
                                        ));
                                        let sup_b3 = PathBuf::from(format!("{}.staged.blake3", cur_exe.display()));
                                        let sup_sha = PathBuf::from(format!("{}.staged.sha256", cur_exe.display()));
                                        let _ = std::fs::remove_file(&sup_tmp);
                                        std::fs::copy(&staged_c, &sup_tmp).map_err(|e| {
                                            format!("rename blocked & supervisor staged copy failed: {e}")
                                        })?;
                                        #[cfg(unix)]
                                        {
                                            use std::os::unix::fs::PermissionsExt;
                                            let _ = std::fs::set_permissions(&sup_tmp, std::fs::Permissions::from_mode(0o755));
                                        }
                                        #[cfg(target_os = "macos")]
                                        {
                                            if let Err(e) = prepare_macos_ota_binary(&sup_tmp) {
                                                let _ = std::fs::remove_file(&sup_tmp);
                                                return Err(e);
                                            }
                                        }
                                        // Compute post-codesign BLAKE3 (and SHA-256) and write sidecars BEFORE
                                        // committing `.staged`, checking all write errors fail-closed!
                                        let post_b3 = compute_file_blake3(&sup_tmp).map_err(|e| {
                                            let _ = std::fs::remove_file(&sup_tmp);
                                            format!("Failed computing post-codesign BLAKE3 for staged binary: {e}")
                                        })?;
                                        let post_sha = rustmesh_core::compute_file_sha256_hex(&sup_tmp).map_err(|e| {
                                            let _ = std::fs::remove_file(&sup_tmp);
                                            format!("Failed computing SHA-256 for staged binary: {e}")
                                        })?;
                                        if let Err(e) = write_text_file_atomic(&sup_b3, &post_b3.blake3_hex) {
                                            let _ = std::fs::remove_file(&sup_tmp);
                                            return Err(e);
                                        }
                                        if let Err(e) = write_text_file_atomic(&sup_sha, &post_sha) {
                                            let _ = std::fs::remove_file(&sup_tmp);
                                            let _ = std::fs::remove_file(&sup_b3);
                                            return Err(e);
                                        }
                                        if sup_staged.exists() {
                                            let _ = std::fs::remove_file(&sup_staged);
                                        }
                                        if let Err(e) = std::fs::rename(&sup_tmp, &sup_staged) {
                                            let _ = std::fs::remove_file(&sup_tmp);
                                            let _ = std::fs::remove_file(&sup_b3);
                                            let _ = std::fs::remove_file(&sup_sha);
                                            return Err(format!("Failed committing supervisor staged binary: {e}"));
                                        }
                                        let _ = std::fs::remove_file(&staged_c);
                                        let msg = format!(
                                            "Staged verified v{} (BLAKE3 {}..) to {}; restarting cleanly for tray supervisor swap.",
                                            manifest_ver,
                                            &post_b3.blake3_hex[..12.min(post_b3.blake3_hex.len())],
                                            sup_staged.display()
                                        );
                                        return Ok(PeerOtaApplyOutcome::Swapped {
                                            new_exe_path: cur_exe,
                                            active_backup: None,
                                            final_blake3_hex: post_b3.blake3_hex,
                                            staged_for_tray: true,
                                            message: msg,
                                        });
                                    }
                                    return Err(
                                        "Direct rename of running binary failed (permission denied or locked, and not running under rustmesh-tray supervisor).".to_string()
                                    );
                                }
                            };
                            let tmp_new = PathBuf::from(format!("{}.new.{}", cur_exe.display(), std::process::id()));
                            let _ = std::fs::remove_file(&tmp_new);
                            if let Err(copy_err) = std::fs::copy(&staged_c, &tmp_new) {
                                let _ = std::fs::remove_file(&tmp_new);
                                if let Some(ref b) = active_backup {
                                    let _ = std::fs::rename(b, &cur_exe);
                                }
                                return Err(format!("copy verified binary failed (rolled back): {copy_err}"));
                            }
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::PermissionsExt;
                                if let Err(pe) = std::fs::set_permissions(&tmp_new, std::fs::Permissions::from_mode(0o755)) {
                                    let _ = std::fs::remove_file(&tmp_new);
                                    if let Some(ref b) = active_backup {
                                        let _ = std::fs::rename(b, &cur_exe);
                                    }
                                    return Err(format!("chmod verified binary failed (rolled back): {pe}"));
                                }
                            }
                            #[cfg(target_os = "macos")]
                            {
                                if let Err(sign_err) = prepare_macos_ota_binary(&tmp_new) {
                                    let _ = std::fs::remove_file(&tmp_new);
                                    if let Some(ref b) = active_backup {
                                        let _ = std::fs::rename(b, &cur_exe);
                                    }
                                    return Err(format!("macOS codesign failed before rename (rolled back): {sign_err}"));
                                }
                            }
                            if let Err(ren_err) = std::fs::rename(&tmp_new, &cur_exe) {
                                let _ = std::fs::remove_file(&tmp_new);
                                if let Some(ref b) = active_backup {
                                    let _ = std::fs::rename(b, &cur_exe);
                                }
                                return Err(format!("atomic rename verified binary failed (rolled back): {ren_err}"));
                            }
                            let _ = std::fs::remove_file(&staged_c);
                            let msg = format!(
                                "Swapped {} to verified v{} (BLAKE3 {}..); restarting cleanly.",
                                cur_exe.display(),
                                manifest_ver,
                                &manifest_b3[..12.min(manifest_b3.len())]
                            );
                            Ok(PeerOtaApplyOutcome::Swapped {
                                new_exe_path: cur_exe,
                                active_backup,
                                final_blake3_hex: manifest_b3,
                                staged_for_tray: false,
                                message: msg,
                            })
                        })
                        .await;
                        drop(serving);

                        match apply_join {
                            Ok(Ok(PeerOtaApplyOutcome::AlreadyRunning { message })) => {
                                let _ = rep_tx.send(MeshStreamReply::BinaryUpdateResult {
                                    ok: true,
                                    version: manifest.version,
                                    blake3_hex: manifest.blake3_hex,
                                    restart_scheduled: false,
                                    message,
                                });
                                return None;
                            }
                            Ok(Ok(PeerOtaApplyOutcome::Swapped {
                                new_exe_path,
                                active_backup,
                                final_blake3_hex,
                                staged_for_tray,
                                message: msg,
                            })) => {
                                println!("[rustmesh-node] QUIC SIGNED SELF-UPDATE: {msg}");
                                // When managed by a supervisor (`rustmesh-tray --supervise-hidden`, systemd, or launchd),
                                // exit cleanly without spawning a duplicate copy so the supervisor starts ONE fresh instance!
                                let under_supervisor = staged_for_tray || is_running_under_supervisor();
                                if under_supervisor {
                                    let _ = rep_tx.send(MeshStreamReply::BinaryUpdateResult {
                                        ok: true,
                                        version: manifest.version.clone(),
                                        blake3_hex: final_blake3_hex,
                                        restart_scheduled: true,
                                        message: format!("{msg} (supervisor-managed restart)"),
                                    });
                                    tokio::time::sleep(Duration::from_millis(400)).await;
                                    rpc_guard.stop_all_on_port(active_rpc_port);
                                    let _ = local_serve.lock().await.stop();
                                    client.close();
                                    return Some(SessionExit::CtrlC);
                                }
                                // Stop BOTH loopback rpc-server (including adopted external ones) AND local OpenAI serve
                                // worker BEFORE handing off respawn to the session/listener loop so UDP/TCP ports
                                // (including reverse-dial `listen` sockets) are released before spawning the new child.
                                rpc_guard.stop_all_on_port(active_rpc_port);
                                let _ = local_serve.lock().await.stop();
                                tokio::time::sleep(Duration::from_millis(250)).await;
                                return Some(SessionExit::OtaRespawn(Box::new(OtaRespawnPlan {
                                    new_exe_path,
                                    active_backup,
                                    version: manifest.version,
                                    blake3_hex: final_blake3_hex,
                                    message: msg,
                                    rep_tx: Some(rep_tx),
                                })));
                            }
                            Ok(Err(e)) => {
                                let _ = std::fs::remove_file(&staged);
                                let _ = rep_tx.send(MeshStreamReply::BinaryUpdateResult {
                                    ok: false,
                                    version: manifest.version,
                                    blake3_hex: manifest.blake3_hex,
                                    restart_scheduled: false,
                                    message: e,
                                });
                            }
                            Err(e) => {
                                let _ = std::fs::remove_file(&staged);
                                let _ = rep_tx.send(MeshStreamReply::BinaryUpdateResult {
                                    ok: false,
                                    version: manifest.version,
                                    blake3_hex: manifest.blake3_hex,
                                    restart_scheduled: false,
                                    message: format!("OTA apply worker panicked: {e}"),
                                });
                            }
                        }
                    }
                    _ => {}
                }
    None
}

#[cfg(test)]
mod ota_status_tests {
    use super::ota_slots_idle;
    use serde_json::json;

    #[test]
    fn ota_requires_an_explicit_idle_slot_report() {
        assert_eq!(ota_slots_idle(&json!([])), Some(true));
        assert_eq!(ota_slots_idle(&json!([{"is_processing": false}, {"state": 0}])), Some(true));
        assert_eq!(ota_slots_idle(&json!([{"is_processing": true}])), Some(false));
        assert_eq!(ota_slots_idle(&json!([{"is_processing": false, "state": 1}])), Some(false));
        for unknown in [json!(null), json!({}), json!([{}]), json!([{"is_processing": "false"}])] {
            assert_eq!(ota_slots_idle(&unknown), None);
        }
    }
}
