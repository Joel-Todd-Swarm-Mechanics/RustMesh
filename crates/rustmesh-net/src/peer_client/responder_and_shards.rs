//! Resumable BLAKE3 QUIC shard pulls and peer-side reverse RPC/OpenAI/SafeAdmin responders.

use super::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

fn shard_pull_locks() -> &'static Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn rpc_tunnel_usage_lock(port: u16) -> Arc<tokio::sync::RwLock<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<u16, Arc<tokio::sync::RwLock<()>>>>> = OnceLock::new();
    Arc::clone(
        LOCKS
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(port)
            .or_insert_with(|| Arc::new(tokio::sync::RwLock::new(()))),
    )
}

fn acquire_dest_pull_mutex(dest_path: &Path) -> Arc<tokio::sync::Mutex<()>> {
    let key = std::fs::canonicalize(dest_path).unwrap_or_else(|_| dest_path.to_path_buf());
    let mut map = shard_pull_locks()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() > 256 {
        map.retain(|_, arc| Arc::strong_count(arc) > 1);
    }
    Arc::clone(
        map.entry(key)
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
    )
}

fn try_prepare_writable_ota_dir(dir: &Path, must_create_new: bool) -> Result<PathBuf, String> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(!must_create_new);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder.create(dir).map_err(|e| {
        format!(
            "Failed creating private OTA staging dir '{}': {e}",
            dir.display()
        )
    })?;
    let meta = std::fs::symlink_metadata(dir).map_err(|e| {
        format!(
            "Failed inspecting private OTA staging dir '{}': {e}",
            dir.display()
        )
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(format!(
            "OTA staging dir '{}' is a symlink or non-directory",
            dir.display()
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| {
            format!(
                "Failed enforcing 0700 permissions on OTA staging dir '{}': {e}",
                dir.display()
            )
        })?;
    }
    let mut probe_nonce = [0u8; 8];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut probe_nonce);
    let probe = dir.join(format!(".write-probe-{}", hex::encode(probe_nonce)));
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .map_err(|e| format!("OTA staging dir '{}' is not writable: {e}", dir.display()))?;
    let _ = std::fs::remove_file(&probe);
    Ok(dir.to_path_buf())
}

fn private_ota_staging_dir() -> Result<PathBuf, String> {
    let pid = std::process::id();
    let mut candidates: Vec<(PathBuf, bool)> = Vec::with_capacity(5);
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push((parent.join(".ota-staging"), false));
            // Same-filesystem fallback if a previous root daemon left a 0700 root-owned `.ota-staging`.
            candidates.push((parent.join(format!(".ota-staging-p{pid}")), false));
        }
    }
    #[cfg(target_os = "windows")]
    if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        candidates.push((local.join("RustMesh").join(".ota-staging"), false));
    }
    #[cfg(not(target_os = "windows"))]
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        candidates.push((
            home.join(".local")
                .join("share")
                .join("rustmesh")
                .join(".ota-staging"),
            false,
        ));
    }
    let mut rand_suffix = [0u8; 12];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut rand_suffix);
    candidates.push((
        std::env::temp_dir().join(format!("rustmesh-ota-{pid}-{}", hex::encode(rand_suffix))),
        true,
    ));

    let mut last_err = String::from("No writable OTA staging directory available.");
    for (cand, must_create_new) in candidates {
        match try_prepare_writable_ota_dir(&cand, must_create_new) {
            Ok(ok_dir) => return Ok(ok_dir),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

impl MeshQuicPeerClient {
    /// Pulls a GGUF/model shard from the hub over QUIC BBR with resumable offset & BLAKE3 verification.
    pub async fn pull_shard_verified(
        &self,
        file_name: &str,
        dest_path: &Path,
    ) -> Result<ModelShardDigest, String> {
        let dest_lock = acquire_dest_pull_mutex(dest_path);
        let _single_flight_guard = dest_lock.lock().await;

        let (mut send, mut recv) = self
            .connection
            .open_bi()
            .await
            .map_err(|e| format!("open_bi manifest failed: {e}"))?;
        write_frame(
            &mut send,
            &MeshStreamHeader::ShardManifestRequest {
                file_name: file_name.to_string(),
                join_ticket: self.verified_ticket_token.clone(),
            },
        )
        .await?;
        let _ = send.finish();
        let manifest_reply = tokio::time::timeout(
            Duration::from_secs(90),
            read_frame::<_, MeshStreamReply>(&mut recv),
        )
        .await
        .map_err(|_| {
            format!(
                "Timed out after 90s waiting for ShardManifestReply for '{file_name}' from hub."
            )
        })??;
        let (expected_size, expected_blake3) = match manifest_reply {
            MeshStreamReply::ShardManifestReply {
                present: true,
                size_bytes,
                blake3_hex,
            } => (size_bytes, blake3_hex),
            _ => return Err(format!("Shard '{file_name}' is not available on hub.")),
        };

        if let Some(parent) = dest_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }

        // Fast verified cache hit: if final dest_path already exists with exact expected_size and
        // matching BLAKE3 (computed off the async executor), return 0 wire bytes transferred!
        if std::fs::metadata(dest_path).map(|m| m.len()).unwrap_or(0) == expected_size {
            let check_path = dest_path.to_path_buf();
            if let Ok(Ok(mut actual)) =
                tokio::task::spawn_blocking(move || compute_file_blake3(&check_path)).await
            {
                if actual.blake3_hex == expected_blake3 {
                    actual.bytes_transferred = 0;
                    return Ok(actual);
                }
            }
        }

        // Stream/resume into an isolated `.part` staging file and atomically
        // promote to `dest_path` ONLY after off-executor BLAKE3 verification succeeds!
        let mut stage_os = dest_path.as_os_str().to_os_string();
        stage_os.push(".part");
        let stage_path = PathBuf::from(stage_os);
        let mut total_wire_bytes = 0u64;
        let mut force_clean_reset = false;

        for attempt in 0..4u8 {
            if force_clean_reset {
                let _ = tokio::fs::remove_file(&stage_path).await;
                force_clean_reset = false;
            }
            let disk_len = std::fs::metadata(&stage_path).map(|m| m.len()).unwrap_or(0);
            if disk_len > expected_size {
                let _ = tokio::fs::remove_file(&stage_path).await;
            }
            let existing_len = tokio::fs::metadata(&stage_path)
                .await
                .map(|m| m.len())
                .unwrap_or(0)
                .min(expected_size);

            let mut stream_incomplete = false;
            if existing_len < expected_size {
                let (mut s_send, mut s_recv) = self
                    .connection
                    .open_bi()
                    .await
                    .map_err(|e| format!("open_bi stream failed: {e}"))?;
                write_frame(
                    &mut s_send,
                    &MeshStreamHeader::StreamShardRange {
                        file_name: file_name.to_string(),
                        offset: existing_len,
                        length: expected_size - existing_len,
                        join_ticket: self.verified_ticket_token.clone(),
                    },
                )
                .await?;
                let _ = s_send.finish();
                match read_frame::<_, MeshStreamReply>(&mut s_recv).await? {
                    MeshStreamReply::ShardStreamReady {
                        ok: true,
                        bytes_to_follow,
                        ..
                    } => {
                        let mut file = tokio::fs::OpenOptions::new()
                            .create(true)
                            .write(true)
                            .truncate(existing_len == 0)
                            .open(&stage_path)
                            .await
                            .map_err(|e| format!("staging open error: {e}"))?;
                        file.seek(SeekFrom::Start(existing_len))
                            .await
                            .map_err(|e| format!("staging seek error: {e}"))?;
                        let mut out = BufWriter::with_capacity(1024 * 1024, file);
                        let mut rem = bytes_to_follow;
                        let mut buf = vec![0u8; 512 * 1024];
                        while rem > 0 {
                            let want = (rem as usize).min(buf.len());
                            match tokio::time::timeout(
                                Duration::from_secs(30),
                                s_recv.read(&mut buf[..want]),
                            )
                            .await
                            {
                                Ok(Ok(Some(n))) if n > 0 => {
                                    out.write_all(&buf[..n])
                                        .await
                                        .map_err(|e| format!("staging write error: {e}"))?;
                                    total_wire_bytes = total_wire_bytes.saturating_add(n as u64);
                                    rem = rem.saturating_sub(n as u64);
                                }
                                Ok(Ok(_)) => {
                                    stream_incomplete = rem > 0;
                                    break;
                                }
                                Ok(Err(e)) => {
                                    let _ = out.flush().await;
                                    if attempt + 1 < 4 {
                                        stream_incomplete = true;
                                        break;
                                    }
                                    return Err(format!("shard stream read error: {e}"));
                                }
                                Err(_) => {
                                    let _ = out.flush().await;
                                    if attempt + 1 < 4 {
                                        stream_incomplete = true;
                                        break;
                                    }
                                    return Err("shard stream read timed out (30s idle chunk)".to_string());
                                }
                            }
                        }
                        out.flush()
                            .await
                            .map_err(|e| format!("staging flush error: {e}"))?;
                    }
                    other => return Err(format!("Shard stream refused: {other:?}")),
                }
            }
            if stream_incomplete {
                if attempt + 1 < 4 {
                    // Preserve already-downloaded bytes in `.part` and resume from the new offset!
                    continue;
                }
                let downloaded = tokio::fs::metadata(&stage_path)
                    .await
                    .map(|m| m.len())
                    .unwrap_or(0);
                return Err(format!(
                    "Shard stream incomplete for '{file_name}' ({downloaded}/{expected_size} bytes); preserved '{}' for resume.",
                    stage_path.display()
                ));
            }

            let downloaded = tokio::fs::metadata(&stage_path)
                .await
                .map(|m| m.len())
                .unwrap_or(0);
            if downloaded < expected_size {
                if attempt + 1 < 4 {
                    continue;
                }
                return Err(format!(
                    "Shard download incomplete for '{file_name}' ({downloaded}/{expected_size} bytes); preserved '{}' for resume.",
                    stage_path.display()
                ));
            }

            let hash_path = stage_path.clone();
            let mut actual = tokio::task::spawn_blocking(move || compute_file_blake3(&hash_path))
                .await
                .map_err(|e| format!("BLAKE3 join error: {e}"))??;
            if actual.blake3_hex == expected_blake3 {
                if tokio::fs::try_exists(dest_path).await.unwrap_or(false) {
                    let _ = tokio::fs::remove_file(dest_path).await;
                }
                tokio::fs::rename(&stage_path, dest_path)
                    .await
                    .map_err(|e| format!("atomic shard promote error: {e}"))?;
                actual.file_name = dest_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(file_name)
                    .to_string();
                actual.bytes_transferred = total_wire_bytes;
                return Ok(actual);
            }
            // Full file reached expected_size with mismatched BLAKE3: reset `.part` for a clean full re-fetch.
            force_clean_reset = true;
            if attempt >= 3 {
                if actual.size_bytes == expected_size {
                    let _ = tokio::fs::remove_file(&stage_path).await;
                }
                return Err(format!(
                    "BLAKE3 mismatch for '{file_name}' after self-heal retry: expected {expected_blake3}, got {}",
                    actual.blake3_hex
                ));
            }
        }
        Err(format!("Shard pull failed unexpectedly for '{file_name}'."))
    }

    pub fn spawn_rpc_tunnel_responder(&self, allowed_rpc_port: Option<u16>) {
        self.spawn_dual_tunnel_responder(allowed_rpc_port, None);
    }

    /// Serves incoming hub-initiated `OpenRpcTunnel` and `OpenOpenAiTunnel` streams strictly to
    /// allowlisted localhost ports (`127.0.0.1` only: never arbitrary hosts or ports!).
    pub fn spawn_dual_tunnel_responder(
        &self,
        allowed_rpc_port: Option<u16>,
        allowed_openai_port: Option<u16>,
    ) {
        let shared_oai = Arc::new(Mutex::new(allowed_openai_port));
        self.spawn_full_peer_responder(allowed_rpc_port, shared_oai, None);
    }

    /// Reserve the managed RPC port only when no encrypted RPC tunnel is active.
    /// Retaining the guard also rejects new RPC tunnels until the JIT child exits.
    pub fn try_reserve_idle_rpc(
        &self,
        port: Option<u16>,
    ) -> Result<Option<tokio::sync::OwnedRwLockWriteGuard<()>>, String> {
        port.map(|port| {
            rpc_tunnel_usage_lock(port).try_write_owned().map_err(|_| {
                "PEER_RPC_BUSY: An RPC tunnel is active or already reserved.".to_string()
            })
        })
        .transpose()
    }

    /// Peer responder supporting dynamic OpenAI tunnel ports and hub-initiated
    /// remote serve/stop controls, including non-replacing JIT admission.
    pub fn spawn_full_peer_responder(
        &self,
        allowed_rpc_port: Option<u16>,
        shared_openai_port: Arc<Mutex<Option<u16>>>,
        remote_ctrl_tx: Option<
            tokio::sync::mpsc::UnboundedSender<(
                MeshStreamHeader,
                tokio::sync::oneshot::Sender<MeshStreamReply>,
            )>,
        >,
    ) {
        let conn = self.connection.clone();
        let pinned_hub_pk = self.pinned_hub_pubkey_hex.clone();
        tokio::spawn(async move {
            while let Ok((mut q_send, mut q_recv)) = conn.accept_bi().await {
                let oai_port_arc = Arc::clone(&shared_openai_port);
                let ctrl_tx_opt = remote_ctrl_tx.clone();
                let hub_pk_c = pinned_hub_pk.clone();
                tokio::spawn(async move {
                    let header: MeshStreamHeader = match tokio::time::timeout(
                        Duration::from_secs(30),
                        read_frame(&mut q_recv),
                    )
                    .await
                    {
                        Ok(Ok(h)) => h,
                        _ => return,
                    };
                    let current_oai_port = *oai_port_arc.lock().unwrap_or_else(|p| p.into_inner());
                    match header {
                        MeshStreamHeader::UpdateNodeBinary { manifest } => {
                            let reply = if let Err(e) =
                                verify_binary_update_manifest(&manifest, &hub_pk_c, now_epoch_s())
                            {
                                MeshStreamReply::BinaryUpdateResult {
                                    ok: false,
                                    version: manifest.version.clone(),
                                    blake3_hex: String::new(),
                                    restart_scheduled: false,
                                    message: format!("UPDATE_REJECTED_SIGNATURE: {e}"),
                                }
                            } else if manifest.target_os != std::env::consts::OS
                                || manifest.target_arch != std::env::consts::ARCH
                            {
                                MeshStreamReply::BinaryUpdateResult {
                                    ok: false,
                                    version: manifest.version.clone(),
                                    blake3_hex: String::new(),
                                    restart_scheduled: false,
                                    message: format!(
                                        "UPDATE_REJECTED_PLATFORM: manifest targets {}/{} but this node is {}/{}",
                                        manifest.target_os,
                                        manifest.target_arch,
                                        std::env::consts::OS,
                                        std::env::consts::ARCH
                                    ),
                                }
                            } else {
                                let ota_dir = match private_ota_staging_dir() {
                                    Ok(d) => d,
                                    Err(e) => {
                                        let _ = write_frame(
                                            &mut q_send,
                                            &MeshStreamReply::BinaryUpdateResult {
                                                ok: false,
                                                version: manifest.version.clone(),
                                                blake3_hex: String::new(),
                                                restart_scheduled: false,
                                                message: e,
                                            },
                                        )
                                        .await;
                                        let _ = q_send.finish();
                                        return;
                                    }
                                };
                                let mut nonce = [0u8; 8];
                                rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut nonce);
                                let stage_path = ota_dir.join(format!(
                                    "rustmesh-node-update-{}-{}.bin",
                                    manifest
                                        .version
                                        .replace(|c: char| !c.is_ascii_alphanumeric() && c != '.', "_"),
                                    hex::encode(nonce)
                                ));
                                let mut rem = manifest.size_bytes;
                                let mut hasher = blake3::Hasher::new();
                                let mut buf = vec![0u8; 256 * 1024];
                                let stream_res: Result<(), String> = async {
                                    let mut open_opts = tokio::fs::OpenOptions::new();
                                    open_opts.write(true).create_new(true);
                                    #[cfg(unix)]
                                    {
                                        open_opts.mode(0o600);
                                    }
                                    let file = open_opts
                                        .open(&stage_path)
                                        .await
                                        .map_err(|e| format!("stage create_new error: {e}"))?;
                                    let mut out = BufWriter::with_capacity(512 * 1024, file);
                                    while rem > 0 {
                                        let want = (rem as usize).min(buf.len());
                                        match tokio::time::timeout(
                                            Duration::from_secs(30),
                                            q_recv.read(&mut buf[..want]),
                                        )
                                        .await
                                        {
                                            Ok(Ok(Some(n))) if n > 0 => {
                                                hasher.update(&buf[..n]);
                                                out.write_all(&buf[..n])
                                                    .await
                                                    .map_err(|e| format!("stage write error: {e}"))?;
                                                rem = rem.saturating_sub(n as u64);
                                            }
                                            Ok(Ok(_)) => return Err("unexpected EOF before manifest.size_bytes".to_string()),
                                            Ok(Err(e)) => return Err(format!("stream read error: {e}")),
                                            Err(_) => return Err("stream read timed out (30s)".to_string()),
                                        }
                                    }
                                    out.flush()
                                        .await
                                        .map_err(|e| format!("stage flush error: {e}"))?;
                                    out.into_inner()
                                        .sync_all()
                                        .await
                                        .map_err(|e| format!("stage sync_all error: {e}"))
                                }
                                .await;
                                match stream_res {
                                    Err(e) => {
                                        let _ = tokio::fs::remove_file(&stage_path).await;
                                        MeshStreamReply::BinaryUpdateResult {
                                            ok: false,
                                            version: manifest.version.clone(),
                                            blake3_hex: String::new(),
                                            restart_scheduled: false,
                                            message: format!("UPDATE_STREAM_FAILED: {e}"),
                                        }
                                    }
                                    Ok(()) => {
                                        let actual_hex = hasher.finalize().to_hex().to_string();
                                        if !actual_hex.eq_ignore_ascii_case(&manifest.blake3_hex) {
                                            let _ = tokio::fs::remove_file(&stage_path).await;
                                            MeshStreamReply::BinaryUpdateResult {
                                                ok: false,
                                                version: manifest.version.clone(),
                                                blake3_hex: actual_hex,
                                                restart_scheduled: false,
                                                message: "UPDATE_REJECTED_BLAKE3_MISMATCH".to_string(),
                                            }
                                        } else if let Some(tx) = ctrl_tx_opt {
                                            let (rep_tx, rep_rx) = tokio::sync::oneshot::channel();
                                            if tx
                                                .send((
                                                    MeshStreamHeader::ApplyVerifiedBinaryUpdate {
                                                        manifest,
                                                        staged_path: stage_path.display().to_string(),
                                                    },
                                                    rep_tx,
                                                ))
                                                .is_ok()
                                            {
                                                rep_rx.await.unwrap_or(MeshStreamReply::Error {
                                                    message: "update_worker_dropped".to_string(),
                                                })
                                            } else {
                                                let _ = std::fs::remove_file(&stage_path);
                                                MeshStreamReply::Error {
                                                    message: "remote_control_channel_closed".to_string(),
                                                }
                                            }
                                        } else {
                                            let _ = std::fs::remove_file(&stage_path);
                                            MeshStreamReply::BinaryUpdateResult {
                                                ok: false,
                                                version: manifest.version.clone(),
                                                blake3_hex: actual_hex,
                                                restart_scheduled: false,
                                                message: "remote_control_not_enabled_on_this_peer".to_string(),
                                            }
                                        }
                                    }
                                }
                            };
                            let _ = write_frame(&mut q_send, &reply).await;
                            let _ = q_send.finish();
                        }
                        MeshStreamHeader::RemoteServeModel { .. }
                        | MeshStreamHeader::RemoteServeModelIfIdle { .. }
                        | MeshStreamHeader::RemoteStopModel
                        | MeshStreamHeader::QuerySystemInventory
                        | MeshStreamHeader::FetchPeerFlightLogs { .. }
                        | MeshStreamHeader::ExecuteSafeAdminAction { .. }
                        | MeshStreamHeader::SyncShardFromHub { .. } => {
                            let reply = if let Some(tx) = ctrl_tx_opt {
                                let (rep_tx, rep_rx) = tokio::sync::oneshot::channel();
                                if tx.send((header, rep_tx)).is_ok() {
                                    rep_rx.await.unwrap_or(MeshStreamReply::Error {
                                        message: "remote_control_worker_dropped".to_string(),
                                    })
                                } else {
                                    MeshStreamReply::Error {
                                        message: "remote_control_channel_closed".to_string(),
                                    }
                                }
                            } else {
                                MeshStreamReply::Error {
                                    message: "remote_control_not_enabled_on_this_peer".to_string(),
                                }
                            };
                            let _ = write_frame(&mut q_send, &reply).await;
                            let _ = q_send.finish();
                        }
                        MeshStreamHeader::OpenRpcTunnel { target_local_port }
                            if allowed_rpc_port == Some(target_local_port) =>
                        {
                            match rpc_tunnel_usage_lock(target_local_port).try_read_owned() {
                                Ok(_active_rpc_tunnel) => {
                                    bridge_local_tcp_tunnel(target_local_port, &mut q_send, &mut q_recv, false).await;
                                }
                                Err(_) => {
                                    let _ = write_frame(
                                        &mut q_send,
                                        &MeshStreamReply::TunnelReady {
                                            ok: false,
                                            error: Some("peer_gpu_reserved_for_idle_model".to_string()),
                                        },
                                    )
                                    .await;
                                    let _ = q_send.finish();
                                }
                            }
                        }
                        MeshStreamHeader::OpenCompressedRpcTunnel {
                            target_local_port,
                            codec,
                        } if allowed_rpc_port == Some(target_local_port) => {
                            match rpc_tunnel_usage_lock(target_local_port).try_read_owned() {
                                Ok(_active_rpc_tunnel) => {
                                    bridge_compressed_local_tcp_tunnel(
                                        target_local_port,
                                        codec,
                                        &mut q_send,
                                        &mut q_recv,
                                    )
                                    .await;
                                }
                                Err(_) => {
                                    let _ = write_frame(
                                        &mut q_send,
                                        &MeshStreamReply::TunnelReady {
                                            ok: false,
                                            error: Some("peer_gpu_reserved_for_idle_model".to_string()),
                                        },
                                    )
                                    .await;
                                    let _ = q_send.finish();
                                }
                            }
                        }
                        MeshStreamHeader::OpenOpenAiTunnel { target_local_port }
                            if current_oai_port == Some(target_local_port) =>
                        {
                            bridge_local_tcp_tunnel(target_local_port, &mut q_send, &mut q_recv, true).await;
                        }
                        MeshStreamHeader::OpenRpcTunnel { .. }
                        | MeshStreamHeader::OpenCompressedRpcTunnel { .. }
                        | MeshStreamHeader::OpenOpenAiTunnel { .. } => {
                            let _ = write_frame(
                                &mut q_send,
                                &MeshStreamReply::TunnelReady {
                                    ok: false,
                                    error: Some("requested_port_not_authorized".to_string()),
                                },
                            )
                            .await;
                            let _ = q_send.finish();
                        }
                        _ => {
                            let _ = write_frame(
                                &mut q_send,
                                &MeshStreamReply::Error {
                                    message: "unsupported_peer_stream".to_string(),
                                },
                            )
                            .await;
                            let _ = q_send.finish();
                        }
                    }
                });
            }
        });
    }

    pub fn close(&self) {
        self.connection.close(0u32.into(), b"peer_shutdown");
        if self.owns_endpoint {
            self.endpoint.close(0u32.into(), b"peer_shutdown");
        }
    }
}

async fn bridge_local_tcp_tunnel(
    target_local_port: u16,
    q_send: &mut quinn::SendStream,
    q_recv: &mut quinn::RecvStream,
    allow_half_close: bool,
) {
    match tokio::time::timeout(
        Duration::from_secs(8),
        TcpStream::connect(("127.0.0.1", target_local_port)),
    )
    .await
    {
        Ok(Ok(mut local_tcp)) => {
            crate::tune_loopback_tcp_stream(&local_tcp);
            if write_frame(
                q_send,
                &MeshStreamReply::TunnelReady {
                    ok: true,
                    error: None,
                },
            )
            .await
            .is_err()
            {
                return;
            }
            let last_activity_ms = Arc::new(AtomicU64::new(now_activity_ms()));
            let mut reset_send = false;
            let mut stop_recv = false;
            {
                let (mut tcp_r, mut tcp_w) = local_tcp.split();
                let a = async {
                    relay_stream_activity_aware(q_recv, &mut tcp_w, Arc::clone(&last_activity_ms))
                        .await;
                    let _ = tcp_w.shutdown().await;
                };
                let b = async {
                    relay_stream_activity_aware(&mut tcp_r, q_send, Arc::clone(&last_activity_ms))
                        .await;
                    let _ = q_send.finish();
                };
                tokio::pin!(a);
                tokio::pin!(b);
                tokio::select! {
                    _ = &mut a => {
                        if allow_half_close {
                            // HTTP clients often half-close their request stream; allow upstream LLM
                            // responses to stream cleanly while bytes flow (180s true-silence watchdog).
                            last_activity_ms.store(now_activity_ms(), Ordering::Relaxed);
                            wait_until_idle(
                                &mut b,
                                Arc::clone(&last_activity_ms),
                                STREAM_INACTIVITY_TIMEOUT_MS,
                                Duration::from_secs(5),
                            )
                            .await;
                        } else {
                            // Binary ggml-rpc-server never half-closes: tear down local TCP right away
                            // so single-client ggml-rpc-server sees EOF, frees CUDA VRAM immediately,
                            // and releases the RPC tunnel lock without stalling up to 180s.
                            reset_send = true;
                        }
                    }
                    _ = &mut b => {
                        if allow_half_close {
                            let _ = tokio::time::timeout(Duration::from_secs(5), &mut a).await;
                        } else {
                            stop_recv = true;
                        }
                    }
                }
            }
            if reset_send {
                let _ = q_send.reset(0u32.into());
            }
            if stop_recv {
                let _ = q_recv.stop(0u32.into());
            }
        }
        Ok(Err(e)) => {
            let _ = write_frame(
                q_send,
                &MeshStreamReply::TunnelReady {
                    ok: false,
                    error: Some(format!("local_connect_failed:{e}")),
                },
            )
            .await;
            let _ = q_send.finish();
        }
        Err(_) => {
            let _ = write_frame(
                q_send,
                &MeshStreamReply::TunnelReady {
                    ok: false,
                    error: Some("local_connect_timeout".to_string()),
                },
            )
            .await;
            let _ = q_send.finish();
        }
    }
}

async fn bridge_compressed_local_tcp_tunnel(
    target_local_port: u16,
    codec: crate::compressed_rpc::RpcWireCodec,
    q_send: &mut quinn::SendStream,
    q_recv: &mut quinn::RecvStream,
) {
    match tokio::time::timeout(
        Duration::from_secs(8),
        TcpStream::connect(("127.0.0.1", target_local_port)),
    )
    .await
    {
        Ok(Ok(mut local_tcp)) => {
            crate::tune_loopback_tcp_stream(&local_tcp);
            if write_frame(
                q_send,
                &MeshStreamReply::TunnelReady {
                    ok: true,
                    error: None,
                },
            )
            .await
            .is_err()
            {
                return;
            }
            let last_activity_ms = Arc::new(AtomicU64::new(now_activity_ms()));
            let mut reset_send = false;
            let mut stop_recv = false;
            {
                let (mut tcp_r, mut tcp_w) = local_tcp.split();
                let a = async {
                    crate::compressed_rpc::relay_decompress_from_quic(
                        q_recv,
                        &mut tcp_w,
                        Arc::clone(&last_activity_ms),
                        None,
                        None,
                    )
                    .await;
                    let _ = tcp_w.shutdown().await;
                };
                let b = async {
                    crate::compressed_rpc::relay_compress_to_quic(
                        &mut tcp_r,
                        q_send,
                        codec,
                        Arc::clone(&last_activity_ms),
                        None,
                        None,
                    )
                    .await;
                    let _ = q_send.finish();
                };
                tokio::pin!(a);
                tokio::pin!(b);
                tokio::select! {
                    _ = &mut a => {
                        reset_send = true;
                    }
                    _ = &mut b => {
                        stop_recv = true;
                    }
                }
            }
            if reset_send {
                let _ = q_send.reset(0u32.into());
            }
            if stop_recv {
                let _ = q_recv.stop(0u32.into());
            }
        }
        Ok(Err(e)) => {
            let _ = write_frame(
                q_send,
                &MeshStreamReply::TunnelReady {
                    ok: false,
                    error: Some(format!("local_connect_failed:{e}")),
                },
            )
            .await;
            let _ = q_send.finish();
        }
        Err(_) => {
            let _ = write_frame(
                q_send,
                &MeshStreamReply::TunnelReady {
                    ok: false,
                    error: Some("local_connect_timeout".to_string()),
                },
            )
            .await;
            let _ = q_send.finish();
        }
    }
}

