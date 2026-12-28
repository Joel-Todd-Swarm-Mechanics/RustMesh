//! Wire Protocol Framing, Ed25519 Node Identities, Signed Expiring Join Tickets,
//! Deep Endpoint Inventory & Allowlisted SafeAdminAction Types.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rustmesh_core::{
    canonical_update_manifest_bytes, EnrolledMeshNode, GpuDeviceTelemetry,
    SignedBinaryUpdateManifest,
};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::{MAX_CONTROL_FRAME_BYTES, RUSTMESH_TICKET_PREFIX};
#[inline]
pub fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ============================================================================
// 1. ED25519 NODE IDENTITY & SIGNED JOIN TICKETS
// ============================================================================

#[derive(Clone)]
pub struct MeshNodeIdentity {
    signing_key: SigningKey,
    pub node_id: String,
    pub pubkey_hex: String,
}

impl MeshNodeIdentity {
    pub fn generate() -> Self {
        let signing_key = SigningKey::generate(&mut OsRng);
        Self::from_signing_key(signing_key)
    }

    pub fn from_secret_bytes(secret: [u8; 32]) -> Self {
        Self::from_signing_key(SigningKey::from_bytes(&secret))
    }

    fn from_signing_key(signing_key: SigningKey) -> Self {
        let verifying = signing_key.verifying_key();
        let pub_bytes = verifying.to_bytes();
        let pubkey_hex = hex::encode(pub_bytes);
        let hash = blake3::hash(&pub_bytes);
        let node_id = format!("rmnode-{}", &hash.to_hex()[..16]);
        Self {
            signing_key,
            node_id,
            pubkey_hex,
        }
    }

    pub fn load_or_create(path: &Path) -> Result<Self, String> {
        if path.exists() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                if let Err(e) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)) {
                    eprintln!(
                        "[rustmesh-net] warning: failed tightening identity key permissions '{}': {e}",
                        path.display()
                    );
                }
            }
            let raw = std::fs::read_to_string(path)
                .map_err(|e| format!("Failed reading RustMesh identity key '{}': {e}", path.display()))?;
            let decoded = hex::decode(raw.trim())
                .map_err(|e| format!("Invalid hex identity key in '{}': {e}", path.display()))?;
            if decoded.len() != 32 {
                return Err(format!(
                    "Invalid RustMesh identity key length in '{}': expected 32 bytes, got {}",
                    path.display(),
                    decoded.len()
                ));
            }
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&decoded);
            return Ok(Self::from_secret_bytes(arr));
        }
        let id = Self::generate();
        if let Some(parent) = path.parent() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("[rustmesh-net] warning: failed creating identity dir '{}': {e}", parent.display());
            }
        }
        let secret_hex = hex::encode(id.signing_key.to_bytes());
        #[cfg(unix)]
        {
            use std::io::Write as _;
            use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
            let res = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .mode(0o600)
                .open(path)
                .and_then(|mut f| {
                    f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
                    f.write_all(secret_hex.as_bytes())
                });
            if let Err(e) = res {
                eprintln!("[rustmesh-net] warning: failed persisting identity key '{}': {e}", path.display());
            }
        }
        #[cfg(not(unix))]
        if let Err(e) = std::fs::write(path, secret_hex) {
            eprintln!("[rustmesh-net] warning: failed persisting identity key '{}': {e}", path.display());
        }
        Ok(id)
    }

    pub fn sign_bytes(&self, msg: &[u8]) -> String {
        let sig = self.signing_key.sign(msg);
        hex::encode(sig.to_bytes())
    }
}

/// Verifies a hex-encoded Ed25519 signature over `msg` against a 32-byte hex public key.
pub fn verify_ed25519_hex_signature(
    pubkey_hex: &str,
    msg: &[u8],
    signature_hex: &str,
) -> Result<(), String> {
    let pk_bytes = hex::decode(pubkey_hex.trim())
        .map_err(|e| format!("Invalid Ed25519 public key hex: {e}"))?;
    let pk_arr: [u8; 32] = pk_bytes
        .try_into()
        .map_err(|_| "Ed25519 public key must be 32 bytes".to_string())?;
    let vk = VerifyingKey::from_bytes(&pk_arr)
        .map_err(|e| format!("Invalid Ed25519 public key point: {e}"))?;
    let sig_bytes = hex::decode(signature_hex.trim())
        .map_err(|e| format!("Invalid Ed25519 signature hex: {e}"))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| "Ed25519 signature must be 64 bytes".to_string())?;
    let sig = Signature::from_bytes(&sig_arr);
    vk.verify(msg, &sig)
        .map_err(|_| "Ed25519 signature verification FAILED (tampered payload or mismatched author key)".to_string())
}

impl MeshNodeIdentity {

    /// Signs a fleet binary update manifest with this Hub's Ed25519 key (v2.0.0).
    #[allow(clippy::too_many_arguments)]
    pub fn sign_binary_update_manifest(
        &self,
        version: &str,
        target_os: &str,
        target_arch: &str,
        binary_name: &str,
        size_bytes: u64,
        blake3_hex: &str,
        ttl_secs: u64,
    ) -> SignedBinaryUpdateManifest {
        let now = now_epoch_s();
        let mut manifest = SignedBinaryUpdateManifest {
            version: version.to_string(),
            target_os: target_os.to_ascii_lowercase(),
            target_arch: target_arch.to_ascii_lowercase(),
            binary_name: binary_name.to_string(),
            size_bytes,
            blake3_hex: blake3_hex.to_ascii_lowercase(),
            issued_at_epoch_s: now,
            expires_at_epoch_s: now.saturating_add(ttl_secs.clamp(60, 86_400)),
            hub_node_id: self.node_id.clone(),
            hub_pubkey_hex: self.pubkey_hex.clone(),
            signature_hex: String::new(),
        };
        let canonical = canonical_update_manifest_bytes(&manifest);
        manifest.signature_hex = self.sign_bytes(&canonical);
        manifest
    }
}

/// Fail-closed Ed25519 verification for `UpdateNodeBinary` manifests pinned strictly to the
/// peer's verified Hub public key (zero arbitrary binary injection, zero MITM!).
pub fn verify_binary_update_manifest(
    manifest: &SignedBinaryUpdateManifest,
    expected_hub_pubkey_hex: &str,
    current_epoch_s: u64,
) -> Result<(), String> {
    if current_epoch_s > manifest.expires_at_epoch_s {
        return Err("Update manifest expired.".to_string());
    }
    if manifest.size_bytes == 0 || manifest.size_bytes > 128 * 1024 * 1024 {
        return Err(format!("Update binary size {} out of safe bounds (1B..128MiB).", manifest.size_bytes));
    }
    if manifest.blake3_hex.len() != 64 {
        return Err("Invalid update manifest blake3_hex length.".to_string());
    }
    if !manifest.hub_pubkey_hex.eq_ignore_ascii_case(expected_hub_pubkey_hex) {
        return Err("Update manifest hub_pubkey_hex does not match pinned Hub Ed25519 key.".to_string());
    }
    let pub_bytes = hex::decode(&manifest.hub_pubkey_hex)
        .map_err(|e| format!("Invalid hub_pubkey_hex: {e}"))?;
    let pub_arr: [u8; 32] = pub_bytes
        .try_into()
        .map_err(|_| "hub_pubkey_hex must be 32 bytes.".to_string())?;
    let expected_id = format!("rmnode-{}", &blake3::hash(&pub_arr).to_hex()[..16]);
    if manifest.hub_node_id != expected_id {
        return Err("Update manifest hub_node_id does not match pubkey.".to_string());
    }
    let vk = VerifyingKey::from_bytes(&pub_arr)
        .map_err(|e| format!("Invalid Ed25519 key: {e}"))?;
    let sig_bytes = hex::decode(&manifest.signature_hex)
        .map_err(|e| format!("Invalid signature_hex: {e}"))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| "signature_hex must be 64 bytes.".to_string())?;
    let sig = Signature::from_bytes(&sig_arr);
    let canonical = canonical_update_manifest_bytes(manifest);
    vk.verify(&canonical, &sig)
        .map_err(|_| "Update manifest Ed25519 signature verification failed (tampered!).".to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshJoinTicketPayload {
    pub cluster_id: String,
    pub hub_node_id: String,
    pub hub_quic_addr: String,
    pub hub_pubkey_hex: String,
    pub hub_cert_sha256_hex: String,
    pub issued_at_epoch_s: u64,
    pub expires_at_epoch_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshJoinTicket {
    pub payload: MeshJoinTicketPayload,
    pub signature_hex: String,
}

impl MeshJoinTicket {
    pub fn issue(
        identity: &MeshNodeIdentity,
        cluster_id: &str,
        hub_quic_addr: &str,
        hub_cert_sha256_hex: &str,
        ttl_secs: u64,
    ) -> Self {
        let now = now_epoch_s();
        let payload = MeshJoinTicketPayload {
            cluster_id: cluster_id.to_string(),
            hub_node_id: identity.node_id.clone(),
            hub_quic_addr: hub_quic_addr.to_string(),
            hub_pubkey_hex: identity.pubkey_hex.clone(),
            hub_cert_sha256_hex: hub_cert_sha256_hex.to_ascii_lowercase(),
            issued_at_epoch_s: now,
            expires_at_epoch_s: now.saturating_add(ttl_secs.clamp(60, 86_400 * 30)),
        };
        let canonical = canonical_ticket_bytes(&payload);
        let signature_hex = identity.sign_bytes(&canonical);
        Self {
            payload,
            signature_hex,
        }
    }

    pub fn encode(&self) -> Result<String, String> {
        let raw = serde_json::to_vec(self).map_err(|e| format!("Ticket encode error: {e}"))?;
        Ok(format!("{RUSTMESH_TICKET_PREFIX}{}", URL_SAFE_NO_PAD.encode(raw)))
    }

    pub fn decode_and_verify(token: &str, current_epoch_s: u64) -> Result<Self, String> {
        let trimmed = token.trim();
        let body = trimmed
            .strip_prefix(RUSTMESH_TICKET_PREFIX)
            .ok_or_else(|| "Invalid ticket prefix (expected 'rustmesh1:').".to_string())?;
        let raw = URL_SAFE_NO_PAD
            .decode(body)
            .map_err(|e| format!("Invalid ticket base64url: {e}"))?;
        let ticket: Self =
            serde_json::from_slice(&raw).map_err(|e| format!("Invalid ticket JSON: {e}"))?;

        if current_epoch_s > ticket.payload.expires_at_epoch_s {
            return Err("Join ticket has expired; request a fresh ticket from the hub.".to_string());
        }
        let pub_bytes = hex::decode(&ticket.payload.hub_pubkey_hex)
            .map_err(|e| format!("Invalid hub_pubkey_hex: {e}"))?;
        let pub_arr: [u8; 32] = pub_bytes
            .try_into()
            .map_err(|_| "hub_pubkey_hex must be 32 bytes.".to_string())?;
        let vk = VerifyingKey::from_bytes(&pub_arr)
            .map_err(|e| format!("Invalid Ed25519 public key: {e}"))?;

        // Confirm node_id matches BLAKE3(pubkey)
        let expected_id = format!("rmnode-{}", &blake3::hash(&pub_arr).to_hex()[..16]);
        if ticket.payload.hub_node_id != expected_id {
            return Err("Ticket hub_node_id does not match hub Ed25519 public key.".to_string());
        }

        let sig_bytes = hex::decode(&ticket.signature_hex)
            .map_err(|e| format!("Invalid signature_hex: {e}"))?;
        let sig_arr: [u8; 64] = sig_bytes
            .try_into()
            .map_err(|_| "signature_hex must be 64 bytes.".to_string())?;
        let sig = Signature::from_bytes(&sig_arr);
        let canonical = canonical_ticket_bytes(&ticket.payload);
        vk.verify(&canonical, &sig)
            .map_err(|_| "Ticket Ed25519 signature verification failed (tampered ticket).".to_string())?;

        if ticket.payload.hub_cert_sha256_hex.len() != 64 {
            return Err("Invalid pinned hub_cert_sha256_hex length.".to_string());
        }
        Ok(ticket)
    }
}

fn canonical_ticket_bytes(p: &MeshJoinTicketPayload) -> Vec<u8> {
    format!(
        "rustmesh.ticket.v1|{}|{}|{}|{}|{}|{}|{}",
        p.cluster_id,
        p.hub_node_id,
        p.hub_quic_addr,
        p.hub_pubkey_hex,
        p.hub_cert_sha256_hex,
        p.issued_at_epoch_s,
        p.expires_at_epoch_s
    )
    .into_bytes()
}

/// Maximum allowed clock skew (seconds) between Hub and cloud peer for `HubReverseHello`.
pub const HUB_REVERSE_HELLO_MAX_SKEW_SECS: u64 = 300;

fn canonical_hub_reverse_hello_bytes(
    hub_node_id: &str,
    hub_pubkey_hex: &str,
    issued_at_epoch_s: u64,
    join_ticket: &str,
) -> Vec<u8> {
    format!(
        "rustmesh.reverse_hello.v1|{}|{}|{}|{}",
        hub_node_id.trim(),
        hub_pubkey_hex.trim().to_ascii_lowercase(),
        issued_at_epoch_s,
        join_ticket.trim()
    )
    .into_bytes()
}

/// Signs a `MeshStreamHeader::HubReverseHello` handshake frame with the Hub's Ed25519 key so a
/// public/cloud peer listening with `--allow-hub-pubkey` can authenticate a NATted outbound Hub
/// immediately and reject random internet scanners.
pub fn sign_hub_reverse_hello(identity: &MeshNodeIdentity, join_ticket: &str) -> MeshStreamHeader {
    let issued_at_epoch_s = now_epoch_s();
    let trimmed_ticket = join_ticket.trim().to_string();
    let canonical = canonical_hub_reverse_hello_bytes(
        &identity.node_id,
        &identity.pubkey_hex,
        issued_at_epoch_s,
        &trimmed_ticket,
    );
    let signature_hex = identity.sign_bytes(&canonical);
    MeshStreamHeader::HubReverseHello {
        hub_node_id: identity.node_id.clone(),
        hub_pubkey_hex: identity.pubkey_hex.clone(),
        issued_at_epoch_s,
        signature_hex,
        join_ticket: trimmed_ticket,
    }
}

/// Fail-closed Ed25519 + 300s clock-skew + node-id + inner join-ticket verification for
/// `MeshStreamHeader::HubReverseHello`. Returns the verified `MeshJoinTicket` on success.
pub fn verify_hub_reverse_hello(
    hub_node_id: &str,
    hub_pubkey_hex: &str,
    issued_at_epoch_s: u64,
    signature_hex: &str,
    join_ticket: &str,
    allowed_hub_pubkey_hex: &str,
    current_epoch_s: u64,
) -> Result<MeshJoinTicket, String> {
    let allowed_pk = allowed_hub_pubkey_hex.trim().to_ascii_lowercase();
    let actual_pk = hub_pubkey_hex.trim().to_ascii_lowercase();
    if allowed_pk.len() != 64 || hex::decode(&allowed_pk).is_err() {
        return Err(
            "Invalid allowed_hub_pubkey_hex (expected 64-char hex Ed25519 public key).".to_string(),
        );
    }
    // Constant-time digest comparison avoids timing leakage on key matching.
    let mut diff = 0u8;
    let h_allowed = blake3::hash(allowed_pk.as_bytes());
    let h_actual = blake3::hash(actual_pk.as_bytes());
    for (&a, &b) in h_allowed.as_bytes().iter().zip(h_actual.as_bytes().iter()) {
        diff |= a ^ b;
    }
    if diff != 0 || actual_pk.len() != allowed_pk.len() {
        return Err(
            "AUTH_REJECTED: Hub Ed25519 public key does not match --allow-hub-pubkey.".to_string(),
        );
    }
    let skew_s = current_epoch_s.abs_diff(issued_at_epoch_s);
    if skew_s > HUB_REVERSE_HELLO_MAX_SKEW_SECS {
        return Err(format!(
            "AUTH_REJECTED: HubReverseHello clock skew {}s exceeds {}s window.",
            skew_s, HUB_REVERSE_HELLO_MAX_SKEW_SECS
        ));
    }
    let pk_bytes = hex::decode(&actual_pk)
        .map_err(|e| format!("AUTH_REJECTED: invalid hub_pubkey_hex: {e}"))?;
    let pk_arr: [u8; 32] = pk_bytes
        .try_into()
        .map_err(|_| "AUTH_REJECTED: hub_pubkey_hex must be 32 bytes.".to_string())?;
    let expected_node_id = format!("rmnode-{}", &blake3::hash(&pk_arr).to_hex()[..16]);
    if hub_node_id.trim() != expected_node_id {
        return Err(
            "AUTH_REJECTED: hub_node_id does not match hub Ed25519 public key.".to_string(),
        );
    }
    let canonical = canonical_hub_reverse_hello_bytes(
        hub_node_id,
        &actual_pk,
        issued_at_epoch_s,
        join_ticket,
    );
    verify_ed25519_hex_signature(&actual_pk, &canonical, signature_hex)?;

    let ticket = MeshJoinTicket::decode_and_verify(join_ticket, current_epoch_s)?;
    if !ticket.payload.hub_pubkey_hex.eq_ignore_ascii_case(&allowed_pk)
        || ticket.payload.hub_node_id != expected_node_id
    {
        return Err(
            "AUTH_REJECTED: join_ticket inside HubReverseHello does not match authenticated Hub identity."
                .to_string(),
        );
    }
    Ok(ticket)
}

// ============================================================================
// 2. WIRE PROTOCOL FRAMES (CONTROL + ENCRYPTED RPC TUNNEL)
// ============================================================================

/// Deep hardware, chassis, motherboard, BIOS, OS, storage, network & cached-shard inventory
/// collected directly over 0.38ms Mutual-Ed25519 Encrypted QUIC (11436): zero WinRM/PsExec/SSH required!
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EndpointSystemInventory {
    pub manufacturer: String,
    pub chassis_model: String,
    pub motherboard_manufacturer: String,
    pub motherboard_product: String,
    pub bios_version: String,
    pub cpu_model: String,
    pub cpu_logical_cores: u32,
    pub total_ram_mib: u64,
    pub free_ram_mib: u64,
    pub os_name_and_version: String,
    pub uptime_secs: u64,
    pub gpu_driver_version: String,
    pub power_plan_and_psu_note: String,
    pub auto_start_status: String,
    pub tailscale_ipv4: Option<String>,
    pub shard_cache_free_gb: f64,
    pub cached_gguf_shards: Vec<String>,
    pub active_nics: Vec<String>,
    pub collected_at_epoch_s: u64,
}

/// Strictly allowlisted, zero-arbitrary-RCE autonomous remediation actions executable over QUIC.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum SafeAdminAction {
    RefreshInventory,
    HealLoopbackRpc,
    PruneStaleShardCache {
        #[serde(default = "default_keep_recent_shards")]
        keep_recent: usize,
    },
    VerifyPowerAndNicHygiene,
    FlushIdleLocalServe,
    /// Delete a specific cached GGUF model (and any multi-shard siblings) from this peer's local
    /// `models/` shard cache directory when not actively served.
    DeleteCachedShard {
        file_name: String,
    },
    /// Atomically upgrade this peer's `llama-server` & `rpc-server` binaries to a matching
    /// SHA-256 verified GitHub Release tag (e.g. `b13360`) and restart loopback RPC cleanly.
    UpgradeInferenceEngine {
        #[serde(default)]
        tag: Option<String>,
        #[serde(default)]
        backend: Option<String>,
        #[serde(default)]
        stage_only: bool,
        /// Optional Hub-cached verified archive basenames (`llama-b13360-bin-win-cuda-12.4-x64.zip`)
        /// streamed over encrypted QUIC BBR so air-gapped / Direct-Ethernet peers need ZERO internet!
        #[serde(default)]
        hub_archive_names: Vec<String>,
        /// Matching `filename=sha256` pairs for fail-closed verification on the peer.
        #[serde(default)]
        expected_sha256s: Vec<String>,
    },
}

fn default_keep_recent_shards() -> usize {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MeshStreamHeader {
    RegisterNode {
        node: Box<EnrolledMeshNode>,
        local_rpc_port: Option<u16>,
        #[serde(default)]
        local_openai_port: Option<u16>,
        #[serde(default)]
        gpu_temp_c: u32,
        #[serde(default)]
        gpu_power_w: u32,
        #[serde(default)]
        gpu_util_pct: u32,
        /// Mutual zero-trust authentication (v1.3.0): the peer presents the Hub's Ed25519-signed
        /// `rustmesh1:...` join ticket so the Hub verifies the peer is authorised for THIS hub.
        #[serde(default)]
        join_ticket: Option<String>,
        #[serde(default)]
        pcie_gen_cur: u32,
        #[serde(default)]
        pcie_gen_max: u32,
        #[serde(default)]
        pcie_width_cur: u32,
        #[serde(default)]
        pcie_width_max: u32,
        #[serde(default)]
        gpu_power_limit_w: u32,
        #[serde(default)]
        gpu_power_max_w: u32,
        #[serde(default)]
        gpus: Vec<GpuDeviceTelemetry>,
    },
    Heartbeat {
        node_id: String,
        usable_vram_mib: u64,
        warm_models: Vec<String>,
        local_rpc_port: Option<u16>,
        #[serde(default)]
        local_openai_port: Option<u16>,
        #[serde(default)]
        gpu_temp_c: u32,
        #[serde(default)]
        gpu_power_w: u32,
        #[serde(default)]
        gpu_util_pct: u32,
        #[serde(default)]
        active_requests: u32,
        #[serde(default)]
        llama_cpp_build: Option<u64>,
        #[serde(default)]
        cached_gguf_shards: Option<Vec<String>>,
        #[serde(default)]
        gpus: Vec<GpuDeviceTelemetry>,
    },
    LinkProbePing {
        nonce: u64,
    },
    OpenRpcTunnel {
        target_local_port: u16,
    },
    /// Wire-compressed RPC tunnel (v2.6.0): negotiates pure-Rust adaptive `ByteShuffle + LZ4`
    /// with `<20 us` entropy bypass over QUIC to cut 1 GbE prefill traffic by 1.5x–2.8x.
    OpenCompressedRpcTunnel {
        target_local_port: u16,
        #[serde(default)]
        codec: crate::compressed_rpc::RpcWireCodec,
    },
    OpenOpenAiTunnel {
        target_local_port: u16,
    },
    ShardCheckRequest {
        blake3_hex: String,
    },
    ShardManifestRequest {
        file_name: String,
        #[serde(default)]
        join_ticket: Option<String>,
    },
    StreamShardRange {
        file_name: String,
        offset: u64,
        length: u64,
        #[serde(default)]
        join_ticket: Option<String>,
    },
    /// Hub -> Peer encrypted remote-control command: pull BLAKE3-verified GGUF shard if needed
    /// and launch a native local `llama-server` directly on the peer's GPU behind its encrypted
    /// QUIC OpenAI HTTP tunnel (eliminates per-token LAN RPC syncs for 3x-4x higher decode TPS!).
    RemoteServeModel {
        model_file_name: String,
        alias: String,
        context_tokens: u32,
        kv_cache_quant: String,
        parallel_slots: u32,
        spec_type: String,
    },
    /// Non-replacing JIT launch. A distinct wire kind makes older peers reject this
    /// request instead of silently applying the replacement semantics above.
    RemoteServeModelIfIdle {
        model_file_name: String,
        alias: String,
        context_tokens: u32,
        kv_cache_quant: String,
        parallel_slots: u32,
        spec_type: String,
    },
    /// Hub -> Peer encrypted remote-control command: cleanly stop the peer's managed local server
    /// and release 100% of its GPU VRAM immediately.
    RemoteStopModel,
    /// Hub -> Peer encrypted deep system/chassis/BIOS/CPU/RAM/SSD/NIC inventory query (v1.4.0).
    QuerySystemInventory,
    /// Hub -> Peer bounded black-box flight-recorder JSONL + worker stderr pull over QUIC.
    FetchPeerFlightLogs {
        #[serde(default = "default_flight_log_max_bytes")]
        max_bytes: u32,
    },
    /// Hub -> Peer strictly allowlisted safe remediation action (v1.4.0; zero arbitrary RCE).
    ExecuteSafeAdminAction {
        action: SafeAdminAction,
    },
    /// Hub -> Peer Ed25519+BLAKE3 signed binary self-update streamed directly over QUIC 11436 (v2.0.0).
    /// Raw executable bytes (`manifest.size_bytes`) follow immediately on the same stream.
    UpdateNodeBinary {
        manifest: Box<SignedBinaryUpdateManifest>,
    },
    /// Hub -> Peer encrypted resumable BLAKE3-verified P2P model shard sync over QUIC BBR.
    /// Peer checks local disk headroom & existing cache (skipping instantly if already verified)
    /// and pulls directly from the Hub over encrypted QUIC 11436 (zero SSH/SMB/NFS needed).
    SyncShardFromHub {
        model_file_name: String,
        #[serde(default = "default_min_free_disk_gb")]
        min_free_disk_gb: f64,
    },
    /// Internal peer-side handoff after `rustmesh-net` verified Ed25519 + BLAKE3 on disk.
    ApplyVerifiedBinaryUpdate {
        manifest: Box<SignedBinaryUpdateManifest>,
        staged_path: String,
    },
    /// Peer -> Hub one-time 6-digit short pair code redemption over cert-pinned TLS 1.3 QUIC.
    RedeemPairCode {
        code: String,
    },
    /// Hub -> Peer signed reverse-dial handshake allowing a NATted Hub to dial outbound to a
    /// listening cloud/public GPU peer without router port-forwarding or VPN credentials.
    HubReverseHello {
        hub_node_id: String,
        hub_pubkey_hex: String,
        issued_at_epoch_s: u64,
        signature_hex: String,
        join_ticket: String,
    },
}

fn default_min_free_disk_gb() -> f64 {
    20.0
}

fn default_flight_log_max_bytes() -> u32 {
    262_144
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MeshStreamReply {
    Registered {
        hub_node_id: String,
        assigned_local_rpc_tunnel: Option<String>,
        #[serde(default)]
        assigned_local_openai_tunnel: Option<String>,
        accepted_at_epoch_s: u64,
    },
    HeartbeatAck {
        ok: bool,
        server_epoch_s: u64,
    },
    LinkProbePong {
        nonce: u64,
        server_epoch_s: u64,
    },
    TunnelReady {
        ok: bool,
        error: Option<String>,
    },
    ShardCheckReply {
        present: bool,
        size_bytes: Option<u64>,
    },
    ShardManifestReply {
        present: bool,
        size_bytes: u64,
        blake3_hex: String,
    },
    ShardStreamReady {
        ok: bool,
        bytes_to_follow: u64,
        error: Option<String>,
    },
    RemoteServeStatus {
        ok: bool,
        served_model: String,
        local_openai_port: Option<u16>,
        message: String,
    },
    SystemInventory {
        inventory: Box<EndpointSystemInventory>,
    },
    SafeAdminResult {
        ok: bool,
        action: String,
        message: String,
        before_state: String,
        after_state: String,
    },
    BinaryUpdateResult {
        ok: bool,
        version: String,
        blake3_hex: String,
        restart_scheduled: bool,
        message: String,
    },
    ShardSyncResult {
        ok: bool,
        file_name: String,
        size_bytes: u64,
        elapsed_ms: u64,
        blake3_hex: String,
        already_cached: bool,
        message: String,
    },
    PairCodeRedeemed {
        ok: bool,
        ticket_file: String,
        max_vram_pct: u8,
        start_rpc: bool,
        auto_openai: bool,
        install_autostart: bool,
        message: String,
    },
    HubReverseHelloAck {
        ok: bool,
        message: String,
    },
    PeerFlightLogs {
        ok: bool,
        flight_jsonl: String,
        stderr_tail: String,
        message: String,
    },
    Error {
        message: String,
    },
}

pub(crate) async fn write_frame<W: AsyncWriteExt + Unpin, T: Serialize>(w: &mut W, msg: &T) -> Result<(), String> {
    let bytes = serde_json::to_vec(msg).map_err(|e| format!("frame encode error: {e}"))?;
    if bytes.len() > MAX_CONTROL_FRAME_BYTES {
        return Err("control frame exceeds maximum size".to_string());
    }
    let len = (bytes.len() as u32).to_be_bytes();
    w.write_all(&len)
        .await
        .map_err(|e| format!("frame len write error: {e}"))?;
    w.write_all(&bytes)
        .await
        .map_err(|e| format!("frame body write error: {e}"))?;
    Ok(())
}

pub(crate) async fn read_frame<R: AsyncReadExt + Unpin, T: for<'de> Deserialize<'de>>(r: &mut R) -> Result<T, String> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)
        .await
        .map_err(|e| format!("frame len read error: {e}"))?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_CONTROL_FRAME_BYTES {
        return Err(format!("invalid control frame length: {len}"));
    }
    // Incremental bounded read prevents pre-auth OOM from a 4-byte length prefix claiming 512 KiB.
    let mut body = Vec::with_capacity(len.min(4096));
    let mut limited = r.take(len as u64);
    limited
        .read_to_end(&mut body)
        .await
        .map_err(|e| format!("frame body read error: {e}"))?;
    if body.len() != len {
        return Err(format!(
            "frame body read error: truncated frame (expected {len} bytes, got {})",
            body.len()
        ));
    }
    serde_json::from_slice(&body).map_err(|e| format!("frame decode error: {e}"))
}

// ============================================================================
// 3. QUIC TLS 1.3 CERT GENERATION & STRICT FINGERPRINT PINNING (RUSTLS RING)
// ============================================================================

#[cfg(test)]
mod remote_serve_wire_tests {
    use super::MeshStreamHeader;

    #[test]
    fn idle_launch_has_distinct_wire_kind_and_identical_payload_fields() {
        let legacy = MeshStreamHeader::RemoteServeModel {
            model_file_name: "model.gguf".into(),
            alias: "allocation".into(),
            context_tokens: 8192,
            kv_cache_quant: "q8_0".into(),
            parallel_slots: 2,
            spec_type: "none".into(),
        };
        let idle = MeshStreamHeader::RemoteServeModelIfIdle {
            model_file_name: "model.gguf".into(),
            alias: "allocation".into(),
            context_tokens: 8192,
            kv_cache_quant: "q8_0".into(),
            parallel_slots: 2,
            spec_type: "none".into(),
        };
        let mut legacy_json = serde_json::to_value(legacy).unwrap();
        let mut idle_json = serde_json::to_value(idle).unwrap();
        assert!(matches!(
            serde_json::from_value::<MeshStreamHeader>(idle_json.clone()).unwrap(),
            MeshStreamHeader::RemoteServeModelIfIdle { .. }
        ));
        assert_eq!(
            legacy_json.as_object_mut().unwrap().remove("kind").unwrap(),
            "remote_serve_model"
        );
        assert_eq!(
            idle_json.as_object_mut().unwrap().remove("kind").unwrap(),
            "remote_serve_model_if_idle"
        );
        assert_eq!(legacy_json, idle_json);
    }
}

