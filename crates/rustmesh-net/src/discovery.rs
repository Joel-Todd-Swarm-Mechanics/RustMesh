//! Zero-Config LAN UDP Multicast Discovery Beacons & Content-Addressed BLAKE3 Shard Hashing.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::path::Path;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::net::UdpSocket;

use crate::{now_epoch_s, RUSTMESH_LAN_DISCOVERY_PORT, RUSTMESH_LAN_MULTICAST_ADDR};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanDiscoveryBeacon {
    pub magic: String,
    pub cluster_id: String,
    pub hub_node_id: String,
    pub hub_quic_port: u16,
    pub hub_cert_sha256_hex: String,
    pub emitted_at_epoch_s: u64,
    #[serde(default)]
    pub hub_pubkey_hex: String,
    #[serde(default)]
    pub signature_hex: String,
}

fn canonical_beacon_bytes(b: &LanDiscoveryBeacon) -> Vec<u8> {
    format!(
        "{}|{}|{}|{}|{}|{}",
        b.magic,
        b.cluster_id,
        b.hub_node_id,
        b.hub_quic_port,
        b.hub_cert_sha256_hex.to_ascii_lowercase(),
        b.emitted_at_epoch_s
    )
    .into_bytes()
}

impl LanDiscoveryBeacon {
    pub fn sign_with(&mut self, signer: &crate::MeshNodeIdentity) {
        self.hub_pubkey_hex = signer.pubkey_hex.clone();
        let msg = canonical_beacon_bytes(self);
        self.signature_hex = signer.sign_bytes(&msg);
    }

    pub fn verify_signed_identity(&self) -> bool {
        if self.hub_pubkey_hex.trim().is_empty() || self.signature_hex.trim().is_empty() {
            return false;
        }
        let Ok(pk_bytes) = hex::decode(self.hub_pubkey_hex.trim()) else {
            return false;
        };
        if pk_bytes.len() != 32 {
            return false;
        }
        let expected_node_id = format!("rmnode-{}", &blake3::hash(&pk_bytes).to_hex()[..16]);
        if self.hub_node_id != expected_node_id {
            return false;
        }
        let msg = canonical_beacon_bytes(self);
        crate::verify_ed25519_hex_signature(&self.hub_pubkey_hex, &msg, &self.signature_hex)
            .is_ok()
    }
}

pub fn spawn_lan_beacon_broadcaster(
    cluster_id: String,
    hub_node_id: String,
    hub_quic_port: u16,
    hub_cert_sha256_hex: String,
) {
    spawn_signed_lan_beacon_broadcaster(
        cluster_id,
        hub_node_id,
        hub_quic_port,
        hub_cert_sha256_hex,
        None,
    );
}

pub fn spawn_signed_lan_beacon_broadcaster(
    cluster_id: String,
    hub_node_id: String,
    hub_quic_port: u16,
    hub_cert_sha256_hex: String,
    signer: Option<crate::MeshNodeIdentity>,
) {
    tokio::spawn(async move {
        let sock = match UdpSocket::bind("0.0.0.0:0").await {
            Ok(s) => s,
            Err(_) => return,
        };
        let dest = SocketAddrV4::new(RUSTMESH_LAN_MULTICAST_ADDR, RUSTMESH_LAN_DISCOVERY_PORT);
        let mut interval = tokio::time::interval(Duration::from_secs(3));
        loop {
            interval.tick().await;
            let mut beacon = LanDiscoveryBeacon {
                magic: "RUSTMESH_LAN_V1".to_string(),
                cluster_id: cluster_id.clone(),
                hub_node_id: hub_node_id.clone(),
                hub_quic_port,
                hub_cert_sha256_hex: hub_cert_sha256_hex.clone(),
                emitted_at_epoch_s: now_epoch_s(),
                hub_pubkey_hex: String::new(),
                signature_hex: String::new(),
            };
            if let Some(ref id) = signer {
                beacon.sign_with(id);
            }
            if let Ok(bytes) = serde_json::to_vec(&beacon) {
                let _ = sock.send_to(&bytes, dest).await;
            }
        }
    });
}

pub async fn listen_for_lan_beacons(timeout: Duration) -> Vec<(SocketAddr, LanDiscoveryBeacon)> {
    let mut found = BTreeMap::<String, (SocketAddr, LanDiscoveryBeacon)>::new();
    let sock = match UdpSocket::bind(("0.0.0.0", RUSTMESH_LAN_DISCOVERY_PORT)).await {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let _ = sock.join_multicast_v4(RUSTMESH_LAN_MULTICAST_ADDR, Ipv4Addr::UNSPECIFIED);
    let allow_unsigned =
        std::env::var("RUSTMESH_ALLOW_UNSIGNED_LAN_BEACON").as_deref() == Ok("1");
    let deadline = Instant::now() + timeout;
    let mut buf = [0u8; 4096];
    while Instant::now() < deadline {
        let rem = deadline.saturating_duration_since(Instant::now());
        match tokio::time::timeout(rem, sock.recv_from(&mut buf)).await {
            Ok(Ok((n, src))) => {
                if let Ok(beacon) = serde_json::from_slice::<LanDiscoveryBeacon>(&buf[..n]) {
                    if beacon.magic != "RUSTMESH_LAN_V1" {
                        continue;
                    }
                    let now = now_epoch_s();
                    if beacon.emitted_at_epoch_s.abs_diff(now) > 300 {
                        continue;
                    }
                    let unsigned_allowed = allow_unsigned
                        && beacon.hub_pubkey_hex.is_empty()
                        && beacon.signature_hex.is_empty();
                    if !beacon.verify_signed_identity() && !unsigned_allowed {
                        continue;
                    }
                    found.insert(beacon.hub_node_id.clone(), (src, beacon));
                }
            }
            _ => break,
        }
    }
    found.into_values().collect()
}

// ============================================================================
// 7. BLAKE3 CONTENT-ADDRESSED MODEL SHARD VERIFICATION
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelShardDigest {
    pub file_name: String,
    pub size_bytes: u64,
    pub blake3_hex: String,
    #[serde(default)]
    pub bytes_transferred: u64,
}

/// Expands a multi-shard GGUF filename (`foo-00001-of-00003.gguf`) into its complete ordered
/// shard list (`00001..=00003`). Ordinary single-file GGUFs return a 1-element vec `[name]`.
pub fn expand_multishard_gguf_names(file_name: &str) -> Vec<String> {
    let trimmed = file_name.trim();
    let lower = trimmed.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return vec![trimmed.to_string()];
    }
    let stem = &trimmed[..trimmed.len() - 5];
    if let Some((prefix_and_idx, total_str)) = stem.rsplit_once("-of-") {
        if let Some((prefix, idx_str)) = prefix_and_idx.rsplit_once('-') {
            if idx_str.len() == 5
                && total_str.len() == 5
                && idx_str.chars().all(|c| c.is_ascii_digit())
                && total_str.chars().all(|c| c.is_ascii_digit())
            {
                if let Ok(total) = total_str.parse::<u32>() {
                    if (2..=64).contains(&total) {
                        return (1..=total)
                            .map(|i| format!("{prefix}-{i:05}-of-{total:05}.gguf"))
                            .collect();
                    }
                }
            }
        }
    }
    vec![trimmed.to_string()]
}

pub fn compute_file_blake3(path: &Path) -> Result<ModelShardDigest, String> {
    let mut file = File::open(path).map_err(|e| format!("Failed to open shard file: {e}"))?;
    let meta = file.metadata().map_err(|e| format!("metadata error: {e}"))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("shard read error: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(ModelShardDigest {
        file_name: path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("shard.gguf")
            .to_string(),
        size_bytes: meta.len(),
        blake3_hex: hasher.finalize().to_hex().to_string(),
        bytes_transferred: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_multishard_gguf_names_handles_sharded_and_single() {
        let single = expand_multishard_gguf_names("Qwen4-35B-A3B-IQ4_XS.gguf");
        assert_eq!(single, vec!["Qwen4-35B-A3B-IQ4_XS.gguf"]);

        let sharded = expand_multishard_gguf_names("DeepSeek-V4-Q4_K_M-00001-of-00003.gguf");
        assert_eq!(
            sharded,
            vec![
                "DeepSeek-V4-Q4_K_M-00001-of-00003.gguf",
                "DeepSeek-V4-Q4_K_M-00002-of-00003.gguf",
                "DeepSeek-V4-Q4_K_M-00003-of-00003.gguf",
            ]
        );
    }
}
