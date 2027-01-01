//! Connected peer registry, shard directory catalog, and Hub-to-peer admin/update RPC helpers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustmesh_core::{EnrolledMeshNode, GpuDeviceTelemetry, SignedBinaryUpdateManifest};
use serde::{Deserialize, Serialize};

use crate::protocol::{
    now_epoch_s, read_frame, write_frame, EndpointSystemInventory, MeshStreamHeader,
    MeshStreamReply, SafeAdminAction,
};
use crate::spawn_hub_loopback_tunnel;

/// Per-connection monotonic baseline. Never sent to peers or persisted.
#[derive(Debug, Clone, Default)]
pub struct QuicMeter {
    start: Option<(Instant, std::net::SocketAddr, u64, u64)>,
    tx: Option<(Instant, u64)>,
    rx: Option<(Instant, u64)>,
    flow_start: Option<(Instant, std::net::SocketAddr, u64, u64)>,
    flow: Option<[u64; 2]>,
    // Successful writes through this connection's model service tunnels.
    // No handshake, patrol, inventory, ACK, retransmit or shard-sync traffic.
    tunnel: Arc<[std::sync::atomic::AtomicU64; 2]>,
    tunnel_total: [u64; 2],
    tunnel_flow: Option<[u64; 2]>,
    interval_ms: Option<u64>,
    rpc_compression: Arc<crate::compressed_rpc::RpcCompressionCounters>,
}

impl QuicMeter {
    const TTL: Duration = Duration::from_secs(rustmesh_core::PEER_HEARTBEAT_STALE_SECS);
    const FLOW_INTERVAL: Duration = Duration::from_millis(250);

    // Independent from the bulk estimator. Reading live traffic more often
    // must not change the planner's transfer threshold or its history.
    fn sample_flow(&mut self, now: Instant, addr: std::net::SocketAddr, sent: u64, received: u64) {
        let next = Some((now, addr, sent, received));
        let totals = || self.tunnel.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
        if let Some((at, path, tx, rx)) = self.flow_start {
            let elapsed = now.duration_since(at);
            if path == addr && sent >= tx && received >= rx && elapsed <= Self::TTL {
                if elapsed < Self::FLOW_INTERVAL {
                    return;
                }
                self.flow = Some([sent - tx, received - rx].map(|n| (n as f64 / elapsed.as_secs_f64()) as u64));
                let current = totals();
                self.tunnel_flow = Some(std::array::from_fn(|i| {
                    (current[i].saturating_sub(self.tunnel_total[i]) as f64 / elapsed.as_secs_f64()) as u64
                }));
                self.tunnel_total = current;
                self.interval_ms = Some(elapsed.as_millis() as u64);
                self.flow_start = next;
                return;
            }
        }
        self.flow_start = next;
        self.flow = None;
        self.tunnel_total = totals();
        self.tunnel_flow = None;
        self.interval_ms = None;
    }

    pub(crate) fn tunnel_counters(&self) -> Arc<[std::sync::atomic::AtomicU64; 2]> {
        Arc::clone(&self.tunnel)
    }

    pub(crate) fn rpc_compression_counters(
        &self,
    ) -> Arc<crate::compressed_rpc::RpcCompressionCounters> {
        Arc::clone(&self.rpc_compression)
    }

    pub fn rpc_compression_snapshot(&self) -> crate::compressed_rpc::RpcCompressionSnapshot {
        self.rpc_compression.snapshot()
    }

    /// Hub TX and RX in the exact interval sampled for the wire counters.
    pub fn tunnel_sample(&self, now: Instant) -> Option<([u64; 2], [u64; 2], u64)> {
        self.directional_bytes_per_second(now)?;
        Some((self.tunnel_flow?, self.tunnel_total, self.interval_ms?))
    }

    fn sample(&mut self, addr: std::net::SocketAddr, sent: u64, received: u64) {
        let now = Instant::now();
        self.sample_flow(now, addr, sent, received);
        let next = Some((now, addr, sent, received));
        let Some((at, path, tx, rx)) = self.start else {
            self.start = next;
            return;
        };
        let elapsed = now.duration_since(at);
        if path != addr || sent < tx || received < rx || elapsed > Self::TTL {
            self.start = next;
            self.tx = None;
            self.rx = None;
            return;
        }
        if elapsed < Duration::from_millis(250) {
            return;
        }
        self.start = next;
        // Exclude sparse control traffic and small inference replies. A quiet
        // heartbeat neither overwrites nor prolongs a previous bulk sample.
        let record = |slot: &mut Option<(Instant, u64)>, bytes: u64| {
            if bytes >= 1024 * 1024 {
                *slot = Some((now, (8.0 * bytes as f64 / elapsed.as_secs_f64()) as u64));
            }
        };
        record(&mut self.tx, sent - tx);
        record(&mut self.rx, received - rx);
    }

    /// Latest hub transmit and receive rates, in bytes per second.
    pub fn directional_bytes_per_second(&self, now: Instant) -> Option<[u64; 2]> {
        let (start, ..) = self.flow_start?;
        self.flow.filter(|_| now.duration_since(start) < Duration::from_secs(2))
    }

    pub(crate) fn flow_at(&self, now: Instant) -> Option<u64> {
        self.directional_bytes_per_second(now).map(|[tx, rx]| tx.saturating_add(rx))
    }

    pub(crate) fn fresh_at(&self, now: Instant) -> rustmesh_core::QuicRates {
        let recent = |(at, bps)| (now.duration_since(at) < Self::TTL).then_some(bps);
        rustmesh_core::QuicRates {
            tx_bps: self.tx.and_then(recent),
            rx_bps: self.rx.and_then(recent),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectedPeerRecord {
    pub node: EnrolledMeshNode,
    pub remote_addr: String,
    #[serde(default)]
    pub connection_route: String,
    #[serde(default)]
    pub auth_verified: bool,
    pub local_rpc_tunnel_endpoint: Option<String>,
    pub local_openai_tunnel_base_url: Option<String>,
    pub remote_rpc_port: Option<u16>,
    pub remote_openai_port: Option<u16>,
    pub gpu_temp_c: u32,
    pub gpu_power_w: u32,
    pub gpu_util_pct: u32,
    #[serde(default)]
    pub pcie_gen_cur: u32,
    #[serde(default)]
    pub pcie_gen_max: u32,
    #[serde(default)]
    pub pcie_width_cur: u32,
    #[serde(default)]
    pub pcie_width_max: u32,
    #[serde(default)]
    pub gpu_power_limit_w: u32,
    #[serde(default)]
    pub gpu_power_max_w: u32,
    #[serde(default)]
    pub quic_cwnd_bytes: u64,
    /// Sender queue budget. The congestion window and wire rate are separate.
    #[serde(default)]
    pub quic_send_window_bytes: Option<u64>,
    #[serde(default)]
    pub quic_lost_packets: u64,
    pub quic_non_probe_packets: Option<u64>,
    pub quic_flow_bytes_per_second: Option<u64>,
    pub packet_loss_ratio: Option<f64>,
    #[serde(default)]
    pub quic_rates: rustmesh_core::QuicRates,
    #[serde(skip)]
    pub quic_meter: QuicMeter,
    #[serde(default)]
    pub quic_congestion_events: u64,
    #[serde(default)]
    pub quic_sent_bytes: u64,
    #[serde(default)]
    pub quic_recv_bytes: u64,
    #[serde(default)]
    pub rpc_compression: crate::compressed_rpc::RpcCompressionSnapshot,
    pub active_requests: u32,
    pub connected_at_epoch_s: u64,
    pub last_heartbeat_epoch_s: u64,
    #[serde(default)]
    pub last_tunnel_error: Option<String>,
    #[serde(default)]
    pub last_rpc_tunnel_error: Option<String>,
    #[serde(default)]
    pub last_http_tunnel_error: Option<String>,
    #[serde(default)]
    pub system_inventory: Option<EndpointSystemInventory>,
    #[serde(default)]
    pub llama_cpp_build: Option<u64>,
    #[serde(default)]
    pub gpus: Vec<GpuDeviceTelemetry>,
    #[serde(default)]
    pub heartbeat_age_s: u64,
    #[serde(default)]
    pub stale: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutboundPeerSpec {
    pub id: String,
    pub peer_addr: String,
    pub cert_pin_hex: String,
    #[serde(default)]
    pub label: String,
    #[serde(default = "now_epoch_s")]
    pub created_at_epoch_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutboundPeerStatus {
    pub id: String,
    pub peer_addr: String,
    pub cert_pin_hex: String,
    pub label: String,
    pub created_at_epoch_s: u64,
    pub connected: bool,
    pub connected_node_id: Option<String>,
    pub last_attempt_epoch_s: Option<u64>,
    pub last_connected_epoch_s: Option<u64>,
    pub last_error: Option<String>,
    pub reconnect_attempts: u64,
}

pub type PairCodeRedeemResult = Result<(String, u8, bool, bool, bool), String>;
pub type PairCodeRedeemFn = Arc<dyn Fn(&str, &str) -> PairCodeRedeemResult + Send + Sync>;
pub type RegistryChangeFn = Arc<dyn Fn() + Send + Sync>;
type ShardBlake3CacheKey = (PathBuf, u64, u64);
type ShardBlake3Cache = Arc<Mutex<BTreeMap<ShardBlake3CacheKey, String>>>;

type LoopbackListeners = Arc<Mutex<BTreeMap<(String, bool), std::net::SocketAddr>>>;
type FragmentedPaths = Arc<Mutex<BTreeMap<(String, std::net::IpAddr), Instant>>>;

#[derive(Clone)]
pub struct MeshHubRegistry {
    pub(crate) peers: Arc<Mutex<BTreeMap<String, ConnectedPeerRecord>>>,
    pub(crate) connections: Arc<Mutex<BTreeMap<String, quinn::Connection>>>,
    pub(crate) loopbacks: LoopbackListeners,
    pub(crate) authenticated_conns: Arc<Mutex<std::collections::BTreeSet<usize>>>,
    pub(crate) registered_conns: Arc<Mutex<BTreeMap<usize, String>>>,
    fragmented_paths: FragmentedPaths,
    shard_dir: Arc<Mutex<Option<PathBuf>>>,
    extra_shard_dirs: Arc<Mutex<Vec<PathBuf>>>,
    pub(crate) shard_blake3_cache: ShardBlake3Cache,
    pair_code_redeemer: Arc<Mutex<Option<PairCodeRedeemFn>>>,
    change_notifier: Arc<Mutex<Option<RegistryChangeFn>>>,
}

impl ConnectedPeerRecord {
    pub(crate) fn observe_transport(&mut self, conn: &quinn::Connection) {
        let stats = conn.stats();
        self.quic_cwnd_bytes = stats.path.cwnd;
        self.quic_lost_packets = stats.path.lost_packets;
        self.quic_congestion_events = stats.path.congestion_events;
        self.quic_sent_bytes = stats.udp_tx.bytes;
        self.quic_recv_bytes = stats.udp_rx.bytes;
        // Quinn counts MTU probes as sent, but excludes them from lost_packets.
        self.quic_non_probe_packets = stats.path.sent_packets
            .checked_sub(stats.path.sent_plpmtud_probes);
        self.packet_loss_ratio = self.quic_non_probe_packets
            .filter(|&sent| sent > 0 && sent >= stats.path.lost_packets)
            .map(|sent| stats.path.lost_packets as f64 / sent as f64);
        if self.auth_verified {
            self.quic_meter.sample(conn.remote_address(), stats.udp_tx.bytes, stats.udp_rx.bytes);
        }
    }

    pub(crate) fn service_port(&self, http: bool) -> Option<u16> {
        if http { self.remote_openai_port } else { self.remote_rpc_port }
    }

    pub(crate) fn update_tunnel_error(&mut self, http: bool, err: Option<String>) -> bool {
        let slot = if http { &mut self.last_http_tunnel_error } else { &mut self.last_rpc_tunnel_error };
        if *slot == err {
            return false;
        }
        *slot = err;
        self.last_tunnel_error = self.last_rpc_tunnel_error.clone()
            .or_else(|| self.last_http_tunnel_error.clone());
        true
    }
}

impl Default for MeshHubRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshHubRegistry {
    pub fn new() -> Self {
        Self {
            peers: Arc::new(Mutex::new(BTreeMap::new())),
            connections: Arc::new(Mutex::new(BTreeMap::new())),
            loopbacks: Arc::new(Mutex::new(BTreeMap::new())),
            authenticated_conns: Arc::new(Mutex::new(std::collections::BTreeSet::new())),
            registered_conns: Arc::new(Mutex::new(BTreeMap::new())),
            fragmented_paths: Default::default(),
            shard_dir: Arc::new(Mutex::new(None)),
            extra_shard_dirs: Arc::new(Mutex::new(Vec::new())),
            shard_blake3_cache: Arc::new(Mutex::new(BTreeMap::new())),
            pair_code_redeemer: Arc::new(Mutex::new(None)),
            change_notifier: Arc::new(Mutex::new(None)),
        }
    }

    /// Registers a zero-allocation callback fired whenever a peer joins, updates its heartbeat,
    /// syncs inventory, changes warm models, or disconnects so WebSocket streams push instantly.
    pub fn set_change_notifier(&self, notifier: RegistryChangeFn) {
        let mut g = self
            .change_notifier
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *g = Some(notifier);
    }

    pub(crate) fn notify_changed(&self) {
        let cb = self
            .change_notifier
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(f) = cb {
            f();
        }
    }

    pub(crate) fn mark_conn_authenticated(&self, stable_id: usize) {
        self.authenticated_conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(stable_id);
    }

    pub(crate) fn is_conn_authenticated(&self, stable_id: usize) -> bool {
        self.authenticated_conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&stable_id)
    }

    /// Binds a QUIC connection (`stable_id`) to a single `node_id`. Returns `Ok(true)` on first
    /// registration, `Ok(false)` on same-node capability refresh, and `Err(())` if the connection
    /// attempts to register a second distinct `node_id`.
    pub(crate) fn check_or_bind_conn_node_id(
        &self,
        stable_id: usize,
        node_id: &str,
    ) -> Result<bool, ()> {
        let mut map = self
            .registered_conns
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        match map.get(&stable_id) {
            None => {
                map.insert(stable_id, node_id.to_string());
                Ok(true)
            }
            Some(existing) if existing == node_id => Ok(false),
            Some(_) => Err(()),
        }
    }

    // Only a verified peer on the same network path may consume a recovery hint.
    // Expire it after one WAN idle interval and never persist it across restarts.
    pub(crate) fn fragmented_path(&self, id: &str, addr: std::net::IpAddr, failed: bool) -> bool {
        let mut paths = self.fragmented_paths.lock().unwrap_or_else(|p| p.into_inner());
        let ttl = Duration::from_secs(crate::quic_transport_profile(true).max_idle_timeout_secs);
        paths.retain(|_, at| at.elapsed() < ttl);
        let key = (id.to_owned(), addr);
        if failed {
            paths.insert(key, Instant::now());
            true
        } else {
            paths.remove(&key).is_some()
        }
    }

    pub(crate) fn release_conn_tracking(&self, stable_id: usize) {
        self.authenticated_conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&stable_id);
        self.registered_conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&stable_id);
    }

    /// Use the transfer service's own root and symlink policy during admission.
    pub fn resolve_shard_path(&self, file_name: &str) -> Option<PathBuf> {
        crate::hub_tunnels::resolve_safe_shard_path(self, file_name)
    }

    pub fn node_id_for_conn(&self, stable_id: usize) -> Option<String> {
        self.registered_conns
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&stable_id)
            .cloned()
    }

    pub fn set_pair_code_redeemer(&self, redeemer: PairCodeRedeemFn) {
        let mut g = self
            .pair_code_redeemer
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *g = Some(redeemer);
    }

    pub fn redeem_pair_code(&self, code: &str, remote_ip: &str) -> PairCodeRedeemResult {
        let cb = self
            .pair_code_redeemer
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        match cb {
            Some(f) => f(code, remote_ip),
            None => Err("Short pair code redemption is not enabled on this Hub.".to_string()),
        }
    }

    pub fn set_shard_dir(&self, dir: PathBuf) {
        if !Self::is_safe_shard_directory(&dir) {
            return;
        }
        let mut g = self.shard_dir.lock().unwrap_or_else(|p| p.into_inner());
        *g = Some(dir);
    }

    /// Computes or returns the cached BLAKE3 hex digest for `path`, keyed by
    /// `(canonical_path, size_bytes, mtime_epoch_s)` so repeat WAN manifest lookups
    /// avoid re-hashing multi-GB GGUF shards on every request.
    pub fn cached_file_blake3(&self, path: &Path) -> Result<crate::ModelShardDigest, String> {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let meta = std::fs::metadata(&canon)
            .map_err(|e| format!("Failed reading metadata for '{}': {e}", canon.display()))?;
        let size_bytes = meta.len();
        let mtime_epoch_s = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let key = (canon.clone(), size_bytes, mtime_epoch_s);
        {
            let cache = self
                .shard_blake3_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(hex) = cache.get(&key) {
                return Ok(crate::ModelShardDigest {
                    file_name: canon
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("shard.gguf")
                        .to_string(),
                    size_bytes,
                    blake3_hex: hex.clone(),
                    bytes_transferred: 0,
                });
            }
        }
        let digest = crate::compute_file_blake3(&canon)?;
        if digest.size_bytes == size_bytes {
            let mut cache = self
                .shard_blake3_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            cache.retain(|(p, _, _), _| p != &canon);
            if cache.len() >= 512 {
                cache.clear();
            }
            cache.insert(key, digest.blake3_hex.clone());
        }
        Ok(digest)
    }

    pub fn is_safe_shard_directory(dir: &Path) -> bool {
        if !dir.is_dir() {
            return false;
        }
        let Ok(canon) = std::fs::canonicalize(dir) else {
            return false;
        };
        if canon.parent().is_none() {
            return false;
        }
        if canon.join("hub_identity.key").exists()
            || canon.join("rbac_tokens.json").exists()
            || canon.join("hub_tls_key.der").exists()
            || canon.join("id_ed25519").exists()
        {
            return false;
        }
        for comp in canon.components() {
            if let std::path::Component::Normal(os) = comp {
                let low = os.to_string_lossy().to_ascii_lowercase();
                if matches!(
                    low.as_str(),
                    ".ssh" | ".aws" | ".gnupg" | ".kube" | "etc" | "system32" | "syswow64"
                ) {
                    return false;
                }
            }
        }
        true
    }

    pub fn add_shard_dir(&self, dir: PathBuf) {
        if !Self::is_safe_shard_directory(&dir) {
            return;
        }
        let mut g = self.extra_shard_dirs.lock().unwrap_or_else(|p| p.into_inner());
        if !g.iter().any(|p| Self::same_dir_path(p, &dir)) {
            g.push(dir);
        }
    }

    fn normalize_dir_path_str(p: &Path, case_insensitive: bool) -> String {
        let s = p.display().to_string().replace('\\', "/");
        let trimmed = if s == "/" {
            "/".to_string()
        } else {
            s.trim_end_matches('/').to_string()
        };
        if case_insensitive {
            trimmed.to_ascii_lowercase()
        } else {
            trimmed
        }
    }

    pub fn same_dir_path_with_case(a: &Path, b: &Path, case_insensitive: bool) -> bool {
        if a == b {
            return true;
        }
        if case_insensitive == cfg!(target_os = "windows") {
            if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
                if ca == cb {
                    return true;
                }
            }
        }
        Self::normalize_dir_path_str(a, case_insensitive)
            == Self::normalize_dir_path_str(b, case_insensitive)
    }

    pub fn same_dir_path(a: &Path, b: &Path) -> bool {
        Self::same_dir_path_with_case(a, b, cfg!(target_os = "windows"))
    }

    pub fn is_same_or_sub_dir_with_case(
        child: &Path,
        parent: &Path,
        case_insensitive: bool,
    ) -> bool {
        if Self::same_dir_path_with_case(child, parent, case_insensitive) {
            return true;
        }
        if case_insensitive == cfg!(target_os = "windows") {
            if let (Ok(cc), Ok(cp)) = (std::fs::canonicalize(child), std::fs::canonicalize(parent)) {
                if cc.starts_with(&cp) {
                    return true;
                }
            }
        }
        let nc = Self::normalize_dir_path_str(child, case_insensitive);
        let np = Self::normalize_dir_path_str(parent, case_insensitive);
        if np.is_empty() || np == "/" {
            return np == "/" && nc.starts_with('/') && nc.len() > 1;
        }
        nc.starts_with(&format!("{np}/"))
    }

    /// Returns `true` when `child` is the same directory as `parent` or a descendant inside `parent`.
    pub fn is_same_or_sub_dir(child: &Path, parent: &Path) -> bool {
        Self::is_same_or_sub_dir_with_case(child, parent, cfg!(target_os = "windows"))
    }

    pub fn remove_shard_dir(&self, dir: &Path) -> bool {
        let mut removed = false;
        {
            let mut extra = self.extra_shard_dirs.lock().unwrap_or_else(|p| p.into_inner());
            let before = extra.len();
            extra.retain(|p| !Self::is_same_or_sub_dir(p, dir));
            if extra.len() != before {
                removed = true;
            }
        }
        let mut primary = self.shard_dir.lock().unwrap_or_else(|p| p.into_inner());
        if primary.as_ref().is_some_and(|p| Self::is_same_or_sub_dir(p, dir)) {
            removed = true;
            let next_primary = self
                .extra_shard_dirs
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .iter()
                .find(|p| p.is_dir())
                .cloned();
            *primary = next_primary;
        }
        removed
    }

    pub fn extra_shard_dirs(&self) -> Vec<PathBuf> {
        let mut g = self.extra_shard_dirs.lock().unwrap_or_else(|p| p.into_inner());
        g.retain(|p| p.is_dir());
        g.clone()
    }

    pub fn prune_missing_shard_dirs(&self) {
        let snapshot: Vec<PathBuf> = self
            .extra_shard_dirs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let missing: Vec<PathBuf> = snapshot.into_iter().filter(|p| !p.is_dir()).collect();
        if !missing.is_empty() {
            let mut g = self.extra_shard_dirs.lock().unwrap_or_else(|p| p.into_inner());
            g.retain(|p| !missing.iter().any(|m| m == p));
        }
    }

    pub fn shard_dir(&self) -> Option<PathBuf> {
        self.shard_dir.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub fn shard_dirs(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        if let Some(primary) = self.shard_dir() {
            if primary.is_dir() {
                out.push(primary);
            }
        }
        let extra_snapshot: Vec<PathBuf> = self
            .extra_shard_dirs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let mut missing = Vec::new();
        for d in extra_snapshot {
            if d.is_dir() {
                if !out.iter().any(|p| p == &d) {
                    out.push(d);
                }
            } else {
                missing.push(d);
            }
        }
        if !missing.is_empty() {
            let mut extra = self.extra_shard_dirs.lock().unwrap_or_else(|p| p.into_inner());
            extra.retain(|d| !missing.iter().any(|m| m == d));
        }
        out
    }

    pub fn list_peers(&self) -> Vec<ConnectedPeerRecord> {
        let now = now_epoch_s();
        let mut guard = self.peers.lock().unwrap_or_else(|p| p.into_inner());
        let mut conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
        // Application heartbeats can lag QUIC traffic during large transfers.
        // allow up to 300s between app-level heartbeats while the QUIC connection is alive
        // so large multi-GB GGUF shard pulls NEVER evict an active healthy peer!
        guard.retain(|id, rec| {
            let Some(conn) = conns.get(id).filter(|c| c.close_reason().is_none()) else {
                return false;
            };
            let age = now.saturating_sub(rec.last_heartbeat_epoch_s);
            if rec.auth_verified && age <= rustmesh_core::PEER_HEARTBEAT_STALE_SECS
                && rec.quic_meter.flow_start.is_none_or(|(at, ..)| at.elapsed() >= QuicMeter::FLOW_INTERVAL)
            {
                let stats = conn.stats();
                rec.quic_sent_bytes = stats.udp_tx.bytes;
                rec.quic_recv_bytes = stats.udp_rx.bytes;
                rec.quic_meter.sample_flow(Instant::now(), conn.remote_address(), rec.quic_sent_bytes, rec.quic_recv_bytes);
            }
            age <= rustmesh_core::PEER_DISPLAY_TTL_SECS
        });
        // Prune dead connection handles so multi-hour reconnect churn never leaks Quinn handles.
        conns.retain(|id, c| c.close_reason().is_none() && guard.contains_key(id));
        guard
            .values()
            .map(|orig| {
                let mut rec = orig.clone();
                rec.heartbeat_age_s = now.saturating_sub(rec.last_heartbeat_epoch_s);
                rec.stale = rec.heartbeat_age_s > rustmesh_core::PEER_HEARTBEAT_STALE_SECS;
                if rec.auth_verified && !rec.stale {
                    let at = Instant::now();
                    rec.quic_rates = rec.quic_meter.fresh_at(at);
                    rec.quic_flow_bytes_per_second = rec.quic_meter.flow_at(at);
                }
                rec.rpc_compression = rec.quic_meter.rpc_compression_snapshot();
                if rec.gpus.is_empty() && rec.node.total_vram_or_uma_mib > 0 {
                    let total = rec.node.total_vram_or_uma_mib;
                    let free = rec.node.usable_vram_mib.min(total);
                    let used = total.saturating_sub(free);
                    let util_mem = ((used.saturating_mul(100)) / total) as u32;
                    let driver_version = rec
                        .system_inventory
                        .as_ref()
                        .map(|inv| inv.gpu_driver_version.clone())
                        .unwrap_or_default();
                    rec.gpus = vec![GpuDeviceTelemetry {
                        index: 0,
                        name: rec.node.gpu_model.clone(),
                        vendor: rec.node.accelerator_vendor.clone(),
                        architecture: String::new(),
                        total_vram_mib: total,
                        used_vram_mib: used,
                        free_vram_mib: free,
                        wddm_safe_mib: free,
                        temperature_c: rec.gpu_temp_c,
                        power_draw_w: rec.gpu_power_w,
                        power_limit_w: rec.gpu_power_limit_w,
                        utilization_gpu_pct: rec.gpu_util_pct,
                        utilization_mem_pct: util_mem,
                        pcie_gen: rec.pcie_gen_cur,
                        pcie_width: rec.pcie_width_cur,
                        driver_version,
                        thermal_throttling: rec.gpu_temp_c >= 84,
                    }];
                }
                rec
            })
            .collect()
    }

    /// Commands an enrolled peer over encrypted QUIC 11436 to pull and BLAKE3-verify a GGUF model
    /// shard directly from this Hub (skips instantly if already cached with matching BLAKE3 digest).
    pub async fn sync_shard_to_peer(
        &self,
        node_id: &str,
        model_file_name: String,
        min_free_disk_gb: f64,
    ) -> Result<(u64, u64, String, bool, String), String> {
        let conn = {
            let conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
            conns
                .get(node_id)
                .cloned()
                .ok_or_else(|| format!("Peer '{node_id}' is not connected."))?
        };
        if conn.close_reason().is_some() {
            return Err(format!("Peer '{node_id}' QUIC connection is closed."));
        }
        let (mut q_send, mut q_recv) = conn
            .open_bi()
            .await
            .map_err(|e| format!("Failed to open QUIC sync stream to '{node_id}': {e}"))?;
        write_frame(
            &mut q_send,
            &MeshStreamHeader::SyncShardFromHub {
                model_file_name: model_file_name.clone(),
                min_free_disk_gb: min_free_disk_gb.clamp(5.0, 200.0),
            },
        )
        .await?;
        let _ = q_send.finish();

        let reply: MeshStreamReply =
            tokio::time::timeout(Duration::from_secs(1200), read_frame(&mut q_recv))
                .await
                .map_err(|_| {
                    format!("Timed out waiting for peer '{node_id}' to sync '{model_file_name}' (1200s).")
                })??;
        match reply {
            MeshStreamReply::ShardSyncResult {
                ok: true,
                size_bytes,
                elapsed_ms,
                blake3_hex,
                already_cached,
                message,
                ..
            } => Ok((size_bytes, elapsed_ms, blake3_hex, already_cached, message)),
            MeshStreamReply::ShardSyncResult {
                ok: false, message, ..
            } => Err(message),
            MeshStreamReply::Error { message } => Err(message),
            other => Err(format!("Unexpected peer shard sync reply: {other:?}")),
        }
    }

    pub fn enrolled_nodes(&self) -> Vec<EnrolledMeshNode> {
        self.list_peers()
            .into_iter()
            .filter(|p| p.auth_verified)
            .map(|p| p.node)
            .collect()
    }

    pub fn update_peer_llama_build(&self, node_id: &str, build: Option<u64>) {
        let mut guard = self.peers.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(rec) = guard.get_mut(node_id) {
            rec.llama_cpp_build = build;
        }
    }

    pub fn rpc_tunnel_endpoints(&self) -> Vec<String> {
        self.list_peers()
            .into_iter()
            .filter(|p| p.auth_verified && p.last_rpc_tunnel_error.is_none())
            .filter_map(|p| p.local_rpc_tunnel_endpoint)
            .collect()
    }

    // Keep the peer and session check in one critical section. Never hold either
    // lock while awaiting QUIC I/O or notifying a subscriber.
    pub(crate) fn with_current_peer<T>(
        &self,
        node_id: &str,
        conn: &quinn::Connection,
        update: impl FnOnce(&mut ConnectedPeerRecord) -> T,
    ) -> Option<T> {
        let mut peers = self.peers.lock().unwrap_or_else(|p| p.into_inner());
        let conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
        if conns.get(node_id)?.stable_id() != conn.stable_id() || conn.close_reason().is_some() {
            return None;
        }
        Some(update(peers.get_mut(node_id)?))
    }

    pub(crate) fn record_tunnel_result(
        &self,
        node_id: &str,
        conn: &quinn::Connection,
        http: bool,
        port: u16,
        error: Option<String>,
    ) {
        let changed = self.with_current_peer(node_id, conn, |rec| {
            if !rec.auth_verified || rec.service_port(http) != Some(port) {
                return false;
            }
            rec.update_tunnel_error(http, error)
        });
        if changed == Some(true) {
            self.notify_changed();
        }
    }

    pub fn set_tunnel_error(&self, node_id: &str, err: Option<String>) {
        self.set_service_tunnel_error(node_id, false, err);
    }

    /// Tracks RPC and OpenAI HTTP tunnel errors independently so an HTTP probe
    /// never masks an RPC failure (or vice versa), while keeping `last_tunnel_error` as summary.
    pub fn set_service_tunnel_error(&self, node_id: &str, is_openai_http: bool, err: Option<String>) {
        let changed = self.peers.lock().unwrap_or_else(|p| p.into_inner())
            .get_mut(node_id).is_some_and(|rec| rec.update_tunnel_error(is_openai_http, err));
        if changed {
            self.notify_changed();
        }
    }

    pub fn openai_tunnel_peers(&self) -> Vec<(String, String, ConnectedPeerRecord)> {
        self.list_peers()
            .into_iter()
            .filter(|p| p.auth_verified)
            .filter_map(|p| {
                let url = p.local_openai_tunnel_base_url.clone()?;
                Some((p.node.node_id.clone(), url, p))
            })
            .collect()
    }

    /// Commands an enrolled peer over its authenticated QUIC TLS 1.3 connection to pull (if not
    /// already cached locally) and serve a GGUF model natively on its own GPU, then dynamically
    /// attaches an encrypted localhost OpenAI HTTP tunnel on the hub (zero LAN RPC token hops!).
    #[allow(clippy::too_many_arguments)]
    pub async fn remote_serve_model_on_peer(
        &self,
        node_id: &str,
        model_file_name: String,
        alias: String,
        context_tokens: u32,
        kv_cache_quant: String,
        parallel_slots: u32,
        spec_type: String,
    ) -> Result<(String, Option<String>, String), String> {
        self.request_peer_model(node_id, MeshStreamHeader::RemoteServeModel {
            model_file_name, alias, context_tokens, kv_cache_quant, parallel_slots, spec_type,
        }).await
    }

    /// A distinct command prevents older peers from ignoring a no-replace flag.
    #[allow(clippy::too_many_arguments)]
    pub async fn remote_serve_model_if_idle_on_peer(
        &self,
        node_id: &str,
        model_file_name: String,
        alias: String,
        context_tokens: u32,
        kv_cache_quant: String,
        parallel_slots: u32,
        spec_type: String,
    ) -> Result<(String, Option<String>, String), String> {
        self.request_peer_model(node_id, MeshStreamHeader::RemoteServeModelIfIdle {
            model_file_name, alias, context_tokens, kv_cache_quant, parallel_slots, spec_type,
        }).await
    }

    async fn request_peer_model(
        &self, node_id: &str, header: MeshStreamHeader,
    ) -> Result<(String, Option<String>, String), String> {
        let idle_only = matches!(header, MeshStreamHeader::RemoteServeModelIfIdle { .. });
        let conn = {
            let conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
            conns
                .get(node_id)
                .cloned()
                .ok_or_else(|| format!("Peer '{node_id}' is not connected."))?
        };
        if conn.close_reason().is_some() {
            return Err(format!("Peer '{node_id}' QUIC connection is closed."));
        }

        let (mut q_send, mut q_recv) = tokio::time::timeout(Duration::from_secs(15), conn.open_bi())
            .await
            .map_err(|_| "Timed out opening peer control stream")?
            .map_err(|e| format!("Failed to open QUIC control stream to '{node_id}': {e}"))?;
        if self.with_current_peer(node_id, &conn, |rec| {
            rec.auth_verified && (!idle_only || (rec.active_requests == 0
                && rec.node.warm_models.is_empty() && rec.remote_openai_port.is_none()
                && now_epoch_s().saturating_sub(rec.last_heartbeat_epoch_s)
                    <= rustmesh_core::PEER_HEARTBEAT_STALE_SECS))
        }) != Some(true) {
            return Err("Peer session changed, busy or unauthorised".into());
        }
        tokio::time::timeout(Duration::from_secs(15), write_frame(&mut q_send, &header))
            .await.map_err(|_| "Timed out sending peer control request")??;
        let _ = q_send.finish();

        let reply: MeshStreamReply =
            tokio::time::timeout(Duration::from_secs(240), read_frame(&mut q_recv))
                .await
                .map_err(|_| {
                    format!("Timed out waiting for peer '{node_id}' to pull & load model (240s).")
                })??;

        match reply {
            MeshStreamReply::RemoteServeStatus {
                ok: true,
                served_model,
                local_openai_port,
                message,
            } => {
                let attached_url = self.with_current_peer(node_id, &conn, |rec| {
                    if !rec.auth_verified {
                        return Err("Unauthenticated remote service".to_owned());
                    }
                    if let Some(remote_port) = local_openai_port {
                        let addr = spawn_hub_loopback_tunnel(true, self.clone(), node_id.to_string())?;
                        rec.last_heartbeat_epoch_s = now_epoch_s();
                        if rec.remote_openai_port != Some(remote_port) {
                            rec.update_tunnel_error(true, None);
                        }
                        rec.remote_openai_port = Some(remote_port);
                        rec.local_openai_tunnel_base_url = Some(format!("http://{addr}/v1"));
                        if !rec.node.warm_models.iter().any(|m| m == &served_model) {
                            rec.node.warm_models.push(served_model.clone());
                        }
                        return Ok(rec.local_openai_tunnel_base_url.clone());
                    }
                    Ok(None)
                }).ok_or("Remote service session changed during startup")??;
                self.notify_changed();
                Ok((served_model, attached_url, message))
            }
            MeshStreamReply::RemoteServeStatus {
                ok: false, message, ..
            } => Err(format!("Peer '{node_id}' refused remote serve: {message}")),
            other => Err(format!("Unexpected reply from '{node_id}': {other:?}")),
        }
    }

    /// Commands an enrolled peer over QUIC to stop its locally served model and release VRAM.
    pub async fn remote_stop_model_on_peer(&self, node_id: &str) -> Result<String, String> {
        let conn = {
            let conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
            conns
                .get(node_id)
                .cloned()
                .ok_or_else(|| format!("Peer '{node_id}' is not connected."))?
        };
        let (mut q_send, mut q_recv) = conn
            .open_bi()
            .await
            .map_err(|e| format!("Failed to open QUIC control stream to '{node_id}': {e}"))?;
        write_frame(&mut q_send, &MeshStreamHeader::RemoteStopModel).await?;
        let _ = q_send.finish();
        let reply: MeshStreamReply =
            tokio::time::timeout(Duration::from_secs(20), read_frame(&mut q_recv))
                .await
                .map_err(|_| format!("Timed out waiting for peer '{node_id}' to stop model."))??;
        match reply {
            MeshStreamReply::RemoteServeStatus { ok: true, message, .. } => {
                self.with_current_peer(node_id, &conn, |rec| {
                    rec.last_heartbeat_epoch_s = now_epoch_s();
                    rec.node.warm_models.clear();
                    rec.local_openai_tunnel_base_url = None;
                    rec.remote_openai_port = None;
                    rec.update_tunnel_error(true, None);
                    if rec.last_rpc_tunnel_error.as_deref()
                        == Some("peer_gpu_reserved_for_idle_model")
                    {
                        rec.update_tunnel_error(false, None);
                    }
                }).ok_or("Remote service session changed during stop")?;
                self.notify_changed();
                Ok(message)
            }
            MeshStreamReply::RemoteServeStatus { ok: false, message, .. } => Err(message),
            other => Err(format!("Unexpected stop reply from '{node_id}': {other:?}")),
        }
    }

    /// Queries deep hardware/chassis/motherboard/BIOS/CPU/RAM/SSD/NIC/cached-shards inventory from
    /// an enrolled peer directly over encrypted QUIC TLS 1.3 (zero WinRM/PsExec/WMI/SSH needed!).
    pub async fn query_peer_system_inventory(
        &self,
        node_id: &str,
    ) -> Result<EndpointSystemInventory, String> {
        let conn = {
            let conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
            conns
                .get(node_id)
                .cloned()
                .ok_or_else(|| format!("Peer '{node_id}' is not connected."))?
        };
        let (mut q_send, mut q_recv) = conn
            .open_bi()
            .await
            .map_err(|e| format!("Failed to open QUIC inventory stream to '{node_id}': {e}"))?;
        write_frame(&mut q_send, &MeshStreamHeader::QuerySystemInventory).await?;
        let _ = q_send.finish();
        let reply: MeshStreamReply =
            tokio::time::timeout(Duration::from_secs(15), read_frame(&mut q_recv))
                .await
                .map_err(|_| format!("Timed out awaiting system inventory from '{node_id}'."))??;
        match reply {
            MeshStreamReply::SystemInventory { inventory } => {
                let inv = *inventory;
                self.with_current_peer(node_id, &conn, |rec| {
                    rec.last_heartbeat_epoch_s = now_epoch_s();
                    rec.system_inventory = Some(inv.clone());
                }).ok_or("Peer session changed during inventory query")?;
                self.notify_changed();
                Ok(inv)
            }
            MeshStreamReply::Error { message } => Err(message),
            other => Err(format!("Unexpected inventory reply from '{node_id}': {other:?}")),
        }
    }

    /// Pulls a bounded tail of the peer's persisted `node-flight-recorder.jsonl` and
    /// `llama-server-stderr.log` over encrypted QUIC TLS 1.3 (zero SSH/WinRM needed).
    pub async fn fetch_peer_flight_logs(
        &self,
        node_id: &str,
        max_bytes: u32,
    ) -> Result<(String, String), String> {
        let conn = {
            let conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
            conns
                .get(node_id)
                .cloned()
                .ok_or_else(|| format!("Peer '{node_id}' is not connected."))?
        };
        let (mut q_send, mut q_recv) = conn
            .open_bi()
            .await
            .map_err(|e| format!("Failed to open QUIC flight-log stream to '{node_id}': {e}"))?;
        write_frame(
            &mut q_send,
            &MeshStreamHeader::FetchPeerFlightLogs {
                max_bytes: max_bytes.clamp(4_096, 360_000),
            },
        )
        .await?;
        let _ = q_send.finish();
        let reply: MeshStreamReply =
            tokio::time::timeout(Duration::from_secs(15), read_frame(&mut q_recv))
                .await
                .map_err(|_| format!("Timed out awaiting flight logs from '{node_id}'."))??;
        match reply {
            MeshStreamReply::PeerFlightLogs {
                ok: true,
                flight_jsonl,
                stderr_tail,
                ..
            } => Ok((flight_jsonl, stderr_tail)),
            MeshStreamReply::PeerFlightLogs {
                ok: false, message, ..
            } => Err(message),
            MeshStreamReply::Error { message } => Err(message),
            other => Err(format!("Unexpected flight-log reply from '{node_id}': {other:?}")),
        }
    }

    /// Capture the owner and every known local RPC alias together. A missing
    /// listener is a recoverable condition, not evidence that the peer is busy.
    pub fn rpc_restart_target(&self, node_id: &str) -> Result<(quinn::Connection, Vec<String>), String> {
        let peers = self.peers.lock().unwrap_or_else(|p| p.into_inner());
        let conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
        let peer = peers.get(node_id).filter(|p| p.auth_verified)
            .ok_or("RPC_PEER_BUSY: cannot verify the enrolled owner of this tunnel.")?;
        let conn = conns.get(node_id).filter(|c| c.close_reason().is_none())
            .ok_or("RPC_PEER_BUSY: the enrolled peer is not connected.")?;
        if peer.active_requests > 0 {
            return Err("RPC_PEER_BUSY: the peer is serving requests.".into());
        }
        let mut endpoints = peer.local_rpc_tunnel_endpoint.iter().cloned().collect::<Vec<_>>();
        if let Some(addr) = self.loopbacks.lock().unwrap_or_else(|p| p.into_inner())
            .get(&(node_id.to_owned(), false))
        {
            let endpoint = addr.to_string();
            if !endpoints.contains(&endpoint) { endpoints.push(endpoint); }
        }
        Ok((conn.clone(), endpoints))
    }

    /// A restart must never be redirected to a replacement connection after
    /// its worker reservations were checked against the original session.
    pub async fn execute_peer_safe_admin_for_session(
        &self,
        node_id: &str,
        session: quinn::Connection,
        action: SafeAdminAction,
    ) -> Result<(bool, String, String, String, String), String> {
        self.execute_peer_safe_admin_inner(node_id, Some(session), action).await
    }

    /// Executes a strictly allowlisted `SafeAdminAction` on an enrolled peer over encrypted QUIC.
    pub async fn execute_peer_safe_admin(
        &self,
        node_id: &str,
        action: SafeAdminAction,
    ) -> Result<(bool, String, String, String, String), String> {
        self.execute_peer_safe_admin_inner(node_id, None, action).await
    }

    async fn execute_peer_safe_admin_inner(
        &self,
        node_id: &str,
        session: Option<quinn::Connection>,
        action: SafeAdminAction,
    ) -> Result<(bool, String, String, String, String), String> {
        let pinned = session.is_some();
        let conn = if let Some(conn) = session {
            conn
        } else {
            let conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
            conns
                .get(node_id)
                .cloned()
                .ok_or_else(|| format!("Peer '{node_id}' is not connected."))?
        };
        let check_session = || {
            if pinned && self.with_current_peer(node_id, &conn, |peer| {
                peer.auth_verified && peer.active_requests == 0
            }) != Some(true) {
                return Err("RPC_PEER_BUSY: the peer session changed or became active.".to_owned());
            }
            Ok(())
        };
        check_session()?;
        let timeout_dur = match &action {
            SafeAdminAction::UpgradeInferenceEngine { .. } => Duration::from_secs(600),
            _ => Duration::from_secs(20),
        };
        let reply: MeshStreamReply = tokio::time::timeout(timeout_dur, async {
            let (mut q_send, mut q_recv) = conn.open_bi().await
                .map_err(|e| format!("Failed to open QUIC admin stream to '{node_id}': {e}"))?;
            check_session()?;
            write_frame(&mut q_send, &MeshStreamHeader::ExecuteSafeAdminAction { action }).await?;
            let _ = q_send.finish();
            read_frame(&mut q_recv).await
        }).await.map_err(|_| format!("Timed out awaiting safe admin action on '{node_id}'."))??;
        check_session()?;
        match reply {
            MeshStreamReply::SafeAdminResult {
                ok,
                action,
                message,
                before_state,
                after_state,
            } => Ok((ok, action, message, before_state, after_state)),
            MeshStreamReply::Error { message } => Err(message),
            other => Err(format!("Unexpected safe admin reply from '{node_id}': {other:?}")),
        }
    }

    /// Streams an Ed25519+BLAKE3 signed `rustmesh-node` binary directly to an enrolled peer
    /// over encrypted QUIC 11436 for zero-WinRM atomic self-update (v2.0.0).
    pub async fn push_signed_binary_update(
        &self,
        node_id: &str,
        manifest: SignedBinaryUpdateManifest,
        binary_path: &Path,
    ) -> Result<(bool, String, String, bool, String), String> {
        let conn = {
            let conns = self.connections.lock().unwrap_or_else(|p| p.into_inner());
            conns
                .get(node_id)
                .cloned()
                .ok_or_else(|| format!("Peer '{node_id}' is not connected."))?
        };
        let payload = tokio::fs::read(binary_path)
            .await
            .map_err(|e| format!("Failed reading update binary '{}': {e}", binary_path.display()))?;
        if payload.len() as u64 != manifest.size_bytes {
            return Err("Update binary size changed before QUIC transfer.".to_string());
        }
        let (mut q_send, mut q_recv) = conn
            .open_bi()
            .await
            .map_err(|e| format!("Failed opening QUIC update stream to '{node_id}': {e}"))?;
        write_frame(
            &mut q_send,
            &MeshStreamHeader::UpdateNodeBinary {
                manifest: Box::new(manifest),
            },
        )
        .await?;
        for chunk in payload.chunks(256 * 1024) {
            q_send
                .write_all(chunk)
                .await
                .map_err(|e| format!("QUIC update payload write error: {e}"))?;
        }
        let _ = q_send.finish();
        let reply: MeshStreamReply =
            tokio::time::timeout(Duration::from_secs(60), read_frame(&mut q_recv))
                .await
                .map_err(|_| format!("Timed out awaiting binary update result from '{node_id}'."))??;
        match reply {
            MeshStreamReply::BinaryUpdateResult {
                ok,
                version,
                blake3_hex,
                restart_scheduled,
                message,
            } => Ok((ok, version, blake3_hex, restart_scheduled, message)),
            MeshStreamReply::Error { message } => Err(message),
            other => Err(format!("Unexpected update reply from '{node_id}': {other:?}")),
        }
    }
}

