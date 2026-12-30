//! Enterprise Scoped RBAC API Tokens, Sliding-Window Rate Quotas & Tamper-Evident
//! BLAKE3 Hash-Chained Audit Ledger (`audit.jsonl`).
//!
//! Zero raw tokens are ever stored on disk: minted tokens (`rmk_adm_...`, `rmk_enr_...`,
//! `rmk_inf_...`) are returned once at creation and persisted strictly as salted BLAKE3 digests.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rand::RngCore;
use serde::{Deserialize, Serialize};

use crate::*;

const AUDIT_ROTATE_MAX_BYTES: u64 = 5 * 1024 * 1024;
const GENESIS_BLAKE3_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TokenScope {
    OperatorAdmin,
    PeerEnrol,
    Inference,
}

impl TokenScope {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::OperatorAdmin => "operator_admin",
            Self::PeerEnrol => "peer_enrol",
            Self::Inference => "inference",
        }
    }

    pub(crate) fn from_str_lossy(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "operator_admin" | "admin" | "operator" => Some(Self::OperatorAdmin),
            "peer_enrol" | "peer_enroll" | "enrol" | "enroll" => Some(Self::PeerEnrol),
            "inference" | "inference_only" => Some(Self::Inference),
            _ => None,
        }
    }

    pub(crate) fn prefix_tag(self) -> &'static str {
        match self {
            Self::OperatorAdmin => "adm",
            Self::PeerEnrol => "enr",
            Self::Inference => "inf",
        }
    }

    pub(crate) fn permits(self, required: Self) -> bool {
        match self {
            Self::OperatorAdmin => true,
            Self::PeerEnrol => matches!(required, Self::PeerEnrol),
            Self::Inference => matches!(required, Self::Inference),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ScopedTokenRecord {
    pub(crate) token_id: String,
    pub(crate) label: String,
    pub(crate) scope: TokenScope,
    pub(crate) token_prefix: String,
    pub(crate) salted_blake3_hex: String,
    pub(crate) rpm_limit: Option<u32>,
    pub(crate) expires_at_epoch_s: Option<u64>,
    pub(crate) created_at_utc: String,
    pub(crate) revoked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedRbacConfig {
    #[serde(default)]
    enforce_rbac: bool,
    #[serde(default)]
    tokens: Vec<ScopedTokenRecord>,
}

#[derive(Debug, Clone)]
pub(crate) struct VerifiedCallerIdentity {
    pub(crate) token_id: String,
    pub(crate) scope: TokenScope,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AuditLedgerEntry {
    pub(crate) seq: u64,
    pub(crate) timestamp_utc: String,
    pub(crate) actor_scope: String,
    pub(crate) token_id: String,
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) status: u16,
    pub(crate) prev_blake3: String,
    pub(crate) entry_blake3: String,
}

pub(crate) struct EnterpriseSecurityManager {
    rbac_path: PathBuf,
    audit_path: PathBuf,
    audit_tx: std::sync::mpsc::SyncSender<String>,
    env_admin_key: Option<String>,
    env_enrol_key: Option<String>,
    env_inference_key: Option<String>,
    inner: Mutex<SecurityRuntimeInner>,
    pub(crate) rbac_denied_total: AtomicU64,
    pub(crate) rate_limited_total: AtomicU64,
    pub(crate) audit_entries_total: AtomicU64,
}

struct SecurityRuntimeInner {
    cfg: PersistedRbacConfig,
    rpm_windows: BTreeMap<String, (u64, u32)>,
    audit_seq: u64,
    audit_head_blake3: String,
}

impl EnterpriseSecurityManager {
    pub(crate) fn new(runtime_dir: &Path, master_api_key: Option<String>) -> Arc<Self> {
        let _ = std::fs::create_dir_all(runtime_dir);
        let rbac_path = runtime_dir.join("rbac_tokens.json");
        let audit_path = runtime_dir.join("audit.jsonl");

        let cfg: PersistedRbacConfig = std::fs::read_to_string(&rbac_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let (audit_seq, audit_head_blake3) = recover_audit_chain_head(&audit_path);

        let env_enrol_key = std::env::var("RUSTMESH_ENROL_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let env_inference_key = std::env::var("RUSTMESH_INFERENCE_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let (audit_tx, audit_rx) = std::sync::mpsc::sync_channel::<String>(1024);
        let writer_audit_path = audit_path.clone();
        std::thread::spawn(move || {
            while let Ok(line) = audit_rx.recv() {
                if let Ok(meta) = std::fs::metadata(&writer_audit_path) {
                    if meta.len() >= AUDIT_ROTATE_MAX_BYTES {
                        let rotated = writer_audit_path.with_extension("jsonl.1");
                        let _ = std::fs::rename(&writer_audit_path, rotated);
                    }
                }
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&writer_audit_path)
                {
                    let _ = writeln!(f, "{line}");
                }
            }
        });

        Arc::new(Self {
            rbac_path,
            audit_path,
            audit_tx,
            env_admin_key: master_api_key,
            env_enrol_key,
            env_inference_key,
            inner: Mutex::new(SecurityRuntimeInner {
                cfg,
                rpm_windows: BTreeMap::new(),
                audit_seq,
                audit_head_blake3,
            }),
            rbac_denied_total: AtomicU64::new(0),
            rate_limited_total: AtomicU64::new(0),
            audit_entries_total: AtomicU64::new(audit_seq),
        })
    }

    pub(crate) fn is_auth_enforced(&self) -> bool {
        if self.env_admin_key.is_some()
            || self.env_enrol_key.is_some()
            || self.env_inference_key.is_some()
        {
            return true;
        }
        self.inner
            .lock()
            .map(|g| g.cfg.enforce_rbac)
            .unwrap_or(false)
    }

    /// Non-consuming token validity check for secondary defense-in-depth handler guards
    /// (does not increment per-minute RPM counters already charged by `optional_api_key_middleware`).
    pub(crate) fn is_valid_token_any_scope(&self, supplied_secret: &str) -> bool {
        let trimmed = supplied_secret.trim();
        if trimmed.is_empty() {
            return !self.is_auth_enforced();
        }
        for env_k in [
            &self.env_admin_key,
            &self.env_enrol_key,
            &self.env_inference_key,
        ]
        .into_iter()
        .flatten()
        {
            if constant_time_eq(trimmed.as_bytes(), env_k.as_bytes()) {
                return true;
            }
        }
        let now_s = now_epoch_s();
        if let Ok(guard) = self.inner.lock() {
            for rec in &guard.cfg.tokens {
                if rec.revoked || rec.expires_at_epoch_s.is_some_and(|exp| now_s >= exp) {
                    continue;
                }
                let cand_hash = hash_salted_token(&rec.token_id, trimmed);
                if constant_time_eq(cand_hash.as_bytes(), rec.salted_blake3_hex.as_bytes()) {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn has_any_configured_credentials(&self) -> bool {
        if self.env_admin_key.is_some()
            || self.env_enrol_key.is_some()
            || self.env_inference_key.is_some()
        {
            return true;
        }
        self.inner
            .lock()
            .map(|g| g.cfg.enforce_rbac || !g.cfg.tokens.is_empty())
            .unwrap_or(false)
    }

    pub(crate) fn authenticate_and_authorize(
        &self,
        supplied_secret: &str,
        required_scope: TokenScope,
    ) -> Result<VerifiedCallerIdentity, (StatusCode, &'static str, &'static str)> {
        if !self.is_auth_enforced() && supplied_secret.is_empty() {
            return Ok(VerifiedCallerIdentity {
                token_id: "local-loopback".to_string(),
                scope: TokenScope::OperatorAdmin,
            });
        }

        let trimmed = supplied_secret.trim();
        let mut matched: Option<(String, TokenScope, Option<u32>)> = None;

        if let Some(ref k) = self.env_admin_key {
            if !trimmed.is_empty() && constant_time_eq(trimmed.as_bytes(), k.as_bytes()) {
                matched = Some(("env-master-admin".to_string(), TokenScope::OperatorAdmin, None));
            }
        }
        if matched.is_none() {
            if let Some(ref k) = self.env_enrol_key {
                if !trimmed.is_empty() && constant_time_eq(trimmed.as_bytes(), k.as_bytes()) {
                    matched = Some(("env-peer-enrol".to_string(), TokenScope::PeerEnrol, None));
                }
            }
        }
        if matched.is_none() {
            if let Some(ref k) = self.env_inference_key {
                if !trimmed.is_empty() && constant_time_eq(trimmed.as_bytes(), k.as_bytes()) {
                    matched = Some(("env-inference".to_string(), TokenScope::Inference, None));
                }
            }
        }

        let now_s = now_epoch_s();
        if matched.is_none() && !trimmed.is_empty() {
            if let Ok(guard) = self.inner.lock() {
                for rec in &guard.cfg.tokens {
                    if rec.revoked {
                        continue;
                    }
                    if rec.expires_at_epoch_s.is_some_and(|exp| now_s >= exp) {
                        continue;
                    }
                    let cand_hash = hash_salted_token(&rec.token_id, trimmed);
                    if constant_time_eq(cand_hash.as_bytes(), rec.salted_blake3_hex.as_bytes()) {
                        matched = Some((rec.token_id.clone(), rec.scope, rec.rpm_limit));
                        break;
                    }
                }
            }
        }

        let Some((token_id, scope, rpm_limit)) = matched else {
            // In unconfigured zero-key local loopback mode (`enforce_rbac == false` AND zero env
            // keys AND zero minted RBAC tokens), accept placeholder SDK headers (e.g. `Bearer ollama`)
            // unless the caller explicitly presented a RustMesh `rmk_*` token that failed/revoked.
            if !self.is_auth_enforced()
                && (trimmed.is_empty()
                    || (!self.has_any_configured_credentials() && !trimmed.starts_with("rmk_")))
            {
                return Ok(VerifiedCallerIdentity {
                    token_id: "local-loopback".to_string(),
                    scope: TokenScope::OperatorAdmin,
                });
            }
            self.rbac_denied_total.fetch_add(1, Ordering::Relaxed);
            return Err((
                StatusCode::UNAUTHORIZED,
                "UNAUTHORIZED",
                "Valid Bearer token or x-api-key required.",
            ));
        };

        if !scope.permits(required_scope) {
            self.rbac_denied_total.fetch_add(1, Ordering::Relaxed);
            return Err((
                StatusCode::FORBIDDEN,
                "INSUFFICIENT_TOKEN_SCOPE",
                "Token scope is not authorized for this endpoint.",
            ));
        }

        if let Some(limit) = rpm_limit.filter(|&l| l > 0) {
            let minute_bucket = now_s / 60;
            let exceeded = self
                .inner
                .lock()
                .map(|mut g| {
                    if g.rpm_windows.len() > 256 {
                        g.rpm_windows.retain(|_, (b, _)| *b == minute_bucket);
                    }
                    let entry = g
                        .rpm_windows
                        .entry(token_id.clone())
                        .or_insert((minute_bucket, 0));
                    if entry.0 != minute_bucket {
                        *entry = (minute_bucket, 0);
                    }
                    if entry.1 >= limit {
                        true
                    } else {
                        entry.1 += 1;
                        false
                    }
                })
                .unwrap_or(false);
            if exceeded {
                self.rate_limited_total.fetch_add(1, Ordering::Relaxed);
                return Err((
                    StatusCode::TOO_MANY_REQUESTS,
                    "TOKEN_RATE_LIMIT_EXCEEDED",
                    "Scoped token exceeded its configured requests-per-minute quota.",
                ));
            }
        }

        Ok(VerifiedCallerIdentity { token_id, scope })
    }

    pub(crate) fn mint_scoped_token(
        &self,
        label: &str,
        scope: TokenScope,
        rpm_limit: Option<u32>,
        expires_in_hours: Option<u64>,
        enforce_rbac: Option<bool>,
    ) -> Result<(ScopedTokenRecord, String), String> {
        let mut raw_bytes = [0u8; 24];
        rand::thread_rng().fill_bytes(&mut raw_bytes);
        let secret_hex = hex::encode(raw_bytes);
        let raw_token = format!("rmk_{}_{}", scope.prefix_tag(), secret_hex);
        let token_id = format!("tok_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let token_prefix = format!("{}...", &raw_token[..14]);
        let salted_blake3_hex = hash_salted_token(&token_id, &raw_token);
        let expires_at_epoch_s = expires_in_hours
            .filter(|&h| h > 0)
            .map(|h| now_epoch_s().saturating_add(h.saturating_mul(3600)));

        let record = ScopedTokenRecord {
            token_id,
            label: if label.trim().is_empty() {
                format!("{}-key", scope.as_str())
            } else {
                label.trim().chars().take(64).collect()
            },
            scope,
            token_prefix,
            salted_blake3_hex,
            rpm_limit: rpm_limit.filter(|&r| r > 0),
            expires_at_epoch_s,
            created_at_utc: utc_now(),
            revoked: false,
        };

        let serialized = {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| "security state lock poisoned".to_string())?;
            if enforce_rbac == Some(true)
                && scope != TokenScope::OperatorAdmin
                && self.env_admin_key.is_none()
            {
                let now_chk = now_epoch_s();
                let has_admin = g.cfg.tokens.iter().any(|t| {
                    !t.revoked
                        && t.scope == TokenScope::OperatorAdmin
                        && t.expires_at_epoch_s.is_none_or(|exp| now_chk < exp)
                });
                if !has_admin {
                    return Err("LOCKOUT_PREVENTION: mint an operator_admin token first (or set RUSTMESH_API_KEY) before enabling strict RBAC.".to_string());
                }
            }
            if let Some(enf) = enforce_rbac {
                g.cfg.enforce_rbac = enf;
            }
            g.cfg.tokens.push(record.clone());
            serde_json::to_string_pretty(&g.cfg)
                .map_err(|e| format!("serialize rbac config failed: {e}"))?
        };
        write_atomic(&self.rbac_path, serialized.as_bytes())?;
        Ok((record, raw_token))
    }

    pub(crate) fn set_enforce_rbac(&self, enforce: bool) -> Result<bool, String> {
        let serialized = {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| "security state lock poisoned".to_string())?;
            if enforce && self.env_admin_key.is_none() {
                let now_chk = now_epoch_s();
                let has_admin = g.cfg.tokens.iter().any(|t| {
                    !t.revoked
                        && t.scope == TokenScope::OperatorAdmin
                        && t.expires_at_epoch_s.is_none_or(|exp| now_chk < exp)
                });
                if !has_admin {
                    return Err("LOCKOUT_PREVENTION: mint at least one active operator_admin token (or set RUSTMESH_API_KEY) before enabling strict RBAC.".to_string());
                }
            }
            g.cfg.enforce_rbac = enforce;
            serde_json::to_string_pretty(&g.cfg)
                .map_err(|e| format!("serialize rbac config failed: {e}"))?
        };
        write_atomic(&self.rbac_path, serialized.as_bytes())?;
        Ok(enforce)
    }

    pub(crate) fn revoke_token(&self, token_id: &str) -> Result<bool, String> {
        let target = token_id.trim();
        let (found, serialized) = {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| "security state lock poisoned".to_string())?;
            if g.cfg.enforce_rbac && self.env_admin_key.is_none() {
                let now_chk = now_epoch_s();
                let remaining_admins = g
                    .cfg
                    .tokens
                    .iter()
                    .filter(|t| {
                        t.token_id != target
                            && !t.revoked
                            && t.scope == TokenScope::OperatorAdmin
                            && t.expires_at_epoch_s.is_none_or(|exp| now_chk < exp)
                    })
                    .count();
                let revoking_admin = g
                    .cfg
                    .tokens
                    .iter()
                    .any(|t| t.token_id == target && !t.revoked && t.scope == TokenScope::OperatorAdmin);
                if revoking_admin && remaining_admins == 0 {
                    return Err("LOCKOUT_PREVENTION: cannot revoke the last active operator_admin token while strict RBAC is enforced.".to_string());
                }
            }
            let mut hit = false;
            for t in &mut g.cfg.tokens {
                if t.token_id == target {
                    t.revoked = true;
                    hit = true;
                }
            }
            let s = serde_json::to_string_pretty(&g.cfg)
                .map_err(|e| format!("serialize rbac config failed: {e}"))?;
            (hit, s)
        };
        if found {
            write_atomic(&self.rbac_path, serialized.as_bytes())?;
        }
        Ok(found)
    }

    pub(crate) fn status_json(&self) -> Value {
        let (enforce_cfg, tokens, audit_seq, head_hash) = self
            .inner
            .lock()
            .map(|g| {
                let redacted: Vec<Value> = g
                    .cfg
                    .tokens
                    .iter()
                    .map(|t| {
                        json!({
                            "token_id": t.token_id,
                            "label": t.label,
                            "scope": t.scope.as_str(),
                            "token_prefix": t.token_prefix,
                            "rpm_limit": t.rpm_limit,
                            "expires_at_epoch_s": t.expires_at_epoch_s,
                            "created_at_utc": t.created_at_utc,
                            "revoked": t.revoked,
                        })
                    })
                    .collect();
                (
                    g.cfg.enforce_rbac,
                    redacted,
                    g.audit_seq,
                    g.audit_head_blake3.clone(),
                )
            })
            .unwrap_or_else(|_| (false, Vec::new(), 0, GENESIS_BLAKE3_HEX.to_string()));

        let active_count = tokens
            .iter()
            .filter(|t| t.get("revoked").and_then(Value::as_bool) == Some(false))
            .count();

        json!({
            "ok": true,
            "auth_enforced": self.is_auth_enforced(),
            "enforce_rbac_flag": enforce_cfg,
            "env_keys_configured": {
                "master_admin": self.env_admin_key.is_some(),
                "peer_enrol": self.env_enrol_key.is_some(),
                "inference_only": self.env_inference_key.is_some(),
            },
            "active_scoped_tokens": active_count,
            "total_scoped_tokens": tokens.len(),
            "rbac_denied_total": self.rbac_denied_total.load(Ordering::Relaxed),
            "rate_limited_total": self.rate_limited_total.load(Ordering::Relaxed),
            "audit_ledger": {
                "entries_total": audit_seq,
                "head_blake3": head_hash,
            },
            "tokens": tokens,
        })
    }

    pub(crate) fn record_audit_event(
        &self,
        actor_scope: &str,
        token_id: &str,
        method: &str,
        path: &str,
        status: u16,
    ) {
        let line = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            let seq = g.audit_seq.saturating_add(1);
            let ts = utc_now();
            let prev = g.audit_head_blake3.clone();
            let entry_blake3 =
                compute_audit_entry_blake3(seq, &ts, actor_scope, token_id, method, path, status, &prev);
            let entry = AuditLedgerEntry {
                seq,
                timestamp_utc: ts,
                actor_scope: actor_scope.to_string(),
                token_id: token_id.to_string(),
                method: method.to_string(),
                path: path.to_string(),
                status,
                prev_blake3: prev,
                entry_blake3: entry_blake3.clone(),
            };
            let Ok(line) = serde_json::to_string(&entry) else {
                return;
            };
            g.audit_seq = seq;
            g.audit_head_blake3 = entry_blake3;
            self.audit_entries_total.store(seq, Ordering::Relaxed);
            line
        };
        let _ = self.audit_tx.try_send(line);
    }

    pub(crate) fn verify_and_tail_audit(&self, limit: usize) -> Value {
        let content = std::fs::read_to_string(&self.audit_path).unwrap_or_default();
        let prev_segment_tail = std::fs::read_to_string(self.audit_path.with_extension("jsonl.1"))
            .ok()
            .and_then(|raw| {
                raw.lines()
                    .rev()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .find_map(|l| serde_json::from_str::<AuditLedgerEntry>(l).ok())
            });
        let mut entries: Vec<AuditLedgerEntry> = Vec::new();
        let mut chain_intact = true;
        let mut broken_at_seq: Option<u64> = None;
        let mut expected_prev: Option<String> = None;

        for raw_line in content.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(entry) = serde_json::from_str::<AuditLedgerEntry>(trimmed) else {
                chain_intact = false;
                break;
            };
            if let Some(ref prev) = expected_prev {
                if &entry.prev_blake3 != prev {
                    chain_intact = false;
                    broken_at_seq = Some(entry.seq);
                    break;
                }
            } else if entry.seq == 1 && entry.prev_blake3 != GENESIS_BLAKE3_HEX {
                chain_intact = false;
                broken_at_seq = Some(1);
                break;
            } else if entry.seq > 1 {
                if let Some(ref tail) = prev_segment_tail {
                    if tail.seq + 1 == entry.seq && entry.prev_blake3 != tail.entry_blake3 {
                        chain_intact = false;
                        broken_at_seq = Some(entry.seq);
                        break;
                    }
                }
            }
            let recomputed = compute_audit_entry_blake3(
                entry.seq,
                &entry.timestamp_utc,
                &entry.actor_scope,
                &entry.token_id,
                &entry.method,
                &entry.path,
                entry.status,
                &entry.prev_blake3,
            );
            if recomputed != entry.entry_blake3 {
                chain_intact = false;
                broken_at_seq = Some(entry.seq);
                break;
            }
            expected_prev = Some(entry.entry_blake3.clone());
            entries.push(entry);
        }

        let verified_count = entries.len();
        let head = entries
            .last()
            .map(|e| e.entry_blake3.clone())
            .unwrap_or_else(|| GENESIS_BLAKE3_HEX.to_string());
        let cap = limit.clamp(1, 200);
        let start = entries.len().saturating_sub(cap);
        let recent = entries[start..].to_vec();

        json!({
            "ok": chain_intact,
            "chain_intact": chain_intact,
            "broken_at_seq": broken_at_seq,
            "verified_entries_in_active_segment": verified_count,
            "head_blake3": head,
            "recent_entries": recent,
        })
    }
}

pub(crate) fn required_scope_for_route(path: &str) -> Option<TokenScope> {
    if matches!(path, "/" | "/health" | "/healthz" | "/livez" | "/readyz")
        || path.starts_with("/join/")
        || path.starts_with("/v1/rustmesh/releases/")
    {
        return None;
    }
    if matches!(
        path,
        "/v1/models" | "/v1/chat/completions" | "/v1/embeddings" | "/v1/messages"
    ) {
        return Some(TokenScope::Inference);
    }
    if matches!(
        path,
        "/v1/rustmesh/mesh/ticket"
            | "/v1/rustmesh/mesh/pair-code"
            | "/v1/rustmesh/mesh/peers"
            | "/v1/rustmesh/connect"
    ) {
        return Some(TokenScope::PeerEnrol);
    }
    Some(TokenScope::OperatorAdmin)
}

pub(crate) fn should_audit_request(method: &axum::http::Method, path: &str, status: u16) -> bool {
    if matches!(status, 401 | 403 | 429) {
        return true;
    }
    if method == axum::http::Method::GET {
        return false;
    }
    path == "/mcp" || path.starts_with("/v1/rustmesh/") || path.starts_with("/v1/meshborne/")
}

fn hash_salted_token(token_id: &str, raw_token: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rustmesh-rbac-v1:");
    hasher.update(token_id.as_bytes());
    hasher.update(b":");
    hasher.update(raw_token.as_bytes());
    hasher.finalize().to_hex().to_string()
}

#[allow(clippy::too_many_arguments)]
fn compute_audit_entry_blake3(
    seq: u64,
    timestamp_utc: &str,
    actor_scope: &str,
    token_id: &str,
    method: &str,
    path: &str,
    status: u16,
    prev_blake3: &str,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(
        format!(
            "rustmesh-audit-v1|{seq}|{timestamp_utc}|{actor_scope}|{token_id}|{method}|{path}|{status}|{prev_blake3}"
        )
        .as_bytes(),
    );
    hasher.finalize().to_hex().to_string()
}

fn recover_audit_chain_head(audit_path: &Path) -> (u64, String) {
    for candidate in [
        audit_path.to_path_buf(),
        audit_path.with_extension("jsonl.1"),
    ] {
        if let Ok(content) = std::fs::read_to_string(&candidate) {
            for line in content.lines().rev() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(entry) = serde_json::from_str::<AuditLedgerEntry>(trimmed) {
                    return (entry.seq, entry.entry_blake3);
                }
            }
        }
    }
    (0, GENESIS_BLAKE3_HEX.to_string())
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    let tmp = path.with_extension(format!("tmp.{}.{nanos}", std::process::id()));
    std::fs::write(&tmp, data).map_err(|e| format!("write tmp failed: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, path).map_err(|e| format!("rename tmp failed: {e}"))
}

// ============================================================================
// HTTP HANDLERS
// ============================================================================

pub(crate) async fn security_rbac_get_handler(State(st): State<DaemonState>) -> Json<Value> {
    Json(st.security.status_json())
}

pub(crate) async fn security_rbac_mint_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    if let Some(enforce_only) = payload.get("enforce_rbac").and_then(Value::as_bool) {
        if payload.get("scope").is_none() {
            return match st.security.set_enforce_rbac(enforce_only) {
                Ok(_) => {
                    let _ = st.ws_notify.send(());
                    (StatusCode::OK, Json(st.security.status_json()))
                }
                Err(e) => {
                    let code = if e.starts_with("LOCKOUT_PREVENTION") {
                        StatusCode::BAD_REQUEST
                    } else {
                        StatusCode::INTERNAL_SERVER_ERROR
                    };
                    (code, Json(json!({ "ok": false, "error": e })))
                }
            };
        }
    }
    let scope_raw = payload
        .get("scope")
        .and_then(Value::as_str)
        .unwrap_or("inference");
    let Some(scope) = TokenScope::from_str_lossy(scope_raw) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "INVALID_TOKEN_SCOPE",
                "message": "scope must be one of: inference, peer_enrol, operator_admin",
            })),
        );
    };
    let label = payload
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("scoped-token");
    let rpm_limit = payload
        .get("rpm_limit")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let expires_in_hours = payload.get("expires_in_hours").and_then(Value::as_u64);
    let enforce_rbac = payload.get("enforce_rbac").and_then(Value::as_bool);

    match st
        .security
        .mint_scoped_token(label, scope, rpm_limit, expires_in_hours, enforce_rbac)
    {
        Ok((rec, raw_token)) => {
            let _ = st.ws_notify.send(());
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "token": raw_token,
                    "token_id": rec.token_id,
                    "label": rec.label,
                    "scope": rec.scope.as_str(),
                    "token_prefix": rec.token_prefix,
                    "rpm_limit": rec.rpm_limit,
                    "expires_at_epoch_s": rec.expires_at_epoch_s,
                    "auth_enforced": st.security.is_auth_enforced(),
                    "notice": "Store this token securely now; only its salted BLAKE3 digest is persisted on disk.",
                })),
            )
        }
        Err(e) => {
            let code = if e.starts_with("LOCKOUT_PREVENTION") {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (code, Json(json!({ "ok": false, "error": e })))
        }
    }
}

pub(crate) async fn security_rbac_revoke_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let token_id = payload
        .get("token_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    if token_id.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "token_id is required" })),
        );
    }
    match st.security.revoke_token(token_id) {
        Ok(found) => {
            let _ = st.ws_notify.send(());
            (
                StatusCode::OK,
                Json(json!({ "ok": true, "revoked": found, "token_id": token_id })),
            )
        }
        Err(e) => {
            let code = if e.starts_with("LOCKOUT_PREVENTION") {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (code, Json(json!({ "ok": false, "error": e })))
        }
    }
}

pub(crate) async fn security_audit_get_handler(
    State(st): State<DaemonState>,
    Query(params): Query<BTreeMap<String, String>>,
) -> Json<Value> {
    let limit = params
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(50);
    let sec = Arc::clone(&st.security);
    // Give the async writer thread up to 10ms to flush any just-recorded event before reading
    let val = tokio::task::spawn_blocking(move || {
        std::thread::sleep(Duration::from_millis(8));
        sec.verify_and_tail_audit(limit)
    })
    .await
    .unwrap_or_else(|e| json!({ "ok": false, "error": format!("audit tail task failed: {e}") }));
    Json(val)
}
