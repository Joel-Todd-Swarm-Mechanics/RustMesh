//! `v2_features.rs`: RustMesh v2.0.0 Quantum Leap Production Features:
//! 1. Betelgeuse / BasinKV 512K / DFlash2 / Strata live planning & curated Model Hub catalog
//! 2. Resumable Hugging Face GGUF + DFlash2 drafter background puller with BLAKE3 hashing
//! 3. One-click "Yield Local GPU" mode (drains RustMesh local workers, preserves co-tenants)
//! 4. Sticky KV Slot & Anthropic `cache_control` / OpenAI `prompt_cache_key` affinity helpers
//! 5. Ed25519 + BLAKE3 Signed Fleet Self-Update over Encrypted QUIC 11436 (zero WinRM/SSH)
//! 6. Live Cluster A/B Speed & Power Efficiency Benchmarker (`PP/TG/TTFT/W-per-tok`)
//! 7. Live 2-Stage Disaggregated Prefill-Decode (DistServe) Planner & Executor
//! 8. Transparent JIT Auto-Model-Loader across local & encrypted QUIC peers

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::IntoResponse;
use axum::Json;
use rustmesh_core::StickySlotAssignment;
use rustmesh_net::now_epoch_s;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::DaemonState;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPullJobState {
    pub job_id: String,
    pub file_name: String,
    pub url: String,
    pub dest_path: String,
    pub status: String, // "queued" | "downloading" | "verifying" | "completed" | "failed"
    pub bytes_downloaded: u64,
    pub total_bytes: Option<u64>,
    pub progress_pct: f64,
    pub speed_mb_s: f64,
    pub blake3_hex: Option<String>,
    #[serde(default)]
    pub checksum_status: String,
    pub error: Option<String>,
    pub started_at_utc: String,
    pub updated_at_utc: String,
}

/// Resolves the primary writable directory for downloaded GGUF models & DFlash2 drafters.
pub fn resolve_primary_models_dir(st: &DaemonState) -> PathBuf {
    if let Some(dir) = st.mesh_hub.registry.shard_dir() {
        return dir;
    }
    if let Ok(env_dir) = std::env::var("RUSTMESH_SHARD_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(Path::parent) {
            let sibling_models = root.join("models");
            let _ = std::fs::create_dir_all(&sibling_models);
            return sibling_models;
        }
    }
    std::env::temp_dir().join("rustmesh-models")
}

/// Lists all `.gguf` models currently available on disk across all Hub shard roots.
/// Multi-shard GGUF sets (`*-00001-of-0000N.gguf`..`*-0000N-of-0000N.gguf`) are aggregated
/// onto shard 1 with their combined byte size so VRAM placement and multi-GPU splitting
/// never underestimate a sharded model's footprint.
#[allow(clippy::type_complexity)]
pub(super) fn gguf_scan_cache(
) -> &'static Mutex<Option<(Instant, Vec<(PathBuf, Option<std::time::SystemTime>)>, Vec<(String, PathBuf, u64)>)>>
{
    static CACHE: OnceLock<
        Mutex<Option<(Instant, Vec<(PathBuf, Option<std::time::SystemTime>)>, Vec<(String, PathBuf, u64)>)>>,
    > = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

pub fn invalidate_local_gguf_scan_cache() {
    if let Ok(mut g) = gguf_scan_cache().lock() {
        *g = None;
    }
}

pub fn load_persisted_registered_model_dirs(rt_dir: &Path) -> Vec<PathBuf> {
    let path = rt_dir.join("registered_model_dirs.json");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let Ok(arr) = serde_json::from_str::<Vec<String>>(&raw) else {
        return Vec::new();
    };
    arr.into_iter()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
        .collect()
}

pub fn load_persisted_excluded_model_dirs(rt_dir: &Path) -> Vec<PathBuf> {
    let path = rt_dir.join("excluded_model_dirs.json");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let Ok(arr) = serde_json::from_str::<Vec<String>>(&raw) else {
        return Vec::new();
    };
    arr.into_iter()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty())
        .collect()
}

pub fn persist_registered_model_dirs(st: &DaemonState) {
    let dirs: Vec<String> = st
        .mesh_hub
        .registry
        .shard_dirs()
        .into_iter()
        .filter(|p| p.is_dir())
        .map(|p| p.display().to_string())
        .collect();
    let path = crate::runtime_dir_path().join("registered_model_dirs.json");
    if let Ok(serialized) = serde_json::to_string_pretty(&dirs) {
        let _ = std::fs::write(path, serialized);
    }
}

pub fn register_and_persist_model_dir(st: &DaemonState, dir: PathBuf) {
    if dir.is_dir() && rustmesh_net::MeshHubRegistry::is_safe_shard_directory(&dir) {
        let rt_dir = crate::runtime_dir_path();
        let mut excluded = load_persisted_excluded_model_dirs(&rt_dir);
        excluded.retain(|ex| !rustmesh_net::MeshHubRegistry::same_dir_path(ex, &dir));
        if let Ok(ser) = serde_json::to_string_pretty(
            &excluded.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        ) {
            let _ = std::fs::write(rt_dir.join("excluded_model_dirs.json"), ser);
        }
        if st.mesh_hub.registry.shard_dir().is_none() {
            st.mesh_hub.registry.set_shard_dir(dir.clone());
        }
        st.mesh_hub.registry.add_shard_dir(dir);
        persist_registered_model_dirs(st);
        invalidate_local_gguf_scan_cache();
        crate::process_supervisor::invalidate_freetoken_sidecar_caches();
    }
}

pub fn unregister_and_persist_model_dir(st: &DaemonState, dir: &Path) -> bool {
    let removed = st.mesh_hub.registry.remove_shard_dir(dir);
    let rt_dir = crate::runtime_dir_path();
    let mut excluded = load_persisted_excluded_model_dirs(&rt_dir);
    if !excluded
        .iter()
        .any(|ex| rustmesh_net::MeshHubRegistry::same_dir_path(ex, dir))
    {
        excluded.push(dir.to_path_buf());
    }
    if let Ok(ser) = serde_json::to_string_pretty(
        &excluded.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
    ) {
        let _ = std::fs::write(rt_dir.join("excluded_model_dirs.json"), ser);
    }
    persist_registered_model_dirs(st);
    invalidate_local_gguf_scan_cache();
    crate::process_supervisor::invalidate_freetoken_sidecar_caches();
    removed
}

fn watched_dirs_mtime_fingerprint(dirs: &[PathBuf]) -> Vec<(PathBuf, Option<std::time::SystemTime>)> {
    let mut out = Vec::with_capacity(dirs.len());
    for d in dirs {
        let mut latest = std::fs::metadata(d).ok().and_then(|m| m.modified().ok());
        if let Ok(entries) = std::fs::read_dir(d) {
            for ent in entries.flatten().take(64) {
                let p = ent.path();
                if p.is_dir() {
                    if let Some(sub_mt) = p.metadata().ok().and_then(|m| m.modified().ok()) {
                        latest = Some(match latest {
                            Some(cur) if cur >= sub_mt => cur,
                            _ => sub_mt,
                        });
                    }
                }
            }
        }
        out.push((d.clone(), latest));
    }
    out
}

pub fn discover_local_gguf_files(st: &DaemonState) -> Vec<(String, PathBuf, u64)> {
    // Fast <1.5s TTL return BEFORE any synchronous directory stat/mtime walk (`PERF-DAEMON-WS`).
    // Explicit mutations (`register-dir`, `unregister-dir`, `delete`, WS `refresh`) immediately
    // call `invalidate_local_gguf_scan_cache()`, so zero staleness is introduced.
    if let Ok(guard) = gguf_scan_cache().lock() {
        if let Some((ts, _, cached_files)) = guard.as_ref() {
            if ts.elapsed() < Duration::from_millis(1_500) {
                return cached_files.clone();
            }
        }
    }
    st.mesh_hub.registry.prune_missing_shard_dirs();
    let dirs = st.mesh_hub.registry.shard_dirs();
    let dir_fp = watched_dirs_mtime_fingerprint(&dirs);
    if let Ok(guard) = gguf_scan_cache().lock() {
        if let Some((ts, cached_fp, cached_files)) = guard.as_ref() {
            if ts.elapsed() < Duration::from_secs(15)
                && *cached_fp == dir_fp
                && cached_files.iter().all(|(_, p, _)| p.is_file())
            {
                let cloned = cached_files.clone();
                drop(guard);
                if let Ok(mut wguard) = gguf_scan_cache().lock() {
                    *wguard = Some((Instant::now(), dir_fp, cloned.clone()));
                }
                return cloned;
            }
        }
    }
    let mut found: BTreeMap<String, (PathBuf, u64)> = BTreeMap::new();
    for dir in &dirs {
        scan_gguf_recursive(dir, 0, &mut found);
    }
    let raw: Vec<(String, PathBuf, u64)> = found
        .into_iter()
        .map(|(name, (path, sz))| (name, path, sz))
        .collect();
    let result = aggregate_multishard_ggufs(raw);
    if let Ok(mut guard) = gguf_scan_cache().lock() {
        *guard = Some((Instant::now(), dir_fp, result.clone()));
    }
    result
}

/// Parses standard GGUF multi-shard names like `Model-Q4_K_XL-00001-of-00002.gguf`
/// into `(base_stem_lower, shard_index, shard_total)`.
pub(super) fn parse_multishard_gguf_name(file_name: &str) -> Option<(String, u32, u32)> {
    let lower = file_name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".gguf")?;
    let (prefix, total_s) = stem.rsplit_once("-of-")?;
    let (base, idx_s) = prefix.rsplit_once('-')?;
    if base.is_empty()
        || idx_s.len() < 4
        || total_s.len() < 4
        || !idx_s.chars().all(|c| c.is_ascii_digit())
        || !total_s.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let idx: u32 = idx_s.parse().ok()?;
    let total: u32 = total_s.parse().ok()?;
    if idx == 0 || total < 2 || idx > total {
        return None;
    }
    Some((base.to_string(), idx, total))
}

/// Collapses multi-shard GGUF sets (`00001-of-0000N`..`0000N-of-0000N`) into one entry
/// pointing at shard 1 (which llama.cpp loads natively across all sibling shards) with
/// the exact combined byte size across all shards.
pub fn aggregate_multishard_ggufs(
    raw: Vec<(String, PathBuf, u64)>,
) -> Vec<(String, PathBuf, u64)> {
    type ShardGroupKey = (PathBuf, String, u32);
    type ShardEntry = (u32, String, PathBuf, u64);
    let mut standalone: Vec<(String, PathBuf, u64)> = Vec::new();
    let mut groups: BTreeMap<ShardGroupKey, Vec<ShardEntry>> = BTreeMap::new();

    for (name, path, sz) in raw {
        if let Some((base, idx, total)) = parse_multishard_gguf_name(&name) {
            let parent = path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_default();
            groups
                .entry((parent, base, total))
                .or_default()
                .push((idx, name, path, sz));
        } else {
            standalone.push((name, path, sz));
        }
    }

    for ((_parent, _base, total), mut shards) in groups {
        shards.sort_by_key(|(idx, _, _, _)| *idx);
        // Only advertise complete multi-shard sets starting at shard 1 so incomplete partial
        // downloads never trigger bogus VRAM sizing or load failures.
        if shards.len() != total as usize || shards.first().is_none_or(|(idx, _, _, _)| *idx != 1) {
            continue;
        }
        let total_bytes: u64 = shards.iter().map(|(_, _, _, sz)| *sz).fold(0u64, u64::saturating_add);
        if let Some((_, first_name, first_path, _)) = shards.into_iter().next() {
            standalone.push((first_name, first_path, total_bytes));
        }
    }

    standalone.sort_by(|a, b| a.0.cmp(&b.0));
    standalone
}

fn scan_gguf_recursive(dir: &Path, depth: usize, out: &mut BTreeMap<String, (PathBuf, u64)>) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            scan_gguf_recursive(&p, depth + 1, out);
        } else if p.is_file()
            && p.extension()
                .and_then(|x| x.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            if let (Some(name), Ok(md)) = (p.file_name().and_then(|n| n.to_str()), p.metadata()) {
                out.entry(name.to_string()).or_insert((p, md.len()));
            }
        }
    }
}

/// Leave ordinary prefix matching to the engine. Pinning a shared system prompt
/// serialises otherwise independent clients on the same physical decoder slot.
pub fn extract_sticky_cache_key(payload: &Value, headers: &HeaderMap) -> Option<(String, u32)> {
    if payload.get("cache_prompt").and_then(Value::as_bool) == Some(false)
        || payload.get("id_slot").is_some()
    {
        return None;
    }
    // 1. Explicit OpenAI / RustMesh prompt_cache_key field or header
    if let Some(k) = payload
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .or_else(|| {
            headers
                .get("x-rustmesh-cache-key")
                .or_else(|| headers.get("x-meshborne-cache-key"))
                .and_then(|v| v.to_str().ok())
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let approx_toks = estimate_payload_prompt_tokens(payload);
        return Some((k.to_string(), approx_toks));
    }

    // 2. Anthropic structured `system` array with `cache_control: { "type": "ephemeral" }`
    let mut cached_chunks: Vec<String> = Vec::new();
    if let Some(sys_arr) = payload.get("system").and_then(Value::as_array) {
        for blk in sys_arr {
            if blk.pointer("/cache_control/type").and_then(Value::as_str) == Some("ephemeral") {
                if let Some(t) = blk.get("text").and_then(Value::as_str) {
                    cached_chunks.push(t.to_string());
                }
            }
        }
    }

    // 3. Explicitly cacheable blocks in a structured message.
    if let Some(msgs) = payload.get("messages").and_then(Value::as_array) {
        for m in msgs {
            if let Some(arr) = m.get("content").and_then(Value::as_array) {
                for blk in arr {
                    if blk.pointer("/cache_control/type").and_then(Value::as_str) == Some("ephemeral") {
                        if let Some(t) = blk.get("text").and_then(Value::as_str) {
                            cached_chunks.push(t.to_string());
                        }
                    }
                }
            }
        }
    }

    if cached_chunks.is_empty() {
        return None;
    }
    let joined = cached_chunks.join("\n");
    let approx_toks = ((joined.len() / 4).max(16)) as u32;
    Some((joined, approx_toks))
}

pub(super) fn estimate_payload_prompt_tokens(payload: &Value) -> u32 {
    let text = crate::routes_inference::extract_all_prompt_text(payload);
    ((text.len() / 4).max(16)) as u32
}

#[test]
#[ignore = "requires a recorded chat request with a shared system instruction"]
fn shared_prompt_keeps_decoder_choice_with_engine() -> Result<(), Box<dyn std::error::Error>> {
    let body: Value = serde_json::from_str(&std::env::var("RUSTMESH_TEST_CHAT")?)?;
    assert_eq!(body.pointer("/messages/0/role").and_then(Value::as_str), Some("system"));
    let prefix = body.pointer("/messages/0/content").and_then(Value::as_str)
        .ok_or("missing system instruction")?;
    assert!(prefix.len() >= 32);
    let mut headers = HeaderMap::new();
    assert!(extract_sticky_cache_key(&body, &headers).is_none());
    headers.insert("x-meshborne-cache-key", prefix.parse()?);
    assert!(extract_sticky_cache_key(&body, &headers).is_some_and(|(key, _)| key == prefix));
    Ok(())
}

/// Assigns a deterministic sticky KV slot (`id_slot`) for `(node_id, model, key)` and injects
/// `cache_prompt: true` + `id_slot` ONLY when the target endpoint is a `llama.cpp` / `Betelgeuse`
/// / `Strata` worker (avoiding HTTP 400 / 422 extra-field rejections on `vLLM`, `SGLang`, `mistral.rs`, or strict OpenAI backends -- `P1-01`).
pub fn assign_and_inject_sticky_kv_slot(
    st: &DaemonState,
    node_id: &str,
    model: &str,
    cache_key_opt: Option<&(String, u32)>,
    upstream_payload: &mut Value,
) -> Option<StickySlotAssignment> {
    let (key, approx_toks) = cache_key_opt?;
    let supports_llama_slot_fields = {
        let managed_kind = st.supervisor.lock().ok().and_then(|mut s| {
            s.list_workers()
                .into_iter()
                .find(|w| w.worker_id == node_id)
                .map(|w| w.engine)
        });
        match managed_kind {
            Some(
                crate::process_supervisor::RealEngineKind::LlamaServer
                | crate::process_supervisor::RealEngineKind::LlamaServerRpc
                | crate::process_supervisor::RealEngineKind::Betelgeuse
                | crate::process_supervisor::RealEngineKind::Strata
                | crate::process_supervisor::RealEngineKind::Tundra
                | crate::process_supervisor::RealEngineKind::IkLlamaCpp,
            ) => true,
            Some(_) => false,
            None => {
                // Remote QUIC OpenAI peer tunnels run `llama-server` on the peer; co-tenant upstream (LM Studio/llama-server) is opt-in only for peer tunnels.
                st.mesh_hub
                    .registry
                    .openai_tunnel_peers()
                    .iter()
                    .any(|(nid, _, _)| nid == node_id)
            }
        }
    };
    if !supports_llama_slot_fields {
        strip_llama_specific_speculation_fields(upstream_payload);
        return None;
    }
    let obj = upstream_payload.as_object_mut()?;
    let assignment = st.sticky_kv_slots.lock().ok()?
        .assign_slot(node_id, model, key, *approx_toks, now_epoch_s());
    obj.insert("cache_prompt".to_string(), Value::Bool(true));
    obj.insert("id_slot".to_string(), json!(assignment.slot_id));
    Some(assignment)
}

/// Double-speculation & schema-conflict guard: removes `llama.cpp`-specific speculative/slot fields
/// whenever a request targets an engine with its own native speculative loop (`Strata`, `Magnitude`,
/// `FreeToken`, `vLLM`, `SGLang`, `mistral.rs`).
pub fn strip_llama_specific_speculation_fields(upstream_payload: &mut Value) {
    if let Some(obj) = upstream_payload.as_object_mut() {
        for key in [
            "cache_prompt",
            "id_slot",
            "speculative_n_max",
            "speculative_n_min",
            "speculative_p_min",
            "ngram_n",
            "ngram_m",
        ] {
            obj.remove(key);
        }
    }
}

fn jit_autoload_single_flight(model_key: &str) -> std::sync::Arc<tokio::sync::Mutex<()>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<String, std::sync::Arc<tokio::sync::Mutex<()>>>>> =
        OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
    if guard.len() > 128 {
        guard.retain(|_, v| std::sync::Arc::strong_count(v) > 1);
    }
    guard
        .entry(model_key.to_ascii_lowercase())
        .or_insert_with(|| std::sync::Arc::new(tokio::sync::Mutex::new(())))
        .clone()
}

/// Compare an exact ID, cross-platform basename, GGUF stem or the base of
/// a complete shard set. Dots in a name are not file extensions.
pub(crate) fn matches_model_filename(path: &str, requested: &str) -> bool {
    let requested = requested.trim();
    let name = rustmesh_core::cross_os_file_name(path);
    if requested.is_empty() || name.is_empty() {
        return false;
    }
    if path.eq_ignore_ascii_case(requested) || name.eq_ignore_ascii_case(requested) {
        return true;
    }
    let Some(stem) = name.get(..name.len().saturating_sub(5))
        .filter(|stem| name[stem.len()..].eq_ignore_ascii_case(".gguf")) else {
        return false;
    };
    stem.eq_ignore_ascii_case(requested)
        || (stem.contains("-of-") && parse_multishard_gguf_name(name)
            .is_some_and(|(base, part, _)| part == 1 && base.eq_ignore_ascii_case(requested)))
}

pub(crate) fn jit_candidates(
    mut files: Vec<(String, PathBuf, u64)>,
    requested: &str,
) -> Vec<(String, PathBuf, u64)> {
    let requested = requested.trim();
    let auto = requested.is_empty() || ["rustmesh-auto", "meshborne-auto", "auto"]
        .iter().any(|s| requested.eq_ignore_ascii_case(s));
    files.retain(|(name, _, bytes)| {
        *bytes > 0 && rustmesh_core::classify_gguf_model_role(name) == "primary"
            && !name.to_ascii_lowercase().contains("draft")
            && (auto || matches_model_filename(name, requested))
    });
    if auto {
        // Preserve the largest-fit preference but verify each real layout.
        files.sort_by_key(|m| std::cmp::Reverse(m.2));
    } else if files.len() > 1 {
        files.retain(|(name, _, _)| name.eq_ignore_ascii_case(requested));
    }
    files
}

type LoadError = (axum::http::StatusCode, &'static str);

fn jit_budget(name: &str, default: impl FnOnce() -> u64) -> Result<u64, LoadError> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(default()),
        v => v.ok().and_then(|s| s.trim().parse::<u64>().ok())
            .and_then(|mib| mib.checked_mul(1 << 20))
            .ok_or((axum::http::StatusCode::SERVICE_UNAVAILABLE,
                "Invalid automatic loading budget in daemon configuration.")),
    }
}

pub(crate) fn chat_worker_request(
    name: &str,
    path: &Path,
    alias: &str,
    work: &rustmesh_core::wan_split_planner::SplitWorkload,
) -> crate::process_supervisor::SpawnWorkerRequest {
    let mut identity = blake3::Hasher::new();
    identity.update(name.as_bytes());
    identity.update(&[0]);
    identity.update(path.to_string_lossy().as_bytes());
    let digest = identity.finalize().to_hex();
    let launch = uuid::Uuid::new_v4().simple().to_string();
    crate::process_supervisor::SpawnWorkerRequest {
        worker_id: format!("auto-{}-{}-{}-{}", &digest[..20], work.context_tokens,
            work.parallel_slots, &launch[..8]),
        engine: "llama_server_rpc".into(),
        model: path.to_string_lossy().into_owned(),
        served_model_alias: Some(alias.into()),
        split_workload: Some(work.clone()),
        // The command builder selects model-appropriate speculation and
        // applies recorded negative calibrations. Its split guard excludes
        // an automatically discovered, unbudgeted draft model.
        spec_type: None,
        skip_spec_micro_gate: Some(false),
        keep_warm: Some(false),
        idle_ttl_secs: Some(300),
        wait_ready: Some(true),
        ..Default::default()
    }
}

fn size_chat_context(
    work: &mut rustmesh_core::wan_split_planner::SplitWorkload,
    requested: u32,
) -> Result<(), LoadError> {
    loop {
        work.context_tokens = requested.saturating_mul(work.parallel_slots);
        work.normalise();
        if work.context_tokens / work.parallel_slots >= requested {
            return Ok(());
        }
        if work.parallel_slots == 1 {
            return Err((axum::http::StatusCode::BAD_REQUEST,
                "Estimated prompt and output exceed the supported context window."));
        }
        work.parallel_slots = (work.parallel_slots / 2).max(1);
    }
}

#[test]
fn batch_chat_keeps_each_turn_within_its_slot() -> Result<(), LoadError> {
    use rustmesh_core::wan_split_planner::SplitWorkload;
    for requested in [1, 2_048, 16_385, 131_072, 131_073, 262_145, 524_288, 1_048_576, 2_097_152, 4_194_304] {
        let mut work = SplitWorkload::default();
        size_chat_context(&mut work, requested)?;
        assert!(work.context_tokens / work.parallel_slots >= requested);
        while work.parallel_slots > 1 {
            let previous = work.context_tokens;
            work.parallel_slots /= 2;
            size_chat_context(&mut work, requested)?;
            assert!(work.context_tokens / work.parallel_slots >= requested);
            assert!(work.context_tokens <= previous);
        }
    }
    assert!(size_chat_context(&mut SplitWorkload::default(), 4_194_305).is_err());
    assert!(size_chat_context(&mut SplitWorkload::default(), u32::MAX).is_err());
    Ok(())
}

pub(crate) fn chat_split_workload(
    prompt: u32,
    output: u32,
    priority: rustmesh_core::ProjectPriorityTier,
) -> Result<rustmesh_core::wan_split_planner::SplitWorkload, LoadError> {
    use rustmesh_core::wan_split_planner::{SplitGoal, SplitWorkload};
    let requested = prompt.saturating_add(output);
    // Batch workers first try concurrent slots. Admission retries with
    // fewer slots if memory is insufficient, preserving each turn's window.
    let batch = matches!(priority, rustmesh_core::ProjectPriorityTier::Tier2BackgroundBatch);
    let mut work = SplitWorkload {
        goal: if batch { SplitGoal::Throughput } else { SplitGoal::Interactive },
        context_tokens: requested,
        parallel_slots: if batch { 4 } else { 1 },
        prompt_tokens: Some(prompt),
        output_tokens: Some(output),
        max_host_layer_bytes: jit_budget("RUSTMESH_JIT_MAX_HOST_LAYER_MIB", || {
            rustmesh_core::wan_split_planner::cpu_budget_mib(
                rustmesh_hw::detect_host_free_ram_mib(),
                rustmesh_hw::detect_host_total_ram_mib(),
            ).saturating_mul(1 << 20)
        })?,
        max_wan_weight_bytes: jit_budget("RUSTMESH_JIT_MAX_WAN_WEIGHT_MIB", || 0)?,
        ..Default::default()
    };
    size_chat_context(&mut work, requested)?;
    Ok(work)
}

pub(crate) enum JitLoadTarget {
    Managed(crate::process_supervisor::RoutedWorkerTarget),
    Peer {
        node_id: String,
        base_url: String,
        served_model_alias: String,
        context_tokens_per_slot: u32,
    },
}

fn idle_jit_peer(st: &DaemonState, peer: &rustmesh_net::ConnectedPeerRecord, local_only: bool) -> bool {
    crate::routes_inference::peer_allowed_for_privacy(peer, local_only)
        && peer.heartbeat_age_s < rustmesh_core::PEER_HEARTBEAT_STALE_SECS
        && peer.active_requests == 0 && peer.node.warm_models.is_empty()
        && peer.remote_openai_port.is_none() && peer.local_openai_tunnel_base_url.is_none()
        && peer.gpus.len() == 1 && peer.last_tunnel_error.is_none()
        && st.workloads.lock().is_ok_and(|work| !work.in_flight.values().any(|r| r.routed_node == peer.node.node_id))
        && st.supervisor.lock().is_ok_and(|sup| peer.local_rpc_tunnel_endpoint.as_ref()
            .is_none_or(|ep| !sup.occupied_rpc_endpoints().contains(&ep.trim().to_ascii_lowercase())))
}

async fn verified_peer_slot(st: &DaemonState, base: &str, alias: &str, need: u32, slots: Option<u32>) -> Option<u32> {
    let root = base.trim_end_matches('/').strip_suffix("/v1")?;
    let models = st.http_client.get(format!("{base}/models")).timeout(Duration::from_secs(3)).send().await.ok()?;
    if !models.status().is_success() { return None; }
    let models = models.json::<Value>().await.ok()?;
    if !models.get("data")?.as_array()?.iter().any(|m| m.get("id").and_then(Value::as_str) == Some(alias)) {
        return None;
    }
    let props = st.http_client.get(format!("{root}/props")).timeout(Duration::from_secs(3)).send().await.ok()?;
    if !props.status().is_success() { return None; }
    let props = props.json::<Value>().await.ok()?;
    let slot = u32::try_from(props.pointer("/default_generation_settings/n_ctx")?.as_u64()?).ok()?;
    (slot >= need && slots.is_none_or(|n| props.get("total_slots").and_then(Value::as_u64) == Some(n as u64))).then_some(slot)
}

async fn try_jit_peer(
    st: &DaemonState, name: &str, path: &Path, bytes: u64, alias: &str,
    work: &rustmesh_core::wan_split_planner::SplitWorkload, local_only: bool,
) -> Option<JitLoadTarget> {
    use rustmesh_core::wan_split_planner::{plan_model_split, SplitPolicy};
    if rustmesh_core::total_gguf_model_bytes(path) != bytes { return None; }
    // Use the transfer service's own resolver. Never admit one file and
    // accidentally transfer another same-named model from a different root.
    let parent = path.parent()?;
    for shard in rustmesh_net::expand_multishard_gguf_names(name) {
        let expected = std::fs::canonicalize(parent.join(&shard)).ok()?;
        let resolved = std::fs::canonicalize(st.mesh_hub.registry.resolve_shard_path(&shard)?).ok()?;
        if resolved != expected { return None; }
    }
    let candidates = crate::routes_mesh::build_live_split_candidates(st);
    for peer in st.mesh_hub.registry.list_peers() {
        let Some(candidate) = candidates.iter().find(|c| c.node_id == peer.node.node_id && c.healthy && !c.stale) else { continue };
        let wan = rustmesh_core::wan_split_planner::is_wan_candidate(candidate);
        if !crate::routes_inference::peer_allowed_for_privacy(&peer, local_only) || (local_only && wan) { continue; }
        // A concurrent request may already have loaded this exact file while
        // this caller waited for the model lock. Reuse only a verified alias.
        if let Some(base) = peer.local_openai_tunnel_base_url.as_deref().filter(|_| peer.last_http_tunnel_error.is_none()) {
            if let Some(served) = peer.node.warm_models.iter().find(|m| m.as_str() == alias || m.as_str() == name) {
                if let Some(slot) = verified_peer_slot(st, base, served, work.context_tokens / work.parallel_slots, None).await {
                    return Some(JitLoadTarget::Peer { node_id: peer.node.node_id.clone(), base_url: base.into(),
                        served_model_alias: served.clone(), context_tokens_per_slot: slot });
                }
            }
        }
        if !idle_jit_peer(st, &peer, local_only) { continue; }
        if (local_only && wan) || (wan && work.max_wan_weight_bytes > 0 && bytes > work.max_wan_weight_bytes) {
            continue;
        }
        // This engine is local to the peer. Its own full-offload memory
        // geometry differs from a per-token RPC stage on the hub.
        let mut device = candidate.clone();
        device.is_hub = true;
        let mut native = work.clone();
        native.max_host_layer_bytes = 0;
        let path = path.to_path_buf();
        let plan = tokio::task::spawn_blocking(move || plan_model_split(
            &[device], &path, bytes as f64 / (1u64 << 30) as f64, SplitPolicy::LanOnly, &native,
        )).await.ok()?;
        if !plan.ok || plan.host_ram_spill_gib > 0.0
            || plan.layout.as_ref().is_none_or(|l| l.has_per_layer_input) { continue; }
        let host_mib = plan.layout.as_ref()?.input_host_gib * 1024.0;
        if host_mib > 0.0 {
            let Ok(inventory) = st.mesh_hub.registry.query_peer_system_inventory(&peer.node.node_id).await else { continue };
            let budget = rustmesh_core::wan_split_planner::cpu_budget_mib(inventory.free_ram_mib, inventory.total_ram_mib);
            if now_epoch_s().saturating_sub(inventory.collected_at_epoch_s) >= rustmesh_core::PEER_HEARTBEAT_STALE_SECS
                || host_mib > budget as f64 { continue; }
        }
        let endpoints = peer.local_rpc_tunnel_endpoint.iter().cloned().collect::<Vec<_>>();
        let _reservation = if endpoints.is_empty() { None } else {
            let Ok(guard) = crate::process_supervisor::RealProcessSupervisor::reserve_rpc_probe(&st.supervisor, &endpoints) else { continue };
            Some(guard)
        };
        // Recheck session and co-tenants after slow layout/inventory work.
        let Some(current) = st.mesh_hub.registry.list_peers().into_iter().find(|p|
            p.node.node_id == peer.node.node_id && p.connected_at_epoch_s == peer.connected_at_epoch_s
                && p.local_rpc_tunnel_endpoint == peer.local_rpc_tunnel_endpoint) else { continue };
        // Our reservation is now present, so validate the remaining idle
        // criteria using the same record with its RPC alias omitted.
        let mut idle = current.clone();
        idle.local_rpc_tunnel_endpoint = None;
        if !idle_jit_peer(st, &idle, local_only) || current.gpus[0].free_vram_mib < peer.gpus[0].free_vram_mib
            || current.gpus[0].wddm_safe_mib < peer.gpus[0].wddm_safe_mib { continue; }
        if !crate::routes_mesh::build_live_split_candidates(st).iter().any(|c|
            c.node_id == peer.node.node_id && c.healthy && !c.stale) { continue; }
        let spec = if rustmesh_core::is_ultra_sparse_moe_arch(&plan.layout.as_ref()?.architecture, name) {
            "none"
        } else { "ngram-mod,ngram-map-k4v" };
        let kv = match work.kv_bits { 4 => "q4_0", 8 => "q8_0", _ => "f16" };
        let Ok((served_model_alias, Some(base_url), _)) = st.mesh_hub.registry.remote_serve_model_if_idle_on_peer(
            &peer.node.node_id, name.into(), alias.into(), work.context_tokens, kv.into(), work.parallel_slots, spec.into(),
        ).await else { continue };
        if served_model_alias != alias { continue; }
        let Some(current) = st.mesh_hub.registry.list_peers().into_iter().find(|p| p.node.node_id == peer.node.node_id
            && p.local_openai_tunnel_base_url.as_deref() == Some(&base_url)
            && p.node.warm_models.iter().any(|m| m == alias)
            && crate::routes_inference::peer_allowed_for_privacy(p, local_only)) else { continue };
        let need = work.context_tokens / work.parallel_slots;
        let Some(slot) = verified_peer_slot(st, &base_url, alias, need, Some(work.parallel_slots)).await else { continue };
        return Some(JitLoadTarget::Peer { node_id: current.node.node_id, base_url, served_model_alias, context_tokens_per_slot: slot });
    }
    None
}

/// Snapshots KV slot 0 for each eligible idle local-GPU `llama-server` / `llama-server-rpc`
/// worker into compressed NVMe storage (`autoswap-<alias>.rmkv`) before stopping it cleanly.
/// Never touches active in-flight workers or external co-tenants; respects `keep_warm` pins
/// unless `include_pinned` is explicitly requested by an operator hot-swap action.
async fn evict_idle_local_workers_with_kv_save(
    st: &DaemonState,
    exclude_alias: &str,
    include_pinned: bool,
) -> (Vec<String>, Vec<Value>) {
    let candidates = {
        let sup_arc = Arc::clone(&st.supervisor);
        let ex = exclude_alias.to_string();
        tokio::task::spawn_blocking(move || {
            let mut sup = sup_arc.lock().unwrap_or_else(|p| p.into_inner());
            sup.list_swappable_idle_local_workers(&ex, include_pinned)
        })
        .await
        .unwrap_or_default()
    };
    let mut evicted_ids = Vec::new();
    let mut saved_sessions = Vec::new();
    for w in candidates {
        if matches!(
            w.engine,
            crate::process_supervisor::RealEngineKind::LlamaServer
                | crate::process_supervisor::RealEngineKind::LlamaServerRpc
        ) {
            let sid = crate::routes_diagnostics::autoswap_session_id_for_model(
                &w.served_model_alias,
            );
            if let Ok(meta) = crate::routes_diagnostics::save_kv_session_for_worker(
                st,
                &sid,
                0,
                &w.worker_id,
                w.port,
                &w.served_model_alias,
            )
            .await
            {
                saved_sessions.push(json!({
                    "session_id": meta.session_id,
                    "model": meta.model,
                    "tokens_saved": meta.tokens_saved,
                    "save_ms": meta.save_ms,
                    "compression_ratio_x": meta.compression_ratio_x,
                }));
            }
        }
        let sup_arc = Arc::clone(&st.supervisor);
        let wid = w.worker_id.clone();
        let stopped = tokio::task::spawn_blocking(move || {
            let mut sup = sup_arc.lock().unwrap_or_else(|p| p.into_inner());
            sup.stop_worker(&wid).is_ok()
        })
        .await
        .unwrap_or(false);
        if stopped {
            if let Ok(mut eng) = st.engine.lock() {
                eng.worker_supervisor.remove_worker(&w.worker_id);
            }
            evicted_ids.push(w.worker_id);
        }
    }
    if !evicted_ids.is_empty() {
        crate::ws_stream::invalidate_ws_snapshot_cache();
        let _ = st.ws_notify.send(());
        // Brief grace window for GPU driver VRAM release before spawning the incoming model.
        tokio::time::sleep(Duration::from_millis(450)).await;
    }
    (evicted_ids, saved_sessions)
}

/// Automatically restores an explicit or `autoswap-<alias>` compressed KV checkpoint into slot 0
/// of a freshly spawned `llama-server` / `llama-server-rpc` worker (`<40 ms` cold resume).
async fn try_auto_restore_kv_for_worker(
    st: &DaemonState,
    summary: &crate::process_supervisor::ManagedWorkerSummary,
    explicit_session_id: Option<&str>,
) -> Option<Value> {
    if !matches!(
        summary.engine,
        crate::process_supervisor::RealEngineKind::LlamaServer
            | crate::process_supervisor::RealEngineKind::LlamaServerRpc
    ) {
        return None;
    }
    let candidate_sid = explicit_session_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            crate::routes_diagnostics::autoswap_session_id_for_model(&summary.served_model_alias)
        });
    let sid_check = candidate_sid.clone();
    let exists = tokio::task::spawn_blocking(move || {
        crate::routes_diagnostics::has_persisted_kv_session(&sid_check)
    })
    .await
    .unwrap_or(false);
    if !exists {
        return None;
    }
    match crate::routes_diagnostics::restore_kv_session_for_worker(st, &candidate_sid, 0, summary.port)
        .await
    {
        Ok((sid, tokens_restored, restored_bytes, cold_resume_ms)) => {
            rustmesh_core::record_flight_event(
                "hot_swap",
                "kv_auto_cold_resume",
                "info",
                json!({
                    "session_id": sid,
                    "worker_id": summary.worker_id,
                    "model": summary.served_model_alias,
                    "tokens_restored": tokens_restored,
                    "cold_resume_ms": cold_resume_ms,
                }),
            );
            Some(json!({
                "session_id": sid,
                "tokens_restored": tokens_restored,
                "restored_bytes": restored_bytes,
                "cold_resume_ms": cold_resume_ms,
            }))
        }
        Err(_) => None,
    }
}

/// Automatic admission uses supervised workers or a peer command that
/// atomically refuses resident replacement on the peer itself. When local VRAM
/// is full solely because of idle unpinned RustMesh workers, transparently
/// snapshots their KV slots to NVMe, evicts them cleanly, loads the requested
/// model, and cold-resumes its saved KV state if present (`F1`).
pub(crate) async fn try_jit_autoload_model(
    st: &DaemonState,
    requested_model: &str,
    headers: &HeaderMap,
    prompt: u32,
    output: u32,
    priority: rustmesh_core::ProjectPriorityTier,
    allow_hub: bool,
) -> Result<Option<JitLoadTarget>, LoadError> {
    use axum::http::StatusCode;
    use crate::routes_mesh::{spawn_managed_worker, SpawnOrigin};
    if ["x-rustmesh-jit-load", "x-meshborne-jit-load"].iter().any(|key| {
        headers.get_all(*key).iter().any(|v| v.to_str().map_or(true, |s| {
            s.trim().eq_ignore_ascii_case("off") || s.trim().eq_ignore_ascii_case("false")
        }))
    }) {
        return Ok(None);
    }
    let explicit_session_id = headers
        .get("x-rustmesh-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let scan = st.clone();
    let model = requested_model.to_owned();
    let files = tokio::task::spawn_blocking(move || {
        jit_candidates(discover_local_gguf_files(&scan), &model)
    }).await.map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, "Local model discovery failed."))?;
    if files.is_empty() {
        return Ok(None);
    }
    let initial_work = tokio::task::spawn_blocking(move || {
        chat_split_workload(prompt, output, priority)
    }).await.map_err(|_| (StatusCode::SERVICE_UNAVAILABLE,
        "Host memory discovery failed during automatic loading."))??;
    let local_only = crate::is_local_only_requested(headers);
    let unavailable = (StatusCode::SERVICE_UNAVAILABLE,
        "No eligible placement for the requested model, context and memory limits. Check the split preview.");
    for (name, path, bytes) in files {
        let mut work = initial_work.clone();
        let alias = Path::new(&name).file_stem().and_then(|n| n.to_str()).ok_or(unavailable)?;
        let lock = jit_autoload_single_flight(&name);
        let _guard = lock.lock().await;
        // Other callers can refer to the same file by stem or full filename.
        let allowed = crate::routes_inference::local_rpc_routes(st, local_only);
        if let Some(target) = st.supervisor.lock().ok().and_then(|mut s| {
            s.peek_chat_route(&name, None, allowed.as_ref(),
                work.context_tokens / work.parallel_slots, allow_hub)
        }) {
            return Ok(Some(JitLoadTarget::Managed(target)));
        }
        let origin = SpawnOrigin::Chat { allow_hub };
        let mut hot_swap_attempted = false;
        let summary = loop {
            if let Some(target) = try_jit_peer(st, &name, &path, bytes, alias, &work, local_only).await {
                return Ok(Some(target));
            }
            let req = chat_worker_request(&name, &path, alias, &work);
            match Box::pin(spawn_managed_worker(st.clone(), headers, req, origin)).await {
                Ok(launch) => break Some(launch.summary),
                Err((StatusCode::UNPROCESSABLE_ENTITY, _)) if work.parallel_slots > 1 => {
                    work.parallel_slots = (work.parallel_slots / 2).max(1);
                    size_chat_context(&mut work, prompt.saturating_add(output))?;
                }
                Err((StatusCode::UNPROCESSABLE_ENTITY | StatusCode::INSUFFICIENT_STORAGE, _))
                    if allow_hub && !hot_swap_attempted =>
                {
                    hot_swap_attempted = true;
                    let (evicted, saved) =
                        evict_idle_local_workers_with_kv_save(st, alias, false).await;
                    if evicted.is_empty() {
                        break None;
                    }
                    rustmesh_core::record_flight_event(
                        "hot_swap",
                        "auto_evicted_idle_workers",
                        "info",
                        json!({
                            "incoming_model": alias,
                            "evicted_workers": evicted,
                            "saved_kv_sessions": saved,
                        }),
                    );
                }
                Err((StatusCode::UNPROCESSABLE_ENTITY, _)) => break None,
                // A failed pending worker is cleaned up by its readiness guard.
                // Try the remaining discovered candidates instead of letting one
                // incompatible model or a changing placement suppress fallback.
                Err((StatusCode::BAD_REQUEST | StatusCode::CONFLICT | StatusCode::BAD_GATEWAY
                    | StatusCode::INSUFFICIENT_STORAGE | StatusCode::SERVICE_UNAVAILABLE, _)) => {
                    break None;
                }
                Err((status, _)) => return Err((status,
                    "Automatic worker admission or startup failed. Check worker readiness and available memory.")),
            }
        };
        let Some(summary) = summary else { continue };
        let _ = try_auto_restore_kv_for_worker(st, &summary, explicit_session_id.as_deref()).await;
        let allowed = crate::routes_inference::local_rpc_routes(st, local_only);
        return st.supervisor.lock().ok().and_then(|mut s| {
            s.peek_chat_route(&name, Some(&summary.worker_id), allowed.as_ref(),
                work.context_tokens / work.parallel_slots, allow_hub)
                .filter(|t| t.pid == summary.pid && t.base_url == summary.base_url
                    && t.served_model_alias == alias && t.rpc_peers == summary.rpc_peers)
        }).map(|target| Some(JitLoadTarget::Managed(target))).ok_or(unavailable);
    }
    // JIT placement is optional. Existing authorised warm peers or the
    // configured upstream may serve even when this host cannot cold-load.
    Ok(None)
}

/// `POST /v1/rustmesh/models/hot-swap`: Explicit cluster-wide model hot-swap with automatic
/// pre-eviction KV slot snapshotting and post-load compressed KV cold-resume (`F1`).
pub(crate) async fn models_hot_swap_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    use axum::http::StatusCode;
    use crate::routes_mesh::{spawn_managed_worker, SpawnOrigin};
    let model_raw = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if model_raw.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "model alias or filename is required." })),
        );
    }
    let session_id = payload
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let force_evict_pinned = payload
        .get("force_evict_pinned")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let local_only = crate::is_local_only_requested(&headers);
    let allowed = crate::routes_inference::local_rpc_routes(&st, local_only);

    // 1. Fast path: requested model is already warm & ready in VRAM.
    if let Some((target, worker_port)) = st.supervisor.lock().ok().and_then(|mut sup| {
        let target = sup.peek_chat_route(model_raw, None, allowed.as_ref(), 0, true)?;
        let port = sup
            .list_workers()
            .into_iter()
            .find(|w| w.worker_id == target.worker_id)
            .map(|w| w.port)?;
        Some((target, port))
    }) {
        let mut restored = None;
        if let Some(ref sid) = session_id {
            match crate::routes_diagnostics::restore_kv_session_for_worker(
                &st,
                sid,
                0,
                worker_port,
            )
            .await
            {
                Ok((res_sid, tokens, bytes, ms)) => {
                    restored = Some(json!({
                        "session_id": res_sid,
                        "tokens_restored": tokens,
                        "restored_bytes": bytes,
                        "cold_resume_ms": ms,
                    }));
                }
                Err(err) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "ok": false,
                            "swapped": false,
                            "worker_id": target.worker_id,
                            "model": target.served_model_alias,
                            "error": format!(
                                "Model '{}' is warm on '{}', but KV cold-resume failed: {err}",
                                target.served_model_alias, target.worker_id
                            ),
                        })),
                    );
                }
            }
        }
        let msg = if let Some(ref r) = restored {
            format!(
                "Model '{}' is already warm on '{}' and cold-resumed KV session '{}' in {:.1} ms.",
                target.served_model_alias,
                target.worker_id,
                r.get("session_id").and_then(Value::as_str).unwrap_or("session"),
                r.get("cold_resume_ms").and_then(Value::as_f64).unwrap_or(0.0)
            )
        } else {
            format!(
                "Model '{}' is already warm and ready on '{}'.",
                target.served_model_alias, target.worker_id
            )
        };
        return (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "swapped": false,
                "worker_id": target.worker_id,
                "model": target.served_model_alias,
                "evicted_workers": [],
                "saved_outgoing_sessions": [],
                "restored_session": restored,
                "message": msg,
            })),
        );
    }

    // 2. Resolve model GGUF on disk.
    let scan_st = st.clone();
    let model_owned = model_raw.to_string();
    let files = tokio::task::spawn_blocking(move || {
        jit_candidates(discover_local_gguf_files(&scan_st), &model_owned)
    })
    .await
    .unwrap_or_default();
    let Some((name, path, bytes)) = files.into_iter().next() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": format!("Model '{model_raw}' was not found in registered local model directories."),
            })),
        );
    };
    let alias = Path::new(&name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&name)
        .to_string();
    let lock = jit_autoload_single_flight(&name);
    let _guard = lock.lock().await;

    let work = match tokio::task::spawn_blocking(|| {
        chat_split_workload(4_096, 1_024, rustmesh_core::ProjectPriorityTier::Tier0Realtime)
    })
    .await
    {
        Ok(Ok(w)) => w,
        _ => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({ "ok": false, "error": "Host memory discovery failed during hot-swap." })),
            );
        }
    };

    // 3. When no local NVMe KV session was explicitly requested, prefer an idle remote peer first;
    //    otherwise save outgoing KV + evict idle local workers + spawn on Hub + cold-resume KV.
    if session_id.is_none() {
        if let Some(JitLoadTarget::Peer {
            node_id,
            base_url,
            served_model_alias,
            ..
        }) = try_jit_peer(&st, &name, &path, bytes, &alias, &work, local_only).await
        {
            return (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "swapped": true,
                    "placement": "remote_peer",
                    "node_id": node_id,
                    "base_url": base_url,
                    "model": served_model_alias,
                    "evicted_workers": [],
                    "saved_outgoing_sessions": [],
                    "restored_session": null,
                    "message": format!("Hot-swapped '{}' onto remote peer '{}'.", served_model_alias, node_id),
                })),
            );
        }
    }

    let (evicted_workers, saved_outgoing_sessions) =
        evict_idle_local_workers_with_kv_save(&st, &alias, force_evict_pinned).await;
    let req = chat_worker_request(&name, &path, &alias, &work);
    match Box::pin(spawn_managed_worker(
        st.clone(),
        &headers,
        req,
        SpawnOrigin::Chat { allow_hub: true },
    ))
    .await
    {
        Ok(launch) => {
            let restored =
                try_auto_restore_kv_for_worker(&st, &launch.summary, session_id.as_deref()).await;
            let resume_note = restored
                .as_ref()
                .map(|r| {
                    format!(
                        " + cold-resumed '{}' in {:.1} ms",
                        r.get("session_id").and_then(Value::as_str).unwrap_or("kv"),
                        r.get("cold_resume_ms").and_then(Value::as_f64).unwrap_or(0.0)
                    )
                })
                .unwrap_or_default();
            let msg = format!(
                "Hot-swapped '{}' onto '{}' (saved {} outgoing KV session(s), evicted {} idle worker(s){}).",
                launch.summary.served_model_alias,
                launch.summary.worker_id,
                saved_outgoing_sessions.len(),
                evicted_workers.len(),
                resume_note
            );
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "swapped": true,
                    "placement": "local_hub",
                    "worker": launch.summary,
                    "evicted_workers": evicted_workers,
                    "saved_outgoing_sessions": saved_outgoing_sessions,
                    "restored_session": restored,
                    "message": msg,
                })),
            )
        }
        Err((status, Json(err_body))) => {
            let err_msg = err_body
                .get("error")
                .and_then(|e| e.as_str().or_else(|| e.get("message").and_then(Value::as_str)))
                .unwrap_or("Hot-swap worker launch failed.")
                .to_string();
            (
                status,
                Json(json!({
                    "ok": false,
                    "error": err_msg,
                    "evicted_workers": evicted_workers,
                    "saved_outgoing_sessions": saved_outgoing_sessions,
                })),
            )
        }
    }
}

/// Zero-VRAM On-Demand Vision (`mmproj`) Lifecycle:
/// Dynamically locates a matching local `mmproj-*.gguf` sidecar for `requested_model` (or the
/// currently active text worker's GGUF path) and spawns/reuses a short-lived ephemeral vision
/// worker (`idle_ttl_secs = 45`, `keep_warm = false`, CPU-offloaded when free VRAM `< 12 GiB`).
/// After 45s without image turns, the idle reaper terminates the worker back to `0.00 GiB` VRAM!
pub(crate) async fn try_spawn_ondemand_vision_worker(
    st: &DaemonState,
    requested_model: &str,
    active_resolved_model: Option<&str>,
    headers: &HeaderMap,
    required_context: u32,
    free_vram_mib: u64,
    allow_hub: bool,
) -> Option<crate::process_supervisor::RoutedWorkerTarget> {
    use crate::routes_mesh::{spawn_managed_worker, SpawnOrigin};
    if !allow_hub {
        return None;
    }
    let local_only = crate::is_local_only_requested(headers);
    let allowed = crate::routes_inference::local_rpc_routes(st, local_only);

    // 1. Fast path: reuse an already-warm vision worker if one is ready for this model.
    if let Some(target) = st.supervisor.lock().ok().and_then(|mut sup| {
        sup.peek_vision_chat_route(
            requested_model,
            None,
            allowed.as_ref(),
            required_context,
            allow_hub,
        )
        .or_else(|| {
            active_resolved_model.and_then(|rm| {
                sup.peek_vision_chat_route(rm, None, allowed.as_ref(), required_context, allow_hub)
            })
        })
    }) {
        return Some(target);
    }

    // 2. Discover local GGUF files and match a sibling/catalog `mmproj-*.gguf` dynamically.
    let scan_st = st.clone();
    let req_model_owned = requested_model.to_string();
    let active_rm_owned = active_resolved_model.map(str::to_string);
    let matched = tokio::task::spawn_blocking(move || {
        let all_files = discover_local_gguf_files(&scan_st);
        let (target_name, target_path) = active_rm_owned
            .as_deref()
            .filter(|p| Path::new(p).is_file())
            .map(|p| {
                (
                    rustmesh_core::cross_os_file_name(p).to_string(),
                    PathBuf::from(p),
                )
            })
            .or_else(|| {
                jit_candidates(all_files.clone(), &req_model_owned)
                    .into_iter()
                    .next()
                    .map(|(n, p, _)| (n, p))
            })?;

        let mut available_paths: Vec<String> = all_files
            .iter()
            .map(|(_, p, _)| p.to_string_lossy().into_owned())
            .collect();
        // Also inspect immediate sibling files in the target model's parent directory.
        if let Some(parent) = target_path.parent() {
            if let Ok(rd) = std::fs::read_dir(parent) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    {
                        let s = p.to_string_lossy().into_owned();
                        if !available_paths.contains(&s) {
                            available_paths.push(s);
                        }
                    }
                }
            }
        }
        let mmproj_path = rustmesh_core::auto_match_vision_mmproj(&target_name, &available_paths)?;
        Some((target_name, target_path, mmproj_path))
    })
    .await
    .ok()
    .flatten()?;

    let (target_name, target_path, mmproj_path) = matched;
    let alias = Path::new(&target_name)
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or(&target_name)
        .to_string();

    // 3. Single-flight lock per vision model so concurrent image turns never double-spawn.
    let lock = jit_autoload_single_flight(&format!("vision::{target_name}"));
    let _guard = lock.lock().await;
    if let Some(target) = st.supervisor.lock().ok().and_then(|mut sup| {
        sup.peek_vision_chat_route(
            &target_name,
            None,
            allowed.as_ref(),
            required_context,
            allow_hub,
        )
    }) {
        return Some(target);
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(target_name.as_bytes());
    hasher.update(&[0]);
    hasher.update(mmproj_path.as_bytes());
    let digest = hasher.finalize().to_hex();
    let launch_nonce = uuid::Uuid::new_v4().simple().to_string();
    let worker_id = format!("vision-ondemand-{}-{}", &digest[..12], &launch_nonce[..6]);
    let no_mmproj_offload = free_vram_mib < 12_288;

    let req = crate::process_supervisor::SpawnWorkerRequest {
        worker_id: worker_id.clone(),
        engine: "llama_server".into(),
        model: target_path.to_string_lossy().into_owned(),
        served_model_alias: Some(alias.clone()),
        context_tokens: Some(required_context.clamp(4_096, 32_768)),
        parallel_slots: Some(1),
        n_gpu_layers: Some(999),
        mmproj_path: Some(mmproj_path.clone()),
        no_mmproj_offload: Some(no_mmproj_offload),
        idle_ttl_secs: Some(45),
        keep_warm: Some(false),
        wait_ready: Some(true),
        skip_spec_micro_gate: Some(true),
        ..Default::default()
    };

    let launch = Box::pin(spawn_managed_worker(
        st.clone(),
        headers,
        req,
        SpawnOrigin::Chat { allow_hub },
    ))
    .await
    .ok()?;

    rustmesh_core::record_flight_event(
        "vision_lifecycle",
        "ondemand_mmproj_spawned",
        "info",
        json!({
            "worker_id": &launch.summary.worker_id,
            "model": target_name,
            "mmproj": rustmesh_core::cross_os_file_name(&mmproj_path),
            "no_mmproj_offload": no_mmproj_offload,
            "idle_ttl_secs": 45,
        }),
    );
    let _ = st.ws_notify.send(());

    st.supervisor.lock().ok().and_then(|mut sup| {
        sup.peek_vision_chat_route(
            &alias,
            Some(&launch.summary.worker_id),
            allowed.as_ref(),
            required_context,
            allow_hub,
        )
        .filter(|t| t.pid == launch.summary.pid && t.base_url == launch.summary.base_url)
    })
}

// ============================================================================
// HTTP HANDLERS (v2.0.0)
// ============================================================================


mod fleet_model_sync;
mod model_dir_and_delete;
mod ota_and_bench;
mod yield_and_pull;
pub use fleet_model_sync::*;
pub use model_dir_and_delete::*;
pub use ota_and_bench::*;
pub use yield_and_pull::*;
