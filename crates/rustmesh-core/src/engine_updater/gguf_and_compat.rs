//! Engine release/version types, GGUF header architecture inspection, PLE table offload & skew checks.

use super::*;

pub const LLAMA_CPP_RELEASES_API_URL: &str =
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10";
pub const LLAMA_CPP_RELEASE_BY_TAG_API_PREFIX: &str =
    "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags";
pub const MAX_TOLERATED_RPC_BUILD_SKEW: u64 = 10;
pub const PLE_CPU_OFFLOAD_OVERRIDE: &str = r"per_layer_token_embd\.weight=CPU";

/// Parsed version details from probing a local `llama-server` or `rpc-server` binary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngineBinaryVersionInfo {
    pub binary_path: String,
    pub build_number: Option<u64>,
    pub raw_version_line: String,
    pub probe_ok: bool,
}

/// Fast (< 0.5 ms) inspection of a `.gguf` binary header (first 256 KiB) or filename hint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GgufQuickInspection {
    pub architecture: Option<String>,
    pub model_name: Option<String>,
    pub gguf_version: Option<u32>,
    #[serde(default)]
    pub block_count: Option<u32>,
    #[serde(default)]
    pub expert_count: Option<u32>,
    #[serde(default)]
    pub vocab_size: Option<u32>,
    #[serde(default)]
    pub embedding_length: Option<u32>,
    pub has_per_layer_token_embd: bool,
    pub inspected_binary_header: bool,
}

/// Compatibility & tensor-offload check between a target GGUF model and installed engine build.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineModelCompatibility {
    pub model_hint: String,
    pub architecture: String,
    pub installed_build: Option<u64>,
    pub min_required_build: u64,
    pub compatible: bool,
    pub needs_upgrade: bool,
    pub has_per_layer_token_embd: bool,
    pub recommended_tensor_overrides: Vec<String>,
    pub rationale: String,
}

/// Single release archive selected from upstream `ggml-org/llama.cpp` GitHub Releases.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngineReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub size_bytes: u64,
    pub expected_sha256: Option<String>,
    pub role: String, // "engine_primary" | "cuda_runtime"
}

/// Selected upstream release plan for a specific OS, CPU arch, and GPU backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineReleasePlan {
    pub repo: String,
    pub tag_name: String,
    pub build_number: u64,
    pub published_at: String,
    pub os_family: String,
    pub arch: String,
    pub backend: String,
    pub assets: Vec<EngineReleaseAsset>,
}

/// Input options for an atomic, SHA-256 verified inference engine upgrade.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineUpgradeOptions {
    pub target_dir: PathBuf,
    pub requested_tag: Option<String>,
    pub backend: String, // "auto" | "cuda" | "cuda12" | "cuda13" | "vulkan" | "rocm" | "metal" | "cpu"
    pub include_cudart: bool,
    pub dry_run: bool,
    pub stage_only: bool,
    pub os_family: String,
    pub arch: String,
}

/// Detailed result of an engine upgrade check, staging run, or live atomic swap.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineUpgradeReport {
    pub ok: bool,
    pub mode: String, // "dry_run" | "staged_only" | "upgraded" | "already_current"
    pub previous_build: Option<u64>,
    pub target_tag: String,
    pub target_build: u64,
    pub target_dir: String,
    pub staged_dir: Option<String>,
    pub backup_dir: Option<String>,
    #[serde(default)]
    pub downloads_dir: Option<String>,
    #[serde(default)]
    pub downloaded_archives: Vec<String>,
    pub verified_sha256s: Vec<String>,
    pub smoke_test_version: Option<String>,
    #[serde(default)]
    pub rpc_server_present: bool,
    pub rolled_back: bool,
    pub message: String,
}

/// Verified staged `llama.cpp` release sitting in `<parent>/.engine-upgrade-staging/<tag>/extracted/`
/// ready for instant atomic activation without re-downloading or re-extracting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StagedEngineBuildInfo {
    pub tag_name: String,
    pub build_number: u64,
    pub staged_dir: String,
    pub raw_version_line: String,
    pub rpc_server_present: bool,
}

/// Cross-fleet RPC engine build skew report across Hub and enrolled peers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FleetEngineSkewReport {
    pub hub_build: Option<u64>,
    pub min_build: Option<u64>,
    pub max_build: Option<u64>,
    pub skew_detected: bool,
    pub outdated_nodes: Vec<String>,
    pub recommended_action: String,
}

/// Parses a `llama.cpp` build number from `--version` stdout/stderr or a GitHub tag (`b13360`).
///
/// Handles all upstream formats:
/// - `version: 1.1.1-dev (build 13360, commit ef7927ca1)` -> `Some(13360)`
/// - `version: 9500 (a1b2c3d4)` -> `Some(9500)`
/// - `b13360` -> `Some(13360)`
pub fn parse_llama_cpp_build_number(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('b').or_else(|| trimmed.strip_prefix('B')) {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            return rest.parse::<u64>().ok();
        }
    }
    let lower = raw.to_ascii_lowercase();
    for (pos, _) in lower.match_indices("build ") {
        let digits: String = lower[pos + 6..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(n) = digits.parse::<u64>() {
            if n > 0 {
                return Some(n);
            }
        }
    }
    if let Some(pos) = lower.find("version:") {
        let after = lower[pos + 8..].trim_start();
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        // Only treat leading digits as build number if not semver (`1.1.1`)
        if !digits.is_empty() && !after[digits.len()..].starts_with('.') {
            if let Ok(n) = digits.parse::<u64>() {
                if n >= 1_000 {
                    return Some(n);
                }
            }
        }
    }
    None
}

type BinaryVersionCacheKey = (PathBuf, u64, Option<std::time::SystemTime>);

fn llama_binary_version_cache() -> &'static std::sync::Mutex<std::collections::HashMap<BinaryVersionCacheKey, EngineBinaryVersionInfo>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<BinaryVersionCacheKey, EngineBinaryVersionInfo>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Runs `<bin> --version` windowlessly with a hard 3.5s timeout and extracts the build number,
/// caching successful probes by `(target_bin, file_len, modified_mtime)` so repeated worker spawns
/// take `< 5 us` instead of reloading CUDA DLLs (`1.5-2.5s`) on every launch.
/// Never executes `ggml-rpc-server --version` directly (llama.cpp b13360 ignores `--version` and
/// binds port 50052 forever); redirects to sibling `llama-server` when pointed at an RPC binary.
pub fn probe_llama_binary_version(bin: &Path) -> EngineBinaryVersionInfo {
    probe_llama_binary_version_inner(bin, true)
}

/// Runs `<bin> --version` bypassing the `(path, len, mtime)` cache and invalidating any stale
/// cached entry for that binary path (mandatory for post-swap engine upgrade smoke verification).
pub fn probe_llama_binary_version_uncached(bin: &Path) -> EngineBinaryVersionInfo {
    probe_llama_binary_version_inner(bin, false)
}

fn probe_llama_binary_version_inner(bin: &Path, use_cache: bool) -> EngineBinaryVersionInfo {
    let is_rpc_bin = bin
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains("rpc-server"));
    let target_bin: PathBuf = if is_rpc_bin {
        let sib_name = if cfg!(target_os = "windows") {
            "llama-server.exe"
        } else {
            "llama-server"
        };
        if let Some(sib) = bin.parent().map(|d| d.join(sib_name)).filter(|p| p.is_file()) {
            sib
        } else {
            return EngineBinaryVersionInfo {
                binary_path: bin.display().to_string(),
                build_number: None,
                raw_version_line: "rpc_server_no_version_flag".to_string(),
                probe_ok: false,
            };
        }
    } else {
        bin.to_path_buf()
    };

    let cache_key: Option<BinaryVersionCacheKey> = std::fs::metadata(&target_bin)
        .ok()
        .map(|m| (target_bin.clone(), m.len(), m.modified().ok()));
    if use_cache {
        if let Some(ref key) = cache_key {
            if let Ok(guard) = llama_binary_version_cache().lock() {
                if let Some(cached) = guard.get(key) {
                    let mut hit = cached.clone();
                    hit.binary_path = bin.display().to_string();
                    return hit;
                }
            }
        }
    } else if let Ok(mut guard) = llama_binary_version_cache().lock() {
        guard.retain(|(p, _, _), _| p != &target_bin);
    }

    let mut cmd = Command::new(&target_bin);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(parent) = target_bin.parent() {
        if parent.is_dir() {
            cmd.current_dir(parent);
            crate::apply_engine_shared_lib_env(&mut cmd, parent);
        }
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    match cmd.spawn() {
        Ok(mut child) => {
            use std::io::Read;
            let mut stdout_pipe = child.stdout.take();
            let mut stderr_pipe = child.stderr.take();
            let out_h = std::thread::spawn(move || {
                let mut buf = Vec::new();
                if let Some(ref mut r) = stdout_pipe {
                    let _ = r.take(65_536).read_to_end(&mut buf);
                }
                buf
            });
            let err_h = std::thread::spawn(move || {
                let mut buf = Vec::new();
                if let Some(ref mut r) = stderr_pipe {
                    let _ = r.take(65_536).read_to_end(&mut buf);
                }
                buf
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(3_500);
            let exit_ok = loop {
                match child.try_wait() {
                    Ok(Some(st)) => break st.success(),
                    Ok(None) if std::time::Instant::now() < deadline => {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        drop(out_h);
                        drop(err_h);
                        return EngineBinaryVersionInfo {
                            binary_path: bin.display().to_string(),
                            build_number: None,
                            raw_version_line: "probe_timeout_3500ms".to_string(),
                            probe_ok: false,
                        };
                    }
                }
            };
            let stdout_bytes = out_h.join().unwrap_or_default();
            let stderr_bytes = err_h.join().unwrap_or_default();
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&stdout_bytes),
                String::from_utf8_lossy(&stderr_bytes)
            );
            let first_line = combined
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && l.to_ascii_lowercase().contains("version"))
                .or_else(|| combined.lines().map(str::trim).find(|l| !l.is_empty()))
                .unwrap_or("")
                .to_string();
            let build = parse_llama_cpp_build_number(&combined);
            let info = EngineBinaryVersionInfo {
                binary_path: bin.display().to_string(),
                build_number: build,
                raw_version_line: first_line,
                probe_ok: exit_ok && build.is_some(),
            };
            if info.probe_ok {
                if let Some(key) = cache_key {
                    if let Ok(mut guard) = llama_binary_version_cache().lock() {
                        if guard.len() >= 32 {
                            guard.clear();
                        }
                        guard.insert(key, info.clone());
                    }
                }
            }
            info
        }
        Err(e) => EngineBinaryVersionInfo {
            binary_path: bin.display().to_string(),
            build_number: None,
            raw_version_line: format!("probe_failed: {e}"),
            probe_ok: false,
        },
    }
}

/// Reads the first 256 KiB of a `.gguf` file (taking < 0.5 ms even for 40+ GB models) to extract
/// `general.architecture`, `general.name`, and detect `per_layer_token_embd.weight` lookup tables.
pub fn inspect_gguf_header_quick(path: &Path) -> GgufQuickInspection {
    let fname_hint = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let fallback_ple = filename_implies_ple_table(fname_hint);

    let Ok(mut f) = File::open(path) else {
        return GgufQuickInspection {
            architecture: infer_arch_from_name(fname_hint),
            model_name: None,
            gguf_version: None,
            block_count: None,
            expert_count: None,
            vocab_size: None,
            embedding_length: None,
            has_per_layer_token_embd: fallback_ple,
            inspected_binary_header: false,
        };
    };

    const MAX_SCAN: usize = 524_288;
    let mut buf = vec![0u8; MAX_SCAN];
    let mut total_read = 0usize;
    while total_read < MAX_SCAN {
        match f.read(&mut buf[total_read..]) {
            Ok(0) => break,
            Ok(k) => total_read += k,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    if total_read < 24 {
        return GgufQuickInspection {
            architecture: infer_arch_from_name(fname_hint),
            model_name: None,
            gguf_version: None,
            block_count: None,
            expert_count: None,
            vocab_size: None,
            embedding_length: None,
            has_per_layer_token_embd: fallback_ple,
            inspected_binary_header: false,
        };
    }
    buf.truncate(total_read);

    if &buf[0..4] != b"GGUF" {
        return GgufQuickInspection {
            architecture: infer_arch_from_name(fname_hint),
            model_name: None,
            gguf_version: None,
            block_count: None,
            expert_count: None,
            vocab_size: None,
            embedding_length: None,
            has_per_layer_token_embd: fallback_ple,
            inspected_binary_header: false,
        };
    }

    let version = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let arch = extract_gguf_string_kv(&buf, b"general.architecture")
        .or_else(|| infer_arch_from_name(fname_hint));
    let model_name = extract_gguf_string_kv(&buf, b"general.name");
    let block_count = arch
        .as_deref()
        .and_then(|a| extract_gguf_uint_kv_bounded(&buf, format!("{a}.block_count").as_bytes(), 1, 1024));
    let expert_count = arch
        .as_deref()
        .and_then(|a| extract_gguf_uint_kv_bounded(&buf, format!("{a}.expert_count").as_bytes(), 1, 1024));
    let vocab_size = arch
        .as_deref()
        .and_then(|a| extract_gguf_uint_kv_bounded(&buf, format!("{a}.vocab_size").as_bytes(), 256, 2_000_000))
        .or_else(|| extract_gguf_array_len_kv(&buf, b"tokenizer.ggml.tokens", 256, 2_000_000));
    let embedding_length = arch
        .as_deref()
        .and_then(|a| extract_gguf_uint_kv_bounded(&buf, format!("{a}.embedding_length").as_bytes(), 64, 131_072));
    let has_tensor_marker = find_subslice(&buf, b"per_layer_token_embd").is_some();
    let arch_implies_ple = arch
        .as_deref()
        .is_some_and(arch_uses_static_ple_table);

    GgufQuickInspection {
        architecture: arch,
        model_name,
        gguf_version: Some(version),
        block_count,
        expert_count,
        vocab_size,
        embedding_length,
        has_per_layer_token_embd: has_tensor_marker || arch_implies_ple || fallback_ple,
        inspected_binary_header: true,
    }
}

/// Scans a GGUF v2/v3 header slice for a string KV entry (`u64 key_len` + `key` + `u32 type=8` + `u64 val_len` + `val`).
fn extract_gguf_string_kv(buf: &[u8], key: &[u8]) -> Option<String> {
    let mut offset = 0usize;
    while let Some(rel) = find_subslice(&buf[offset..], key) {
        let pos = offset + rel;
        let after_key = pos + key.len();
        // Verify preceding 8-byte little-endian key length matches `key.len()`
        let len_ok = pos >= 8 && {
            let klen = u64::from_le_bytes(buf[pos - 8..pos].try_into().ok()?) as usize;
            klen == key.len()
        };
        if len_ok && after_key + 12 <= buf.len() {
            let vtype = u32::from_le_bytes(buf[after_key..after_key + 4].try_into().ok()?);
            if vtype == 8 {
                let vlen =
                    u64::from_le_bytes(buf[after_key + 4..after_key + 12].try_into().ok()?)
                        as usize;
                let vstart = after_key + 12;
                if vlen > 0 && vlen <= 128 && vstart + vlen <= buf.len() {
                    if let Ok(s) = std::str::from_utf8(&buf[vstart..vstart + vlen]) {
                        return Some(s.trim().to_string());
                    }
                }
            }
        }
        offset = pos + 1;
    }
    None
}

/// Scans a GGUF v2/v3 header slice for a `u32` (type=4) or `u64` (type=10) integer KV entry.
fn extract_gguf_uint_kv_bounded(buf: &[u8], key: &[u8], min_v: u32, max_v: u32) -> Option<u32> {
    let mut offset = 0usize;
    while let Some(rel) = find_subslice(&buf[offset..], key) {
        let pos = offset + rel;
        let after_key = pos + key.len();
        let len_ok = pos >= 8 && {
            let klen = u64::from_le_bytes(buf[pos - 8..pos].try_into().ok()?) as usize;
            klen == key.len()
        };
        if len_ok && after_key + 8 <= buf.len() {
            let vtype = u32::from_le_bytes(buf[after_key..after_key + 4].try_into().ok()?);
            if vtype == 4 {
                let v = u32::from_le_bytes(buf[after_key + 4..after_key + 8].try_into().ok()?);
                if (min_v..=max_v).contains(&v) {
                    return Some(v);
                }
            } else if vtype == 10 && after_key + 12 <= buf.len() {
                let v = u64::from_le_bytes(buf[after_key + 4..after_key + 12].try_into().ok()?);
                if (u64::from(min_v)..=u64::from(max_v)).contains(&v) {
                    return Some(v as u32);
                }
            }
        }
        offset = pos + 1;
    }
    None
}

/// Scans a GGUF v2/v3 header slice for an array KV entry (`vtype=9`, `elem_type: u32`, `len: u64`)
/// such as `tokenizer.ggml.tokens` to extract exact tokenizer vocabulary size without parsing strings.
fn extract_gguf_array_len_kv(buf: &[u8], key: &[u8], min_v: u32, max_v: u32) -> Option<u32> {
    let mut offset = 0usize;
    while let Some(rel) = find_subslice(&buf[offset..], key) {
        let pos = offset + rel;
        let after_key = pos + key.len();
        let len_ok = pos >= 8 && {
            let klen = u64::from_le_bytes(buf[pos - 8..pos].try_into().ok()?) as usize;
            klen == key.len()
        };
        if len_ok && after_key + 16 <= buf.len() {
            let vtype = u32::from_le_bytes(buf[after_key..after_key + 4].try_into().ok()?);
            if vtype == 9 {
                let arr_len =
                    u64::from_le_bytes(buf[after_key + 8..after_key + 16].try_into().ok()?);
                if (u64::from(min_v)..=u64::from(max_v)).contains(&arr_len) {
                    return Some(arr_len as u32);
                }
            }
        }
        offset = pos + 1;
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn arch_uses_static_ple_table(arch: &str) -> bool {
    let a = arch.trim().to_ascii_lowercase();
    a.contains("qwen4") || a == "gemma3n" || a.contains("ple")
}

fn filename_implies_ple_table(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.contains("qwen4") || l.contains("qwen-4") || l.contains("gemma3n") || l.contains("gemma-3n")
}

fn name_has_active_moe_marker(low_name: &str) -> bool {
    low_name.contains("moe")
        || low_name.contains("-a3b")
        || low_name.contains("-a4b")
        || low_name.contains("-a16b")
        || low_name.contains("-a17b")
        || low_name.contains("-a21b")
        || low_name.contains("-a22b")
        || low_name.contains("-a104b")
        || low_name.contains("30b-a3b")
        || low_name.contains("35b-a3b")
        || low_name.contains("26b-a4b")
        || low_name.contains("235b-a22b")
}

fn infer_arch_from_name(name: &str) -> Option<String> {
    let l = name.to_ascii_lowercase();
    if l.contains("qwen4") || l.contains("qwen-4") {
        if name_has_active_moe_marker(&l) {
            Some("qwen4exp".into())
        } else {
            Some("qwen4".into())
        }
    } else if l.contains("deepseek-v4") || l.contains("deepseek_v4") {
        Some("deepseek_v4".into())
    } else if l.contains("nemotron-3.5") || l.contains("nemotron-3") || l.contains("nemotron_h") {
        Some("nemotron_h".into())
    } else if l.contains("gemma-4") || l.contains("gemma4") {
        Some("gemma4".into())
    } else if l.contains("qwen3.8") || l.contains("qwen3.6") || l.contains("qwen3.5") || l.contains("qwen3") {
        if name_has_active_moe_marker(&l) {
            Some("qwen3moe".into())
        } else {
            Some("qwen3".into())
        }
    } else if l.contains("ornith") {
        Some("ornith".into())
    } else {
        None
    }
}

/// Returns `true` when a GGUF architecture or filename is an ultra-sparse Mixture-of-Experts
/// model where zero-VRAM `ngram` speculative drafting empirically hurts decode throughput
/// (`-4.1%` to `-10.1%` on Blackwell & Ampere) by activating extra distinct expert subsets per step.
/// Dense models (`Gemma-4-12B`, `Gemma-4-31B`, `Qwen3.5-9B`, `Qwen3.8-27B`, `Qwen4-4B`) stay `false`
/// so they keep `+26.5%` to `+36.8%` zero-VRAM `ngram` drafting (`P1-08` fix).
pub fn is_ultra_sparse_moe_arch(arch: &str, model_hint: &str) -> bool {
    let a = arch.trim().to_ascii_lowercase();
    let h = model_hint.trim().to_ascii_lowercase();
    matches!(
        a.as_str(),
        "qwen4exp"
            | "qwen35moe"
            | "qwen3moe"
            | "qwen2moe"
            | "nemotron_h_moe"
            | "deepseek2"
            | "deepseek41"
            | "deepseek_v4"
            | "llama4"
            | "mixtral"
            | "dbrx"
            | "arctic"
            | "jamba"
            | "muse-glimmer"
            | "muse_glimmer"
            | "nemochonk"
    ) || a.contains("moe")
        || a.contains("deepseek4")
        || name_has_active_moe_marker(&h)
        || h.contains("mxfp4_moe")
        || h.contains("deepseek-v4")
        || h.contains("llama-4-scout")
        || h.contains("llama-4-maverick")
}

/// Minimum `llama.cpp` build required for a given GGUF `general.architecture`.
pub fn min_llama_build_for_arch(arch: &str) -> u64 {
    let a = arch.trim().to_ascii_lowercase();
    if a.contains("qwen4") {
        13_300
    } else if a.contains("deepseek_v4") || a.contains("deepseek4") {
        13_200
    } else if a.contains("nemotron_h") || a.contains("nemotron3") {
        12_000
    } else if a.contains("gemma4") {
        9_500
    } else if a.contains("qwen3") {
        8_500
    } else {
        8_000
    }
}

/// Recommends automatic `-ot` tensor overrides so static multi-gigabyte lookup tables stay in RAM.
pub fn recommended_ple_tensor_overrides(inspection: &GgufQuickInspection) -> Vec<String> {
    if inspection.has_per_layer_token_embd {
        vec![PLE_CPU_OFFLOAD_OVERRIDE.to_string()]
    } else {
        Vec::new()
    }
}

/// Evaluates whether the installed `llama-server` build supports a model's architecture and
/// computes automatic PLE/N-Gram CPU tensor overrides to prevent GPU VRAM eviction.
pub fn assess_model_engine_compatibility(
    model_hint: &str,
    model_path: Option<&Path>,
    installed_build: Option<u64>,
) -> EngineModelCompatibility {
    let inspection = match model_path {
        Some(p) if p.is_file() => inspect_gguf_header_quick(p),
        _ => GgufQuickInspection {
            architecture: infer_arch_from_name(model_hint),
            model_name: None,
            gguf_version: None,
            block_count: None,
            expert_count: None,
            vocab_size: None,
            embedding_length: None,
            has_per_layer_token_embd: filename_implies_ple_table(model_hint),
            inspected_binary_header: false,
        },
    };

    let arch = inspection
        .architecture
        .clone()
        .unwrap_or_else(|| "generic_gguf".to_string());
    let min_build = min_llama_build_for_arch(&arch);
    let overrides = recommended_ple_tensor_overrides(&inspection);
    let (compatible, needs_upgrade, rationale) = match installed_build {
        Some(cur) if cur >= min_build => (
            true,
            false,
            if overrides.is_empty() {
                format!("Installed llama.cpp b{cur} supports architecture '{arch}' (requires >= b{min_build}).")
            } else {
                format!(
                    "Installed llama.cpp b{cur} supports '{arch}' (>= b{min_build}); auto-offloading static per_layer_token_embd table to CPU RAM to keep active compute layers on GPU."
                )
            },
        ),
        Some(cur) => (
            false,
            true,
            format!(
                "Installed llama.cpp b{cur} is too old for '{arch}' (requires >= b{min_build}). Run `rustmesh-node engine upgrade` or click Upgrade Engine in Studio."
            ),
        ),
        None => (
            false,
            true,
            format!(
                "No working llama-server build detected for '{arch}' (requires >= b{min_build}). Run `rustmesh-node engine upgrade` to install the latest verified build."
            ),
        ),
    };

    EngineModelCompatibility {
        model_hint: model_hint.to_string(),
        architecture: arch,
        installed_build,
        min_required_build: min_build,
        compatible,
        needs_upgrade,
        has_per_layer_token_embd: inspection.has_per_layer_token_embd,
        recommended_tensor_overrides: overrides,
        rationale,
    }
}

/// Detects Hub vs Peer `llama.cpp` RPC protocol build skew so multi-GPU splits never fail silently.
pub fn assess_fleet_engine_skew(
    hub_build: Option<u64>,
    peer_builds: &[(String, String, Option<u64>)], // (node_id, hostname, build)
) -> FleetEngineSkewReport {
    let mut all_builds: Vec<u64> = Vec::new();
    if let Some(hb) = hub_build {
        all_builds.push(hb);
    }
    for (_, _, pb) in peer_builds {
        if let Some(b) = pb {
            all_builds.push(*b);
        }
    }
    let min_b = all_builds.iter().copied().min();
    let max_b = all_builds.iter().copied().max();

    let mut outdated = Vec::new();
    if let Some(target_max) = max_b {
        if let Some(hb) = hub_build {
            if hb.saturating_add(MAX_TOLERATED_RPC_BUILD_SKEW) < target_max {
                outdated.push(format!("hub(b{hb})"));
            }
        }
        for (nid, host, pb) in peer_builds {
            match pb {
                Some(b) if b.saturating_add(MAX_TOLERATED_RPC_BUILD_SKEW) < target_max => {
                    let label = if host.is_empty() { nid.as_str() } else { host.as_str() };
                    outdated.push(format!("{label}(b{b})"));
                }
                None => {
                    let label = if host.is_empty() { nid.as_str() } else { host.as_str() };
                    outdated.push(format!("{label}(unknown)"));
                }
                _ => {}
            }
        }
    }

    let skew = !outdated.is_empty()
        || matches!((min_b, max_b), (Some(mn), Some(mx)) if mx.saturating_sub(mn) > MAX_TOLERATED_RPC_BUILD_SKEW);

    let recommended_action = if skew {
        format!(
            "RPC build skew detected (target b{}). Upgrade outdated node(s) [{}] so Hub llama-server and peer rpc-server match.",
            max_b.unwrap_or(0),
            outdated.join(", ")
        )
    } else if let Some(b) = max_b {
        format!("All reporting nodes are aligned on llama.cpp b{b}.")
    } else {
        "No engine build versions reported yet.".to_string()
    };

    FleetEngineSkewReport {
        hub_build,
        min_build: min_b,
        max_build: max_b,
        skew_detected: skew,
        outdated_nodes: outdated,
        recommended_action,
    }
}

/// Classifies a `.gguf` filename into `"primary"`, `"draft_sidecar"`, `"vision_mmproj"`, or `"embedding"`
/// so vision projectors (`mmproj-*`) and speculative draft sidecars (`mtp-*`, `*-MTP-*`, `*dflash*`, `*dspark*`)
/// are never offered as standalone primary chat models in Studio or Fixer selectors.
pub fn classify_gguf_model_role(file_name: &str) -> &'static str {
    let fname = Path::new(file_name.trim())
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(file_name.trim())
        .to_ascii_lowercase();
    if fname.contains("mmproj") {
        "vision_mmproj"
    } else if fname.contains("embed") {
        "embedding"
    } else if fname.contains("refusal-direction")
        || fname.contains("control-vector")
        || fname.contains("control_vector")
        || fname.contains("abliteration-vector")
        || fname.ends_with("-cvec.gguf")
    {
        "control_vector"
    } else if fname.starts_with("mtp-")
        || fname.contains("-mtp-")
        || fname.contains("_mtp_")
        || fname.ends_with("-mtp.gguf")
        || fname.contains("dflash")
        || fname.contains("dspark")
        || fname.contains("lilicorr")
        || fname.contains("eagle3")
    {
        "draft_sidecar"
    } else {
        "primary"
    }
}

/// Computes the true combined byte size of a single-file GGUF, a multi-shard GGUF set
/// (`*-00001-of-0000N.gguf`..`*-0000N-of-0000N.gguf`), or a model bundle directory (`.ftw` / Safetensors).
/// Prevents multi-shard models (>30 GB) from being underestimated by 50-80% from shard 1 alone.
pub fn total_gguf_model_bytes(path: &Path) -> u64 {
    if path.is_dir() {
        return std::fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.metadata().ok())
            .filter(|m| m.is_file())
            .map(|m| m.len())
            .fold(0u64, u64::saturating_add);
    }
    let single = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
        return single;
    };
    let lower = fname.to_ascii_lowercase();
    let Some(stem) = lower.strip_suffix(".gguf") else {
        return single;
    };
    let Some((prefix, total_s)) = stem.rsplit_once("-of-") else {
        return single;
    };
    let Some((base_lower, idx_s)) = prefix.rsplit_once('-') else {
        return single;
    };
    if base_lower.is_empty()
        || idx_s.len() < 4
        || total_s.len() < 4
        || !idx_s.chars().all(|c| c.is_ascii_digit())
        || !total_s.chars().all(|c| c.is_ascii_digit())
    {
        return single;
    }
    let Ok(total_shards) = total_s.parse::<u32>() else {
        return single;
    };
    if total_shards < 2 {
        return single;
    }
    let Some(parent) = path.parent() else {
        return single;
    };
    let mut sum = 0u64;
    let mut matched = 0u32;
    if let Ok(entries) = std::fs::read_dir(parent) {
        let want_suffix = format!("-of-{total_s}.gguf");
        for ent in entries.flatten() {
            let Ok(md) = ent.metadata() else {
                continue;
            };
            if !md.is_file() {
                continue;
            }
            let Some(enm) = ent.file_name().to_str().map(str::to_ascii_lowercase) else {
                continue;
            };
            if let Some(mid_part) = enm.strip_suffix(&want_suffix) {
                if let Some((b, shard_num)) = mid_part.rsplit_once('-') {
                    if b == base_lower
                        && shard_num.len() == idx_s.len()
                        && shard_num.chars().all(|c| c.is_ascii_digit())
                    {
                        sum = sum.saturating_add(md.len());
                        matched = matched.saturating_add(1);
                    }
                }
            }
        }
    }
    if matched == total_shards {
        sum
    } else {
        single
    }
}
