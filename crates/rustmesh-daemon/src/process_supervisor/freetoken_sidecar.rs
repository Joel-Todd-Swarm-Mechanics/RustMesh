//! Cached WSL2 executable lookup and MTP / DFlash GGUF sidecar auto-discovery for FreeToken.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::discovery::{candidate_lmstudio_model_roots, resolve_binary_path};

type WslCacheSlot = Option<(Instant, Option<String>, Option<String>)>;
type WslDistroReadySlot = Option<(Instant, String, bool)>;
type WslFtCliReadyMap = BTreeMap<(String, String), (Instant, Option<String>)>;
type WslNamedCliReadyMap = BTreeMap<(String, String, String), (Instant, Option<String>)>;
type SidecarCacheMap = BTreeMap<String, (Instant, Option<(String, String)>)>;
type ModelBytesCacheMap = BTreeMap<String, (Instant, Option<u64>)>;

fn wsl_bin_cache() -> &'static Mutex<WslCacheSlot> {
    static CACHE: OnceLock<Mutex<WslCacheSlot>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn wsl_distro_ready_cache() -> &'static Mutex<WslDistroReadySlot> {
    static CACHE: OnceLock<Mutex<WslDistroReadySlot>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn wsl_ft_cli_ready_cache() -> &'static Mutex<WslFtCliReadyMap> {
    static CACHE: OnceLock<Mutex<WslFtCliReadyMap>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn wsl_named_cli_ready_cache() -> &'static Mutex<WslNamedCliReadyMap> {
    static CACHE: OnceLock<Mutex<WslNamedCliReadyMap>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn sidecar_cache() -> &'static Mutex<SidecarCacheMap> {
    static CACHE: OnceLock<Mutex<SidecarCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn model_bytes_cache() -> &'static Mutex<ModelBytesCacheMap> {
    static CACHE: OnceLock<Mutex<ModelBytesCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub fn invalidate_freetoken_sidecar_caches() {
    if let Ok(mut g) = wsl_bin_cache().lock() {
        *g = None;
    }
    if let Ok(mut g) = wsl_distro_ready_cache().lock() {
        *g = None;
    }
    if let Ok(mut g) = wsl_ft_cli_ready_cache().lock() {
        g.clear();
    }
    if let Ok(mut g) = wsl_named_cli_ready_cache().lock() {
        g.clear();
    }
    if let Ok(mut g) = sidecar_cache().lock() {
        g.clear();
    }
    if let Ok(mut g) = model_bytes_cache().lock() {
        g.clear();
    }
    if let Ok(mut g) = gguf_roots_index_cache().lock() {
        *g = None;
    }
}

/// 60-second cached GGUF/bundle byte-size lookup so concurrent `freetoken-plan` bursts execute in `<1 us`.
pub fn resolve_model_bytes_cached(model_or_path: &str) -> Option<u64> {
    let key = model_or_path.trim().to_ascii_lowercase();
    if key.is_empty() {
        return None;
    }
    // Bare HuggingFace repo slugs (`org/repo` without `.gguf`/`.ftw`) are catalog IDs, not local files.
    if key.contains('/')
        && !key.contains(':')
        && !key.contains('\\')
        && !key.ends_with(".gguf")
        && !key.ends_with(".ftw")
        && !Path::new(model_or_path.trim()).exists()
    {
        return None;
    }
    if let Ok(guard) = model_bytes_cache().lock() {
        if let Some((ts, cached)) = guard.get(&key) {
            if ts.elapsed() < Duration::from_secs(60) {
                return *cached;
            }
        }
    }
    let bytes = super::discovery::resolve_gguf_model_path(model_or_path)
        .ok()
        .map(|p| rustmesh_core::total_gguf_model_bytes(Path::new(&p)))
        .filter(|&b| b > 0);
    if let Ok(mut guard) = model_bytes_cache().lock() {
        if guard.len() > 256 {
            guard.clear();
        }
        guard.insert(key, (Instant::now(), bytes));
    }
    bytes
}

/// A probe has a deadline even if WSL is suspended or an engine import stalls.
fn bounded_wsl_probe(
    cmd: &mut std::process::Command,
    timeout: Duration,
) -> Option<std::process::Output> {
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().ok()?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().ok(),
            Ok(None) if start.elapsed() < timeout => {
                std::thread::sleep(Duration::from_millis(25));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Zero-subprocess read. An executable override never establishes WSL readiness.
pub fn cached_wsl2_distro_ready(wsl_bin: Option<&str>) -> bool {
    let Some(bin) = wsl_bin.filter(|_| cfg!(target_os = "windows")) else {
        return false;
    };
    wsl_distro_ready_cache()
        .lock()
        .ok()
        .and_then(|guard| {
            guard
                .as_ref()
                .filter(|(at, path, _)| at.elapsed() < Duration::from_secs(300) && path == bin)
                .map(|(_, _, ready)| *ready)
        })
        .unwrap_or(false)
}

/// Verifies that the selected WSL executable reports an installed distribution.
pub fn probe_wsl2_distro_ready(wsl_bin: Option<&str>) -> bool {
    let Some(bin) = wsl_bin.filter(|_| cfg!(target_os = "windows")) else {
        return false;
    };
    if let Ok(guard) = wsl_distro_ready_cache().lock() {
        if let Some((at, path, ready)) = guard.as_ref() {
            if at.elapsed() < Duration::from_secs(300) && path == bin {
                return *ready;
            }
        }
    }
    let mut cmd = std::process::Command::new(bin);
    cmd.args(["--list", "--quiet"]);
    let ready = bounded_wsl_probe(&mut cmd, Duration::from_millis(2500))
        .filter(|out| out.status.success())
        .is_some_and(|out| wsl_list_output_has_installed_distro(&out.stdout));
    if let Ok(mut guard) = wsl_distro_ready_cache().lock() {
        *guard = Some((Instant::now(), bin.to_string(), ready));
    }
    ready
}

/// The generic discovery view probes Ubuntu. Other consumers use their selected distro.
pub fn cached_wsl2_freetoken_cli_ready(wsl_bin: Option<&str>) -> bool {
    cached_wsl2_freetoken_cli_ready_for(wsl_bin, "Ubuntu")
}

fn cached_ft_entry(bin: &str, distro: &str) -> Option<Option<String>> {
    let guard = wsl_ft_cli_ready_cache().lock().ok()?;
    let (at, cli) = guard.get(&(bin.to_owned(), distro.trim().to_owned()))?;
    (at.elapsed() < Duration::from_secs(300)).then(|| cli.clone())
}

/// Never scan PATH or start a WSL process on the telemetry thread.
pub(super) fn selected_ft_cli_detected(distro: &str) -> bool {
    if !cfg!(windows) {
        return false;
    }
    let path = wsl_bin_cache().lock().ok().and_then(|cache| {
        cache
            .as_ref()
            .filter(|(_, env, _)| *env == std::env::var("RUSTMESH_WSL_BIN").ok())
            .and_then(|(_, _, bin)| bin.clone())
    });
    cached_wsl2_freetoken_cli_ready_for(path.as_deref(), distro)
}

pub fn cached_wsl2_freetoken_cli_ready_for(wsl_bin: Option<&str>, distro: &str) -> bool {
    cfg!(windows)
        && wsl_bin
            .and_then(|bin| cached_ft_entry(bin, distro))
            .flatten()
            .is_some()
}

pub fn is_wsl2_freetoken_cli_cache_warm(distro: &str) -> bool {
    cfg!(windows)
        && resolve_wsl_binary_path_cached()
            .is_some_and(|bin| cached_ft_entry(&bin, distro).is_some())
}

pub fn probe_wsl2_freetoken_cli_ready(wsl_bin: Option<&str>, distro: &str) -> bool {
    resolve_wsl2_freetoken_cli(wsl_bin, distro).is_some()
}

/// Finds the actual FreeToken entry point. Both supported CLI names share the
/// same PATH and help identity check, and launch uses the resulting absolute path.
pub(super) fn resolve_wsl2_freetoken_cli(wsl_bin: Option<&str>, distro: &str) -> Option<String> {
    let bin = wsl_bin.filter(|_| cfg!(target_os = "windows"))?;
    let distro = distro.trim();
    if !super::is_safe_wsl_distro(distro) {
        return None;
    }
    if let Some(cli) = cached_ft_entry(bin, distro) {
        return cli;
    }
    let probe = r#"PATH="$HOME/.local/bin:/usr/local/bin:$PATH"; export PATH
for name in ft freetoken; do
    candidate="$(command -v "$name" 2>/dev/null)" || continue
    case "$candidate" in /*) ;; *) continue ;; esac
    test -f "$candidate" && test -x "$candidate" || continue
    help="$("$candidate" --help 2>/dev/null)" || continue
    printf '%s' "$help" | grep -qi freetoken || continue
    printf '%s\n' "$candidate"
    exit 0
done
exit 1"#;
    let mut cmd = std::process::Command::new(bin);
    cmd.args(["-d", distro, "--", "sh", "-c", probe]);
    let cli = bounded_wsl_probe(&mut cmd, Duration::from_secs(5))
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| s.starts_with('/') && s.len() <= 4096 && !s.chars().any(char::is_control));
    if let Ok(mut guard) = wsl_ft_cli_ready_cache().lock() {
        guard.retain(|_, (at, _)| at.elapsed() < Duration::from_secs(300));
        if guard.len() >= 32 {
            if let Some(oldest) = guard
                .iter()
                .min_by_key(|(_, (at, _))| *at)
                .map(|(key, _)| key.clone())
            {
                guard.remove(&oldest);
            }
        }
        guard.insert(
            (bin.to_owned(), distro.to_owned()),
            (Instant::now(), cli.clone()),
        );
    }
    cli
}

/// Zero-subprocess fast read of a cached WSL2 named engine binary path (`betelgeuse`, `strata`,
/// `warpgrid`, etc.). Returns `None` on cache miss or when absent inside the distro.
pub fn cached_wsl2_cli_path(wsl_bin: Option<&str>, distro: &str, bin_name: &str) -> Option<String> {
    let bin = wsl_bin.filter(|_| cfg!(target_os = "windows"))?;
    let clean_distro = distro.trim();
    let clean_bin = bin_name.trim();
    if clean_distro.is_empty() || clean_bin.is_empty() {
        return None;
    }
    let guard = wsl_named_cli_ready_cache().lock().ok()?;
    let (ts, resolved) = guard.get(&(
        bin.to_string(),
        clean_distro.to_string(),
        clean_bin.to_string(),
    ))?;
    if ts.elapsed() < Duration::from_secs(300) {
        resolved.clone()
    } else {
        None
    }
}

/// Zero-subprocess fast read of cached WSL2 named engine binary availability (`betelgeuse`, `strata`,
/// `warpgrid`, etc.). Never assumes availability solely because WSL2 is installed.
pub fn cached_wsl2_cli_ready(wsl_bin: Option<&str>, distro: &str, bin_name: &str) -> bool {
    cached_wsl2_cli_path(wsl_bin, distro, bin_name).is_some()
}

/// Verifies (cached 300s, non-interactive `stdin=null`, bounded 2.5s timeout) that a named engine
/// binary (`betelgeuse`, `strata`, `warpgrid`, etc.) is installed inside the target WSL2 distro
/// and returns its resolved Linux path.
pub fn resolve_wsl2_cli_path(wsl_bin: Option<&str>, distro: &str, bin_name: &str) -> Option<String> {
    let bin = wsl_bin?;
    if !cfg!(target_os = "windows") || !probe_wsl2_distro_ready(Some(bin)) {
        return None;
    }
    let clean_distro = distro.trim();
    let clean_bin = bin_name.trim();
    if !super::is_safe_wsl_distro(clean_distro)
        || clean_bin.is_empty()
        || !clean_bin
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    {
        return None;
    }
    let cache_key = (
        bin.to_string(),
        clean_distro.to_string(),
        clean_bin.to_string(),
    );
    if let Ok(guard) = wsl_named_cli_ready_cache().lock() {
        if let Some((ts, resolved)) = guard.get(&cache_key) {
            let ttl = if resolved.is_some() {
                Duration::from_secs(300)
            } else {
                Duration::from_secs(15)
            };
            if ts.elapsed() < ttl {
                return resolved.clone();
            }
        }
    }
    let shell_probe = format!(
        "PATH=\"$HOME/.local/bin:/usr/local/bin:$PATH\" command -v {clean_bin} 2>/dev/null"
    );
    let mut cmd = std::process::Command::new(bin);
    cmd.args(["-d", clean_distro, "--", "sh", "-c", &shell_probe]);
    // Cold WSL2 VM startup routinely takes 6–12s on Windows (e.g. VirtioProxy fallback);
    // allow 15s off the Tokio thread so valid installs in `~/.local/bin` are never falsely missed.
    let resolved = bounded_wsl_probe(&mut cmd, Duration::from_millis(15_000))
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| s.starts_with('/') && s.len() <= 4096 && !s.chars().any(char::is_control));
    if let Ok(mut guard) = wsl_named_cli_ready_cache().lock() {
        if guard.len() > 64 {
            guard.clear();
        }
        guard.insert(cache_key, (Instant::now(), resolved.clone()));
    }
    resolved
}

/// Verifies (cached 300s, non-interactive `stdin=null`, bounded 2.5s timeout) that a named engine
/// binary (`betelgeuse`, `strata`, `warpgrid`, etc.) is actually installed inside the target WSL2 distro.
pub fn probe_wsl2_cli_ready(wsl_bin: Option<&str>, distro: &str, bin_name: &str) -> bool {
    resolve_wsl2_cli_path(wsl_bin, distro, bin_name).is_some()
}

/// Parses UTF-16LE or UTF-8 `wsl --list --quiet` stdout and returns `true` only when at least one
/// real WSL distribution name is present (filtering out empty inbox-stub guidance banners).
pub fn wsl_list_output_has_installed_distro(raw: &[u8]) -> bool {
    if raw.is_empty() {
        return false;
    }
    let decoded = if raw.contains(&0) && raw.len() >= 2 {
        let units: Vec<u16> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        String::from_utf8_lossy(raw).into_owned()
    };
    decoded
        .lines()
        .map(|l| l.trim_matches(|c: char| c.is_whitespace() || c == '\0' || c == '\u{feff}'))
        .filter(|l| !l.is_empty())
        .any(|l| {
            let low = l.to_ascii_lowercase();
            !low.contains("no installed distributions")
                && !low.contains("windows subsystem for linux")
                && !low.starts_with("use 'wsl")
                && !low.starts_with("error code:")
                && !low.starts_with("https://")
        })
}

/// 60-second cached lookup for `wsl` (`RUSTMESH_WSL_BIN` or `PATH`), executing in `<1 us` on hits
/// so high-concurrency control-plane routes never scan `PATH` on Tokio worker threads.
pub fn resolve_wsl_binary_path_cached() -> Option<String> {
    let env_val = std::env::var("RUSTMESH_WSL_BIN").ok();
    if let Ok(guard) = wsl_bin_cache().lock() {
        if let Some((ts, cached_env, cached_path)) = guard.as_ref() {
            if ts.elapsed() < Duration::from_secs(60) && *cached_env == env_val {
                return cached_path.clone();
            }
        }
    }
    let resolved = resolve_binary_path("RUSTMESH_WSL_BIN", "wsl");
    if let Ok(mut guard) = wsl_bin_cache().lock() {
        *guard = Some((Instant::now(), env_val, resolved.clone()));
    }
    resolved
}

/// Discovers a matching local MTP (`--spec-algo mtp`), DFlash (`--spec-algo dflash`), or DSpark
/// (`--spec-algo dspark`) speculative sidecar for FreeToken v0.2.5 (`mtp-*.gguf`, `*dflash*.gguf`,
/// `*dspark*.gguf`, or native Inkling-2 DSpark), cached for 60s per normalized model key.
pub fn resolve_freetoken_spec_sidecar(model_or_path: &str) -> Option<(String, String)> {
    let low = model_or_path.trim().to_ascii_lowercase();
    if low.is_empty() {
        return None;
    }
    if let Ok(guard) = sidecar_cache().lock() {
        if let Some((ts, cached)) = guard.get(&low) {
            if ts.elapsed() < Duration::from_secs(60) {
                return cached.clone();
            }
        }
    }
    let resolved = resolve_freetoken_spec_sidecar_uncached(model_or_path, &low);
    if let Ok(mut guard) = sidecar_cache().lock() {
        if guard.len() > 256 {
            guard.clear();
        }
        guard.insert(low, (Instant::now(), resolved.clone()));
    }
    resolved
}

fn extract_dynamic_model_stem_tokens(model_or_path: &str) -> Vec<String> {
    let fname = Path::new(model_or_path.trim())
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(model_or_path.trim())
        .to_ascii_lowercase();
    let mut stem = fname
        .trim_end_matches(".gguf")
        .trim_end_matches(".ftw")
        .to_string();
    for marker in [
        "-00001-of-",
        "-ud-",
        "-iq",
        "-q4_",
        "-q5_",
        "-q6_",
        "-q8_",
        "-fp8",
        "-fp16",
        "-bf16",
        "-mxfp4",
        "@q",
        "-qat",
        "-it",
        "-instruct",
        "-heretic",
        "-uncensored",
        "-abliterated",
    ] {
        if let Some(pos) = stem.find(marker) {
            if pos >= 4 {
                stem.truncate(pos);
            }
        }
    }
    let clean = stem
        .trim_matches(|c: char| !c.is_ascii_alphanumeric())
        .to_string();
    if clean.len() < 4 {
        return Vec::new();
    }
    let compact = clean.replace(['-', '_', '.'], "");
    let mut out = vec![clean.clone()];
    if compact.len() >= 4 && !out.contains(&compact) {
        out.push(compact);
    }
    // Strip community fine-tune author prefixes (e.g. `huihui-qwen4-35b-a3b` -> `qwen4-35b-a3b`)
    // so sibling DFlash2 / MTP sidecars match fine-tuned / abliterated GGUFs automatically.
    for core_anchor in [
        "deepseek-",
        "qwen",
        "gemma-",
        "nemotron-",
        "llama-",
        "glm-",
        "ornith-",
    ] {
        if let Some(idx) = clean.find(core_anchor) {
            if idx > 0 {
                let sub = clean[idx..].to_string();
                if sub.len() >= 6 && !out.contains(&sub) {
                    let sub_compact = sub.replace(['-', '_', '.'], "");
                    out.push(sub);
                    if sub_compact.len() >= 6 && !out.contains(&sub_compact) {
                        out.push(sub_compact);
                    }
                }
            }
        }
    }
    out
}

type GgufIndexSlot = Option<(Instant, Vec<(String, String, String)>)>;

fn gguf_roots_index_cache() -> &'static Mutex<GgufIndexSlot> {
    static CACHE: OnceLock<Mutex<GgufIndexSlot>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn collect_dir_ggufs_bounded(dir: &Path, depth: u8, out: &mut Vec<(String, String, String)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut subdirs = Vec::new();
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_file() {
            let fname = ent.file_name().to_string_lossy().to_ascii_lowercase();
            if fname.ends_with(".gguf") {
                let compact = fname.replace(['-', '_', '.'], "");
                out.push((fname, compact, p.to_string_lossy().to_string()));
            }
        } else if depth > 0 && p.is_dir() {
            subdirs.push(p);
        }
    }
    for sub in subdirs {
        collect_dir_ggufs_bounded(&sub, depth - 1, out);
    }
}

fn cached_root_gguf_index() -> Vec<(String, String, String)> {
    if let Ok(guard) = gguf_roots_index_cache().lock() {
        if let Some((ts, ref items)) = *guard {
            if ts.elapsed() < Duration::from_secs(60) {
                return items.clone();
            }
        }
    }
    let mut items = Vec::new();
    for root in candidate_lmstudio_model_roots() {
        if root.is_dir() {
            collect_dir_ggufs_bounded(&root, 2, &mut items);
        }
    }
    if let Ok(mut guard) = gguf_roots_index_cache().lock() {
        *guard = Some((Instant::now(), items.clone()));
    }
    items
}

fn match_sidecar_entry(
    entries: &[(String, String, String)],
    fam: &[String],
) -> Option<(String, String)> {
    for (fname, fname_compact, full_path) in entries {
        let matches_fam = fam
            .iter()
            .any(|tok| fname.contains(tok.as_str()) || fname_compact.contains(tok.as_str()));
        if !matches_fam {
            continue;
        }
        if fname.starts_with("mtp-") || fname.contains("-mtp") {
            return Some(("mtp".to_string(), full_path.clone()));
        }
        if fname.contains("dflash") {
            return Some(("dflash".to_string(), full_path.clone()));
        }
        if fname.contains("dspark") {
            return Some(("dspark".to_string(), full_path.clone()));
        }
    }
    None
}

fn resolve_freetoken_spec_sidecar_uncached(
    model_or_path: &str,
    _low: &str,
) -> Option<(String, String)> {
    let family_tokens = extract_dynamic_model_stem_tokens(model_or_path);
    if family_tokens.is_empty() {
        return None;
    }

    let mp = Path::new(model_or_path.trim());
    if let Some(parent) = mp
        .parent()
        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
    {
        let mut local_entries = Vec::new();
        collect_dir_ggufs_bounded(parent, 1, &mut local_entries);
        if let Some(grand) = parent.parent().filter(|p| p.is_dir()) {
            collect_dir_ggufs_bounded(grand, 1, &mut local_entries);
        }
        if let Some(hit) = match_sidecar_entry(&local_entries, &family_tokens) {
            return Some(hit);
        }
    }

    let indexed = cached_root_gguf_index();
    if let Some(hit) = match_sidecar_entry(&indexed, &family_tokens) {
        return Some(hit);
    }
    // FreeToken v0.2.4+: Inkling-2 checkpoints carry a built-in DSpark draft head (`--spec-algo dspark`).
    if model_or_path.to_ascii_lowercase().contains("inkling-2")
        && !model_or_path.to_ascii_lowercase().ends_with(".gguf")
    {
        return Some(("dspark".to_string(), String::new()));
    }
    None
}

#[cfg(test)]
mod wsl_readiness_tests {
    use super::*;

    #[test]
    fn a_present_executable_does_not_establish_wsl_or_freetoken_readiness() {
        let executable = std::env::current_exe().unwrap();
        assert!(executable.is_file());
        let path = executable.to_str().unwrap();
        assert!(!cached_wsl2_distro_ready(Some(path)));
        assert!(!cached_wsl2_freetoken_cli_ready_for(Some(path), ""));
        assert!(!cached_wsl2_freetoken_cli_ready_for(
            Some(path),
            "invalid distro!"
        ));
        assert!(resolve_wsl2_freetoken_cli(Some(path), "").is_none());
        assert!(resolve_wsl2_freetoken_cli(Some(path), "invalid distro!").is_none());
        assert!(resolve_wsl2_freetoken_cli(None, "Ubuntu").is_none());
    }
}
