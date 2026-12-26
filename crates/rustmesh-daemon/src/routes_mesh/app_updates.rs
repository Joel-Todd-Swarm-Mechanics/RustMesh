//! In-App RustMesh Release Update Checker and Cryptographically Verified Stager.
//!
//! Exposes:
//! - `GET /v1/rustmesh/app/updates` (optional `?force=true`): queries the configured GitHub
//!   Releases API asynchronously (15-minute in-memory cache, 12s timeout), compares SemVer,
//!   selects the exact host OS/arch archive plus `SHA256SUMS.txt`, and handles HTTP 404
//!   (no release published yet) and offline states gracefully.
//! - `POST /v1/rustmesh/app/updates/stage`: verifies API key auth, downloads `SHA256SUMS.txt`
//!   and the matching host archive, enforces exact line-anchored SHA-256 verification and
//!   Zip-Slip / Tar-Slip / symlink rejection, and atomically stages `<bin>.staged` alongside
//!   BOM-free `<bin>.staged.sha256` and `<bin>.staged.blake3` sidecars for restart apply.

use std::cmp::Ordering;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::OnceLock;

use sha2::{Digest, Sha256};

use crate::*;

const DEFAULT_PUBLIC_REPO_URL: &str = "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh";
const APP_UPDATE_CACHE_TTL: Duration = Duration::from_secs(15 * 60);
const APP_UPDATE_HTTP_TIMEOUT: Duration = Duration::from_secs(12);
const APP_UPDATE_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(180);
const MAX_RELEASE_JSON_BYTES: usize = 2 * 1024 * 1024;
const MAX_SHA256SUMS_BYTES: usize = 256 * 1024;
const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ZIP_CD_BYTES: u64 = 64 * 1024 * 1024;

const STAGEABLE_BINARIES: &[&str] = &[
    "rustmesh-daemon",
    "rustmesh-node",
    "rustmesh-studio",
    "rustmesh-tray",
];

#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct AppUpdatesQuery {
    pub(crate) force: Option<String>,
}

struct CachedAppUpdateCheck {
    api_url: String,
    captured_at: Instant,
    payload: Value,
}

static APP_UPDATES_CACHE: OnceLock<Mutex<Option<CachedAppUpdateCheck>>> = OnceLock::new();
static APP_UPDATE_STAGE_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

struct AppUpdateStageInFlightGuard;

impl AppUpdateStageInFlightGuard {
    fn try_acquire() -> Option<Self> {
        APP_UPDATE_STAGE_IN_FLIGHT
            .compare_exchange(false, true, AtomicOrdering::SeqCst, AtomicOrdering::SeqCst)
            .ok()
            .map(|_| Self)
    }
}

impl Drop for AppUpdateStageInFlightGuard {
    fn drop(&mut self) {
        APP_UPDATE_STAGE_IN_FLIGHT.store(false, AtomicOrdering::SeqCst);
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self, String> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&path)
            .map_err(|e| format!("Failed creating temp staging directory: {e}"))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn app_update_user_agent() -> String {
    format!("RustMesh/{}", env!("CARGO_PKG_VERSION"))
}

fn is_loopback_ipv4_http(parsed: &reqwest::Url) -> bool {
    parsed.scheme() == "http" && parsed.host_str() == Some("127.0.0.1")
}

/// Validates an app update API URL: permits strictly `https://` URLs or `http://127.0.0.1`
/// for local loopback testing.
pub(crate) fn validate_update_api_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Update API URL is empty.".to_string());
    }
    let parsed = reqwest::Url::parse(trimmed)
        .map_err(|e| format!("Invalid update API URL '{trimmed}': {e}"))?;
    let host_present = parsed.host_str().is_some_and(|h| !h.is_empty());
    if !host_present {
        return Err("Update API URL is missing a host.".to_string());
    }
    if parsed.scheme() == "https" || is_loopback_ipv4_http(&parsed) {
        Ok(parsed.to_string())
    } else {
        Err(format!(
            "Disallowed update API URL scheme/host: only https:// or http://127.0.0.1 is permitted (got '{}').",
            parsed.scheme()
        ))
    }
}

fn validate_download_url(raw: &str, allow_loopback_http: bool) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Release download URL is empty.".to_string());
    }
    let parsed = reqwest::Url::parse(trimmed)
        .map_err(|e| format!("Invalid release download URL: {e}"))?;
    let Some(host) = parsed.host_str().filter(|h| !h.is_empty()) else {
        return Err("Release download URL is missing a host.".to_string());
    };
    if parsed.scheme() == "https" {
        if !allow_loopback_http && is_local_or_private_host(host) {
            return Err("Refusing release download from private or loopback host.".to_string());
        }
        return Ok(parsed.to_string());
    }
    if allow_loopback_http && is_loopback_ipv4_http(&parsed) {
        return Ok(parsed.to_string());
    }
    Err(format!(
        "Disallowed release download URL scheme '{}': HTTPS required.",
        parsed.scheme()
    ))
}

fn is_local_or_private_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    match bare.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => {
            let o = ip.octets();
            let is_cgnat = o[0] == 100 && (64..=127).contains(&o[1]);
            ip.is_loopback() || ip.is_private() || ip.is_link_local() || ip.is_unspecified() || is_cgnat
        }
        Ok(std::net::IpAddr::V6(ip)) => {
            let seg0 = ip.segments()[0];
            let is_ula = (seg0 & 0xfe00) == 0xfc00;
            let is_link_local = (seg0 & 0xffc0) == 0xfe80;
            ip.is_loopback() || ip.is_unspecified() || is_ula || is_link_local
        }
        Err(_) => false,
    }
}

fn is_valid_github_slug(part: &str) -> bool {
    !part.is_empty()
        && part != "."
        && part != ".."
        && part.len() <= 100
        && part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Derives `https://api.github.com/repos/<owner>/<repo>/releases/latest` from a GitHub repo URL.
pub(crate) fn derive_github_releases_api_url_from_repo(repo_url: &str) -> Option<String> {
    let trimmed = repo_url.trim().trim_end_matches('/');
    let parsed = reqwest::Url::parse(trimmed).ok()?;
    if parsed.scheme() != "https" {
        return None;
    }
    let host = parsed.host_str()?;
    if !host.eq_ignore_ascii_case("github.com") && !host.eq_ignore_ascii_case("www.github.com") {
        return None;
    }
    let segments: Vec<&str> = parsed.path_segments()?.filter(|s| !s.is_empty()).collect();
    if segments.len() < 2 {
        return None;
    }
    let owner = segments[0];
    let repo = segments[1].strip_suffix(".git").unwrap_or(segments[1]);
    if !is_valid_github_slug(owner) || !is_valid_github_slug(repo) {
        return None;
    }
    Some(format!(
        "https://api.github.com/repos/{owner}/{repo}/releases/latest"
    ))
}

/// Resolves the GitHub Releases API URL dynamically:
/// 1. `RUSTMESH_APP_UPDATE_API_URL` if set (must be `https://` or `http://127.0.0.1`);
/// 2. Otherwise derives `https://api.github.com/repos/<owner>/<repo>/releases/latest` from
///    `RUSTMESH_REPO_URL` -> `RUSTMESH_PUBLIC_REPO_URL` -> `env!("CARGO_PKG_REPOSITORY")`
///    -> default public repository URL.
pub(crate) fn resolve_app_update_api_url() -> Result<String, String> {
    if let Ok(explicit) = std::env::var("RUSTMESH_APP_UPDATE_API_URL") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return validate_update_api_url(trimmed);
        }
    }
    let candidates: [Option<String>; 4] = [
        std::env::var("RUSTMESH_REPO_URL").ok(),
        std::env::var("RUSTMESH_PUBLIC_REPO_URL").ok(),
        Some(env!("CARGO_PKG_REPOSITORY").to_string()),
        Some(DEFAULT_PUBLIC_REPO_URL.to_string()),
    ];
    for candidate in candidates.into_iter().flatten() {
        if let Some(api_url) = derive_github_releases_api_url_from_repo(&candidate) {
            return Ok(api_url);
        }
    }
    Err("Failed to resolve a valid GitHub Releases API URL.".to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedSemver {
    major: u64,
    minor: u64,
    patch: u64,
    prerelease: Option<String>,
}

/// Parses a SemVer string (with optional `v`/`V` prefix, prerelease, or build metadata)
/// into its `(major, minor, patch)` numeric tuple.
pub(crate) fn parse_semver_tuple(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_v = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let without_build = without_v.split('+').next()?;
    let core = match without_build.split_once('-') {
        Some((c, pre)) => {
            if pre.is_empty()
                || pre
                    .split('.')
                    .any(|id| id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
            {
                return None;
            }
            c
        }
        None => without_build,
    };
    let mut parts = core.split('.');
    let major_s = parts.next()?;
    let minor_s = parts.next()?;
    let patch_s = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if [major_s, minor_s, patch_s]
        .iter()
        .any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let major = major_s.parse::<u64>().ok()?;
    let minor = minor_s.parse::<u64>().ok()?;
    let patch = patch_s.parse::<u64>().ok()?;
    Some((major, minor, patch))
}

fn parse_semver(raw: &str) -> Option<ParsedSemver> {
    let trimmed = raw.trim();
    let without_v = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let without_build = without_v.split('+').next()?;
    let (core, pre_opt) = match without_build.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (without_build, None),
    };
    if let Some(pre) = pre_opt {
        if pre.is_empty() {
            return None;
        }
        for id in pre.split('.') {
            if id.is_empty()
                || !id
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-')
            {
                return None;
            }
        }
    }
    let (major, minor, patch) = parse_semver_tuple(core)?;
    Some(ParsedSemver {
        major,
        minor,
        patch,
        prerelease: pre_opt.map(str::to_string),
    })
}

fn compare_prerelease_identifiers(a: &str, b: &str) -> Ordering {
    let a_parts: Vec<&str> = a.split('.').collect();
    let b_parts: Vec<&str> = b.split('.').collect();
    for (sa, sb) in a_parts.iter().zip(b_parts.iter()) {
        let a_num = sa
            .bytes()
            .all(|c| c.is_ascii_digit())
            .then(|| sa.parse::<u64>().ok())
            .flatten();
        let b_num = sb
            .bytes()
            .all(|c| c.is_ascii_digit())
            .then(|| sb.parse::<u64>().ok())
            .flatten();
        let ord = match (a_num, b_num) {
            (Some(na), Some(nb)) => na.cmp(&nb),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => sa.cmp(sb),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a_parts.len().cmp(&b_parts.len())
}

/// Returns `true` iff `candidate` is strictly newer than `current` under SemVer 2.0 ordering.
pub(crate) fn is_newer_version(current: &str, candidate: &str) -> bool {
    let (Some(cur), Some(cand)) = (parse_semver(current), parse_semver(candidate)) else {
        return false;
    };
    match (cand.major, cand.minor, cand.patch).cmp(&(cur.major, cur.minor, cur.patch)) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => match (cur.prerelease.as_deref(), cand.prerelease.as_deref()) {
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => false,
            (Some(cur_pre), Some(cand_pre)) => {
                compare_prerelease_identifiers(cand_pre, cur_pre) == Ordering::Greater
            }
        },
    }
}

fn normalize_version_string(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed)
        .to_string()
}

/// Returns the canonical release archive filename for the given release tag, host OS, and arch.
pub(crate) fn expected_host_release_asset_name(tag: &str, os: &str, arch: &str) -> Option<String> {
    let clean_tag = tag.trim();
    if !rustmesh_core::engine_updater::is_safe_single_filename(clean_tag) {
        return None;
    }
    let os_norm = os.trim().to_ascii_lowercase();
    let arch_norm = arch.trim().to_ascii_lowercase();
    match (os_norm.as_str(), arch_norm.as_str()) {
        ("windows", "x86_64") | ("windows", "amd64") => {
            Some(format!("rustmesh-{clean_tag}-windows-x86_64.zip"))
        }
        ("linux", "x86_64") | ("linux", "amd64") => {
            Some(format!("rustmesh-{clean_tag}-linux-x86_64.tar.gz"))
        }
        ("linux", "aarch64") | ("linux", "arm64") => {
            Some(format!("rustmesh-{clean_tag}-linux-aarch64.tar.gz"))
        }
        ("macos", "aarch64")
        | ("macos", "arm64")
        | ("darwin", "aarch64")
        | ("darwin", "arm64") => Some(format!("rustmesh-{clean_tag}-macos-aarch64.tar.gz")),
        _ => None,
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SelectedReleaseAssets {
    pub(crate) asset_name: Option<String>,
    pub(crate) asset_download_url: Option<String>,
    pub(crate) sha256sums_url: Option<String>,
}

/// Selects the exact matching archive for `(os, arch)` and the `SHA256SUMS.txt` asset URL
/// from a GitHub Release JSON object.
pub(crate) fn select_host_release_asset(
    release_json: &Value,
    os: &str,
    arch: &str,
) -> SelectedReleaseAssets {
    let mut selected = SelectedReleaseAssets::default();
    let tag = release_json
        .get("tag_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let expected_name = expected_host_release_asset_name(tag, os, arch);
    let Some(assets) = release_json.get("assets").and_then(Value::as_array) else {
        return selected;
    };
    for asset in assets {
        let Some(name) = asset.get("name").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        let Some(raw_url) = asset
            .get("browser_download_url")
            .and_then(Value::as_str)
            .map(str::trim)
        else {
            continue;
        };
        let Ok(valid_url) = validate_update_api_url(raw_url) else {
            continue;
        };
        if expected_name.as_deref() == Some(name) && selected.asset_name.is_none() {
            selected.asset_name = Some(name.to_string());
            selected.asset_download_url = Some(valid_url.clone());
        }
        if name == "SHA256SUMS.txt" && selected.sha256sums_url.is_none() {
            selected.sha256sums_url = Some(valid_url);
        }
    }
    selected
}

/// Parses a standard `SHA256SUMS.txt` manifest with strict line-anchored exact filename matching
/// (`<64-hex>  <asset_name>` or `<64-hex> *<asset_name>`), rejecting suffix collisions,
/// directory-prefixed lookalikes, conflicting duplicates, and malformed hex digests.
pub(crate) fn parse_anchored_sha256sums(sums_text: &str, asset_name: &str) -> Result<String, String> {
    let target = asset_name.trim();
    if !rustmesh_core::engine_updater::is_safe_single_filename(target) {
        return Err(format!("Unsafe target asset name '{asset_name}'."));
    }
    let clean_text = sums_text.strip_prefix('\u{feff}').unwrap_or(sums_text);
    let mut matched_hash: Option<String> = None;

    for raw_line in clean_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(ws_idx) = line.find([' ', '\t']) else {
            continue;
        };
        let hash_tok = &line[..ws_idx];
        let rest = &line[ws_idx..];
        let after_ws = rest.trim_start_matches([' ', '\t']);
        let candidate_name = after_ws.strip_prefix('*').unwrap_or(after_ws);
        if candidate_name != target {
            continue;
        }
        if hash_tok.len() != 64 || !hash_tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "Invalid SHA-256 hex digest for '{target}' in SHA256SUMS.txt."
            ));
        }
        let normalized = hash_tok.to_ascii_lowercase();
        if let Some(ref prev) = matched_hash {
            if prev != &normalized {
                return Err(format!(
                    "Conflicting SHA-256 entries found for '{target}' in SHA256SUMS.txt."
                ));
            }
        } else {
            matched_hash = Some(normalized);
        }
    }

    matched_hash.ok_or_else(|| format!("Exact entry for '{target}' not found in SHA256SUMS.txt."))
}

struct AppUpdatePayloadSpec<'a> {
    status: &'a str,
    current_version: &'a str,
    latest_version: Option<String>,
    latest_tag: Option<String>,
    update_available: bool,
    release_url: Option<String>,
    selected: SelectedReleaseAssets,
    published_at: Option<String>,
    cached: bool,
    message: String,
}

fn build_app_update_status_payload(spec: AppUpdatePayloadSpec<'_>) -> Value {
    json!({
        "ok": true,
        "status": spec.status,
        "current_version": spec.current_version,
        "latest_version": spec.latest_version,
        "latest_tag": spec.latest_tag,
        "update_available": spec.update_available,
        "release_url": spec.release_url,
        "asset_name": spec.selected.asset_name,
        "asset_download_url": spec.selected.asset_download_url,
        "sha256sums_url": spec.selected.sha256sums_url,
        "published_at": spec.published_at,
        "checked_at_utc": utc_now(),
        "cached": spec.cached,
        "message": spec.message,
    })
}

fn build_empty_status_payload(status: &str, current_version: &str, message: String) -> Value {
    build_app_update_status_payload(AppUpdatePayloadSpec {
        status,
        current_version,
        latest_version: None,
        latest_tag: None,
        update_available: false,
        release_url: None,
        selected: SelectedReleaseAssets::default(),
        published_at: None,
        cached: false,
        message,
    })
}

async fn read_bounded_bytes(
    resp: reqwest::Response,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
    if let Some(len) = resp.content_length() {
        if len > max_bytes as u64 {
            return Err(format!(
                "{label} exceeded maximum allowed size ({len} > {max_bytes} bytes)."
            ));
        }
    }
    let mut buf = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| format!("Failed reading {label} stream: {e}"))?;
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(format!(
                "{label} exceeded maximum allowed size ({max_bytes} bytes)."
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Derives `(owner, repo)` from a GitHub Releases API URL like
/// `https://api.github.com/repos/<owner>/<repo>/releases/latest`.
fn parse_github_owner_repo_from_api_url(api_url: &str) -> Option<(String, String)> {
    let parsed = reqwest::Url::parse(api_url).ok()?;
    if !parsed.host_str()?.eq_ignore_ascii_case("api.github.com") {
        return None;
    }
    let segs: Vec<&str> = parsed.path_segments()?.filter(|s| !s.is_empty()).collect();
    if segs.len() >= 3 && segs[0] == "repos" && is_valid_github_slug(segs[1]) && is_valid_github_slug(segs[2]) {
        Some((segs[1].to_string(), segs[2].to_string()))
    } else {
        None
    }
}

/// Parses `https://github.com/<owner>/<repo>/releases/expanded_assets/<tag>` HTML into a
/// GitHub Releases API-compatible JSON object (`tag_name`, `html_url`, `assets`) so in-app
/// update checks never fail when an IP/VPN hits unauthenticated `api.github.com` 403 limits.
pub(crate) fn parse_github_release_expanded_assets_html(
    owner: &str,
    repo: &str,
    tag: &str,
    html: &str,
) -> Value {
    let prefix = format!("/{owner}/{repo}/releases/download/{tag}/");
    let mut assets: Vec<Value> = Vec::new();
    let mut seen: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut cursor = 0usize;
    while let Some(rel) = html[cursor..].find(&prefix) {
        let abs = cursor + rel;
        let rest = &html[abs..];
        let href_end = rest
            .find(['"', '\'', '<', '>', ' ', '\n', '\r'])
            .unwrap_or(rest.len());
        let href = &rest[..href_end];
        let raw_name = href.rsplit('/').next().unwrap_or("");
        let clean_name = raw_name
            .split(['?', '#'])
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        cursor = abs + href_end.max(prefix.len());
        if !clean_name.is_empty() && seen.insert(clean_name.clone()) {
            assets.push(json!({
                "name": clean_name,
                "browser_download_url": format!("https://github.com/{owner}/{repo}/releases/download/{tag}/{clean_name}"),
            }));
        }
    }
    json!({
        "tag_name": tag,
        "html_url": format!("https://github.com/{owner}/{repo}/releases/tag/{tag}"),
        "assets": assets,
    })
}

async fn fetch_github_latest_release_via_html_fallback(
    client: &reqwest::Client,
    owner: &str,
    repo: &str,
) -> Option<Value> {
    let latest_url = format!("https://github.com/{owner}/{repo}/releases/latest");
    let latest_resp = client
        .get(&latest_url)
        .timeout(APP_UPDATE_HTTP_TIMEOUT)
        .header(reqwest::header::USER_AGENT, app_update_user_agent())
        .send()
        .await
        .ok()?;
    if !latest_resp.status().is_success() {
        return None;
    }
    let final_url = latest_resp.url().as_str().to_string();
    let needle = format!("/{owner}/{repo}/releases/tag/");
    let idx = final_url.find(&needle)?;
    let tag_part = &final_url[idx + needle.len()..];
    let tag = tag_part
        .split(['?', '#', '/'])
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if tag.is_empty() {
        return None;
    }
    let expanded_url = format!("https://github.com/{owner}/{repo}/releases/expanded_assets/{tag}");
    let exp_resp = client
        .get(&expanded_url)
        .timeout(APP_UPDATE_HTTP_TIMEOUT)
        .header(reqwest::header::USER_AGENT, app_update_user_agent())
        .send()
        .await
        .ok()?;
    if !exp_resp.status().is_success() {
        return None;
    }
    let bytes = read_bounded_bytes(exp_resp, MAX_RELEASE_JSON_BYTES, "release assets html")
        .await
        .ok()?;
    let html = String::from_utf8_lossy(&bytes);
    Some(parse_github_release_expanded_assets_html(owner, repo, &tag, &html))
}

/// Queries a GitHub Releases API URL asynchronously without touching the global cache.
pub(crate) async fn evaluate_app_updates_from_url(
    client: &reqwest::Client,
    api_url: &str,
    current_version: &str,
    host_os: &str,
    host_arch: &str,
) -> Value {
    let cur_norm = normalize_version_string(current_version);
    let validated_url = match validate_update_api_url(api_url) {
        Ok(u) => u,
        Err(e) => {
            return build_empty_status_payload(
                "offline_or_unreachable",
                &cur_norm,
                format!("Invalid update feed configuration: {e}"),
            );
        }
    };

    let mut req_builder = client
        .get(&validated_url)
        .timeout(APP_UPDATE_HTTP_TIMEOUT)
        .header(reqwest::header::USER_AGENT, app_update_user_agent())
        .header(reqwest::header::ACCEPT, "application/vnd.github+json");
    if let Ok(tok) = std::env::var("GITHUB_TOKEN").or_else(|_| std::env::var("GH_TOKEN")) {
        let t = tok.trim();
        if !t.is_empty() && validated_url.starts_with("https://api.github.com/") {
            req_builder = req_builder.header(reqwest::header::AUTHORIZATION, format!("Bearer {t}"));
        }
    }

    let resp = match req_builder.send().await {
        Ok(r) => r,
        Err(e) => {
            return build_empty_status_payload(
                "offline_or_unreachable",
                &cur_norm,
                format!("Could not reach GitHub Releases (offline or unreachable): {e}"),
            );
        }
    };

    let http_status = resp.status();
    if http_status == reqwest::StatusCode::NOT_FOUND {
        return build_empty_status_payload(
            "no_release_published_yet",
            &cur_norm,
            format!("No GitHub Release published yet (running v{cur_norm})."),
        );
    }

    let release_json: Value = if !http_status.is_success() {
        let rate_limited = http_status == reqwest::StatusCode::FORBIDDEN
            || http_status == reqwest::StatusCode::TOO_MANY_REQUESTS;
        if rate_limited {
            if let Some((owner, repo)) = parse_github_owner_repo_from_api_url(&validated_url) {
                if let Some(fallback_json) =
                    fetch_github_latest_release_via_html_fallback(client, &owner, &repo).await
                {
                    fallback_json
                } else {
                    return build_empty_status_payload(
                        "offline_or_unreachable",
                        &cur_norm,
                        format!(
                            "GitHub Releases API returned HTTP {} (rate-limited or unavailable).",
                            http_status.as_u16()
                        ),
                    );
                }
            } else {
                return build_empty_status_payload(
                    "offline_or_unreachable",
                    &cur_norm,
                    format!(
                        "GitHub Releases API returned HTTP {} (rate-limited or unavailable).",
                        http_status.as_u16()
                    ),
                );
            }
        } else {
            return build_empty_status_payload(
                "offline_or_unreachable",
                &cur_norm,
                format!(
                    "GitHub Releases API returned HTTP {} (rate-limited or unavailable).",
                    http_status.as_u16()
                ),
            );
        }
    } else {
        let body_bytes =
            match read_bounded_bytes(resp, MAX_RELEASE_JSON_BYTES, "release metadata").await {
                Ok(b) => b,
                Err(e) => {
                    return build_empty_status_payload("offline_or_unreachable", &cur_norm, e);
                }
            };
        match serde_json::from_slice(&body_bytes) {
            Ok(v) => v,
            Err(e) => {
                return build_empty_status_payload(
                    "offline_or_unreachable",
                    &cur_norm,
                    format!("Failed to parse GitHub Releases JSON: {e}"),
                );
            }
        }
    };

    let Some(latest_tag) = release_json
        .get("tag_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    else {
        return build_empty_status_payload(
            "offline_or_unreachable",
            &cur_norm,
            "GitHub Release metadata did not include a tag_name.".to_string(),
        );
    };

    let latest_version = normalize_version_string(&latest_tag);
    let update_available = is_newer_version(&cur_norm, &latest_tag);
    let selected = select_host_release_asset(&release_json, host_os, host_arch);
    let release_url = release_json
        .get("html_url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|u| validate_update_api_url(u).ok());
    let published_at = release_json
        .get("published_at")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (status, message) = if update_available {
        if selected.asset_name.is_some() {
            (
                "update_available",
                format!("RustMesh v{latest_version} is available (currently running v{cur_norm})."),
            )
        } else if host_os.eq_ignore_ascii_case("macos") {
            (
                "update_available",
                format!(
                    "RustMesh v{latest_version} is available (currently running v{cur_norm}). No prebuilt macOS archive is attached yet; build natively from source in ~2 min (`git clone --depth 1 --branch {latest_tag} ... && cargo build --release --workspace`)."
                ),
            )
        } else {
            (
                "update_available",
                format!(
                    "RustMesh v{latest_version} is available (currently running v{cur_norm}), but no prebuilt archive was found for {host_os}/{host_arch}."
                ),
            )
        }
    } else {
        (
            "up_to_date",
            format!("RustMesh v{cur_norm} is up to date (latest release: {latest_tag})."),
        )
    };

    build_app_update_status_payload(AppUpdatePayloadSpec {
        status,
        current_version: &cur_norm,
        latest_version: Some(latest_version),
        latest_tag: Some(latest_tag),
        update_available,
        release_url,
        selected,
        published_at,
        cached: false,
        message,
    })
}

/// `GET /v1/rustmesh/app/updates` (supports optional `?force=true`).
pub(crate) async fn app_updates_handler(
    State(st): State<DaemonState>,
    Query(q): Query<AppUpdatesQuery>,
) -> Json<Value> {
    let force = q
        .force
        .as_deref()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let api_url = match resolve_app_update_api_url() {
        Ok(u) => u,
        Err(e) => {
            return Json(build_empty_status_payload(
                "offline_or_unreachable",
                env!("CARGO_PKG_VERSION"),
                e,
            ));
        }
    };

    let cache = APP_UPDATES_CACHE.get_or_init(|| Mutex::new(None));
    if !force {
        if let Ok(guard) = cache.lock() {
            if let Some(ref entry) = *guard {
                if entry.api_url == api_url && entry.captured_at.elapsed() < APP_UPDATE_CACHE_TTL {
                    let mut cached_payload = entry.payload.clone();
                    if let Some(obj) = cached_payload.as_object_mut() {
                        obj.insert("cached".to_string(), json!(true));
                    }
                    return Json(cached_payload);
                }
            }
        }
    }

    let fresh = evaluate_app_updates_from_url(
        &st.http_client,
        &api_url,
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
    .await;

    let status_str = fresh.get("status").and_then(Value::as_str).unwrap_or("");
    if matches!(
        status_str,
        "up_to_date" | "update_available" | "no_release_published_yet"
    ) {
        if let Ok(mut guard) = cache.lock() {
            *guard = Some(CachedAppUpdateCheck {
                api_url,
                captured_at: Instant::now(),
                payload: fresh.clone(),
            });
        }
    }

    Json(fresh)
}

async fn download_archive_verified_sha256(
    client: &reqwest::Client,
    url: &str,
    asset_name: &str,
    dest_path: &Path,
    expected_sha256: &str,
) -> Result<String, String> {
    let part_path = PathBuf::from(format!("{}.part", dest_path.display()));
    let _ = std::fs::remove_file(&part_path);

    let resp = client
        .get(url)
        .timeout(APP_UPDATE_DOWNLOAD_TIMEOUT)
        .header(reqwest::header::USER_AGENT, app_update_user_agent())
        .send()
        .await
        .map_err(|e| format!("Failed downloading '{asset_name}': {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "Archive download for '{asset_name}' failed with HTTP {}.",
            resp.status().as_u16()
        ));
    }
    if let Some(len) = resp.content_length() {
        if len > MAX_ARCHIVE_BYTES {
            return Err(format!(
                "Archive '{asset_name}' exceeds maximum permitted size ({len} > {MAX_ARCHIVE_BYTES} bytes)."
            ));
        }
    }

    let mut file = tokio::fs::File::create(&part_path)
        .await
        .map_err(|e| format!("Failed creating staging download file: {e}"))?;
    let mut hasher = Sha256::new();
    let mut written: u64 = 0;
    let mut stream = resp.bytes_stream();

    while let Some(chunk_res) = stream.next().await {
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(e) => {
                drop(file);
                let _ = std::fs::remove_file(&part_path);
                return Err(format!("Interrupted downloading '{asset_name}': {e}"));
            }
        };
        written = written.saturating_add(chunk.len() as u64);
        if written > MAX_ARCHIVE_BYTES {
            drop(file);
            let _ = std::fs::remove_file(&part_path);
            return Err(format!(
                "Archive '{asset_name}' exceeded maximum permitted size ({MAX_ARCHIVE_BYTES} bytes)."
            ));
        }
        hasher.update(&chunk);
        if let Err(e) = tokio::io::AsyncWriteExt::write_all(&mut file, &chunk).await {
            drop(file);
            let _ = std::fs::remove_file(&part_path);
            return Err(format!("Failed writing '{asset_name}' to disk: {e}"));
        }
    }

    if let Err(e) = tokio::io::AsyncWriteExt::flush(&mut file).await {
        drop(file);
        let _ = std::fs::remove_file(&part_path);
        return Err(format!("Failed flushing '{asset_name}': {e}"));
    }
    drop(file);

    let actual_sha256 = hex::encode(hasher.finalize());
    if !actual_sha256.eq_ignore_ascii_case(expected_sha256) {
        let _ = std::fs::remove_file(&part_path);
        return Err(format!(
            "SHA256_MISMATCH: '{asset_name}' failed integrity verification (expected {expected_sha256}, got {actual_sha256})."
        ));
    }

    if dest_path.exists() {
        let _ = std::fs::remove_file(dest_path);
    }
    std::fs::rename(&part_path, dest_path).map_err(|e| {
        let _ = std::fs::remove_file(&part_path);
        format!("Failed committing verified archive '{asset_name}': {e}")
    })?;
    Ok(actual_sha256)
}

fn canonical_archive_path_for_tar(archive: &Path) -> Result<PathBuf, String> {
    let canon = std::fs::canonicalize(archive).map_err(|e| {
        format!(
            "ARCHIVE_INSPECTION_FAILED: failed canonicalizing '{}': {e}",
            archive.display()
        )
    })?;
    #[cfg(target_os = "windows")]
    {
        if let Some(s) = canon.to_str() {
            if let Some(stripped) = s.strip_prefix(r"\\?\") {
                if !stripped.starts_with("UNC\\") {
                    return Ok(PathBuf::from(stripped));
                }
            }
        }
    }
    Ok(canon)
}

/// Pure-Rust ZIP Central Directory inspector supporting ZIP and ZIP64 EOCD.
/// Rejects path traversal (`..`, absolute paths, drive prefixes) AND any symlink or special entry.
fn verify_zip_central_directory_no_symlinks(archive: &Path) -> Result<(), String> {
    let mut f = File::open(archive)
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: cannot open zip: {e}"))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: zip metadata error: {e}"))?
        .len();
    if file_len < 22 {
        return Err("ARCHIVE_INSPECTION_FAILED: file is too small to be a valid ZIP.".to_string());
    }
    let tail_len = file_len.min(65_557) as usize;
    let tail_start = file_len - (tail_len as u64);
    f.seek(SeekFrom::Start(tail_start))
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: zip seek failed: {e}"))?;
    let mut tail = vec![0u8; tail_len];
    f.read_exact(&mut tail)
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: zip read tail failed: {e}"))?;

    let mut eocd_pos: Option<usize> = None;
    for i in (0..=tail.len().saturating_sub(22)).rev() {
        if &tail[i..i + 4] == b"PK\x05\x06" {
            let comment_len = u16::from_le_bytes([tail[i + 20], tail[i + 21]]) as usize;
            if i + 22 + comment_len == tail.len() {
                eocd_pos = Some(i);
                break;
            }
        }
    }
    let Some(ep) = eocd_pos else {
        return Err("ARCHIVE_INSPECTION_FAILED: missing ZIP End-of-Central-Directory.".to_string());
    };
    let eocd = &tail[ep..];
    let mut total_entries = u16::from_le_bytes([eocd[10], eocd[11]]) as u64;
    let mut cd_size = u32::from_le_bytes([eocd[12], eocd[13], eocd[14], eocd[15]]) as u64;
    let mut cd_offset = u32::from_le_bytes([eocd[16], eocd[17], eocd[18], eocd[19]]) as u64;

    if (total_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF) && ep >= 20 {
        let loc = &tail[ep - 20..ep];
        if &loc[0..4] == b"PK\x06\x07" {
            let z64_off = u64::from_le_bytes(loc[8..16].try_into().unwrap_or([0; 8]));
            if z64_off.saturating_add(56) <= file_len {
                f.seek(SeekFrom::Start(z64_off))
                    .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: zip64 seek failed: {e}"))?;
                let mut z64 = [0u8; 56];
                f.read_exact(&mut z64)
                    .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: zip64 read failed: {e}"))?;
                if &z64[0..4] == b"PK\x06\x06" {
                    total_entries = u64::from_le_bytes(z64[32..40].try_into().unwrap_or([0; 8]));
                    cd_size = u64::from_le_bytes(z64[40..48].try_into().unwrap_or([0; 8]));
                    cd_offset = u64::from_le_bytes(z64[48..56].try_into().unwrap_or([0; 8]));
                }
            }
        }
    }

    if total_entries == 0 || cd_size == 0 {
        return Err("ARCHIVE_EMPTY: ZIP archive contained zero entries.".to_string());
    }
    if cd_size > MAX_ZIP_CD_BYTES || cd_offset.saturating_add(cd_size) > file_len {
        return Err("ARCHIVE_INSPECTION_FAILED: ZIP Central Directory bounds invalid.".to_string());
    }
    f.seek(SeekFrom::Start(cd_offset))
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: CD seek failed: {e}"))?;
    let mut cd_buf = vec![0u8; cd_size as usize];
    f.read_exact(&mut cd_buf)
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: CD read failed: {e}"))?;

    let mut pos = 0usize;
    let mut seen = 0u64;
    while pos < cd_buf.len() {
        if pos + 46 > cd_buf.len() || &cd_buf[pos..pos + 4] != b"PK\x01\x02" {
            return Err("ARCHIVE_INSPECTION_FAILED: corrupt ZIP Central Directory entry.".to_string());
        }
        let version_made_by = u16::from_le_bytes([cd_buf[pos + 4], cd_buf[pos + 5]]);
        let os_made_by = version_made_by >> 8;
        let fname_len = u16::from_le_bytes([cd_buf[pos + 28], cd_buf[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd_buf[pos + 30], cd_buf[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd_buf[pos + 32], cd_buf[pos + 33]]) as usize;
        let ext_attrs = u32::from_le_bytes([
            cd_buf[pos + 38],
            cd_buf[pos + 39],
            cd_buf[pos + 40],
            cd_buf[pos + 41],
        ]);
        let name_start = pos + 46;
        let next_pos = name_start
            .checked_add(fname_len)
            .and_then(|v| v.checked_add(extra_len))
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| "ARCHIVE_INSPECTION_FAILED: ZIP entry length overflow.".to_string())?;
        if next_pos > cd_buf.len() {
            return Err("ARCHIVE_INSPECTION_FAILED: truncated ZIP entry.".to_string());
        }
        let name_str = String::from_utf8_lossy(&cd_buf[name_start..name_start + fname_len]);
        if !rustmesh_core::engine_updater::is_safe_archive_entry_path(&name_str) {
            return Err(format!(
                "ARCHIVE_PATH_TRAVERSAL_BLOCKED: unsafe ZIP entry '{name_str}'."
            ));
        }
        let unix_mode = (ext_attrs >> 16) as u16;
        let file_type = unix_mode & 0xF000;
        if matches!(os_made_by, 3 | 19) || file_type != 0 {
            if file_type == 0xA000 {
                return Err(format!(
                    "ARCHIVE_SYMLINK_BLOCKED: symlink entry '{name_str}' rejected in ZIP."
                ));
            }
            if matches!(file_type, 0x1000 | 0x2000 | 0x6000 | 0xC000) {
                return Err(format!(
                    "ARCHIVE_UNSAFE_ENTRY_TYPE: non-regular entry '{name_str}' rejected in ZIP."
                ));
            }
        }
        seen = seen.saturating_add(1);
        pos = next_pos;
    }
    if seen == 0 {
        return Err("ARCHIVE_EMPTY: ZIP archive contained zero entries.".to_string());
    }
    Ok(())
}

fn verify_tar_entries_no_symlinks(archive: &Path) -> Result<(), String> {
    let canon_archive = canonical_archive_path_for_tar(archive)?;
    let mut tf_cmd = Command::new("tar");
    #[cfg(target_os = "linux")]
    {
        tf_cmd.arg("--force-local");
    }
    tf_cmd.arg("-tf").arg(&canon_archive).stdin(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        tf_cmd.creation_flags(0x0800_0000);
    }
    let out = tf_cmd
        .output()
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: `tar -tf` failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ARCHIVE_INSPECTION_FAILED: `tar -tf` failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let mut saw_entry = false;
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        saw_entry = true;
        if !rustmesh_core::engine_updater::is_safe_archive_entry_path(trimmed) {
            return Err(format!(
                "ARCHIVE_PATH_TRAVERSAL_BLOCKED: unsafe tar entry '{trimmed}'."
            ));
        }
    }
    if !saw_entry {
        return Err("ARCHIVE_EMPTY: tar archive contained zero entries.".to_string());
    }

    let mut tv_cmd = Command::new("tar");
    #[cfg(target_os = "linux")]
    {
        tv_cmd.arg("--force-local");
    }
    tv_cmd.arg("-tvf").arg(&canon_archive).stdin(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        tv_cmd.creation_flags(0x0800_0000);
    }
    let tv_out = tv_cmd
        .output()
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: `tar -tvf` failed: {e}"))?;
    if !tv_out.status.success() {
        return Err(format!(
            "ARCHIVE_INSPECTION_FAILED: `tar -tvf` failed ({}): {}",
            tv_out.status,
            String::from_utf8_lossy(&tv_out.stderr).trim()
        ));
    }
    for line in String::from_utf8_lossy(&tv_out.stdout).lines() {
        let l = line.trim_start();
        let Some(first) = l.chars().next() else {
            continue;
        };
        if matches!(first, 'l' | 'h' | 'c' | 'b' | 'p' | 's' | 'D') {
            return Err(format!(
                "ARCHIVE_SYMLINK_OR_SPECIAL_BLOCKED: rejected non-regular tar entry '{l}'."
            ));
        }
    }
    Ok(())
}

fn verify_extracted_tree_strict_no_symlinks(dest: &Path) -> Result<(), String> {
    let canon_dest = std::fs::canonicalize(dest)
        .map_err(|e| format!("Failed canonicalizing extract root: {e}"))?;
    fn walk(root_canon: &Path, dir: &Path) -> Result<(), String> {
        let entries = std::fs::read_dir(dir)
            .map_err(|e| format!("Failed reading extracted directory: {e}"))?;
        for ent in entries {
            let ent = ent.map_err(|e| format!("Extracted entry read error: {e}"))?;
            let p = ent.path();
            let md = std::fs::symlink_metadata(&p)
                .map_err(|e| format!("Failed inspecting extracted entry: {e}"))?;
            if md.file_type().is_symlink() {
                let _ = std::fs::remove_dir_all(root_canon);
                return Err(format!(
                    "ARCHIVE_SYMLINK_BLOCKED: extracted symlink '{}' rejected.",
                    p.display()
                ));
            }
            let p_canon = std::fs::canonicalize(&p)
                .map_err(|e| format!("Failed canonicalizing extracted path: {e}"))?;
            if !p_canon.starts_with(root_canon) {
                let _ = std::fs::remove_dir_all(root_canon);
                return Err(format!(
                    "ARCHIVE_CONTAINMENT_VIOLATION: '{}' escaped staging root.",
                    p_canon.display()
                ));
            }
            if md.is_dir() {
                walk(root_canon, &p)?;
            }
        }
        Ok(())
    }
    walk(&canon_dest, dest)
}

fn extract_release_archive_safe(archive: &Path, dest: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dest)
        .map_err(|e| format!("Failed creating extraction dir: {e}"))?;
    let is_zip = archive
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"));

    if is_zip {
        verify_zip_central_directory_no_symlinks(archive)?;
        #[cfg(target_os = "linux")]
        {
            let check = Command::new("unzip")
                .args(["-Z", "-l"])
                .arg(archive)
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: `unzip -Z -l` failed: {e}"))?;
            if !check.status.success() {
                return Err(format!(
                    "ARCHIVE_INSPECTION_FAILED: `unzip -Z -l` rejected archive ({}).",
                    check.status
                ));
            }
            for line in String::from_utf8_lossy(&check.stdout).lines() {
                let l = line.trim_start();
                if l.starts_with('l') && l.len() >= 10 {
                    return Err("ARCHIVE_SYMLINK_BLOCKED: symlink entry rejected in ZIP.".to_string());
                }
            }
            let out = Command::new("unzip")
                .args(["-o", "-q"])
                .arg(archive)
                .arg("-d")
                .arg(dest)
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("Failed invoking `unzip`: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "ZIP extraction failed ({}): {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            return verify_extracted_tree_strict_no_symlinks(dest);
        }
    } else {
        verify_tar_entries_no_symlinks(archive)?;
    }

    let canon_archive = canonical_archive_path_for_tar(archive)?;
    let mut cmd = Command::new("tar");
    #[cfg(target_os = "linux")]
    {
        cmd.arg("--force-local");
    }
    #[cfg(unix)]
    {
        cmd.arg("--no-same-owner").arg("--no-same-permissions");
    }
    cmd.arg("-xf")
        .arg(&canon_archive)
        .arg("-C")
        .arg(dest)
        .stdin(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("Failed invoking tar to extract release archive: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "Archive extraction failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    verify_extracted_tree_strict_no_symlinks(dest)
}

fn find_extracted_binary(extract_dir: &Path, file_name: &str, depth: usize) -> Option<PathBuf> {
    let direct = extract_dir.join(file_name);
    if std::fs::symlink_metadata(&direct)
        .is_ok_and(|md| !md.file_type().is_symlink() && md.is_file())
    {
        return Some(direct);
    }
    if depth >= 3 {
        return None;
    }
    let entries = std::fs::read_dir(extract_dir).ok()?;
    let mut subdirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            std::fs::symlink_metadata(p)
                .is_ok_and(|md| !md.file_type().is_symlink() && md.is_dir())
        })
        .collect();
    subdirs.sort();
    for sub in subdirs {
        if let Some(found) = find_extracted_binary(&sub, file_name, depth + 1) {
            return Some(found);
        }
    }
    None
}

fn write_bom_free_sidecar_atomic(sidecar_path: &Path, hex_digest: &str) -> Result<(), String> {
    let tmp_path = PathBuf::from(format!("{}.tmp", sidecar_path.display()));
    let _ = std::fs::remove_file(&tmp_path);
    {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| format!("Failed creating sidecar '{}': {e}", tmp_path.display()))?;
        let payload = format!("{}\n", hex_digest.trim().to_ascii_lowercase());
        f.write_all(payload.as_bytes())
            .map_err(|e| format!("Failed writing sidecar '{}': {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("Failed syncing sidecar '{}': {e}", tmp_path.display()))?;
    }
    std::fs::rename(&tmp_path, sidecar_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "Failed committing sidecar '{}': {e}",
            sidecar_path.display()
        )
    })
}

fn stage_single_binary_atomic(src: &Path, target_dir: &Path, bin_name: &str) -> Result<String, String> {
    let staged_name = format!("{bin_name}.staged");
    let staged_path = target_dir.join(&staged_name);
    let tmp_path = target_dir.join(format!("{bin_name}.staged.tmp"));
    let sha_sidecar = target_dir.join(format!("{bin_name}.staged.sha256"));
    let b3_sidecar = target_dir.join(format!("{bin_name}.staged.blake3"));

    let _ = std::fs::remove_file(&tmp_path);
    {
        let mut in_f = File::open(src)
            .map_err(|e| format!("Failed opening extracted binary '{bin_name}': {e}"))?;
        let mut out_f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| format!("Failed creating '{}': {e}", tmp_path.display()))?;
        std::io::copy(&mut in_f, &mut out_f)
            .map_err(|e| format!("Failed staging '{bin_name}': {e}"))?;
        out_f
            .sync_all()
            .map_err(|e| format!("Failed syncing '{}': {e}", tmp_path.display()))?;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o755)).map_err(
            |e| {
                let _ = std::fs::remove_file(&tmp_path);
                format!("Failed setting executable permissions on '{bin_name}': {e}")
            },
        )?;
        #[cfg(target_os = "macos")]
        {
            let _ = Command::new("xattr")
                .args(["-d", "com.apple.quarantine"])
                .arg(&tmp_path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let sign_ok = Command::new("codesign")
                .args(["--verify", "--strict"])
                .arg(&tmp_path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
            if !sign_ok {
                let _ = Command::new("codesign")
                    .args(["--force", "--sign", "-"])
                    .arg(&tmp_path)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
        }
    }

    // Compute BOTH SHA-256 and BLAKE3 directly from the exact `.staged.tmp` file (post-codesign)
    // and commit BOM-free sidecars BEFORE atomic rename into `.staged`.
    let bytes = std::fs::read(&tmp_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("Failed reading staged '{bin_name}' for digest generation: {e}")
    })?;
    if bytes.is_empty() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Extracted binary '{bin_name}' is empty."));
    }
    let sha256_hex = hex::encode(Sha256::digest(&bytes));
    let blake3_hex = blake3::hash(&bytes).to_hex().to_string();

    if let Err(e) = write_bom_free_sidecar_atomic(&sha_sidecar, &sha256_hex) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = write_bom_free_sidecar_atomic(&b3_sidecar, &blake3_hex) {
        let _ = std::fs::remove_file(&tmp_path);
        let _ = std::fs::remove_file(&sha_sidecar);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp_path, &staged_path) {
        let _ = std::fs::remove_file(&tmp_path);
        let _ = std::fs::remove_file(&sha_sidecar);
        let _ = std::fs::remove_file(&b3_sidecar);
        return Err(format!(
            "Failed atomically committing '{}': {e}",
            staged_path.display()
        ));
    }

    Ok(staged_name)
}

fn extract_and_stage_release_binaries(
    archive_path: &Path,
    extract_dir: &Path,
    target_bin_dir: &Path,
    host_os: &str,
) -> Result<Vec<String>, String> {
    extract_release_archive_safe(archive_path, extract_dir)?;
    let ext = if host_os.eq_ignore_ascii_case("windows") {
        ".exe"
    } else {
        ""
    };
    let mut staged_files = Vec::new();
    for base in STAGEABLE_BINARIES {
        let bin_name = format!("{base}{ext}");
        if let Some(extracted_bin) = find_extracted_binary(extract_dir, &bin_name, 0) {
            let staged_name = stage_single_binary_atomic(&extracted_bin, target_bin_dir, &bin_name)?;
            staged_files.push(staged_name);
        }
    }
    if staged_files.is_empty() {
        return Err(
            "RELEASE_ARCHIVE_EMPTY: extracted release archive contained no RustMesh executables."
                .to_string(),
        );
    }
    Ok(staged_files)
}

pub(crate) async fn stage_app_update_from_url(
    client: &reqwest::Client,
    api_url: &str,
    current_version: &str,
    host_os: &str,
    host_arch: &str,
    target_bin_dir: &Path,
) -> (StatusCode, Value) {
    let allow_loopback_http = reqwest::Url::parse(api_url.trim())
        .ok()
        .is_some_and(|u| is_loopback_ipv4_http(&u));
    let check =
        evaluate_app_updates_from_url(client, api_url, current_version, host_os, host_arch).await;
    let status_str = check.get("status").and_then(Value::as_str).unwrap_or("");
    let update_available = check
        .get("update_available")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if status_str == "offline_or_unreachable" {
        return (
            StatusCode::BAD_GATEWAY,
            json!({
                "ok": false,
                "status": status_str,
                "error": check.get("message").and_then(Value::as_str).unwrap_or("Release endpoint unreachable."),
                "checked_at_utc": utc_now(),
            }),
        );
    }
    if !update_available || status_str != "update_available" {
        return (
            StatusCode::CONFLICT,
            json!({
                "ok": false,
                "status": status_str,
                "error": check.get("message").and_then(Value::as_str).unwrap_or("No newer RustMesh release is available to stage."),
                "checked_at_utc": utc_now(),
            }),
        );
    }

    let Some(staged_version) = check
        .get("latest_version")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    else {
        return (
            StatusCode::BAD_GATEWAY,
            json!({
                "ok": false,
                "error": "Release metadata missing latest_version.",
                "checked_at_utc": utc_now(),
            }),
        );
    };
    let latest_tag = check
        .get("latest_tag")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("v{staged_version}"));

    let (Some(asset_name), Some(raw_asset_url)) = (
        check
            .get("asset_name")
            .and_then(Value::as_str)
            .map(str::to_string),
        check
            .get("asset_download_url")
            .and_then(Value::as_str)
            .map(str::to_string),
    ) else {
        return (
            StatusCode::NOT_FOUND,
            json!({
                "ok": false,
                "error": format!("NO_MATCHING_RELEASE_ASSET: no prebuilt archive for {host_os}/{host_arch} in {latest_tag}."),
                "checked_at_utc": utc_now(),
            }),
        );
    };
    if !rustmesh_core::engine_updater::is_safe_single_filename(&asset_name) {
        return (
            StatusCode::BAD_GATEWAY,
            json!({
                "ok": false,
                "error": "INVALID_ASSET_NAME: release asset filename rejected.",
                "checked_at_utc": utc_now(),
            }),
        );
    }
    let Some(raw_sums_url) = check
        .get("sha256sums_url")
        .and_then(Value::as_str)
        .map(str::to_string)
    else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            json!({
                "ok": false,
                "error": format!("MISSING_SHA256SUMS: release {latest_tag} does not publish SHA256SUMS.txt; refusing unverified update."),
                "checked_at_utc": utc_now(),
            }),
        );
    };

    let asset_url = match validate_download_url(&raw_asset_url, allow_loopback_http) {
        Ok(u) => u,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                json!({ "ok": false, "error": e, "checked_at_utc": utc_now() }),
            );
        }
    };
    let sums_url = match validate_download_url(&raw_sums_url, allow_loopback_http) {
        Ok(u) => u,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                json!({ "ok": false, "error": e, "checked_at_utc": utc_now() }),
            );
        }
    };

    let sums_resp = match client
        .get(&sums_url)
        .timeout(APP_UPDATE_HTTP_TIMEOUT)
        .header(reqwest::header::USER_AGENT, app_update_user_agent())
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r,
        Ok(r) => {
            return (
                StatusCode::BAD_GATEWAY,
                json!({
                    "ok": false,
                    "error": format!("Failed downloading SHA256SUMS.txt (HTTP {}).", r.status().as_u16()),
                    "checked_at_utc": utc_now(),
                }),
            );
        }
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                json!({
                    "ok": false,
                    "error": format!("Failed downloading SHA256SUMS.txt: {e}"),
                    "checked_at_utc": utc_now(),
                }),
            );
        }
    };

    let sums_bytes = match read_bounded_bytes(sums_resp, MAX_SHA256SUMS_BYTES, "SHA256SUMS.txt").await
    {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                json!({ "ok": false, "error": e, "checked_at_utc": utc_now() }),
            );
        }
    };
    let sums_text = String::from_utf8_lossy(&sums_bytes);
    let expected_sha256 = match parse_anchored_sha256sums(&sums_text, &asset_name) {
        Ok(h) => h,
        Err(e) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                json!({ "ok": false, "error": e, "checked_at_utc": utc_now() }),
            );
        }
    };

    let temp_guard = match TempDirGuard::create("rustmesh-app-update") {
        Ok(g) => g,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({ "ok": false, "error": e, "checked_at_utc": utc_now() }),
            );
        }
    };

    let archive_path = temp_guard.path().join(&asset_name);
    let verified_sha256 = match download_archive_verified_sha256(
        client,
        &asset_url,
        &asset_name,
        &archive_path,
        &expected_sha256,
    )
    .await
    {
        Ok(h) => h,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                json!({ "ok": false, "error": e, "checked_at_utc": utc_now() }),
            );
        }
    };

    let extract_dir = temp_guard.path().join("extracted");
    let target_dir_owned = target_bin_dir.to_path_buf();
    let host_os_owned = host_os.to_string();
    let stage_res = tokio::task::spawn_blocking(move || {
        extract_and_stage_release_binaries(
            &archive_path,
            &extract_dir,
            &target_dir_owned,
            &host_os_owned,
        )
    })
    .await;

    let staged_files = match stage_res {
        Ok(Ok(files)) => files,
        Ok(Err(e)) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                json!({ "ok": false, "error": e, "checked_at_utc": utc_now() }),
            );
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({
                    "ok": false,
                    "error": format!("Staging task failed: {e}"),
                    "checked_at_utc": utc_now(),
                }),
            );
        }
    };

    (
        StatusCode::OK,
        json!({
            "ok": true,
            "staged_version": staged_version,
            "staged_tag": latest_tag,
            "staged_files": staged_files,
            "asset_name": asset_name,
            "verified_sha256": verified_sha256,
            "message": format!(
                "Verified and staged v{staged_version}. Restart Studio or Hub to apply automatically with crash rollback."
            ),
            "checked_at_utc": utc_now(),
        }),
    )
}

/// `POST /v1/rustmesh/app/updates/stage` (protected by `verify_optional_api_key`).
pub(crate) async fn app_updates_stage_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let Some(_guard) = AppUpdateStageInFlightGuard::try_acquire() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "error": "APP_UPDATE_STAGE_IN_FLIGHT: An app update staging operation is already running.",
            })),
        )
            .into_response();
    };

    let api_url = match resolve_app_update_api_url() {
        Ok(u) => u,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "ok": false, "error": e, "checked_at_utc": utc_now() })),
            )
                .into_response();
        }
    };

    let target_bin_dir = match std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        Some(dir) => dir,
        None => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "ok": false,
                    "error": "Failed resolving running RustMesh binary directory.",
                    "checked_at_utc": utc_now(),
                })),
            )
                .into_response();
        }
    };

    let (status, payload) = stage_app_update_from_url(
        &st.http_client,
        &api_url,
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        &target_bin_dir,
    )
    .await;
    if status == StatusCode::OK {
        let _ = st.ws_notify.send(());
    }
    (status, Json(payload)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn semver_comparison_handles_v_prefix_and_prerelease() {
        assert_eq!(parse_semver_tuple("v2.3.1"), Some((2, 3, 1)));
        assert_eq!(parse_semver_tuple("V2.3.1"), Some((2, 3, 1)));
        assert_eq!(parse_semver_tuple("2.3.1-rc.2+build.42"), Some((2, 3, 1)));
        assert_eq!(parse_semver_tuple("invalid"), None);
        assert_eq!(parse_semver_tuple("2.3"), None);
        assert_eq!(parse_semver_tuple("2.3.1.0"), None);
        assert_eq!(parse_semver_tuple("2.3.1-"), None);

        assert!(is_newer_version("2.3.0", "v2.3.1"));
        assert!(is_newer_version("v2.3.0", "2.4.0"));
        assert!(is_newer_version("2.3.0", "3.0.0"));
        assert!(!is_newer_version("2.3.0", "v2.3.0"));
        assert!(!is_newer_version("2.3.1", "v2.3.0"));

        // SemVer 2.0 prerelease ordering
        assert!(is_newer_version("2.3.0-rc.1", "v2.3.0"));
        assert!(!is_newer_version("2.3.0", "v2.3.0-rc.1"));
        assert!(is_newer_version("2.3.0-alpha.2", "v2.3.0-alpha.10"));
        assert!(is_newer_version("2.3.0-alpha.1", "2.3.0-beta.1"));
        assert!(!is_newer_version("2.3.0-rc.2", "2.3.0-rc.1"));
        assert!(is_newer_version("2.3.0", "v2.3.1-rc.1"));
    }

    #[test]
    fn select_host_release_asset_matches_all_four_platforms_and_sha256sums() {
        let release = json!({
            "tag_name": "v2.3.1",
            "html_url": "https://github.com/ExampleOrg/RustMesh/releases/tag/v2.3.1",
            "published_at": "2026-12-22T20:00:00Z",
            "assets": [
                {
                    "name": "rustmesh-v2.3.1-windows-x86_64.zip",
                    "browser_download_url": "https://github.com/ExampleOrg/RustMesh/releases/download/v2.3.1/rustmesh-v2.3.1-windows-x86_64.zip"
                },
                {
                    "name": "rustmesh-v2.3.1-linux-x86_64.tar.gz",
                    "browser_download_url": "https://github.com/ExampleOrg/RustMesh/releases/download/v2.3.1/rustmesh-v2.3.1-linux-x86_64.tar.gz"
                },
                {
                    "name": "rustmesh-v2.3.1-linux-aarch64.tar.gz",
                    "browser_download_url": "https://github.com/ExampleOrg/RustMesh/releases/download/v2.3.1/rustmesh-v2.3.1-linux-aarch64.tar.gz"
                },
                {
                    "name": "rustmesh-v2.3.1-macos-aarch64.tar.gz",
                    "browser_download_url": "https://github.com/ExampleOrg/RustMesh/releases/download/v2.3.1/rustmesh-v2.3.1-macos-aarch64.tar.gz"
                },
                {
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": "https://github.com/ExampleOrg/RustMesh/releases/download/v2.3.1/SHA256SUMS.txt"
                }
            ]
        });

        let expected_sums = "https://github.com/ExampleOrg/RustMesh/releases/download/v2.3.1/SHA256SUMS.txt";
        for (os, arch, want_name) in [
            ("windows", "x86_64", "rustmesh-v2.3.1-windows-x86_64.zip"),
            ("linux", "x86_64", "rustmesh-v2.3.1-linux-x86_64.tar.gz"),
            ("linux", "aarch64", "rustmesh-v2.3.1-linux-aarch64.tar.gz"),
            ("macos", "aarch64", "rustmesh-v2.3.1-macos-aarch64.tar.gz"),
        ] {
            let sel = select_host_release_asset(&release, os, arch);
            assert_eq!(sel.asset_name.as_deref(), Some(want_name));
            assert_eq!(
                sel.asset_download_url.as_deref(),
                Some(
                    format!(
                        "https://github.com/ExampleOrg/RustMesh/releases/download/v2.3.1/{want_name}"
                    )
                    .as_str()
                )
            );
            assert_eq!(sel.sha256sums_url.as_deref(), Some(expected_sums));
        }

        let unsupported = select_host_release_asset(&release, "freebsd", "riscv64");
        assert!(unsupported.asset_name.is_none());
        assert!(unsupported.asset_download_url.is_none());
        assert_eq!(unsupported.sha256sums_url.as_deref(), Some(expected_sums));
    }

    #[test]
    fn parse_anchored_sha256sums_rejects_suffix_collisions_and_bad_hex() {
        let good_hex = "a".repeat(64);
        let decoy_hex = "b".repeat(64);
        let bad_hex_chars = "g".repeat(64);
        let short_hex = "c".repeat(63);

        // Suffix collision and subdir lookalike MUST NOT match `rustmesh-v2.3.1-windows-x86_64.zip`
        let collision_only = format!(
            "{decoy_hex}  evil-rustmesh-v2.3.1-windows-x86_64.zip\n\
             {decoy_hex}  sub/rustmesh-v2.3.1-windows-x86_64.zip\n"
        );
        assert!(parse_anchored_sha256sums(
            &collision_only,
            "rustmesh-v2.3.1-windows-x86_64.zip"
        )
        .is_err());

        // Exact line-anchored match succeeds even when a suffix lookalike appears earlier
        let with_exact = format!(
            "\u{feff}{decoy_hex}  evil-rustmesh-v2.3.1-windows-x86_64.zip\r\n\
             {good_hex}  rustmesh-v2.3.1-windows-x86_64.zip\r\n"
        );
        assert_eq!(
            parse_anchored_sha256sums(&with_exact, "rustmesh-v2.3.1-windows-x86_64.zip")
                .expect("exact match must succeed"),
            good_hex
        );

        // Binary-mode `*filename` format succeeds
        let binary_mode = format!("{good_hex} *rustmesh-v2.3.1-linux-x86_64.tar.gz\n");
        assert_eq!(
            parse_anchored_sha256sums(&binary_mode, "rustmesh-v2.3.1-linux-x86_64.tar.gz")
                .expect("binary mode entry must succeed"),
            good_hex
        );

        // Bad hex characters and wrong length are rejected
        let invalid_chars = format!("{bad_hex_chars}  rustmesh-v2.3.1-windows-x86_64.zip\n");
        assert!(parse_anchored_sha256sums(
            &invalid_chars,
            "rustmesh-v2.3.1-windows-x86_64.zip"
        )
        .is_err());

        let too_short = format!("{short_hex}  rustmesh-v2.3.1-windows-x86_64.zip\n");
        assert!(parse_anchored_sha256sums(
            &too_short,
            "rustmesh-v2.3.1-windows-x86_64.zip"
        )
        .is_err());
    }

    async fn spawn_mock_release_server(status_line: &'static str, body: String) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local mock listener");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut req_buf = [0u8; 2048];
                let _ = sock.read(&mut req_buf).await;
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        format!("http://{addr}/repos/example/rustmesh/releases/latest")
    }

    #[tokio::test]
    async fn app_updates_handler_handles_update_available_up_to_date_and_404_gracefully() {
        let client = reqwest::Client::new();

        // 1. Update available
        let newer_body = json!({
            "tag_name": "v2.4.0",
            "html_url": "https://github.com/ExampleOrg/RustMesh/releases/tag/v2.4.0",
            "published_at": "2026-12-23T00:00:00Z",
            "assets": [
                {
                    "name": "rustmesh-v2.4.0-windows-x86_64.zip",
                    "browser_download_url": "https://github.com/ExampleOrg/RustMesh/releases/download/v2.4.0/rustmesh-v2.4.0-windows-x86_64.zip"
                },
                {
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": "https://github.com/ExampleOrg/RustMesh/releases/download/v2.4.0/SHA256SUMS.txt"
                }
            ]
        })
        .to_string();
        let url_newer = spawn_mock_release_server("200 OK", newer_body).await;
        let res_newer =
            evaluate_app_updates_from_url(&client, &url_newer, "2.3.0", "windows", "x86_64").await;
        assert_eq!(res_newer["ok"], json!(true));
        assert_eq!(res_newer["status"], json!("update_available"));
        assert_eq!(res_newer["current_version"], json!("2.3.0"));
        assert_eq!(res_newer["latest_version"], json!("2.4.0"));
        assert_eq!(res_newer["latest_tag"], json!("v2.4.0"));
        assert_eq!(res_newer["update_available"], json!(true));
        assert_eq!(
            res_newer["asset_name"],
            json!("rustmesh-v2.4.0-windows-x86_64.zip")
        );
        assert!(res_newer["sha256sums_url"].as_str().is_some());
        assert_eq!(res_newer["cached"], json!(false));

        // 2. Up to date
        let same_body = json!({
            "tag_name": "v2.3.0",
            "html_url": "https://github.com/ExampleOrg/RustMesh/releases/tag/v2.3.0",
            "published_at": "2026-12-22T00:00:00Z",
            "assets": []
        })
        .to_string();
        let url_same = spawn_mock_release_server("200 OK", same_body).await;
        let res_same =
            evaluate_app_updates_from_url(&client, &url_same, "2.3.0", "linux", "x86_64").await;
        assert_eq!(res_same["ok"], json!(true));
        assert_eq!(res_same["status"], json!("up_to_date"));
        assert_eq!(res_same["update_available"], json!(false));
        assert_eq!(res_same["latest_version"], json!("2.3.0"));

        // 3. HTTP 404 (no release published yet)
        let url_404 =
            spawn_mock_release_server("404 Not Found", r#"{"message":"Not Found"}"#.to_string())
                .await;
        let res_404 =
            evaluate_app_updates_from_url(&client, &url_404, "2.3.0", "macos", "aarch64").await;
        assert_eq!(res_404["ok"], json!(true));
        assert_eq!(res_404["status"], json!("no_release_published_yet"));
        assert_eq!(res_404["current_version"], json!("2.3.0"));
        assert!(res_404["latest_version"].is_null());
        assert_eq!(res_404["update_available"], json!(false));
        assert_eq!(
            res_404["message"],
            json!("No GitHub Release published yet (running v2.3.0).")
        );
    }

    #[test]
    fn html_fallback_parser_extracts_all_cross_os_release_assets_and_sha256sums() {
        let html = r#"
            <a href="/ExampleOrg/RustMesh/releases/download/v2.4.1/rustmesh-v2.4.1-windows-x86_64.zip">win</a>
            <a href="/ExampleOrg/RustMesh/releases/download/v2.4.1/rustmesh-v2.4.1-linux-x86_64.tar.gz">lin64</a>
            <a href="/ExampleOrg/RustMesh/releases/download/v2.4.1/rustmesh-v2.4.1-linux-aarch64.tar.gz">linarm</a>
            <a href="/ExampleOrg/RustMesh/releases/download/v2.4.1/rustmesh-v2.4.1-macos-aarch64.tar.gz">mac</a>
            <a href="/ExampleOrg/RustMesh/releases/download/v2.4.1/SHA256SUMS.txt">sums</a>
        "#;
        let parsed =
            parse_github_release_expanded_assets_html("ExampleOrg", "RustMesh", "v2.4.1", html);
        assert_eq!(parsed["tag_name"], json!("v2.4.1"));
        let mac = select_host_release_asset(&parsed, "macos", "aarch64");
        assert_eq!(
            mac.asset_name.as_deref(),
            Some("rustmesh-v2.4.1-macos-aarch64.tar.gz")
        );
        assert!(mac.sha256sums_url.as_deref().is_some_and(|u| u.ends_with("/SHA256SUMS.txt")));
        let win = select_host_release_asset(&parsed, "windows", "x86_64");
        assert_eq!(
            win.asset_name.as_deref(),
            Some("rustmesh-v2.4.1-windows-x86_64.zip")
        );
        assert_eq!(
            parse_github_owner_repo_from_api_url(
                "https://api.github.com/repos/ExampleOrg/RustMesh/releases/latest"
            ),
            Some(("ExampleOrg".to_string(), "RustMesh".to_string()))
        );
    }
}
