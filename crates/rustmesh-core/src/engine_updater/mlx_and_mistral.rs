// SPDX-License-Identifier: Apache-2.0
//! First-Class Apple Silicon `MLX` / `JACCL` TB5 RDMA Bootstrap & Pure-Rust `mistral.rs` Engine Updater.
//!
//! 1. **Apple Silicon MLX + JACCL RDMA (`--backend mlx`):**
//!    - Dynamically probes active macOS Thunderbolt 5 RDMA interfaces (`rdma_en*`) from `ifconfig`.
//!    - Bootstraps an isolated user-local MLX venv (`<runtime_dir>/engines/mlx-venv`, zero global
//!      system Python mutation) with `mlx` + `mlx-lm` on Apple Silicon macOS.
//!    - Generates validated `mlx.launch --backend jaccl` topology manifests for multi-Mac clusters.
//! 2. **First-Class `mistral.rs` Pure-Rust Engine (`--backend mistralrs`):**
//!    - Dynamically queries `EricLBuehler/mistral.rs` GitHub Releases (zero hardcoded tags/URLs),
//!      enforces the clean-room contributor provenance gate, selects the matching OS/arch/GPU archive,
//!      verifies SHA-256 digests when published, and performs safe archive extraction + smoke verification.

use super::*;

pub const MISTRALRS_RELEASES_API_URL: &str =
    "https://api.github.com/repos/EricLBuehler/mistral.rs/releases?per_page=10";

/// Detected Apple Silicon `MLX` + Thunderbolt 5 `JACCL` RDMA readiness state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlxJacclReadiness {
    pub os_family: String,
    pub arch: String,
    pub is_apple_silicon: bool,
    pub rdma_interfaces: Vec<String>,
    pub tb5_rdma_jaccl_ready: bool,
    pub mlx_server_bin: Option<String>,
    pub mlx_launch_bin: Option<String>,
    pub recommended_venv_dir: String,
    pub rationale: String,
}

/// Parses `ifconfig` output on macOS to extract active Thunderbolt 5 RDMA interfaces (`rdma_en*`).
pub fn parse_macos_rdma_interfaces(ifconfig_stdout: &str) -> Vec<String> {
    let mut active = Vec::new();
    let mut cur_iface: Option<String> = None;
    let mut cur_active = false;

    let flush = |iface: &mut Option<String>, is_active: &mut bool, out: &mut Vec<String>| {
        if let Some(name) = iface.take() {
            if *is_active && name.to_ascii_lowercase().starts_with("rdma_en") && !out.contains(&name)
            {
                out.push(name);
            }
        }
        *is_active = false;
    };

    for line in ifconfig_stdout.lines() {
        if !line.starts_with(' ') && !line.starts_with('\t') {
            if let Some((name, _)) = line.split_once(':') {
                flush(&mut cur_iface, &mut cur_active, &mut active);
                cur_iface = Some(name.trim().to_string());
                continue;
            }
        }
        let low = line.trim().to_ascii_lowercase();
        if low.starts_with("status: active") {
            cur_active = true;
        }
    }
    flush(&mut cur_iface, &mut cur_active, &mut active);
    active
}

fn probe_bin_on_path_or_dir(venv_dir: &Path, name: &str) -> Option<String> {
    let in_venv = venv_dir.join("bin").join(name);
    if in_venv.is_file() {
        return Some(in_venv.display().to_string());
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand.display().to_string());
            }
        }
    }
    None
}

/// Probes live Apple Silicon `MLX` + `JACCL` TB5 RDMA readiness on the current host.
pub fn probe_mlx_jaccl_readiness(engines_root: &Path) -> MlxJacclReadiness {
    let os_family = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let is_apple_silicon = os_family == "macos" && arch == "aarch64";
    let venv_dir = engines_root.join("mlx-venv");

    let rdma_interfaces = if is_apple_silicon {
        Command::new("ifconfig")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| parse_macos_rdma_interfaces(&String::from_utf8_lossy(&o.stdout)))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let mlx_server_bin = if is_apple_silicon {
        probe_bin_on_path_or_dir(&venv_dir, "mlx_lm.server")
    } else {
        None
    };
    let mlx_launch_bin = if is_apple_silicon {
        probe_bin_on_path_or_dir(&venv_dir, "mlx.launch")
    } else {
        None
    };

    let tb5_rdma_jaccl_ready = is_apple_silicon && !rdma_interfaces.is_empty();
    let rationale = if !is_apple_silicon {
        format!(
            "Apple MLX/JACCL requires macOS Apple Silicon (aarch64); host is {os_family}/{arch}."
        )
    } else if mlx_server_bin.is_some() && tb5_rdma_jaccl_ready {
        format!(
            "Apple Silicon MLX + Thunderbolt 5 JACCL RDMA ready ({} active RDMA interface(s): {}).",
            rdma_interfaces.len(),
            rdma_interfaces.join(", ")
        )
    } else if mlx_server_bin.is_some() {
        "Apple Silicon MLX installed and ready; connect a Thunderbolt 5 cable with `rdma_en*` enabled for JACCL RDMA tensor parallelism.".to_string()
    } else {
        format!(
            "Apple Silicon detected. Run `rustmesh-node engine upgrade --backend mlx` to bootstrap an isolated MLX runtime in '{}'.",
            venv_dir.display()
        )
    };

    MlxJacclReadiness {
        os_family,
        arch,
        is_apple_silicon,
        rdma_interfaces,
        tb5_rdma_jaccl_ready,
        mlx_server_bin,
        mlx_launch_bin,
        recommended_venv_dir: venv_dir.display().to_string(),
        rationale,
    }
}

/// Generates a validated `mlx.launch --backend jaccl` JSON hostfile for multi-Mac TB5 RDMA clusters.
pub fn generate_mlx_jaccl_hostfile(
    hosts: &[(String, Vec<String>)],
    output_path: &Path,
) -> Result<Value, String> {
    if hosts.is_empty() {
        return Err("At least one host is required to generate an MLX JACCL hostfile.".to_string());
    }
    let mut entries = Vec::with_capacity(hosts.len());
    for (ssh_host, ips) in hosts {
        let clean_ssh = ssh_host.trim();
        if clean_ssh.is_empty()
            || !clean_ssh
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ':' | '@'))
        {
            return Err(format!("Unsafe MLX JACCL host entry '{clean_ssh}'."));
        }
        let clean_ips: Vec<String> = ips
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        entries.push(serde_json::json!({
            "ssh": clean_ssh,
            "ips": if clean_ips.is_empty() { vec![clean_ssh.to_string()] } else { clean_ips },
        }));
    }
    let manifest = Value::Array(entries);
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating MLX hostfile dir: {e}"))?;
    }
    let body = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("Failed serializing MLX hostfile: {e}"))?;
    std::fs::write(output_path, body)
        .map_err(|e| format!("Failed writing MLX hostfile '{}': {e}", output_path.display()))?;
    Ok(manifest)
}

/// Bootstraps an isolated Apple Silicon `MLX` runtime venv (`mlx` + `mlx-lm`) without mutating
/// system Python. Strictly gated to macOS `aarch64` (returns structured dry-run plan or clear error elsewhere).
pub fn bootstrap_mlx_isolated_venv(
    venv_dir: &Path,
    dry_run: bool,
) -> Result<EngineUpgradeReport, String> {
    let is_apple_silicon = std::env::consts::OS == "macos" && std::env::consts::ARCH == "aarch64";
    if !is_apple_silicon {
        return Err(format!(
            "MLX bootstrap requires macOS Apple Silicon (macos/aarch64), but this host is {}/{}.",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
    }
    if dry_run {
        return Ok(EngineUpgradeReport {
            ok: true,
            mode: "dry_run".to_string(),
            previous_build: None,
            target_tag: "mlx-latest".to_string(),
            target_build: 0,
            target_dir: venv_dir.display().to_string(),
            staged_dir: None,
            backup_dir: None,
            downloads_dir: None,
            downloaded_archives: Vec::new(),
            verified_sha256s: Vec::new(),
            smoke_test_version: None,
            rpc_server_present: false,
            rolled_back: false,
            message: format!(
                "Dry run: would create isolated Python venv at '{}' and install `mlx` + `mlx-lm`.",
                venv_dir.display()
            ),
        });
    }
    if let Some(parent) = venv_dir.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating MLX parent dir '{}': {e}", parent.display()))?;
    }
    let venv_py = venv_dir.join("bin").join("python3");
    if !venv_py.is_file() {
        let out = Command::new("python3")
            .args(["-m", "venv", &venv_dir.display().to_string()])
            .output()
            .map_err(|e| format!("Failed invoking python3 -m venv for MLX bootstrap: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "python3 -m venv failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
    }
    let pip = venv_dir.join("bin").join("pip");
    let install = Command::new(&pip)
        .args(["install", "--upgrade", "mlx", "mlx-lm"])
        .output()
        .map_err(|e| format!("Failed running pip install mlx mlx-lm: {e}"))?;
    if !install.status.success() {
        return Err(format!(
            "pip install mlx mlx-lm failed: {}",
            String::from_utf8_lossy(&install.stderr).trim()
        ));
    }
    let ver_out = Command::new(&venv_py)
        .args(["-c", "import mlx.core as mx; print(mx.__version__)"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    let server_present = venv_dir.join("bin").join("mlx_lm.server").is_file();
    Ok(EngineUpgradeReport {
        ok: server_present,
        mode: "upgraded".to_string(),
        previous_build: None,
        target_tag: ver_out
            .as_ref()
            .map(|v| format!("mlx-{v}"))
            .unwrap_or_else(|| "mlx-latest".to_string()),
        target_build: 0,
        target_dir: venv_dir.display().to_string(),
        staged_dir: None,
        backup_dir: None,
        downloads_dir: None,
        downloaded_archives: Vec::new(),
        verified_sha256s: Vec::new(),
        smoke_test_version: ver_out.clone(),
        rpc_server_present: false,
        rolled_back: false,
        message: if server_present {
            format!(
                "Bootstrapped isolated Apple Silicon MLX runtime ({}) at '{}'.",
                ver_out.as_deref().unwrap_or("verified"),
                venv_dir.display()
            )
        } else {
            "MLX packages installed, but mlx_lm.server entrypoint was not found in venv/bin."
                .to_string()
        },
    })
}

const MISTRALRS_RELEASES_HTML_URL: &str = "https://github.com/EricLBuehler/mistral.rs/releases";
const MISTRALRS_EXPANDED_ASSETS_HTML_PREFIX: &str =
    "https://github.com/EricLBuehler/mistral.rs/releases/expanded_assets";

fn parse_mistralrs_releases_html_sections(html: &str) -> Vec<(String, String)> {
    const NEEDLE: &str = "/EricLBuehler/mistral.rs/releases/tag/";
    let mut positions: Vec<(usize, String)> = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = html[cursor..].find(NEEDLE) {
        let abs = cursor + rel;
        let tag_start = abs + NEEDLE.len();
        let rest = &html[tag_start..];
        let tag_len = rest
            .find(['"', '\'', '<', '>', '?', '#', '/', ' ', '\n', '\r'])
            .unwrap_or(rest.len());
        let tag = rest[..tag_len].trim();
        if !tag.is_empty() && !positions.iter().any(|(_, existing)| existing == tag) {
            positions.push((abs, tag.to_string()));
        }
        cursor = tag_start.saturating_add(tag_len.max(1));
    }
    let mut out = Vec::new();
    for (idx, (start, tag)) in positions.iter().enumerate() {
        let end = positions
            .get(idx + 1)
            .map(|(next_start, _)| *next_start)
            .unwrap_or(html.len())
            .min(start.saturating_add(16_384));
        let section_slice = html.get(*start..end).unwrap_or("");
        let section_text = release_and_smoke::strip_html_tags_compact(section_slice);
        out.push((tag.clone(), section_text));
    }
    out
}

fn parse_mistralrs_expanded_assets_html(tag: &str, html: &str, body: &str) -> Value {
    let prefix = format!("/EricLBuehler/mistral.rs/releases/download/{tag}/");
    let mut assets: Vec<Value> = Vec::new();
    let mut seen_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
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
        if clean_name.is_empty() || !seen_names.insert(clean_name.clone()) {
            continue;
        }
        let next_asset_offset = html[cursor..]
            .find(&prefix)
            .unwrap_or_else(|| html.len().saturating_sub(cursor))
            .min(4_096);
        let window = &html[cursor..cursor + next_asset_offset];
        let digest = release_and_smoke::extract_sha256_digest_from_html_window(window);
        let mut obj = serde_json::Map::new();
        obj.insert("name".to_string(), Value::String(clean_name));
        obj.insert(
            "browser_download_url".to_string(),
            Value::String(format!("https://github.com{href}")),
        );
        obj.insert("size".to_string(), Value::Number(0u64.into()));
        if let Some(d) = digest {
            obj.insert("digest".to_string(), Value::String(d));
        }
        assets.push(Value::Object(obj));
    }
    serde_json::json!({
        "tag_name": tag,
        "name": tag,
        "body": body,
        "draft": false,
        "published_at": "",
        "assets": assets,
        "source": "github_html_fallback"
    })
}

fn fetch_mistralrs_releases_html_fallback() -> Result<Value, String> {
    let releases_html = release_and_smoke::fetch_github_html(MISTRALRS_RELEASES_HTML_URL)?;
    let sections = parse_mistralrs_releases_html_sections(&releases_html);
    if sections.is_empty() {
        return Err(
            "GitHub HTML fallback found no release tags on EricLBuehler/mistral.rs/releases."
                .to_string(),
        );
    }
    let mut releases: Vec<Value> = Vec::new();
    for (tag, body) in sections.into_iter().take(6) {
        let assets_url = format!("{MISTRALRS_EXPANDED_ASSETS_HTML_PREFIX}/{tag}");
        let Ok(assets_html) = release_and_smoke::fetch_github_html(&assets_url) else {
            continue;
        };
        let release_obj = parse_mistralrs_expanded_assets_html(&tag, &assets_html, &body);
        let has_assets = release_obj
            .get("assets")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        if has_assets {
            releases.push(release_obj);
            if releases.len() >= 3 {
                break;
            }
        }
    }
    if releases.is_empty() {
        return Err(
            "GitHub HTML fallback found no mistral.rs release with downloadable binary assets."
                .to_string(),
        );
    }
    Ok(Value::Array(releases))
}

/// Fetches recent `EricLBuehler/mistral.rs` GitHub Releases dynamically (zero hardcoded versions),
/// caching responses for 5 minutes and falling back to zero-API-limit GitHub Releases HTML parsing
/// whenever unauthenticated GitHub REST API requests hit HTTP 403/429 rate limits.
pub fn fetch_mistralrs_releases_json() -> Result<Value, String> {
    const CACHE_KEY: &str = "mistralrs_releases_feed";
    if let Some(cached) = release_and_smoke::get_cached_releases_json(CACHE_KEY) {
        return Ok(cached);
    }
    let val = match release_and_smoke::fetch_github_api_json(MISTRALRS_RELEASES_API_URL) {
        Ok(v) => v,
        Err(release_and_smoke::GithubApiError::RateLimited(_)) => {
            fetch_mistralrs_releases_html_fallback()?
        }
        Err(e) => return Err(e.into_message()),
    };
    release_and_smoke::put_cached_releases_json(CACHE_KEY, &val);
    Ok(val)
}

/// Selects the matching `mistralrs-server` archive from `EricLBuehler/mistral.rs` GitHub Releases
/// JSON for any OS (`windows`, `linux`, `macos`), CPU arch, and GPU backend while enforcing
/// clean-room provenance verification.
pub fn select_mistralrs_release_assets(
    releases_json: &Value,
    requested_tag: Option<&str>,
    os_family: &str,
    arch: &str,
    backend: &str,
) -> Result<EngineReleasePlan, String> {
    let releases = releases_json
        .as_array()
        .ok_or_else(|| "mistral.rs GitHub releases payload is not a JSON array".to_string())?;

    let chosen = if let Some(req_tag) = requested_tag
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("latest"))
    {
        releases
            .iter()
            .find(|r| {
                r.get("tag_name")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.eq_ignore_ascii_case(req_tag))
            })
            .ok_or_else(|| format!("Requested mistral.rs release tag '{req_tag}' not found."))?
    } else {
        releases
            .iter()
            .find(|r| {
                let is_draft = r.get("draft").and_then(Value::as_bool).unwrap_or(false);
                let has_assets = r
                    .get("assets")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty());
                !is_draft && has_assets && !release_and_smoke::restricted_release_credit(r)
            })
            .ok_or_else(|| {
                "No clean published binary release found in EricLBuehler/mistral.rs feed.".to_string()
            })?
    };

    let tag_name = chosen
        .get("tag_name")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    if release_and_smoke::restricted_release_credit(chosen) {
        return Err(format!(
            "ENGINE_PROVENANCE_DENIED: mistral.rs {tag_name} discloses a restricted contributor."
        ));
    }
    let published_at = chosen
        .get("published_at")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let raw_assets = chosen
        .get("assets")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("mistral.rs release '{tag_name}' has no binary assets."))?;

    let os_l = match os_family.trim().to_ascii_lowercase().as_str() {
        "darwin" | "osx" => "macos".to_string(),
        other => other.to_string(),
    };
    let arch_l = match arch.trim().to_ascii_lowercase().as_str() {
        "aarch64" | "arm64" => "aarch64",
        _ => "x86_64",
    };
    let bk_l = backend.trim().to_ascii_lowercase();
    let wants_cuda = bk_l.contains("cuda");
    let wants_metal = os_l == "macos" || bk_l.contains("metal");

    // Score each binary archive dynamically by OS, arch, and accelerator tokens.
    let mut best: Option<(i32, &Value)> = None;
    for asset in raw_assets {
        let nm = asset
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if !(nm.ends_with(".zip") || nm.ends_with(".tar.gz") || nm.ends_with(".tgz")) {
            continue;
        }
        let os_match = match os_l.as_str() {
            "windows" => nm.contains("windows") || nm.contains("win") || nm.contains("msvc"),
            "macos" => nm.contains("darwin") || nm.contains("macos") || nm.contains("apple"),
            "linux" => nm.contains("linux") || nm.contains("ubuntu") || nm.contains("gnu"),
            _ => false,
        };
        if !os_match {
            continue;
        }
        let arch_match = if arch_l == "aarch64" {
            nm.contains("aarch64") || nm.contains("arm64")
        } else {
            nm.contains("x86_64") || nm.contains("x64") || nm.contains("amd64")
        };
        if !arch_match {
            continue;
        }
        let mut score = 10i32;
        if nm.contains("server") || nm.contains("mistralrs") {
            score += 5;
        }
        if (wants_cuda && nm.contains("cuda"))
            || (wants_metal && (nm.contains("metal") || os_l == "macos"))
        {
            score += 20;
        } else if !wants_cuda && !nm.contains("cuda") {
            score += 10;
        }
        if best.is_none_or(|(bs, _)| score > bs) {
            best = Some((score, asset));
        }
    }

    let (_, picked) = best.ok_or_else(|| {
        format!(
            "No matching mistral.rs binary archive in {tag_name} for os={os_l}, arch={arch_l}, backend={bk_l}. Install via `cargo install --locked mistralrs-server` or set RUSTMESH_MISTRALRS_BIN."
        )
    })?;
    let primary = release_and_smoke::parse_github_asset(picked, "engine_primary")?;

    Ok(EngineReleasePlan {
        repo: "EricLBuehler/mistral.rs".to_string(),
        tag_name,
        build_number: 0,
        published_at,
        os_family: os_l,
        arch: arch_l.to_string(),
        backend: if wants_cuda {
            "mistralrs_cuda".to_string()
        } else if wants_metal {
            "mistralrs_metal".to_string()
        } else {
            "mistralrs_cpu".to_string()
        },
        assets: vec![primary],
    })
}

/// Executes a dry-run check or SHA-256 verified download + safe extraction of `mistralrs-server`.
pub fn execute_atomic_mistralrs_upgrade(
    opts: &EngineUpgradeOptions,
) -> Result<EngineUpgradeReport, String> {
    let releases = fetch_mistralrs_releases_json()?;
    let plan = select_mistralrs_release_assets(
        &releases,
        opts.requested_tag.as_deref(),
        &opts.os_family,
        &opts.arch,
        &opts.backend,
    )?;

    if opts.dry_run {
        return Ok(EngineUpgradeReport {
            ok: true,
            mode: "dry_run".to_string(),
            previous_build: None,
            target_tag: plan.tag_name.clone(),
            target_build: 0,
            target_dir: opts.target_dir.display().to_string(),
            staged_dir: None,
            backup_dir: None,
            downloads_dir: None,
            downloaded_archives: plan.assets.iter().map(|a| a.name.clone()).collect(),
            verified_sha256s: plan
                .assets
                .iter()
                .filter_map(|a| a.expected_sha256.clone())
                .collect(),
            smoke_test_version: None,
            rpc_server_present: false,
            rolled_back: false,
            message: format!(
                "Dry run: selected mistral.rs {} ({}) -> {}",
                plan.tag_name,
                plan.assets[0].name,
                opts.target_dir.display()
            ),
        });
    }

    let staging_root =
        atomic_upgrade::staging_dir_for_tag_and_backend(&opts.target_dir, &plan.tag_name, "mistralrs")?;
    let downloads_dir = staging_root.join("downloads");
    let extracted_dir = staging_root.join("extracted");
    std::fs::create_dir_all(&downloads_dir)
        .map_err(|e| format!("Failed creating mistral.rs downloads dir: {e}"))?;
    if extracted_dir.exists() {
        let _ = std::fs::remove_dir_all(&extracted_dir);
    }
    std::fs::create_dir_all(&extracted_dir)
        .map_err(|e| format!("Failed creating mistral.rs extracted dir: {e}"))?;

    let asset = &plan.assets[0];
    let archive_path = downloads_dir.join(&asset.name);
    let mut dl = Command::new("curl");
    dl.args([
        "-sSL",
        "--fail",
        "--connect-timeout",
        "15",
        "--max-time",
        "600",
        "-o",
        &archive_path.display().to_string(),
        &asset.download_url,
    ]);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        dl.creation_flags(0x0800_0000);
    }
    let dl_out = dl
        .output()
        .map_err(|e| format!("Failed downloading mistral.rs archive '{}': {e}", asset.name))?;
    if !dl_out.status.success() {
        return Err(format!(
            "Failed downloading mistral.rs archive '{}': {}",
            asset.name,
            String::from_utf8_lossy(&dl_out.stderr).trim()
        ));
    }

    let actual_sha = compute_file_sha256_hex(&archive_path)?;
    if let Some(ref exp) = asset.expected_sha256 {
        if !actual_sha.eq_ignore_ascii_case(exp) {
            let _ = std::fs::remove_file(&archive_path);
            return Err(format!(
                "SHA-256 mismatch for mistral.rs archive '{}': expected {exp}, got {actual_sha}",
                asset.name
            ));
        }
    }

    archive_safety::extract_archive_native(&archive_path, &extracted_dir)?;

    let bin_name = if opts.os_family.eq_ignore_ascii_case("windows") {
        "mistralrs-server.exe"
    } else {
        "mistralrs-server"
    };
    let mut found_bin: Option<PathBuf> = None;
    let mut stack = vec![extracted_dir.clone()];
    while let Some(dir) = stack.pop() {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(bin_name))
                {
                    found_bin = Some(p);
                    break;
                }
            }
        }
        if found_bin.is_some() {
            break;
        }
    }
    let staged_bin = found_bin.ok_or_else(|| {
        format!(
            "Extracted mistral.rs archive '{}' did not contain '{bin_name}'.",
            asset.name
        )
    })?;

    if opts.stage_only {
        return Ok(EngineUpgradeReport {
            ok: true,
            mode: "staged_only".to_string(),
            previous_build: None,
            target_tag: plan.tag_name.clone(),
            target_build: 0,
            target_dir: opts.target_dir.display().to_string(),
            staged_dir: Some(extracted_dir.display().to_string()),
            backup_dir: None,
            downloads_dir: Some(downloads_dir.display().to_string()),
            downloaded_archives: vec![asset.name.clone()],
            verified_sha256s: vec![format!("{}={actual_sha}", asset.name)],
            smoke_test_version: None,
            rpc_server_present: false,
            rolled_back: false,
            message: format!(
                "Staged mistral.rs {} at '{}'.",
                plan.tag_name,
                staged_bin.display()
            ),
        });
    }

    std::fs::create_dir_all(&opts.target_dir)
        .map_err(|e| format!("Failed creating target_dir '{}': {e}", opts.target_dir.display()))?;
    let dest_bin = opts.target_dir.join(bin_name);
    let tmp_dest = opts
        .target_dir
        .join(format!("{bin_name}.new.{}", std::process::id()));
    std::fs::copy(&staged_bin, &tmp_dest)
        .map_err(|e| format!("Failed copying staged mistralrs-server: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(&tmp_dest, std::fs::Permissions::from_mode(0o755));
    }
    if dest_bin.exists() {
        let _ = std::fs::remove_file(&dest_bin);
    }
    std::fs::rename(&tmp_dest, &dest_bin)
        .map_err(|e| format!("Failed activating mistralrs-server binary: {e}"))?;

    let smoke_ver = Command::new(&dest_bin)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    Ok(EngineUpgradeReport {
        ok: true,
        mode: "upgraded".to_string(),
        previous_build: None,
        target_tag: plan.tag_name.clone(),
        target_build: 0,
        target_dir: opts.target_dir.display().to_string(),
        staged_dir: Some(extracted_dir.display().to_string()),
        backup_dir: None,
        downloads_dir: Some(downloads_dir.display().to_string()),
        downloaded_archives: vec![asset.name.clone()],
        verified_sha256s: vec![format!("{}={actual_sha}", asset.name)],
        smoke_test_version: smoke_ver,
        rpc_server_present: false,
        rolled_back: false,
        message: format!(
            "Installed pure-Rust mistral.rs {} to '{}'.",
            plan.tag_name,
            dest_bin.display()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_macos_rdma_interfaces_detects_active_tb5_links_only() {
        let sample = "\
en0: flags=8863<UP,BROADCAST,SMART,RUNNING>
\tstatus: active
rdma_en4: flags=8863<UP,BROADCAST,RUNNING>
\tinet 169.254.10.1 netmask 0xffff0000
\tstatus: active
rdma_en5: flags=8822<BROADCAST,SMART>
\tstatus: inactive
rdma_en6: flags=8863<UP,BROADCAST,RUNNING>
\tstatus: active
";
        let found = parse_macos_rdma_interfaces(sample);
        assert_eq!(found, vec!["rdma_en4".to_string(), "rdma_en6".to_string()]);
    }

    #[test]
    fn generate_mlx_jaccl_hostfile_writes_valid_topology_json() {
        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_mlx_hostfile_{}.json",
            std::process::id()
        ));
        let manifest = generate_mlx_jaccl_hostfile(
            &[
                ("mac-node-0.local".into(), vec!["169.254.10.1".into()]),
                ("mac-node-1.local".into(), vec!["169.254.10.2".into()]),
            ],
            &tmp,
        )
        .expect("hostfile must generate");
        assert_eq!(manifest.as_array().unwrap().len(), 2);
        assert_eq!(manifest[0]["ssh"], "mac-node-0.local");
        assert_eq!(manifest[1]["ips"][0], "169.254.10.2");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn select_mistralrs_release_assets_matches_cross_os_and_gpu_backends() {
        let feed = json!([
            {
                "tag_name": "v0.7.0",
                "draft": false,
                "published_at": "2026-12-20T00:00:00Z",
                "body": "Clean pure-Rust release.",
                "assets": [
                    {
                        "name": "mistralrs-server-v0.7.0-x86_64-pc-windows-msvc-cuda.zip",
                        "browser_download_url": "https://example.invalid/win-cuda.zip",
                        "size": 85_000_000,
                        "digest": format!("sha256:{}", "a".repeat(64))
                    },
                    {
                        "name": "mistralrs-server-v0.7.0-x86_64-unknown-linux-gnu-cuda.tar.gz",
                        "browser_download_url": "https://example.invalid/lin-cuda.tar.gz",
                        "size": 90_000_000
                    },
                    {
                        "name": "mistralrs-server-v0.7.0-aarch64-apple-darwin-metal.tar.gz",
                        "browser_download_url": "https://example.invalid/mac-metal.tar.gz",
                        "size": 45_000_000
                    }
                ]
            }
        ]);

        let win = select_mistralrs_release_assets(&feed, None, "windows", "x86_64", "cuda12")
            .expect("win cuda must match");
        assert_eq!(
            win.assets[0].name,
            "mistralrs-server-v0.7.0-x86_64-pc-windows-msvc-cuda.zip"
        );
        let mac = select_mistralrs_release_assets(&feed, None, "macos", "aarch64", "metal")
            .expect("mac metal must match");
        assert_eq!(
            mac.assets[0].name,
            "mistralrs-server-v0.7.0-aarch64-apple-darwin-metal.tar.gz"
        );
    }

    #[test]
    fn parse_mistralrs_html_fallback_extracts_tags_and_sha256_assets() {
        let rel_html = r#"<a href="/EricLBuehler/mistral.rs/releases/tag/v0.9.5">v0.9.5</a><p>Clean Rust build.</p>"#;
        let sections = parse_mistralrs_releases_html_sections(rel_html);
        assert_eq!(sections.len(), 1);
        assert_eq!(sections[0].0, "v0.9.5");

        let digest = "b".repeat(64);
        let assets_html = format!(
            r#"<a href="/EricLBuehler/mistral.rs/releases/download/v0.9.5/mistralrs-metal-aarch64-apple-darwin.tar.gz">mac</a><span>sha256:{digest}</span>"#
        );
        let obj = parse_mistralrs_expanded_assets_html("v0.9.5", &assets_html, &sections[0].1);
        let feed = Value::Array(vec![obj]);
        let plan = select_mistralrs_release_assets(&feed, None, "macos", "aarch64", "metal")
            .expect("html fallback asset must resolve");
        assert_eq!(plan.tag_name, "v0.9.5");
        assert_eq!(plan.assets[0].expected_sha256.as_deref(), Some(digest.as_str()));
    }
}
