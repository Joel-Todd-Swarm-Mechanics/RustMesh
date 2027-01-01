//! Upstream inference engine & driver ecosystem watchlist and delta watermark tracker.

use rustmesh_net::now_epoch_s;
use serde_json::json;

use crate::probe::run_windowless_capture;

pub(crate) struct UpstreamWatchTarget {
    pub(crate) repo: &'static str,
    pub(crate) category: &'static str,
    pub(crate) reason: &'static str,
}

pub(crate) const UPSTREAM_WATCHLIST: &[UpstreamWatchTarget] = &[
    UpstreamWatchTarget {
        repo: "ggml-org/llama.cpp",
        category: "inference_engine",
        reason: "Core llama-server, rpc-server, FlashAttention, CUDA/ROCm/Metal/Vulkan kernels",
    },
    UpstreamWatchTarget {
        repo: "ikawrakow/ik_llama.cpp",
        category: "inference_engine",
        reason: "DP4A repacked quants, Split-Mode Graph multi-GPU TP, MoE CPU offload",
    },
    UpstreamWatchTarget {
        repo: "magnitudedev/magnitude",
        category: "inference_engine_3tier",
        reason: "Apache-2.0 3-tier GPU+RAM+NVMe SSD MoE streaming, predictive expert prefetch, per-chip autotuning, and flexing KV",
    },
    UpstreamWatchTarget {
        repo: "FlashML-org/FreeToken",
        category: "inference_engine_3tier",
        reason: "Apache-2.0 edge-native MoE serving with closed-form q* CPU+PCIe+GPU co-execution, elastic KV/expert VRAM, and .ftw/.gguf support (arXiv:2608.16157)",
    },
    UpstreamWatchTarget {
        repo: "nvdriver/nvdriver",
        category: "gpu_driver_linux",
        reason: "MIT Rust Linux NVIDIA driver (Tensor unlock, V100/P100/GA100 HBM, GDDR5X, CMP, BAR1 P2P)",
    },
    UpstreamWatchTarget {
        repo: "nvdriver/nvdriver-windows",
        category: "gpu_driver_windows_alpha",
        reason: "Alpha WDDM 3.3 Rust NVIDIA driver watchlist (RTX 5090 bring-up)",
    },
    UpstreamWatchTarget {
        repo: "intel/compute-runtime",
        category: "gpu_driver_intel",
        reason: "Intel Arc Pro B70/B65/B60 Level-Zero & OpenCL compute runtime for multi-GPU SYCL nodes",
    },
    UpstreamWatchTarget {
        repo: "EricLBuehler/mistral.rs",
        category: "rust_inference",
        reason: "Pure-Rust ISQ, PagedAttention, Metal/CUDA native inference",
    },
    UpstreamWatchTarget {
        repo: "ml-explore/mlx",
        category: "apple_silicon",
        reason: "Apple Silicon UMA + Thunderbolt 5 RDMA JACCL collective communication",
    },
    UpstreamWatchTarget {
        repo: "vllm-project/vllm",
        category: "inference_engine",
        reason: "ROCm AITER, FP8/NVFP4 serving, continuous batching, speculative decoding",
    },
    UpstreamWatchTarget {
        repo: "sgl-project/sglang",
        category: "inference_engine",
        reason: "RadixAttention prefix caching and disaggregated prefill/decode",
    },
    UpstreamWatchTarget {
        repo: "flashinfer-ai/flashinfer",
        category: "gpu_kernels",
        reason: "SM120 Blackwell NVFP4 / FP8 attention and grouped MoE kernels",
    },
    UpstreamWatchTarget {
        repo: "Niko1221/Strata",
        category: "inference_patterns",
        reason: "Parallel hot-expert MoE overlap, DFlash2/MTP drafting, thinking-model guards",
    },
    UpstreamWatchTarget {
        repo: "Betelgeuse-AI/Betelgeuse",
        category: "inference_patterns",
        reason: "Host-backed NVFP4 BasinKV 512K context and bounded MoE expert caching",
    },
    UpstreamWatchTarget {
        repo: "V3sr/chonk.cpp",
        category: "inference_patterns",
        reason: "MIT CUDA MoE ClassLRU cache overlap, borrowed prefill scratch, MTP-2 GDP3 rollback, and --moe-cache-fit benchmarks",
    },
    UpstreamWatchTarget {
        repo: "joshuaswarren/neuralsplice",
        category: "inference_patterns",
        reason: "Apache-2.0 cross-engine speculative parity gating, negative-drafter auto-disable laws, and OECP-1 KV translation research",
    },
    UpstreamWatchTarget {
        repo: "cglab-public/warpgrid",
        category: "inference_engine",
        reason: "Apache-2.0 standalone C++20/CUDA/ROCm/Metal engine with EXL3 mixed-bit MoE, adaptive speculative decoding, and NVMe radix prefix cache",
    },
    UpstreamWatchTarget {
        repo: "ashhart/HKV",
        category: "inference_patterns",
        reason: "MIT HorizonKV O(1)-VRAM attention via IEEE-754-sound DC-Box/QBox envelopes, Direct-IO NVMe L4 int8 paging, and sub-second 1M cold-resume sessions",
    },
    UpstreamWatchTarget {
        repo: "alesha-pro/Tundra",
        category: "inference_engine",
        reason: "MIT Ampere-first sm_86/sm_80 CUDA inference engine (W4A8 MoE prefill, adaptive DFlash2/MTP drafting, 3-tier offload)",
    },
];

pub(crate) fn is_apache2_compatible_spdx(spdx: &str) -> bool {
    let trimmed = spdx.trim();
    matches!(
        trimmed,
        "MIT"
            | "Apache-2.0"
            | "BSD-2-Clause"
            | "BSD-3-Clause"
            | "ISC"
            | "Zlib"
            | "0BSD"
            | "CC0-1.0"
            | "Unlicense"
            | "MIT OR Apache-2.0"
            | "Apache-2.0 OR MIT"
    )
}

pub(crate) fn parse_github_repo_snapshot(raw_json: &str) -> Option<(u64, String, String, String)> {
    let v: serde_json::Value = serde_json::from_str(raw_json).ok()?;
    let stars = v.get("stargazers_count")?.as_u64()?;
    let pushed_at = v
        .get("pushed_at")
        .and_then(|x| x.as_str())
        .unwrap_or("unknown")
        .to_string();
    let default_branch = v
        .get("default_branch")
        .and_then(|x| x.as_str())
        .unwrap_or("unknown")
        .to_string();
    let spdx = v
        .pointer("/license/spdx_id")
        .and_then(|x| x.as_str())
        .unwrap_or("NONE");
    let license = if matches!(spdx, "NOASSERTION" | "OTHER") {
        let detail = v
            .pointer("/license/name")
            .and_then(|x| x.as_str())
            .or_else(|| v.pointer("/license/key").and_then(|x| x.as_str()))
            .unwrap_or("custom");
        if detail.eq_ignore_ascii_case("other") {
            "NOASSERTION".to_string()
        } else {
            format!("{spdx} ({detail})")
        }
    } else {
        spdx.to_string()
    };
    Some((stars, pushed_at, default_branch, license))
}

fn upstream_license_status(reachable: bool, license: &str) -> &'static str {
    if !reachable {
        return "unavailable";
    }
    if is_apache2_compatible_spdx(license) {
        return "compatible";
    }
    let value = license.trim().to_ascii_uppercase();
    if !value.contains("MITNC")
        && !value.contains("NO CLAUDE")
        && (matches!(
            value.as_str(),
            "" | "NONE" | "OTHER" | "UNKNOWN" | "NOASSERTION"
        ) || value.starts_with("NOASSERTION (")
            || value.starts_with("OTHER ("))
    {
        "unresolved"
    } else {
        "not_admitted"
    }
}

fn github_response(raw: &str) -> Option<(u16, &str)> {
    let (body, status) = raw.rsplit_once('\n')?;
    let status = status.trim().parse::<u16>().ok()?;
    (100..600).contains(&status).then_some((status, body))
}

// Outer None means the request failed. Inner None is a confirmed absence of a release.
fn github_release_snapshot(raw: &str) -> Option<Option<String>> {
    let (status, body) = github_response(raw)?;
    if status == 404 {
        let trimmed = body.trim();
        if trimmed.is_empty() {
            return Some(None);
        }
        let value: serde_json::Value = serde_json::from_str(trimmed).ok()?;
        let is_not_found = value
            .get("message")
            .and_then(|m| m.as_str())
            .is_some_and(|m| m.eq_ignore_ascii_case("not found"));
        return is_not_found.then_some(None);
    }
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    match status {
        200 => value
            .get("tag_name")
            .and_then(|t| t.as_str())
            .filter(|tag| !tag.trim().is_empty())
            .map(|tag| Some(tag.to_owned())),
        _ => None,
    }
}

/// Parses `curl -sSI https://github.com/<owner>/<repo>/releases/latest` HTTP redirect headers
/// as a zero-API-quota fallback when GitHub REST API is rate-limited (HTTP 403/429).
/// - Redirect to `.../<repo>/releases/tag/<tag>` -> `Some(Some(<tag>))`
/// - Redirect to `.../<repo>/releases` (no `/tag/`) -> `Some(None)` (confirmed zero releases)
/// - Any non-redirect / error -> `None`
pub(crate) fn parse_github_latest_release_redirect(
    raw_headers: &str,
    repo: &str,
) -> Option<Option<String>> {
    let repo_low = repo.trim().to_ascii_lowercase();
    if repo_low.is_empty() {
        return None;
    }
    let tag_marker = format!("/{repo_low}/releases/tag/");
    let empty_marker = format!("/{repo_low}/releases");
    for line in raw_headers.lines() {
        let trimmed = line.trim();
        let Some((hdr, val)) = trimmed.split_once(':') else {
            continue;
        };
        if !hdr.trim().eq_ignore_ascii_case("location") {
            continue;
        }
        let loc = val.trim();
        let loc_low = loc.to_ascii_lowercase();
        if let Some(pos) = loc_low.find(&tag_marker) {
            let tag_part = &loc[pos + tag_marker.len()..];
            let tag = tag_part
                .split(['?', '#', '/'])
                .next()
                .unwrap_or("")
                .trim();
            if !tag.is_empty() {
                return Some(Some(tag.to_string()));
            }
        }
        let clean_loc_low = loc_low
            .split(['?', '#'])
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        if clean_loc_low.ends_with(&empty_marker) {
            return Some(None);
        }
    }
    None
}

fn fetch_github_latest_release_via_html_redirect(repo: &str) -> Option<Option<String>> {
    let url = format!("https://github.com/{repo}/releases/latest");
    let headers = run_windowless_capture(
        "curl",
        &[
            "-sS",
            "-I",
            "--max-time",
            "8",
            "-H",
            "User-Agent: RustMesh-Upstream-Check",
            &url,
        ],
    )?;
    parse_github_latest_release_redirect(&headers, repo)
}

fn checked_upstream_entry(
    license_status: &str,
    release: &Option<Option<String>>,
    pushed_at: &str,
    checked_epoch_s: u64,
) -> Option<UpstreamSeenEntry> {
    if license_status != "compatible" || pushed_at == "unknown" {
        return None;
    }
    Some(UpstreamSeenEntry {
        latest_release: release.as_ref()?.clone(),
        pushed_at: pushed_at.to_owned(),
        checked_epoch_s,
    })
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub(crate) struct UpstreamSeenEntry {
    pub latest_release: Option<String>,
    pub pushed_at: String,
    pub checked_epoch_s: u64,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct UpstreamWatermarkFile {
    #[serde(default)]
    pub updated_epoch_s: u64,
    #[serde(default)]
    pub repos: std::collections::BTreeMap<String, UpstreamSeenEntry>,
}

fn default_upstream_seen_path() -> std::path::PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return std::path::PathBuf::from(local)
                    .join("RustMesh")
                    .join("upstream-seen.json");
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(state) = std::env::var("XDG_STATE_HOME") {
            if !state.trim().is_empty() {
                return std::path::PathBuf::from(state)
                    .join("rustmesh")
                    .join("upstream-seen.json");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return std::path::PathBuf::from(home)
                    .join(".local")
                    .join("state")
                    .join("rustmesh")
                    .join("upstream-seen.json");
            }
        }
    }
    std::env::temp_dir().join("rustmesh-upstream-seen.json")
}

pub(crate) fn upstream_repo_tier(repo: &str, category: &str) -> &'static str {
    if repo == "ggml-org/llama.cpp" {
        "tier1_runtime_binaries"
    } else if category.starts_with("gpu_driver")
        || category == "inference_patterns"
        || category == "inference_engine_3tier"
        || category == "apple_silicon"
    {
        "tier2_drivers_and_patterns"
    } else {
        "tier3_ecosystem_engines"
    }
}

pub(crate) fn classify_upstream_delta(
    prev: Option<&UpstreamSeenEntry>,
    reachable: bool,
    latest_release: Option<&str>,
    pushed_at: &str,
) -> &'static str {
    if !reachable {
        return "unreachable";
    }
    let Some(p) = prev else {
        return "first_seen";
    };
    if latest_release.is_some() && p.latest_release.as_deref() != latest_release {
        return "new_release";
    }
    if p.pushed_at != pushed_at {
        return "new_commits";
    }
    "unchanged"
}

pub(crate) fn load_upstream_watermark(path: &std::path::Path) -> UpstreamWatermarkFile {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<UpstreamWatermarkFile>(&s).ok())
        .unwrap_or_default()
}

pub(crate) fn save_upstream_watermark_atomic(
    path: &std::path::Path,
    wm: &UpstreamWatermarkFile,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    std::fs::write(&tmp, serde_json::to_string_pretty(wm)?)?;
    // Rename replaces the destination. Keep the previous file if replacement fails.
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub(crate) fn run_upstream_ecosystem_check(
    as_json: bool,
    changes_only: bool,
    save_state: bool,
    state_file_override: Option<std::path::PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let token = ["GITHUB_TOKEN", "GH_TOKEN"].into_iter().find_map(|key| {
        std::env::var(key)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.chars().any(|c| matches!(c, '\r' | '\n' | '\0')))
    });
    let state_path = state_file_override.unwrap_or_else(default_upstream_seen_path);
    let prev_wm = load_upstream_watermark(&state_path);
    let mut next_wm = prev_wm.clone();
    let checked_at = now_epoch_s();

    let mut rows = Vec::with_capacity(UPSTREAM_WATCHLIST.len());
    let mut changed_count = 0usize;
    let mut license_quarantine_count = 0usize;
    let mut license_unresolved_count = 0usize;
    let mut license_not_admitted_count = 0usize;
    let mut unreachable_count = 0usize;
    let mut release_unavailable_count = 0usize;
    let mut metadata_incomplete_count = 0usize;
    let mut tier1_changes = 0usize;
    let mut tier2_changes = 0usize;
    let mut tier3_changes = 0usize;

    for item in UPSTREAM_WATCHLIST {
        let repo_url = format!("https://api.github.com/repos/{}", item.repo);
        let rel_url = format!("https://api.github.com/repos/{}/releases/latest", item.repo);
        let auth_hdr = token.as_ref().map(|t| format!("Authorization: Bearer {t}"));

        let fetch = |url: &str| -> Option<String> {
            let Some(ref h) = auth_hdr else {
                return run_windowless_capture(
                    "curl",
                    &[
                        "-sSL",
                        "--write-out",
                        "\n%{http_code}",
                        "--max-time",
                        "8",
                        "-H",
                        "User-Agent: RustMesh-Upstream-Check",
                        "-H",
                        "Accept: application/vnd.github+json",
                        url,
                    ],
                );
            };
            // Pass GITHUB_TOKEN via `curl --config -` stdin so it is NEVER visible in process argv (`ps aux`).
            use std::io::Write;
            use std::process::{Command, Stdio};
            let mut cmd = Command::new("curl");
            cmd.args([
                "-sSL",
                "--write-out",
                "\n%{http_code}",
                "--max-time",
                "8",
                "-H",
                "User-Agent: RustMesh-Upstream-Check",
                "-H",
                "Accept: application/vnd.github+json",
                "--config",
                "-",
                url,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000);
            }
            let mut child = cmd.spawn().ok()?;
            if let Some(mut sin) = child.stdin.take() {
                let escaped = h.replace('\\', "\\\\").replace('"', "\\\"");
                let _ = writeln!(sin, "header = \"{escaped}\"");
            }
            let out = child.wait_with_output().ok()?;
            if out.status.success() {
                Some(String::from_utf8_lossy(&out.stdout).to_string())
            } else {
                None
            }
        };

        let repo_meta = fetch(&repo_url).and_then(|raw| {
            let (status, body) = github_response(&raw)?;
            if status != 200 {
                return None;
            }
            parse_github_repo_snapshot(body)
        });
        let release_snapshot = fetch(&rel_url)
            .and_then(|raw| github_release_snapshot(&raw))
            .or_else(|| {
                if repo_meta.is_some() {
                    fetch_github_latest_release_via_html_redirect(item.repo)
                } else {
                    None
                }
            });
        let latest_release = release_snapshot.as_ref().and_then(|r| r.as_ref());

        let (reachable, stars, pushed_at, default_branch, license) = match repo_meta {
            Some((s, p, b, l)) => (true, Some(s), p, b, l),
            None => (
                false,
                None,
                "unreachable_or_rate_limited".into(),
                "unknown".into(),
                "unknown".into(),
            ),
        };
        let metadata_complete = reachable && pushed_at != "unknown" && default_branch != "unknown";
        metadata_incomplete_count += usize::from(reachable && !metadata_complete);

        let license_status = upstream_license_status(reachable, &license);
        let license_compatible = license_status == "compatible";
        let license_quarantine = !license_compatible;
        license_quarantine_count += usize::from(license_quarantine);
        license_unresolved_count += usize::from(license_status == "unresolved");
        license_not_admitted_count += usize::from(license_status == "not_admitted");
        unreachable_count += usize::from(!reachable);
        release_unavailable_count += usize::from(release_snapshot.is_none());
        let quarantine_reason = match license_status {
            "unavailable" => Some("Repository metadata unavailable. Licence compatibility is unverified. Keep upstream imports quarantined and retain the previous watermark."),
            "unresolved" => Some("GitHub has not identified an admitted SPDX licence. Verify the licence file at the intended revision before importing code, kernels or configs. This metadata alone does not establish an incompatible licence."),
            "not_admitted" => Some("Upstream licence is outside RustMesh's admitted SPDX set. Quarantine code, kernels and configs from this revision."),
            _ => None,
        };

        let prev_entry = prev_wm.repos.get(item.repo);
        let delta_status = classify_upstream_delta(
            prev_entry,
            reachable,
            latest_release.map(String::as_str),
            &pushed_at,
        );
        let tier = upstream_repo_tier(item.repo, item.category);
        let is_change = matches!(delta_status, "new_release" | "new_commits" | "first_seen");
        if is_change {
            changed_count += 1;
            match tier {
                "tier1_runtime_binaries" => tier1_changes += 1,
                "tier2_drivers_and_patterns" => tier2_changes += 1,
                _ => tier3_changes += 1,
            }
        }
        if let Some(entry) =
            checked_upstream_entry(license_status, &release_snapshot, &pushed_at, checked_at)
                .filter(|_| metadata_complete)
        {
            next_wm.repos.insert(item.repo.to_owned(), entry);
        }

        rows.push(json!({
            "repo": item.repo,
            "category": item.category,
            "tier": tier,
            "reason": item.reason,
            "reachable": reachable,
            "metadata_complete": metadata_complete,
            "delta_status": delta_status,
            "changed": is_change,
            "stars": stars,
            "pushed_at": pushed_at,
            "previous_pushed_at": prev_entry.map(|p| p.pushed_at.as_str()),
            "default_branch": default_branch,
            "license": license,
            "license_status": license_status,
            "license_compatible": license_compatible,
            "license_quarantine": license_quarantine,
            "quarantine_reason": quarantine_reason,
            "latest_release": latest_release,
            "release_lookup_complete": release_snapshot.is_some(),
            "previous_release": prev_entry.and_then(|p| p.latest_release.as_deref()),
        }));
    }

    let state_changed = next_wm.repos != prev_wm.repos;
    let mut state_save_error = None;
    let state_saved = if save_state && state_changed {
        next_wm.updated_epoch_s = checked_at;
        match save_upstream_watermark_atomic(&state_path, &next_wm) {
            Ok(()) => true,
            Err(error) => {
                state_save_error = Some(error.to_string());
                false
            }
        }
    } else {
        false
    };
    let check_complete = unreachable_count == 0
        && release_unavailable_count == 0
        && license_unresolved_count == 0
        && metadata_incomplete_count == 0;
    let passed = check_complete && license_quarantine_count == 0 && state_save_error.is_none();

    let display_rows: Vec<&serde_json::Value> = if changes_only {
        rows.iter()
            .filter(|r| {
                r["changed"].as_bool().unwrap_or(false)
                    || r["license_quarantine"].as_bool().unwrap_or(false)
                    || r["release_lookup_complete"].as_bool() != Some(true)
                    || r["metadata_complete"].as_bool() != Some(true)
            })
            .collect()
    } else {
        rows.iter().collect()
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": passed,
                "check_complete": check_complete,
                "checked_epoch_s": checked_at,
                "watched_repos": rows.len(),
                "changed_count": changed_count,
                "license_quarantine_count": license_quarantine_count,
                "license_unresolved_count": license_unresolved_count,
                "license_not_admitted_count": license_not_admitted_count,
                "unreachable_count": unreachable_count,
                "release_unavailable_count": release_unavailable_count,
                "metadata_incomplete_count": metadata_incomplete_count,
                "changes_only": changes_only,
                "state_file": state_path.to_string_lossy(),
                "state_saved": state_saved,
                "state_save_error": state_save_error,
                "tier_summary": {
                    "tier1_runtime_binaries_changed": tier1_changes,
                    "tier2_drivers_and_patterns_changed": tier2_changes,
                    "tier3_ecosystem_engines_changed": tier3_changes,
                },
                "repositories": display_rows,
            }))?
        );
    } else {
        println!(
        "=== RustMesh Upstream Ecosystem Watchdog ({} projects, {} changed, {} quarantined) ===",
        rows.len(),
        changed_count,
        license_quarantine_count
    );
        println!("  Unresolved licences {license_unresolved_count}, licences outside policy {license_not_admitted_count}, unavailable repositories {unreachable_count}, unavailable release checks {release_unavailable_count}, incomplete metadata {metadata_incomplete_count}");
        if changes_only && display_rows.is_empty() {
            println!(
                "  All {} watched upstream repos are unchanged since last check.",
                rows.len()
            );
        } else {
            for r in &display_rows {
                let repo = r["repo"].as_str().unwrap_or("");
                let cat = r["category"].as_str().unwrap_or("");
                let delta = r["delta_status"].as_str().unwrap_or("unchanged");
                let ok = r["reachable"].as_bool().unwrap_or(false);
                if ok {
                    let stars = r["stars"].as_u64().unwrap_or(0);
                    let pushed = r["pushed_at"].as_str().unwrap_or("");
                    let lic = r["license"].as_str().unwrap_or("");
                    let release_known = r["release_lookup_complete"].as_bool() == Some(true);
                    let rel = r["latest_release"].as_str().unwrap_or(if release_known {
                        "no release"
                    } else {
                        "unavailable"
                    });
                    let quarantined = r["license_quarantine"].as_bool().unwrap_or(false);
                    let tag = if quarantined {
                        if r["license_status"] == "unresolved" {
                            "[LIC_UNKNOWN]"
                        } else {
                            "[LIC_ALERT]"
                        }
                    } else if !release_known {
                        "[REL_UNKNOWN]"
                    } else if r["metadata_complete"].as_bool() != Some(true) {
                        "[META_UNKNOWN]"
                    } else {
                        match delta {
                            "new_release" => "[NEW_REL]",
                            "new_commits" => "[UPDATED]",
                            "first_seen" => "[NEW]    ",
                            _ => "[OK]     ",
                        }
                    };
                    println!(
                    "  {tag} {repo:<28} ({cat:<24}) | {stars:>6} stars | {lic:<12} | rel: {rel:<16} | pushed: {pushed}"
                );
                    if quarantined {
                        println!(
                            "             QUARANTINE: {}",
                            r["quarantine_reason"]
                                .as_str()
                                .unwrap_or("Licence verification required.")
                        );
                    }
                } else {
                    println!(
                    "  [UNKNOWN] {repo:<28} ({cat:<24}) | metadata unavailable or rate-limited, imports quarantined"
                );
                }
            }
        }
        println!(
        "Watermark: {} (saved={}) | Tip: run `cargo audit` & `cargo outdated` monthly before release cuts.",
        state_path.display(),
        state_saved
    );
        if let Some(error) = &state_save_error {
            println!("Watermark write failed: {error}");
        }
    }
    if passed {
        Ok(())
    } else {
        Err(std::io::Error::other(format!(
            "Upstream check requires review: {license_quarantine_count} quarantined, {unreachable_count} unavailable repositories, {release_unavailable_count} unavailable release lookups, {metadata_incomplete_count} incomplete metadata snapshots, watermark_write_failed={}.",
            state_save_error.is_some()
        )).into())
    }
}

#[cfg(test)]
mod upstream_status_tests {
    use super::*;

    #[test]
    fn licence_metadata_distinguishes_missing_from_excluded_without_admission() {
        assert_eq!(upstream_license_status(true, "MIT"), "compatible");
        assert_eq!(upstream_license_status(false, "MIT"), "unavailable");
        for license in ["NOASSERTION", "NONE", "OTHER", "NOASSERTION (custom)"] {
            assert_eq!(upstream_license_status(true, license), "unresolved");
            assert!(!is_apache2_compatible_spdx(license));
        }
        for license in [
            "GPL-3.0-only",
            "LicenseRef-MITNC-1.0",
            "NOASSERTION (MITNC-1.0)",
        ] {
            assert_eq!(upstream_license_status(true, license), "not_admitted");
            assert!(!is_apache2_compatible_spdx(license));
        }
    }

    #[test]
    fn incomplete_or_quarantined_checks_do_not_replace_the_watermark() {
        let release = github_release_snapshot("{\"tag_name\":\"v1\"}\n200");
        assert_eq!(release, Some(Some("v1".to_owned())));
        let previous = checked_upstream_entry("compatible", &release, "previous", 1)
            .expect("complete previous snapshot");
        let mut retained = previous.clone();
        let unavailable = github_release_snapshot("{\"message\":\"API rate limit exceeded\"}\n403");
        assert!(unavailable.is_none());
        for (status, snapshot) in [
            ("compatible", &unavailable),
            ("unresolved", &release),
            ("not_admitted", &release),
            ("unavailable", &release),
        ] {
            if let Some(entry) = checked_upstream_entry(status, snapshot, "new", 2) {
                retained = entry;
            }
            assert_eq!(retained, previous);
        }
        let no_release = github_release_snapshot("{\"message\":\"Not Found\"}\n404");
        assert_eq!(no_release, Some(None));
        let entry = checked_upstream_entry("compatible", &no_release, "new", 3)
            .expect("confirmed absence of a latest release");
        assert!(entry.latest_release.is_none());
        assert_eq!(entry.pushed_at, "new");
        assert_eq!(entry.checked_epoch_s, 3);
        assert!(checked_upstream_entry("compatible", &release, "unknown", 4).is_none());
        assert!(github_release_snapshot("{\"tag_name\":\"\"}\n200").is_none());
        assert!(github_release_snapshot("not json\n200").is_none());
    }

    #[test]
    fn watermark_replacement_keeps_the_complete_saved_entry() {
        let path = std::env::temp_dir().join(format!(
            "rustmesh_upstream_replace_{}_{}.json",
            std::process::id(),
            now_epoch_s(),
        ));
        let mut watermark = UpstreamWatermarkFile::default();
        save_upstream_watermark_atomic(&path, &watermark).expect("initial watermark");
        watermark.updated_epoch_s = 1;
        save_upstream_watermark_atomic(&path, &watermark).expect("replace existing watermark");
        assert_eq!(load_upstream_watermark(&path).updated_epoch_s, 1);
        std::fs::remove_file(path).expect("remove test watermark");
    }

    #[test]
    fn warpgrid_is_watched_and_html_redirect_fallback_resolves_tags_and_zero_releases() {
        let wg = UPSTREAM_WATCHLIST
            .iter()
            .find(|t| t.repo == "cglab-public/warpgrid")
            .expect("cglab-public/warpgrid must be in UPSTREAM_WATCHLIST");
        assert_eq!(wg.category, "inference_engine");

        let hkv = UPSTREAM_WATCHLIST
            .iter()
            .find(|t| t.repo == "ashhart/HKV")
            .expect("ashhart/HKV must be in UPSTREAM_WATCHLIST");
        assert_eq!(hkv.category, "inference_patterns");

        let tundra = UPSTREAM_WATCHLIST
            .iter()
            .find(|t| t.repo == "alesha-pro/Tundra")
            .expect("alesha-pro/Tundra must be in UPSTREAM_WATCHLIST");
        assert_eq!(tundra.category, "inference_engine");

        let tag_headers = "HTTP/1.1 302 Found\r\nLocation: https://github.com/joshuaswarren/neuralsplice/releases/tag/v1.1.0\r\n";
        assert_eq!(
            parse_github_latest_release_redirect(tag_headers, "joshuaswarren/neuralsplice"),
            Some(Some("v1.1.0".to_string()))
        );

        let no_rel_headers = "HTTP/1.1 302 Found\r\nLocation: https://github.com/ikawrakow/ik_llama.cpp/releases\r\n";
        assert_eq!(
            parse_github_latest_release_redirect(no_rel_headers, "ikawrakow/ik_llama.cpp"),
            Some(None)
        );

        let error_headers = "HTTP/1.1 404 Not Found\r\nContent-Type: text/html\r\n";
        assert_eq!(
            parse_github_latest_release_redirect(error_headers, "joshuaswarren/neuralsplice"),
            None
        );
    }
}
