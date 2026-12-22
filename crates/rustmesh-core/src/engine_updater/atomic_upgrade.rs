//! Atomic staged engine upgrade, automatic rollback on CUDA driver mismatch, and QUIC peer archive matching.

use super::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StagedIntegrityManifest {
    tag_name: String,
    backend_slug: String,
    archive_sha256s: Vec<String>,
    file_sha256s: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    symlink_targets: std::collections::BTreeMap<String, String>,
}

/// Computes the backend-keyed staging root `<target_dir.parent()>/.engine-upgrade-staging/<tag>-<backend_slug>`
/// so `cpu`, `cuda12`, `cuda13`, and `vulkan` builds of the same release tag never collide.
pub fn staging_dir_for_tag_and_backend(
    target_dir: &Path,
    tag_name: &str,
    backend: &str,
) -> Result<PathBuf, String> {
    if !archive_safety::is_safe_single_filename(tag_name) {
        return Err(format!("Unsafe tag_name '{tag_name}' rejected."));
    }
    let backend_slug = archive_safety::sanitize_backend_staging_slug(backend);
    let stage_key = format!("{tag_name}-{backend_slug}");
    if !archive_safety::is_safe_single_filename(&stage_key) {
        return Err(format!("Unsafe staging directory key '{stage_key}' rejected."));
    }
    let parent_dir = target_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    Ok(parent_dir.join(".engine-upgrade-staging").join(stage_key))
}

pub(super) fn write_staged_integrity_manifest(
    staging_root: &Path,
    staged_bin_dir: &Path,
    tag_name: &str,
    backend_slug: &str,
    archive_sha256s: &[String],
) -> Result<(), String> {
    let mut file_sha256s = std::collections::BTreeMap::new();
    let mut symlink_targets = std::collections::BTreeMap::new();
    let entries = std::fs::read_dir(staged_bin_dir).map_err(|e| {
        format!(
            "Failed reading staged bin dir '{}' for integrity manifest: {e}",
            staged_bin_dir.display()
        )
    })?;
    for ent in entries {
        let ent = ent.map_err(|e| format!("Failed reading staged entry: {e}"))?;
        let p = ent.path();
        let md = std::fs::symlink_metadata(&p)
            .map_err(|e| format!("Failed inspecting staged entry '{}': {e}", p.display()))?;
        if md.is_dir() {
            continue;
        }
        let fname = p.file_name().and_then(|n| n.to_str())
            .filter(|name| archive_safety::is_safe_single_filename(name))
            .ok_or_else(|| format!("Unsafe staged filename '{}'", p.display()))?;
        if md.file_type().is_symlink() {
            let target = archive_safety::validated_staged_library_symlink_target(staged_bin_dir, fname)?;
            symlink_targets.insert(fname.to_string(), target);
        } else if md.is_file() {
            file_sha256s.insert(fname.to_string(), compute_file_sha256_hex(&p)?);
        } else {
            return Err(format!("Unsafe staged entry type '{}'", p.display()));
        }
    }
    let manifest = StagedIntegrityManifest {
        tag_name: tag_name.to_string(),
        backend_slug: backend_slug.to_string(),
        archive_sha256s: archive_sha256s.to_vec(),
        file_sha256s,
        symlink_targets,
    };
    let raw = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("Failed serializing staged integrity manifest: {e}"))?;
    let manifest_path = staging_root.join(".staged_verified.json");
    let tmp_path = staging_root.join(format!(".staged_verified.{}.tmp", std::process::id()));
    std::fs::write(&tmp_path, raw.as_bytes())
        .map_err(|e| format!("Failed writing staged integrity manifest: {e}"))?;
    if manifest_path.exists() {
        let _ = std::fs::remove_file(&manifest_path);
    }
    std::fs::rename(&tmp_path, &manifest_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("Failed committing staged integrity manifest: {e}")
    })
}

pub(super) fn verify_pre_staged_dir_integrity(
    staging_root: &Path,
    downloads_dir: &Path,
    staged_bin_dir: &Path,
    tag_name: &str,
    backend_slug: &str,
    expected_assets: &[(String, Option<String>)],
) -> Result<(Vec<String>, Vec<String>), String> {
    let manifest_path = staging_root.join(".staged_verified.json");
    if !std::fs::symlink_metadata(&manifest_path).is_ok_and(|m| m.is_file() && m.len() <= 4 * 1024 * 1024) {
        return Err("Staged integrity manifest missing or invalid.".into());
    }
    let raw = std::fs::read_to_string(&manifest_path).map_err(|e| {
        format!("Pre-staged integrity manifest missing or unreadable: {e}")
    })?;
    let manifest: StagedIntegrityManifest = serde_json::from_str(&raw)
        .map_err(|e| format!("Pre-staged integrity manifest corrupt: {e}"))?;
    if !manifest.tag_name.eq_ignore_ascii_case(tag_name)
        || !manifest.backend_slug.eq_ignore_ascii_case(backend_slug)
    {
        return Err(format!(
            "Pre-staged manifest mismatch: expected {tag_name}/{backend_slug}, found {}/{}",
            manifest.tag_name, manifest.backend_slug
        ));
    }
    if manifest.file_sha256s.is_empty() {
        return Err("Pre-staged manifest recorded zero files.".to_string());
    }
    for (name, expected_target) in &manifest.symlink_targets {
        if manifest.file_sha256s.contains_key(name) {
            return Err(format!("Staged manifest records '{name}' as both file and symlink."));
        }
        let actual_target = archive_safety::validated_staged_library_symlink_target(staged_bin_dir, name)?;
        if &actual_target != expected_target
            || !(manifest.file_sha256s.contains_key(expected_target)
                || manifest.symlink_targets.contains_key(expected_target))
        {
            return Err(format!("Pre-staged library symlink '{name}' changed or has an unrecorded target."));
        }
    }

    let mut verified_names = Vec::new();
    let mut verified_shas = Vec::new();
    for (asset_name, exp_sha_opt) in expected_assets {
        let archive_path = downloads_dir.join(asset_name);
        if let Some(exp_sha) = exp_sha_opt
            .as_deref()
            .map(str::trim)
            .filter(|s| s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit()))
        {
            if archive_path.is_file() {
                let actual = compute_file_sha256_hex(&archive_path)?;
                if !actual.eq_ignore_ascii_case(exp_sha) {
                    let _ = std::fs::remove_file(&archive_path);
                    return Err(format!(
                        "Pre-staged cached archive '{asset_name}' failed SHA-256 verification (expected {exp_sha}, got {actual}); deleted corrupt archive."
                    ));
                }
                verified_names.push(asset_name.clone());
                verified_shas.push(format!("{asset_name}={actual}"));
            } else {
                let want_pair = format!("{asset_name}={}", exp_sha.to_ascii_lowercase());
                if !manifest
                    .archive_sha256s
                    .iter()
                    .any(|p| p.eq_ignore_ascii_case(&want_pair))
                {
                    return Err(format!(
                        "Pre-staged manifest lacks verified SHA-256 record for '{asset_name}'."
                    ));
                }
                verified_shas.push(want_pair);
            }
        } else if archive_path.is_file() {
            verified_names.push(asset_name.clone());
        }
    }

    // Include adjacent libraries, including unexpected files added after staging.
    for item in std::fs::read_dir(staged_bin_dir).map_err(|e| e.to_string())? {
        let item = item.map_err(|e| e.to_string())?;
        let kind = item.file_type().map_err(|e| e.to_string())?;
        let name = item.file_name();
        let recorded = name.to_str().is_some_and(|name| {
            (kind.is_file() && manifest.file_sha256s.contains_key(name))
                || (kind.is_symlink() && manifest.symlink_targets.contains_key(name))
        });
        if !kind.is_dir() && !recorded {
            return Err("Unexpected file in staged engine directory.".into());
        }
    }
    for (fname, exp_file_sha) in &manifest.file_sha256s {
        if !archive_safety::is_safe_single_filename(fname) {
            return Err(format!("Unsafe filename '{fname}' in staged integrity manifest."));
        }
        let p = staged_bin_dir.join(fname);
        let md = std::fs::symlink_metadata(&p).map_err(|_| {
            format!("Pre-staged file '{}' missing from '{}'", fname, staged_bin_dir.display())
        })?;
        if md.file_type().is_symlink() || !md.file_type().is_file() {
            return Err(format!("Pre-staged file '{}' is not a regular file.", p.display()));
        }
        let actual = compute_file_sha256_hex(&p)?;
        if !actual.eq_ignore_ascii_case(exp_file_sha) {
            return Err(format!(
                "Pre-staged file '{}' failed SHA-256 integrity check (tampered or corrupt).",
                p.display()
            ));
        }
    }

    Ok((verified_names, verified_shas))
}

fn backend_requires_gpu_smoke(backend: &str) -> bool {
    let low = backend.trim().to_ascii_lowercase();
    low.starts_with("cuda")
        || low == "metal"
        || low == "rocm"
        || low == "vulkan"
        || low == "sycl"
}

fn run_post_swap_smoke_verification(
    target_dir: &Path,
    exe_name: &str,
    os_family: &str,
    backend: &str,
    expected_build: u64,
) -> Result<EngineBinaryVersionInfo, String> {
    let live_exe = target_dir.join(exe_name);
    // Bypass `(path, len, mtime)` cache so post-swap smoke ALWAYS executes the freshly swapped binary!
    let post_smoke = probe_llama_binary_version_uncached(&live_exe);
    if !post_smoke.probe_ok
        || (expected_build > 0 && post_smoke.build_number.unwrap_or(0) < expected_build)
    {
        return Err(format!(
            "Post-swap `--version` smoke test FAILED (ok={} build={:?} expected=b{} line='{}')",
            post_smoke.probe_ok,
            post_smoke.build_number,
            expected_build,
            post_smoke.raw_version_line
        ));
    }
    if backend_requires_gpu_smoke(backend) {
        let bk_low = backend.trim().to_ascii_lowercase();
        let gpu_smoke = probe_llama_binary_gpu_devices(&live_exe);
        let missing_metal = bk_low == "metal"
            && gpu_smoke.probe_ok
            && gpu_smoke
                .raw_output
                .to_ascii_lowercase()
                .contains("available devices")
            && !gpu_smoke.reports_gpu;
        if !gpu_smoke.probe_ok || gpu_smoke.driver_mismatch_detected || missing_metal {
            let tag = if bk_low.starts_with("cuda") && gpu_smoke.driver_mismatch_detected {
                "CUDA_DRIVER_MISMATCH_NO_GPU"
            } else {
                "POST_SWAP_GPU_SMOKE_FAILED"
            };
            return Err(format!(
                "{tag}: Post-swap `--list-devices` smoke test failed on '{}' (probe_ok={}, reports_gpu={}, mismatch={}): {}",
                live_exe.display(),
                gpu_smoke.probe_ok,
                gpu_smoke.reports_gpu,
                gpu_smoke.driver_mismatch_detected,
                gpu_smoke.raw_output
            ));
        }
    }
    smoke_test_rpc_server_help(target_dir, os_family)?;
    Ok(post_smoke)
}

fn is_obsolete_ggml_plugin_library(file_name: &str) -> bool {
    let low = file_name.trim().to_ascii_lowercase();
    (low.starts_with("ggml-") && low.ends_with(".dll"))
        || (low.starts_with("libggml")
            && (low.ends_with(".so") || low.contains(".so.") || low.ends_with(".dylib")))
}

/// Executes a full SHA-256 verified, atomic, rollback-safe `llama.cpp` runtime upgrade.
///
/// Steps:
/// 1. Resolves latest (or pinned via `/releases/tags/<tag>`) release assets for this OS/arch/backend.
/// 2. Downloads atomically via `.part` with hard timeouts into `<parent>/.engine-upgrade-staging/<tag>-<backend>/downloads/`.
/// 3. Verifies SHA-256 against GitHub's official `digest` (fail-closed on mismatch).
/// 4. Extracts safely into an isolated backend-keyed staging directory (preserving existing compatible CUDA runtime DLLs
///    when `include_cudart == false`).
/// 5. Smoke-tests `<staged>/llama-server --version` + `--list-devices` + `rpc-server --help` BEFORE touching the live directory.
/// 6. Unless `stage_only`, atomically moves live dir to `.prev-b<old>` and swaps staged dir live,
///    rolling back automatically with `rolled_back: true` if post-swap smoke test fails.
pub fn execute_atomic_engine_upgrade(opts: &EngineUpgradeOptions) -> Result<EngineUpgradeReport, String> {
    execute_atomic_engine_upgrade_inner(opts, true)
}

fn execute_atomic_engine_upgrade_inner(
    opts: &EngineUpgradeOptions,
    allow_cuda12_fallback: bool,
) -> Result<EngineUpgradeReport, String> {
    let exe_name = if opts.os_family.eq_ignore_ascii_case("windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let live_bin = opts.target_dir.join(exe_name);
    let prev_info = if live_bin.is_file() {
        Some(probe_llama_binary_version(&live_bin))
    } else {
        None
    };
    let prev_build = prev_info.as_ref().and_then(|i| i.build_number);

    let need_cudart = opts.include_cudart
        || (opts.backend.to_ascii_lowercase().starts_with("cuda")
            && !has_existing_cuda_runtime(&opts.target_dir, &opts.os_family, &opts.backend));
    let plan = fetch_and_select_llama_cpp_release_assets(
        opts.requested_tag.as_deref(),
        &opts.os_family,
        &opts.arch,
        &opts.backend,
        need_cudart,
    )?;

    if !opts.dry_run
        && !opts.stage_only
        && prev_build == Some(plan.build_number)
        && opts.requested_tag.is_none()
    {
        return Ok(EngineUpgradeReport {
            ok: true,
            mode: "already_current".to_string(),
            previous_build: prev_build,
            target_tag: plan.tag_name,
            target_build: plan.build_number,
            target_dir: opts.target_dir.display().to_string(),
            staged_dir: None,
            backup_dir: None,
            downloads_dir: None,
            downloaded_archives: Vec::new(),
            verified_sha256s: Vec::new(),
            smoke_test_version: prev_info.map(|i| i.raw_version_line),
            rpc_server_present: has_rpc_server_binary(&opts.target_dir, &opts.os_family),
            rolled_back: false,
            message: format!("Installed llama-server is already on latest build b{}.", plan.build_number),
        });
    }

    if opts.dry_run {
        let summary_assets: Vec<String> = plan
            .assets
            .iter()
            .map(|a| {
                format!(
                    "{} ({:.1} MB, sha256={})",
                    a.name,
                    (a.size_bytes as f64) / 1_048_576.0,
                    a.expected_sha256
                        .as_deref()
                        .map(|s| &s[..12.min(s.len())])
                        .unwrap_or("none")
                )
            })
            .collect();
        return Ok(EngineUpgradeReport {
            ok: true,
            mode: "dry_run".to_string(),
            previous_build: prev_build,
            target_tag: plan.tag_name.clone(),
            target_build: plan.build_number,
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
            rpc_server_present: has_rpc_server_binary(&opts.target_dir, &opts.os_family),
            rolled_back: false,
            message: format!(
                "Dry-run ready: upgrade b{} -> {} ({}) via [{}].",
                prev_build.map(|b| b.to_string()).unwrap_or_else(|| "none".into()),
                plan.tag_name,
                plan.backend,
                summary_assets.join(", ")
            ),
        });
    }

    let backend_slug = archive_safety::sanitize_backend_staging_slug(&plan.backend);
    let staging_root = staging_dir_for_tag_and_backend(&opts.target_dir, &plan.tag_name, &plan.backend)?;
    let parent_dir = opts
        .target_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let downloads_dir = staging_root.join("downloads");
    std::fs::create_dir_all(&downloads_dir)
        .map_err(|e| format!("Failed creating staging dir '{}': {e}", downloads_dir.display()))?;

    let pre_extract_dir = staging_root.join("extracted");
    if pre_extract_dir.is_dir() {
        let expected_assets: Vec<(String, Option<String>)> = plan
            .assets
            .iter()
            .map(|a| (a.name.clone(), a.expected_sha256.clone()))
            .collect();
        let pre_ok = resolve_extracted_bin_dir(&pre_extract_dir, exe_name)
            .and_then(|staged_bin_dir| {
                let (cached_names, cached_shas) = verify_pre_staged_dir_integrity(
                    &staging_root,
                    &downloads_dir,
                    &staged_bin_dir,
                    &plan.tag_name,
                    &backend_slug,
                    &expected_assets,
                )?;
                Ok((staged_bin_dir, cached_names, cached_shas))
            });
        match pre_ok {
            Ok((staged_bin_dir, cached_names, cached_shas)) => {
                let staged_exe = staged_bin_dir.join(exe_name);
                let smoke = probe_llama_binary_version_uncached(&staged_exe);
                let bk_low = plan.backend.trim().to_ascii_lowercase();
                let gpu_ok = if bk_low.starts_with("cuda") {
                    !probe_llama_binary_gpu_devices(&staged_exe).driver_mismatch_detected
                } else if bk_low == "metal" {
                    let gs = probe_llama_binary_gpu_devices(&staged_exe);
                    let missing_metal_device = gs.probe_ok
                        && gs.raw_output.to_ascii_lowercase().contains("available devices")
                        && !gs.reports_gpu;
                    !(gs.driver_mismatch_detected || missing_metal_device)
                } else {
                    true
                };
                if smoke.probe_ok
                    && smoke.build_number == Some(plan.build_number)
                    && gpu_ok
                    && smoke_test_rpc_server_help(&staged_bin_dir, &opts.os_family).is_ok()
                {
                    let rpc_present = has_rpc_server_binary(&staged_bin_dir, &opts.os_family);
                    if opts.stage_only {
                        return Ok(EngineUpgradeReport {
                            ok: true,
                            mode: "staged_only".to_string(),
                            previous_build: prev_build,
                            target_tag: plan.tag_name.clone(),
                            target_build: plan.build_number,
                            target_dir: opts.target_dir.display().to_string(),
                            staged_dir: Some(staged_bin_dir.display().to_string()),
                            backup_dir: None,
                            downloads_dir: Some(downloads_dir.display().to_string()),
                            downloaded_archives: cached_names,
                            verified_sha256s: cached_shas,
                            smoke_test_version: Some(smoke.raw_version_line),
                            rpc_server_present: rpc_present,
                            rolled_back: false,
                            message: format!(
                                "Already staged & SHA-256 verified {} ({}) in '{}' (rpc_server_present={rpc_present}; ready for instant activation).",
                                plan.tag_name,
                                backend_slug,
                                staged_bin_dir.display()
                            ),
                        });
                    }
                    let mut swapped = swap_staged_dir_into_target(
                        &opts.target_dir,
                        &parent_dir,
                        &staged_bin_dir,
                        exe_name,
                        &opts.os_family,
                        &plan.backend,
                        &plan.tag_name,
                        plan.build_number,
                        prev_build,
                        rpc_present,
                        cached_names,
                        cached_shas,
                    )?;
                    swapped.downloads_dir = Some(downloads_dir.display().to_string());
                    return Ok(swapped);
                }
            }
            Err(_) => {
                // Corrupt or unverified pre-staged directory: wipe cleanly before fresh verified download/extract!
                let _ = std::fs::remove_dir_all(&pre_extract_dir);
                let _ = std::fs::remove_file(staging_root.join(".staged_verified.json"));
            }
        }
    }

    let allow_unsigned = std::env::var("RUSTMESH_ALLOW_UNSIGNED_ENGINE_ARCHIVE").as_deref() == Ok("1");
    let mut local_archives: Vec<(PathBuf, Option<String>)> = Vec::new();
    for asset in &plan.assets {
        if !archive_safety::is_safe_single_filename(&asset.name) {
            return Err(format!("Unsafe release asset filename '{}' rejected.", asset.name));
        }
        let exp_sha = asset
            .expected_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit()));
        if exp_sha.is_none() && !allow_unsigned {
            return Err(format!(
                "MISSING_SHA256_DIGEST: release asset '{}' lacks a GitHub SHA-256 digest; refusing unverified download.",
                asset.name
            ));
        }
        let archive_path = downloads_dir.join(&asset.name);
        let mut already_verified = false;
        if archive_path.is_file() {
            if let (Some(exp), Ok(actual)) = (exp_sha, compute_file_sha256_hex(&archive_path)) {
                if actual.eq_ignore_ascii_case(exp) {
                    already_verified = true;
                } else {
                    let _ = std::fs::remove_file(&archive_path);
                }
            }
        }
        if !already_verified {
            archive_safety::download_archive_atomic_verified(
                &asset.download_url,
                &asset.name,
                &archive_path,
                exp_sha,
            )?;
        }
        local_archives.push((archive_path, asset.expected_sha256.clone()));
    }

    let apply_res = apply_local_engine_archives(
        &opts.target_dir,
        &plan.tag_name,
        plan.build_number,
        &plan.backend,
        &opts.os_family,
        opts.stage_only,
        &local_archives,
    );
    let cuda13_mismatch = match &apply_res {
        Ok(rep) => rep.rolled_back && rep.message.contains("CUDA_DRIVER_MISMATCH_NO_GPU"),
        Err(err) => err.contains("CUDA_DRIVER_MISMATCH_NO_GPU"),
    };
    if cuda13_mismatch
        && allow_cuda12_fallback
        && is_cuda13_backend_or_archive(
            &opts.backend,
            &plan.assets.iter().map(|a| a.name.clone()).collect::<Vec<_>>(),
        )
    {
        // Bounded single-shot rollback/switch from incompatible cuda-13.5 (e.g. R595 max CUDA 13.2 host)
        // to cuda-12.8 (`cuda12_legacy`, which selects cuda-12.* or Vulkan and NEVER loops back to cuda-13.*).
        let mut fallback_opts = opts.clone();
        fallback_opts.backend = "cuda12_legacy".to_string();
        fallback_opts.include_cudart = true;
        let mut fb_report = execute_atomic_engine_upgrade_inner(&fallback_opts, false)?;
        fb_report.message = format!(
            "Detected CUDA 13 driver mismatch on staged binary; automatically switched to cuda-12.8. {}",
            fb_report.message
        );
        return Ok(fb_report);
    }
    match apply_res {
        Ok(mut report) => {
            report.downloads_dir = Some(downloads_dir.display().to_string());
            Ok(report)
        }
        Err(err) => Err(err),
    }
}

/// Immediately activates an already-staged, SHA-256 integrity-verified engine directory
/// (re-verifying `.staged_verified.json` file digests before touching `target_dir`),
/// enabling zero-downtime 2-phase peer upgrades where downloads/extraction happen while
/// live `llama-server` / `rpc-server` processes continue serving.
#[allow(clippy::too_many_arguments)]
pub fn activate_verified_staged_engine(
    target_dir: &Path,
    tag_name: &str,
    expected_build: u64,
    backend: &str,
    os_family: &str,
    downloaded_archives: Vec<String>,
    verified_sha256s: Vec<String>,
) -> Result<EngineUpgradeReport, String> {
    let exe_name = if os_family.eq_ignore_ascii_case("windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let live_bin = target_dir.join(exe_name);
    let prev_build = if live_bin.is_file() {
        probe_llama_binary_version(&live_bin).build_number
    } else {
        None
    };
    let backend_slug = archive_safety::sanitize_backend_staging_slug(backend);
    let staging_root = staging_dir_for_tag_and_backend(target_dir, tag_name, backend)?;
    let downloads_dir = staging_root.join("downloads");
    let extract_dir = staging_root.join("extracted");
    let staged_bin_dir = resolve_extracted_bin_dir(&extract_dir, exe_name)?;
    let expected_assets: Vec<(String, Option<String>)> = verified_sha256s
        .iter()
        .filter_map(|pair| {
            let (name, sha) = pair.split_once('=')?;
            Some((name.to_string(), Some(sha.to_string())))
        })
        .collect();
    verify_pre_staged_dir_integrity(
        &staging_root,
        &downloads_dir,
        &staged_bin_dir,
        tag_name,
        &backend_slug,
        &expected_assets,
    )?;
    let parent_dir = target_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let rpc_present = has_rpc_server_binary(&staged_bin_dir, os_family);
    let mut rep = swap_staged_dir_into_target(
        target_dir,
        &parent_dir,
        &staged_bin_dir,
        exe_name,
        os_family,
        backend,
        tag_name,
        expected_build,
        prev_build,
        rpc_present,
        downloaded_archives,
        verified_sha256s,
    )?;
    rep.downloads_dir = Some(downloads_dir.display().to_string());
    Ok(rep)
}

/// Returns `true` if a Hub-cached archive filename (e.g. `llama-b13360-bin-win-cuda-12.4-x64.zip`)
/// matches a peer's `(os_family, arch, backend)` so air-gapped / Direct-Ethernet peers can pull
/// the verified bundle directly from the Hub over encrypted QUIC without needing internet access!
pub fn hub_archive_matches_peer(
    archive_name: &str,
    os_family: &str,
    arch: &str,
    backend: &str,
) -> bool {
    if !archive_safety::is_safe_single_filename(archive_name) {
        return false;
    }
    let nm = archive_name.to_ascii_lowercase();
    let os_ok = match os_family.trim().to_ascii_lowercase().as_str() {
        "windows" => nm.contains("-bin-win-"),
        "linux" => nm.contains("-bin-ubuntu-") || nm.contains("-bin-linux-"),
        "macos" | "darwin" => nm.contains("-bin-macos-"),
        _ => false,
    };
    let arch_ok = match arch.trim().to_ascii_lowercase().as_str() {
        "aarch64" | "arm64" => nm.contains("arm64"),
        _ => nm.contains("x64"),
    };
    let raw_bk = backend.trim().to_ascii_lowercase();
    // Normalize explicit versioned CUDA strings (`cuda-13.5`, `cuda13.5`, `cuda-12.8`, `cuda12.8`)
    // so callers NEVER silently fall back to CPU/Vulkan when requesting a specific CUDA major.
    let bk: String = if raw_bk == "cuda12_pascal" || raw_bk == "cuda12_legacy" {
        raw_bk
    } else if raw_bk.starts_with("cuda-13") || raw_bk.starts_with("cuda13") {
        "cuda13".to_string()
    } else if raw_bk.starts_with("cuda-12") || raw_bk.starts_with("cuda12") {
        "cuda12".to_string()
    } else {
        raw_bk
    };
    let bk_ok = if os_family.eq_ignore_ascii_case("macos") || os_family.eq_ignore_ascii_case("darwin") {
        true
    } else if bk == "cuda12_pascal" || bk == "cuda12_legacy" {
        nm.contains("cuda-12.") || nm.contains("-vulkan-")
    } else if bk == "cuda13" {
        nm.contains("cuda-13.") || nm.contains("-vulkan-")
    } else if bk.starts_with("cuda") {
        nm.contains("cuda") || nm.contains("-vulkan-")
    } else if bk == "rocm" {
        nm.contains("rocm") || nm.contains("-vulkan-")
    } else if bk == "vulkan" {
        nm.contains("vulkan")
    } else if bk == "sycl" {
        nm.contains("sycl") || nm.contains("-vulkan-")
    } else {
        nm.contains("-cpu-") || nm.contains("-ubuntu-x64") || nm.contains("-ubuntu-arm64")
    };
    os_ok && arch_ok && bk_ok
}

/// Applies one or more already-downloaded local `.zip`/`.tar.gz` archives (either from GitHub
/// or streamed from the Hub over encrypted QUIC BBR for air-gapped peers!) with SHA-256
/// verification, CUDA runtime preservation, pre-swap `llama-server --version` + `rpc-server`
/// presence checks, atomic directory swap, and automatic rollback on failure.
pub fn apply_local_engine_archives(
    target_dir: &Path,
    tag_name: &str,
    expected_build: u64,
    backend: &str,
    os_family: &str,
    stage_only: bool,
    archives: &[(PathBuf, Option<String>)],
) -> Result<EngineUpgradeReport, String> {
    if archives.is_empty() {
        return Err("No local engine archives supplied to apply.".to_string());
    }
    let exe_name = if os_family.eq_ignore_ascii_case("windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let live_bin = target_dir.join(exe_name);
    let prev_build = if live_bin.is_file() {
        probe_llama_binary_version(&live_bin).build_number
    } else {
        None
    };

    let backend_slug = archive_safety::sanitize_backend_staging_slug(backend);
    let staging_root = staging_dir_for_tag_and_backend(target_dir, tag_name, backend)?;
    let parent_dir = target_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let extract_dir = staging_root.join("extracted");
    if extract_dir.exists() {
        let _ = std::fs::remove_dir_all(&extract_dir);
    }
    let _ = std::fs::remove_file(staging_root.join(".staged_verified.json"));
    std::fs::create_dir_all(&extract_dir)
        .map_err(|e| format!("Failed creating extract dir '{}': {e}", extract_dir.display()))?;

    let allow_unsigned = std::env::var("RUSTMESH_ALLOW_UNSIGNED_ENGINE_ARCHIVE").as_deref() == Ok("1");
    let mut verified_hashes = Vec::new();
    let mut archive_names = Vec::new();
    for (archive_path, expected_sha) in archives {
        let fname = archive_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("archive")
            .to_string();
        let actual = compute_file_sha256_hex(archive_path)?;
        match expected_sha.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(exp) => {
                if !actual.eq_ignore_ascii_case(exp) {
                    let _ = std::fs::remove_file(archive_path);
                    return Err(format!(
                        "SHA-256 verification FAILED for '{fname}': expected {exp}, got {actual}. Archive deleted."
                    ));
                }
            }
            None if !allow_unsigned => {
                return Err(format!(
                    "MISSING_SHA256_DIGEST: refusing to extract & execute unverified archive '{fname}' without an expected SHA-256 digest."
                ));
            }
            None => {}
        }
        verified_hashes.push(format!("{fname}={actual}"));
        archive_names.push(fname);
        extract_archive_native(archive_path, &extract_dir)?;
    }

    let staged_bin_dir = resolve_extracted_bin_dir(&extract_dir, exe_name)?;
    // Co-locate companion Unix shared libraries (*.dylib / *.so*) and Metal shaders (*.metallib / *.metal)
    // from sibling `lib/` or `share/` subtrees into `staged_bin_dir` before smoke testing & directory swap!
    archive_safety::consolidate_unix_companion_libs_and_shaders_checked(&extract_dir, &staged_bin_dir)?;
    let bk_low = backend.trim().to_ascii_lowercase();
    // If primary archive extracted into a nested subdir (e.g. build/bin) while cudart extracted
    // flat into extract_dir, pull those cudart libraries into staged_bin_dir before smoke-testing!
    if staged_bin_dir != extract_dir && bk_low.starts_with("cuda") {
        copy_missing_cuda_runtime_files(&extract_dir, &staged_bin_dir);
    }
    if bk_low.starts_with("cuda") && target_dir.is_dir() {
        copy_missing_cuda_runtime_files(target_dir, &staged_bin_dir);
    }

    let staged_exe = staged_bin_dir.join(exe_name);
    let smoke = probe_llama_binary_version_uncached(&staged_exe);
    if !smoke.probe_ok || (expected_build > 0 && smoke.build_number.unwrap_or(0) < expected_build) {
        return Err(format!(
            "Pre-swap smoke test FAILED on staged '{}': ok={} build={:?} expected=b{} line='{}'",
            staged_exe.display(),
            smoke.probe_ok,
            smoke.build_number,
            expected_build,
            smoke.raw_version_line
        ));
    }
    if bk_low.starts_with("cuda") {
        let gpu_smoke = probe_llama_binary_gpu_devices(&staged_exe);
        if gpu_smoke.driver_mismatch_detected {
            return Err(format!(
                "CUDA_DRIVER_MISMATCH_NO_GPU: Pre-swap GPU smoke test (`llama-server --list-devices`) on staged '{}' reported no usable GPU (likely CUDA 13.5 binary on R595 CUDA 13.2 driver); refusing swap to prevent silent CPU fallback. Output: {}",
                staged_exe.display(),
                gpu_smoke.raw_output
            ));
        }
    } else if bk_low == "metal" {
        let gpu_smoke = probe_llama_binary_gpu_devices(&staged_exe);
        if gpu_smoke.driver_mismatch_detected
            || (gpu_smoke.probe_ok
                && gpu_smoke.raw_output.to_ascii_lowercase().contains("available devices")
                && !gpu_smoke.reports_gpu)
        {
            return Err(format!(
                "METAL_BACKEND_NO_GPU: Pre-swap Metal GPU smoke test (`llama-server --list-devices`) on staged '{}' reported no usable Metal GPU; refusing swap to prevent silent CPU fallback. Output: {}",
                staged_exe.display(),
                gpu_smoke.raw_output
            ));
        }
    }
    smoke_test_rpc_server_help(&staged_bin_dir, os_family)?;
    write_staged_integrity_manifest(
        &staging_root,
        &staged_bin_dir,
        tag_name,
        &backend_slug,
        &verified_hashes,
    )?;
    let rpc_present = has_rpc_server_binary(&staged_bin_dir, os_family);

    if stage_only {
        return Ok(EngineUpgradeReport {
            ok: true,
            mode: "staged_only".to_string(),
            previous_build: prev_build,
            target_tag: tag_name.to_string(),
            target_build: smoke.build_number.unwrap_or(expected_build),
            target_dir: target_dir.display().to_string(),
            staged_dir: Some(staged_bin_dir.display().to_string()),
            backup_dir: None,
            downloads_dir: None,
            downloaded_archives: archive_names,
            verified_sha256s: verified_hashes,
            smoke_test_version: Some(smoke.raw_version_line),
            rpc_server_present: rpc_present,
            rolled_back: false,
            message: format!(
                "Verified & smoke-tested {tag_name} ({backend_slug}) in staging dir '{}' (rpc_server_present={rpc_present}; live dir untouched).",
                staged_bin_dir.display()
            ),
        });
    }

    swap_staged_dir_into_target(
        target_dir,
        &parent_dir,
        &staged_bin_dir,
        exe_name,
        os_family,
        backend,
        tag_name,
        expected_build,
        prev_build,
        rpc_present,
        archive_names,
        verified_hashes,
    )
}

#[allow(clippy::too_many_arguments)]
fn swap_staged_dir_into_target(
    target_dir: &Path,
    parent_dir: &Path,
    staged_bin_dir: &Path,
    exe_name: &str,
    os_family: &str,
    backend: &str,
    tag_name: &str,
    expected_build: u64,
    prev_build: Option<u64>,
    rpc_present: bool,
    archive_names: Vec<String>,
    verified_hashes: Vec<String>,
) -> Result<EngineUpgradeReport, String> {
    let mut stale_prev_backup: Option<PathBuf> = None;
    let backup_dir = if target_dir.exists() {
        let suffix = prev_build
            .map(|b| format!("prev-b{b}"))
            .unwrap_or_else(|| "prev".to_string());
        let bdir = parent_dir.join(format!(
            "{}.{}",
            target_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("engine"),
            suffix
        ));
        // Keep any existing backup intact until the new backup swap succeeds!
        if bdir.exists() {
            let stale = parent_dir.join(format!(
                "{}.stale.{}",
                bdir.file_name().and_then(|s| s.to_str()).unwrap_or("backup"),
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&stale);
            if std::fs::rename(&bdir, &stale).is_ok() {
                stale_prev_backup = Some(stale);
            }
        }
        let mut rename_err: Option<std::io::Error> = None;
        for attempt in 0..4 {
            match std::fs::rename(target_dir, &bdir) {
                Ok(()) => {
                    rename_err = None;
                    break;
                }
                Err(e) => {
                    rename_err = Some(e);
                    if attempt < 3 {
                        std::thread::sleep(std::time::Duration::from_millis(200));
                    }
                }
            }
        }
        if rename_err.is_some() {
            // Restore rotated previous backup if we moved it aside, then fall back to in-place swap.
            if let Some(ref stale) = stale_prev_backup {
                if !bdir.exists() {
                    let _ = std::fs::rename(stale, &bdir);
                }
            }
            let inplace_backup = if bdir.exists() {
                parent_dir.join(format!(
                    "{}.{}.{}",
                    target_dir
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("engine"),
                    suffix,
                    std::process::id()
                ))
            } else {
                bdir
            };
            // Windows directory-handle fallback: when Explorer, Defender, or a working-directory
            // handle blocks renaming `target_dir` as a directory, perform an atomic file-by-file
            // swap inside `target_dir` (renaming any locked .exe/.dll to `.prev_swap_<tag>` first).
            return swap_staged_files_in_place(
                target_dir,
                &inplace_backup,
                staged_bin_dir,
                exe_name,
                os_family,
                backend,
                tag_name,
                expected_build,
                prev_build,
                rpc_present,
                archive_names,
                verified_hashes,
            );
        }
        Some(bdir)
    } else {
        None
    };

    if let Err(e) = std::fs::rename(staged_bin_dir, target_dir) {
        let mut rolled_back_ok = false;
        let rollback_note = if let Some(ref bdir) = backup_dir {
            match std::fs::rename(bdir, target_dir) {
                Ok(()) => {
                    rolled_back_ok = true;
                    "rolled back cleanly".to_string()
                }
                Err(re) => format!("ROLLBACK ALSO FAILED (backup remains at '{}'): {re}", bdir.display()),
            }
        } else {
            "no previous backup to restore".to_string()
        };
        if rolled_back_ok {
            if let Some(ref stale) = stale_prev_backup {
                if let Some(ref bdir) = backup_dir {
                    let _ = std::fs::rename(stale, bdir);
                }
            }
            return Ok(EngineUpgradeReport {
                ok: false,
                mode: "rolled_back".to_string(),
                previous_build: prev_build,
                target_tag: tag_name.to_string(),
                target_build: prev_build.unwrap_or(0),
                target_dir: target_dir.display().to_string(),
                staged_dir: None,
                backup_dir: backup_dir.map(|p| p.display().to_string()),
                downloads_dir: None,
                downloaded_archives: archive_names,
                verified_sha256s: verified_hashes,
                smoke_test_version: None,
                rpc_server_present: has_rpc_server_binary(target_dir, os_family),
                rolled_back: true,
                message: format!(
                    "Failed swapping staged engine into '{}' ({rollback_note}): {e}",
                    target_dir.display()
                ),
            });
        }
        return Err(format!(
            "Failed swapping staged engine into '{}' ({rollback_note}): {e}",
            target_dir.display()
        ));
    }

    let post_smoke = match run_post_swap_smoke_verification(
        target_dir,
        exe_name,
        os_family,
        backend,
        expected_build,
    ) {
        Ok(info) => info,
        Err(smoke_err) => {
            let rm_err = std::fs::remove_dir_all(target_dir).err();
            let mut rolled_back_ok = false;
            let rollback_note = if let Some(ref bdir) = backup_dir {
                match std::fs::rename(bdir, target_dir) {
                    Ok(()) => {
                        rolled_back_ok = true;
                        "automatically rolled back to previous build".to_string()
                    }
                    Err(re) => format!(
                        "AUTOMATIC ROLLBACK FAILED (rm_err={rm_err:?}; backup remains at '{}'): {re}",
                        bdir.display()
                    ),
                }
            } else {
                format!("no previous backup to restore (rm_err={rm_err:?})")
            };
            if rolled_back_ok {
                if let Some(ref stale) = stale_prev_backup {
                    if let Some(ref bdir) = backup_dir {
                        let _ = std::fs::rename(stale, bdir);
                    }
                }
                return Ok(EngineUpgradeReport {
                    ok: false,
                    mode: "rolled_back".to_string(),
                    previous_build: prev_build,
                    target_tag: tag_name.to_string(),
                    target_build: prev_build.unwrap_or(0),
                    target_dir: target_dir.display().to_string(),
                    staged_dir: None,
                    backup_dir: backup_dir.map(|p| p.display().to_string()),
                    downloads_dir: None,
                    downloaded_archives: archive_names,
                    verified_sha256s: verified_hashes,
                    smoke_test_version: None,
                    rpc_server_present: has_rpc_server_binary(target_dir, os_family),
                    rolled_back: true,
                    message: format!("{smoke_err}; {rollback_note}."),
                });
            }
            return Err(format!("{smoke_err}; {rollback_note}."));
        }
    };

    // Swap and post-swap smoke test succeeded; now safe to purge rotated stale backup.
    if let Some(stale) = stale_prev_backup {
        let _ = std::fs::remove_dir_all(stale);
    }

    Ok(EngineUpgradeReport {
        ok: true,
        mode: "upgraded".to_string(),
        previous_build: prev_build,
        target_tag: tag_name.to_string(),
        target_build: post_smoke.build_number.unwrap_or(expected_build),
        target_dir: target_dir.display().to_string(),
        staged_dir: None,
        backup_dir: backup_dir.map(|p| p.display().to_string()),
        downloads_dir: None,
        downloaded_archives: archive_names,
        verified_sha256s: verified_hashes,
        smoke_test_version: Some(post_smoke.raw_version_line),
        rpc_server_present: has_rpc_server_binary(target_dir, os_family),
        rolled_back: false,
        message: format!(
            "Upgraded llama.cpp engine b{} -> {tag_name} cleanly (SHA-256 verified + live smoke test passed; rpc_server_present={rpc_present}).",
            prev_build.map(|b| b.to_string()).unwrap_or_else(|| "none".into()),
        ),
    })
}

#[cfg(unix)]
fn unix_atomic_swap_regular_file(src: &Path, dst: &Path, fname_str: &str) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;

    let Some(target_dir) = dst.parent() else {
        return Err(format!("Missing parent directory for '{}'", dst.display()));
    };
    let src_md = std::fs::symlink_metadata(src)
        .map_err(|e| format!("Failed inspecting staged file '{}': {e}", src.display()))?;
    let tmp = target_dir.join(format!(".{fname_str}.rm_swap.{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    if let Err(e) = std::fs::copy(src, &tmp) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "Failed copying staged file '{}' -> '{}': {e}",
            src.display(),
            tmp.display()
        ));
    }
    let src_mode = src_md.permissions().mode() & 0o777;
    let mode = if archive_safety::is_unix_engine_executable_or_shared_lib(fname_str)
        || (src_mode & 0o111) != 0
    {
        0o755
    } else if src_mode > 0 {
        src_mode
    } else {
        0o644
    };
    let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(mode));
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("xattr")
            .args(["-d", "com.apple.quarantine"])
            .arg(&tmp)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if archive_safety::is_unix_engine_executable_or_shared_lib(fname_str) {
            if let Err(e) = macos_adhoc_codesign_if_not_team_signed(&tmp) {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
    }
    if let Err(e) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "Failed atomic rename '{}' -> '{}': {e}",
            tmp.display(),
            dst.display()
        ));
    }
    Ok(())
}

/// Atomically swaps regular files and validated intra-directory relative symlinks from
/// `staged_bin_dir` into `target_dir`.
/// - On Unix (`Linux` & `macOS`): never overwrites existing Mach-O/ELF files in-place via
///   `std::fs::copy` (preventing Apple Silicon `cs_blobs` vnode `SIGKILL` and Linux `ETXTBSY`),
///   instead staging a sibling `.rm_swap.<pid>.tmp` inode with `0o755` permissions (and best-effort
///   ad-hoc `codesign` on macOS when unsigned/modified) before `std::fs::rename`, and recreating
///   containment-verified relative `.so`/`.dylib` symlinks.
/// - On Windows: copies regular files, falling back to `.prev_swap_<tag>` rename when locked.
pub(crate) fn swap_staged_entries_into_dir(
    staged_bin_dir: &Path,
    target_dir: &Path,
    tag_name: &str,
) -> Result<Vec<String>, String> {
    #[cfg(unix)]
    let canon_stage = std::fs::canonicalize(staged_bin_dir).map_err(|e| {
        format!(
            "Failed canonicalizing staged dir '{}': {e}",
            staged_bin_dir.display()
        )
    })?;

    let entries = std::fs::read_dir(staged_bin_dir).map_err(|e| {
        format!(
            "Failed reading staged dir '{}': {e}",
            staged_bin_dir.display()
        )
    })?;
    let mut regular_files: Vec<(PathBuf, String)> = Vec::new();
    let mut symlinks: Vec<(PathBuf, String)> = Vec::new();
    for ent in entries.flatten() {
        let src = ent.path();
        let Ok(md) = std::fs::symlink_metadata(&src) else {
            continue;
        };
        let fname_str = ent.file_name().to_string_lossy().to_string();
        if fname_str.is_empty() || fname_str.contains(".rm_swap.") || fname_str.contains(".prev_swap_") {
            continue;
        }
        if md.file_type().is_symlink() {
            symlinks.push((src, fname_str));
        } else if md.file_type().is_file() {
            regular_files.push((src, fname_str));
        }
    }

    // Swap and ad-hoc codesign shared libraries (*.dylib / *.so*) BEFORE engine executables
    // so dynamic linkers and Apple Silicon amfid never observe an executable referencing a stale library.
    regular_files.sort_by_key(|(_, fname)| {
        let low = fname.to_ascii_lowercase();
        u8::from(!(low.ends_with(".dylib") || low.ends_with(".so") || low.contains(".so.")))
    });

    let mut written_files: Vec<String> = Vec::new();
    for (src, fname_str) in regular_files {
        let dst = target_dir.join(&fname_str);
        #[cfg(unix)]
        {
            let _ = tag_name;
            unix_atomic_swap_regular_file(&src, &dst, &fname_str)?;
        }
        #[cfg(not(unix))]
        {
            if std::fs::copy(&src, &dst).is_err() {
                let old_locked = target_dir.join(format!("{fname_str}.prev_swap_{tag_name}"));
                let _ = std::fs::remove_file(&old_locked);
                if let Err(e) = std::fs::rename(&dst, &old_locked) {
                    return Err(format!(
                        "Cannot replace locked engine file '{}' (stop running llama-server/rpc-server first): {e}",
                        dst.display()
                    ));
                }
                if let Err(e) = std::fs::copy(&src, &dst) {
                    let _ = std::fs::rename(&old_locked, &dst);
                    return Err(format!("Failed writing staged file '{}': {e}", dst.display()));
                }
                let _ = std::fs::remove_file(&old_locked);
            }
        }
        written_files.push(fname_str);
    }

    #[cfg(unix)]
    for (src, fname_str) in symlinks {
        let raw_target = std::fs::read_link(&src).map_err(|e| {
            format!("Failed reading staged symlink '{}': {e}", src.display())
        })?;
        if raw_target.is_absolute()
            || !archive_safety::is_safe_archive_entry_path(&raw_target.to_string_lossy())
        {
            return Err(format!(
                "SYMLINK_ESCAPE_BLOCKED: staged symlink '{}' -> '{}' is not a safe relative intra-directory target",
                src.display(),
                raw_target.display()
            ));
        }
        let resolved = std::fs::canonicalize(&src).map_err(|e| {
            format!(
                "SYMLINK_ESCAPE_BLOCKED: staged symlink '{}' -> '{}' failed containment check: {e}",
                src.display(),
                raw_target.display()
            )
        })?;
        if !resolved.starts_with(&canon_stage) {
            return Err(format!(
                "SYMLINK_ESCAPE_BLOCKED: staged symlink '{}' -> '{}' escapes staging dir '{}'",
                src.display(),
                raw_target.display(),
                canon_stage.display()
            ));
        }
        let dst = target_dir.join(&fname_str);
        if std::fs::symlink_metadata(&dst).is_ok() {
            std::fs::remove_file(&dst).map_err(|e| {
                format!("Failed removing previous '{}' before symlink swap: {e}", dst.display())
            })?;
        }
        std::os::unix::fs::symlink(&raw_target, &dst).map_err(|e| {
            format!(
                "Failed creating relative symlink '{}' -> '{}': {e}",
                dst.display(),
                raw_target.display()
            )
        })?;
        written_files.push(fname_str);
    }
    #[cfg(not(unix))]
    {
        let _ = symlinks;
    }

    Ok(written_files)
}

#[allow(clippy::too_many_arguments)]
fn swap_staged_files_in_place(
    target_dir: &Path,
    backup_dir: &Path,
    staged_bin_dir: &Path,
    exe_name: &str,
    os_family: &str,
    backend: &str,
    tag_name: &str,
    expected_build: u64,
    prev_build: Option<u64>,
    rpc_present: bool,
    archive_names: Vec<String>,
    verified_hashes: Vec<String>,
) -> Result<EngineUpgradeReport, String> {
    std::fs::create_dir_all(backup_dir).map_err(|e| {
        format!(
            "Failed creating in-place backup dir '{}' before swap: {e}",
            backup_dir.display()
        )
    })?;
    let mut backed_up_names: Vec<String> = Vec::new();
    if let Ok(existing) = std::fs::read_dir(target_dir) {
        for ent in existing.flatten() {
            let p = ent.path();
            let Ok(md) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            let Some(nm) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if nm.contains(".prev_swap_")
                || nm.contains(".bad_swap_")
                || nm.contains(".rm_swap.")
                || nm == "swap_rollback_journal.json"
            {
                let _ = std::fs::remove_file(&p);
                continue;
            }
            #[cfg(unix)]
            if md.file_type().is_symlink() {
                if let Ok(rel) = std::fs::read_link(&p) {
                    if !rel.is_absolute()
                        && archive_safety::is_safe_archive_entry_path(&rel.to_string_lossy())
                    {
                        let dst_backup = backup_dir.join(nm);
                        let _ = std::fs::remove_file(&dst_backup);
                        if std::os::unix::fs::symlink(&rel, &dst_backup).is_ok() {
                            backed_up_names.push(nm.to_string());
                        }
                    }
                }
                continue;
            }
            if md.file_type().is_file() {
                let expected_len = md.len();
                let dst_backup = backup_dir.join(nm);
                let copied = std::fs::copy(&p, &dst_backup).map_err(|e| {
                    format!(
                        "Failed backing up '{}' to '{}' before swap: {e}",
                        p.display(),
                        backup_dir.display()
                    )
                })?;
                if copied != expected_len {
                    return Err(format!(
                        "Incomplete backup copy for '{}' (copied {copied} of {expected_len} bytes); aborting swap.",
                        p.display()
                    ));
                }
                backed_up_names.push(nm.to_string());
            }
        }
    }
    let journal = serde_json::json!({
        "target_dir": target_dir.display().to_string(),
        "backup_dir": backup_dir.display().to_string(),
        "tag_name": tag_name,
        "backed_up_files": backed_up_names,
    });
    let _ = std::fs::write(
        backup_dir.join("swap_rollback_journal.json"),
        serde_json::to_string_pretty(&journal).unwrap_or_default(),
    );
    let rollback_from_backup = |written_new: &[String]| -> (bool, String) {
        for new_only in written_new {
            if !backed_up_names.iter().any(|b| b == new_only) {
                let _ = std::fs::remove_file(target_dir.join(new_only));
            }
        }
        let mut restore_errs = Vec::new();
        for nm in &backed_up_names {
            let bsrc = backup_dir.join(nm);
            let bdst = target_dir.join(nm);
            #[cfg(unix)]
            {
                match std::fs::symlink_metadata(&bsrc) {
                    Ok(bmd) if bmd.file_type().is_symlink() => {
                        let _ = std::fs::remove_file(&bdst);
                        if let Err(e) = std::fs::read_link(&bsrc)
                            .and_then(|rel| std::os::unix::fs::symlink(rel, &bdst))
                        {
                            restore_errs.push(format!("{nm}:{e}"));
                        }
                    }
                    Ok(_) => {
                        if let Err(e) = unix_atomic_swap_regular_file(&bsrc, &bdst, nm) {
                            restore_errs.push(format!("{nm}:{e}"));
                        }
                    }
                    Err(e) => restore_errs.push(format!("{nm}:{e}")),
                }
            }
            #[cfg(not(unix))]
            {
                // Rename-if-locked rollback on Windows so locked bad binaries never block restoring backup!
                if std::fs::copy(&bsrc, &bdst).is_err() {
                    let bad_moved = target_dir.join(format!("{nm}.bad_swap_{tag_name}"));
                    let _ = std::fs::remove_file(&bad_moved);
                    let _ = std::fs::rename(&bdst, &bad_moved);
                    if let Err(e) = std::fs::copy(&bsrc, &bdst) {
                        restore_errs.push(format!("{nm}:{e}"));
                    } else {
                        let _ = std::fs::remove_file(&bad_moved);
                    }
                }
            }
        }
        if restore_errs.is_empty() {
            (true, "automatically rolled back all files from backup".to_string())
        } else {
            (false, format!("partial rollback errors [{}]", restore_errs.join(", ")))
        }
    };
    let written_files = match swap_staged_entries_into_dir(staged_bin_dir, target_dir, tag_name) {
        Ok(written) => written,
        Err(swap_err) => {
            let all_staged: Vec<String> = std::fs::read_dir(staged_bin_dir)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().to_string())
                .collect();
            let (rb_ok, rb) = rollback_from_backup(&all_staged);
            if rb_ok {
                return Ok(EngineUpgradeReport {
                    ok: false,
                    mode: "rolled_back".to_string(),
                    previous_build: prev_build,
                    target_tag: tag_name.to_string(),
                    target_build: prev_build.unwrap_or(0),
                    target_dir: target_dir.display().to_string(),
                    staged_dir: None,
                    backup_dir: Some(backup_dir.display().to_string()),
                    downloads_dir: None,
                    downloaded_archives: archive_names,
                    verified_sha256s: verified_hashes,
                    smoke_test_version: None,
                    rpc_server_present: has_rpc_server_binary(target_dir, os_family),
                    rolled_back: true,
                    message: format!("{swap_err} ({rb})"),
                });
            }
            return Err(format!("{swap_err} ({rb})"));
        }
    };
    // Remove obsolete `ggml-*.dll`/`.so*`/`.dylib` plugins from previous releases that were NOT
    // shipped in the new release (preventing stale backend ABI conflicts during `--list-devices`).
    for old_nm in &backed_up_names {
        if is_obsolete_ggml_plugin_library(old_nm)
            && !written_files.iter().any(|w| w.eq_ignore_ascii_case(old_nm))
        {
            let stale_p = target_dir.join(old_nm);
            if std::fs::remove_file(&stale_p).is_err() {
                let moved = target_dir.join(format!("{old_nm}.prev_swap_{tag_name}"));
                let _ = std::fs::rename(&stale_p, &moved);
            }
        }
    }
    let post_smoke = match run_post_swap_smoke_verification(
        target_dir,
        exe_name,
        os_family,
        backend,
        expected_build,
    ) {
        Ok(info) => info,
        Err(smoke_err) => {
            let (rb_ok, rb) = rollback_from_backup(&written_files);
            if rb_ok {
                return Ok(EngineUpgradeReport {
                    ok: false,
                    mode: "rolled_back".to_string(),
                    previous_build: prev_build,
                    target_tag: tag_name.to_string(),
                    target_build: prev_build.unwrap_or(0),
                    target_dir: target_dir.display().to_string(),
                    staged_dir: None,
                    backup_dir: Some(backup_dir.display().to_string()),
                    downloads_dir: None,
                    downloaded_archives: archive_names,
                    verified_sha256s: verified_hashes,
                    smoke_test_version: None,
                    rpc_server_present: has_rpc_server_binary(target_dir, os_family),
                    rolled_back: true,
                    message: format!(
                        "In-place {smoke_err}; {rb} (backup at '{}').",
                        backup_dir.display()
                    ),
                });
            }
            return Err(format!(
                "In-place {smoke_err}; {rb} (backup at '{}').",
                backup_dir.display()
            ));
        }
    };
    Ok(EngineUpgradeReport {
        ok: true,
        mode: "upgraded".to_string(),
        previous_build: prev_build,
        target_tag: tag_name.to_string(),
        target_build: post_smoke.build_number.unwrap_or(expected_build),
        target_dir: target_dir.display().to_string(),
        staged_dir: None,
        backup_dir: Some(backup_dir.display().to_string()),
        downloads_dir: None,
        downloaded_archives: archive_names,
        verified_sha256s: verified_hashes,
        smoke_test_version: Some(post_smoke.raw_version_line),
        rpc_server_present: has_rpc_server_binary(target_dir, os_family),
        rolled_back: false,
        message: format!(
            "Upgraded llama.cpp engine b{} -> {tag_name} cleanly in-place (SHA-256 verified + live smoke test passed; rpc_server_present={rpc_present}).",
            prev_build.map(|b| b.to_string()).unwrap_or_else(|| "none".into()),
        ),
    })
}

/// Scans `<target_dir.parent()>/.engine-upgrade-staging/*/extracted/` for a smoke-tested
/// `llama-server` build newer than `live_build`, enabling Studio to display a live
/// `STAGED & VERIFIED: b<N>` badge and activate it instantaneously.
pub fn inspect_staged_engine_build(
    target_dir: &Path,
    os_family: &str,
    live_build: Option<u64>,
) -> Option<StagedEngineBuildInfo> {
    let exe_name = if os_family.eq_ignore_ascii_case("windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let parent_dir = target_dir.parent().unwrap_or_else(|| Path::new("."));
    let staging_base = parent_dir.join(".engine-upgrade-staging");
    let entries = std::fs::read_dir(&staging_base).ok()?;
    let mut best: Option<StagedEngineBuildInfo> = None;
    for ent in entries.flatten() {
        let tag_dir = ent.path();
        if !ent.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let raw_dir_name = ent.file_name().to_string_lossy().to_string();
        let tag_name = raw_dir_name
            .split_once('-')
            .filter(|(head, _)| parse_llama_cpp_build_number(head).is_some())
            .map(|(head, _)| head.to_string())
            .unwrap_or(raw_dir_name);
        let extract_dir = tag_dir.join("extracted");
        if !std::fs::symlink_metadata(&extract_dir).is_ok_and(|m| m.is_dir()) {
            continue;
        }
        let Ok(staged_bin_dir) = resolve_extracted_bin_dir(&extract_dir, exe_name) else {
            continue;
        };
        // Discovery must never execute a staged binary to populate a status tile.
        let Some(bnum) = parse_llama_cpp_build_number(&tag_name) else { continue };
        let Some(backend) = ent.file_name().to_str()
            .and_then(|dir| dir.strip_prefix(&format!("{tag_name}-"))).map(str::to_owned)
        else { continue };
        if live_build.is_some_and(|cur| bnum <= cur)
            || !std::fs::symlink_metadata(staged_bin_dir.join(exe_name)).is_ok_and(|m| m.is_file())
            || verify_pre_staged_dir_integrity(&tag_dir, &tag_dir.join("downloads"), &staged_bin_dir,
                &tag_name, &backend, &[]).is_err()
        {
            continue;
        }
        if best.as_ref().is_none_or(|prev| bnum > prev.build_number) {
            best = Some(StagedEngineBuildInfo {
                tag_name,
                build_number: bnum,
                staged_dir: staged_bin_dir.display().to_string(),
                raw_version_line: format!("Staged manifest b{bnum}"),
                rpc_server_present: has_rpc_server_binary(&staged_bin_dir, os_family),
            });
        }
    }
    best
}

pub(super) fn has_rpc_server_binary(dir: &Path, os_family: &str) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if os_family.eq_ignore_ascii_case("windows") {
        dir.join("rpc-server.exe").is_file() || dir.join("ggml-rpc-server.exe").is_file()
    } else {
        dir.join("rpc-server").is_file() || dir.join("ggml-rpc-server").is_file()
    }
}

fn dir_contains_file_prefix(dir: &Path, prefix_lower: &str, suffix_lower: Option<&str>) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let Some(nm) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let low = nm.to_ascii_lowercase();
        if low.starts_with(prefix_lower)
            && suffix_lower.is_none_or(|suf| low.ends_with(suf))
        {
            return true;
        }
    }
    false
}

pub(super) fn has_existing_cuda_runtime(dir: &Path, os_family: &str, backend: &str) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let want_13 = backend.to_ascii_lowercase().contains("13");
    if os_family.eq_ignore_ascii_case("windows") {
        if want_13 {
            dir.join("cublas64_13.dll").is_file()
                && dir_contains_file_prefix(dir, "cudart64_13", Some(".dll"))
        } else {
            dir.join("cublas64_12.dll").is_file()
                && dir_contains_file_prefix(dir, "cudart64_12", Some(".dll"))
        }
    } else if want_13 {
        dir_contains_file_prefix(dir, "libcublas.so.13", None)
            && dir_contains_file_prefix(dir, "libcudart.so.13", None)
    } else {
        dir_contains_file_prefix(dir, "libcublas.so.12", None)
            && dir_contains_file_prefix(dir, "libcudart.so.12", None)
    }
}

#[cfg(test)]
mod hub_archive_match_tests {
    use super::*;

    #[test]
    fn hub_archive_matches_peer_allows_vulkan_fallback_for_rocm_sycl_cuda_with_strict_os_arch() {
        // ROCm on Linux x64 accepts Hub-relayed Vulkan fallback when upstream omits ubuntu-rocm.
        assert!(hub_archive_matches_peer(
            "llama-b13633-bin-ubuntu-vulkan-x64.tar.gz",
            "linux",
            "x86_64",
            "rocm"
        ));
        assert!(hub_archive_matches_peer(
            "llama-b13633-bin-win-vulkan-x64.zip",
            "windows",
            "x86_64",
            "rocm"
        ));
        // SYCL on Linux/Windows x64 accepts same-OS/arch Vulkan fallback.
        assert!(hub_archive_matches_peer(
            "llama-b13633-bin-ubuntu-vulkan-x64.tar.gz",
            "linux",
            "x86_64",
            "sycl"
        ));
        assert!(hub_archive_matches_peer(
            "llama-b13633-bin-win-vulkan-x64.zip",
            "windows",
            "x86_64",
            "sycl"
        ));
        // CUDA (cuda, cuda12, cuda13) accepts same-OS/arch Vulkan fallback (e.g. arm64 when cuda12 omitted).
        for bk in ["cuda", "cuda12", "cuda13", "cuda12_pascal"] {
            assert!(
                hub_archive_matches_peer(
                    "llama-b13633-bin-ubuntu-vulkan-arm64.tar.gz",
                    "linux",
                    "aarch64",
                    bk
                ),
                "backend={bk} must match same-OS/arch linux arm64 vulkan fallback"
            );
            assert!(
                hub_archive_matches_peer(
                    "llama-b13633-bin-win-vulkan-arm64.zip",
                    "windows",
                    "aarch64",
                    bk
                ),
                "backend={bk} must match same-OS/arch windows arm64 vulkan fallback"
            );
        }
        // Linux cudart companion archive matches Linux CUDA peers only.
        assert!(hub_archive_matches_peer(
            "cudart-llama-b13633-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "linux",
            "x86_64",
            "cuda12"
        ));
        assert!(!hub_archive_matches_peer(
            "cudart-llama-b13633-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "windows",
            "x86_64",
            "cuda12"
        ));
        assert!(!hub_archive_matches_peer(
            "cudart-llama-b13633-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "linux",
            "aarch64",
            "cuda12"
        ));

        // Strict OS + arch enforcement: cross-OS or cross-arch Vulkan archives MUST be rejected!
        assert!(!hub_archive_matches_peer(
            "llama-b13633-bin-win-vulkan-x64.zip",
            "linux",
            "x86_64",
            "rocm"
        ));
        assert!(!hub_archive_matches_peer(
            "llama-b13633-bin-ubuntu-vulkan-arm64.tar.gz",
            "linux",
            "x86_64",
            "rocm"
        ));
        assert!(!hub_archive_matches_peer(
            "llama-b13633-bin-ubuntu-vulkan-x64.tar.gz",
            "linux",
            "aarch64",
            "cuda12"
        ));
        assert!(!hub_archive_matches_peer(
            "llama-b13633-bin-ubuntu-vulkan-x64.tar.gz",
            "windows",
            "x86_64",
            "sycl"
        ));
        // Pascal CUDA 12 still strictly rejects CUDA 13 archives.
        assert!(!hub_archive_matches_peer(
            "llama-b13633-bin-ubuntu-cuda-13.5-x64.tar.gz",
            "linux",
            "x86_64",
            "cuda12_pascal"
        ));
        // ROCm / SYCL still reject CUDA archives.
        assert!(!hub_archive_matches_peer(
            "llama-b13633-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "linux",
            "x86_64",
            "rocm"
        ));
        assert!(!hub_archive_matches_peer(
            "llama-b13633-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "linux",
            "x86_64",
            "sycl"
        ));
    }
}
