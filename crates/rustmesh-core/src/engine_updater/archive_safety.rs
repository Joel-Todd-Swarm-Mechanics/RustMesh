//! Hub archive cache staging and Zip-Slip / Tar-Slip archive entry path validation & extraction.

use super::*;

/// Sanitizes a backend identifier into a safe filesystem slug for backend-keyed staging
/// directories (`<tag>-<backend_slug>`) so `cpu`, `cuda12`, `cuda13`, and `vulkan` never collide.
pub(super) fn sanitize_backend_staging_slug(backend: &str) -> String {
    let cleaned: String = backend
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(['_', '-']);
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Downloads a remote archive atomically via `<archive_path>.part` with hard curl timeouts,
/// verifies SHA-256 (when expected) BEFORE renaming into place, and deletes `.part` on failure.
pub(super) fn download_archive_atomic_verified(
    url: &str,
    asset_name: &str,
    archive_path: &Path,
    expected_sha256: Option<&str>,
) -> Result<String, String> {
    let part_path = PathBuf::from(format!("{}.part", archive_path.display()));
    let _ = std::fs::remove_file(&part_path);
    let mut dl = Command::new("curl");
    dl.args([
        "-fsSL",
        "--connect-timeout",
        "15",
        "--max-time",
        "600",
        "--speed-limit",
        "10240",
        "--speed-time",
        "30",
        "--retry",
        "4",
        "--retry-delay",
        "2",
        "-H",
        "User-Agent: RustMesh-Engine-Updater",
        "-o",
    ])
    .arg(&part_path)
    .arg(url)
    .stdin(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        dl.creation_flags(0x0800_0000);
    }
    let out = match dl.output() {
        Ok(o) => o,
        Err(e) => {
            let _ = std::fs::remove_file(&part_path);
            return Err(format!("Failed downloading '{asset_name}': {e}"));
        }
    };
    if !out.status.success() {
        let _ = std::fs::remove_file(&part_path);
        return Err(format!(
            "Download of '{asset_name}' failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let actual = match compute_file_sha256_hex(&part_path) {
        Ok(h) => h,
        Err(e) => {
            let _ = std::fs::remove_file(&part_path);
            return Err(e);
        }
    };
    if let Some(exp) = expected_sha256 {
        if !actual.eq_ignore_ascii_case(exp) {
            let _ = std::fs::remove_file(&part_path);
            return Err(format!(
                "SHA-256 verification FAILED for '{asset_name}': expected {exp}, got {actual}. Partial download deleted."
            ));
        }
    }
    if archive_path.exists() {
        let _ = std::fs::remove_file(archive_path);
    }
    if let Err(e) = std::fs::rename(&part_path, archive_path) {
        let _ = std::fs::remove_file(&part_path);
        return Err(format!(
            "Failed atomically committing downloaded archive '{}': {e}",
            archive_path.display()
        ));
    }
    Ok(actual)
}

/// Ensures the Hub's verified engine release archives exist locally on disk (even when the Hub
/// itself is already on `tag_name`) so air-gapped / Direct-Ethernet peers can pull them over
/// encrypted QUIC BBR without requiring outbound internet access!
pub fn ensure_hub_engine_archives_cached(
    target_dir: &Path,
    tag_name: &str,
    os_family: &str,
    arch: &str,
    backend: &str,
    include_cudart: bool,
) -> Result<(PathBuf, Vec<String>, Vec<String>), String> {
    let plan = fetch_and_select_llama_cpp_release_assets(
        Some(tag_name),
        os_family,
        arch,
        backend,
        include_cudart,
    )?;
    if !is_safe_single_filename(&plan.tag_name) {
        return Err(format!(
            "Unsafe release tag_name '{}' rejected before path construction.",
            plan.tag_name
        ));
    }
    let backend_slug = sanitize_backend_staging_slug(&plan.backend);
    let stage_key = format!("{}-{backend_slug}", plan.tag_name);
    if !is_safe_single_filename(&stage_key) {
        return Err(format!("Unsafe staging key '{stage_key}' rejected."));
    }
    let parent_dir = target_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let downloads_dir = parent_dir
        .join(".engine-upgrade-staging")
        .join(&stage_key)
        .join("downloads");
    std::fs::create_dir_all(&downloads_dir)
        .map_err(|e| format!("Failed creating cache dir '{}': {e}", downloads_dir.display()))?;

    let allow_unsigned = std::env::var("RUSTMESH_ALLOW_UNSIGNED_ENGINE_ARCHIVE").as_deref() == Ok("1");
    let mut names = Vec::new();
    let mut sha_pairs = Vec::new();
    for asset in &plan.assets {
        if !is_safe_single_filename(&asset.name) {
            return Err(format!(
                "Unsafe release asset filename '{}' rejected.",
                asset.name
            ));
        }
        let exp_sha = asset
            .expected_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit()));
        if exp_sha.is_none() && !allow_unsigned {
            return Err(format!(
                "MISSING_SHA256_DIGEST: release asset '{}' has no official SHA-256 digest; refusing unverified download.",
                asset.name
            ));
        }
        let archive_path = downloads_dir.join(&asset.name);
        let mut verified = false;
        if archive_path.is_file() {
            if let (Some(exp), Ok(actual)) = (
                exp_sha,
                compute_file_sha256_hex(&archive_path),
            ) {
                if actual.eq_ignore_ascii_case(exp) {
                    verified = true;
                    sha_pairs.push(format!("{}={actual}", asset.name));
                } else {
                    let _ = std::fs::remove_file(&archive_path);
                }
            }
        }
        if !verified {
            let actual = download_archive_atomic_verified(
                &asset.download_url,
                &asset.name,
                &archive_path,
                exp_sha,
            )?;
            sha_pairs.push(format!("{}={actual}", asset.name));
        }
        names.push(asset.name.clone());
    }
    Ok((downloads_dir, names, sha_pairs))
}

pub(super) fn copy_missing_cuda_runtime_files(src_dir: &Path, dst_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(src_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let lower = name.to_ascii_lowercase();
        let is_rt = lower.starts_with("cublas")
            || lower.starts_with("cudart")
            || lower.starts_with("libcublas")
            || lower.starts_with("libcudart")
            || lower.starts_with("vcruntime")
            || lower.starts_with("msvcp")
            || lower.starts_with("concrt");
        if is_rt {
            let src_path = entry.path();
            let dst = dst_dir.join(&name);
            #[cfg(unix)]
            if let Ok(md) = std::fs::symlink_metadata(&src_path) {
                if md.file_type().is_symlink() {
                    if let (Err(_), Ok(rel)) = (
                        std::fs::symlink_metadata(&dst),
                        std::fs::read_link(&src_path),
                    ) {
                        if !rel.is_absolute()
                            && is_safe_archive_entry_path(&rel.to_string_lossy())
                        {
                            let _ = std::os::unix::fs::symlink(&rel, &dst);
                        }
                    }
                    continue;
                }
            }
            if !dst.exists() && src_path.is_file() && std::fs::copy(&src_path, &dst).is_ok() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&dst, std::fs::Permissions::from_mode(0o755));
                }
            }
        }
    }
}

/// Returns `true` when `file_name` is an inference engine binary or Unix shared library
/// requiring `0o755` executable/loadable mode bits after extraction or atomic staging swap.
pub fn is_unix_engine_executable_or_shared_lib(file_name: &str) -> bool {
    let low = file_name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "llama-server"
            | "rpc-server"
            | "ggml-rpc-server"
            | "llama-cli"
            | "llama-bench"
            | "llama-mtmd-cli"
            | "llama-quantize"
    ) || low.ends_with(".so")
        || low.contains(".so.")
        || low.ends_with(".dylib")
}

#[cfg(target_os = "macos")]
pub(super) fn macos_adhoc_codesign_if_not_team_signed(path: &Path) -> Result<(), String> {
    let verify_ok = Command::new("codesign")
        .args(["--verify", "--strict"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if verify_ok {
        if let Ok(info) = Command::new("codesign")
            .args(["-dv"])
            .arg(path)
            .stdin(Stdio::null())
            .output()
        {
            let stderr_txt = String::from_utf8_lossy(&info.stderr);
            let has_team = stderr_txt.lines().any(|l| {
                let t = l.trim();
                t.starts_with("TeamIdentifier=") && t != "TeamIdentifier=not set"
            });
            if has_team {
                return Ok(());
            }
        }
    }
    let out = Command::new("codesign")
        .args(["--force", "--sign", "-"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| {
            format!(
                "MACOS_CODESIGN_FAILED: failed invoking `codesign` for '{}': {e}",
                path.display()
            )
        })?;
    if !out.status.success() {
        return Err(format!(
            "MACOS_CODESIGN_FAILED: `codesign --force --sign -` failed ({}) for '{}': {}",
            out.status,
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

pub(super) fn normalize_extracted_unix_tree(dest: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fn walk_collect_and_chmod(
            dir: &Path,
            dylibs: &mut Vec<PathBuf>,
            exes: &mut Vec<PathBuf>,
        ) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for ent in entries.flatten() {
                let p = ent.path();
                let Ok(md) = std::fs::symlink_metadata(&p) else {
                    continue;
                };
                if md.file_type().is_symlink() {
                    continue;
                }
                if md.is_dir() {
                    walk_collect_and_chmod(&p, dylibs, exes);
                } else if md.is_file() {
                    let fname = ent.file_name().to_string_lossy().to_string();
                    if is_unix_engine_executable_or_shared_lib(&fname) {
                        let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755));
                        if fname.to_ascii_lowercase().ends_with(".dylib") {
                            dylibs.push(p);
                        } else {
                            exes.push(p);
                        }
                    }
                }
            }
        }
        let mut dylib_files = Vec::new();
        let mut exe_files = Vec::new();
        walk_collect_and_chmod(dest, &mut dylib_files, &mut exe_files);
        #[cfg(target_os = "macos")]
        {
            let _ = Command::new("xattr")
                .args(["-dr", "com.apple.quarantine"])
                .arg(dest)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            // Sign Mach-O shared libraries (*.dylib) FIRST and engine executables SECOND so
            // pre-swap smoke tests and APFS directory renames never hit Apple Silicon amfid SIGKILL!
            for dylib in &dylib_files {
                macos_adhoc_codesign_if_not_team_signed(dylib)?;
            }
            for exe in &exe_files {
                macos_adhoc_codesign_if_not_team_signed(exe)?;
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (&dylib_files, &exe_files);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dest;
    }
    Ok(())
}

fn is_companion_lib_or_shader_filename(file_name: &str) -> bool {
    let low = file_name.trim().to_ascii_lowercase();
    low.ends_with(".dylib")
        || low.ends_with(".so")
        || low.contains(".so.")
        || low.ends_with(".metallib")
        || low.ends_with(".metal")
        || low == "ggml-common.h"
}

/// Co-locates companion Unix shared libraries (`*.dylib`, `*.so*`) and Metal shader resources
/// (`*.metallib`, `*.metal`, `ggml-common.h`) from sibling `lib/` or `share/` subdirectories
/// inside `extract_dir` into `staged_bin_dir` prior to smoke testing and atomic directory swap,
/// ensuring `@rpath` (`@executable_path`) and `GGML_METAL_PATH_RESOURCES` always resolve cleanly.
pub fn consolidate_unix_companion_libs_and_shaders(extract_dir: &Path, staged_bin_dir: &Path) {
    let _ = consolidate_unix_companion_libs_and_shaders_checked(extract_dir, staged_bin_dir);
}

pub(super) fn consolidate_unix_companion_libs_and_shaders_checked(
    extract_dir: &Path,
    staged_bin_dir: &Path,
) -> Result<(), String> {
    if !extract_dir.is_dir() || !staged_bin_dir.is_dir() {
        return Ok(());
    }
    fn collect_companions(
        dir: &Path,
        staged_bin_dir: &Path,
        regulars: &mut Vec<(PathBuf, String)>,
        symlinks: &mut Vec<(PathBuf, String)>,
    ) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for ent in entries.flatten() {
            let p = ent.path();
            let Ok(md) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            if md.is_dir() {
                collect_companions(&p, staged_bin_dir, regulars, symlinks);
                continue;
            }
            if p.parent() == Some(staged_bin_dir) {
                continue;
            }
            let fname = ent.file_name().to_string_lossy().to_string();
            if !is_companion_lib_or_shader_filename(&fname) {
                continue;
            }
            if md.file_type().is_symlink() {
                symlinks.push((p, fname));
            } else if md.file_type().is_file() {
                regulars.push((p, fname));
            }
        }
    }

    let mut regulars = Vec::new();
    let mut symlinks = Vec::new();
    collect_companions(extract_dir, staged_bin_dir, &mut regulars, &mut symlinks);
    if regulars.is_empty() && symlinks.is_empty() {
        return Ok(());
    }

    for (src, fname) in &regulars {
        let dst = staged_bin_dir.join(fname);
        if std::fs::symlink_metadata(&dst).is_err() && std::fs::copy(src, &dst).is_ok() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = if is_unix_engine_executable_or_shared_lib(fname) {
                    0o755
                } else {
                    0o644
                };
                let _ = std::fs::set_permissions(&dst, std::fs::Permissions::from_mode(mode));
            }
        }
    }

    #[cfg(unix)]
    if let Ok(canon_extract) = std::fs::canonicalize(extract_dir) {
        // Run two passes so multi-hop versioned SONAME/dylib symlink chains resolve cleanly.
        for _ in 0..2 {
            for (src, fname) in &symlinks {
                let dst = staged_bin_dir.join(fname);
                if std::fs::symlink_metadata(&dst).is_ok() {
                    continue;
                }
                let Ok(raw_rel) = std::fs::read_link(src) else {
                    continue;
                };
                if raw_rel.is_absolute() {
                    continue;
                }
                let Ok(resolved) = std::fs::canonicalize(src) else {
                    continue;
                };
                if !resolved.starts_with(&canon_extract) {
                    continue;
                }
                let Some(target_leaf) = raw_rel.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !is_safe_single_filename(target_leaf) {
                    continue;
                }
                if std::fs::symlink_metadata(staged_bin_dir.join(target_leaf)).is_ok() {
                    let _ = std::os::unix::fs::symlink(target_leaf, &dst);
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = symlinks;
    }

    normalize_extracted_unix_tree(staged_bin_dir)
}

/// Returns `true` iff `name` is a single safe normal path component with no path separators,
/// traversal segments, drive colons, NUL bytes, or control characters.
pub fn is_safe_single_filename(name: &str) -> bool {
    if name.is_empty()
        || name.trim() != name
        || name == "."
        || name == ".."
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.contains('\0')
        || name.chars().any(|c| c.is_control())
    {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(
        (comps.next(), comps.next()),
        (Some(std::path::Component::Normal(_)), None)
    )
}

/// Validates a staged Unix library alias without allowing directory traversal or executable aliases.
/// Every hop must name an adjacent shared library and end at a regular file in the same directory.
pub(super) fn validated_staged_library_symlink_target(
    staged_bin_dir: &Path,
    name: &str,
) -> Result<String, String> {
    let invalid = || format!("Unsafe staged library symlink '{name}'.");
    if !cfg!(unix)
        || !std::fs::symlink_metadata(staged_bin_dir).is_ok_and(|md| md.is_dir())
    {
        return Err(invalid());
    }
    let root = std::fs::canonicalize(staged_bin_dir).map_err(|_| invalid())?;
    let mut current = name.to_string();
    let mut visited = std::collections::BTreeSet::new();
    let mut first_target = None;
    for _ in 0..64 {
        let low = current.to_ascii_lowercase();
        if !is_safe_single_filename(&current)
            || !(low.ends_with(".dylib") || low.ends_with(".so") || low.contains(".so."))
            || !visited.insert(current.clone())
        {
            return Err(invalid());
        }
        let path = staged_bin_dir.join(&current);
        let md = std::fs::symlink_metadata(&path).map_err(|_| invalid())?;
        if md.file_type().is_symlink() {
            let target = std::fs::read_link(&path).map_err(|_| invalid())?;
            let target = target.to_str().ok_or_else(invalid)?.to_string();
            if !is_safe_single_filename(&target) {
                return Err(invalid());
            }
            first_target.get_or_insert_with(|| target.clone());
            current = target;
        } else if md.is_file()
            && std::fs::canonicalize(&path).is_ok_and(|resolved| resolved == root.join(&current))
        {
            return first_target.ok_or_else(invalid);
        } else {
            return Err(invalid());
        }
    }
    Err(invalid())
}

/// Returns `true` only if an archive member path is strictly relative and free of `..`,
/// Windows trailing-dot/space segments, leading slashes, or drive prefixes.
pub fn is_safe_archive_entry_path(entry: &str) -> bool {
    let t = entry.trim();
    if t.is_empty()
        || t.starts_with('/')
        || t.starts_with('\\')
        || t.contains(':')
        || t.contains(" -> ")
        || t.contains(" link to ")
        || t.chars().any(|c| c.is_control())
    {
        return false;
    }
    !t.split(['/', '\\']).any(|seg| {
        let s = seg.trim_end_matches([' ', '.']);
        seg == ".." || s == ".." || seg.chars().all(|c| c == '.') && seg.len() >= 2
    })
}

fn verify_extracted_tree_containment(dest: &Path) -> Result<(), String> {
    let canon_dest = std::fs::canonicalize(dest)
        .map_err(|e| format!("Failed canonicalizing extract root '{}': {e}", dest.display()))?;
    fn walk_check(root_canon: &Path, dir: &Path) -> Result<(), String> {
        let entries = std::fs::read_dir(dir)
            .map_err(|e| format!("Failed reading extracted dir '{}': {e}", dir.display()))?;
        for ent in entries {
            let ent = ent.map_err(|e| format!("Extracted entry read error: {e}"))?;
            let p = ent.path();
            let md = std::fs::symlink_metadata(&p)
                .map_err(|e| format!("Failed inspecting extracted '{}': {e}", p.display()))?;
            if md.file_type().is_symlink() {
                // Allow purely relative intra-directory shared-library `.so` symlinks on Unix ONLY if
                // their resolved target canonicalizes strictly inside `root_canon`; delete & fail on escape!
                match std::fs::canonicalize(&p) {
                    Ok(target_canon) if target_canon.starts_with(root_canon) => {}
                    _ => {
                        let _ = std::fs::remove_dir_all(root_canon);
                        return Err(format!(
                            "ARCHIVE_SYMLINK_ESCAPE_BLOCKED: extracted symlink '{}' points outside staging dir",
                            p.display()
                        ));
                    }
                }
                continue;
            }
            let p_canon = std::fs::canonicalize(&p)
                .map_err(|e| format!("Failed canonicalizing extracted '{}': {e}", p.display()))?;
            if !p_canon.starts_with(root_canon) {
                let _ = std::fs::remove_dir_all(root_canon);
                return Err(format!(
                    "ARCHIVE_CONTAINMENT_VIOLATION: '{}' escaped staging root '{}'",
                    p_canon.display(),
                    root_canon.display()
                ));
            }
            if md.is_dir() {
                walk_check(root_canon, &p)?;
            }
        }
        Ok(())
    }
    walk_check(&canon_dest, dest)
}

/// Pure-Rust ZIP Central Directory inspector (supports standard ZIP & ZIP64 EOCD).
/// Verifies every entry path against Zip-Slip (`../`, leading `/`, drive prefixes) AND rejects
/// Unix symlinks (`S_IFLNK = 0o120000`) and special device/FIFO/socket entries BEFORE extraction.
pub(super) fn verify_zip_central_directory_entries(archive: &Path) -> Result<(), String> {
    use std::io::{Seek, SeekFrom};

    let mut f = File::open(archive)
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: cannot open zip '{}': {e}", archive.display()))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: metadata failed for '{}': {e}", archive.display()))?
        .len();
    if file_len < 22 {
        return Err(format!("ARCHIVE_INSPECTION_FAILED: '{}' is too small to be a valid ZIP archive.", archive.display()));
    }
    let tail_len = file_len.min(65_557) as usize;
    let tail_start = file_len - (tail_len as u64);
    f.seek(SeekFrom::Start(tail_start))
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: seek failed on '{}': {e}", archive.display()))?;
    let mut tail = vec![0u8; tail_len];
    f.read_exact(&mut tail)
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: read tail failed on '{}': {e}", archive.display()))?;

    // Locate End of Central Directory record (`PK\x05\x06`) scanning backwards.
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
        return Err(format!("ARCHIVE_INSPECTION_FAILED: '{}' lacks a valid ZIP End-of-Central-Directory record.", archive.display()));
    };
    let eocd = &tail[ep..];
    let mut total_entries = u16::from_le_bytes([eocd[10], eocd[11]]) as u64;
    let mut cd_size = u32::from_le_bytes([eocd[12], eocd[13], eocd[14], eocd[15]]) as u64;
    let mut cd_offset = u32::from_le_bytes([eocd[16], eocd[17], eocd[18], eocd[19]]) as u64;

    // ZIP64 EOCD Locator (`PK\x06\x07`, 20 bytes immediately preceding EOCD)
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
        return Err(format!("ARCHIVE_EMPTY: '{}' contained zero entries.", archive.display()));
    }
    const MAX_CD_BYTES: u64 = 64 * 1024 * 1024;
    if cd_size > MAX_CD_BYTES || cd_offset.saturating_add(cd_size) > file_len {
        return Err(format!(
            "ARCHIVE_INSPECTION_FAILED: ZIP Central Directory bounds invalid in '{}'.",
            archive.display()
        ));
    }

    f.seek(SeekFrom::Start(cd_offset))
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: CD seek failed on '{}': {e}", archive.display()))?;
    let mut cd_buf = vec![0u8; cd_size as usize];
    f.read_exact(&mut cd_buf)
        .map_err(|e| format!("ARCHIVE_INSPECTION_FAILED: CD read failed on '{}': {e}", archive.display()))?;

    let mut pos = 0usize;
    let mut seen_entries = 0u64;
    while pos < cd_buf.len() {
        if pos + 46 > cd_buf.len() || &cd_buf[pos..pos + 4] != b"PK\x01\x02" {
            return Err(format!(
                "ARCHIVE_INSPECTION_FAILED: corrupt ZIP Central Directory entry at offset {pos} in '{}'.",
                archive.display()
            ));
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
            .ok_or_else(|| format!("ARCHIVE_INSPECTION_FAILED: integer overflow in ZIP entry in '{}'.", archive.display()))?;
        if next_pos > cd_buf.len() {
            return Err(format!("ARCHIVE_INSPECTION_FAILED: truncated ZIP entry in '{}'.", archive.display()));
        }
        let name_str = String::from_utf8_lossy(&cd_buf[name_start..name_start + fname_len]);
        if !is_safe_archive_entry_path(&name_str) {
            return Err(format!(
                "ARCHIVE_PATH_TRAVERSAL_BLOCKED: unsafe zip entry '{name_str}' in '{}'",
                archive.display()
            ));
        }
        // Inspect Unix file mode bits stored in high 16 bits of external attributes (Unix=3, macOS=19, or any non-zero POSIX mode).
        let unix_mode = (ext_attrs >> 16) as u16;
        let file_type = unix_mode & 0xF000;
        if matches!(os_made_by, 3 | 19) || file_type != 0 {
            if file_type == 0xA000 {
                return Err(format!(
                    "ARCHIVE_SYMLINK_ESCAPE_BLOCKED: symlink entry '{name_str}' rejected inside ZIP '{}'",
                    archive.display()
                ));
            }
            if matches!(file_type, 0x1000 | 0x2000 | 0x6000 | 0xC000) {
                return Err(format!(
                    "ARCHIVE_UNSAFE_ENTRY_TYPE: non-regular special entry '{name_str}' rejected inside ZIP '{}'",
                    archive.display()
                ));
            }
        }
        seen_entries = seen_entries.saturating_add(1);
        pos = next_pos;
    }
    if seen_entries == 0 {
        return Err(format!("ARCHIVE_EMPTY: '{}' contained zero entries.", archive.display()));
    }
    Ok(())
}

pub(super) fn verify_archive_entries_before_extract(archive: &Path, is_zip: bool) -> Result<(), String> {
    if is_zip {
        verify_zip_central_directory_entries(archive)?;
        #[cfg(target_os = "linux")]
        {
            // Secondary cross-check with `unzip -Z -l` on Linux to reject any symlink (`l`) mode bit.
            let out = Command::new("unzip")
                .args(["-Z", "-l"])
                .arg(archive)
                .stdin(Stdio::null())
                .output()
                .map_err(|e| {
                    format!(
                        "ARCHIVE_INSPECTION_FAILED: `unzip -Z -l` is required to pre-verify '{}' on Linux: {e}",
                        archive.display()
                    )
                })?;
            if !out.status.success() {
                return Err(format!(
                    "ARCHIVE_INSPECTION_FAILED: `unzip -Z -l` rejected '{}' ({}): {}",
                    archive.display(),
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let l = line.trim_start();
                if l.starts_with('l') && l.len() >= 10 && l.as_bytes()[1..10].iter().all(|b| matches!(b, b'r' | b'w' | b'x' | b'-' | b's' | b'S' | b't' | b'T')) {
                    return Err(format!(
                        "ARCHIVE_SYMLINK_ESCAPE_BLOCKED: `unzip -Z -l` detected symlink '{l}' in '{}'",
                        archive.display()
                    ));
                }
            }
        }
        return Ok(());
    }
    let canon_archive = canonical_tar_archive_path(archive)?;
    let mut list_cmd = Command::new("tar");
    #[cfg(target_os = "linux")]
    {
        list_cmd.arg("--force-local");
    }
    list_cmd.arg("-tf").arg(&canon_archive).stdin(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        list_cmd.creation_flags(0x0800_0000);
    }
    let out = list_cmd.output().map_err(|e| {
        format!(
            "ARCHIVE_INSPECTION_FAILED: `tar -tf` failed to pre-verify '{}': {e}",
            archive.display()
        )
    })?;
    if !out.status.success() {
        return Err(format!(
            "ARCHIVE_INSPECTION_FAILED: `tar -tf` rejected '{}' ({}): {}",
            archive.display(),
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let listing = String::from_utf8_lossy(&out.stdout);
    let mut saw_entry = false;
    let mut listed_entries: Vec<String> = Vec::new();
    for line in listing.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        saw_entry = true;
        if !is_safe_archive_entry_path(trimmed) {
            return Err(format!(
                "ARCHIVE_PATH_TRAVERSAL_BLOCKED: unsafe tar entry '{trimmed}' in '{}'",
                archive.display()
            ));
        }
        listed_entries.push(trimmed.trim_start_matches("./").trim_end_matches('/').to_string());
    }
    if !saw_entry {
        return Err(format!("ARCHIVE_EMPTY: '{}' contained zero entries.", archive.display()));
    }
    // Fail-closed verbose `tar -tvf` inspection to block hardlinks, device nodes, out-of-tree symlinks,
    // and symlink-chain directory traversal BEFORE extracting a single byte!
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
    let tv_out = tv_cmd.output().map_err(|e| {
        format!(
            "ARCHIVE_INSPECTION_FAILED: `tar -tvf` failed to inspect '{}': {e}",
            archive.display()
        )
    })?;
    if !tv_out.status.success() {
        return Err(format!(
            "ARCHIVE_INSPECTION_FAILED: `tar -tvf` rejected '{}' ({}): {}",
            archive.display(),
            tv_out.status,
            String::from_utf8_lossy(&tv_out.stderr).trim()
        ));
    }
    let tv_txt = String::from_utf8_lossy(&tv_out.stdout);
    let mut declared_symlink_paths: Vec<String> = Vec::new();
    for line in tv_txt.lines() {
        let l = line.trim_start();
        let Some(first) = l.chars().next() else {
            continue;
        };
        if matches!(first, 'h' | 'c' | 'b' | 'p' | 's' | 'D') {
            return Err(format!(
                "ARCHIVE_UNSAFE_ENTRY_TYPE: blocked non-regular entry '{l}' in '{}'",
                archive.display()
            ));
        }
        if first == 'l' {
            let Some((lhs, link_target)) = l.rsplit_once(" -> ") else {
                return Err(format!(
                    "ARCHIVE_SYMLINK_ESCAPE_BLOCKED: malformed symlink entry '{l}' in '{}'",
                    archive.display()
                ));
            };
            let target_clean = link_target.trim();
            if !is_safe_archive_entry_path(target_clean) {
                return Err(format!(
                    "ARCHIVE_SYMLINK_ESCAPE_BLOCKED: unsafe symlink target '{target_clean}' in '{}'",
                    archive.display()
                ));
            }
            if let Some(norm) = parse_tar_tv_symlink_name(lhs, &listed_entries) {
                declared_symlink_paths.push(norm);
            }
        }
    }
    // Block symlink-chain extraction (e.g., archive declares symlink `sub/link -> ...` then writes `sub/link/payload`).
    if !declared_symlink_paths.is_empty() {
        for entry in &listed_entries {
            for sym in &declared_symlink_paths {
                let prefix = format!("{sym}/");
                if entry.starts_with(&prefix) {
                    return Err(format!(
                        "ARCHIVE_SYMLINK_CHAIN_BLOCKED: entry '{entry}' traverses through symlink '{sym}' in '{}'",
                        archive.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(super) fn extract_archive_native(archive: &Path, dest: &Path) -> Result<(), String> {
    let is_zip = archive
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"));
    verify_archive_entries_before_extract(archive, is_zip)?;
    #[cfg(target_os = "linux")]
    if is_zip {
        // Linux ships GNU tar, which cannot extract .zip archives (unlike Windows/macOS BSD tar).
        let out = Command::new("unzip")
            .arg("-o")
            .arg("-q")
            .arg(archive)
            .arg("-d")
            .arg(dest)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("Failed invoking `unzip` for '{}': {e}", archive.display()))?;
        if !out.status.success() {
            return Err(format!(
                "unzip extraction failed for '{}': {}",
                archive.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        verify_extracted_tree_containment(dest)?;
        normalize_extracted_unix_tree(dest)?;
        return Ok(());
    }
    let _ = is_zip;
    let canon_archive = canonical_tar_archive_path(archive)?;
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
        .map_err(|e| format!("Failed invoking native tar to extract '{}': {e}", archive.display()))?;
    if !out.status.success() {
        return Err(format!(
            "tar extraction failed for '{}': {}",
            archive.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    verify_extracted_tree_containment(dest)?;
    normalize_extracted_unix_tree(dest)?;
    Ok(())
}

fn canonical_tar_archive_path(archive: &Path) -> Result<PathBuf, String> {
    let canon = std::fs::canonicalize(archive).map_err(|e| {
        format!(
            "ARCHIVE_INSPECTION_FAILED: failed canonicalizing archive path '{}': {e}",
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

fn tokenize_with_spans(s: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let bytes = s.as_bytes();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        out.push((start, i, &s[start..i]));
    }
    out
}

fn is_iso_date_tok(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
}

fn is_time_tok(tok: &str) -> bool {
    let b = tok.as_bytes();
    (b.len() == 5
        && b[2] == b':'
        && b[0..2].iter().all(u8::is_ascii_digit)
        && b[3..5].iter().all(u8::is_ascii_digit))
        || (b.len() == 8
            && b[2] == b':'
            && b[5] == b':'
            && b[0..2].iter().all(u8::is_ascii_digit)
            && b[3..5].iter().all(u8::is_ascii_digit)
            && b[6..8].iter().all(u8::is_ascii_digit))
}

fn is_four_digit_year_tok(tok: &str) -> bool {
    tok.len() == 4 && tok.bytes().all(|b| b.is_ascii_digit())
}

pub(super) fn parse_tar_tv_symlink_name(lhs: &str, listed_entries: &[String]) -> Option<String> {
    let lhs_trimmed = lhs.trim_end();
    if !listed_entries.is_empty() {
        let mut best: Option<&str> = None;
        for entry in listed_entries {
            if entry.is_empty() {
                continue;
            }
            for prefix in ["", "./"] {
                let needle = format!("{prefix}{entry}");
                if let Some(before) = lhs_trimmed.strip_suffix(&needle) {
                    if before.ends_with(char::is_whitespace)
                        && best.is_none_or(|prev| entry.len() > prev.len())
                    {
                        best = Some(entry.as_str());
                    }
                }
            }
        }
        if let Some(matched) = best {
            return Some(matched.to_string());
        }
    }
    let toks = tokenize_with_spans(lhs_trimmed);
    let raw_name = if toks.len() >= 6 && is_iso_date_tok(toks[3].2) && is_time_tok(toks[4].2) {
        lhs_trimmed[toks[4].1..].trim_start()
    } else if toks.len() >= 9
        && toks[1].2.bytes().all(|b| b.is_ascii_digit())
        && toks[4].2.bytes().all(|b| b.is_ascii_digit())
        && (is_time_tok(toks[7].2) || is_four_digit_year_tok(toks[7].2))
    {
        lhs_trimmed[toks[7].1..].trim_start()
    } else {
        lhs_trimmed.split_whitespace().last().unwrap_or("")
    };
    let norm = raw_name
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_string();
    if norm.is_empty() {
        None
    } else {
        Some(norm)
    }
}

pub(super) fn resolve_extracted_bin_dir(extract_dir: &Path, exe_name: &str) -> Result<PathBuf, String> {
    fn search_depth(dir: &Path, exe_name: &str, depth: usize, max_depth: usize) -> Option<PathBuf> {
        if dir.join(exe_name).is_file() {
            return Some(dir.to_path_buf());
        }
        if depth >= max_depth {
            return None;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return None;
        };
        let mut subdirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                std::fs::symlink_metadata(p)
                    .map(|m| m.is_dir() && !m.file_type().is_symlink())
                    .unwrap_or(false)
            })
            .collect();
        // Prefer `bin/` directories first for deterministic resolution.
        subdirs.sort_by_key(|p| {
            let is_bin = p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"));
            (!is_bin, p.clone())
        });
        for sub in subdirs {
            if let Some(found) = search_depth(&sub, exe_name, depth + 1, max_depth) {
                return Some(found);
            }
        }
        None
    }
    // Depth 3 covers `extract_dir`, `extract_dir/*`, `extract_dir/*/*`, and `extract_dir/*/*/bin`.
    if let Some(found) = search_depth(extract_dir, exe_name, 0, 3) {
        return Ok(found);
    }
    Err(format!(
        "Extracted archive under '{}' did not contain '{exe_name}' (searched up to depth 3).",
        extract_dir.display()
    ))
}

