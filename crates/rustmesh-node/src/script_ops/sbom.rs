//! Pure-Rust CycloneDX 1.5 Software Bill of Materials & Release Binary Provenance Generator
//! (`rustmesh-node sbom`).
//!
//! Parses `Cargo.lock` without external third-party tooling to emit a standards-compliant
//! CycloneDX 1.5 JSON SBOM (`pkg:cargo/<name>@<version>` PURLs + Crates.io SHA-256 checksums)
//! and optional SHA-256 + BLAKE3 binary provenance digests for built release artifacts.

use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{flag_value, has_flag};

const FALLBACK_PUBLIC_REPO_URL: &str = "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh";

pub(crate) fn resolve_repo_url_from_sources(
    explicit: Option<&str>,
    env_repo: Option<&str>,
    env_public_repo: Option<&str>,
    pkg_repo: &str,
) -> String {
    let raw = explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| env_repo.map(str::trim).filter(|s| !s.is_empty()))
        .or_else(|| env_public_repo.map(str::trim).filter(|s| !s.is_empty()))
        .or_else(|| {
            let trimmed = pkg_repo.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        })
        .unwrap_or(FALLBACK_PUBLIC_REPO_URL);
    raw.trim_end_matches('/').trim_end_matches(".git").to_string()
}

pub(crate) fn resolve_repo_url(explicit: Option<&str>) -> String {
    let env_repo = std::env::var("RUSTMESH_REPO_URL").ok();
    let env_public = std::env::var("RUSTMESH_PUBLIC_REPO_URL").ok();
    resolve_repo_url_from_sources(
        explicit,
        env_repo.as_deref(),
        env_public.as_deref(),
        env!("CARGO_PKG_REPOSITORY"),
    )
}

#[derive(Debug, Clone)]
pub struct LockedCargoPackage {
    pub name: String,
    pub version: String,
    pub source: Option<String>,
    pub checksum_sha256: Option<String>,
}

pub fn run_sbom_cli(args: &[String]) -> Result<(), String> {
    let lock_path = flag_value(args, "--cargo-lock")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("Cargo.lock"));
    let artifacts_dir = flag_value(args, "--artifacts-dir").map(PathBuf::from);
    let out_file = flag_value(args, "--out").map(PathBuf::from);
    let winget_zip = flag_value(args, "--winget-zip").map(PathBuf::from);
    let winget_out = flag_value(args, "--winget-out").map(PathBuf::from);
    let repo_url = flag_value(args, "--repo-url");
    let as_json = has_flag(args, "--json") || (out_file.is_none() && winget_out.is_none());

    if let (Some(ref zip_p), Some(ref yaml_out)) = (&winget_zip, &winget_out) {
        let (_sz, sha256_hex, _b3) = hash_file_sha256_and_blake3(zip_p)?;
        let ver = env!("CARGO_PKG_VERSION");
        let zip_name = zip_p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("rustmesh-windows-x86_64.zip");
        let yaml = render_winget_manifest_with_repo_url(ver, zip_name, &sha256_hex, repo_url.as_deref());
        if let Some(parent) = yaml_out.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating '{}': {e}", parent.display()))?;
            }
        }
        std::fs::write(yaml_out, yaml)
            .map_err(|e| format!("Failed writing winget manifest '{}': {e}", yaml_out.display()))?;
    }

    let lock_text = std::fs::read_to_string(&lock_path)
        .map_err(|e| format!("Failed reading '{}': {e}", lock_path.display()))?;
    let sbom = build_cyclonedx_15_sbom_with_repo_url(
        &lock_text,
        artifacts_dir.as_deref(),
        repo_url.as_deref(),
    );
    let pretty = serde_json::to_string_pretty(&sbom)
        .map_err(|e| format!("Failed serializing SBOM JSON: {e}"))?;

    if let Some(ref dest) = out_file {
        if let Some(parent) = dest.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating '{}': {e}", parent.display()))?;
            }
        }
        std::fs::write(dest, &pretty)
            .map_err(|e| format!("Failed writing SBOM '{}': {e}", dest.display()))?;
    }

    if as_json {
        println!("{pretty}");
    } else if let Some(dest) = out_file {
        let comp_count = sbom
            .get("components")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        println!(
            "CYCLONEDX_SBOM_OK: spec=1.5 components={comp_count} output='{}'",
            dest.display()
        );
    }
    Ok(())
}

pub fn parse_cargo_lock_packages(lock_text: &str) -> Vec<LockedCargoPackage> {
    let mut out = Vec::new();
    let mut in_pkg = false;
    let mut cur_name = String::new();
    let mut cur_ver = String::new();
    let mut cur_src: Option<String> = None;
    let mut cur_sum: Option<String> = None;

    let flush = |out: &mut Vec<LockedCargoPackage>,
                 name: &mut String,
                 ver: &mut String,
                 src: &mut Option<String>,
                 sum: &mut Option<String>| {
        if !name.is_empty() && !ver.is_empty() {
            out.push(LockedCargoPackage {
                name: std::mem::take(name),
                version: std::mem::take(ver),
                source: src.take(),
                checksum_sha256: sum.take(),
            });
        } else {
            name.clear();
            ver.clear();
            *src = None;
            *sum = None;
        }
    };

    for raw_line in lock_text.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            if in_pkg {
                flush(&mut out, &mut cur_name, &mut cur_ver, &mut cur_src, &mut cur_sum);
            }
            in_pkg = true;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if in_pkg {
                flush(&mut out, &mut cur_name, &mut cur_ver, &mut cur_src, &mut cur_sum);
            }
            in_pkg = false;
            continue;
        }
        if !in_pkg {
            continue;
        }
        if let Some(val) = parse_toml_quoted_kv(line, "name") {
            cur_name = val;
        } else if let Some(val) = parse_toml_quoted_kv(line, "version") {
            cur_ver = val;
        } else if let Some(val) = parse_toml_quoted_kv(line, "source") {
            cur_src = Some(val);
        } else if let Some(val) = parse_toml_quoted_kv(line, "checksum") {
            cur_sum = Some(val);
        }
    }
    if in_pkg {
        flush(&mut out, &mut cur_name, &mut cur_ver, &mut cur_src, &mut cur_sum);
    }
    out
}

fn parse_toml_quoted_kv(line: &str, key: &str) -> Option<String> {
    let rest = line.strip_prefix(key)?.trim_start();
    let val = rest.strip_prefix('=')?.trim();
    let inner = val.strip_prefix('"')?.strip_suffix('"')?;
    Some(inner.to_string())
}

#[cfg(test)]
pub fn build_cyclonedx_15_sbom(lock_text: &str, artifacts_dir: Option<&Path>) -> Value {
    build_cyclonedx_15_sbom_with_repo_url(lock_text, artifacts_dir, None)
}

pub fn build_cyclonedx_15_sbom_with_repo_url(
    lock_text: &str,
    artifacts_dir: Option<&Path>,
    repo_url: Option<&str>,
) -> Value {
    let pkgs = parse_cargo_lock_packages(lock_text);
    let mut components = Vec::with_capacity(pkgs.len() + 4);

    for p in &pkgs {
        let is_workspace = p.source.is_none();
        let purl = format!("pkg:cargo/{}@{}", p.name, p.version);
        let mut comp = json!({
            "type": if is_workspace { "application" } else { "library" },
            "bom-ref": purl,
            "name": p.name,
            "version": p.version,
            "purl": purl,
        });
        if let Some(ref sum) = p.checksum_sha256 {
            if let Some(obj) = comp.as_object_mut() {
                obj.insert(
                    "hashes".to_string(),
                    json!([{ "alg": "SHA-256", "content": sum }]),
                );
            }
        }
        components.push(comp);
    }

    let mut binary_attestations = Vec::new();
    if let Some(dir) = artifacts_dir.filter(|d| d.is_dir()) {
        let ext = if cfg!(target_os = "windows") { ".exe" } else { "" };
        for stem in [
            "rustmesh-daemon",
            "rustmesh-node",
            "rustmesh-studio",
            "rustmesh-tray",
        ] {
            let bin_name = format!("{stem}{ext}");
            let bin_path = dir.join(&bin_name);
            if let Ok((size_bytes, sha256_hex, blake3_hex)) = hash_file_sha256_and_blake3(&bin_path)
            {
                binary_attestations.push(json!({
                    "binary": bin_name,
                    "version": env!("CARGO_PKG_VERSION"),
                    "size_bytes": size_bytes,
                    "sha256": sha256_hex,
                    "blake3": blake3_hex,
                }));
            }
        }
    }

    json!({
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": rustmesh_core::utc_now(),
            "tools": [{
                "vendor": "RustMesh",
                "name": "rustmesh-node sbom",
                "version": env!("CARGO_PKG_VERSION"),
            }],
            "component": {
                "type": "application",
                "name": "rustmesh",
                "version": env!("CARGO_PKG_VERSION"),
                "licenses": [{ "license": { "id": "Apache-2.0" } }],
                "purl": format!("pkg:cargo/rustmesh@{}", env!("CARGO_PKG_VERSION")),
            },
            "properties": [
                { "name": "rustmesh:cargo_packages_total", "value": pkgs.len().to_string() },
                { "name": "rustmesh:binary_attestations_count", "value": binary_attestations.len().to_string() }
            ]
        },
        "components": components,
        "externalReferences": [
            {
                "type": "vcs",
                "url": resolve_repo_url(repo_url)
            }
        ],
        "x_rustmesh_binary_provenance": binary_attestations,
    })
}

fn hash_file_sha256_and_blake3(path: &Path) -> Result<(u64, String, String), String> {
    let mut f = std::fs::File::open(path)
        .map_err(|e| format!("open '{}' failed: {e}", path.display()))?;
    let mut sha = Sha256::new();
    let mut b3 = blake3::Hasher::new();
    let mut total = 0u64;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read '{}' failed: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        total += n as u64;
        sha.update(&buf[..n]);
        b3.update(&buf[..n]);
    }
    Ok((
        total,
        hex::encode(sha.finalize()),
        b3.finalize().to_hex().to_string(),
    ))
}

pub fn render_winget_manifest_with_repo_url(
    version: &str,
    archive_name: &str,
    sha256_hex: &str,
    repo_url_override: Option<&str>,
) -> String {
    let publisher = std::env::var("RUSTMESH_PUBLISHER")
        .unwrap_or_else(|_| "RustMesh Contributors".to_string());
    let repo_url = resolve_repo_url(repo_url_override);
    format!(
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.singleton.1.6.0.schema.json\n\
         PackageIdentifier: RustMesh.RustMesh\n\
         PackageVersion: {version}\n\
         PackageLocale: en-US\n\
         Publisher: {publisher}\n\
         PublisherUrl: {repo_url}\n\
         PackageName: RustMesh\n\
         PackageUrl: {repo_url}\n\
         License: Apache-2.0\n\
         LicenseUrl: {repo_url}/blob/main/LICENSE\n\
         ShortDescription: Zero-trust pure-Rust heterogeneous GPU compute mesh and native desktop Studio.\n\
         InstallerType: zip\n\
         NestedInstallerType: portable\n\
         Installers:\n\
           - Architecture: x64\n\
             NestedInstallerFiles:\n\
               - RelativeFilePath: rustmesh-daemon.exe\n\
                 PortableCommandAlias: rustmesh-daemon\n\
               - RelativeFilePath: rustmesh-node.exe\n\
                 PortableCommandAlias: rustmesh-node\n\
               - RelativeFilePath: rustmesh-studio.exe\n\
                 PortableCommandAlias: rustmesh-studio\n\
               - RelativeFilePath: rustmesh-tray.exe\n\
                 PortableCommandAlias: rustmesh-tray\n\
             InstallerUrl: {repo_url}/releases/download/v{version}/{archive_name}\n\
             InstallerSha256: {}\n\
         ManifestType: singleton\n\
         ManifestVersion: 1.6.0\n",
        sha256_hex.to_ascii_uppercase()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cyclonedx_15_sbom_parses_workspace_cargo_lock_with_valid_purls() {
        let lock_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("Cargo.lock");
        let lock_txt = std::fs::read_to_string(&lock_path).expect("workspace Cargo.lock");
        let sbom = build_cyclonedx_15_sbom(&lock_txt, None);
        assert_eq!(sbom["bomFormat"], "CycloneDX");
        assert_eq!(sbom["specVersion"], "1.5");
        let comps = sbom["components"].as_array().expect("components array");
        assert!(
            comps.len() >= 100,
            "expected >= 100 locked crates, got {}",
            comps.len()
        );
        assert!(comps.iter().any(|c| c["name"] == "rustmesh_daemon"));
        assert!(comps.iter().all(|c| {
            c["purl"]
                .as_str()
                .is_some_and(|p| p.starts_with("pkg:cargo/"))
        }));
        let vcs_url = sbom["externalReferences"][0]["url"]
            .as_str()
            .expect("vcs url");
        assert!(!vcs_url.contains("github.com/rustmesh/rustmesh"));
        assert!(vcs_url.starts_with("https://github.com/"));
    }

    #[test]
    fn resolve_repo_url_checks_both_env_vars_and_falls_back_to_cargo_pkg_repository() {
        assert_eq!(
            resolve_repo_url_from_sources(
                Some("https://github.com/Org/Explicit.git/"),
                Some("https://github.com/Org/RepoEnv"),
                Some("https://github.com/Org/PublicEnv"),
                "https://github.com/Org/PkgRepo",
            ),
            "https://github.com/Org/Explicit"
        );
        assert_eq!(
            resolve_repo_url_from_sources(
                None,
                Some("https://github.com/Org/RepoEnv/"),
                Some("https://github.com/Org/PublicEnv"),
                "https://github.com/Org/PkgRepo",
            ),
            "https://github.com/Org/RepoEnv"
        );
        assert_eq!(
            resolve_repo_url_from_sources(
                None,
                Some("   "),
                Some("https://github.com/Org/PublicEnv/"),
                "https://github.com/Org/PkgRepo",
            ),
            "https://github.com/Org/PublicEnv"
        );
        assert_eq!(
            resolve_repo_url_from_sources(None, None, None, "https://github.com/Org/PkgRepo/"),
            "https://github.com/Org/PkgRepo"
        );
        assert_eq!(
            resolve_repo_url_from_sources(None, None, None, ""),
            FALLBACK_PUBLIC_REPO_URL
        );
        assert!(!env!("CARGO_PKG_REPOSITORY").is_empty());
        let winget = render_winget_manifest_with_repo_url(
            "2.3.0",
            "rustmesh-v2.3.0-windows-x86_64.zip",
            "abcd1234",
            Some("https://github.com/Org/RustMesh"),
        );
        assert!(winget.contains("InstallerUrl: https://github.com/Org/RustMesh/releases/download/v2.3.0/rustmesh-v2.3.0-windows-x86_64.zip"));
        assert!(!winget.contains("github.com/rustmesh/rustmesh"));
    }
}
