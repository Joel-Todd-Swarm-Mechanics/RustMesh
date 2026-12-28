use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use rustmesh_core::{
    plan_live_disaggregated_handoff, utc_now,
};
use rustmesh_net::{compute_file_blake3, now_epoch_s};
use serde_json::{json, Value};

use crate::{build_live_parallax_candidates, verify_optional_api_key, DaemonState};

static OTA_IN_FLIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct OtaInFlightGuard;
impl OtaInFlightGuard {
    fn try_acquire() -> Option<Self> {
        OTA_IN_FLIGHT
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            )
            .ok()
            .map(|_| Self)
    }
}
impl Drop for OtaInFlightGuard {
    fn drop(&mut self) {
        OTA_IN_FLIGHT.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Pure 64-bit executable magic & machine/cputype validator for cross-OS OTA binary safety.
/// Recognizes:
/// - Windows PE (`MZ` + `PE\0\0` + COFF machine `0x8664`/`0xAA64` + `!(Characteristics & 0x2000)` rejecting DLLs)
/// - Linux ELF (`\x7fELF` + `EI_CLASS == 2` + `e_type` in `ET_EXEC`/`ET_DYN` + `e_machine` `62`/`183`)
/// - macOS Mach-O (`0xFEEDFACF` / `0xCFFAEDFE` `cputype` `0x01000007`/`0x0100000C`,
///   or Universal Fat `0xCAFEBABE`/`0xBEBAFECA` with `nfat_arch` in `1..=16`, rejecting Java `.class` files)
pub fn detect_executable_platform(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    // 1. ELF (`\x7fELF`): require 64-bit (`EI_CLASS == 2`) and executable/PIE (`ET_EXEC=2` | `ET_DYN=3`)
    if bytes.len() >= 20 && &bytes[0..4] == b"\x7fELF" {
        if bytes[4] != 2 {
            return None;
        }
        let (e_type, e_machine) = match bytes[5] {
            1 => (
                u16::from_le_bytes([bytes[16], bytes[17]]),
                u16::from_le_bytes([bytes[18], bytes[19]]),
            ),
            2 => (
                u16::from_be_bytes([bytes[16], bytes[17]]),
                u16::from_be_bytes([bytes[18], bytes[19]]),
            ),
            _ => return None,
        };
        if !matches!(e_type, 2 | 3) {
            return None;
        }
        return match e_machine {
            62 => Some(("linux", "x86_64")),
            183 => Some(("linux", "aarch64")),
            _ => None,
        };
    }

    // 2. Windows PE (`MZ` + `e_lfanew` -> `PE\0\0` + COFF machine + reject `IMAGE_FILE_DLL` `0x2000`)
    if bytes.len() >= 64 && &bytes[0..2] == b"MZ" {
        let pe_off = u32::from_le_bytes([bytes[0x3C], bytes[0x3D], bytes[0x3E], bytes[0x3F]]) as usize;
        if let Some(end) = pe_off.checked_add(24) {
            if end <= bytes.len() && &bytes[pe_off..pe_off + 4] == b"PE\0\0" {
                let characteristics = u16::from_le_bytes([bytes[pe_off + 22], bytes[pe_off + 23]]);
                if (characteristics & 0x2000) != 0 {
                    return None;
                }
                let machine = u16::from_le_bytes([bytes[pe_off + 4], bytes[pe_off + 5]]);
                return match machine {
                    0x8664 => Some(("windows", "x86_64")),
                    0xAA64 => Some(("windows", "aarch64")),
                    _ => None,
                };
            }
        }
        return None;
    }

    // 3. macOS Mach-O 64-bit (`MH_MAGIC_64` / `MH_CIGAM_64`) & Universal Fat (`FAT_MAGIC` with 1..=16 slices)
    if bytes.len() >= 8 {
        if bytes[0..4] == [0xCF, 0xFA, 0xED, 0xFE] {
            let cputype = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            return match cputype {
                0x0100_0007 => Some(("macos", "x86_64")),
                0x0100_000C => Some(("macos", "aarch64")),
                _ => None,
            };
        }
        if bytes[0..4] == [0xFE, 0xED, 0xFA, 0xCF] {
            let cputype = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            return match cputype {
                0x0100_0007 => Some(("macos", "x86_64")),
                0x0100_000C => Some(("macos", "aarch64")),
                _ => None,
            };
        }
        if bytes[0..4] == [0xCA, 0xFE, 0xBA, 0xBE] {
            let nfat = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            // Real Universal Fat Mach-O binaries contain 1..=16 slices (Java .class files have major_ver >= 45).
            if (1..=16).contains(&nfat) {
                return Some(("macos", "universal"));
            }
        }
        if bytes[0..4] == [0xBE, 0xBA, 0xFE, 0xCA] {
            let nfat = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            if (1..=16).contains(&nfat) {
                return Some(("macos", "universal"));
            }
        }
    }

    None
}

fn is_allowed_ota_binary_filename(fname_lower: &str) -> bool {
    if !fname_lower.starts_with("rustmesh-node") {
        return false;
    }
    if fname_lower.contains(".old.") {
        return false;
    }
    const FORBIDDEN_SUFFIXES: &[&str] = &[
        ".prev",
        ".dll",
        ".sh",
        ".ps1",
        ".bat",
        ".cmd",
        ".txt",
        ".json",
        ".sig",
        ".blake3",
        ".sha256",
        ".staged",
        ".rejected",
    ];
    !FORBIDDEN_SUFFIXES.iter().any(|s| fname_lower.ends_with(s))
}

fn normalize_ota_os(raw: &str) -> &'static str {
    let low = raw.trim().to_ascii_lowercase();
    if low.starts_with("win") {
        "windows"
    } else if low.starts_with("mac") || low.contains("darwin") || low == "osx" {
        "macos"
    } else {
        "linux"
    }
}

fn normalize_ota_arch(raw: &str) -> &'static str {
    let low = raw.trim().to_ascii_lowercase();
    if low == "arm64" || low == "aarch64" {
        "aarch64"
    } else {
        "x86_64"
    }
}

/// Groups target peer IDs by normalized `(os, arch)` tuple so heterogeneous Windows + Linux + macOS
/// fleets receive their exact matching signed `rustmesh-node` binary in a single `node_id: "all"` push.
fn group_ota_targets_by_platform(
    peers: &[(&str, &str, &str)],
    filter_os: Option<&str>,
    filter_arch: Option<&str>,
) -> std::collections::BTreeMap<(&'static str, &'static str), Vec<String>> {
    let want_os = filter_os.map(normalize_ota_os);
    let want_arch = filter_arch.map(normalize_ota_arch);
    let mut groups: std::collections::BTreeMap<(&'static str, &'static str), Vec<String>> =
        std::collections::BTreeMap::new();
    for &(nid, raw_os, raw_arch) in peers {
        let norm_os = normalize_ota_os(raw_os);
        let norm_arch = normalize_ota_arch(raw_arch);
        if want_os.is_some_and(|w| w != norm_os) || want_arch.is_some_and(|w| w != norm_arch) {
            continue;
        }
        groups
            .entry((norm_os, norm_arch))
            .or_default()
            .push(nid.to_string());
    }
    groups
}

fn validate_ota_binary_for_target(
    binary_path: &std::path::Path,
    target_os: &str,
    target_arch: &str,
) -> Result<(&'static str, &'static str), String> {
    use std::io::Read;
    let mut f = std::fs::File::open(binary_path)
        .map_err(|e| format!("Failed opening update binary '{}': {e}", binary_path.display()))?;
    let mut header = [0u8; 4096];
    let n = f
        .read(&mut header)
        .map_err(|e| format!("Failed reading executable header '{}': {e}", binary_path.display()))?;
    let Some((bin_os, bin_arch)) = detect_executable_platform(&header[..n]) else {
        return Err(format!(
            "INVALID_EXECUTABLE_HEADER: '{}' is not a valid 64-bit PE, ELF, or Mach-O executable.",
            binary_path.display()
        ));
    };
    let want_os = normalize_ota_os(target_os);
    let want_arch = normalize_ota_arch(target_arch);
    let os_ok = bin_os == want_os;
    let arch_ok = bin_arch == want_arch
        || (bin_os == "macos"
            && bin_arch == "universal"
            && matches!(want_arch, "x86_64" | "aarch64"));
    if !os_ok || !arch_ok {
        return Err(format!(
            "BINARY_PLATFORM_MISMATCH: target requires {want_os}/{want_arch}, but '{}' header is {bin_os}/{bin_arch}.",
            binary_path.display()
        ));
    }
    Ok((bin_os, bin_arch))
}

fn collect_ota_allowed_and_staging_roots() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut push_canon = |p: PathBuf| {
        if let Ok(c) = std::fs::canonicalize(&p) {
            if !roots.contains(&c) {
                roots.push(c);
            }
        }
    };
    if let Ok(extra_dir) = std::env::var("RUSTMESH_OTA_RELEASE_DIR") {
        let trimmed = extra_dir.trim();
        if !trimmed.is_empty() {
            push_canon(PathBuf::from(trimmed));
        }
    }
    if let Ok(inst_dir) = std::env::var("RUSTMESH_INSTALL_DIR") {
        let trimmed = inst_dir.trim();
        if !trimmed.is_empty() {
            let base = PathBuf::from(trimmed);
            push_canon(base.join("releases"));
            push_canon(base.join("usb-kit"));
            push_canon(base.join("bin"));
        }
    }
    let rt_root = crate::runtime_dir_path();
    push_canon(rt_root.join("releases"));
    push_canon(rt_root.join("usb-kit"));
    if let Some(parent) = rt_root.parent() {
        push_canon(parent.join("releases"));
        push_canon(parent.join("usb-kit"));
        push_canon(parent.join("bin"));
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            push_canon(dir.join("releases"));
            push_canon(dir.join("usb-kit"));
            if let Some(parent) = dir.parent() {
                push_canon(parent.join("releases"));
                push_canon(parent.join("usb-kit"));
                push_canon(parent.join("bin"));
            }
            push_canon(dir.to_path_buf());
        }
    }
    roots
}

fn candidate_matches_ota_platform(
    path: &std::path::Path,
    want_os: &str,
    want_arch: &str,
) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut header = [0u8; 4096];
    let Ok(n) = f.read(&mut header) else {
        return false;
    };
    let Some((bin_os, bin_arch)) = detect_executable_platform(&header[..n]) else {
        return false;
    };
    bin_os == want_os
        && (bin_arch == want_arch
            || (bin_os == "macos"
                && bin_arch == "universal"
                && matches!(want_arch, "x86_64" | "aarch64")))
}

fn resolve_default_ota_binary_for_target(
    target_os: &str,
    target_arch: &str,
    allowed_roots: &[PathBuf],
) -> PathBuf {
    let os_norm = normalize_ota_os(target_os);
    let arch_norm = normalize_ota_arch(target_arch);
    let ext = if os_norm == "windows" { ".exe" } else { "" };
    let staged_name = format!("rustmesh-node-{os_norm}-{arch_norm}{ext}");
    let kit_arch_name = format!("rustmesh-node-{arch_norm}{ext}");
    let plain_name = format!("rustmesh-node{ext}");

    let mut best_staged: Option<PathBuf> = None;
    for root in allowed_roots {
        let mut cands = vec![
            root.join(&staged_name),
            root.join("releases").join(&staged_name),
        ];
        if os_norm == "macos" {
            cands.push(root.join("rustmesh-node-macos-universal"));
            cands.push(root.join("releases").join("rustmesh-node-macos-universal"));
        }
        cands.push(root.join(os_norm).join(&kit_arch_name));
        cands.push(root.join("usb-kit").join(os_norm).join(&kit_arch_name));
        cands.push(root.join(os_norm).join(&plain_name));
        cands.push(root.join("usb-kit").join(os_norm).join(&plain_name));
        for cand in cands {
            if cand.is_file() && candidate_matches_ota_platform(&cand, os_norm, arch_norm) {
                best_staged = Some(cand);
                break;
            }
        }
        if best_staged.is_some() {
            break;
        }
    }

    // For same-OS/same-arch peers, prefer the Hub's freshly installed sibling `rustmesh-node`
    // whenever it lives inside `allowed_roots` and is newer than a stale cached `releases/` copy.
    if os_norm == normalize_ota_os(std::env::consts::OS)
        && arch_norm == normalize_ota_arch(std::env::consts::ARCH)
    {
        if let Ok(cur) = std::env::current_exe() {
            if let Some(sib) = cur.parent().map(|d| d.join(&plain_name)) {
                if sib.is_file() && candidate_matches_ota_platform(&sib, os_norm, arch_norm) {
                    let sib_in_roots = std::fs::canonicalize(&sib)
                        .ok()
                        .is_some_and(|cs| allowed_roots.iter().any(|r| cs.starts_with(r)));
                    match (&best_staged, sib_in_roots) {
                        (None, _) => return sib,
                        (Some(staged), true) => {
                            let sib_mtime = std::fs::metadata(&sib).and_then(|m| m.modified()).ok();
                            let staged_mtime =
                                std::fs::metadata(staged).and_then(|m| m.modified()).ok();
                            if sib_mtime > staged_mtime {
                                return sib;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    best_staged.unwrap_or_else(|| PathBuf::from(staged_name))
}

fn validate_and_confine_ota_binary(
    binary_path: &std::path::Path,
    target_os: &str,
    target_arch: &str,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, (StatusCode, String)> {
    let os_norm = normalize_ota_os(target_os);
    let arch_norm = normalize_ota_arch(target_arch);
    let ext = if os_norm == "windows" { ".exe" } else { "" };
    if !binary_path.is_file() {
        return Err((
            StatusCode::NOT_FOUND,
            format!(
                "Update binary '{}' for {os_norm}/{arch_norm} not found (stage '<install_dir>/releases/rustmesh-node-{os_norm}-{arch_norm}{ext}' or 'usb-kit/{os_norm}/rustmesh-node{ext}').",
                binary_path.display()
            ),
        ));
    }
    let canon_bin = std::fs::canonicalize(binary_path).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            format!("Failed canonicalizing update binary path: {e}"),
        )
    })?;
    let fname_lower = canon_bin
        .file_name()
        .and_then(|n| n.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !is_allowed_ota_binary_filename(&fname_lower) {
        return Err((
            StatusCode::BAD_REQUEST,
            "INVALID_UPDATE_BINARY_NAME: fleet/update only signs verified 'rustmesh-node' executables (backups, DLLs, and scripts are forbidden).".to_string(),
        ));
    }
    if !allowed_roots.iter().any(|root| canon_bin.starts_with(root)) {
        return Err((
            StatusCode::FORBIDDEN,
            "UNTRUSTED_UPDATE_BINARY_PATH: binary_path must reside inside the Hub's managed bin/, releases/, or usb-kit/ directory.".to_string(),
        ));
    }
    validate_ota_binary_for_target(&canon_bin, os_norm, arch_norm)
        .map_err(|err| (StatusCode::BAD_REQUEST, err))?;
    Ok(canon_bin)
}

/// An installed RPC model owns its peer even between generation requests.
/// Check the same live supervisor and leases used by placement before maintenance.
fn ota_idle_peer_endpoint(st: &DaemonState, nid: &str) -> Result<Option<String>, String> {
    let peer = st.mesh_hub.registry.list_peers().into_iter()
        .find(|peer| peer.node.node_id == nid && peer.auth_verified && !peer.stale)
        .ok_or("UPDATE_TARGET_UNAVAILABLE: the enrolled peer is not fresh and authenticated.")?;
    if peer.active_requests > 0 {
        return Err("PEER_INFERENCE_BUSY: update deferred while the peer serves requests.".into());
    }
    let active_request = st.workloads.lock()
        .map_err(|_| "UPDATE_STATE_UNAVAILABLE: cannot verify request ownership.")?
        .in_flight.values().any(|request| request.routed_node == nid);
    let active_lease = {
        let mut engine = st.engine.lock()
            .map_err(|_| "UPDATE_STATE_UNAVAILABLE: cannot verify lease ownership.")?;
        let _ = engine.lease_arbiter.prune_expired_leases();
        engine.lease_arbiter.active_leases().iter().any(|lease| lease.assigned_node_id == nid)
    };
    if active_request || active_lease {
        return Err("PEER_INFERENCE_BUSY: update deferred while a request or lease owns the peer.".into());
    }
    Ok(peer.local_rpc_tunnel_endpoint)
}

fn ota_permits_smb_recovery(message: &str) -> bool {
    // A rejected update is authoritative. Only the known legacy inability to
    // rename a running Windows executable permits this compatibility route.
    message.starts_with("Direct rename of running binary failed (")
}

async fn push_signed_ota_to_peer_with_smb_fallback(
    st: &DaemonState,
    nid: &str,
    want_os_norm: &'static str,
    want_arch_norm: &'static str,
    manifest: rustmesh_core::SignedBinaryUpdateManifest,
    binary_path: &std::path::Path,
) -> Value {
    let admission = ota_idle_peer_endpoint(st, nid).and_then(|endpoint| {
        endpoint.map(|endpoint| {
            crate::RealProcessSupervisor::reserve_rpc_restart(&st.supervisor, &endpoint)
        }).transpose()
    });
    let _rpc_maintenance = match admission {
        Ok(guard) => guard,
        Err(error) => return json!({
            "node_id": nid, "target_os": want_os_norm, "target_arch": want_arch_norm,
            "ok": false, "restart_scheduled": false, "error": error,
        }),
    };
    match st
        .mesh_hub
        .registry
        .push_signed_binary_update(nid, manifest, binary_path)
        .await
    {
        Ok((ok, ver, b3, restart, msg)) => {
            // Automatic SMB 445 binary upgrade fallback when a legacy Windows peer rejects in-band rename
            let mut final_ok = ok;
            let mut final_restart = restart;
            let mut final_msg = msg;
            if !ok && want_os_norm == "windows" && ota_permits_smb_recovery(&final_msg) {
                if let Err(error) = ota_idle_peer_endpoint(st, nid) {
                    return json!({
                        "node_id": nid, "target_os": want_os_norm, "target_arch": want_arch_norm,
                        "ok": false, "restart_scheduled": false, "error": error,
                    });
                }
                let (peer_host, peer_ip) = st
                    .mesh_hub
                    .registry
                    .list_peers()
                    .into_iter()
                    .find(|p| p.node.node_id == nid)
                    .map(|p| {
                        let ip = crate::oob_recovery::extract_ip_from_remote_addr(&p.remote_addr);
                        (p.node.hostname, ip)
                    })
                    .unwrap_or_else(|| (nid.to_string(), None));
                let matched_prof = st.oob_store.lock().ok().and_then(|store| {
                    store.find_for_peer(nid, &peer_host, peer_ip.as_deref())
                });
                if let Some(prof) = matched_prof {
                    let (smb_ok, smb_msg) = crate::oob_recovery::push_windows_binary_over_smb(
                        &prof,
                        binary_path,
                        "rustmesh-node.exe",
                    )
                    .await;
                    if smb_ok {
                        final_ok = true;
                        final_restart = true;
                        final_msg = format!("{final_msg} -> Auto-recovered via SMB: {smb_msg}");
                    } else {
                        final_msg = format!("{final_msg} (SMB fallback: {smb_msg})");
                    }
                }
            }
            json!({
                "node_id": nid,
                "target_os": want_os_norm,
                "target_arch": want_arch_norm,
                "ok": final_ok,
                "version": ver,
                "blake3_hex": b3,
                "restart_scheduled": final_restart,
                "message": final_msg,
            })
        }
        Err(e) => json!({
            "node_id": nid,
            "target_os": want_os_norm,
            "target_arch": want_arch_norm,
            "ok": false,
            "error": e,
        }),
    }
}

/// `POST /v1/rustmesh/fleet/update`: Zero-WinRM Ed25519 + BLAKE3 Signed Fleet Self-Update
/// over Encrypted QUIC 11436! Streams the matching signed `rustmesh-node` binary per `(os, arch)`
/// group across heterogeneous Windows/Linux/macOS fleets.
pub async fn fleet_signed_update_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let Some(_ota_guard) = OtaInFlightGuard::try_acquire() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "error": "OTA_UPDATE_IN_FLIGHT: Another fleet binary update is already running. Wait for it to finish before starting another.",
            })),
        )
            .into_response();
    };
    let target_node = payload
        .get("node_id")
        .and_then(Value::as_str)
        .unwrap_or("all")
        .trim()
        .to_string();
    let version = payload
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or(env!("CARGO_PKG_VERSION"));
    let explicit_target_os = payload
        .get("target_os")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let explicit_target_arch = payload
        .get("target_arch")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let explicit_binary_path = payload
        .get("binary_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let all_peers = st.mesh_hub.registry.list_peers();
    let allowed_roots = collect_ota_allowed_and_staging_roots();

    let mut results: Vec<Value> = Vec::new();
    let mut manifests_json: Vec<Value> = Vec::new();

    if !target_node.eq_ignore_ascii_case("all") {
        let single_peer_meta = all_peers.iter().find(|p| p.node.node_id == target_node);
        let norm_os = normalize_ota_os(
            explicit_target_os
                .or_else(|| single_peer_meta.map(|p| p.node.os_family.as_str()))
                .unwrap_or(std::env::consts::OS),
        );
        let norm_arch = normalize_ota_arch(
            explicit_target_arch
                .or_else(|| single_peer_meta.map(|p| p.node.arch.as_str()))
                .unwrap_or(std::env::consts::ARCH),
        );
        let raw_bin = explicit_binary_path
            .unwrap_or_else(|| resolve_default_ota_binary_for_target(norm_os, norm_arch, &allowed_roots));
        let binary_path = match validate_and_confine_ota_binary(&raw_bin, norm_os, norm_arch, &allowed_roots) {
            Ok(p) => p,
            Err((code, err)) => {
                return (code, Json(json!({ "ok": false, "error": err }))).into_response();
            }
        };
        if let Some(sp) = single_peer_meta {
            if let Err(peer_err) =
                validate_ota_binary_for_target(&binary_path, &sp.node.os_family, &sp.node.arch)
            {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": format!("Peer '{}': {peer_err}", sp.node.node_id),
                    })),
                )
                    .into_response();
            }
        }
        let manifest_os = single_peer_meta
            .map(|sp| normalize_ota_os(&sp.node.os_family))
            .unwrap_or(norm_os);
        let manifest_arch = single_peer_meta
            .map(|sp| normalize_ota_arch(&sp.node.arch))
            .unwrap_or(norm_arch);
        let bp_clone = binary_path.clone();
        let digest = match tokio::task::spawn_blocking(move || compute_file_blake3(&bp_clone)).await {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "ok": false, "error": e })),
                )
                    .into_response();
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "ok": false, "error": format!("BLAKE3 task failed: {e}") })),
                )
                    .into_response();
            }
        };
        let manifest = st.mesh_hub.identity.sign_binary_update_manifest(
            version,
            manifest_os,
            manifest_arch,
            &digest.file_name,
            digest.size_bytes,
            &digest.blake3_hex,
            600,
        );
        manifests_json.push(json!({
            "version": manifest.version,
            "target_os": manifest.target_os,
            "target_arch": manifest.target_arch,
            "size_bytes": manifest.size_bytes,
            "blake3_hex": manifest.blake3_hex,
            "hub_node_id": manifest.hub_node_id,
        }));
        results.push(
            push_signed_ota_to_peer_with_smb_fallback(
                &st,
                &target_node,
                manifest_os,
                manifest_arch,
                manifest,
                &binary_path,
            )
            .await,
        );
    } else {
        // Heterogeneous multi-OS fleet grouping: resolve, validate, sign (with normalized OS/arch),
        // and stream the exact matching binary for each connected `(os, arch)` cohort.
        let peer_tuples: Vec<(&str, &str, &str)> = all_peers
            .iter()
            .map(|p| (p.node.node_id.as_str(), p.node.os_family.as_str(), p.node.arch.as_str()))
            .collect();
        let groups = group_ota_targets_by_platform(
            &peer_tuples,
            explicit_target_os,
            explicit_target_arch,
        );
        if groups.is_empty() {
            let filter_desc = match (explicit_target_os, explicit_target_arch) {
                (Some(o), Some(a)) => format!("{}/{}", normalize_ota_os(o), normalize_ota_arch(a)),
                (Some(o), None) => format!("{}/*", normalize_ota_os(o)),
                (None, Some(a)) => format!("*/{}", normalize_ota_arch(a)),
                (None, None) => "any platform".to_string(),
            };
            return (
                StatusCode::OK,
                Json(json!({
                    "ok": false,
                    "message": format!("No connected enrolled peers matched {filter_desc}. Connect a peer first, then push again."),
                    "manifest": Value::Null,
                    "manifests": [],
                    "results": [],
                    "executed_at_utc": utc_now(),
                })),
            )
                .into_response();
        }

        // If caller explicitly provided `binary_path` for `node_id: "all"`, confine & validate it upfront.
        if let Some(ref exp_bin) = explicit_binary_path {
            if groups.len() == 1 {
                if let Some((&(only_os, only_arch), _)) = groups.iter().next() {
                    if let Err((code, err)) =
                        validate_and_confine_ota_binary(exp_bin, only_os, only_arch, &allowed_roots)
                    {
                        return (code, Json(json!({ "ok": false, "error": err }))).into_response();
                    }
                }
            } else {
                // Multi-OS fleet with explicit `binary_path`: enforce confinement before any group use.
                if !exp_bin.is_file() {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(json!({
                            "ok": false,
                            "error": format!("Explicit update binary '{}' not found.", exp_bin.display()),
                        })),
                    )
                        .into_response();
                }
                let canon_exp = match std::fs::canonicalize(exp_bin) {
                    Ok(c) => c,
                    Err(e) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({ "ok": false, "error": format!("Failed canonicalizing update binary path: {e}") })),
                        )
                            .into_response();
                    }
                };
                let fname_lower = canon_exp
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if !is_allowed_ota_binary_filename(&fname_lower) {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "ok": false,
                            "error": "INVALID_UPDATE_BINARY_NAME: fleet/update only signs verified 'rustmesh-node' executables (backups, DLLs, and scripts are forbidden).",
                        })),
                    )
                        .into_response();
                }
                if !allowed_roots.iter().any(|root| canon_exp.starts_with(root)) {
                    return (
                        StatusCode::FORBIDDEN,
                        Json(json!({
                            "ok": false,
                            "error": "UNTRUSTED_UPDATE_BINARY_PATH: binary_path must reside inside the Hub's managed bin/, releases/, or usb-kit/ directory.",
                        })),
                    )
                        .into_response();
                }
            }
        }

        for ((group_os, group_arch), peer_ids) in groups {
            let candidate_bin = explicit_binary_path.clone().unwrap_or_else(|| {
                resolve_default_ota_binary_for_target(group_os, group_arch, &allowed_roots)
            });
            let binary_path = match validate_and_confine_ota_binary(
                &candidate_bin,
                group_os,
                group_arch,
                &allowed_roots,
            ) {
                Ok(p) => p,
                Err((_, err_msg)) => {
                    for nid in peer_ids {
                        results.push(json!({
                            "node_id": nid,
                            "target_os": group_os,
                            "target_arch": group_arch,
                            "ok": false,
                            "error": err_msg,
                        }));
                    }
                    continue;
                }
            };

            let bp_clone = binary_path.clone();
            let digest = match tokio::task::spawn_blocking(move || compute_file_blake3(&bp_clone)).await {
                Ok(Ok(d)) => d,
                Ok(Err(e)) => {
                    for nid in peer_ids {
                        results.push(json!({
                            "node_id": nid,
                            "target_os": group_os,
                            "target_arch": group_arch,
                            "ok": false,
                            "error": format!("BLAKE3 failed: {e}"),
                        }));
                    }
                    continue;
                }
                Err(e) => {
                    for nid in peer_ids {
                        results.push(json!({
                            "node_id": nid,
                            "target_os": group_os,
                            "target_arch": group_arch,
                            "ok": false,
                            "error": format!("BLAKE3 task failed: {e}"),
                        }));
                    }
                    continue;
                }
            };

            let manifest = st.mesh_hub.identity.sign_binary_update_manifest(
                version,
                group_os,
                group_arch,
                &digest.file_name,
                digest.size_bytes,
                &digest.blake3_hex,
                600,
            );
            manifests_json.push(json!({
                "version": manifest.version,
                "target_os": manifest.target_os,
                "target_arch": manifest.target_arch,
                "size_bytes": manifest.size_bytes,
                "blake3_hex": manifest.blake3_hex,
                "hub_node_id": manifest.hub_node_id,
            }));

            for nid in peer_ids {
                results.push(
                    push_signed_ota_to_peer_with_smb_fallback(
                        &st,
                        &nid,
                        group_os,
                        group_arch,
                        manifest.clone(),
                        &binary_path,
                    )
                    .await,
                );
            }
        }
    }

    let ok_count = results
        .iter()
        .filter(|r| r.get("ok").and_then(Value::as_bool).unwrap_or(false))
        .count();
    let overall_ok = !results.is_empty() && ok_count == results.len();
    let first_err = results
        .iter()
        .find(|r| !r.get("ok").and_then(Value::as_bool).unwrap_or(false))
        .and_then(|r| {
            r.get("message")
                .or_else(|| r.get("error"))
                .and_then(Value::as_str)
        });
    let summary_msg = if results.is_empty() {
        "No connected enrolled peers matched the update target. Connect a peer first, then push again."
            .to_string()
    } else if ok_count == 0 {
        format!(
            "Signed QUIC update failed on 0/{} enrolled peer(s) (v{version}): {}",
            results.len(),
            first_err.unwrap_or("peer rejected update")
        )
    } else if ok_count < results.len() {
        format!(
            "Signed QUIC update partially succeeded on {ok_count}/{} enrolled peer(s) (v{version}): {}",
            results.len(),
            first_err.unwrap_or("one or more peers failed")
        )
    } else {
        format!(
            "Signed QUIC update sent to {ok_count}/{} enrolled peer(s) (v{version}).",
            results.len()
        )
    };
    let primary_manifest = manifests_json.first().cloned().unwrap_or(Value::Null);

    (
        StatusCode::OK,
        Json(json!({
            "ok": overall_ok,
            "message": summary_msg,
            "manifest": primary_manifest,
            "manifests": manifests_json,
            "results": results,
            "executed_at_utc": utc_now(),
        })),
    )
        .into_response()
}

#[derive(Debug, Clone)]
struct BenchmarkTargetSpec {
    target_kind: &'static str,
    node_id: String,
    worker_id: Option<String>,
    url: String,
    model: String,
    gpu_model: String,
    engine: String,
    rpc_peers: Vec<String>,
    context_tokens: Option<u32>,
    kv_cache_quant: Option<String>,
    uses_hub_gpu: bool,
    fallback_power_w: u32,
}

#[derive(Debug, Default)]
struct BenchmarkSseState {
    pending: Vec<u8>,
    event_data: Vec<u8>,
    first_token_at: Option<Instant>,
    reported_prompt_tokens: Option<u64>,
    reported_completion_tokens: Option<u64>,
    engine_prompt_tok_s: Option<f64>,
    engine_decode_tok_s: Option<f64>,
    engine_prompt_ms: Option<f64>,
    engine_decode_ms: Option<f64>,
    upstream_error: Option<String>,
}

fn benchmark_positive_number(value: &Value, path: &str) -> Option<f64> {
    value.pointer(path).and_then(Value::as_f64).filter(|v| v.is_finite() && *v > 0.0)
}

impl BenchmarkSseState {
    fn push_bytes(&mut self, chunk: &[u8]) {
        const MAX_BUF_BYTES: usize = 4 * 1024 * 1024;
        if self.upstream_error.is_some() {
            return;
        }
        self.pending.extend_from_slice(chunk);
        let mut consumed = 0;
        while let Some(pos) = self.pending[consumed..].iter().position(|&b| b == b'\n') {
            let end = consumed + pos;
            let line = self.pending[consumed..end].strip_suffix(b"\r")
                .unwrap_or(&self.pending[consumed..end]).to_vec();
            self.process_line(&line);
            consumed = end + 1;
        }
        self.pending.drain(..consumed);
        if self.pending.len().saturating_add(self.event_data.len()) > MAX_BUF_BYTES {
            self.pending.clear();
            self.event_data.clear();
            self.upstream_error = Some("sse_event_buffer_overflow".to_string());
        }
    }

    fn finish(&mut self) {
        if !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            self.process_line(tail.strip_suffix(b"\r").unwrap_or(&tail));
        }
        self.process_event();
    }

    fn process_line(&mut self, line: &[u8]) {
        if line.is_empty() {
            self.process_event();
        } else if let Some(data) = line.strip_prefix(b"data:") {
            if !self.event_data.is_empty() {
                self.event_data.push(b'\n');
            }
            self.event_data.extend_from_slice(data.strip_prefix(b" ").unwrap_or(data));
        }
    }

    fn process_event(&mut self) {
        let data = std::mem::take(&mut self.event_data);
        if data.len() > 4 * 1024 * 1024 {
            self.upstream_error = Some("sse_event_buffer_overflow".to_owned());
            return;
        }
        if data.is_empty() || data == b"[DONE]" {
            return;
        }
        let Ok(v) = serde_json::from_slice::<Value>(&data) else {
            self.upstream_error = Some("invalid_sse_json".to_owned());
            return;
        };
        if let Some(err) = v.get("error").filter(|err| !err.is_null()) {
            self.upstream_error = Some(err.to_string());
            return;
        }
        if let Some(pt) = v.pointer("/usage/prompt_tokens").and_then(Value::as_u64) {
            self.reported_prompt_tokens = Some(pt);
        }
        if let Some(ct) = v.pointer("/usage/completion_tokens").and_then(Value::as_u64) {
            self.reported_completion_tokens = Some(ct);
        }
        self.engine_prompt_tok_s = benchmark_positive_number(&v, "/timings/prompt_per_second")
            .or(self.engine_prompt_tok_s);
        self.engine_decode_tok_s = benchmark_positive_number(&v, "/timings/predicted_per_second")
            .or(self.engine_decode_tok_s);
        self.engine_prompt_ms = benchmark_positive_number(&v, "/timings/prompt_ms")
            .or(self.engine_prompt_ms);
        self.engine_decode_ms = benchmark_positive_number(&v, "/timings/predicted_ms")
            .or(self.engine_decode_ms);
        let has_text = |path| v.pointer(path).and_then(Value::as_str).is_some_and(|s| !s.is_empty());
        let has_output = ["/choices/0/delta/content", "/choices/0/delta/reasoning_content",
            "/choices/0/delta/reasoning", "/choices/0/text",
            "/choices/0/delta/function_call/name", "/choices/0/delta/function_call/arguments"]
            .into_iter().any(has_text)
            || v.pointer("/choices/0/delta/tool_calls").and_then(Value::as_array)
                .is_some_and(|calls| calls.iter().any(|call| {
                    ["name", "arguments"].into_iter().any(|key| call.get("function")
                        .and_then(|f| f.get(key)).and_then(Value::as_str).is_some_and(|s| !s.is_empty()))
                }));
        if has_output && self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    fn outcome(&self, start: Instant, elapsed_ms: f64) -> BenchmarkTimedOutcome {
        BenchmarkTimedOutcome {
            prompt_tokens: self.reported_prompt_tokens,
            completion_tokens: self.reported_completion_tokens,
            ttft_ms: self.first_token_at.map(|at| at.duration_since(start).as_secs_f64() * 1000.0),
            prompt_ms: self.engine_prompt_ms,
            decode_ms: self.engine_decode_ms,
            elapsed_ms,
            prompt_tok_s: self.engine_prompt_tok_s,
            decode_tok_s: self.engine_decode_tok_s,
            timing_source: if self.engine_decode_tok_s.is_some() || self.engine_prompt_tok_s.is_some() {
                "sse_stream_plus_engine_timings"
            } else {
                "sse_first_token_wall_clock"
            },
        }
    }
}

struct BenchmarkTimedOutcome {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    ttft_ms: Option<f64>,
    prompt_ms: Option<f64>,
    decode_ms: Option<f64>,
    elapsed_ms: f64,
    prompt_tok_s: Option<f64>,
    decode_tok_s: Option<f64>,
    timing_source: &'static str,
}

impl BenchmarkTimedOutcome {
    fn from_json(value: &Value, elapsed_ms: f64, is_fallback: bool) -> Result<Self, String> {
        if let Some(err) = value.get("error").filter(|v| !v.is_null()) {
            return Err(err.to_string());
        }
        let prompt_tok_s = benchmark_positive_number(value, "/timings/prompt_per_second");
        let decode_tok_s = benchmark_positive_number(value, "/timings/predicted_per_second");
        Ok(Self {
            prompt_tokens: value.pointer("/usage/prompt_tokens").and_then(Value::as_u64),
            completion_tokens: value.pointer("/usage/completion_tokens").and_then(Value::as_u64),
            // A non-streamed response does not expose first output arrival.
            ttft_ms: None,
            prompt_ms: benchmark_positive_number(value, "/timings/prompt_ms"),
            decode_ms: benchmark_positive_number(value, "/timings/predicted_ms"),
            elapsed_ms,
            prompt_tok_s,
            decode_tok_s,
            timing_source: if prompt_tok_s.is_some() || decode_tok_s.is_some() {
                "json_engine_timings"
            } else if is_fallback {
                "json_nonstream_fallback"
            } else {
                "json_wall_clock"
            },
        })
    }

    fn output_tok_s(&self) -> Option<f64> {
        self.completion_tokens.filter(|&n| n > 0)
            .zip((self.elapsed_ms.is_finite() && self.elapsed_ms > 0.0).then_some(self.elapsed_ms))
            .map(|(tokens, ms)| tokens as f64 * 1000.0 / ms)
    }
}

fn extract_worker_kv_quant(applied_optimisations: &[String]) -> Option<String> {
    for opt in applied_optimisations {
        for part in opt.split(',') {
            let trimmed = part.trim();
            if let Some(kv) = trimmed
                .strip_prefix("kv_quant=")
                .or_else(|| trimmed.strip_prefix("kv_cache_dtype="))
            {
                if !kv.is_empty() {
                    return Some(kv.to_string());
                }
            }
        }
    }
    None
}

fn sum_participating_rpc_peers_power(
    st: &DaemonState,
    rpc_peers: &[String],
    decode_start_epoch_s: u64,
) -> (u32, bool) {
    if rpc_peers.is_empty() {
        return (0, false);
    }
    let snap_s = now_epoch_s();
    let peers = st.mesh_hub.registry.list_peers();
    let mut total_w = 0u32;
    let mut all_fresh = true;
    let mut matched_any = false;
    let unique_endpoints: std::collections::BTreeSet<_> = rpc_peers.iter().map(|s| s.trim()).collect();
    for ep_clean in unique_endpoints {
        if let Some(found) = peers
            .iter()
            .find(|p| p.local_rpc_tunnel_endpoint.as_deref() == Some(ep_clean))
        {
            matched_any = true;
            total_w = total_w.saturating_add(found.gpu_power_w);
            let last_hb_s = found
                .node
                .last_seen_epoch_s
                .max(snap_s.saturating_sub(found.heartbeat_age_s));
            if last_hb_s < decode_start_epoch_s || found.gpu_power_w == 0 || found.stale || !found.auth_verified {
                all_fresh = false;
            }
        } else {
            all_fresh = false;
        }
    }
    (total_w, matched_any && all_fresh)
}

async fn sample_hub_gpu_power_once() -> Option<u32> {
    tokio::time::timeout(
        Duration::from_millis(350),
        tokio::task::spawn_blocking(|| {
            if let Some(w) = rustmesh_hw::sample_direct_nvml(0)
                .filter(|nv| !nv.devices.is_empty() && nv.devices.iter().all(|gpu| gpu.power_draw_w > 0))
                .map(|nv| nv.gpu_power_w)
                .filter(|&w| w > 0)
            {
                return Some(w);
            }
            let gpus = rustmesh_hw::sample_all_local_gpus(0, 85);
            if gpus.is_empty() || gpus.iter().any(|gpu| gpu.power_draw_w == 0) {
                return None;
            }
            let sum_w: u32 = gpus
                .iter()
                .map(|g| g.power_draw_w)
                .fold(0u32, u32::saturating_add);
            (sum_w > 0).then_some(sum_w)
        }),
    )
    .await
    .ok()
    .and_then(|r| r.ok())
    .flatten()
}

fn compute_active_power_from_samples(mut samples: Vec<u32>) -> Option<u32> {
    samples.retain(|&w| w > 0);
    if samples.is_empty() {
        return None;
    }
    samples.sort_unstable();
    let mid = samples.len() / 2;
    let upper = &samples[mid..];
    let sum: u64 = upper.iter().map(|&w| u64::from(w)).sum();
    Some((sum / (upper.len() as u64).max(1)) as u32)
}

/// `POST /v1/rustmesh/benchmark/run`: Trustworthy live cluster A/B speed & power efficiency
/// benchmark across every active OpenAI peer tunnel + local managed workers + warm hub upstream.
/// - Attempts a 4-token warmup first unless `warmup: false` is requested.
/// - Streams SSE to observe first output arrival. Token counts require upstream usage.
///   Decode rates and durations require engine timings. Non-stream JSON has no observed TTFT.
/// - Samples active GPU load power every `150ms` during the timed inference pass (summing
///   participating RPC peers' `gpu_power_w` for `llama_server_rpc` workers) and requires
///   `completion_tokens > 0` for `ok: true`.
pub async fn cluster_benchmark_run_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    use futures_util::StreamExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let prompt = payload
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("Write a concise, zero-allocation Rust function `fn fast_fnv1a(bytes: &[u8]) -> u64` with one short doc comment.");
    let max_tokens = payload
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(96)
        .clamp(16, 512);
    let run_warmup = payload.get("warmup") != Some(&Value::Bool(false));
    let tel = st.telemetry_rx.borrow().clone();
    let yield_on = st
        .yield_state
        .lock()
        .map(|y| y.enabled)
        .unwrap_or(false);
    let hub_id_bench = st.mesh_hub.identity.node_id.clone();
    let hub_local_gpu_excluded = yield_on
        || st
            .patrol
            .lock()
            .map(|mut p| {
                let th = p.thresholds.clone();
                let latched = p.update_thermal_hysteresis_latch(
                    &hub_id_bench,
                    tel.gpu_temp_c,
                    th.thermal_auto_yield_c,
                    th.thermal_resume_c,
                    now_epoch_s(),
                );
                latched || tel.gpu_temp_c >= th.thermal_auto_yield_c
            })
            .unwrap_or(false);

    let mut targets: Vec<BenchmarkTargetSpec> = Vec::new();
    let mut skipped_targets: Vec<Value> = Vec::new();

    // 1. All healthy encrypted QUIC OpenAI peer tunnels
    for (nid, base_url, rec) in st.mesh_hub.registry.openai_tunnel_peers() {
        if let Some(ref err) = rec.last_http_tunnel_error {
            skipped_targets.push(json!({
                "target_kind": "quic_peer_openai",
                "node_id": nid,
                "reason": format!("http_tunnel_quarantined:{err}"),
            }));
            continue;
        }
        if let Some(model) = rec.node.warm_models.first() {
            targets.push(BenchmarkTargetSpec {
                target_kind: "quic_peer_openai",
                node_id: nid,
                worker_id: None,
                url: format!("{}/chat/completions", base_url.trim_end_matches('/')),
                model: model.clone(),
                gpu_model: rec.node.gpu_model.clone(),
                engine: "llama_server_quic_peer".to_string(),
                rpc_peers: Vec::new(),
                context_tokens: None,
                kv_cache_quant: None,
                uses_hub_gpu: false,
                fallback_power_w: rec.gpu_power_w,
            });
        } else {
            skipped_targets.push(json!({
                "target_kind": "quic_peer_openai",
                "node_id": nid,
                "reason": "no_warm_model_advertised",
            }));
        }
    }

    // 2. Local managed workers (skip Hub-GPU workers when Hub is yielded or thermally latched)
    if let Ok(mut sup) = st.supervisor.lock() {
        for w in sup.list_workers() {
            let uses_hub_gpu = w.uses_local_hub_gpu;
            if !w.ready || !w.alive {
                skipped_targets.push(json!({
                    "target_kind": "managed_worker",
                    "node_id": hub_id_bench,
                    "worker_id": w.worker_id,
                    "reason": "worker_not_ready_or_not_alive",
                }));
                continue;
            }
            if hub_local_gpu_excluded && uses_hub_gpu {
                skipped_targets.push(json!({
                    "target_kind": "managed_worker",
                    "node_id": hub_id_bench,
                    "worker_id": w.worker_id,
                    "reason": if yield_on { "hub_gpu_yielded" } else { "hub_gpu_thermal_latched" },
                }));
                continue;
            }
            let gpu_label = if !w.rpc_peers.is_empty() {
                if uses_hub_gpu {
                    format!("{} + {} RPC peer(s)", tel.gpu_device_name, w.rpc_peers.len())
                } else {
                    format!("{} remote RPC peer(s)", w.rpc_peers.len())
                }
            } else {
                tel.gpu_device_name.clone()
            };
            let ctx_opt = w.applied_optimisations.iter().find_map(|opt| {
                let low = opt.to_ascii_lowercase();
                for prefix in ["ctx=", "context=", "-c ", "--ctx-size "] {
                    if let Some(pos) = low.find(prefix) {
                        let digits: String = low[pos + prefix.len()..]
                            .chars()
                            .take_while(|c| c.is_ascii_digit())
                            .collect();
                        if let Ok(n) = digits.parse::<u32>() {
                            if n >= 512 {
                                return Some(n);
                            }
                        }
                    }
                }
                None
            });
            let kv_opt = extract_worker_kv_quant(&w.applied_optimisations);
            targets.push(BenchmarkTargetSpec {
                target_kind: "managed_worker",
                node_id: hub_id_bench.clone(),
                worker_id: Some(w.worker_id.clone()),
                url: format!("{}/chat/completions", w.base_url.trim_end_matches('/')),
                model: w.served_model_alias,
                gpu_model: gpu_label,
                engine: w.engine.as_str().to_string(),
                rpc_peers: w.rpc_peers,
                context_tokens: ctx_opt,
                kv_cache_quant: kv_opt,
                uses_hub_gpu,
                fallback_power_w: tel.gpu_power_w,
            });
        }
    }

    // 3. Local warm upstream (only if Hub is not yielded/thermally latched and has a warm resident)
    if hub_local_gpu_excluded {
        if !tel.warm_residents.is_empty() {
            skipped_targets.push(json!({
                "target_kind": "hub_upstream",
                "node_id": hub_id_bench,
                "reason": if yield_on { "hub_gpu_yielded" } else { "hub_gpu_thermal_latched" },
            }));
        }
    } else if let Some(m) = tel.warm_residents.first() {
        targets.push(BenchmarkTargetSpec {
            target_kind: "hub_upstream",
            node_id: st.mesh_hub.identity.node_id.clone(),
            worker_id: None,
            url: format!("{}/chat/completions", st.upstream_openai_base.trim_end_matches('/')),
            model: m.clone(),
            gpu_model: tel.gpu_device_name.clone(),
            engine: "local_openai_upstream".to_string(),
            rpc_peers: Vec::new(),
            context_tokens: None,
            kv_cache_quant: None,
            uses_hub_gpu: true,
            fallback_power_w: tel.gpu_power_w,
        });
    }

    let mut runs = Vec::new();
    let mut passed_targets: usize = 0;

    for target in targets {
        // Step 1: Optional 4-token warmup pass (`max_tokens: 4`) before timed inference pass.
        let mut warmup_executed = false;
        if run_warmup {
            let warmup_nonce = &uuid::Uuid::new_v4().simple().to_string()[..8];
            let warmup_prompt = format!("[bench-nonce:{warmup_nonce}] Reply with OK.");
            let warmup_body = json!({
                "model": target.model,
                "messages": [{"role": "user", "content": warmup_prompt}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": false,
                "cache_bypass": true,
                "cache_prompt": false,
            });
            let w_res = st
                .http_client
                .post(&target.url)
                .header("x-rustmesh-no-cache", "1")
                .timeout(Duration::from_secs(25))
                .json(&warmup_body)
                .send()
                .await;
            let w_res = match w_res {
                Ok(resp) if matches!(resp.status().as_u16(), 400 | 422) => {
                    let _ = resp.bytes().await;
                    let mut retry_body = warmup_body.clone();
                    if let Some(obj) = retry_body.as_object_mut() {
                        obj.remove("cache_prompt");
                    }
                    st.http_client
                        .post(&target.url)
                        .header("x-rustmesh-no-cache", "1")
                        .timeout(Duration::from_secs(25))
                        .json(&retry_body)
                        .send()
                        .await
                }
                other => other,
            };
            if let Ok(w_resp) = w_res {
                let is_ok = w_resp.status().is_success();
                let _ = w_resp.bytes().await;
                warmup_executed = is_ok;
            }
        }

        // Step 2: Baseline idle power + 150ms active GPU load power sampler during timed inference.
        let idle_hub_nvml = if target.uses_hub_gpu {
            sample_hub_gpu_power_once().await
        } else {
            None
        };
        let (idle_rpc_w, _) = sum_participating_rpc_peers_power(&st, &target.rpc_peers, 0);
        let idle_peer_w = if target.target_kind == "quic_peer_openai" {
            st.mesh_hub
                .registry
                .list_peers()
                .into_iter()
                .find(|p| p.node.node_id == target.node_id)
                .map(|p| p.gpu_power_w)
                .unwrap_or(target.fallback_power_w)
        } else {
            0
        };
        let idle_power_w: Option<u32> = if target.target_kind == "quic_peer_openai" {
            (idle_peer_w > 0).then_some(idle_peer_w)
        } else {
            let hub_base = if target.uses_hub_gpu {
                idle_hub_nvml.unwrap_or(tel.gpu_power_w)
            } else {
                0
            };
            let sum_w = hub_base.saturating_add(idle_rpc_w);
            (sum_w > 0).then_some(sum_w)
        };

        let decode_start_epoch_s = now_epoch_s();
        let stop_sampler = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop_sampler);
        let sampler_st = st.clone();
        let sampler_uses_hub = target.uses_hub_gpu;
        let sampler_is_peer = target.target_kind == "quic_peer_openai";
        let sampler_peer_id = target.node_id.clone();
        let sampler_rpc_peers = target.rpc_peers.clone();

        let sampler_handle = tokio::spawn(async move {
            let mut hub_nvml_samples: Vec<u32> = Vec::new();
            let mut rpc_samples: Vec<u32> = Vec::new();
            let mut rpc_fresh_sample_seen = false;
            let mut peer_hb_samples: Vec<u32> = Vec::new();
            let mut peer_fresh_hb_samples: Vec<u32> = Vec::new();
            let mut tick = tokio::time::interval(Duration::from_millis(150));
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tick.tick().await;
                if stop_flag.load(Ordering::Relaxed) {
                    break;
                }
                if sampler_uses_hub {
                    if let Some(w) = sample_hub_gpu_power_once().await {
                        hub_nvml_samples.push(w);
                    }
                }
                if !sampler_rpc_peers.is_empty() {
                    let (rw, fresh) = sum_participating_rpc_peers_power(
                        &sampler_st,
                        &sampler_rpc_peers,
                        decode_start_epoch_s,
                    );
                    if rw > 0 && fresh {
                        rpc_samples.push(rw);
                        rpc_fresh_sample_seen = true;
                    }
                }
                if sampler_is_peer {
                    let snap_s = now_epoch_s();
                    if let Some(found) = sampler_st
                        .mesh_hub
                        .registry
                        .list_peers()
                        .into_iter()
                        .find(|p| p.node.node_id == sampler_peer_id)
                    {
                        if found.gpu_power_w > 0 {
                            peer_hb_samples.push(found.gpu_power_w);
                            let last_hb_s = found
                                .node
                                .last_seen_epoch_s
                                .max(snap_s.saturating_sub(found.heartbeat_age_s));
                            if last_hb_s >= decode_start_epoch_s {
                                peer_fresh_hb_samples.push(found.gpu_power_w);
                            }
                        }
                    }
                }
                if stop_flag.load(Ordering::Relaxed) {
                    break;
                }
            }
            (
                hub_nvml_samples,
                rpc_samples,
                rpc_fresh_sample_seen,
                peer_hb_samples,
                peer_fresh_hb_samples,
            )
        });

        // Step 3: Timed pass via SSE streaming (`stream: true`, `include_usage: true`) with JSON fallback.
        // Request cache bypass with a fresh nonce. Engines may implement cache policy differently.
        let bench_nonce = &uuid::Uuid::new_v4().simple().to_string()[..8];
        let uncached_prompt = format!("[bench-nonce:{bench_nonce}] {prompt}");
        let mut t0 = Instant::now();
        let stream_req = json!({
            "model": target.model,
            "messages": [{"role": "user", "content": uncached_prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true},
            "cache_bypass": true,
            "cache_prompt": false,
        });
        let primary_first = st
            .http_client
            .post(&target.url)
            .header("x-rustmesh-no-cache", "1")
            .timeout(Duration::from_secs(150))
            .json(&stream_req)
            .send()
            .await;
        let primary_resp = match primary_first {
            Ok(resp) if matches!(resp.status().as_u16(), 400 | 422) => {
                let _ = resp.bytes().await;
                let mut retry_req = stream_req.clone();
                if let Some(obj) = retry_req.as_object_mut() {
                    obj.remove("cache_prompt");
                }
                t0 = Instant::now();
                st.http_client
                    .post(&target.url)
                    .header("x-rustmesh-no-cache", "1")
                    .timeout(Duration::from_secs(150))
                    .json(&retry_req)
                    .send()
                    .await
            }
            other => other,
        };

        let timed_res: Result<BenchmarkTimedOutcome, String> = match primary_resp {
            Ok(resp) if resp.status().is_success() => {
                let ct_hdr = resp
                    .headers()
                    .get(axum::http::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if ct_hdr.contains("application/json") {
                    match resp.json::<Value>().await {
                        Ok(val) => BenchmarkTimedOutcome::from_json(&val, t0.elapsed().as_secs_f64() * 1000.0, false),
                        Err(e) => Err(format!("invalid_json:{e}")),
                    }
                } else {
                    let mut sse = BenchmarkSseState::default();
                    let mut stream = resp.bytes_stream();
                    let mut stream_err: Option<String> = None;
                    while let Some(item) = stream.next().await {
                        match item {
                            Ok(chunk) => sse.push_bytes(&chunk),
                            Err(e) => {
                                stream_err = Some(format!("stream_read_error:{e}"));
                                break;
                            }
                        }
                    }
                    sse.finish();
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(err) = sse.upstream_error.take().or(stream_err) {
                        Err(err)
                    } else {
                        Ok(sse.outcome(t0, elapsed_ms))
                    }
                }
            }
            Ok(resp) if matches!(resp.status().as_u16(), 400 | 404 | 415 | 422 | 500 | 501) => {
                // Graceful non-stream JSON fallback if an upstream rejects `stream: true` / `stream_options`.
                let fb_nonce = &uuid::Uuid::new_v4().simple().to_string()[..8];
                let fb_prompt = format!("[bench-nonce:{fb_nonce}] {prompt}");
                let mut t_fb = Instant::now();
                let fb_body = json!({
                    "model": target.model,
                    "messages": [{"role": "user", "content": fb_prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "stream": false,
                    "cache_bypass": true,
                    "cache_prompt": false,
                });
                let fb_first = st
                    .http_client
                    .post(&target.url)
                    .header("x-rustmesh-no-cache", "1")
                    .timeout(Duration::from_secs(150))
                    .json(&fb_body)
                    .send()
                    .await;
                let fb_final = match fb_first {
                    Ok(r) if matches!(r.status().as_u16(), 400 | 422) => {
                        let _ = r.bytes().await;
                        let mut fb_retry = fb_body.clone();
                        if let Some(obj) = fb_retry.as_object_mut() {
                            obj.remove("cache_prompt");
                        }
                        t_fb = Instant::now();
                        st.http_client
                            .post(&target.url)
                            .header("x-rustmesh-no-cache", "1")
                            .timeout(Duration::from_secs(150))
                            .json(&fb_retry)
                            .send()
                            .await
                    }
                    other => other,
                };
                match fb_final {
                    Ok(fb_resp) if fb_resp.status().is_success() => {
                        match fb_resp.json::<Value>().await {
                            Ok(val) => BenchmarkTimedOutcome::from_json(&val, t_fb.elapsed().as_secs_f64() * 1000.0, true),
                            Err(e) => Err(format!("invalid_json:{e}")),
                        }
                    }
                    Ok(fb_resp) => Err(format!("http_{}", fb_resp.status().as_u16())),
                    Err(e) => Err(e.to_string()),
                }
            }
            Ok(resp) => Err(format!("http_{}", resp.status().as_u16())),
            Err(e) => Err(e.to_string()),
        };

        // Take one immediate post-flight sample before stopping sampler so sub-150ms bursts still capture power!
        let final_hub_nvml = if target.uses_hub_gpu {
            sample_hub_gpu_power_once().await
        } else {
            None
        };
        stop_sampler.store(true, Ordering::Relaxed);
        let (
            mut hub_nvml_samples,
            rpc_samples,
            mut rpc_fresh_sample_seen,
            peer_hb_samples,
            mut peer_fresh_hb_samples,
        ) = tokio::time::timeout(Duration::from_millis(400), sampler_handle)
            .await
            .ok()
            .and_then(|r| r.ok())
            .unwrap_or_default();
        if let Some(fw) = final_hub_nvml {
            hub_nvml_samples.push(fw);
        }
        if target.target_kind == "quic_peer_openai" {
            let snap_s = now_epoch_s();
            if let Some(found) = st
                .mesh_hub
                .registry
                .list_peers()
                .into_iter()
                .find(|p| p.node.node_id == target.node_id)
            {
                let last_hb_s = found
                    .node
                    .last_seen_epoch_s
                    .max(snap_s.saturating_sub(found.heartbeat_age_s));
                if found.gpu_power_w > 0 && last_hb_s >= decode_start_epoch_s {
                    peer_fresh_hb_samples.push(found.gpu_power_w);
                }
            }
        }
        let (fallback_rpc_w, post_rpc_fresh) =
            sum_participating_rpc_peers_power(&st, &target.rpc_peers, decode_start_epoch_s);
        if post_rpc_fresh {
            rpc_fresh_sample_seen = true;
        }

        let measured_hub_w = compute_active_power_from_samples(hub_nvml_samples);
        let active_rpc_w =
            compute_active_power_from_samples(rpc_samples).unwrap_or(fallback_rpc_w);
        let (load_power_w, power_source): (Option<u32>, &'static str) =
            if target.target_kind == "quic_peer_openai" {
                if let Some(fresh_pw) = compute_active_power_from_samples(peer_fresh_hb_samples) {
                    (Some(fresh_pw), "measured_active_w")
                } else if let Some(pw) = compute_active_power_from_samples(peer_hb_samples)
                    .or_else(|| (idle_peer_w > 0).then_some(idle_peer_w))
                {
                    (Some(pw), "cached_heartbeat_w")
                } else {
                    (None, "unavailable")
                }
            } else if let Some(hw) = measured_hub_w {
                let source = if target.rpc_peers.is_empty() || rpc_fresh_sample_seen {
                    "measured_active_w"
                } else {
                    "partial_gpu_power_w"
                };
                (Some(hw.saturating_add(active_rpc_w)), source)
            } else if !target.uses_hub_gpu && !target.rpc_peers.is_empty() {
                if active_rpc_w > 0 {
                    let src = if rpc_fresh_sample_seen {
                        "measured_active_w"
                    } else {
                        "cached_heartbeat_w"
                    };
                    (Some(active_rpc_w), src)
                } else {
                    (None, "unavailable")
                }
            } else {
                let fb = target.fallback_power_w.saturating_add(active_rpc_w);
                if fb > 0 {
                    (Some(fb), "cached_heartbeat_w")
                } else {
                    (None, "unavailable")
                }
            };

        match timed_res {
            Ok(out) if out.completion_tokens.is_some_and(|n| n > 0) => {
                // GPU sensor samples omit CPU, memory, networking and other system energy.
                let tok_per_joule = out.decode_tok_s.zip(load_power_w)
                    .filter(|(_, watts)| *watts > 0 && power_source == "measured_active_w")
                    .map(|(speed, watts)| speed / f64::from(watts));
                passed_targets += 1;
                runs.push(json!({
                    "target_kind": target.target_kind,
                    "node_id": target.node_id,
                    "worker_id": target.worker_id,
                    "model": target.model,
                    "gpu_model": target.gpu_model,
                    "engine": target.engine,
                    "rpc_peers": target.rpc_peers,
                    "context_tokens": target.context_tokens,
                    "kv_cache_quant": target.kv_cache_quant,
                    "ok": true,
                    "synthetic": false,
                    "measurement_version": 2,
                    "warmup_executed": warmup_executed,
                    "timing_source": out.timing_source,
                    "ttft_ms": out.ttft_ms,
                    "prompt_ms": out.prompt_ms,
                    "decode_ms": out.decode_ms,
                    "elapsed_ms": out.elapsed_ms,
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "prompt_tok_s": out.prompt_tok_s,
                    "decode_tok_s": out.decode_tok_s,
                    "output_tok_s": out.output_tok_s(),
                    "output_rate_source": "reported_completion_tokens_over_response_wall_time",
                    "token_count_source": "upstream_usage",
                    "ttft_source": out.ttft_ms.map(|_| "first_streamed_output"),
                    "decode_rate_source": out.decode_tok_s.map(|_| "engine_timings"),
                    "prompt_rate_source": out.prompt_tok_s.map(|_| "engine_timings"),
                    "load_power_w": load_power_w,
                    "idle_power_w": idle_power_w,
                    "gpu_power_w": load_power_w,
                    "power_source": power_source,
                    "power_scope_complete": power_source == "measured_active_w",
                    "tok_per_joule": tok_per_joule,
                    "efficiency_scope": "sampled_gpu_power_estimate_excludes_host_energy",
                    "power_attribution": "device_sensors_include_other_processes",
                }));
            }
            Ok(out) => {
                runs.push(json!({
                    "target_kind": target.target_kind,
                    "node_id": target.node_id,
                    "worker_id": target.worker_id,
                    "model": target.model,
                    "gpu_model": target.gpu_model,
                    "engine": target.engine,
                    "rpc_peers": target.rpc_peers,
                    "context_tokens": target.context_tokens,
                    "kv_cache_quant": target.kv_cache_quant,
                    "ok": false,
                    "synthetic": false,
                    "measurement_version": 2,
                    "warmup_executed": warmup_executed,
                    "timing_source": out.timing_source,
                    "ttft_ms": out.ttft_ms,
                    "prompt_ms": out.prompt_ms,
                    "decode_ms": out.decode_ms,
                    "elapsed_ms": out.elapsed_ms,
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "load_power_w": load_power_w,
                    "idle_power_w": idle_power_w,
                    "gpu_power_w": load_power_w,
                    "power_source": power_source,
                    "power_scope_complete": power_source == "measured_active_w",
                    "error": if out.completion_tokens.is_none() {
                        "completion_token_usage_unavailable"
                    } else {
                        "zero_completion_tokens"
                    },
                }));
            }
            Err(err) => {
                runs.push(json!({
                    "target_kind": target.target_kind,
                    "node_id": target.node_id,
                    "worker_id": target.worker_id,
                    "model": target.model,
                    "gpu_model": target.gpu_model,
                    "engine": target.engine,
                    "rpc_peers": target.rpc_peers,
                    "context_tokens": target.context_tokens,
                    "kv_cache_quant": target.kv_cache_quant,
                    "ok": false,
                    "synthetic": false,
                    "measurement_version": 2,
                    "warmup_executed": warmup_executed,
                    "load_power_w": load_power_w,
                    "idle_power_w": idle_power_w,
                    "gpu_power_w": load_power_w,
                    "power_source": power_source,
                    "power_scope_complete": power_source == "measured_active_w",
                    "error": err,
                }));
            }
        }
    }

    let bench_ok = passed_targets > 0;
    let bench_msg = if runs.is_empty() {
        "No warm inference model is currently loaded on any eligible online node. Load or serve a model first, then re-run.".to_string()
    } else if passed_targets == 0 {
        format!("All {} benchmark target(s) failed.", runs.len())
    } else {
        format!("Benchmarked {passed_targets}/{} active target(s) successfully.", runs.len())
    };
    let benchmarked_at_epoch_ms = crate::now_epoch_ms();
    let report = json!({
        "ok": bench_ok,
        "synthetic": false,
                    "measurement_version": 2,
        "warmup_requested": run_warmup,
        "message": bench_msg,
        "tested_targets": runs.len(),
        "passed_targets": passed_targets,
        "skipped_targets": skipped_targets,
        "max_tokens": max_tokens,
        "runs": runs,
        "benchmarked_at_utc": utc_now(),
        "benchmarked_at_epoch_ms": benchmarked_at_epoch_ms,
        "age_seconds": 0,
    });
    if let Ok(mut last) = st.last_benchmark.lock() {
        *last = Some(report.clone());
    }
    let _ = st.ws_notify.send(());
    (StatusCode::OK, Json(report)).into_response()
}

/// `GET /v1/rustmesh/benchmark/last`: Returns the latest cluster A/B benchmark report with live `age_seconds`.
pub async fn cluster_benchmark_last_handler(State(st): State<DaemonState>) -> Json<Value> {
    let now_ms = crate::now_epoch_ms();
    let mut age_seconds: Option<u64> = None;
    let last = st.last_benchmark.lock().ok().and_then(|g| g.clone()).map(|mut rep| {
        let age_s = rep
            .get("benchmarked_at_epoch_ms")
            .and_then(Value::as_u64)
            .map(|ts| now_ms.saturating_sub(ts) / 1000)
            .unwrap_or(0);
        age_seconds = Some(age_s);
        if let Some(obj) = rep.as_object_mut() {
            obj.insert("age_seconds".to_string(), json!(age_s));
        }
        rep
    });
    Json(json!({
        "ok": true,
        "emitted_at_epoch_ms": now_ms,
        "age_seconds": age_seconds,
        "last_benchmark": last,
    }))
}

/// `POST /v1/rustmesh/disaggregated/plan`: Plans live DistServe 2-stage Prefill->Decode handoff.
pub async fn disaggregated_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let prompt_tokens = payload
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(16_384) as u32;
    let tel = st.telemetry_rx.borrow().clone();
    let candidates = build_live_parallax_candidates(&st, &tel);
    let plan = plan_live_disaggregated_handoff(prompt_tokens, &candidates);
    Json(json!({
        "ok": true,
        "disaggregated_plan": plan,
        "checked_at_utc": utc_now(),
    }))
}

/// `POST /v1/rustmesh/disaggregated/execute`: Executes a live 2-stage DistServe prefill-decode
/// split across available cluster nodes (Stage 1: prefill/KV-warm on highest-TFLOPS node;
/// Stage 2: continuous decode on highest-bandwidth available node).
pub async fn disaggregated_execute_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let prompt = payload
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("Summarise the key architecture advantages of RustMesh.");
    let max_tokens = payload
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(128)
        .clamp(8, 2048);
    let tel = st.telemetry_rx.borrow().clone();
    let candidates = build_live_parallax_candidates(&st, &tel);
    let est_prompt_toks = ((prompt.len() / 4).max(32)) as u32;
    let plan = plan_live_disaggregated_handoff(est_prompt_toks, &candidates);

    let hub_local_gpu_excluded = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false)
        || st
            .patrol
            .lock()
            .map(|mut p| {
                let th = p.thresholds.clone();
                let latched = p.update_thermal_hysteresis_latch(
                    &st.mesh_hub.identity.node_id,
                    tel.gpu_temp_c,
                    th.thermal_auto_yield_c,
                    th.thermal_resume_c,
                    now_epoch_s(),
                );
                latched || tel.gpu_temp_c >= th.thermal_auto_yield_c
            })
            .unwrap_or(false);

    let managed_ready_worker: Option<(String, String, String)> = st
        .supervisor
        .lock()
        .ok()
        .and_then(|mut sup| {
            sup.list_workers()
                .into_iter()
                .find(|w| w.ready && !w.served_model_alias.trim().is_empty())
                .map(|w| {
                    let origin = format!("http://127.0.0.1:{}", w.port);
                    (
                        format!("{origin}/v1/chat/completions"),
                        origin,
                        w.served_model_alias,
                    )
                })
        });

    let resolve_url_origin_and_model = |nid: &str| -> Option<(String, String, String)> {
        if nid == st.mesh_hub.identity.node_id {
            if hub_local_gpu_excluded {
                return None;
            }
            if let Some(mw) = managed_ready_worker.clone() {
                return Some(mw);
            }
            let m = tel.warm_residents.first()?.clone();
            let base = st.upstream_openai_base.trim_end_matches('/');
            let origin = base.strip_suffix("/v1").unwrap_or(base).to_string();
            return Some((format!("{base}/chat/completions"), origin, m));
        }
        st.mesh_hub
            .registry
            .openai_tunnel_peers()
            .into_iter()
            .find(|(id, _, r)| id == nid && r.last_http_tunnel_error.is_none())
            .and_then(|(_, base, r)| {
                let m = r.node.warm_models.first()?.clone();
                let clean = base.trim_end_matches('/');
                let origin = clean.strip_suffix("/v1").unwrap_or(clean).to_string();
                Some((format!("{clean}/chat/completions"), origin, m))
            })
    };

    let t0 = Instant::now();
    // Stage 1: Prefill on highest-TFLOPS node + live compressed KV-slot save/transfer/restore
    // via `llama-server` `/slots/0?action=save|restore` + pure-Rust `ByteShuffle + ZipNN + LZ4`.
    let mut prefill_ms = 0.0;
    let mut kv_transfer_stats = json!({
        "attempted": false,
        "succeeded": false,
        "codec": "adaptive_byte_shuffle_zipnn_lz4",
    });
    let mut disagg_mode = "warm_prefix_probe_fallback";

    let prefill_target = resolve_url_origin_and_model(&plan.prefill_node_id);
    let decode_target = resolve_url_origin_and_model(&plan.decode_node_id)
        .or_else(|| prefill_target.clone());

    let Some((dec_url, dec_origin, dec_model)) = decode_target else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "ok": false,
                "disaggregation_mode": "unavailable",
                "disaggregated_plan": plan,
                "error": "No eligible warm inference model currently loaded on prefill or decode nodes.",
            })),
        )
            .into_response();
    };

    let slot_filename = format!("disagg_{}_{}.bin", std::process::id(), now_epoch_s());
    let slot_dir = crate::runtime_dir_path().join("kv_slots");
    let slot_file_path = slot_dir.join(&slot_filename);

    if let Some((pf_url, pf_origin, pf_model)) = prefill_target {
        let tp = Instant::now();
        let pf_ok = st
            .http_client
            .post(&pf_url)
            .timeout(Duration::from_secs(45))
            .json(&json!({
                "model": pf_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1,
                "temperature": 0.0,
                "cache_prompt": true,
            }))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success());
        prefill_ms = (tp.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;

        if pf_ok {
            // Attempt real KV-slot save -> pure-Rust compressed wire handoff -> restore!
            let t_kv = Instant::now();
            let save_resp = st
                .http_client
                .post(format!("{pf_origin}/slots/0?action=save"))
                .timeout(Duration::from_secs(20))
                .json(&json!({ "filename": slot_filename }))
                .send()
                .await;
            if let Ok(sr) = save_resp {
                if sr.status().is_success() {
                    let save_json: Value = sr.json().await.unwrap_or_else(|_| json!({}));
                    // Compress & verify the saved raw KV slot bytes using our pure-Rust wire codec.
                    let slot_path_c = slot_file_path.clone();
                    let comp_res = tokio::task::spawn_blocking(move || -> Result<(usize, usize, String, f64, f64), String> {
                        let raw = std::fs::read(&slot_path_c)
                            .map_err(|e| format!("read slot file failed: {e}"))?;
                        let raw_len = raw.len();
                        let mut wire = Vec::new();
                        let mut s1 = Vec::new();
                        let mut s2 = Vec::new();
                        let mut recovered = Vec::new();
                        let tc = Instant::now();
                        let enc = rustmesh_net::encode_rpc_frame(
                            &raw,
                            rustmesh_net::RpcWireCodec::AdaptiveByteShuffleLz4,
                            &mut wire,
                            &mut s1,
                            &mut s2,
                        );
                        let comp_ms = (tc.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                        let td = Instant::now();
                        rustmesh_net::decode_rpc_frame_payload(enc, &wire[8..], &mut recovered, &mut s2)?;
                        let decomp_ms = (td.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                        if recovered != raw {
                            return Err("KV slot compressed handoff round-trip verification mismatch".into());
                        }
                        Ok((raw_len, wire.len(), enc.as_str().to_string(), comp_ms, decomp_ms))
                    })
                    .await;

                    let restore_ok = st
                        .http_client
                        .post(format!("{dec_origin}/slots/0?action=restore"))
                        .timeout(Duration::from_secs(20))
                        .json(&json!({ "filename": slot_filename }))
                        .send()
                        .await
                        .is_ok_and(|r| r.status().is_success());

                    let kv_total_ms = (t_kv.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
                    if let Ok(Ok((raw_b, wire_b, enc_name, comp_ms, decomp_ms))) = comp_res {
                        let ratio = if wire_b > 0 {
                            ((raw_b as f64 / wire_b as f64) * 100.0).round() / 100.0
                        } else {
                            1.0
                        };
                        if restore_ok {
                            disagg_mode = "live_compressed_kv_slot_transfer";
                        }
                        kv_transfer_stats = json!({
                            "attempted": true,
                            "succeeded": restore_ok,
                            "encoding": enc_name,
                            "raw_kv_bytes": raw_b,
                            "wire_kv_bytes": wire_b,
                            "compression_ratio_x": ratio,
                            "compress_ms": comp_ms,
                            "decompress_ms": decomp_ms,
                            "total_handoff_ms": kv_total_ms,
                            "tokens_saved": save_json.get("n_saved").cloned().unwrap_or(json!(null)),
                        });
                    }
                    let _ = tokio::fs::remove_file(&slot_file_path).await;
                }
            }
        }
    }

    let td = Instant::now();
    match st
        .http_client
        .post(&dec_url)
        .timeout(Duration::from_secs(120))
        .json(&json!({
            "model": dec_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.1,
            "cache_prompt": true,
        }))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => {
            let decode_ms = (td.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
            let body = match resp.json::<Value>().await {
                Ok(v) => v,
                Err(e) => {
                    return (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({
                            "ok": false,
                            "disaggregation_mode": disagg_mode,
                            "disaggregated_plan": plan,
                            "kv_transfer": kv_transfer_stats,
                            "error": format!("decode_invalid_json:{e}"),
                        })),
                    )
                        .into_response();
                }
            };
            let content = body
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "disaggregation_mode": disagg_mode,
                    "kv_transfer": kv_transfer_stats,
                    "disaggregated_plan": plan,
                    "stage1_prefill_ms": prefill_ms,
                    "stage2_decode_ms": decode_ms,
                    "total_elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
                    "decoded_model": dec_model,
                    "content": content,
                    "timings": body.get("timings").cloned().unwrap_or_else(|| json!({})),
                    "usage": body.get("usage").cloned().unwrap_or_else(|| json!({})),
                })),
            )
                .into_response()
        }
        Ok(resp) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "disaggregated_plan": plan, "error": format!("decode_http_{}", resp.status().as_u16()) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "disaggregated_plan": plan, "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use axum::Router;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[test]
    fn ota_smb_recovery_preserves_peer_refusals() {
        assert!(ota_permits_smb_recovery(
            "Direct rename of running binary failed (permission denied or locked, and not running under rustmesh-tray supervisor)."
        ));
        for message in [
            "PEER_INFERENCE_BUSY: local worker is serving",
            "UPDATE_BUSY: another update owns the peer",
            "UPDATE_STATE_UNAVAILABLE: cannot confirm idle",
            "Pre-swap BLAKE3 verification failed",
            "Staged binary failed --help pre-flight smoke check",
            "Direct rename is not the reason for this refusal",
            "",
        ] {
            assert!(!ota_permits_smb_recovery(message), "{message}");
        }
    }

    #[test]
    fn active_power_sampler_averages_upper_plateau_and_extracts_kv_quant() {
        assert_eq!(compute_active_power_from_samples(vec![]), None);
        assert_eq!(compute_active_power_from_samples(vec![0, 0]), None);
        // Ramp [35W, 180W, 300W, 320W] -> upper half [300, 320] averages 310W
        assert_eq!(
            compute_active_power_from_samples(vec![35, 320, 180, 300]),
            Some(310)
        );
        let opts = vec![
            "auto_hw_probe=cuda".to_string(),
            "flash_attn=on,kv_quant=q8_0".to_string(),
        ];
        assert_eq!(extract_worker_kv_quant(&opts).as_deref(), Some("q8_0"));
    }

    #[test]
    fn benchmark_requires_usage_and_observes_only_generated_stream_output() {
        let start = Instant::now();
        let mut state = BenchmarkSseState::default();
        state.push_bytes(b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call\"}]}}]}\r\n\r\n");
        assert!(state.first_token_at.is_none());
        // UTF-8 and SSE event boundaries may each span transport chunks.
        let event = "data: {\"choices\":[{\"delta\":\ndata: {\"content\":\"雪\"}}]}\n\n";
        for byte in event.as_bytes() {
            state.push_bytes(&[*byte]);
        }
        assert!(state.first_token_at.is_some());
        state.finish();
        let unreported = state.outcome(start, start.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(unreported.completion_tokens, None);
        assert_eq!(unreported.prompt_tokens, None);
        assert_eq!(unreported.decode_tok_s, None);
        assert_eq!(unreported.output_tok_s(), None);
        assert!(state.upstream_error.is_none());
        state.push_bytes(b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n");
        let reported = state.outcome(start, 100.0);
        assert_eq!(reported.completion_tokens, Some(2));
        assert_eq!(reported.output_tok_s(), Some(20.0));
        assert_eq!(reported.decode_ms, None);
        assert_eq!(reported.decode_tok_s, None);

        let value = json!({
            "choices": [{"message": {"content": "words are not tokenizer counts"}}],
            "timings": {"prompt_ms": 2.0, "predicted_ms": 4.0,
                "prompt_per_second": 500.0, "predicted_per_second": 250.0}
        });
        let json_out = BenchmarkTimedOutcome::from_json(&value, 50.0, true).unwrap();
        assert_eq!(json_out.ttft_ms, None);
        assert_eq!(json_out.prompt_tokens, None);
        assert_eq!(json_out.completion_tokens, None);
        assert_eq!(json_out.output_tok_s(), None);
        assert_eq!(json_out.prompt_ms, Some(2.0));
        assert_eq!(json_out.decode_ms, Some(4.0));
        assert_eq!(json_out.decode_tok_s, Some(250.0));
    }

    #[tokio::test]
    async fn trustworthy_benchmark_runs_warmup_measures_sse_ttft_falls_back_and_rejects_zero_tokens() {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum MockMode {
            SseStream,
            RejectStreamJsonFallback,
            ZeroTokens,
        }

        let mode = Arc::new(Mutex::new(MockMode::SseStream));
        let warmup_hits = Arc::new(AtomicUsize::new(0));
        let mode_srv = Arc::clone(&mode);
        let warmup_srv = Arc::clone(&warmup_hits);

        let mock_upstream = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(req): Json<Value>| {
                let m = *mode_srv.lock().expect("mode lock");
                let wh = Arc::clone(&warmup_srv);
                async move {
                    let max_t = req.get("max_tokens").and_then(Value::as_u64).unwrap_or(0);
                    let wants_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if max_t == 4 && !wants_stream {
                        wh.fetch_add(1, Ordering::SeqCst);
                        return (
                            StatusCode::OK,
                            Json(json!({
                                "id": "warmup-1",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}}],
                                "usage": {"prompt_tokens": 6, "completion_tokens": 1}
                            })),
                        )
                            .into_response();
                    }
                    match m {
                        MockMode::SseStream => {
                            tokio::time::sleep(Duration::from_millis(12)).await;
                            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"fn \"}}]}\n\n\
                                       data: {\"choices\":[{\"delta\":{\"content\":\"fast_fnv1a\"}}]}\n\n\
                                       data: {\"choices\":[{\"delta\":{\"content\":\"() {}\"}}],\"usage\":{\"prompt_tokens\":24,\"completion_tokens\":18}}\n\n\
                                       data: [DONE]\n\n";
                            (
                                StatusCode::OK,
                                [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                                sse,
                            )
                                .into_response()
                        }
                        MockMode::RejectStreamJsonFallback => {
                            if wants_stream {
                                (
                                    StatusCode::BAD_REQUEST,
                                    Json(json!({"error": "streaming_not_supported"})),
                                )
                                    .into_response()
                            } else {
                                (
                                    StatusCode::OK,
                                    Json(json!({
                                        "id": "fb-1",
                                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "fn fast_fnv1a() -> u64 { 0 }"}}],
                                        "usage": {"prompt_tokens": 20, "completion_tokens": 12}
                                    })),
                                )
                                    .into_response()
                            }
                        }
                        MockMode::ZeroTokens => {
                            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":0}}\n\ndata: [DONE]\n\n";
                            (
                                StatusCode::OK,
                                [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                                sse,
                            )
                                .into_response()
                        }
                    }
                }
            }),
        );
        let up_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock upstream");
        let up_addr = up_listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            let _ = axum::serve(up_listener, mock_upstream).await;
        });

        let hub = Arc::new(
            crate::MeshQuicHub::bind(
                "127.0.0.1:0".parse().expect("addr"),
                crate::MeshNodeIdentity::generate(),
                "bench-test-cluster",
            )
            .expect("bind quic hub"),
        );
        let init_tel = crate::CachedWorkstationTelemetry {
            warm_residents: vec!["test-bench-model-8b".to_string()],
            ..Default::default()
        };
        let (_tx, rx) = tokio::sync::watch::channel(init_tel);
        let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(16);
        let rt_dir = std::env::temp_dir().join(format!(
            "rm_bench_test_{}",
            crate::Uuid::new_v4().simple()
        ));
        let _ = std::fs::create_dir_all(&rt_dir);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind daemon");
        let addr = listener.local_addr().expect("daemon addr");
        let state = DaemonState {
            engine: Arc::new(Mutex::new(crate::RustMeshFrontierEngine::new())),
            patrol: Arc::new(Mutex::new(crate::SystemOwnerPatrolEngine::new())),
            supervisor: Arc::new(Mutex::new(crate::RealProcessSupervisor::new())),
            mesh_hub: hub,
            telemetry_rx: rx,
            ws_notify,
            hub_pcie_power: Arc::new(crate::HubPciePowerSnapshot::default()),
            queue_waiters: Arc::new(Mutex::new(std::collections::BTreeMap::new())),
            response_cache: Arc::new(Mutex::new(crate::DeterministicResponseCache::default())),
            sticky_kv_slots: Arc::new(Mutex::new(crate::StickyKvSlotTable::new(4))),
            yield_state: Arc::new(Mutex::new(crate::LocalGpuYieldState::default())),
            workloads: Arc::new(Mutex::new(crate::persistence::LiveWorkloadTracker::default())),
            pull_jobs: Arc::new(Mutex::new(std::collections::BTreeMap::new())),
            model_sync: Arc::new(Mutex::new(super::super::ClusterModelSyncState::default())),
            last_benchmark: Arc::new(Mutex::new(None)),
            oob_store: Arc::new(Mutex::new(crate::oob_recovery::OobRecoveryStore::default())),
            oob_config_path: rt_dir.join("oob.json"),
            patrol_run_lock: Arc::new(tokio::sync::Mutex::new(())),
            persist_lock: Arc::new(tokio::sync::Mutex::new(())),
            runtime_telemetry: crate::runtime_telemetry::RuntimeTelemetry::new(),
            engine_bootstrap: Arc::new(Mutex::new(crate::EngineBootstrapStatus::default())),
            security: crate::rbac_and_audit::EnterpriseSecurityManager::new(&rt_dir, None),
            alert_webhook: crate::trace_and_webhooks::AlertWebhookSink::new(&rt_dir),
            http_client: reqwest::Client::new(),
            configured_http_bind: addr.to_string(),
            upstream_openai_base: format!("http://{up_addr}/v1"),
            api_key: None,
            started_at: Instant::now(),
        };
        let app = crate::build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::new();

        // 1. SSE streaming pass with 4-token warmup enabled by default
        let r1: Value = client
            .post(format!("http://{addr}/v1/rustmesh/benchmark/run"))
            .json(&json!({ "max_tokens": 32 }))
            .send()
            .await
            .expect("send bench 1")
            .json()
            .await
            .expect("json bench 1");
        assert_eq!(r1["ok"], json!(true));
        assert_eq!(r1["synthetic"], json!(false));
        assert_eq!(warmup_hits.load(Ordering::SeqCst), 1);
        let run1 = &r1["runs"][0];
        assert_eq!(run1["ok"], json!(true));
        assert_eq!(run1["warmup_executed"], json!(true));
        assert_eq!(run1["completion_tokens"], json!(18));
        assert_eq!(run1["timing_source"], json!("sse_first_token_wall_clock"));
        assert!(run1["ttft_ms"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(run1["decode_ms"].is_null());
        assert!(run1["decode_tok_s"].is_null());
        assert!(run1["prompt_tok_s"].is_null());
        assert!(run1["output_tok_s"].as_f64().is_some_and(|rate| rate > 0.0));
        assert!(run1["power_source"].as_str().is_some());
        if run1["power_source"] == json!("unavailable") {
            assert!(run1["load_power_w"].is_null(), "unavailable power sensor MUST NOT fabricate watts");
            assert!(run1["tok_per_joule"].is_null(), "tok_per_joule MUST be null when power sensor unavailable");
        } else {
            assert!(run1["load_power_w"].as_u64().unwrap_or(0) > 0);
            assert!(run1["tok_per_joule"].is_null(), "decode speed was not reported");
        }

        // Check `GET /v1/rustmesh/benchmark/last` exposes live `age_seconds`
        let last_rep: Value = client
            .get(format!("http://{addr}/v1/rustmesh/benchmark/last"))
            .send()
            .await
            .expect("get last bench")
            .json()
            .await
            .expect("json last bench");
        assert!(last_rep["age_seconds"].is_number());
        assert!(last_rep["last_benchmark"]["age_seconds"].is_number());

        // 2. Non-stream JSON fallback when upstream rejects `stream: true`, with `warmup: false`
        *mode.lock().expect("mode lock") = MockMode::RejectStreamJsonFallback;
        let r2: Value = client
            .post(format!("http://{addr}/v1/rustmesh/benchmark/run"))
            .json(&json!({ "max_tokens": 32, "warmup": false }))
            .send()
            .await
            .expect("send bench 2")
            .json()
            .await
            .expect("json bench 2");
        assert_eq!(r2["ok"], json!(true));
        assert_eq!(warmup_hits.load(Ordering::SeqCst), 1, "warmup:false must skip warmup");
        assert_eq!(r2["runs"][0]["warmup_executed"], json!(false));
        assert_eq!(r2["runs"][0]["timing_source"], json!("json_nonstream_fallback"));
        assert_eq!(r2["runs"][0]["completion_tokens"], json!(12));
        assert!(r2["runs"][0]["ttft_ms"].is_null());
        assert!(r2["runs"][0]["decode_tok_s"].is_null());
        assert!(r2["runs"][0]["prompt_tok_s"].is_null());
        assert!(r2["runs"][0]["output_tok_s"].as_f64().is_some_and(|rate| rate > 0.0));

        // 3. Zero completion tokens MUST be marked `ok: false`
        *mode.lock().expect("mode lock") = MockMode::ZeroTokens;
        let r3: Value = client
            .post(format!("http://{addr}/v1/rustmesh/benchmark/run"))
            .json(&json!({ "max_tokens": 32, "warmup": false }))
            .send()
            .await
            .expect("send bench 3")
            .json()
            .await
            .expect("json bench 3");
        assert_eq!(r3["ok"], json!(false));
        assert_eq!(r3["passed_targets"], json!(0));
        assert_eq!(r3["runs"][0]["ok"], json!(false));
        assert_eq!(r3["runs"][0]["error"], json!("zero_completion_tokens"));

        let _keep_tx = _tx;
        let _ = std::fs::remove_dir_all(&rt_dir);
    }

    #[test]
    fn detect_executable_platform_recognizes_pe_elf_macho_and_rejects_invalid() {
        // 1. Windows PE x86_64 (`0x8664`) & aarch64 (`0xAA64`)
        let mut pe_x64 = vec![0u8; 96];
        pe_x64[0..2].copy_from_slice(b"MZ");
        pe_x64[0x3C..0x40].copy_from_slice(&64u32.to_le_bytes());
        pe_x64[64..68].copy_from_slice(b"PE\0\0");
        pe_x64[68..70].copy_from_slice(&0x8664u16.to_le_bytes());
        assert_eq!(
            detect_executable_platform(&pe_x64),
            Some(("windows", "x86_64"))
        );

        let mut pe_arm64 = pe_x64.clone();
        pe_arm64[68..70].copy_from_slice(&0xAA64u16.to_le_bytes());
        assert_eq!(
            detect_executable_platform(&pe_arm64),
            Some(("windows", "aarch64"))
        );

        // 2. Linux ELF x86_64 (`e_machine = 62`) & aarch64 (`e_machine = 183`), rejecting 32-bit & non-exec ELF
        let mut elf_x64 = vec![0u8; 64];
        elf_x64[0..4].copy_from_slice(b"\x7fELF");
        elf_x64[4] = 2; // ELFCLASS64
        elf_x64[5] = 1; // ELFDATA2LSB
        elf_x64[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN (PIE executable)
        elf_x64[18..20].copy_from_slice(&62u16.to_le_bytes());
        assert_eq!(
            detect_executable_platform(&elf_x64),
            Some(("linux", "x86_64"))
        );

        let mut elf_arm64 = elf_x64.clone();
        elf_arm64[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf_arm64[18..20].copy_from_slice(&183u16.to_le_bytes());
        assert_eq!(
            detect_executable_platform(&elf_arm64),
            Some(("linux", "aarch64"))
        );

        let mut elf_32bit = elf_x64.clone();
        elf_32bit[4] = 1; // ELFCLASS32 -> must reject
        assert_eq!(detect_executable_platform(&elf_32bit), None);

        let mut elf_rel = elf_x64.clone();
        elf_rel[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL object file -> must reject
        assert_eq!(detect_executable_platform(&elf_rel), None);

        // Windows PE DLL (`Characteristics & 0x2000 != 0`) MUST be rejected
        let mut pe_dll = pe_x64.clone();
        pe_dll[64 + 22..64 + 24].copy_from_slice(&0x2000u16.to_le_bytes());
        assert_eq!(detect_executable_platform(&pe_dll), None);

        // 3. macOS Mach-O 64-bit little-endian (`0xCFFAEDFE` on disk / `0xFEEDFACF` u32 LE) & big-endian
        let mut macho_arm64 = vec![0u8; 32];
        macho_arm64[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
        macho_arm64[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
        assert_eq!(
            detect_executable_platform(&macho_arm64),
            Some(("macos", "aarch64"))
        );

        let mut macho_x64_be = vec![0u8; 32];
        macho_x64_be[0..4].copy_from_slice(&0xFEED_FACFu32.to_be_bytes());
        macho_x64_be[4..8].copy_from_slice(&0x0100_0007u32.to_be_bytes());
        assert_eq!(
            detect_executable_platform(&macho_x64_be),
            Some(("macos", "x86_64"))
        );

        // 4. macOS Universal Fat (`0xCAFEBABE` with 1..=16 slices) vs 0 slices, >16 slices, truncated, & Java .class
        let fat_macho = [0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 0x02];
        assert_eq!(
            detect_executable_platform(&fat_macho),
            Some(("macos", "universal"))
        );
        let fat_zero = [0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 0x00];
        let fat_17 = [0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 17];
        let java_class = [0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 65];
        assert_eq!(detect_executable_platform(&fat_zero), None);
        assert_eq!(detect_executable_platform(&fat_17), None);
        assert_eq!(detect_executable_platform(&java_class), None);
        assert_eq!(detect_executable_platform(&[0xCA, 0xFE, 0xBA, 0xBE]), None);
        assert_eq!(detect_executable_platform(b"#!/bin/sh\necho hi\n"), None);

        // Filename confinement excludes backups, DLLs, and scripts
        assert!(is_allowed_ota_binary_filename("rustmesh-node.exe"));
        assert!(is_allowed_ota_binary_filename("rustmesh-node-macos-aarch64"));
        assert!(!is_allowed_ota_binary_filename("rustmesh-node.exe.old.1234"));
        assert!(!is_allowed_ota_binary_filename("rustmesh-node.exe.prev"));
        assert!(!is_allowed_ota_binary_filename("rustmesh-node.dll"));
        assert!(!is_allowed_ota_binary_filename("rustmesh-node.sh"));

        // 5. Cross-OS validation helper allows macOS universal for both x86_64 & aarch64 and rejects cross-OS mismatches
        let tmp_dir = std::env::temp_dir().join(format!(
            "rm_ota_hdr_test_{}",
            crate::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let elf_file = tmp_dir.join("rustmesh-node-linux-x86_64");
        std::fs::write(&elf_file, &elf_x64).expect("write elf");
        assert!(validate_ota_binary_for_target(&elf_file, "linux", "x86_64").is_ok());
        assert!(validate_ota_binary_for_target(&elf_file, "windows", "x86_64").is_err());
        assert!(validate_ota_binary_for_target(&elf_file, "linux", "aarch64").is_err());

        let fat_file = tmp_dir.join("rustmesh-node-macos-universal");
        std::fs::write(&fat_file, fat_macho).expect("write fat");
        assert!(validate_ota_binary_for_target(&fat_file, "macos", "aarch64").is_ok());
        assert!(validate_ota_binary_for_target(&fat_file, "macos", "x86_64").is_ok());
        assert!(validate_ota_binary_for_target(&fat_file, "linux", "aarch64").is_err());
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn heterogeneous_multi_os_ota_grouping_normalizes_platforms_and_manifests() {
        let peers = [
            ("win-peer-1", "Windows", "amd64"),
            ("mac-peer-1", "darwin", "arm64"),
            ("mac-peer-2", "macOS", "aarch64"),
            ("lin-peer-1", "linux", "x86_64"),
        ];
        let groups = group_ota_targets_by_platform(&peers, None, None);
        assert_eq!(groups.len(), 3, "must partition into 3 distinct normalized (os, arch) cohorts");
        assert_eq!(groups.get(&("windows", "x86_64")).unwrap(), &vec!["win-peer-1".to_string()]);
        assert_eq!(
            groups.get(&("macos", "aarch64")).unwrap(),
            &vec!["mac-peer-1".to_string(), "mac-peer-2".to_string()]
        );
        assert_eq!(groups.get(&("linux", "x86_64")).unwrap(), &vec!["lin-peer-1".to_string()]);

        // Signed manifest using normalized target_os/target_arch matches `std::env::consts` on macOS ARM64
        let hub_id = crate::MeshNodeIdentity::generate();
        let norm_os = normalize_ota_os("darwin");
        let norm_arch = normalize_ota_arch("arm64");
        assert_eq!((norm_os, norm_arch), ("macos", "aarch64"));
        let manifest = hub_id.sign_binary_update_manifest(
            "2.5.0",
            norm_os,
            norm_arch,
            "rustmesh-node-macos-aarch64",
            1_048_576,
            "a".repeat(64).as_str(),
            600,
        );
        assert_eq!(manifest.target_os, "macos");
        assert_eq!(manifest.target_arch, "aarch64");
        assert!(rustmesh_net::verify_binary_update_manifest(
            &manifest,
            &hub_id.pubkey_hex,
            now_epoch_s()
        )
        .is_ok());
    }

    #[tokio::test]
    async fn fleet_update_all_with_zero_peers_returns_ok_false_and_409_when_in_flight() {
        let hub = Arc::new(
            crate::MeshQuicHub::bind(
                "127.0.0.1:0".parse().expect("addr"),
                crate::MeshNodeIdentity::generate(),
                "ota-zero-peer-cluster",
            )
            .expect("bind quic hub"),
        );
        let (_tx, rx) = tokio::sync::watch::channel(crate::CachedWorkstationTelemetry::default());
        let (ws_notify, _) = tokio::sync::broadcast::channel::<()>(16);
        let rt_dir = std::env::temp_dir().join(format!(
            "rm_ota_zero_test_{}",
            crate::Uuid::new_v4().simple()
        ));
        let _ = std::fs::create_dir_all(&rt_dir);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state = DaemonState {
            engine: Arc::new(Mutex::new(crate::RustMeshFrontierEngine::new())),
            patrol: Arc::new(Mutex::new(crate::SystemOwnerPatrolEngine::new())),
            supervisor: Arc::new(Mutex::new(crate::RealProcessSupervisor::new())),
            mesh_hub: hub,
            telemetry_rx: rx,
            ws_notify,
            hub_pcie_power: Arc::new(crate::HubPciePowerSnapshot::default()),
            queue_waiters: Arc::new(Mutex::new(std::collections::BTreeMap::new())),
            response_cache: Arc::new(Mutex::new(crate::DeterministicResponseCache::default())),
            sticky_kv_slots: Arc::new(Mutex::new(crate::StickyKvSlotTable::new(4))),
            yield_state: Arc::new(Mutex::new(crate::LocalGpuYieldState::default())),
            workloads: Arc::new(Mutex::new(crate::persistence::LiveWorkloadTracker::default())),
            pull_jobs: Arc::new(Mutex::new(std::collections::BTreeMap::new())),
            model_sync: Arc::new(Mutex::new(super::super::ClusterModelSyncState::default())),
            last_benchmark: Arc::new(Mutex::new(None)),
            oob_store: Arc::new(Mutex::new(crate::oob_recovery::OobRecoveryStore::default())),
            oob_config_path: rt_dir.join("oob.json"),
            patrol_run_lock: Arc::new(tokio::sync::Mutex::new(())),
            persist_lock: Arc::new(tokio::sync::Mutex::new(())),
            runtime_telemetry: crate::runtime_telemetry::RuntimeTelemetry::new(),
            engine_bootstrap: Arc::new(Mutex::new(crate::EngineBootstrapStatus::default())),
            security: crate::rbac_and_audit::EnterpriseSecurityManager::new(&rt_dir, None),
            alert_webhook: crate::trace_and_webhooks::AlertWebhookSink::new(&rt_dir),
            http_client: reqwest::Client::new(),
            configured_http_bind: addr.to_string(),
            upstream_openai_base: "http://127.0.0.1:1/v1".to_string(),
            api_key: None,
            started_at: Instant::now(),
        };
        let app = crate::build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::new();

        // 1. Zero connected peers with `node_id: "all"` MUST return `ok: false` (never `ok: true`!)
        let resp = client
            .post(format!("http://{addr}/v1/rustmesh/fleet/update"))
            .json(&json!({ "node_id": "all" }))
            .send()
            .await
            .expect("send fleet update");
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.expect("json");
        assert_eq!(body["ok"], json!(false), "empty fleet update MUST return ok: false");
        assert_eq!(body["results"], json!([]));

        // 2. While OTA_IN_FLIGHT is held, overlapping acquisition and HTTP POST return conflict (409)
        let _held = OtaInFlightGuard::try_acquire().expect("acquire lock");
        assert!(
            OtaInFlightGuard::try_acquire().is_none(),
            "second concurrent acquire must fail while OTA_IN_FLIGHT is held"
        );
        let resp_409 = client
            .post(format!("http://{addr}/v1/rustmesh/fleet/update"))
            .json(&json!({ "node_id": "all" }))
            .send()
            .await
            .expect("send overlapping update");
        assert_eq!(resp_409.status(), StatusCode::CONFLICT);
        drop(_held);
        assert!(
            OtaInFlightGuard::try_acquire().is_some(),
            "lock must be released cleanly on guard drop"
        );

        let _keep_tx = _tx;
        let _ = std::fs::remove_dir_all(&rt_dir);
    }

    #[test]
    fn resolve_default_ota_binary_skips_wrong_arch_elf_in_earlier_root_and_picks_later_root() {
        let base = std::env::temp_dir().join(format!(
            "rm_ota_resolve_arch_test_{}",
            crate::Uuid::new_v4().simple()
        ));
        let root1 = base.join("root1");
        let root2 = base.join("root2");
        std::fs::create_dir_all(root1.join("linux")).expect("mkdir root1/linux");
        std::fs::create_dir_all(root2.join("linux")).expect("mkdir root2/linux");
        std::fs::create_dir_all(root1.join("macos")).expect("mkdir root1/macos");

        // Build minimal valid 64-byte Linux x86_64 and aarch64 ELF headers.
        let mut elf_x64 = vec![0u8; 64];
        elf_x64[0..4].copy_from_slice(b"\x7fELF");
        elf_x64[4] = 2; // ELFCLASS64
        elf_x64[5] = 1; // ELFDATA2LSB
        elf_x64[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        elf_x64[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64

        let mut elf_arm64 = elf_x64.clone();
        elf_arm64[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64

        // Place Linux x86_64 ELF in root1/linux/rustmesh-node AND Linux aarch64 ELF in root2/linux/rustmesh-node.
        let r1_bin = root1.join("linux").join("rustmesh-node");
        let r2_bin = root2.join("linux").join("rustmesh-node");
        std::fs::write(&r1_bin, &elf_x64).expect("write root1 x86_64 elf");
        std::fs::write(&r2_bin, &elf_arm64).expect("write root2 aarch64 elf");

        let roots = vec![root1.clone(), root2.clone()];
        let picked_arm64 = resolve_default_ota_binary_for_target("linux", "aarch64", &roots);
        assert_eq!(
            picked_arm64, r2_bin,
            "x86_64 ELF in root1 must be skipped so linux/aarch64 picks root2"
        );
        let picked_x64 = resolve_default_ota_binary_for_target("linux", "x86_64", &roots);
        assert_eq!(
            picked_x64, r1_bin,
            "linux/x86_64 must pick the matching x86_64 ELF in root1"
        );

        // Even a misnamed `rustmesh-node-linux-aarch64` in root1 containing x86_64 bytes must be skipped!
        let misnamed = root1.join("rustmesh-node-linux-aarch64");
        std::fs::write(&misnamed, &elf_x64).expect("write misnamed x86_64 elf");
        let picked_arm64_again = resolve_default_ota_binary_for_target("linux", "aarch64", &roots);
        assert_eq!(
            picked_arm64_again, r2_bin,
            "misnamed x86_64 binary in root1 must be skipped in favor of real aarch64 ELF in root2"
        );

        // macOS universal binary matches both aarch64 and x86_64.
        let fat_macho = [0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 0x02];
        let mac_uni = root1.join("rustmesh-node-macos-universal");
        std::fs::write(&mac_uni, fat_macho).expect("write universal macho");
        assert_eq!(
            resolve_default_ota_binary_for_target("macos", "aarch64", &roots),
            mac_uni
        );
        assert_eq!(
            resolve_default_ota_binary_for_target("macos", "x86_64", &roots),
            mac_uni
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}

