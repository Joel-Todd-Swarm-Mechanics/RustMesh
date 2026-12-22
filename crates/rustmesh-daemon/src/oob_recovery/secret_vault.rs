//! Cross-OS Native Credential Vault for Out-of-Band (OOB) Recovery Secrets.
//!
//! Stores per-node OOB credential references and secrets using the host OS's native secret store:
//! - **Windows:** Win32 DPAPI (`CryptProtectData` / `CryptUnprotectData` with
//!   `CRYPTPROTECT_UI_FORBIDDEN` and RustMesh domain entropy), persisted per-user under
//!   `<runtime_dir>/oob_vault/<key_id>.dpapi`.
//! - **macOS:** Native macOS Keychain via `/usr/bin/security -i` (feeding commands over stdin so
//!   secrets never appear in process `argv`), falling back to `0600` user-private storage only
//!   when running in a locked headless Keychain session.
//! - **Linux:** Freedesktop Secret Service (`secret-tool` over stdin), falling back to `0600`
//!   user-private storage under `<runtime_dir>/oob_vault/` when headless without D-Bus.

use std::path::{Path, PathBuf};

#[cfg(target_os = "windows")]
const VAULT_DOMAIN_ENTROPY: &[u8] = b"rustmesh-oob-secret-vault-v1";
#[cfg(any(target_os = "macos", target_os = "linux"))]
const VAULT_SERVICE_NAME: &str = "ai.rustmesh.oob";

/// Returns the human-readable active OS credential vault backend name.
pub fn active_secret_vault_backend_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "Windows DPAPI"
    }
    #[cfg(target_os = "macos")]
    {
        "macOS Keychain"
    }
    #[cfg(target_os = "linux")]
    {
        "Linux Secret Service"
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        "OS Private File (0600)"
    }
}

/// Validates and normalizes an OOB vault key identifier (forbids path traversal, quotes, and
/// shell metacharacters).
pub fn sanitize_vault_key_id(raw: &str) -> Result<String, String> {
    let clean = raw.trim();
    if clean.is_empty() || clean.len() > 128 {
        return Err("Invalid OOB vault key identifier length.".into());
    }
    if !clean
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        || clean.contains("..")
        || clean.starts_with('.')
    {
        return Err(
            "Invalid OOB vault key identifier: must contain only [A-Za-z0-9._-] without traversal."
                .into(),
        );
    }
    Ok(clean.to_string())
}

/// Canonical per-node vault key identifier for a specific credential slot (`ssh_key` or `winrm_cred`).
pub fn oob_vault_key_id(node_id: &str, slot: &str) -> Result<String, String> {
    let nid = sanitize_vault_key_id(node_id)?;
    let sl = sanitize_vault_key_id(slot)?;
    Ok(format!("{nid}.{sl}"))
}

/// Returns the default OS-private directory backing DPAPI ciphertext blobs (Windows) or headless
/// `0600` fallback storage (Unix).
pub fn default_oob_vault_dir(oob_config_path: &Path) -> PathBuf {
    oob_config_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("oob_vault")
}

fn ensure_private_vault_dir(vault_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(vault_dir)
        .map_err(|e| format!("Failed creating OOB vault directory '{}': {e}", vault_dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(vault_dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn atomic_write_private_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        ensure_private_vault_dir(parent)?;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = path.with_extension(format!("tmp.{}.{nanos}", std::process::id()));
    {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        use std::io::Write as _;
        let mut f = opts
            .open(&tmp)
            .map_err(|e| format!("Failed creating OOB vault temp file: {e}"))?;
        f.write_all(bytes)
            .and_then(|_| f.sync_all())
            .map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                format!("Failed writing OOB vault temp file: {e}")
            })?;
    }
    if std::fs::rename(&tmp, path).is_err() {
        // Windows rename fails if destination already exists; replace cleanly.
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("Failed committing OOB vault blob '{}': {e}", path.display())
        })?;
    }
    Ok(())
}

#[cfg(target_os = "windows")]
mod win_dpapi {
    use super::VAULT_DOMAIN_ENTROPY;
    use std::ffi::c_void;

    #[repr(C)]
    struct DataBlob {
        cb_data: u32,
        pb_data: *mut u8,
    }

    const CRYPTPROTECT_UI_FORBIDDEN: u32 = 0x01;

    #[link(name = "crypt32")]
    unsafe extern "system" {
        fn CryptProtectData(
            p_data_in: *const DataBlob,
            sz_data_descr: *const u16,
            p_optional_entropy: *const DataBlob,
            pv_reserved: *mut c_void,
            p_prompt_struct: *mut c_void,
            dw_flags: u32,
            p_data_out: *mut DataBlob,
        ) -> i32;

        fn CryptUnprotectData(
            p_data_in: *const DataBlob,
            ppsz_data_descr: *mut *mut u16,
            p_optional_entropy: *const DataBlob,
            pv_reserved: *mut c_void,
            p_prompt_struct: *mut c_void,
            dw_flags: u32,
            p_data_out: *mut DataBlob,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    fn volatile_zero_slice(buf: &mut [u8]) {
        for b in buf.iter_mut() {
            // SAFETY: `b` points to an initialized writable byte in `buf`.
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }

    struct LocalFreeGuard(*mut u8, usize);
    impl Drop for LocalFreeGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // Wipe decrypted plaintext memory before releasing back to Windows heap.
                unsafe {
                    for i in 0..self.1 {
                        std::ptr::write_volatile(self.0.add(i), 0);
                    }
                    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
                    LocalFree(self.0.cast::<c_void>());
                }
            }
        }
    }

    pub fn protect(plaintext: &[u8]) -> Result<Vec<u8>, String> {
        let mut input = plaintext.to_vec();
        let mut entropy = VAULT_DOMAIN_ENTROPY.to_vec();
        let in_blob = DataBlob {
            cb_data: u32::try_from(input.len())
                .map_err(|_| "OOB vault secret exceeds 4 GiB DPAPI limit.".to_string())?,
            pb_data: input.as_mut_ptr(),
        };
        let ent_blob = DataBlob {
            cb_data: entropy.len() as u32,
            pb_data: entropy.as_mut_ptr(),
        };
        let mut out_blob = DataBlob {
            cb_data: 0,
            pb_data: std::ptr::null_mut(),
        };
        let ok = unsafe {
            CryptProtectData(
                &in_blob,
                std::ptr::null(),
                &ent_blob,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out_blob,
            )
        };
        volatile_zero_slice(&mut input);
        volatile_zero_slice(&mut entropy);
        volatile_zero_slice(&mut input);
        volatile_zero_slice(&mut entropy);
        if ok == 0 || out_blob.pb_data.is_null() {
            return Err("Windows DPAPI CryptProtectData failed for current user context.".into());
        }
        let _guard = LocalFreeGuard(out_blob.pb_data, out_blob.cb_data as usize);
        let cipher = unsafe {
            std::slice::from_raw_parts(out_blob.pb_data, out_blob.cb_data as usize).to_vec()
        };
        Ok(cipher)
    }

    pub fn unprotect(ciphertext: &[u8]) -> Result<Vec<u8>, String> {
        if ciphertext.is_empty() {
            return Err("Empty DPAPI ciphertext blob.".into());
        }
        let mut input = ciphertext.to_vec();
        let mut entropy = VAULT_DOMAIN_ENTROPY.to_vec();
        let in_blob = DataBlob {
            cb_data: u32::try_from(input.len())
                .map_err(|_| "DPAPI ciphertext exceeds 4 GiB.".to_string())?,
            pb_data: input.as_mut_ptr(),
        };
        let ent_blob = DataBlob {
            cb_data: entropy.len() as u32,
            pb_data: entropy.as_mut_ptr(),
        };
        let mut out_blob = DataBlob {
            cb_data: 0,
            pb_data: std::ptr::null_mut(),
        };
        let ok = unsafe {
            CryptUnprotectData(
                &in_blob,
                std::ptr::null_mut(),
                &ent_blob,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out_blob,
            )
        };
        volatile_zero_slice(&mut input);
        volatile_zero_slice(&mut entropy);
        if ok == 0 || out_blob.pb_data.is_null() {
            return Err(
                "Windows DPAPI CryptUnprotectData rejected corrupted or foreign-user ciphertext."
                    .into(),
            );
        }
        let _guard = LocalFreeGuard(out_blob.pb_data, out_blob.cb_data as usize);
        let plain = unsafe {
            std::slice::from_raw_parts(out_blob.pb_data, out_blob.cb_data as usize).to_vec()
        };
        Ok(plain)
    }
}

#[cfg(target_os = "macos")]
mod macos_keychain {
    use super::VAULT_SERVICE_NAME;
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    pub fn store(account: &str, secret: &str) -> Result<(), String> {
        let hex_val = hex::encode(secret.as_bytes());
        let mut child = Command::new("/usr/bin/security")
            .arg("-i")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed spawning macOS security CLI: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            let line = format!(
                "add-generic-password -U -a \"{account}\" -s \"{VAULT_SERVICE_NAME}\" -w \"{hex_val}\"\n"
            );
            stdin
                .write_all(line.as_bytes())
                .map_err(|e| format!("Failed writing macOS Keychain stdin command: {e}"))?;
        }
        let out = child
            .wait_with_output()
            .map_err(|e| format!("macOS Keychain command wait error: {e}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(format!(
                "macOS Keychain store failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ))
        }
    }

    pub fn load(account: &str) -> Result<Option<String>, String> {
        let out = Command::new("/usr/bin/security")
            .args([
                "find-generic-password",
                "-a",
                account,
                "-s",
                VAULT_SERVICE_NAME,
                "-w",
            ])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("Failed invoking macOS Keychain lookup: {e}"))?;
        if !out.status.success() {
            return Ok(None);
        }
        let hex_raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if hex_raw.is_empty() {
            return Ok(None);
        }
        let bytes = hex::decode(&hex_raw)
            .map_err(|e| format!("Corrupt macOS Keychain hex payload: {e}"))?;
        String::from_utf8(bytes)
            .map(Some)
            .map_err(|e| format!("Invalid UTF-8 in macOS Keychain secret: {e}"))
    }

    pub fn delete(account: &str) {
        let _ = Command::new("/usr/bin/security")
            .args([
                "delete-generic-password",
                "-a",
                account,
                "-s",
                VAULT_SERVICE_NAME,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

#[cfg(target_os = "linux")]
mod linux_secret_service {
    use super::VAULT_SERVICE_NAME;
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    pub fn store(account: &str, secret: &str) -> Result<(), String> {
        let mut child = Command::new("secret-tool")
            .args([
                "store",
                "--label=RustMesh OOB Credential",
                "service",
                VAULT_SERVICE_NAME,
                "account",
                account,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("secret-tool unavailable: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(secret.as_bytes())
                .map_err(|e| format!("Failed piping secret to secret-tool: {e}"))?;
        }
        let out = child
            .wait_with_output()
            .map_err(|e| format!("secret-tool wait error: {e}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(format!(
                "secret-tool store failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ))
        }
    }

    pub fn load(account: &str) -> Result<Option<String>, String> {
        let out = Command::new("secret-tool")
            .args(["lookup", "service", VAULT_SERVICE_NAME, "account", account])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("secret-tool lookup unavailable: {e}"))?;
        if !out.status.success() {
            return Ok(None);
        }
        let s = String::from_utf8_lossy(&out.stdout).to_string();
        if s.is_empty() {
            Ok(None)
        } else {
            Ok(Some(s))
        }
    }

    pub fn delete(account: &str) {
        let _ = Command::new("secret-tool")
            .args(["clear", "service", VAULT_SERVICE_NAME, "account", account])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Seals a secret string into the host OS credential vault and returns its canonical vault reference
/// (`"vault:<key_id>"`). Never logs or echoes secret contents.
pub fn store_oob_secret(vault_dir: &Path, key_id: &str, secret: &str) -> Result<String, String> {
    let clean_id = sanitize_vault_key_id(key_id)?;
    if secret.is_empty() {
        return Err("Refusing to store an empty secret in OOB vault.".into());
    }
    #[cfg(target_os = "windows")]
    {
        let cipher = win_dpapi::protect(secret.as_bytes())?;
        let blob_path = vault_dir.join(format!("{clean_id}.dpapi"));
        atomic_write_private_bytes(&blob_path, &cipher)?;
        Ok(format!("vault:{clean_id}"))
    }
    #[cfg(target_os = "macos")]
    {
        if macos_keychain::store(&clean_id, secret).is_ok() {
            // Remove any stale fallback file if Keychain succeeded cleanly.
            let _ = std::fs::remove_file(vault_dir.join(format!("{clean_id}.secret")));
            return Ok(format!("vault:{clean_id}"));
        }
        let fallback_path = vault_dir.join(format!("{clean_id}.secret"));
        atomic_write_private_bytes(&fallback_path, secret.as_bytes())?;
        Ok(format!("vault:{clean_id}"))
    }
    #[cfg(target_os = "linux")]
    {
        if linux_secret_service::store(&clean_id, secret).is_ok() {
            let _ = std::fs::remove_file(vault_dir.join(format!("{clean_id}.secret")));
            return Ok(format!("vault:{clean_id}"));
        }
        let fallback_path = vault_dir.join(format!("{clean_id}.secret"));
        atomic_write_private_bytes(&fallback_path, secret.as_bytes())?;
        Ok(format!("vault:{clean_id}"))
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        let fallback_path = vault_dir.join(format!("{clean_id}.secret"));
        atomic_write_private_bytes(&fallback_path, secret.as_bytes())?;
        Ok(format!("vault:{clean_id}"))
    }
}

/// Loads a previously sealed secret string from the host OS credential vault.
pub fn load_oob_secret(vault_dir: &Path, vault_ref_or_key: &str) -> Result<Option<String>, String> {
    let raw_key = vault_ref_or_key
        .trim()
        .strip_prefix("vault:")
        .unwrap_or(vault_ref_or_key.trim());
    let clean_id = sanitize_vault_key_id(raw_key)?;

    #[cfg(target_os = "windows")]
    {
        let blob_path = vault_dir.join(format!("{clean_id}.dpapi"));
        if !blob_path.is_file() {
            return Ok(None);
        }
        let cipher = std::fs::read(&blob_path)
            .map_err(|e| format!("Failed reading DPAPI vault blob '{}': {e}", blob_path.display()))?;
        let plain = win_dpapi::unprotect(&cipher)?;
        String::from_utf8(plain)
            .map(Some)
            .map_err(|e| format!("Corrupt UTF-8 in DPAPI vault blob: {e}"))
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(Some(val)) = macos_keychain::load(&clean_id) {
            return Ok(Some(val));
        }
        let fallback_path = vault_dir.join(format!("{clean_id}.secret"));
        if !fallback_path.is_file() {
            return Ok(None);
        }
        std::fs::read_to_string(&fallback_path)
            .map(Some)
            .map_err(|e| format!("Failed reading OOB fallback secret: {e}"))
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(Some(val)) = linux_secret_service::load(&clean_id) {
            return Ok(Some(val));
        }
        let fallback_path = vault_dir.join(format!("{clean_id}.secret"));
        if !fallback_path.is_file() {
            return Ok(None);
        }
        std::fs::read_to_string(&fallback_path)
            .map(Some)
            .map_err(|e| format!("Failed reading OOB fallback secret: {e}"))
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        let fallback_path = vault_dir.join(format!("{clean_id}.secret"));
        if !fallback_path.is_file() {
            return Ok(None);
        }
        std::fs::read_to_string(&fallback_path)
            .map(Some)
            .map_err(|e| format!("Failed reading OOB fallback secret: {e}"))
    }
}

/// Removes a secret entry from the host OS credential vault and deletes any on-disk blob.
pub fn delete_oob_secret(vault_dir: &Path, vault_ref_or_key: &str) {
    let raw_key = vault_ref_or_key
        .trim()
        .strip_prefix("vault:")
        .unwrap_or(vault_ref_or_key.trim());
    let Ok(clean_id) = sanitize_vault_key_id(raw_key) else {
        return;
    };
    #[cfg(target_os = "windows")]
    {
        let _ = std::fs::remove_file(vault_dir.join(format!("{clean_id}.dpapi")));
    }
    #[cfg(target_os = "macos")]
    {
        macos_keychain::delete(&clean_id);
        let _ = std::fs::remove_file(vault_dir.join(format!("{clean_id}.secret")));
    }
    #[cfg(target_os = "linux")]
    {
        linux_secret_service::delete(&clean_id);
        let _ = std::fs::remove_file(vault_dir.join(format!("{clean_id}.secret")));
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        let _ = std::fs::remove_file(vault_dir.join(format!("{clean_id}.secret")));
    }
}

/// Hydrates an `OobPeerProfile`'s effective credential paths by unsealing any vault-backed
/// `ssh_key_vault_ref` / `winrm_cred_vault_ref` entries from the host OS Credential Vault.
pub fn hydrate_profile_from_vault(vault_dir: &Path, prof: &mut super::OobPeerProfile) {
    if let Some(ref vref) = prof.ssh_key_vault_ref {
        if let Ok(Some(unsealed)) = load_oob_secret(vault_dir, vref) {
            if !unsealed.trim().is_empty() {
                prof.ssh_key_path = Some(unsealed);
            }
        }
    }
    if let Some(ref vref) = prof.winrm_cred_vault_ref {
        if let Ok(Some(unsealed)) = load_oob_secret(vault_dir, vref) {
            if !unsealed.trim().is_empty() {
                prof.winrm_cred_path = Some(unsealed);
            }
        }
    }
}

/// Returns status metadata about the local OS credential vault without exposing any secret values.
pub fn secret_vault_status_json(vault_dir: &Path) -> serde_json::Value {
    let sealed_blob_count = std::fs::read_dir(vault_dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    name.ends_with(".dpapi") || name.ends_with(".secret")
                })
                .count()
        })
        .unwrap_or(0);
    serde_json::json!({
        "backend": active_secret_vault_backend_name(),
        "os_native_encryption": cfg!(any(target_os = "windows", target_os = "macos", target_os = "linux")),
        "sealed_entries_on_disk": sealed_blob_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn os_credential_vault_roundtrips_rejects_tamper_and_blocks_traversal() {
        assert!(sanitize_vault_key_id("../evil").is_err());
        assert!(sanitize_vault_key_id("node;rm -rf /").is_err());
        assert!(sanitize_vault_key_id("").is_err());
        assert!(sanitize_vault_key_id(".hidden").is_err());
        assert_eq!(
            oob_vault_key_id("gpu-peer-01", "ssh_key").unwrap(),
            "gpu-peer-01.ssh_key"
        );

        let tmp = std::env::temp_dir().join(format!(
            "rustmesh_oob_vault_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let key_id = format!("unit-test-peer-{}.ssh_key", std::process::id());
        let secret = "opaque-credential-path-or-token-v1-test";

        let vref = store_oob_secret(&tmp, &key_id, secret).expect("vault store must succeed");
        assert_eq!(vref, format!("vault:{key_id}"));

        let loaded = load_oob_secret(&tmp, &vref)
            .expect("vault load must succeed")
            .expect("stored secret must exist");
        assert_eq!(loaded, secret);

        // On Windows DPAPI, verify ciphertext on disk is NOT plaintext and tampering fails closed!
        #[cfg(target_os = "windows")]
        {
            let blob_path = tmp.join(format!("{key_id}.dpapi"));
            let raw_bytes = std::fs::read(&blob_path).unwrap();
            assert!(
                !raw_bytes.windows(secret.len()).any(|w| w == secret.as_bytes()),
                "DPAPI vault blob must NEVER store plaintext secret bytes"
            );
            let mut tampered = raw_bytes.clone();
            let mid = tampered.len() / 2;
            tampered[mid] ^= 0xFF;
            std::fs::write(&blob_path, &tampered).unwrap();
            assert!(
                load_oob_secret(&tmp, &vref).is_err(),
                "DPAPI must reject tampered ciphertext fail-closed"
            );
        }

        delete_oob_secret(&tmp, &vref);
        assert_eq!(load_oob_secret(&tmp, &vref).unwrap(), None);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
