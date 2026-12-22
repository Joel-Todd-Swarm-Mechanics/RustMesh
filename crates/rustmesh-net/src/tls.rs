//! QUIC TLS 1.3 Self-Signed Persistent Certificate Generation & Pinned SHA-256 Fingerprint Verifier.

use std::path::Path;
use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};
use sha2::{Digest, Sha256};
#[allow(deprecated)]
pub(crate) fn ring_crypto_provider() -> rustls::crypto::CryptoProvider {
    #[cfg(feature = "fast-vaes-tls")]
    {
        let mut provider = rustls::crypto::aws_lc_rs::default_provider();
        provider.cipher_suites = vec![
            rustls::crypto::aws_lc_rs::cipher_suite::TLS13_AES_128_GCM_SHA256,
            rustls::crypto::aws_lc_rs::cipher_suite::TLS13_CHACHA20_POLY1305_SHA256,
            rustls::crypto::aws_lc_rs::cipher_suite::TLS13_AES_256_GCM_SHA384,
        ];
        return provider;
    }
    #[cfg(not(feature = "fast-vaes-tls"))]
    {
        let mut provider = rustls::crypto::ring::default_provider();
        // Prioritize hardware-accelerated TLS 1.3 AES-128-GCM-SHA256 first (10 rounds vs 14 for AES-256:
        // ~35-40% higher bulk crypto throughput on AES-NI/VAES x86_64 and ARMv8 Apple Silicon),
        // with ChaCha20-Poly1305 second for edge ARM without AES instructions, and AES-256-GCM third.
        provider.cipher_suites = vec![
            rustls::crypto::ring::cipher_suite::TLS13_AES_128_GCM_SHA256,
            rustls::crypto::ring::cipher_suite::TLS13_CHACHA20_POLY1305_SHA256,
            rustls::crypto::ring::cipher_suite::TLS13_AES_256_GCM_SHA384,
        ];
        provider
    }
}

pub(crate) fn ensure_ring_provider() {
    let _ = ring_crypto_provider().install_default();
}

pub fn generate_self_signed_quic_cert(
    node_id: &str,
) -> Result<(CertificateDer<'static>, PrivateKeyDer<'static>, String), String> {
    let cert = rcgen::generate_simple_self_signed(vec![
        node_id.to_string(),
        "localhost".to_string(),
        "rustmesh.local".to_string(),
    ])
    .map_err(|e| format!("rcgen cert generation failed: {e}"))?;
    let cert_der = CertificateDer::from(cert.cert.der().to_vec());
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der()));
    let mut hasher = Sha256::new();
    hasher.update(cert_der.as_ref());
    let fingerprint_hex = hex::encode(hasher.finalize());
    Ok((cert_der, key_der, fingerprint_hex))
}

/// Loads or creates a persistent self-signed QUIC TLS 1.3 certificate in `cert_dir` so USB join
/// tickets and `--reconnect` peers survive hub reboots/restarts with the exact same SHA-256 pin!
pub fn load_or_create_persistent_quic_cert(
    node_id: &str,
    cert_dir: &Path,
) -> Result<(CertificateDer<'static>, PrivateKeyDer<'static>, String), String> {
    load_or_create_persistent_quic_cert_named(node_id, cert_dir, "hub_tls")
}

/// Loads or creates a persistent self-signed QUIC TLS 1.3 certificate in `cert_dir` using custom
/// file stem `<stem>_cert.der` and `<stem>_key.der` (e.g. `"hub_tls"` or `"reverse_listener"`).
pub fn load_or_create_persistent_quic_cert_named(
    node_id: &str,
    cert_dir: &Path,
    stem: &str,
) -> Result<(CertificateDer<'static>, PrivateKeyDer<'static>, String), String> {
    let cert_path = cert_dir.join(format!("{stem}_cert.der"));
    let key_path = cert_dir.join(format!("{stem}_key.der"));
    if cert_path.exists() || key_path.exists() {
        #[cfg(unix)]
        if key_path.exists() {
            use std::os::unix::fs::PermissionsExt as _;
            if let Err(e) =
                std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600))
            {
                eprintln!(
                    "[rustmesh-net] warning: failed tightening TLS key permissions '{}': {e}",
                    key_path.display()
                );
            }
        }
        let cert_bytes = std::fs::read(&cert_path)
            .map_err(|e| format!("Failed reading existing TLS cert '{}': {e}", cert_path.display()))?;
        let key_bytes = std::fs::read(&key_path)
            .map_err(|e| format!("Failed reading existing TLS key '{}': {e}", key_path.display()))?;
        if cert_bytes.is_empty() || key_bytes.is_empty() {
            return Err(format!(
                "Existing TLS certificate/key in '{}' is empty/corrupted; refusing silent rotation that would invalidate pins.",
                cert_dir.display()
            ));
        }
        let cert_der = CertificateDer::from(cert_bytes);
        let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key_bytes));
        let mut hasher = Sha256::new();
        hasher.update(cert_der.as_ref());
        let fp = hex::encode(hasher.finalize());
        return Ok((cert_der, key_der, fp));
    }
    let (cert_der, key_der, fp) = generate_self_signed_quic_cert(node_id)?;
    match std::fs::create_dir_all(cert_dir) {
        Ok(()) => {
            if let Err(e) = std::fs::write(&cert_path, cert_der.as_ref()) {
                eprintln!("[rustmesh-net] warning: failed persisting TLS cert '{}': {e}", cert_path.display());
            }
            #[cfg(unix)]
            {
                use std::io::Write as _;
                use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
                let res = std::fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .mode(0o600)
                    .open(&key_path)
                    .and_then(|mut f| {
                        f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
                        f.write_all(key_der.secret_der())
                    });
                if let Err(e) = res {
                    eprintln!("[rustmesh-net] warning: failed persisting TLS key '{}': {e}", key_path.display());
                }
            }
            #[cfg(not(unix))]
            if let Err(e) = std::fs::write(&key_path, key_der.secret_der()) {
                eprintln!("[rustmesh-net] warning: failed persisting TLS key '{}': {e}", key_path.display());
            }
        }
        Err(e) => {
            eprintln!("[rustmesh-net] warning: failed creating TLS cert dir '{}': {e}", cert_dir.display());
        }
    }
    Ok((cert_der, key_der, fp))
}

/// Validates and normalizes a TLS SHA-256 certificate pin (even-length hex, 16..=64 chars).
pub fn validate_cert_pin_hex(pin_hex: &str) -> Result<String, String> {
    let cleaned = pin_hex.trim().to_ascii_lowercase();
    if cleaned.len() < 16 || cleaned.len() > 64 || !cleaned.len().is_multiple_of(2) {
        return Err(
            "Certificate pin must be an even-length hex string between 16 and 64 characters."
                .to_string(),
        );
    }
    hex::decode(&cleaned).map_err(|e| format!("Invalid cert pin hex '{cleaned}': {e}"))?;
    Ok(cleaned)
}

#[derive(Debug)]
pub(crate) struct PinnedSha256CertVerifier {
    expected_sha256: [u8; 32],
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl PinnedSha256CertVerifier {
    pub(crate) fn new(expected_hex: &str) -> Result<Self, String> {
        let bytes = hex::decode(expected_hex.trim())
            .map_err(|e| format!("Invalid cert fingerprint hex: {e}"))?;
        let expected_sha256: [u8; 32] = bytes
            .try_into()
            .map_err(|_| "Expected 32-byte SHA-256 cert fingerprint.".to_string())?;
        Ok(Self {
            expected_sha256,
            provider: Arc::new(ring_crypto_provider()),
        })
    }
}

impl ServerCertVerifier for PinnedSha256CertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let mut hasher = Sha256::new();
        hasher.update(end_entity.as_ref());
        let actual = hasher.finalize();
        if actual.as_slice() == self.expected_sha256.as_slice() {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::Other(rustls::OtherError(Arc::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "RustMesh hub TLS certificate SHA-256 fingerprint mismatch",
                )))),
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Pinned SHA-256 prefix verifier (`>= 16` hex chars = `>= 64` bits of certificate pin entropy, up to
/// full 64-hex-char SHA-256) used solely during short 6-digit pair-code redemption before verifying
/// the Hub's full Ed25519-signed `MeshJoinTicket`.
#[derive(Debug)]
pub(crate) struct PinnedPrefixSha256CertVerifier {
    expected_prefix: Vec<u8>,
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl PinnedPrefixSha256CertVerifier {
    pub(crate) fn new(expected_prefix_hex: &str) -> Result<Self, String> {
        let cleaned = expected_prefix_hex.trim().to_ascii_lowercase();
        if cleaned.len() < 16 || cleaned.len() > 64 || !cleaned.len().is_multiple_of(2) {
            return Err(
                "Certificate pin must be an even-length hex string between 16 and 64 characters."
                    .to_string(),
            );
        }
        let expected_prefix = hex::decode(&cleaned)
            .map_err(|e| format!("Invalid cert pin hex '{cleaned}': {e}"))?;
        Ok(Self {
            expected_prefix,
            provider: Arc::new(ring_crypto_provider()),
        })
    }
}

impl ServerCertVerifier for PinnedPrefixSha256CertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let mut hasher = Sha256::new();
        hasher.update(end_entity.as_ref());
        let actual = hasher.finalize();
        if actual.as_slice().starts_with(&self.expected_prefix) {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::Other(rustls::OtherError(Arc::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "RustMesh hub TLS certificate SHA-256 pin prefix mismatch",
                )))),
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

// ============================================================================
// 4. LIVE MESH HUB REGISTRY + QUIC SERVER + LOCALHOST ENCRYPTED RPC TUNNEL
// ============================================================================

