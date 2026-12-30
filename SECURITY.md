# Security Policy

## Supported Versions

Security fixes and cryptographic updates are maintained on the current `2.7.x` release line:

| Version | Supported |
| :--- | :--- |
| `2.7.x` | Yes |
| `< 2.7.0` | No (please upgrade to the latest release) |

## Reporting a Vulnerability

Please report security issues privately using **GitHub Private Vulnerability Reporting**:

- **Preferred reporting URL:** https://github.com/joel-todd/RustMesh/security/advisories/new
- **Maintainer contact:** `joel-todd@users.noreply.github.com` (for coordinated security inquiries when GitHub Advisories is unavailable)

Do **not** open a public GitHub issue, Discussion, or pull request containing exploit details prior to coordinated remediation.

## Disclosure and Response Policy

We follow a standard **90-day coordinated vulnerability disclosure** process:

- **Acknowledgement:** Within **48 hours** of receiving a report.
- **Triage and severity assessment:** Within **5 business days**.
- **Patch and advisory target:** Within **7 to 14 days** for critical or high-severity issues, published with a signed release, CycloneDX SBOM, and Sigstore Rekor build provenance attestation.
- **Credit:** Reporters receive public credit in the security advisory and release notes unless anonymity is requested.

## Security Architecture

- **Loopback-only engine binding:** `llama-server`, `rpc-server`, and managed inference workers bind strictly to `127.0.0.1` and never expose raw unauthenticated tensor/RPC ports on LAN or WAN.
- **Mutual Zero-Trust QUIC TLS 1.3:** Every inter-node connection verifies Ed25519 signed expiring join tickets (`rustmesh1:...`) and pinned TLS 1.3 SHA-256 certificate fingerprints.
- **No arbitrary remote code execution:** Peer maintenance (`SafeAdminAction`) is limited to a strictly typed, compiled Rust allowlist.
- **Fail-closed privacy boundary:** Requests carrying `x-rustmesh-privacy: local-only` never route outside verified local/private mesh nodes.
- **Signed over-the-air node updates:** Fleet binary updates require valid Ed25519 manifest signatures and streaming BLAKE3 digest verification prior to atomic swap.
- **Repository hygiene:** Zero production panics, no hardcoded credentials, private keys, or personal paths (`rustmesh-node repo-audit .`).
