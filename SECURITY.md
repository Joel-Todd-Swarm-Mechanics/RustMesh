# Security Policy

## Supported Versions

Security fixes are maintained on the latest `2.x` release line (`v2.3.x`).

## Reporting a Vulnerability

Please report security issues privately using **GitHub Private Vulnerability Reporting** (`Security -> Advisories -> Report a vulnerability` on this repository). Do **not** open a public issue before coordinated review.

## Security Architecture

- **Loopback-only engine binding:** `llama-server`, `rpc-server`, and managed inference workers bind strictly to `127.0.0.1` and never expose raw unauthenticated tensor/RPC ports on LAN or WAN.
- **Mutual Zero-Trust QUIC TLS 1.3:** Every inter-node connection verifies Ed25519 signed expiring join tickets (`rustmesh1:...`) and pinned TLS 1.3 SHA-256 certificate fingerprints.
- **No arbitrary remote code execution:** Peer maintenance (`SafeAdminAction`) is limited to a strictly typed, compiled Rust allowlist.
- **Fail-closed privacy boundary:** Requests carrying `x-rustmesh-privacy: local-only` never route outside verified local/private mesh nodes.
- **Signed over-the-air node updates:** Fleet binary updates require valid Ed25519 manifest signatures and streaming BLAKE3 digest verification prior to atomic swap.
- **Repository hygiene:** Zero production panics, no hardcoded credentials, private keys, or personal paths (`rustmesh-node repo-audit .`).
