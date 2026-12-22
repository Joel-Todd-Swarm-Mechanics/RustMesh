# Enterprise Deployment, Service Hardening & Supply-Chain Packaging

## 1. CycloneDX 1.5 SBOM & Release Binary Provenance

Generate a deterministic **CycloneDX 1.5 JSON SBOM** (`pkg:cargo/` PURLs + Crates.io SHA-256 checksums) plus built release binary `SHA-256` and `BLAKE3` provenance digests directly from pure Rust:

```bash
rustmesh-node sbom --cargo-lock Cargo.lock --artifacts-dir target/release --out dist/rustmesh.cdx.json
```

To emit a verified **Windows Package Manager (`winget`)** singleton manifest with the exact computed `InstallerSha256` of a built release archive:

```bash
rustmesh-node sbom --winget-zip dist/rustmesh-v2.3.0-windows-x86_64.zip --winget-out dist/RustMesh.RustMesh.yaml
```

## 2. Hardened Linux `systemd` Units

- Hub service: `deploy/packaging/systemd/rustmesh-daemon.service`
- Compute node service: `deploy/packaging/systemd/rustmesh-node.service`

Both units enforce `NoNewPrivileges=true`, `ProtectSystem=strict`, `ProtectHome=read-only`, `PrivateTmp=true`, `ProtectKernelTunables=true`, `ProtectControlGroups=true`, and `RestrictSUIDSGID=true`.

## 3. Homebrew Formula (macOS Apple Silicon & Linux)

Install from source using `deploy/packaging/homebrew/rustmesh.rb`:

```bash
brew install --build-from-source ./deploy/packaging/homebrew/rustmesh.rb
```

## 4. Prometheus Alerting & Grafana Dashboard

- Prometheus alert rules: `deploy/observability/prometheus-alerts.yml`
- Grafana dashboard JSON: `deploy/observability/grafana-rustmesh-dashboard.json`

## 5. Ed25519 Author Provenance, Windows Authenticode & macOS Notarization

Generate an offline Ed25519 author provenance keypair and sign a tamper-evident Merkle source + binary attestation (`RELEASE_PROVENANCE.json`):

```bash
rustmesh-node sign-release --keygen --sign --artifacts-dir target/release --author "RustMesh Contributors"
rustmesh-node sign-release --verify RELEASE_PROVENANCE.json --artifacts-dir target/release
```

Sign Windows release binaries with **Certum SimplySign / Cloud HSM**, **PFX**, or **Azure Artifact Signing**, and macOS Apple Silicon binaries with **Developer ID Application** + **Apple Notary**:

```bash
# Windows Authenticode (RFC-3161 SHA-256 timestamped + verified via signtool /pa)
rustmesh-node sign-release --windows-sign --cert-sha1 <CERT_SHA1_THUMBPRINT> --artifacts-dir target/release

# macOS Hardened Runtime + Apple Notarization
rustmesh-node sign-release --macos-notarize --apple-identity "Developer ID Application: <Name> (<TEAM_ID>)" --notary-profile rustmesh-notary --artifacts-dir target/release
```

