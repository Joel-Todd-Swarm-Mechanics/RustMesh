# Privacy Policy

RustMesh is a local-first, Apache-2.0 open-source runtime designed so your prompts, model weights, KV caches, credentials, and hardware telemetry never leave machines you control.

## 1. Data Collection

RustMesh does **not** collect, transmit, store, or sell personal data or usage telemetry to any third party or maintainer server:

- **Zero phone-home telemetry:** `rustmesh-daemon`, `rustmesh-node`, `rustmesh-studio`, and `rustmesh-tray` make zero outbound analytics, crash-reporting, or tracking requests.
- **Local-only inference & MCP execution:** All OpenAI (`/v1/*`) and Model Context Protocol (`stdio` and `POST /mcp`) traffic stays strictly on loopback (`127.0.0.1`) or encrypted Mutual-Ed25519 QUIC TLS 1.3 tunnels between nodes you explicitly enrolled.
- **Fail-closed privacy header:** Requests carrying `x-rustmesh-privacy: local-only` are blocked from leaving verified local/private mesh nodes.

## 2. Credentials & Local Storage

- **Optional API keys:** `RUSTMESH_API_KEY` (when configured for local RBAC) is read solely to authenticate local or peer requests and is never written to logs, telemetry exports, or external endpoints.
- **Cryptographic keys:** Ed25519 peer identities, signed join tickets, and TLS certificates are generated and stored locally under your OS standard application data directory.

## 3. Voluntary Telemetry Export

If you explicitly run `rustmesh-node telemetry-bundle` or invoke the `export_telemetry` MCP tool to share a hardware benchmark or bug report, RustMesh automatically scrubs hostnames, local filesystem paths, usernames, IP addresses, and secrets locally before writing output.

## 4. Contact

For privacy or security questions, open a private security advisory at https://github.com/joel-todd/RustMesh/security/advisories/new or contact `joel-todd@users.noreply.github.com`.
