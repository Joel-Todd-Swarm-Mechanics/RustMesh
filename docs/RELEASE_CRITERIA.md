# RustMesh Release Criteria & Verification Standard

Every public RustMesh release must pass live, bare-metal operational verification before tagging or publishing. Unit tests and compile checks are engineering pre-checks only and never constitute release sign-off.

## 1. Two-Tier Release Cadence (Daily Win/Linux vs. Weekly Triple-OS macOS)

To ship rapid, verified improvements without unnecessary bare-metal macOS hardware rental overhead on every minor patch, RustMesh follows a strict two-tier release train:

| Tier | Cadence | Target Platforms Verified | What Ships |
| :--- | :--- | :--- | :--- |
| **Minor / Rolling Release** | Daily or as features pass gates | **Windows (`x86_64`) + Native Linux (`x86_64` & `aarch64`)** | Core Rust runtime, CUDA/Vulkan kernels, QUIC mesh, Studio GUI, MCP server, Win/Linux release archives, SBOMs, Sigstore attestations, and multi-arch GHCR OCI image. All macOS-specific patches queue cleanly for the weekly train. |
| **Weekly Triple-OS Milestone Release** | **Once per week (Sunday consolidation window)** | **Windows + Native Linux + Bare-Metal Apple Silicon (`macOS arm64` Metal 4)** | All batched weekly macOS changes (Metal 4 kernels, MLX/JACCL TB5 RDMA, codesigned `RustMesh Studio.app`, macOS Endpoint mode, Homebrew formula) plus all Win/Linux features, published together with a verified `macos-aarch64.tar.gz` release archive. |

## 2. Mandatory Release Acceptance Gates (Hard Pass/Fail)

No release may ship if **any** gate below fails. Every defect found during stress or soak testing must be fixed at root cause and re-verified before release (zero workarounds or carried-forward regressions).

### Gate A: Clean-Room Build, Provenance & Hygiene
- **Pure Rust / Low-Level GPU Code Only:** Runtime crates (`crates/`) and GPU kernels (`CUDA PTX`, `Metal MSL`, `ROCm/HIP`, `Vulkan`) contain zero Python runtime glue.
- **Zero Warnings & Full Tests:** `cargo clippy --workspace --all-targets -- -D warnings` returns `0` warnings and `cargo test --workspace` passes `100%` on every target OS in the release tier.
- **Clean-Room Repo Audit:** `rustmesh-node repo-audit .` passes with `0` production panic hits, `0` hardcoded paths/credentials/model literals, `0` PII hits, `0` placeholder/mock hits, and `0` licence/provenance violations (strict OSI Apache-2.0).
- **Equal-or-Faster Parity (`>= 1.0x`):** Any new kernel, KV compression mode, engine supervisor, or transport optimization must prove equal-or-faster live throughput and equal-or-better accuracy/recall against the prior champion on real physical silicon.

### Gate B: Mandatory Hub + Endpoint Mode Operational Proof
Never sign off by testing a standalone Hub alone. Every release tier must prove BOTH roles live on real hardware:
1. **Hub Mode (`rustmesh-daemon` + `rustmesh-studio` + `rustmesh-tray`):**
   - Boots cleanly bound strictly to `127.0.0.1:11435` (zero exposed plaintext inference ports).
   - Serves live `GET /livez`, `GET /v1/rustmesh/compute-state` (`< 20 ms`), `GET /v1/rustmesh/openapi.json`, `POST /v1/chat/completions`, and `POST /mcp` (`7/7` full tools and `4/4` read-only tools) + offline stdio `rustmesh-node mcp-server`.
   - Passes `50-req` to `200-req` concurrent control-plane storm with `0` Tokio stalls (`> 50 ms`).
   - `rustmesh-studio` launches cleanly on real GPU graphics with live WebSocket telemetry, `0` dead mocks, and `0` fake idle animations.
2. **Endpoint Mode (`rustmesh-node join`):**
   - Enrols into a live Hub via signed Ed25519 ticket over Mutual-Ed25519 QUIC TLS 1.3 (`auth_verified=true`).
   - Serves live remote OpenAI inference AND cooperative multi-machine `ggml-rpc` layer-split inference over the encrypted QUIC tunnel.
   - Clean teardown (`SIGTERM` / `SIGINT` / process exit) leaves **`0` orphaned child processes** (`llama-server`, `ggml-rpc-server`, or engine workers verified via OS process table).

### Gate C: Mandatory Fresh-Install Proof (Hub & Endpoint)
Every release must verify installation from clean published artifacts (not just a developer `target/release` directory):
- **Published Archive Smoke:** Download the published `.zip` / `.tar.gz` and `SHA256SUMS.txt` from GitHub Releases, verify exact SHA-256 digest match, extract into a clean directory, and confirm `rustmesh-node --version`, `doctor --json`, `tune --json`, `mcp-server`, `rustmesh-daemon`, and `rustmesh-tray --status --json` all operate cleanly.
- **1-Line Installer Verification:** Verify `scripts/install.ps1` (Windows) and `scripts/install.sh` (Linux, plus macOS on weekly releases) resolve the release tag, verify `SHA256SUMS.txt`, extract cleanly, and update user PATH on both Hub and Endpoint machines.
- **OCI Container Smoke:** Confirm `ghcr.io/joel-todd/rustmesh:<version>` and `:latest` pull anonymously (`HTTP 200`) for `linux/amd64` and `linux/arm64` and pass live stdio MCP `initialize` + `tools/list`.

### Gate D: 4-Hour Live Multi-Topology Stress Test + 8-Hour Overnight Soak
- **4-Hour Multi-Topology Stress (`Windows + Linux` daily/minor; plus `Bare-Metal Apple Silicon` on Weekly Milestone):**
  - Exercises concurrent multi-GPU serving, 2-machine cooperative QUIC RPC splits, HorizonKV Direct-IO L4 + TurboQuant, KV session save/restore, control-plane storms, and live telemetry patrol.
  - Passes offline `rustmesh-node telemetry-analyze` with `zero_wedge_healthy: true`, `0` wedges, `0` crashes, `0` slow control HTTP stalls, `0` patrol flaps, `0` lost QUIC packets on wired links, and `0` leaked child processes.
- **8-Hour Overnight Stability Soak (Windows + Linux):**
  - Confirms flat RSS memory (zero leaks), thermal hysteresis safety under sustained load, and `100%` inference completion rate across unattended overnight operation.

### Gate E: Weekly Bare-Metal macOS Consolidation Checklist (Weekly Release Only)
Accumulate all macOS updates throughout the week, then execute all checks in a single weekly bare-metal Apple Silicon verification session:
1. Native `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings) and `cargo test --workspace` (`100%` pass) on Apple Silicon.
2. Pure-Rust `rustmesh-node package-macos-app` builds ad-hoc codesigned `RustMesh Studio.app` (`codesign --verify --deep --strict` + live GUI smoke launch).
3. **macOS Endpoint Mode:** `rustmesh-node join` into a live Hub, cooperative QUIC RPC split chat, and `0` orphaned processes after `SIGTERM`.
4. **macOS Fresh Install:** Packaged `rustmesh-v<ver>-macos-aarch64.tar.gz` SHA-256 verified, extracted into a clean folder, and tested via `install.sh` + `doctor` + `mcp-server`.
5. **macOS 4-Hour Live Soak:** `zero_wedge_healthy: true`, `0` wedges, `0` lost QUIC packets, `0` weaknesses, `100%` chat completion, Metal 4 `TurboQuant` GPU parity verified.
6. Upload the verified `macos-aarch64.tar.gz` + updated `SHA256SUMS.txt` to the weekly GitHub Release.

## 3. Regimental Daily & Weekly Operating Schedule (`Australia/Sydney` AEDT)

| Window (AEDT) | Cadence | Stage | Gate / Output |
| :--- | :---: | :--- | :--- |
| **`06:30`** | Daily | **Clean-Room Innovation & Competitor Scout** | Scans watched engines (`upstream-check`), emerging papers, and competitor features; enforces Apache-2.0 licence firewall; ranks daily backend + GUI sprint candidates. |
| **`07:45`** | Daily | **Morning Growth, Community & Creator Engine** | Tracks GitHub, M8ven, Reddit, Gmail creator replies, and X; responds to community threads with full context and zero duplicates. |
| **`09:00`** | Daily | **Build, Studio GUI & Parity Sprint (Win + Linux)** | Implements top ranked pure-Rust/GPU + Studio GUI upgrades (queuing macOS-only items for the weekly macOS batch); passes Clippy, tests, `repo-audit`, and `>= 1.0x` parity. |
| **`13:30`** | Daily | **4-Hour Live Stress + Endpoint & Fresh-Install Gate** | Runs 4h multi-topology stress, Endpoint Mode QUIC split + `0`-orphan check, fresh-install archive/1-line installer test, and offline `telemetry-analyze` bug hunt. |
| **`19:30`** | Daily | **Evening Growth & US-Morning Lead Engine** | Evening community replies, Reddit karma climb, and breaking US-morning builder threads. |
| **`21:30`** | Daily | **8-Hour Overnight Stability Soak & Release Gate** | Runs unattended overnight soak (`21:30` to `05:30`); cuts Win/Linux release ONLY if `zero_wedge_healthy: true` with zero regressions, else auto-holds for root-cause fix. |
| **`Sun 10:00`** | Weekly | **Weekly macOS Consolidation & Triple-OS Release** | Consolidates all weekly macOS updates into one bare-metal Apple Silicon verification window (Gate E) and publishes the unified Triple-OS milestone release. |
