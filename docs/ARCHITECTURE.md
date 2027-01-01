# RustMesh Technical Architecture (`v2.8.0`)

RustMesh is a pure-Rust distributed GPU compute control plane, adaptive wire-compressed encrypted peer-to-peer mesh transport (`OpenCompressedRpcTunnel` over RFC 9438 `CUBIC + ack_eliciting_threshold(1)` QUIC + Multi-NIC QUIC striping), Cluster-Wide Automatic Model Hot-Swap (`F1`) with bounded `--swa-full` slot retention, clean-room HorizonKV `O(1)`-VRAM Direct-IO NVMe `L4` + GPU-accelerated `TurboQuant` (`PolarQuant` FWHT + Lloyd-Max `3-4-bit` + unbiased `QJL` with warp-parallel SM 75+ CUDA PTX and Apple Metal 3.x/4 MSL scoring kernels), Zero-VRAM On-Demand Vision (`mmproj`) lifecycle manager, persistent coding-agent KV session & live Disaggregated P/D manager, GGUF header-verified `EAGLE-3.1`/`MTP`/`DFlash2` speculative drafter auto-pairer, and native desktop studio (`eframe`/`egui`, including pure-Rust ad-hoc codesigned `RustMesh Studio.app` packaging on macOS). Studio owns the operator interface (including dedicated **MCP & agents**, **Saved KV Sessions & Hot-Swap Cache**, **Engines Matrix**, Vision VRAM badge, and **KV Compression Gauge** views). The daemon exposes OpenAI + orchestration APIs, Streamable HTTP MCP (`POST /mcp` with `?read_only=1` and RBAC Bearer auth), and real-time WebSocket telemetry, and the tray launches Studio. Headless clients and MCP agents (`server.json`, stdio JSON-RPC `2025-03-26`, and multi-arch non-root GHCR OCI container) use the same API. The codebase comprises **`236` modular `.rs` source files across `7` workspace crates** (`190,800+` lines), verified across **Windows 11, Native Linux, and Bare-Metal macOS Apple Silicon (`M4` & `M6` Metal 4)** with `0` Clippy warnings, `0` `repo-audit` hits, and `0` production panics. RustMesh delegates raw tensor execution to out-of-process inference engines (`llama.cpp`, MIT `alesha-pro/Tundra` Ampere CUDA, `mistral.rs`, Apple `MLX`/`JACCL`, `ik_llama.cpp`, `Betelgeuse`, `Strata`, `FreeToken`, `Magnitude`, `WarpGrid`, `vLLM`, `SGLang`) while owning hardware probing, scheduling, HorizonKV/TurboQuant KV compression, zero-trust compressed transport, encrypted P2P model sync, lock-minimized zero-orphan process supervision, and autonomous fleet recovery.

---

## 1. Workspace Crate Topology (`7 Pure-Rust Crates`, `236` `.rs` Files)

```text
rustmesh-core  (deterministic schedulers, hardware kernel registry, operator patrol & guardrails)
      ^
      +--- rustmesh-hw   (per-GPU sample_all_local_gpus, OS memory/process guards, 14-family auto-tuner)
      +--- rustmesh-net  (Ed25519 identity/tickets, QUIC TLS 1.3 CUBIC+ACK1, BLAKE3 shards & OTA)
             ^
             +--- rustmesh-daemon  (127.0.0.1:11435 OpenAI-compatible & native API + :11436 QUIC Hub)
             +--- rustmesh-node    (cross-platform compute agent, doctor, tune, connect, repo-audit)
             +--- rustmesh-studio  (60 FPS native GPU desktop app, ~9.1 MB, zero Electron)
             +--- rustmesh-tray    (cross-OS tray & CLI supervisor, ~665 KB)
```

| Crate | Role | Key Technical Design Choices |
| :--- | :--- | :--- |
| `crates/rustmesh-core` | Pure deterministic logic | Zero network or OS side effects in core planners so scheduling, `Smart Fit Execution Plan` mode ranking, thinking-guard, and 4-stage causal incident chains (`1. OBSERVED -> 2. DIAGNOSED -> 3. EXECUTED -> 4. VERIFIED`) are exhaustively unit- and simulation-tested. |
| `crates/rustmesh-hw` | Cross-OS hardware & safety layer | Per-card multi-GPU enumeration (`sample_all_local_gpus()`, `GPU 0..N`) across in-process NVML FFI (`<50 us`), AMD `rocm-smi`/`amd-smi`/DRM/CIM, Intel Arc `xpu-smi`/DRM/CIM (`3x B65/B70` ready + Xe-LP UMA Vulkan), and Apple Silicon Metal UMA (`sysctl iogpu.wired_limit_mb`), paired with OS-native safe ceilings (`Windows WDDM-Safe 85%/78%`, `Linux DRM-Safe 92%`, `macOS Metal Wired UMA`), zero-orphan process-group guards (Windows `JobObject`, Linux `setpgid` + `PR_SET_PDEATHSIG`, macOS `setpgid` + `killpg`), and 14-family auto-tuner. |
| `crates/rustmesh-net` | Encrypted P2P transport | `quinn` QUIC + `rustls` TLS 1.3 (`TLS_AES_128_GCM_SHA256` default + optional `--features fast-vaes-tls` via `aws-lc-rs`), adaptive wire-compressed RPC framing (`OpenCompressedRpcTunnel`: lossless `ZipNN` BF16/FP16 exponent packing + 4B-shuffle LZ4 + `<3 us` entropy pre-screen + `<12 KiB` decode-latency guard + Q4 weight streak bypass), Multi-NIC QUIC striping planner with VPN/virtual exclusion & automatic failover (`multipath.rs`), Ed25519 signed expiring tickets (`rustmesh1:...`), pinned SHA-256 certificates, Happy-Eyeballs multi-route dialer, adaptive LAN/Tailscale MTU, and BLAKE3 shard/OTA verification. |
| `crates/rustmesh-daemon` | Central Hub & API gateway | `axum` + `tokio` server exposing OpenAI-compatible `/v1/*`, OpenAPI 3.1 `/v1/rustmesh/openapi.json`, real-time WebSocket push `/v1/rustmesh/ws` with sensor provenance + `age_seconds`, Prometheus `/metrics`, `/healthz`, `<50 us` lock-minimized process supervisor (`spawn_worker_lock_minimized`) with automatic `LD_LIBRARY_PATH` / `DYLD_FALLBACK_LIBRARY_PATH` / `PATH` shared-library resolution, trustworthy 4-token warmup SSE `TTFT` vs pure `TG` + active mid-decode `tok/J` benchmarks, `[EXPERIMENTAL]` `FreeToken` & `Magnitude` MoE orchestration, and Fleet Health Monitor patrol + OOB recovery engine. |
| `crates/rustmesh-node` | Compute peer & cross-OS CLI | Single cross-platform binary for `doctor`, `probe`, `tune`, `moe-plan`, `connect`, `install`, `build-usb-kit` (`noexec`-safe FAT32/exFAT 3-OS USB staging), `export-cleanroom`, `freetoken-stress`, `verify-remote`, `upstream-check`, `repo-audit`, `eval-fixer`, and `join`. |
| `crates/rustmesh-studio` | Native desktop GUI (`~9.8 MB`) | `eframe`/`egui` GPU-rendered control plane across Windows (`x86_64`/`aarch64`), Linux (`x86_64`/`aarch64` X11/Wayland), and macOS (`arm64`/`x86_64`) subscribed to `/v1/rustmesh/ws?scope=studio` (`Live`/`Delayed`/`Stale` freshness), featuring the 3-mode `Run a model` target guard, `Smart Fit Execution Plan` + `Compare All Modes`, progressive `Advanced Engine & Memory Tuning...` drawer, `GPU 0..N` per-card telemetry, 3-tier scalable Fleet Health Radar (`1-4` full cards, `5-8` compact capsules, `9-64+` blips + docked fleet list), 4-stage causal `Incident & Repair Timeline`, post-condition `VERIFIED`/`DISPATCHED · VERIFYING`/`FAILED` banners, and cross-OS Boot Persistence + keep-awake (`Scheduled Task` + `SetThreadExecutionState`, `systemd --user` + `linger` + `systemd-inhibit`, `LaunchAgent` + `caffeinate`). |
| `crates/rustmesh-tray` | Cross-OS tray & CLI supervisor (`~665 KB`) | Native Windows `Shell_NotifyIconW` FFI (`<3 MB` RAM) + `--launch-hidden` / `--supervise-hidden` (`RUSTMESH_SUPERVISED=1` anti-double-spawn, `/livez` hang recovery, `restart-now.flag` OOB restart trigger), plus cross-OS terminal/hotkey operator flags (`--status`, `--watch`, `--toggle-yield`, `--patrol`, `--open-studio`) across Windows, Linux, and macOS. |

---

## 2. Security & Reliability Invariants

1. **Loopback-Only Engine Isolation & Zero-Orphan Worker Groups:** Backend workers (`llama-server`, `ggml-rpc-server`, managed engines) bind strictly to `127.0.0.1` (zero plaintext RPC tensor ports on LAN or Tailscale), resolve side-by-side shared libraries automatically (`PATH` on Windows, `LD_LIBRARY_PATH` on Linux, `DYLD_FALLBACK_LIBRARY_PATH` on macOS), and run inside OS-enforced zero-orphan process groups (Windows `JobObject` `KILL_ON_JOB_CLOSE`, Linux `setpgid` + `PR_SET_PDEATHSIG`, macOS `setpgid` + `killpg`) so parent exit never leaks VRAM.
2. **Mutual Zero-Trust QUIC Tunneling:** Every peer enrols with an Ed25519 signed, expiring join ticket containing the Hub's pinned TLS 1.3 SHA-256 certificate digest. Both Hub and peer authenticate cryptographically before any RPC or OpenAI tunnel stream opens.
3. **Zero Arbitrary Remote Code Execution:** In-band peer maintenance (`SafeAdminAction`) and out-of-band recovery (`oob_recovery/`) execute only compiled, strictly allowlisted Rust actions. No shell strings from peers or LLMs are ever executed.
4. **Prompt-Injection-Hardened Autonomous Operator:** Peer telemetry strings (hostnames, driver strings, tunnel errors) pass through `sanitize_untrusted_telemetry_field` and `<telemetry_json>` data fencing before any LLM diagnostic call. Every LLM-proposed action must pass the deterministic Rust precondition gate (`validate_llm_fixer_action_preconditions`) before execution.
5. **Loopback CSRF, DNS-Rebinding & Archive Traversal Defenses:** The local gateway enforces strict `Host` allowlisting (`127.0.0.1` / `localhost` / `[::1]` / bound IP) and `Origin` validation to block browser DNS-rebinding and cross-origin CSRF attacks, enforces bounded request body limits (`2 MiB` control plane / `32 MiB` multimodal inference), rejects symlinks and non-model extensions during QUIC shard serving, and inspects `.tar.gz`/`.zip` manifests prior to engine extraction to block Zip-Slip/Tar-Slip path traversal.
6. **Fail-Closed Privacy Boundary:** Requests carrying `x-rustmesh-privacy: local-only` fail closed rather than spilling over to external or unverified endpoints.
7. **Zero Production Panics:** All non-test Rust code avoids `.unwrap()`, `.expect()`, and `panic!()`, enforced continuously by `rustmesh-node repo-audit .` and `cargo clippy --workspace --all-targets -- -D warnings`.

---

## 3. Scheduling & Placement Stack

RustMesh combines link-aware topology scoring with peer-reviewed serving algorithms implemented natively in `rustmesh-core`:

- **Interconnect Classification:** Distinguishes same-host PCIe/BAR1 P2P, Thunderbolt 5 RDMA (`JACCL`), 10/25 GbE wired LAN, 1 GbE wired LAN, and Wi-Fi / Tailscale WAN to select local execution, warm-peer routing, pipeline layer splits (`-fit off`), or speculative edge drafting automatically.
- **Multi-Algorithm Scheduler:** Integrates **Lyapunov Drift-Plus-Penalty (EDPP)** for thermal/SLO/VRAM stability, **Preble** distributed prefix-cache routing, **Helix** heterogeneous max-flow planning, **Llumnix** KV migration/defragmentation, **DistServe** disaggregated prefill/decode planning, **RouteLLM** cascade routing, and **Ordered Chaos** fairness (`VTC`, `FastServe MLFQ`, `EDF`, `DRF`, `AIMD`).
- **Co-Tenant GPU Yield & Schmitt Thermal Cooldown Latch:** Monitors local GPU utilisation, external (non-RustMesh) VRAM pressure, and temperature continuously across NVIDIA NVML, AMD `rocm-smi`/`amd-smi`, and OS-native probes; when external ML training or heavy co-tenant compute hits the Hub GPU (cautious defaults: `70C` warn, `74C` auto-yield, `64C` auto-resume, `80C` critical alert, `80%` external Hub VRAM shield, subtracting RustMesh's own managed worker VRAM so large authorized RustMesh loads never false-yield), stateful per-node Schmitt-trigger cooldown latches block chat/embeddings routing, JIT autoload, spawns, and leases until the GPU cools to or below its resume threshold. Includes per-device training policy overrides (`GET/POST /v1/rustmesh/operator/device-training-overrides`).
- **Encrypted P2P Cluster Model Sync, `[EXPERIMENTAL]` FreeToken `q*` Co-Execution & 3-Tier NVMe MoE Streaming:** Streams Hub GGUF weights to VRAM-fit peers over QUIC BBR (`:11436`) with resumable offsets, 20 GB disk-floor enforcement, and BLAKE3 verification (`POST /v1/rustmesh/models/sync`). Includes: (1) an `[EXPERIMENTAL]` closed-form `q*` Bandwidth-Adaptive `CPU + PCIe + GPU` MoE planner (`POST /v1/rustmesh/moe/freetoken-plan`, `GET/POST /v1/rustmesh/engines/freetoken/config`) and loopback supervisor for Apache-2.0 `FreeToken` (`ft serve`, `arXiv:2608.16157`) with Windows 50% physical-RAM `FREETOKEN_PIN_BUDGET_GB` protection, automatic `mtp`/`dflash` sidecar pairing, WSL2 Linux CUDA bridging, and `/v1/stats` telemetry scraping; (2) a 3-tier GPU VRAM + System RAM + read-only direct-IO NVMe SSD streaming planner (`POST /v1/rustmesh/moe/three-tier-plan`) for Apache-2.0 `Magnitude` (`magnitude serve`); and (3) unified `Strata v0.2.35` engine planning (BF16 word table + ISTA-DASLab K-quants + OS-aware AMD `--kv-grow` + Strix Point 890M + Arc/M5 tuning).

---

## 4. Verification & Reproducibility

Every build change is verified locally with zero cloud CI dependencies:

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release --workspace
./target/release/rustmesh-node doctor
./target/release/rustmesh-node repo-audit .
./target/release/rustmesh-node freetoken-stress --requests 500 --concurrency 64 --allow-local-simulator
# Or against a live FreeToken upstream: --live-upstream http://127.0.0.1:1919
./target/release/rustmesh-studio --smoke-test
```
