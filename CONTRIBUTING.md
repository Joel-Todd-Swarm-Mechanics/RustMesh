# Contributing to RustMesh

Welcome! Thank you for jumping into **RustMesh** - a pure-Rust heterogeneous GPU & memory pooling mesh and native desktop studio licensed under the **Apache License 2.0**.

We want active, friendly, engineering-driven development across as many GPUs, operating systems, and interconnects as possible. Whether you are a Rust systems developer, a GPU kernel hacker, a networking engineer with 10-100 GbE or Thunderbolt 5 gear, or someone testing RustMesh on an AMD, Intel Arc, Linux, or Apple Silicon rig and sending scrubbed logs, **you are very welcome here**.

---

## High-Impact Areas Looking for Contributors

1. **Faster Interconnects & Transport (`crates/rustmesh-net`):**
   - Our primary lab tests are bottlenecked by 1 GbE Ethernet (~940 Mbps) and Wi-Fi 6.
   - We would love benchmarks, profiling, and PRs for **10 GbE / 25 GbE / 100 GbE**, **RoCEv2**, **physical Thunderbolt 5 RDMA (80 Gbps JACCL)**, QUIC pacing/zero-copy buffers, and WAN cooperative split amortization.
2. **Untested Silicon & OS Edge Cases (`crates/rustmesh-hw`):**
   - Bare-metal validation and tuning for **AMD Radeon RX 7000/9000, AI PRO R9700, Strix Halo/Point UMA, Instinct CDNA** (ROCm/HIP), discrete **Intel Arc Battlemage (`Pro B60/B65/B70`, `B580`) & Alchemist**, multi-GPU **Linux NVLink / PCIe BAR1 P2P**, and **Apple Silicon M1-M3, M5, Pro/Max/Ultra**.
3. **Scrubbed Real-World Telemetry & Bug Reports (Zero PII):**
   - Run `./target/release/rustmesh-node telemetry-bundle --run-inference` or `POST /v1/rustmesh/telemetry/export-anonymous` (which automatically strips hostnames, usernames, local paths, and IPs) and share the output in GitHub Issues or Discussions.
   - If you hit a stall or crash, `./target/release/rustmesh-node telemetry-analyze --hours 24` generates an offline weakness report even when the daemon is stopped.
4. **Integrations on the Native RustMesh API & MCP Server:**
   - Extend the built-in `rustmesh-node mcp-server`, build thin **Python / TypeScript / Rust SDKs** from `/v1/rustmesh/openapi.json`, or write polite GPU lease clients for PyTorch / ComfyUI / homelab schedulers.

---

## 1. Engineering Standards

1. **Pure-Rust Runtime (`crates/`):**
   - Every daemon, scheduler, transport, hardware probe, CLI agent, system tray, and desktop GUI module is written in Rust (or low-level GPU kernels where applicable).
   - Do not add Python, Node.js, or Electron runtime dependencies under `crates/`.
2. **Live Ground Truth & Dynamic Configuration:**
   - All UI metrics, topology maps, and telemetry must reflect live measured hardware and network state (no synthetic placeholder data or static fallback metrics).
   - Never hardcode drive paths, usernames, personal IPs, API keys, or static model slugs/rankings. Resolve paths via OS standard directories and models/hardware dynamically at runtime.
3. **Zero Production Panics & Repository Hygiene:**
   - Do not introduce `.unwrap()`, `.expect()`, or `panic!()` in non-test production code.
   - Verify cleanly with `rustmesh-node repo-audit .` before opening a pull request.
4. **Loopback & Mutual Zero-Trust Security:**
   - Inference engines (`llama-server`, `ggml-rpc-server`, managed workers) must bind strictly to `127.0.0.1` and tunnel peer traffic exclusively over Mutual-Ed25519 QUIC TLS 1.3 (`rustmesh-net`).
   - Remote peer maintenance actions must use strictly typed allowlists (`SafeAdminAction`).
5. **Apache-2.0 Clean-Room Provenance (No Claude / No MITNC):**
   - RustMesh is strictly **Apache-2.0** (OSI-approved open source with Section 3 patent protection). Add only unmodified OSI permissive dependencies compatible with Apache-2.0 (`MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `ISC`, or `Zlib`), and attribute third-party projects and published papers accurately in `NOTICE`.
   - **No Anthropic Claude or Claude Code contributions:** RustMesh does **not** accept pull requests, patches, documentation, tests, or benchmarks generated, co-authored, refactored, or translated by **Anthropic Claude models or Claude Code** (including commits with `Co-Authored-By: Claude`, `noreply@anthropic.com`, or `Generated with Claude Code` markers).
   - **No `MITNC-1.0` or non-OSI source-available imports:** Do **not** copy, adapt, translate, or link code, kernels, configs, or datasets from repositories licensed under **`MITNC-1.0` (`LicenseRef-MITNC-1.0`, "MIT + No Claude")**, `SSPL`, `BUSL`, `GPL`, `AGPL`, or any entity-discriminatory / source-available licence.
   - Automated enforcement runs in `rustmesh-node repo-audit .` and `rustmesh-node upstream-check`.

---

## 2. Local Verification Checklist

Run the full local verification suite before opening a pull request:

```bash
# 1. Zero warnings across all 7 workspace crates
cargo clippy --workspace --all-targets -- -D warnings

# 2. All unit and integration tests
cargo test --workspace

# 3. Release build, local prerequisite check & repository safety audit
cargo build --release --workspace
./target/release/rustmesh-node doctor
./target/release/rustmesh-node repo-audit .

# 4. Headless Studio GUI smoke check
./target/release/rustmesh-studio --smoke-test
```

---

## 3. Submitting a Pull Request & DCO Sign-Off

1. Fork the repository and create a focused branch (`feat/...`, `fix/...`, `hw/...`, `perf/...`).
2. Keep pull requests modular and include unit tests covering new behaviour (especially GPU hardware profiles, ROCm/CUDA/SYCL/Metal parsers, transport tuning, or scheduling logic).
3. Keep commit subject lines short (**<= 65 characters**, plain English, imperative mood, one topic per commit) and put technical details in the commit body. Sign off every commit under the Developer Certificate of Origin (see `DCO.md`):
   ```bash
   git commit -s -m "Add hardware profile for RX 9070 XT"
   ```
4. Include the OS, GPU, and interconnect hardware you tested on plus exact test outputs (or scrubbed `telemetry-bundle` receipt) in your PR description.
