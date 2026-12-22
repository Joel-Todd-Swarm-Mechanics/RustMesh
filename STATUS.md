# Project Status (`v2.3.0`)

Updated: 2026-12-23

## Current Application Interface

RustMesh Studio (`rustmesh-studio`) provides the native 60 FPS `eframe`/`egui` operator interface across Windows, Linux (X11/Wayland), and macOS. The Rust Hub daemon (`rustmesh-daemon`) serves the local OpenAI-compatible gateway, the `90+`-endpoint native orchestration API (`/v1/rustmesh/openapi.json`), real-time WebSocket push telemetry (`/v1/rustmesh/ws`), and Prometheus `/metrics`. The cross-OS tray (`rustmesh-tray`) supervises the daemon and opens Studio. Headless agents can also connect over stdio JSON-RPC 2.0 via the built-in pure-Rust MCP server (`rustmesh-node mcp-server`).

## Engineering Readiness Summary

RustMesh is a 7-crate pure-Rust distributed GPU and memory mesh (`rustmesh-core`, `rustmesh-hw`, `rustmesh-net`, `rustmesh-daemon`, `rustmesh-node`, `rustmesh-studio`, `rustmesh-tray`; `219` modular `.rs` files, `347` automated unit and integration tests, `0` Clippy warnings, `0` production panics) built around loopback-only inference isolation, Mutual-Ed25519 QUIC TLS 1.3 tunnels, in-app GitHub Release update checks, thermal hysteresis protection, offline black-box flight recording, and optional Model-Assisted Fleet Diagnostics.

Capabilities below are separated strictly into **Live-Verified on Physical Hardware** and **Compiled & Unit-Tested (Community Silicon Verification Welcome)**, followed by known open gaps.

## Live-Verified on Physical Hardware

Verified end-to-end across **18 physical GPUs spanning 7 operating systems** (`Windows 11`, `Windows Server 2022`, `Ubuntu 24.04/22.04 x86_64 & ARM64`, `Debian 12`, `Rocky Linux 9.9 SELinux`, and bare-metal `macOS 27.2/27.3 Apple M4 & M6 Metal 4`) plus a 7-node cross-region Tailscale WireGuard cluster (full PCI IDs, VBIOS firmware, drivers, and measurements in [docs/PROVEN_COMPATIBILITY_MATRIX.md](docs/PROVEN_COMPATIBILITY_MATRIX.md)):

- **3-GPU Simultaneous Pool & Unified Multi-Slot KV Sharing (`RTX 4090 + RTX 3090 + RTX 3070M`, `llama.cpp b13633`):** Peak **`595.0 combined decode tok/s`** simultaneously (`224.4` + `130.2` + `240.4 tok/s`, up **`+16.0%`** vs `512.7 tok/s` on `b13525`, `0` misroutes) over encrypted QUIC OpenAI tunnels. Enabling `--kv-unified --cache-reuse 0` lifted 4-slot shared-prefix bursts by **`+59.6%`** (`6.5x` lower prompt latency, `24/24` prefix cache hits by Cycle 3) and single-stream `Gemma4-26B` reached **`217.7 tok/s`** (`520.0 tok/s` prefill).
- **Cooperative Multi-Machine Splits (Windows, Linux, and macOS):**
  - `29.8 GB Qwen4-35B-A3B` across `RTX 4090 + RTX 3090` (`1 GbE`, `0.40 ms` RTT, Mutual-Ed25519 QUIC RPC `b13633`): **`62.5 tok/s` avg / `77.7 tok/s` peak decode** (up **`+16.4%` avg / `+44.6%` peak** vs `53.7 tok/s` on `b13525`). Also verified 3-machine heterogeneous Direct Ethernet + Wi-Fi 6 split (`9.11 tok/s`, confirming why Smart Fit advises wired-only splits).
  - `41.5 GB Ornith-1.5-122B` across `RTX 4090 + RTX 3090 + 192 GB DDR5`: **`51.2 tok/s` decode / `47.2 tok/s` prefill** (`+30%` over 1 GPU).
  - `42.5 GB Llama-3.3-70B` across `2x RTX 5090` (64 GB): **`32.2 tok/s` decode / `483.1 tok/s` prefill** (exceeding a single 80 GB H100 PCIe at `27.6 tok/s`); across `2x A100-40GB`: **`21.2 tok/s` decode**.
  - `16 GiB Gemma-4-26B-A4B` across **2 bare-metal Apple Silicon Macs (`M4 16 GB + M6 16 GB Metal 4`, `0.82 ms` RTT, bandwidth-matched `58,42` split)**: **`23.0 tok/s` decode / `63.0 tok/s` prefill** (`68%/68%` balanced GPU load, `0` stalls), plus `64 MiB` BLAKE3 QUIC shard streaming and signed QUIC OTA swaps under `launchd`.
  - Cross-vendor `NVIDIA RTX 4090 CUDA + Intel UHD 770 Xe-LP Vulkan` cooperative `ggml-rpc` split (`10.8 tok/s`).
- **Single-GPU Elastic MoE (`FreeToken q*`) & 1M Context Host-RAM KV Spill:**
  - `80.8 GiB DeepSeek-V4-Flash 284B-A21B` on a single `24 GB RTX 4090 + 192 GB DDR5` (8 physical P-cores, `18.7s` cold load, no WSL2): **`24.3 tok/s` peak (`23.8 tok/s` avg)** decode / **`37.6 tok/s`** prefill (`11.4 tok/s` streaming read-only from Gen4 NVMe inside a hard `24 GiB` RAM cap with `< 1 KiB` total writes).
  - `36.4 GB Nemotron-74B`: **`32.6-46.1 tok/s`** (`b13633`/`b13525`); `41.5 GB Ornith-122B`: **`39.4 tok/s`**; `1,048,576` (1M) context Host-RAM KV spill (`Qwythos-9B` on `b13633`): **`33.1 tok/s`** (`311.9 tok/s` prefill, **`+9.2%`** vs `b13525`).
- **Datacenter & Multi-Architecture Silicon (`B300`, `H200`, `H100`, `PRO 6000`, `PRO 4500`, `L40S`, `L4`, `A6000`, `V100`, `T4`, `P4`):** `226.5 tok/s` (`Gemma-4-26B MXFP4` on H200), `205.9 tok/s` (B300 288 GB), `113.0 tok/s` (`Llama-4-Scout 109B` on H200), `164.6 tok/s` peak on PRO 6000 (`+26.5%` via adaptive KV + zero-VRAM `ngram` on dense models; MoE-aware auto-spec disables `ngram` on ultra-sparse MoEs).
- **Extended Multi-GPU Soak, OpenAPI 3.1, MCP Server & Offline Flight Recorder:**
  - 3-cycle `12m 22s` continuous multi-GPU soak (`7,059` HTTP requests, `5,716` control-plane probes, `132/132` inference requests OK, `0` misroutes, `0` peer disconnects, `0` memory leak at `36.6 -> 36.4 MiB` daemon RSS).
  - Live `GET /v1/rustmesh/openapi.json` (`200/200` concurrent calls, `p95 17.4 ms`) and pure-Rust stdio `rustmesh-node mcp-server` (`40/40` live JSON-RPC calls including real GPU lease acquire/release, scrubbed export, and fault injection, `zero_wedge_healthy: true`, `68 us` max `/livez`).
  - Non-blocking rotated JSONL flight recorder across all 7 subsystems (`<500 ns` hot path), 100% offline `rustmesh-node telemetry-analyze`, encrypted QUIC peer log pull (`POST /v1/rustmesh/telemetry/export-bundle`), and zero-PII local export (`POST /v1/rustmesh/telemetry/export-anonymous`).
- **Optional Model-Assisted Fleet Diagnostics (Default OFF, `0 MB` Idle VRAM):** Core routing, Schmitt-trigger thermal latches, co-tenant shielding, and allowlisted OOB recovery run deterministically in Rust. Opt-in `1.7B Q8_0` specialist (`rustmesh-operator-small`, `1.70 GiB`, wakes in `~174 ms`) reaches `88.3-92.9%` `Pass^2/Pass^3` with `100%` prompt-injection defense (`<telemetry_json>` fencing) and `100%` Rust precondition-gate execution safety.

## Compiled & Unit-Tested Only (Community Verification Welcome)

These paths compile cleanly, pass unit/contract tests, and follow documented vendor flags, awaiting bare-metal community hardware receipts via `rustmesh-node telemetry-bundle --run-inference`:

- **High-Speed Interconnects:** Physical **Thunderbolt 5 RDMA (80 Gbps JACCL)** cables between Apple Silicon Macs and **10 GbE / 25 GbE / 100 GbE / RoCEv2 / InfiniBand** multi-node links (all home-lab splits so far were measured over `1 GbE` Ethernet and Wi-Fi 6).
- **Bare-Metal AMD & Discrete Intel Arc GPUs:** AMD Radeon RX 7000/9000, AI PRO R9700, Strix Halo/Point UMA, Instinct CDNA 3/4 (`rocm-smi`/`amd-smi`, Strata `v0.2.36+`), and discrete Intel Arc Battlemage/Alchemist (`Pro B70`/`B65`/`B60`/`B580`/`A770` multi-GPU DRM/`xpu-smi`).
- **Broader Apple Silicon & Multi-GPU Linux:** Apple Silicon `M1`-`M3`, `M5`, `Pro`/`Max`/`Ultra` tiers (`24`-SKU `apple-silicon-stress` gate passes `2,455/2,455` assertions; bare-metal verified on `M4` and `M6`), plus multi-GPU Linux NVLink / BAR1 P2P (`nvdriver`).
- **External Engine Adapters:** Loopback orchestration and planning for `Betelgeuse`, `Strata`, `FreeToken` (`ft serve`), `Magnitude`, `ik_llama.cpp`, `chonk.cpp`, `MLX`, `vLLM`, `SGLang`, and `mistral.rs`.

## Known Open Gaps

- **Release Code Signing & Notarization:** Windows Authenticode signing and macOS Apple Developer notarization are not yet provisioned for prebuilt release downloads (build from source with `cargo build --release --workspace` or verify SHA-256 + Sigstore provenance on release archives).
- **1 GbE Cooperative Split Ceiling:** Over 1 GbE Ethernet (~940 Mbps), cooperative single-request splits cap prefill (`~12-32 tok/s`) and disable dynamic remote expert uploads (automatically handled by the 55% GPU-coverage crossover advisor). Faster interconnects (10-100 GbE / TB5 RDMA) are a primary area open for community benchmarking and PRs.
