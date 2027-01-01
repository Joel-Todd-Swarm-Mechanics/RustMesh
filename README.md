<div align="center">

# RustMesh

**Pool spare Windows, Linux, and Mac GPUs over encrypted QUIC to run models bigger than any single GPU.**

One pure-Rust binary (zero Python, zero Node): OpenAI-compatible gateway (`127.0.0.1:11435`), mutual-TLS QUIC tensor pooling, built-in MCP server, and a native 60 FPS desktop app.

[![Rust](https://img.shields.io/badge/Rust-1.88%2B-orange?style=flat-square&logo=rust)](https://www.rust-lang.org)
[![Release](https://img.shields.io/badge/release-v2.8.0-0ea5e9?style=flat-square)](https://github.com/joel-todd/RustMesh/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-22c55e?style=flat-square)](LICENSE)
[![Benchmarks](https://img.shields.io/badge/verified-Win%20%7C%20Linux%20%7C%20macOS-8b5cf6?style=flat-square)](docs/BENCHMARKS.md)
[![M8ven Score](https://m8ven.ai/badge/mcp/joel-todd-swarm-mechanics-rustmesh-e6ssyp?v=cc8a034c0b939c2309fa7ae241b17dbd)](https://m8ven.ai/mcp/joel-todd-swarm-mechanics-rustmesh-e6ssyp?s=readme)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/joel-todd/RustMesh/badge)](https://scorecard.dev/viewer/?uri=github.com/joel-todd/RustMesh)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/19092/badge)](https://www.bestpractices.dev/projects/19092)
[![Glama MCP Score](https://glama.ai/mcp/servers/joel-todd/RustMesh/badges/score.svg)](https://glama.ai/mcp/servers/joel-todd/RustMesh)

[Install (1 Command)](#install-in-60-seconds) · [Why RustMesh](#why-rustmesh) · [Live Numbers & 1 GbE Reality](#live-benchmarks--1-gbe-reality) · [MCP & OpenAI API](#openai-api--mcp-server) · [Help Wanted](#what-we-couldnt-test-yet--help-wanted) · [Docs](#documentation)

</div>

---

<div align="center">

![RustMesh Studio v2.7.0 live 3-GPU cluster split over Mutual-Ed25519 QUIC](docs/assets/rustmesh-live-demo.gif)

<sub>Live <code>v2.7.0</code> hardware capture: 29.8 GB <code>Qwen4-35B-A3B</code> split live across RTX 4090 + RTX 3090 over Mutual-Ed25519 QUIC alongside a concurrent RTX 3070M Wi-Fi 6 peer and live Fleet Health Radar.</sub>

</div>

## Install in 60 Seconds

Prebuilt SHA-256 verified binaries (no Rust compiler or Python required):

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/joel-todd/RustMesh/main/scripts/install.ps1 | iex
```

**Linux / macOS:**
```bash
curl -fsSL https://raw.githubusercontent.com/joel-todd/RustMesh/main/scripts/install.sh | sh
```

**Docker / MCP Server (`linux/amd64` + `linux/arm64`):**
```bash
docker run -i --rm ghcr.io/joel-todd/rustmesh:latest
```

Then check detected GPUs, launch Studio, and join a second machine with a signed expiring ticket:

```bash
rustmesh-node doctor
rustmesh-studio

# On any second PC, Linux box, or Mac (LAN, direct Ethernet, Tailscale, or WAN):
rustmesh-node join rustmesh1:<signed-ticket> --start-rpc --auto-openai --reconnect
```

Point any OpenAI SDK or coding agent at `http://127.0.0.1:11435/v1`:

```bash
curl http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "x-rustmesh-privacy: local-only" \
  -d '{"model":"rustmesh-auto","messages":[{"role":"user","content":"Explain QUIC 0-RTT in two sentences."}]}'
```

<details>
<summary><strong>Build from source, headless daemon, Homebrew, WinGet &amp; macOS <code>.app</code> bundle</strong></summary>

- **Build from source (Rust 1.88+):**
  - Windows: Visual Studio 2022 Build Tools (C++ workload); Linux: `pkg-config libxkbcommon-dev libwayland-dev libx11-dev libgl1-mesa-dev libgomp1`; macOS: `xcode-select --install`.
  ```bash
  git clone https://github.com/joel-todd/RustMesh.git
  cd RustMesh
  cargo build --release --workspace
  ./scripts/install.sh # or .\scripts\install.ps1 on Windows
  ```
- **Headless server (no GUI):** `RUSTMESH_ENABLE_LAN_MESH=1 rustmesh-daemon`
- **macOS double-clickable `.app`:** `rustmesh-node package-macos-app --out ~/Applications`
- **Package manifests:** Homebrew (`packaging/homebrew/rustmesh.rb`), WinGet (`packaging/winget/Joel-Todd.RustMesh.yaml`), Debian `.deb` (`packaging/linux/`), and [docs/QUICKSTART.md](docs/QUICKSTART.md).

</details>

---

## Why RustMesh?

Most local AI tools force an awkward tradeoff: single-box UX, homogeneous datacenter Linux requirements, or wide-open unauthenticated LAN ports.

| Tool | Multi-Machine Pooling | Mixed Win / Linux / Mac | Encrypted By Default | Native Desktop + MCP |
| :--- | :---: | :---: | :---: | :---: |
| **Ollama / LM Studio** | Single machine | Yes | Local only | GUI only |
| **`llama-server --rpc`** | Yes (manual) | Yes | **No** (raw plaintext TCP) | No |
| **vLLM / SGLang** | Homogeneous Linux | No | Manual TLS/VPN | No |
| **RustMesh (Apache-2.0)** | **Yes (auto split + concurrent pool)** | **Yes (Win + Linux + Apple Silicon)** | **Yes (loopback-only workers + Mutual-Ed25519 QUIC TLS 1.3)** | **Yes (60 FPS `egui` Studio + stdio/HTTP MCP + VRAM leases)** |

### Key Engineering Features

- **Zero exposed engine ports (`rustmesh-net`):** Every `llama-server`, `ggml-rpc-server`, `Tundra`, `mistral.rs`, or `MLX` worker binds strictly to `127.0.0.1`. All cross-node tensor RPC, OpenAI tunnels, BLAKE3 weight sync, and signed OTA updates flow over pinned Mutual-Ed25519 QUIC TLS 1.3 with lossless `ZipNN` BF16 / 4-byte-shuffle LZ4 wire compression (`<12 KiB` decode auto-bypass so tiny tokens stay fast).
- **Models larger than your VRAM (`rustmesh-core`):** Automatically chooses between cooperative multi-PC `ggml-rpc` splits, single-GPU bandwidth-adaptive `q*` CPU+GPU MoE co-execution, and multi-GPU concurrent serving based on measured RTT, link speed, and VRAM headroom.
- **HorizonKV `O(1)` VRAM + GPU TurboQuant + `<4 ms` KV resume:** Pure-Rust Direct-IO NVMe `L4` (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT` / `F_NOCACHE`) + CUDA PTX and Apple Metal 4 `TurboQuant` (`3.25-4.25 bit` KV, `100%` needle recall under `25x` outliers) + persistent coding-agent KV sessions (`0.9-3.7 ms` restore) + zero-VRAM on-demand `mmproj` vision (`0 MiB` idle).
- **Polite GPU leases + self-healing patrol:** Coding agents can reserve VRAM cleanly over MCP without OOMing active training runs or games, while thermal Schmitt-trigger latches, priority/EcoQoS guards, and OS zero-orphan locks (`JobObject`, `PR_SET_PDEATHSIG`, latched `SIGINT+SIGTERM`) keep overnight clusters wedged-free.
- **GGUF-verified speculative drafting:** Reads binary GGUF headers (`architecture`, `vocab_size`, `embedding_length`) to auto-pair `EAGLE-3.1`, `MTP`, and `DFlash2` draft heads while disabling `ngram` on sparse MoEs where it hurts throughput.

```mermaid
flowchart LR
    Apps["Coding Agents · OpenAI SDKs · MCP"] -->|HTTP / SSE / stdio| Hub["rustmesh-daemon (127.0.0.1:11435)"]
    Studio["rustmesh-studio (Native egui, 60 FPS)"] <-->|WebSocket /v1/rustmesh/ws| Hub
    Hub --> Sched["Scheduler · Sticky KV · Thermal Patrol"]
    Sched -->|Loopback| Local["Local Engine (127.0.0.1)"]
    Sched <-->|"Mutual-Ed25519 QUIC TLS 1.3 (:11436)"| P1["Peer 1 · rustmesh-node (127.0.0.1)"]
    Sched <-->|"Mutual-Ed25519 QUIC TLS 1.3 (:11436)"| P2["Peer 2 · rustmesh-node (127.0.0.1)"]
```

---

## Live Benchmarks & 1 GbE Reality

Measured on real consumer hardware across Windows 11, Ubuntu 24.04, and bare-metal Apple Silicon (`M4` & `M6` Metal 4):

| Setup | Model | Transport | Measured Result |
| :--- | :--- | :--- | :--- |
| **2-PC Split** (`RTX 4090 + RTX 3090`, 48 GB) | `Mistral-5-Nano-95B` (`IQ2_M`, `32.8 GB`) | Plain 1 GbE QUIC (`0.31 ms` RTT) | **`70.6 avg / 78.8 peak tok/s`** decode (`101/101` over 25m) |
| **2-PC Split** (`RTX 4090 + RTX 3090`, 48 GB) | `Qwen4-35B-A3B` (`UD-IQ4_XS`, `29.8 GB`) | Plain 1 GbE Compressed QUIC | **`68-72 avg / 88-136 peak tok/s`** (`21.65 GB` wire saved over `9.9h` soak) |
| **3-GPU Simultaneous Pool** (`4090 + 3090 + 3070M`) | `Gemma4-26B` + `12B` + `MiniCPM5-2B` | Loopback + 1 GbE + Wi-Fi 6 QUIC | **`542 avg / 595 peak tok/s`** combined (`315/315`, `0` wedges) |
| **1-GPU Elastic MoE** (`RTX 4090` + DDR5) | `DeepSeek-V4-Flash 284B` (`80.8 GiB`) | Native `q*` CPU+GPU (no WSL2) | **`24.3 tok/s`** decode (keeps peer GPUs 100% free) |
| **2-Mac Split** (`Apple M4 16 GB + M6 16 GB`) | `Gemma-4-26B-A4B` (`16.0 GiB`) | 1 GbE QUIC + Metal 4 (`58/42`) | **`23.0 tok/s`** decode (`63.0 tok/s` prefill; M6 passed `4h` `890/890` soak, `0` wedges) |

> **Honest 1 GbE Bottleneck Note:** Splitting `Qwen4-35B-A3B` across two desktop GPUs pushes **`462.6 Mbit/s`** continuous activation traffic over a `1 GbE` cable. Decode stays fast (`68-88 tok/s`), but **1 GbE caps cooperative prefill** (`~37-58 tok/s` vs `480+ tok/s` local) and makes dynamic per-token expert fetching unusable (`1.99 tok/s`, which is why RustMesh automatically forces static splits over 1 GbE). If you have **10 GbE, 25 GbE, RoCEv2, or Thunderbolt 5 RDMA**, see [Help Wanted](#what-we-couldnt-test-yet--help-wanted).

Full multi-hour soak metrics, GPU TurboQuant timings (`49.18x` Linux CUDA PTX / `3.47x` Windows / `1.46x` Metal 4), and 18-GPU hardware receipts live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** and **[docs/PROVEN_COMPATIBILITY_MATRIX.md](docs/PROVEN_COMPATIBILITY_MATRIX.md)**.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/studio-pooled-split.png" alt="Live 2-machine Qwen4-35B QUIC RPC split at 53.7 tok/s and 462.6 Mbit/s" />
      <sub><strong>2-Machine Pooled Split:</strong> 29.8 GB <code>Qwen4-35B-A3B</code> across RTX 4090 + RTX 3090 with live encrypted QUIC link telemetry.</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/studio-overview.png" alt="Live 3-GPU simultaneous cluster burst at 180 tok/s decode and 3 in flight" />
      <sub><strong>3-GPU Live Cluster:</strong> Real-time topology, per-GPU VRAM/watts, and concurrent requests over encrypted QUIC.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/studio-freetoken-74b.png" alt="Live 74B Nemotron FreeToken MoE on single 24 GB RTX 4090 at 33.85 tok/s" />
      <sub><strong>Single-GPU Elastic MoE:</strong> 36.4 GB <code>Nemotron-74B</code> on 1x RTX 4090 + Host RAM while keeping peer GPUs free.</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/studio-sentinel.png" alt="Live 3-node Fleet Health Radar with thermal and VRAM indicators" />
      <sub><strong>Fleet Health &amp; Self-Healing:</strong> Per-GPU temp, RTT, thermal cooldown latches, and optional 1.7B diagnostic specialist.</sub>
    </td>
  </tr>
</table>

---

## OpenAI API & MCP Server

RustMesh ships an OpenAI-compatible gateway, a `90+`-endpoint orchestration REST/WebSocket API (`GET /v1/rustmesh/openapi.json`, Prometheus `/metrics`, scoped RBAC), and a **built-in pure-Rust MCP server** (`MCP 2025-03-26`) over both **stdio** and **Streamable HTTP (`POST /mcp`)** with `--read-only` mode:

```json
{
  "mcpServers": {
    "rustmesh": {
      "command": "rustmesh-node",
      "args": ["mcp-server", "--url", "http://127.0.0.1:11435"]
    }
  }
}
```

Or point Streamable HTTP MCP clients directly at `http://127.0.0.1:11435/mcp` (append `?read_only=1` for read-only inspection). Coding agents can inspect cluster VRAM (`cluster_status`), list warm models (`list_models`), plan splits (`plan_split`), spawn workers (`spawn_worker`), and book timed VRAM leases (`acquire_gpu_lease` / `release_gpu_lease`).

---

## What We Couldn't Test Yet & Help Wanted

We list upfront the hardware we **do not own in our lab yet** and would love bare-metal community receipts or PRs for:

- **High-speed links:** Physical **Thunderbolt 5 RDMA (80 Gbps JACCL)** between Macs and **10 GbE / 25 GbE / 100 GbE RoCEv2** multi-node links.
- **AMD & Intel discrete GPUs:** Bare-metal **AMD Radeon RX 7000/9000, AI PRO R9700, Strix Halo UMA** (ROCm/HIP) and **Intel Arc Battlemage (`B580`, `Pro B60/B70`) / `A770`**.
- **Broader Apple Silicon:** Bare-metal **M1-M3, M5, and Pro/Max/Ultra** rigs (our bare-metal tests so far are base 16 GB `M4` and `M6`).

Capture a 100% local, zero-PII scrubbed hardware report (strips hostnames, usernames, paths, and IPs before output; zero phone-home) and drop it in [Issues](https://github.com/joel-todd/RustMesh/issues) or [Discussions](https://github.com/joel-todd/RustMesh/discussions):

```bash
rustmesh-node telemetry-bundle --run-inference
rustmesh-node telemetry-analyze --hours 24
```

---

## Workspace Layout

| Crate | Role |
| :--- | :--- |
| [`crates/rustmesh-core`](crates/rustmesh-core) | Schedulers (Lyapunov, Preble, Helix, DistServe), Radix KV tree, `q*` MoE & traffic-aware split planners, HorizonKV `L4` & TurboQuant, offline flight recorder. |
| [`crates/rustmesh-hw`](crates/rustmesh-hw) | Per-card multi-GPU telemetry (NVML FFI, ROCm/DRM, Intel `xpu-smi`/DRM, Apple Metal UMA), hybrid P-core detection, zero-orphan OS guards, auto-tuner. |
| [`crates/rustmesh-net`](crates/rustmesh-net) | Mutual-Ed25519 QUIC TLS 1.3 transport, adaptive compressed RPC tunnels, Reverse-Dial QUIC, Multi-NIC striping, BLAKE3 shard sync, signed OTA. |
| [`crates/rustmesh-daemon`](crates/rustmesh-daemon) | OpenAI-compatible + native orchestration HTTP/WS gateway, Streamable HTTP `/mcp`, supervisor, thermal/co-tenant sentinel, RBAC, `/metrics`. |
| [`crates/rustmesh-node`](crates/rustmesh-node) | Cross-OS peer daemon, CLI (`doctor`, `tune`, `join`, `telemetry-bundle`, `telemetry-analyze`, `bench`, `install`, `repo-audit`), and stdio `mcp-server`. |
| [`crates/rustmesh-studio`](crates/rustmesh-studio) | Native `~10 MB` 60 FPS `eframe`/`egui` desktop control plane (Windows, Linux X11/Wayland, macOS). |
| [`crates/rustmesh-tray`](crates/rustmesh-tray) | Cross-OS `~740 KB` system tray & supervised daemon watchdog with crash rollback. |

## Documentation

- [Benchmarks & Soak Ledger](docs/BENCHMARKS.md) · [Release Criteria & Testing Standard](docs/RELEASE_CRITERIA.md) · [Proven Compatibility Matrix](docs/PROVEN_COMPATIBILITY_MATRIX.md) · [Quickstart & USB Kit](docs/QUICKSTART.md)
- [Studio GUI Manual](docs/STUDIO_GUI_USER_MANUAL.md) · [Architecture](docs/ARCHITECTURE.md) · [Hardware Tuning Guide](docs/HARDWARE_TUNING_GUIDE.md) · [Model & Diagnostics Setup](docs/MODEL_AND_FIXER_SETUP.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Governance](GOVERNANCE.md) · [DCO](DCO.md) · [Third-Party Notices](NOTICE)

Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
