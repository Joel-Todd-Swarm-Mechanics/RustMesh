<div align="center">

# RustMesh

**Pure-Rust distributed GPU and memory pooling across Windows, Linux, and macOS.**

Turn mixed desktops, homelab servers, laptops, and Apple Silicon Macs into one encrypted compute pool behind a single local OpenAI-compatible gateway, native orchestration API (`http://127.0.0.1:11435`), and built-in MCP server, with a native 60 FPS desktop control plane.

[![Rust](https://img.shields.io/badge/Rust-1.88%2B-orange?style=flat-square&logo=rust)](https://www.rust-lang.org)
[![Version](https://img.shields.io/badge/version-2.7.0-0ea5e9?style=flat-square)](https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-22c55e?style=flat-square)](LICENSE)
[![Hardware Verified](https://img.shields.io/badge/live--verified-18%20GPUs%20%7C%207%20OSes-8b5cf6?style=flat-square)](docs/PROVEN_COMPATIBILITY_MATRIX.md)
[![M8ven Score](https://m8ven.ai/badge/mcp/joel-todd-swarm-mechanics-rustmesh-e6ssyp?v=2ce556f4472d2c1785427a04ac10c238)](https://m8ven.ai/mcp/joel-todd-swarm-mechanics-rustmesh-e6ssyp?s=readme)

[Quickstart](#quickstart) · [Standout Architecture](#standout-architecture) · [Live Benchmarks & 1 GbE Reality](#live-benchmarks--interconnect-reality) · [Native API & MCP](#api--mcp-server) · [Untested Hardware & Help Wanted](#what-we-couldnt-test-yet--join-the-build) · [Docs](#documentation)

</div>

---

<div align="center">

![RustMesh Studio live 3-GPU cluster burst over Mutual-Ed25519 QUIC](docs/assets/rustmesh-live-demo.gif)

<sub>Live hardware capture (anonymized host labels): 3 Windows GPUs (RTX 4090 + RTX 3090 + RTX 3070M) streaming concurrent models simultaneously over Mutual-Ed25519 QUIC (up to <strong>595.0 combined decode tok/s</strong> on <code>llama.cpp b13633</code>).</sub>

</div>

## Quickstart

Build native binaries on Windows, Linux, or macOS (Rust 1.88+, no Python or Node runtime required), or download from [Releases](https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh/releases):

- **OS build prerequisites & zero-friction packaging:** Windows (`Visual Studio 2022 Build Tools` C++ workload; WinGet manifest in `packaging/winget/`), Linux (`pkg-config libxkbcommon-dev libwayland-dev libx11-dev libgl1-mesa-dev libgomp1`; `.deb` & `.desktop` in `packaging/linux/`), macOS (`xcode-select --install`; Homebrew formula in `packaging/homebrew/rustmesh.rb` and pure-Rust double-clickable codesigned `RustMesh Studio.app` via `./target/release/rustmesh-node package-macos-app`). See [docs/QUICKSTART.md](docs/QUICKSTART.md) for copy-paste install commands.

```bash
git clone https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh.git
cd RustMesh
cargo build --release --workspace

# Check GPUs, engines, and link speeds, then launch the native Studio UI:
./target/release/rustmesh-node doctor
./target/release/rustmesh-studio
```

Join additional machines over LAN, Direct Ethernet, Tailscale, or WAN with a signed expiring ticket from Studio:

```bash
./target/release/rustmesh-node join rustmesh1:<signed-ticket> --start-rpc --auto-openai --reconnect
```

Point any OpenAI-compatible SDK or coding agent at `http://127.0.0.1:11435/v1`:

```bash
curl http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "x-rustmesh-privacy: local-only" \
  -d '{"model":"rustmesh-auto","messages":[{"role":"user","content":"Explain QUIC 0-RTT in two sentences."}]}'
```

Run headless without the GUI via `RUSTMESH_ENABLE_LAN_MESH=1 ./target/release/rustmesh-daemon`.

---

## Standout Architecture

Most local AI tools assume one machine (`Ollama`, `LM Studio`), require homogeneous Linux datacenter rigs (`vLLM`, `SGLang`), or expose raw unauthenticated TCP sockets (`llama-server --rpc`). RustMesh is a **clean-room, 7-crate Rust codebase** (`236` `.rs` files, `0` production panics, dynamic hardware/model discovery) built around ten engineering ideas rarely combined in one runtime:

| Rank | Capability | What Makes It Different |
| :---: | :--- | :--- |
| **1** | **Loopback-Only Engines + Adaptive Compressed Mutual-Ed25519 QUIC** (`rustmesh-net`) | Every `llama-server`, `ggml-rpc-server`, and worker binds strictly to `127.0.0.1`. All cross-node tensor RPC, OpenAI tunnels, resumable BLAKE3 P2P weight transfers, and signed OTA updates run over pinned TLS 1.3 QUIC (`OpenCompressedRpcTunnel` with lossless `ZipNN` BF16/FP16 exponent packing `1.32x` + FP32 4-byte-shuffle LZ4 `2.36x`, automatic `raw_bypass` for high-entropy Q4 weights and `<12 KiB` decode RPC packets, Multi-NIC QUIC striping with VPN exclusion & failover, and Hub-initiated Reverse-Dial QUIC). |
| **2** | **Pure-Rust HorizonKV `O(1)` VRAM + GPU TurboQuant `3-4-Bit` KV + Cold-Resume Sessions** (`rustmesh-core::horizon_kv`) | Clean-room Apache-2.0 `DC-Box` + `QBox` bounding-box attention index + warp-parallel **SM 75+ CUDA PTX** and **Apple Silicon Metal 3.x/4 MSL** **TurboQuant** (`Polar3` `3.25b` `4.92x` / `Polar4` `4.25b` `3.76x` vs FP16 + optional unbiased 1-bit `QJL` residual, `<1e-3` parity gate, up to **`49.18x`** CUDA PTX speedup on Linux RTX 4090, **`3.47x`** on Windows RTX 4090, and **`1.46x`** on Apple M6 Metal 4, `100.0%` needle recall under `25x` outliers) + cross-OS Direct-IO NVMe `L4` (`FILE_FLAG_NO_BUFFERING`, `O_DIRECT`, `fcntl(F_NOCACHE)`): **1,048,576 tokens** archived at `379-869 MB/s` (`26.8-36.1 ms` cold resume, `1.49-2.01 ms` 1M query, `0` soundness violations), persistent compressed coding-agent KV sessions (`0.9-3.7 ms` cold restore), live Disaggregated P/D KV-slot transfer, and a live **KV Compression Gauge** in Studio. |
| **3** | **Automatic GGUF-Verified `EAGLE-3.1` / `MTP` / `DFlash2` Draft Pairing** (`rustmesh-core::engine_planners`) | Reads binary GGUF headers (`general.architecture`, `vocab_size`, `embedding_length`) to auto-pair verified `draft-eagle3`, `draft-dflash2`, `draft-mtp`, `draft-dspark`, and compact same-vocab draft models (`GET /v1/rustmesh/speculative/candidates`) while rejecting vocab mismatches and disabling `ngram` speculation on ultra-sparse MoEs. |
| **4** | **Closed-Form `q*` Bandwidth-Adaptive `CPU + PCIe + GPU` MoE** | Native cross-OS (no WSL2 required) solver with exact `deepseek4`/`qwen4exp` GGUF KV geometry that balances hot MoE experts in a WDDM-safe GPU LRU against cold experts co-executed on physical P-cores over Host RAM (`24.3 tok/s` on `80.8 GiB` `DeepSeek-V4-Flash 284B` and `34.0-46.1 tok/s` on `74B` on a single 24 GB RTX 4090). |
| **5** | **Traffic-Aware Split Planner & 1 GbE Crossover Law** | Weighs live RTT, wired vs Wi-Fi/WAN interconnect class, measured QUIC throughput, VRAM headroom, and GPU memory bandwidth to choose between cooperative multi-node `ggml-rpc` splits (`70.6 avg / 78.8 peak tok/s` on `95B`, `71.8 avg / 88.3 peak tok/s` on `35B`, `51.2 tok/s` on `122B`, `23.0 tok/s` on `26B` across M4+M6 Macs) and Single-Hub `q*` when 1 GbE would become slower than local RAM co-execution. |
| **6** | **Unified Multi-Slot KV Sharing + Sticky Prefix Affinity** | Pairs `--kv-unified --cache-reuse 0` (`+59.6%` faster 4-slot shared-prefix bursts, `6.5x` lower prompt latency) with a RadixAttention/Preble prefix tree (`98.5%` hit rate) and automatic `q8_0 -> q4_0` KV scaling above `78%` VRAM usage. |
| **7** | **Autonomous Self-Healing + Optional Local Diagnostic LLM** | Deterministic Rust patrol monitors thermals, stalls, and dropped peers (`1. Observe -> 2. Diagnose -> 3. Gate -> 4. Verify`) with SSH/WinRM/Tailscale/WOL recovery. Opt in to the compact `1.7B Q8_0` diagnostic specialist (`0 MB` idle VRAM, wakes in `~174 ms`, or pin any local GGUF) behind `<telemetry_json>` prompt-injection fencing and a deterministic Rust precondition gate (`100%` execution safety, `88.3-93.3%` `Pass^2`). |
| **8** | **Co-Tenant GPU Shielding & Schmitt-Trigger Thermal Latches** | Lock-free `<50 us` in-process NVML / ROCm / DRM / Metal telemetry protects active training runs or games on the Hub GPU, enforces thermal cooldown hysteresis latches, and arbitrates multi-project VRAM leases without evicting external workloads. |
| **9** | **Zero-Wedge Runtime Priority + Offline Flight Recorder** | Promotes Hub/tray/node service priority (`AboveNormal` + Windows EcoQoS disable + Unix nice) with lock-minimized spawns, detached `<6 ms` KV session cleanup, and cached WS status (`0` wedges, `3-16 ms` max lag vs `2,510 ms` before), paired with a `<500 ns` rotated JSONL flight recorder and 100% offline `rustmesh-node telemetry-analyze`. |
| **10** | **Multi-Engine Supervision (`llama.cpp`, `Tundra`, `mistral.rs`, `MLX/JACCL`) + Zero-VRAM Vision (`mmproj`) & Signed OTA** | Orchestrates `llama.cpp` (`b13806`/`b13721`), MIT **`alesha-pro/Tundra`** Ampere (`sm_86`/`sm_80`) CUDA engine, pure-Rust `mistral.rs`, Apple Silicon `MLX`/`JACCL` TB5 RDMA (`--backend mlx`), `WarpGrid`, `Betelgeuse`, `Strata`, `FreeToken`, `Magnitude`, `ik_llama.cpp`, `vLLM`, and `SGLang` out-of-process with **Zero-VRAM On-Demand Vision (`mmproj`)** (`0 MiB` retained VRAM idle, `45s` ephemeral worker on image turns), OS zero-orphan guards (`JobObject`, `PR_SET_PDEATHSIG`, persistent latched `SIGINT+SIGTERM` cleanup on macOS/Linux), Studio **Engines Matrix** + **MCP & Agents** panel, and Ed25519 + BLAKE3 signed peer OTA rollback. |

```mermaid
flowchart LR
    Apps["Coding Agents · OpenAI SDKs · MCP · Native API"] -->|HTTP / SSE / stdio| Hub["rustmesh-daemon (127.0.0.1:11435)"]
    Studio["rustmesh-studio (Native egui, 60 FPS)"] <-->|WebSocket /v1/rustmesh/ws| Hub
    Hub --> Sched["Scheduler · Sticky KV · Diagnostics · Flight Recorder"]
    Sched -->|Loopback| Local["Local Worker (127.0.0.1)"]
    Sched <-->|"Mutual-Ed25519 QUIC TLS 1.3 (:11436)"| P1["Peer 1 · rustmesh-node (127.0.0.1)"]
    Sched <-->|"Mutual-Ed25519 QUIC TLS 1.3 (:11436)"| P2["Peer 2 · rustmesh-node (127.0.0.1)"]
```

---

## Live Benchmarks & Interconnect Reality

Multi-GPU scaling behaves differently depending on workload shape, so we report each mode explicitly:

1. **Aggregate Multi-GPU Scaling (Concurrent Requests / Multi-Agent Fleets):** Scales linearly with each machine you add because every GPU serves independent requests over encrypted QUIC OpenAI tunnels with negligible wire overhead. On our 3-GPU lab (`RTX 4090 + RTX 3090 + RTX 3070M` on `llama.cpp b13633`), simultaneous serving hits **`595.0 combined decode tok/s`** (`224.4` + `130.2` + `240.4 tok/s`, up **`+16.0%`** from `512.7 tok/s` on `b13525`).
2. **Cooperative Single-Request Splits (Models Bigger Than One GPU):** Pools VRAM across machines over Mutual-Ed25519 QUIC + `ggml-rpc` so a 30-122 GB model fits across smaller GPUs.
3. **Single-GPU Elastic MoE (`FreeToken q*` + Host RAM / NVMe):** Keeps active experts in VRAM and streams cold experts from DDR5 RAM or read-only Direct-IO NVMe when you only have one GPU or want peer GPUs free for concurrent work.

| Mode & Hardware | Transport / Engine | Model | Measured Live Result |
| :--- | :--- | :--- | :--- |
| **3-GPU Simultaneous Pool** (`4090 + 3090 + 3070M`) | Loopback + 1 GbE + Wi-Fi 6 QUIC tunnels (`b13721` / `b13718` / `b13633`) | `Gemma4-26B` (`255.1` single / `252.5` burst) + `Gemma4-12B` (`133.1` peak) + `MiniCPM5-2B` (`208.3` peak) | **`542.1 avg / 592.4-595.0 peak tok/s`** (`315/315` `100%` over `10m` `v2.4.2` wave soak, `80,621` tokens, `0` stalls, `0` wedges; `471.1 avg / 763.9 peak` over `45m` 6-stream soak) |
| **2-Machine 95B Cooperative Split** (`4090 + 3090`, 48 GB) | 1 GbE Direct (`0.31-0.44 ms` RTT, tuned QUIC BBR/ACK `b13721`, `q8_0` KV) | `Mistral-5-Nano-95B-A7B-Unbound` (`IQ2_M`, `32.82 GB`, exceeds single 24 GB card) | **`70.6 avg / 78.8 peak tok/s` decode** / **`58.2 avg / 88.6 peak tok/s` prefill** (`101/101` `100%`, `25,856` tokens over `25m` `v2.4.2` soak; `60.3-64.6s` load, `-20.5%` faster vs `v2.4.1`) |
| **2-Machine 35B Cooperative Split** (`4090 + 3090`, 48 GB) | 1 GbE Direct (`0.31-0.39 ms` RTT, tuned QUIC BBR/ACK + `4 MiB` TCP `b13721`, `q8_0` KV) | `Qwen4-35B-A3B` (`UD-IQ4_XS`, `29.8 GB`, exceeds single 24 GB card) | **`68.0-71.8 avg / 88.3 peak tok/s` decode** (**`+14.8%` avg / `+21.4%` peak** vs `v2.4.1`; `35.3s` load, `-26.4%` vs `47.9s`; `36.8 avg / 46.2 peak` prefill, `+15.2%`) |
| **2-Machine 122B Hybrid Split** (`4090 + 3090 + 192 GB RAM`) | 1 GbE Direct (`0.56 ms` RTT, static zero-ping-pong tail) | `Ornith-1.5-122B` (`UD-Q2_K_XL`, `41.5 GB`, 45/49 layers on GPU) | **`51.2 tok/s` decode** / **`47.2 tok/s` prefill** (`+30%` vs 1 GPU) |
| **1M-Context HorizonKV `L4` & TurboQuant** (`Windows 4090` / `Linux 4090` / `macOS M4 Metal 4`) | Native Direct-IO (`NO_BUFFERING` / `O_DIRECT` / `F_NOCACHE`) + CUDA PTX / Metal `QBox` + `PolarQuant`/`QJL` | `1,048,576` tokens (`512 MiB` NVMe `L4`) + `16K` TurboQuant (`25x` outliers) | **`649 / 379 / 867 MB/s`** write · **`36.1 / 31.6 / 26.8 ms`** cold resume · **`1.49 / 2.01 / 1.57 ms`** 1M query · **TurboQuant `Polar3 4.92x` / `Polar4 3.76x` vs FP16 (`0.9960` cosine, `100.0%` recall, `0` violations)** |
| **`v2.7.0` GPU TurboQuant, Zero-VRAM Vision, Full MCP & Triple-OS Soaks** (`Windows 4090+3090+3070M` / `Linux 4090` / `Apple M6 Metal 4`) | Warp-parallel CUDA PTX + Metal 4 MSL `TurboQuant` + `mmproj` on-demand + Streamable HTTP `/mcp` + `Tundra` | `16K-64K` TurboQuant (`25x` outliers) + 3-GPU 5-topology soaks + M6 Endpoint QUIC RPC | **GPU TurboQuant (`100%` recall, `<1e-3` parity): `49.18x` peak CUDA PTX speedup (Linux RTX 4090), `3.47x` (`10,525 q/s`, Win RTX 4090), `1.46x` (Apple M6 Metal 4)**; **Zero-VRAM Vision `0 MiB` retained idle**; **`compute-state` `1.07-1.46 ms` Win / `1.18 ms` Linux / `1.38 ms` M6**; **Windows `13.5h` combined (`8h` overnight `2,384/2,384` chats + `4h` `205/205` cycles `0` slow HTTP / `0` patrol flaps + `90m` `66/66` `zero_wedge_healthy=true`, `0` wedges, `541/541` chats)**; **Bare-metal Apple M6 (`macOS 27.2` Metal 4): `RustMesh Studio.app` + Endpoint QUIC RPC (`0` orphans on `SIGTERM`) + `4h` live soak (`890/890` cycles `100%`, `6,234/6,234` chats, `865.5 tok/s` wave, `3 ms` max lag, `0` wedges, `0` lost QUIC packets, `0` weaknesses)** |
| **`v2.6.0` Live Compressed QUIC RPC & Multi-Hour Soaks** (`4090 + 3090 + 3070M` / `macOS M4`) | `OpenCompressedRpcTunnel` (`ZipNN` BF16 + 4B-shuffle LZ4 + `<12 KiB` raw guard) + `--slot-save-path` | `409.25 GB` 2-PC `35B` splits + `MiniCPM5-2B` / `Qwen2.5-1.5B` KV sessions | **Windows `9.9h` 4-node soak: `473/473` cycles (`100.0%`), `3,775/3,775` chats (`0` errors, `0` disconnects, `174.6 MB` RSS), `409.25 GB -> 387.60 GB` (`21.65 GB` saved live, `136.68 tok/s` split peak, `974.25 tok/s` wave peak)**; **Bare-metal Apple M4 `7.5h` soak: `1,849/1,849` cycles (`100.0%`), `12,943/12,943` chats (`0` wedges, `4 ms` max lag, `59 MB` RSS)**; **KV cold resume `0.9 ms` (M4) / `3.7 ms` (4090)**; **Disaggregated P/D `2.2-3.2 ms`** |
| **Cross-OS Reverse-Dial WAN Pool** (`Windows 4090 Hub` -> `Bare-Metal macOS M4`) | Trans-Pacific Mutual-Ed25519 QUIC TLS 1.3 (`0` router ports, `b13728` Metal 4) | `Qwen2.5-1.5B-Instruct Q4_K_M` (`1.04 GB`) | **`76.6 tok/s` decode / `402.9 tok/s` prefill** over encrypted QUIC OpenAI tunnel (`623 ms` wall, `0` lost packets); standalone M4 **`81.1-127.5 tok/s`** decode / **`767.1 tok/s`** prefill |
| **2-Mac Apple Silicon Split** (`M4 16 GB + M6 16 GB`) | 1 GbE (`0.82 ms` RTT, BW-matched `58,42` Metal 4 split) | `Gemma-4-26B-A4B` (`16.0 GiB`, exceeds single 16 GB Mac) | **`23.0 tok/s` decode** / **`63.0 tok/s` prefill** (`68%/68%` GPU util) |
| **Single RTX 4090 Multi-Engine** (`b13721` / `Betelgeuse v0.10.1` / `WarpGrid v0.11.1`) | Loopback (`q8_0` / `f8_e4m3` KV; native Linux WarpGrid) | `Gemma4-26B Q4_K_M` · `Loyal-Puli-30B Q4_K_M` (`17.92 GB`) | **`226.6 avg / 255.1 peak`** (`26B`, `11.1s` load, `-44.6%` vs `v2.4.1`) · **`41.8 avg / 44.1 peak`** (`30B`, `10.2s` load, `-55.9%`) · **`35.6-37.0 tok/s`** (`Betelgeuse`) · **`17.1-17.9 tok/s`** (native Linux `WarpGrid`) |
| **Single RTX 4090 + DDR5** (Native FreeToken `q*`) | Loopback `b13721` / `b13718` / `b13525` (no WSL2, 8 P-core co-execution) | `Nemotron-74B` (`UD-Q3_K_XL`, `36.4 GB`) / `DeepSeek-V4-Flash 284B` (`ds4-Q2`, `80.8 GiB`) | **`34.0-46.1 tok/s`** (74B, `36.9s` load, `-20.7%` vs `v2.4.1`, `56.4` pf) / **`24.3 tok/s`** (284B, `18.7s` load) |
| **1M Context Host-RAM KV Spill** (`RTX 4090 + DDR5`) | Loopback `b13709` / `b13633` (`--no-kv-offload`, `q8_0` KV) | `Loyal-Puli-30B Q4_K_M` / `Qwythos-9B Q4_K_M` at `1,048,576` tokens | **`19.8 avg / 22.4 peak tok/s`** (`30B`, `4/4` zero-OOM on `b13709`) · **`33.1 tok/s`** (`9B`, `311.9` prefill) |
| **2x RTX 5090 64 GB Split** (Blackwell `sm_120`) | Mutual-Ed25519 QUIC + `ggml-rpc` (`50/50`) | `Llama-3.3-70B Q4_K_M` (`42.5 GB`) | **`32.2 tok/s` decode** / **`483.1 tok/s` prefill** |
| **Datacenter Single-Node** (`B300 288 GB` / `H200 141 GB`) | Loopback (`b13435`, MoE auto-spec) | `Gemma-4-26B MXFP4` / `Llama-4-Scout 109B` | **`226.5 tok/s`** (26B on H200) / **`113.0 tok/s`** (109B on H200) |

> **Interconnect Bottleneck Callout (1 GbE Ethernet in Our Lab):**
> Look at the live capture below: splitting `Qwen4-35B-A3B` across our RTX 4090 and RTX 3090 drives **`462.6 Mbit/s` continuous activation traffic** over a `1 GbE` cable (`0.31 ms` RTT). That 1 GbE wire caps cooperative prefill (`~12-32 tok/s` vs `480+ tok/s` local) and makes dynamic per-token remote expert uploads unusable (`1.99 tok/s`, which is why RustMesh forces static zero-ping-pong splits over 1 GbE).
> **If you run 10 GbE, 25 GbE, 100 GbE RoCEv2, or Thunderbolt 5 RDMA (80 Gbps) hardware, we would love to collaborate** on profiling and accelerating faster interconnects in `rustmesh-net`!

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/studio-pooled-split.png" alt="Live 2-machine Qwen4-35B QUIC RPC split at 53.7 tok/s and 462.6 Mbit/s" />
      <sub><strong>2-Machine Pooled Split:</strong> 29.8 GB <code>Qwen4-35B-A3B</code> across RTX 4090 + RTX 3090 at <strong>53.70 tok/s</strong> (<code>462.59 Mbit/s</code> live QUIC RPC link).</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/studio-freetoken-74b.png" alt="Live 74B Nemotron FreeToken MoE on single 24 GB RTX 4090 at 33.85 tok/s" />
      <sub><strong>Single-GPU Elastic MoE:</strong> 36.4 GB <code>Nemotron-74B</code> on 1x RTX 4090 + Host RAM at <strong>33.85 tok/s</strong>, keeping peer GPUs 100% free.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/studio-overview.png" alt="Live 3-GPU simultaneous cluster burst at 180 tok/s decode and 3 in flight" />
      <sub><strong>3-GPU Live Cluster:</strong> <code>180.01 tok/s</code> live decode, <code>3 in flight</code>, and both encrypted QUIC links streaming live.</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/studio-sentinel.png" alt="Live 3-node Fleet Health Radar with thermal and VRAM indicators" />
      <sub><strong>Fleet Health Radar &amp; Self-Healing:</strong> Per-GPU temp, watts, RTT, optional 1.7B diagnostic specialist, and 4-stage recovery pipeline.</sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>Full 18-GPU / 7-OS ledger, PCI IDs, VBIOS versions &amp; v2.4.0-v2.4.2 multi-hour live soak metrics</strong></summary>

- **18 live-verified physical GPUs across 7 OSes:** `B300 SXM6`, `H200 SXM`, `RTX PRO 6000`, `RTX PRO 4500`, `2x RTX 5090`, `H100 PCIe`, `L40S`, `L4`, `RTX 4090`, `RTX A6000`, `2x A100-SXM4-40GB`, `RTX 3090`, `RTX 3070M`, `Tesla V100`, `Tesla T4`, `Tesla P4`, `Intel UHD 770 Xe-LP Vulkan` (incl. cross-vendor CUDA+Vulkan RPC), and bare-metal `Apple M4` + `Apple M6 (Metal 4)` across Windows 11, Windows Server 2022, Ubuntu 24.04/22.04 (`x86_64` + `ARM64`), Debian 12, Rocky 9 SELinux, and macOS 27.2/27.3.
- **`v2.4.2` before-vs-after proof (`llama.cpp b13721`, Priority/EcoQoS escape, QUIC BBR `64 KiB` IW + ACK coalescing, `4 MiB` loopback TCP, 120s active-peer flush grace):**
  - **Zero-wedge control plane (`147.6x` lower worst-case lag):** Escaping Windows Task Scheduler `BelowNormal` (Priority 7 + EcoQoS) to `AboveNormal` (`-Priority 4`), deduplicating NVML polling, and offloading patrol/supervisor work cut worst-case Tokio lag from **`2,510 ms` -> `17 ms`** (`0` wedges, `0` stalls, `0` slow HTTP calls, `livez_max 93 us`, `zero_wedge_healthy: true`), passing **`13/13` 200-req control-plane storms (`2,600/2,600` HTTP 200, `p50 33-37 ms` vs `47 ms` in `v2.4.1`)**.
  - **Faster multi-machine splits & loads (`b13721`):** `2-PC Qwen4-35B-A3B UD-IQ4_XS` jumped to **`68.0-71.8 avg / 88.31 peak tok/s`** (**`+14.8%` avg / `+21.4%` peak** vs `v2.4.1`, `35.25s` load = **`-26.4%` faster** vs `47.89s`, `+15.2%` prefill); `2-PC Mistral-5-Nano-95B IQ2_M` hit **`101/101` (`100%`, `25,856` tokens)** over a `25m` soak at **`70.58 avg / 78.11 peak tok/s`** (`+3.9%` avg, `60.27-64.61s` load = **`-20.5%` faster**); `3-GPU simultaneous wave soak` hit **`315/315` (`100%`, `80,621` tokens, `0` failures, `592.40 tok/s` combined peak)** across `4090 + 3090 + 3070M` with zero mid-load thermal assassinations; single-4090 `Gemma4-26B` (`226.57 avg`, `11.05s` load, `-44.6%`) and `Loyal-Puli-30B` (`41.81 avg`, `10.24s` load, `-55.9%`) also accelerated cleanly.
  - **Native Linux full-workspace verification (`Ubuntu` + RTX 4090):** `0` Clippy warnings across all 7 crates (including `rustmesh-studio`), `355/355` unit tests passing, full release build, live `install`/`uninstall`, `100/100` control-plane burst (`909.1 req/s`, `1 ms` max lag, `0` stalls), `rustmesh-tray --status --json`, and live encrypted QUIC Hub-to-Peer enrolment (`0.44 ms` RTT).
- **`v2.4.1` head-to-head (`llama.cpp b13718` vs `v2.3.0 b13633` / `v2.4.0 b13709`) & cross-OS fresh-install proof:**
  - **Single RTX 4090 gains (`b13718`):** `Gemma4-26B-A4B Q4_K_M` jumped to **`222.65 avg / 255.10 peak tok/s`** (`+2.3%` avg / **`+13.7%` peak** vs `b13633`, `680.8 avg / 837.6 peak` prefill, `6/6`); `Loyal-Puli-30B Q4_K_M` hit **`41.68 avg / 42.42 peak tok/s`** (`+2.2%` avg vs `b13709`, `6/6`); `Nemotron-74B UD-Q3_K_XL` hit **`34.01 avg / 34.51 peak tok/s`** (`4/4`, `54.88` peak prefill).
  - **Multi-machine QUIC splits & 3-GPU burst (`b13718`):** `Mistral-5-Nano-95B IQ2_M` hit a new **`78.82 peak tok/s`** (`67.93 avg`, `39/39` `100%` over `10m` soak with `400/400` 200-req storm passes, `0` burst stalls); `Qwen4-35B-A3B UD-IQ4_XS` matched **`62.51 avg / 72.77 peak tok/s`** (`6/6`, `47.9s` load); 3-GPU simultaneous burst hit **`528.12 avg / 561.80 peak tok/s`** (`15/15`, Hub 4090 **`241.96 peak tok/s`**, `+7.8%` vs `b13633`).
  - **Native Linux `Ubuntu 24.04` packaged-archive + `WarpGrid v0.11.1` E2E:** Downloaded and SHA-256-verified the published `.tar.gz` release archive natively in Linux, passed `100/100` storm in `57 ms` (`1,754 req/s`, `p99=56 ms`, `livez_max=56 us`, `0` stalls), `rustmesh-tray --status --json` online, and live `WarpGrid v0.11.1` loopback-only serving (`127.0.0.1:11440`, zero `0.0.0.0` WarpLink, `17.06 avg / 17.87 peak tok/s`, `4/4`).
- **`v2.4.0` multi-hour live stability & telemetry proof (`llama.cpp b13709` across all 3 lab rigs):**
  - **45-minute 6-stream 3-GPU simultaneous soak (`RTX 4090 + RTX 3090 + RTX 3070M`):** `1,261/1,263` (`99.84%`), `322,655` generated tokens (`471.1 avg / 763.9 peak tok/s` aggregate decode), `100%` on `RTX 4090` (`304/304`) and `RTX 3090` (`497/497`, `0` QUIC packet loss), plus verified automatic thermal protection and failover when the mobile `RTX 3070M` reached `86-87C`.
  - **38.5-minute clean final soak (`20m` 2-PC `Mistral-5-Nano-95B IQ2_M` QUIC split + `15m` 5-stream multi-GPU pool + `7` concurrent 100-request control-plane storms):** **`545/545` (`100.0%`) inference completions** (`139,520` tokens, `70.8 avg / 77.9 peak tok/s` on 95B split), **`700/700` (`100.0%`) storm requests** (`2,273-3,226 req/s`, `p99 29-42 ms`), **`0` Tokio event-loop stalls (`> 50 ms`) across `4,610` ticks (`max_lag 17 ms`, `livez_max 131 us`)**, **`0` slow control-plane HTTP requests across `4,092` calls**, and verified live Hub thermal auto-yield (`74C`) + automatic cool-down resume (`43C`) with `0` dropped turns.
- Full hardware ledger: [docs/PROVEN_COMPATIBILITY_MATRIX.md](docs/PROVEN_COMPATIBILITY_MATRIX.md).

</details>

---

## API & MCP Server

RustMesh exposes a drop-in OpenAI-compatible inference gateway, its own **native cluster orchestration REST + WebSocket API** (`90+` endpoints + OpenAPI 3.1.0 schema + Prometheus `/metrics`, protected by optional scoped RBAC tokens), and a **built-in pure-Rust MCP server** (`MCP 2025-03-26`, available both over stdio via `rustmesh-node mcp-server` and directly on the Hub over Streamable HTTP `POST /mcp`) with `--read-only` safety lock and `RUSTMESH_API_KEY` RBAC Bearer passthrough. You can also generate client configs and run live handshake checks inside **RustMesh Studio -> Settings & audit -> MCP & agents**.

```bash
# Inspect live OpenAPI 3.1.0 schema or launch the built-in MCP server (add --read-only to block mutations):
curl http://127.0.0.1:11435/v1/rustmesh/openapi.json
./target/release/rustmesh-node mcp-server --url http://127.0.0.1:11435
./target/release/rustmesh-node mcp-server --url http://127.0.0.1:11435 --read-only
```

Add RustMesh directly to any MCP client (Cursor, Windsurf, Antigravity, Codex CLI, VS Code, or OpenCode):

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

Or connect Streamable HTTP MCP clients directly to `http://127.0.0.1:11435/mcp` (append `?read_only=1` for read-only inspection, and send `Authorization: Bearer <token>` when Hub RBAC is enforced).

| Category | Key Endpoints | What You Can Build On Top |
| :--- | :--- | :--- |
| **Inference Gateway** | `POST /v1/chat/completions`, `POST /v1/embeddings`, `GET /v1/models` | Coding agents (OpenCode, Codex CLI, Cursor), RAG pipelines, local apps with `x-rustmesh-privacy: local-only` and `x-rustmesh-priority`. |
| **Real-Time & Schema** | `GET /v1/rustmesh/ws`, `GET /v1/rustmesh/compute-state`, `GET /v1/rustmesh/openapi.json`, `GET /metrics` | Custom dashboards, typed SDK codegen, Grafana/Prometheus alerts ([`deploy/observability`](deploy/observability)), live load balancers. |
| **Placement, P/D & Speculative** | `POST /v1/rustmesh/plan/split`, `POST /v1/rustmesh/disaggregated/execute`, `GET /v1/rustmesh/speculative/candidates`, `GET /v1/rustmesh/mesh/multipath`, `POST /v1/rustmesh/mesh/compressed-rpc/bench`, `POST /v1/rustmesh/workers/spawn` | Dynamic model routers, live compressed KV-slot Disaggregated P/D, binary GGUF-verified `EAGLE-3.1`/`MTP`/`DFlash2` auto-pairing, Multi-NIC QUIC striping. |
| **HorizonKV, TurboQuant & KV Sessions** | `GET /v1/rustmesh/horizon-kv/status`, `POST /v1/rustmesh/horizon-kv/turboquant-bench`, `GET /v1/rustmesh/kv-sessions`, `POST /v1/rustmesh/kv-sessions/{save,restore,delete}` | `O(1)` NVMe `L4` 1M-context planning, `3-4-bit` `PolarQuant`+`QJL` KV compression, `<4 ms` cold-resume coding-agent sessions, detached `<6 ms` cleanup. |
| **Polite GPU Leases** | `POST /v1/rustmesh/leases/acquire`, `POST /v1/rustmesh/leases/release`, `POST /v1/rustmesh/yield` | Coordinate PyTorch training, ComfyUI, Blender, or RL jobs with live LLM serving so workloads share GPUs without OOMs. |
| **Diagnostics & Fleet** | `POST /v1/rustmesh/patrol/run`, `POST /v1/rustmesh/operator/advisor/test`, `POST /v1/rustmesh/models/sync`, `POST /v1/rustmesh/fleet/update`, `POST /v1/rustmesh/telemetry/export-anonymous`, `POST /v1/rustmesh/telemetry/export-bundle` | Automated homelab weight distribution, signed fleet upgrades, self-healing fleet diagnostics, zero-PII community telemetry reports, offline weakness analysis. |

---

## What We Couldn't Test Yet & Join the Build

RustMesh is under active, open development and we warmly welcome contributors, hardware testers, and systems engineers. There are specific interconnects and hardware setups we **do not own in our lab yet**, so we list them upfront:

- **High-speed interconnects (biggest speedup opportunity):** Physical **Thunderbolt 5 RDMA (80 Gbps JACCL)** cables between Apple Silicon Macs, and **10 GbE / 25 GbE / 100 GbE / RoCEv2 / InfiniBand** multi-node links.
- **AMD & Intel discrete GPUs:** Bare-metal **AMD Radeon RX 7000/9000, AI PRO R9700, Strix Halo/Point UMA, Instinct CDNA** (ROCm/HIP) and discrete **Intel Arc Battlemage (`Pro B60/B65/B70`, `B580`) / Alchemist (`A770`)** (profiled and unit-tested, awaiting bare-metal receipts).
- **Multi-GPU Linux & broader Apple Silicon tiers:** Multi-card **NVLink / PCIe BAR1 P2P** Linux hosts and **Apple Silicon M1-M3, M5, and Pro/Max/Ultra** rigs (our bare-metal Mac proof so far is `M4` and `M6` base 16 GB).
- **Ecosystem integrations on the native API:** Thin **Python / TypeScript / Rust SDKs**, polite GPU lease plugins for training/rendering frameworks, and additional MCP orchestration workflows.

### Share Scrubbed Logs (Helps Us Squash Real-World Bugs Fast)

Every telemetry export strips personal identifiers (hostnames, usernames, local paths, and IP addresses) locally before you ever share it, with no telemetry server or phone-home traffic:

```bash
# 1. Capture hardware, OS, driver, mesh, and inference proof with all PII scrubbed:
./target/release/rustmesh-node telemetry-bundle --run-inference

# 2. Or export a scrubbed runtime & stability JSON bundle from a live Hub:
curl -X POST http://127.0.0.1:11435/v1/rustmesh/telemetry/export-anonymous

# 3. Diagnose stalls, drops, and bottlenecks 100% offline anytime:
./target/release/rustmesh-node telemetry-analyze --hours 24
```

Drop your scrubbed `public_proof_card.md`, `telemetry-analyze` summary, or hardware results into an issue using [Hardware Tuning](.github/ISSUE_TEMPLATE/hardware_tuning.yml), [Apple Silicon Verification](.github/ISSUE_TEMPLATE/apple_silicon_verification.yml), or [Bug Report](.github/ISSUE_TEMPLATE/bug.yml). Every verified rig is credited in [docs/PROVEN_COMPATIBILITY_MATRIX.md](docs/PROVEN_COMPATIBILITY_MATRIX.md), and PRs are always welcome (see [CONTRIBUTING.md](CONTRIBUTING.md)).

---

## Workspace Layout

| Crate | Role |
| :--- | :--- |
| [`crates/rustmesh-core`](crates/rustmesh-core) | Schedulers (Lyapunov, Preble, Helix, DistServe), Radix KV prefix tree, closed-form `q*` & 3-tier MoE planners, traffic-aware split planner, optional diagnostic model gating, offline black-box flight recorder. |
| [`crates/rustmesh-hw`](crates/rustmesh-hw) | Per-card multi-GPU telemetry (NVML FFI, ROCm/DRM, Intel `xpu-smi`/DRM, Apple Metal UMA), hybrid P-core detection, zero-orphan OS guards, 14-family auto-tuner. |
| [`crates/rustmesh-net`](crates/rustmesh-net) | Mutual-Ed25519 QUIC TLS 1.3 transport, loopback RPC/OpenAI tunnels, Reverse-Dial QUIC, resumable BLAKE3 P2P shard sync, signed OTA, peer flight-log pull. |
| [`crates/rustmesh-daemon`](crates/rustmesh-daemon) | OpenAI-compatible + native orchestration HTTP/WebSocket gateway, OpenAPI 3.1 schema, lock-minimized process supervisor, thermal/co-tenant sentinel, RBAC/audit ledger, `/metrics`. |
| [`crates/rustmesh-node`](crates/rustmesh-node) | Cross-OS peer daemon, CLI (`doctor`, `tune`, `join`, `moe-plan`, `telemetry-bundle`, `telemetry-analyze`, `bench`, `install`, `repo-audit`), and built-in `mcp-server`. |
| [`crates/rustmesh-studio`](crates/rustmesh-studio) | Native `~10 MB` 60 FPS `eframe`/`egui` desktop control plane (Windows, Linux X11/Wayland, macOS). |
| [`crates/rustmesh-tray`](crates/rustmesh-tray) | Cross-OS `~740 KB` system tray & supervised daemon watchdog with crash rollback. |

## Documentation

- [Studio Desktop GUI Manual](docs/STUDIO_GUI_USER_MANUAL.md) · [Quickstart, Tailscale & USB Kit](docs/QUICKSTART.md) · [Model & Diagnostics Setup](docs/MODEL_AND_FIXER_SETUP.md)
- [Architecture](docs/ARCHITECTURE.md) · [Hardware Tuning Guide](docs/HARDWARE_TUNING_GUIDE.md) · [Proven Compatibility Matrix](docs/PROVEN_COMPATIBILITY_MATRIX.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Governance](GOVERNANCE.md) · [DCO](DCO.md) · [Third-Party Notices](NOTICE)

Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
