# RustMesh Live Benchmarks & Multi-Hour Soak Ledger

Every figure below was measured on real physical hardware using compiled RustMesh release binaries. For per-card PCI IDs, VBIOS firmware, Tailscale VPN efficiency, and OS compatibility details, see [PROVEN_COMPATIBILITY_MATRIX.md](PROVEN_COMPATIBILITY_MATRIX.md).

## 1. Multi-GPU Scaling Modes

Multi-GPU scaling behaves differently depending on workload shape:

1. **Aggregate Multi-GPU Scaling (Concurrent Requests / Multi-Agent Fleets):** Scales linearly with each machine you add because every GPU serves independent requests over encrypted QUIC OpenAI tunnels with negligible wire overhead. On our 3-GPU lab (`RTX 4090 + RTX 3090 + RTX 3070M` on `llama.cpp b13633`), simultaneous serving hits **`595.0 combined decode tok/s`** (`224.4` + `130.2` + `240.4 tok/s`, up **`+16.0%`** from `512.7 tok/s` on `b13525`).
2. **Cooperative Single-Request Splits (Models Bigger Than One GPU):** Pools VRAM across machines over Mutual-Ed25519 QUIC + `ggml-rpc` so a `30-122 GB` model fits across smaller GPUs.
3. **Single-GPU Elastic MoE (`FreeToken q*` + Host RAM / NVMe):** Keeps active experts in VRAM and streams cold experts from DDR5 RAM or read-only Direct-IO NVMe when you only have one GPU or want peer GPUs free for concurrent work.

## 2. Full Measured Results (`v2.4.0` through `v2.7.0`)

| Mode & Hardware | Transport / Engine | Model | Measured Live Result |
| :--- | :--- | :--- | :--- |
| **3-GPU Simultaneous Pool** (`4090 + 3090 + 3070M`) | Loopback + 1 GbE + Wi-Fi 6 QUIC tunnels (`b13721` / `b13718` / `b13633`) | `Gemma4-26B` (`255.1` single / `252.5` burst) + `Gemma4-12B` (`133.1` peak) + `MiniCPM5-2B` (`208.3` peak) | **`542.1 avg / 592.4-595.0 peak tok/s`** (`315/315` `100%` over `10m` `v2.4.2` wave soak, `80,621` tokens, `0` stalls, `0` wedges; `471.1 avg / 763.9 peak` over `45m` 6-stream soak) |
| **2-Machine 95B Cooperative Split** (`4090 + 3090`, 48 GB) | 1 GbE Direct (`0.31-0.44 ms` RTT, tuned QUIC BBR/ACK `b13721`, `q8_0` KV) | `Mistral-5-Nano-95B-A7B-Unbound` (`IQ2_M`, `32.82 GB`, exceeds single 24 GB card) | **`70.6 avg / 78.8 peak tok/s` decode** / **`58.2 avg / 88.6 peak tok/s` prefill** (`101/101` `100%`, `25,856` tokens over `25m` `v2.4.2` soak; `60.3-64.6s` load, `-20.5%` faster vs `v2.4.1`) |
| **2-Machine 35B Cooperative Split** (`4090 + 3090`, 48 GB) | 1 GbE Direct (`0.31-0.39 ms` RTT, tuned QUIC BBR/ACK + `4 MiB` TCP `b13721`, `q8_0` KV) | `Qwen4-35B-A3B` (`UD-IQ4_XS`, `29.8 GB`, exceeds single 24 GB card) | **`68.0-71.8 avg / 88.3 peak tok/s` decode** (**`+14.8%` avg / `+21.4%` peak** vs `v2.4.1`; `35.3s` load, `-26.4%` vs `47.9s`; `36.8 avg / 46.2 peak` prefill, `+15.2%`) |
| **2-Machine 122B Hybrid Split** (`4090 + 3090 + 192 GB RAM`) | 1 GbE Direct (`0.56 ms` RTT, static zero-ping-pong tail) | `Ornith-1.5-122B` (`UD-Q2_K_XL`, `41.5 GB`, 45/49 layers on GPU) | **`51.2 tok/s` decode** / **`47.2 tok/s` prefill** (`+30%` vs 1 GPU) |
| **1M-Context HorizonKV `L4` & TurboQuant** (`Windows 4090` / `Linux 4090` / `macOS M4 Metal 4`) | Native Direct-IO (`NO_BUFFERING` / `O_DIRECT` / `F_NOCACHE`) + CUDA PTX / Metal `QBox` + `PolarQuant`/`QJL` | `1,048,576` tokens (`512 MiB` NVMe `L4`) + `16K` TurboQuant (`25x` outliers) | **`649 / 379 / 867 MB/s`** write, **`36.1 / 31.6 / 26.8 ms`** cold resume, **`1.49 / 2.01 / 1.57 ms`** 1M query, **TurboQuant `Polar3 4.92x` / `Polar4 3.76x` vs FP16 (`0.9960` cosine, `100.0%` recall, `0` violations)** |
| **`v2.7.0` GPU TurboQuant, Zero-VRAM Vision, Full MCP & Triple-OS Soaks** (`Windows 4090+3090+3070M` / `Linux 4090` / `Apple M6 Metal 4`) | Warp-parallel CUDA PTX + Metal 4 MSL `TurboQuant` + `mmproj` on-demand + Streamable HTTP `/mcp` + `Tundra` | `16K-64K` TurboQuant (`25x` outliers) + 3-GPU 5-topology soaks + M6 Endpoint QUIC RPC | **GPU TurboQuant (`100%` recall, `<1e-3` parity): `49.18x` peak CUDA PTX speedup (Linux RTX 4090), `3.47x` (`10,525 q/s`, Win RTX 4090), `1.46x` (Apple M6 Metal 4)**; **Zero-VRAM Vision `0 MiB` retained idle**; **`compute-state` `1.07-1.46 ms` Win / `1.18 ms` Linux / `1.38 ms` M6**; **Windows `13.5h` combined (`8h` overnight `2,384/2,384` chats + `4h` `205/205` cycles `0` slow HTTP / `0` patrol flaps + `90m` `66/66` `zero_wedge_healthy=true`, `0` wedges, `541/541` chats)**; **Bare-metal Apple M6 (`macOS 27.2` Metal 4): `RustMesh Studio.app` + Endpoint QUIC RPC (`0` orphans on `SIGTERM`) + `4h` live soak (`890/890` cycles `100%`, `6,234/6,234` chats, `865.5 tok/s` wave, `3 ms` max lag, `0` wedges, `0` lost QUIC packets, `0` weaknesses)** |
| **`v2.6.0` Live Compressed QUIC RPC & Multi-Hour Soaks** (`4090 + 3090 + 3070M` / `macOS M4`) | `OpenCompressedRpcTunnel` (`ZipNN` BF16 + 4B-shuffle LZ4 + `<12 KiB` raw guard) + `--slot-save-path` | `409.25 GB` 2-PC `35B` splits + `MiniCPM5-2B` / `Qwen2.5-1.5B` KV sessions | **Windows `9.9h` 4-node soak: `473/473` cycles (`100.0%`), `3,775/3,775` chats (`0` errors, `0` disconnects, `174.6 MB` RSS), `409.25 GB -> 387.60 GB` (`21.65 GB` saved live, `136.68 tok/s` split peak, `974.25 tok/s` wave peak)**; **Bare-metal Apple M4 `7.5h` soak: `1,849/1,849` cycles (`100.0%`), `12,943/12,943` chats (`0` wedges, `4 ms` max lag, `59 MB` RSS)**; **KV cold resume `0.9 ms` (M4) / `3.7 ms` (4090)**; **Disaggregated P/D `2.2-3.2 ms`** |
| **Cross-OS Reverse-Dial WAN Pool** (`Windows 4090 Hub` -> `Bare-Metal macOS M4`) | Trans-Pacific Mutual-Ed25519 QUIC TLS 1.3 (`0` router ports, `b13728` Metal 4) | `Qwen2.5-1.5B-Instruct Q4_K_M` (`1.04 GB`) | **`76.6 tok/s` decode / `402.9 tok/s` prefill** over encrypted QUIC OpenAI tunnel (`623 ms` wall, `0` lost packets); standalone M4 **`81.1-127.5 tok/s`** decode / **`767.1 tok/s`** prefill |
| **2-Mac Apple Silicon Split** (`M4 16 GB + M6 16 GB`) | 1 GbE (`0.82 ms` RTT, BW-matched `58,42` Metal 4 split) | `Gemma-4-26B-A4B` (`16.0 GiB`, exceeds single 16 GB Mac) | **`23.0 tok/s` decode** / **`63.0 tok/s` prefill** (`68%/68%` GPU util) |
| **Single RTX 4090 Multi-Engine** (`b13721` / `Betelgeuse v0.10.1` / `WarpGrid v0.11.1`) | Loopback (`q8_0` / `f8_e4m3` KV; native Linux WarpGrid) | `Gemma4-26B Q4_K_M`, `Loyal-Puli-30B Q4_K_M` (`17.92 GB`) | **`226.6 avg / 255.1 peak`** (`26B`, `11.1s` load, `-44.6%` vs `v2.4.1`), **`41.8 avg / 44.1 peak`** (`30B`, `10.2s` load, `-55.9%`), **`35.6-37.0 tok/s`** (`Betelgeuse`), **`17.1-17.9 tok/s`** (native Linux `WarpGrid`) |
| **Single RTX 4090 + DDR5** (Native FreeToken `q*`) | Loopback `b13721` / `b13718` / `b13525` (no WSL2, 8 P-core co-execution) | `Nemotron-74B` (`UD-Q3_K_XL`, `36.4 GB`) / `DeepSeek-V4-Flash 284B` (`ds4-Q2`, `80.8 GiB`) | **`34.0-46.1 tok/s`** (74B, `36.9s` load, `-20.7%` vs `v2.4.1`, `56.4` pf) / **`24.3 tok/s`** (284B, `18.7s` load) |
| **1M Context Host-RAM KV Spill** (`RTX 4090 + DDR5`) | Loopback `b13709` / `b13633` (`--no-kv-offload`, `q8_0` KV) | `Loyal-Puli-30B Q4_K_M` / `Qwythos-9B Q4_K_M` at `1,048,576` tokens | **`19.8 avg / 22.4 peak tok/s`** (`30B`, `4/4` zero-OOM on `b13709`), **`33.1 tok/s`** (`9B`, `311.9` prefill) |
| **2x RTX 5090 64 GB Split** (Blackwell `sm_120`) | Mutual-Ed25519 QUIC + `ggml-rpc` (`50/50`) | `Llama-3.3-70B Q4_K_M` (`42.5 GB`) | **`32.2 tok/s` decode** / **`483.1 tok/s` prefill** |
| **Datacenter Single-Node** (`B300 288 GB` / `H200 141 GB`) | Loopback (`b13435`, MoE auto-spec) | `Gemma-4-26B MXFP4` / `Llama-4-Scout 109B` | **`226.5 tok/s`** (26B on H200) / **`113.0 tok/s`** (109B on H200) |

## 3. Historical Release Progression (`v2.4.0` - `v2.4.2`)

- **18 live-verified physical GPUs across 7 OSes:** `B300 SXM6`, `H200 SXM`, `RTX PRO 6000`, `RTX PRO 4500`, `2x RTX 5090`, `H100 PCIe`, `L40S`, `L4`, `RTX 4090`, `RTX A6000`, `2x A100-SXM4-40GB`, `RTX 3090`, `RTX 3070M`, `Tesla V100`, `Tesla T4`, `Tesla P4`, `Intel UHD 770 Xe-LP Vulkan` (incl. cross-vendor CUDA+Vulkan RPC), and bare-metal `Apple M4` + `Apple M6 (Metal 4)` across Windows 11, Windows Server 2022, Ubuntu 24.04/22.04 (`x86_64` + `ARM64`), Debian 12, Rocky 9 SELinux, and macOS 27.2/27.3.
- **`v2.4.2` zero-wedge priority & 1 GbE BBR tuning (`llama.cpp b13721`):**
  - Escaping Windows Task Scheduler `BelowNormal` (Priority 7 + EcoQoS) to `AboveNormal` (`-Priority 4`), deduplicating NVML polling, and offloading patrol/supervisor work cut worst-case Tokio lag from **`2,510 ms` -> `17 ms`** (`147.6x` reduction, `0` wedges, `13/13` 200-req control-plane storms).
  - `2-PC Qwen4-35B-A3B UD-IQ4_XS` reached **`68.0-71.8 avg / 88.31 peak tok/s`** (`+14.8%` avg / `+21.4%` peak vs `v2.4.1`, `35.25s` load = `-26.4%`); `2-PC Mistral-5-Nano-95B IQ2_M` hit `101/101` over `25m` at `70.58 avg / 78.11 peak tok/s`; `3-GPU wave soak` hit `315/315` (`80,621` tokens, `592.40 tok/s` peak).
  - Native Linux (`Ubuntu` + RTX 4090): `0` Clippy warnings across all 7 crates, `100/100` control-plane burst (`909.1 req/s`, `1 ms` max lag), and live encrypted QUIC enrolment (`0.44 ms` RTT).
- **`v2.4.0` - `v2.4.1` multi-hour stability & cross-OS fresh-install proof:**
  - `45m` 6-stream 3-GPU soak (`4090 + 3090 + 3070M`): `1,261/1,263` (`99.84%`, `322,655` tokens, `763.9 peak tok/s`) plus verified thermal auto-yield and failover when the mobile `3070M` hit `86-87C`.
  - `38.5m` clean final soak: `545/545` (`100%`) completions, `700/700` storm requests (`2,273-3,226 req/s`), `0` Tokio stalls across `4,610` ticks (`max_lag 17 ms`).
  - Native Linux `Ubuntu 24.04` published `.tar.gz` smoke test: `100/100` storm in `57 ms` (`1,754 req/s`, `p99=56 ms`, `0` stalls) plus live loopback-only `WarpGrid v0.11.1` (`17.87 peak tok/s`).

## 4. Reproduce On Your Own Hardware

Capture a zero-PII scrubbed hardware and runtime proof card anytime:

```bash
rustmesh-node telemetry-bundle --run-inference
rustmesh-node telemetry-analyze --hours 24
```
