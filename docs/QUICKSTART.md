# RustMesh Quickstart Guide

Set up a single machine or multi-machine encrypted GPU compute pool in under 3 minutes across **Windows (`x86_64` / `aarch64`)**, **Linux (`x86_64` / `aarch64`)**, or **macOS (`Apple Silicon arm64 Metal UMA` / `x86_64`)**. For the native Rust application's controls and MoE settings, see the **[Studio User Manual](STUDIO_GUI_USER_MANUAL.md)**.

---

## Prerequisites

- **Rust 1.88+** (`rustup.rs`) if compiling from source
- **A supported local inference engine** on `PATH` or alongside the RustMesh binaries (RustMesh also downloads and SHA-256 verifies `llama-server` and `ggml-rpc-server` automatically on first Hub launch):
  - `llama-server` / `ggml-rpc-server` (`llama.cpp b13721+`, `ik_llama.cpp`, **Betelgeuse `v0.10.1`**, or **Strata `v0.2.44`**)
  - Optional: `tundra-server` (**MIT `alesha-pro/Tundra`** Ampere `sm_86`/`sm_80` CUDA engine), `warpgrid` (**WarpGrid `v0.11.2+`** loopback-only C++20 GPU engine via native Linux/macOS or WSL2 CUDA bridge), `ft serve` (**FreeToken** `[EXPERIMENTAL]` Apache-2.0 `q*` RAM + GPU MoE serving on Linux or WSL2; Windows and macOS also run `q*` natively through `llama-server` without WSL2), `magnitude serve` (**Magnitude `0.3.52`** Apache-2.0 3-tier NVMe MoE streaming), `mistralrs-server`, `ExLlamaV3`, Apple **MLX**, or **vLLM / SGLang**
- **Windows build dependencies:** Visual Studio 2022 Build Tools (`Desktop development with C++` + Windows 10/11 SDK).
- **Linux build & runtime dependencies:** No OpenSSL headers required (RustMesh uses pure-Rust `rustls`). For prebuilt `llama-server` archives, install `libgomp1` (`sudo apt-get install -y libgomp1` on Debian/Ubuntu; `sudo dnf install -y libgomp` on Fedora/Rocky). Building `rustmesh-studio` from source requires `pkg-config libxkbcommon-dev libwayland-dev libx11-dev libgl1-mesa-dev`.
- **macOS build dependencies:** Xcode Command Line Tools (`xcode-select --install`).
- **GPU Drivers:**
  - **NVIDIA:** CUDA 12.x or 13.x drivers (`GTX 1080`, `1080 Ti`, `Tesla P40`, and other Pascal cards require CUDA 12.0 to 12.4 or Vulkan builds; see [Hardware Tuning Guide](HARDWARE_TUNING_GUIDE.md))
  - **AMD:** ROCm 6.4+ or 7.x on Linux, or Adrenalin / Mesa RADV Vulkan on Windows and Linux
  - **Intel Arc:** Intel oneAPI / Level Zero or Vulkan drivers with **Resizable BAR** enabled in BIOS
  - **Apple Silicon:** macOS 14+ (Metal; macOS 15+ for Thunderbolt 5 RDMA `JACCL`)

---

## Step 1: Install Prebuilt Binaries or Build From Source

### Option A: Prebuilt Release Archives (Fastest, No Rust Toolchain Needed)

Download the matching archive (`windows-x86_64`, `linux-x86_64` / `aarch64`, or `macos-aarch64`) and its `.sha256` checksum from the repository's **GitHub Releases** page, verify the checksum, and extract.

### Option B: Build From Source

```bash
git clone https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh.git
cd RustMesh
cargo build --release --workspace
# Optional pure-Rust cross-OS install into user PATH (%LOCALAPPDATA%\RustMesh\bin on Windows, ~/.local/bin on Linux and macOS; --desktop-shortcut applies on Windows):
./target/release/rustmesh-node install --desktop-shortcut
```

This compiles all four executables in `target/release/` (`236` modular `.rs` source files across `7` crates, `391+` automated tests):
- `rustmesh-studio`: Native 60 FPS GPU desktop control plane (`~9.1 MB`)
- `rustmesh-daemon`: Local OpenAI-compatible & native orchestration gateway (`127.0.0.1:11435`) & QUIC Hub (`:11436`)
- `rustmesh-node`: Cross-platform GPU compute peer CLI, doctor & auto-tuner
- `rustmesh-tray`: Cross-OS system tray & CLI supervisor (`~665 KB`; Windows native tray + `/livez` watchdog, plus `--status`, `--watch`, `--toggle-yield`, `--patrol`, `--open-studio` on Windows, Linux, and macOS)

---

## Step 2: Run Local Prerequisite Check & Automatic Hardware Tuning

Verify per-card multi-GPU detection (`GPU 0..N` via `sample_all_local_gpus()`), local inference engine availability (`llama-server` / `ggml-rpc-server`), and OS-specific install hints in one command:

```bash
./target/release/rustmesh-node doctor
```

Then inspect the exact environment variables, KV-cache quantisation, batch limits, and thermal guardrails RustMesh detects for your GPU:

```bash
./target/release/rustmesh-node tune
```

You can also simulate any target GPU before enrolling a machine, or check upstream engine and driver releases:

```bash
./target/release/rustmesh-node tune --gpu "NVIDIA CMP 100-210" --vram-mib 16384 --os linux
./target/release/rustmesh-node tune --gpu "NVIDIA GeForce GTX 1080" --vram-mib 8192 --os windows
./target/release/rustmesh-node tune --gpu "AMD Radeon RX 9070 XT" --vram-mib 16384 --os linux
./target/release/rustmesh-node tune --gpu "Intel Arc B580" --vram-mib 12288 --os windows
./target/release/rustmesh-node upstream-check
```

RustMesh automatically applies these tuned settings whenever `rustmesh-daemon` or `rustmesh-node` launches an inference worker.

---

## Step 3: Start the Hub & Desktop Studio

### Option A: Launch RustMesh Studio (Recommended)

```bash
./target/release/rustmesh-studio
```

RustMesh Studio connects to your local Hub and provides five navigation groups. Choose a page within each group to work with the live system.
1. **Overview (`Network`, `Workloads`, `Trends & insights`):** Live Inference Performance readout (`Decode speed`, `Prefill speed`, `Time to first token`, `Rolling throughput`), interactive pan/zoom/auto-fit QUIC Network Map with real measured TX/RX streams, active workloads, and live sparklines
2. **Add nodes:** 1-click SSH/WinRM deploy, 6-digit pairing codes, `noexec`-safe FAT32/exFAT 3-OS USB Kit, and signed QUIC OTA fleet updates
3. **Models & hardware (`Run a model`, `Test a model`, `Library`, `Devices`, `Benchmarks`, `Engines`):** Explicit 3-mode **`Where to run`** guard (`This hub`, `One remote node`, `Split across nodes`), **`Placement`** selector (`Auto`, `GPU`, `CPU only`, `Rust CPU`, `GPU + RAM`, `GPU + RAM + NVMe`), **`Advanced settings`**, real-time Cluster Model Library, `GPU 0..N` per-card monitor, and live benchmarks
4. **Fleet health (`Status`, `Diagnostics`, `Recovery & limits`):** Scalable **Fleet Health Radar** (`3/3 ONLINE` rings, per-GPU temp/watts/VRAM/RTT), 4-stage causal **`Incident & Repair Timeline`** (`1. OBSERVED -> 2. DIAGNOSED -> 3. EXECUTED -> 4. VERIFIED`), optional **Model-Assisted Diagnostics**, editable guardrails, and OOB recovery profiles
5. **Settings & audit (`Local hub`, `Engine tuning`, `Runtime`, `MCP & agents`, `Security`, `Activity log`):** Cross-OS Boot Persistence & keep-awake, Local Hub configuration, FreeToken & Elastic MoE settings, 1-click **Export & Analyse Fleet Telemetry**, native MCP client config generator + live handshake tester, RBAC/BLAKE3 security, and verified audit log

You can also inspect status or toggle GPU yield from any terminal across Windows, Linux, or macOS with `rustmesh-tray --status`, `rustmesh-tray --watch`, `rustmesh-tray --toggle-yield`, or `rustmesh-tray --open-studio` to open the native application.

### Option B: Start Headless Daemon Directly

```bash
RUSTMESH_ENABLE_LAN_MESH=1 ./target/release/rustmesh-daemon
```

The headless daemon exposes APIs for Studio and other clients. Default local endpoints are
- **OpenAI API Base URL:** `http://127.0.0.1:11435/v1`
- **OpenAPI 3.1.0 Schema:** `http://127.0.0.1:11435/v1/rustmesh/openapi.json`
- **Built-In MCP Server (stdio & Streamable HTTP):** `rustmesh-node mcp-server --url http://127.0.0.1:11435 [--read-only]` or `POST http://127.0.0.1:11435/mcp`
- **Health Probe:** `http://127.0.0.1:11435/healthz`
- **Prometheus Metrics:** `http://127.0.0.1:11435/metrics`

---

## Step 4: Connect Coding Agents & Applications in One Command

Generate explicit configuration snippets for **Codex CLI**, **OpenCode**, or **Cursor** (RustMesh prints exact commands and never mutates your dotfiles silently):

```bash
./target/release/rustmesh-node connect --client all
```

Or point any OpenAI-compatible client directly to:
- **Base URL:** `http://127.0.0.1:11435/v1`
- **Model:** `rustmesh-auto` (or any model returned by `GET /v1/models`)

---

## Step 5: Enrol Additional GPU Machines (LAN, Direct Ethernet, or Tailscale)

### Method A: Signed Join Command or 6-Digit Pair Code (Any OS)

1. Open **RustMesh Studio > Add nodes** (or query `GET http://127.0.0.1:11435/v1/rustmesh/mesh/ticket`).
2. Copy the signed `rustmesh1:...` command (or click **Generate 5-Min Pair Code** for a short 6-digit code). Each ticket carries an expiring Ed25519 signature and your Hub's pinned TLS 1.3 SHA-256 certificate fingerprint.
3. Run it on the secondary Windows, Linux, or macOS machine:

```bash
./rustmesh-node join rustmesh1:<signed-ticket> --start-rpc --auto-openai --reconnect --max-vram-pct 85
```

- **LAN & Direct Ethernet:** Peers connect immediately over low-latency QUIC (`UDP 11436`) with BBR congestion control.
- **Outside LAN (Tailscale):** Ensure both machines are signed into your own Tailscale tailnet. RustMesh detects the Tailscale `100.x.y.z` route automatically and adapts QUIC MTU (`1200 + PMTUD`) to avoid WireGuard fragmentation.

### Method B: `noexec`-Safe Portable 3-OS USB Kit (`usb-kit/`)

1. Run `rustmesh-node build-usb-kit --dest <usb-dir>` (or click **`Write Portable USB Kit`** in Studio > **Add nodes**) onto any FAT32 or exFAT flash drive.
2. Plug the USB drive into any target Windows, Linux, or macOS GPU machine:
   - **Windows (Quick Join, No Admin):** Double-click `Join-RustMesh.cmd`
   - **Windows (Full Install + Zero-CMD Boot Auto-Start):** Double-click `SETUP-ALL-ONE-CLICK.cmd`
   - **Linux / macOS (`noexec`-Safe FAT32/exFAT):** Run `bash join-rustmesh.sh --install-autostart` (or `--install-user-service` on Linux without `sudo`). No `chmod +x` on the USB stick is needed: `join-rustmesh.sh` stages `rustmesh-node` and `rustmesh-tray` into user-local `~/.local/share/rustmesh/bin` or `~/Library/Application Support/RustMesh/node` with `0755` permissions before execution so Linux/macOS `noexec` removable-drive policies never block enrolment.

### Cross-OS Native Runtime Parity (Windows, Linux, macOS)

| Capability | Windows (`x86_64` / `aarch64`) | Linux (`x86_64` / `aarch64`) | macOS (`Apple Silicon arm64` / `x86_64`) |
| :--- | :--- | :--- | :--- |
| **OS-Native Safe Memory Guard** | `WDDM-Safe 85%/78%` (`1,280 MiB` display reserve on `>= 28 GB` cards) | `DRM-Safe 92%` (`94%` on CDNA datacenter HBM) | `Metal Wired UMA` (`sysctl iogpu.wired_limit_mb`, `75%` default cap) |
| **Zero-Orphan Worker Process Guard** | Win32 `JobObject` (`KILL_ON_JOB_CLOSE`) | `setpgid` + `PR_SET_PDEATHSIG` | `setpgid` + `killpg` |
| **Engine Shared-Library Resolution** | Automatic worker directory injection into `PATH` | Automatic `LD_LIBRARY_PATH` injection | Automatic `DYLD_FALLBACK_LIBRARY_PATH` injection |
| **Boot Persistence & Keep-Awake** | Scheduled Task (`AtLogOn` + 1m watchdog + `restart-now.flag`) + `SetThreadExecutionState` | `systemd --user` (`Restart=always` + `loginctl enable-linger`) + `systemd-inhibit` | `launchd` `LaunchAgent` (`RunAtLoad` + `KeepAlive`) + `caffeinate` |

---

## Step 6 (Optional): Compact `<2B` Model-Assisted Diagnostics & `rsLoRA` (`0 MB` Idle VRAM)

Core routing, thermal shielding, and standard OOB recovery work 100% deterministically in pure Rust with **no LLM required**. If you opt in to Model-Assisted Diagnostics for multi-signal dropout triage, it uses a compact **`1.7B` (`1.70 GiB` `Q8_0`)** specialist model that stays at **`0 MB` VRAM when idle** (waking on demand during a fault and unloading automatically after 3 minutes idle), and you are never locked into a single model:

```bash
# Option A: 1-command download of the prebuilt 1.7B Q8_0 GGUF + open-source rsLoRA adapter
rustmesh-node fixer-setup --download --include-lora

# Option B: Point diagnostics at ANY small model you already run (GGUF, Ollama, LM Studio, or OpenAI ID)
rustmesh-node fixer-setup --use-model qwen2.5-1.5b-instruct

# Option C: Export the 16-class debiased training corpus + Apache-2.0 rsLoRA recipe to train your own
rustmesh-node fixer-setup --export-training-kit ./fixer-lora-kit
```

---

## Security Defaults

- **Loopback-only gateway:** The HTTP/OpenAI gateway binds to `127.0.0.1:11435` by default.
- **Zero exposed raw RPC ports:** Backend `rpc-server` workers bind strictly to `127.0.0.1:50052` and are tunnelled exclusively inside Mutual-Ed25519 QUIC TLS 1.3 connections.
- **Co-tenant GPU safety:** When you run local ML training or heavy GPU workloads on your Hub, **Fleet Health Monitor** detects the external VRAM/thermal pressure automatically and yields RustMesh traffic to cool remote peers.

---

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| Peer cannot reach Hub over LAN | Allow inbound **UDP port 11436** on the Hub's Private/Tailscale firewall profile. |
| Ticket rejected (`expired` or `signature`) | Mint a fresh ticket from **Add nodes** or `GET /v1/rustmesh/mesh/ticket`. |
| Windows 8 GB laptop spills into slow system RAM | Use `--max-vram-pct 78` (applied automatically by RustMesh's mobile profile). |
| Pascal GPU (`GTX 1080` / `1080 Ti`) fails on CUDA 13 | Install a **CUDA 12.0-12.4** or **Vulkan** build of `llama-server` / `rpc-server`. |
| Intel Arc decode is 30-50% slower than expected | Enable **Above 4G Decoding** and **Resizable BAR** in your motherboard BIOS. |

For a complete guide to loading main inference models (via native Studio's **`Run a model`** `1. Where to Run` target guard, `Smart Fit Execution Plan`, pooled `RAM + Multi-GPU VRAM` MoE housing, or P2P sync) and configuring optional `<2B` Model-Assisted Diagnostics, see **[Model & Diagnostics Setup Guide](MODEL_AND_FIXER_SETUP.md)**.
