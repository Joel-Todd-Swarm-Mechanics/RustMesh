# RustMesh Studio User Manual (`v2.7.0`)

RustMesh Studio is the native Rust application for Windows, Linux and macOS, rendered with `eframe`/`egui`. Use it to manage models, placement, hardware, devices and recovery. The Rust daemon provides the shared API and WebSocket telemetry. The tray opens Studio, and headless clients can use the API directly.

- **Quick links:** [Back to Main README](../README.md) · [60-Second Model & Diagnostics Setup](MODEL_AND_FIXER_SETUP.md) · [Quickstart & USB Kit](QUICKSTART.md) · [Hardware Tuning Guide](HARDWARE_TUNING_GUIDE.md)

---

## 1. Start Here: The 30-Second Cheat Sheet ("What Do I Click?")

If you only want to get a job done right now, find your goal below:

| What You Want To Do | Where To Go | Exact Buttons To Click |
| :--- | :--- | :--- |
| **Load a model on this PC, a single remote PC, or split across wired PCs** | **Models & hardware > Run a model** (`Ctrl+3`) | 1. Under **`Where to run`**, choose **`This hub`** (default), **`One remote node`** (isolated remote staging), or **`Split across nodes`** (`Hub + <15ms Wired Peers`).<br>2. Pick a model from the real-time model selector (or **`Browse...`**) and inspect the automatic **`Smart Fit Execution Plan`** (execution target, engine, KV precision, segmented memory bar with OS-aware safe ceiling tick, `Why:` rationale, and collapsible **`Compare All Modes`** table).<br>3. Click the target-named primary button: **`Load on this hub`**, **`Load on Remote Node (<Peer>)`** (with inline **`Stop Remote`**), or **`Launch Cooperative Mesh Split`**. |
| **Run a large `35B to 284B` MoE on ONE PC using `GPU + System RAM` (0 SSD wear)** | **Models & hardware > Run a model** (`Ctrl+3`) (`Advanced Engine & Memory Tuning...` -> `FreeToken q* (:1919)`) or **`Elastic RAM + GPU MoE Co-Execution`** | 1. Pick your MoE `.gguf` (or `.ftw`).<br>2. *(Optional)* Click **`Plan RAM + GPU MoE (FreeToken q*)`** to preview estimated `tok/s` without loading.<br>3. Click **`Attach / Serve FreeToken (:1919)`** (or select `FreeToken q* (:1919)` in the advanced drawer) to launch (`24.3 tok/s` peak / `23.8 tok/s` sustained average with 8 P-core co-execution measured on `80.8 GiB` `284B` DeepSeek-V4-Flash). |
| **Combine ALL connected PCs' GPUs + Hub RAM for maximum `tok/s` on `70B to 122B+` MoEs** | **Models & hardware** (`Ctrl+3`) > bottom card (**Elastic RAM + GPU MoE Co-Execution**) | 1. Make sure your wired peer PCs (`< 15 ms` RTT) are online in **Overview**.<br>2. Click **`Browse Model...`** and pick your MoE `.gguf`.<br>3. Click **`Serve Pooled Cluster VRAM + Hub RAM`**. RustMesh fills every connected GPU over encrypted QUIC RPC first and keeps remaining tail expert layers in Hub DDR5 RAM (`51.2 tok/s` on `122B`). |
| **Run a large `200 GB to 1.5 TB+` MoE bigger than VRAM + RAM combined (NVMe SSD streaming)** | **Models & hardware** (`Ctrl+3`) -> **`Advanced Engine & Memory Tuning...`** (`Magnitude 3-Tier NVMe (:10100)`) or bottom card (**`Elastic RAM + GPU MoE Co-Execution`**) | 1. Select the model folder or `.gguf` via **`Browse Model...`**.<br>2. *(Optional)* Click **`Plan 3-Tier NVMe MoE (Magnitude)`** to check fit.<br>3. Click **`Attach / Serve Magnitude (:10100)`** to stream cold experts read-only from NVMe SSD (`0` flash writes). |
| **Add another Windows, Linux, or macOS computer to your GPU pool** | **Add nodes > Connect a device** (`Ctrl+2`) | Choose **`1. Remote Push (SSH / WinRM)`** (zero typing on the other PC), **`2. Short Pair Code / Command`** (5-minute 6-digit code), or **`3. Portable USB Drive`** (`noexec`-safe FAT32/exFAT across Windows, Linux, and macOS). |
| **Play a game or run local ML training without RustMesh using your main GPU** | **Fleet health** (`Ctrl+4`) -> top bar or `rustmesh-tray` | Click **`Manual Override: Yield Hub GPU`** (or run `rustmesh-tray --toggle-yield` on Windows/Linux/macOS, or right-click the Windows tray icon -> **Yield Local GPU**). RustMesh immediately routes 100% of requests to your other connected PCs until you click **`Resume Hub GPU`**. |
| **Upgrade `llama.cpp` across all PCs when Studio says `UPGRADE AVAILABLE`** | **Models & hardware > Engines** (`Ctrl+3`) | Click **`Stage Latest (Safe While Busy)`** to download, SHA-256 verify, and GPU smoke-test in staging (`STAGED & VERIFIED: b<N>` badge appears), then click **`Activate Staged b<N> + Sync Peers`** when idle for an instant `<1s` atomic swap across Hub and peers. |

---

## 2. Window Layout, Top Status Bar & Keyboard Shortcuts

RustMesh Studio has five navigation groups, a live status bar and a workspace for the selected page. Live system data arrives through `/v1/rustmesh/ws?scope=studio`. Connection and sample freshness indicators show when data is delayed or unavailable.

| Navigation group | Pages |
| :--- | :--- |
| **Overview** | Network, Workloads, Trends & insights |
| **Add nodes** | Enrolled nodes, Connect a device |
| **Models & hardware** | Run a model, Library, Devices, Benchmarks, Engines |
| **Fleet health** | Status, Diagnostics, Recovery & limits |
| **Settings & audit** | Local hub, Engine tuning, Runtime, MCP & agents, Security, Activity log |

### Top Status Bar Badges, Freshness Pill & Post-Condition Banners

- **`v2.7.0`**: Running RustMesh release version.
- **`HUB ONLINE` (green) / `HUB OFFLINE` (amber)**: Shows whether the local `rustmesh-daemon` gateway on `http://127.0.0.1:11435` is running. If offline, go to **Settings & audit > Local hub** (`Ctrl+5`) and click **`Launch Local Hub`**.
- **`AUTOPILOT: HYBRID POOL` / `LOCAL HUB ONLY` / `HUB YIELDED`**:
  - `HYBRID POOL`: Your Hub and at least one remote QUIC compute node are pooling GPUs together.
  - `LOCAL HUB ONLY`: Running locally on this machine (`0` remote peers connected).
  - `HUB YIELDED`: Your main Hub GPU is shielded for local work/gaming while remote peers handle inference.
- **`IDLE` / `WORKING · N ACTIVE`**: Live request activity indicator. Prompts and model responses are never logged or displayed here.
- **3-State Live WebSocket Freshness Pill (`Live` / `Delayed` / `Stale`) + Provenance & `age_seconds`**:
  - **`Live` (emerald)**: Active real-time `/v1/rustmesh/ws` push stream with fresh per-node and per-GPU telemetry (`age_seconds` within live heartbeat cadence).
  - **`Delayed` (amber)**: WebSocket push or remote node sample is aging; surfaces exact `age_seconds` and probe provenance (`nvml`, `rocm-smi`/`amd-smi`, `xpu-smi`/DRM/CIM, `metal-sysctl`) so transient jitter is never hidden.
  - **`Stale` (red)**: Push stream disconnected or sample expired; flags stale age immediately while reconnecting automatically in the background.
- **3-State Post-Condition Verified Outcome Banners (`VERIFIED` / `DISPATCHED · VERIFYING` / `FAILED`)**:
  - Every action immediately renders an in-flight **`WORKING: <Action> (<elapsed>s)...`** spinner, then verifies real cluster state rather than trusting HTTP `200` dispatch alone:
  - **`DISPATCHED · VERIFYING` (amber/cyan)**: Command accepted by the Hub while Studio confirms the live post-condition (for example, worker actually healthy and serving on `127.0.0.1`, remote node stopped, or policy enforced).
  - **`VERIFIED` (emerald)**: End-to-end post-condition confirmed live in cluster telemetry, with plain-English completion details and a **`Dismiss`** button (never clobbered by background WebSocket updates).
  - **`FAILED` (red)**: Precondition refusal or post-condition verification failure with the exact root cause and next step.

### Global Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| **`Ctrl+1`** (`Cmd+1` on macOS) | Open **Overview** |
| **`Ctrl+2`** (`Cmd+2` on macOS) | Open **Add nodes** |
| **`Ctrl+3`** (`Cmd+3` on macOS) | Open **Models & hardware** |
| **`Ctrl+4`** (`Cmd+4` on macOS) | Open **Fleet health** |
| **`Ctrl+5`** (`Cmd+5` on macOS) | Open **Settings & audit** |
| **`F1`** / **`Esc`** | Open or close the in-app Keyboard Shortcuts & Accessibility window |

### Cross-OS System Tray & CLI Supervisor (`rustmesh-tray`, `~665 KB`)

`rustmesh-tray` (`~665 KB`, `< 3 MB` RAM) ships natively across **Windows (`x86_64`/`aarch64`)**, **Linux (`x86_64`/`aarch64`)**, and **macOS (`arm64`/`x86_64`)**:
- **Windows Desktop Tray & Supervisor**: Native clock-area tray icon showing live pooled VRAM and peer count on hover, right-click actions (**Open RustMesh Studio**, **Yield Local GPU**, **Run Fleet Health Patrol**), plus `--launch-hidden` and `--supervise-hidden` (`/livez` hang watchdog and `restart-now.flag` OOB restart trigger).
- **Cross-OS Terminal & Hotkey Operator Flags (Windows, Linux, macOS)**:
  - `rustmesh-tray --status`: Print a one-shot Hub, GPU, freshness (`age_seconds`), and peer health summary.
  - `rustmesh-tray --watch`: Stream live WebSocket cluster status continuously in a compact terminal view.
  - `rustmesh-tray --toggle-yield`: Toggle **Yield Hub GPU** / **Resume Hub GPU** in one command (ideal for Linux/macOS window-manager keybindings or gaming pre-launch scripts).
  - `rustmesh-tray --patrol`: Trigger an immediate Fleet Health Monitor patrol pass.
  - `rustmesh-tray --open-studio`: Launch the native `rustmesh-studio` application. If the executable cannot be found, install it alongside the RustMesh tools or add it to the user executable search path.

---

## 3. Overview (`Ctrl+1`)

![Overview view with live 3-GPU network map and decode speed](assets/studio-overview.png)

This is your live home dashboard showing total pooled GPU memory, network link health, and active workloads.

### Top 4 KPI Tiles

1. **Pooled Usable VRAM**: Total safe GPU memory combined across your Hub and all healthy connected peers, enforcing OS-native safe ceilings (**`Windows WDDM-Safe 85%/78%`** with `1,280 MiB` display reserve on `>= 28 GB` cards, **`Linux DRM-Safe 92%`**, and **`macOS Metal Wired UMA`** respecting `sysctl iogpu.wired_limit_mb`) so your desktop never stutters or triggers pagefile thrashing.
2. **Online Compute Nodes**: Count of healthy machines currently linked over Mutual-Ed25519 QUIC TLS 1.3.
3. **Gateway Endpoint**: Your local OpenAI-compatible & native orchestration base URL (`http://127.0.0.1:11435/v1`). Point Cursor, Codex CLI, OpenCode, MCP agents, or Python/JS SDKs here.
4. **Sticky KV Cache Hits**: Percentage of multi-turn agent requests routed back to the exact node already holding their warm prompt prefix, plus total prompt tokens saved from re-computation.

### Interactive Encrypted QUIC Topology Map

- **Center Node (`Primary Hub`) & Orbiting Compute Nodes**: Lines connecting nodes are color-coded by transport:
  - **Cyan**: Direct Ethernet / Local LAN (`< 1 ms` typical RTT).
  - **Violet**: Tailscale WireGuard remote mesh (cross-subnet or remote workstation).
  - **Amber / Red**: Elevated packet loss, thermal cooldown, or degraded tunnel.
- **Click any node on the map** to inspect its per-GPU (`GPU 0..N`) accelerator models, usable/total VRAM, temperature, wattage, PCIe link state, telemetry provenance + `age_seconds`, and round-trip latency (`RTT ms`) in the detail strip below the canvas.

### Hardware & Link Advisory Banners

If RustMesh detects an actionable hardware bottleneck (for example, a peer connected over high-latency Wi-Fi instead of Ethernet, or a GPU choked down to a `<= x4` riser slot), an advisory banner appears at the top with a plain-English fix and a **`Dismiss`** button.
- *Note on PCIe labels:* Seeing `Gen4 x8 (idle P8 Gen1, max Gen4 x16)` on a desktop motherboard is completely normal when a primary NVMe SSD shares CPU lanes (`x8/x8` bifurcation) and NVIDIA drops an idle GPU to `Gen1` (`P8` power-saving state) between prompts. RustMesh automatically distinguishes normal M.2 bifurcation and idle power-saving from genuine mid-load link degradation.

### Live Activity & Pool Workloads + Telemetry Sparklines

- **Live Activity & Pool Workloads**: Shows active GPU leases, currently loaded ("warm") models in VRAM, external co-tenant VRAM usage (such as games or training jobs), and recent request latencies and `tok/s` without ever recording your prompt text.
- **Bottom Sparklines**: Rolling 60-sample charts of **Pooled Healthy VRAM (GB)**, **Primary Hub GPU Power (W)**, and **Best Peer QUIC RTT (ms)**.

---

## 4. Add nodes (`Ctrl+2`)

![Live 2-machine cooperative QUIC split topology](assets/studio-pooled-split.png)

Use this tab to add more PCs, laptops, or servers to your pool and manage connected machines in one click.

### Card 1: Fleet Endpoint Controls

Fleet-wide buttons that act across every enrolled machine at once:

- **`Update All Nodes (Signed OTA)`**: Pushes your Hub's latest Ed25519-signed, BLAKE3-verified `rustmesh-node` binary to all online endpoints over encrypted QUIC and restarts them cleanly.
- **`Align Fleet Engines`**: Ensures every peer runs the exact same `llama.cpp` / `ggml-rpc-server` build as the Hub (preventing distributed `--rpc` protocol mismatches).
- **`Sync Portable USB Drive`**: Updates a plugged-in RustMesh USB flash drive with a fresh signed join ticket, current node binaries, and public OOB recovery key.
- **`Refresh All Specs`**: Re-probes GPU VRAM, CPU, RAM, and free SSD cache space across all nodes.
- **`Run Fleet Health Patrol`**: Triggers an immediate Fleet Health Monitor check and attempts automatic recovery on any offline peer.

### Card 2: Managed Endpoints (Per-Machine Controls)

Each enrolled computer gets its own live control row:

- **`OTA Update`**: Pushes a signed `rustmesh-node` binary update to just that machine.
- **`Restart RPC`**: Cleanly restarts that node's loopback `127.0.0.1` `ggml-rpc-server` if a tensor worker ever hangs.
- **`Load Model...`**: Opens the GUI Model Browser so you can pick a GGUF model and serve it directly on that remote machine's GPU.
- **`Flush VRAM`**: Unloads any idle locally served model on that peer to free 100% of its VRAM for pooled multi-GPU splits.
- **`Power & NIC Check`**: Verifies that AC sleep, NIC power-saving (EEE), and PCIe link states are hardened for uninterrupted serving.
- **`Clean Cache`**: Deletes old unused model shards on that peer while keeping the 2 most recent models.
- **`Refresh Specs`**: Re-scans that machine's hardware inventory.
- **`OOB Setup`**: Pre-fills that machine's IP, OS, and MAC address in the Out-of-Band SSH/WinRM/Wake-on-LAN recovery editor on the **Fleet health** tab.
- **If an endpoint goes `OFFLINE`**: The row highlights in amber with **`Auto-Heal Now`** (immediately triggers SSH/WinRM/WOL recovery) and **`Forget Node`** (removes a retired machine from tracking).

### Card 3: 1-Click Endpoint Deployment (3 Ways to Add a Machine)

First set your preferences at the bottom of the card:
- **`Target OS`**: `Windows`, `Linux`, or `macOS`.
- **`VRAM Cap` slider (`30% to 95%`)**: Maximum share of that machine's GPU memory RustMesh is allowed to use.
- **`Capabilities`**:
  - `Pool GPU VRAM (RPC)`: Allows multi-machine layer/tensor splitting across this GPU.
  - `Serve Local Compute`: Allows routing complete standalone requests directly to a model loaded on this GPU.
  - `Boot Auto-Start & Watchdog`: Registers an OS service/task (`Task Scheduler`, `systemd --user`, or `launchd`) so the node reconnects automatically after reboots.

Then pick one of the **3 onboarding modes** at the top of the card:

1. **`1. Remote Push (SSH / WinRM)` (Zero typing on the other PC)**: Enter the target machine's `Host / IP` and `Username` (plus an optional SSH key or DPAPI WinRM credential file), then click **`Deploy & Join in 1 Click`**. The Hub remotely downloads and SHA-256 verifies `rustmesh-node` if missing, applies power/NIC hardening, pushes a fresh signed ticket, installs boot auto-start, and saves an OOB recovery profile automatically.
2. **`2. Short Pair Code / Command`**:
   - Choose `Local Network / Direct Ethernet` or `Tailscale Remote Mesh`.
   - Click **`Generate 5-Min Pair Code`** to mint an ephemeral 6-digit code (`PAIR CODE: 123456`) and click **`Copy Short Pair Command`** (`rustmesh-node join --code 123-456 --hub <ip:11436> --pin <16-hex>`), which redeems the signed ticket directly over cert-pinned TLS 1.3 QUIC in 1 line, **or** click **`Copy 1-Click Join Command`** to copy the full signed `rustmesh-node join rustmesh1:...` command (honoring your `VRAM Cap`, `RPC`, `Local Compute`, and `--install-autostart` checkboxes).
3. **`3. Portable USB Drive` (`noexec`-Safe FAT32/exFAT 3-OS Onboarding)**: Plug in a FAT32 or exFAT USB stick, optionally pick its folder via **`Browse Folder...`**, and click **`Write Portable USB Kit`**. Move the USB stick to any Windows, Linux, or macOS computer and run the included launcher (`Join-RustMesh.cmd` / `SETUP-ALL-ONE-CLICK.cmd` on Windows, or `bash join-rustmesh.sh --install-autostart` on Linux and macOS -- fully safe on `noexec`-mounted removable media because binaries are staged into user-local `%LOCALAPPDATA%\RustMesh\bin`, `~/.local/share/rustmesh/bin`, or `~/Library/Application Support/RustMesh/node` with `0755` permissions before execution).

---

## 5. Models & hardware (`Ctrl+3`)

![Live 74B FreeToken single-GPU MoE execution](assets/studio-freetoken-74b.png)

This tab manages loading local models, updating inference engines, syncing weights across PCs, benchmarking throughput, and configuring advanced `RAM + GPU` (`FreeToken q*`) or `NVMe + RAM + GPU` (`Magnitude`) MoE serving.

---

### Card 1: `Run a model` (Target Guard, `Smart Fit Execution Plan` & Progressive Tuning)

Open **Models & hardware > Run a model** to select the model, execution target and memory settings before starting a worker.

1. **`Where to run` (Explicit 3-Mode Target Machine Guard):**
   - **`This hub`** *(Default)*: Targets your local Hub machine (`127.0.0.1`). Loading never spills onto another computer unless you explicitly choose a remote or split mode.
   - **`One remote node`**: Targets one specific online QUIC peer (`<Peer>`). Uses **isolated remote model staging** (browsing or selecting a model on `<Peer>` never overwrites or clobbers your Hub model selection) and provides inline **`Stop Remote`** controls directly on the card whenever that peer is serving.
   - **`Split across nodes`**: Pools GPU VRAM across your Hub and low-latency wired QUIC peers (`< 15 ms` RTT; automatically excluding high-RTT Wi-Fi or WAN VPN nodes from per-token RPC layer splits).
2. **Pick a model in real time without typing paths:**
   - Choose from the live model dropdown (automatically synced to watched folders on disk within 2 seconds, showing only models actually discovered on disk), **or**
   - Click **`Browse...`** to open Studio's built-in cross-OS Folder & Model Browser (which watches the open folder live on disk), **or**
   - Click **`OS File Dialog...`** to use native Windows Explorer, macOS Finder, or Linux file chooser, **or**
   - **Drag and drop** any `.gguf`, `.ftw`, `.safetensors`, or `.strata` file directly onto the Studio window.
3. **Choose `Context`**: Pick `4K` up to `1M` (`1,048,576`) tokens (`8K` or `16K` is ideal for fast everyday coding and chat; contexts above VRAM headroom automatically use Host-RAM KV spill or `FreeToken q*`).
4. **Inspect the `Smart Fit Execution Plan` (Pre-Launch Explainability Card):**
   - Before loading a single byte into GPU memory, Studio displays an interactive pre-launch plan:
     - **`WHERE` / `ENGINE` / `KV` Pills**: Instant summary pills showing exact execution host(s), chosen runtime (`llama.cpp`, `ggml-rpc`, `FreeToken q*`, or `Magnitude`), and selected KV precision (`q8_0`, `q4_0`, `fp8`, `f16`).
     - **Segmented `VRAM Weights + KV Cache + Host RAM + NVMe` Bar with OS-Aware Safe Ceiling Tick**: Shows exact memory footprint per tier relative to your host's safe OS ceiling tick (`Windows WDDM-Safe 85%/78%`, `Linux DRM-Safe 92%`, or `macOS Metal Wired UMA` respecting `sysctl iogpu.wired_limit_mb`).
     - **Plain-English `Why:` Rationale**: Explains why Smart Fit selected this mode and KV quantization (for example, auto-adapting `q8_0 -> q4_0` at `>= 78%` VRAM ratio so a tight model fits with zero WDDM spill, or engaging 8 P-core `q*` RAM + GPU co-execution).
     - **Collapsible `Compare All Modes` Table**: Expand to compare all candidate execution modes side by side (local single-GPU, single remote peer, cooperative mesh split, `FreeToken q*`, and `Magnitude 3-Tier NVMe`), including memory fit, latency trade-offs, and exact reasons any infeasible mode was ruled out.
5. **Optional `Advanced Engine & Memory Tuning...` Progressive Drawer:**
   - Collapsed by default for a clutter-free workflow; expand whenever you want manual overrides:
     - **KV Quantization Overrides**: `Auto (q8_0 -> q4_0 >=78%)` (default), `Q8_0`, `Q4_0`, `FP8`, or `F16`.
     - **`FreeToken / q* Draft Sidecar (MTP / DFlash2)`**: Attach a compatible speculative draft `.gguf` (`MTP`, `DFlash2`, or `DSpark`) to boost decode speed by `25-50%`.
     - **Direct Engine Overrides**: Launch or attach **`FreeToken q* (:1919)`** (2-tier `GPU VRAM + Host RAM`) or **`Magnitude 3-Tier NVMe (:10100)`** (3-tier `VRAM + Host RAM + Read-Only Direct-IO NVMe`).
6. **Click the Target-Named Primary CTA:**
   - The primary button always names the exact machine(s) that will execute the model:
     - **`Load on this hub`**
     - **`Load on Remote Node (<Peer>)`** (paired with inline **`Stop Remote`**)
     - **`Launch Cooperative Mesh Split`**
   - The worker spawns on loopback `127.0.0.1` inside an OS zero-orphan process group (Windows `JobObject`, Linux `setpgid` + `PR_SET_PDEATHSIG`, macOS `setpgid` + `killpg`) with automatic `PATH` / `LD_LIBRARY_PATH` / `DYLD_FALLBACK_LIBRARY_PATH` shared-library resolution. The status banner advances from **`DISPATCHED · VERIFYING`** to **`VERIFIED`** once `/v1/rustmesh/compute-state` confirms the worker is healthy, appearing under **`ACTIVE SUPERVISED WORKERS`** with a green **`SERVING`** badge, live `tok/s` meter, and 1-click **`Unload / Stop`** (or **`Stop Remote`**).

#### Using the Built-In Cross-OS Folder & Model Browser Modal


Whenever you click any **`Browse...`** button in Studio, this modal opens:
- **`Locations` bar (top)**: 1-click shortcuts to all detected Windows drive volumes or Linux/macOS mounts, your Hub Shard Cache, LM Studio / Ollama / Hugging Face model folders, and your 6 most recently visited folders.
- **Multi-shard GGUF grouping**: Split models like `Model-00001-of-00003.gguf` are automatically grouped into a single clean **`SHARD 1/3 (3 PARTS)`** row displaying the combined byte size so you never click the wrong shard.
- **Bottom buttons**: Click **`Select`** to fill the path box, or **`Select & Load Now`** to both select and start serving the model in a single click.

---

### Card 2: Inference Engine Runtime & Atomic Upgrades

RustMesh supervises `llama-server` and `ggml-rpc-server` out of process and keeps your Hub and remote peers on matching builds.

- **Status Badges**:
  - `Hub: b13633 (cuda12)`: Your active `llama.cpp` build number and GPU backend on the Hub.
  - `UP TO DATE` (green) or `UPGRADE AVAILABLE` (amber) + `Latest: b13633`: Shows whether a newer verified upstream build is available.
  - `STAGED & VERIFIED: b<N>` (green): Confirms that `Stage Latest` has already downloaded, SHA-256 verified, extracted, and GPU smoke-tested build `b<N>` on disk and is ready for `<1s` activation.
  - `RPC SKEW: <node>` (amber): Warns if a remote peer is on an older build than the Hub.
  - `GPU Busy (Stage Only Safe)`: Appears while a model is actively serving so you do not interrupt a running generation.
- **Buttons**:
  - **`Check Engine Updates`**: Queries the latest upstream release manifest and compares it against your Hub, local staging cache, and connected peers.
  - **`Stage Latest (Safe While Busy)`**: Downloads, SHA-256 verifies, and smoke-tests the new engine in `.engine-upgrade-staging` across Hub and connected QUIC peers **without stopping or touching any currently running models**, lighting up `STAGED & VERIFIED: b<N>`.
  - **`Activate Staged b<N> + Sync Peers`** (or **`Upgrade Hub + Sync Peers`**): Atomically swaps the verified staged engine live on the Hub in `<1s` (with automatic `--list-devices` GPU visibility smoke test and instant rollback on CUDA driver mismatch) and activates the matching build across all connected QUIC peers.

---

### Card 3: Cluster Model Inventory & QUIC Peer Sync

Manage watched folders, delete unwanted models from your Hub or remote peers, and replicate GGUF weights peer-to-peer over encrypted QUIC without setting up SMB shares, NFS, or SCP scripts.

- **`<N> Primary Models` & `+<M> Sidecars` Badges**: Shows the exact count of primary chat/coding models separately from auxiliary `mmproj`, `mtp`, or `dflash` sidecar files.
- **`Auto-Sync VRAM-Fit Models (<= 10 GB) When Idle`**: When checked, compact models that fit inside a peer's standalone VRAM automatically sync in the background while the cluster is idle.
- **`Add Model Folder...` & `Watched Folders` (`x` Unwatch)**:
  - Click **`Add Model Folder...`** to watch any local or NAS folder on any drive in real time without copying files.
  - Every active folder appears in the **`Watched Folders:`** row with a 1-click **`x`** button to stop watching that folder immediately (persisted in `excluded_model_dirs.json` across restarts without deleting files on disk).
- **`Prune Peer Caches`**: One click deletes orphaned cached `.gguf` shards on remote peers that are no longer present in your Hub's watched folders.
- **Per-Model Row Controls**:
  - **Source Folder Badge (`[folder/name]`)**: Shows which watched folder holds each model (hover for full path).
  - **`Select` / `Load`**: Populates the model in **`Load & Serve Model`** (respecting your active `1. Where to Run` target) and **Elastic MoE**, or launches it immediately.
  - **`Sync -> <PeerName>`** / **`<PeerName>: SYNCED` + `x`**: Streams the GGUF peer-to-peer with `BLAKE3` verification, or click the **`x`** next to `SYNCED` to clear that cached model from that peer while keeping your Hub copy intact.
  - **`Delete...` -> `Confirm Hub Delete` / `Delete Hub + Peers` / `Cancel`**: Safe 2-click deletion that permanently deletes single or multi-shard `.gguf` models from your Hub watched folder (and optionally clears all peer caches at the same time), while blocking deletion if an active worker is currently serving that file.

---

### Card 4: Individual Per-GPU Multi-Card Hardware Specs (`GPU 0..N`) & Card 5: Trustworthy Live Benchmarker

- **Individual Per-GPU Multi-Card Monitoring (`GPU 0..N`)**: Multi-GPU workstations and servers display dedicated per-card telemetry rows (`GPU 0`, `GPU 1`, ..., `GPU N`) via `sample_all_local_gpus()` rather than collapsing only the primary card:
  - **Cross-Vendor Coverage**: NVIDIA in-process NVML (`< 50 us`), AMD (`rocm-smi` / `amd-smi` / Linux DRM / Windows CIM), Intel Xe & Arc (`xpu-smi` / Linux DRM / Windows CIM, `3x Arc Pro B65/B70` ready + Xe-LP UMA Vulkan), and Apple Silicon Metal UMA (`sysctl iogpu.wired_limit_mb` wired-limit aware).
  - **Per-Card & Host Telemetry**: Displays each card's usable/total VRAM, OS-native safe ceiling (`Windows WDDM-Safe 85%/78%`, `Linux DRM-Safe 92%`, `macOS Metal Wired UMA`), bandwidth (`GB/s`), FP16 TFLOPS, PCIe generation/width, temperature, active wattage, provenance + `age_seconds`, CPU P-core/logical topology, total RAM, safe Elastic MoE RAM budget, and auto-applied tuning profile.
- **Trustworthy Live Throughput & Power Benchmarker**: Once at least one model is `SERVING`, click **`Run Live Cluster Benchmark`**. Unlike naive single-shot timers that conflate cold startup, prefill, and idle post-run power:
  1. **4-Token Untracked Warmup Pass**: Runs an untracked 4-token warmup request first so shader/CUDA-graph compilation, mmap page faults, and QUIC stream warmup never pollute measured numbers.
  2. **SSE `TTFT (ms)` vs Pure Decode `TG (tok/s)` Split**: Streams live Server-Sent Events (`stream: true`) to separate **Time To First Token (`TTFT ms`)** and **Prompt Prefill (`PP tok/s`)** cleanly from post-first-token **Pure Token Generation (`TG tok/s`)**.
  3. **Active Mid-Decode GPU Wattage (`tok/J`) & Provenance**: Captures board power (`W`) mid-decode while tokens are actively streaming (never after the GPU drops back to idle P-states) to calculate true **`tok/J`** energy efficiency, stamped with sensor provenance and `age_seconds`.

---

### Card 6 (Deep Dive): Elastic RAM + GPU MoE Co-Execution (`FreeToken q*` & `Magnitude` 3-Tier)

This violet power-user card lets you preview memory splits and run massive Mixture-of-Experts (MoE) models that are **far too big for your GPU's VRAM**.

#### Why Are Both `FreeToken q*` and `Magnitude` in This Card?

They solve **two different model sizes**:

| Engine in This Card | Memory Tiers Used | Best Model Size | Plain-English Summary |
| :--- | :--- | :--- | :--- |
| **`FreeToken q*`** *(Experimental)* | **2 Tiers:** `GPU VRAM + System RAM` *(0 SSD reads)* | **`35B to 284B` MoEs** *(model fits inside your PC's RAM)* | Keeps attention, KV cache, and hot experts in fast GPU VRAM while your CPU P-cores compute cold experts directly in DDR5 RAM at the exact same time (`CPU + PCIe + GPU` parallel co-execution; `24.3 tok/s` peak / `23.8 tok/s` sustained average with 8 P-core co-execution measured on `80.8 GiB` `284B`). Works natively across Windows, Linux, and macOS with zero WSL2 required. |
| **`Pooled Cluster VRAM + Hub RAM`** | **Multi-PC Tiers:** `All Connected GPUs + Hub System RAM` | **`70B to 284B+` MoEs** *(2+ PCs + high-RAM Hub)* | Links all your connected PCs' GPUs over encrypted QUIC RPC first (with automatic `RPC0`-first heterogeneous VRAM weighting), then places only the leftover tail MoE expert layers in your Hub's DDR5 RAM (`51.2 tok/s` measured on a `122B` MoE across `RTX 4090 + RTX 3090 + 192 GB RAM`). |
| **`Magnitude 3-Tier`** | **3 Tiers:** `GPU VRAM + System RAM + NVMe SSD` | **`200 GB to 1.5 TB+` MoEs** *(or `80+ GB` MoEs on `24-48 GB` RAM PCs)* | Automatically indexes your selected `.gguf` folder and streams ultra-sparse cold experts (`763B DeepSeek-V4.1-Flash`, `2.78T K3.1-Cyber`) directly from NVMe SSD using read-only Direct-IO (`0` SSD writes; first cold run performs one-time per-GPU kernel autotuning, warm thereafter). |

#### Every Badge, Input, and Button Explained

**Top Status Badges:**
- **`FREETOKEN: EXPERIMENTAL`**: Marks `FreeToken q*` as an opt-in launch feature while community telemetry graduates across OSes.
- **`NATIVE CROSS-OS q* READY` (green)** / **`NATIVE CLI READY`** / **`WSL2 BRIDGE READY`**: Confirms `FreeToken q*` is ready to run right now on your OS (using RustMesh's built-in zero-WSL2 native `llama-server` `q*` kernel, native `ft`, or WSL2 CUDA bridge).
- **`MAGNITUDE: 3-TIER NVME`**: Confirms the 3-tier `VRAM + RAM + NVMe` planner and loopback supervisor are active.
- **`Configure Experimental Settings`**: Jumps straight to **Settings & audit** (`Ctrl+5`) if you want to tweak the VRAM ratio, OS RAM safety cushion, or KV cache quantization. (Defaults are already pre-tuned; you rarely need to touch them.)

**Middle Input Row:**
- **`Target Model / GGUF` (`Browse Model...` / `OS Dialog...` / text box)**:
  - Click **`Browse Model...`** (or **`OS Dialog...`**) to pick the `.gguf` or `.ftw` MoE model you want to plan or run.
  - If you leave the text box blank, clicking a **`Plan ...`** button automatically picks the largest MoE model detected on your Hub.
- **`Draft Sidecar...`** *(optional)*: Click to select a small matching draft `.gguf` (`MTP`, `DFlash2`, or `DSpark`) for speculative decoding speedups. Leave empty if you only downloaded the main model.
- **`Magnitude Port` (`10100` default)**: Local loopback port (`127.0.0.1:10100`) used when attaching or supervising `magnitude serve`. Leave at `10100` unless another local app uses that port.

**Bottom Action Buttons (`Plan` = Safe Preview Only; `Serve` = Actually Launch Model):**

| Button Name | Does It Load Weights? | What It Actually Does When Clicked |
| :--- | :---: | :--- |
| **`Plan RAM + GPU MoE (FreeToken q*)`** | **No** *(instant dry-run preview)* | Calculates the optimal `q*` split between your GPU VRAM and system RAM from live hardware telemetry, then displays estimated `tok/s`, combined `GB/s` bandwidth, and a visual **VRAM / Host RAM / NVMe** split bar at the bottom of the card. |
| **`Attach / Serve FreeToken (:1919)`** | **Yes** *(single PC: `1 GPU + RAM`)* | Launches (or attaches to) your selected MoE model on this Hub PC using **GPU VRAM + System RAM** on loopback port `:1919` and registers it behind `http://127.0.0.1:11435/v1`. |
| **`Serve Pooled Cluster VRAM + Hub RAM`** | **Yes** *(multi-PC: `All GPUs + Hub RAM`)* | **Fastest multi-machine mode for big MoEs:** Pools VRAM across your Hub GPU + all online QUIC peer GPUs (`ggml-rpc`), and places only the remaining tail MoE experts in your Hub's DDR5 RAM with zero network ping-pong. |
| **`Stop FreeToken`** | Unloads worker | Cleanly stops any active `FreeToken` / `q*` worker and immediately frees 100% of its GPU VRAM and system RAM. |
| **`Plan 3-Tier NVMe MoE (Magnitude)`** | **No** *(instant dry-run preview)* | Calculates how a massive `200 GB to 1.5 TB+` MoE splits across **Pooled VRAM + Hub RAM + Read-Only NVMe SSD**, showing estimated `tok/s` and tier percentages without loading anything. |
| **`Attach / Serve Magnitude (:10100)`** | **Yes** *(3-tier NVMe streaming)* | Starts or attaches an out-of-process `magnitude serve` worker on your chosen **`Magnitude Port`** (`127.0.0.1:10100` default) and routes requests to it through the RustMesh gateway. |
| **`Stop Magnitude`** | Unloads worker | Cleanly stops any active `Magnitude` 3-tier MoE worker and frees its GPU/RAM resources. |

#### Reading the Result Box Below the Buttons

After you click either **`Plan ...`** button (or launch a worker), a summary box appears at the bottom of the card:
- **Proportional Color Bar**:
  - **Cyan (`VRAM Tier`)**: Attention layers, KV cache, and hot experts pinned in fast GPU memory.
  - **Violet (`Host RAM Tier`)**: Warm/cold MoE experts held in pinned DDR4/DDR5 system memory (`0` disk I/O).
  - **Amber (`Direct-IO NVMe`)**: Ultra-sparse experts streamed read-only from NVMe SSD (only non-zero in `Magnitude` 3-Tier mode when a model exceeds VRAM + RAM).
- **`Copy Cmd`**: Copies the exact underlying `ft serve`, `llama-server`, or `magnitude serve` CLI command to your clipboard if you ever want to inspect or run it manually in a terminal.

---

## 6. Fleet health (`Ctrl+4`)

![Fleet health Health Radar view](assets/studio-sentinel.png)

Fleet health keeps multi-GPU workstations and homelabs running unattended without overheating, crashing Windows desktops, or interrupting your foreground GPU tasks.

### Top Protection Bar

- **`Autonomous Self-Healing` (`AUTO-FIX ACTIVE` / `MANUAL APPROVAL`)**: When checked (default), RustMesh automatically heals dropped RPC tunnels, cools overheating GPUs, prunes full shard caches, and wakes offline peers using deterministic Rust safety rules. Uncheck if you want alerts only without automatic actions.
- **`Keep training off hub GPU` (`HUB SHIELDED` / `HUB OPEN`)**: When checked, background batch/training queues are routed exclusively to remote compute peers so your primary workstation GPU stays responsive.
- **`Manual Override: Yield Hub GPU` / `Resume Hub GPU`**: 1-click toggle that immediately evacuates pool traffic off your local Hub GPU (for gaming, CAD, video rendering, or local training) and restores it when you click **`Resume Hub GPU`**.

### 3-Tier Scalable Fleet Health Radar & 4-Stage Causal `Incident & Repair Timeline`

- **3-Tier Scalable Fleet Health Radar (1 to 64+ Nodes, Responsive Layout)**:
  - **`1-4` Nodes (Full Cards)**: Detailed orbital node cards showing per-node GPU/VRAM/thermal/RTT telemetry, provenance + `age_seconds`, and target-lock reticles.
  - **`5-8` Nodes (Compact Capsules)**: High-density status capsules displaying health ring, peak GPU temperature, usable VRAM fill, and QUIC RTT with zero overlapping text even in narrow windows.
  - **`9-64+` Nodes (Radar Blips + Docked Fleet List)**: Crisp spatial radar blips paired with a synchronized, scrollable **Docked Fleet List** so larger multi-rack or multi-lab fleets stay readable at 60 FPS.
- **Health Colors & Target Lock**:
  - **Green**: Healthy temperature, clean QUIC link, plenty of VRAM/disk headroom, fresh telemetry (`Live`).
  - **Amber**: Thermal cooldown active, elevated RTT/loss, `Delayed` telemetry age, or self-healing currently verifying.
  - **Red**: Offline endpoint, `Stale` heartbeat, or critical thermal/storage alert requiring attention.
  - **Click any card, capsule, blip, or docked row** to lock onto that machine and filter incidents and diagnostics to it.
- **4-Stage Causal `Incident & Repair Timeline` (`1. OBSERVED -> 2. DIAGNOSED -> 3. EXECUTED -> 4. VERIFIED`)**:
  - Every self-healing event records an auditable 4-stage causal chain in Studio:
    1. **`1. OBSERVED`**: Captures the triggering telemetry signal, sensor provenance, `age_seconds`, and affected node/GPU.
    2. **`2. DIAGNOSED`**: Records the matched deterministic Rust rule (or `<telemetry_json>`-fenced Model-Assisted Diagnosis + deterministic Rust precondition gate pass).
    3. **`3. EXECUTED`**: Logs the allowlisted `SafeAdminAction` or OOB recovery command dispatched.
    4. **`4. VERIFIED`**: Confirms live post-condition recovery in cluster state (for example, QUIC tunnel healthy, GPU cooled to or below auto-resume threshold, or worker serving) before closing the incident.

### Model-Assisted Diagnostics Card (Optional `<2B` Local LLM, Default `OFF`)

Core thermal protection, WDDM shielding, and tunnel restarts run in **100% deterministic Rust with `0 MB` of extra VRAM** even when Model-Assisted Diagnostics is turned off.

- **`Enable diagnostic model` (Default OFF)**: Opts in to using a small local LLM (`~1.7B Q8_0`, `0 MB` idle / `~1.7 GB` only during fault diagnosis) to correlate multi-signal faults (dropped peers, silent driver wedges, route changes). Every suggestion is still checked by a strict **Rust Precondition Gate** and allowlist (`SafeAdminAction`) before anything can run.
- **`Model` dropdown + `Download 1.7B model` + `Browse GGUF...` + `Set`**: The dropdown lists only models actually present on disk or currently warm in VRAM (`auto`, `rustmesh-operator-small` when installed, or compact `<= 9 GB` local models). If the `1.7B` diagnostic model is not installed yet, click **`Download`** to pull it in the background with live progress.
- **`Share anonymous telemetry` (Default OFF)**: Captures strictly local, PII-scrubbed fault traces (zero IPs, MACs, hostnames, or usernames; never auto-uploaded anywhere).
- **Verification & Action Buttons**:
  - **`Run diagnostic suite`**: Works out of the box on every user install. Runs 60 compiled-in SRE, counterfactual, and prompt-injection self-test scenarios (`120` live calls across 2 trials) against your active model and displays `Pass@1` and `Pass^2` scores. (Power users can also run the full 240-scenario CLI suite via `rustmesh-node eval-fixer --tier release_240`.)
  - **`Test Diagnostics Now`**: Sends a single live health-check prompt to your selected diagnostic model and displays its latency and diagnosis below.
  - **`Export Anonymous Bundle`**: Writes a scrubbed local JSON file you can inspect before optionally sharing on GitHub Discussions.
  - **`Clear Traces`**: Deletes local scrubbed diagnostic trace logs from disk and resets the trace counter to zero whenever traces exist.
  - **`Run patrol`**: Executes an immediate cluster-wide health scan.

### Guardrail Settings, Per-Device Training Policies & Out-of-Band (OOB) Recovery

- **`Guardrail Settings` (collapsible)**: Use `-` / `+`, drag, or click any number to type exact limits, then click **`Save & Enforce Now`** (or **`Safe Defaults`** to reset to `Warn 70°C / Auto-Yield 74°C / Auto-Resume 64°C / Critical 80°C / Hub VRAM Shield 80%`):
  - *Schmitt-Trigger Thermals*: Once a GPU hits **`Auto-Yield`** (`74°C`), RustMesh stops sending new work to it until it cools all the way back down to **`Auto-Resume`** (`64°C`), preventing rapid on/off thermal oscillation.
  - *`Hub VRAM Shield`* (`80%` default): Reserves headroom for your OS and desktop apps.
  - *`Min Free Disk` / `Critical Disk`*: Prevents model syncs from filling your SSD and triggers automatic old-shard cache cleanup.
- **`Per-Device Training Policies & Overrides` (collapsible)**: Set any machine to **`Allow Training`** or **`Block Training`** (`INFERENCE ONLY` is automatic on `<= 8 GB` laptops) and toggle **`Anytime`** vs **`Overnight Only`**.
- **`Out-of-Band Recovery Profiles (SSH / WinRM / WOL)` (collapsible)**: Stores local-only credentials (`oob_recovery.json`, never sent over the network) so the Hub can wake sleeping/hung PCs via Wake-on-LAN (`WOL MAC`) or restart stuck agents over `SSH` or `WinRM`.

---

## 7. Settings & audit (`Ctrl+5`)


### Card 1: Cross-OS Boot Persistence, Keep-Awake & Zero-Orphan Supervision

- **`Start RustMesh Hub automatically on PC boot & reboot`**: One checkbox registers (or removes) native OS boot supervision, paired with cross-OS keep-awake, OS-native memory guards, and zero-orphan worker process-group supervision:
  - **Windows (`x86_64` / `aarch64`)**: Task Scheduler (`AtLogOn` + 1-minute watchdog + `restart-now.flag` + `rustmesh-tray --supervise-hidden`), `SetThreadExecutionState` keep-awake, Win32 `JobObject` (`KILL_ON_JOB_CLOSE`) zero-orphan worker guard, automatic `PATH` DLL resolution, and `WDDM-Safe 85%/78%` VRAM ceiling.
  - **Linux (`x86_64` / `aarch64`)**: `systemd --user` (`Restart=always`) + `loginctl enable-linger` (`linger`) + `systemd-inhibit` keep-awake, `setpgid` + `PR_SET_PDEATHSIG` zero-orphan process-group guard, automatic `LD_LIBRARY_PATH` shared-library resolution, and `DRM-Safe 92%` VRAM ceiling.
  - **macOS (`Apple Silicon arm64 Metal UMA` / `x86_64`)**: `launchd` `LaunchAgent` (`RunAtLoad` + `KeepAlive`) + `caffeinate` keep-awake, `setpgid` + `killpg` zero-orphan process-group guard, automatic `DYLD_FALLBACK_LIBRARY_PATH` shared-library resolution, and `Metal Wired UMA` ceiling respecting `sysctl iogpu.wired_limit_mb` (`75%` default cap).
- **`Re-check Status`**: Verifies the live OS scheduler registration.

### Card 2: Local Hub Configuration & Service Status

- When the Hub is **stopped**, you can edit `Hub Binary`, `Local API Address` (`127.0.0.1:11435`), `Encrypted QUIC Mesh` (`0.0.0.0:11436`), `Enable LAN & Tailscale Node Pooling`, `Cluster Name`, `Shard Cache Directory`, and `Local Inference Upstream` (`http://127.0.0.1:1234/v1`), then click **`Launch Local Hub`**.
- When the Hub is **online**, fields lock safely to prevent mid-flight port conflicts, and **`Add Extra Model Folder to Live Hub...`** appears so you can index additional model directories on the fly without restarting.

### Card 3: Experimental Engine: FreeToken (`q*` RAM + GPU MoE Co-Execution)

Fine-tunes how `FreeToken q*` splits large MoEs between GPU VRAM and system RAM. **The defaults are already calibrated for maximum stability and speed; only adjust if you want custom behavior:**

- **Checkboxes**:
  - `Enable Experimental FreeToken Integration` *(Default ON)*: Enables `q*` planning and worker supervision.
  - `Auto-Pair MTP / DFlash / DSpark` *(Default ON)*: Automatically attaches matching speculative draft GGUFs found in the same folder.
  - `Native Cross-OS q* Kernel (0-WSL2)` *(Default ON)*: Uses native `llama-server` (`--cpu-moe --moe-cache-mib --moe-cache-cpu-share`) on Windows/macOS/Linux whenever the standalone `ft` binary is not installed.
  - `Windows WSL2 CUDA Bridge` *(Default ON)*: Allows bridging `ft serve` inside WSL2 Ubuntu on Windows if installed there.
  - `Low-VRAM Host RAM Embeddings` *(Default ON)*: Keeps large token embedding tables in system RAM on `<= 12 GB` GPUs to save VRAM for KV cache and hot experts.
  - `CUDA 13 Prefill Hit D2D` & `Cache & Timings Report` *(Default ON)*: Enables device-to-device prefill fast paths and live expert cache hit telemetry.
- **Strategy & Precision Selectors**:
  - **`Default MoE Strategy`**: Leave on **`Auto (q* Optimal)`** so RustMesh computes the exact CPU-vs-PCIe balance from your measured bandwidth. (`Hybrid`, `Fused`, `Offload`, and `CPU Experts` are manual overrides.)
  - **`KV Dtype`**: `Auto` (recommended), `FP8`, `NVFP4` (Blackwell/supported GPUs), or `BF16`.
  - **`Local TP`**: Number of local GPUs inside the **same** chassis to tensor-parallelize across (`1 GPU` default; use **Pooled Cluster VRAM + Hub RAM** on Tab 3 for GPUs in *different* PCs).
- **Memory Sliders**:
  - **`VRAM Memory Ratio` (`0.82` default)**: Target fraction of GPU VRAM used for attention, KV cache, and pinned hot experts (automatically clamped below live Windows WDDM / macOS UMA safety limits).
  - **`Zero-Swap OS RAM Cushion` (`4.5 GB` default, `1-64 GB`)**: Untouched physical RAM guaranteed for your operating system, browser, and IDE so MoE loading **never triggers disk pagefile swapping**. Increase to `12-16 GB` if you run heavy IDEs/VMs alongside `120B+` models.
  - **`KV Reserve Token Floor` (`8192 tok` default)**: Minimum context tokens reserved in VRAM before remaining VRAM is filled with hot MoE experts.
- Click **`Save FreeToken Settings`** after making changes, **`Reset Defaults`** to restore factory tuning, or **`Preview q* MoE Plan`** to jump back to **Models & hardware** and see the updated split bar.

### Card 4: Daemon Runtime Health & Zero-Wedge Telemetry

Proves that your control plane is responsive under heavy load:
- **`ZERO-WEDGE HEALTHY`**: Confirms `0` Tokio async runtime stalls (`> 50 ms`) and `0` slow control-plane HTTP responses (`> 500 ms`), alongside live `/livez` microsecond latency (`< 100 us` typical) and total Hub uptime.

### Card 4b: MCP & Coding Agents (`Settings & audit -> MCP & agents`)

Connects local coding agents to your RustMesh cluster without manual JSON editing:
- **Transport Selector**: Switch cleanly between **Stdio** (`rustmesh-node mcp-server`, automatically resolving the sibling binary beside Studio) and **Streamable HTTP** (`POST /mcp` directly on the Hub).
- **Client Presets**: 1-click **Copy Config** for **Cursor / Windsurf / Antigravity**, **Codex CLI (TOML)**, **VS Code (`mcp.json`)**, and **OpenCode**.
- **Read-Only Lock & RBAC Bearer Auth**: Toggle `--read-only` / `?read_only=1` to expose strictly the 4 read-only inspection tools (`cluster_status`, `list_models`, `plan_split`, `export_telemetry`) while blocking `spawn_worker` and GPU lease mutations; enable `RUSTMESH_API_KEY` placeholders automatically when Hub RBAC is enforced.
- **Live `Test MCP Handshake` Verification**: Spawns the real sibling `rustmesh-node mcp-server` binary (or sends real JSON-RPC requests to `POST /mcp`) and reports verified `MCP 2025-03-26` protocol version, tool count (`7/7` or `4/4`), and measured latency in milliseconds.

### Card 5: Enterprise Security & Card 6: Action Audit Log


- **Scoped RBAC API Tokens**: By default, local loopback (`LOCAL LOOPBACK OPEN`) requires no API key so local coding agents work out-of-the-box. For multi-user teams or exposed gateways:
  1. **`Studio Admin Key` (`Apply Key` / `Clear Key`)**: Authenticates your Studio desktop session against an RBAC-enforced Hub (`SESSION AUTHENTICATED` badge). If you click **`Enforce RBAC Now`** before setting an admin key, Studio automatically mints and adopts a `studio-session-admin` (`operator_admin`) key so you never lock yourself out.
  2. Enter a `Token Label` (e.g. `coding-agent-team`), pick a least-privilege `Scope` (`Inference Only`, `Peer Enrol`, or `Operator Admin`), and set an optional `RPM Quota` (`0 /m` = unlimited).
  3. Click **`Mint Scoped Token`**, click **`Copy Token`** on the one-time banner (`rmk_...` tokens are salted and hashed with `BLAKE3` on disk and never shown in plaintext again), and click **`Revoke`** anytime to invalidate a key.
  4. Use **`Enforce RBAC Now` / `Disable RBAC Enforcement`** to toggle bearer-token enforcement independently of token creation.
- **BLAKE3 Audit Ledger**: Displays the live entry count and head hash of `audit.jsonl`, a tamper-evident hash chain of every administrative and security event.
- **Signed Alert Webhooks**: Paste any HTTPS webhook URL (Slack bridge, PagerDuty, Discord proxy, or custom receiver) and an optional `HMAC Secret`, click **`Save Alert Webhook`**, and click **`Send Signed Test Alert`** to verify RFC-2104 `HMAC-SHA256` delivery for critical thermal or offline-node events.
- **Action Audit Log**: Chronological session log of every button click and API action dispatched from Studio or an API client, showing `DISPATCHED · VERIFYING`, `VERIFIED`, or `FAILED` outcomes (`Clear Log` resets the in-memory session view without altering the persistent `BLAKE3` ledger on disk).

---

## 8. Native Studio and headless access

Launch `rustmesh-studio` directly or run `rustmesh-tray --open-studio`. Studio renders the operator interface in Rust and uses the daemon's API for model lifecycle, placement, telemetry and recovery.

On a headless machine, start `rustmesh-daemon` and use the Rust CLI or an authenticated API client. Point inference clients at the configured OpenAI-compatible or native RustMesh API endpoint. Use the configured daemon address in Studio when connecting to an authorised Hub. Keep worker and RPC ports behind the authenticated mesh tunnels.

Use the configured gateway address when an authorised API client or Studio connects to a headless Hub.
