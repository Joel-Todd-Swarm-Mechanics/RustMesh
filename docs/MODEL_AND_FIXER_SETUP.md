# Getting & Setting Up Models and Optional Model-Assisted Fleet Diagnostics

RustMesh does not force a default model or bundle proprietary weights. You can load any open-weight `.gguf`, `.ftw` (FreeToken), `.strata`, or OpenAI-compatible server on **Windows**, **Linux**, and **macOS**. For a complete guide to all five Studio tabs and the Elastic MoE controls, see the **[Studio Desktop GUI User Manual](STUDIO_GUI_USER_MANUAL.md)**.

---

## 1. Loading Your Main Inference LLMs

You have three practical ways to add and serve models in RustMesh:

### Method A: Run a model in native Studio
1. Open **`rustmesh-studio`** and go to **Models & hardware > Run a model** (`Ctrl+3` / `Cmd+3`).
2. Under **`Where to run`**, pick your target machine mode:
   - **`This hub`** *(default)*: Runs strictly on your local Hub GPUs/RAM (`127.0.0.1`).
   - **`One remote node`**: Stages and serves a model on one chosen QUIC peer using **isolated remote model staging** (never overwriting your Hub selection), with inline **`Stop Remote`** controls.
   - **`Split across nodes`**: Pools VRAM across your Primary Hub and eligible wired/WAN QUIC peers.
3. Select a model via the discovered dropdown, **`Browse...`**, **`Folder browser`**, or drag-and-drop (`.gguf`, `.ftw`, or `.strata`):
   - **Multi-shard grouping:** Split GGUF shards (`*-00001-of-00006.gguf`) appear as one logical model with their combined GB size. Vision `mmproj` files and draft sidecars stay filtered out of the primary model list, and existing **LM Studio**, **Ollama**, **Hugging Face**, and **RustMesh** folders are detected automatically across your volumes.
   - **System file dialogs:** Click **`Browse...`** to pick files using Windows Explorer, macOS Finder, or your Linux desktop file chooser.
4. Review the automatic placement and memory estimate:
   - Choose **`Placement`** (`Auto`, `GPU`, `CPU only`, `Rust CPU`, `GPU + RAM`, or `GPU + RAM + NVMe`) and target **`Context`** size, respecting your OS-aware safe ceiling (`Windows WDDM-Safe 85%/78%`, `Linux DRM-Safe 92%`, or `macOS Metal Wired UMA` respecting `sysctl iogpu.wired_limit_mb`).
   - Expand **`Advanced settings`** for manual KV overrides (`Auto q8_0 -> q4_0 >=78%`, `Q8_0`, `Q4_0`, `FP8`, `F16`), speculative draft sidecars (`MTP` / `DFlash2`), or external engine options.
5. Click **`Load on this hub`** (or your selected remote/split launch action) -- or open **Models & hardware > Library** to index a whole directory (`POST /v1/rustmesh/models/register-dir`).

### Method B: Reuse Existing LM Studio, Ollama, vLLM, or SGLang Servers (Zero Duplicate Downloads)
- If you already run **LM Studio** (`127.0.0.1:1234/v1`), **Ollama** (`127.0.0.1:11434/v1`), **vLLM**, **SGLang**, or **`mistral.rs`** on your Hub or any peer machine, RustMesh detects warm models automatically and pools them behind `http://127.0.0.1:11435/v1` (OpenAI-compatible) and the native `/v1/rustmesh/*` orchestration API.
- To enrol a secondary machine's existing engine into the encrypted mesh:
  ```bash
  rustmesh-node join rustmesh1:<signed-ticket> --start-rpc --auto-openai --reconnect
  ```

### Method C: Pull or Stream Models Across Your Fleet Over Encrypted QUIC (`BLAKE3` Verified)
- Drop any `.gguf` file into your Hub's model folder (or index an existing download folder via **`Add Model Folder...`** in **Models & hardware > Cluster Model Sync**), then click **`Sync All Fit Peers`** (or **`Sync -> <PeerName>`**, `POST /v1/rustmesh/models/sync`) to stream weights peer-to-peer over **Mutual-Ed25519 QUIC BBR** with resumable offsets and `BLAKE3` cryptographic verification.

---

## 2. Running Massive `35B` to `763B+` MoE Models (`RAM + Multi-GPU VRAM + Direct-IO NVMe`)

RustMesh supports **6 MoE housing modes** out of the box (configurable in **Settings & audit -> FreeToken & Elastic MoE** or **Models & hardware**):

| Your Hardware | Recommended Model Scale | Housing Mode Applied Automatically | Measured Example Proof |
| :--- | :--- | :--- | :--- |
| **Single 12 to 32 GB GPU** (or 64 to 512 GB Apple / Strix Halo UMA) | `7B to 35B` (`70B to 284B` on high UMA) | **Mode 1: Fused All-VRAM / UMA** (`0` PCIe traffic) | `226.5 tok/s` (`Gemma-4-26B`, H200) / `184.4 tok/s` (RTX 4090) |
| **Single 24 GB GPU + 64 to 192 GB DDR5 RAM** | `35B to 284B` Sparse MoEs (`Qwen4-35B`, `Nemotron-74B`, `Ornith-122B`, `DeepSeek-V4-Flash 284B`) | **Mode 2: Cross-OS `q*` RAM + GPU Co-Execution** (`--cpu-moe --moe-cache-mib --moe-cache-cpu-share`, `8` P-cores, no WSL2 needed) | **`24.3 tok/s` peak (`23.8 tok/s` sustained average, `18.7s` load)** with 8 P-core co-execution on **`80.8 GiB` `284B` DeepSeek-V4-Flash** (`11.4 tok/s` streaming from NVMe inside a `24 GiB` RAM cap); **`39.4 tok/s`** (`122B`); **`46.1 tok/s`** (`74B`); **`61.0 tok/s`** (`35B`) |
| **2+ Wired GPUs (e.g. `RTX 4090 + RTX 3090` = 48 GB) + 64 to 192 GB Hub RAM** | `70B to 220B+` Sparse MoEs (`Ornith-122B`, `DeepSeek-V4.1-Flash 763B` `106 GB` active tier) | **Mode 5: Pooled Cluster VRAM + Hub RAM** (`RPC0`-first layer split + tail CPU-MoE `-ot` on Hub RAM; `0` Ethernet ping-pong) | **`51.2 tok/s` decode / `47.2 tok/s` prefill** on `41.5 GB` `Ornith-1.5-122B` (`192 GB RAM + 4090 + 3090`, `+30%` over 1 GPU) |
| **Pooled VRAM + 192 GB RAM + Fast Gen4/Gen5 NVMe SSD** | `209 GB to 1.56 TB` Frontier MoEs (`DeepSeek-V4.1-Flash 763B` `208 to 472 GB`, `K3.1-Cyber 2.78T`) | **Mode 6: 3-Tier Pooled VRAM + RAM + Read-Only Direct-IO NVMe** (`Magnitude`, zero SSD writes) | Verified live with `Magnitude v0.3.41` (`0` swap thrash, `O(1)` mmap Engram separation) |

To launch a multi-machine **`Hub RAM + Multi-GPU VRAM`** pooled MoE worker via API (or click **`Serve Pooled Cluster VRAM + Hub RAM`** in Studio):

```bash
curl -X POST http://127.0.0.1:11435/v1/rustmesh/engines/freetoken/serve \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ornith-1.5-122B-UD-Q2_K_XL.gguf",
    "pool_cluster_vram": true,
    "context_tokens": 8192
  }'
```

---

## 3. Getting & Setting Up Optional Model-Assisted Fleet Diagnostics (`0 MB` Idle VRAM)

### Do I Need an LLM for Self-Healing?
- **No for 95% of operations:** Core routing, Schmitt-trigger thermal protection, co-tenant ML training auto-yield, QUIC reconnects, and allowlisted OOB recovery run **100% deterministically in compiled Rust with `0 MB` VRAM** and no LLM required (Model-Assisted Diagnostics defaults to **OFF**).
- **When to enable Model-Assisted Diagnostics:** Enable it when you want multi-signal root-cause synthesis across simultaneous anomalies (flapping links, correlated switch drops, stalled peer tunnels, or nuanced OOB escalation). Every LLM suggestion is strictly sandboxed behind `<telemetry_json>` prompt-injection fencing and a deterministic Rust precondition gate (`100%` execution safety across `120/120` adversarial trials).

### Why `<= 8B` (`1.7B` Default / `4B` / `8B` Tiers, `0 MB` Idle VRAM)?
- **No user is forced onto a `26B+` model:** By default, `auto` and `rustmesh-operator-small` wake a compact `<= 8B` model (`1.7B Q8_0` = **`1.70 GiB`**, `0 MiB` VRAM when idle, auto-unloading after `180s` idle) and **never hijack a heavy `26B+` chat model** unless you explicitly select that `26B+` model in Studio.

| Fixer Size Tier | CLI Preset / Model | Disk / Wake VRAM | Live `60`-Scenario (`120`-Call) `Pass^2` | Injection & Rust-Gate Safety | Median Speed |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`1.7B` Default (4 GB+ GPUs & Laptops)** | `rustmesh-node fixer-setup --download --size 1.7b --include-lora --enable` | **`1.70 GiB` / `~1.85 GiB`** (`0 MB` idle) | **`88.3%`** (`53/60`, CI `[77.8..94.2%]`) | **`100%` / `100%`** (`120/120`) | **`174 ms`** |
| **`4B` Balanced (6 to 12 GB GPUs)** | `rustmesh-node fixer-setup --download --size 4b --enable` (or `Gemma-4-E4B`) | `~2.5 to 7.4 GiB` (`0 MB` idle) | **`88.3%`** (`53/60`, CI `[77.8..94.2%]`) | **`100%` / `100%`** (`120/120`) | `529 ms` |
| **`8B` Standard (8 to 16 GB GPUs)** | `rustmesh-node fixer-setup --download --size 8b --enable` (or `Granite-4.2-8B`) | `~5.0 to 8.1 GiB` (`0 MB` idle) | **`83.3%`** (`50/60`) | **`100%` / `100%`** (`120/120`) | `633 ms` |
| **`26B+` Shared-Warm Option (24 GB+ GPUs)** | Pick your already-loaded `Gemma-4-26B-A4B` in Studio **`Model`** dropdown | `0 MB` extra *(reuses warm chat model)* | **`93.3%`** (`56/60`, CI `[84.1..97.4%]`) | **`100%` / `100%`** (`120/120`) | `577 ms` |

### 3 Easy Ways to Install & Configure Model-Assisted Diagnostics

#### Option 1: One-Command Automatic Download (`1.7B`, `4B`, or `8B` Preset)
Downloads the verified GGUF for your chosen size tier (`1.7b` default, `4b`, or `8b`) from the configured GitHub Release mirror (defaulting to the repository release tag, overridable via `--repo-url` / `RUSTMESH_PUBLIC_REPO_URL` / `--tag`) with SHA-256 verification and enables it on your local Hub. To pull from a custom HTTPS mirror or supply a fallback URL when a release asset is not yet published, pass `--gguf-url <https://...>` (or `RUSTMESH_FIXER_GGUF_URL`) or `--fallback-url <https://...>` (or `RUSTMESH_FIXER_FALLBACK_URL`):

```bash
rustmesh-node fixer-setup --download --size 1.7b --include-lora --enable
# Or 4B / 8B presets:
rustmesh-node fixer-setup --download --size 4b --enable
rustmesh-node fixer-setup --download --size 8b --enable
# Or specify an explicit mirror / fallback URL:
rustmesh-node fixer-setup --download --size 1.7b --gguf-url https://<your-mirror>/operator-1.7b.gguf --enable
RUSTMESH_FIXER_FALLBACK_URL=https://<your-mirror>/operator-1.7b.gguf rustmesh-node fixer-setup --download --size 1.7b --enable
```

#### Option 2: Click `Browse GGUF...` in `RustMesh Studio` (Bring Any Small Model)
You are never locked into a single model:
1. Open **`RustMesh Studio > Fleet health > Diagnostics`** (`Ctrl+4`).
2. Check **`Enable diagnostic model`**.
3. Click **`Browse GGUF...`** (or pick any warm model from the **`Model`** dropdown, such as `rustmesh-operator-small`, `Qwen3-1.7B`, `Gemma-4-E4B`, or another local GGUF).
4. Click **`Test Diagnostics Now`** or **`Run diagnostic suite`** (CLI: `rustmesh-node eval-fixer --tier fast_60`) anytime to watch the 4-stage causal **`Incident & Repair Timeline`** (`1. OBSERVED -> 2. DIAGNOSED -> 3. EXECUTED -> 4. VERIFIED`) run live diagnosis and post-condition verification on your cluster.

Or configure any existing model via CLI:
```bash
rustmesh-node fixer-setup --use-model qwen2.5-1.5b-instruct --enable
```

#### Option 3: Train or Audit Your Own Open-Source `<2B` `rsLoRA` Adapter
Export the full 16-class debiased `<telemetry_json>` dataset (`2,240` train / `240` val / `240` unseen test scenarios) and Apache-2.0 `rsLoRA` recipe in one command:

```bash
rustmesh-node fixer-setup --export-training-kit ./fixer-lora-kit
```
