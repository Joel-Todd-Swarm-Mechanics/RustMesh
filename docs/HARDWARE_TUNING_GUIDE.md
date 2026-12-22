# RustMesh Universal GPU Hardware Matrix, Firmware Matcher & Auto-Tuning Guide (`v2.3.0`)

RustMesh automatically enumerates every individual accelerator on every connected machine (`rustmesh-hw::sample_all_local_gpus()` for `GPU 0..N` per-card multi-GPU telemetry alongside `detect_best_local_accelerator()` for primary roofline matching via lock-free `<50 us` NVML, AMD `rocm-smi`/`amd-smi`/DRM/CIM, Intel `xpu-smi`/DRM/CIM, and Apple Silicon `sysctl iogpu.wired_limit_mb`), classifies each card into one of **14 cross-vendor accelerator families**, matches it to the optimal **driver and firmware configuration**, computes a **physics-based bandwidth and `tok/s` performance estimate**, and **automatically applies optimal environment variables, shared-library paths (`PATH` / `LD_LIBRARY_PATH` / `DYLD_FALLBACK_LIBRARY_PATH`), zero-orphan process-group guards, KV-cache quantisation, batch/micro-batch limits, OS-native VRAM/UMA watermarks, thermal caps, and speculative decoding policies** whenever a local (`rustmesh-daemon`) or remote (`rustmesh-node`) worker starts.

Inspect your machine's matched profile or simulate any target GPU before enrolling it:

```bash
rustmesh-node tune
rustmesh-node tune --gpu "NVIDIA CMP 100-210" --vram-mib 16384 --os linux
rustmesh-node tune --gpu "NVIDIA GeForce GTX 1080" --vram-mib 8192 --os windows
rustmesh-node tune --json
```

You can also query `GET /v1/rustmesh/hardware/matrix` or `GET /v1/rustmesh/hardware/auto-tune`, and check upstream releases across all interoperable engines and driver projects with:

```bash
rustmesh-node upstream-check
```

---

## Per-Card Multi-GPU Telemetry (`sample_all_local_gpus()`, `GPU 0..N`) & Cross-OS Memory Guards

Multi-GPU workstations and homelab servers never collapse secondary cards behind a single summary metric. `rustmesh-hw::sample_all_local_gpus()` probes each physical accelerator (`GPU 0..N`) independently and stamps every sample with probe provenance and `age_seconds` freshness across native Studio, `rustmesh-node probe`, and `/v1/rustmesh/ws`:

- **NVIDIA (`GPU 0..N`):** Lock-free `< 50 us` in-process NVML FFI (`nvml.dll` / `libnvidia-ml.so.1`) sampling per-index usable/total VRAM, compute & memory utilization, die temperature, active mid-decode board power (`W`), clocks, and PCIe link generation/width (with passive Linux `/sys/module/nvidia_rs` `hwmon` fallback).
- **AMD (`GPU 0..N`):** `rocm-smi` / `amd-smi`, Linux `/sys/class/drm/card*`, and Windows CIM multi-adapter enumeration across discrete RDNA/CDNA cards and Strix Halo / Strix Point UMA APUs.
- **Intel Xe & Arc (`GPU 0..N`):** `xpu-smi`, Linux `/sys/class/drm`, and Windows CIM multi-card enumeration (`3x Arc Pro B65/B70` workstation ready, `B60 Dual` bifurcated boards, and `Xe-LP` UMA Vulkan 1.3).
- **Apple Silicon (`Metal UMA`):** Unified Memory probing that honors custom `sysctl iogpu.wired_limit_mb` limits automatically (defaulting to a `75%` wired-UMA safety cap when unset) and never double-counts unified DRAM across VRAM + Host RAM MoE tiers.
- **OS-Native Safe Ceilings, Shared-Library Paths & Zero-Orphan Worker Supervision:**
  - **Windows (`x86_64` / `aarch64`):** `Windows WDDM-Safe 85%/78%` (`86%` / `1,280 MiB` display reserve on `>= 28 GB` cards, `78%` on `8 GB` laptops), Win32 `JobObject` (`KILL_ON_JOB_CLOSE`) worker isolation, and automatic engine directory `PATH` injection.
  - **Linux (`x86_64` / `aarch64`):** `Linux DRM-Safe 92%` (`94%` on CDNA datacenter HBM), `setpgid` + `PR_SET_PDEATHSIG` worker process-group isolation, and automatic `LD_LIBRARY_PATH` resolution.
  - **macOS (`Apple Silicon arm64` / `x86_64`):** `macOS Metal Wired UMA` (`sysctl iogpu.wired_limit_mb`), `setpgid` + `killpg` worker process-group isolation, and automatic `DYLD_FALLBACK_LIBRARY_PATH` resolution.

---

## Verification Status & Community Testing Callout

RustMesh reports verification status honestly in code, CLI (`rustmesh-node tune`), and API (`GET /v1/rustmesh/hardware/matrix`). **Only hardware physically benchmarked on real machines is marked `LIVE_VERIFIED`.** All other GPUs and operating systems are marked `COMMUNITY_VERIFICATION_WELCOME` so open-source contributors know exactly where real-world verification, `tok/s` measurements, and bug reports are most valuable.

| Verification Tier | Hardware & OS | Status |
| :--- | :--- | :--- |
| **`LIVE_VERIFIED`** | **16 Physical NVIDIA GPUs across all 8 modern architectures + Intel UHD Graphics 770 (`Xe-LP` UMA Vulkan 1.3):** Windows `x86_64` (`RTX 4090`, `RTX 3090`, `RTX 3070 Laptop 8 GB`, **`Intel UHD Graphics 770` Xe-LP UMA Vulkan 1.3 standalone + cross-vendor NVIDIA CUDA + Intel Xe Vulkan cooperative `ggml-rpc` tensor split**) and Linux `x86_64` (`B300 SXM6 288 GB`, `H200 SXM 141 GB`, `RTX PRO 6000 96 GB`, `RTX PRO 4500 32 GB`, `2x RTX 5090 64 GB`, `H100 PCIe 80 GB`, `L40S 48 GB`, `L4 24 GB`, `RTX A6000 48 GB`, `2x A100-SXM4-40GB`, `Tesla V100-SXM2-16GB`, `Tesla T4 16 GB`, `Tesla P4 8 GB`) | Live-verified with full NVML/Vulkan/VBIOS/ECC telemetry, single-node & cross-vendor multi-node encrypted QUIC cooperative splits, and chaos stress storms (see [PROVEN_COMPATIBILITY_MATRIX.md](PROVEN_COMPATIBILITY_MATRIX.md)) |
| **`COMMUNITY_VERIFICATION_WELCOME`** | NVIDIA CMP mining/compute cards (`CMP 100-210 / 170HX / 90HX-30HX / P102-100`), Pascal `GTX 1080 / 1080 Ti / P40 / P100`, AMD (`RDNA 4 / Strix Halo / Strix Point 890M-880M / RDNA 3 / RDNA 2 / CDNA 3-4`), discrete Intel Arc (`Pro B70 / B65 / B60 / B580 / A770`), Apple Silicon (`M1-M5`), and bare-metal Linux `nvdriver` / `gpu-unlock` nodes | Profiled from silicon specs, driver docs, and unit tests; community hardware verification & bug reports warmly welcomed |

**Want to help verify an untested GPU or OS?** Run `rustmesh-node tune --json` and `rustmesh-node probe` on your rig and submit the output using the **Hardware Tuning & Benchmark** GitHub issue template (`.github/ISSUE_TEMPLATE/hardware_tuning.yml`).

---

## Universal 14-Family Cross-Vendor Matrix & Performance Estimates

> Roofline estimates below represent expected single-card ordinary decode speeds (`8B Q4` ~5.0 GB weights/token; `32B MoE Q4` such as Qwen4-35B-A3B ~3.2 GB active weights/token). Speculative decoding (`DFlash2`, `MTP`, or `ngram-mod`) increases effective coding/JSON `tok/s` further. On Windows cards with `>= 28 GB` VRAM (`R9700 32 GB`, `RTX 5090 32 GB`, `RTX PRO 4500 32 GB`), RustMesh applies the Strata `v0.2.35` `1,280 MiB` display headroom policy (down from `2,560 MiB`), reclaiming `1,280 MiB` (~512 extra MoE expert slots).

| Accelerator Family & Example GPUs | Arch | Matched Driver & Firmware Stack | Est. BW / 8B Q4 / 32B MoE | Auto KV / Batch / VRAM Cap | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Blackwell Ultra & RTX 5000 Blackwell** (`B300 288GB`, `PRO 6000 96GB`, `PRO 4500 32GB`, `5090 32GB`, `5080`, `5070 Ti`, `5060 Ti`, Rubin `GR100` ready) | `sm_103` / `sm_120` | Win: R580+ WDDM + CUDA 12.8+ (do NOT run legacy `gpu-unlock`; `1,280 MiB` display headroom on `>= 28 GB` cards). Linux: Open Kernel Modules or MIT `nvdriver` (`dyn_bar1_p2p=1`, `enable_resizable_bar=1`, `force_p2p=0x211`; CUDA 13.5 driver-mismatch guard defaults to `cuda-12.8`). | `B300`: 8,000 GB/s · `5090`: 1,792 GB/s · ~265 / ~403 tok/s | `q8_0` · `-b 2048 -ub 1024` · 86% Win / 92% Linux | **`LIVE_VERIFIED`** (`B300`, `PRO 6000`, `PRO 4500`, `2x 5090` Linux) |
| **NVIDIA Hopper & RTX 4000 Ada** (`H200 141GB`, `H100 80GB`, `L40S 48GB`, `L4 24GB`, `4090 24GB`, `4080`, `4070 Ti Super`, `4060 Ti 16GB`) | `sm_90` / `sm_89` | Win: R570+ WDDM + ReBAR. Linux: Open Kernel Modules + optional MIT `nvdriver` (`unlock_ada_tensor=1` / `unlock_tensor_fp32_acc=1`, `dyn_bar1_p2p=1`) or `gpu-unlock` (+25-55% prefill on Ada; Hopper runs full rate natively). | `H200`: 4,800 GB/s · `4090`: 1,008 GB/s · ~149 / ~227 tok/s | `q8_0` · `-b 2048 -ub 512` · 85% Win / 92% Linux | **`LIVE_VERIFIED`** (`4090` Win; `H200`, `H100`, `L40S`, `L4` Linux) |
| **NVIDIA RTX 3000 & A-Series Ampere Desktop** (`3090 24GB`, `3060 12GB`, `3080`, `A6000 48GB`, `A100 40/80GB`) | `sm_86` / `sm_80` | Win: R570+ WDDM + ReBAR. Linux: Open Kernel Modules + optional MIT `nvdriver` (`unlock_ada_tensor=1`, `dyn_bar1_p2p=1`, `ga100_hbm_ndiv`, `disable_ecc=1`, `nvidia_rs_peermem`) or `gpu-unlock` (+30-65% prefill). | `3090`: 936 GB/s · ~139 / ~211 tok/s | `q8_0` · `-b 2048 -ub 512` · 85% Win / 92% Linux | **`LIVE_VERIFIED`** (`3090` Win; `2x A100`, `A6000` Linux) |
| **NVIDIA RTX 3070 / 3060 Mobile (8 GB)** (`3070 Laptop`, `3060 Laptop`, `3080 Laptop 8GB`) | `sm_86` Mobile | Win: R570+ WDDM + strict 78% watermark + Optimus `PCI_BUS_ID` dGPU pin. Linux: optional MIT `nvdriver` (`unlock_ada_tensor=1`, doubles SM86 FP16 Tensor prefill). | `3070M`: 448 GB/s · ~66 / ~42 tok/s (MoE overlap) | `q4_0` · `-b 512 -ub 512` · **78%** Win / 86% Linux | **`LIVE_VERIFIED`** (`3070M` Win) |
| **NVIDIA CMP & Mining Compute Cards** (`CMP 100-210 16GB HBM2`, `CMP 170HX 8GB HBM2e`, `90HX-30HX`, `P102-100 10GB`) | `sm_70` / `sm_80` / `sm_86` / `sm_75` / `sm_61` | **Linux MIT `nvdriver` (`nvidia_rs.ko`) recommended:** unlocks headless CMP compute with zero VBIOS flashing (`v100_hbm_ndiv=82` / `v100_hbm_ndiv_map` -> 1,041.7 GB/s on `100-210`, `ga100_hbm_ndiv` on `170HX`, `gddr5x_timing_profile` on `P102-100`, `dyn_bar1_p2p=1`). Pin CUDA 12.x for Volta/Pascal. | `100-210`: 900-1,042 GB/s · ~133 / ~129 tok/s | `q8_0` (>=15 GB) / `q4_0` · `--no-mmap` resident pin · 90% Linux | `COMMUNITY_VERIFICATION_WELCOME` |
| **NVIDIA Turing & 22 GB Variants** (`Tesla T4 16GB`, `RTX 2080 Ti 11/22GB`, `2070/2060 Super`, `GTX 1660 Ti`) | `sm_75` | Win: R570+ WDDM. Linux: optional MIT `nvdriver` (`unlock_ada_tensor=1` / `unlock_tensor_fp32_acc=1`) on RTX 20-series. Auto-detects 22 GB `2080 Ti` (`q8_0` KV + DFlash2); forces MMQ on Tensor-less GTX 16. | `2080 Ti`: 616 GB/s · ~91 / ~139 tok/s (22 GB) | `q8_0` (>=15 GB) / `q4_0` · `-b 1024 -ub 512` | **`LIVE_VERIFIED`** (`T4` Linux) |
| **NVIDIA Pascal & Volta Homelab** (`Tesla V100 16/32GB`, `Tesla P4 8GB`, `Tesla P40 24GB`, `P100 16GB`, `GTX 1080 Ti`, `GTX 1080`) | `sm_70` / `sm_61` / `sm_60` | **CUDA 12.0-12.4 pin or Vulkan** (CUDA 13 dropped Pascal). Linux optional MIT `nvdriver`: `v100_hbm_ndiv=82` (1,041.7 GB/s, +26.8% BW), `v100_p0_gpc_ndiv`, `p100_hbm_ndiv=62` (837 MHz, +22% BW / +7% tok/s), `gddr5x_timing_profile` (GP102/GP104), `dyn_bar1_p2p=1`, `disable_ecc=1`. | `1080`: 320 GB/s · ~40 tok/s · `V100`: 900-1,042 GB/s · ~133 tok/s | `q4_0` (`1080/P40/P4`) / `q8_0` (`P100/V100`) · `-b 512 -ub 256` | **`LIVE_VERIFIED`** (`V100`, `P4` Linux) |
| **AMD Radeon AI PRO R9700 & RX 9000 (RDNA 4)** (`Radeon AI PRO R9700 32GB`, `RX 9070 XT 16GB`, `9070`, `9060 XT`) | `gfx1201` | Strata `v0.2.35` unified main engine: Windows R9700 default WMMA prefill (`+19-35%`, `2,554-3,175 tok/s` prompt, `177-199 tok/s` decode), Windows `--kv-grow` 4-chat (`66-67` -> `104-108 tok/s`), `1,280 MiB` Windows display reserve (`>= 28 GB`, reclaiming `+1,280 MiB`), restored `Loop (2 steps)` on `.strata` tiers, `--batch N`, DFlash2 & 4-token MTP. Linux keeps upfront KV + ROCm 7.x `hipBLASLt`/`rocWMMA`. | `R9700 / 9070 XT`: 640 GB/s · ~95 / ~92 tok/s | `q8_0` · `-b 2048 -ub 512` · 85% Win / 90% Linux | `COMMUNITY_VERIFICATION_WELCOME` |
| **AMD Ryzen AI Max+ Strix Halo (UMA)** (`8060S / 8050S` 64-128 GB LPDDR5X-8000) | `gfx1151` | Linux 6.14+ `amdgpu.gttsize` + `ttm.pages_limit` (96-112 GB UMA) + ROCm 7.2+ `ROCBLAS_USE_HIPBLASLT=1` + `GGML_HIP_UMA=1`. Strata `v0.2.35`: unified main engine across all `.strata` tiers, restored `Loop (2 steps)` (`x2.12` prompts, `+24-52%` long-context writing), DFlash2 (12-tok window), 4-token MTP, `--batch N`, Windows `--kv-grow` / Linux upfront KV. | `8060S`: 256 GB/s · ~38 / ~58 tok/s | `q8_0` · `-b 2048 -ub 512` · **75% UMA** | `COMMUNITY_VERIFICATION_WELCOME` |
| **AMD Ryzen AI 9 Strix Point (UMA)** (`Radeon 890M`, `Radeon 880M` 32-64 GB LPDDR5X) | `gfx1150` | Strata `v0.2.35` `hip-strixpoint`: default iGPU WMMA prefill (`x2.12-2.29`), new i-quant MoE prompt kernels (`STRATA_PP890_MOE=1`), Windows `--kv-grow` (`+6-12%` writing; Linux keeps upfront KV), `Loop (2 steps)` on `.strata`, and 128K context guidance (allocate `16-32 GB` UMA). | `890M`: 120 GB/s · ~18 / ~27 tok/s | `q8_0` (>=16 GB) / `q4_0` · `-b 1024 -ub 512` · **75% UMA** | `COMMUNITY_VERIFICATION_WELCOME` |
| **AMD Radeon RX 7000 & PRO (RDNA 3)** (`RX 7900 XTX 24GB`, `7900 XT`, `7800 XT`, `PRO W7900 48GB`) | `gfx1100` | Strata `v0.2.35`: HIP decode-attention scorer removal (`+17-29%` RX 7900 XT writing), restored `Loop (2 steps)` on `.strata` tiers, DFlash2, 4-token MTP, `--batch N`. **Linux AMD keeps upfront KV** (RX 7900 XT faulted in 5/30 starts with `--kv-grow`); Windows AMD enables `--kv-grow`. | `7900 XTX`: 960 GB/s · ~142 / ~216 tok/s | `q8_0` · `-b 2048 -ub 512` · 85% Win / 90% Linux | `COMMUNITY_VERIFICATION_WELCOME` |
| **AMD Radeon RX 6000 (RDNA 2)** (`RX 6950 XT`, `6900 XT`, `6800 XT / 6800 16GB`, `6700 XT 12GB`) | `gfx1030` | Linux: ROCm with auto-injected `HSA_OVERRIDE_GFX_VERSION=10.3.0` + `RADV_PERFTEST=coopmat` + upfront KV. Strata `v0.2.35`: unified main engine, restored `Loop (2 steps)` on `.strata`, DFlash2 (12-tok window), `--batch N`, vision; Windows enables `--kv-grow`. | `6800 XT`: 512 GB/s · ~63 / ~74 tok/s | `q8_0` (>=15 GB) / `q4_0` · `-b 1024 -ub 512` | `COMMUNITY_VERIFICATION_WELCOME` |
| **AMD Instinct (CDNA 3 & CDNA 4)** (`MI300X`, `MI325X`, `MI350X`, `MI355X 288GB HBM3e`) | `gfx942` / `gfx950` | Linux `amdgpu-dkms` + ROCm 7.x + `VLLM_ROCM_USE_AITER=1` + `ROCBLAS_USE_HIPBLASLT=1`. | `MI355X`: 8,000 GB/s · ~420+ tok/s | `fp8_e5m2` · `-b 4096 -ub 2048` · 94% Linux | `COMMUNITY_VERIFICATION_WELCOME` |
| **Intel Xe UMA & Arc Pro / Desktop (Xe-LP, Battlemage & Alchemist)** (`UHD Graphics 770` Xe-LP UMA, `Arc Pro B70 32GB`, `Arc Pro B65 32GB`, `Arc Pro B60 24GB`, `B60 Dual 2x24GB`, `Arc B580 12GB`, `A770 16GB`) | `xe_lp` / `xe2_hpg` / `xe_hpg` | **Mandatory BIOS Resizable BAR (+30-50% throughput on discrete Arc).** Per-card `sample_all_local_gpus()` multi-GPU auto-enumeration (`xpu-smi` / Linux `/sys/class/drm` / Windows CIM, `3x B65/B70` ready), Vulkan 1.3 `shaderc` (`uma:1, rebar:1, fp16:1, int_dot:1`) & cross-vendor NVIDIA CUDA + Intel Xe Vulkan cooperative `ggml-rpc` tensor splitting, Strata `v0.2.35` (`--batch N` + DFlash2 + vision), Linux 6.8+ `xe` driver or Win Arc + SYCL (`--threads 8 --threads-batch 16`). (`B60 Dual` requires PCIe `x8/x8` bifurcation.) | `B70 / B65`: **608 GB/s** · ~90 / ~137 tok/s · `B60 / B580`: 456 GB/s · `UHD 770`: `10.7 tok/s` (1.7B Q8) | `q8_0` (>=12 GB) / `q4_0` · `-b 1024 -ub 512` | **`LIVE_VERIFIED`** (`UHD 770` Xe-LP UMA Vulkan + cross-vendor `CUDA+Vulkan RPC`); discrete `Arc` `COMMUNITY_VERIFICATION_WELCOME` |
| **Apple Silicon (M1-M5 UMA)** (`M1-M5 Pro / Max / Ultra` up to 512 GB @ 819 GB/s) | `apple_metal_uma` | macOS Metal 3.2+ zero-copy `mmap` (never `--load-mode none`) + `sysctl iogpu.wired_limit_mb` (75% RAM cap) + P-core `hw.perflevel0.physicalcpu` decode threads + `:8000` `mlx-openai-server` / `vllm-mlx` mixed-pool join + MLX Thunderbolt 5 RDMA `JACCL` (`<50 us` TP). | `Ultra`: 819 GB/s · ~121 / ~184 tok/s | `q8_0` · `-b 1024 -ub 512` · **75% UMA** | `COMMUNITY_VERIFICATION_WELCOME` |

---

## Pascal (`GTX 1080` / `GTX 1080 Ti` / `Tesla P40` / `P100`) & CMP Compute Notes

1. **Use CUDA 12.0 to 12.4 or Vulkan (Avoid CUDA 13):** NVIDIA CUDA 13 removed Pascal (`sm_60`/`sm_61`) support. Pair Pascal and Volta (`sm_70`) nodes with a **CUDA 12.0 to 12.4** `llama-server` / `rpc-server` build or a **Vulkan** build (Vulkan frequently delivers 1.1x to 1.5x faster decode on GTX 1080 / 1080 Ti by avoiding legacy CUDA dispatch overhead).
2. **Integer DP4A MMQ (`GGML_CUDA_FORCE_MMQ=1`):** Pascal GP104/GP102 (`GTX 1080`, `1080 Ti`, `P40`, `P102-100`) has 1:64 native FP16 throughput and no Tensor Cores, but supports fast `__dp4a` INT8 dot-product instructions. RustMesh automatically enables `GGML_CUDA_FORCE_MMQ=1`, `q4_0` KV cache, `-fa on`, and `-b 512 -ub 256`. On **Tesla P100 (`sm_60`)**, RustMesh automatically switches to `GGML_CUDA_FORCE_CUBLAS=1` to leverage its native 2x FP16 HBM2 units.
3. **Headless CMP Mining / Compute Cards (`CMP 100-210`, `170HX`, `90HX to 30HX`, `P102-100`):** Linux with the optional external MIT **`nvdriver` (`nvidia_rs.ko`)** driver unlocks full headless compute without flashing VBIOS or using unsigned Windows INF hacks. RustMesh keeps models resident (`--no-mmap`) so narrow PCIe x1/x4 mining lanes only pay weight transfer once.

---

## Optional External Linux & Windows Driver Telemetry (100% Apache-2.0 Clean)

RustMesh does **not** bundle, modify, or distribute third-party GPU kernel drivers, GPL modules, or proprietary GSP firmware blobs (`nvdriver-firmware`). Instead, RustMesh stays 100% Apache-2.0 and passively inspects standard OS interfaces when a host administrator installs an external driver:

- **Linux MIT `nvdriver` (`github.com/nvdriver/nvdriver`, Eric Hartford & contributors; `x86_64` & `ARM64` PCIe such as RK3588 / Ampere Altra):** `rustmesh-node probe` reads `/sys/module/nvidia_rs/parameters/*` (`unlock_ada_tensor` / `unlock_tensor_fp32_acc`, `dyn_bar1_p2p` / `RMDynBar1P2PEnable`, `enable_resizable_bar`, `force_p2p`, `disable_ecc`, `v100_hbm_ndiv`, `v100_p0_gpc_ndiv`, `p100_hbm_ndiv`, `ga100_hbm_ndiv`, `gddr5x_timing_profile`, plus per-BDF `*_map` overrides), `/sys/module/nvidia_rs_peermem`, and lock-free `/sys/class/hwmon/hwmon*` (`name = nvdriver`) sensors (`temp1_input`, `power1_average`, `gpc_clock_mhz`, `mem_clock_mhz`, `gpu_util_pct`, `mem_util_pct`). RustMesh automatically credits unlocked Tensor Core TFLOPS, 1,041.7 GB/s V100 / 893 GB/s P100 HBM2 bandwidth, and BAR1/RDMA P2P support in its scheduler, and backfills temp/power/util from `hwmon` if `nvidia-smi` returns `N/A` or is absent. Always arm a `systemd` deadman-timer rollback guard when testing kernel modules on headless remote Linux nodes.
- **Linux GPL-2.0 `Zagitta/gpu-unlock`:** Detected passively via `/sys/module/gpu_unlock` and `/proc/modules`. Skip unofficial Windows installers.
- **Windows `nvdriver-windows` (`v0.2.0` Alpha):** Passively detected via read-only `sc query nvdriver_wddm`. Currently early alpha (RTX 5090 GB202 bring-up requiring Windows Test Signing and Secure Boot disabled); RustMesh recommends stock NVIDIA R570/R580+ WDDM drivers for daily Windows reliability.

---

## `[EXPERIMENTAL]` FreeToken Bandwidth-Adaptive MoE Co-Execution (`q*` CPU + PCIe + GPU)

> **Experimental Launch Status:** FreeToken (`github.com/FlashML-org/FreeToken`, Apache-2.0, `arXiv:2608.16157`) is shipped in RustMesh `v2.3.0` behind an explicit **`EXPERIMENTAL`** setting (`GET/POST /v1/rustmesh/engines/freetoken/config` and **RustMesh Studio -> Settings & audit**). Toggle it off at any time to fail-close `/v1/rustmesh/engines/freetoken/serve` with `HTTP 409 Conflict` while keeping standard `llama.cpp`, `Strata`, and `Magnitude` workflows active. Once validated across wider community hardware, the experimental badge will be promoted to GA.

For `35B` to `284B+` sparse Mixture-of-Experts models whose quantized weights fit inside `64-192 GB+` DDR5 workstation RAM (such as **`Qwen4-35B-A3B`**, **`NVIDIA-Nemotron-3.5-Bolt-74B-A9B`**, and **`DeepSeek-V4-Flash 284B-A21B` `~142 GB`**), RustMesh implements a closed-form **`q*` Bandwidth-Adaptive Planner** (`POST /v1/rustmesh/moe/freetoken-plan`, `rustmesh-node moe-plan`) and out-of-process supervision for `ft serve` (`127.0.0.1:<port>/v1`):

1. **Parallel `CPU + PCIe + GPU` Expert Co-Execution (`q*` Split):** Rather than pushing every cold MoE expert across a `12.7-26 GB/s` PCIe bus while CPU cores sit idle, RustMesh solves the closed-form optimal expert partition `q*` from live NVML PCIe link generation/width, host DDR5 bandwidth, and free RAM. On a `24 GB RTX 4090 + 192 GB DDR5` workstation (`PCIe Gen4 x8/x16`), `q*` lifts effective cold-expert bandwidth to **`56.84 GB/s` (`4.47x` vs PCIe-only offloading)**.
2. **Elastic KV-vs-Expert VRAM Sharing (`--memory-ratio`, `--kv-reserve-tokens`):** Dynamically trades GPU VRAM between hot cached experts and growing multi-turn agent KV caches without manual layer re-tuning.
3. **Windows & WSL2 50% Physical-RAM Pin Guard (`FREETOKEN_PIN_BUDGET_GB`):** Windows WDDM and WSL2 cap `cudaHostAlloc` pinned memory at 50% of physical RAM. RustMesh automatically computes `FREETOKEN_PIN_BUDGET_GB` (`min(free_ram - 4 GB, 0.46 * total_ram)`, e.g. `88 GB` on a `192 GB` host), forwards it via `WSLENV` when bridging through `wsl -d <distro> -- ft serve`, and injects `--moe-cpu-layers auto` so large RAM-resident MoEs never crash on startup.
4. **Automatic Sidecar & Low-VRAM PLE Pairing:** Automatically pairs local `mtp-*.gguf` (`--spec-algo mtp`) and `*dflash*.gguf` (`--spec-algo dflash`) draft sidecars, offloads Gemma-4 Per-Layer Embedding tables (`--embed-weights host`) on `<= 10 GB` GPUs, and scrapes live `/v1/stats` KV/cache-hit/decode telemetry into RustMesh's pressure-aware router (verified at **`2,627.4 req/s`** across `500` multi-protocol requests + `50` mid-stream aborts with `0` Tokio stalls and `0` leaked slots via `rustmesh-node freetoken-stress`).

| Workload Shape | Recommended Engine in RustMesh | Why |
| :--- | :--- | :--- |
| **Model fits in 1 GPU or pooled multi-GPU VRAM (`<= 48-64 GB`)** | `llama.cpp b13633+` (`--rpc` QUIC split) or `Strata v0.2.36` | `100%` high-bandwidth GDDR6X/GDDR7/HBM execution (`936-8,000 GB/s`). |
| **Sparse MoE fits in Host DDR5 RAM (`35B-284B`, `30-150 GB` in `64-192 GB` RAM)** | **`FreeToken` `[EXPERIMENTAL]`** or Native `q*` (`llama-server b13633+`) | Parallel `CPU + PCIe + GPU` `q*` co-execution (`24.3 tok/s` peak / `23.8 tok/s` sustained average measured on `80.8 GiB` `284B` DeepSeek-V4-Flash with `8` P-core co-execution on 1 GPU + 192 GB DDR5; `51.2 tok/s` on `122B` pooled across 2 GPUs + 192 GB DDR5). |
| **Ultra-Sparse MoE exceeds Host RAM (`250B-763B+`, `180-1,560 GB`, or `24-48 GB` RAM PCs)** | **`Magnitude v0.3.41`** (`magnitude serve`) or Cold-NVMe `mmap` `q*` | 3-tier `Hot VRAM + Warm RAM + Read-Only Direct-IO NVMe` streaming with `0` SSD flash wear (`11.4 tok/s` measured live on `80.8 GiB` `284B` under a hard `24 GiB` RAM cap with `< 1 KiB` total writes). |

---

## Ultra-Sparse MoE 3-Tier Streaming (GPU VRAM + System RAM + NVMe SSD)

For frontier ultra-sparse Mixture-of-Experts models such as **DeepSeek-V4.1-Flash (763B total / 16B active, ~249 GB `IQ2_XXS`)**, RustMesh includes a 3-tier streaming planner (`POST /v1/rustmesh/moe/three-tier-plan`) and out-of-process supervision for **Magnitude** (`github.com/magnitudedev/magnitude`, Apache-2.0, `magnitude serve` on loopback `127.0.0.1:<port>/inference/v1`):

1. **Tier 1 (Pooled GPU VRAM):** Pins shared attention layers, routers, and hottest experts across one or multiple GPUs (e.g., 24 GB RTX 3090 or 56 GB pooled cluster).
2. **Tier 2 (System RAM):** Caches warm experts in host RAM (64-128 GB+ DDR4/DDR5) with predictive layer-ahead prefetching.
3. **Tier 3 (Read-Only Direct-IO NVMe SSD):** Streams remaining cold experts using direct uncached reads (zero SSD flash wear, bypasses OS pagefile swap), paired with flexing KV memory that shrinks when sessions go idle.
4. **Expected Decode Range (`COMMUNITY_VERIFICATION_WELCOME`):** Single RTX 3090 (24 GB + 64-128 GB RAM + PCIe 4.0 NVMe): ~10-23 tok/s (`IQ2_XXS`); single RTX 5090 (32 GB + PCIe 5.0 NVMe): ~27-31 tok/s; 56 GB pooled multi-GPU mesh: ~22-38 tok/s.
