================================================================================
  RUSTMESH v2.3.0 | PORTABLE MULTI-OS GPU COMPUTE MESH USB KIT
================================================================================

Supports Windows 10/11, Linux (Ubuntu/Arch/Fedora/Debian), and macOS Apple Silicon
across ALL 14 cross-vendor hardware families (auto-probed via `rustmesh-node tune`):
  - NVIDIA RTX 5000 (Blackwell), RTX 4000/3000 Desktop, 8 GB Mobile (RTX 3070M),
    headless CMP Mining/Compute Cards (CMP 100-210 / 170HX / 90HX-30HX / P102-100),
    Turing (RTX 2080 Ti 11/22 GB), and Pascal/Volta (GTX 1080/1080 Ti/P40/P100/V100)
  - AMD Radeon RX 9000 (RDNA 4), Ryzen AI Max+ Strix Halo (128 GB UMA),
    RX 7000 (RDNA 3), RX 6000 (RDNA 2), and Instinct CDNA 3/4
  - Intel Arc (Battlemage B580 / Pro B60-B70 & Alchemist A770) and Intel UHD Xe-LP
  - Apple Silicon M1-M6 (Metal UMA & Thunderbolt 5 RDMA JACCL)

Note on verification: 18 physical GPUs across 7 OSes (including NVIDIA B300, H200,
RTX PRO 6000/4500, RTX 5090, H100, L40S, L4, RTX 4090, A6000, A100, RTX 3090,
RTX 3070M, V100, T4, P4, Intel UHD 770 Xe-LP Vulkan, and bare-metal Apple M4 & M6
Metal 4) are physically LIVE_VERIFIED; see docs/PROVEN_COMPATIBILITY_MATRIX.md.

--------------------------------------------------------------------------------
WINDOWS: FULL 1-CLICK SETUP (RECOMMENDED FOR DEDICATED GPU NODES)
--------------------------------------------------------------------------------
1. Place your Hub's signed join ticket in join-ticket.txt (or rustmesh-ticket.txt)
   in this folder.
2. Double-click:   SETUP-ALL-ONE-CLICK.cmd
   - Requests Administrator once.
   - Stages lite agent-only v2.3.0 binaries (rustmesh-node.exe + zero-CMD
     rustmesh-tray.exe; no Studio GUI or Hub daemon installed on compute endpoints)
     to local SSD (%LOCALAPPDATA%\RustMesh\usb-node\).
   - Runs `rustmesh-node tune --json` to auto-match GPU, driver/firmware, safe VRAM cap
     (78% on 8 GB mobile/GTX 1080 Win, 85-86% desktop, 75% UMA), and Optimus dGPU pinning.
   - Adds RustMesh QUIC UDP 11436 firewall rule (LocalSubnet + Tailscale only; optional
     opt-in prompt for LAN/Tailscale RDP/WinRM/OpenSSH/SMB + hardened SMB kernel pools
     preventing Windows 0xc000009a pool exhaustion on dedicated headless servers).
   - Registers zero-CMD-window silent background auto-start (RustMesh-Node-AutoStart)
     plus a 1-minute silent endpoint watchdog (RustMesh-Endpoint-Watchdog) that handles
     SMB-staged binary upgrades, restart-now.flag recovery, duplicate-process pruning,
     and virtual-memory kernel protection even after the USB drive is unplugged.
3. Future RustMesh updates push automatically over Mutual-Ed25519 Encrypted QUIC
   (UDP 11436) with Ed25519 + BLAKE3 verification (and automatic SMB 445 fallback).

WINDOWS: QUICK PORTABLE JOIN (NO ADMIN / NO SYSTEM CHANGES):
   Double-click:   Join-RustMesh.cmd

ENDPOINT MANAGEMENT & OOB DIAGNOSTICS:
   Windows : powershell -ExecutionPolicy Bypass -File tools\Endpoint-Diagnostics.ps1
   Linux   : bash tools/endpoint-diagnostics.sh
   (Prints IPs, Wake-on-LAN MACs, SSH/WinRM/SMB/RDP port state, GPU health, RAM headroom,
    and a ready-to-import RustMesh Studio Out-of-Band Recovery Profile JSON.)

--------------------------------------------------------------------------------
LINUX & macOS (APPLE SILICON): 1-CLICK PERSISTENT BOOT SETUP
--------------------------------------------------------------------------------
1. Linux (NVIDIA CUDA / AMD ROCm / Intel Arc / Vulkan):
     chmod +x SETUP-LINUX-ONE-CLICK.sh join-rustmesh.sh
     ./SETUP-LINUX-ONE-CLICK.sh [--enable-remote-admin]
   - Installs persistent systemd service (StartLimitIntervalSec=0, Restart=always,
     RestartSec=2) so the node boots automatically on every PC reboot.
   - Automatically picks system systemd (/etc/systemd/system) when root/sudo is
     available, or rootless systemd --user + loginctl enable-linger otherwise.
   - For portable foreground join with no boot service: ./join-rustmesh.sh --no-persist

2. macOS Apple Silicon (M1-M6 Metal UMA & Thunderbolt 5 RDMA JACCL):
     Double-click:   SETUP-MACOS-ONE-CLICK.command
     (installs a user LaunchAgent; for a macOS 15+ TN3179 system LaunchDaemon
      that bypasses Local Network Privacy TCC blocking, run:
      sudo bash join-rustmesh.sh --install-autostart)
   - Installs a persistent launchd service with wired UMA safety ceiling
     (respecting sysctl iogpu.wired_limit_mb) and TB5 detection.
   - Once finished, you may safely eject the USB drive.

   - Auto-exports 14-family tuned environment variables into systemd / launchd.
   - Linux NVIDIA: detects CUDA, BAR1 P2P, and passive MIT nvdriver (nvidia_rs.ko /
     nvidia_rs_peermem / dyn_bar1_p2p / unlock_ada_tensor / v100_hbm_ndiv /
     native /sys/class/hwmon sensors) or gpu_unlock.
   - Linux AMD: auto-exports ROCBLAS_USE_HIPBLASLT=1, GGML_HIP_ROCWMMA_FATTN=1,
     GGML_HIP_UMA=1 (Strix Halo), HSA_OVERRIDE_GFX_VERSION=10.3.0 (RDNA 2),
     and RADV_PERFTEST=coopmat (RDNA 4).

USEFUL DIAGNOSTICS:
   ./rustmesh-node tune              (matched driver/FW + estimated tok/s)
   ./rustmesh-node audit             (PCIe, power, memory, and NIC bottlenecks)
   ./rustmesh-node upstream-check    (latest releases across 16 upstream projects)

--------------------------------------------------------------------------------
SECURITY INVARIANTS
--------------------------------------------------------------------------------
- Works on ANY subnet (10.x, 172.16-31.x, 192.168.x, 169.254.x, Tailscale) without
  ever altering your OS routing table, DHCP settings, or NIC metrics.
- Backend rpc-server binds strictly to 127.0.0.1:50052 (never exposed on LAN/WAN).
- All peer traffic is encrypted via Mutual-Ed25519 QUIC TLS 1.3 with pinned SHA-256 certs.
- Autonomous Fleet Operator recovery (SafeAdminAction) uses a compiled Rust allowlist.
================================================================================
