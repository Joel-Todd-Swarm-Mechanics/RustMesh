# Good First Issues: Contributing to RustMesh

Welcome! RustMesh is strictly **Apache-2.0**, **100% pure Rust + low-level GPU kernels** (CUDA PTX, Apple Metal MSL, ROCm/HIP, Vulkan), and tested live on real consumer hardware across Windows, Linux, and macOS.

Below are five scoped, high-impact starter tasks ready for external PRs (remember our clean-room policy in `CONTRIBUTING.md`: Apache-2.0 compatible code only, zero hardcoded paths/IPs/models, and local `cargo clippy --workspace --all-targets -- -D warnings` + `cargo test --workspace` green):

---

## 1. Add ROCm HIP GPU Kernel Backend for HorizonKV `QBox` Scoring
- **Area:** `crates/rustmesh-core/src/horizon_kv/` (`gpu_kernels.rs`)
- **Context:** HorizonKV `QBox` currently runs natively on NVIDIA CUDA (`qbox.ptx`, SM 75+) and Apple Metal (`qbox.metal`, M1-M6 UMA) with CPU Rayon SIMD fallback.
- **Task:** Add a clean-room HIP / Vulkan compute dispatch path for AMD RDNA3 / RDNA4 / Strix Halo GPUs that passes the existing FP64 IEEE-754 soundness & CPU parity gate (`horizon_kv::tests::gpu_ptx_decode_and_prefill_match_cpu_reference_on_512_boxes`).
- **Acceptance:** `cargo test -p rustmesh_core horizon_kv` passes with 0 soundness violations and parity verified against CPU reference.

## 2. Wire Hardware Bandwidth Probing Into Multi-NIC QUIC Striping
- **Area:** `crates/rustmesh-net/src/multipath.rs`
- **Context:** `multipath.rs` discovers active non-VPN interfaces, computes weighted stream allocations, and fails over on packet loss.
- **Task:** Read OS link speed metadata (`ethtool` / `/sys/class/net/<iface>/speed` on Linux, `ifconfig` media line on macOS, `Get-NetAdapter` / WMI on Windows) to replace nominal default capacity estimates with true negotiated NIC link speeds (`1000`, `2500`, `10000`, `40000` Mbps) without spawning blocking calls on Tokio workers.
- **Acceptance:** Unit tests covering Linux sysfs, macOS `media:`, and Windows link-speed parsers + `GET /v1/rustmesh/mesh/multipath` reporting exact link speeds.

## 3. Add `TurboQuant` 3-Bit (`Polar3 + QJL`) Metal & CUDA PTX Scoring Kernels
- **Area:** `crates/rustmesh-core/src/horizon_kv/turboquant.rs`
- **Context:** Pure-Rust `TurboQuant` (`PolarQuant` FWHT + Lloyd-Max 3/4-bit + 1-bit `QJL` residual) runs on CPU today at `4.92x` vs FP16 with 100% needle recall.
- **Task:** Add batched SIMD (`avx2`/`neon`) or GPU kernel acceleration for `TurboQuantVector::dot_prepared_query` across 4K-1M tokens while preserving bit-for-bit parity with the pure-Rust reference.
- **Acceptance:** `rustmesh-node horizon-kv turboquant-bench --tokens 16384` shows measurable queries/sec lift with identical cosine & recall scores.

## 4. Expand Cross-OS Hardware Verification Receipts (AMD Strix Halo, Intel Arc, Apple M1-M3/M5)
- **Area:** `crates/rustmesh-hw/src/classifier.rs`, `docs/PROVEN_COMPATIBILITY_MATRIX.md`
- **Context:** Our Hardware Matrix separates `LIVE_VERIFIED` hardware from `COMMUNITY_VERIFICATION_WELCOME` GPUs.
- **Task:** Run `rustmesh-node doctor --json`, `rustmesh-node horizon-kv bench --tokens 65536 --json`, and `rustmesh-node horizon-kv turboquant-bench --json` on an unverified GPU family and submit the sanitized receipt + any platform bug fixes.
- **Acceptance:** Clean `doctor` receipt + passing `cargo test --workspace` on your hardware.

## 5. Build Signed Linux `.deb` & AppImage Release Packaging Action
- **Area:** `packaging/linux/`
- **Context:** `packaging/linux/DEBIAN/control` and `rustmesh-studio.desktop` are in place for Ubuntu/Debian packaging.
- **Task:** Add a pure-Rust `rustmesh-node package-linux-deb` subcommand (matching `package-macos-app`) that builds a valid `ar`/`.deb` archive from `target/release/` binaries with zero shell glue, verified with `dpkg-deb --info` and `dpkg-deb --contents`.
- **Acceptance:** Unit test verifying `.deb` archive structure + clean install/uninstall on Ubuntu 24.04+.
