// SPDX-License-Identifier: Apache-2.0
//! Clean-Room Pure-Rust HorizonKV (`O(1)` GPU VRAM + Direct-IO NVMe `L4` + CUDA PTX / Metal `QBox`).
//!
//! Inspired by the MIT-licensed HorizonKV (`github.com/ashhart/HKV`) algorithmic foundation,
//! re-engineered from scratch in 100% pure Rust + SM 75+ CUDA PTX + Apple Metal 3.x MSL
//! with zero Python runtime dependency and full cross-OS Direct-IO (`FILE_FLAG_NO_BUFFERING`
//! on Windows, `pread`+`POSIX_FADV_DONTNEED` on Linux, `fcntl(F_NOCACHE)` on macOS).

pub mod gpu_kernels;
pub mod nvme_l4;
pub mod qbox;
pub mod turboquant;

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

pub use gpu_kernels::{
    HorizonAcceleratorInfo, HorizonQBoxAccelerator, QBOX_CUDA_PTX_SRC, QBOX_METAL_SHADER_SRC,
};
pub use nvme_l4::{
    DirectIoFile, DirectIoL4Archive, DirectIoMode, HorizonSessionManifest, L4QueryStats,
    RetrievedColdToken, DIRECT_IO_SECTOR_BYTES,
};
pub use qbox::{
    build_query_box, expand_neighbor_spans, f16_bits_to_f32, f32_to_f16_bits, fp16_scale_ceil,
    higham_f32_margin_coeff, pack_sound_envelope, quantize_token_i8, score_decode_boxes_cpu,
    score_qbox_prefill_cpu, select_top_boxes_hierarchical, split_decode_query, PackedKeyBoxes,
};
pub use turboquant::{
    polar_rotate_tile_64, polar_unrotate_tile_64, run_live_turboquant_benchmark,
    run_live_turboquant_benchmark_with_accel, PackedTurboQuantKeys, TurboQuantBenchReceipt,
    TurboQuantPrecision, TurboQuantPreparedQuery, TurboQuantProfileMetrics, TurboQuantTile,
    TurboQuantVector, TURBOQUANT_TILE,
};

/// Configuration for a HorizonKV `O(1)`-VRAM + Direct-IO NVMe `L4` attention session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonKvConfig {
    /// Tokens retained in the live GPU/RAM hot ring (`O(1)` VRAM budget).
    pub hot_ring_tokens: usize,
    /// Cold tokens paged in per active retrieval group on single-token decode.
    pub l4_top_tokens: usize,
    /// Level-1 `DC-Box` tokens per bounding box (`16` default).
    pub box_block_size: usize,
    /// Level-2 Super-Box aggregation factor (`64` Level-1 boxes per super-box).
    pub super_block_factor: usize,
    /// Candidate Level-1 boxes fetched via Direct-IO per refresh.
    pub box_top_blocks: usize,
    /// Contiguous left neighbor expansion around each top-k hit (`-1` default).
    pub expand_lo: isize,
    /// Contiguous right neighbor expansion around each top-k hit (`+4` default).
    pub expand_hi: isize,
    /// Refresh interval `ri`: reuse paged-in `L4` working set across decode steps for high tok/s.
    pub refresh_interval: usize,
    /// Enable OS Direct-IO zero-page-cache paging (`FILE_FLAG_NO_BUFFERING` / `fadvise` / `F_NOCACHE`).
    pub direct_io: bool,
    /// Prefer CUDA PTX / Metal GPU `QBox` scoring when available.
    pub prefer_gpu: bool,
}

impl Default for HorizonKvConfig {
    fn default() -> Self {
        Self {
            hot_ring_tokens: 512,
            l4_top_tokens: 256,
            box_block_size: 16,
            super_block_factor: 64,
            box_top_blocks: 48,
            expand_lo: -1,
            expand_hi: 4,
            refresh_interval: 32,
            direct_io: true,
            prefer_gpu: true,
        }
    }
}

/// Request to calculate exact analytical HorizonKV `O(1)` VRAM vs Stock KV memory savings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonKvPlanRequest {
    pub model_hint: String,
    pub context_tokens: usize,
    pub full_attn_layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub stock_kv_bytes_per_elem: usize,
    pub hot_ring_tokens: usize,
    pub l4_working_set_tokens: usize,
    pub box_block_size: usize,
    pub available_vram_mib: f64,
    pub nvme_free_gb: f64,
}

/// Exact analytical memory breakdown comparing Stock `O(T)` GPU KV vs HorizonKV `O(1)` GPU KV + NVMe `L4`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonKvMemoryPlan {
    pub model_hint: String,
    pub context_tokens: usize,
    pub full_attn_layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub stock_full_kv_mib: f64,
    pub stock_full_kv_gib: f64,
    pub horizon_hot_ring_mib: f64,
    pub horizon_working_set_mib: f64,
    pub horizon_total_active_gpu_kv_mib: f64,
    pub gpu_vram_saved_mib: f64,
    pub gpu_vram_saved_gib: f64,
    pub vram_compression_ratio_x: f64,
    pub persistent_host_l4_ram_bytes: u64,
    pub box_index_ram_mib: f64,
    pub nvme_l4_archive_gib: f64,
    pub fits_available_vram_stock: bool,
    pub fits_available_vram_horizon: bool,
    pub fits_nvme_free_space: bool,
    pub estimated_cold_resume_ms: f64,
    pub rationale: String,
}

/// Computes exact stock `O(T)` GPU KV memory vs HorizonKV `O(1)` active GPU KV + NVMe `L4` footprint.
pub fn plan_horizon_kv_memory(req: &HorizonKvPlanRequest) -> HorizonKvMemoryPlan {
    let layers = req.full_attn_layers.max(1) as f64;
    let kv_heads = req.kv_heads.max(1) as f64;
    let head_dim = req.head_dim.max(16) as f64;
    let ctx = req.context_tokens.max(1) as f64;
    let stock_bpe = req.stock_kv_bytes_per_elem.clamp(1, 4) as f64;
    let hot_toks = req.hot_ring_tokens.clamp(64, 16_384) as f64;
    let work_toks = req.l4_working_set_tokens.clamp(64, 8_192) as f64;
    let blk = req.box_block_size.clamp(4, 128) as f64;

    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    // 2 tensors (K + V) * layers * kv_heads * head_dim * tokens * bytes_per_elem
    let stock_bytes = 2.0 * layers * kv_heads * head_dim * ctx * stock_bpe;
    let hot_bytes = 2.0 * layers * kv_heads * head_dim * hot_toks.min(ctx) * 2.0; // fp16/bf16 hot ring
    let work_bytes = 2.0 * layers * kv_heads * head_dim * work_toks.min(ctx) * 2.0;
    let total_active_gpu_bytes = hot_bytes + work_bytes;

    // Cold NVMe L4 int8 archive: (2*D + 4) bytes per token per KV head per layer (padded to 4K sectors)
    let cold_toks = (ctx - hot_toks).max(0.0);
    let blk_payload = blk * (2.0 * head_dim + 4.0);
    let blk_stride = (blk_payload / 4096.0).ceil() * 4096.0;
    let num_boxes_per_group = (cold_toks / blk).ceil();
    let nvme_bytes = layers * kv_heads * num_boxes_per_group * blk_stride;

    // Compact Level-1 + Level-2 DC-Box index (2*D + 6 bytes per Level-1 box)
    let box_index_bytes = layers * kv_heads * num_boxes_per_group * (2.0 * head_dim + 6.0);

    let stock_mib = stock_bytes / MIB;
    let stock_gib = stock_bytes / GIB;
    let hot_mib = hot_bytes / MIB;
    let work_mib = work_bytes / MIB;
    let active_mib = total_active_gpu_bytes / MIB;
    let saved_mib = (stock_mib - active_mib).max(0.0);
    let saved_gib = saved_mib / 1024.0;
    let ratio_x = if active_mib > 0.0 {
        stock_mib / active_mib
    } else {
        1.0
    };
    let nvme_gib = nvme_bytes / GIB;
    let box_ram_mib = box_index_bytes / MIB;

    // Cold-resume loads only meta.json + kv.box at ~2.5 GB/s sequential NVMe + builds L2 super-boxes
    let est_reload_ms = ((box_index_bytes / (2.5 * GIB)) * 1_000.0 + 12.0).max(5.0);

    let fits_stock = req.available_vram_mib <= 0.0 || stock_mib <= req.available_vram_mib;
    let fits_horizon = req.available_vram_mib <= 0.0 || active_mib <= req.available_vram_mib;
    let fits_nvme = req.nvme_free_gb <= 0.0 || nvme_gib <= req.nvme_free_gb * 0.85;

    let rationale = format!(
        "HorizonKV keeps active full-attention GPU KV flat at {:.1} MiB ({:.1} MiB hot ring + {:.1} MiB L4 working set) vs {:.2} GiB stock ({:.1}x reduction, {:.2} GiB VRAM freed) at {} tokens; cold int8 archive uses {:.2} GiB NVMe Direct-IO with 0 B persistent Host L4 page cache and ~{:.0} ms cold resume.",
        active_mib,
        hot_mib,
        work_mib,
        stock_gib,
        ratio_x,
        saved_gib,
        req.context_tokens,
        nvme_gib,
        est_reload_ms
    );

    HorizonKvMemoryPlan {
        model_hint: req.model_hint.clone(),
        context_tokens: req.context_tokens,
        full_attn_layers: req.full_attn_layers,
        kv_heads: req.kv_heads,
        head_dim: req.head_dim,
        stock_full_kv_mib: (stock_mib * 100.0).round() / 100.0,
        stock_full_kv_gib: (stock_gib * 100.0).round() / 100.0,
        horizon_hot_ring_mib: (hot_mib * 100.0).round() / 100.0,
        horizon_working_set_mib: (work_mib * 100.0).round() / 100.0,
        horizon_total_active_gpu_kv_mib: (active_mib * 100.0).round() / 100.0,
        gpu_vram_saved_mib: (saved_mib * 100.0).round() / 100.0,
        gpu_vram_saved_gib: (saved_gib * 100.0).round() / 100.0,
        vram_compression_ratio_x: (ratio_x * 10.0).round() / 10.0,
        persistent_host_l4_ram_bytes: 0,
        box_index_ram_mib: (box_ram_mib * 100.0).round() / 100.0,
        nvme_l4_archive_gib: (nvme_gib * 100.0).round() / 100.0,
        fits_available_vram_stock: fits_stock,
        fits_available_vram_horizon: fits_horizon,
        fits_nvme_free_space: fits_nvme,
        estimated_cold_resume_ms: (est_reload_ms * 10.0).round() / 10.0,
        rationale,
    }
}

/// Real measured receipt from a live HorizonKV Direct-IO NVMe + CUDA PTX / Rust benchmark run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonKvBenchReceipt {
    pub ok: bool,
    pub session_id: String,
    pub tokens_archived: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub num_boxes: usize,
    pub num_super_boxes: usize,
    pub needles_planted: usize,
    pub needles_recalled: usize,
    pub recall_pct: f64,
    pub soundness_checks: usize,
    pub soundness_violations: usize,
    pub direct_io_mode: String,
    pub accelerator: HorizonAcceleratorInfo,
    pub archive_write_ms: f64,
    pub archive_write_mb_s: f64,
    pub nvme_archive_mib: f64,
    pub box_index_ram_mib: f64,
    pub save_session_ms: f64,
    pub cold_resume_ms: f64,
    pub avg_qbox_score_us: f64,
    pub avg_nvme_read_us: f64,
    pub avg_total_query_ms: f64,
    pub completed_at_utc: String,
}

/// Deterministic fast PRNG (SplitMix64) for reproducible live needle-in-a-haystack verification
/// without pulling in extra dependencies.
struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_unit_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        ((bits as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

/// Execute a LIVE hardware HorizonKV verification benchmark on real NVMe Direct-IO + CUDA PTX / CPU:
/// 1. Streams `num_tokens` synthetic KV vectors with `num_needles` orthogonal high-signal needles
///    distributed from 5% to 95% depth into a real `DirectIoL4Archive`.
/// 2. Persists the immutable session (`.blk` + `.box` + BLAKE3 `meta.json`).
/// 3. Drops the in-memory archive and cold-resumes it from NVMe, measuring exact reload latency.
/// 4. Queries every planted needle through the active accelerator (CUDA PTX / CPU SIMD), asserting:
///    - **0 IEEE-754 upper-bound soundness violations** (`UB >= exact_dot`)
///    - **100% needle-in-a-haystack recall** across the entire archive depth!
///
/// Uses a caller-supplied (e.g. cached) `HorizonQBoxAccelerator` to avoid repeated CUDA module
/// reloads across back-to-back runs.
#[allow(clippy::too_many_arguments)]
pub fn run_live_horizon_kv_benchmark_with_accel(
    accel: &mut HorizonQBoxAccelerator,
    sessions_root: &Path,
    session_id: &str,
    num_tokens: usize,
    head_dim: usize,
    block_size: usize,
    num_needles: usize,
    direct_io: bool,
    keep_session: bool,
) -> Result<HorizonKvBenchReceipt, String> {
    let n_toks = num_tokens.clamp(512, 1_048_576);
    let d = head_dim.clamp(32, 256);
    let blk = block_size.clamp(8, 64);
    let n_needles = num_needles.clamp(4, 32);

    let session_dir = sessions_root.join(session_id);
    if session_dir.exists() {
        let _ = std::fs::remove_dir_all(&session_dir);
    }

    let mut rng = SplitMix64(0x2026_1227_5255_5354);

    // Pick evenly spaced needle positions across [5% .. 95%] depth.
    let mut needle_positions: Vec<usize> = Vec::with_capacity(n_needles);
    let mut needle_keys: Vec<Vec<f32>> = Vec::with_capacity(n_needles);
    for i in 0..n_needles {
        let frac = 0.05 + 0.90 * ((i as f64) / ((n_needles.saturating_sub(1).max(1)) as f64));
        let pos = ((n_toks as f64) * frac) as usize;
        let pos = pos.min(n_toks.saturating_sub(1));
        needle_positions.push(pos);
        // Generate distinct normalized directional needle keys (magnitude ~3.5x background noise).
        let mut nk = vec![0.0f32; d];
        let mut sq = 0.0f32;
        for val in &mut nk {
            let x = rng.next_unit_f32();
            *val = x;
            sq += x * x;
        }
        let inv = 4.5 / sq.sqrt().max(1e-6);
        for val in &mut nk {
            *val *= inv;
        }
        needle_keys.push(nk);
    }

    let mut archive = DirectIoL4Archive::create(
        &session_dir,
        session_id,
        "horizonkv-live-verify",
        d,
        blk,
        64,
        direct_io,
    )?;

    // Stream in 4,096-token prefill chunks through Rayon-parallel `push_tokens_batch`, timing
    // strictly the real HorizonKV quantize + DC-Box + Direct-IO NVMe archival pipeline.
    let chunk_toks = 4_096usize.min(n_toks);
    let mut k_chunk = vec![0.0f32; chunk_toks * d];
    let mut v_chunk = vec![0.0f32; chunk_toks * d];
    let mut next_needle = 0usize;
    let mut pos = 0usize;
    let mut write_ms = 0.0f64;
    while pos < n_toks {
        let cur = chunk_toks.min(n_toks - pos);
        for local in 0..cur {
            let gpos = pos + local;
            let k_dst = &mut k_chunk[local * d..(local + 1) * d];
            let v_dst = &mut v_chunk[local * d..(local + 1) * d];
            if next_needle < n_needles && gpos == needle_positions[next_needle] {
                k_dst.copy_from_slice(&needle_keys[next_needle]);
                for (j, slot) in v_dst.iter_mut().enumerate() {
                    *slot = ((next_needle + 1) as f32) * 0.1 + (j as f32) * 0.001;
                }
                next_needle += 1;
            } else {
                for slot in k_dst.iter_mut() {
                    *slot = rng.next_unit_f32() * 0.45;
                }
                for slot in v_dst.iter_mut() {
                    *slot = rng.next_unit_f32() * 0.25;
                }
            }
        }
        let t_chunk = Instant::now();
        archive.push_tokens_batch(&k_chunk[..cur * d], &v_chunk[..cur * d])?;
        write_ms += t_chunk.elapsed().as_secs_f64() * 1_000.0;
        pos += cur;
    }
    {
        let t_flush = Instant::now();
        archive.flush_write_buffer()?;
        write_ms += t_flush.elapsed().as_secs_f64() * 1_000.0;
    }
    let nvme_written = archive.total_nvme_bytes_written;
    let direct_mode_str = archive.direct_io_mode().as_str().to_string();

    let t_save = Instant::now();
    let manifest = archive.save_session()?;
    let save_ms = t_save.elapsed().as_secs_f64() * 1_000.0;
    drop(archive);

    // Cold-resume from NVMe (proving instant session persistence across process restarts!).
    let (mut resumed, _loaded_manifest, cold_resume_ms) =
        DirectIoL4Archive::load_session(&session_dir, direct_io)?;

    let mut recalled = 0usize;
    let mut soundness_checks = 0usize;
    let mut soundness_violations = 0usize;
    let mut total_score_us = 0.0f64;
    let mut total_nvme_us = 0.0f64;
    let mut total_query_ms = 0.0f64;

    for (i, &target_pos) in needle_positions.iter().enumerate() {
        let q = &needle_keys[i];
        // Direct IEEE-754 soundness verification on the target needle's box!
        let target_box = target_pos / blk;
        let (all_ubs, _) = accel.score_decode(
            q,
            &resumed.boxes.b_min,
            &resumed.boxes.b_max,
            &resumed.boxes.b_scale_f32,
            &resumed.boxes.b_l2_env,
            d,
        );
        if target_box < all_ubs.len() {
            // Re-quantize the needle key identically to what was stored on disk to compute exact stored dot.
            let mut kq = vec![0i8; d];
            let ks_bits = quantize_token_i8(q, &mut kq);
            let ks = f16_bits_to_f32(ks_bits);
            let exact_dot: f32 = q
                .iter()
                .zip(&kq)
                .map(|(&qv, &kv)| qv * f32::from(kv) * ks)
                .sum();
            soundness_checks += 1;
            if all_ubs[target_box] < exact_dot {
                soundness_violations += 1;
            }
        }

        let t_q = Instant::now();
        let mut gpu_cb = |qv: &[f32],
                          bm: &[i8],
                          bx: &[i8],
                          bs: &[f32],
                          be: &[f32],
                          hd: usize| {
            Some(accel.score_decode(qv, bm, bx, bs, be, hd))
        };
        let (hits, stats) =
            resumed.query_top_tokens(q, 32, 64, -1, 4, Some(&mut gpu_cb))?;
        let q_ms = t_q.elapsed().as_secs_f64() * 1_000.0;
        total_query_ms += q_ms;
        total_score_us += stats.qbox_score_us;
        total_nvme_us += stats.nvme_read_us;
        if hits.iter().any(|tok| tok.token_pos == target_pos) {
            recalled += 1;
        }
    }

    let avg_accel_score_us = total_score_us / (n_needles as f64);

    let nvme_mib = (manifest.blk_bytes as f64) / (1024.0 * 1024.0);
    let box_ram_mib = (resumed.boxes.index_ram_bytes() as f64) / (1024.0 * 1024.0);
    let write_mb_s = if write_ms > 0.0 {
        ((nvme_written as f64) / (1024.0 * 1024.0)) / (write_ms / 1_000.0)
    } else {
        0.0
    };
    let num_boxes = resumed.boxes.num_boxes;
    let num_super_boxes = resumed.boxes.num_super_boxes;
    let accel_info = accel.info().clone();

    drop(resumed);
    if !keep_session {
        let _ = std::fs::remove_dir_all(&session_dir);
    }

    let recall_pct = ((recalled as f64) / (n_needles as f64)) * 100.0;
    let ok = recalled == n_needles && soundness_violations == 0;

    Ok(HorizonKvBenchReceipt {
        ok,
        session_id: session_id.to_string(),
        tokens_archived: n_toks,
        head_dim: d,
        block_size: blk,
        num_boxes,
        num_super_boxes,
        needles_planted: n_needles,
        needles_recalled: recalled,
        recall_pct: (recall_pct * 10.0).round() / 10.0,
        soundness_checks,
        soundness_violations,
        direct_io_mode: direct_mode_str,
        accelerator: accel_info,
        archive_write_ms: (write_ms * 10.0).round() / 10.0,
        archive_write_mb_s: (write_mb_s * 10.0).round() / 10.0,
        nvme_archive_mib: (nvme_mib * 100.0).round() / 100.0,
        box_index_ram_mib: (box_ram_mib * 100.0).round() / 100.0,
        save_session_ms: (save_ms * 10.0).round() / 10.0,
        cold_resume_ms: (cold_resume_ms * 10.0).round() / 10.0,
        avg_qbox_score_us: (avg_accel_score_us * 10.0).round() / 10.0,
        avg_nvme_read_us: ((total_nvme_us / n_needles as f64) * 10.0).round() / 10.0,
        avg_total_query_ms: ((total_query_ms / n_needles as f64) * 100.0).round() / 100.0,
        completed_at_utc: crate::utc_now(),
    })
}

/// Convenience wrapper that auto-detects the active `HorizonQBoxAccelerator` and executes the live benchmark.
#[allow(clippy::too_many_arguments)]
pub fn run_live_horizon_kv_benchmark(
    sessions_root: &Path,
    session_id: &str,
    num_tokens: usize,
    head_dim: usize,
    block_size: usize,
    num_needles: usize,
    direct_io: bool,
    prefer_gpu: bool,
    keep_session: bool,
) -> Result<HorizonKvBenchReceipt, String> {
    let mut accel = HorizonQBoxAccelerator::auto_detect(prefer_gpu);
    run_live_horizon_kv_benchmark_with_accel(
        &mut accel,
        sessions_root,
        session_id,
        num_tokens,
        head_dim,
        block_size,
        num_needles,
        direct_io,
        keep_session,
    )
}

/// List all valid persisted HorizonKV cold-resume sessions under `sessions_root`.
pub fn list_persisted_horizon_sessions(sessions_root: &Path) -> Vec<HorizonSessionManifest> {
    let Ok(entries) = std::fs::read_dir(sessions_root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        let meta_path = p.join("meta.json");
        if let Ok(raw) = std::fs::read_to_string(&meta_path) {
            if let Ok(manifest) = serde_json::from_str::<HorizonSessionManifest>(&raw) {
                out.push(manifest);
            }
        }
    }
    out.sort_by(|a, b| b.created_at_utc.cmp(&a.created_at_utc));
    out
}

/// Safely delete one persisted HorizonKV cold-resume session by validated `session_id` (no traversal).
pub fn delete_persisted_horizon_session(
    sessions_root: &Path,
    session_id: &str,
) -> Result<bool, String> {
    let trimmed = session_id.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.chars().any(|c| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')))
    {
        return Err("Invalid HorizonKV session_id".into());
    }
    let dir: PathBuf = sessions_root.join(trimmed);
    if !dir.is_dir() {
        return Ok(false);
    }
    std::fs::remove_dir_all(&dir)
        .map_err(|e| format!("Failed deleting HorizonKV session '{trimmed}': {e}"))?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_scale_ceil_is_strictly_sound_across_dynamic_range() {
        for exp in -24..=14 {
            let base = (2.0f32).powi(exp);
            for mult in [0.99f32, 1.0, 1.0001, 1.5, std::f32::consts::PI, 126.9, 127.0, 127.1] {
                let amax = base * mult;
                if amax > 65504.0 * 127.0 {
                    continue;
                }
                let bits = fp16_scale_ceil(amax);
                let s32 = f16_bits_to_f32(bits);
                let s64 = f64::from(s32);
                assert!(
                    s32 * 127.0 >= amax && s64 * 127.0 >= f64::from(amax),
                    "fp16_scale_ceil unsound for amax={amax}: s32={s32}"
                );
            }
        }
    }

    #[test]
    fn qbox_decode_and_prefill_bounds_hold_with_zero_violations_across_all_9_sign_zones() {
        let d = 128usize;
        let blk = 16usize;
        let n_boxes = 64usize;
        let mut rng = SplitMix64(0xDEAD_BEEF_CAFE_1234);
        let mut boxes = PackedKeyBoxes::new(d, blk, 16);
        let mut all_k_stored: Vec<Vec<f32>> = Vec::with_capacity(n_boxes * blk);

        for _ in 0..n_boxes {
            let mut k_i8 = vec![0i8; blk * d];
            let mut k_sc = vec![0u16; blk];
            for t in 0..blk {
                let raw: Vec<f32> = (0..d).map(|_| rng.next_unit_f32() * 3.0).collect();
                let s_bits = quantize_token_i8(&raw, &mut k_i8[t * d..(t + 1) * d]);
                k_sc[t] = s_bits;
                let s = f16_bits_to_f32(s_bits);
                let deq: Vec<f32> = k_i8[t * d..(t + 1) * d]
                    .iter()
                    .map(|&v| f32::from(v) * s)
                    .collect();
                all_k_stored.push(deq);
            }
            boxes.push_box_from_i8(&k_i8, &k_sc).unwrap();
        }

        // Verify single-token decode UB >= exact dot across 32 random queries x 1,024 keys = 32,768 pairs
        for _ in 0..32 {
            let q: Vec<f32> = (0..d).map(|_| rng.next_unit_f32() * 2.5).collect();
            let (ubs, _mids) = score_decode_boxes_cpu(
                &q,
                &boxes.b_min,
                &boxes.b_max,
                &boxes.b_scale_f32,
                &boxes.b_l2_env,
                d,
                0,
                n_boxes,
            );
            for b in 0..n_boxes {
                for t in 0..blk {
                    let exact: f32 = q
                        .iter()
                        .zip(&all_k_stored[b * blk + t])
                        .map(|(&a, &c)| a * c)
                        .sum();
                    assert!(
                        ubs[b] >= exact,
                        "Decode UB violated at box {b} tok {t}: ub={} < exact={}",
                        ubs[b],
                        exact
                    );
                }
            }
        }

        // Verify double-sided prefill QBox UB >= exact dot across 16-query chunk x 1,024 keys
        let mut q_chunk = Vec::with_capacity(16 * d);
        for _ in 0..(16 * d) {
            q_chunk.push(rng.next_unit_f32() * 2.5);
        }
        let (q_lo, q_hi) = build_query_box(&q_chunk, d).unwrap();
        let prefill_ubs = score_qbox_prefill_cpu(
            &q_lo,
            &q_hi,
            &boxes.b_min,
            &boxes.b_max,
            &boxes.b_scale_f32,
            &boxes.b_l2_env,
            d,
            n_boxes,
        );
        for b in 0..n_boxes {
            for qt in q_chunk.chunks_exact(d) {
                for t in 0..blk {
                    let exact: f32 = qt
                        .iter()
                        .zip(&all_k_stored[b * blk + t])
                        .map(|(&a, &c)| a * c)
                        .sum();
                    assert!(
                        prefill_ubs[b] >= exact,
                        "Prefill QBox UB violated at box {b}: ub={} < exact={}",
                        prefill_ubs[b],
                        exact
                    );
                }
            }
        }
    }

    #[test]
    fn live_direct_io_l4_needle_recall_and_cold_resume_pass_100_percent() {
        let tmp_root = std::env::temp_dir().join(format!(
            "rustmesh_hkv_unit_{}",
            std::process::id()
        ));
        let receipt = run_live_horizon_kv_benchmark(
            &tmp_root,
            "unit-needle-4k",
            4_096,
            128,
            16,
            8,
            true,
            true,
            true,
        )
        .expect("live HorizonKV benchmark must succeed");
        assert!(receipt.ok, "receipt failed: {receipt:?}");
        assert_eq!(receipt.needles_recalled, 8);
        assert_eq!(receipt.soundness_violations, 0);
        assert_eq!(receipt.tokens_archived, 4_096);

        let sessions = list_persisted_horizon_sessions(&tmp_root);
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].session_id, "unit-needle-4k");
        assert!(delete_persisted_horizon_session(&tmp_root, "unit-needle-4k").unwrap());
        assert!(list_persisted_horizon_sessions(&tmp_root).is_empty());
        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn horizon_memory_planner_reproduces_1m_vram_savings_accurately() {
        let plan = plan_horizon_kv_memory(&HorizonKvPlanRequest {
            model_hint: "35b-hybrid-10-full-attn".into(),
            context_tokens: 1_048_576,
            full_attn_layers: 10,
            kv_heads: 4,
            head_dim: 128,
            stock_kv_bytes_per_elem: 2,
            hot_ring_tokens: 512,
            l4_working_set_tokens: 2048,
            box_block_size: 16,
            available_vram_mib: 6_144.0,
            nvme_free_gb: 200.0,
        });
        // 10 layers * 4 kv_heads * 128 dim * 2 (K+V) * 2 B * 1,048,576 = 20.00 GiB stock
        assert!((plan.stock_full_kv_gib - 20.0).abs() < 0.05);
        assert!(plan.horizon_total_active_gpu_kv_mib < 60.0);
        assert!(plan.vram_compression_ratio_x > 350.0);
        assert_eq!(plan.persistent_host_l4_ram_bytes, 0);
        assert!(!plan.fits_available_vram_stock);
        assert!(plan.fits_available_vram_horizon);
    }

    #[test]
    fn gpu_ptx_decode_and_prefill_match_cpu_reference_on_512_boxes() {
        let d = 128usize;
        let blk = 16usize;
        let n_boxes = 512usize; // Above the 256-box GPU dispatch threshold
        let mut rng = SplitMix64(0xCAFE_BABE_1337_9999);
        let mut boxes = PackedKeyBoxes::new(d, blk, 64);
        for _ in 0..n_boxes {
            let mut k_i8 = vec![0i8; blk * d];
            let mut k_sc = vec![0u16; blk];
            for t in 0..blk {
                let raw: Vec<f32> = (0..d).map(|_| rng.next_unit_f32() * 2.0).collect();
                k_sc[t] = quantize_token_i8(&raw, &mut k_i8[t * d..(t + 1) * d]);
            }
            boxes.push_box_from_i8(&k_i8, &k_sc).unwrap();
        }
        let mut accel = HorizonQBoxAccelerator::auto_detect(true);
        let q: Vec<f32> = (0..d).map(|_| rng.next_unit_f32() * 1.8).collect();
        let (cpu_ub, cpu_mid) = score_decode_boxes_cpu(
            &q,
            &boxes.b_min,
            &boxes.b_max,
            &boxes.b_scale_f32,
            &boxes.b_l2_env,
            d,
            0,
            n_boxes,
        );
        let (acc_ub, acc_mid) = accel.score_decode(
            &q,
            &boxes.b_min,
            &boxes.b_max,
            &boxes.b_scale_f32,
            &boxes.b_l2_env,
            d,
        );
        for i in 0..n_boxes {
            assert!((cpu_ub[i] - acc_ub[i]).abs() < 1e-3, "decode ub mismatch at {i}");
            assert!((cpu_mid[i] - acc_mid[i]).abs() < 1e-3, "decode mid mismatch at {i}");
        }

        let q_chunk: Vec<f32> = (0..(16 * d)).map(|_| rng.next_unit_f32() * 1.8).collect();
        let (q_lo, q_hi) = build_query_box(&q_chunk, d).unwrap();
        let cpu_pre = score_qbox_prefill_cpu(
            &q_lo,
            &q_hi,
            &boxes.b_min,
            &boxes.b_max,
            &boxes.b_scale_f32,
            &boxes.b_l2_env,
            d,
            n_boxes,
        );
        let acc_pre = accel.score_prefill(
            &q_lo,
            &q_hi,
            &boxes.b_min,
            &boxes.b_max,
            &boxes.b_scale_f32,
            &boxes.b_l2_env,
            d,
        );
        for i in 0..n_boxes {
            assert!(
                (cpu_pre[i] - acc_pre[i]).abs() < 2e-3,
                "prefill ub mismatch at {i}: cpu={} acc={}",
                cpu_pre[i],
                acc_pre[i]
            );
        }
    }
}
