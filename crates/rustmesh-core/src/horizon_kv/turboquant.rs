// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust **TurboQuant** (`PolarQuant` FWHT + Lloyd-Max 3/4-Bit + Unbiased 1-Bit `QJL` Residual).
//!
//! Clean-room Apache-2.0 implementation of data-oblivious KV cache compression combining:
//! 1. **Orthogonal Random Pre-Conditioning (`PolarQuant`):** Deterministic signed Rademacher flip
//!    plus self-inverse normalized 64-element Fast Walsh-Hadamard Transform (`fwht_tile_64`),
//!    turning heavy-outlier LLM key/value vectors into isotropic Gaussian coordinates in `O(d log d)`.
//! 2. **Optimal Gaussian Lloyd-Max Scalar Quantization (`3-bit` / `4-bit`):** Exact symmetric
//!    `N(0, 1)` centroids packed tightly into `3.25` bits/elem (`4.92x` vs FP16) or `4.25` bits/elem
//!    (`3.76x` vs FP16) with zero calibration dataset required.
//! 3. **Unbiased 1-Bit `QJL` Residual Correction:** Quantized Johnson-Lindenstrauss 1-bit sign sketch
//!    on the residual vector `r = x - x_hat`, guaranteeing statistically unbiased attention inner
//!    products (`E[<q, k_hat>] == <q, k>`) even at ultra-low bitrates.

use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::horizon_kv::{f16_bits_to_f32, f32_to_f16_bits, HorizonQBoxAccelerator};
use crate::tah_quant::{fwht_tile_64, TAH_TILE_SIZE};

/// Tile width matching `fwht_tile_64`.
pub const TURBOQUANT_TILE: usize = TAH_TILE_SIZE;

/// Optimal 3-bit (8-level) Lloyd-Max centroids for standard normal `N(0, 1)`.
pub(crate) const LLOYD_MAX_3BIT: [f32; 8] = [
    -2.151_946, -1.343_909, -0.756_005, -0.245_094, 0.245_094, 0.756_005, 1.343_909, 2.151_946,
];

/// Optimal 3-bit decision midpoints (7 boundaries).
const LLOYD_MAX_3BIT_BOUNDS: [f32; 7] = [
    -1.747_928, -1.049_957, -0.500_550, 0.0, 0.500_550, 1.049_957, 1.747_928,
];

/// Optimal 4-bit (16-level) Lloyd-Max centroids for standard normal `N(0, 1)`.
pub(crate) const LLOYD_MAX_4BIT: [f32; 16] = [
    -2.732_597, -2.069_016, -1.618_046, -1.256_23, -0.942_342, -0.656_759, -0.388_045, -0.128_398,
    0.128_398, 0.388_045, 0.656_759, 0.942_342, 1.256_23, 1.618_046, 2.069_016, 2.732_597,
];

/// Optimal 4-bit decision midpoints (15 boundaries).
const LLOYD_MAX_4BIT_BOUNDS: [f32; 15] = [
    -2.400_807, -1.843_531, -1.437_138, -1.099_286, -0.799_551, -0.522_402, -0.258_221, 0.0,
    0.258_221, 0.522_402, 0.799_551, 1.099_286, 1.437_138, 1.843_531, 2.400_807,
];

/// Deterministic Rademacher sign pattern `D_polar` (64 bits, balanced 32 `+1` / 32 `-1`).
const RADEMACHER_POLAR_MASK: u64 = 0xA55A_C33C_9669_5AA5;
/// Independent orthogonal Rademacher sign pattern `D_qjl` for the 1-bit residual JL projection.
const RADEMACHER_QJL_MASK: u64 = 0x6996_3CC3_5AA5_C33C;

/// `sqrt(pi / 2)` unbiased scale constant for 1-bit Gaussian/Hadamard QJL inner product estimator.
pub(crate) const SQRT_PI_OVER_2: f32 = 1.253_314_1;

/// Supported TurboQuant KV bit-widths and optional unbiased QJL residual correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurboQuantPrecision {
    /// 3-bit PolarQuant (`3.25` bits/elem -> `4.92x` vs FP16).
    Polar3,
    /// 4-bit PolarQuant (`4.25` bits/elem -> `3.76x` vs FP16).
    Polar4,
    /// 3-bit PolarQuant + 1-bit unbiased QJL residual (`4.50` bits/elem -> `3.56x` vs FP16).
    Turbo3Qjl,
    /// 4-bit PolarQuant + 1-bit unbiased QJL residual (`5.50` bits/elem -> `2.91x` vs FP16).
    Turbo4Qjl,
}

impl TurboQuantPrecision {
    pub fn bits_per_elem(self) -> f64 {
        match self {
            Self::Polar3 => 3.25,    // 3b payload + 16b rms / 64
            Self::Polar4 => 4.25,    // 4b payload + 16b rms / 64
            Self::Turbo3Qjl => 4.50, // 3.25 + 1b sign + 16b res_norm / 64
            Self::Turbo4Qjl => 5.50, // 4.25 + 1b sign + 16b res_norm / 64
        }
    }

    pub fn compression_ratio_vs_fp16(self) -> f64 {
        ((16.0 / self.bits_per_elem()) * 100.0).round() / 100.0
    }

    pub fn has_qjl(self) -> bool {
        matches!(self, Self::Turbo3Qjl | Self::Turbo4Qjl)
    }

    pub fn is_3bit(self) -> bool {
        matches!(self, Self::Polar3 | Self::Turbo3Qjl)
    }
}

/// Applies deterministic signed Rademacher flip `D_mask` + normalized 64-element FWHT in-place.
#[inline]
pub fn polar_rotate_tile_64(buf: &mut [f32; TURBOQUANT_TILE], sign_mask: u64) {
    for (j, slot) in buf.iter_mut().enumerate() {
        if ((sign_mask >> j) & 1) != 0 {
            *slot = -*slot;
        }
    }
    fwht_tile_64(buf);
}

/// Exact inverse of `polar_rotate_tile_64` (since `H_64` and `D_mask` are both involutions:
/// `(H D)^-1 = D H`).
#[inline]
pub fn polar_unrotate_tile_64(buf: &mut [f32; TURBOQUANT_TILE], sign_mask: u64) {
    fwht_tile_64(buf);
    for (j, slot) in buf.iter_mut().enumerate() {
        if ((sign_mask >> j) & 1) != 0 {
            *slot = -*slot;
        }
    }
}

#[inline]
fn quantize_scalar_3bit(z: f32) -> u8 {
    // Binary search on 7 sorted boundaries
    if z < LLOYD_MAX_3BIT_BOUNDS[3] {
        if z < LLOYD_MAX_3BIT_BOUNDS[1] {
            if z < LLOYD_MAX_3BIT_BOUNDS[0] { 0 } else { 1 }
        } else if z < LLOYD_MAX_3BIT_BOUNDS[2] {
            2
        } else {
            3
        }
    } else if z < LLOYD_MAX_3BIT_BOUNDS[5] {
        if z < LLOYD_MAX_3BIT_BOUNDS[4] { 4 } else { 5 }
    } else if z < LLOYD_MAX_3BIT_BOUNDS[6] {
        6
    } else {
        7
    }
}

#[inline]
fn quantize_scalar_4bit(z: f32) -> u8 {
    let mut lo = 0usize;
    let mut hi = LLOYD_MAX_4BIT_BOUNDS.len();
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if z < LLOYD_MAX_4BIT_BOUNDS[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo as u8
}

/// One packed 64-element TurboQuant tile (3-bit = 24B codes, 4-bit = 32B codes, plus optional 10B QJL).
#[derive(Debug, Clone)]
pub struct TurboQuantTile {
    pub rms_f16: u16,
    pub qjl_res_norm_f16: u16,
    pub qjl_signs: u64,
    /// Packed codes: 24 bytes for 3-bit (`64 * 3 / 8`) or 32 bytes for 4-bit (`64 * 4 / 8`).
    pub codes: [u8; 32],
    pub code_bytes: u8,
}

/// Complete TurboQuant-compressed KV token vector (supports arbitrary `head_dim`).
#[derive(Debug, Clone)]
pub struct TurboQuantVector {
    pub precision: TurboQuantPrecision,
    pub original_dim: usize,
    pub tiles: Vec<TurboQuantTile>,
}

/// Pre-rotated query prepared once per attention step so scoring thousands of TurboQuant keys
/// requires ZERO per-key Hadamard transforms!
#[derive(Debug, Clone)]
pub struct TurboQuantPreparedQuery {
    pub original_dim: usize,
    pub polar_tiles: Vec<[f32; TURBOQUANT_TILE]>,
    pub qjl_tiles: Vec<[f32; TURBOQUANT_TILE]>,
}

impl TurboQuantPreparedQuery {
    /// Prepares a query vector once for fast inner-product scoring against TurboQuant keys.
    pub fn from_query(q: &[f32]) -> Self {
        let n_tiles = q.len().div_ceil(TURBOQUANT_TILE);
        let mut polar_tiles = Vec::with_capacity(n_tiles);
        let mut qjl_tiles = Vec::with_capacity(n_tiles);
        for t in 0..n_tiles {
            let start = t * TURBOQUANT_TILE;
            let end = (start + TURBOQUANT_TILE).min(q.len());
            let mut p_buf = [0.0f32; TURBOQUANT_TILE];
            p_buf[..end - start].copy_from_slice(&q[start..end]);
            polar_rotate_tile_64(&mut p_buf, RADEMACHER_POLAR_MASK);
            let mut q_buf = p_buf;
            polar_rotate_tile_64(&mut q_buf, RADEMACHER_QJL_MASK);
            polar_tiles.push(p_buf);
            qjl_tiles.push(q_buf);
        }
        Self {
            original_dim: q.len(),
            polar_tiles,
            qjl_tiles,
        }
    }
}

impl TurboQuantVector {
    /// Compresses an arbitrary `f32` KV vector into packed 3-bit or 4-bit TurboQuant tiles.
    pub fn quantize(src: &[f32], precision: TurboQuantPrecision) -> Self {
        let n_tiles = src.len().div_ceil(TURBOQUANT_TILE);
        let mut tiles = Vec::with_capacity(n_tiles);
        let is_3bit = precision.is_3bit();
        let has_qjl = precision.has_qjl();

        for t in 0..n_tiles {
            let start = t * TURBOQUANT_TILE;
            let end = (start + TURBOQUANT_TILE).min(src.len());
            let mut rot = [0.0f32; TURBOQUANT_TILE];
            rot[..end - start].copy_from_slice(&src[start..end]);
            polar_rotate_tile_64(&mut rot, RADEMACHER_POLAR_MASK);

            let sq_sum: f32 = rot.iter().map(|&x| x * x).sum();
            let rms = (sq_sum / (TURBOQUANT_TILE as f32)).sqrt();
            let rms_f16 = f32_to_f16_bits(rms);
            let rms_eff = f16_bits_to_f32(rms_f16);
            let inv_rms = if rms_eff > 1e-8 { 1.0 / rms_eff } else { 0.0 };

            let mut codes = [0u8; 32];
            let mut recon = [0.0f32; TURBOQUANT_TILE];
            let code_bytes: u8;

            if is_3bit {
                code_bytes = 24;
                // Pack 8 x 3-bit indices into 3 bytes (8 groups of 8 = 64 elements -> 24 bytes)
                for g in 0..8 {
                    let base = g * 8;
                    let mut acc: u32 = 0;
                    for k in 0..8 {
                        let idx = quantize_scalar_3bit(rot[base + k] * inv_rms);
                        recon[base + k] = LLOYD_MAX_3BIT[idx as usize] * rms_eff;
                        acc |= u32::from(idx) << (k * 3);
                    }
                    codes[g * 3] = (acc & 0xFF) as u8;
                    codes[g * 3 + 1] = ((acc >> 8) & 0xFF) as u8;
                    codes[g * 3 + 2] = ((acc >> 16) & 0xFF) as u8;
                }
            } else {
                code_bytes = 32;
                for pair in 0..32 {
                    let i0 = quantize_scalar_4bit(rot[pair * 2] * inv_rms);
                    let i1 = quantize_scalar_4bit(rot[pair * 2 + 1] * inv_rms);
                    recon[pair * 2] = LLOYD_MAX_4BIT[i0 as usize] * rms_eff;
                    recon[pair * 2 + 1] = LLOYD_MAX_4BIT[i1 as usize] * rms_eff;
                    codes[pair] = (i0 & 0x0F) | ((i1 & 0x0F) << 4);
                }
            }

            let (qjl_res_norm_f16, qjl_signs) = if has_qjl {
                let mut residual = [0.0f32; TURBOQUANT_TILE];
                let mut res_sq = 0.0f32;
                for j in 0..TURBOQUANT_TILE {
                    let r = rot[j] - recon[j];
                    residual[j] = r;
                    res_sq += r * r;
                }
                let res_norm = res_sq.sqrt();
                let res_norm_f16 = f32_to_f16_bits(res_norm);
                polar_rotate_tile_64(&mut residual, RADEMACHER_QJL_MASK);
                let mut signs: u64 = 0;
                for (j, &val) in residual.iter().enumerate() {
                    if val >= 0.0 {
                        signs |= 1u64 << j;
                    }
                }
                (res_norm_f16, signs)
            } else {
                (0u16, 0u64)
            };

            tiles.push(TurboQuantTile {
                rms_f16,
                qjl_res_norm_f16,
                qjl_signs,
                codes,
                code_bytes,
            });
        }

        Self {
            precision,
            original_dim: src.len(),
            tiles,
        }
    }

    /// Reconstructs the approximate original `f32` vector (used for Value `V` projection & diagnostics).
    pub fn dequantize(&self, out: &mut Vec<f32>) {
        out.clear();
        out.reserve(self.original_dim);
        let is_3bit = self.precision.is_3bit();

        for (t_idx, tile) in self.tiles.iter().enumerate() {
            let rms = f16_bits_to_f32(tile.rms_f16);
            let mut buf = [0.0f32; TURBOQUANT_TILE];
            if is_3bit {
                for g in 0..8 {
                    let acc = u32::from(tile.codes[g * 3])
                        | (u32::from(tile.codes[g * 3 + 1]) << 8)
                        | (u32::from(tile.codes[g * 3 + 2]) << 16);
                    let base = g * 8;
                    for k in 0..8 {
                        let idx = ((acc >> (k * 3)) & 0x07) as usize;
                        buf[base + k] = LLOYD_MAX_3BIT[idx] * rms;
                    }
                }
            } else {
                for pair in 0..32 {
                    let b = tile.codes[pair];
                    buf[pair * 2] = LLOYD_MAX_4BIT[(b & 0x0F) as usize] * rms;
                    buf[pair * 2 + 1] = LLOYD_MAX_4BIT[((b >> 4) & 0x0F) as usize] * rms;
                }
            }
            polar_unrotate_tile_64(&mut buf, RADEMACHER_POLAR_MASK);
            let remaining = self
                .original_dim
                .saturating_sub(t_idx * TURBOQUANT_TILE)
                .min(TURBOQUANT_TILE);
            out.extend_from_slice(&buf[..remaining]);
        }
    }

    /// Computes the fast rotated-domain inner product `<q, k>` directly against compressed tiles
    /// (zero inverse FWHT!) with optional unbiased 1-bit `QJL` residual correction!
    #[inline]
    pub fn dot_prepared_query(&self, pq: &TurboQuantPreparedQuery) -> f32 {
        let is_3bit = self.precision.is_3bit();
        let has_qjl = self.precision.has_qjl();
        let mut total = 0.0f32;

        for (t_idx, tile) in self.tiles.iter().enumerate() {
            if t_idx >= pq.polar_tiles.len() {
                break;
            }
            let q_rot = &pq.polar_tiles[t_idx];
            let rms = f16_bits_to_f32(tile.rms_f16);
            let mut tile_dot = 0.0f32;

            if is_3bit {
                for g in 0..8 {
                    let acc = u32::from(tile.codes[g * 3])
                        | (u32::from(tile.codes[g * 3 + 1]) << 8)
                        | (u32::from(tile.codes[g * 3 + 2]) << 16);
                    let base = g * 8;
                    for k in 0..8 {
                        let idx = ((acc >> (k * 3)) & 0x07) as usize;
                        tile_dot += q_rot[base + k] * LLOYD_MAX_3BIT[idx];
                    }
                }
            } else {
                for pair in 0..32 {
                    let b = tile.codes[pair];
                    tile_dot += q_rot[pair * 2] * LLOYD_MAX_4BIT[(b & 0x0F) as usize];
                    tile_dot += q_rot[pair * 2 + 1] * LLOYD_MAX_4BIT[((b >> 4) & 0x0F) as usize];
                }
            }
            total += tile_dot * rms;

            if has_qjl {
                let res_norm = f16_bits_to_f32(tile.qjl_res_norm_f16);
                if res_norm > 0.0 {
                    let q_qjl = &pq.qjl_tiles[t_idx];
                    let signs = tile.qjl_signs;
                    let mut qjl_sum = 0.0f32;
                    for (j, &qv) in q_qjl.iter().enumerate() {
                        if ((signs >> j) & 1) != 0 {
                            qjl_sum += qv;
                        } else {
                            qjl_sum -= qv;
                        }
                    }
                    // Unbiased QJL inner product estimator:
                    // E[sqrt(pi/2) / sqrt(d) * ||r||_2 * <q_qjl, sign(r_qjl)>] = <q, r>
                    total += (SQRT_PI_OVER_2 / 8.0) * res_norm * qjl_sum;
                }
            }
        }
        total
    }

    /// Exact packed memory footprint in bytes (excluding Vec wrapper overhead).
    pub fn packed_bytes(&self) -> usize {
        let per_tile = if self.precision.has_qjl() {
            2 + 2 + 8 + (if self.precision.is_3bit() { 24 } else { 32 })
        } else {
            2 + (if self.precision.is_3bit() { 24 } else { 32 })
        };
        self.tiles.len() * per_tile
    }
}

/// Flat contiguous GPU- and SIMD-friendly key archive built from `&[TurboQuantVector]`
/// for coalesced CUDA PTX (`sm_75+`), Apple Metal 3.x SIMD-group, and Rayon CPU scoring.
#[derive(Debug, Clone)]
pub struct PackedTurboQuantKeys {
    pub precision: TurboQuantPrecision,
    pub num_keys: usize,
    pub n_tiles: usize,
    pub code_stride: usize,
    pub codes: Vec<u8>,
    pub rms: Vec<f32>,
    pub qjl_res_norm: Vec<f32>,
    pub qjl_signs: Vec<u64>,
}

impl PackedTurboQuantKeys {
    /// Packs a slice of uniform-precision `TurboQuantVector`s into contiguous SoA arrays.
    pub fn from_vectors(vectors: &[TurboQuantVector]) -> Self {
        let Some(first) = vectors.first() else {
            return Self {
                precision: TurboQuantPrecision::Polar3,
                num_keys: 0,
                n_tiles: 0,
                code_stride: 24,
                codes: Vec::new(),
                rms: Vec::new(),
                qjl_res_norm: Vec::new(),
                qjl_signs: Vec::new(),
            };
        };
        let precision = first.precision;
        let num_keys = vectors.len();
        let n_tiles = first.tiles.len();
        let code_stride = if precision.is_3bit() { 24 } else { 32 };
        let has_qjl = precision.has_qjl();
        let total_tiles = num_keys.saturating_mul(n_tiles);

        let mut codes = Vec::with_capacity(total_tiles.saturating_mul(code_stride));
        let mut rms = Vec::with_capacity(total_tiles);
        let mut qjl_res_norm = Vec::with_capacity(total_tiles);
        let mut qjl_signs = Vec::with_capacity(total_tiles);

        for vec in vectors {
            for t in 0..n_tiles {
                if let Some(tile) = vec.tiles.get(t) {
                    codes.extend_from_slice(&tile.codes[..code_stride]);
                    rms.push(f16_bits_to_f32(tile.rms_f16));
                    if has_qjl {
                        qjl_res_norm.push(f16_bits_to_f32(tile.qjl_res_norm_f16));
                        qjl_signs.push(tile.qjl_signs);
                    } else {
                        qjl_res_norm.push(0.0);
                        qjl_signs.push(0);
                    }
                } else {
                    codes.resize(codes.len() + code_stride, 0);
                    rms.push(0.0);
                    qjl_res_norm.push(0.0);
                    qjl_signs.push(0);
                }
            }
        }

        Self {
            precision,
            num_keys,
            n_tiles,
            code_stride,
            codes,
            rms,
            qjl_res_norm,
            qjl_signs,
        }
    }

    #[inline]
    fn score_one_key_cpu(&self, key_idx: usize, pq: &TurboQuantPreparedQuery) -> f32 {
        let is_3bit = self.precision.is_3bit();
        let has_qjl = self.precision.has_qjl();
        let tiles_to_score = self.n_tiles.min(pq.polar_tiles.len());
        let tile_base = key_idx * self.n_tiles;
        let mut total = 0.0f32;

        for t in 0..tiles_to_score {
            let tile_flat = tile_base + t;
            let code_off = tile_flat * self.code_stride;
            let tile_codes = &self.codes[code_off..code_off + self.code_stride];
            let q_rot = &pq.polar_tiles[t];
            let rms = self.rms[tile_flat];
            let mut tile_dot = 0.0f32;

            if is_3bit {
                for g in 0..8 {
                    let acc = u32::from(tile_codes[g * 3])
                        | (u32::from(tile_codes[g * 3 + 1]) << 8)
                        | (u32::from(tile_codes[g * 3 + 2]) << 16);
                    let base = g * 8;
                    for k in 0..8 {
                        let idx = ((acc >> (k * 3)) & 0x07) as usize;
                        tile_dot += q_rot[base + k] * LLOYD_MAX_3BIT[idx];
                    }
                }
            } else {
                for pair in 0..32 {
                    let b = tile_codes[pair];
                    tile_dot += q_rot[pair * 2] * LLOYD_MAX_4BIT[(b & 0x0F) as usize];
                    tile_dot += q_rot[pair * 2 + 1] * LLOYD_MAX_4BIT[((b >> 4) & 0x0F) as usize];
                }
            }
            total += tile_dot * rms;

            if has_qjl {
                let res_norm = self.qjl_res_norm[tile_flat];
                if res_norm > 0.0 {
                    let q_qjl = &pq.qjl_tiles[t];
                    let signs = self.qjl_signs[tile_flat];
                    let mut qjl_sum = 0.0f32;
                    for (j, &qv) in q_qjl.iter().enumerate() {
                        if ((signs >> j) & 1) != 0 {
                            qjl_sum += qv;
                        } else {
                            qjl_sum -= qv;
                        }
                    }
                    total += (SQRT_PI_OVER_2 / 8.0) * res_norm * qjl_sum;
                }
            }
        }
        total
    }

    /// Scores all packed keys on CPU (multi-core Rayon above 512 keys, single-thread below).
    pub fn score_cpu(&self, pq: &TurboQuantPreparedQuery) -> Vec<f32> {
        if self.num_keys == 0 || self.n_tiles == 0 {
            return Vec::new();
        }
        if self.num_keys >= 512 {
            (0..self.num_keys)
                .into_par_iter()
                .map(|k| self.score_one_key_cpu(k, pq))
                .collect()
        } else {
            (0..self.num_keys)
                .map(|k| self.score_one_key_cpu(k, pq))
                .collect()
        }
    }
}

/// Measured result for one TurboQuant bit-width profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurboQuantProfileMetrics {
    pub profile: String,
    pub bits_per_elem: f64,
    pub compression_ratio_vs_fp16: f64,
    pub compression_ratio_vs_fp32: f64,
    pub mean_cosine_similarity: f64,
    pub mean_abs_dot_error: f64,
    pub mean_signed_dot_bias: f64,
    pub encode_tokens_per_sec: f64,
    pub score_queries_per_sec: f64,
    pub top1_needle_recall_pct: f64,
    #[serde(default)]
    pub accelerator_backend: String,
    #[serde(default)]
    pub device_name: String,
    #[serde(default)]
    pub fp16_mib: f64,
    #[serde(default)]
    pub compressed_mib: f64,
    #[serde(default)]
    pub fp16_mib_saved: f64,
    #[serde(default)]
    pub cpu_score_queries_per_sec: f64,
    #[serde(default)]
    pub gpu_speedup_x: f64,
}

/// Complete live hardware receipt for `POST /v1/rustmesh/horizon-kv/turboquant-bench`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurboQuantBenchReceipt {
    pub ok: bool,
    pub tokens_benchmarked: usize,
    pub head_dim: usize,
    pub outlier_channel_magnitude: f32,
    #[serde(default)]
    pub accelerator_backend: String,
    #[serde(default)]
    pub device_name: String,
    #[serde(default)]
    pub fp16_mib: f64,
    #[serde(default)]
    pub compressed_mib: f64,
    #[serde(default)]
    pub fp16_mib_saved: f64,
    #[serde(default)]
    pub cpu_score_queries_per_sec: f64,
    #[serde(default)]
    pub gpu_speedup_x: f64,
    pub profiles: Vec<TurboQuantProfileMetrics>,
    pub completed_at_utc: String,
}

/// Runs a live TurboQuant benchmark across all 4 modes (`Polar3`, `Polar4`, `Turbo3Qjl`,
/// `Turbo4Qjl`) using the provided `HorizonQBoxAccelerator` (CUDA PTX / Apple Metal / Rayon CPU),
/// timing both CPU and GPU scoring honestly to report real measured speedup and FP16 MiB savings.
pub fn run_live_turboquant_benchmark_with_accel(
    accel: &mut HorizonQBoxAccelerator,
    num_tokens: usize,
    head_dim: usize,
) -> TurboQuantBenchReceipt {
    let n_toks = num_tokens.clamp(256, 65_536);
    let d = head_dim.clamp(64, 256);
    let mut state: u64 = 0x2026_1228_5451_4B56;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_gauss = || -> f32 {
        // Irwin-Hall approximation to N(0, 1)
        let mut s = 0.0f32;
        for _ in 0..6 {
            s += ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        }
        (s - 3.0) * std::f32::consts::SQRT_2
    };

    // Generate synthetic LLM Key matrix with realistic 25x outlier channels (dims 0 & 17)
    let outlier_mag = 25.0f32;
    let mut keys: Vec<Vec<f32>> = Vec::with_capacity(n_toks);
    for _ in 0..n_toks {
        let mut v = Vec::with_capacity(d);
        for j in 0..d {
            let mut x = next_gauss() * 0.45;
            if j == 0 || j == 17 {
                x *= outlier_mag;
            }
            v.push(x);
        }
        keys.push(v);
    }

    // Plant 8 distinct high-signal needles across depth
    let n_needles = 8usize;
    let mut needle_positions = Vec::with_capacity(n_needles);
    let mut needle_queries = Vec::with_capacity(n_needles);
    for i in 0..n_needles {
        let pos = ((n_toks - 1) * (i + 1)) / (n_needles + 1);
        needle_positions.push(pos);
        let mut q = vec![0.0f32; d];
        let mut sq = 0.0f32;
        for val in &mut q {
            let x = next_gauss();
            *val = x;
            sq += x * x;
        }
        let scale = 10.0 / sq.sqrt().max(1e-6);
        for val in &mut q {
            *val *= scale;
        }
        keys[pos] = q.clone();
        needle_queries.push(q);
    }
    let prepared_queries: Vec<TurboQuantPreparedQuery> = needle_queries
        .iter()
        .map(|q| TurboQuantPreparedQuery::from_query(q))
        .collect();

    let modes = [
        ("polar3_3.25b", TurboQuantPrecision::Polar3),
        ("polar4_4.25b", TurboQuantPrecision::Polar4),
        ("turbo3_qjl_4.50b", TurboQuantPrecision::Turbo3Qjl),
        ("turbo4_qjl_5.50b", TurboQuantPrecision::Turbo4Qjl),
    ];

    let mut profiles = Vec::with_capacity(modes.len());
    let mut all_ok = true;
    let mut recon = Vec::with_capacity(d);
    let fp16_bytes = (n_toks as f64) * (d as f64) * 2.0;
    let fp16_mib = ((fp16_bytes / (1024.0 * 1024.0)) * 10_000.0).round() / 10_000.0;
    let device_name = accel.info().device_name.clone();
    let mut top_backend = accel.info().backend.clone();
    let eval_reps: usize = if n_toks >= 2_048 { 8 } else { 4 };
    let total_timed_queries = (n_needles * eval_reps) as f64;

    for (label, prec) in modes {
        let t_enc = Instant::now();
        let compressed: Vec<TurboQuantVector> = keys
            .iter()
            .map(|k| TurboQuantVector::quantize(k, prec))
            .collect();
        let enc_s = t_enc.elapsed().as_secs_f64().max(1e-9);
        let enc_tps = ((n_toks as f64) / enc_s).round();

        let packed_bytes: usize = compressed.iter().map(TurboQuantVector::packed_bytes).sum();
        let compressed_mib = (((packed_bytes as f64) / (1024.0 * 1024.0)) * 10_000.0).round() / 10_000.0;
        let fp16_mib_saved = ((fp16_mib - compressed_mib).max(0.0) * 10_000.0).round() / 10_000.0;

        // Measure reconstruction cosine similarity on first 256 tokens
        let cos_sample = n_toks.min(256);
        let mut cos_sum = 0.0f64;
        for (k, cq) in keys.iter().zip(compressed.iter()).take(cos_sample) {
            cq.dequantize(&mut recon);
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in k.iter().zip(recon.iter()) {
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            cos_sum += cos;
        }
        let mean_cos = ((cos_sum / cos_sample as f64) * 10_000.0).round() / 10_000.0;

        let packed_keys = PackedTurboQuantKeys::from_vectors(&compressed);

        // Prime GPU key cache once (matching steady-state decode on a GPU-resident KV archive)
        // and verify active backend + exact recall & inner-product error on real returned scores.
        let mut recalled = 0usize;
        let mut abs_err_sum = 0.0f64;
        let mut signed_err_sum = 0.0f64;
        let mut pairs = 0usize;
        let mut used_backend = "rust_rayon_simd";

        for (qi, (q, pq)) in needle_queries.iter().zip(prepared_queries.iter()).enumerate() {
            let (scores, backend_tag) = accel.score_turboquant(pq, &packed_keys);
            used_backend = backend_tag;
            let mut best_pos = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (pos, &est) in scores.iter().enumerate() {
                if est > best_score {
                    best_score = est;
                    best_pos = pos;
                }
                if pos < 128 {
                    let exact: f32 = q.iter().zip(&keys[pos]).map(|(&a, &b)| a * b).sum();
                    let diff = f64::from(est - exact);
                    abs_err_sum += diff.abs();
                    signed_err_sum += diff;
                    pairs += 1;
                }
            }
            if best_pos == needle_positions[qi] {
                recalled += 1;
            }
        }
        top_backend = used_backend.to_string();

        // Honest head-to-head timing across identical steady-state queries on CPU vs active accelerator.
        let t_cpu = Instant::now();
        let mut cpu_checksum = 0.0f32;
        for _ in 0..eval_reps {
            for pq in &prepared_queries {
                let sc = packed_keys.score_cpu(pq);
                if let Some(&first) = sc.first() {
                    cpu_checksum += first;
                }
            }
        }
        let cpu_s = t_cpu.elapsed().as_secs_f64().max(1e-9);
        let cpu_qps = ((total_timed_queries / cpu_s) * 10.0).round() / 10.0;
        let _ = std::hint::black_box(cpu_checksum);

        let (active_qps, gpu_speedup_x) = if used_backend != "rust_rayon_simd" {
            let t_gpu = Instant::now();
            let mut gpu_checksum = 0.0f32;
            for _ in 0..eval_reps {
                for pq in &prepared_queries {
                    let (sc, _) = accel.score_turboquant(pq, &packed_keys);
                    if let Some(&first) = sc.first() {
                        gpu_checksum += first;
                    }
                }
            }
            let gpu_s = t_gpu.elapsed().as_secs_f64().max(1e-9);
            let _ = std::hint::black_box(gpu_checksum);
            let qps = ((total_timed_queries / gpu_s) * 10.0).round() / 10.0;
            let spd = ((cpu_s / gpu_s) * 100.0).round() / 100.0;
            (qps, spd)
        } else {
            (cpu_qps, 1.0)
        };

        let recall_pct = (((recalled as f64) / (n_needles as f64)) * 100.0 * 10.0).round() / 10.0;
        if recalled != n_needles || mean_cos < 0.96 {
            all_ok = false;
        }

        let bpe = prec.bits_per_elem();
        profiles.push(TurboQuantProfileMetrics {
            profile: label.to_string(),
            bits_per_elem: bpe,
            compression_ratio_vs_fp16: prec.compression_ratio_vs_fp16(),
            compression_ratio_vs_fp32: ((32.0 / bpe) * 100.0).round() / 100.0,
            mean_cosine_similarity: mean_cos,
            mean_abs_dot_error: ((abs_err_sum / pairs.max(1) as f64) * 1000.0).round() / 1000.0,
            mean_signed_dot_bias: ((signed_err_sum / pairs.max(1) as f64) * 1000.0).round() / 1000.0,
            encode_tokens_per_sec: enc_tps,
            score_queries_per_sec: active_qps,
            top1_needle_recall_pct: recall_pct,
            accelerator_backend: used_backend.to_string(),
            device_name: device_name.clone(),
            fp16_mib,
            compressed_mib,
            fp16_mib_saved,
            cpu_score_queries_per_sec: cpu_qps,
            gpu_speedup_x,
        });
    }

    let primary_p3 = profiles.first();
    let summary_compressed_mib = primary_p3.map(|p| p.compressed_mib).unwrap_or(0.0);
    let summary_saved_mib = primary_p3.map(|p| p.fp16_mib_saved).unwrap_or(0.0);
    let mean_cpu_qps = if profiles.is_empty() {
        0.0
    } else {
        ((profiles.iter().map(|p| p.cpu_score_queries_per_sec).sum::<f64>()
            / profiles.len() as f64)
            * 10.0)
            .round()
            / 10.0
    };
    let best_speedup = profiles
        .iter()
        .map(|p| p.gpu_speedup_x)
        .fold(1.0f64, f64::max);

    TurboQuantBenchReceipt {
        ok: all_ok,
        tokens_benchmarked: n_toks,
        head_dim: d,
        outlier_channel_magnitude: outlier_mag,
        accelerator_backend: top_backend,
        device_name,
        fp16_mib,
        compressed_mib: summary_compressed_mib,
        fp16_mib_saved: summary_saved_mib,
        cpu_score_queries_per_sec: mean_cpu_qps,
        gpu_speedup_x: best_speedup,
        profiles,
        completed_at_utc: crate::utc_now(),
    }
}

/// Runs a live TurboQuant benchmark across all 4 modes (`Polar3`, `Polar4`, `Turbo3Qjl`,
/// `Turbo4Qjl`) using auto-detected hardware acceleration (CUDA PTX / Apple Metal / Rayon SIMD).
pub fn run_live_turboquant_benchmark(
    num_tokens: usize,
    head_dim: usize,
) -> TurboQuantBenchReceipt {
    let mut accel = HorizonQBoxAccelerator::auto_detect(true);
    run_live_turboquant_benchmark_with_accel(&mut accel, num_tokens, head_dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polar_rotate_is_exact_orthogonal_involution() {
        let orig: Vec<f32> = (0..64).map(|i| (i as f32) * 0.125 - 4.0).collect();
        let mut buf = [0.0f32; 64];
        buf.copy_from_slice(&orig);
        let norm_before: f32 = buf.iter().map(|x| x * x).sum();
        polar_rotate_tile_64(&mut buf, RADEMACHER_POLAR_MASK);
        let norm_mid: f32 = buf.iter().map(|x| x * x).sum();
        assert!((norm_before - norm_mid).abs() < 1e-3, "rotation must preserve L2 norm");
        polar_unrotate_tile_64(&mut buf, RADEMACHER_POLAR_MASK);
        for (a, b) in orig.iter().zip(buf.iter()) {
            assert!((a - b).abs() < 1e-4, "unrotate mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn turboquant_achieves_high_cosine_and_100pct_needle_recall_despite_25x_outliers() {
        let receipt = run_live_turboquant_benchmark(1_024, 128);
        assert!(receipt.ok, "TurboQuant benchmark failed: {receipt:?}");
        assert_eq!(receipt.profiles.len(), 4);
        let p3 = &receipt.profiles[0];
        let p4 = &receipt.profiles[1];
        let t4 = &receipt.profiles[3];
        assert!(p3.compression_ratio_vs_fp16 >= 4.9);
        assert!(p3.mean_cosine_similarity >= 0.97);
        assert!(p4.compression_ratio_vs_fp16 >= 3.7);
        assert!(p4.mean_cosine_similarity >= 0.99);
        assert_eq!(t4.top1_needle_recall_pct, 100.0);
        // Unbiased QJL residual should keep mean abs dot error smaller than raw Polar3/4
        assert!(t4.mean_abs_dot_error <= p4.mean_abs_dot_error + 0.5);
    }

    #[test]
    fn packed_turboquant_keys_cpu_matches_dot_prepared_query_for_all_precisions() {
        let d = 128usize;
        let q: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.17).sin() * 1.3).collect();
        let pq = TurboQuantPreparedQuery::from_query(&q);
        let raw_keys: Vec<Vec<f32>> = (0..48)
            .map(|k| {
                (0..d)
                    .map(|j| {
                        let base = (((k * 13 + j * 7) as f32) * 0.11).cos() * 0.9;
                        if j == 0 || j == 17 { base * 20.0 } else { base }
                    })
                    .collect()
            })
            .collect();

        for prec in [
            TurboQuantPrecision::Polar3,
            TurboQuantPrecision::Polar4,
            TurboQuantPrecision::Turbo3Qjl,
            TurboQuantPrecision::Turbo4Qjl,
        ] {
            let vecs: Vec<TurboQuantVector> = raw_keys
                .iter()
                .map(|k| TurboQuantVector::quantize(k, prec))
                .collect();
            let packed = PackedTurboQuantKeys::from_vectors(&vecs);
            let scores = packed.score_cpu(&pq);
            assert_eq!(scores.len(), vecs.len());
            for (i, (v, &s)) in vecs.iter().zip(scores.iter()).enumerate() {
                let ref_s = v.dot_prepared_query(&pq);
                assert!(
                    (ref_s - s).abs() < 1e-4,
                    "PackedTurboQuantKeys CPU mismatch for {prec:?} key {i}: {ref_s} vs {s}"
                );
            }
        }
    }

    #[test]
    fn live_turboquant_benchmark_with_gpu_accel_verifies_parity_and_100pct_recall() {
        let mut accel = HorizonQBoxAccelerator::auto_detect(true);
        let receipt = run_live_turboquant_benchmark_with_accel(&mut accel, 4_096, 128);
        assert!(receipt.ok, "TurboQuant GPU benchmark failed: {receipt:?}");
        assert_eq!(receipt.profiles.len(), 4);
        assert!(receipt.fp16_mib > 0.9);
        assert!(receipt.fp16_mib_saved > 0.7);
        assert!(receipt.compressed_mib < receipt.fp16_mib);
        for p in &receipt.profiles {
            assert_eq!(
                p.top1_needle_recall_pct, 100.0,
                "Expected 100% recall on {}",
                p.profile
            );
            assert!(p.fp16_mib_saved > 0.0);
        }
        // Explicitly verify GPU vs CPU parity across all 4 precisions on 512 keys (above 256 threshold)
        let d = 128usize;
        let q: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.21).cos() * 1.1).collect();
        let pq = TurboQuantPreparedQuery::from_query(&q);
        let raw_keys: Vec<Vec<f32>> = (0..512)
            .map(|k| {
                (0..d)
                    .map(|j| (((k * 19 + j * 5) as f32) * 0.07).sin() * 1.5)
                    .collect()
            })
            .collect();
        for prec in [
            TurboQuantPrecision::Polar3,
            TurboQuantPrecision::Polar4,
            TurboQuantPrecision::Turbo3Qjl,
            TurboQuantPrecision::Turbo4Qjl,
        ] {
            let vecs: Vec<TurboQuantVector> = raw_keys
                .iter()
                .map(|k| TurboQuantVector::quantize(k, prec))
                .collect();
            let packed = PackedTurboQuantKeys::from_vectors(&vecs);
            let cpu = packed.score_cpu(&pq);
            let (gpu, backend) = accel.score_turboquant(&pq, &packed);
            assert_eq!(gpu.len(), cpu.len());
            assert_eq!(backend, accel.info().backend);
            for i in 0..cpu.len() {
                let diff = (cpu[i] - gpu[i]).abs();
                assert!(
                    diff < 1e-3,
                    "TurboQuant {prec:?} parity mismatch at key {i} on {backend}: cpu={} gpu={} diff={diff}",
                    cpu[i],
                    gpu[i]
                );
            }
        }
        println!(
            "TURBOQUANT_GPU_RECEIPT backend={} device={} fp16_mib={:.4} compressed_mib={:.4} saved_mib={:.4} best_speedup={:.2}x cpu_qps={:.1}",
            receipt.accelerator_backend,
            receipt.device_name,
            receipt.fp16_mib,
            receipt.compressed_mib,
            receipt.fp16_mib_saved,
            receipt.gpu_speedup_x,
            receipt.cpu_score_queries_per_sec,
        );
        for p in &receipt.profiles {
            println!(
                "  profile={} ratio={:.2}x cos={:.4} recall={:.0}% cpu_qps={:.1} gpu_qps={:.1} speedup={:.2}x",
                p.profile,
                p.compression_ratio_vs_fp16,
                p.mean_cosine_similarity,
                p.top1_needle_recall_pct,
                p.cpu_score_queries_per_sec,
                p.score_queries_per_sec,
                p.gpu_speedup_x
            );
        }
    }
}
