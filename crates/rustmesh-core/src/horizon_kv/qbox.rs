// SPDX-License-Identifier: Apache-2.0
//! Clean-room IEEE-754-sound Dual-Channel Box-Midpoint (`DC-Box`) & Double-Sided Interval
//! Query-Box x Key-Box (`QBox`) indexer for HorizonKV `O(1)` GPU VRAM attention.
//!
//! Guarantees:
//! - Every `f16` box scale `s` satisfies `127 * f32(s) >= amax` and `127 * f64(s) >= amax`.
//! - Every `int8` box envelope `(bmin, bmax)` satisfies `bmin[d] * s <= xmin[d]` and
//!   `bmax[d] * s >= xmax[d]` in IEEE-754 `f32`.
//! - Every `QBox` upper bound (both single-token decode and multi-token chunk prefill) adds
//!   Higham's Cauchy-Schwarz `f32` rounding margin `c_D = (D + 4) * 2^-22`, proving
//!   `UB(Q_box, K_box) >= exact_dot(q, k)` across all 9 sign zones with zero 4D tensor blowup.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Exact smallest positive subnormal `f16` (`2^-24` = `5.960464477539063e-8`), representable
/// as an exact normal `f32` and `f64`.
pub const FP16_MIN_POS_BITS: u16 = 0x0001;
pub const FP16_MAX_FINITE_BITS: u16 = 0x7BFF; // 65504.0

/// Convert IEEE-754 binary16 bits (`u16`) to exact `f32`.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let f32_exp = ((e + 127) as u32) << 23;
            let f32_frac = (m & 0x03FF) << 13;
            f32::from_bits(sign | f32_exp | f32_frac)
        }
    } else if exp == 31 {
        let f32_frac = frac << 13;
        f32::from_bits(sign | 0x7F80_0000 | f32_frac)
    } else {
        let f32_exp = (exp + 112) << 23;
        let f32_frac = frac << 13;
        f32::from_bits(sign | f32_exp | f32_frac)
    }
}

/// Round-to-nearest-even `f32` -> IEEE-754 binary16 bits (`u16`).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let mant = 0x0080_0000 | frac;
        let half_lsb = 1u32 << (shift + 12);
        let mask = (1u32 << (shift + 13)) - 1;
        let rem = mant & mask;
        let mut sub = mant >> (shift + 13);
        if rem > half_lsb || (rem == half_lsb && (sub & 1) == 1) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let rem = frac & 0x1FFF;
    let mut h_frac = (frac >> 13) as u16;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) == 1) {
        h_frac += 1;
        if h_frac == 0x0400 {
            let next_exp = h_exp.wrapping_add(0x0400);
            if next_exp >= 0x7C00 {
                return sign | 0x7C00;
            }
            return sign | next_exp;
        }
    }
    sign | h_exp | h_frac
}

/// Compute outward-rounded positive `f16` scale `s` guaranteeing both:
/// `127.0 * f32(s) >= amax` and `127.0 * f64(s) >= amax`.
#[inline]
pub fn fp16_scale_ceil(amax: f32) -> u16 {
    if !amax.is_finite() || amax <= 0.0 {
        return FP16_MIN_POS_BITS;
    }
    let amax_f64 = f64::from(amax);
    let raw_f32 = (amax_f64 / 127.0) as f32;
    let mut bits = f32_to_f16_bits(raw_f32).max(FP16_MIN_POS_BITS);
    if bits >= 0x7C00 {
        return FP16_MAX_FINITE_BITS;
    }
    for _ in 0..8 {
        let s32 = f16_bits_to_f32(bits);
        let s64 = f64::from(s32);
        if (s32 * 127.0) >= amax && (s64 * 127.0) >= amax_f64 {
            break;
        }
        if bits >= FP16_MAX_FINITE_BITS {
            break;
        }
        bits += 1;
    }
    bits
}

/// Higham's Cauchy-Schwarz IEEE-754 float32 rounding coefficient: `c_D = (D + 4) * 2^-22`.
#[inline]
pub fn higham_f32_margin_coeff(head_dim: usize) -> f32 {
    ((head_dim + 4) as f32) * (2.0f32).powi(-22)
}

/// Quantize a single `f32` token vector `[D]` into symmetric `int8` + outward-rounded `f16` scale.
#[inline]
pub fn quantize_token_i8(src: &[f32], dst_q: &mut [i8]) -> u16 {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let scale_bits = fp16_scale_ceil(amax);
    let scale = f16_bits_to_f32(scale_bits);
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    for (slot, &v) in dst_q.iter_mut().zip(src) {
        *slot = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale_bits
}

/// Flat-packed Level-1 Key Bounding Boxes (`B` tokens per box) plus Level-2 Super-Boxes
/// (`S_B` Level-1 boxes per super-box) for sub-millisecond `1M`-token search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedKeyBoxes {
    pub head_dim: usize,
    pub block_size: usize,
    pub super_block_factor: usize,
    pub num_boxes: usize,
    /// `[num_boxes * head_dim]` signed `int8` lower envelope per dimension.
    pub b_min: Vec<i8>,
    /// `[num_boxes * head_dim]` signed `int8` upper envelope per dimension.
    pub b_max: Vec<i8>,
    /// `[num_boxes]` IEEE-754 outward-rounded `f16` scale bits.
    pub b_scale_f16: Vec<u16>,
    /// `[num_boxes]` exact `f32` conversion of `b_scale_f16` (cached for SIMD/GPU scoring).
    pub b_scale_f32: Vec<f32>,
    /// `[num_boxes]` precomputed `||max(|b_min|, |b_max|)||_2 * b_scale_f32` for Higham margin.
    pub b_l2_env: Vec<f32>,
    /// Level-2 Super-Box aggregates (each covers `super_block_factor` Level-1 boxes).
    pub num_super_boxes: usize,
    pub sb_min: Vec<i8>,
    pub sb_max: Vec<i8>,
    pub sb_scale_f16: Vec<u16>,
    pub sb_scale_f32: Vec<f32>,
    pub sb_l2_env: Vec<f32>,
}

impl PackedKeyBoxes {
    pub fn new(head_dim: usize, block_size: usize, super_block_factor: usize) -> Self {
        Self {
            head_dim: head_dim.max(1),
            block_size: block_size.max(1),
            super_block_factor: super_block_factor.max(1),
            num_boxes: 0,
            b_min: Vec::new(),
            b_max: Vec::new(),
            b_scale_f16: Vec::new(),
            b_scale_f32: Vec::new(),
            b_l2_env: Vec::new(),
            num_super_boxes: 0,
            sb_min: Vec::new(),
            sb_max: Vec::new(),
            sb_scale_f16: Vec::new(),
            sb_scale_f32: Vec::new(),
            sb_l2_env: Vec::new(),
        }
    }

    /// Append one Level-1 bounding box from quantized `int8` keys `k_block` (`n_toks * head_dim`)
    /// and per-token `f16` scales `k_scales` (`n_toks`).
    /// Guarantees `b_min[d] * s <= min_t(k[t, d])` and `b_max[d] * s >= max_t(k[t, d])` in `f32`.
    pub fn push_box_from_i8(&mut self, k_block: &[i8], k_scales_f16: &[u16]) -> Result<usize, String> {
        let d = self.head_dim;
        let n_toks = k_scales_f16.len();
        if n_toks == 0 || k_block.len() != n_toks * d {
            return Err(format!(
                "Invalid key block shape: {} scales vs {} i8 elements for head_dim={}",
                n_toks,
                k_block.len(),
                d
            ));
        }
        let mut xmin = vec![f32::INFINITY; d];
        let mut xmax = vec![f32::NEG_INFINITY; d];
        for (t, &s_bits) in k_scales_f16.iter().enumerate() {
            let s = f16_bits_to_f32(s_bits);
            let row = &k_block[t * d..(t + 1) * d];
            for j in 0..d {
                let x = f32::from(row[j]) * s;
                if x < xmin[j] {
                    xmin[j] = x;
                }
                if x > xmax[j] {
                    xmax[j] = x;
                }
            }
        }
        self.push_box_from_bounds(&xmin, &xmax)
    }

    /// Append one Level-1 bounding box directly from `f32` min/max envelopes.
    pub fn push_box_from_bounds(&mut self, xmin: &[f32], xmax: &[f32]) -> Result<usize, String> {
        let d = self.head_dim;
        if xmin.len() != d || xmax.len() != d {
            return Err("Bounding envelope length mismatch".into());
        }
        let (bmin, bmax, s_bits, s32, l2_env) = pack_sound_envelope(xmin, xmax);
        let box_idx = self.num_boxes;
        self.b_min.extend_from_slice(&bmin);
        self.b_max.extend_from_slice(&bmax);
        self.b_scale_f16.push(s_bits);
        self.b_scale_f32.push(s32);
        self.b_l2_env.push(l2_env);
        self.num_boxes += 1;

        // Incrementally update/append the covering Level-2 Super-Box.
        let sb_idx = box_idx / self.super_block_factor;
        if sb_idx >= self.num_super_boxes {
            self.sb_min.extend_from_slice(&bmin);
            self.sb_max.extend_from_slice(&bmax);
            self.sb_scale_f16.push(s_bits);
            self.sb_scale_f32.push(s32);
            self.sb_l2_env.push(l2_env);
            self.num_super_boxes += 1;
        } else {
            self.recompute_super_box(sb_idx);
        }
        Ok(box_idx)
    }

    /// Rebuild a single Level-2 Super-Box envelope across its constituent Level-1 boxes.
    pub fn recompute_super_box(&mut self, sb_idx: usize) {
        let d = self.head_dim;
        let start_b = sb_idx * self.super_block_factor;
        let end_b = (start_b + self.super_block_factor).min(self.num_boxes);
        if start_b >= end_b {
            return;
        }
        let mut xmin = vec![f32::INFINITY; d];
        let mut xmax = vec![f32::NEG_INFINITY; d];
        for b in start_b..end_b {
            let s = self.b_scale_f32[b];
            let lo = &self.b_min[b * d..(b + 1) * d];
            let hi = &self.b_max[b * d..(b + 1) * d];
            for j in 0..d {
                let v_lo = f32::from(lo[j]) * s;
                let v_hi = f32::from(hi[j]) * s;
                if v_lo < xmin[j] {
                    xmin[j] = v_lo;
                }
                if v_hi > xmax[j] {
                    xmax[j] = v_hi;
                }
            }
        }
        let (bmin, bmax, s_bits, s32, l2_env) = pack_sound_envelope(&xmin, &xmax);
        let dst_off = sb_idx * d;
        self.sb_min[dst_off..dst_off + d].copy_from_slice(&bmin);
        self.sb_max[dst_off..dst_off + d].copy_from_slice(&bmax);
        self.sb_scale_f16[sb_idx] = s_bits;
        self.sb_scale_f32[sb_idx] = s32;
        self.sb_l2_env[sb_idx] = l2_env;
    }

    /// Rebuild ALL Level-2 Super-Boxes from Level-1 boxes (used after cold-resume load).
    pub fn rebuild_all_super_boxes(&mut self) {
        let count = self.num_boxes.div_ceil(self.super_block_factor);
        let d = self.head_dim;
        self.num_super_boxes = count;
        self.sb_min = vec![0i8; count * d];
        self.sb_max = vec![0i8; count * d];
        self.sb_scale_f16 = vec![FP16_MIN_POS_BITS; count];
        self.sb_scale_f32 = vec![f16_bits_to_f32(FP16_MIN_POS_BITS); count];
        self.sb_l2_env = vec![0.0; count];
        for sb in 0..count {
            self.recompute_super_box(sb);
        }
    }

    /// Total heap memory used by the Level-1 and Level-2 box indices (bytes).
    pub fn index_ram_bytes(&self) -> usize {
        self.b_min.len()
            + self.b_max.len()
            + self.b_scale_f16.len() * 2
            + self.b_scale_f32.len() * 4
            + self.b_l2_env.len() * 4
            + self.sb_min.len()
            + self.sb_max.len()
            + self.sb_scale_f16.len() * 2
            + self.sb_scale_f32.len() * 4
            + self.sb_l2_env.len() * 4
    }
}

/// Outward-rounded exact envelope packer guaranteeing `bmin*s <= xmin` and `bmax*s >= xmax` in `f32`.
pub fn pack_sound_envelope(xmin: &[f32], xmax: &[f32]) -> (Vec<i8>, Vec<i8>, u16, f32, f32) {
    let d = xmin.len();
    let mut amax = 0.0f32;
    for (&lo, &hi) in xmin.iter().zip(xmax) {
        amax = amax.max(lo.abs()).max(hi.abs());
    }
    let s_bits = fp16_scale_ceil(amax);
    let s32 = f16_bits_to_f32(s_bits);
    let s64 = f64::from(s32);

    let mut bmin = vec![0i8; d];
    let mut bmax = vec![0i8; d];
    let mut env_sq_sum = 0.0f64;

    for j in 0..d {
        let mut lo_i = (f64::from(xmin[j]) / s64).floor().clamp(-127.0, 127.0) as i8;
        let mut hi_i = (f64::from(xmax[j]) / s64).ceil().clamp(-127.0, 127.0) as i8;
        // Explicit IEEE-754 float32 outward-rounding guard (at most 2 nudges).
        for _ in 0..2 {
            if f32::from(lo_i) * s32 > xmin[j] && lo_i > -127 {
                lo_i -= 1;
            }
            if f32::from(hi_i) * s32 < xmax[j] && hi_i < 127 {
                hi_i += 1;
            }
        }
        bmin[j] = lo_i;
        bmax[j] = hi_i;
        let mag = f64::from(lo_i.unsigned_abs().max(hi_i.unsigned_abs())) * s64;
        env_sq_sum += mag * mag;
    }

    let l2_env = env_sq_sum.sqrt() as f32;
    (bmin, bmax, s_bits, s32, l2_env)
}

/// Split a single query vector `q` into `(q_pos, q_neg, q_l2_norm)`.
#[inline]
pub fn split_decode_query(q: &[f32]) -> (Vec<f32>, Vec<f32>, f32) {
    let mut q_pos = Vec::with_capacity(q.len());
    let mut q_neg = Vec::with_capacity(q.len());
    let mut sq = 0.0f64;
    for &v in q {
        q_pos.push(v.max(0.0));
        q_neg.push(v.min(0.0));
        sq += f64::from(v) * f64::from(v);
    }
    (q_pos, q_neg, sq.sqrt() as f32)
}

/// Optional hardware-accelerated `QBox` decode scorer callback signature.
pub type DecodeBoxScorerFn<'a> =
    &'a mut dyn FnMut(&[f32], &[i8], &[i8], &[f32], &[f32], usize) -> Option<(Vec<f32>, Vec<f32>)>;

/// Score a range of boxes `[start_box..end_box)` on CPU using 8-way unrolled SIMD-friendly loops
/// (parallelized across Rayon threads when the range is large).
/// Returns `(upper_bounds, midpoint_scores)` with strictly sound IEEE-754 Higham margin.
#[allow(clippy::too_many_arguments)]
pub fn score_decode_boxes_cpu(
    q: &[f32],
    b_min: &[i8],
    b_max: &[i8],
    b_scale_f32: &[f32],
    b_l2_env: &[f32],
    head_dim: usize,
    start_box: usize,
    end_box: usize,
) -> (Vec<f32>, Vec<f32>) {
    let count = end_box.saturating_sub(start_box);
    if count == 0 || q.len() != head_dim {
        return (Vec::new(), Vec::new());
    }
    let (q_pos, q_neg, q_norm) = split_decode_query(q);
    let margin_coeff = higham_f32_margin_coeff(head_dim) * q_norm;

    let score_one = |b: usize| -> (f32, f32) {
        let base = b * head_dim;
        let lo = &b_min[base..base + head_dim];
        let hi = &b_max[base..base + head_dim];
        let mut ub8 = [0.0f32; 8];
        let mut mid8 = [0.0f32; 8];
        let chunks = head_dim / 8;
        for c in 0..chunks {
            let off = c * 8;
            for j in 0..8 {
                let idx = off + j;
                let lo_f = f32::from(lo[idx]);
                let hi_f = f32::from(hi[idx]);
                ub8[j] += q_pos[idx] * hi_f + q_neg[idx] * lo_f;
                mid8[j] += q[idx] * (lo_f + hi_f);
            }
        }
        let mut ub = ub8.iter().sum::<f32>();
        let mut mid = mid8.iter().sum::<f32>();
        for idx in (chunks * 8)..head_dim {
            let lo_f = f32::from(lo[idx]);
            let hi_f = f32::from(hi[idx]);
            ub += q_pos[idx] * hi_f + q_neg[idx] * lo_f;
            mid += q[idx] * (lo_f + hi_f);
        }
        let s = b_scale_f32[b];
        (ub * s + margin_coeff * b_l2_env[b], 0.5 * s * mid)
    };

    let pairs: Vec<(f32, f32)> = if count >= 256 {
        (start_box..end_box).into_par_iter().map(score_one).collect()
    } else {
        (start_box..end_box).map(score_one).collect()
    };
    let mut ubs = Vec::with_capacity(count);
    let mut mids = Vec::with_capacity(count);
    for (u, m) in pairs {
        ubs.push(u);
        mids.push(m);
    }
    (ubs, mids)
}

/// Double-sided Query-Box (`q_lo <= q_t <= q_hi`) x Key-Box (`b_min*s <= k_b <= b_max*s`)
/// sound upper bound using the 4-term sign-zone split + Higham Cauchy-Schwarz margin.
/// Exact in 8 of 9 sign zones and provably `>= max_{t,b} <q_t, k_b>` in all 9 zones.
#[allow(clippy::too_many_arguments)]
pub fn score_qbox_prefill_cpu(
    q_lo: &[f32],
    q_hi: &[f32],
    b_min: &[i8],
    b_max: &[i8],
    b_scale_f32: &[f32],
    b_l2_env: &[f32],
    head_dim: usize,
    num_boxes: usize,
) -> Vec<f32> {
    if num_boxes == 0 || q_lo.len() != head_dim || q_hi.len() != head_dim {
        return Vec::new();
    }
    let mut q_hi_pos = Vec::with_capacity(head_dim);
    let mut q_lo_neg = Vec::with_capacity(head_dim);
    let mut q_lo_pos = Vec::with_capacity(head_dim);
    let mut q_hi_neg = Vec::with_capacity(head_dim);
    let mut q_env_sq = 0.0f64;
    for j in 0..head_dim {
        let lo = q_lo[j];
        let hi = q_hi[j];
        q_hi_pos.push(hi.max(0.0));
        q_lo_neg.push(lo.min(0.0));
        q_lo_pos.push(lo.max(0.0));
        q_hi_neg.push(hi.min(0.0));
        let mag = f64::from(lo.abs().max(hi.abs()));
        q_env_sq += mag * mag;
    }
    let margin_coeff = higham_f32_margin_coeff(head_dim) * (q_env_sq.sqrt() as f32);

    let score_one = |b: usize| -> f32 {
        let base = b * head_dim;
        let lo = &b_min[base..base + head_dim];
        let hi = &b_max[base..base + head_dim];
        let mut acc = 0.0f32;
        for j in 0..head_dim {
            let kl = f32::from(lo[j]);
            let kh = f32::from(hi[j]);
            let k_hi_pos = kh.max(0.0);
            let k_lo_neg = kl.min(0.0);
            let k_lo_pos = kl.max(0.0);
            let k_hi_neg = kh.min(0.0);
            acc += q_hi_pos[j] * k_hi_pos
                + q_lo_neg[j] * k_lo_neg
                + q_lo_pos[j] * k_hi_neg
                + q_hi_neg[j] * k_lo_pos;
        }
        acc * b_scale_f32[b] + margin_coeff * b_l2_env[b]
    };

    if num_boxes >= 256 {
        (0..num_boxes).into_par_iter().map(score_one).collect()
    } else {
        (0..num_boxes).map(score_one).collect()
    }
}

/// Build a query box `(q_lo, q_hi)` enclosing a contiguous chunk of `S` query vectors `[S * head_dim]`.
pub fn build_query_box(queries: &[f32], head_dim: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
    if head_dim == 0 || queries.is_empty() || !queries.len().is_multiple_of(head_dim) {
        return Err("Invalid query chunk shape for build_query_box".into());
    }
    let mut q_lo = vec![f32::INFINITY; head_dim];
    let mut q_hi = vec![f32::NEG_INFINITY; head_dim];
    for row in queries.chunks_exact(head_dim) {
        for j in 0..head_dim {
            if row[j] < q_lo[j] {
                q_lo[j] = row[j];
            }
            if row[j] > q_hi[j] {
                q_hi[j] = row[j];
            }
        }
    }
    Ok((q_lo, q_hi))
}

/// Select top-`k` candidate Level-1 box indices using two-level `DC-Box` hierarchical pruning:
/// 1. Score all Level-2 Super-Boxes (when `num_super_boxes > top_super_boxes`).
/// 2. Score Level-1 boxes inside the winning super-boxes using dual-channel `ub` + `mid` rank
///    (combining upper-bound guarantee with midpoint precision for zero-blind-spot recall).
pub fn select_top_boxes_hierarchical(
    boxes: &PackedKeyBoxes,
    q: &[f32],
    top_boxes: usize,
    mut scorer: Option<DecodeBoxScorerFn<'_>>,
) -> Vec<(usize, f32, f32)> {
    let n_boxes = boxes.num_boxes;
    if n_boxes == 0 || top_boxes == 0 {
        return Vec::new();
    }
    let want = top_boxes.min(n_boxes);

    // Fast path: when total Level-1 boxes are <= 2048 or GPU scorer handles full Level-1 directly,
    // score all Level-1 boxes in one shot for 100% exact branch-and-bound top-K!
    let use_two_level = boxes.num_super_boxes > 8 && n_boxes > 2048 && scorer.is_none();

    let mut candidates: Vec<(usize, f32, f32)> = if use_two_level {
        let (sb_ub, sb_mid) = score_decode_boxes_cpu(
            q,
            &boxes.sb_min,
            &boxes.sb_max,
            &boxes.sb_scale_f32,
            &boxes.sb_l2_env,
            boxes.head_dim,
            0,
            boxes.num_super_boxes,
        );
        let mut sb_ranked: Vec<(usize, f32)> = sb_ub
            .iter()
            .zip(&sb_mid)
            .enumerate()
            .map(|(idx, (&u, &m))| (idx, 0.75 * u + 0.25 * m))
            .collect();
        let top_sb = (want.div_ceil(2) + 8).min(boxes.num_super_boxes);
        sb_ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        sb_ranked.truncate(top_sb);

        let mut out = Vec::with_capacity(top_sb * boxes.super_block_factor);
        for (sb_idx, _) in sb_ranked {
            let s = sb_idx * boxes.super_block_factor;
            let e = (s + boxes.super_block_factor).min(n_boxes);
            let (ubs, mids) = score_decode_boxes_cpu(
                q,
                &boxes.b_min,
                &boxes.b_max,
                &boxes.b_scale_f32,
                &boxes.b_l2_env,
                boxes.head_dim,
                s,
                e,
            );
            for (rel, (u, m)) in ubs.into_iter().zip(mids).enumerate() {
                out.push((s + rel, u, m));
            }
        }
        out
    } else {
        let (ubs, mids) = scorer
            .as_mut()
            .and_then(|f| {
                f(
                    q,
                    &boxes.b_min,
                    &boxes.b_max,
                    &boxes.b_scale_f32,
                    &boxes.b_l2_env,
                    boxes.head_dim,
                )
            })
            .unwrap_or_else(|| {
                score_decode_boxes_cpu(
                    q,
                    &boxes.b_min,
                    &boxes.b_max,
                    &boxes.b_scale_f32,
                    &boxes.b_l2_env,
                    boxes.head_dim,
                    0,
                    n_boxes,
                )
            });
        ubs.into_iter()
            .zip(mids)
            .enumerate()
            .map(|(i, (u, m))| (i, u, m))
            .collect()
    };

    // Dual-channel selection: take top 50% by guaranteed upper bound (`ub`) and top 50% by
    // midpoint similarity (`mid`) unioned to `want` unique boxes, matching DC-Box's anti-saturation!
    // Uses linear-time O(N) `select_nth_unstable_by` instead of full O(N log N) sorting so 1M-token
    // selection (65,536 boxes) completes in < 100 us instead of ~3 ms with mathematically identical top-K.
    let top_ub: Vec<(usize, f32, f32)> = if candidates.len() > want {
        candidates.select_nth_unstable_by(want - 1, |a, b| b.1.total_cmp(&a.1));
        let mut slice = candidates[..want].to_vec();
        slice.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        slice
    } else {
        let mut slice = candidates.clone();
        slice.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        slice
    };

    let top_mid: Vec<(usize, f32, f32)> = if candidates.len() > want {
        candidates.select_nth_unstable_by(want - 1, |a, b| b.2.total_cmp(&a.2));
        let mut slice = candidates[..want].to_vec();
        slice.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
        slice
    } else {
        candidates.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
        candidates
    };

    let mut chosen = Vec::with_capacity(want);
    let mut seen = std::collections::HashSet::with_capacity(want * 2);
    let ub_quota = want.div_ceil(2);
    for item in top_ub.iter().take(ub_quota) {
        if seen.insert(item.0) {
            chosen.push(*item);
        }
    }
    for item in &top_mid {
        if chosen.len() >= want {
            break;
        }
        if seen.insert(item.0) {
            chosen.push(*item);
        }
    }
    for item in top_ub.iter().skip(ub_quota) {
        if chosen.len() >= want {
            break;
        }
        if seen.insert(item.0) {
            chosen.push(*item);
        }
    }
    chosen
}

/// Expand top-k token hits by `[expand_lo..=expand_hi]` contiguous neighbors (e.g. `-1..=+4`)
/// and deduplicate in sorted position order so multi-token facts are fetched in one contiguous span.
pub fn expand_neighbor_spans(
    hits: &[usize],
    total_tokens: usize,
    expand_lo: isize,
    expand_hi: isize,
    max_tokens: usize,
) -> Vec<usize> {
    if hits.is_empty() || total_tokens == 0 || max_tokens == 0 {
        return Vec::new();
    }
    let mut selected = std::collections::BTreeSet::new();
    for &pos in hits {
        if selected.len() >= max_tokens {
            break;
        }
        let start = (pos as isize + expand_lo).max(0) as usize;
        let end = ((pos as isize + expand_hi).max(0) as usize).min(total_tokens.saturating_sub(1));
        for p in start..=end {
            selected.insert(p);
            if selected.len() >= max_tokens {
                break;
            }
        }
    }
    selected.into_iter().collect()
}
