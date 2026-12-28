//! Dense grouped-query attention with request-local FP32 or Q8_0 KV cache.
use super::{weights::Matrix, KvCacheQuant, Model, Shape};
use rayon::prelude::*;

pub(super) const BATCH: usize = 32;
const Q8_BLOCK: usize = 32;
const HORIZON_BOX_BLOCK: usize = 16;
const HORIZON_HOT_RING: usize = 512;
const HORIZON_TOP_BOXES: usize = 24;

/// Request-local KV tensor storage supporting exact `F32` (default),
/// block-quantized `Q8_0` (~3.5x less RAM), or `HorizonL4` (`Q8_0` + per-16-token
/// IEEE-754-sound `DC-Box` bounding envelopes for `O(1)` sparse cold-context retrieval).
pub(super) enum KvBuffer {
    F32 {
        data: Vec<f32>,
        stride: usize,
    },
    Q8 {
        quants: Vec<i8>,
        scales: Vec<f32>,
        stride: usize,
        blocks_per_row: usize,
    },
    HorizonL4 {
        quants: Vec<i8>,
        scales: Vec<f32>,
        stride: usize,
        blocks_per_row: usize,
        box_min: Vec<f32>,
        box_max: Vec<f32>,
    },
    TurboQuant4 {
        rows: Vec<Option<crate::horizon_kv::TurboQuantVector>>,
        stride: usize,
    },
}

impl KvBuffer {
    pub(super) fn new(quant: KvCacheQuant, rows: usize, stride: usize) -> Result<Self, String> {
        match quant {
            KvCacheQuant::F32 => {
                let n = rows.checked_mul(stride).ok_or("KV length overflow")?;
                let mut data = Vec::new();
                data.try_reserve_exact(n)
                    .map_err(|_| "Insufficient memory for attention cache")?;
                data.resize(n, 0.0);
                Ok(Self::F32 { data, stride })
            }
            KvCacheQuant::Q8_0 | KvCacheQuant::HorizonL4 => {
                let blocks_per_row = stride.div_ceil(Q8_BLOCK);
                let q_len = rows.checked_mul(stride).ok_or("KV length overflow")?;
                let s_len = rows
                    .checked_mul(blocks_per_row)
                    .ok_or("KV scale length overflow")?;
                let mut quants = Vec::new();
                quants
                    .try_reserve_exact(q_len)
                    .map_err(|_| "Insufficient memory for quantized attention cache")?;
                quants.resize(q_len, 0);
                let mut scales = Vec::new();
                scales
                    .try_reserve_exact(s_len)
                    .map_err(|_| "Insufficient memory for quantized attention scales")?;
                scales.resize(s_len, 0.0);
                if quant == KvCacheQuant::HorizonL4 {
                    let n_boxes = rows.div_ceil(HORIZON_BOX_BLOCK);
                    let b_len = n_boxes.checked_mul(stride).ok_or("HorizonKV box overflow")?;
                    Ok(Self::HorizonL4 {
                        quants,
                        scales,
                        stride,
                        blocks_per_row,
                        box_min: vec![f32::INFINITY; b_len],
                        box_max: vec![f32::NEG_INFINITY; b_len],
                    })
                } else {
                    Ok(Self::Q8 {
                        quants,
                        scales,
                        stride,
                        blocks_per_row,
                    })
                }
            }
            KvCacheQuant::TurboQuant4 => {
                let mut vec_rows = Vec::new();
                vec_rows
                    .try_reserve_exact(rows)
                    .map_err(|_| "Insufficient memory for TurboQuant4 KV rows")?;
                vec_rows.resize(rows, None);
                Ok(Self::TurboQuant4 {
                    rows: vec_rows,
                    stride,
                })
            }
        }
    }

    pub(super) fn empty(quant: KvCacheQuant, stride: usize) -> Self {
        match quant {
            KvCacheQuant::F32 => Self::F32 {
                data: Vec::new(),
                stride,
            },
            KvCacheQuant::Q8_0 => Self::Q8 {
                quants: Vec::new(),
                scales: Vec::new(),
                stride,
                blocks_per_row: stride.div_ceil(Q8_BLOCK),
            },
            KvCacheQuant::HorizonL4 => Self::HorizonL4 {
                quants: Vec::new(),
                scales: Vec::new(),
                stride,
                blocks_per_row: stride.div_ceil(Q8_BLOCK),
                box_min: Vec::new(),
                box_max: Vec::new(),
            },
            KvCacheQuant::TurboQuant4 => Self::TurboQuant4 {
                rows: Vec::new(),
                stride,
            },
        }
    }

    pub(super) fn resize_rows(&mut self, rows: usize) {
        match self {
            Self::F32 { data, stride } => data.resize(rows * *stride, 0.0),
            Self::Q8 {
                quants,
                scales,
                stride,
                blocks_per_row,
            } => {
                quants.resize(rows * *stride, 0);
                scales.resize(rows * *blocks_per_row, 0.0);
            }
            Self::HorizonL4 {
                quants,
                scales,
                stride,
                blocks_per_row,
                box_min,
                box_max,
            } => {
                quants.resize(rows * *stride, 0);
                scales.resize(rows * *blocks_per_row, 0.0);
                let n_boxes = rows.div_ceil(HORIZON_BOX_BLOCK);
                let target = n_boxes * *stride;
                if box_min.len() < target {
                    box_min.resize(target, f32::INFINITY);
                    box_max.resize(target, f32::NEG_INFINITY);
                }
            }
            Self::TurboQuant4 {
                rows: vec_rows, ..
            } => {
                vec_rows.resize(rows, None);
            }
        }
    }

    pub(super) fn write_row(&mut self, row: usize, src: &[f32]) {
        match self {
            Self::F32 { data, stride } => {
                debug_assert_eq!(src.len(), *stride);
                let base = row * *stride;
                data[base..base + *stride].copy_from_slice(src);
            }
            Self::Q8 {
                quants,
                scales,
                stride,
                blocks_per_row,
            } => {
                debug_assert_eq!(src.len(), *stride);
                let q_base = row * *stride;
                let s_base = row * *blocks_per_row;
                for (b, chunk) in src.chunks(Q8_BLOCK).enumerate() {
                    let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = amax / 127.0;
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    scales[s_base + b] = scale;
                    let dst = &mut quants[q_base + b * Q8_BLOCK..q_base + b * Q8_BLOCK + chunk.len()];
                    for (slot, &v) in dst.iter_mut().zip(chunk) {
                        *slot = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
            Self::HorizonL4 {
                quants,
                scales,
                stride,
                blocks_per_row,
                box_min,
                box_max,
            } => {
                debug_assert_eq!(src.len(), *stride);
                let q_base = row * *stride;
                let s_base = row * *blocks_per_row;
                let box_idx = row / HORIZON_BOX_BLOCK;
                let b_base = box_idx * *stride;
                for (b, chunk) in src.chunks(Q8_BLOCK).enumerate() {
                    let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = amax / 127.0;
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    scales[s_base + b] = scale;
                    let dst = &mut quants[q_base + b * Q8_BLOCK..q_base + b * Q8_BLOCK + chunk.len()];
                    for (j, (slot, &v)) in dst.iter_mut().zip(chunk).enumerate() {
                        let qi = (v * inv).round().clamp(-127.0, 127.0) as i8;
                        *slot = qi;
                        let deq = f32::from(qi) * scale;
                        let col = b * Q8_BLOCK + j;
                        let bi = b_base + col;
                        if bi < box_min.len() {
                            if deq < box_min[bi] {
                                box_min[bi] = deq;
                            }
                            if deq > box_max[bi] {
                                box_max[bi] = deq;
                            }
                        }
                    }
                }
            }
            Self::TurboQuant4 { rows, stride } => {
                debug_assert_eq!(src.len(), *stride);
                if row < rows.len() {
                    rows[row] = Some(crate::horizon_kv::TurboQuantVector::quantize(
                        src,
                        crate::horizon_kv::TurboQuantPrecision::Turbo4Qjl,
                    ));
                }
            }
        }
    }

    pub(super) fn select_horizon_positions(
        &self,
        row_base: usize,
        history: usize,
        offset: usize,
        query: &[f32],
    ) -> Option<Vec<usize>> {
        let Self::HorizonL4 {
            stride,
            box_min,
            box_max,
            ..
        } = self
        else {
            return None;
        };
        if history <= HORIZON_HOT_RING + HORIZON_BOX_BLOCK * 4 {
            return None;
        }
        let cold_end = history - HORIZON_HOT_RING;
        let first_box = row_base / HORIZON_BOX_BLOCK;
        let last_box = (row_base + cold_end) / HORIZON_BOX_BLOCK;
        let n_cold_boxes = last_box.saturating_sub(first_box);
        if n_cold_boxes <= HORIZON_TOP_BOXES {
            return None;
        }
        let d = query.len();
        let (q_pos, q_neg, q_norm) = crate::horizon_kv::split_decode_query(query);
        let margin = crate::horizon_kv::higham_f32_margin_coeff(d) * q_norm;

        let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(n_cold_boxes);
        for b in first_box..last_box {
            let base = b * *stride + offset;
            if base + d > box_min.len() {
                break;
            }
            let lo = &box_min[base..base + d];
            let hi = &box_max[base..base + d];
            let mut ub = 0.0f32;
            let mut mid = 0.0f32;
            let mut env_sq = 0.0f32;
            for j in 0..d {
                ub += q_pos[j] * hi[j] + q_neg[j] * lo[j];
                mid += query[j] * (lo[j] + hi[j]);
                let m = lo[j].abs().max(hi[j].abs());
                env_sq += m * m;
            }
            scored.push((b, ub + margin * env_sq.sqrt(), 0.5 * mid));
        }
        let mut by_ub = scored.clone();
        by_ub.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        scored.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));

        let mut chosen_boxes = std::collections::BTreeSet::new();
        let half = HORIZON_TOP_BOXES / 2;
        for item in by_ub.iter().take(half) {
            chosen_boxes.insert(item.0);
        }
        for item in &scored {
            if chosen_boxes.len() >= HORIZON_TOP_BOXES {
                break;
            }
            chosen_boxes.insert(item.0);
        }
        let mut positions = Vec::with_capacity(HORIZON_TOP_BOXES * HORIZON_BOX_BLOCK + HORIZON_HOT_RING);
        for b in chosen_boxes {
            let t_start = (b * HORIZON_BOX_BLOCK).saturating_sub(row_base);
            let t_end = ((b + 1) * HORIZON_BOX_BLOCK)
                .saturating_sub(row_base)
                .min(cold_end);
            for t in t_start..t_end {
                positions.push(t);
            }
        }
        for t in cold_end..history {
            positions.push(t);
        }
        Some(positions)
    }

    #[inline]
    pub(super) fn dot_head(&self, row: usize, offset: usize, query: &[f32]) -> f32 {
        match self {
            Self::F32 { data, stride } => {
                let start = row * *stride + offset;
                inner(query, &data[start..start + query.len()])
            }
            Self::Q8 {
                quants,
                scales,
                stride,
                blocks_per_row,
            }
            | Self::HorizonL4 {
                quants,
                scales,
                stride,
                blocks_per_row,
                ..
            } => {
                let q_base = row * *stride + offset;
                let s_base = row * *blocks_per_row;
                if offset.is_multiple_of(Q8_BLOCK) {
                    let first_block = offset / Q8_BLOCK;
                    let mut total = 0.0f32;
                    for (b, q_chunk) in query.chunks(Q8_BLOCK).enumerate() {
                        let scale = scales[s_base + first_block + b];
                        let k_chunk = &quants[q_base + b * Q8_BLOCK..q_base + b * Q8_BLOCK + q_chunk.len()];
                        total += scale * dot_i8_f32(k_chunk, q_chunk);
                    }
                    total
                } else {
                    let mut total = 0.0f32;
                    for (j, &qv) in query.iter().enumerate() {
                        let col = offset + j;
                        let scale = scales[s_base + col / Q8_BLOCK];
                        total += qv * f32::from(quants[q_base + j]) * scale;
                    }
                    total
                }
            }
            Self::TurboQuant4 { rows, .. } => {
                let Some(Some(tq)) = rows.get(row) else {
                    return 0.0;
                };
                if offset == 0 && query.len() == tq.original_dim {
                    let pq = crate::horizon_kv::TurboQuantPreparedQuery::from_query(query);
                    tq.dot_prepared_query(&pq)
                } else {
                    let mut recon = Vec::with_capacity(tq.original_dim);
                    tq.dequantize(&mut recon);
                    let end = (offset + query.len()).min(recon.len());
                    if offset < end {
                        inner(&query[..end - offset], &recon[offset..end])
                    } else {
                        0.0
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn axpy_head(&self, row: usize, offset: usize, weight: f32, out: &mut [f32]) {
        match self {
            Self::F32 { data, stride } => {
                let start = row * *stride + offset;
                let end = start + out.len();
                for (dst, &v) in out.iter_mut().zip(&data[start..end]) {
                    *dst += weight * v;
                }
            }
            Self::Q8 {
                quants,
                scales,
                stride,
                blocks_per_row,
            }
            | Self::HorizonL4 {
                quants,
                scales,
                stride,
                blocks_per_row,
                ..
            } => {
                let q_base = row * *stride + offset;
                let s_base = row * *blocks_per_row;
                if offset.is_multiple_of(Q8_BLOCK) {
                    let first_block = offset / Q8_BLOCK;
                    for (b, dst_chunk) in out.chunks_mut(Q8_BLOCK).enumerate() {
                        let ws = weight * scales[s_base + first_block + b];
                        let v_chunk = &quants[q_base + b * Q8_BLOCK..q_base + b * Q8_BLOCK + dst_chunk.len()];
                        for (dst, &vq) in dst_chunk.iter_mut().zip(v_chunk) {
                            *dst += ws * f32::from(vq);
                        }
                    }
                } else {
                    for (j, dst) in out.iter_mut().enumerate() {
                        let col = offset + j;
                        let ws = weight * scales[s_base + col / Q8_BLOCK];
                        *dst += ws * f32::from(quants[q_base + j]);
                    }
                }
            }
            Self::TurboQuant4 { rows, .. } => {
                let Some(Some(tq)) = rows.get(row) else {
                    return;
                };
                let mut recon = Vec::with_capacity(tq.original_dim);
                tq.dequantize(&mut recon);
                let end = (offset + out.len()).min(recon.len());
                if offset < end {
                    for (dst, &v) in out[..end - offset].iter_mut().zip(&recon[offset..end]) {
                        *dst += weight * v;
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn byte_len(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * std::mem::size_of::<f32>(),
            Self::Q8 { quants, scales, .. } => {
                quants.len() + scales.len() * std::mem::size_of::<f32>()
            }
            Self::HorizonL4 {
                quants,
                scales,
                box_min,
                box_max,
                ..
            } => {
                quants.len()
                    + (scales.len() + box_min.len() + box_max.len()) * std::mem::size_of::<f32>()
            }
            Self::TurboQuant4 { rows, .. } => rows
                .iter()
                .filter_map(|r| r.as_ref().map(|v| v.packed_bytes()))
                .sum(),
        }
    }
}

#[inline]
fn dot_i8_f32(q: &[i8], x: &[f32]) -> f32 {
    let mut sum = [0.0f32; 8];
    for (qc, xc) in q.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0.iter()) {
        for j in 0..8 {
            sum[j] += f32::from(qc[j]) * xc[j];
        }
    }
    let tail = q.len() / 8 * 8;
    sum.iter().sum::<f32>()
        + q[tail..]
            .iter()
            .zip(&x[tail..])
            .map(|(&qv, &xv)| f32::from(qv) * xv)
            .sum::<f32>()
}

pub(super) struct Session {
    keys: KvBuffer,
    values: KvBuffer,
    capacity: usize,
    past: usize,
    freq: Vec<f32>,
    hybrid: Vec<super::hybrid::State>,
}

#[inline]
pub(super) fn inner(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = [0.; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0.iter()) {
        for j in 0..8 {
            sum[j] += x[j] * y[j]
        }
    }
    let tail = a.len() / 8 * 8;
    sum.iter().sum::<f32>()
        + a[tail..]
            .iter()
            .zip(&b[tail..])
            .map(|(x, y)| x * y)
            .sum::<f32>()
}
pub(super) fn normalize(x: &[f32], w: &[f32], eps: f32, y: &mut [f32]) {
    for (src, row) in x.chunks_exact(w.len()).zip(y.chunks_exact_mut(w.len())) {
        let scale = (inner(src, src) / w.len() as f32 + eps).sqrt().recip();
        for ((o, &i), &f) in row.iter_mut().zip(src).zip(w) {
            *o = i * scale * f
        }
    }
}
fn rotate(x: &mut [f32], width: usize, cos_sin: &[(f32, f32)]) {
    for head in x.chunks_exact_mut(width) {
        for (pair, &(sin, cos)) in head.as_chunks_mut::<2>().0.iter_mut().zip(cos_sin) {
            let a = pair[0];
            let b = pair[1];
            pair[0] = a * cos - b * sin;
            pair[1] = b * cos + a * sin;
        }
    }
}

impl Session {
    pub(super) fn new(s: &Shape, capacity: usize, kv_quant: KvCacheQuant) -> Result<Self, String> {
        let mut hybrid = Vec::new();
        if let Some(h) = &s.hybrid {
            for &recurrent in &h.recurrent {
                hybrid.push(super::hybrid::State::new(h, s.kv, recurrent, kv_quant));
            }
        }
        let rows = capacity
            .checked_mul(if hybrid.is_empty() { s.blocks } else { 0 })
            .ok_or("KV length overflow")?;
        Ok(Self {
            hybrid,
            keys: KvBuffer::new(kv_quant, rows, s.kv)?,
            values: KvBuffer::new(kv_quant, rows, s.kv)?,
            capacity,
            past: 0,
            freq: (0..s.width / 2)
                .map(|i| s.base.powf(-2. * i as f32 / s.width as f32))
                .collect(),
        })
    }
    pub(super) fn past(&self) -> usize {
        self.past
    }
    pub(super) fn forward(&mut self, m: &Model, ids: &[u32], predict: bool) -> Result<u32, String> {
        let s = &m.shape;
        let n = ids.len();
        let mut residual = vec![0.; s.dim * n];
        for (i, &id) in ids.iter().enumerate() {
            m.embedding
                .row(id as usize, &mut residual[i * s.dim..(i + 1) * s.dim]);
        }
        let mut normed = vec![0.; n * s.dim];
        if !m.hybrid.is_empty() {
            for (layer, cache) in m.hybrid.iter().zip(&mut self.hybrid) {
                for (offset, row) in residual.chunks_exact_mut(s.dim).enumerate() {
                    layer.forward(s, cache, self.past + offset, row)?;
                }
            }
        }
        let mut q = vec![0.; n * s.dim];
        let mut k_tmp = vec![0.; n * s.kv];
        let mut v_tmp = vec![0.; n * s.kv];
        let mut attn = vec![0.; n * s.dim];
        let mut projected = vec![0.; n * s.dim];
        let mut gate = vec![0.; n * s.hidden];
        let mut up = vec![0.; n * s.hidden];
        let rotations = (0..n)
            .map(|t| {
                self.freq
                    .iter()
                    .map(|f| (*f * (self.past + t) as f32).sin_cos())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let scale = (s.width as f32).sqrt().recip();
        let per_group = s.heads / (s.kv / s.width);
        let past = self.past;
        for (i, layer) in m.layers.iter().enumerate() {
            let layer_row_base = i * self.capacity;
            normalize(&residual, &layer.att, s.rms, &mut normed);
            if n == 1 {
                Matrix::mul_triple(
                    &layer.q,
                    &layer.k,
                    &layer.v,
                    &normed,
                    &mut q,
                    &mut k_tmp,
                    &mut v_tmp,
                )?;
            } else {
                let (qr, (kr, vr)) = rayon::join(
                    || layer.q.project(&normed, &mut q, n),
                    || {
                        rayon::join(
                            || layer.k.project(&normed, &mut k_tmp, n),
                            || layer.v.project(&normed, &mut v_tmp, n),
                        )
                    },
                );
                qr?;
                kr?;
                vr?;
            }
            for (t, rotation) in rotations.iter().enumerate() {
                rotate(&mut q[t * s.dim..(t + 1) * s.dim], s.width, rotation);
                let k_slice = &mut k_tmp[t * s.kv..(t + 1) * s.kv];
                rotate(k_slice, s.width, rotation);
                self.keys.write_row(layer_row_base + past + t, k_slice);
                self.values.write_row(
                    layer_row_base + past + t,
                    &v_tmp[t * s.kv..(t + 1) * s.kv],
                );
            }
            let keys_ref = &self.keys;
            let values_ref = &self.values;
            attn.par_chunks_mut(s.width).enumerate().for_each_init(
                || Vec::<f32>::with_capacity(past + n),
                |logits, (head, out)| {
                    let offset = head % s.heads / per_group * s.width;
                    let history = past + head / s.heads + 1;
                    let query = &q[head * s.width..(head + 1) * s.width];
                    logits.clear();
                    let mut peak = f32::NEG_INFINITY;
                    if let Some(active_rows) =
                        keys_ref.select_horizon_positions(layer_row_base, history, offset, query)
                    {
                        for &t in &active_rows {
                            let z = keys_ref.dot_head(layer_row_base + t, offset, query) * scale;
                            peak = peak.max(z);
                            logits.push(z);
                        }
                        let mut total = 0.;
                        for l in logits.iter_mut() {
                            *l = (*l - peak).exp();
                            total += *l;
                        }
                        out.fill(0.);
                        for (&t, &weight) in active_rows.iter().zip(logits.iter()) {
                            values_ref.axpy_head(layer_row_base + t, offset, weight / total, out);
                        }
                    } else {
                        for t in 0..history {
                            let z = keys_ref.dot_head(layer_row_base + t, offset, query) * scale;
                            peak = peak.max(z);
                            logits.push(z);
                        }
                        let mut total = 0.;
                        for l in logits.iter_mut() {
                            *l = (*l - peak).exp();
                            total += *l;
                        }
                        out.fill(0.);
                        for (t, &weight) in logits.iter().enumerate() {
                            values_ref.axpy_head(layer_row_base + t, offset, weight / total, out);
                        }
                    }
                },
            );
            layer.o.project(&attn, &mut projected, n)?;
            for (dst, src) in residual.iter_mut().zip(&projected) {
                *dst += src
            }
            normalize(&residual, &layer.ffn, s.rms, &mut normed);
            if n == 1 {
                Matrix::mul_pair(&layer.gate, &layer.up, &normed, &mut gate, &mut up)?;
            } else {
                let (gr, ur) = rayon::join(
                    || layer.gate.project(&normed, &mut gate, n),
                    || layer.up.project(&normed, &mut up, n),
                );
                gr?;
                ur?;
            }
            for (g, &u) in gate.iter_mut().zip(&up) {
                *g = *g / (1. + (-*g).exp()) * u
            }
            layer.down.project(&gate, &mut projected, n)?;
            for (dst, src) in residual.iter_mut().zip(&projected) {
                *dst += src
            }
        }
        self.past += n;
        if !predict {
            return Ok(0);
        }
        normalize(
            &residual[(n - 1) * s.dim..],
            &m.norm,
            s.rms,
            &mut normed[..s.dim],
        );
        let mut logits = vec![0.; s.vocab];
        m.output.mul(&normed[..s.dim], &mut logits)?;
        let mut winner = 0;
        for (i, v) in logits.iter().enumerate() {
            if !v.is_finite() {
                return Err("Non-finite output from native decoder".into());
            }
            if *v > logits[winner] {
                winner = i
            }
        }
        Ok(winner as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_kv_buffer_matches_f32_and_cuts_memory_by_over_3x() {
        let rows = 32;
        let stride = 256;
        let width = 128;
        let mut f32_k = KvBuffer::new(KvCacheQuant::F32, rows, stride).unwrap();
        let mut q8_k = KvBuffer::new(KvCacheQuant::Q8_0, rows, stride).unwrap();
        let mut f32_v = KvBuffer::new(KvCacheQuant::F32, rows, stride).unwrap();
        let mut q8_v = KvBuffer::new(KvCacheQuant::Q8_0, rows, stride).unwrap();

        for r in 0..rows {
            let k_row: Vec<f32> = (0..stride)
                .map(|i| ((r * 17 + i * 13) as f32 * 0.031).sin() * 2.5)
                .collect();
            let v_row: Vec<f32> = (0..stride)
                .map(|i| ((r * 11 + i * 7) as f32 * 0.027).cos() * 1.75)
                .collect();
            f32_k.write_row(r, &k_row);
            q8_k.write_row(r, &k_row);
            f32_v.write_row(r, &v_row);
            q8_v.write_row(r, &v_row);
        }
        assert!(q8_k.byte_len() * 3 < f32_k.byte_len());

        let query: Vec<f32> = (0..width).map(|i| (i as f32 * 0.07).sin()).collect();
        let q_norm = inner(&query, &query).sqrt();
        for head in 0..2 {
            let off = head * width;
            let mut out_f32 = vec![0.0f32; width];
            let mut out_q8 = vec![0.0f32; width];
            for r in 0..rows {
                let d_f32 = f32_k.dot_head(r, off, &query);
                let d_q8 = q8_k.dot_head(r, off, &query);
                // Per-element Q8_0 quantization error <= amax/254; relative to ||q||*||k|| it is < 0.003.
                let k_norm_bound = (width as f32).sqrt() * 2.5;
                assert!(
                    (d_f32 - d_q8).abs() <= q_norm * k_norm_bound * 0.005,
                    "row {r} head {head}: f32={d_f32} q8={d_q8}"
                );
                let w = 1.0 / rows as f32;
                f32_v.axpy_head(r, off, w, &mut out_f32);
                q8_v.axpy_head(r, off, w, &mut out_q8);
            }
            for (a, b) in out_f32.iter().zip(&out_q8) {
                assert!((a - b).abs() < 0.02, "value drift f32={a} q8={b}");
            }
        }
    }

    #[test]
    fn horizon_l4_kv_buffer_recalls_planted_cold_needle_while_pruning_irrelevant_blocks() {
        let rows = 1_536;
        let width = 128;
        let needle_row = 37;
        let mut hkv_k = KvBuffer::new(KvCacheQuant::HorizonL4, rows, width).unwrap();
        let needle: Vec<f32> = (0..width).map(|i| ((i as f32) * 0.23).cos() * 4.5).collect();
        for r in 0..rows {
            if r == needle_row {
                hkv_k.write_row(r, &needle);
            } else {
                let bg: Vec<f32> = (0..width)
                    .map(|i| ((r * 31 + i * 17) as f32 * 0.05).sin() * 0.25)
                    .collect();
                hkv_k.write_row(r, &bg);
            }
        }
        let selected = hkv_k
            .select_horizon_positions(0, rows, 0, &needle)
            .expect("HorizonL4 must activate sparse selection above hot ring");
        assert!(
            selected.contains(&needle_row),
            "Planted cold needle at row {needle_row} must be recalled by DC-Box pruning"
        );
        assert!(
            selected.len() < rows,
            "Expected sparse pruning (< {rows} rows), got {}",
            selected.len()
        );
    }
}
