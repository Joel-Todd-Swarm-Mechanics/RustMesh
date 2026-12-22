//! Single-token gated delta recurrence with request-local convolution and state.
//! The recurrence follows equation 10 of Gated Delta Networks (arXiv 2412.06464).
//! The GGUF head axis is value-lane major, then key-group major.

use super::{decode::inner, weights::Matrix};
use rayon::prelude::*;

pub(super) struct Delta {
    pub qkv: Matrix,
    pub gate: Matrix,
    pub alpha: Matrix,
    pub beta: Matrix,
    pub out: Matrix,
    pub conv: Vec<f32>,
    pub dt: Vec<f32>,
    /// Stored negative decay coefficients, already transformed from A_log.
    pub a: Vec<f32>,
    /// Multiplicative per-channel output RMS scales.
    pub norm: Vec<f32>,
}

pub(super) struct Cache {
    heads: usize,
    groups: usize,
    width: usize,
    kernel: usize,
    cursor: usize,
    history: Vec<f32>,
    state: Vec<f32>,
    projected: Vec<f32>,
    filtered: Vec<f32>,
    gate: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    mixed: Vec<f32>,
}

impl Cache {
    /// Caller validates nonzero dimensions, divisibility and allocation bounds.
    pub(super) fn new(heads: usize, groups: usize, width: usize, kernel: usize) -> Self {
        let channels = (2 * groups + heads) * width;
        Self {
            heads,
            groups,
            width,
            kernel,
            cursor: 0,
            history: vec![0.; channels * kernel],
            state: vec![0.; heads * width * width],
            projected: vec![0.; channels],
            filtered: vec![0.; channels],
            gate: vec![0.; heads * width],
            alpha: vec![0.; heads],
            beta: vec![0.; heads],
            mixed: vec![0.; heads * width],
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f32) -> f32 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}

impl Delta {
    /// Produce one projected token, with no residual addition.
    ///
    /// QKV uses consecutive Q, K and V regions. Within the V region, GGUF
    /// transposes the source's [key group, value lane] axes. Accordingly,
    /// physical value head h reads key group h % groups. Alpha, beta, gates
    /// and the recurrent state share this physical head order.
    pub(super) fn forward(
        &self,
        cache: &mut Cache,
        normed: &[f32],
        output: &mut [f32],
        eps: f32,
    ) -> Result<(), String> {
        let Cache {
            heads,
            groups,
            width,
            kernel,
            cursor,
            history,
            state,
            projected,
            filtered,
            gate,
            alpha,
            beta,
            mixed,
        } = cache;
        let (heads, groups, width, kernel) = (*heads, *groups, *width, *kernel);
        debug_assert!(heads > 0 && groups > 0 && heads.is_multiple_of(groups));
        debug_assert!(width > 0 && kernel > 0 && eps > 0.);
        debug_assert_eq!(self.conv.len(), projected.len() * kernel);
        debug_assert_eq!(self.dt.len(), heads);
        debug_assert_eq!(self.a.len(), heads);
        debug_assert_eq!(self.norm.len(), width);

        let (pg, (ar, br)) = rayon::join(
            || Matrix::mul_pair(&self.qkv, &self.gate, normed, projected, gate),
            || {
                rayon::join(
                    || self.alpha.mul(normed, alpha),
                    || self.beta.mul(normed, beta),
                )
            },
        );

        pg?;
        ar?;
        br?;
        let position = *cursor;
        filtered
            .par_iter_mut()
            .zip(history.par_chunks_mut(kernel))
            .zip(projected.par_iter())
            .zip(self.conv.par_chunks_exact(kernel))
            .for_each(|(((dst, ring), &src), weights)| {
                ring[position] = src;
                // Kernel coefficients run from the oldest input to the newest.
                let split = position + 1;
                let mut sum = 0.;
                for (w, x) in weights
                    .iter()
                    .zip(ring[split..].iter().chain(&ring[..split]))
                {
                    sum += w * x;
                }
                *dst = silu(sum);
            });
        *cursor = (*cursor + 1) % kernel;

        let key_channels = groups * width;
        filtered[..2 * key_channels]
            .par_chunks_mut(width)
            .for_each(|row| {
                let inv_l2 = (inner(row, row) + eps).sqrt().recip();
                for x in row {
                    *x *= inv_l2;
                }
            });

        let (queries, rest) = filtered.split_at(key_channels);
        let (keys, values) = rest.split_at(key_channels);
        let query_scale = (width as f32).sqrt().recip();
        state
            .par_chunks_mut(width * width)
            .zip(mixed.par_chunks_mut(width))
            .enumerate()
            .for_each(|(h, (memory, out))| {
                let group_start = (h % groups) * width;
                let query = &queries[group_start..group_start + width];
                let key = &keys[group_start..group_start + width];
                let value = &values[h * width..(h + 1) * width];
                let decay = (self.a[h] * softplus(alpha[h] + self.dt[h])).exp();
                let strength = sigmoid(beta[h]);

                // Decay precedes the old-value lookup in the gated delta rule.
                // Each contiguous row stores the key axis for one value channel.
                for ((row, &v), y) in memory.chunks_mut(width).zip(value).zip(out.iter_mut()) {
                    for x in row.iter_mut() {
                        *x *= decay;
                    }
                    let error = strength * (v - inner(row, key));
                    for (x, &k) in row.iter_mut().zip(key) {
                        *x += error * k;
                    }
                    *y = inner(row, query) * query_scale;
                }

                let inv_rms = (inner(out, out) / width as f32 + eps).sqrt().recip();
                let gates = &gate[h * width..(h + 1) * width];
                for ((y, &weight), &g) in out.iter_mut().zip(&self.norm).zip(gates) {
                    *y *= inv_rms * weight * silu(g);
                }
            });
        self.out.mul(mixed, output)
    }
}
