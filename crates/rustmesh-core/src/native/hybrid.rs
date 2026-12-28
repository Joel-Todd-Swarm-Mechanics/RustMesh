// SPDX-License-Identifier: Apache-2.0
//! Text inference for hybrid recurrent and partial rotary GGUF blocks.
//! Sparse projections retain their expert axis and original packed weights.
use super::{
    decode::{inner, normalize, KvBuffer},
    delta,
    weights::{Matrix, Reader, Shape},
    KvCacheQuant,
};
use rayon::prelude::*;

pub(super) struct Geometry {
    pub nextn: usize,
    pub shared: usize,
    pub rope: usize,
    pub groups: usize,
    pub ranks: usize,
    pub state: usize,
    pub kernel: usize,
    pub experts: usize,
    pub active: usize,
    pub recurrent: Vec<bool>,
}
impl Geometry {
    pub fn cache_bytes(&self, s: &Shape) -> u64 {
        let channels = (2 * self.groups + self.ranks) * self.state;
        let history = channels * (self.kernel + 2) + 2 * self.ranks * (self.state + 1);
        let recurrent = (history + self.ranks * self.state * self.state) as u64 * 4;
        let regular = 8 * s.ctx as u64 * s.kv as u64;
        self.recurrent
            .iter()
            .map(|r| if *r { recurrent } else { regular })
            .sum()
    }
}
struct Attention {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    qnorm: Vec<f32>,
    knorm: Vec<f32>,
    freq: Vec<f32>,
}
enum Mixer {
    Delta(Box<delta::Delta>),
    Attention(Box<Attention>),
}
#[derive(Clone)]
pub(super) struct Experts {
    pub(super) gate: Matrix,
    pub(super) up: Matrix,
    pub(super) down: Matrix,
    pub(super) hidden: usize,
}
pub(super) struct Block {
    norm: Vec<f32>,
    post: Vec<f32>,
    mix: Mixer,
    route: Matrix,
    gate: Vec<f32>,
    pub(super) local: Experts,
    shared: Experts,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    ))]
    pub(super) cache: Option<super::expert_cache::LayerCache>,
}
pub(super) enum State {
    Recurrent(Box<delta::Cache>),
    History {
        keys: Box<KvBuffer>,
        values: Box<KvBuffer>,
    },
}
impl State {
    pub fn new(h: &Geometry, kv: usize, recurrent: bool, kv_quant: KvCacheQuant) -> Self {
        if recurrent {
            Self::Recurrent(Box::new(delta::Cache::new(
                h.ranks, h.groups, h.state, h.kernel,
            )))
        } else {
            Self::History {
                keys: Box::new(KvBuffer::empty(kv_quant, kv)),
                values: Box::new(KvBuffer::empty(kv_quant, kv)),
            }
        }
    }
}

impl Block {
    #[cfg(test)]
    pub(super) fn packed_projections(&self, dim: usize) -> [(&Matrix, usize); 6] {
        [
            (&self.local.gate, dim),
            (&self.local.up, dim),
            (&self.local.down, self.local.hidden),
            (&self.shared.gate, dim),
            (&self.shared.up, dim),
            (&self.shared.down, self.shared.hidden),
        ]
    }
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    ))]
    pub(super) fn projections(&mut self, s: &Shape, h: &Geometry) -> Vec<(&mut Matrix, usize)> {
        match &mut self.mix {
            Mixer::Delta(layer) => vec![
                (&mut layer.qkv, s.dim),
                (&mut layer.gate, s.dim),
                (&mut layer.out, h.state * h.ranks),
            ],
            Mixer::Attention(layer) => vec![
                (&mut layer.q, s.dim),
                (&mut layer.k, s.dim),
                (&mut layer.v, s.dim),
                (&mut layer.o, s.heads * s.width),
            ],
        }
    }
    pub fn load(r: &mut Reader, s: &Shape, h: &Geometry, i: usize) -> Result<Self, String> {
        let key = |name: &str| format!("blk.{i}.{name}.weight");
        let mix = if h.recurrent[i] {
            let channels = (2 * h.groups + h.ranks) * h.state;
            let inner = h.ranks * h.state;
            let kernel = r.matrix(&key("ssm_conv1d"), h.kernel, channels)?;
            let mut conv = vec![0.; h.kernel * channels];
            for (j, row) in conv.chunks_exact_mut(h.kernel).enumerate() {
                kernel.row(j, row)
            }
            let a = r.norm(&format!("blk.{i}.ssm_a"), h.ranks)?;
            if conv.iter().any(|v| !v.is_finite()) {
                return Err("Invalid convolution coefficients".into());
            }
            if a.iter().any(|x| *x >= 0.) {
                return Err("Expected negative recurrent decay coefficients".into());
            }
            Mixer::Delta(Box::new(delta::Delta {
                qkv: r.matrix(&key("attn_qkv"), s.dim, channels)?,
                gate: r.matrix(&key("attn_gate"), s.dim, inner)?,
                alpha: r.matrix(&key("ssm_alpha"), s.dim, h.ranks)?,
                beta: r.matrix(&key("ssm_beta"), s.dim, h.ranks)?,
                out: r.matrix(&key("ssm_out"), inner, s.dim)?,
                dt: r.norm(&format!("blk.{i}.ssm_dt.bias"), h.ranks)?,
                norm: r.norm(&key("ssm_norm"), h.state)?,
                a,
                conv,
            }))
        } else {
            let n = s.heads * s.width;
            Mixer::Attention(Box::new(Attention {
                q: r.matrix(&key("attn_q"), s.dim, n * 2)?,
                k: r.matrix(&key("attn_k"), s.dim, s.kv)?,
                v: r.matrix(&key("attn_v"), s.dim, s.kv)?,
                o: r.matrix(&key("attn_output"), n, s.dim)?,
                qnorm: r.norm(&key("attn_q_norm"), s.width)?,
                knorm: r.norm(&key("attn_k_norm"), s.width)?,
                freq: (0..h.rope / 2)
                    .map(|i| s.base.powf(-2. * i as f32 / h.rope as f32))
                    .collect(),
            }))
        };
        Ok(Self {
            mix,
            norm: r.norm(&key("attn_norm"), s.dim)?,
            post: r.norm(&key("post_attention_norm"), s.dim)?,
            route: r.matrix(&key("ffn_gate_inp"), s.dim, h.experts)?,
            gate: r.norm(&key("ffn_gate_inp_shexp"), s.dim)?,
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "windows", target_os = "linux")
            ))]
            cache: None,
            local: Experts {
                gate: r.tensor(&key("ffn_gate_exps"), s.dim, s.hidden, h.experts)?,
                up: r.tensor(&key("ffn_up_exps"), s.dim, s.hidden, h.experts)?,
                down: r.tensor(&key("ffn_down_exps"), s.hidden, s.dim, h.experts)?,
                hidden: s.hidden,
            },
            shared: Experts {
                gate: r.matrix(&key("ffn_gate_shexp"), s.dim, h.shared)?,
                up: r.matrix(&key("ffn_up_shexp"), s.dim, h.shared)?,
                down: r.matrix(&key("ffn_down_shexp"), h.shared, s.dim)?,
                hidden: h.shared,
            },
        })
    }
    pub fn forward(
        &self,
        s: &Shape,
        cache: &mut State,
        pos: usize,
        x: &mut [f32],
    ) -> Result<(), String> {
        let h = s.hybrid.as_ref().ok_or("Missing hybrid geometry")?;
        let mut src = vec![0.; s.dim];
        let mut dst = vec![0.; s.dim];
        normalize(x, &self.norm, s.rms, &mut src);
        match (&self.mix, cache) {
            (Mixer::Delta(layer), State::Recurrent(c)) => layer.forward(c, &src, &mut dst, s.rms),
            (Mixer::Attention(layer), State::History { keys, values }) => {
                layer.forward(s, pos, &src, &mut dst, (keys.as_mut(), values.as_mut()))
            }
            _ => return Err("Hybrid cache type mismatch".into()),
        }?;
        for (v, z) in x.iter_mut().zip(&dst) {
            *v += z
        }
        normalize(x, &self.post, s.rms, &mut src);
        let mut scores = vec![0.; h.experts];
        self.route.mul(&src, &mut scores)?;
        let mut order = (0..h.experts).collect::<Vec<_>>();
        order.select_nth_unstable_by(h.active - 1, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        order.truncate(h.active);
        // Preserve a stable reduction order across different thread counts.
        order.sort_unstable();
        let peak = order
            .iter()
            .map(|i| scores[*i])
            .fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.;
        for &i in &order {
            scores[i] = (scores[i] - peak).exp();
            total += scores[i]
        }
        let shared_scale = 1. / (1. + (-inner(&src, &self.gate)).exp());
        let cpu_eval = || {
            rayon::join(
                || {
                    order
                        .par_iter()
                        .map(|&id| self.local.eval(id, &src))
                        .collect::<Vec<_>>()
                },
                || self.shared.eval(0, &src),
            )
        };
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        ))]
        let (routed, shared) = match &self.cache {
            Some(cache) => cache.evaluate(&self.local, &self.shared, &order, &src)?,
            None => cpu_eval(),
        };
        #[cfg(not(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        )))]
        let (routed, shared) = cpu_eval();
        for (v, z) in x.iter_mut().zip(shared) {
            *v += z * shared_scale
        }
        for (id, update) in order.into_iter().zip(routed) {
            let weight = scores[id] / total;
            for (v, z) in x.iter_mut().zip(update) {
                *v += z * weight
            }
        }
        Ok(())
    }
}
impl Experts {
    pub(super) fn eval(&self, id: usize, src: &[f32]) -> Vec<f32> {
        let mut gate = vec![0.; self.hidden];
        let mut up = vec![0.; self.hidden];
        let mut out = vec![0.; src.len()];
        rayon::join(
            || self.gate.selected(id, src, &mut gate),
            || self.up.selected(id, src, &mut up),
        );
        for (x, y) in gate.iter_mut().zip(up) {
            *x = *x * y / (1. + (-*x).exp())
        }
        self.down.selected(id, &gate, &mut out);
        out
    }
}
impl Attention {
    fn forward(
        &self,
        s: &Shape,
        pos: usize,
        src: &[f32],
        out: &mut [f32],
        cache: (&mut KvBuffer, &mut KvBuffer),
    ) -> Result<(), String> {
        let (keys, values) = cache;
        let n = s.width * s.heads;
        let mut query = vec![0.; 2 * n];
        let mut key = vec![0.; s.kv];
        let mut val = vec![0.; s.kv];
        let w = s.width;
        let mut mixed = vec![0.; n];
        keys.resize_rows(pos + 1);
        values.resize_rows(pos + 1);
        Matrix::mul_triple(&self.q, &self.k, &self.v, src, &mut query, &mut key, &mut val)?;
        values.write_row(pos, &val);
        let rotations = self
            .freq
            .iter()
            .map(|f| (*f * pos as f32).sin_cos())
            .collect::<Vec<_>>();
        let norm_rotate = |source: &[f32], scale: &[f32], row: &mut [f32]| {
            normalize(source, scale, s.rms, row);
            let (left, right) = row.split_at_mut(rotations.len());
            for ((a, b), &(sin, cos)) in left.iter_mut().zip(right).zip(&rotations) {
                let first = *a;
                *a = first * cos - *b * sin;
                *b = first * sin + *b * cos;
            }
        };
        let mut rotated_key = vec![0.; s.kv];
        for (k, row) in key
            .chunks_exact(w)
            .zip(rotated_key.chunks_exact_mut(w))
        {
            norm_rotate(k, &self.knorm, row);
        }
        keys.write_row(pos, &rotated_key);
        let group = s.heads / (s.kv / w);
        let factor = (w as f32).sqrt().recip();
        let history_len = pos + 1;
        let keys_ref: &KvBuffer = keys;
        let values_ref: &KvBuffer = values;
        mixed.par_chunks_mut(w).enumerate().for_each(|(i, result)| {
            let f = i / group * w;
            let mut q = vec![0.; w];
            let packed = &query[i * 2 * w..(i + 1) * 2 * w];
            norm_rotate(&packed[..w], &self.qnorm, &mut q);
            if let Some(active_rows) = keys_ref.select_horizon_positions(0, history_len, f, &q) {
                let mut scores: Vec<f32> = active_rows
                    .iter()
                    .map(|&t| keys_ref.dot_head(t, f, &q) * factor)
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.;
                for v in &mut scores {
                    *v = (*v - max).exp();
                    sum += *v;
                }
                for (&t, y) in active_rows.iter().zip(scores) {
                    values_ref.axpy_head(t, f, y / sum, result);
                }
            } else {
                let mut scores = (0..history_len)
                    .map(|t| keys_ref.dot_head(t, f, &q) * factor)
                    .collect::<Vec<_>>();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.;
                for v in &mut scores {
                    *v = (*v - max).exp();
                    sum += *v
                }
                for (t, y) in scores.into_iter().enumerate() {
                    values_ref.axpy_head(t, f, y / sum, result);
                }
            }
            for (v, g) in result.iter_mut().zip(&packed[w..]) {
                *v /= 1. + (-*g).exp()
            }
        });
        self.o.mul(&mixed, out)
    }
}
