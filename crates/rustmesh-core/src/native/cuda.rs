// SPDX-License-Identifier: Apache-2.0
//! Keep sparse experts in compressed host RAM. Static projections can be promoted
//! without changing their quantisation levels, minima or FP32 scale factors.
use super::{
    cuda_driver::Driver,
    expert_cache::{Activity, LayerCache, Plan},
    quant::{self, half, Kind},
    Matrix, Model,
};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

pub(super) struct Device {
    pub(super) driver: Mutex<Driver>,
    pub(super) activity: Mutex<Activity>,
    cache_bytes: usize,
    cache_slots: usize,
    expert_rows: usize,
    matrices: usize,
    revision: String,
}
#[derive(Clone)]
pub(super) struct Resident {
    owner: Arc<Device>,
    ptr: u64,
    rows: usize,
    cols: usize,
}
impl Resident {
    pub fn same_device(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.owner, &other.owner)
    }

    pub fn run(&self, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        if x.len() != self.cols || y.len() != self.rows {
            return Err("Mismatched CUDA projection".into());
        }
        let mut d = self
            .owner
            .driver
            .lock()
            .map_err(|_| "CUDA worker poisoned")?;
        d.project(self.ptr, x, y)?;
        d.calls += 1;
        Ok(())
    }

    /// Execute multiple static projections that share the same input vector `x`
    /// with a single host->device upload and a single stream synchronization.
    pub fn run_batch(x: &[f32], items: &mut [(&Self, &mut [f32])]) -> Result<(), String> {
        let Some((first, _)) = items.first() else {
            return Ok(());
        };
        let owner = &first.owner;
        for (res, out) in items.iter() {
            if !Arc::ptr_eq(&res.owner, owner) {
                return Err("Batched CUDA projections must belong to the same device".into());
            }
            if x.len() != res.cols || out.len() != res.rows {
                return Err("Mismatched CUDA projection".into());
            }
        }
        let mut d = owner.driver.lock().map_err(|_| "CUDA worker poisoned")?;
        let mut pairs: Vec<(u64, &mut [f32])> = items
            .iter_mut()
            .map(|(res, out)| (res.ptr, &mut **out))
            .collect();
        d.project_batch(x, &mut pairs)?;
        d.calls += pairs.len() as u64;
        Ok(())
    }
}

// One record per 16 consecutive weights, two adjacent bytes per lane.
// Each coefficient is exactly d * signed_byte - m, evaluated in float.
fn pack(kind: Kind, src: &[u8], dst: &mut [u8], block: usize, step: usize) -> Result<(), String> {
    for (b, records) in src
        .chunks_exact(step)
        .zip(dst.chunks_exact_mut(block / 16 * 24))
    {
        for (k, record) in records.as_chunks_mut::<24>().0.iter_mut().enumerate() {
            let s = k / 2;
            let (d, m) = match kind {
                Kind::Q8 => (half(b, 0), 0.),
                Kind::Q2K => (
                    half(b, 80) * f32::from(b[k] & 15),
                    half(b, 82) * f32::from(b[k] >> 4),
                ),
                Kind::Q3K => (half(b, 108) * quant::q3_scale(&b[96..108], k), 0.),
                Kind::Q4K | Kind::Q5K => {
                    let (sc, min) = quant::scale_min(&b[4..16], s);
                    (half(b, 0) * sc, half(b, 2) * min)
                }
                Kind::Q6K => (half(b, 208) * f32::from(b[192 + k] as i8), 0.),
                _ => return Err("Unsupported CUDA scale encoding".into()),
            };
            record[..4].copy_from_slice(&d.to_le_bytes());
            record[4..8].copy_from_slice(&m.to_le_bytes());
            for (lane, slot) in record[8..].iter_mut().enumerate() {
                let i = k * 16 + lane / 2 + 8 * (lane % 2);
                let (h, g, j) = (i / 128, s % 4, i % 32);
                *slot = match kind {
                    Kind::Q8 => b[2 + i],
                    Kind::Q2K => (b[16 + h * 32 + j] >> (2 * g)) & 3,
                    Kind::Q3K => {
                        let q = (b[32 + h * 32 + j] >> (2 * g)) & 3;
                        q.wrapping_sub(if b[j] & (1 << s) == 0 { 4 } else { 0 })
                    }
                    Kind::Q4K | Kind::Q5K => {
                        let (off, hi) = if kind == Kind::Q5K {
                            (48, ((b[16 + j] >> s) & 1) << 4)
                        } else {
                            (16, 0)
                        };
                        ((b[off + 32 * (s / 2) + j] >> (4 * (s % 2))) & 15) | hi
                    }
                    Kind::Q6K => {
                        let lo = (b[h * 64 + g % 2 * 32 + j] >> (4 * (g / 2))) & 15;
                        let hi = (b[128 + h * 32 + j] >> (2 * g)) & 3;
                        (lo | (hi << 4)).wrapping_sub(32)
                    }
                    _ => return Err("Unsupported CUDA coefficient encoding".into()),
                };
            }
        }
    }
    Ok(())
}

fn stage(d: &mut Driver, m: &Matrix, cols: usize, rows: usize) -> Result<Option<u64>, String> {
    let block = match m.kind {
        Kind::Q8 => 32,
        Kind::Q2K | Kind::Q3K | Kind::Q4K | Kind::Q5K | Kind::Q6K => 256,
        _ => return Ok(None),
    };
    if !rows.is_multiple_of(16)
        || rows == 0
        || cols == 0
        || !cols.is_multiple_of(block)
        || quant::row_bytes(m.kind, cols)? != m.stride
        || rows > d.out_capacity()
    {
        return Ok(None);
    }
    let step = quant::row_bytes(m.kind, block)?;
    let pitch = cols / 16 * 24;
    let bytes = rows.checked_mul(pitch).ok_or("Projection size overflow")?;
    let Some(ptr) = d.allocate(bytes)? else {
        return Ok(None);
    };
    let batch = ((16 << 20) / pitch).max(1).min(rows);
    let mut staging = vec![0u8; batch * pitch];
    for (idx, chunk) in m.data.chunks(m.stride * batch).enumerate() {
        let packed = &mut staging[..chunk.len() / m.stride * pitch];
        packed
            .par_chunks_exact_mut(pitch)
            .zip(chunk.par_chunks_exact(m.stride))
            .try_for_each(|(dst, src)| pack(m.kind, src, dst, block, step))?;
        d.upload(ptr, idx * batch * pitch, packed)?;
    }

    // Run the real kernel before admission. Compare sampled output with
    // independent, expanded GGUF rows accumulated in double precision.
    let mut x = vec![0.; cols];
    let mut y = vec![0.; rows];
    m.row(0, &mut x);
    d.project(ptr, &x, &mut y)?;
    let mut w = vec![0.; cols];
    for i in [0, rows / 2, rows - 1] {
        m.row(i, &mut w);
        let (sum, mag) = w
            .iter()
            .zip(&x)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .fold((0., 0.), |(sum, mag), v| (sum + v, mag + v.abs()));
        let diff = (f64::from(y[i]) - sum).abs();
        if !diff.is_finite() || diff > mag * 1e-5 + 1e-10 {
            return Err(format!(
                "CUDA projection parity failed for {:?} row {i}",
                m.kind
            ));
        }
        d.verified += 1;
    }
    Ok(Some(ptr))
}

fn resolve_default_cuda_device() -> Result<i32, String> {
    match std::env::var("RUSTMESH_NATIVE_CUDA_DEVICE") {
        Ok(raw) if !raw.trim().is_empty() => raw
            .trim()
            .parse::<i32>()
            .ok()
            .filter(|&idx| idx >= 0)
            .ok_or_else(|| format!("Invalid RUSTMESH_NATIVE_CUDA_DEVICE value: {raw}")),
        _ => Ok(0),
    }
}

impl Model {
    pub fn enable_cuda(&mut self, budget_mib: u64) -> Result<(), String> {
        let device_index = resolve_default_cuda_device()?;
        self.enable_cuda_on_device(budget_mib, device_index)
    }

    pub fn enable_cuda_on_device(
        &mut self,
        budget_mib: u64,
        device_index: i32,
    ) -> Result<(), String> {
        if self.cuda.is_some() {
            return Err("CUDA already enabled".into());
        }
        let contract = crate::quixicore_conformance_registry()
            .into_iter()
            .find(|e| {
                e.component_id == "quixicore-cuda"
                    && e.execution_admitted
                    && !e.pinned_revision.is_empty()
                    && e.spdx_licence.is_some()
            })
            .ok_or("CUDA capability unavailable")?;
        let s = &self.shape;
        // These handles only clone the compressed allocation's Arc.
        let expert_weights = self
            .hybrid
            .iter()
            .map(|layer| layer.local.clone())
            .collect::<Vec<_>>();
        let (experts, active) = s.hybrid.as_ref().map_or((0, 0), |h| (h.experts, h.active));
        let mut candidates = vec![(&mut self.output, s.dim)];
        if let Some(h) = &s.hybrid {
            for layer in &mut self.hybrid {
                candidates.extend(layer.projections(s, h));
            }
        }
        for layer in &mut self.layers {
            candidates.extend([
                (&mut layer.q, s.dim),
                (&mut layer.k, s.dim),
                (&mut layer.v, s.dim),
                (&mut layer.o, s.dim),
                (&mut layer.gate, s.dim),
                (&mut layer.up, s.dim),
                (&mut layer.down, s.hidden),
            ]);
        }
        let capacity = candidates
            .iter()
            .map(|(m, n)| (*n).max(m.data.len() / m.stride))
            .max()
            .ok_or("No projections")?;
        let group_width = s
            .dim
            .max(s.hidden)
            .checked_mul(active)
            .ok_or("Invalid expert batch")?;
        let batch_out = if let Some(h) = &s.hybrid {
            let delta_pair = (2 * h.groups + 2 * h.ranks).saturating_mul(h.state);
            let attn_triple = (2 * s.heads * s.width).saturating_add(2 * s.kv);
            delta_pair.max(attn_triple)
        } else {
            (s.dim.saturating_add(2 * s.kv)).max(s.hidden.saturating_mul(2))
        };
        let cap = capacity.max(group_width);
        let out_cap = cap.max(batch_out);
        let mut driver = Driver::open_device(budget_mib, cap, out_cap, device_index)?;
        // Verify PTX SwiGLU parity before admitting any CUDA execution.
        let swiglu_gate = [
            -120.0, -10.0, -2.5, -0.5, -1e-4, 0.0, 1e-4, 0.5, 2.5, 10.0, 120.0, -1.25, 3.75, -0.05,
            0.05, 7.25,
        ];
        let swiglu_up = [
            1.5, -2.0, 0.75, -1.25, 3.0, 2.0, -3.0, 1.25, -0.75, 2.0, -1.5, 0.5, -0.25, 4.0, -4.0,
            0.125,
        ];
        driver.verify_swiglu(&swiglu_gate, &swiglu_up)?;

        let mut prepared = Vec::new();
        for (m, cols) in candidates {
            let rows = m.data.len() / m.stride;
            if let Some(ptr) = self.pool.install(|| stage(&mut driver, m, cols, rows))? {
                prepared.push((m, ptr, rows, cols));
            }
        }
        if prepared.is_empty() {
            return Err("No eligible projection fits the requested CUDA budget".into());
        }
        // Only publish the matrices after the entire upload and parity pass.
        let plan = Plan::new(&mut driver, &expert_weights, s.dim, experts, active)?;
        let owner = Arc::new(Device {
            driver: Mutex::new(driver),
            activity: Mutex::new(Activity::default()),
            cache_bytes: plan.bytes,
            cache_slots: plan.slots,
            expert_rows: plan.verified,
            matrices: prepared.len(),
            revision: contract.pinned_revision,
        });
        for (m, ptr, rows, cols) in prepared {
            m.resident = Some(Resident {
                owner: owner.clone(),
                ptr,
                rows,
                cols,
            });
        }
        for (layer, state) in self.hybrid.iter_mut().zip(plan.layers) {
            layer.cache = state.map(|s| LayerCache::new(s, owner.clone()));
        }
        self.cuda = Some(owner);
        Ok(())
    }

    pub fn cuda_status(&self) -> Option<Value> {
        let gpu = self.cuda.as_ref()?;
        let d = gpu.driver.lock().ok()?;
        let mut status = json!({
            "expert_cache_bytes":gpu.cache_bytes,"expert_cache_slots":gpu.cache_slots,"expert_verified_rows":gpu.expert_rows,
            "device_name":d.name,"device_index":d.device_index,"budget_mib":d.budget_mib,
            "resident_bytes":d.used,"matrices":gpu.matrices,
            "matvec_calls":d.calls,"matvec_calls_scope":"worker_static_projections",
            "verified_rows":d.verified,
            "cuda_contract_revision":gpu.revision,
        });
        if let Some(sample) = gpu.activity.lock().ok()?.sample() {
            status["expert_activity"] = sample;
        }
        Some(status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{
        cuda_driver::{Driver, ExpertBatch},
        grids,
        quant::{self, Grid, Kind},
    };

    fn synthetic_bytes(seed: u64, len: usize, kind: Kind) -> Vec<u8> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = vec![0u8; len];
        for b in &mut out {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 24) as u8;
        }
        // Keep FP16 scale fields finite and moderate (exponent 10..15 => ~0.03..1.5)
        let block_bytes = match kind {
            Kind::Q8 => 34,
            Kind::Q2K => 84,
            Kind::Q3K => 110,
            Kind::Q4K => 144,
            Kind::Q5K => 176,
            Kind::Q6K => 210,
            Kind::Packed(Grid::IQ1S) => 50,
            Kind::Packed(Grid::IQ2XXS) => 66,
            Kind::Packed(Grid::IQ2XS) => 74,
            Kind::Packed(Grid::IQ3XXS) => 98,
            Kind::Packed(Grid::IQ3S) => 110,
            Kind::Packed(Grid::IQ2S) => 82,
            _ => return out,
        };
        for blk in out.chunks_exact_mut(block_bytes) {
            let set_f16 = |b: &mut [u8], off: usize, idx: usize| {
                let bits: u16 =
                    0x3400 | ((idx as u16).wrapping_mul(173).wrapping_add(41) & 0x03ff); // ~0.25..0.5
                let le = bits.to_le_bytes();
                b[off] = le[0];
                b[off + 1] = le[1];
            };
            match kind {
                Kind::Q8 | Kind::Packed(_) => set_f16(blk, 0, seed as usize),
                Kind::Q2K => {
                    set_f16(blk, 80, seed as usize);
                    set_f16(blk, 82, seed as usize + 7);
                }
                Kind::Q3K => set_f16(blk, 108, seed as usize),
                Kind::Q4K | Kind::Q5K => {
                    set_f16(blk, 0, seed as usize);
                    set_f16(blk, 2, seed as usize + 3);
                }
                Kind::Q6K => set_f16(blk, 208, seed as usize),
                _ => {}
            }
        }
        out
    }

    fn codebook_bytes(kind_id: u32) -> Vec<u8> {
        match kind_id {
            16 => grids::IQ2XXS.iter().flat_map(|v| v.to_le_bytes()).collect(),
            17 => grids::IQ2XS.iter().flat_map(|v| v.to_le_bytes()).collect(),
            18 => grids::IQ3XXS.iter().flat_map(|v| v.to_le_bytes()).collect(),
            19 => grids::IQ1S.iter().flat_map(|v| v.to_le_bytes()).collect(),
            21 => grids::IQ3S.iter().flat_map(|v| v.to_le_bytes()).collect(),
            22 => grids::IQ2S.iter().flat_map(|v| v.to_le_bytes()).collect(),
            _ => Vec::new(),
        }
    }

    #[test]
    fn cuda_ptx_kernels_and_fused_expert_mlp_match_cpu_reference() {
        let Ok(mut driver) = Driver::open_device(1536, 4096, 4096, 0) else {
            // Host has no accessible CUDA GPU/driver; skip gracefully.
            return;
        };
        assert_eq!(driver.device_index, 0);
        // Out-of-range device index must fail cleanly.
        assert!(Driver::open_device(1536, 512, 512, 999).is_err());

        // 1. Verify SwiGLU kernel across full dynamic range.
        let g: Vec<f32> = (-64..64).map(|i| i as f32 * 0.25).collect();
        let u: Vec<f32> = (-64..64).map(|i| (i as f32 * 0.13).cos() * 2.0).collect();
        driver.verify_swiglu(&g, &u).unwrap();

        // 2. Verify static 32-lane `project` and batched `project_batch` across all static formats.
        let cols = 512usize;
        let rows = 64usize;
        let input: Vec<f32> = (0..cols).map(|i| ((i * 7) as f32 * 0.05).sin()).collect();
        let mut batch_ptrs = Vec::new();
        let mut batch_refs = Vec::new();
        for (idx, kind) in [
            Kind::Q8,
            Kind::Q2K,
            Kind::Q3K,
            Kind::Q4K,
            Kind::Q5K,
            Kind::Q6K,
        ]
        .into_iter()
        .enumerate()
        {
            let block = if kind == Kind::Q8 { 32 } else { 256 };
            let step = quant::row_bytes(kind, block).unwrap();
            let stride = quant::row_bytes(kind, cols).unwrap();
            let raw = synthetic_bytes(100 + idx as u64, rows * stride, kind);
            let pitch = cols / 16 * 24;
            let mut packed = vec![0u8; rows * pitch];
            for (dst, src) in packed
                .chunks_exact_mut(pitch)
                .zip(raw.chunks_exact(stride))
            {
                pack(kind, src, dst, block, step).unwrap();
            }
            let ptr = driver.allocate(packed.len()).unwrap().unwrap();
            driver.upload(ptr, 0, &packed).unwrap();

            let mut expected = vec![0.0f32; rows];
            for (r, row_bytes) in raw.chunks_exact(stride).enumerate() {
                expected[r] = quant::dot(kind, row_bytes, &input);
            }
            let mut got = vec![0.0f32; rows];
            driver.project(ptr, &input, &mut got).unwrap();
            for r in 0..rows {
                let diff = (f64::from(got[r]) - f64::from(expected[r])).abs();
                let tol = f64::from(expected[r]).abs() * 1e-4 + 1e-4;
                assert!(
                    diff <= tol,
                    "project parity failed for {kind:?} row {r}: got={} expected={}",
                    got[r],
                    expected[r]
                );
            }
            batch_ptrs.push(ptr);
            batch_refs.push(expected);
        }
        let mut batch_outs: Vec<Vec<f32>> = batch_ptrs.iter().map(|_| vec![0.0f32; rows]).collect();
        {
            let mut pairs: Vec<(u64, &mut [f32])> = batch_ptrs
                .iter()
                .copied()
                .zip(batch_outs.iter_mut().map(Vec::as_mut_slice))
                .collect();
            driver.project_batch(&input, &mut pairs).unwrap();
        }
        for (idx, (got, expected)) in batch_outs.iter().zip(&batch_refs).enumerate() {
            for r in 0..rows {
                let diff = (f64::from(got[r]) - f64::from(expected[r])).abs();
                assert!(
                    diff <= f64::from(expected[r]).abs() * 1e-4 + 1e-4,
                    "project_batch parity failed for mat {idx} row {r}"
                );
            }
        }

        // 3. Verify ALL 8 specialized 32-lane expert kernels + fused `run_expert_mlp`.
        let e_dim = 256usize;
        let e_hidden = 256usize;
        let e_count = 2usize;
        let e_input: Vec<f32> = (0..e_dim).map(|i| ((i * 5) as f32 * 0.04).cos()).collect();
        for (kind_id, kind) in [
            (10u32, Kind::Q2K),
            (11, Kind::Q3K),
            (16, Kind::Packed(Grid::IQ2XXS)),
            (17, Kind::Packed(Grid::IQ2XS)),
            (18, Kind::Packed(Grid::IQ3XXS)),
            (19, Kind::Packed(Grid::IQ1S)),
            (21, Kind::Packed(Grid::IQ3S)),
            (22, Kind::Packed(Grid::IQ2S)),
        ] {
            let cb = codebook_bytes(kind_id);
            let table_ptr = if cb.is_empty() {
                0
            } else {
                let p = driver.allocate(cb.len()).unwrap().unwrap();
                driver.upload(p, 0, &cb).unwrap();
                p
            };
            let stride = quant::row_bytes(kind, e_dim).unwrap();
            let mat_bytes = e_hidden * stride;
            let raw_gate = synthetic_bytes(1000 + u64::from(kind_id), e_count * mat_bytes, kind);
            let raw_up = synthetic_bytes(2000 + u64::from(kind_id), e_count * mat_bytes, kind);
            let raw_down = synthetic_bytes(3000 + u64::from(kind_id), e_count * mat_bytes, kind);

            let dev_base = driver.allocate(e_count * mat_bytes * 3).unwrap().unwrap();
            let mut gate_ptrs = Vec::new();
            let mut up_ptrs = Vec::new();
            let mut down_ptrs = Vec::new();
            let mut uploads = Vec::new();
            for e in 0..e_count {
                let slot_off = e * mat_bytes * 3;
                let g_off = slot_off;
                let u_off = slot_off + mat_bytes;
                let d_off = slot_off + 2 * mat_bytes;
                gate_ptrs.push(dev_base + g_off as u64);
                up_ptrs.push(dev_base + u_off as u64);
                down_ptrs.push(dev_base + d_off as u64);
                uploads.push((dev_base, g_off, &raw_gate[e * mat_bytes..(e + 1) * mat_bytes]));
                uploads.push((dev_base, u_off, &raw_up[e * mat_bytes..(e + 1) * mat_bytes]));
                uploads.push((dev_base, d_off, &raw_down[e * mat_bytes..(e + 1) * mat_bytes]));
            }

            let mut fused_out = vec![0.0f32; e_count * e_dim];
            driver
                .run_expert_mlp(
                    &uploads,
                    ExpertBatch {
                        matrices: &gate_ptrs,
                        kind: kind_id,
                        table: table_ptr,
                        cols: e_dim,
                        rows: e_hidden,
                        broadcast: true,
                    },
                    ExpertBatch {
                        matrices: &up_ptrs,
                        kind: kind_id,
                        table: table_ptr,
                        cols: e_dim,
                        rows: e_hidden,
                        broadcast: true,
                    },
                    ExpertBatch {
                        matrices: &down_ptrs,
                        kind: kind_id,
                        table: table_ptr,
                        cols: e_hidden,
                        rows: e_dim,
                        broadcast: false,
                    },
                    &e_input,
                    &mut fused_out,
                )
                .unwrap();

            // First verify individual `project_experts` on gate against exact double-precision sum.
            let mut gate_gpu = vec![0.0f32; e_count * e_hidden];
            driver
                .project_experts(
                    ExpertBatch {
                        matrices: &gate_ptrs,
                        kind: kind_id,
                        table: table_ptr,
                        cols: e_dim,
                        rows: e_hidden,
                        broadcast: true,
                    },
                    &e_input,
                    &mut gate_gpu,
                )
                .unwrap();
            let mut unpacked = vec![0.0f32; e_dim];
            for e in 0..e_count {
                let g_mat = &raw_gate[e * mat_bytes..(e + 1) * mat_bytes];
                for r in 0..e_hidden {
                    quant::unpack(kind, &g_mat[r * stride..(r + 1) * stride], &mut unpacked);
                    let (sum, mag) = unpacked
                        .iter()
                        .zip(&e_input)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .fold((0.0, 0.0), |(s, m), v| (s + v, m + v.abs()));
                    let actual = gate_gpu[e * e_hidden + r];
                    let diff = (f64::from(actual) - sum).abs();
                    assert!(
                        diff <= mag * 1e-5 + 1e-10,
                        "project_experts parity failed for {kind:?} (id={kind_id}) expert {e} row {r}: actual={actual} sum={sum} mag={mag}"
                    );
                }
            }

            // Now compare fused GPU MLP result against independent double-precision CPU reference.
            for e in 0..e_count {
                let mut h = vec![0.0f32; e_hidden];
                let g_mat = &raw_gate[e * mat_bytes..(e + 1) * mat_bytes];
                let u_mat = &raw_up[e * mat_bytes..(e + 1) * mat_bytes];
                let d_mat = &raw_down[e * mat_bytes..(e + 1) * mat_bytes];
                for r in 0..e_hidden {
                    let gv = quant::dot(kind, &g_mat[r * stride..(r + 1) * stride], &e_input);
                    let uv = quant::dot(kind, &u_mat[r * stride..(r + 1) * stride], &e_input);
                    h[r] = gv * uv / (1.0 + (-gv).exp());
                }
                for r in 0..e_dim {
                    quant::unpack(kind, &d_mat[r * stride..(r + 1) * stride], &mut unpacked);
                    let (expected, mag) = unpacked
                        .iter()
                        .zip(&h)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .fold((0.0, 0.0), |(s, m), v| (s + v, m + v.abs()));
                    let actual = fused_out[e * e_dim + r];
                    let diff = (f64::from(actual) - expected).abs();
                    let tol = mag * 1e-4 + 1e-3;
                    assert!(
                        diff <= tol,
                        "fused expert MLP parity failed for {kind:?} (id={kind_id}) expert {e} row {r}: actual={actual} expected={expected} mag={mag}"
                    );
                }
            }
        }
    }
}
