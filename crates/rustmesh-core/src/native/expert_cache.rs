// SPDX-License-Identifier: Apache-2.0
//! A separate bounded pool per layer keeps a scan of other layers from
//! displacing this layer's frequently routed experts. Store original GGUF
//! blocks. A miss can be streamed once or executed directly from host RAM.
use super::{
    cuda::Device,
    cuda_driver::{Driver, ExpertBatch},
    grids::*,
    hybrid::Experts,
    quant::{self, Grid, Kind},
    Matrix,
};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Default)]
pub(super) struct Activity {
    hits: u64,
    uploads: u64,
    cpu: u64,
    transferred: u64,
    copy_us: u64,
    projection_us: u64,
    cpu_us: u64,
    joint_us: u64,
    groups: u64,
    gpu_groups: u64,
}
impl Activity {
    pub fn sample(&self) -> Option<Value> {
        (self.groups > 0).then(|| {
            json!({
                "scope":"worker_cumulative_completed_groups",
                "groups":self.groups,"gpu_groups":self.gpu_groups,"expert_kernel_launches":3*self.gpu_groups,
                "cache_hits":self.hits,"streamed_experts":self.uploads,
                "cpu_experts": self.cpu, "weight_upload_bytes":self.transferred,
                "upload_us":self.copy_us,"grouped_projection_us":self.projection_us,
                "cpu_including_shared_us":self.cpu_us,"parallel_region_us":self.joint_us
            })
        })
    }
}

fn format_id(k: Kind) -> Option<u32> {
    Some(match k {
        Kind::Q2K => 10,
        Kind::Q3K => 11,
        Kind::Packed(g) => match g {
            Grid::IQ2XXS => 16,
            Grid::IQ2XS => 17,
            Grid::IQ3XXS => 18,
            Grid::IQ1S => 19,
            Grid::IQ3S => 21,
            Grid::IQ2S => 22,
        },
        _ => return None,
    })
}
fn codebook(id: u32) -> Vec<u8> {
    match id {
        16 => IQ2XXS.iter().flat_map(|v| v.to_le_bytes()).collect(),
        17 => IQ2XS.iter().flat_map(|v| v.to_le_bytes()).collect(),
        18 => IQ3XXS.iter().flat_map(|v| v.to_le_bytes()).collect(),
        19 => IQ1S.iter().flat_map(|v| v.to_le_bytes()).collect(),
        21 => IQ3S.iter().flat_map(|v| v.to_le_bytes()).collect(),
        22 => IQ2S.iter().flat_map(|v| v.to_le_bytes()).collect(),
        _ => Vec::new(),
    }
}
#[derive(Clone, Copy)]
struct Axis {
    kind: u32,
    table: u64,
    cols: usize,
    rows: usize,
    offset: usize,
    bytes: usize,
}
impl Axis {
    fn new(m: &Matrix, cols: usize, rows: usize, experts: usize, offset: usize) -> Option<Self> {
        let bytes = rows.checked_mul(m.stride)?;
        if !cols.is_multiple_of(256)
            || !rows.is_multiple_of(16)
            || quant::row_bytes(m.kind, cols).ok()? != m.stride
            || bytes.checked_mul(experts)? != m.data.len()
        {
            return None;
        }
        Some(Self {
            kind: format_id(m.kind)?,
            table: 0,
            cols,
            rows,
            offset,
            bytes,
        })
    }
    fn batch<'a>(self, matrices: &'a [u64], broadcast: bool) -> ExpertBatch<'a> {
        ExpertBatch {
            matrices,
            kind: self.kind,
            table: self.table,
            cols: self.cols,
            rows: self.rows,
            broadcast,
        }
    }
    fn project(
        self,
        driver: &mut Driver,
        bases: &[u64],
        input: &[f32],
        broadcast: bool,
    ) -> Result<Vec<f32>, String> {
        let matrices = bases
            .iter()
            .map(|&p| p + self.offset as u64)
            .collect::<Vec<_>>();
        let mut output = vec![0.; self.rows * bases.len()];
        driver.project_experts(self.batch(&matrices, broadcast), input, &mut output)?;
        Ok(output)
    }
}
fn axes(m: &Experts, dim: usize, experts: usize) -> Option<[Axis; 3]> {
    let gate = Axis::new(&m.gate, dim, m.hidden, experts, 0)?;
    let up = Axis::new(&m.up, dim, m.hidden, experts, gate.bytes)?;
    let down = Axis::new(
        &m.down,
        m.hidden,
        dim,
        experts,
        gate.bytes.checked_add(up.bytes)?,
    )?;
    Some([gate, up, down])
}

struct Slot {
    id: Option<usize>,
    touched: u64,
}
pub(super) struct Store {
    axes: [Axis; 3],
    base: u64,
    stride: usize,
    slots: Vec<Slot>,
    index: Vec<Option<usize>>,
    frequency: Vec<u32>,
    epoch: u64,
    timing: Costs,
}
pub(super) struct LayerCache {
    state: Mutex<Store>,
    gpu: Arc<Device>,
}

#[derive(Default)]
struct Costs {
    transfer: f64,
    compute: f64,
    cpu: f64,
}
impl Costs {
    fn admit(&self, hits: usize, misses: usize) -> usize {
        if misses == 0 {
            return 0;
        }
        if self.transfer <= 0. || self.cpu <= 0. || self.compute <= 0. {
            return misses.div_ceil(2);
        }
        // Balance the transfer + grouped solve against the concurrently
        // scheduled host jobs, including the always-active shared expert.
        let overlap = ((misses + 1) as f64 * self.cpu - hits as f64 * self.compute)
            / (self.cpu + self.compute + self.transfer);
        (overlap.round() as usize).min(misses)
    }
    fn observe(&mut self, copied: usize, on_gpu: usize, on_cpu: usize, times: [u64; 3]) {
        let update = |avg: &mut f64, n: usize, us: u64| {
            if n > 0 && us > 0 {
                let sample = us as f64 / n as f64;
                *avg = if *avg > 0. {
                    *avg * 0.75 + sample * 0.25
                } else {
                    sample
                };
            }
        };
        update(&mut self.transfer, copied, times[0]);
        update(&mut self.compute, on_gpu, times[1]);
        update(&mut self.cpu, on_cpu + 1, times[2]);
    }
}
impl Store {
    fn place_sync(&mut self, driver: &mut Driver, m: &Experts, id: usize) -> Result<u64, String> {
        let slot = if let Some(slot) = self.index[id] {
            slot
        } else {
            let slot = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, x)| x.touched != self.epoch)
                .min_by_key(|(_, x)| x.touched)
                .map(|(s, _)| s)
                .ok_or("Expert group exceeds reserved slots")?;
            if let Some(old) = self.slots[slot].id.take() {
                self.index[old] = None
            }
            // Invalidate the old slot before writing. Only publish a new
            // mapping once all three independent matrix copies have finished.
            for (a, matrix) in self.axes.iter().zip([&m.gate, &m.up, &m.down]) {
                let start = id * a.bytes;
                driver.upload(
                    self.base,
                    slot * self.stride + a.offset,
                    &matrix.data[start..start + a.bytes],
                )?;
            }
            self.slots[slot].id = Some(id);
            self.index[id] = Some(slot);
            slot
        };
        self.slots[slot].touched = self.epoch;
        Ok(self.base + (slot * self.stride) as u64)
    }

    fn run(
        &mut self,
        driver: &mut Driver,
        m: &Experts,
        ids: &[usize],
        src: &[f32],
        verify: bool,
    ) -> Result<(Vec<f32>, u64, u64), String> {
        if ids.is_empty() {
            return Ok((Vec::new(), 0, 0));
        }
        if verify {
            let t = Instant::now();
            let mut bases = Vec::with_capacity(ids.len());
            for &id in ids {
                bases.push(self.place_sync(driver, m, id)?);
            }
            let copy = t.elapsed().as_micros() as u64;
            let t = Instant::now();
            let mut gate = self.axes[0].project(driver, &bases, src, true)?;
            let up = self.axes[1].project(driver, &bases, src, true)?;
            verify_rows(&m.gate, ids, src, &gate, self.axes[0], true)?;
            verify_rows(&m.up, ids, src, &up, self.axes[1], true)?;
            for (x, y) in gate.iter_mut().zip(up) {
                *x = *x * y / (1. + (-*x).exp())
            }
            let out = self.axes[2].project(driver, &bases, &gate, false)?;
            verify_rows(&m.down, ids, &gate, &out, self.axes[2], false)?;
            // Also verify fused GPU MLP output matches the verified step-by-step result.
            let gate_ptrs: Vec<u64> = bases
                .iter()
                .map(|&p| p + self.axes[0].offset as u64)
                .collect();
            let up_ptrs: Vec<u64> = bases
                .iter()
                .map(|&p| p + self.axes[1].offset as u64)
                .collect();
            let down_ptrs: Vec<u64> = bases
                .iter()
                .map(|&p| p + self.axes[2].offset as u64)
                .collect();
            let mut fused_out = vec![0.0f32; out.len()];
            driver.run_expert_mlp(
                &[],
                self.axes[0].batch(&gate_ptrs, true),
                self.axes[1].batch(&up_ptrs, true),
                self.axes[2].batch(&down_ptrs, false),
                src,
                &mut fused_out,
            )?;
            let out_scale = out
                .iter()
                .fold(0.0f64, |m, &v| m.max(f64::from(v.abs())));
            let tol = out_scale * 1e-4 + 1e-4;
            for (i, (&expected, &actual)) in out.iter().zip(&fused_out).enumerate() {
                let diff = (f64::from(actual) - f64::from(expected)).abs();
                if !diff.is_finite() || diff > tol {
                    return Err(format!(
                        "Fused expert MLP parity failed at output index {i} (expected={expected}, actual={actual})"
                    ));
                }
            }
            return Ok((out, copy, t.elapsed().as_micros() as u64));
        }

        // Hot path: reserve slots, queue all missed weight uploads asynchronously
        // through pinned staging memory, and run gate + up + GPU SwiGLU + down
        // in one fused stream submission with a single synchronization barrier.
        let mut bases = Vec::with_capacity(ids.len());
        let mut pending_slots: Vec<(usize, usize)> = Vec::new();
        let mut transfers: Vec<(u64, usize, &[u8])> = Vec::new();
        for &id in ids {
            let slot = if let Some(slot) = self.index[id] {
                self.slots[slot].touched = self.epoch;
                slot
            } else {
                let slot = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| x.touched != self.epoch)
                    .min_by_key(|(_, x)| x.touched)
                    .map(|(s, _)| s)
                    .ok_or("Expert group exceeds reserved slots")?;
                // Invalidate evicted mapping immediately and pin slot for this epoch.
                if let Some(old) = self.slots[slot].id.take() {
                    self.index[old] = None;
                }
                self.slots[slot].touched = self.epoch;
                for (a, matrix) in self.axes.iter().zip([&m.gate, &m.up, &m.down]) {
                    let start = id * a.bytes;
                    transfers.push((
                        self.base,
                        slot * self.stride + a.offset,
                        &matrix.data[start..start + a.bytes],
                    ));
                }
                pending_slots.push((slot, id));
                slot
            };
            bases.push(self.base + (slot * self.stride) as u64);
        }

        let gate_ptrs: Vec<u64> = bases
            .iter()
            .map(|&p| p + self.axes[0].offset as u64)
            .collect();
        let up_ptrs: Vec<u64> = bases
            .iter()
            .map(|&p| p + self.axes[1].offset as u64)
            .collect();
        let down_ptrs: Vec<u64> = bases
            .iter()
            .map(|&p| p + self.axes[2].offset as u64)
            .collect();
        let mut out = vec![0.0f32; self.axes[2].rows * ids.len()];
        let (copy_us, compute_us) = driver.run_expert_mlp(
            &transfers,
            self.axes[0].batch(&gate_ptrs, true),
            self.axes[1].batch(&up_ptrs, true),
            self.axes[2].batch(&down_ptrs, false),
            src,
            &mut out,
        )?;
        // Publish newly uploaded expert mappings only after stream synchronization succeeded.
        for (slot, id) in pending_slots {
            self.slots[slot].id = Some(id);
            self.index[id] = Some(slot);
        }
        Ok((out, copy_us, compute_us))
    }
}

fn verify_rows(
    m: &Matrix,
    ids: &[usize],
    input: &[f32],
    out: &[f32],
    a: Axis,
    broadcast: bool,
) -> Result<(), String> {
    let mut row = vec![0.; a.cols];
    for (batch, &id) in ids.iter().enumerate() {
        let offset = if broadcast { 0 } else { batch * a.cols };
        let x = &input[offset..offset + a.cols];
        for i in [0, a.rows / 2, a.rows - 1] {
            m.row(id * a.rows + i, &mut row);
            let (sum, mag) = row
                .iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .fold((0., 0.), |(s, m), v| (s + v, m + v.abs()));
            let delta = (f64::from(out[batch * a.rows + i]) - sum).abs();
            if !delta.is_finite() || delta > mag * 1e-5 + 1e-10 {
                return Err(format!(
                    "Expert kernel parity failed for {:?}, row {i}, group index {batch}",
                    m.kind
                ));
            }
        }
    }
    Ok(())
}

/// Divide the residual VRAM by an entire round of experts across eligible
/// layers. Even an odd mix of tensor encodings has a known byte ceiling.
pub(super) struct Plan {
    pub layers: Vec<Option<Store>>,
    pub bytes: usize,
    pub verified: usize,
    pub slots: usize,
}
impl Plan {
    pub fn new(
        driver: &mut Driver,
        weights: &[Experts],
        dim: usize,
        experts: usize,
        active: usize,
    ) -> Result<Self, String> {
        let mut plan = Self {
            layers: Vec::new(),
            bytes: 0,
            verified: 0,
            slots: 0,
        };
        if weights.is_empty() || active == 0 || experts < active {
            return Ok(plan);
        }
        let mut layout = weights
            .iter()
            .map(|m| axes(m, dim, experts))
            .collect::<Vec<_>>();
        let round = layout
            .iter()
            .flatten()
            .try_fold(0usize, |sum, g| sum.checked_add(g[2].offset + g[2].bytes))
            .ok_or("Expert byte budget overflow")?;
        if round == 0 || driver.remaining() / round < active {
            return Ok(plan);
        }
        let mut tables = std::collections::BTreeMap::new();
        for a in layout.iter_mut().flatten().flatten() {
            if let Some(&ptr) = tables.get(&a.kind) {
                a.table = ptr;
                continue;
            }
            let bytes = codebook(a.kind);
            if !bytes.is_empty() {
                let Some(ptr) = driver.allocate(bytes.len())? else {
                    return Ok(plan);
                };
                driver.upload(ptr, 0, &bytes)?;
                a.table = ptr;
            }
            tables.insert(a.kind, a.table);
        }
        let slots = (driver.remaining() / round).min(experts);
        if slots < active {
            return Ok(plan);
        }
        for (layer, m) in layout.into_iter().zip(weights) {
            let Some(axes) = layer else {
                plan.layers.push(None);
                continue;
            };
            let stride = axes[2].offset + axes[2].bytes;
            let base = driver
                .allocate(stride * slots)?
                .ok_or("Expert budget changed")?;
            let mut state = Store {
                axes,
                base,
                stride,
                slots: (0..slots)
                    .map(|_| Slot {
                        id: None,
                        touched: 0,
                    })
                    .collect(),
                index: vec![None; experts],
                frequency: vec![0; experts],
                epoch: 1,
                timing: Costs::default(),
            };
            let mut x = vec![0.; dim];
            m.gate.row(0, &mut x);
            let sample = if active > 1 {
                vec![0, experts - 1]
            } else {
                vec![0]
            };
            state.run(driver, m, &sample, &x, true)?;
            // Calibration weights should never be counted as live hits.
            state.index.fill(None);
            for slot in &mut state.slots {
                slot.id = None;
                slot.touched = 0;
            }
            plan.bytes += stride * slots;
            plan.slots += slots;
            plan.verified += sample.len() * 9;
            plan.layers.push(Some(state));
        }
        Ok(plan)
    }
}

type Updates = (Vec<Vec<f32>>, Vec<f32>);
impl LayerCache {
    pub fn new(state: Store, gpu: Arc<Device>) -> Self {
        Self {
            gpu,
            state: Mutex::new(state),
        }
    }
    pub fn evaluate(
        &self,
        local: &Experts,
        shared: &Experts,
        order: &[usize],
        src: &[f32],
    ) -> Result<Updates, String> {
        let mut guard = self.state.lock().map_err(|_| "Expert cache poisoned")?;
        let cache = &mut *guard;
        cache.epoch += 1;
        if cache.epoch.is_multiple_of(cache.index.len() as u64) {
            for n in &mut cache.frequency {
                *n /= 2;
            }
        }
        // Hits precede uploads, pinning every active slot against replacement.
        let (mut gpu, mut cpu): (Vec<_>, Vec<_>) = order
            .iter()
            .copied()
            .partition(|&id| cache.index[id].is_some());
        for &id in order {
            cache.frequency[id] = cache.frequency[id].saturating_add(1)
        }
        let hits = gpu.len();
        let uploads = cache.timing.admit(hits, cpu.len());
        cpu.sort_unstable_by_key(|&id| std::cmp::Reverse(cache.frequency[id]));
        gpu.extend(cpu.drain(..uploads));
        let start = Instant::now();
        let (fast, (slow, shared_update, cpu_us)) = rayon::join(
            || {
                let mut driver = self.gpu.driver.lock().map_err(|_| "CUDA worker poisoned")?;
                cache.run(&mut driver, local, &gpu, src, false)
            },
            || {
                let t = Instant::now();
                let (slow, shared_update) = rayon::join(
                    || {
                        cpu.par_iter()
                            .map(|&id| local.eval(id, src))
                            .collect::<Vec<_>>()
                    },
                    || shared.eval(0, src),
                );
                (slow, shared_update, t.elapsed().as_micros() as u64)
            },
        );
        let (fast, copy_us, compute_us) = fast?;
        let joint_us = start.elapsed().as_micros() as u64;
        cache
            .timing
            .observe(uploads, gpu.len(), cpu.len(), [copy_us, compute_us, cpu_us]);
        {
            let mut s = self
                .gpu
                .activity
                .lock()
                .map_err(|_| "CUDA activity poisoned")?;
            s.hits += hits as u64;
            s.uploads += uploads as u64;
            s.cpu += cpu.len() as u64;
            s.groups += 1;
            s.gpu_groups += u64::from(!gpu.is_empty());
            s.transferred += (uploads * cache.stride) as u64;
            s.copy_us += copy_us;
            s.projection_us += compute_us;
            s.cpu_us += cpu_us;
            s.joint_us += joint_us;
        }
        let mut result = vec![Vec::new(); order.len()];
        // Preserve the exact CPU reduction order regardless of placement.
        for (id, values) in gpu
            .into_iter()
            .zip(fast.chunks_exact(src.len()).map(<[f32]>::to_vec))
            .chain(cpu.into_iter().zip(slow))
        {
            let idx = order
                .binary_search(&id)
                .map_err(|_| "Expert routing mismatch")?;
            result[idx] = values;
        }
        Ok((result, shared_update))
    }
}
