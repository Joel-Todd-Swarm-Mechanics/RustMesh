//! Read the installed model, use the serving engine's context geometry and expose auditable cuts.
use super::*;
use gguf::Layout;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

pub(super) const GIB: f64 = (1_u64 << 30) as f64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitGoal {
    #[default]
    Auto,
    Capacity,
    Interactive,
    Prefill,
    Throughput,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SplitWorkload {
    pub goal: SplitGoal,
    pub context_tokens: u32,
    pub parallel_slots: u32,
    pub kv_bits: u32,
    pub prompt_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    pub cooperative: bool,
    /// Keep every routed expert tensor on the hub CPU.
    pub cpu_moe: bool,
    /// Keep routed expert tensors from the first N engine layer positions on the hub CPU.
    pub n_cpu_moe: u32,
    /// Total GPU space requested for caching CPU experts, apportioned by layer weight.
    pub moe_cache_mib: u32,
    /// Reserve embedded multi-token prediction weights when loading a drafter.
    pub load_mtp: bool,
    /// Known extra GPU-resident allocations (e.g. explicitly requested sidecars).
    pub extra_device_bytes: u64,
    /// Maximum RAM for leading blocks and host experts, including state and scratch.
    /// Zero requires full offload.
    pub max_host_layer_bytes: u64,
    /// Optional cold load limit per WAN endpoint. Counts tensor bytes, not
    /// protocol overhead or KV allocated on the remote device. Zero is unlimited.
    pub max_wan_weight_bytes: u64,
}

impl Default for SplitWorkload {
    fn default() -> Self {
        Self {
            goal: SplitGoal::Auto,
            context_tokens: 8192,
            parallel_slots: 4,
            kv_bits: 8,
            prompt_tokens: None,
            output_tokens: None,
            cooperative: false,
            cpu_moe: false,
            n_cpu_moe: 0,
            moe_cache_mib: 0,
            load_mtp: false,
            extra_device_bytes: 0,
            max_host_layer_bytes: 0,
            max_wan_weight_bytes: 0,
        }
    }
}

impl SplitWorkload {
    pub fn normalise(&mut self) {
        self.context_tokens =
            rustmesh_hw::snap_context_bucket(self.context_tokens.clamp(2048, 4_194_304));
        self.parallel_slots = self.parallel_slots.clamp(1, 16);
        self.kv_bits = match self.kv_bits {
            4 => 4,
            8 => 8,
            _ => 16,
        };
    }

    /// Use the same denominator as the engine's layer split, rounding each share up.
    pub(super) fn cache_bytes(&self, positions: usize, offloaded: usize) -> f64 {
        if self.moe_cache_mib == 0 || offloaded == 0 {
            return 0.0;
        }
        let share = (u64::from(self.moe_cache_mib) * positions as u64).div_ceil(offloaded as u64);
        (share << 20) as f64
    }
}

/// Caller-verified allocation ceilings for one model and normalised workload.
/// The source must identify non-sensitive engine allocation evidence, never a
/// fabricated measurement. Bytes cover the entire context and all slots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitMemoryBounds {
    pub source: String,
    pub architecture: String,
    pub tensor_elements: u64,
    pub context_tokens: u32,
    pub parallel_slots: u32,
    pub kv_bits: u32,
    /// Total state bytes for every repeating position, including prediction layers.
    pub block_state_bytes: Vec<u64>,
    /// Upper bound for engine graph/workspace on each participating device.
    pub workspace_bytes_per_device: u64,
    /// Additional workspace for opaque global tensors. Their stored bytes are
    /// reserved separately on every device; a zero workspace cannot admit them.
    pub auxiliary_workspace_bytes_per_device: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutSummary {
    pub architecture: String,
    pub goal: SplitGoal,
    pub workload: SplitWorkload,
    pub experts: u64,
    pub experts_used: u64,
    pub hidden_width: u64,
    /// FP32 output vector for a single token when the head is on an RPC device.
    #[serde(default)]
    pub logit_bytes_per_token: Option<u64>,
    #[serde(default)]
    pub tensor_elements: u64,
    #[serde(default)]
    pub residual_streams: u64,
    #[serde(default)]
    pub specialised_attention_blocks: usize,
    #[serde(default)]
    pub shared_cache: bool,
    pub positions: usize,
    #[serde(default)]
    pub nextn_blocks: usize,
    #[serde(default)]
    pub host_layers: usize,
    /// Routed tensors retained on the hub, including experts in any CPU prefix.
    #[serde(default)]
    pub host_expert_gib: f64,
    pub input_host_gib: f64,
    pub has_per_layer_input: bool,
    pub recurrent_blocks: usize,
    pub kv_and_state_gib: f64,
    pub estimated_state_blocks: usize,
    #[serde(default)]
    pub upper_bound_state_blocks: usize,
    #[serde(default)]
    pub memory_bound_source: Option<String>,
    #[serde(default)]
    pub opaque_auxiliary_gib: f64,
    pub missing_link_rates: usize,
    pub weights_gib: f64,
    pub remote_weight_gib: f64,
    pub wan_weight_gib: f64,
    /// Exclusive endpoints in device order. The final slot represents the output head.
    pub ends: Vec<usize>,
    pub stage_weights_gib: Vec<f64>,
    pub stage_reserves_gib: Vec<f64>,
    pub stage_budget_gib: Vec<f64>,
}

// Studio recomputes previews frequently. Invalidate on changes to any constituent shard.
// Never hold the shared lock during filesystem operations or keep tensor payloads in memory.
type Stamp = Vec<(PathBuf, u64, SystemTime)>;
fn stamp(path: &Path) -> Result<Stamp, String> {
    gguf::shard_paths(path)?
        .into_iter()
        .map(|p| {
            let m = p.metadata().map_err(|_| "Cannot stat a model shard")?;
            if !m.is_file() {
                return Err("Model must be a regular file".into());
            }
            Ok((
                p,
                m.len(),
                m.modified()
                    .map_err(|_| "Missing model modification time")?,
            ))
        })
        .collect()
}

fn layout_for(path: &Path) -> Result<Arc<Layout>, String> {
    type Cache = Mutex<Vec<(Stamp, Arc<Layout>)>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(Mutex::default);
    let key = stamp(path)?;
    if let Ok(entries) = cache.lock() {
        if let Some((_, layout)) = entries.iter().find(|(stamp, _)| *stamp == key) {
            return Ok(Arc::clone(layout));
        }
    }
    let layout = Arc::new(gguf::read_layout(path)?);
    if key != stamp(path)? {
        return Err("Model changed while reading its layout".into());
    }
    if let Ok(mut entries) = cache.lock() {
        if entries.len() >= 8 {
            entries.remove(0);
        }
        entries.push((key, Arc::clone(&layout)));
    }
    Ok(layout)
}

pub(super) struct Geometry {
    pub trunk_end: usize,
    pub logit_bytes: Option<u64>,
    pub weights: Vec<f64>,
    pub host_experts: Vec<f64>,
    pub active: Vec<f64>,
    pub operations: Vec<f64>,
    pub state: Vec<f64>,
    pub cache_reads: Vec<f64>,
    pub scratch: f64,
    pub width: u64,
    pub shared_cache: bool,
}

impl Geometry {
    pub(super) fn new(layout: &Layout, w: &SplitWorkload) -> Self {
        let output = layout.blocks.len() - 1;
        let trunk_end = output - layout.nextn_blocks;
        let mut g = Self {
            trunk_end,
            logit_bytes: layout
                .output_rows
                .and_then(|n| n.checked_mul(size_of::<f32>() as u64)),
            weights: vec![0.0],
            host_experts: vec![0.0],
            active: vec![0.0],
            operations: vec![0.0],
            state: vec![0.0],
            cache_reads: vec![0.0],
            // Graph scratch remains an estimate. Reserve it on every participating device.
            scratch: (0.45 + 0.12 * f64::from(w.parallel_slots - 1)) * GIB,
            width: layout.hidden_width * layout.residual_streams,
            shared_cache: layout.shared_cache,
        };
        let bytes_per_element = match w.kv_bits {
            4 => 18.0 / 32.0,
            8 => 34.0 / 32.0,
            _ => 2.0,
        };
        let loaded_end = if w.load_mtp { output } else { trunk_end };
        let sum = layout.blocks[..loaded_end]
            .iter()
            .map(|b| b.bytes as f64)
            .sum::<f64>()
            + layout.blocks[output].bytes as f64;
        // Unknown recurrent/custom state is explicitly identified in the result.
        // Apportion the size-only reserve to just those blocks, without duplicating context per slot.
        let unknown = sum / GIB * 8192.0 / loaded_end as f64;
        // Decode reads the populated portion of one sequence's cache. Without a
        // prompt length, rank against the configured per-sequence context.
        let context = w.context_tokens / w.parallel_slots;
        let occupied = w.prompt_tokens.map_or(context, |prompt| {
            prompt
                .saturating_add(w.output_tokens.unwrap_or(1) / 2)
                .min(context)
        });
        for (i, b) in layout.blocks.iter().enumerate() {
            // llama.cpp keeps every position in its split denominator, even
            // when the server skips NextN tensors in ordinary generation.
            if (loaded_end..output).contains(&i) {
                g.weights.push(g.weights[i]);
                g.host_experts.push(g.host_experts[i]);
                g.active.push(g.active[i]);
                g.operations.push(g.operations[i]);
                g.state.push(g.state[i]);
                g.cache_reads.push(g.cache_reads[i]);
                continue;
            }
            let host_experts = if i < output && (w.cpu_moe || i < w.n_cpu_moe as usize) {
                b.expert_bytes as f64
            } else {
                0.0
            };
            g.host_experts.push(g.host_experts[i] + host_experts);
            g.weights.push(g.weights[i] + b.bytes as f64 - host_experts);
            g.active.push(g.active[i] + b.active_bytes as f64);
            g.operations
                .push(g.operations[i] + 2.0 * b.active_parameters as f64);
            let (state, reads) = if let Some(elements) = b.recurrent_elements {
                let per_sequence = elements as f64 * 4.0;
                (per_sequence * f64::from(w.parallel_slots), per_sequence)
            } else {
                let per_token = b.kv_elements.map_or(unknown, |v| v as f64)
                    * if b.fp32_cache_bound { 4.0 } else { bytes_per_element };
                (
                    per_token * f64::from(w.context_tokens),
                    per_token * f64::from(occupied),
                )
            };
            let history = b.input_history as f64 * 4.0;
            g.state
                .push(g.state[i] + state + history * f64::from(w.parallel_slots));
            g.cache_reads.push(g.cache_reads[i] + reads + history);
        }
        g
    }

    fn apply_bounds(&mut self, layout: &Layout, w: &SplitWorkload, bounds: &SplitMemoryBounds) -> Result<(), String> {
        let output = layout.blocks.len() - 1;
        if bounds.source.trim().is_empty() || bounds.source.len() > 1024
            || bounds.architecture != layout.architecture
            || bounds.tensor_elements != layout.parameter_elements
            || bounds.context_tokens != w.context_tokens
            || bounds.parallel_slots != w.parallel_slots || bounds.kv_bits != w.kv_bits
            || bounds.block_state_bytes.len() != output
            || bounds.workspace_bytes_per_device == 0
            || (layout.auxiliary_bytes > 0 && bounds.auxiliary_workspace_bytes_per_device == 0)
        {
            return Err("Allocation bounds need model/workload identity, non-empty provenance and complete workspace ceilings.".into());
        }
        let loaded_end = if w.load_mtp { output } else { self.trunk_end };
        let old = self.state.clone();
        for i in 0..output {
            if i >= loaded_end { self.state[i + 1] = self.state[i]; continue; }
            let b = &layout.blocks[i];
            let bound = bounds.block_state_bytes[i];
            let unknown = b.kv_elements.is_none() && b.recurrent_elements.is_none();
            if unknown && bound == 0 {
                return Err(format!("Allocation bound missing for state at block {i}."));
            }
            let known = if unknown { b.input_history as f64 * 4.0 * f64::from(w.parallel_slots) }
                else { old[i + 1] - old[i] };
            let bytes = (bound as f64).max(known);
            self.state[i + 1] = self.state[i] + bytes;
            // Without calibrated occupancy, charge the full bounded state read.
            self.cache_reads[i + 1] = self.cache_reads[i] + bytes;
        }
        self.state[output + 1] = self.state[output];
        self.cache_reads[output + 1] = self.cache_reads[output];
        let opaque = layout.auxiliary_bytes.checked_add(bounds.auxiliary_workspace_bytes_per_device)
            .ok_or("Auxiliary allocation bound overflow")?;
        self.scratch = self.scratch.max(bounds.workspace_bytes_per_device as f64) + opaque as f64;
        Ok(())
    }

    pub fn resident(&self, start: usize, end: usize) -> f64 {
        let weights = self.weights[end] - self.weights[start];
        weights + self.state[end] - self.state[start] + self.scratch + weights * 0.045
    }

    /// The expert pool remains resident even when none of the dense blocks run
    /// on the CPU. GPU weight prefixes already exclude these tensors, so adding
    /// this pool once also handles a CPU prefix without charging its experts twice.
    pub fn host_resident(&self, prefix: usize) -> f64 {
        let experts = self.host_experts[self.host_experts.len() - 1];
        if prefix == 0 && experts == 0.0 {
            0.0
        } else {
            self.resident(0, prefix) + experts * 1.045
        }
    }
}

impl TrafficAwareSplitPlan {
    /// Input tables use host memory even in full-offload mode. They are separate
    /// from any spill. The daemon checks live free RAM again at dispatch.
    pub fn check_host_memory(&mut self, available_gib: f64) {
        let Some(l) = self.layout.as_ref() else {
            return;
        };
        let required = l.input_host_gib + self.host_ram_spill_gib;
        if self.ok && (!available_gib.is_finite() || required > available_gib) {
            self.ok = false;
            self.fits_in_selected_vram = false;
            self.rationale = format!(
                "Host input, CPU blocks and host experts need {required:.2} GiB. Only {available_gib:.2} GiB of host RAM is available.",
            );
        }
    }
}

struct Preview {
    nodes: Vec<NodeSplitCandidate>,
    layout: Arc<Layout>,
    policy: SplitPolicy,
    request: SplitWorkload,
    route: Result<search::Placement, String>,
}

// Repeated Studio paints should not re-run the search on identical inputs.
// A changed shard yields a different layout identity, even with the same path.
fn choose_cached(
    layout: &Arc<Layout>,
    g: &Geometry,
    nodes: &[NodeSplitCandidate],
    policy: SplitPolicy,
    w: &SplitWorkload,
) -> Result<search::Placement, String> {
    static LAST: Mutex<Option<Preview>> = Mutex::new(None);
    if let Ok(entry) = LAST.lock() {
        if let Some(p) = entry.as_ref().filter(|p| {
            Arc::ptr_eq(layout, &p.layout)
                && p.policy == policy
                && p.request == *w
                && p.nodes == nodes
        }) {
            return p.route.clone();
        }
    }
    let route = search::choose(g, nodes, policy, w);
    if let Ok(mut entry) = LAST.lock() {
        *entry = Some(Preview {
            nodes: nodes.to_vec(),
            layout: layout.clone(),
            policy,
            request: w.clone(),
            route: route.clone(),
        });
    }
    route
}

/// A CPU-only launch has a single memory pool, including on unified-memory hosts.
/// Never add a GPU allocation to the RAM reported by the OS.
pub fn cpu_budget_mib(free_mib: u64, total_mib: u64) -> u64 {
    let reserve = if total_mib >= 64 * 1024 { 4_608 } else { 3_072 };
    free_mib.min(total_mib).saturating_sub(reserve)
}

/// Model-specific expert pool and dense footprint from the shard tensor directories.
/// Active parameters exclude dormant expert slices and inactive prediction blocks.
#[derive(Clone, Debug, Serialize)]
pub struct MoeGeometry {
    pub architecture: String,
    pub layers: u32,
    pub experts: u64,
    pub top_k: u32,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub weights_gib: f64,
    pub expert_gib: f64,
    pub dense_gib: f64,
    pub live_state_gib: f64,
    pub full_state_gib: f64,
    pub unknown_state_blocks: usize,
}

pub fn inspect_moe_geometry(
    path: &Path,
    active_tokens: u32,
    max_tokens: u32,
    kv_bits: u32,
) -> Result<MoeGeometry, String> {
    let layout = layout_for(path)?;
    let top_k = u32::try_from(layout.experts_used).map_err(|_| "Invalid routed expert count")?;
    if top_k == 0 || layout.experts == 0 {
        return Err("The selected GGUF does not declare routed MoE experts".into());
    }
    let output = layout.blocks.len() - 1;
    let layers = output - layout.nextn_blocks;
    let blocks = &layout.blocks[..layers];
    let expert_bytes = blocks.iter().try_fold(0_u64, |acc, b| acc.checked_add(b.expert_bytes))
        .ok_or("Routed expert byte count overflow")?;
    if expert_bytes == 0 {
        return Err("Cannot identify routed expert tensors in the selected GGUF".into());
    }
    let mut work = SplitWorkload {
        parallel_slots: 1,
        context_tokens: max_tokens.clamp(2048, 4_194_304),
        kv_bits,
        ..Default::default()
    };
    let full = Geometry::new(&layout, &work);
    work.context_tokens = active_tokens.clamp(512, work.context_tokens);
    let live = Geometry::new(&layout, &work);
    let end = layout.blocks.len();
    let weights_gib = (live.weights[end] + layout.input_bytes as f64 + layout.auxiliary_bytes as f64) / GIB;
    let expert_gib = expert_bytes as f64 / GIB;
    Ok(MoeGeometry {
        architecture: layout.architecture.clone(),
        layers: layers as u32,
        experts: layout.experts,
        top_k,
        total_params_b: layout.parameter_elements as f64 / 1e9,
        active_params_b: live.operations[end] / 2e9,
        weights_gib,
        expert_gib,
        dense_gib: weights_gib - expert_gib,
        live_state_gib: live.state[end] / GIB,
        full_state_gib: full.state[end] / GIB,
        unknown_state_blocks: blocks.iter().filter(|b| {
            b.kv_elements.is_none() && b.recurrent_elements.is_none()
        }).count(),
    })
}

#[derive(Debug)]
pub struct CpuPlacement {
    pub context_tokens: u32,
    pub weights_gib: f64,
    pub state_gib: f64,
    pub reserve_gib: f64,
    /// Whole block and output residency. Input tensors use the separate
    /// host input allowance, just as they do for a partial GPU placement.
    pub host_layer_bytes: u64,
}

impl CpuPlacement {
    pub fn required_gib(&self) -> f64 {
        self.weights_gib + self.state_gib + self.reserve_gib
    }

    pub fn check_budget(&self, budget_mib: u64) -> Result<(), String> {
        let available = budget_mib as f64 / 1024.0;
        if self.required_gib() > available {
            return Err(format!(
                "CPU placement needs an estimated {:.2} GiB of RAM. Available after the system reserve is {available:.2} GiB.",
                self.required_gib()
            ));
        }
        Ok(())
    }
}

/// Ordinary generation, without a draft model or other sidecars. Use the
/// launcher's context bucket and only include blocks it actually loads.
pub fn plan_cpu_placement(
    path: &Path,
    context_tokens: u32,
    parallel_slots: u32,
    kv: &str,
) -> Result<CpuPlacement, String> {
    let layout = layout_for(path)?;
    let mut work = SplitWorkload {
        context_tokens,
        parallel_slots,
        kv_bits: match kv {
            "q4_0" => 4,
            "q8_0" => 8,
            "f16" => 16,
            _ => return Err("Choose Q4_0, Q8_0 or F16 for the CPU cache.".into()),
        },
        ..SplitWorkload::default()
    };
    work.normalise();
    if layout.auxiliary_bytes > 0 {
        return Err("Opaque auxiliary tensors need explicit engine placement and workspace bounds.".into());
    }
    let geometry = Geometry::new(&layout, &work);
    if layout.blocks[..geometry.trunk_end]
        .iter()
        .any(|b| b.kv_elements.is_none() && b.recurrent_elements.is_none())
    {
        return Err("The GGUF lacks enough information to size the CPU cache and state.".into());
    }
    let n = layout.blocks.len();
    let state = geometry.state[n];
    let weights = geometry.weights[n];
    Ok(CpuPlacement {
        context_tokens: work.context_tokens,
        weights_gib: (weights + layout.input_bytes as f64) / GIB,
        state_gib: state / GIB,
        reserve_gib: (geometry.resident(0, n) - weights - state) / GIB,
        host_layer_bytes: geometry.resident(0, n).ceil() as u64,
    })
}

/// Plans a real layer-split launch. Size-only browsing remains separate from admission.
pub fn plan_model_split(
    candidates: &[NodeSplitCandidate],
    model_path: &Path,
    model_total_gib: f64,
    policy: SplitPolicy,
    request: &SplitWorkload,
) -> TrafficAwareSplitPlan {
    plan_layout(
        candidates,
        layout_for(model_path),
        model_total_gib,
        policy,
        request,
    )
}

/// Plan with caller-verified engine allocation ceilings. This does not waive
/// backend compatibility or cross-device cache ownership requirements.
pub fn plan_model_split_with_bounds(
    candidates: &[NodeSplitCandidate], model_path: &Path, model_total_gib: f64,
    policy: SplitPolicy, request: &SplitWorkload, bounds: &SplitMemoryBounds,
) -> TrafficAwareSplitPlan {
    plan_layout_bounded(candidates, layout_for(model_path), model_total_gib, policy, request, Some(bounds))
}

fn budgeted_mtp_draft_max(w: &SplitWorkload, prediction_layers: usize, recommended: u32) -> u32 {
    if w.load_mtp && prediction_layers > 0 { recommended } else { 0 }
}

pub(super) fn plan_layout(
    candidates: &[NodeSplitCandidate],
    inspected: Result<Arc<Layout>, String>,
    model_total_gib: f64,
    policy: SplitPolicy,
    request: &SplitWorkload,
) -> TrafficAwareSplitPlan {
    plan_layout_bounded(candidates, inspected, model_total_gib, policy, request, None)
}

fn plan_layout_bounded(
    candidates: &[NodeSplitCandidate], inspected: Result<Arc<Layout>, String>,
    model_total_gib: f64, policy: SplitPolicy, request: &SplitWorkload,
    bounds: Option<&SplitMemoryBounds>,
) -> TrafficAwareSplitPlan {
    let mut w = request.clone();
    w.normalise();
    let mut plan = build_empty_plan(
        policy,
        model_total_gib,
        0.0,
        model_total_gib,
        score_split_candidates(candidates),
    );
    plan.host_ram_spill_gib = 0.0;
    let layout = match inspected {
        Ok(v) => v,
        Err(reason) => {
            plan.rationale = format!("Cannot verify model layout. {reason}");
            return plan;
        }
    };
    let mut geometry = Geometry::new(&layout, &w);
    if let Some(bounds) = bounds {
        if let Err(reason) = geometry.apply_bounds(&layout, &w, bounds) {
            plan.rationale = reason;
            return plan;
        }
    }
    let n = layout.blocks.len();
    let loaded = &layout.blocks[..if w.load_mtp {
        n - 1
    } else {
        geometry.trunk_end
    }];
    let experts_on_host = geometry.host_experts[n];
    if w.cpu_moe && w.n_cpu_moe > 0 {
        plan.rationale = "Choose either all CPU experts or a CPU expert layer prefix.".into();
        return plan;
    }
    if w.n_cpu_moe as usize > loaded.len() {
        plan.rationale = "CPU expert prefix exceeds the loaded layer positions.".into();
        return plan;
    }
    if (w.cpu_moe || w.n_cpu_moe > 0)
        && (layout.experts == 0 || experts_on_host <= 0.0)
    {
        plan.rationale = "The selected layer positions have no identified routed expert tensors.".into();
        return plan;
    }
    if w.moe_cache_mib > 0 && (experts_on_host == 0.0 || w.moe_cache_mib > i32::MAX as u32) {
        plan.rationale = "The specified GPU expert cache needs host-resident experts and a valid engine allocation.".into();
        return plan;
    }
    if loaded.iter().any(|b| b.expert_bytes > b.bytes) {
        plan.rationale = "Routed expert bytes exceed their containing block.".into();
        return plan;
    }
    let weights = geometry.weights[n] / GIB;
    let state = geometry.state[n] / GIB;
    let mut summary = LayoutSummary {
        architecture: layout.architecture.clone(),
        goal: w.goal,
        workload: w.clone(),
        experts: layout.experts,
        experts_used: layout.experts_used,
        hidden_width: layout.hidden_width,
        logit_bytes_per_token: geometry.logit_bytes,
        tensor_elements: layout.parameter_elements,
        residual_streams: layout.residual_streams,
        shared_cache: layout.shared_cache,
        specialised_attention_blocks: loaded.iter().filter(|b| b.specialised_attention).count(),
        positions: n,
        nextn_blocks: layout.nextn_blocks,
        host_layers: 0,
        host_expert_gib: experts_on_host / GIB,
        input_host_gib: (layout.input_bytes as f64 + layout.auxiliary_bytes as f64
            + bounds.map_or(0.0, |b| b.auxiliary_workspace_bytes_per_device as f64)) / GIB,
        has_per_layer_input: layout.has_per_layer_input,
        recurrent_blocks: loaded
            .iter()
            .filter(|b| b.recurrent_elements.is_some())
            .count(),
        kv_and_state_gib: state,
        estimated_state_blocks: loaded
            .iter()
            .filter(|b| b.kv_elements.is_none() && b.recurrent_elements.is_none())
            .count(),
        upper_bound_state_blocks: loaded.iter().filter(|b| b.fp32_cache_bound
            || (bounds.is_some() && b.kv_elements.is_none() && b.recurrent_elements.is_none())).count(),
        memory_bound_source: bounds.map(|b| b.source.clone()).or_else(||
            loaded.iter().any(|b| b.fp32_cache_bound)
                .then(|| "gguf_metadata:mla_expanded_plus_latent_fp32".into())),
        opaque_auxiliary_gib: layout.auxiliary_bytes as f64 / GIB,
        missing_link_rates: 0,
        weights_gib: weights,
        remote_weight_gib: 0.0,
        wan_weight_gib: 0.0,
        ends: Vec::new(),
        stage_weights_gib: Vec::new(),
        stage_reserves_gib: Vec::new(),
        stage_budget_gib: Vec::new(),
    };
    // On an Apple UMA hub, input tensors and GPU layers share the same pool.
    // Charge them once against that device, without inflating reported GPU weights.
    if candidates.iter().any(|c| {
        c.is_hub
            && check_candidate_eligibility(c).is_ok()
            && rustmesh_hw::is_apple_silicon_label(&c.gpu_model, &c.os_family)
    }) {
        w.extra_device_bytes = w.extra_device_bytes.saturating_add(layout.input_bytes);
    }
    // A directory describes the weights, not the engine's latent cache, sparse
    // index allocation or cross-layer cache ownership. Never approve a split
    // by pretending that an expert block has no attention state.
    if bounds.is_none() && (summary.estimated_state_blocks > 0 || layout.auxiliary_bytes > 0) {
        plan.required_vram_gib = (geometry.resident(0, n) + w.cache_bytes(n, n)) / GIB + w.extra_device_bytes as f64 / GIB;
        plan.kv_and_graph_overhead_gib = plan.required_vram_gib - weights;
        plan.rationale = format!(
            "{} has {} blocks with unresolved state and {:.2} GiB of opaque auxiliary tensors. Automatic placement needs workload-scoped engine allocation upper bounds with provenance.",
            layout.architecture, summary.estimated_state_blocks, summary.opaque_auxiliary_gib);
        plan.layout = Some(summary);
        return plan;
    }
    // Allocation ceilings affect every cut; never reuse an unbounded route cache.
    let route = if bounds.is_some() { search::choose(&geometry, candidates, policy, &w) }
        else { choose_cached(&layout, &geometry, candidates, policy, &w) };
    let (host_layers, path) = match route {
        Ok(path) => path,
        Err(reason) => {
            plan.rationale = reason;
            plan.required_vram_gib =
                (geometry.resident(0, n) + w.cache_bytes(n, n)) / GIB + w.extra_device_bytes as f64 / GIB;
            plan.kv_and_graph_overhead_gib = plan.required_vram_gib - weights;
            plan.layout = Some(summary);
            return plan;
        }
    };
    let mut start = host_layers;
    let weights = weights - geometry.weights[start] / GIB;
    plan.host_ram_spill_gib = geometry.host_resident(start) / GIB;
    if start > 0 {
        summary.host_layers = start;
        summary.weights_gib = weights;
        summary.kv_and_state_gib -= geometry.state[start] / GIB;
    }
    let mut ordered = Vec::new();
    let mut total = 0.0;
    let mut counts = Vec::new();
    for (idx, &(device, end)) in path.iter().enumerate() {
        let c = &candidates[device];
        let Some(score) = plan.all_node_scores.iter().find(|s| s.node_id == c.node_id) else {
            plan.rationale = "Missing device identity".into();
            return plan;
        };
        ordered.push(ScoredEntry {
            candidate: c,
            score,
        });
        let size = (geometry.weights[end] - geometry.weights[start]) / GIB;
        let shared = if c.is_hub && rustmesh_hw::is_apple_silicon_label(&c.gpu_model, &c.os_family)
        {
            plan.host_ram_spill_gib
        } else {
            0.0
        };
        let resident =
            (geometry.resident(start, end) + w.cache_bytes(end - start, n - host_layers)
                + search::auxiliary(c, device, candidates, &w)) / GIB
                + shared;
        let budget = stage_budget_gib(c.safe_vram_gib, path.len() == 1);
        summary.ends.push(end);
        summary.stage_weights_gib.push(size);
        summary.stage_reserves_gib.push(resident - size);
        summary.stage_budget_gib.push(budget);
        let rpc_endpoint = if c.is_hub {
            None
        } else {
            clean_rpc_endpoint(&c.rpc_endpoint)
        };
        if let Some(ep) = &rpc_endpoint {
            plan.rpc_peers_ordered.push(ep.clone());
            summary.remote_weight_gib += size;
            if score.is_wan {
                summary.wan_weight_gib += size;
            }
            let (tx, rx) = c.quic_rates.directional_gbps(c.link_bandwidth_gbps);
            summary.missing_link_rates += usize::from(tx == 0.0 || rx == 0.0);
        }
        let count = end - start;
        counts.push(count.to_string());
        total += resident;
        plan.pooled_selected_vram_gib += c.safe_vram_gib;
        plan.stages.push(PlannedSplitStage {
            stage_index: idx,
            node_id: c.node_id.clone(),
            display_name: c.display_name.clone(),
            locality_group: score.locality_group.clone(),
            is_hub: c.is_hub,
            is_wan: score.is_wan,
            rpc_endpoint,
            assigned_gib: resident,
            tensor_split_weight: count as f64,
            share_pct: round1(size * 100.0 / weights),
            composite_score: score.composite_score,
            rtt_ms: c.rtt_ms,
            mem_bandwidth_gbps: c.mem_bandwidth_gbps,
        });
        start = end;
    }
    let mut wa = build_wan_amortization_spec(&ordered, &plan.stages);
    // Keep a WAN recommendation only when the caller explicitly loads embedded
    // prediction layers and this plan has reserved their weights and full state.
    wa.recommended_draft_max = budgeted_mtp_draft_max(&w, layout.nextn_blocks, wa.recommended_draft_max);
    wa.recommended_parallel_slots = w.parallel_slots;
    wa.recommended_kv_quant = match w.kv_bits {
        4 => "q4_0",
        8 => "q8_0",
        _ => "f16",
    }
    .into();
    // One hub-facing endpoint per selected WAN stage. Subnet adjacency
    // provides no evidence of a direct inter-peer activation transfer.
    wa.cross_wan_cuts = wa.wan_peer_count;
    if summary.missing_link_rates > 0 {
        wa.adaptive_load_timeout_secs = 1800;
    }
    wa.strategy_summary = format!(
        "{} hub-facing WAN stages. Speculation requires a compatible engine and measured benefit.",
        wa.wan_peer_count
    );
    plan.uses_wan_peers = wa.active;
    plan.wan_amortization = wa;
    plan.rpc_first_tensor_split = counts.join(",");
    plan.required_vram_gib = total;
    plan.kv_and_graph_overhead_gib = total - weights;
    plan.rationale = format!(
        "{} · {:?} · {n} positions on {} devices · {weights:.2} GiB GPU weights + {:.2} GiB estimated reserves · {:.2} GiB host input tensors · {:.2} GiB WAN weights · {} blocks with unknown state geometry · {} missing link rates. Verify actual allocation at load.",
        summary.architecture, w.goal, path.len(), total-weights, summary.input_host_gib, summary.wan_weight_gib,
        summary.estimated_state_blocks, summary.missing_link_rates
    );
    if summary.nextn_blocks > 0 && !w.load_mtp {
        plan.rationale.push_str(&format!(
            " {} prediction-only positions skipped for ordinary generation.",
            summary.nextn_blocks
        ));
    }
    if summary.upper_bound_state_blocks > 0 || summary.opaque_auxiliary_gib > 0.0 {
        plan.rationale.push_str(&format!(
            " {} blocks use explicit state upper bounds; {:.2} GiB opaque tensor storage is conservatively reserved per device. Bounds are allocation estimates, not measured performance.",
            summary.upper_bound_state_blocks, summary.opaque_auxiliary_gib));
    }
    if plan.stages.last().is_some_and(|stage| !stage.is_hub) {
        if let Some(bytes) = geometry.logit_bytes {
            plan.rationale.push_str(&format!(
                " The remote output head can return {bytes} bytes per logit vector before protocol overhead."
            ));
        } else {
            plan.rationale
                .push_str(" Remote output vector size is unknown.");
        }
    }
    if host_layers > 0 {
        plan.rationale.push_str(&format!(
            " First {host_layers} blocks and selected host experts use {:.2} GiB of host RAM in addition to input tensors.",
            plan.host_ram_spill_gib
        ));
    }
    if experts_on_host > 0.0 {
        plan.rationale.push_str(&format!(
            " {:.2} GiB of routed tensors remain on the hub CPU within {:.2} GiB of host allocation. Host expert execution and transfers need runtime calibration. No throughput estimate is available.",
            summary.host_expert_gib, plan.host_ram_spill_gib
        ));
    }
    plan.layout = Some(summary);
    plan.ok = true;
    plan.fits_in_selected_vram = true;
    plan
}

#[cfg(test)]
mod allocation_tests {
    use super::*;

    fn unresolved_layout() -> Layout {
        Layout {
            architecture: "allocation_contract_test".into(),
            blocks: vec![gguf::Block { bytes: 1024, ..Default::default() },
                gguf::Block { bytes: 64, kv_elements: Some(0), ..Default::default() }],
            nextn_blocks: 0, input_bytes: 0, auxiliary_bytes: 128,
            has_per_layer_input: false, hidden_width: 8, output_rows: Some(16),
            residual_streams: 1, parameter_elements: 256, shared_cache: false,
            experts: 0, experts_used: 0,
        }
    }

    fn bounds(layout: &Layout, w: &SplitWorkload) -> SplitMemoryBounds {
        SplitMemoryBounds {
            source: "unit-test-allocation-contract".into(), architecture: layout.architecture.clone(),
            tensor_elements: layout.parameter_elements, context_tokens: w.context_tokens,
            parallel_slots: w.parallel_slots, kv_bits: w.kv_bits,
            block_state_bytes: vec![4096], workspace_bytes_per_device: 1024,
            auxiliary_workspace_bytes_per_device: 512,
        }
    }

    #[test]
    fn unresolved_recurrent_or_auxiliary_state_cannot_pass_unbounded() {
        let plan = plan_layout(&[], Ok(unresolved_layout().into()), 1.0,
            SplitPolicy::default(), &SplitWorkload::default());
        assert!(!plan.ok && plan.stages.is_empty());
        assert!(plan.rationale.contains("unresolved state"));
    }

    #[test]
    fn allocation_bounds_require_workload_identity_and_complete_evidence() {
        let layout = unresolved_layout();
        let w = SplitWorkload::default();
        let mut valid = bounds(&layout, &w);
        let mut g = Geometry::new(&layout, &w);
        let original_scratch = g.scratch;
        g.apply_bounds(&layout, &w, &valid).unwrap();
        assert_eq!(g.state[1], 4096.0);
        assert_eq!(g.state[2], 4096.0);
        assert_eq!(g.scratch, original_scratch + 640.0);
        valid.context_tokens += 1;
        assert!(Geometry::new(&layout, &w).apply_bounds(&layout, &w, &valid).is_err());
        valid.context_tokens = w.context_tokens;
        valid.source.clear();
        assert!(Geometry::new(&layout, &w).apply_bounds(&layout, &w, &valid).is_err());
        valid.source = "unit-test-allocation-contract".into();
        valid.block_state_bytes[0] = 0;
        assert!(Geometry::new(&layout, &w).apply_bounds(&layout, &w, &valid).is_err());
    }

    #[test]
    fn shared_cache_bounds_cannot_waive_device_ownership() {
        let mut layout = unresolved_layout();
        layout.shared_cache = true;
        let w = SplitWorkload { cooperative: true, ..Default::default() };
        let mut g = Geometry::new(&layout, &w);
        g.apply_bounds(&layout, &w, &bounds(&layout, &w)).unwrap();
        assert!(search::choose(&g, &[], SplitPolicy::default(), &w)
            .unwrap_err().contains("co-location"));
    }

    #[test]
    fn wan_draft_recommendation_requires_budgeted_prediction_layers() {
        let mut w = SplitWorkload::default();
        assert_eq!(budgeted_mtp_draft_max(&w, 1, 4), 0);
        w.load_mtp = true;
        assert_eq!(budgeted_mtp_draft_max(&w, 0, 4), 0);
        assert_eq!(budgeted_mtp_draft_max(&w, 1, 4), 4);
    }
}
