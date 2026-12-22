//! A hub-mediated layer split has one RPC cost per selected endpoint. Optional
//! stages may be skipped. For each device order, solve contiguous cuts by DP.
use super::profile::{Geometry, GIB};
use super::*;
use std::cmp::Ordering;
use std::collections::BTreeSet;

type Route = Vec<(usize, usize)>;
pub(super) type Placement = (usize, Route);

pub(super) fn auxiliary(
    c: &NodeSplitCandidate,
    i: usize,
    nodes: &[NodeSplitCandidate],
    w: &SplitWorkload,
) -> f64 {
    if c.is_hub && !nodes[..i].iter().any(|n| n.is_hub) {
        w.extra_device_bytes as f64
    } else {
        0.0
    }
}

#[derive(Clone, Copy, Default)]
struct Cost {
    host_layers: usize,
    unknown: usize,
    sum: f64,
    busiest: f64,
    pressure: f64,
    wan_bytes: f64,
    unmeasured_weights: f64,
    unmeasured_traffic: f64,
    wan_peers: usize,
    remotes: usize,
}

impl Cost {
    fn compare(self, rhs: Self, goal: SplitGoal) -> Ordering {
        // Host execution is a bounded fallback. Never trade GPU layers for
        // a more favourable network score when a full offload is possible.
        if self.host_layers != rhs.host_layers {
            return self.host_layers.cmp(&rhs.host_layers);
        }
        // Capacity minimises worst-device pressure. In the absence of calibrated
        // stage overlap, throughput balances the busiest stage then total work.
        // With equally incomplete telemetry, minimise inference traffic
        // exposed to an unmeasured direction before the one-time upload.
        // Otherwise the unknown return path incorrectly makes logits free.
        let exposure = self.unknown.cmp(&rhs.unknown)
            .then(self.unmeasured_traffic.total_cmp(&rhs.unmeasured_traffic));
        let primary = match goal {
            SplitGoal::Capacity => self.pressure.total_cmp(&rhs.pressure).then(exposure),
            SplitGoal::Throughput => exposure.then(self.busiest.total_cmp(&rhs.busiest)),
            // In automatic mode exhaust local/LAN capacity before expanding
            // across the WAN. Minimise bytes at risk on unmeasured links.
            SplitGoal::Auto => self
                .wan_peers
                .cmp(&rhs.wan_peers)
                .then(exposure)
                .then(self.unmeasured_weights.total_cmp(&rhs.unmeasured_weights)),
            _ => exposure,
        };
        primary
            .then(self.sum.total_cmp(&rhs.sum))
            .then(self.wan_bytes.total_cmp(&rhs.wan_bytes))
            .then(self.remotes.cmp(&rhs.remotes))
    }
}

struct Device {
    shared_host_memory: bool,
    index: usize,
    required: bool,
    remote: bool,
    wan: bool,
    cap: f64,
    single_cap: f64,
    extra: f64,
    unknown: usize,
    transport: f64,
    activation_return: f64,
    logit_return: f64,
    unmeasured_input: f64,
    unmeasured_return: f64,
    unmeasured_logits: f64,
    read_cost: f64,
    cache_cost: f64,
    missing_link_rate: bool,
    prefill_cost: f64,
}

impl Device {
    fn new(
        i: usize,
        nodes: &[NodeSplitCandidate],
        g: &Geometry,
        policy: SplitPolicy,
        w: &SplitWorkload,
    ) -> Self {
        let c = &nodes[i];
        let remote = !c.is_hub;
        let prompt = f64::from(
            w.prompt_tokens
                .unwrap_or(if w.goal == SplitGoal::Prefill {
                    w.context_tokens
                } else {
                    0
                })
                .min(w.context_tokens / w.parallel_slots),
        );
        let decode = if w.goal == SplitGoal::Prefill {
            0.0
        } else {
            f64::from(w.output_tokens.unwrap_or(1).max(1))
        };
        let batch = if w.goal == SplitGoal::Throughput {
            f64::from(w.parallel_slots)
        } else {
            1.0
        };
        let bandwidth = sanitize_non_neg(c.mem_bandwidth_gbps);
        let compute = sanitize_non_neg(c.fp16_tflops);
        let (tx, rx) = c.quic_rates.directional_gbps(c.link_bandwidth_gbps);
        let rtt = sanitize_non_neg(c.rtt_ms);
        let busy = (1.0 + f64::from(c.active_requests))
            * (1.0 + f64::from(c.gpu_util_pct.min(100)) / 100.0);
        // These are ranking terms only, never reported as benchmark rates.
        // A missing measurement adds uncertainty instead of a fictional link speed.
        let unknown = usize::from(remote && rtt == 0.0)
            + usize::from(remote && tx == 0.0)
            + usize::from(remote && rx == 0.0)
            + usize::from(bandwidth == 0.0)
            + usize::from(prompt > 0.0 && compute == 0.0);
        // A contiguous offloaded stage receives one activation. It returns
        // the next activation, or the output rows if it ends the graph.
        let activation_bytes = 2.0 * (g.width as f64) * (prompt + decode) * batch;
        let seconds = |bytes: f64, rate: f64| {
            if remote && rate > 0.0 { bytes * 8.0 / (rate * 1e9) } else { 0.0 }
        };
        let rounds = decode + f64::from(prompt > 0.0);
        let loss = sanitize_non_neg(c.packet_loss_ratio.unwrap_or_default()).min(0.99);
        // In ordinary host sampling, the output stage returns an FP32 vocabulary
        // vector per sampled token. Prompt evaluation returns only its final row.
        // Charge this only to the endpoint that actually owns the output head.
        let logits = if remote {
            g.logit_bytes.unwrap_or(0) as f64 * decode.max(f64::from(prompt > 0.0)) * batch
        } else {
            0.0
        };
        let transport = if remote {
            (rtt * 0.001 * rounds + seconds(activation_bytes, tx)) / (1.0 - loss)
        } else {
            0.0
        };
        let read_cost = if bandwidth > 0.0 {
            busy * rounds / (bandwidth * 1e9)
        } else {
            0.0
        };
        let prefill_cost = if compute > 0.0 {
            busy * prompt * batch / (compute * 1e12)
        } else {
            0.0
        };
        Self {
            index: i,
            shared_host_memory: c.is_hub
                && rustmesh_hw::is_apple_silicon_label(&c.gpu_model, &c.os_family),
            required: c.is_hub || policy == SplitPolicy::IncludeWanPool,
            remote,
            wan: is_wan_candidate(c),
            cap: stage_budget_gib(c.safe_vram_gib, false) * GIB,
            single_cap: stage_budget_gib(c.safe_vram_gib, true) * GIB,
            extra: auxiliary(c, i, nodes, w),
            unknown,
            transport,
            // Quinn loss statistics describe the sender only.
            activation_return: seconds(activation_bytes, rx),
            logit_return: seconds(logits, rx),
            unmeasured_input: if remote && tx == 0.0 { activation_bytes } else { 0.0 },
            unmeasured_return: if remote && rx == 0.0 { activation_bytes } else { 0.0 },
            unmeasured_logits: if rx == 0.0 { logits } else { 0.0 },
            read_cost,
            cache_cost: if bandwidth > 0.0 {
                busy * decode * batch / (bandwidth * 1e9)
            } else {
                0.0
            },
            missing_link_rate: remote && tx == 0.0,
            prefill_cost,
        }
    }
}

fn solve(
    order: &[usize],
    devices: &[Device],
    g: &Geometry,
    w: &SplitWorkload,
    allow_peer_only: bool,
    peak_limit: Option<Cost>,
) -> Option<(Cost, Route)> {
    let n = g.weights.len() - 1;
    // Above the launcher's endpoint limit, keeping different peer counts
    // separate prevents a cheap but exhausted prefix from hiding a feasible one.
    let tracked = order.iter().filter(|&&i| devices[i].remote).count() > 16;
    let states = (n + 1) * if tracked { 17 } else { 1 };
    let mut scores = vec![None; states];
    scores[0] = Some(Cost::default());
    // Layer-mode offload covers a suffix, including the output position.
    // Starting a path at k models exactly k contiguous CPU blocks on the hub.
    if w.max_host_layer_bytes > 0 && !g.shared_cache {
        for (k, slot) in scores.iter_mut().enumerate().take(n).skip(1) {
            if g.host_resident(k) > w.max_host_layer_bytes as f64 {
                break;
            }
            *slot = Some(Cost {
                host_layers: k,
                ..Cost::default()
            });
        }
    }
    let mut parents = Vec::with_capacity(order.len());
    let compare_goal = if peak_limit.is_some() {
        SplitGoal::Interactive
    } else {
        w.goal
    };
    let complete = |scores: &[Option<Cost>], depth: usize| {
        (n..states)
            .step_by(n + 1)
            .filter_map(|i| scores[i].map(|score| (i, score, depth)))
            .min_by(|a, b| a.1.compare(b.1, compare_goal))
    };
    let mut peer_result = None;
    for (depth, &d) in order.iter().enumerate() {
        let device = &devices[d];
        // RPC devices precede every local GPU. Keep a complete remote route
        // before entering that fixed local order. Omitting the entire group
        // is expressible with --device RPC0,...; skipping one local GPU isn't.
        if allow_peer_only && !device.remote && depth > 0 && devices[order[depth - 1]].remote {
            peer_result = complete(&scores, depth);
        }
        let mut next = if device.required {
            vec![None; states]
        } else {
            scores.clone()
        };
        let mut from = (0..states).collect::<Vec<_>>();
        for (state, &prev) in scores.iter().enumerate() {
            let Some(prev) = prev else { continue };
            let start = state % (n + 1);
            if w.cooperative && start == prev.host_layers && !device.remote {
                continue;
            }
            if device.remote && prev.remotes >= 16 {
                continue;
            }
            let remotes = prev.remotes + usize::from(device.remote);
            let row = if tracked { remotes * (n + 1) } else { 0 };
            let shared = if device.shared_host_memory {
                g.host_resident(prev.host_layers)
            } else {
                0.0
            };
            for end in start + 1..=n {
                // GGUF source-layer metadata does not prove cross-device cache
                // reuse. Keep the entire cache-sharing model on one device.
                if g.shared_cache && (start != 0 || end != n) { continue; }
                let bytes = g.resident(start, end) + device.extra + shared
                    + w.cache_bytes(end - start, n - prev.host_layers);
                if bytes > device.cap {
                    break;
                }
                // A CPU prefix plus one GPU is still a single-device launch.
                // Reject that cut here so a smaller suffix or an additional
                // endpoint can be selected without relaxing admission.
                let single = start == prev.host_layers && end == n;
                if single && (w.cooperative || bytes > device.single_cap) {
                    continue;
                }
                let active = g.active[end] - g.active[start];
                let weights = g.weights[end] - g.weights[start];
                if device.wan
                    && w.max_wan_weight_bytes > 0
                    && weights > w.max_wan_weight_bytes as f64
                {
                    break;
                }
                // A prediction-only device cannot take part in a main pass.
                if weights <= 0.0 || (start >= g.trunk_end && end < n) {
                    continue;
                }
                let service = active * device.read_cost
                    + (g.cache_reads[end] - g.cache_reads[start]) * device.cache_cost
                    + (g.operations[end] - g.operations[start]) * device.prefill_cost
                    + device.transport
                    + if end == n { device.logit_return } else { device.activation_return };
                let pressure = bytes / if single { device.single_cap } else { device.cap };
                if peak_limit.is_some_and(|limit| match w.goal {
                    SplitGoal::Capacity => pressure > limit.pressure,
                    SplitGoal::Throughput => service > limit.busiest,
                    _ => false,
                }) {
                    continue;
                }
                let cost = Cost {
                    host_layers: prev.host_layers,
                    unknown: prev.unknown + device.unknown,
                    sum: prev.sum + service,
                    busiest: prev.busiest.max(service),
                    pressure: prev.pressure.max(pressure),
                    wan_bytes: prev.wan_bytes + if device.wan { weights } else { 0.0 },
                    unmeasured_weights: prev.unmeasured_weights
                        + if device.missing_link_rate { weights } else { 0.0 },
                    unmeasured_traffic: prev.unmeasured_traffic + device.unmeasured_input
                        + if end == n { device.unmeasured_logits } else { device.unmeasured_return },
                    wan_peers: prev.wan_peers + usize::from(device.wan),
                    remotes,
                };
                if next[row + end].is_none_or(|old| cost.compare(old, compare_goal).is_lt()) {
                    next[row + end] = Some(cost);
                    from[row + end] = state;
                }
            }
        }
        parents.push(from);
        scores = next;
    }
    let (mut state, best, depth) = complete(&scores, order.len())
        .into_iter()
        .chain(peer_result)
        .min_by(|a, b| a.1.compare(b.1, compare_goal))?;
    // A later bottleneck may erase an earlier advantage. With the minimum
    // attainable peak known, minimise the additive terms under that bound.
    if peak_limit.is_none() && matches!(w.goal, SplitGoal::Throughput | SplitGoal::Capacity) {
        return solve(order, devices, g, w, allow_peer_only, Some(best));
    }
    let mut path = Vec::new();
    for (&i, prev) in order[..depth].iter().zip(parents).rev() {
        if prev[state] != state {
            path.push((devices[i].index, state % (n + 1)));
        }
        state = prev[state];
    }
    path.reverse();
    Some((best, path))
}

// Enumerate small peer permutations within a fixed operation budget. On larger
// installations, use bounded alternative orders. The DP still considers skips
// and every contiguous boundary in each order. Local device order stays fixed.
fn orders(
    peers: &[usize],
    devices: &[Device],
    nodes: &[NodeSplitCandidate],
    budget: usize,
) -> Vec<Vec<usize>> {
    let mut result = Vec::new();
    let mut p = peers.to_vec();
    p.sort_by(|&a, &b| {
        let da = &devices[a];
        let db = &devices[b];
        da.wan
            .cmp(&db.wan)
            .then(da.transport.total_cmp(&db.transport))
            .then(db.cap.total_cmp(&da.cap))
            .then(nodes[da.index].node_id.cmp(&nodes[db.index].node_id))
    });
    result.push(p.clone());
    p.reverse();
    result.push(p.clone());
    p.sort_by(|&a, &b| devices[b].cap.total_cmp(&devices[a].cap));
    result.push(p.clone());
    p.sort_by(|&a, &b| devices[a].read_cost.total_cmp(&devices[b].read_cost));
    result.push(p.clone());
    fn visit(i: usize, p: &mut [usize], out: &mut Vec<Vec<usize>>, budget: usize) {
        if out.len() >= budget {
            return;
        }
        if i == p.len() {
            if !out.iter().any(|v| v == p) {
                out.push(p.to_vec());
            }
            return;
        }
        for j in i..p.len() {
            p.swap(i, j);
            visit(i + 1, p, out, budget);
            p.swap(i, j);
        }
    }
    result.dedup();
    result.truncate(budget);
    if p.len() <= 6 {
        visit(0, &mut p, &mut result, budget);
    }
    result
}

pub(super) fn choose(
    g: &Geometry,
    nodes: &[NodeSplitCandidate],
    policy: SplitPolicy,
    w: &SplitWorkload,
) -> Result<Placement, String> {
    if g.shared_cache && (w.cooperative || policy == SplitPolicy::IncludeWanPool) {
        return Err("Shared-KV layers require co-location; cross-device cache ownership is unproved.".into());
    }
    if g.host_resident(0) > w.max_host_layer_bytes as f64 {
        return Err(format!(
            "Host experts and scratch need {:.2} GiB. The host allocation limit is {:.2} GiB.",
            g.host_resident(0) / GIB, w.max_host_layer_bytes as f64 / GIB
        ));
    }
    let n = g.weights.len().saturating_sub(1);
    let mut ids = BTreeSet::new();
    let mut endpoints = BTreeSet::new();
    let mut peers = Vec::new();
    let mut hub = Vec::new();
    let mut devices = Vec::new();
    for (i, c) in nodes.iter().enumerate() {
        if !ids.insert(&c.node_id) {
            return Err("Duplicate device identity in split inventory".into());
        }
        if let Err(reason) = check_candidate_eligibility(c) {
            if c.is_hub
                && nodes
                    .iter()
                    .any(|other| other.is_hub && check_candidate_eligibility(other).is_ok())
            {
                return Err(format!(
                    "Cannot remap an ineligible local device in implicit engine order. {reason}"
                ));
            }
            continue;
        }
        if policy == SplitPolicy::LanOnly && is_wan_candidate(c) {
            continue;
        }
        if c.is_hub {
            hub.push(devices.len())
        } else {
            if !endpoints.insert(clean_rpc_endpoint(&c.rpc_endpoint)) {
                return Err("Multiple RPC devices share an unresolved endpoint. Verify engine device order first.".into());
            }
            peers.push(devices.len());
        }
        devices.push(Device::new(i, nodes, g, policy, w));
    }
    if devices.is_empty() || (w.cooperative && peers.is_empty()) {
        return Err("No eligible devices for this split policy and workload".into());
    }
    if hub.is_empty() && w.extra_device_bytes > 0 {
        return Err("Remote-only sidecar placement needs a known target device".into());
    }
    if policy == SplitPolicy::IncludeWanPool && peers.len() > 16 {
        return Err("Full-pool split exceeds the RPC launcher's 16 endpoint limit".into());
    }
    let work = n
        .saturating_mul(n)
        .saturating_mul(devices.len())
        .saturating_mul(if peers.len() > 16 { 17 } else { 1 })
        .saturating_mul(
            if matches!(w.goal, SplitGoal::Throughput | SplitGoal::Capacity) {
                2
            } else {
                1
            },
        )
        .max(1);
    const MAX_WORK: usize = 32_000_000;
    if work > MAX_WORK {
        return Err("Model and fleet exceed the bounded layer search budget".into());
    }
    let mut best: Option<(Cost, Route)> = None;
    // Never drop an explicitly requested pool member or a locally reserved
    // sidecar. Cooperative placement still requires two active GPU stages.
    let allow_peer_only = policy != SplitPolicy::IncludeWanPool
        && w.extra_device_bytes == 0
        && peers.len() >= if w.cooperative { 2 } else { 1 };
    for mut order in orders(&peers, &devices, nodes, (MAX_WORK / work).min(120)) {
        order.extend_from_slice(&hub);
        if let Some((cost, path)) = solve(&order, &devices, g, w, allow_peer_only, None) {
            if best
                .as_ref()
                .is_none_or(|(old, _)| cost.compare(*old, w.goal).is_lt())
            {
                best = Some((cost, path));
            }
        }
    }
    best.map(|(cost, path)| (cost.host_layers, path)).ok_or_else(|| {
        "No feasible contiguous split found within per-device memory, participation and engine constraints. Try a shorter context or more eligible memory.".into()
    })
}
