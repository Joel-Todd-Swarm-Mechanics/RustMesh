//! Ordered Chaos multi-project VTC/MLFQ/EDF/DRF/AIMD scheduler and RustMeshFrontierEngine.

use super::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedTurnDescriptor {
    pub ticket_id: u64,
    pub project_id: String,
    pub priority: ProjectPriorityTier,
    pub mlfq_level: SkipJoinMlfqLevel,
    pub estimated_prompt_tokens: u32,
    pub estimated_output_tokens: u32,
    pub estimated_vram_mib: u64,
    pub slo_deadline_ms: u64,
    pub enqueued_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderedChaosDispatchDecision {
    pub ticket_id: u64,
    pub project_id: String,
    pub priority: ProjectPriorityTier,
    pub mlfq_level: SkipJoinMlfqLevel,
    pub composite_score: f64,
    pub queue_wait_ms: u64,
    pub vtc_virtual_tokens_at_dispatch: f64,
    pub drf_dominant_share: f64,
    pub edf_urgent_rescue: bool,
    pub starvation_aging_applied: bool,
    #[serde(default)]
    pub estimated_vram_mib: u64,
    #[serde(default)]
    pub estimated_prompt_tokens: u32,
}

/// Unified Peer-Reviewed "Ordered Chaos" Multi-Project Priority & Resource-Sharing Scheduler.
/// Combines OSDI '24 VTC + FastServe Skip-Join MLFQ + SoCC '24 QLM/EDF + NSDI '11 DRF
/// + Starvation-Free Aging + Little's Law AIMD Concurrency Control in `< 20 microseconds`.
#[derive(Debug, Clone)]
pub struct OrderedChaosScheduler {
    next_ticket_id: u64,
    // Keep the original resource charge until its own ticket is released.
    active: BTreeMap<u64, QueuedTurnDescriptor>,
    pub max_queue_depth: usize,
    pub active_in_flight: usize,
    pub total_vram_budget_mib: u64,
    pub max_kv_token_budget: u64,
    pub aimd: AimdConcurrencyController,
    pub ledgers: BTreeMap<String, ProjectFairnessLedger>,
    pub queue: Vec<QueuedTurnDescriptor>,
    pub total_enqueued: u64,
    pub total_dispatched: u64,
    pub total_rejected_saturated: u64,
    pub total_edf_rescues: u64,
}

impl Default for OrderedChaosScheduler {
    fn default() -> Self {
        Self::new(128, 16_384, 131_072)
    }
}

impl OrderedChaosScheduler {
    pub fn new(max_queue_depth: usize, total_vram_budget_mib: u64, max_kv_token_budget: u64) -> Self {
        Self {
            next_ticket_id: 1,
            active: BTreeMap::new(),
            max_queue_depth: max_queue_depth.max(8),
            active_in_flight: 0,
            total_vram_budget_mib: total_vram_budget_mib.max(4_096),
            max_kv_token_budget: max_kv_token_budget.max(8_192),
            aimd: AimdConcurrencyController::default(),
            ledgers: BTreeMap::new(),
            queue: Vec::new(),
            total_enqueued: 0,
            total_dispatched: 0,
            total_rejected_saturated: 0,
            total_edf_rescues: 0,
        }
    }

    fn min_active_vtc_for_tier(&self, tier: ProjectPriorityTier) -> f64 {
        let tidx = tier_slot_index(tier);
        self.queue.iter().filter(|q| q.priority == tier)
            .chain(self.active.values().filter(|q| q.priority == tier))
            .filter_map(|q| self.ledgers.get(&q.project_id).map(|l| l.virtual_tokens_by_tier[tidx]))
            .fold(f64::INFINITY, f64::min)
    }

    fn total_active_vram_and_kv(&self) -> (u64, u64) {
        self.ledgers.values().fold((0u64, 0u64), |(v, k), l| {
            (
                v.saturating_add(l.active_vram_mib),
                k.saturating_add(l.active_kv_tokens),
            )
        })
    }

    fn recompute_drf_share(&mut self, project_id: &str) {
        let max_slots = (self.aimd.current_limit.max(1)) as f64;
        let total_vram = (self.total_vram_budget_mib.max(1)) as f64;
        let max_kv = (self.max_kv_token_budget.max(1)) as f64;
        if let Some(l) = self.ledgers.get_mut(project_id) {
            let slot_share = (l.active_slots as f64) / max_slots;
            let vram_share = (l.active_vram_mib as f64) / total_vram;
            let kv_share = (l.active_kv_tokens as f64) / max_kv;
            l.dominant_resource_share = slot_share.max(vram_share).max(kv_share).clamp(0.0, 2.0);
        }
    }

    /// Reserves 15% of queue slots strictly for Tier-0/Tier-1 interactive workloads so a
    /// Tier-2 background batch flood can never lock out real-time turns.
    pub fn tier2_backpressure_cap(&self) -> usize {
        (self.max_queue_depth.saturating_mul(85) / 100).max(1)
    }

    /// Count of distinct projects currently queued or executing in flight.
    pub fn active_project_count(&self) -> usize {
        let mut active: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for q in &self.queue {
            active.insert(q.project_id.as_str());
        }
        for (pid, l) in &self.ledgers {
            if l.active_slots > 0 {
                active.insert(pid.as_str());
            }
        }
        active.len()
    }

    /// Computes Jain's Fairness Index (Jain, Chiu & Hawe 1984) across projects that have
    /// received service, measured on priority-weighted virtual tokens (1.0 = ideal fairness).
    pub fn jain_fairness_index(&self) -> f64 {
        let samples: Vec<f64> = self
            .ledgers
            .values()
            .filter(|l| l.total_admitted > 0 && l.virtual_tokens_consumed > 0.0)
            .map(|l| l.virtual_tokens_consumed)
            .collect();
        if samples.len() <= 1 {
            return 1.0;
        }
        let n = samples.len() as f64;
        let sum: f64 = samples.iter().sum();
        let sum_sq: f64 = samples.iter().map(|x| x * x).sum();
        if sum_sq <= 0.0 {
            return 1.0;
        }
        let jfi = ((sum * sum) / (n * sum_sq)).clamp(0.0, 1.0);
        (jfi * 10_000.0).round() / 10_000.0
    }

    /// Bounds `ledgers` during long multi-hour runs when callers pass ephemeral project IDs.
    /// Keeps all active/queued projects and evicts oldest idle ledgers once over `max_ledgers`.
    fn prune_idle_ledgers(&mut self, max_ledgers: usize) {
        if self.ledgers.len() <= max_ledgers {
            return;
        }
        let queued: std::collections::BTreeSet<String> = self
            .queue
            .iter()
            .map(|q| q.project_id.clone())
            .collect();
        let mut idle_candidates: Vec<(u64, String)> = self
            .ledgers
            .iter()
            .filter(|(pid, l)| l.active_slots == 0 && !queued.contains(*pid))
            .map(|(pid, l)| (l.total_admitted, pid.clone()))
            .collect();
        idle_candidates.sort_by_key(|(admitted, _)| *admitted);
        let excess = self.ledgers.len().saturating_sub(max_ledgers);
        for (_, pid) in idle_candidates.into_iter().take(excess) {
            self.ledgers.remove(&pid);
        }
    }

    /// Enqueues a turn with Tier-0/Tier-1 reserved admission headroom, OSDI '24 VTC
    /// work-conserving counter lifting, and FastServe Skip-Join MLFQ tagging.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_turn(
        &mut self,
        project_id: &str,
        priority: ProjectPriorityTier,
        estimated_prompt_tokens: u32,
        estimated_output_tokens: u32,
        estimated_vram_mib: u64,
        slo_budget_ms: u64,
        now_ms: u64,
    ) -> Result<QueuedTurnDescriptor, String> {
        self.prune_idle_ledgers(256);
        if priority == ProjectPriorityTier::Tier2BackgroundBatch
            && self.queue.len() >= self.tier2_backpressure_cap()
        {
            self.total_rejected_saturated = self.total_rejected_saturated.saturating_add(1);
            return Err(format!(
                "QUEUE_TIER2_BACKPRESSURE: {} waiting turns reached Tier-2 cap ({}/{}); reserving headroom for interactive tiers.",
                self.queue.len(),
                self.tier2_backpressure_cap(),
                self.max_queue_depth
            ));
        }
        if self.queue.len() >= self.max_queue_depth {
            self.total_rejected_saturated = self.total_rejected_saturated.saturating_add(1);
            return Err(format!(
                "QUEUE_SATURATED: {} waiting turns reached max_queue_depth ({}).",
                self.queue.len(),
                self.max_queue_depth
            ));
        }

        // OSDI '24 VTC Work-Conserving Counter Lifting (per priority tier!):
        // Lift against `min_active_vtc_for_tier(priority)` so tier-specific VTC comparisons in
        // `pop_next_admissible` never let an idle project join with under-lifted or cross-tier credit.
        let tidx = tier_slot_index(priority);
        let min_tier_vtc = self.min_active_vtc_for_tier(priority);
        let tier_already_queued = self
            .queue
            .iter()
            .any(|q| q.project_id == project_id && q.priority == priority);
        let entry = self
            .ledgers
            .entry(project_id.to_string())
            .or_insert_with(|| ProjectFairnessLedger::new(project_id, priority));
        entry.priority_weight = tier_vtc_weight(priority);
        if min_tier_vtc.is_finite()
            && entry.active_tier_slots[tidx] == 0
            && !tier_already_queued
            && entry.virtual_tokens_by_tier[tidx] < min_tier_vtc
        {
            let lift = min_tier_vtc - entry.virtual_tokens_by_tier[tidx];
            entry.virtual_tokens_by_tier[tidx] = min_tier_vtc;
            entry.virtual_tokens_consumed += lift;
        }

        let mlfq_level = SkipJoinMlfqLevel::classify(
            estimated_prompt_tokens.saturating_add(estimated_output_tokens),
        );
        let ticket = QueuedTurnDescriptor {
            ticket_id: self.next_ticket_id,
            project_id: project_id.to_string(),
            priority,
            mlfq_level,
            estimated_prompt_tokens: estimated_prompt_tokens.max(16),
            estimated_output_tokens: estimated_output_tokens.max(16),
            estimated_vram_mib,
            slo_deadline_ms: now_ms.saturating_add(slo_budget_ms.max(250)),
            enqueued_at_ms: now_ms,
        };
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);
        self.total_enqueued = self.total_enqueued.saturating_add(1);
        self.queue.push(ticket.clone());
        Ok(ticket)
    }

    pub fn has_capacity(&self) -> bool {
        self.active_in_flight < self.aimd.current_limit
    }

    /// Computes composite priority score (LOWER = DISPATCH SOONER) fusing:
    /// Tier + EDF Slack Rescue + FastServe Skip-Join MLFQ + OSDI '24 VTC + NSDI '11 DRF - Aging.
    pub fn score_queued_turn(&self, q: &QueuedTurnDescriptor, now_ms: u64, min_vtc: f64) -> (f64, bool, bool) {
        let tier_base = match q.priority {
            ProjectPriorityTier::Tier0Realtime => 0.0,
            ProjectPriorityTier::Tier1ForegroundProject => 2_000.0,
            ProjectPriorityTier::Tier2BackgroundBatch => 5_000.0,
        };
        let wait_ms = now_ms.saturating_sub(q.enqueued_at_ms);
        let slack_ms = q.slo_deadline_ms.saturating_sub(now_ms);
        // QLM / EDF urgency rescue when slack < 600 ms
        let (edf_bonus, edf_urgent) = if slack_ms <= 600 {
            (-1_400.0 - (600 - slack_ms) as f64, true)
        } else if slack_ms <= 1_500 {
            (-450.0, false)
        } else {
            (0.0, false)
        };
        let mlfq_term = q.mlfq_level.penalty_score();
        let tidx = tier_slot_index(q.priority);
        let ledger = self.ledgers.get(&q.project_id);
        let vtc_delta = ledger
            .map(|l| (l.virtual_tokens_by_tier[tidx] - min_vtc).max(0.0))
            .unwrap_or(0.0);
        // VTC fairness penalty (scaled smoothly so hogs yield to starving peers)
        let vtc_term = (vtc_delta * 0.45).min(2_400.0);
        // NSDI '11 DRF multi-resource share penalty
        let drf_term = ledger
            .map(|l| l.dominant_resource_share * 900.0)
            .unwrap_or(0.0);
        // Starvation-free aging: guaranteed monotonic advancement so Tier-2 batch NEVER starves
        // even behind a sustained Tier-1 burst.
        let tier2_escape = if q.priority == ProjectPriorityTier::Tier2BackgroundBatch && wait_ms >= 8_000 {
            ((wait_ms - 8_000) as f64) * 0.75
        } else {
            0.0
        };
        let aging_bonus = (wait_ms as f64) * 0.40 + tier2_escape;
        let aging_applied = wait_ms >= 1_000;

        let score = tier_base + mlfq_term + vtc_term + drf_term + edf_bonus - aging_bonus;
        ((score * 100.0).round() / 100.0, edf_urgent, aging_applied)
    }

    /// Pops the single highest-priority queued turn that fits inside AIMD concurrency, VRAM, and KV budgets.
    pub fn pop_next_admissible(&mut self, now_ms: u64) -> Option<OrderedChaosDispatchDecision> {
        if !self.has_capacity() || self.queue.is_empty() {
            return None;
        }
        let (in_flight_vram, in_flight_kv) = self.total_active_vram_and_kv();
        let mut best_idx: Option<usize> = None;
        let mut best_score = f64::INFINITY;
        let mut best_edf = false;
        let mut best_aging = false;

        // Precompute the 3 tier VTC minima once per selection (O(N) instead of O(N^2)).
        let t0_raw = self.min_active_vtc_for_tier(ProjectPriorityTier::Tier0Realtime);
        let t1_raw = self.min_active_vtc_for_tier(ProjectPriorityTier::Tier1ForegroundProject);
        let t2_raw = self.min_active_vtc_for_tier(ProjectPriorityTier::Tier2BackgroundBatch);
        let min_t0 = if t0_raw.is_finite() { t0_raw } else { 0.0 };
        let min_t1 = if t1_raw.is_finite() { t1_raw } else { 0.0 };
        let min_t2 = if t2_raw.is_finite() { t2_raw } else { 0.0 };

        for (idx, q) in self.queue.iter().enumerate() {
            // Work-conserving multi-resource admission gate: when >= 1 turn is already in flight,
            // prevent admitting turns that would exceed total VRAM or KV token capacity.
            if self.active_in_flight > 0 {
                let req_kv = u64::from(q.estimated_prompt_tokens)
                    .saturating_add(u64::from(q.estimated_output_tokens));
                if in_flight_vram.saturating_add(q.estimated_vram_mib) > self.total_vram_budget_mib
                    || in_flight_kv.saturating_add(req_kv) > self.max_kv_token_budget
                {
                    continue;
                }
            }
            let min_vtc = match q.priority {
                ProjectPriorityTier::Tier0Realtime => min_t0,
                ProjectPriorityTier::Tier1ForegroundProject => min_t1,
                ProjectPriorityTier::Tier2BackgroundBatch => min_t2,
            };
            let (sc, edf, aging) = self.score_queued_turn(q, now_ms, min_vtc);
            if sc < best_score {
                best_score = sc;
                best_idx = Some(idx);
                best_edf = edf;
                best_aging = aging;
            }
        }

        let chosen = self.queue.remove(best_idx?);
        let chosen_vram_mib = chosen.estimated_vram_mib;
        let chosen_prompt_tokens = chosen.estimated_prompt_tokens;
        let chosen_tidx = tier_slot_index(chosen.priority);
        self.active_in_flight = self.active_in_flight.saturating_add(1);
        self.total_dispatched = self.total_dispatched.saturating_add(1);
        if best_edf {
            self.total_edf_rescues = self.total_edf_rescues.saturating_add(1);
        }
        let wait_ms = now_ms.saturating_sub(chosen.enqueued_at_ms);

        // Pre-charge prompt virtual tokens & active DRF resources on admission, then recompute DRF
        // BEFORE reading `drf_now` so returned `drf_dominant_share` reflects the admitted turn!
        let vtc_now = {
            let entry = self
                .ledgers
                .entry(chosen.project_id.clone())
                .or_insert_with(|| ProjectFairnessLedger::new(&chosen.project_id, chosen.priority));
            let weight = tier_vtc_weight(chosen.priority).max(0.5);
            entry.priority_weight = weight;
            let prompt_vtc = (chosen.estimated_prompt_tokens as f64) / weight;
            entry.virtual_tokens_consumed += prompt_vtc;
            entry.virtual_tokens_by_tier[chosen_tidx] += prompt_vtc;
            entry.active_slots = entry.active_slots.saturating_add(1);
            entry.active_tier_slots[chosen_tidx] =
                entry.active_tier_slots[chosen_tidx].saturating_add(1);
            entry.active_vram_mib = entry.active_vram_mib.saturating_add(chosen_vram_mib);
            entry.active_kv_tokens = entry
                .active_kv_tokens
                .saturating_add(u64::from(chosen_prompt_tokens) + u64::from(chosen.estimated_output_tokens));
            entry.total_admitted = entry.total_admitted.saturating_add(1);
            entry.total_queue_wait_ms = entry.total_queue_wait_ms.saturating_add(wait_ms);
            entry.virtual_tokens_by_tier[chosen_tidx]
        };
        self.recompute_drf_share(&chosen.project_id);
        let drf_now = self
            .ledgers
            .get(&chosen.project_id)
            .map(|l| l.dominant_resource_share)
            .unwrap_or(0.0);

        let decision = OrderedChaosDispatchDecision {
            ticket_id: chosen.ticket_id,
            project_id: chosen.project_id.clone(),
            priority: chosen.priority,
            mlfq_level: chosen.mlfq_level,
            composite_score: best_score,
            queue_wait_ms: wait_ms,
            vtc_virtual_tokens_at_dispatch: (vtc_now * 100.0).round() / 100.0,
            drf_dominant_share: (drf_now * 1_000.0).round() / 1_000.0,
            edf_urgent_rescue: best_edf,
            starvation_aging_applied: best_aging,
            estimated_vram_mib: chosen_vram_mib,
            estimated_prompt_tokens: chosen_prompt_tokens,
        };
        self.active.insert(chosen.ticket_id, chosen);
        Some(decision)
    }

    fn release_dispatch(&mut self, ticket_id: u64) -> Option<QueuedTurnDescriptor> {
        let turn = self.active.remove(&ticket_id)?;
        self.active_in_flight = self.active.len();
        if let Some(l) = self.ledgers.get_mut(&turn.project_id) {
            let tier = tier_slot_index(turn.priority);
            l.active_slots = l.active_slots.saturating_sub(1);
            l.active_tier_slots[tier] = l.active_tier_slots[tier].saturating_sub(1);
            l.active_vram_mib = l.active_vram_mib.saturating_sub(turn.estimated_vram_mib);
            let reserved = u64::from(turn.estimated_prompt_tokens) + u64::from(turn.estimated_output_tokens);
            l.active_kv_tokens = l.active_kv_tokens.saturating_sub(reserved);
        }
        self.recompute_drf_share(&turn.project_id);
        Some(turn)
    }

    /// The receiver disappeared before generation. Undo admission without
    /// reporting a completed inference or teaching AIMD a fictitious duration.
    pub fn abandon_dispatch(&mut self, ticket_id: u64) {
        let Some(turn) = self.release_dispatch(ticket_id) else { return };
        if let Some(l) = self.ledgers.get_mut(&turn.project_id) {
            let tier = tier_slot_index(turn.priority);
            let cost = f64::from(turn.estimated_prompt_tokens) / tier_vtc_weight(turn.priority);
            l.virtual_tokens_by_tier[tier] = (l.virtual_tokens_by_tier[tier] - cost).max(0.0);
            l.virtual_tokens_consumed = (l.virtual_tokens_consumed - cost).max(0.0);
        }
    }

    /// Releases an in-flight slot, charges OSDI '24 VTC output tokens (`2.0 * output / weight`),
    /// updates DRF shares, and runs Little's Law AIMD concurrency adaptation (with `Option<u64>` free VRAM).
    #[allow(clippy::too_many_arguments)]
    pub fn complete_turn_opt(
        &mut self,
        project_id: &str,
        estimated_vram_mib: u64,
        estimated_prompt_tokens: u32,
        actual_completion_tokens: u64,
        turn_duration_ms: f64,
        slo_met: bool,
        gpu_temp_c: u32,
        free_vram_mib: Option<u64>,
    ) {
        // Compatibility for callers which predate ticket-based completion.
        let ticket = self.active.values().find(|t| t.project_id == project_id
            && t.estimated_vram_mib == estimated_vram_mib && t.estimated_prompt_tokens == estimated_prompt_tokens.max(16));
        if let Some(t) = ticket {
            self.complete_dispatch(t.ticket_id, actual_completion_tokens, turn_duration_ms, slo_met, gpu_temp_c, free_vram_mib);
        }
    }

    pub fn complete_dispatch(
        &mut self,
        ticket_id: u64,
        actual_completion_tokens: u64,
        turn_duration_ms: f64,
        slo_met: bool,
        gpu_temp_c: u32,
        free_vram_mib: Option<u64>,
    ) {
        let Some(turn) = self.release_dispatch(ticket_id) else { return };
        if let Some(l) = self.ledgers.get_mut(&turn.project_id) {
            let tidx = tier_slot_index(turn.priority);
            let out_vtc = (actual_completion_tokens as f64) * 2.0 / tier_vtc_weight(turn.priority);
            l.virtual_tokens_consumed += out_vtc;
            l.virtual_tokens_by_tier[tidx] += out_vtc;
            l.total_completed = l.total_completed.saturating_add(1);
            if slo_met {
                l.total_slo_met = l.total_slo_met.saturating_add(1);
            } else {
                l.total_slo_breached = l.total_slo_breached.saturating_add(1);
            }
        }
        let had_pressure = !self.queue.is_empty()
            || self.active_in_flight >= self.aimd.current_limit.saturating_sub(1);
        self.aimd
            .observe_completion_opt(turn_duration_ms, had_pressure, gpu_temp_c, free_vram_mib);

        // OSDI '24 idle-epoch VTC rebase: prevent unbounded float drift over weeks of uptime
        if self.active_in_flight == 0 && self.queue.is_empty() && !self.ledgers.is_empty() {
            let global_min = self
                .ledgers
                .values()
                .map(|l| l.virtual_tokens_consumed)
                .fold(f64::INFINITY, f64::min);
            if global_min.is_finite() && global_min >= 100_000.0 {
                for l in self.ledgers.values_mut() {
                    l.virtual_tokens_consumed = (l.virtual_tokens_consumed - global_min).max(0.0);
                    for vt in &mut l.virtual_tokens_by_tier {
                        *vt = (*vt - (global_min / 3.0)).max(0.0);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn complete_turn(
        &mut self,
        project_id: &str,
        estimated_vram_mib: u64,
        estimated_prompt_tokens: u32,
        actual_completion_tokens: u64,
        turn_duration_ms: f64,
        slo_met: bool,
        gpu_temp_c: u32,
        free_vram_mib: u64,
    ) {
        self.complete_turn_opt(
            project_id,
            estimated_vram_mib,
            estimated_prompt_tokens,
            actual_completion_tokens,
            turn_duration_ms,
            slo_met,
            gpu_temp_c,
            Some(free_vram_mib),
        );
    }

    pub fn cancel_queued_ticket(&mut self, ticket_id: u64) -> bool {
        if let Some(pos) = self.queue.iter().position(|q| q.ticket_id == ticket_id) {
            self.queue.remove(pos);
            true
        } else {
            false
        }
    }

    pub fn status_snapshot(&self) -> Value {
        json!({
            "contract": "rustmesh.ordered_chaos_scheduler.v1",
            "algorithms": [
                "OSDI_2024_VTC_virtual_token_counter_with_lifting",
                "FastServe_skip_join_MLFQ",
                "SoCC_2024_QLM_EDF_SLO_rescue",
                "NSDI_2011_DRF_dominant_resource_fairness",
                "starvation_free_priority_aging",
                "AIMD_littles_law_adaptive_concurrency",
                "Jain_1984_fairness_index_and_tier0_reserved_headroom"
            ],
            "single_project_fast_path": self.active_project_count() <= 1,
            "active_project_count": self.active_project_count(),
            "jain_fairness_index": self.jain_fairness_index(),
            "active_in_flight": self.active_in_flight,
            "current_concurrency_limit": self.aimd.current_limit,
            "queue_depth": self.queue.len(),
            "max_queue_depth": self.max_queue_depth,
            "tier2_backpressure_cap": self.tier2_backpressure_cap(),
            "total_enqueued": self.total_enqueued,
            "total_dispatched": self.total_dispatched,
            "total_rejected_saturated": self.total_rejected_saturated,
            "total_edf_rescues": self.total_edf_rescues,
            "aimd_controller": self.aimd,
            "project_fairness_ledgers": self.ledgers.values().collect::<Vec<_>>(),
        })
    }
}

/// Complete Unified Frontier Inference Fabric State (`RadixAttention` + `RouteLLM` + `DistServe` +
/// `Sarathi` + `Leviathan/EAGLE-3` + `ManagedWorkerSupervisor` + `WorkstationGpuLeaseArbiter` +
/// `PeerCircuitRegistry` + `HedgeBudgetController` + `LatencyHistogram` + `OrderedChaosScheduler` + `QuixiCore`).
#[derive(Debug, Default, Clone)]
pub struct RustMeshFrontierEngine {
    pub lease_arbiter: WorkstationGpuLeaseArbiter,
    pub radix_kv_tree: RadixKvPrefixTree,
    pub route_bandit: RouteLlmThompsonCascadeRouter,
    pub worker_supervisor: ManagedWorkerSupervisor,
    pub circuit_breakers: PeerCircuitRegistry,
    pub hedge_budget: HedgeBudgetController,
    pub latency_histogram: LatencyHistogram,
    pub ordered_chaos: OrderedChaosScheduler,
    pub peer_orchestrator: UnifiedPeerComputeOrchestrator,
    pub host_gpu_model: String,
    pub host_fp16_tflops: f64,
    pub host_mem_bandwidth_gbps: f64,
    pub completed_requests: u64,
    pub peer_failovers_total: u64,
    pub cumulative_generated_tokens: u64,
}

impl RustMeshFrontierEngine {
    pub fn new() -> Self {
        Self {
            lease_arbiter: WorkstationGpuLeaseArbiter::new(),
            radix_kv_tree: RadixKvPrefixTree::new(8_192),
            route_bandit: RouteLlmThompsonCascadeRouter::new(),
            worker_supervisor: ManagedWorkerSupervisor::new(),
            circuit_breakers: PeerCircuitRegistry::new(3, 30),
            hedge_budget: HedgeBudgetController::default(),
            latency_histogram: LatencyHistogram::new(),
            ordered_chaos: OrderedChaosScheduler::default(),
            peer_orchestrator: UnifiedPeerComputeOrchestrator::new(),
            host_gpu_model: "auto_detected_accelerator".to_string(),
            host_fp16_tflops: 45.0,
            host_mem_bandwidth_gbps: 512.0,
            completed_requests: 0,
            peer_failovers_total: 0,
            cumulative_generated_tokens: 0,
        }
    }

    /// Binds live detected host accelerator capabilities so schedulers never use hardcoded GPU specs.
    pub fn configure_host_hardware(
        &mut self,
        gpu_model: &str,
        fp16_tflops: f64,
        mem_bandwidth_gbps: f64,
        total_vram_mib: u64,
    ) {
        if !gpu_model.trim().is_empty() {
            self.host_gpu_model = gpu_model.trim().to_string();
        }
        if fp16_tflops.is_finite() && fp16_tflops > 0.5 {
            self.host_fp16_tflops = fp16_tflops;
        }
        if mem_bandwidth_gbps.is_finite() && mem_bandwidth_gbps > 10.0 {
            self.host_mem_bandwidth_gbps = mem_bandwidth_gbps;
        }
        if total_vram_mib >= 4_096 {
            self.ordered_chaos.total_vram_budget_mib = total_vram_mib;
        }
        self.lease_arbiter.host_mem_bandwidth_gbps = self.host_mem_bandwidth_gbps;
    }

    /// Evaluates a complete end-to-end frontier execution plan in `< 50 microseconds`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_frontier_turn(
        &mut self,
        project_id: &str,
        priority: ProjectPriorityTier,
        prompt_text: &str,
        strict_schema_required: bool,
        local_free_vram_mib: u64,
        warm_residents: &[String],
        secondary_lan_node: Option<(&str, u64, f64, f64, f64, f64)>,
    ) -> Value {
        let route = self.route_bandit.select_cascade_tier(
            prompt_text,
            strict_schema_required,
            priority,
            warm_residents,
        );
        let est_weight_gb = match route.selected_tier {
            ModelComplexityCascadeTier::Fast9bMtpResident => 5.8,
            ModelComplexityCascadeTier::Balanced12bOr27b => 8.4,
            ModelComplexityCascadeTier::DeepPooled70bOrVaultCloud => 16.8,
        };
        let radix = self.radix_kv_tree.match_and_record_prefix(
            &route.recommended_model_hint,
            prompt_text,
            "primary_hub",
        );
        let uncached_tokens = radix
            .total_estimated_tokens
            .saturating_sub(radix.matched_prefix_tokens) as u32;

        let eff_tflops = if self.host_fp16_tflops > 0.5 {
            self.host_fp16_tflops
        } else {
            45.0
        };
        let eff_bw = if self.host_mem_bandwidth_gbps > 10.0 {
            self.host_mem_bandwidth_gbps
        } else {
            512.0
        };
        let disagg = plan_disaggregated_prefill_decode_and_sarathi(
            est_weight_gb,
            uncached_tokens.max(16),
            local_free_vram_mib,
            eff_tflops,
            eff_bw,
            secondary_lan_node,
            self.lease_arbiter.has_active_tier0() || priority == ProjectPriorityTier::Tier0Realtime,
        );
        let spec = optimize_speculative_gamma_and_kv_quant(
            if strict_schema_required { 0.84 } else { 0.76 },
            0.12,
            (radix.total_estimated_tokens as u32).max(2_048),
            prompt_text.contains("```") || strict_schema_required,
        );

        let gpu_label = if self.host_gpu_model.trim().is_empty() {
            "auto_detected_accelerator"
        } else {
            self.host_gpu_model.as_str()
        };
        let quixi_tuple = select_quixicore_hardware_kernel_tuple(gpu_label);

        json!({
            "ok": true,
            "contract": RUSTMESH_ADVANCED_PLAN_CONTRACT,
            "project_id": project_id,
            "priority": priority,
            "route_llm_cascade": route,
            "radix_kv_prefix": radix,
            "disaggregated_and_sarathi_plan": disagg,
            "adaptive_speculative_and_kv_quant": spec,
            "quixicore_kernel_tuple": quixi_tuple,
            "managed_worker_count": self.worker_supervisor.active_slots().len(),
            "quixicore_cuda_admitted": quixi_tuple.admitted,
            "quixicore_unlicensed_cpu_quarantined": true,
            "planned_at_utc": utc_now(),
        })
    }

    /// Renders Grafana-compatible Prometheus text metrics.
    pub fn render_prometheus_metrics(&self, local_free_vram_mib: u64) -> String {
        let active = self.lease_arbiter.active_leases().len();
        let hit_ratio = self.radix_kv_tree.global_hit_ratio();
        let blocks = self.radix_kv_tree.cached_block_count();
        let quixi_admitted = quixicore_conformance_registry()
            .iter()
            .filter(|q| q.execution_admitted)
            .count();
        let mut out = format!(
            "# HELP rustmesh_vram_free_mib Free usable local GPU VRAM in MiB.\n\
             # TYPE rustmesh_vram_free_mib gauge\n\
             rustmesh_vram_free_mib {local_free_vram_mib}\n\
             # HELP rustmesh_active_leases Currently held multi-project GPU leases.\n\
             # TYPE rustmesh_active_leases gauge\n\
             rustmesh_active_leases {active}\n\
             # HELP rustmesh_radix_kv_hit_ratio Global SGLang RadixAttention prefix token hit ratio.\n\
             # TYPE rustmesh_radix_kv_hit_ratio gauge\n\
             rustmesh_radix_kv_hit_ratio {hit_ratio:.6}\n\
             # HELP rustmesh_radix_kv_cached_blocks Active 16-token KV prefix blocks in Radix directory.\n\
             # TYPE rustmesh_radix_kv_cached_blocks gauge\n\
             rustmesh_radix_kv_cached_blocks {blocks}\n\
             # HELP rustmesh_requests_completed_total Total chat completions served by RustMesh.\n\
             # TYPE rustmesh_requests_completed_total counter\n\
             rustmesh_requests_completed_total {}\n\
             # HELP rustmesh_peer_failovers_total Total automatic circuit-breaker failovers across mesh peers.\n\
             # TYPE rustmesh_peer_failovers_total counter\n\
             rustmesh_peer_failovers_total {}\n\
             # HELP rustmesh_generated_tokens_total Total tokens generated across RustMesh.\n\
             # TYPE rustmesh_generated_tokens_total counter\n\
             rustmesh_generated_tokens_total {}\n\
             # HELP rustmesh_quixicore_licensed_components_admitted Admitted QuixiCore components.\n\
             # TYPE rustmesh_quixicore_licensed_components_admitted gauge\n\
             rustmesh_quixicore_licensed_components_admitted {quixi_admitted}\n",
            self.completed_requests, self.peer_failovers_total, self.cumulative_generated_tokens
        );
        out.push_str(&format!(
            "# HELP rustmesh_scheduler_queue_depth Current waiting turns in Ordered Chaos priority queue.\n\
             # TYPE rustmesh_scheduler_queue_depth gauge\n\
             rustmesh_scheduler_queue_depth {}\n\
             # HELP rustmesh_scheduler_active_in_flight Current admitted in-flight inference turns.\n\
             # TYPE rustmesh_scheduler_active_in_flight gauge\n\
             rustmesh_scheduler_active_in_flight {}\n\
             # HELP rustmesh_scheduler_aimd_concurrency_limit Current Little's Law AIMD concurrency ceiling.\n\
             # TYPE rustmesh_scheduler_aimd_concurrency_limit gauge\n\
             rustmesh_scheduler_aimd_concurrency_limit {}\n\
             # HELP rustmesh_scheduler_edf_rescues_total Total imminent-SLO turns rescued via EDF priority boost.\n\
             # TYPE rustmesh_scheduler_edf_rescues_total counter\n\
             rustmesh_scheduler_edf_rescues_total {}\n",
            self.ordered_chaos.queue.len(),
            self.ordered_chaos.active_in_flight,
            self.ordered_chaos.aimd.current_limit,
            self.ordered_chaos.total_edf_rescues
        ));
        out.push_str(&format!(
            "# HELP rustmesh_orchestrator_decisions_total Total peer-reviewed Lyapunov/Preble/Helix placement decisions.\n\
             # TYPE rustmesh_orchestrator_decisions_total counter\n\
             rustmesh_orchestrator_decisions_total {}\n\
             # HELP rustmesh_orchestrator_preble_prefixes Active Preble distributed prompt-prefix hashes tracked across peers.\n\
             # TYPE rustmesh_orchestrator_preble_prefixes gauge\n\
             rustmesh_orchestrator_preble_prefixes {}\n\
             # HELP rustmesh_orchestrator_llumnix_migrations_total Total Llumnix live KV/request migration advisories issued.\n\
             # TYPE rustmesh_orchestrator_llumnix_migrations_total counter\n\
             rustmesh_orchestrator_llumnix_migrations_total {}\n",
            self.peer_orchestrator.total_orchestrations,
            self.peer_orchestrator.preble_prefix_peers.len(),
            self.peer_orchestrator.total_llumnix_migrations_advised
        ));
        out.push_str(&self.latency_histogram.render_prometheus("rustmesh_request_duration_ms"));
        out
    }
}

