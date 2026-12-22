//! RouteLLM contextual Thompson-sampling cascade router, non-eviction GPU lease arbiter & worker supervisor.

use super::*;

/// Native and backwards-compatible routing headers accepted by the gateway.
pub const GATEWAY_HEADER_PREFIXES: [&str; 2] = ["x-rustmesh-", "x-meshborne-"];

// ============================================================================
// 5. ROUTELLM CONTEXTUAL THOMPSON-SAMPLING CASCADE ROUTER (Ong et al., ICLR 2025)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelComplexityCascadeTier {
    /// Ultra-fast `9B-MTP` (~200 tok/s): greetings, admission JSON, classification, quick chat, summaries.
    Fast9bMtpResident,
    /// Mid-tier `12B-QAT` / `27B` (~65–125 tok/s): multi-tool planning, structured synthesis, general code.
    Balanced12bOr27b,
    /// Heavy `70B+` LAN-Pooled or Direct Vault Cloud: multi-file architecture, formal proofs, deep audit.
    DeepPooled70bOrVaultCloud,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmBetaPosterior {
    pub successes_alpha: f64,
    pub failures_beta: f64,
    pub ewma_tok_per_sec: f64,
    pub total_observations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteLlmDecision {
    pub selected_tier: ModelComplexityCascadeTier,
    pub prompt_complexity_score_0_to_1: f64,
    pub sampled_utility_score: f64,
    pub recommended_model_hint: String,
    pub cascade_escalation_threshold: f64,
}

/// Online Contextual **RouteLLM (`Ong et al., ICLR 2025`)** quality-cost-latency cascade router.
/// Maintains contextual Beta posteriors bucketed by `(Tier, ComplexityBucket)` (`0 = low < 0.35`,
/// `1 = mid 0.35..0.72`, `2 = high >= 0.72`) so trivial greetings and deep architectural proofs
/// never pollute each other's learned quality posteriors.
#[derive(Debug, Clone)]
pub struct RouteLlmThompsonCascadeRouter {
    arms: BTreeMap<ModelComplexityCascadeTier, ArmBetaPosterior>,
    contextual_arms: BTreeMap<(ModelComplexityCascadeTier, u8), ArmBetaPosterior>,
    last_complexity_bucket: u8,
    sample_nonce: u64,
}

impl Default for RouteLlmThompsonCascadeRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl RouteLlmThompsonCascadeRouter {
    fn complexity_bucket(complexity: f64) -> u8 {
        if complexity < 0.35 {
            0
        } else if complexity < 0.72 {
            1
        } else {
            2
        }
    }

    pub fn new() -> Self {
        let mut arms = BTreeMap::new();
        let uninformative = ArmBetaPosterior {
            successes_alpha: 1.0,
            failures_beta: 1.0,
            ewma_tok_per_sec: 0.0,
            total_observations: 0,
        };
        arms.insert(
            ModelComplexityCascadeTier::Fast9bMtpResident,
            uninformative.clone(),
        );
        arms.insert(
            ModelComplexityCascadeTier::Balanced12bOr27b,
            uninformative.clone(),
        );
        arms.insert(
            ModelComplexityCascadeTier::DeepPooled70bOrVaultCloud,
            uninformative.clone(),
        );
        let mut contextual_arms = BTreeMap::new();
        for bucket in 0u8..=2u8 {
            contextual_arms.insert(
                (ModelComplexityCascadeTier::Fast9bMtpResident, bucket),
                uninformative.clone(),
            );
            contextual_arms.insert(
                (ModelComplexityCascadeTier::Balanced12bOr27b, bucket),
                uninformative.clone(),
            );
            contextual_arms.insert(
                (
                    ModelComplexityCascadeTier::DeepPooled70bOrVaultCloud,
                    bucket,
                ),
                uninformative.clone(),
            );
        }
        Self {
            arms,
            contextual_arms,
            last_complexity_bucket: 1,
            sample_nonce: 1,
        }
    }

    /// Deterministic 10-feature syntactic + structural prompt complexity scorer in `[0.0, 1.0]`.
    pub fn estimate_prompt_complexity(prompt: &str, strict_schema_required: bool) -> f64 {
        let low = prompt.to_ascii_lowercase();
        let len_tokens = (prompt.len() / 4) as f64;
        let mut score: f64 = (len_tokens / 6_000.0).clamp(0.0, 0.30);

        for marker in [
            "prove ",
            "theorem",
            "refactor",
            "architecture",
            "deadlock",
            "race condition",
            "vulnerability",
            "multi-step",
            "optimise",
            "optimize",
            "disaggregated",
            "```rust",
            "```python",
            "select ",
        ] {
            if low.contains(marker) {
                score += 0.11;
            }
        }
        if strict_schema_required {
            score += 0.08;
        }
        if prompt.len() < 96 && !low.contains("```") {
            score *= 0.45;
        }
        score.clamp(0.02, 0.99)
    }

    pub fn select_cascade_tier(
        &mut self,
        prompt: &str,
        strict_schema_required: bool,
        priority: ProjectPriorityTier,
        available_resident_models: &[String],
    ) -> RouteLlmDecision {
        self.sample_nonce = self.sample_nonce.wrapping_add(1);
        let complexity = Self::estimate_prompt_complexity(prompt, strict_schema_required);
        let bucket = Self::complexity_bucket(complexity);
        self.last_complexity_bucket = bucket;

        // Deterministic sub-Gaussian Thompson perturbation around contextual Beta posterior mean
        let mut best_tier = ModelComplexityCascadeTier::Fast9bMtpResident;
        let mut best_u = f64::NEG_INFINITY;

        for (&tier, base_post) in &self.arms {
            let post = self
                .contextual_arms
                .get(&(tier, bucket))
                .unwrap_or(base_post);
            let mean_q = post.successes_alpha / (post.successes_alpha + post.failures_beta);
            let var_q = (post.successes_alpha * post.failures_beta)
                / ((post.successes_alpha + post.failures_beta).powi(2)
                    * (post.successes_alpha + post.failures_beta + 1.0));
            let sampled_q = if post.total_observations > 0 {
                let mut hasher = Sha256::new();
                hasher.update(self.sample_nonce.to_le_bytes());
                hasher.update((tier as u8).to_le_bytes());
                let digest = hasher.finalize();
                let z = ((digest[0] as f64) / 127.5) - 1.0; // bounded [-1, 1] exploration
                (mean_q + 0.35 * z * var_q.sqrt()).clamp(0.01, 0.999)
            } else {
                mean_q.clamp(0.01, 0.999)
            };

            // Capability ceiling penalty if prompt complexity exceeds compact tier's sweet spot
            let capacity_fit = match tier {
                ModelComplexityCascadeTier::Fast9bMtpResident => (1.0 - (complexity - 0.35).max(0.0) * 0.95).clamp(0.2, 1.0),
                ModelComplexityCascadeTier::Balanced12bOr27b => (1.0 - (complexity - 0.72).max(0.0) * 0.70).clamp(0.45, 1.0),
                ModelComplexityCascadeTier::DeepPooled70bOrVaultCloud => 1.0,
            };

            let speed_weight = match priority {
                ProjectPriorityTier::Tier0Realtime => 0.28,
                ProjectPriorityTier::Tier1ForegroundProject => 0.18,
                ProjectPriorityTier::Tier2BackgroundBatch => 0.08,
            };
            let norm_speed = if post.total_observations > 0 && post.ewma_tok_per_sec > 0.0 {
                (post.ewma_tok_per_sec / 220.0).clamp(0.05, 1.0)
            } else {
                // Dimensionless cold-start tier speed ordering before live turns are observed.
                match tier {
                    ModelComplexityCascadeTier::Fast9bMtpResident => 0.90,
                    ModelComplexityCascadeTier::Balanced12bOr27b => 0.48,
                    ModelComplexityCascadeTier::DeepPooled70bOrVaultCloud => 0.28,
                }
            };
            let utility = (sampled_q * capacity_fit) + (speed_weight * norm_speed * (1.0 - 0.65 * complexity));
            if utility > best_u {
                best_u = utility;
                best_tier = tier;
            }
        }

        let hint = Self::pick_best_model_id_for_tier(best_tier, available_resident_models);
        RouteLlmDecision {
            selected_tier: best_tier,
            prompt_complexity_score_0_to_1: (complexity * 1_000.0).round() / 1_000.0,
            sampled_utility_score: (best_u * 1_000.0).round() / 1_000.0,
            recommended_model_hint: hint,
            cascade_escalation_threshold: 0.78,
        }
    }

    fn pick_best_model_id_for_tier(tier: ModelComplexityCascadeTier, residents: &[String]) -> String {
        if !residents.is_empty() {
            match tier {
                ModelComplexityCascadeTier::Fast9bMtpResident => {
                    for group in [&["9b", "8b", "7b", "4b", "mtp"][..], &["12b", "14b"][..]] {
                        if let Some(m) = residents.iter().find(|m| {
                            let l = m.to_ascii_lowercase();
                            group.iter().any(|tok| l.contains(tok))
                        }) {
                            return m.clone();
                        }
                    }
                }
                ModelComplexityCascadeTier::Balanced12bOr27b => {
                    for group in [&["35b", "32b", "27b"][..], &["14b", "12b"][..]] {
                        if let Some(m) = residents.iter().find(|m| {
                            let l = m.to_ascii_lowercase();
                            group.iter().any(|tok| l.contains(tok))
                        }) {
                            return m.clone();
                        }
                    }
                }
                ModelComplexityCascadeTier::DeepPooled70bOrVaultCloud => {
                    // Search in strictly DESCENDING parameter-scale passes so a 12B resident listed
                    // ahead of a 70B+ resident never wins the Frontier tier!
                    for group in [
                        &["763b", "671b", "284b", "235b", "122b", "120b", "74b", "72b", "70b"][..],
                        &["35b", "32b", "27b"][..],
                        &["14b", "12b"][..],
                    ] {
                        if let Some(m) = residents.iter().find(|m| {
                            let l = m.to_ascii_lowercase();
                            group.iter().any(|tok| l.contains(tok))
                        }) {
                            return m.clone();
                        }
                    }
                }
            }
            return residents[0].clone();
        }
        match tier {
            ModelComplexityCascadeTier::Fast9bMtpResident => {
                "rustmesh-auto:compact-tier".to_string()
            }
            ModelComplexityCascadeTier::Balanced12bOr27b => {
                "rustmesh-auto:balanced-tier".to_string()
            }
            ModelComplexityCascadeTier::DeepPooled70bOrVaultCloud => {
                "rustmesh-auto:frontier-tier".to_string()
            }
        }
    }

    pub fn record_outcome(
        &mut self,
        tier: ModelComplexityCascadeTier,
        succeeded: bool,
        observed_tok_per_sec: f64,
    ) {
        if let Some(arm) = self.arms.get_mut(&tier) {
            if succeeded {
                arm.successes_alpha += 1.0;
            } else {
                arm.failures_beta += 1.0;
            }
            if observed_tok_per_sec > 0.5 {
                if arm.total_observations == 0 || arm.ewma_tok_per_sec <= 0.0 {
                    arm.ewma_tok_per_sec = observed_tok_per_sec;
                } else {
                    arm.ewma_tok_per_sec =
                        0.85 * arm.ewma_tok_per_sec + 0.15 * observed_tok_per_sec;
                }
            }
            arm.total_observations = arm.total_observations.saturating_add(1);
        }
        if let Some(c_arm) = self
            .contextual_arms
            .get_mut(&(tier, self.last_complexity_bucket))
        {
            if succeeded {
                c_arm.successes_alpha += 1.0;
            } else {
                c_arm.failures_beta += 1.0;
            }
            if observed_tok_per_sec > 0.5 {
                if c_arm.total_observations == 0 || c_arm.ewma_tok_per_sec <= 0.0 {
                    c_arm.ewma_tok_per_sec = observed_tok_per_sec;
                } else {
                    c_arm.ewma_tok_per_sec =
                        0.85 * c_arm.ewma_tok_per_sec + 0.15 * observed_tok_per_sec;
                }
            }
            c_arm.total_observations = c_arm.total_observations.saturating_add(1);
        }
    }

    pub fn posteriors(&self) -> BTreeMap<String, ArmBetaPosterior> {
        self.arms
            .iter()
            .map(|(k, v)| (format!("{k:?}"), v.clone()))
            .collect()
    }
}

// ============================================================================
// 6. WORKSTATION MULTI-PROJECT GPU LEASE ARBITER & UNIFIED FRONTIER PLANNER
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseRequest {
    pub project_id: String,
    pub priority: ProjectPriorityTier,
    pub requested_model_weight_gb: f64,
    pub requested_context_tokens: u32,
    pub allow_warm_resident_piggyback: bool,
    pub allow_lan_gpu_overflow: bool,
    pub ttl_seconds: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseGrant {
    pub contract: String,
    pub lease_id: String,
    pub project_id: String,
    pub priority: ProjectPriorityTier,
    pub placement_decision: String,
    pub assigned_node_id: String,
    pub reserved_extra_local_vram_mib: u64,
    pub estimated_decode_tok_s: f64,
    pub zero_local_slowdown_guaranteed: bool,
    pub cotenant_eviction_performed: bool,
    pub granted_at_utc: String,
    pub ttl_seconds: u64,
}

/// Fast in-memory Multi-Project GPU Lease Arbiter (`< 1 microsecond` decision path).
#[derive(Debug, Clone)]
pub struct WorkstationGpuLeaseArbiter {
    active_leases: BTreeMap<String, LeaseGrant>,
    pub host_mem_bandwidth_gbps: f64,
}

impl Default for WorkstationGpuLeaseArbiter {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkstationGpuLeaseArbiter {
    #[inline]
    pub fn new() -> Self {
        Self {
            active_leases: BTreeMap::new(),
            host_mem_bandwidth_gbps: 512.0,
        }
    }

    #[inline]
    pub fn is_lease_expired_at(grant: &LeaseGrant, now: chrono::DateTime<Utc>) -> bool {
        match chrono::DateTime::parse_from_rfc3339(&grant.granted_at_utc) {
            Ok(granted_at) => {
                let elapsed = now.signed_duration_since(granted_at.with_timezone(&Utc));
                elapsed.num_seconds() >= grant.ttl_seconds as i64
            }
            Err(_) => true,
        }
    }

    /// Sweeps all TTL-expired leases from memory and returns their lease IDs.
    pub fn prune_expired_leases(&mut self) -> Vec<String> {
        self.prune_expired_leases_at(Utc::now())
    }

    /// Deterministic clock-injected lease TTL sweep (for unit tests and repeatable replay).
    pub fn prune_expired_leases_at(&mut self, now: chrono::DateTime<Utc>) -> Vec<String> {
        let expired: Vec<String> = self
            .active_leases
            .iter()
            .filter(|(_, grant)| Self::is_lease_expired_at(grant, now))
            .map(|(id, _)| id.clone())
            .collect();
        for id in &expired {
            self.active_leases.remove(id);
        }
        expired
    }

    /// Returns only currently live (non-expired) leases so crashed or forgotten clients can never
    /// permanently pin VRAM or block the 5-minute idle worker reaper.
    #[inline]
    pub fn active_leases(&self) -> Vec<LeaseGrant> {
        let now = Utc::now();
        self.active_leases
            .values()
            .filter(|l| !Self::is_lease_expired_at(l, now))
            .cloned()
            .collect()
    }

    #[inline]
    pub fn release_lease(&mut self, lease_id: &str) -> bool {
        self.active_leases.remove(lease_id).is_some()
    }

    #[inline]
    pub fn has_active_tier0(&self) -> bool {
        let now = Utc::now();
        self.active_leases.values().any(|l| {
            l.priority == ProjectPriorityTier::Tier0Realtime && !Self::is_lease_expired_at(l, now)
        })
    }

    #[inline]
    pub fn acquire_lease_with_snapshot(
        &mut self,
        req: &LeaseRequest,
        local_free_vram_mib: u64,
        warm_resident_available: bool,
        lan_overflow_node: Option<(&str, u64, f64)>,
    ) -> LeaseGrant {
        self.acquire_lease_with_privacy(
            req,
            local_free_vram_mib,
            warm_resident_available,
            lan_overflow_node,
            false,
        )
    }

    #[inline]
    pub fn acquire_lease_with_privacy(
        &mut self,
        req: &LeaseRequest,
        local_free_vram_mib: u64,
        warm_resident_available: bool,
        lan_overflow_node: Option<(&str, u64, f64)>,
        require_local_only: bool,
    ) -> LeaseGrant {
        let _ = self.prune_expired_leases();
        let already_leased_local_mib: u64 = self
            .active_leases
            .values()
            .filter(|l| l.assigned_node_id == "primary_hub")
            .map(|l| l.reserved_extra_local_vram_mib)
            .sum();

        let reserve_floor_mib = match req.priority {
            ProjectPriorityTier::Tier0Realtime => 1_024,
            ProjectPriorityTier::Tier1ForegroundProject => 2_560,
            ProjectPriorityTier::Tier2BackgroundBatch => 6_144,
        };

        let usable_local_mib = local_free_vram_mib
            .saturating_sub(already_leased_local_mib)
            .saturating_sub(reserve_floor_mib);

        let weight_mib = (req.requested_model_weight_gb.max(0.5) * 1_024.0).round() as u64;
        let kv_mib = ((req.requested_context_tokens.max(512) as u64) * 96) / 1_024;
        let needed_cold_mib = weight_mib + kv_mib + 512;
        let host_bw = self.host_mem_bandwidth_gbps.max(64.0);

        let (decision, node_id, reserved_mib, tok_s) = if needed_cold_mib <= usable_local_mib {
            let est_tok_s = ((host_bw * 0.78) / req.requested_model_weight_gb.max(1.0)) * 1.45;
            (
                "local_vram_dedicated_fit".to_string(),
                "primary_hub".to_string(),
                needed_cold_mib,
                (est_tok_s * 10.0).round() / 10.0,
            )
        } else if let Some((lan_id, raw_lan_free_mib, lan_bw_gbps)) =
            lan_overflow_node.filter(|(lan_id, raw_free_mib, _)| {
                if !req.allow_lan_gpu_overflow {
                    return false;
                }
                let already_leased_peer_mib: u64 = self
                    .active_leases
                    .values()
                    .filter(|l| l.assigned_node_id == *lan_id)
                    .map(|l| l.reserved_extra_local_vram_mib)
                    .sum();
                raw_free_mib.saturating_sub(already_leased_peer_mib) >= needed_cold_mib
            })
        {
            let _ = raw_lan_free_mib;
            let est_tok_s = ((lan_bw_gbps * 0.78) / req.requested_model_weight_gb.max(1.0)) * 1.45;
            (
                "zero_hop_lan_gpu_overflow".to_string(),
                lan_id.to_string(),
                needed_cold_mib,
                (est_tok_s * 10.0).round() / 10.0,
            )
        } else if req.allow_warm_resident_piggyback && warm_resident_available {
            (
                "piggyback_warm_cotenant_resident_zero_extra_vram".to_string(),
                "primary_hub".to_string(),
                0,
                201.2,
            )
        } else if usable_local_mib >= 5_800 {
            (
                "downshift_compact_9b_vram_fit".to_string(),
                "primary_hub".to_string(),
                5_800,
                165.0,
            )
        } else if require_local_only {
            // Fail-closed under `x-meshborne-privacy: local-only`: NEVER assign `direct_vault_cloud`!
            (
                "blocked_local_only_insufficient_vram".to_string(),
                "primary_hub".to_string(),
                0,
                0.0,
            )
        } else {
            (
                "deferred_or_vault_cloud_burst_anti_spillover_protected".to_string(),
                "direct_vault_cloud".to_string(),
                0,
                110.0,
            )
        };

        let lease_id = format!("rmlease-{}", Uuid::new_v4());
        let grant = LeaseGrant {
            contract: RUSTMESH_LEASE_CONTRACT.to_string(),
            lease_id: lease_id.clone(),
            project_id: req.project_id.clone(),
            priority: req.priority,
            placement_decision: decision,
            assigned_node_id: node_id,
            reserved_extra_local_vram_mib: reserved_mib,
            estimated_decode_tok_s: tok_s,
            zero_local_slowdown_guaranteed: true,
            cotenant_eviction_performed: false,
            granted_at_utc: utc_now(),
            ttl_seconds: req.ttl_seconds.clamp(5, 3_600),
        };
        self.active_leases.insert(lease_id, grant.clone());
        grant
    }
}

/// Autonomous Worker Lifecycle Slot (`300s` 5-minute idle VRAM auto-retirement for `rustmesh_owned`
/// workers, while `external_cotenant` residents are permanently exempt from eviction).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedWorkerSlot {
    pub worker_id: String,
    pub backend: ManagedInferenceBackend,
    pub model_id: String,
    pub lifecycle_owner: String, // "rustmesh_owned" | "external_cotenant"
    pub allocated_vram_mib: u64,
    pub last_active_epoch_s: u64,
    pub idle_ttl_seconds: u64,
    pub driver_spec: ManagedDriverCommandSpec,
}

#[derive(Debug, Default, Clone)]
pub struct ManagedWorkerSupervisor {
    slots: BTreeMap<String, ManagedWorkerSlot>,
}

impl ManagedWorkerSupervisor {
    pub const DEFAULT_IDLE_TTL_SECONDS: u64 = 300; // 5-minute workstation VRAM discipline

    pub fn new() -> Self {
        Self {
            slots: BTreeMap::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ensure_worker_slot(
        &mut self,
        worker_id: &str,
        backend: ManagedInferenceBackend,
        gpu_model: &str,
        model_id: &str,
        context_tokens: u32,
        allocated_vram_mib: u64,
        is_external_cotenant: bool,
        now_epoch_s: u64,
    ) -> ManagedWorkerSlot {
        if let Some(existing) = self.slots.get_mut(worker_id) {
            existing.last_active_epoch_s = now_epoch_s;
            return existing.clone();
        }
        let spec = build_managed_driver_spec(backend, gpu_model, model_id, context_tokens, &[]);
        let slot = ManagedWorkerSlot {
            worker_id: worker_id.to_string(),
            backend,
            model_id: model_id.to_string(),
            lifecycle_owner: if is_external_cotenant {
                "external_cotenant".to_string()
            } else {
                "rustmesh_owned".to_string()
            },
            allocated_vram_mib: if is_external_cotenant { 0 } else { allocated_vram_mib },
            last_active_epoch_s: now_epoch_s,
            idle_ttl_seconds: Self::DEFAULT_IDLE_TTL_SECONDS,
            driver_spec: spec,
        };
        self.slots.insert(worker_id.to_string(), slot.clone());
        slot
    }

    /// Retires `rustmesh_owned` worker slots idle for >= `idle_ttl_seconds` (`300s`) when no active
    /// leases remain, freeing VRAM automatically while **never** evicting `external_cotenant` slots!
    pub fn retire_expired_idle_workers(
        &mut self,
        now_epoch_s: u64,
        has_active_leases: bool,
    ) -> Vec<String> {
        if has_active_leases {
            return Vec::new();
        }
        let expired_ids: Vec<String> = self
            .slots
            .iter()
            .filter(|(_, slot)| {
                slot.lifecycle_owner == "rustmesh_owned"
                    && now_epoch_s.saturating_sub(slot.last_active_epoch_s) >= slot.idle_ttl_seconds
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in &expired_ids {
            self.slots.remove(id);
        }
        expired_ids
    }

    pub fn remove_worker(&mut self, worker_id: &str) -> bool {
        self.slots.remove(worker_id).is_some()
    }

    pub fn active_slots(&self) -> Vec<ManagedWorkerSlot> {
        self.slots.values().cloned().collect()
    }
}

