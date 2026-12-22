//! Core MAPE-K patrol cycle, thermal hysteresis latch, counterfactual safety check, and escalations.

use super::*;

impl SystemOwnerPatrolEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures Hub startup grace period so freshly booted Hubs give peers time to reconnect
    /// over QUIC before flagging persisted `known_peers` as dropouts.
    pub fn configure_startup_grace(&mut self, startup_epoch_s: u64, grace_secs: u64) {
        self.startup_epoch_s = startup_epoch_s;
        self.startup_grace_secs = grace_secs;
    }

    pub fn in_startup_grace(&self, now_epoch_s: u64) -> bool {
        self.startup_epoch_s > 0
            && self.startup_grace_secs > 0
            && now_epoch_s.saturating_sub(self.startup_epoch_s) < self.startup_grace_secs
    }

    /// Generates collision-free monotonic IDs even when rings are capped at 100 or 500 items.
    pub fn next_unique_id(&mut self, prefix: &str, now_epoch_s: u64) -> String {
        self.next_seq_id = self.next_seq_id.saturating_add(1);
        format!("{prefix}_{now_epoch_s}_{}", self.next_seq_id)
    }

    /// Resets per-node circuit breakers, backoff cooldowns, exhausted tools, pending checks,
    /// and flapping quarantine so an operator can trigger an immediate clean retry.
    pub fn reset_node_circuit_breaker(&mut self, node_id: &str) {
        self.failed_heals_by_node.remove(node_id);
        self.action_fail_counts_by_node.remove(node_id);
        self.exhausted_actions_by_node.remove(node_id);
        self.inband_fail_counts_by_node.remove(node_id);
        self.pending_verifications.remove(node_id);
        self.flapping_quarantine_until.remove(node_id);
        self.last_action_epoch_by_node.remove(node_id);
        self.last_advisor_epoch_by_node.remove(node_id);
        self.snoozed_until_by_key
            .retain(|k, _| !k.starts_with(&format!("{node_id}::")));
    }

    /// Records the result of an in-band remediation action (`heal_loopback_rpc`,
    /// `prune_stale_shard_cache`, `retire_idle_workers`, etc.) for unified circuit breaking.
    pub fn record_inband_action_outcome(&mut self, node_id: &str, action: &str, succeeded: bool) {
        if succeeded {
            if let Some(m) = self.inband_fail_counts_by_node.get_mut(node_id) {
                m.remove(action);
                if m.is_empty() {
                    self.inband_fail_counts_by_node.remove(node_id);
                }
            }
        } else {
            let m = self
                .inband_fail_counts_by_node
                .entry(node_id.to_string())
                .or_default();
            let c = m.entry(action.to_string()).or_insert(0);
            *c = c.saturating_add(1);
        }
    }

    /// Starts a non-blocking async verification window (e.g. 60s for Wake-on-LAN or 25s for NIC reset)
    /// so the patrol loop stays responsive and does not falsely fail slow physical recoveries.
    pub fn begin_pending_verification(
        &mut self,
        node_id: &str,
        action: &str,
        now_epoch_s: u64,
        window_secs: u64,
        detail: &str,
    ) {
        self.pending_verifications.insert(
            node_id.to_string(),
            PendingRecoveryVerification {
                node_id: node_id.to_string(),
                action: action.to_string(),
                dispatched_epoch_s: now_epoch_s,
                deadline_epoch_s: now_epoch_s.saturating_add(window_secs.max(5)),
                detail: detail.to_string(),
            },
        );
    }

    pub fn is_pending_verification(
        &self,
        node_id: &str,
        now_epoch_s: u64,
    ) -> Option<&PendingRecoveryVerification> {
        self.pending_verifications
            .get(node_id)
            .filter(|pv| now_epoch_s < pv.deadline_epoch_s)
    }

    /// Expires overdue pending verifications for nodes that still have not rejoined,
    /// recording an unverified failure so the playbook advances cleanly to the next tool.
    pub fn expire_pending_verifications(
        &mut self,
        now_epoch_s: u64,
    ) -> Vec<PendingRecoveryVerification> {
        let expired_keys: Vec<String> = self
            .pending_verifications
            .iter()
            .filter(|(_, pv)| now_epoch_s >= pv.deadline_epoch_s)
            .map(|(k, _)| k.clone())
            .collect();
        let mut expired = Vec::with_capacity(expired_keys.len());
        for k in expired_keys {
            if let Some(pv) = self.pending_verifications.remove(&k) {
                self.record_heal_outcome(&pv.node_id, false);
                self.record_fixer_action_outcome(&pv.node_id, &pv.action, false, false);
                expired.push(pv);
            }
        }
        expired
    }

    pub fn is_node_flapping_quarantined(&self, node_id: &str, now_epoch_s: u64) -> bool {
        self.flapping_quarantine_until
            .get(node_id)
            .is_some_and(|&until| now_epoch_s < until)
    }

    /// Computes instantaneous thermal rise rate (°C/min) from rolling patrol samples.
    pub fn thermal_slope_c_per_min(&self, node_id: &str) -> Option<f64> {
        let hist = self.thermal_history_by_node.get(node_id)?;
        if hist.len() < 2 {
            return None;
        }
        let (t0, c0) = hist.first().copied()?;
        let (t1, c1) = hist.last().copied()?;
        let dt = t1.saturating_sub(t0);
        if dt < 15 {
            return None;
        }
        let slope = ((c1 as f64) - (c0 as f64)) / (dt as f64 / 60.0);
        Some((slope * 10.0).round() / 10.0)
    }

    /// Computes episodic tool effectiveness priors for `node_id` (falling back to fleet-wide
    /// priors when node-specific history is sparse) so both playbooks and LLM rank proven fixes first.
    pub fn tool_effectiveness_priors(&self, node_id: &str) -> Vec<ToolEffectivenessPrior> {
        let mut stats: BTreeMap<String, (u32, u32)> = BTreeMap::new();
        let node_eps: Vec<&PatrolEpisodeRecord> = self
            .episodes
            .iter()
            .filter(|e| e.node_id == node_id && e.action_taken != "none" && e.action_taken != "refresh_system_inventory")
            .collect();
        let source: Vec<&PatrolEpisodeRecord> = if node_eps.is_empty() {
            self.episodes
                .iter()
                .filter(|e| e.action_taken != "none" && e.action_taken != "refresh_system_inventory")
                .collect()
        } else {
            node_eps
        };
        for ep in source {
            let entry = stats.entry(ep.action_taken.clone()).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(1);
            let low = ep.outcome.to_ascii_lowercase();
            if (low.contains("healed") || low.contains("verified") || low.contains("ok") || low.contains("recovered"))
                && !low.contains("unverified")
                && !low.contains("fail")
                && !low.contains("blocked")
            {
                entry.1 = entry.1.saturating_add(1);
            }
        }
        let mut out: Vec<ToolEffectivenessPrior> = stats
            .into_iter()
            .map(|(action, (attempts, ok))| ToolEffectivenessPrior {
                action,
                attempts,
                verified_successes: ok,
                success_rate_pct: if attempts > 0 {
                    ((ok as f64 / attempts as f64) * 1000.0).round() / 10.0
                } else {
                    0.0
                },
            })
            .collect();
        out.sort_by(|a, b| {
            b.success_rate_pct
                .partial_cmp(&a.success_rate_pct)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.attempts.cmp(&a.attempts))
        });
        out
    }

    /// Records a per-node Fixer Advisor record and mirrors the latest summary into `self.advisor`.
    pub fn record_node_advisor(&mut self, rec: NodeAdvisorRecord) {
        self.advisor.invocations = self.advisor.invocations.saturating_add(1);
        self.advisor.last_invoked_utc = Some(rec.last_invoked_utc.clone());
        self.advisor.model_used = rec.model_used.clone();
        self.advisor.routed_node = rec.routed_node.clone();
        self.advisor.latency_ms = rec.latency_ms;
        self.advisor.last_diagnosis = Some(rec.diagnosis.clone());
        self.advisor.last_recommended_action = Some(rec.recommended_action.clone());
        self.advisor.last_status = rec.status.clone();
        self.advisor_by_node.insert(rec.node_id.clone(), rec);
        if self.advisor_by_node.len() > 64 {
            if let Some(oldest_k) = self
                .advisor_by_node
                .iter()
                .min_by(|a, b| a.1.last_invoked_utc.cmp(&b.1.last_invoked_utc))
                .map(|(k, _)| k.clone())
            {
                self.advisor_by_node.remove(&oldest_k);
            }
        }
    }

    /// Stateful Schmitt-trigger thermal hysteresis latch:
    /// - Trips immediately when `current_temp_c >= trip_c`.
    /// - While tripped, stays strictly latched (`true`) for every temperature above `resume_c`.
    /// - Clears ONLY once `current_temp_c <= resume_c`.
    pub fn update_thermal_hysteresis_latch(
        &mut self,
        node_id: &str,
        current_temp_c: u32,
        trip_c: u32,
        resume_c: u32,
        now_epoch_s: u64,
    ) -> bool {
        let safe_resume_c = resume_c.min(trip_c.saturating_sub(2));
        if current_temp_c >= trip_c {
            let entry = self
                .thermal_cooldown_latches
                .entry(node_id.to_string())
                .or_insert_with(|| ThermalCooldownLatch {
                    node_id: node_id.to_string(),
                    tripped_at_temp_c: current_temp_c,
                    trip_threshold_c: trip_c,
                    resume_threshold_c: safe_resume_c,
                    latched_epoch_s: now_epoch_s,
                });
            entry.tripped_at_temp_c = entry.tripped_at_temp_c.max(current_temp_c);
            entry.trip_threshold_c = trip_c;
            entry.resume_threshold_c = safe_resume_c;
            return true;
        }
        if let Some(existing) = self.thermal_cooldown_latches.get_mut(node_id) {
            existing.trip_threshold_c = trip_c;
            existing.resume_threshold_c = safe_resume_c;
            if current_temp_c <= safe_resume_c {
                self.thermal_cooldown_latches.remove(node_id);
                return false;
            }
            return true;
        }
        false
    }

    /// Returns true if the node is currently locked in thermal cooldown hysteresis.
    pub fn is_node_thermally_latched(&self, node_id: &str) -> bool {
        self.thermal_cooldown_latches.contains_key(node_id)
    }

    pub(super) fn counterfactual_safety_check(
        &self,
        obs: &EndpointPatrolObservation,
        action: &str,
        now_epoch_s: u64,
    ) -> (bool, String) {
        if action == "none" {
            return (false, "NOMINAL: healthy, no action needed".to_string());
        }
        if obs.role == "peer" && !obs.auth_verified {
            return (
                false,
                format!(
                    "BLOCKED_UNVERIFIED_PEER: refusing autonomous action '{}' on '{}' until Ed25519 identity is verified",
                    action, obs.node_id
                ),
            );
        }
        // Unified In-Band Circuit Breaker & Exponential Backoff:
        // Stops permanently failing in-band actions (`heal_loopback_rpc`, `prune_stale_shard_cache`,
        // `retire_idle_workers`) from looping every 60s forever.
        let inband_fails = self
            .inband_fail_counts_by_node
            .get(&obs.node_id)
            .and_then(|m| m.get(action))
            .copied()
            .unwrap_or(0);
        if inband_fails >= 3
            && !matches!(
                action,
                "refresh_system_inventory" | "auto_yield_local_gpu" | "auto_resume_local_gpu"
            )
        {
            return (
                false,
                format!(
                    "BLOCKED_CIRCUIT_BREAKER: '{}' failed {inband_fails}x consecutively on '{}'; paused until recovery or operator reset",
                    action, obs.node_id
                ),
            );
        }
        // Cooldown guard with exponential backoff on consecutive in-band failures
        let base_cooldown = self.thresholds.auto_heal_cooldown_secs.max(10);
        let cooldown = base_cooldown
            .saturating_mul(1u64 << inband_fails.min(3))
            .min(900);
        if action != "refresh_system_inventory" {
            if let Some(&last_s) = self.last_action_epoch_by_node.get(&obs.node_id) {
                if now_epoch_s.saturating_sub(last_s) < cooldown {
                    return (
                        false,
                        format!(
                            "BLOCKED_COOLDOWN: {}s remaining before next remediation on '{}'",
                            cooldown - now_epoch_s.saturating_sub(last_s),
                            obs.node_id
                        ),
                    );
                }
            }
        }
        match action {
            "refresh_system_inventory" => (
                true,
                "APPROVED_SAFE_READONLY: zero-impact QUIC hardware/chassis/OS inventory sync".to_string(),
            ),
            "heal_loopback_rpc" => (
                true,
                "APPROVED_BOUNDED_HEAL: restarts strictly 127.0.0.1 loopback rpc-server; zero co-tenant impact".to_string(),
            ),
            "retire_idle_workers" => (
                true,
                "APPROVED_BOUNDED_HEAL: reaps only expired RustMesh-owned workers; external co-tenants protected".to_string(),
            ),
            "prune_stale_shard_cache" => (
                true,
                "APPROVED_BOUNDED_HEAL: prunes oldest cached GGUF shards while keeping most recent 2 models".to_string(),
            ),
            "auto_yield_local_gpu" => {
                if obs.gpu_temp_c >= self.thresholds.thermal_auto_yield_c {
                    (
                        true,
                        format!(
                            "APPROVED_AUTONOMOUS_THERMAL: GPU >={}C; auto-yielding Hub traffic to cool peers (auto-resumes <= {}C)",
                            self.thresholds.thermal_auto_yield_c, self.thresholds.thermal_resume_c
                        ),
                    )
                } else {
                    (
                        true,
                        "APPROVED_AUTONOMOUS_YIELD: external GPU workload active; yielding Hub traffic to cool peers (auto-resumes when free)".to_string(),
                    )
                }
            }
            "auto_resume_local_gpu" => (
                true,
                format!(
                    "APPROVED_AUTONOMOUS_RECOVERY: Hub cooled <= {}C; automatically resuming local Hub GPU in hybrid pool",
                    self.thresholds.thermal_resume_c
                ),
            ),
            "flush_idle_local_serve" => {
                let override_trip = self
                    .thresholds
                    .device_training_overrides
                    .get(&obs.node_id)
                    .map(|p| p.thermal_pause_c)
                    .filter(|&c| c > 0);
                let latch_trip = self
                    .thermal_cooldown_latches
                    .get(&obs.node_id)
                    .map(|l| l.trip_threshold_c)
                    .filter(|&c| c > 0);
                let effective_trip_c = override_trip
                    .into_iter()
                    .chain(latch_trip)
                    .fold(self.thresholds.thermal_auto_yield_c, u32::min);
                if self.is_node_thermally_latched(&obs.node_id) || obs.gpu_temp_c >= effective_trip_c {
                    (
                        true,
                        format!(
                            "APPROVED_THERMAL_GUARD: GPU >={}C (or thermally latched); safely stopping RustMesh-owned local-serve to protect silicon",
                            effective_trip_c
                        ),
                    )
                } else {
                    (
                        false,
                        format!(
                            "BLOCKED_COUNTERFACTUAL: refusing model eviction below {}C thermal guard threshold",
                            effective_trip_c
                        ),
                    )
                }
            }
            _ => (
                false,
                format!("BLOCKED_UNLISTED_ACTION: '{action}' is not in the typed allowlist"),
            ),
        }
    }

    /// Auto-resolves cleared alerts and raises deduplicated, snooze-guarded notifications
    /// ONLY when an issue truly cannot be handled autonomously (never for routine thermal yield!).
    pub(super) fn evaluate_proactive_escalations(
        &mut self,
        obs: &EndpointPatrolObservation,
        belief: &ActiveInferenceEndpointBelief,
        now_epoch_s: u64,
    ) {
        // Auto-resolve stale notifications as soon as the underlying condition clears
        // (matches BOTH node_id and display_name so ID aliases never leave ghost OPEN alerts).
        let disp = self
            .display_names
            .get(&obs.node_id)
            .cloned()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| obs.node_id.clone());
        let peer_healthy_and_contributing =
            obs.healthy && (obs.role == "hub" || obs.total_vram_mib == 0 || obs.usable_vram_mib > 0);
        let node_quarantined = self.is_node_flapping_quarantined(&obs.node_id, now_epoch_s);
        for n in &mut self.notifications {
            let matches_node = n.node_id == obs.node_id
                || (!disp.is_empty() && n.display_name.eq_ignore_ascii_case(&disp));
            if !matches_node || n.status != "OPEN" {
                continue;
            }
            let cleared = match n.category.as_str() {
                "thermal_emergency" | "thermal_hardware_alert" => obs.gpu_temp_c < self.thresholds.thermal_critical_c,
                "storage_critical" => obs.disk_free_gb.is_some_and(|g| g >= self.thresholds.disk_critical_gb),
                "security_auth" => obs.auth_verified,
                "unresolved_fault"
                | "endpoint_stopped_contributing"
                | "specialist_advisor_escalation"
                | "manual_heal_approval" => peer_healthy_and_contributing,
                "flapping_quarantine" => peer_healthy_and_contributing && !node_quarantined,
                _ => false,
            };
            if cleared {
                n.status = "AUTO_RESOLVED".to_string();
            }
        }

        // Hub thermal: auto-yield handles 85-88C completely autonomously!
        // Only notify the human if GPU STILL hits >= 89C even AFTER RustMesh already yielded local traffic.
        if obs.role == "hub" && self.hub_yield_active && obs.gpu_temp_c >= self.thresholds.thermal_critical_c {
            self.raise_notification(
                &obs.node_id,
                "ACTION_REQUIRED",
                "thermal_hardware_alert",
                &format!("Hub GPU still at {}°C despite Yield Local GPU active", obs.gpu_temp_c),
                "RustMesh already shifted all inference to remote peers, yet GPU remains >= critical limit (external workload or cooling/fan issue).",
                "Check GPU cooling, case airflow, or external non-RustMesh workload.",
                None,
                false,
                None,
                now_epoch_s,
            );
        }
        if let Some(gb) = obs.disk_free_gb {
            if gb < self.thresholds.disk_critical_gb {
                self.raise_notification(
                    &obs.node_id,
                    "ACTION_REQUIRED",
                    "storage_critical",
                    &format!("Node '{}' shard disk critically low ({:.1} GB free)", obs.node_id, gb),
                    "Free SSD space dropped below critical threshold even after automated shard cache pruning.",
                    "Approve aggressive shard cache prune or free local disk space on this node.",
                    Some("prune_stale_shard_cache".to_string()),
                    true,
                    None,
                    now_epoch_s,
                );
            }
        }
        if !obs.auth_verified && obs.role == "peer" {
            self.raise_notification(
                &obs.node_id,
                "APPROVAL_REQUIRED",
                "security_auth",
                &format!("Peer '{}' connected without verified Ed25519 identity", obs.node_id),
                "Legacy or unverified peer handshake detected; refusing autonomous privileged actions.",
                "Re-issue a signed rustmesh1: join ticket and re-enrol this device.",
                None,
                true,
                None,
                now_epoch_s,
            );
        }
        let fails = self.failed_heals_by_node.get(&obs.node_id).copied().unwrap_or(0);
        if fails >= self.thresholds.escalate_after_failed_heals && !obs.healthy {
            self.raise_notification(
                &obs.node_id,
                "ACTION_REQUIRED",
                "unresolved_fault",
                &format!("Node '{}' remained unhealthy after {fails} autonomous heal attempts", obs.node_id),
                &format!("Persistent fault drivers: {}", belief.surprise_drivers.join(", ")),
                "Inspect host GPU driver/network link or approve manual RPC restart & power/NIC hygiene check.",
                Some("verify_power_and_nic_hygiene".to_string()),
                true,
                self.advisor.model_used.clone(),
                now_epoch_s,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn raise_notification(
        &mut self,
        node_id: &str,
        severity: &str,
        category: &str,
        title: &str,
        root_cause: &str,
        recommended_fix: &str,
        proposed_action: Option<String>,
        requires_approval: bool,
        advisor_model_used: Option<String>,
        now_epoch_s: u64,
    ) {
        // Respect snooze window after user dismisses or approves an alert so it NEVER spams
        let key = format!("{node_id}::{category}");
        if let Some(&until) = self.snoozed_until_by_key.get(&key) {
            if now_epoch_s < until {
                return;
            }
        }
        let disp = self
            .display_names
            .get(node_id)
            .cloned()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| node_id.to_string());
        let safe_cause = if root_cause.trim().is_empty() {
            "Autonomous monitor detected an unresolved anomaly requiring review."
        } else {
            root_cause.trim()
        };
        if let Some(existing) = self
            .notifications
            .iter_mut()
            .find(|n| n.node_id == node_id && n.category == category && n.status == "OPEN")
        {
            existing.timestamp_utc = utc_now();
            existing.display_name = disp;
            existing.title = title.to_string();
            existing.root_cause = safe_cause.to_string();
            existing.recommended_fix = recommended_fix.to_string();
            if advisor_model_used.is_some() {
                existing.advisor_model_used = advisor_model_used;
            }
            return;
        }
        let notif_id = self.next_unique_id("notif", now_epoch_s);
        self.notifications.push(OperatorNotification {
            id: notif_id,
            timestamp_utc: utc_now(),
            node_id: node_id.to_string(),
            display_name: disp,
            severity: severity.to_string(),
            category: category.to_string(),
            title: title.to_string(),
            root_cause: safe_cause.to_string(),
            recommended_fix: recommended_fix.to_string(),
            proposed_action,
            requires_approval,
            status: "OPEN".to_string(),
            advisor_model_used,
        });
        if self.notifications.len() > 100 {
            let excess = self.notifications.len() - 100;
            self.notifications.drain(0..excess);
        }
    }

    pub fn resolve_notification(&mut self, id: &str, approve: bool, now_epoch_s: u64) -> Option<OperatorNotification> {
        let notif = self.notifications.iter_mut().find(|n| n.id == id)?;
        notif.status = if approve { "APPROVED" } else { "DISMISSED" }.to_string();
        let key = format!("{}::{}", notif.node_id, notif.category);
        let snooze = self.thresholds.notification_snooze_secs.max(300);
        let out = notif.clone();
        self.snoozed_until_by_key.insert(key, now_epoch_s.saturating_add(snooze));
        Some(out)
    }

    pub fn open_notification_count(&self) -> usize {
        self.notifications.iter().filter(|n| n.status == "OPEN").count()
    }

    pub fn record_heal_outcome(&mut self, node_id: &str, succeeded: bool) {
        if succeeded {
            self.failed_heals_by_node.remove(node_id);
        } else {
            let e = self.failed_heals_by_node.entry(node_id.to_string()).or_insert(0);
            *e = e.saturating_add(1);
        }
    }
}
