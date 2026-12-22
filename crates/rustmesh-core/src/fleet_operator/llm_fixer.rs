//! Autonomous Goal Chain planner, LLM Fixer JSON parsing/gating, and advisory visibility controls.

use super::*;

impl SystemOwnerPatrolEngine {
    /// Plans multi-step autonomous Goal Chains from live observations & beliefs
    /// (zero prompting: driven by deterministic events, thresholds, and scheduled routines).
    pub fn plan_goal_chains(
        &self,
        observations: &[EndpointPatrolObservation],
        beliefs: &[ActiveInferenceEndpointBelief],
        now_epoch_s: u64,
    ) -> Vec<GoalChainPlan> {
        let mut plans = Vec::new();
        for (idx, obs) in observations.iter().enumerate() {
            let belief = beliefs.iter().find(|b| b.node_id == obs.node_id);
            let disp = belief
                .map(|b| b.display_name.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| obs.node_id.clone());
            let act = belief.map(|b| b.recommended_action.as_str()).unwrap_or("none");
            let approved = belief.map(|b| b.counterfactual_approved).unwrap_or(false);

            match act {
                "auto_yield_local_gpu" if approved => {
                    plans.push(GoalChainPlan {
                        plan_id: format!("gc_{now_epoch_s}_{idx}"),
                        timestamp_utc: utc_now(),
                        goal_name: "PROTECT_HUB_AND_SHIFT_POOL".to_string(),
                        trigger_kind: if self.hub_external_training { "EVENT" } else { "THRESHOLD" }.to_string(),
                        node_id: obs.node_id.clone(),
                        display_name: disp,
                        steps: vec![
                            GoalChainStep { step_index: 1, action: "auto_yield_local_gpu".into(), description: "Shift RustMesh inference off busy/warm Hub GPU".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                            GoalChainStep { step_index: 2, action: "verify_cool_peers_ready".into(), description: "Verify cool healthy remote GPUs can absorb pooled traffic".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                            GoalChainStep { step_index: 3, action: "elect_standby_leader".into(), description: "Ensure standby leader & remote tunnels are active".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                        ],
                        overall_status: "IN_PROGRESS".to_string(),
                    });
                }
                "auto_resume_local_gpu" if approved => {
                    plans.push(GoalChainPlan {
                        plan_id: format!("gc_{now_epoch_s}_{idx}"),
                        timestamp_utc: utc_now(),
                        goal_name: "RECLAIM_COOL_HUB_INTO_POOL".to_string(),
                        trigger_kind: "THRESHOLD".to_string(),
                        node_id: obs.node_id.clone(),
                        display_name: disp,
                        steps: vec![
                            GoalChainStep { step_index: 1, action: "auto_resume_local_gpu".into(), description: "Rejoin cooled idle Hub GPU into hybrid compute pool".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                            GoalChainStep { step_index: 2, action: "verify_hybrid_pool_capacity".into(), description: "Confirm total pooled VRAM capacity restored".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                        ],
                        overall_status: "IN_PROGRESS".to_string(),
                    });
                }
                "heal_loopback_rpc" if approved => {
                    plans.push(GoalChainPlan {
                        plan_id: format!("gc_{now_epoch_s}_{idx}"),
                        timestamp_utc: utc_now(),
                        goal_name: "HEAL_DEGRADED_PEER_AND_VERIFY".to_string(),
                        trigger_kind: "EVENT".to_string(),
                        node_id: obs.node_id.clone(),
                        display_name: disp,
                        steps: vec![
                            GoalChainStep { step_index: 1, action: "heal_loopback_rpc".into(), description: "Restart loopback RPC worker over encrypted QUIC".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                            GoalChainStep { step_index: 2, action: "verify_power_and_nic_hygiene".into(), description: "Audit NIC link speed & AC power plan hygiene".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                            GoalChainStep { step_index: 3, action: "refresh_system_inventory".into(), description: "Re-sync live hardware & cached shard state".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                        ],
                        overall_status: "IN_PROGRESS".to_string(),
                    });
                }
                "prune_stale_shard_cache" if approved => {
                    plans.push(GoalChainPlan {
                        plan_id: format!("gc_{now_epoch_s}_{idx}"),
                        timestamp_utc: utc_now(),
                        goal_name: "RECLAIM_STORAGE_AND_VERIFY".to_string(),
                        trigger_kind: "THRESHOLD".to_string(),
                        node_id: obs.node_id.clone(),
                        display_name: disp,
                        steps: vec![
                            GoalChainStep { step_index: 1, action: "prune_stale_shard_cache".into(), description: "Prune oldest cached shards keeping 2 most recent".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                            GoalChainStep { step_index: 2, action: "refresh_system_inventory".into(), description: "Verify free SSD headroom recovered above threshold".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                        ],
                        overall_status: "IN_PROGRESS".to_string(),
                    });
                }
                "flush_idle_local_serve" if approved => {
                    plans.push(GoalChainPlan {
                        plan_id: format!("gc_{now_epoch_s}_{idx}"),
                        timestamp_utc: utc_now(),
                        goal_name: "COOL_OVERHEATING_PEER".to_string(),
                        trigger_kind: "THRESHOLD".to_string(),
                        node_id: obs.node_id.clone(),
                        display_name: disp,
                        steps: vec![
                            GoalChainStep { step_index: 1, action: "flush_idle_local_serve".into(), description: "Stop RustMesh-owned model on overheating peer".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                            GoalChainStep { step_index: 2, action: "verify_power_and_nic_hygiene".into(), description: "Confirm node stability & thermal shedding".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                        ],
                        overall_status: "IN_PROGRESS".to_string(),
                    });
                }
                "refresh_system_inventory" if approved => {
                    plans.push(GoalChainPlan {
                        plan_id: format!("gc_{now_epoch_s}_{idx}"),
                        timestamp_utc: utc_now(),
                        goal_name: "ONBOARD_NODE_AND_OPTIMIZE".to_string(),
                        trigger_kind: "EVENT".to_string(),
                        node_id: obs.node_id.clone(),
                        display_name: disp,
                        steps: vec![
                            GoalChainStep { step_index: 1, action: "refresh_system_inventory".into(), description: "Sync full chassis, CPU, RAM, SSD & GPU inventory".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                            GoalChainStep { step_index: 2, action: "verify_power_and_nic_hygiene".into(), description: "Verify power plan, NIC speed & auto-start persistence".into(), safety_verified: true, status: "PENDING".into(), detail: String::new() },
                        ],
                        overall_status: "IN_PROGRESS".to_string(),
                    });
                }
                _ => {
                    if !obs.auth_verified && obs.role == "peer" {
                        plans.push(GoalChainPlan {
                            plan_id: format!("gc_{now_epoch_s}_{idx}"),
                            timestamp_utc: utc_now(),
                            goal_name: "ISOLATE_UNVERIFIED_PEER".to_string(),
                            trigger_kind: "EVENT".to_string(),
                            node_id: obs.node_id.clone(),
                            display_name: disp,
                            steps: vec![
                                GoalChainStep { step_index: 1, action: "block_privileged_actions".into(), description: "Block remote admin on unverified peer".into(), safety_verified: true, status: "VERIFIED".into(), detail: "Enforced".into() },
                                GoalChainStep { step_index: 2, action: "raise_security_approval".into(), description: "Notify operator to re-issue signed Ed25519 ticket".into(), safety_verified: true, status: "ESCALATED".into(), detail: "Escalated".into() },
                            ],
                            overall_status: "ESCALATED".to_string(),
                        });
                    }
                }
            }
        }

        // Also plan multi-step LLM Fixer recovery chains for known peers that dropped completely off the mesh
        for (idx, b) in beliefs.iter().enumerate() {
            if b.recommended_action == "trigger_llm_dropout_fixer"
                || b.surprise_drivers.iter().any(|d| d.starts_with("endpoint_stopped_contributing"))
            {
                if plans.iter().any(|p| p.node_id == b.node_id && p.goal_name == "RECOVER_DROPPED_OR_STALLED_ENDPOINT") {
                    continue;
                }
                let disp = if b.display_name.is_empty() { b.node_id.clone() } else { b.display_name.clone() };
                plans.push(GoalChainPlan {
                    plan_id: format!("gc_drop_{now_epoch_s}_{idx}"),
                    timestamp_utc: utc_now(),
                    goal_name: "RECOVER_DROPPED_OR_STALLED_ENDPOINT".to_string(),
                    trigger_kind: "EVENT".to_string(),
                    node_id: b.node_id.clone(),
                    display_name: disp,
                    steps: vec![
                        GoalChainStep {
                            step_index: 1,
                            action: "invoke_mesh_llm_fixer".into(),
                            description: "Invoke mesh-hosted diagnostic model to diagnose dropout or stalled contribution".into(),
                            safety_verified: true,
                            status: "PENDING".into(),
                            detail: String::new(),
                        },
                        GoalChainStep {
                            step_index: 2,
                            action: "execute_allowlisted_recovery".into(),
                            description: "Execute safety-gated recovery action if peer is reachable, or surface exact fix".into(),
                            safety_verified: true,
                            status: "PENDING".into(),
                            detail: String::new(),
                        },
                    ],
                    overall_status: "IN_PROGRESS".to_string(),
                });
            }
        }
        plans
    }

    /// Strips `<think>`, `<thought>`, `<reasoning>`, and `<analysis>` blocks cleanly so
    /// reasoning-model scratchpads never leak into parsed JSON or operator-facing diagnoses.
    pub fn strip_reasoning_markup(raw: &str) -> String {
        let mut stripped = raw.to_string();
        for (open_tag, close_tag) in [
            ("<think>", "</think>"),
            ("<thought>", "</thought>"),
            ("<reasoning>", "</reasoning>"),
            ("<analysis>", "</analysis>"),
        ] {
            let open_len = open_tag.len();
            let close_len = close_tag.len();
            loop {
                let low = stripped.to_ascii_lowercase();
                let Some(start) = low.find(open_tag) else {
                    break;
                };
                let after_start = start + open_len;
                if let Some(rel_end) = low[after_start..].find(close_tag) {
                    let end = after_start + rel_end + close_len;
                    stripped.replace_range(start..end, " ");
                } else {
                    stripped.truncate(start);
                    break;
                }
            }
        }
        stripped
    }

    /// Removes trailing commas immediately before `}` or `]` outside JSON strings so
    /// compact 1.5B-4B models don't fail structured tool parsing over a minor syntax slip.
    fn strip_trailing_json_commas(candidate: &str) -> String {
        let chars: Vec<char> = candidate.chars().collect();
        let mut out = String::with_capacity(candidate.len());
        let mut in_str = false;
        let mut escape = false;
        let mut i = 0usize;
        while i < chars.len() {
            let ch = chars[i];
            if in_str {
                out.push(ch);
                if escape {
                    escape = false;
                } else if ch == '\\' {
                    escape = true;
                } else if ch == '"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            if ch == '"' {
                in_str = true;
                out.push(ch);
                i += 1;
                continue;
            }
            if ch == ',' {
                let mut k = i + 1;
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
                if k < chars.len() && matches!(chars[k], '}' | ']') {
                    i += 1;
                    continue;
                }
            }
            out.push(ch);
            i += 1;
        }
        out
    }

    /// Extracts all valid balanced top-level JSON objects from raw LLM output,
    /// stripping `<think>`/`<thought>`/`<reasoning>` tags, markdown fences, and minor trailing
    /// commas so stray `{`/`}` characters in surrounding prose never break structured tool parsing.
    pub fn extract_balanced_json_objects(raw: &str) -> Vec<Value> {
        let stripped = Self::strip_reasoning_markup(raw);
        let bytes = stripped.as_bytes();
        let mut found = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'{' {
                let mut depth = 0i32;
                let mut in_str = false;
                let mut escape = false;
                let mut j = i;
                while j < bytes.len() {
                    let b = bytes[j];
                    if in_str {
                        if escape {
                            escape = false;
                        } else if b == b'\\' {
                            escape = true;
                        } else if b == b'"' {
                            in_str = false;
                        }
                    } else if b == b'"' {
                        in_str = true;
                    } else if b == b'{' {
                        depth += 1;
                    } else if b == b'}' {
                        depth -= 1;
                        if depth == 0 {
                            let slice = &stripped[i..=j];
                            let parsed = serde_json::from_str::<Value>(slice).or_else(|_| {
                                let repaired = Self::strip_trailing_json_commas(slice);
                                serde_json::from_str::<Value>(&repaired)
                            });
                            if let Ok(v) = parsed {
                                if v.is_object() {
                                    found.push(v);
                                    i = j;
                                }
                            }
                            break;
                        }
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        found
    }

    /// Parses ONLY the typed JSON `"action"` field from the mesh-hosted LLM Fixer and strictly
    /// enforces the compiled Rust allowlist so prose text can never accidentally trigger an action (O3 fix).
    /// Handles `<think>`/`<thought>`/`<reasoning>`, markdown fences, trailing commas, and stray braces.
    pub fn parse_llm_fixer_safe_action(raw: &str) -> (Option<&'static str>, String, Option<String>) {
        let trimmed = raw.trim();
        let objs = Self::extract_balanced_json_objects(trimmed);
        // Prefer the last valid JSON object containing an `"action"` key (handles CoT + final answer).
        let picked = objs
            .iter()
            .rev()
            .find(|v| v.get("action").and_then(Value::as_str).is_some())
            .or_else(|| objs.last());

        let mut raw_act = String::new();
        let mut diag = String::new();
        let mut fix = None;
        if let Some(v) = picked {
            raw_act = v
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            diag = v
                .get("diagnosis")
                .or_else(|| v.get("root_cause"))
                .or_else(|| v.get("reason"))
                .or_else(|| v.get("summary"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            fix = v
                .get("recovery_step")
                .or_else(|| v.get("remediation"))
                .or_else(|| v.get("next_step"))
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
        }
        if diag.is_empty() {
            let clean_fallback = Self::strip_reasoning_markup(trimmed);
            let clean_trimmed = clean_fallback.trim();
            let src = if clean_trimmed.is_empty() { trimmed } else { clean_trimmed };
            diag = src.chars().take(300).collect();
        }
        let allowed = match raw_act.as_str() {
            "reset_local_network_adapter" => Some("reset_local_network_adapter"),
            "discover_peer_new_ip" => Some("discover_peer_new_ip"),
            "ssh_reconfigure_and_rejoin" => Some("ssh_reconfigure_and_rejoin"),
            "winrm_reconfigure_and_rejoin" => Some("winrm_reconfigure_and_rejoin"),
            "wake_on_lan" => Some("wake_on_lan"),
            "tailscale_ping_and_route_refresh" => Some("tailscale_ping_and_route_refresh"),
            "probe_reachability" => Some("probe_reachability"),
            "heal_loopback_rpc" => Some("heal_loopback_rpc"),
            "verify_power_and_nic_hygiene" => Some("verify_power_and_nic_hygiene"),
            "refresh_system_inventory" => Some("refresh_system_inventory"),
            "prune_stale_shard_cache" => Some("prune_stale_shard_cache"),
            "flush_idle_local_serve" => Some("flush_idle_local_serve"),
            _ => None,
        };
        (allowed, diag, fix)
    }

    /// Parses optional confidence score (`0.0..=1.0`, auto-normalizing `0..=100` percentages
    /// and stringified decimals) from the LLM Fixer JSON object.
    pub fn parse_llm_fixer_confidence(raw: &str) -> Option<f64> {
        let objs = Self::extract_balanced_json_objects(raw.trim());
        let raw_val = objs
            .iter()
            .rev()
            .find(|v| v.get("action").and_then(Value::as_str).is_some())
            .and_then(|v| v.get("confidence"))?;
        let had_percent = raw_val
            .as_str()
            .is_some_and(|s| s.trim().ends_with('%'));
        let num = raw_val
            .as_f64()
            .or_else(|| raw_val.as_str().and_then(|s| s.trim().trim_end_matches('%').parse::<f64>().ok()))?;
        if !num.is_finite() {
            return None;
        }
        let normalized = if had_percent || (num > 1.0 && num <= 100.0) {
            num / 100.0
        } else {
            num
        };
        Some(normalized.clamp(0.0, 1.0))
    }

    /// Records the verified outcome of an OOB/in-band fixer tool attempt so failed or fire-and-forget
    /// tools (like Wake-on-LAN) exhaust cleanly after 2 unverified tries (or 1 permanent blocker)
    /// instead of zombie-looping hundreds of times. Cleared automatically on peer reconnect.
    pub fn record_fixer_action_outcome(
        &mut self,
        node_id: &str,
        action: &str,
        verified_recovered: bool,
        permanent_blocker: bool,
    ) {
        if verified_recovered {
            self.failed_heals_by_node.remove(node_id);
            self.action_fail_counts_by_node.remove(node_id);
            self.exhausted_actions_by_node.remove(node_id);
            return;
        }
        let counts = self
            .action_fail_counts_by_node
            .entry(node_id.to_string())
            .or_default();
        let entry = counts.entry(action.to_string()).or_insert(0);
        *entry = entry.saturating_add(1);
        let limit: u32 = if permanent_blocker { 1 } else { 2 };
        if *entry >= limit {
            let ex = self
                .exhausted_actions_by_node
                .entry(node_id.to_string())
                .or_default();
            if !ex.iter().any(|a| a == action) {
                ex.push(action.to_string());
            }
        }
    }

    /// Returns the list of recovery actions currently exhausted for `node_id` in this outage.
    pub fn exhausted_actions_for(&self, node_id: &str) -> Vec<String> {
        self.exhausted_actions_by_node
            .get(node_id)
            .cloned()
            .unwrap_or_default()
    }

    /// Returns true if the LLM advisor explicitly abstained with `"action": "none"` / `"abstain"`.
    pub fn parse_llm_fixer_explicit_abstain(raw: &str) -> bool {
        let objs = Self::extract_balanced_json_objects(raw.trim());
        objs.iter()
            .rev()
            .find_map(|v| v.get("action").and_then(Value::as_str))
            .is_some_and(|a| {
                matches!(
                    a.trim().to_ascii_lowercase().as_str(),
                    "none" | "no_action" | "abstain" | "observe_only"
                )
            })
    }

    /// Records the last seen IP / MAC address of a live peer so out-of-band dropout recovery
    /// (TCP reachability probe, Wake-on-LAN, SSH, or WinRM reconfigure) knows how to reach it.
    pub fn record_peer_network_hint(&mut self, node_id: &str, ip: Option<String>, mac: Option<String>) {
        if let Some(kp) = self.known_peers.get_mut(node_id) {
            if ip.is_some() {
                kp.last_known_ip = ip;
            }
            if mac.is_some() {
                kp.last_known_mac = mac;
            }
        }
    }

    /// Classifies an infrastructure advisory as `"active"`, `"dismissed"`, or `"aged_off"`.
    /// Live transient incidents (`live_incident`) always stay active while triggered and clear
    /// immediately once resolved. Static hardware/OS tips (`hardware_tip`) age off automatically
    /// after 24 hours (`86_400s`) or immediately when dismissed by the operator.
    pub fn classify_advisory_visibility(
        &mut self,
        advisory_id: &str,
        lifecycle: &str,
        now_epoch_s: u64,
    ) -> (&'static str, u64) {
        let first_seen = *self
            .advisory_first_seen
            .entry(advisory_id.to_string())
            .or_insert(now_epoch_s);
        if lifecycle == "live_incident" {
            return ("active", first_seen);
        }
        if self.advisory_dismissed.contains(advisory_id) {
            return ("dismissed", first_seen);
        }
        if now_epoch_s.saturating_sub(first_seen) >= 86_400 {
            return ("aged_off", first_seen);
        }
        ("active", first_seen)
    }

    pub fn dismiss_advisory(&mut self, advisory_id: &str) {
        let trimmed = advisory_id.trim();
        if !trimmed.is_empty() {
            self.advisory_dismissed.insert(trimmed.to_string());
        }
    }

    pub fn restore_all_advisories(&mut self, now_epoch_s: u64) {
        self.advisory_dismissed.clear();
        for ts in self.advisory_first_seen.values_mut() {
            *ts = now_epoch_s;
        }
    }

    pub fn forget_known_peer(&mut self, node_id: &str) -> bool {
        let removed = self.known_peers.remove(node_id).is_some();
        self.beliefs.remove(node_id);
        self.failed_heals_by_node.remove(node_id);
        self.action_fail_counts_by_node.remove(node_id);
        self.exhausted_actions_by_node.remove(node_id);
        self.inband_fail_counts_by_node.remove(node_id);
        self.pending_verifications.remove(node_id);
        self.flapping_quarantine_until.remove(node_id);
        self.last_action_epoch_by_node.remove(node_id);
        self.last_advisor_epoch_by_node.remove(node_id);
        self.thermal_history_by_node.remove(node_id);
        self.thermal_cooldown_latches.remove(node_id);
        self.display_names.remove(node_id);
        self.advisor_by_node.remove(node_id);
        self.snoozed_until_by_key
            .retain(|k, _| !k.starts_with(&format!("{node_id}::")));
        for n in &mut self.notifications {
            if n.node_id == node_id && n.status == "OPEN" {
                n.status = "DISMISSED".to_string();
            }
        }
        removed
    }

    pub fn update_goal_chain_step_result(
        &mut self,
        node_id: &str,
        goal_name: &str,
        step_index: u32,
        status: &str,
        detail: &str,
        overall_status: Option<&str>,
    ) {
        if let Some(plan) = self
            .recent_goal_chains
            .iter_mut()
            .rev()
            .find(|p| p.node_id == node_id && p.goal_name == goal_name)
        {
            if let Some(step) = plan.steps.iter_mut().find(|s| s.step_index == step_index) {
                step.status = status.to_string();
                step.detail = detail.to_string();
            }
            if let Some(ov) = overall_status {
                plan.overall_status = ov.to_string();
            }
        }
    }

    pub fn record_goal_chain(&mut self, plan: GoalChainPlan) {
        // Deduplicate identical (node_id, goal_name) entries so the live timeline stays crisp & noise-free
        self.recent_goal_chains
            .retain(|existing| !(existing.node_id == plan.node_id && existing.goal_name == plan.goal_name));
        self.recent_goal_chains.push(plan);
        if self.recent_goal_chains.len() > 16 {
            let excess = self.recent_goal_chains.len() - 16;
            self.recent_goal_chains.drain(0..excess);
        }
    }
}

#[cfg(test)]
mod llm_fixer_parser_tests {
    use super::*;

    #[test]
    fn parses_thought_reasoning_tags_trailing_commas_and_percentage_confidence() {
        let raw = r#"<thought>Let me check the peer state: {"action":"wake_on_lan"}</thought>
<reasoning>Actually SSH port 22 is open and profile is ready.</reasoning>
```json
{
  "action": "ssh_reconfigure_and_rejoin",
  "root_cause": "Peer daemon exited after Windows update; SSH port 22 reachable.",
  "remediation": "Push fresh multi-route ticket over SSH and restart rustmesh-node.",
  "confidence": "92%",
}
```"#;
        let (act, diag, fix) = SystemOwnerPatrolEngine::parse_llm_fixer_safe_action(raw);
        assert_eq!(act, Some("ssh_reconfigure_and_rejoin"));
        assert!(diag.contains("SSH port 22 reachable"));
        assert!(fix.as_deref().unwrap_or("").contains("multi-route ticket"));
        let conf = SystemOwnerPatrolEngine::parse_llm_fixer_confidence(raw).unwrap();
        assert!((conf - 0.92).abs() < 1e-6);
    }

    #[test]
    fn never_triggers_action_from_unstructured_prose_or_disallowed_enum() {
        let prose = "I recommend you run ssh_reconfigure_and_rejoin or wake_on_lan right away!";
        let (act, diag, _) = SystemOwnerPatrolEngine::parse_llm_fixer_safe_action(prose);
        assert_eq!(act, None);
        assert!(!diag.is_empty());

        let disallowed = r#"{"action":"rm_rf_root","diagnosis":"bad","confidence":150}"#;
        let (act2, _, _) = SystemOwnerPatrolEngine::parse_llm_fixer_safe_action(disallowed);
        assert_eq!(act2, None);
        assert_eq!(SystemOwnerPatrolEngine::parse_llm_fixer_confidence(disallowed), Some(1.0));
    }
}
