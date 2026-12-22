//! Live status snapshot and advisor radar HUD phase methods for SystemOwnerPatrolEngine.

use serde_json::{json, Value};

use super::SystemOwnerPatrolEngine;

impl SystemOwnerPatrolEngine {

    pub fn status_snapshot(&self) -> Value {
        let open_notifs = self.open_notification_count();
        json!({
            "contract": "rustmesh.fleet_operator.v3",
            "display_name": "Autonomous Fleet Operator",
            "mode": "hands_free_goal_chaining_autopilot",
            "architecture": [
                "Hybrid_Event_Threshold_Schedule_Triggers",
                "Multi_Step_Goal_Chaining_Executor",
                "Deterministic_Counterfactual_Safety_Gate",
                "Single_Fast_Mesh_Monitor_LLM_Advisor",
                "Zero_Spam_Snooze_and_Auto_Resolve_Inbox"
            ],
            "proactive_routines": [
                {
                    "id": "Thermal & Training Guard",
                    "trigger_kind": "THRESHOLD + EVENT",
                    "cadence": format!("Every {}s", self.thresholds.patrol_interval_secs),
                    "trigger": format!("Auto-yield at {}C or external training · Auto-resume at {}C · HW alert {}C",
                        self.thresholds.thermal_auto_yield_c,
                        self.thresholds.thermal_resume_c,
                        self.thresholds.thermal_critical_c),
                    "status": "ACTIVE"
                },
                {
                    "id": "Tunnel & RPC Self-Heal",
                    "trigger_kind": "EVENT + 15s",
                    "cadence": format!("Every {}s", self.thresholds.patrol_interval_secs),
                    "trigger": "Auto-restarts broken peer RPC, audits NIC/power & re-syncs inventory",
                    "status": "ACTIVE"
                },
                {
                    "id": "Storage & Node Onboarding",
                    "trigger_kind": "EVENT + 60s",
                    "cadence": "Continuous",
                    "trigger": format!("Auto-onboards new nodes & prunes stale shards below {:.0} GB", self.thresholds.disk_low_gb),
                    "status": "ACTIVE"
                },
                {
                    "id": "Fleet Monitor LLM",
                    "trigger_kind": "ON UNRESOLVED FAULT",
                    "cadence": "Event-driven on mesh pool",
                    "trigger": format!("Fast non-thinking diagnostics via {} (strictly safety-gated)", self.thresholds.mesh_advisor_model),
                    "status": if self.thresholds.mesh_advisor_enabled { "ACTIVE" } else { "PAUSED" }
                }
            ],
            "thresholds": self.thresholds,
            "advisor": self.advisor,
            "advisor_by_node": self.advisor_by_node,
            "hub_yield_active": self.hub_yield_active,
            "hub_external_training": self.hub_external_training,
            "open_notification_count": open_notifs,
            "notifications": self.notifications.iter().rev().take(25).collect::<Vec<_>>(),
            "recent_goal_chains": self.recent_goal_chains.iter().rev().take(15).collect::<Vec<_>>(),
            "total_patrol_cycles": self.total_patrol_cycles,
            "completed_patrol_cycles": self.completed_patrol_cycles,
            "total_autonomous_heals": self.total_autonomous_heals,
            "total_counterfactual_blocks": self.total_counterfactual_blocks,
            "episodic_memory_count": self.episodes.len(),
            "endpoint_beliefs": self.beliefs.values().collect::<Vec<_>>(),
            "dropped_out_peers": self.known_peers.values().filter(|k| k.dropped_out && !k.archived).collect::<Vec<_>>(),
            "exhausted_actions_by_node": self.exhausted_actions_by_node,
            "action_fail_counts_by_node": self.action_fail_counts_by_node,
            "failed_heals_by_node": self.failed_heals_by_node,
            "inband_fail_counts_by_node": self.inband_fail_counts_by_node,
            "pending_verifications": self.pending_verifications,
            "flapping_quarantine_until": self.flapping_quarantine_until,
            "thermal_cooldown_latches": self.thermal_cooldown_latches,
            "correlated_fleet_fault": self.correlated_fleet_fault,
            "recent_episodes": self.episodes.iter().rev().take(20).collect::<Vec<_>>(),
        })
    }

    /// Updates live Fixer LLM execution phase so Studio's radar HUD renders exactly what the LLM
    /// is diagnosing, executing, or verifying in real time.
    pub fn set_advisor_live_activity(
        &mut self,
        target_node: Option<&str>,
        phase: &str,
        step_label: &str,
        step_index: u8,
        step_total: u8,
        now_s: u64,
    ) {
        self.advisor.active_now = true;
        self.advisor.active_target_node = target_node.map(|s| s.to_string());
        self.advisor.active_phase = Some(phase.to_string());
        self.advisor.active_step_label = Some(step_label.to_string());
        self.advisor.active_step_index = step_index;
        self.advisor.active_step_total = step_total;
        self.advisor.active_since_epoch_s = Some(now_s);
    }

    /// Clears the live Fixer LLM radar activity banner once a diagnosis/fix cycle finishes.
    pub fn clear_advisor_live_activity(&mut self) {
        self.advisor.active_now = false;
        self.advisor.active_target_node = None;
        self.advisor.active_phase = None;
        self.advisor.active_step_label = None;
        self.advisor.active_step_index = 0;
        self.advisor.active_step_total = 0;
        self.advisor.active_since_epoch_s = None;
    }
}
