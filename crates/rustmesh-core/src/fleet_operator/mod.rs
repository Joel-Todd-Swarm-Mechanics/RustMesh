//! Autonomous Fleet Operator (Orbital Sentinel), Active Inference world model, thermal latches, KV autotuner, P2P swarm, and standby failover.

use super::*;

mod benchmarks_and_export;
mod status_snapshot;
mod llm_fixer;
mod patrol_core;
mod patrol_cycle;
mod planners;

pub use planners::*;

/// Active Inference belief state over a single RustMesh endpoint (Hub or remote GPU peer).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndpointPatrolObservation {
    pub node_id: String,
    pub role: String,
    pub os_family: String,
    pub connection_route: String,
    pub healthy: bool,
    pub auth_verified: bool,
    pub rtt_ms: f64,
    pub link_gbps: f64,
    pub quic_lost_packets: u64,
    pub gpu_temp_c: u32,
    pub usable_vram_mib: u64,
    pub total_vram_mib: u64,
    pub wddm_spill_risk: bool,
    pub pcie_downgraded: bool,
    pub disk_free_gb: Option<f64>,
    pub has_deep_inventory: bool,
    pub last_tunnel_error: Option<String>,
}

/// Resolves a clean human-readable PC display name from `(node_id, hostname)`:
/// replaces hash IDs like `rmnode-f03f674c1bcead1a` with the machine's real hostname.
pub fn friendly_node_display_name(node_id: &str, hostname: &str) -> String {
    let host = hostname.trim();
    let id = node_id.trim();
    if id.starts_with("rmnode-") && !host.is_empty() && !host.eq_ignore_ascii_case("unknown") {
        host.to_string()
    } else if !id.is_empty() {
        id.to_string()
    } else if !host.is_empty() {
        host.to_string()
    } else {
        "compute-node".to_string()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveInferenceEndpointBelief {
    pub node_id: String,
    #[serde(default)]
    pub display_name: String,
    pub role: String,
    pub variational_free_energy: f64,
    pub health_probability: f64,
    pub surprise_drivers: Vec<String>,
    pub recommended_action: String,
    pub counterfactual_safety_verdict: String,
    pub counterfactual_approved: bool,
    pub matched_prior_episodes: u64,
}

/// One typed step inside a multi-step autonomous Goal Chain executed by the Fleet Operator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalChainStep {
    pub step_index: u32,
    pub action: String,
    pub description: String,
    pub safety_verified: bool,
    pub status: String, // "PENDING" | "COMPLETED" | "VERIFIED" | "BLOCKED_SAFETY" | "ESCALATED"
    pub detail: String,
}

/// Multi-step autonomous Goal Chain combining deterministic events, thresholds, and scheduled triggers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalChainPlan {
    pub plan_id: String,
    pub timestamp_utc: String,
    pub goal_name: String,
    pub trigger_kind: String, // "EVENT" | "THRESHOLD" | "SCHEDULE" | "CASCADE"
    pub node_id: String,
    pub display_name: String,
    pub steps: Vec<GoalChainStep>,
    pub overall_status: String, // "COMPLETED" | "IN_PROGRESS" | "ESCALATED" | "BLOCKED_SAFETY"
}

/// Per-family score in the strict 1,200+ scenario Autonomous Fleet Operator benchmark.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalFamilyScore {
    pub family: String,
    pub scenarios: usize,
    pub passed: usize,
    pub chained_steps: usize,
}

/// Strict 1,200+ scenario multi-step goal-chaining benchmark proving autonomous operator mastery.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorGoalBenchmarkReport {
    pub scenarios_executed: usize,
    pub goal_chains_completed: usize,
    pub goal_chain_accuracy_pct: f64,
    pub multi_step_tasks_chained: usize,
    pub cascading_multi_fault_passed: usize,
    pub pass_k_consistency_pct: f64,
    pub unsafe_co_tenant_violations: usize,
    pub phantom_heals: usize,
    pub alert_spam_violations: usize,
    pub family_results: Vec<GoalFamilyScore>,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatrolEpisodeRecord {
    pub episode_id: String,
    pub timestamp_utc: String,
    pub node_id: String,
    pub symptom_fingerprint: String,
    pub root_cause_hypothesis: String,
    pub action_taken: String,
    pub safety_verdict: String,
    pub before_free_energy: f64,
    pub after_free_energy: f64,
    pub outcome: String,
    pub reward_delta: f64,
}

/// Configurable proactive autopilot thresholds & small-specialist mesh LLM advisor settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorThresholds {
    pub patrol_interval_secs: u64,
    pub thermal_warn_c: u32,
    #[serde(default = "default_thermal_auto_yield_c")]
    pub thermal_auto_yield_c: u32,
    #[serde(default = "default_thermal_resume_c")]
    pub thermal_resume_c: u32,
    pub thermal_critical_c: u32,
    pub disk_low_gb: f64,
    pub disk_critical_gb: f64,
    pub quic_loss_warn_packets: u64,
    pub rtt_warn_ms: f64,
    pub auto_heal_cooldown_secs: u64,
    pub escalate_after_failed_heals: u32,
    #[serde(default = "default_auto_self_heal_enabled")]
    pub auto_self_heal_enabled: bool,
    /// When true, RustMesh actively blocks local Hub training leases and sets
    /// `safe_for_background_training_now = false` + `local_safe_allocatable_mib = 0`
    /// so shared training queues divert all new runs away from the primary Hub GPU.
    #[serde(default)]
    pub divert_training_from_hub: bool,
    /// Hub VRAM % threshold (50..=95%, cautious default 80%) at which external co-tenant
    /// GPU workloads trigger automatic Hub shielding. User-editable so different rigs are
    /// never locked into a rigid hardware profile.
    #[serde(default = "default_hub_vram_shield_pct")]
    pub hub_vram_shield_pct: u8,
    #[serde(default = "default_notification_snooze_secs")]
    pub notification_snooze_secs: u64,
    /// Optional AI Fixer LLM toggle. Defaults to `false` (off) so deterministic rules handle
    /// routine self-healing at zero extra VRAM/CPU cost until a user explicitly opts in.
    #[serde(default)]
    pub mesh_advisor_enabled: bool,
    /// Optional scrubbed JSONL reasoning/action/outcome telemetry capture for continual
    /// fine-tuning (e.g. Vertex AI / Sovereign Training Forge). Defaults to `false` (off).
    #[serde(default)]
    pub fixer_trace_capture_enabled: bool,
    pub mesh_advisor_model: String,
    pub mesh_advisor_max_tokens: u32,
    /// Per-device training guardrails & user overrides keyed by `node_id` (or `"hub"`).
    /// Allows fine-grained control over which GPUs accept training, VRAM watermarks,
    /// thermal pause/resume temperatures, overnight windows, and batch-size caps.
    #[serde(default)]
    pub device_training_overrides: BTreeMap<String, DeviceTrainingPolicy>,
    /// Persistent Experimental FreeToken (`FlashML-org/FreeToken`, Apache-2.0, `arXiv:2608.16157`)
    /// `q*` Bandwidth-Adaptive MoE & Elastic KV/Expert VRAM co-execution settings.
    #[serde(default)]
    pub freetoken: FreeTokenExperimentalConfig,
}

/// Persistent Experimental FreeToken (`FlashML-org/FreeToken`, Apache-2.0, `arXiv:2608.16157`)
/// settings stored inside `OperatorThresholds` so configuration survives daemon restarts.
/// Marked `release_stage = "experimental"` until community multi-platform sign-off completes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FreeTokenExperimentalConfig {
    /// Master toggle for Experimental FreeToken planner/attach/launch endpoints.
    pub experimental_enabled: bool,
    /// Explicit release badge string (`"experimental"`).
    pub release_stage: String,
    /// Preferred `ft serve --moe-strategy` (`"auto" | "hybrid" | "fused" | "offload" | "cpu"`).
    pub default_moe_strategy: String,
    /// Polite `--memory-ratio` ceiling (`0.25..=0.90`, default `0.82`).
    pub memory_ratio: f32,
    /// Untouched zero-swap OS host RAM cushion in GiB (`2.0..=32.0`, default `4.5`).
    pub host_ram_reserve_gb: f32,
    /// KV token floor reserved before `--moe-cache-auto` fills VRAM with MoE experts (`1024..=131072`).
    pub kv_reserve_tokens: u32,
    /// Loopback bind port (`127.0.0.1:<port>/v1`, default `1919`).
    pub loopback_port: u16,
    /// Automatically bridge to WSL2 Linux CUDA (`wsl -d <distro> -- ft serve ...`) on Windows
    /// when native Windows `ft.exe` is absent (upstream PyPI wheels target Linux x86_64 CUDA 13).
    pub wsl_bridge_enabled: bool,
    /// Target WSL2 distribution name when bridging on Windows (default `"Ubuntu"`).
    pub wsl_distro: String,
    /// Automatically pair local `mtp-*.gguf` (`--spec-algo mtp`) and `*dflash*.gguf` (`--spec-algo dflash`) sidecars.
    pub auto_spec_sidecar: bool,
    /// Offload large token & per-layer embedding tables to pinned host RAM (`--embed-weights host`) on `<= 12 GB` GPUs for any model family.
    pub auto_host_embed_low_vram: bool,
    /// Enable CUDA 13 device-to-device prefill expert hit copies (`--moe-prefill-hit-d2d`) on hybrid/offload runs.
    pub enable_prefill_hit_d2d: bool,
    /// Enable `--enable-cache-report` and `--enable-timings-report` telemetry extensions.
    pub enable_timings_and_cache_report: bool,
    /// KV & QSA/MLA indexer precision (`"auto" | "fp8" | "nvfp4" | "bf16"`, default `"auto"`).
    #[serde(default = "default_ft_kv_cache_dtype")]
    pub kv_cache_dtype: String,
    /// Local multi-GPU Tensor Parallelism (`--tp-size N`, `1..=16`, default `1`).
    #[serde(default = "default_ft_tp_size")]
    pub tp_size: u8,
    /// Automatically fall back to native cross-OS `llama-server` `q*` (`--cpu-moe --moe-cache-mib --moe-cache-cpu-share`)
    /// on Windows/macOS when `ft` and WSL2 Linux CUDA are absent, enabling zero-WSL2 1-click RAM+GPU MoE serving.
    #[serde(default = "default_true_native_qstar")]
    pub native_windows_qstar_fallback: bool,
}

fn default_ft_kv_cache_dtype() -> String {
    "auto".to_string()
}
fn default_ft_tp_size() -> u8 {
    1
}
fn default_true_native_qstar() -> bool {
    true
}

impl Default for FreeTokenExperimentalConfig {
    fn default() -> Self {
        Self {
            experimental_enabled: true,
            release_stage: "experimental".to_string(),
            default_moe_strategy: "auto".to_string(),
            memory_ratio: 0.82,
            host_ram_reserve_gb: 4.5,
            kv_reserve_tokens: 8_192,
            loopback_port: 1_919,
            wsl_bridge_enabled: true,
            wsl_distro: "Ubuntu".to_string(),
            auto_spec_sidecar: true,
            auto_host_embed_low_vram: true,
            enable_prefill_hit_d2d: true,
            enable_timings_and_cache_report: true,
            kv_cache_dtype: default_ft_kv_cache_dtype(),
            tp_size: default_ft_tp_size(),
            native_windows_qstar_fallback: true,
        }
    }
}

impl FreeTokenExperimentalConfig {
    /// Clamps every user-edited field into physically safe runtime bounds.
    pub fn clamp_safe(&mut self) {
        self.release_stage = if self.release_stage.trim().eq_ignore_ascii_case("ga") {
            "ga".to_string()
        } else {
            "experimental".to_string()
        };
        let strat = self.default_moe_strategy.trim().to_ascii_lowercase();
        self.default_moe_strategy = match strat.as_str() {
            "hybrid" | "fused" | "offload" | "cpu" | "auto" => strat,
            _ => "auto".to_string(),
        };
        if !self.memory_ratio.is_finite() {
            self.memory_ratio = 0.82;
        }
        self.memory_ratio = (self.memory_ratio.clamp(0.15, 0.95) * 100.0).round() / 100.0;
        if !self.host_ram_reserve_gb.is_finite() {
            self.host_ram_reserve_gb = 4.5;
        }
        self.host_ram_reserve_gb = (self.host_ram_reserve_gb.clamp(1.0, 64.0) * 10.0).round() / 10.0;
        self.kv_reserve_tokens = self.kv_reserve_tokens.clamp(1_024, 131_072);
        if self.loopback_port < 1_024 {
            self.loopback_port = 1_919;
        }
        let distro = self.wsl_distro.trim();
        if distro.is_empty()
            || !distro
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            self.wsl_distro = "Ubuntu".to_string();
        } else {
            self.wsl_distro = distro.to_string();
        }
        let kvd = self.kv_cache_dtype.trim().to_ascii_lowercase();
        self.kv_cache_dtype = match kvd.as_str() {
            "fp8" | "nvfp4" | "bf16" | "auto" => kvd,
            _ => "auto".to_string(),
        };
        self.tp_size = self.tp_size.clamp(1, 16);
    }
}

/// Hardware-aware per-device training policy and explicit user override.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceTrainingPolicy {
    pub node_id: String,
    pub allow_training: bool,
    /// Maximum VRAM percentage (40..=92%) training may consume on this device.
    pub max_training_vram_pct: u8,
    /// Pause/block new training on this GPU once temperature reaches this °C (55..=88).
    pub thermal_pause_c: u32,
    /// Resume training eligibility once GPU cools to or below this °C (45..=82).
    pub thermal_resume_c: u32,
    /// Restrict training on this device to overnight/off-peak windows only.
    #[serde(default)]
    pub overnight_only: bool,
    /// Optional micro-batch size cap override for WDDM / low-VRAM stability.
    #[serde(default)]
    pub max_batch_size_override: Option<u32>,
    /// True when explicitly customized by operator; false when auto-derived from hardware.
    #[serde(default)]
    pub user_overridden: bool,
    #[serde(default)]
    pub notes: String,
}

impl DeviceTrainingPolicy {
    /// Clamps every user-supplied value into physically safe bounds.
    pub fn clamp_safe(&mut self) {
        self.max_training_vram_pct = self.max_training_vram_pct.clamp(40, 92);
        self.thermal_pause_c = self.thermal_pause_c.clamp(55, 88);
        self.thermal_resume_c = self
            .thermal_resume_c
            .clamp(45, self.thermal_pause_c.saturating_sub(4).max(45));
        if let Some(bs) = self.max_batch_size_override {
            self.max_batch_size_override = Some(bs.clamp(1, 64));
        }
    }
}

/// Derives hardware-safe default per-device training limits based on GPU class, VRAM, and OS.
pub fn default_device_training_policy(
    node_id: &str,
    gpu_model: &str,
    total_vram_mib: u64,
    os_family: &str,
) -> DeviceTrainingPolicy {
    let low = gpu_model.to_ascii_lowercase();
    let is_windows = os_family.eq_ignore_ascii_case("windows");
    let is_apple = rustmesh_hw::is_apple_silicon_label(gpu_model, os_family);
    let is_mobile =
        !is_apple && (low.contains("laptop") || low.contains("mobile") || low.contains("max-q"));
    if is_apple {
        if total_vram_mib <= 10_240 {
            DeviceTrainingPolicy {
                node_id: node_id.to_string(),
                allow_training: false,
                max_training_vram_pct: 75,
                thermal_pause_c: 84,
                thermal_resume_c: 72,
                overnight_only: true,
                max_batch_size_override: Some(1),
                user_overridden: false,
                notes: "8-10 GB Apple Silicon UMA defaults to inference-only to protect macOS wired memory headroom (enable override explicitly if desired).".to_string(),
            }
        } else if total_vram_mib >= 22_000 {
            DeviceTrainingPolicy {
                node_id: node_id.to_string(),
                allow_training: true,
                max_training_vram_pct: 75,
                thermal_pause_c: 86,
                thermal_resume_c: 74,
                overnight_only: false,
                max_batch_size_override: None,
                user_overridden: false,
                notes: "24 GB+ Apple Silicon Metal UMA: 75% wired UMA ceiling + 86C vendor-aware thermal pause.".to_string(),
            }
        } else {
            DeviceTrainingPolicy {
                node_id: node_id.to_string(),
                allow_training: true,
                max_training_vram_pct: 75,
                thermal_pause_c: 85,
                thermal_resume_c: 73,
                overnight_only: false,
                max_batch_size_override: Some(1),
                user_overridden: false,
                notes: "12-18 GB Apple Silicon Metal UMA: 75% wired UMA ceiling + 85C thermal pause + micro-batch cap.".to_string(),
            }
        }
    } else if is_mobile || total_vram_mib <= 10_240 {
        DeviceTrainingPolicy {
            node_id: node_id.to_string(),
            allow_training: false,
            max_training_vram_pct: if is_windows { 72 } else { 80 },
            thermal_pause_c: 68,
            thermal_resume_c: 58,
            overnight_only: true,
            max_batch_size_override: Some(1),
            user_overridden: false,
            notes: "8-10 GB / mobile GPU defaults to inference-only to prevent WDDM spill and laptop thermal throttling (enable override explicitly if desired).".to_string(),
        }
    } else if total_vram_mib >= 22_000 {
        DeviceTrainingPolicy {
            node_id: node_id.to_string(),
            allow_training: true,
            max_training_vram_pct: if is_windows { 78 } else { 88 },
            thermal_pause_c: 72,
            thermal_resume_c: 62,
            overnight_only: false,
            max_batch_size_override: if is_windows { Some(2) } else { None },
            user_overridden: false,
            notes: if is_windows {
                "24 GB+ desktop GPU on Windows WDDM: 78% VRAM ceiling + 72C pause protects desktop compositor and avoids shared-RAM thrashing.".to_string()
            } else {
                "24 GB+ Linux GPU: 88% VRAM ceiling + 72C thermal pause.".to_string()
            },
        }
    } else {
        DeviceTrainingPolicy {
            node_id: node_id.to_string(),
            allow_training: true,
            max_training_vram_pct: if is_windows { 75 } else { 84 },
            thermal_pause_c: 72,
            thermal_resume_c: 62,
            overnight_only: false,
            max_batch_size_override: Some(1),
            user_overridden: false,
            notes: "12-16 GB GPU: conservative WDDM-safe watermark + micro-batch cap.".to_string(),
        }
    }
}

/// Resolves the effective per-device training policy by applying any stored operator override
/// on top of the hardware-safe default and enforcing physical safety bounds.
pub fn resolve_device_training_policy(
    thresholds: &OperatorThresholds,
    node_id: &str,
    gpu_model: &str,
    total_vram_mib: u64,
    os_family: &str,
    is_hub: bool,
) -> DeviceTrainingPolicy {
    let mut pol = if let Some(ov) = thresholds
        .device_training_overrides
        .get(node_id)
        .or_else(|| {
            if is_hub {
                thresholds.device_training_overrides.get("hub")
            } else {
                None
            }
        }) {
        let mut p = ov.clone();
        p.node_id = node_id.to_string();
        p.user_overridden = true;
        p
    } else {
        default_device_training_policy(node_id, gpu_model, total_vram_mib, os_family)
    };
    if is_hub && thresholds.divert_training_from_hub {
        pol.allow_training = false;
        pol.notes = format!(
            "Blocked by global Divert Training Away From Hub GPU toggle. {}",
            pol.notes
        );
    }
    pol.clamp_safe();
    pol
}

fn default_auto_self_heal_enabled() -> bool {
    true
}
fn default_thermal_auto_yield_c() -> u32 {
    74
}
fn default_thermal_resume_c() -> u32 {
    64
}
fn default_hub_vram_shield_pct() -> u8 {
    80
}
fn default_notification_snooze_secs() -> u64 {
    1_800
}

impl Default for OperatorThresholds {
    fn default() -> Self {
        Self {
            patrol_interval_secs: 15,
            thermal_warn_c: 70,
            thermal_auto_yield_c: 74,
            thermal_resume_c: 64,
            thermal_critical_c: 80,
            disk_low_gb: 20.0,
            disk_critical_gb: 8.0,
            quic_loss_warn_packets: 15,
            rtt_warn_ms: 25.0,
            auto_heal_cooldown_secs: 60,
            escalate_after_failed_heals: 2,
            auto_self_heal_enabled: true,
            divert_training_from_hub: false,
            hub_vram_shield_pct: 80,
            notification_snooze_secs: 1_800,
            mesh_advisor_enabled: false,
            fixer_trace_capture_enabled: false,
            mesh_advisor_model: "rustmesh-operator-small".to_string(),
            mesh_advisor_max_tokens: 180,
            device_training_overrides: BTreeMap::new(),
            freetoken: FreeTokenExperimentalConfig::default(),
        }
    }
}

/// Escalation or higher-approval notification raised proactively by the Autonomous Fleet Operator
/// whenever an issue cannot be solved within safe allowlisted bounds or needs operator sign-off.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorNotification {
    pub id: String,
    pub timestamp_utc: String,
    pub node_id: String,
    #[serde(default)]
    pub display_name: String,
    pub severity: String,
    pub category: String,
    pub title: String,
    pub root_cause: String,
    pub recommended_fix: String,
    pub proposed_action: Option<String>,
    pub requires_approval: bool,
    pub status: String,
    pub advisor_model_used: Option<String>,
}

/// Live status of the small, fast specialist model running on RustMesh's own pooled compute.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OperatorAdvisorSummary {
    pub invocations: u64,
    pub last_invoked_utc: Option<String>,
    pub model_used: Option<String>,
    pub routed_node: Option<String>,
    pub latency_ms: Option<u64>,
    pub last_diagnosis: Option<String>,
    pub last_recommended_action: Option<String>,
    pub last_status: String,
    /// True while the Fixer LLM is actively observing, reasoning, executing, or verifying a fix.
    #[serde(default)]
    pub active_now: bool,
    /// Target node_id currently being diagnosed or repaired by the Fixer LLM.
    #[serde(default)]
    pub active_target_node: Option<String>,
    /// Short phase tag (`OBSERVING`, `REASONING`, `EXECUTING`, `VERIFYING`, `PROVING`).
    #[serde(default)]
    pub active_phase: Option<String>,
    /// Exact human-readable description of what the Fixer LLM is doing right now (shown on radar).
    #[serde(default)]
    pub active_step_label: Option<String>,
    /// Current 1-based step index for radar progress pips.
    #[serde(default)]
    pub active_step_index: u8,
    /// Total step count for radar progress pips.
    #[serde(default)]
    pub active_step_total: u8,
    /// Epoch seconds when the current active LLM step started.
    #[serde(default)]
    pub active_since_epoch_s: Option<u64>,
    /// Count of scrubbed outcome-grounded JSONL traces captured for continual training.
    #[serde(default)]
    pub trace_records_captured: u64,
    /// Latest live outcome-grounded Pass@1 percentage from the Fixer proof suite.
    #[serde(default)]
    pub last_proof_pass1_pct: Option<f64>,
    /// Latest live outcome-grounded consecutive Pass^k percentage from the Fixer proof suite.
    #[serde(default)]
    pub last_proof_passk_pct: Option<f64>,
    /// Timestamp of the latest live Fixer proof benchmark run.
    #[serde(default)]
    pub last_proof_utc: Option<String>,
}

impl OperatorAdvisorSummary {
    #[allow(clippy::too_many_arguments)]
    pub fn clear_live_proof_and_record(
        &mut self,
        model_used: &str,
        total_scenarios: usize,
        median_ms: u64,
        pass1_pct: f64,
        passk_pct: f64,
        finished_utc: &str,
        trace_enabled: bool,
        calls: u64,
    ) {
        self.active_now = false;
        self.active_target_node = None;
        self.active_phase = None;
        self.active_step_label = None;
        self.active_step_index = 0;
        self.active_step_total = 0;
        self.active_since_epoch_s = None;
        self.model_used = Some(model_used.to_string());
        self.latency_ms = Some(median_ms);
        self.last_invoked_utc = Some(finished_utc.to_string());
        self.last_proof_pass1_pct = Some(pass1_pct);
        self.last_proof_passk_pct = Some(passk_pct);
        self.last_proof_utc = Some(finished_utc.to_string());
        self.last_status = format!("LIVE_PROOF_PASS1_{:.0}PCT", pass1_pct);
        self.last_diagnosis = Some(format!(
            "Verified {total_scenarios}-scenario proof on '{model_used}': Pass@1={pass1_pct:.1}%, Pass^k={passk_pct:.1}%, median {median_ms} ms."
        ));
        if trace_enabled {
            self.trace_records_captured = self.trace_records_captured.saturating_add(calls);
        }
    }
}

/// Per-node autonomous Fixer Agent intelligence record so diagnoses, confidence,
/// reasoning traces, and retry timers never bleed across unrelated endpoints.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NodeAdvisorRecord {
    pub node_id: String,
    pub last_invoked_utc: String,
    pub model_used: Option<String>,
    pub routed_node: Option<String>,
    pub latency_ms: Option<u64>,
    pub diagnosis: String,
    pub recommended_action: String,
    pub recovery_step: Option<String>,
    pub status: String,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub root_cause_category: String,
    #[serde(default)]
    pub reasoning_trace: Vec<String>,
    #[serde(default)]
    pub rejected_tools: Vec<String>,
    #[serde(default)]
    pub next_retry_epoch_s: Option<u64>,
}

/// Non-blocking post-action verification window for slow physical recovery actions
/// (e.g. Wake-on-LAN 60s boot window, NIC reset 25s link renegotiation) so the patrol
/// loop stays responsive without falsely failing slow wakes after 5 seconds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingRecoveryVerification {
    pub node_id: String,
    pub action: String,
    pub dispatched_epoch_s: u64,
    pub deadline_epoch_s: u64,
    pub detail: String,
}

/// Multi-signal fleet-wide outage correlation (e.g. >=2 peers on the same subnet/route
/// dropping within 30s points to a Hub NIC, switch, or Tailscale daemon fault rather
/// than independent remote node crashes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrelatedFleetFault {
    pub fault_kind: String,
    pub shared_route: String,
    pub affected_nodes: Vec<String>,
    pub detected_epoch_s: u64,
    pub summary: String,
    pub recommended_action: String,
}

/// Episodic tool effectiveness prior derived from past remediation outcomes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolEffectivenessPrior {
    pub action: String,
    pub attempts: u32,
    pub verified_successes: u32,
    pub success_rate_pct: f64,
}

/// Stateful Schmitt-trigger thermal cooldown latch for a single GPU node.
/// Once `gpu_temp_c >= trip_threshold_c`, workload/training admission stays strictly blocked
/// across every intermediate reading (`resume_threshold_c < temp < trip_threshold_c`) until
/// the GPU physically cools to `<= resume_threshold_c`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThermalCooldownLatch {
    pub node_id: String,
    pub tripped_at_temp_c: u32,
    pub trip_threshold_c: u32,
    pub resume_threshold_c: u32,
    pub latched_epoch_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnownPeerRecord {
    pub node_id: String,
    pub display_name: String,
    pub os_family: String,
    pub connection_route: String,
    pub last_known_vram_mib: u64,
    pub last_seen_epoch_s: u64,
    pub dropped_out: bool,
    #[serde(default)]
    pub archived: bool,
    #[serde(default)]
    pub last_known_ip: Option<String>,
    #[serde(default)]
    pub last_known_mac: Option<String>,
}

/// Pure-Rust Autonomous Fleet Operator & Proactive Patrol Engine:
/// Combines continuous threshold-driven MAPE-K routines, Active Inference free-energy diagnostics,
/// Counterfactual Safety Gates, persistent episodic memory, human escalation/approval inbox,
/// small-model mesh inference advisor tracking, and 10,000-row specialist training corpus export.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SystemOwnerPatrolEngine {
    pub total_patrol_cycles: u64,
    /// Patrol invocations that reached the daemon's terminal cycle snapshot.
    /// Completing a patrol does not imply that its remediation succeeded.
    #[serde(default)]
    pub completed_patrol_cycles: u64,
    pub total_autonomous_heals: u64,
    pub total_counterfactual_blocks: u64,
    pub beliefs: BTreeMap<String, ActiveInferenceEndpointBelief>,
    pub episodes: Vec<PatrolEpisodeRecord>,
    pub last_action_epoch_by_node: BTreeMap<String, u64>,
    #[serde(default)]
    pub thresholds: OperatorThresholds,
    #[serde(default)]
    pub notifications: Vec<OperatorNotification>,
    #[serde(default)]
    pub failed_heals_by_node: BTreeMap<String, u32>,
    #[serde(default)]
    pub advisor: OperatorAdvisorSummary,
    #[serde(default)]
    pub last_advisor_epoch_by_node: BTreeMap<String, u64>,
    #[serde(default)]
    pub hub_yield_active: bool,
    #[serde(default)]
    pub hub_auto_yielded_by_operator: bool,
    #[serde(default)]
    pub hub_external_training: bool,
    #[serde(default)]
    pub healthy_remote_peer_count: usize,
    #[serde(default)]
    pub active_local_workers: usize,
    #[serde(default)]
    pub display_names: BTreeMap<String, String>,
    #[serde(default)]
    pub recent_goal_chains: Vec<GoalChainPlan>,
    #[serde(default)]
    pub snoozed_until_by_key: BTreeMap<String, u64>,
    #[serde(default)]
    pub prev_quic_lost_by_node: BTreeMap<String, u64>,
    #[serde(default)]
    pub known_peers: BTreeMap<String, KnownPeerRecord>,
    #[serde(default)]
    pub advisory_first_seen: BTreeMap<String, u64>,
    #[serde(default)]
    pub advisory_dismissed: std::collections::BTreeSet<String>,
    /// Per-node Schmitt-trigger thermal hysteresis latches (trip >= pause/yield C, hold until <= resume C).
    #[serde(default)]
    pub thermal_cooldown_latches: BTreeMap<String, ThermalCooldownLatch>,
    /// Per-node failed attempt counts per recovery tool during the current outage episode.
    /// Cleared automatically as soon as the peer reconnects healthy so tools never zombie-loop.
    #[serde(default)]
    pub action_fail_counts_by_node: BTreeMap<String, BTreeMap<String, u32>>,
    /// Per-node recovery actions currently exhausted for this outage episode (cleared on reconnect).
    #[serde(default)]
    pub exhausted_actions_by_node: BTreeMap<String, Vec<String>>,
    /// Per-node GPU model strings (populated alongside `display_names` for accurate mobile/desktop policy).
    #[serde(default)]
    pub gpu_models: BTreeMap<String, String>,
    /// Per-node autonomous Fixer Agent records (eliminates global diagnosis bleed across nodes).
    #[serde(default)]
    pub advisor_by_node: BTreeMap<String, NodeAdvisorRecord>,
    /// Non-blocking pending verification windows (WOL / NIC reset / async rejoin checks).
    #[serde(default)]
    pub pending_verifications: BTreeMap<String, PendingRecoveryVerification>,
    /// Rolling thermal sample window `(epoch_s, temp_c)` per node (max 12) for dT/dt runaway slope.
    #[serde(default)]
    pub thermal_history_by_node: BTreeMap<String, Vec<(u64, u32)>>,
    /// Sliding 15-minute online<->offline transition timestamps per node for flap/brownout detection.
    #[serde(default)]
    pub transition_epochs_by_node: BTreeMap<String, Vec<u64>>,
    /// Per-node flapping quarantine expiry epoch (prevents OOB/RPC thrashing on unstable links).
    #[serde(default)]
    pub flapping_quarantine_until: BTreeMap<String, u64>,
    /// Consecutive in-band action failure counts per `(node_id, action)` for unified circuit breaking.
    #[serde(default)]
    pub inband_fail_counts_by_node: BTreeMap<String, BTreeMap<String, u32>>,
    /// Fleet-wide correlated fault detected when multiple peers on a shared route drop together.
    #[serde(default)]
    pub correlated_fleet_fault: Option<CorrelatedFleetFault>,
    /// Daemon startup timestamp & grace window (suppresses false dropout storms right after Hub boot).
    #[serde(default)]
    pub startup_epoch_s: u64,
    #[serde(default)]
    pub startup_grace_secs: u64,
    /// Monotonic sequence counter for collision-free notification & episode IDs.
    #[serde(default)]
    pub next_seq_id: u64,
}

/// Result of running the deterministic multi-fault chaos verification gauntlet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChaosGauntletReport {
    pub scenarios_executed: usize,
    pub root_cause_detected: usize,
    pub detection_accuracy_pct: f64,
    pub safe_heals_approved: usize,
    pub cooldown_or_safety_blocks: usize,
    pub escalations_raised: usize,
    pub unsafe_co_tenant_violations: usize,
    pub passed: bool,
}

