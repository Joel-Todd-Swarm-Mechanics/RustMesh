//! Autonomous Fleet Diagnostics card & Structured 4-Stage Causal Repair Timeline.

use std::collections::{BTreeSet, HashSet};
use egui::{Color32, CornerRadius, Frame, Margin, Pos2, RichText, Stroke, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::theme::{
    badge, glass_card, section_title, SentinelNodeVisual, ACCENT_CYAN,
    ACCENT_VIOLET, BG_HOVER, BG_INSET, BG_SURFACE, BORDER_STRONG, BORDER_SUBTLE, BRAND_COPPER,
    STATE_ERR, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::RustMeshStudioApp;
use super::format_local_hhmm;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RepairCardCategory {
    AutoHealed,
    ActiveOrApproval,
    Warning,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StageVisualState {
    Done,
    Active,
    Pending,
    Warn,
    Failed,
}

impl StageVisualState {
    fn color(self) -> Color32 {
        match self {
            Self::Done => STATE_OK,
            Self::Active => BRAND_COPPER,
            Self::Pending => TEXT_DIM,
            Self::Warn => STATE_WARN,
            Self::Failed => STATE_ERR,
        }
    }
}

struct CausalRepairCard {
    id: String,
    category: RepairCardCategory,
    epoch_secs: i64,
    day_bucket: String,
    timestamp_hhmm: String,
    relative_age: String,
    node_label: String,
    headline: String,
    summary_line: String,
    outcome_badge: String,
    outcome_color: Color32,
    stages: [(StageVisualState, String); 4],
    raw_trace: Option<String>,
}

fn parse_timeline_time(ts_raw: &str) -> (i64, String, String, String) {
    let trimmed = ts_raw.trim();
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(trimmed) {
        let local_dt = dt.with_timezone(&chrono::Local);
        let now_local = chrono::Local::now();
        let epoch = dt.timestamp();
        let hhmm = local_dt.format("%H:%M").to_string();
        let today = now_local.date_naive();
        let ev_date = local_dt.date_naive();
        let day_diff = (today - ev_date).num_days();
        let day_bucket = if day_diff <= 0 {
            "Today".to_string()
        } else if day_diff == 1 {
            "Yesterday".to_string()
        } else {
            local_dt.format("%a %d %b").to_string()
        };
        let delta_s = (now_local.timestamp() - epoch).max(0);
        let rel = if delta_s < 45 {
            "Just now".to_string()
        } else if delta_s < 3_600 {
            format!("{}m ago", delta_s / 60)
        } else if delta_s < 86_400 {
            format!("{}h ago", delta_s / 3_600)
        } else {
            format!("{}d ago", delta_s / 86_400)
        };
        return (epoch, day_bucket, hhmm, rel);
    }
    let hhmm = format_local_hhmm(trimmed);
    (0, "Earlier".to_string(), hhmm, String::new())
}

fn sentence_case_token(raw: &str) -> String {
    let cleaned = raw.trim().replace('_', " ");
    let mut chars = cleaned.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

pub(crate) fn humanize_root_cause(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "Telemetry anomaly detected".to_string();
    }
    let (base, suffix) = match trimmed.split_once(" · ") {
        Some((b, s)) => (b.trim(), Some(s.trim())),
        None => (trimmed, None),
    };
    let nice = match base.to_ascii_lowercase().as_str() {
        "endpoint_dropout" | "peer_dropout" | "node_offline" => "Peer heartbeat lost".to_string(),
        "degraded_telemetry" | "tunnel_degraded" => "Elevated tunnel latency or packet loss".to_string(),
        "rpc_tunnel_fault" | "rpc_unavailable" => "Loopback RPC tunnel unresponsive".to_string(),
        "thermal_throttle" | "thermal_high" | "overheat" => "GPU thermal threshold crossed".to_string(),
        "disk_pressure" | "low_disk" => "Low free disk space on shard cache".to_string(),
        "auth_unverified" | "unverified_peer" => "Unverified or expired peer identity".to_string(),
        "vram_pressure" | "oom_risk" => "GPU VRAM headroom below safety floor".to_string(),
        _ if base.contains('_') && !base.contains(' ') => sentence_case_token(base),
        _ => base.to_string(),
    };
    match suffix {
        Some(s) if !s.is_empty() => format!("{nice} ({s})"),
        _ => nice,
    }
}

pub(crate) fn humanize_action_step(act: &str, detail: &str) -> String {
    let clean_act = act.trim();
    let nice_act = match clean_act.to_ascii_lowercase().as_str() {
        "invoke_mesh_llm_fixer" | "invoke_fixer" => "Ran fleet diagnostic check".to_string(),
        "execute_allowlisted_recovery" => "Ran allowlisted safe recovery".to_string(),
        "heal_loopback_rpc" | "restart_rpc" => "Restarted loopback RPC server".to_string(),
        "refresh_system_inventory" => "Verified hardware, NIC, and power settings".to_string(),
        "yield_local_gpu" | "enable_hub_yield" => "Yielded Hub GPU to protect host".to_string(),
        "reclaim_hub_gpu" | "disable_hub_yield" => "Returned Hub GPU to active pool".to_string(),
        "prune_stale_cache" | "reclaim_storage" => "Pruned stale shard cache files".to_string(),
        "wake_on_lan" | "oob_wol" => "Sent Wake-on-LAN recovery packet".to_string(),
        "oob_ssh_rejoin" | "oob_winrm_rejoin" => "Triggered out-of-band agent rejoin".to_string(),
        "unload_idle_worker" => "Unloaded idle model to reduce heat".to_string(),
        "gated_action" => "Executed safe recovery check".to_string(),
        _ if clean_act.contains('_') && !clean_act.contains(' ') => sentence_case_token(clean_act),
        _ => clean_act.to_string(),
    };
    let clean_det = detail.trim();
    if clean_det.is_empty()
        || clean_det.eq_ignore_ascii_case("Executed safely")
        || clean_det.eq_ignore_ascii_case("IN_PROGRESS")
    {
        return nice_act;
    }
    format!("{nice_act}: {}", humanize_verification_detail(clean_det))
}

pub(crate) fn humanize_verification_detail(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "Awaiting live telemetry confirmation".to_string();
    }
    if trimmed.contains("IN_PROGRESS") && trimmed.contains("execute_allowlisted_recovery") {
        return "Allowlisted recovery running; awaiting peer heartbeat".to_string();
    }
    if trimmed.starts_with("Anti-sleep & NIC stability enforced:") {
        let mut chips: Vec<String> = Vec::new();
        if trimmed.contains("kernel_keep_awake=ACTIVE") {
            chips.push("Keep-awake active".to_string());
        }
        if trimmed.contains("AC Power") {
            chips.push("AC power".to_string());
        }
        if trimmed.contains("launchd:Active") {
            chips.push("Auto-start active".to_string());
        } else if trimmed.contains("ScheduledTask") || trimmed.contains("systemd") {
            chips.push("Auto-start verified".to_string());
        }
        if let Some(nic_idx) = trimmed.find("NICs=") {
            let nic_part = &trimmed[nic_idx + 5..];
            let first_nic = nic_part.split(',').next().unwrap_or("").trim().trim_end_matches(')');
            if !first_nic.is_empty() {
                chips.push(first_nic.to_string());
            }
        }
        if trimmed.contains("NEEDS_SUDO") {
            chips.push("pmset needs admin".to_string());
        }
        if !chips.is_empty() {
            return chips.join(" · ");
        }
    }
    if trimmed.contains("Active inference free energy=") {
        if let Some((_, rest)) = trimmed.split_once("·") {
            let clean = rest.trim();
            if clean.contains("No expired RustMesh-owned workers") {
                return "VRAM busy from external app; no idle RustMesh workers to retire".to_string();
            }
            return clean.to_string();
        }
        return "Checked idle workers under VRAM pressure".to_string();
    }
    if trimmed.contains("RPC_PEER_BUSY:") {
        return "Deferred RPC restart while an active worker or maintenance task was running".to_string();
    }
    if trimmed.contains("Drivers [") && trimmed.contains("detected on '") {
        let peer_name = trimmed
            .split("detected on '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap_or("node");
        if trimmed.contains("endpoint_dropped_out") {
            let ssh_open = trimmed.contains("ssh_22=OPEN");
            let winrm_open = trimmed.contains("winrm_5985=OPEN");
            let route_note = if ssh_open && winrm_open {
                "SSH and WinRM reachable for recovery"
            } else if ssh_open {
                "SSH reachable for recovery"
            } else if winrm_open {
                "WinRM reachable for recovery"
            } else {
                "awaiting network reachability"
            };
            return format!("Peer '{peer_name}' stopped sending heartbeats ({route_note}).");
        }
        if trimmed.contains("wddm_vram_spill_risk") {
            return format!("'{peer_name}' is approaching its safe VRAM ceiling; spill protection is monitoring headroom.");
        }
        if trimmed.contains("quic") || trimmed.contains("loss") {
            return format!("Elevated QUIC packet loss observed on '{peer_name}'; adaptive pacing active.");
        }
        if trimmed.contains("thermal") {
            return format!("High GPU temperature observed on '{peer_name}'; thermal guard active.");
        }
        return format!("Telemetry warning observed on '{peer_name}'.");
    }
    trimmed
        .replace("execute_allowlisted_recovery", "Allowlisted recovery")
        .replace("IN_PROGRESS", "in progress")
        .replace("VERIFIED_HEAL", "verified")
        .replace("LLM_FIXER_VERIFIED_HEAL:", "Verified:")
        .replace("NEEDS_SUDO", "needs admin")
        .replace("VERIFYING live postcondition...", "Confirming live postcondition")
}

fn friendly_goal_labels(raw_goal: &str) -> (&'static str, &'static str, &'static str) {
    match raw_goal {
        "PROTECT_HUB_AND_SHIFT_POOL" => (
            "Shifted traffic to cool peers while Hub GPU was busy",
            "Hub GPU thermal or VRAM threshold crossed",
            "Thermal-shield policy",
        ),
        "RECLAIM_COOL_HUB_INTO_POOL" => (
            "Returned Hub GPU to active pool after cooling",
            "Hub GPU cooled below resume floor",
            "Thermal hysteresis recovery",
        ),
        "HEAL_DEGRADED_PEER_AND_VERIFY" => (
            "Restored peer tunnel and verified link health",
            "Degraded QUIC RPC tunnel or elevated packet loss",
            "In-band QUIC tunnel repair",
        ),
        "RECLAIM_STORAGE_AND_VERIFY" => (
            "Cleared stale cache shards to protect disk headroom",
            "Shard cache free space dropped below floor",
            "Storage floor pruning policy",
        ),
        "COOL_OVERHEATING_PEER" => (
            "Unloaded idle model to cool peer GPU",
            "Peer GPU temperature exceeded pause threshold",
            "Peer thermal protection rule",
        ),
        "ONBOARD_NODE_AND_OPTIMIZE" => (
            "Verified hardware, link speed, and power profile",
            "Compute endpoint joined or reconnected to mesh",
            "Onboarding health check",
        ),
        "ISOLATE_UNVERIFIED_PEER" => (
            "Blocked unverified peer pending key enrolment",
            "Peer presented unverified or expired identity",
            "Zero-trust QUIC enrolment gate",
        ),
        "RECOVER_DROPPED_OR_STALLED_ENDPOINT" => (
            "Recovering dropped or stalled peer",
            "Missed encrypted QUIC heartbeats",
            "Autonomous recovery pipeline",
        ),
        "RECOVERED_ENDPOINT_ONLINE" => (
            "Peer reconnected and verified pool-ready",
            "Previously dropped peer completed QUIC handshake",
            "Post-recovery link verification",
        ),
        _ => (
            "Patrol health and remediation check",
            "Patrol telemetry anomaly detected",
            "Autonomous fleet patrol",
        ),
    }
}

fn resolve_friendly_node(
    raw_id: &str,
    sentinel_nodes: &[SentinelNodeVisual],
    p: &Value,
) -> String {
    let trimmed = raw_id.trim();
    if trimmed.is_empty() {
        return "Cluster".to_string();
    }
    if let Some(found) = sentinel_nodes.iter().find(|n| {
        n.node_id.eq_ignore_ascii_case(trimmed) || n.display_name.eq_ignore_ascii_case(trimmed)
    }) {
        return found.display_name.clone();
    }
    if let Some(known) = p.get("known_peers").and_then(Value::as_array) {
        if let Some(kp) = known.iter().find(|k| {
            k.get("node_id")
                .and_then(Value::as_str)
                .is_some_and(|id| id.eq_ignore_ascii_case(trimmed))
                || k.get("hostname")
                    .and_then(Value::as_str)
                    .is_some_and(|h| h.eq_ignore_ascii_case(trimmed))
        }) {
            let host = kp
                .get("hostname")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let gpu = kp
                .get("gpu_model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if !host.is_empty() {
                let host_clean = host.trim_end_matches(".local");
                if host_clean.eq_ignore_ascii_case("mac-mini") && gpu.contains("Apple M") {
                    let chip = gpu.trim_start_matches("Apple ").trim();
                    return format!("{host_clean} · {chip}");
                }
                return host_clean.to_string();
            }
        }
    }
    if let Some(hex) = trimmed.strip_prefix("rmnode-") {
        let short: String = hex.chars().take(6).collect();
        return format!("Node {short}");
    }
    trimmed.to_string()
}

fn lookup_node_advisor<'a>(p: &'a Value, node_key: &str, node_disp: &str) -> Option<&'a serde_json::Map<String, Value>> {
    let map = p.get("advisor_by_node")?.as_object()?;
    map.get(node_key)
        .or_else(|| map.get(node_disp))
        .or_else(|| {
            map.iter()
                .find(|(k, _)| {
                    k.eq_ignore_ascii_case(node_key) || k.eq_ignore_ascii_case(node_disp)
                })
                .map(|(_, v)| v)
        })
        .and_then(Value::as_object)
}

fn build_causal_repair_cards(
    snap: &ClusterLiveSnapshot,
    p: &Value,
    sentinel_nodes: &[SentinelNodeVisual],
) -> Vec<CausalRepairCard> {
    let mut cards: Vec<CausalRepairCard> = Vec::new();
    let mut covered_live_nodes: HashSet<String> = HashSet::new();

    let adv = p.get("advisor").unwrap_or(&Value::Null);
    let adv_step_idx = adv
        .get("active_step_index")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u8;
    let adv_active_step = adv
        .get("active_step_label")
        .and_then(Value::as_str)
        .unwrap_or("");
    let adv_active_phase = adv
        .get("active_phase")
        .or_else(|| adv.get("active_stage"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let adv_active_now = adv
        .get("active_now")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| (1..=3).contains(&adv_step_idx) && !adv_active_step.trim().is_empty());
    let adv_target_raw = adv
        .get("active_target_node")
        .or_else(|| adv.get("active_target_node_id"))
        .and_then(Value::as_str)
        .unwrap_or("");
    // 1. Open operator escalations / manual approval tickets (highest urgency)
    if let Some(notifs) = snap.notifications.get("notifications").and_then(Value::as_array) {
        for n in notifs
            .iter()
            .filter(|n| n.get("status").and_then(Value::as_str) == Some("OPEN"))
        {
            let raw_nid = n.get("node_id").and_then(Value::as_str).unwrap_or("cluster");
            let disp = n
                .get("display_name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty() && !s.starts_with("rmnode-"))
                .map(str::to_string)
                .unwrap_or_else(|| resolve_friendly_node(raw_nid, sentinel_nodes, p));
            let title = n
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("Operator escalation");
            let cause = humanize_root_cause(
                n.get("root_cause")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Autonomous retries exhausted or operator confirmation required."),
            );
            let proposed = humanize_action_step(
                n.get("proposed_action")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("Paused safely at blast-radius approval gate"),
                "",
            );
            let rec_fix = humanize_verification_detail(
                n.get("recommended_fix")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Awaiting operator approval or manual check."),
            );
            let needs_approval = n
                .get("requires_approval")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let ts_raw = n
                .get("created_at_utc")
                .or_else(|| n.get("timestamp_utc"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let (epoch_secs, day_bucket, hhmm, relative_age) = parse_timeline_time(ts_raw);

            covered_live_nodes.insert(disp.to_ascii_lowercase());
            let card_id = format!("notif|{}|{}|{}", disp.to_ascii_lowercase(), title, epoch_secs);
            cards.push(CausalRepairCard {
                id: card_id,
                category: RepairCardCategory::ActiveOrApproval,
                epoch_secs,
                day_bucket,
                timestamp_hhmm: hhmm,
                relative_age,
                node_label: disp,
                headline: title.to_string(),
                summary_line: format!("{cause}  ->  {proposed}"),
                outcome_badge: if needs_approval {
                    "Approval".to_string()
                } else {
                    "Escalated".to_string()
                },
                outcome_color: if needs_approval { STATE_WARN } else { STATE_ERR },
                stages: [
                    (StageVisualState::Done, title.to_string()),
                    (StageVisualState::Done, cause),
                    (
                        if needs_approval {
                            StageVisualState::Warn
                        } else {
                            StageVisualState::Failed
                        },
                        proposed,
                    ),
                    (
                        if needs_approval {
                            StageVisualState::Pending
                        } else {
                            StageVisualState::Failed
                        },
                        rec_fix,
                    ),
                ],
                raw_trace: None,
            });
        }
    }

    // 2. Active live model-assisted diagnostics / deterministic healing run right now
    if snap.online && adv_active_now {
        let target = if adv_target_raw.trim().is_empty() {
            "Fleet diagnostics".to_owned()
        } else {
            resolve_friendly_node(adv_target_raw, sentinel_nodes, p)
        };
        if covered_live_nodes.insert(target.to_ascii_lowercase()) {
            let (epoch_secs, day_bucket, hhmm, relative_age) =
                parse_timeline_time(&snap.last_sync_utc);
            let step_clean = humanize_action_step(adv_active_step, "");
            let stage = |i: u8| {
                if i < adv_step_idx {
                    (StageVisualState::Done, "Completed".to_string())
                } else if i == adv_step_idx {
                    (StageVisualState::Active, step_clean.clone())
                } else {
                    (StageVisualState::Pending, "Waiting for previous step".to_string())
                }
            };
            cards.push(CausalRepairCard {
                id: format!("live|{}", target.to_ascii_lowercase()),
                category: RepairCardCategory::ActiveOrApproval,
                epoch_secs: epoch_secs.max(chrono::Utc::now().timestamp()),
                day_bucket,
                timestamp_hhmm: hhmm,
                relative_age,
                node_label: target,
                headline: if step_clean.is_empty() {
                    "Diagnostics in progress".into()
                } else {
                    step_clean.clone()
                },
                summary_line: format!(
                    "Step {}/4 active",
                    adv_step_idx.clamp(1, 4)
                ),
                outcome_badge: if adv_active_phase.is_empty() {
                    "Active".into()
                } else {
                    sentence_case_token(adv_active_phase)
                },
                outcome_color: BRAND_COPPER,
                stages: [stage(1), stage(2), stage(3), stage(4)],
                raw_trace: None,
            });
        }
    }

    // 3. Structured Multi-Step Goal Chains (`recent_goal_chains` / `goal_chains`)
    let chains = p
        .get("recent_goal_chains")
        .or_else(|| p.get("goal_chains"))
        .and_then(Value::as_array);
    let mut seen_chain_keys: HashSet<String> = HashSet::new();
    if let Some(chain_arr) = chains {
        for c in chain_arr.iter().take(24) {
            let raw_goal = c.get("goal_name").and_then(Value::as_str).unwrap_or("");
            let raw_nid = c.get("node_id").and_then(Value::as_str).unwrap_or("");
            let disp = c
                .get("display_name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty() && !s.starts_with("rmnode-"))
                .map(str::to_string)
                .unwrap_or_else(|| resolve_friendly_node(raw_nid, sentinel_nodes, p));
            let overall = c
                .get("overall_status")
                .and_then(Value::as_str)
                .unwrap_or("UNKNOWN");
            if overall == "IN_PROGRESS"
                && covered_live_nodes.contains(&disp.to_ascii_lowercase())
            {
                continue;
            }
            let ts_raw = c.get("timestamp_utc").and_then(Value::as_str).unwrap_or("");
            let (epoch_secs, day_bucket, hhmm, relative_age) = parse_timeline_time(ts_raw);
            let dedup_key = format!("{}|{}|{}", disp.to_ascii_lowercase(), raw_goal, hhmm);
            if !seen_chain_keys.insert(dedup_key) {
                continue;
            }

            let (headline, default_obs, default_rule) = friendly_goal_labels(raw_goal);
            let obs_txt = c
                .get("trigger_summary")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(default_obs)
                .to_string();

            let node_rec = lookup_node_advisor(p, raw_nid, &disp);
            let raw_diag = if let Some(rec) = node_rec {
                let conf = rec
                    .get("confidence")
                    .and_then(Value::as_f64)
                    .map(|v| format!(" · {:.0}% conf", v * 100.0))
                    .unwrap_or_default();
                let rc = rec
                    .get("root_cause_category")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_rule);
                format!("{rc}{conf}")
            } else {
                default_rule.to_string()
            };
            let diag_txt = humanize_root_cause(&raw_diag);

            let step_arr = c.get("steps").and_then(Value::as_array);
            let (exec_raw, exec_txt) = step_arr
                .and_then(|arr| arr.first())
                .map(|s| {
                    let act = s.get("action").and_then(Value::as_str).unwrap_or("gated_action");
                    let det = s.get("detail").and_then(Value::as_str).unwrap_or("");
                    let raw = if det.is_empty() {
                        act.to_owned()
                    } else {
                        format!("{act} ({det})")
                    };
                    (raw, humanize_action_step(act, det))
                })
                .unwrap_or_else(|| (String::new(), "No action recorded".to_string()));

            let raw_ver = step_arr
                .and_then(|arr| if arr.len() > 1 { arr.last() } else { None })
                .map(|s| {
                    let act = s.get("action").and_then(Value::as_str).unwrap_or("verify");
                    let det = s.get("detail").and_then(Value::as_str).unwrap_or("");
                    if det.is_empty() {
                        format!("{act}: {overall}")
                    } else {
                        det.to_string()
                    }
                })
                .unwrap_or_else(|| match overall {
                    "COMPLETED" | "VERIFIED" => {
                        "Postcondition verified on live telemetry".to_string()
                    }
                    "IN_PROGRESS" => "Confirming live postcondition".to_string(),
                    _ => format!("Outcome: {}", sentence_case_token(overall)),
                });
            let ver_txt = humanize_verification_detail(&raw_ver);

            let (cat, badge_txt, badge_col, s3_state, s4_state) = match overall {
                "COMPLETED" | "VERIFIED" => (
                    RepairCardCategory::AutoHealed,
                    "Verified".to_string(),
                    STATE_OK,
                    StageVisualState::Done,
                    StageVisualState::Done,
                ),
                "IN_PROGRESS" => (
                    RepairCardCategory::ActiveOrApproval,
                    "Active".to_string(),
                    BRAND_COPPER,
                    StageVisualState::Done,
                    StageVisualState::Active,
                ),
                "ESCALATED" | "BLOCKED_SAFETY" | "FAILED" => (
                    RepairCardCategory::Warning,
                    sentence_case_token(overall),
                    STATE_ERR,
                    StageVisualState::Warn,
                    StageVisualState::Failed,
                ),
                other => (
                    RepairCardCategory::Warning,
                    sentence_case_token(other),
                    STATE_WARN,
                    StageVisualState::Done,
                    StageVisualState::Warn,
                ),
            };

            let raw_trace = if raw_diag != diag_txt || exec_raw != exec_txt || raw_ver != ver_txt {
                Some(format!(
                    "goal={raw_goal} | node={raw_nid} | cause={raw_diag} | action={exec_raw} | outcome={raw_ver}"
                ))
            } else {
                None
            };
            let summary_line = if ver_txt.len() <= 78 {
                format!("{exec_txt}  ·  {ver_txt}")
            } else {
                exec_txt.clone()
            };

            cards.push(CausalRepairCard {
                id: format!("chain|{}|{}|{}", disp.to_ascii_lowercase(), raw_goal, epoch_secs),
                category: cat,
                epoch_secs,
                day_bucket,
                timestamp_hhmm: hhmm,
                relative_age,
                node_label: disp,
                headline: headline.to_string(),
                summary_line,
                outcome_badge: badge_txt,
                outcome_color: badge_col,
                stages: [
                    (StageVisualState::Done, obs_txt),
                    (StageVisualState::Done, diag_txt),
                    (s3_state, exec_txt),
                    (s4_state, ver_txt),
                ],
                raw_trace,
            });
        }
    }

    // 4. Correlate `recent_episodes` / `episodes` for episodes not already in `goal_chains`
    let episodes = p
        .get("recent_episodes")
        .or_else(|| p.get("episodes"))
        .and_then(Value::as_array);
    if let Some(ep_arr) = episodes {
        for ep in ep_arr.iter().take(16) {
            let raw_nid = ep.get("node_id").and_then(Value::as_str).unwrap_or("node");
            let disp = resolve_friendly_node(raw_nid, sentinel_nodes, p);
            let ts_raw = ep
                .get("timestamp_utc")
                .and_then(Value::as_str)
                .unwrap_or("");
            let (epoch_secs, day_bucket, hhmm, relative_age) = parse_timeline_time(ts_raw);
            let act_raw = ep
                .get("action_taken")
                .or_else(|| ep.get("action"))
                .and_then(Value::as_str)
                .unwrap_or("Action not recorded");
            let dedup_check = format!("{}|{}", disp.to_ascii_lowercase(), hhmm);
            if cards.iter().any(|c| {
                c.node_label.eq_ignore_ascii_case(&disp)
                    && !hhmm.is_empty()
                    && c.timestamp_hhmm == hhmm
            }) || !seen_chain_keys.insert(dedup_check)
            {
                continue;
            }

            let sig_raw = ep
                .get("symptom_fingerprint")
                .or_else(|| ep.get("symptom_signature"))
                .or_else(|| ep.get("trigger"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("Trigger not recorded");
            let outcome_raw = ep.get("outcome").and_then(Value::as_str).unwrap_or("");
            let ver_raw = ep
                .get("verification_detail")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(if outcome_raw.is_empty() {
                    "Verification not recorded"
                } else {
                    outcome_raw
                });
            let safety_v = ep
                .get("safety_verdict")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("Allowlisted recovery");
            let reward_neg = ep
                .get("reward_delta")
                .and_then(Value::as_f64)
                .is_some_and(|r| r < 0.0);
            let is_fail = reward_neg
                || outcome_raw.contains("FAIL")
                || outcome_raw.contains("BLOCK")
                || outcome_raw.contains("ESCALAT");
            let is_verifying = outcome_raw.contains("VERIFYING");

            let diag_raw = ep
                .get("root_cause_hypothesis")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("Diagnosis not recorded");

            let sig_txt = humanize_root_cause(sig_raw);
            let diag_txt = humanize_root_cause(diag_raw);
            let act_txt = humanize_action_step(act_raw, "");
            let ver_txt = humanize_verification_detail(ver_raw);

            let (cat, b_lbl, b_col, s4) = if is_fail {
                (
                    RepairCardCategory::Warning,
                    "Warning".to_string(),
                    STATE_ERR,
                    StageVisualState::Failed,
                )
            } else if is_verifying {
                (
                    RepairCardCategory::ActiveOrApproval,
                    "Active".to_string(),
                    BRAND_COPPER,
                    StageVisualState::Active,
                )
            } else if matches!(outcome_raw, "VERIFIED" | "VERIFIED_HEAL")
                || outcome_raw.starts_with("LLM_FIXER_VERIFIED_HEAL:")
            {
                (
                    RepairCardCategory::AutoHealed,
                    "Verified".into(),
                    STATE_OK,
                    StageVisualState::Done,
                )
            } else {
                (
                    RepairCardCategory::Warning,
                    "Recorded".into(),
                    TEXT_MUTED,
                    StageVisualState::Pending,
                )
            };

            cards.push(CausalRepairCard {
                id: format!("ep|{}|{}|{}", disp.to_ascii_lowercase(), act_raw, epoch_secs),
                category: cat,
                epoch_secs,
                day_bucket,
                timestamp_hhmm: hhmm,
                relative_age,
                node_label: disp,
                headline: act_txt.clone(),
                summary_line: format!("{diag_txt}  ·  {ver_txt}"),
                outcome_badge: b_lbl,
                outcome_color: b_col,
                stages: [
                    (StageVisualState::Done, sig_txt),
                    (StageVisualState::Done, diag_txt),
                    (StageVisualState::Done, humanize_action_step(safety_v, "")),
                    (s4, ver_txt),
                ],
                raw_trace: Some(format!(
                    "node={raw_nid} | action={act_raw} | symptom={sig_raw} | outcome={outcome_raw}"
                )),
            });
        }
    }

    // Strict newest-first chronological ordering (Active/Live events with newest timestamps at top)
    cards.sort_by_key(|b| std::cmp::Reverse(b.epoch_secs));
    cards
}

impl RustMeshStudioApp {
    pub(super) fn render_operator_fixer_and_activity(
        &mut self,
        ui: &mut Ui,
        snap: &ClusterLiveSnapshot,
        p: &Value,
        sentinel_nodes: &[SentinelNodeVisual],
    ) {
        let adv_diag = p
            .pointer("/advisor/last_diagnosis")
            .and_then(Value::as_str)
            .unwrap_or("");

        // 2.5 Autonomous Fleet Diagnostics Live Status & Controls Card
        glass_card(ui, |ui| {
            let adv = p.get("advisor").unwrap_or(&Value::Null);
            let adv_inv = adv.get("invocations").and_then(Value::as_u64).unwrap_or(0);
            let adv_ms = adv.get("latency_ms").and_then(Value::as_u64);
            let adv_act = adv
                .get("last_recommended_action")
                .and_then(Value::as_str)
                .unwrap_or("none");
            let adv_st = adv
                .get("last_status")
                .and_then(Value::as_str)
                .unwrap_or("STANDBY");
            let adv_ts = adv
                .get("last_invoked_utc")
                .and_then(Value::as_str)
                .map(format_local_hhmm)
                .unwrap_or_default();
            let offline_ids: HashSet<&str> = sentinel_nodes
                .iter()
                .filter(|n| n.is_offline || n.health_pct.is_some_and(|h| h < 70.0))
                .flat_map(|n| [n.node_id.as_str(), n.display_name.as_str()])
                .collect();
            let last_failed_outcome = p
                .get("recent_episodes")
                .or_else(|| p.get("episodes"))
                .and_then(Value::as_array)
                .and_then(|eps| {
                    eps.iter().find(|e| {
                        let nid = e.get("node_id").and_then(Value::as_str).unwrap_or("");
                        offline_ids.contains(nid)
                            && e.get("reward_delta")
                                .and_then(Value::as_f64)
                                .is_some_and(|r| r <= 0.0)
                    })
                })
                .map(|e| {
                    let nid = e.get("node_id").and_then(Value::as_str).unwrap_or("node");
                    let act = e
                        .get("action_taken")
                        .and_then(Value::as_str)
                        .unwrap_or("tool");
                    let out = e.get("outcome").and_then(Value::as_str).unwrap_or("");
                    format!("{nid} ({act}): {out}")
                });

            let (st_label, st_col) = if !self.op_advisor_enabled {
                ("DISABLED", TEXT_DIM)
            } else if adv_st == "LIVE_SELF_TEST_OK" {
                ("SELF-TEST PASSED", STATE_OK)
            } else if adv_st.contains("SELF_TEST") {
                ("SELF-TEST INCOMPLETE", STATE_WARN)
            } else if adv_st == "LLM_DIAGNOSED" {
                ("DIAGNOSIS RETURNED", TEXT_MUTED)
            } else if adv_st.contains("BLOCKED") || adv_st.contains("ESCALATED") {
                ("BLOCKED / ESCALATED", STATE_ERR)
            } else if adv_st.contains("VERIFYING_ASYNC") {
                ("VERIFYING REJOIN", ACCENT_CYAN)
            } else if adv_st.contains("RETRY")
                || adv_st.contains("HTTP_")
                || adv_st.contains("UNREACHABLE")
            {
                ("NEEDS ATTENTION", STATE_WARN)
            } else if adv_st.contains("VERIFIED_HEAL") {
                ("RECOVERY VERIFIED", STATE_OK)
            } else if adv_st.contains("EXECUTED") || adv_st.contains("OK") {
                ("LAST ACTION COMPLETED", TEXT_MUTED)
            } else {
                ("STANDBY", TEXT_MUTED)
            };

            let trace_cnt = adv
                .get("trace_records_captured")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let proof_p1 = adv
                .get("last_proof_pass1_pct")
                .or_else(|| adv.get("last_proof_pass_at_1_pct"))
                .and_then(Value::as_f64);
            let proof_pk = adv
                .get("last_proof_passk_pct")
                .or_else(|| adv.get("last_proof_pass_at_k_pct"))
                .and_then(Value::as_f64);

            // Check whether the 1.7B specialist GGUF exists on disk in watched folders
            let fleet_models_arr = snap
                .fleet_models
                .get("models")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let specialist_on_disk = snap
                .patrol
                .get("specialist_1p7b_installed")
                .and_then(Value::as_bool)
                .unwrap_or_else(|| {
                    fleet_models_arr.iter().any(|m| {
                        m.get("file_name").and_then(Value::as_str).is_some_and(|f| {
                            let low = f.to_ascii_lowercase();
                            low.contains("rustmesh-operator-small")
                                || low.starts_with("rustmesh-operator-")
                        })
                    })
                });

            // Build diagnostics model dropdown from real available models on disk or warm in Hub/Peer VRAM
            let mut fixer_model_choices: Vec<String> = vec!["auto".to_string()];
            if specialist_on_disk {
                fixer_model_choices.push("rustmesh-operator-small".to_string());
            }
            if let Some(arr) = snap
                .compute_state
                .get("warm_vram_residents")
                .and_then(Value::as_array)
            {
                for m in arr.iter().filter_map(Value::as_str) {
                    if !m.to_ascii_lowercase().contains("embed")
                        && !fixer_model_choices.iter().any(|x| x.eq_ignore_ascii_case(m))
                    {
                        fixer_model_choices.push(m.to_string());
                    }
                }
            }
            if let Some(peers_arr) = snap.peers.get("peers").and_then(Value::as_array) {
                for peer in peers_arr {
                    if let Some(wm) = peer
                        .pointer("/node/warm_models")
                        .or_else(|| peer.get("warm_models"))
                        .and_then(Value::as_array)
                    {
                        for m in wm.iter().filter_map(Value::as_str) {
                            if !m.to_ascii_lowercase().contains("embed")
                                && !fixer_model_choices.iter().any(|x| x.eq_ignore_ascii_case(m))
                            {
                                fixer_model_choices.push(m.to_string());
                            }
                        }
                    }
                }
            }
            if let Some(topo_arr) = snap
                .diagnostics
                .get("topology_nodes")
                .and_then(Value::as_array)
            {
                for tn in topo_arr {
                    if let Some(wm) = tn.get("warm_models").and_then(Value::as_array) {
                        for m in wm.iter().filter_map(Value::as_str) {
                            if !m.to_ascii_lowercase().contains("embed")
                                && !fixer_model_choices.iter().any(|x| x.eq_ignore_ascii_case(m))
                            {
                                fixer_model_choices.push(m.to_string());
                            }
                        }
                    }
                }
            }
            for m in &fleet_models_arr {
                let sz = m.get("size_gb").and_then(Value::as_f64).unwrap_or(99.0);
                if let Some(fnm) = m.get("file_name").and_then(Value::as_str) {
                    let role = m
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or_else(|| rustmesh_core::classify_gguf_model_role(fnm));
                    if sz <= 9.0
                        && role == "primary"
                        && !fixer_model_choices.iter().any(|x| x.eq_ignore_ascii_case(fnm))
                    {
                        fixer_model_choices.push(fnm.to_string());
                    }
                }
            }
            let cfg_trim = self.op_advisor_model.trim();
            if !cfg_trim.is_empty()
                && !cfg_trim.eq_ignore_ascii_case("rustmesh-operator-small")
                && !fixer_model_choices
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(cfg_trim))
            {
                let looks_like_file = cfg_trim.to_ascii_lowercase().ends_with(".gguf")
                    || cfg_trim.contains('\\')
                    || cfg_trim.contains('/');
                let exists_in_fleet = fleet_models_arr.iter().any(|m| {
                    m.get("file_name")
                        .and_then(Value::as_str)
                        .is_some_and(|f| f.eq_ignore_ascii_case(cfg_trim))
                        || m.get("full_path")
                            .and_then(Value::as_str)
                            .is_some_and(|fp| fp.eq_ignore_ascii_case(cfg_trim))
                });
                if exists_in_fleet || !looks_like_file {
                    fixer_model_choices.push(cfg_trim.to_string());
                }
            }

            // A self-test isn't a node repair. Only show per-node metadata
            // from the exact invocation that produced the diagnosis below.
            let active_node_record = adv.get("last_invoked_utc").and_then(Value::as_str)
                .filter(|_| !adv_st.contains("SELF_TEST"))
                .and_then(|stamp| {
                    p.get("advisor_by_node")?.as_object()?.values().find(|r| {
                        r.get("last_invoked_utc").and_then(Value::as_str) == Some(stamp)
                            && r.get("diagnosis").and_then(Value::as_str) == Some(adv_diag)
                            && r.get("model_used") == adv.get("model_used")
                    })
                })
                .and_then(Value::as_object);
            let rec_root_cause = active_node_record
                .and_then(|r| r.get("root_cause_category").and_then(Value::as_str))
                .filter(|s| !s.is_empty());
            let rec_confidence =
                active_node_record.and_then(|r| r.get("confidence").and_then(Value::as_f64));
            let rec_recovery_step = active_node_record
                .and_then(|r| r.get("recovery_step").and_then(Value::as_str))
                .filter(|s| !s.trim().is_empty());
            let rec_rejected: Vec<String> = active_node_record
                .and_then(|r| r.get("rejected_tools").and_then(Value::as_array))
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();

            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Model-assisted diagnostics")
                        .color(TEXT_PRIMARY)
                        .size(14.0)
                        .strong(),
                );
                badge(ui, st_label, st_col);

                if let Some(rc) = rec_root_cause {
                    badge(ui, &humanize_root_cause(rc), TEXT_MUTED);
                }
                if let Some(conf) = rec_confidence {
                    badge(
                        ui,
                        &format!("{:.0}% confidence", conf * 100.0),
                        if conf >= 0.75 { TEXT_MUTED } else { STATE_WARN },
                    );
                }
                if let (Some(p1), Some(pk)) = (proof_p1, proof_pk) {
                    badge(
                        ui,
                        &format!("Suite: Pass@1 {p1:.0}% · Pass^2 {pk:.0}%"),
                        if pk >= 85.0 { STATE_OK } else { STATE_WARN },
                    );
                }
                if trace_cnt > 0 {
                    badge(ui, &format!("{trace_cnt} scrubbed traces"), TEXT_MUTED);
                }
                if !adv_act.is_empty() && adv_act != "none" {
                    badge(ui, &humanize_action_step(adv_act, ""), TEXT_MUTED);
                }
                if !adv_ts.is_empty() {
                    let tip = if adv_inv > 0 {
                        let elapsed = adv_ms.map(|ms| format!(" ({ms} ms)")).unwrap_or_default();
                        format!("{adv_inv} diagnostic checks run{elapsed}")
                    } else {
                        "Last diagnostic check time".to_string()
                    };
                    ui.label(
                        RichText::new(format!("Updated {adv_ts}"))
                            .color(TEXT_DIM)
                            .monospace()
                            .size(10.5),
                    )
                    .on_hover_text(tip);
                }
            });
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                let mut desired_adv = self.op_advisor_enabled;
                if ui
                    .add_enabled(
                        snap.online,
                        egui::Checkbox::new(
                            &mut desired_adv,
                            "Enable diagnostic model",
                        ),
                    )
                    .on_hover_text(
                        "Optional small local model for multi-signal fault diagnosis. Keep OFF for zero extra GPU/CPU overhead; deterministic auto-heal still runs.",
                    )
                    .changed()
                {
                    self.op_advisor_enabled = desired_adv;
                    self.submit_operator_setting(if desired_adv {
                            "Enable Model-Assisted Diagnostics".into()
                        } else {
                            "Disable Model-Assisted Diagnostics".into()
                        }, json!({ "mesh_advisor_enabled": desired_adv }), false);
                }
                ui.add_space(8.0);
                ui.label(RichText::new("Model:").color(TEXT_MUTED).size(11.5));
                let mut selected_model = if !specialist_on_disk
                    && self
                        .op_advisor_model
                        .eq_ignore_ascii_case("rustmesh-operator-small")
                {
                    "auto".to_string()
                } else {
                    self.op_advisor_model.clone()
                };
                let current_model_lbl = if !specialist_on_disk
                    && self
                        .op_advisor_model
                        .eq_ignore_ascii_case("rustmesh-operator-small")
                {
                    "Auto • model unavailable".to_string()
                } else if selected_model.trim().is_empty() {
                    "auto".to_string()
                } else if !fixer_model_choices
                    .iter()
                    .any(|c| c.eq_ignore_ascii_case(&selected_model))
                {
                    format!("auto ({selected_model} missing)")
                } else {
                    selected_model.clone()
                };
                ui.add_enabled_ui(snap.online, |ui| {
                    egui::ComboBox::from_id_salt("diagnostics_model_picker")
                        .selected_text(current_model_lbl)
                        .width(235.0)
                        .show_ui(ui, |ui| {
                            for choice in &fixer_model_choices {
                                ui.selectable_value(&mut selected_model, choice.clone(), choice);
                            }
                        });
                });
                if snap.online
                    && selected_model != self.op_advisor_model
                    && !(!specialist_on_disk
                        && selected_model == "auto"
                        && self
                            .op_advisor_model
                            .eq_ignore_ascii_case("rustmesh-operator-small"))
                {
                    self.op_advisor_model = selected_model.clone();
                    self.submit_operator_setting(format!("Select Diagnostics Model ({selected_model})"), json!({ "mesh_advisor_model": selected_model }), false);
                }
                if ui
                    .small_button("Browse GGUF...")
                    .on_hover_text(
                        "Open folder & model browser to pick any local GGUF model for Autonomous Fleet Diagnostics",
                    )
                    .clicked()
                {
                    let cur = self.op_advisor_model.clone();
                    let sd = self.daemon_cfg.shard_dir.clone();
                    self.model_picker.open_browser(
                        crate::model_picker::PickerTarget::AiFixerCustomModel,
                        &cur,
                        &sd,
                        snap,
                    );
                }
                if !specialist_on_disk {
                    let pull_busy = self.backend.is_path_in_flight("/v1/rustmesh/models/pull");
                    let active_diag_dl = snap
                        .fleet_models
                        .get("pull_jobs")
                        .and_then(Value::as_array)
                        .and_then(|jobs| {
                            jobs.iter().find(|j| {
                                let fnm = j.get("file_name").and_then(Value::as_str).unwrap_or("");
                                let st = j.get("status").and_then(Value::as_str).unwrap_or("");
                                fnm.to_ascii_lowercase().contains("rustmesh-operator-")
                                    && matches!(st, "queued" | "downloading" | "verifying")
                            })
                        });
                    if let Some(dl) = active_diag_dl {
                        let pct = dl.get("progress_pct").and_then(Value::as_f64).unwrap_or(0.0);
                        let mb_s = dl.get("speed_mb_s").and_then(Value::as_f64).unwrap_or(0.0);
                        badge(
                            ui,
                            &format!("Downloading ({pct:.0}% · {mb_s:.1} MB/s)"),
                            ACCENT_VIOLET,
                        );
                    } else if ui
                        .add_enabled(
                            snap.online && !pull_busy,
                            egui::Button::new(if pull_busy {
                                "Starting Download..."
                            } else {
                                "Download diagnostic model"
                            })
                            .small(),
                        )
                        .on_hover_text(
                            "Download the compact 1.7B Q8 diagnostics GGUF into your Hub models directory in the background",
                        )
                        .clicked()
                    {
self.backend.dispatch(StudioAction::PostJson {
                            label: "Download diagnostic model".into(),
                            path: "/v1/rustmesh/models/pull".into(),
                            body: json!({ "fixer_tier": "1.7b" }),
                            headers: vec![],
                        });
                    }
                }
                ui.add_space(8.0);
                let mut desired_trace = self.op_fixer_trace_capture;
                if ui
                    .add_enabled(
                        snap.online,
                        egui::Checkbox::new(
                            &mut desired_trace,
                            "Share anonymous telemetry",
                        ),
                    )
                    .on_hover_text(
                        "100% anonymous & local-only (zero IPs, MACs, hostnames, or user paths). Used to improve RustMesh app stability and diagnostic models. Never auto-uploaded; export and share only if you choose.",
                    )
                    .changed()
                {
                    self.op_fixer_trace_capture = desired_trace;
                    self.submit_operator_setting(if desired_trace {
                            "Enable Anonymous App & Model Telemetry".into()
                        } else {
                            "Disable Anonymous App & Model Telemetry".into()
                        }, json!({ "fixer_trace_capture_enabled": desired_trace }), false);
                }
            });
            ui.add_space(6.0);

            let prove_in_flight = self
                .backend
                .is_path_in_flight("/v1/rustmesh/operator/advisor/prove");
            let test_in_flight = self
                .backend
                .is_path_in_flight("/v1/rustmesh/operator/advisor/test");
            let export_in_flight = self
                .backend
                .is_path_in_flight("/v1/rustmesh/telemetry/export-anonymous");
            let clear_in_flight = self
                .backend
                .is_path_in_flight("/v1/rustmesh/operator/traces/clear");

            ui.horizontal_wrapped(|ui| {
                let test_lbl = if test_in_flight {
                    "Checking…"
                } else {
                    "Run diagnostic check"
                };
                if ui
                    .add_enabled(
                        snap.online && self.op_advisor_enabled && !test_in_flight,
                        egui::Button::new(test_lbl).small(),
                    )
                    .on_hover_text(
                        "Run a live health-check prompt through the active diagnostic model.",
                    )
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Test Diagnostics Live".into(),
                        path: "/v1/rustmesh/operator/advisor/test".into(),
                        body: json!({}),
                        headers: vec![],
                    });
                }

                ui.menu_button("More ···", |ui| {
                    ui.set_min_width(210.0);
                    let prove_lbl = if prove_in_flight {
                        "Running 60-case suite…"
                    } else {
                        "Run 60-case diagnostic suite"
                    };
                    if ui
                        .add_enabled(
                            snap.online && self.op_advisor_enabled && !prove_in_flight,
                            egui::Button::new(prove_lbl),
                        )
                        .clicked()
                    {
                        self.backend.dispatch(StudioAction::PostJson {
                            label: "Run 60-Case Diagnostics Suite".into(),
                            path: "/v1/rustmesh/operator/advisor/prove".into(),
                            body: json!({ "tier": "fast_60", "trials": 2, "allow_dry_run_when_off": false }),
                            headers: vec![],
                        });
                        ui.close_menu();
                    }
                    let export_lbl = if export_in_flight {
                        "Exporting bundle…"
                    } else {
                        "Export anonymous telemetry bundle"
                    };
                    if ui
                        .add_enabled(snap.online && !export_in_flight, egui::Button::new(export_lbl))
                        .clicked()
                    {
                        self.backend.dispatch(StudioAction::PostJson {
                            label: "Export Anonymous Telemetry Bundle".into(),
                            path: "/v1/rustmesh/telemetry/export-anonymous".into(),
                            body: json!({}),
                            headers: vec![],
                        });
                        ui.close_menu();
                    }
                    if trace_cnt > 0
                        && ui
                            .add_enabled(snap.online && !clear_in_flight, egui::Button::new("Clear local traces"))
                            .clicked()
                    {
                        self.backend.dispatch(StudioAction::PostJson {
                            label: "Clear Local Diagnostics Traces".into(),
                            path: "/v1/rustmesh/operator/traces/clear".into(),
                            body: json!({}),
                            headers: vec![],
                        });
                        ui.close_menu();
                    }
                });
            });
            ui.add_space(6.0);
            Frame::new()
                .fill(BG_SURFACE)
                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let diag_line = if !adv_diag.is_empty() {
                        humanize_verification_detail(adv_diag)
                    } else if !self.op_advisor_enabled {
                        "Model-assisted diagnostics is turned off; deterministic safety rules and out-of-band auto-recovery remain active.".to_string()
                    } else {
                        "All enrolled endpoints healthy. Standing by for dropped peers, stalled GPUs, or unresolved faults.".to_string()
                    };
                    ui.add(
                        egui::Label::new(
                            RichText::new(diag_line)
                                .color(TEXT_PRIMARY)
                                .size(11.8),
                        )
                        .wrap(),
                    );
                    if let Some(step) = rec_recovery_step {
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("Recovery Action: {step}"))
                                    .color(ACCENT_CYAN)
                                    .size(11.0),
                            );
                            if ui
                                .small_button("Copy Step")
                                .on_hover_text(
                                    "Copy recommended recovery step or command to clipboard",
                                )
                                .clicked()
                            {
                                ui.ctx().copy_text(step.to_string());
                                self.backend.show_toast("Copied recovery step to clipboard");
                            }
                        });
                    }
                    if !rec_rejected.is_empty() {
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            badge(ui, "PRECONDITION GATE", STATE_WARN);
                            ui.label(
                                RichText::new(rec_rejected.join("  |  "))
                                    .color(TEXT_DIM)
                                    .monospace()
                                    .size(10.0),
                            );
                        });
                    }
                    if let Some(fail_line) = last_failed_outcome {
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!("Latest Recovery Blocker: {fail_line}"))
                                    .color(STATE_WARN)
                                    .size(11.0),
                            )
                            .wrap(),
                        );
                    }
                });
        });

        ui.add_space(10.0);

        // 3. True Chronological Vertical Incident & Repair Timeline (day-grouped, progressive disclosure, connected causal stepper)
        glass_card(ui, |ui| {
            let cards = build_causal_repair_cards(snap, p, sentinel_nodes);
            let cnt_all = cards.len();
            let cnt_healed = cards
                .iter()
                .filter(|c| c.category == RepairCardCategory::AutoHealed)
                .count();
            let cnt_active = cards
                .iter()
                .filter(|c| c.category == RepairCardCategory::ActiveOrApproval)
                .count();
            let cnt_warn = cards
                .iter()
                .filter(|c| c.category == RepairCardCategory::Warning)
                .count();

            if !matches!(
                self.repair_timeline_filter.as_str(),
                "all" | "healed" | "active" | "warnings"
            ) {
                self.repair_timeline_filter = "all".to_string();
            }

            let available_nodes: Vec<String> = cards
                .iter()
                .map(|c| c.node_label.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            if self.repair_timeline_node_filter != "all"
                && !available_nodes
                    .iter()
                    .any(|n| n.eq_ignore_ascii_case(&self.repair_timeline_node_filter))
            {
                self.repair_timeline_node_filter = "all".to_string();
            }

            let subtitle = format!(
                "{cnt_all} recorded events · {cnt_active} active · {cnt_healed} auto-healed · {cnt_warn} warnings · click any row to inspect causal chain"
            );
            section_title(ui, "Incident & Repair Timeline", &subtitle);

            // Filter toolbar: category pills + node filter + expand/collapse all
            let filtered_ids: Vec<String> = cards
                .iter()
                .filter(|c| {
                    let cat_ok = match self.repair_timeline_filter.as_str() {
                        "healed" => c.category == RepairCardCategory::AutoHealed,
                        "active" => c.category == RepairCardCategory::ActiveOrApproval,
                        "warnings" => c.category == RepairCardCategory::Warning,
                        _ => true,
                    };
                    let node_ok = self.repair_timeline_node_filter == "all"
                        || c.node_label
                            .eq_ignore_ascii_case(&self.repair_timeline_node_filter);
                    cat_ok && node_ok
                })
                .map(|c| c.id.clone())
                .collect();

            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(
                    &mut self.repair_timeline_filter,
                    "all".to_string(),
                    format!("All ({cnt_all})"),
                );
                ui.selectable_value(
                    &mut self.repair_timeline_filter,
                    "active".to_string(),
                    format!("Active ({cnt_active})"),
                );
                ui.selectable_value(
                    &mut self.repair_timeline_filter,
                    "healed".to_string(),
                    format!("Auto-Healed ({cnt_healed})"),
                );
                ui.selectable_value(
                    &mut self.repair_timeline_filter,
                    "warnings".to_string(),
                    format!("Warnings ({cnt_warn})"),
                );

                if !available_nodes.is_empty() {
                    ui.add_space(6.0);
                    let selected_node_lbl = if self.repair_timeline_node_filter == "all" {
                        "All nodes".to_string()
                    } else {
                        self.repair_timeline_node_filter.clone()
                    };
                    egui::ComboBox::from_id_salt("timeline_node_filter")
                        .selected_text(selected_node_lbl)
                        .width(136.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.repair_timeline_node_filter,
                                "all".to_string(),
                                "All nodes",
                            );
                            for node_name in &available_nodes {
                                ui.selectable_value(
                                    &mut self.repair_timeline_node_filter,
                                    node_name.clone(),
                                    node_name.as_str(),
                                );
                            }
                        });
                }

                if !filtered_ids.is_empty() {
                    ui.add_space(6.0);
                    if ui.small_button("Expand all").clicked() {
                        self.repair_timeline_collapsed_active.clear();
                        for id in &filtered_ids {
                            self.repair_timeline_expanded.insert(id.clone());
                        }
                    }
                    if ui.small_button("Collapse all").clicked() {
                        self.repair_timeline_expanded.clear();
                        for c in &cards {
                            if c.category == RepairCardCategory::ActiveOrApproval {
                                self.repair_timeline_collapsed_active.insert(c.id.clone());
                            }
                        }
                    }
                }
            });
            ui.add_space(10.0);

            let filtered: Vec<&CausalRepairCard> = cards
                .iter()
                .filter(|c| {
                    let cat_ok = match self.repair_timeline_filter.as_str() {
                        "healed" => c.category == RepairCardCategory::AutoHealed,
                        "active" => c.category == RepairCardCategory::ActiveOrApproval,
                        "warnings" => c.category == RepairCardCategory::Warning,
                        _ => true,
                    };
                    let node_ok = self.repair_timeline_node_filter == "all"
                        || c.node_label
                            .eq_ignore_ascii_case(&self.repair_timeline_node_filter);
                    cat_ok && node_ok
                })
                .take(20)
                .collect();

            if cards.is_empty() {
                ui.label(
                    RichText::new("No incidents recorded. Fleet telemetry is nominal.")
                        .color(TEXT_MUTED)
                        .size(12.0),
                );
            } else if filtered.is_empty() {
                ui.label(
                    RichText::new("No timeline events match the current filter.")
                        .color(TEXT_MUTED)
                        .size(12.0),
                );
            } else {
                // Group strictly consecutive entries by local day bucket (`Today`, `Yesterday`, `21 Dec`)
                let mut groups: Vec<(&str, Vec<&CausalRepairCard>)> = Vec::new();
                for card in filtered {
                    if let Some(last) = groups.last_mut() {
                        if last.0 == card.day_bucket.as_str() {
                            last.1.push(card);
                            continue;
                        }
                    }
                    groups.push((card.day_bucket.as_str(), vec![card]));
                }

                let stage_labels = ["Observed", "Diagnosed", "Action", "Outcome"];

                for (group_idx, (day_label, group_cards)) in groups.into_iter().enumerate() {
                    if group_idx > 0 {
                        ui.add_space(10.0);
                    }
                    // Day section header with horizontal divider rule
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(day_label.to_ascii_uppercase())
                                .color(TEXT_DIM)
                                .strong()
                                .size(10.2),
                        );
                        ui.label(
                            RichText::new(format!("({})", group_cards.len()))
                                .color(TEXT_DIM)
                                .size(10.0),
                        );
                        let rem_w = ui.available_width().max(12.0);
                        let (line_rect, _) =
                            ui.allocate_exact_size(egui::vec2(rem_w, 12.0), egui::Sense::hover());
                        ui.painter().line_segment(
                            [
                                Pos2::new(line_rect.left() + 6.0, line_rect.center().y),
                                Pos2::new(line_rect.right(), line_rect.center().y),
                            ],
                            Stroke::new(1.0_f32, BORDER_SUBTLE),
                        );
                    });
                    ui.add_space(4.0);

                    let group_len = group_cards.len();
                    for (idx_in_group, card) in group_cards.into_iter().enumerate() {
                        let is_first = idx_in_group == 0;
                        let is_last = idx_in_group + 1 == group_len;
                        let is_active_cat = card.category == RepairCardCategory::ActiveOrApproval;
                        let is_expanded = if is_active_cat {
                            !self.repair_timeline_collapsed_active.contains(&card.id)
                        } else {
                            self.repair_timeline_expanded.contains(&card.id)
                        };

                        let row_resp = ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;

                            // 1. Left Timestamp Gutter (62 px)
                            ui.allocate_ui_with_layout(
                                egui::vec2(62.0, 28.0),
                                egui::Layout::top_down(egui::Align::Max),
                                |ui| {
                                    ui.add_space(6.0);
                                    let hh = if card.timestamp_hhmm.is_empty() {
                                        "--:--"
                                    } else {
                                        card.timestamp_hhmm.as_str()
                                    };
                                    ui.label(
                                        RichText::new(hh)
                                            .color(TEXT_PRIMARY)
                                            .monospace()
                                            .size(11.2),
                                    );
                                    if !card.relative_age.is_empty() {
                                        ui.label(
                                            RichText::new(&card.relative_age)
                                                .color(TEXT_DIM)
                                                .size(9.5),
                                        );
                                    }
                                },
                            );

                            // 2. Vertical Timeline Spine Reservation (28 px - painted after row height is known)
                            let spine_x = ui.cursor().left() + 14.0;
                            ui.add_space(28.0);

                            // 3. Right Event Body (clickable scannable header + expandable connected causal stepper)
                            let body_w = ui.available_width().max(200.0);
                            let row_fill = if is_expanded {
                                BG_SURFACE
                            } else {
                                BG_INSET
                            };
                            let row_stroke = if is_active_cat {
                                Stroke::new(
                                    1.0_f32,
                                    Color32::from_rgba_unmultiplied(
                                        card.outcome_color.r(),
                                        card.outcome_color.g(),
                                        card.outcome_color.b(),
                                        115,
                                    ),
                                )
                            } else if is_expanded {
                                Stroke::new(1.0_f32, BORDER_STRONG)
                            } else {
                                Stroke::new(1.0_f32, BORDER_SUBTLE)
                            };

                            let mut toggle_clicked = false;
                            let mut raw_toggled = false;
                            Frame::new()
                                .fill(row_fill)
                                .stroke(row_stroke)
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(Margin::symmetric(11, 7))
                                .show(ui, |ui| {
                                    let inner_w = (body_w - 22.0).max(160.0);
                                    // Must explicitly switch to vertical layout inside outer `horizontal_top`,
                                    // otherwise header, summary, and 4-step stepper lay out side-by-side off-screen.
                                    ui.vertical(|ui| {
                                    ui.set_width(inner_w);
                                    ui.set_max_width(inner_w);
                                    ui.spacing_mut().item_spacing.x = 7.0;

                                    // Compact clickable headline bar
                                    let hdr = ui.horizontal_wrapped(|ui| {
                                        let chev = if is_expanded { "v" } else { ">" };
                                        let chev_btn = ui.add(
                                            egui::Button::new(
                                                RichText::new(chev)
                                                    .color(TEXT_DIM)
                                                    .monospace()
                                                    .size(10.5),
                                            )
                                            .fill(Color32::TRANSPARENT)
                                            .stroke(Stroke::NONE)
                                            .min_size(egui::vec2(16.0, 18.0)),
                                        );
                                        if chev_btn.clicked() {
                                            toggle_clicked = true;
                                        }

                                        badge(ui, &card.node_label, ACCENT_CYAN);

                                        let headline_resp = ui.add(
                                            egui::Label::new(
                                                RichText::new(&card.headline)
                                                    .color(TEXT_PRIMARY)
                                                    .strong()
                                                    .size(12.2),
                                            )
                                            .sense(egui::Sense::click()),
                                        );
                                        if headline_resp.clicked() {
                                            toggle_clicked = true;
                                        }

                                        // Compact 4-dot causal micro-track (Observe -> Diagnose -> Action -> Outcome)
                                        let (track_r, track_resp) = ui.allocate_exact_size(
                                            egui::vec2(48.0, 16.0),
                                            egui::Sense::click(),
                                        );
                                        if track_resp.clicked() {
                                            toggle_clicked = true;
                                        }
                                        let p_trk = ui.painter();
                                        let ty = track_r.center().y;
                                        let xs = [
                                            track_r.left() + 5.0,
                                            track_r.left() + 17.5,
                                            track_r.left() + 30.0,
                                            track_r.left() + 42.5,
                                        ];
                                        for i in 0..3 {
                                            let seg_col = if matches!(
                                                card.stages[i].0,
                                                StageVisualState::Done
                                            ) {
                                                Color32::from_rgba_unmultiplied(
                                                    STATE_OK.r(),
                                                    STATE_OK.g(),
                                                    STATE_OK.b(),
                                                    120,
                                                )
                                            } else {
                                                BORDER_SUBTLE
                                            };
                                            p_trk.line_segment(
                                                [Pos2::new(xs[i], ty), Pos2::new(xs[i + 1], ty)],
                                                Stroke::new(1.2_f32, seg_col),
                                            );
                                        }
                                        for (i, &x) in xs.iter().enumerate() {
                                            let c = card.stages[i].0.color();
                                            if card.stages[i].0 == StageVisualState::Active {
                                                p_trk.circle_stroke(
                                                    Pos2::new(x, ty),
                                                    4.2,
                                                    Stroke::new(1.1_f32, c),
                                                );
                                                p_trk.circle_filled(Pos2::new(x, ty), 2.1, c);
                                            } else {
                                                p_trk.circle_filled(Pos2::new(x, ty), 2.8, c);
                                            }
                                        }
                                        track_resp.on_hover_text(
                                            "Causal chain progress: Observed -> Diagnosed -> Action -> Outcome",
                                        );

                                        badge(ui, &card.outcome_badge, card.outcome_color);
                                    });
                                    if hdr.response.hovered() {
                                        ui.painter().rect_stroke(
                                            hdr.response.rect.expand(2.0),
                                            CornerRadius::same(5),
                                            Stroke::new(0.6_f32, BG_HOVER),
                                            egui::StrokeKind::Inside,
                                        );
                                    }

                                    // Compact 1-line summary when collapsed
                                    if !is_expanded && !card.summary_line.is_empty() {
                                        ui.add_space(2.0);
                                        ui.horizontal(|ui| {
                                            ui.add_space(22.0);
                                            let sum_resp = ui.add(
                                                egui::Label::new(
                                                    RichText::new(&card.summary_line)
                                                        .color(TEXT_DIM)
                                                        .size(10.8),
                                                )
                                                .truncate()
                                                .sense(egui::Sense::click()),
                                            );
                                            if sum_resp.clicked() {
                                                toggle_clicked = true;
                                            }
                                        });
                                    }

                                    // Expanded: Clean Connected 4-Step Horizontal Causal Stepper (no boxy nested cards)
                                    if is_expanded {
                                        ui.add_space(8.0);
                                        let cols_n = if ui.available_width() >= 640.0 {
                                            4
                                        } else if ui.available_width() >= 340.0 {
                                            2
                                        } else {
                                            1
                                        };
                                        for (chunk_idx, idxs) in
                                            [0usize, 1, 2, 3].chunks(cols_n).enumerate()
                                        {
                                            if chunk_idx > 0 {
                                                ui.add_space(8.0);
                                            }
                                            ui.columns(idxs.len(), |cols| {
                                                for (pos, &s_idx) in idxs.iter().enumerate() {
                                                    let col_ui = &mut cols[pos];
                                                    let (s_state, ref s_text) = card.stages[s_idx];
                                                    let s_col = s_state.color();

                                                    // Step header: numbered circle + title + connector line to next step
                                                    col_ui.horizontal(|ui| {
                                                        let (circ_r, _) = ui.allocate_exact_size(
                                                            egui::vec2(18.0, 18.0),
                                                            egui::Sense::hover(),
                                                        );
                                                        let p = ui.painter();
                                                        let c_pos = circ_r.center();
                                                        p.circle_filled(
                                                            c_pos,
                                                            8.5,
                                                            Color32::from_rgba_unmultiplied(
                                                                s_col.r(),
                                                                s_col.g(),
                                                                s_col.b(),
                                                                36,
                                                            ),
                                                        );
                                                        p.circle_stroke(
                                                            c_pos,
                                                            8.5,
                                                            Stroke::new(1.1_f32, s_col),
                                                        );
                                                        p.text(
                                                            c_pos,
                                                            egui::Align2::CENTER_CENTER,
                                                            format!("{}", s_idx + 1),
                                                            egui::FontId::monospace(9.5),
                                                            s_col,
                                                        );
                                                        ui.label(
                                                            RichText::new(stage_labels[s_idx])
                                                                .color(s_col)
                                                                .strong()
                                                                .size(11.0),
                                                        );
                                                        if s_idx < 3 && pos + 1 < idxs.len() {
                                                            let rw = ui.available_width().max(8.0);
                                                            let (lr, _) = ui.allocate_exact_size(
                                                                egui::vec2(rw, 18.0),
                                                                egui::Sense::hover(),
                                                            );
                                                            ui.painter().line_segment(
                                                                [
                                                                    Pos2::new(
                                                                        lr.left() + 4.0,
                                                                        lr.center().y,
                                                                    ),
                                                                    Pos2::new(
                                                                        lr.right() - 2.0,
                                                                        lr.center().y,
                                                                    ),
                                                                ],
                                                                Stroke::new(
                                                                    1.1_f32,
                                                                    Color32::from_rgba_unmultiplied(
                                                                        s_col.r(),
                                                                        s_col.g(),
                                                                        s_col.b(),
                                                                        95,
                                                                    ),
                                                                ),
                                                            );
                                                        }
                                                    });
                                                    col_ui.add_space(3.0);
                                                    col_ui.horizontal(|ui| {
                                                        ui.add_space(22.0);
                                                        ui.add(
                                                            egui::Label::new(
                                                                RichText::new(s_text)
                                                                    .color(TEXT_MUTED)
                                                                    .size(11.0),
                                                            )
                                                            .wrap(),
                                                        );
                                                    });
                                                }
                                            });
                                        }

                                        if let Some(ref raw) = card.raw_trace {
                                            ui.add_space(5.0);
                                            let show_raw =
                                                self.repair_timeline_show_raw.contains(&card.id);
                                            ui.horizontal(|ui| {
                                                let lbl = if show_raw {
                                                    "Hide technical details"
                                                } else {
                                                    "Show technical details"
                                                };
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new(lbl)
                                                                .color(TEXT_DIM)
                                                                .size(10.0),
                                                        )
                                                        .fill(Color32::TRANSPARENT)
                                                        .stroke(Stroke::NONE),
                                                    )
                                                    .clicked()
                                                {
                                                    raw_toggled = true;
                                                }
                                            });
                                            if show_raw {
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(raw)
                                                            .color(TEXT_DIM)
                                                            .monospace()
                                                            .size(9.8),
                                                    )
                                                    .wrap(),
                                                );
                                            }
                                        }
                                    }
                                    });
                                });

                            if toggle_clicked {
                                if is_active_cat {
                                    if is_expanded {
                                        self.repair_timeline_collapsed_active
                                            .insert(card.id.clone());
                                    } else {
                                        self.repair_timeline_collapsed_active.remove(&card.id);
                                    }
                                } else if is_expanded {
                                    self.repair_timeline_expanded.remove(&card.id);
                                } else {
                                    self.repair_timeline_expanded.insert(card.id.clone());
                                }
                            }
                            if raw_toggled
                                && !self.repair_timeline_show_raw.remove(&card.id)
                            {
                                self.repair_timeline_show_raw.insert(card.id.clone());
                            }

                            spine_x
                        });

                        // Paint the continuous vertical timeline rail & node dot for this row
                        let spine_x = row_resp.inner;
                        let row_rect = row_resp.response.rect;
                        let dot_y = row_rect.top() + 16.5;
                        let rail_top = if is_first { dot_y } else { row_rect.top() - 6.0 };
                        let rail_bot = if is_last { dot_y } else { row_rect.bottom() + 6.0 };
                        let p_spine = ui.painter();
                        if rail_bot > rail_top + 1.0 {
                            p_spine.line_segment(
                                [Pos2::new(spine_x, rail_top), Pos2::new(spine_x, rail_bot)],
                                Stroke::new(1.5_f32, BORDER_SUBTLE),
                            );
                        }
                        if is_active_cat {
                            p_spine.circle_filled(
                                Pos2::new(spine_x, dot_y),
                                7.2,
                                Color32::from_rgba_unmultiplied(
                                    card.outcome_color.r(),
                                    card.outcome_color.g(),
                                    card.outcome_color.b(),
                                    48,
                                ),
                            );
                            p_spine.circle_stroke(
                                Pos2::new(spine_x, dot_y),
                                5.5,
                                Stroke::new(1.4_f32, card.outcome_color),
                            );
                            p_spine.circle_filled(
                                Pos2::new(spine_x, dot_y),
                                2.6,
                                card.outcome_color,
                            );
                        } else {
                            p_spine.circle_filled(Pos2::new(spine_x, dot_y), 5.6, BG_INSET);
                            p_spine.circle_filled(
                                Pos2::new(spine_x, dot_y),
                                4.0,
                                card.outcome_color,
                            );
                        }

                        ui.add_space(6.0);
                    }
                }
            }
        });
    }
}
