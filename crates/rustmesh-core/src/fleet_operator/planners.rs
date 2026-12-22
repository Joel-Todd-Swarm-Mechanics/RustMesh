//! Standalone KV auto-tuner, P2P BLAKE3 shard swarm, standby failover, and PII trace scrubber.

use super::*;

// ============================================================================
// 11. AUTONOMOUS FLEET OPERATOR & PROACTIVE PATROL ENGINE
//     MAPE-K + Active Inference World Model (Variational Free Energy) +
//     Counterfactual Safety Verification + Episodic Memory + Training Export +
//     KV Auto-Tuner + P2P BLAKE3 Shard Swarm + Active-Standby Hub Failover
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvAutoTuneRequest {
    pub model_name: String,
    pub model_weight_gb: f64,
    pub total_layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub available_vram_mib: u64,
    pub target_context_tokens: u32,
    pub target_parallel_slots: u32,
    pub current_kv_quant: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvAutoTunePlan {
    pub model_name: String,
    pub current_kv_quant: String,
    pub recommended_kv_quant: String,
    pub recommended_context_bucket: u32,
    pub recommended_parallel_slots: u32,
    pub current_kv_vram_mib: u64,
    pub recommended_kv_vram_mib: u64,
    pub vram_saved_mib: u64,
    pub extra_context_multiplier: f64,
    pub dynamic_quant_suggestion: String,
    pub rationale: String,
}

/// Computes exact KV-cache memory in `f16` vs `q8_0` vs `q4_0` and recommends optimal KV quant,
/// power-of-2 context bucket, and parallel slot count to maximise usable VRAM headroom.
pub fn plan_kv_quantisation_auto_tune(req: &KvAutoTuneRequest) -> KvAutoTunePlan {
    let bytes_per_elem = |q: &str| -> f64 {
        match q.trim().to_ascii_lowercase().as_str() {
            "q4_0" | "q4_1" | "iq4_nl" => 0.5625,
            "q5_0" | "q5_1" => 0.6875,
            "q8_0" => 1.0625,
            _ => 2.0, // f16/bf16
        }
    };
    let layers = req.total_layers.max(1) as f64;
    let kv_heads = req.kv_heads.max(1) as f64;
    let head_dim = req.head_dim.max(32) as f64;
    let slots = req.target_parallel_slots.clamp(1, 16);
    let snapped_ctx = snap_pow2_ctx(req.target_context_tokens.clamp(2_048, 131_072));
    let total_tokens = (snapped_ctx as f64) * (slots as f64);

    let calc_kv_mib = |q: &str, toks: f64| -> u64 {
        // 2 tensors (K + V) * layers * kv_heads * head_dim * bytes_per_elem * total_tokens
        let bytes = 2.0 * layers * kv_heads * head_dim * bytes_per_elem(q) * toks;
        (bytes / (1024.0 * 1024.0)).ceil() as u64
    };

    let cur_q = if req.current_kv_quant.trim().is_empty() {
        "f16".to_string()
    } else {
        req.current_kv_quant.trim().to_ascii_lowercase()
    };
    let cur_kv_mib = calc_kv_mib(&cur_q, total_tokens);
    let weight_mib = (req.model_weight_gb.max(0.5) * 1024.0).ceil() as u64;
    let headroom_mib = req.available_vram_mib.saturating_sub(weight_mib + 768);

    let q8_mib = calc_kv_mib("q8_0", total_tokens);
    let q4_mib = calc_kv_mib("q4_0", total_tokens);

    let (rec_q, rec_kv_mib, rec_slots, rec_ctx) = if q8_mib <= headroom_mib {
        ("q8_0".to_string(), q8_mib, slots, snapped_ctx)
    } else if q4_mib <= headroom_mib {
        ("q4_0".to_string(), q4_mib, slots, snapped_ctx)
    } else {
        let reduced_slots = (slots / 2).max(1);
        let reduced_ctx = snap_pow2_ctx((snapped_ctx / 2).max(4_096));
        let shrunk_mib = calc_kv_mib("q4_0", (reduced_ctx as f64) * (reduced_slots as f64));
        ("q4_0".to_string(), shrunk_mib, reduced_slots, reduced_ctx)
    };

    let saved = cur_kv_mib.saturating_sub(rec_kv_mib);
    let mult = if rec_kv_mib > 0 {
        ((cur_kv_mib as f64 / rec_kv_mib as f64) * 100.0).round() / 100.0
    } else {
        1.0
    };
    let dyn_quant = if req.model_weight_gb >= 18.0 {
        "UD-Q4_K_XL or IQ4_XS (keeps attention/output at Q6_K/Q8_0 while compressing FFN to ~4.2 bpw)".to_string()
    } else {
        "Q4_K_M / Q6_K_XL (near-lossless quality with zero PCIe spillover)".to_string()
    };
    let rationale = format!(
        "Switching KV cache {} -> {} cuts KV VRAM from {} MiB to {} MiB (saves {} MiB, {:.2}x context headroom) with --flash-attn on & --cache-reuse 256.",
        cur_q, rec_q, cur_kv_mib, rec_kv_mib, saved, mult
    );
    KvAutoTunePlan {
        model_name: req.model_name.clone(),
        current_kv_quant: cur_q,
        recommended_kv_quant: rec_q,
        recommended_context_bucket: rec_ctx,
        recommended_parallel_slots: rec_slots,
        current_kv_vram_mib: cur_kv_mib,
        recommended_kv_vram_mib: rec_kv_mib,
        vram_saved_mib: saved,
        extra_context_multiplier: mult,
        dynamic_quant_suggestion: dyn_quant,
        rationale,
    }
}

fn snap_pow2_ctx(ctx: u32) -> u32 {
    for b in [
        4_096u32, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576, 2_097_152,
        4_194_304,
    ] {
        if ctx <= b {
            return b;
        }
    }
    4_194_304
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmSeederNode {
    pub node_id: String,
    pub link_gbps: f64,
    pub rtt_ms: f64,
    pub has_complete_shard: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmChunkAssignment {
    pub seeder_node_id: String,
    pub chunk_start_index: u64,
    pub chunk_count: u64,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub estimated_transfer_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct P2pShardSwarmPlan {
    pub file_name: String,
    pub total_size_bytes: u64,
    pub chunk_size_bytes: u64,
    pub total_chunks: u64,
    pub active_seeder_count: usize,
    pub aggregate_swarm_gbps: f64,
    pub estimated_swarm_secs: f64,
    pub hub_only_secs: f64,
    pub speedup_vs_hub_only_x: f64,
    pub assignments: Vec<SwarmChunkAssignment>,
}

/// Plans a BitTorrent-style chunked BLAKE3 P2P shard distribution across the Hub + any peers
/// that already cache the target GGUF, scaling cold model loads linearly with seeder count.
pub fn plan_p2p_blake3_shard_swarm(
    file_name: &str,
    total_size_bytes: u64,
    chunk_size_bytes: u64,
    seeders: &[SwarmSeederNode],
) -> P2pShardSwarmPlan {
    let chunk = chunk_size_bytes.clamp(1024 * 1024, 16 * 1024 * 1024);
    let total_chunks = total_size_bytes.div_ceil(chunk).max(1);
    let active: Vec<&SwarmSeederNode> = seeders.iter().filter(|s| s.has_complete_shard).collect();
    if active.is_empty() {
        return P2pShardSwarmPlan {
            file_name: file_name.to_string(),
            total_size_bytes,
            chunk_size_bytes: chunk,
            total_chunks,
            active_seeder_count: 0,
            aggregate_swarm_gbps: 0.0,
            estimated_swarm_secs: 0.0,
            hub_only_secs: 0.0,
            speedup_vs_hub_only_x: 1.0,
            assignments: Vec::new(),
        };
    }

    // Weight chunks proportional to each seeder's effective throughput (link_gbps penalized slightly by RTT)
    let weights: Vec<f64> = active
        .iter()
        .map(|s| (s.link_gbps.max(0.05)) / (1.0 + s.rtt_ms.max(0.0) / 50.0))
        .collect();
    let total_weight: f64 = weights.iter().sum::<f64>().max(0.01);
    let aggregate_gbps: f64 = active.iter().map(|s| s.link_gbps.max(0.05)).sum();
    let hub_gbps = active[0].link_gbps.max(0.05);

    let mut assignments = Vec::with_capacity(active.len());
    let mut cursor_chunk = 0u64;
    for (idx, s) in active.iter().enumerate() {
        let share = if idx + 1 == active.len() {
            total_chunks.saturating_sub(cursor_chunk)
        } else {
            ((total_chunks as f64) * (weights[idx] / total_weight)).round() as u64
        };
        let share = share.min(total_chunks.saturating_sub(cursor_chunk));
        if share == 0 {
            continue;
        }
        let byte_offset = cursor_chunk * chunk;
        let byte_length = (share * chunk).min(total_size_bytes.saturating_sub(byte_offset));
        let eff_bytes_per_sec = (s.link_gbps.max(0.05) * 1_000_000_000.0 / 8.0) * 0.85;
        let est_s = ((byte_length as f64 / eff_bytes_per_sec) * 100.0).round() / 100.0;
        assignments.push(SwarmChunkAssignment {
            seeder_node_id: s.node_id.clone(),
            chunk_start_index: cursor_chunk,
            chunk_count: share,
            byte_offset,
            byte_length,
            estimated_transfer_secs: est_s,
        });
        cursor_chunk = cursor_chunk.saturating_add(share);
    }

    let swarm_secs = assignments
        .iter()
        .map(|a| a.estimated_transfer_secs)
        .fold(0.0f64, f64::max);
    let hub_only_secs = (((total_size_bytes as f64) / ((hub_gbps * 1_000_000_000.0 / 8.0) * 0.85)) * 100.0).round() / 100.0;
    let speedup = if swarm_secs > 0.01 {
        ((hub_only_secs / swarm_secs) * 100.0).round() / 100.0
    } else {
        1.0
    };

    P2pShardSwarmPlan {
        file_name: file_name.to_string(),
        total_size_bytes,
        chunk_size_bytes: chunk,
        total_chunks,
        active_seeder_count: active.len(),
        aggregate_swarm_gbps: (aggregate_gbps * 100.0).round() / 100.0,
        estimated_swarm_secs: swarm_secs,
        hub_only_secs,
        speedup_vs_hub_only_x: speedup.max(1.0),
        assignments,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StandbyHubCandidate {
    pub node_id: String,
    pub hostname: String,
    pub os_family: String,
    pub usable_vram_mib: u64,
    pub link_gbps: f64,
    pub rtt_ms: f64,
    pub healthy: bool,
    pub auth_verified: bool,
    pub auto_start_installed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StandbyHubFailoverPlan {
    pub primary_hub_id: String,
    pub standby_ready: bool,
    pub promoted_standby_node_id: Option<String>,
    pub failover_trigger_secs: u64,
    pub standby_score: f64,
    pub rationale: String,
}

/// Evaluates Active-Standby Hub Failover readiness across enrolled peers so the cluster knows
/// which GPU peer (e.g. secondary RTX 3090 server) should take over `/v1` API leadership if the primary hub reboots.
pub fn evaluate_standby_hub_failover(
    primary_hub_id: &str,
    candidates: &[StandbyHubCandidate],
) -> StandbyHubFailoverPlan {
    let mut best: Option<(&StandbyHubCandidate, f64)> = None;
    for c in candidates {
        if !c.healthy || !c.auth_verified {
            continue;
        }
        let mut score = (c.usable_vram_mib as f64 / 1024.0) * 2.5
            + c.link_gbps.min(10.0) * 8.0
            - c.rtt_ms.min(100.0) * 0.4;
        if c.auth_verified {
            score += 20.0;
        }
        if c.auto_start_installed {
            score += 15.0;
        }
        if best.is_none_or(|(_, bs)| score > bs) {
            best = Some((c, score));
        }
    }
    match best {
        Some((winner, sc)) => StandbyHubFailoverPlan {
            primary_hub_id: primary_hub_id.to_string(),
            standby_ready: true,
            promoted_standby_node_id: Some(winner.node_id.clone()),
            failover_trigger_secs: 10,
            standby_score: (sc * 10.0).round() / 10.0,
            rationale: format!(
                "'{}' ({}, {:.1} GB free, {:.2} ms RTT, auth={}) is elected hot-standby hub (promotes if '{}' misses >10s heartbeats).",
                winner.node_id,
                winner.hostname,
                winner.usable_vram_mib as f64 / 1024.0,
                winner.rtt_ms,
                winner.auth_verified,
                primary_hub_id
            ),
        },
        None => StandbyHubFailoverPlan {
            primary_hub_id: primary_hub_id.to_string(),
            standby_ready: false,
            promoted_standby_node_id: None,
            failover_trigger_secs: 10,
            standby_score: 0.0,
            rationale: "No healthy enrolled peer available for hot-standby failover yet.".to_string(),
        },
    }
}


/// Scrubs IPv4/IPv6 addresses, MAC addresses, Tailscale/mDNS hostnames, Windows SIDs,
/// OS filesystem, drive, user-home, and UNC paths, join tickets, and API tokens from Fixer LLM
/// telemetry strings before writing opt-in JSONL training records (zero PII, cloud-safe).
pub fn scrub_text_for_training_trace(raw: &str) -> String {
    let mut out_tokens = Vec::new();
    for tok in raw.split_whitespace() {
        let stripped = tok.trim_matches(|c: char| {
            matches!(c, ',' | ';' | ')' | '(' | '[' | ']' | '{' | '}' | '"' | '\'' | '<' | '>')
        });
        let low = stripped.to_ascii_lowercase();
        if low.starts_with("rustmesh1:") {
            out_tokens.push("<redacted_ticket>".to_string());
            continue;
        }
        if low.starts_with("rmk_")
            || low.starts_with("sk-")
            || low.starts_with("ghp_")
            || low.starts_with("github_pat_")
        {
            out_tokens.push("<redacted_token>".to_string());
            continue;
        }
        if low.starts_with("s-1-5-21-")
            && stripped[9..].chars().all(|c| c.is_ascii_digit() || c == '-')
        {
            out_tokens.push("<win_sid>".to_string());
            continue;
        }
        let is_mac = {
            let parts: Vec<&str> = stripped.split([':', '-']).collect();
            parts.len() == 6
                && parts
                    .iter()
                    .all(|p| p.len() == 2 && p.chars().all(|c| c.is_ascii_hexdigit()))
        };
        if is_mac {
            out_tokens.push(tok.replace(stripped, "02:00:00:00:00:01"));
            continue;
        }
        let is_ipv4 = {
            let host_part = stripped
                .strip_prefix("http://")
                .or_else(|| stripped.strip_prefix("https://"))
                .unwrap_or(stripped)
                .split([':', '/'])
                .next()
                .unwrap_or(stripped);
            let parts: Vec<&str> = host_part.split('.').collect();
            parts.len() == 4
                && parts
                    .iter()
                    .all(|p| !p.is_empty() && p.parse::<u8>().is_ok())
        };
        if is_ipv4 {
            let host_part = stripped
                .strip_prefix("http://")
                .or_else(|| stripped.strip_prefix("https://"))
                .unwrap_or(stripped)
                .split([':', '/'])
                .next()
                .unwrap_or(stripped);
            out_tokens.push(tok.replace(host_part, "192.0.2.10"));
            continue;
        }
        let is_ipv6 = {
            let candidate = stripped.trim_matches(|c| c == '[' || c == ']');
            let colon_cnt = candidate.chars().filter(|&c| c == ':').count();
            colon_cnt >= 2
                && candidate
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.' || c == '%')
                && candidate.chars().any(|c| c.is_ascii_hexdigit())
        };
        if is_ipv6 {
            out_tokens.push("2001:db8::1".to_string());
            continue;
        }
        let host_only = low
            .strip_prefix("http://")
            .or_else(|| low.strip_prefix("https://"))
            .unwrap_or(&low)
            .split([':', '/'])
            .next()
            .unwrap_or(&low);
        if host_only.ends_with(".ts.net") || host_only.ends_with(".local") {
            out_tokens.push("peer.example.invalid".to_string());
            continue;
        }
        let is_win_drive_or_unc = (stripped.len() >= 3
            && stripped.as_bytes()[0].is_ascii_alphabetic()
            && stripped.as_bytes()[1] == b':'
            && matches!(stripped.as_bytes()[2], b'\\' | b'/'))
            || stripped.starts_with("\\\\");
        let has_unix_user_or_vol = low.starts_with("/root/")
            || low.starts_with("~/")
            || {
                let mut prev = "";
                let mut hit = false;
                for seg in stripped.split(['\\', '/']) {
                    if (prev.eq_ignore_ascii_case("users")
                        || prev.eq_ignore_ascii_case("home")
                        || prev.eq_ignore_ascii_case("volumes"))
                        && !seg.is_empty()
                    {
                        hit = true;
                        break;
                    }
                    prev = seg;
                }
                hit
            };
        if is_win_drive_or_unc || has_unix_user_or_vol {
            out_tokens.push("<user_path>".to_string());
        } else {
            out_tokens.push(tok.to_string());
        }
    }
    out_tokens.join(" ")
}

/// Recursively scrubs every string value inside a parsed JSON AST (`P0-14` fix) so JSON escaping
/// (`\"`, `\\`) and structure are 100% preserved and can never be corrupted by raw string replacement.
pub fn scrub_json_value_for_training_trace(val: &mut serde_json::Value) {
    match val {
        serde_json::Value::String(s) => {
            *s = scrub_text_for_training_trace(s);
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                scrub_json_value_for_training_trace(item);
            }
        }
        serde_json::Value::Object(map) => {
            for (_, v) in map.iter_mut() {
                scrub_json_value_for_training_trace(v);
            }
        }
        _ => {}
    }
}

/// Parses a single JSONL line into a `serde_json::Value`, scrubs all string leaves recursively,
/// and returns the clean AST (failing closed with `None` on malformed JSON).
pub fn scrub_jsonl_line_for_training_trace(raw_line: &str) -> Option<serde_json::Value> {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut val = serde_json::from_str::<serde_json::Value>(trimmed).ok()?;
    scrub_json_value_for_training_trace(&mut val);
    Some(val)
}

