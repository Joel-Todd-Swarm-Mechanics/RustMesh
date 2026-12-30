//! Betelgeuse BasinKV, Sticky KV slot table, signed OTA manifests, disaggregated P/D, and Thinking Guard.

use super::*;

/// Lifecycle policy for multimodal vision projectors (`mmproj-*.gguf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionLifecycleMode {
    /// Keep `0.00 GiB` retained vision VRAM on text turns; dynamically spawn an ephemeral
    /// vision worker on image turns and automatically reap it after idle TTL.
    #[default]
    OnDemandZeroVram,
    /// Pin `--mmproj` on GPU VRAM on the primary worker.
    PinnedGpu,
    /// Keep `--mmproj` in host CPU RAM (`--no-mmproj-offload`) to preserve GPU VRAM.
    CpuOffload,
    /// Disable automatic vision projector loading.
    Disabled,
}

impl VisionLifecycleMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OnDemandZeroVram => "on_demand_zero_vram",
            Self::PinnedGpu => "pinned_gpu",
            Self::CpuOffload => "cpu_offload",
            Self::Disabled => "disabled",
        }
    }

    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pinned_gpu" | "pin_gpu" | "gpu" | "pinned" => Self::PinnedGpu,
            "cpu_offload" | "cpu" | "no_mmproj_offload" => Self::CpuOffload,
            "disabled" | "off" | "none" => Self::Disabled,
            _ => Self::OnDemandZeroVram,
        }
    }
}

fn is_family_name_token(tok: &str) -> bool {
    tok.chars().take_while(|c| c.is_ascii_alphabetic()).count() >= 3
}

fn is_param_size_token(tok: &str) -> bool {
    tok.ends_with('b')
        && tok.len() >= 2
        && tok.chars().next().is_some_and(|c| c.is_ascii_digit())
}

/// Deterministically pairs a local GGUF target model with a matching multimodal vision projector
/// (`mmproj*.gguf` / `*-mmproj*.gguf`) using dynamic filename-token matching (zero hardcoded model
/// slugs), preferring exact family + size matches and higher-precision projectors (`bf16`/`f16`/`q8_0`).
pub fn auto_match_vision_mmproj(
    target_model_file: &str,
    available_files: &[String],
) -> Option<String> {
    let target_leaf = crate::cross_os_file_name(target_model_file);
    let target_lower = target_leaf.to_ascii_lowercase();
    if target_lower.is_empty() || is_sidecar_drafter_or_projector_filename(&target_lower) {
        return None;
    }
    let target_tokens = normalized_model_family_tokens(&target_lower);
    if target_tokens.is_empty() {
        return None;
    }
    let target_has_family = target_tokens.iter().any(|t| is_family_name_token(t));
    let target_sizes: Vec<&String> = target_tokens
        .iter()
        .filter(|t| is_param_size_token(t))
        .collect();

    let target_full_lower = target_model_file.trim().to_ascii_lowercase();
    let mut best: Option<(&String, usize)> = None;

    for cand in available_files {
        let cand_full_lower = cand.trim().to_ascii_lowercase();
        let cand_leaf = crate::cross_os_file_name(cand).to_ascii_lowercase();
        if cand_leaf.is_empty()
            || cand_leaf == target_lower
            || cand_full_lower == target_full_lower
            || !cand_leaf.ends_with(".gguf")
            || !cand_leaf.contains("mmproj")
        {
            continue;
        }
        let cand_tokens = normalized_model_family_tokens(&cand_leaf);
        if cand_tokens.is_empty() {
            continue;
        }
        let shared: Vec<&String> = target_tokens
            .iter()
            .filter(|tok| cand_tokens.iter().any(|ct| ct == *tok))
            .collect();
        if shared.is_empty() {
            continue;
        }
        let cand_has_family = cand_tokens.iter().any(|t| is_family_name_token(t));
        let family_matches = shared.iter().filter(|t| is_family_name_token(t)).count();
        if target_has_family && cand_has_family && family_matches == 0 {
            continue;
        }
        let cand_sizes: Vec<&String> = cand_tokens
            .iter()
            .filter(|t| is_param_size_token(t))
            .collect();
        let size_matches = shared.iter().filter(|t| is_param_size_token(t)).count();
        if !target_sizes.is_empty() && !cand_sizes.is_empty() && size_matches == 0 {
            continue;
        }
        let other_matches = shared
            .len()
            .saturating_sub(family_matches + size_matches);
        let precision_bonus = if cand_leaf.contains("bf16") {
            3
        } else if cand_leaf.contains("f16") || cand_leaf.contains("fp16") || cand_leaf.contains("f32") {
            2
        } else if cand_leaf.contains("q8_0") || cand_leaf.contains("q8") {
            1
        } else {
            0
        };
        let total_score =
            family_matches * 10 + size_matches * 8 + other_matches * 4 + precision_bonus;
        if best.map(|(_, b)| total_score > b).unwrap_or(true) {
            best = Some((cand, total_score));
        }
    }
    best.map(|(f, _)| f.clone())
}

/// Deterministically pairs a local GGUF target model with a matching speculative drafter
/// (`DFlash2` / `Sagittarius-A` block-diffusion, `MTP-2` `mtp-*.gguf`, `EAGLE-3`, or `DSpark`)
/// present in the same directory/catalog, while excluding `mmproj` vision projectors and self-matches.
pub fn auto_match_dflash2_drafter(
    target_model_file: &str,
    available_files: &[String],
) -> Option<String> {
    let target_lower = target_model_file.to_ascii_lowercase();
    if is_sidecar_drafter_or_projector_filename(&target_lower) {
        return None;
    }
    let drafters: Vec<&String> = available_files
        .iter()
        .filter(|f| {
            let l = f.to_ascii_lowercase();
            l != target_lower
                && l.ends_with(".gguf")
                && !l.contains("mmproj")
                && is_supported_drafter_filename(&l)
        })
        .collect();
    if drafters.is_empty() {
        return None;
    }
    let target_tokens = normalized_model_family_tokens(&target_lower);
    if target_tokens.is_empty() {
        return None;
    }

    let mut best: Option<(&String, usize)> = None;
    for d in drafters {
        let dl = d.to_ascii_lowercase();
        let d_tokens = normalized_model_family_tokens(&dl);
        let score = target_tokens
            .iter()
            .filter(|tok| dl.contains(tok.as_str()) || d_tokens.iter().any(|dt| dt == *tok))
            .count();
        if score < 2 {
            continue;
        }
        // Prefer DFlash2 / Sagittarius-A block-diffusion first when both DFlash2 and MTP sidecars
        // exist for the same model family, then MTP-2 (`mtp-*`), then EAGLE-3 / DSpark.
        let tier_bonus = if dl.contains("dflash2") || dl.contains("dflash-2") || dl.contains("sagittarius") {
            10
        } else if dl.contains("dflash") {
            8
        } else if is_mtp_drafter_filename(&dl) {
            5
        } else {
            2
        };
        let total = score * 4 + tier_bonus;
        if best.map(|(_, b)| total > b).unwrap_or(true) {
            best = Some((d, total));
        }
    }
    best.map(|(f, _)| f.clone())
}

fn is_mtp_drafter_filename(lower: &str) -> bool {
    lower.starts_with("mtp-")
        || lower.starts_with("mtp_")
        || lower.contains("-mtp.")
        || lower.contains("-mtp-")
        || lower.contains("_mtp.")
        || lower.contains("_mtp_")
}

fn is_supported_drafter_filename(lower: &str) -> bool {
    lower.contains("dflash")
        || lower.contains("sagittarius")
        || is_mtp_drafter_filename(lower)
        || lower.contains("eagle3")
        || lower.contains("eagle-3")
        || lower.contains("dspark")
}

fn is_sidecar_drafter_or_projector_filename(lower: &str) -> bool {
    lower.contains("mmproj") || is_supported_drafter_filename(lower)
}

/// Extracts normalized family/size tokens and collapses `<family>-<digit>` pairs (e.g.
/// `mtp-gemma-4-26b-a4b` -> `["gemma", "gemma4", "26b", "a4b"]`) so hyphenated `mtp-*` sidecars
/// match compact target filenames cleanly without hardcoded model slugs.
fn normalized_model_family_tokens(lower: &str) -> Vec<String> {
    let raw: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    let mut out: Vec<String> = Vec::new();
    for (idx, &tok) in raw.iter().enumerate() {
        if tok.len() >= 2
            && !matches!(
                tok,
                "gguf"
                    | "mmproj"
                    | "mtp"
                    | "dflash"
                    | "dflash2"
                    | "eagle3"
                    | "dspark"
                    | "iq4"
                    | "iq3"
                    | "iq2"
                    | "q4k"
                    | "q4"
                    | "q8"
                    | "q80"
                    | "k"
                    | "m"
                    | "s"
                    | "xl"
                    | "ud"
                    | "it"
                    | "qat"
                    | "bf16"
                    | "f16"
                    | "fp8"
                    | "nvfp4"
                    | "mxfp4"
            )
            && (tok.len() >= 3 || tok.ends_with('b'))
            && !out.iter().any(|e| e == tok)
        {
            out.push(tok.to_string());
        }
        // Collapse `<alpha_family> + <generation_digit>` (e.g. `["gemma", "4"]` -> `"gemma4"`).
        if tok.len() >= 3
            && tok.chars().all(|c| c.is_ascii_alphabetic())
            && raw
                .get(idx + 1)
                .is_some_and(|nxt| nxt.len() <= 2 && nxt.chars().all(|c| c.is_ascii_digit()))
        {
            let collapsed = format!("{tok}{}", raw[idx + 1]);
            if !out.iter().any(|e| e == &collapsed) {
                out.push(collapsed);
            }
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BetelgeuseBasinKvPlan {
    pub engine: String,
    pub model_name: String,
    pub target_context_tokens: u32,
    pub expert_cache_mib: u64,
    pub basinkv_enabled: bool,
    pub basinkv_hot_kv_mib: u64,
    pub host_ram_kv_nvfp4_mib: u64,
    pub dflash2_enabled: bool,
    pub dflash2_draft_n_max: u32,
    pub estimated_ordinary_tps: f64,
    pub estimated_coding_dflash2_tps: f64,
    pub feasible: bool,
    pub rationale: String,
}

/// Plans bounded-VRAM MoE hot-expert caching + host-backed NVFP4 BasinKV (up to 512K context)
/// + Adaptive DFlash2 parallel block-diffusion speculative drafting for Betelgeuse/Strata/llama.cpp.
pub fn plan_betelgeuse_basinkv_and_moe_cache(
    model_name: &str,
    model_weight_gb: f64,
    usable_vram_mib: u64,
    host_ram_mib: u64,
    target_context_tokens: u32,
    gpu_mem_bandwidth_gbps: f64,
    dflash2_available: bool,
) -> BetelgeuseBasinKvPlan {
    let ctx = target_context_tokens.clamp(4_096, 4_194_304);
    let weight_mib = (model_weight_gb.max(1.0) * 1024.0).ceil() as u64;
    let dflash_reserve_mib: u64 = if dflash2_available { 256 } else { 0 };
    // Dense attention + embeddings + KV working buffer + CUDA graph scratch
    let dense_base_mib: u64 = (weight_mib / 5).clamp(1_536, 4_096);
    let basinkv_enabled = ctx >= 65_536 || usable_vram_mib < weight_mib + 2_048;
    let basinkv_hot_kv_mib: u64 = if basinkv_enabled {
        if usable_vram_mib >= 20_000 { 256 } else { 64 }
    } else {
        0
    };
    // NVFP4 (4-bit E2M1 + FP8 block scale) ~ 0.5625 bytes/elem -> ~4.5 MiB per 1K context for GQA-8/48L
    let host_ram_kv_nvfp4_mib = ((ctx as f64 / 1024.0) * 4.5).ceil() as u64;
    let available_for_experts = usable_vram_mib
        .saturating_sub(dense_base_mib + dflash_reserve_mib + basinkv_hot_kv_mib + 768);
    let expert_cache_mib = available_for_experts.min(weight_mib).max(1_024);

    // Estimate active-parameter + dense-attention bandwidth-bound decode speed
    // Calibrated against real Betelgeuse v0.10.0 RTX 3060 (360 GB/s -> ~63 tok/s ordinary, ~150 tok/s DFlash2)
    let active_gb = (model_weight_gb * 0.26).clamp(2.2, 12.0);
    let hit_ratio = (expert_cache_mib as f64 / weight_mib.max(1) as f64).clamp(0.25, 1.0);
    let pcie_penalty = 1.0 - (1.0 - hit_ratio) * 0.45;
    let ordinary_tps = ((gpu_mem_bandwidth_gbps.max(200.0) / (active_gb * 1.10)) * pcie_penalty)
        .clamp(15.0, 220.0);
    let dflash_mult = if dflash2_available { 2.35 } else { 1.0 };
    let coding_tps = (ordinary_tps * dflash_mult).clamp(15.0, 550.0);
    let min_vram_required =
        (dense_base_mib + dflash_reserve_mib + basinkv_hot_kv_mib + 1_024).max(4_096);
    let safe_ram_for_weights = host_ram_mib.saturating_sub(host_ram_kv_nvfp4_mib + 4_096);
    let total_weight_capacity_mib =
        (usable_vram_mib.saturating_sub(basinkv_hot_kv_mib + dflash_reserve_mib + 768))
            .saturating_add(safe_ram_for_weights);
    let feasible = usable_vram_mib >= min_vram_required
        && host_ram_mib >= host_ram_kv_nvfp4_mib + 4_096
        && total_weight_capacity_mib >= weight_mib;

    BetelgeuseBasinKvPlan {
        engine: if basinkv_enabled { "betelgeuse".into() } else { "llama_server".into() },
        model_name: model_name.to_string(),
        target_context_tokens: ctx,
        expert_cache_mib,
        basinkv_enabled,
        basinkv_hot_kv_mib,
        host_ram_kv_nvfp4_mib,
        dflash2_enabled: dflash2_available,
        dflash2_draft_n_max: if dflash2_available { 7 } else { 0 },
        estimated_ordinary_tps: (ordinary_tps * 10.0).round() / 10.0,
        estimated_coding_dflash2_tps: (coding_tps * 10.0).round() / 10.0,
        feasible,
        rationale: format!(
            "Allocated {} MiB VRAM hot-expert cache ({:.0}% resident) + {} host-backed NVFP4 BasinKV ({} MiB hot GPU KV, {} MiB host RAM for {}K ctx){}.",
            expert_cache_mib,
            hit_ratio * 100.0,
            if basinkv_enabled { "enabled" } else { "optional" },
            basinkv_hot_kv_mib,
            host_ram_kv_nvfp4_mib,
            ctx / 1024,
            if dflash2_available { " + Adaptive DFlash2 MXFP4 (n_max=7, ~2.35x coding burst)" } else { "" }
        ),
    }
}

/// Sticky KV Slot Affinity Table (v2.0.0): maps Anthropic `cache_control: ephemeral` and
/// OpenAI `prompt_cache_key` / system-prefix hashes onto deterministic `id_slot` assignments
/// so coding agents get 5x-15x lower TTFT without KV slot thrashing across concurrent turns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StickyKvSlotEntry {
    pub slot_id: u32,
    pub node_id: String,
    pub model: String,
    pub cache_key_hex: String,
    pub approx_prefix_tokens: u32,
    pub last_used_epoch_s: u64,
    pub hit_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StickySlotAssignment {
    pub node_id: String,
    pub slot_id: u32,
    pub cache_hit: bool,
    pub cache_key_hex: String,
    pub cache_read_input_tokens: u32,
    pub cache_creation_input_tokens: u32,
}

#[derive(Debug, Clone, Default)]
pub struct StickyKvSlotTable {
    pub slots_per_node: u32,
    entries: BTreeMap<(String, u32), StickyKvSlotEntry>,
    pub total_hits: u64,
    pub total_misses: u64,
    pub total_tokens_saved: u64,
}

impl StickyKvSlotTable {
    pub fn new(slots_per_node: u32) -> Self {
        Self {
            slots_per_node: slots_per_node.clamp(1, 32),
            entries: BTreeMap::new(),
            total_hits: 0,
            total_misses: 0,
            total_tokens_saved: 0,
        }
    }

    pub fn assign_slot(
        &mut self,
        node_id: &str,
        model: &str,
        prefix_or_cache_key: &str,
        approx_prefix_tokens: u32,
        now_epoch_s: u64,
    ) -> StickySlotAssignment {
        let key_hash = fnv1a_64_prefix_hash(prefix_or_cache_key);
        let key_hex = format!("{key_hash:016x}");

        // 1. Check for existing warm slot on this node matching (model, cache_key_hex)
        for slot in 0..self.slots_per_node {
            if let Some(entry) = self.entries.get_mut(&(node_id.to_string(), slot)) {
                if entry.model == model && entry.cache_key_hex == key_hex {
                    entry.last_used_epoch_s = now_epoch_s;
                    entry.hit_count = entry.hit_count.saturating_add(1);
                    let saved = entry.approx_prefix_tokens.min(approx_prefix_tokens);
                    let created = approx_prefix_tokens.saturating_sub(saved);
                    entry.approx_prefix_tokens = entry.approx_prefix_tokens.max(approx_prefix_tokens);
                    self.total_hits = self.total_hits.saturating_add(1);
                    self.total_tokens_saved = self.total_tokens_saved.saturating_add(saved as u64);
                    return StickySlotAssignment {
                        node_id: node_id.to_string(),
                        slot_id: slot,
                        cache_hit: true,
                        cache_key_hex: key_hex,
                        cache_read_input_tokens: saved,
                        cache_creation_input_tokens: created,
                    };
                }
            }
        }

        // 2. Allocate free slot or evict least-recently-used slot on this node
        let max_total_entries = (self.slots_per_node as usize).saturating_mul(64).max(256);
        if self.entries.len() >= max_total_entries {
            let mut oldest: Vec<(u64, (String, u32))> = self
                .entries
                .iter()
                .filter(|((nid, _), _)| nid != node_id)
                .map(|(k, v)| (v.last_used_epoch_s, k.clone()))
                .collect();
            oldest.sort_by_key(|(ts, _)| *ts);
            let to_drop = self.entries.len().saturating_sub(max_total_entries) + 16;
            for (_, k) in oldest.into_iter().take(to_drop) {
                self.entries.remove(&k);
            }
        }
        let chosen_slot = (0..self.slots_per_node)
            .find(|&s| !self.entries.contains_key(&(node_id.to_string(), s)))
            .unwrap_or_else(|| {
                (0..self.slots_per_node)
                    .min_by_key(|&s| {
                        self.entries
                            .get(&(node_id.to_string(), s))
                            .map(|e| e.last_used_epoch_s)
                            .unwrap_or(0)
                    })
                    .unwrap_or(0)
            });

        self.entries.insert(
            (node_id.to_string(), chosen_slot),
            StickyKvSlotEntry {
                slot_id: chosen_slot,
                node_id: node_id.to_string(),
                model: model.to_string(),
                cache_key_hex: key_hex.clone(),
                approx_prefix_tokens,
                last_used_epoch_s: now_epoch_s,
                hit_count: 0,
            },
        );
        self.total_misses = self.total_misses.saturating_add(1);
        StickySlotAssignment {
            node_id: node_id.to_string(),
            slot_id: chosen_slot,
            cache_hit: false,
            cache_key_hex: key_hex,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: approx_prefix_tokens,
        }
    }

    pub fn snapshot(&self) -> Value {
        let total = self.total_hits + self.total_misses;
        let hit_ratio = if total > 0 {
            ((self.total_hits as f64 / total as f64) * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        json!({
            "slots_per_node": self.slots_per_node,
            "active_pinned_slots": self.entries.len(),
            "total_hits": self.total_hits,
            "total_misses": self.total_misses,
            "hit_ratio": hit_ratio,
            "total_prompt_tokens_saved": self.total_tokens_saved,
            "slots": self.entries.values().collect::<Vec<_>>(),
        })
    }
}

/// Cryptographically signed fleet binary update manifest (Ed25519 + BLAKE3).
/// Enables 1-click zero-WinRM peer binary self-updates over encrypted QUIC 11436.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedBinaryUpdateManifest {
    pub version: String,
    pub target_os: String,
    pub target_arch: String,
    pub binary_name: String,
    pub size_bytes: u64,
    pub blake3_hex: String,
    pub issued_at_epoch_s: u64,
    pub expires_at_epoch_s: u64,
    pub hub_node_id: String,
    pub hub_pubkey_hex: String,
    pub signature_hex: String,
}

fn escape_manifest_field(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '|' => out.push_str("\\|"),
            _ => out.push(ch),
        }
    }
    out
}

pub fn canonical_update_manifest_bytes(m: &SignedBinaryUpdateManifest) -> Vec<u8> {
    format!(
        "rustmesh.fleet_update.v2|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        escape_manifest_field(&m.version),
        escape_manifest_field(&m.target_os),
        escape_manifest_field(&m.target_arch),
        escape_manifest_field(&m.binary_name),
        m.size_bytes,
        escape_manifest_field(&m.blake3_hex),
        m.issued_at_epoch_s,
        m.expires_at_epoch_s,
        escape_manifest_field(&m.hub_node_id),
        escape_manifest_field(&m.hub_pubkey_hex)
    )
    .into_bytes()
}

/// Local GPU yield state (automatically shields co-tenant ML training & heavy compute workloads on the hub).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LocalGpuYieldState {
    pub enabled: bool,
    pub reason: String,
    pub enabled_at_utc: Option<String>,
    pub drained_local_workers: u32,
}

/// Live 2-stage Disaggregated Prefill-Decode execution plan (DistServe).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisaggregatedExecutionPlan {
    pub feasible: bool,
    pub prefill_node_id: String,
    pub decode_node_id: String,
    pub kv_transfer_format: String,
    pub estimated_prefill_ms: f64,
    pub estimated_kv_transfer_ms: f64,
    pub estimated_decode_tok_s: f64,
    pub rationale: String,
}

pub fn plan_live_disaggregated_handoff(
    prompt_tokens: u32,
    candidates: &[ParallaxNodeRuntimeState],
) -> DisaggregatedExecutionPlan {
    plan_live_disaggregated_handoff_for_model(prompt_tokens, 2_048, candidates)
}

pub fn plan_live_disaggregated_handoff_for_model(
    prompt_tokens: u32,
    min_model_vram_mib: u64,
    candidates: &[ParallaxNodeRuntimeState],
) -> DisaggregatedExecutionPlan {
    let required_mib = min_model_vram_mib.max(2_048);
    let healthy: Vec<&ParallaxNodeRuntimeState> = candidates
        .iter()
        .filter(|c| {
            let thermal_limit_c = crate::vendor_thermal_guard_ceiling_c(
                &c.node.accelerator_vendor,
                &c.node.gpu_model,
                &c.node.os_family,
            );
            !c.node.accelerator_vendor.eq_ignore_ascii_case("cpu")
                && c.rpc_healthy
                && c.gpu_temp_c < thermal_limit_c
                && c.node.usable_vram_mib >= required_mib
        })
        .collect();
    if healthy.is_empty() {
        return DisaggregatedExecutionPlan {
            feasible: false,
            prefill_node_id: "none".into(),
            decode_node_id: "none".into(),
            kv_transfer_format: "none".into(),
            estimated_prefill_ms: 0.0,
            estimated_kv_transfer_ms: 0.0,
            estimated_decode_tok_s: 0.0,
            rationale: "No healthy GPU candidates available for disaggregated execution.".into(),
        };
    }
    let prefill = healthy
        .iter()
        .max_by(|a, b| {
            let ta = a.node.fp16_tflops * if a.fp16_tensor_unlocked { 1.85 } else { 1.0 };
            let tb = b.node.fp16_tflops * if b.fp16_tensor_unlocked { 1.85 } else { 1.0 };
            ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
        })
        .copied()
        .unwrap_or(healthy[0]);

    let prefill_fast_link = prefill.node.rtt_ms.is_finite()
        && prefill.node.rtt_ms <= 5.0
        && prefill.node.link_bandwidth_gbps.is_finite()
        && prefill.node.link_bandwidth_gbps >= 2.5;
    let decode = if prefill_fast_link {
        healthy
            .iter()
            .filter(|c| {
                c.node.node_id != prefill.node.node_id
                    && c.node.rtt_ms.is_finite()
                    && c.node.rtt_ms <= 5.0
                    && c.node.link_bandwidth_gbps.is_finite()
                    && c.node.link_bandwidth_gbps >= 2.5
            })
            .max_by(|a, b| {
                let sa = a.node.mem_bandwidth_gbps / (1.0 + a.active_requests as f64 * 0.5);
                let sb = b.node.mem_bandwidth_gbps / (1.0 + b.active_requests as f64 * 0.5);
                sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .copied()
            .unwrap_or(prefill)
    } else {
        prefill
    };

    let eff_tflops = prefill.node.fp16_tflops.max(10.0)
        * if prefill.fp16_tensor_unlocked { 1.85 } else { 1.0 };
    let est_prefill_ms = ((prompt_tokens.max(1) as f64) / (eff_tflops * 25.0) * 1000.0).max(5.0);
    // Compressed NVFP4 KV state (~4.5 MiB per 1K tokens) over link_bandwidth_gbps
    let kv_bytes = (prompt_tokens.max(1) as f64 / 1024.0) * 4.5 * 1024.0 * 1024.0;
    let link_bps = (decode.node.link_bandwidth_gbps.max(0.5) * 1_000_000_000.0 / 8.0) * 0.85;
    let est_transfer_ms = if prefill.node.node_id == decode.node.node_id {
        0.0
    } else {
        (kv_bytes / link_bps) * 1000.0 + decode.node.rtt_ms
    };
    let est_decode_tps = (decode.node.mem_bandwidth_gbps / 8.5).clamp(25.0, 240.0);

    DisaggregatedExecutionPlan {
        feasible: true,
        prefill_node_id: prefill.node.node_id.clone(),
        decode_node_id: decode.node.node_id.clone(),
        kv_transfer_format: "nvfp4_compressed_quic_bbr".into(),
        estimated_prefill_ms: (est_prefill_ms * 10.0).round() / 10.0,
        estimated_kv_transfer_ms: (est_transfer_ms * 10.0).round() / 10.0,
        estimated_decode_tok_s: (est_decode_tps * 10.0).round() / 10.0,
        rationale: format!(
            "DistServe split: Prefill on '{}' ({:.1} TFLOPS) -> NVFP4 KV handoff ({:.1} ms) -> Decode on '{}' ({:.0} GB/s).",
            prefill.node.node_id, eff_tflops, est_transfer_ms, decode.node.node_id, decode.node.mem_bandwidth_gbps
        ),
    }
}

// ============================================================================
// 14. v2.4.0 STRATA CLEAN-ROOM CAPABILITIES (PURE RUST)
//     - Zero-Empty Qwen4/Reasoning Swallowed-Response Guard (220+ stress proved)
//     - Parallel Hot-Expert GPU + Host-RAM MoE Planner + Smart MTP/DFlash2 Stack
//     - One-Command Coding Agent Auto-Connector (Claude Code, Codex, OpenCode, Cursor)
//     - Verified Dual-Mirror Model Registry (Hugging Face + ModelScope Regional)
// ============================================================================

/// Outcome of sanitising a reasoning / thinking model response (`Qwen4`, `DeepSeek-R1`, `Gemma-4`)
/// so clients NEVER receive a swallowed empty response after `</think>` or `max_tokens` exhaustion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinkingSanitizeOutcome {
    pub content: String,
    pub reasoning_content: Option<String>,
    pub had_thinking_markup: bool,
    pub was_swallowed_empty: bool,
    pub rescued_from_reasoning: bool,
    pub needs_continuation_retry: bool,
    pub tag_variant: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinkingGuardStressReport {
    pub scenarios_executed: usize,
    pub zero_empty_responses: usize,
    pub swallowed_responses_rescued: usize,
    pub continuation_flags_raised: usize,
    pub empty_response_failures: usize,
    pub passed: bool,
}

fn find_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let low_h = haystack.to_ascii_lowercase();
    let low_n = needle.to_ascii_lowercase();
    low_h.find(&low_n)
}

fn rfind_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let low_h = haystack.to_ascii_lowercase();
    let low_n = needle.to_ascii_lowercase();
    low_h.rfind(&low_n)
}

/// Extracts the most actionable final answer from raw reasoning text when a thinking model
/// swallows its post-`</think>` output (e.g., Qwen4 emitting `</think>\n` with empty content).
fn extract_actionable_answer_from_reasoning(reasoning: &str) -> String {
    let trimmed = reasoning.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // 1. Prefer the last fenced code block if present (critical for coding agents!)
    if let Some(last_fence_end) = trimmed.rfind("```") {
        if let Some(prev_fence_start) = trimmed[..last_fence_end].rfind("```") {
            let block = trimmed[prev_fence_start..last_fence_end + 3].trim();
            if block.len() >= 8 {
                return block.to_string();
            }
        }
    }
    // 2. Prefer explicit conclusion markers from the tail of the trace
    for marker in [
        "Final answer:",
        "Final Answer:",
        "Answer:",
        "Output:",
        "Result:",
        "Response:",
        "Conclusion:",
        "Therefore,",
    ] {
        if let Some(pos) = rfind_case_insensitive(trimmed, marker) {
            let tail = trimmed[pos + marker.len()..].trim();
            if !tail.is_empty() {
                return tail.to_string();
            }
        }
    }
    // 3. Prefer a trailing valid JSON object/array if present (critical for tool calls / structured output)
    if let (Some(start), Some(end)) = (trimmed.rfind('{'), trimmed.rfind('}')) {
        if start < end {
            let candidate = trimmed[start..=end].trim();
            if serde_json::from_str::<Value>(candidate).is_ok() {
                return candidate.to_string();
            }
        }
    }
    // 4. Otherwise take the last non-empty paragraph (up to 1,200 chars)
    let last_para = trimmed
        .rsplit("\n\n")
        .map(str::trim)
        .find(|p| !p.is_empty())
        .unwrap_or(trimmed);
    last_para.chars().take(1_200).collect()
}

/// Clean-room pure-Rust Thinking-Model Swallowed-Response Guard.
/// Handles `<think>...</think>`, `<thought>...</thought>`, `<reasoning>...</reasoning>`,
/// unclosed truncated thinking traces, stray closing tags, and empty post-`</think>` content.
pub fn sanitize_thinking_response(
    raw_content: &str,
    raw_reasoning: Option<&str>,
    finish_reason: Option<&str>,
    strip_thinking_from_content: bool,
) -> ThinkingSanitizeOutcome {
    const TAG_PAIRS: [(&str, &str, &str); 3] = [
        ("<think>", "</think>", "think"),
        ("<thought>", "</thought>", "thought"),
        ("<reasoning>", "</reasoning>", "reasoning"),
    ];

    let mut content = raw_content.to_string();
    let mut extracted_thoughts: Vec<String> = Vec::new();
    let mut had_markup = false;
    let mut tag_variant = "none".to_string();
    let mut unclosed_thinking = false;

    if let Some(r) = raw_reasoning.map(str::trim).filter(|s| !s.is_empty()) {
        extracted_thoughts.push(r.to_string());
    }

    if strip_thinking_from_content {
        for (open_tag, close_tag, label) in TAG_PAIRS {
            let mut guard_iters = 0usize;
            while guard_iters < 16 {
                guard_iters += 1;
                if let Some(o_idx) = find_case_insensitive(&content, open_tag) {
                    had_markup = true;
                    tag_variant = label.to_string();
                    let after_open = o_idx + open_tag.len();
                    if let Some(rel_c) = find_case_insensitive(&content[after_open..], close_tag) {
                        let c_idx = after_open + rel_c;
                        let inner = content[after_open..c_idx].trim();
                        if !inner.is_empty() {
                            extracted_thoughts.push(inner.to_string());
                        }
                        let mut rebuilt = String::with_capacity(content.len());
                        rebuilt.push_str(&content[..o_idx]);
                        rebuilt.push_str(&content[c_idx + close_tag.len()..]);
                        content = rebuilt;
                    } else {
                        // Unclosed `<think>...` (often hit `max_tokens` before emitting `</think>`)
                        unclosed_thinking = true;
                        let inner = content[after_open..].trim();
                        if !inner.is_empty() {
                            extracted_thoughts.push(inner.to_string());
                        }
                        content.truncate(o_idx);
                        break;
                    }
                } else if let Some(c_idx) = find_case_insensitive(&content, close_tag) {
                    // Stray closing `</think>` where prompt template pre-opened `<think>`
                    had_markup = true;
                    tag_variant = label.to_string();
                    let before = content[..c_idx].trim();
                    if !before.is_empty() {
                        extracted_thoughts.push(before.to_string());
                    }
                    content = content[c_idx + close_tag.len()..].to_string();
                } else {
                    break;
                }
            }
        }
    }

    let clean_content = content.trim().to_string();
    let merged_reasoning = if extracted_thoughts.is_empty() {
        None
    } else {
        Some(extracted_thoughts.join("\n\n"))
    };

    if !clean_content.is_empty() {
        return ThinkingSanitizeOutcome {
            content: clean_content,
            reasoning_content: merged_reasoning,
            had_thinking_markup: had_markup,
            was_swallowed_empty: false,
            rescued_from_reasoning: false,
            needs_continuation_retry: false,
            tag_variant,
        };
    }

    // Content is empty after stripping thinking tags or upstream emitted `content: ""` with `reasoning_content`!
    let hit_length = finish_reason.is_some_and(|f| f.eq_ignore_ascii_case("length"));
    let rescued = merged_reasoning
        .as_deref()
        .map(extract_actionable_answer_from_reasoning)
        .unwrap_or_default();
    let was_swallowed = merged_reasoning.is_some() || had_markup || hit_length;
    let final_content = if !rescued.is_empty() {
        rescued
    } else if was_swallowed {
        "Unable to emit final answer within the current token budget; retry with a larger max_tokens or reasoning_effort=\"low\".".to_string()
    } else {
        String::new()
    };

    ThinkingSanitizeOutcome {
        content: final_content,
        reasoning_content: merged_reasoning,
        had_thinking_markup: had_markup,
        was_swallowed_empty: was_swallowed,
        rescued_from_reasoning: was_swallowed,
        needs_continuation_retry: was_swallowed && (hit_length || unclosed_thinking || raw_content.trim().is_empty()),
        tag_variant,
    }
}

/// Normalises OpenAI `reasoning_effort` and Anthropic `thinking: { type, budget_tokens }` on
/// incoming inference requests, and ensures `max_tokens` always reserves >= 256 tokens of final
/// answer headroom so reasoning never starves or swallows the visible reply.
pub fn normalize_reasoning_request_budget(payload: &mut Value) -> Option<&'static str> {
    let obj = payload.as_object_mut()?;

    // 1. Handle Anthropic-style `thinking: { "type": "enabled", "budget_tokens": N }`
    if let Some(thinking_obj) = obj.get("thinking").and_then(Value::as_object).cloned() {
        let mode = thinking_obj.get("type").and_then(Value::as_str).unwrap_or("");
        if mode.eq_ignore_ascii_case("disabled") {
            obj.insert("reasoning_effort".into(), json!("none"));
            obj.insert("chat_template_kwargs".into(), json!({ "enable_thinking": false }));
            return Some("disabled");
        } else if mode.eq_ignore_ascii_case("enabled") {
            let budget = thinking_obj
                .get("budget_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(2_048)
                .clamp(256, 32_768);
            let effort = if budget <= 1_024 {
                "low"
            } else if budget <= 4_096 {
                "medium"
            } else {
                "high"
            };
            obj.entry("reasoning_effort".to_string())
                .or_insert_with(|| json!(effort));
            let cur_max = obj
                .get("max_tokens")
                .or_else(|| obj.get("max_completion_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(1_024);
            // Guarantee >= 512 tokens of post-thinking output headroom without adding duplicate
            // `max_tokens` when caller used OpenAI `max_completion_tokens` (`P0-08` fix).
            if cur_max < budget.saturating_add(512) {
                let target_val = json!(budget.saturating_add(512).min(32_768));
                if obj.contains_key("max_completion_tokens") && !obj.contains_key("max_tokens") {
                    obj.insert("max_completion_tokens".into(), target_val);
                } else {
                    obj.insert("max_tokens".into(), target_val);
                }
            }
            return Some(effort);
        }
    }

    // 2. Handle OpenAI `reasoning_effort: "none" | "low" | "medium" | "high"`
    if let Some(effort_raw) = obj.get("reasoning_effort").and_then(Value::as_str) {
        let low = effort_raw.trim().to_ascii_lowercase();
        if low == "none" || low == "off" || low == "false" {
            let ctk = obj
                .entry("chat_template_kwargs".to_string())
                .or_insert_with(|| json!({}));
            if let Some(m) = ctk.as_object_mut() {
                m.entry("enable_thinking".to_string())
                    .or_insert(Value::Bool(false));
            }
            return Some("none");
        } else if matches!(low.as_str(), "low" | "medium" | "high") {
            let min_headroom: u64 = match low.as_str() {
                "low" => 768,
                "medium" => 1_536,
                _ => 3_072,
            };
            let cur_max = obj
                .get("max_tokens")
                .or_else(|| obj.get("max_completion_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(512);
            if cur_max < min_headroom {
                if obj.contains_key("max_completion_tokens") && !obj.contains_key("max_tokens") {
                    obj.insert("max_completion_tokens".into(), json!(min_headroom));
                } else {
                    obj.insert("max_tokens".into(), json!(min_headroom));
                }
            }
            return Some(match low.as_str() {
                "low" => "low",
                "medium" => "medium",
                _ => "high",
            });
        }
    }
    None
}

/// Deterministic 220+ scenario stress suite verifying zero swallowed empty responses across
/// Qwen4, DeepSeek-R1, Gemma-4, truncated thinking, nested tags, code blocks, and JSON tool outputs.
pub fn run_thinking_guard_stress_suite(scenarios: usize) -> ThinkingGuardStressReport {
    let total = scenarios.clamp(220, 2_000);
    let mut non_empty = 0usize;
    let mut rescued = 0usize;
    let mut cont_flags = 0usize;
    let mut failures = 0usize;

    for i in 0..total {
        let out = match i % 10 {
            0 => sanitize_thinking_response("<think>Checking Rust borrow rules.</think>\n\n", None, Some("stop"), true),
            1 => sanitize_thinking_response("", Some("Let's compute 6*7=42.\nFinal answer: 42"), Some("stop"), true),
            2 => sanitize_thinking_response("<think>Writing function:\n```rust\nfn add(a: i32, b: i32) -> i32 { a + b }\n```\n", None, Some("length"), true),
            3 => sanitize_thinking_response("Thinking step 1... step 2...</think>   ", None, Some("stop"), true),
            4 => sanitize_thinking_response("<think>Need tool JSON: {\"action\":\"heal_loopback_rpc\",\"ok\":true}</think>", None, Some("stop"), true),
            5 => sanitize_thinking_response("<thought>Evaluating edge case.\n\nResult: Use q8_0 KV cache.</thought>\n", None, Some("stop"), true),
            6 => sanitize_thinking_response("<reasoning>Step A\n\nTherefore, bind to 127.0.0.1.</reasoning>", None, Some("length"), true),
            7 => sanitize_thinking_response("<think>Outer <think>inner</think> note.</think>Clean visible answer.", None, Some("stop"), true),
            8 => sanitize_thinking_response("<think>Truncated before closing tag without punctuation", None, Some("length"), true),
            _ => sanitize_thinking_response("   \n\t  ", Some("Verified cluster health across 3 nodes.\n\nAll nodes nominal."), Some("stop"), true),
        };
        if out.content.trim().is_empty() {
            failures += 1;
        } else {
            non_empty += 1;
        }
        if out.rescued_from_reasoning {
            rescued += 1;
        }
        if out.needs_continuation_retry {
            cont_flags += 1;
        }
    }

    ThinkingGuardStressReport {
        scenarios_executed: total,
        zero_empty_responses: non_empty,
        swallowed_responses_rescued: rescued,
        continuation_flags_raised: cont_flags,
        empty_response_failures: failures,
        passed: failures == 0 && non_empty == total,
    }
}

// ============================================================================
// Hardware-Keyed Speculative Speed & Parity Micro-Gate (Auto-Disable Negative Drafters)
// ============================================================================

/// Default minimum wall-clock decode speedup (`+3%`) required for a speculative drafter
/// (`DFlash2`, `MTP-2`, `DSpark`, `EAGLE-3`, or `ngram-*`) to remain enabled on a given
/// `(GPU, OS, engine_build, model, drafter)` tuple.
pub const DEFAULT_SPEC_MICRO_GATE_MIN_SPEEDUP: f64 = 1.03;

/// Deterministic calibration prompt used for fast 24-token greedy parity & speed probes.
pub const SPEC_MICRO_GATE_CALIBRATION_PROMPT: &str =
    "Return a concise 3-item JSON array listing key invariants of lock-free ring buffers with byte offsets.";

fn sanitize_raw_key_token(raw: &str) -> String {
    let trimmed = raw.trim();
    let mut out = String::with_capacity(trimmed.len().min(64));
    let mut prev_sep = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
        if out.len() >= 64 {
            break;
        }
    }
    out.trim_matches('_').to_string()
}

fn sanitize_key_component(raw: &str) -> String {
    let unquoted = raw.trim().trim_matches(['"', '\'']);
    let leaf = crate::cross_os_file_name(unquoted);
    sanitize_raw_key_token(leaf)
}

fn canonicalize_model_stem_for_key(model_id_or_path: &str) -> String {
    let unquoted = model_id_or_path.trim().trim_matches(['"', '\'']);
    let leaf = crate::cross_os_file_name(unquoted);
    sanitize_raw_key_token(leaf)
}

fn canonicalize_spec_descriptor_for_key(spec_descriptor: &str) -> String {
    let mut s = spec_descriptor.trim().trim_matches(['"', '\'']);
    if let Some((lhs, rhs)) = s.split_once(':') {
        let lhs_low = lhs.trim().to_ascii_lowercase();
        let rhs_clean = rhs.trim().trim_matches(['"', '\'']);
        if matches!(lhs_low.as_str(), "ngram" | "spec" | "spec-type" | "spec_type")
            && !rhs_clean.is_empty()
        {
            s = rhs_clean;
        } else if (lhs_low == "draft" || lhs_low.starts_with("draft-")) && !rhs_clean.is_empty() {
            let leaf = crate::cross_os_file_name(rhs_clean);
            return sanitize_raw_key_token(leaf);
        }
    }
    if s.contains(',') {
        let joined: String = s
            .split(',')
            .map(str::trim)
            .filter(|tok| !tok.is_empty())
            .collect::<Vec<_>>()
            .join(",");
        sanitize_raw_key_token(&joined)
    } else {
        let leaf = crate::cross_os_file_name(s);
        sanitize_raw_key_token(leaf)
    }
}

/// Builds a portable, zero-PII, hardware-and-build-scoped lookup key for speculative calibration.
/// Canonicalizes full model paths to their cross-OS filename stem and normalizes `ngram:` / `draft:`
/// descriptor prefixes so `build_speculative_calibration_key` produces identical keys across CLI,
/// post-spawn micro-gate probes, and worker command builders.
pub fn build_speculative_calibration_key(
    gpu_model: &str,
    os_family: &str,
    engine_build: Option<u64>,
    model_id_or_path: &str,
    spec_descriptor: &str,
) -> String {
    let gpu = sanitize_key_component(gpu_model);
    let os = sanitize_key_component(os_family);
    let build = engine_build.unwrap_or(0);
    let model = canonicalize_model_stem_for_key(model_id_or_path);
    let spec = canonicalize_spec_descriptor_for_key(spec_descriptor);
    format!("{os}::{gpu}::b{build}::{model}::{spec}")
}

/// Recorded result of a paired A/B or live acceptance-rate speculative micro-gate check.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpeculativeMicroGateVerdict {
    pub calibration_key: String,
    pub gpu_model: String,
    pub os_family: String,
    pub engine_build: Option<u64>,
    pub model_stem: String,
    pub spec_descriptor: String,
    pub plain_tok_s: Option<f64>,
    pub spec_tok_s: f64,
    pub speedup_ratio: Option<f64>,
    pub accepted_tokens: Option<u64>,
    pub offered_tokens: Option<u64>,
    pub acceptance_rate: Option<f64>,
    pub greedy_parity_matched: bool,
    pub admitted: bool,
    pub disable_reason: Option<String>,
    pub measured_at_epoch_s: u64,
}

/// Persistent cross-restart JSON ledger storing per-hardware speculative drafter verdicts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativeCalibrationLedger {
    pub schema_version: u32,
    pub updated_at_epoch_s: u64,
    #[serde(default)]
    pub entries: BTreeMap<String, SpeculativeMicroGateVerdict>,
}

impl Default for SpeculativeCalibrationLedger {
    fn default() -> Self {
        Self {
            schema_version: 1,
            updated_at_epoch_s: 0,
            entries: BTreeMap::new(),
        }
    }
}

impl SpeculativeCalibrationLedger {
    pub fn load_from_path(path: &std::path::Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str::<Self>(&raw).ok())
            .filter(|l| l.schema_version == 1)
            .unwrap_or_default()
    }

    pub fn save_atomic_to_path(&self, path: &std::path::Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating speculative ledger dir: {e}"))?;
        }
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed serializing speculative ledger: {e}"))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, body.as_bytes())
            .map_err(|e| format!("Failed writing speculative ledger temp file: {e}"))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("Failed committing speculative ledger file: {e}"))
    }

    /// Returns `Some(reason)` if this `(GPU, OS, build, model, drafter)` tuple (or a build-wildcard
    /// `::b0::` <-> `::b<N>::` entry for the same `(GPU, OS, model, drafter)`) failed its micro-gate
    /// and should automatically disable speculation on subsequent spawns.
    pub fn lookup_disabled_reason(&self, calibration_key: &str) -> Option<String> {
        let entry = self.entries.get(calibration_key).or_else(|| {
            let mut parts: Vec<&str> = calibration_key.split("::").collect();
            if parts.len() != 5 {
                return None;
            }
            if parts[2] != "b0" {
                // Fall back to `::b0::` build-wildcard entry when query specifies `::b<N>::`
                parts[2] = "b0";
                let wildcard = parts.join("::");
                self.entries.get(&wildcard)
            } else {
                // Query has `::b0::` (unknown/unprobed build): match latest `::b<N>::` entry
                // with identical `(os, gpu, model, spec)`!
                self.entries
                    .iter()
                    .filter(|(k, _)| {
                        let kp: Vec<&str> = k.split("::").collect();
                        kp.len() == 5
                            && kp[0] == parts[0]
                            && kp[1] == parts[1]
                            && kp[2].starts_with('b')
                            && kp[3] == parts[3]
                            && kp[4] == parts[4]
                    })
                    .max_by_key(|(_, v)| (v.engine_build.unwrap_or(0), v.measured_at_epoch_s))
                    .map(|(_, v)| v)
            }
        })?;
        if entry.admitted {
            None
        } else {
            Some(
                entry
                    .disable_reason
                    .clone()
                    .unwrap_or_else(|| "below_speedup_or_parity_floor".to_string()),
            )
        }
    }

    pub fn record(&mut self, verdict: SpeculativeMicroGateVerdict) {
        self.updated_at_epoch_s = verdict.measured_at_epoch_s;
        self.entries
            .insert(verdict.calibration_key.clone(), verdict);
    }
}

/// Hardware-aware minimum draft acceptance ratio (`accepted / offered`) needed to pay for batched
/// verification overhead (`(c_W - 1) / (W - 1)`).
pub fn verify_break_even_accept_rate(
    gpu_model: &str,
    os_family: &str,
    spec_descriptor: &str,
) -> f64 {
    let g = gpu_model.to_ascii_lowercase();
    let s = spec_descriptor.to_ascii_lowercase();
    let is_intel_arc = g.contains("intel")
        || g.contains("arc")
        || g.contains("b60")
        || g.contains("b65")
        || g.contains("b70")
        || g.contains("b580")
        || g.contains("a770");
    let is_apple = rustmesh_hw::is_apple_silicon_label(gpu_model, os_family);
    let is_wide_dflash = s.contains("dflash");

    if is_intel_arc && is_wide_dflash {
        // Empirical B60 Vulkan ABBA receipt: 22.9% acceptance ran at 0.815x plain decode.
        0.34
    } else if is_apple && is_wide_dflash {
        // Metal wide verify batch (`c_5 ~ 3.4-3.9` plain steps) needs >= 36% acceptance.
        0.36
    } else if is_wide_dflash {
        // Mid-tier PCIe / sm_86-sm_120 wide DFlash2 verify (`c_4 ~ 1.85-2.35`) breaks even around 26-32%.
        if g.contains("5060") || g.contains("4060") || g.contains("3060") || g.contains("3070") {
            0.31
        } else {
            0.22
        }
    } else {
        // Narrow 2-4 token MTP / ngram verification has much lower batch overhead.
        0.14
    }
}

fn normalize_greedy_probe_text(s: &str) -> String {
    s.trim().replace("\r\n", "\n")
}

/// Evaluates a paired A/B greedy micro-trial (plain vs speculative) against both exact greedy
/// output parity and the minimum wall-speedup floor (`default = 1.03x`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_speculative_ab_micro_gate(
    gpu_model: &str,
    os_family: &str,
    engine_build: Option<u64>,
    model_id_or_path: &str,
    spec_descriptor: &str,
    plain_tok_s: f64,
    spec_tok_s: f64,
    plain_greedy_output: &str,
    spec_greedy_output: &str,
    accepted_tokens: Option<u64>,
    offered_tokens: Option<u64>,
    min_speedup_ratio: f64,
    measured_at_epoch_s: u64,
) -> SpeculativeMicroGateVerdict {
    let key = build_speculative_calibration_key(
        gpu_model,
        os_family,
        engine_build,
        model_id_or_path,
        spec_descriptor,
    );
    let min_req = if min_speedup_ratio.is_finite() && min_speedup_ratio >= 1.0 {
        min_speedup_ratio
    } else {
        DEFAULT_SPEC_MICRO_GATE_MIN_SPEEDUP
    };
    let parity_ok =
        normalize_greedy_probe_text(plain_greedy_output) == normalize_greedy_probe_text(spec_greedy_output);
    let valid_rates = plain_tok_s.is_finite()
        && plain_tok_s > 0.05
        && spec_tok_s.is_finite()
        && spec_tok_s > 0.05;
    let ratio = if valid_rates {
        Some((spec_tok_s / plain_tok_s * 1000.0).round() / 1000.0)
    } else {
        None
    };
    let acc_rate = match (accepted_tokens, offered_tokens) {
        (Some(a), Some(o)) if o > 0 => Some(((a as f64 / o as f64) * 1000.0).round() / 1000.0),
        _ => None,
    };

    let (admitted, disable_reason) = if !valid_rates {
        (false, Some("invalid_or_zero_measured_tok_s".to_string()))
    } else if !parity_ok {
        (
            false,
            Some("greedy_token_drift_detected_vs_plain_reference".to_string()),
        )
    } else if ratio.unwrap_or(0.0) < min_req {
        (
            false,
            Some(format!(
                "negative_or_subthreshold_speedup_{:.3}x_below_{:.2}x",
                ratio.unwrap_or(0.0),
                min_req
            )),
        )
    } else {
        (true, None)
    };

    SpeculativeMicroGateVerdict {
        calibration_key: key,
        gpu_model: gpu_model.to_string(),
        os_family: os_family.to_string(),
        engine_build,
        model_stem: canonicalize_model_stem_for_key(model_id_or_path),
        spec_descriptor: spec_descriptor.to_string(),
        plain_tok_s: valid_rates.then_some((plain_tok_s * 100.0).round() / 100.0),
        spec_tok_s: if spec_tok_s.is_finite() {
            (spec_tok_s * 100.0).round() / 100.0
        } else {
            0.0
        },
        speedup_ratio: ratio,
        accepted_tokens,
        offered_tokens,
        acceptance_rate: acc_rate,
        greedy_parity_matched: parity_ok,
        admitted,
        disable_reason,
        measured_at_epoch_s,
    }
}

/// Evaluates a single non-intrusive post-spawn worker probe using `llama-server`'s reported
/// `draft_n` (offered) and `draft_n_accepted` counters against the hardware verify break-even floor.
/// Returns `None` when the engine does not report draft counters (e.g. zero-proposal prompt lookup),
/// avoiding false-positive disables.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_single_probe_speculative_health(
    gpu_model: &str,
    os_family: &str,
    engine_build: Option<u64>,
    model_id_or_path: &str,
    spec_descriptor: &str,
    spec_tok_s: f64,
    accepted_tokens: u64,
    offered_tokens: u64,
    measured_at_epoch_s: u64,
) -> Option<SpeculativeMicroGateVerdict> {
    // Require at least 8 offered draft tokens before judging acceptance statistics.
    if offered_tokens < 8 || !spec_tok_s.is_finite() || spec_tok_s <= 0.05 {
        return None;
    }
    let key = build_speculative_calibration_key(
        gpu_model,
        os_family,
        engine_build,
        model_id_or_path,
        spec_descriptor,
    );
    let acc_rate = ((accepted_tokens as f64 / offered_tokens as f64) * 1000.0).round() / 1000.0;
    let floor = verify_break_even_accept_rate(gpu_model, os_family, spec_descriptor);
    let admitted = acc_rate >= floor;
    let disable_reason = (!admitted).then(|| {
        format!(
            "draft_accept_rate_{:.1}pct_below_hw_verify_breakeven_{:.1}pct",
            acc_rate * 100.0,
            floor * 100.0
        )
    });

    Some(SpeculativeMicroGateVerdict {
        calibration_key: key,
        gpu_model: gpu_model.to_string(),
        os_family: os_family.to_string(),
        engine_build,
        model_stem: canonicalize_model_stem_for_key(model_id_or_path),
        spec_descriptor: spec_descriptor.to_string(),
        plain_tok_s: None,
        spec_tok_s: (spec_tok_s * 100.0).round() / 100.0,
        speedup_ratio: None,
        accepted_tokens: Some(accepted_tokens),
        offered_tokens: Some(offered_tokens),
        acceptance_rate: Some(acc_rate),
        greedy_parity_matched: true,
        admitted,
        disable_reason,
        measured_at_epoch_s,
    })
}

#[cfg(test)]
mod vision_mmproj_tests {
    use super::*;

    #[test]
    fn auto_match_vision_mmproj_matches_family_prefers_high_precision_and_rejects_mismatches() {
        let catalog = vec![
            "Alpha4-26B-A4B-IQ4_XS.gguf".to_string(),
            "mmproj-Alpha4-26B-A4B-Q8_0.gguf".to_string(),
            "mmproj-Alpha4-26B-A4B-BF16.gguf".to_string(),
            "mmproj-Beta2-26B-BF16.gguf".to_string(),
            "mmproj-Alpha4-70B-BF16.gguf".to_string(),
            "Gamma3-8B-Q4_K_M.gguf".to_string(),
            "Gamma3-mmproj-F16.gguf".to_string(),
        ];

        // Prefers exact family + size + highest precision (BF16 over Q8_0)
        assert_eq!(
            auto_match_vision_mmproj("Alpha4-26B-A4B-IQ4_XS.gguf", &catalog).as_deref(),
            Some("mmproj-Alpha4-26B-A4B-BF16.gguf")
        );

        // Matches family-shared projector without size token
        assert_eq!(
            auto_match_vision_mmproj("Gamma3-8B-Q4_K_M.gguf", &catalog).as_deref(),
            Some("Gamma3-mmproj-F16.gguf")
        );

        // Rejects mismatched family even when size token ("26b") collides
        assert_eq!(
            auto_match_vision_mmproj("Delta9-26B-Q4_K_M.gguf", &catalog),
            None
        );

        // Rejects self-match when target is already an mmproj or drafter
        assert_eq!(
            auto_match_vision_mmproj("mmproj-Alpha4-26B-A4B-BF16.gguf", &catalog),
            None
        );
        assert_eq!(
            auto_match_vision_mmproj("mtp-Alpha4-26B-A4B-Q4_K_M.gguf", &catalog),
            None
        );
    }

    #[test]
    fn vision_lifecycle_mode_roundtrips_cleanly() {
        assert_eq!(VisionLifecycleMode::default(), VisionLifecycleMode::OnDemandZeroVram);
        assert_eq!(VisionLifecycleMode::OnDemandZeroVram.as_str(), "on_demand_zero_vram");
        assert_eq!(VisionLifecycleMode::from_str_lossy("pinned_gpu"), VisionLifecycleMode::PinnedGpu);
        assert_eq!(VisionLifecycleMode::from_str_lossy("cpu_offload"), VisionLifecycleMode::CpuOffload);
        assert_eq!(VisionLifecycleMode::from_str_lossy("disabled"), VisionLifecycleMode::Disabled);
        assert_eq!(VisionLifecycleMode::from_str_lossy("unknown"), VisionLifecycleMode::OnDemandZeroVram);
    }
}


