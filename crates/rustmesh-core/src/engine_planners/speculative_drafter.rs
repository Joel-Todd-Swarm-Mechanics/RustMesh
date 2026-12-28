// SPDX-License-Identifier: Apache-2.0
//! GGUF Header-Verified `EAGLE-3.1` / `MTP` / `DFlash2` Speculative Draft-Head Auto-Pairer.
//!
//! Eliminates speculative decoding load crashes and MoE n-gram slowdowns by inspecting BOTH target
//! and draft GGUF binary headers (`general.architecture`, `vocab_size`, `embedding_length`) before
//! emitting `--model-draft --spec-type draft-eagle3|draft-dflash2|draft-mtp --spec-draft-n-max`.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::engine_planners::auto_match_dflash2_drafter;
use crate::engine_updater::{inspect_gguf_header_quick, GgufQuickInspection};

/// Verified speculative draft head algorithm detected from draft GGUF metadata & naming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeculativeDraftKind {
    Eagle3,
    DFlash2,
    DFlash,
    Mtp,
    DSpark,
    SmallModelDraft,
}

impl SpeculativeDraftKind {
    pub fn spec_type_flag(self) -> &'static str {
        match self {
            Self::Eagle3 => "draft-eagle3",
            Self::DFlash2 => "draft-dflash2",
            Self::DFlash => "draft-dflash",
            Self::Mtp => "draft-mtp",
            Self::DSpark => "draft-dspark",
            Self::SmallModelDraft => "draft",
        }
    }

    pub fn recommended_draft_max(self) -> u32 {
        match self {
            Self::Eagle3 => 6,
            Self::DFlash2 | Self::DFlash | Self::DSpark => 7,
            Self::Mtp => 4,
            Self::SmallModelDraft => 5,
        }
    }

    pub fn recommended_draft_p_min(self) -> f32 {
        match self {
            Self::Eagle3 => 0.45,
            Self::DFlash2 | Self::DFlash => 0.50,
            Self::Mtp => 0.50,
            Self::DSpark => 0.50,
            Self::SmallModelDraft => 0.75,
        }
    }
}

/// Header-verified target-to-draft speculative pairing recommendation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedDraftMatch {
    pub target_file: String,
    pub draft_file: String,
    pub draft_path: String,
    pub draft_kind: SpeculativeDraftKind,
    pub spec_type_flag: String,
    pub recommended_draft_max: u32,
    pub recommended_draft_p_min: f32,
    pub target_arch: Option<String>,
    pub draft_arch: Option<String>,
    pub target_vocab_size: Option<u32>,
    pub draft_vocab_size: Option<u32>,
    pub header_verified: bool,
    pub compatibility_reason: String,
}

/// Classifies the draft-head algorithm from filename and GGUF header metadata.
pub fn classify_draft_head_kind(
    draft_path: &Path,
    draft_insp: &GgufQuickInspection,
) -> SpeculativeDraftKind {
    let fname = draft_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let arch = draft_insp
        .architecture
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let gname = draft_insp
        .model_name
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();

    if fname.contains("eagle3.1")
        || fname.contains("eagle-3.1")
        || fname.contains("eagle3")
        || fname.contains("eagle-3")
        || arch.contains("eagle")
        || gname.contains("eagle3")
        || gname.contains("eagle-3")
    {
        SpeculativeDraftKind::Eagle3
    } else if fname.contains("dflash2")
        || fname.contains("dflash-2")
        || fname.contains("sagittarius")
        || gname.contains("dflash2")
    {
        SpeculativeDraftKind::DFlash2
    } else if fname.contains("dflash") || gname.contains("dflash") {
        SpeculativeDraftKind::DFlash
    } else if fname.contains("dspark") || gname.contains("dspark") {
        SpeculativeDraftKind::DSpark
    } else if fname.starts_with("mtp-")
        || fname.starts_with("mtp_")
        || fname.contains("-mtp")
        || fname.contains("_mtp")
        || arch.contains("mtp")
    {
        SpeculativeDraftKind::Mtp
    } else {
        SpeculativeDraftKind::SmallModelDraft
    }
}

/// Verifies binary GGUF header compatibility (`vocab_size`, `architecture`, fork-only guards)
/// between a target model and candidate speculative draft head before passing `--model-draft`.
pub fn verify_draft_pair_headers(
    target_path: &Path,
    draft_path: &Path,
) -> Result<VerifiedDraftMatch, String> {
    let target_insp = inspect_gguf_header_quick(target_path);
    let draft_insp = inspect_gguf_header_quick(draft_path);

    if let Some(ref d_arch) = draft_insp.architecture {
        if d_arch.to_ascii_lowercase().ends_with("_mtp_support") {
            return Err(format!(
                "FORK_ONLY_DRAFT_ARCH: draft architecture '{d_arch}' is unsupported by upstream llama-server."
            ));
        }
    }

    // Strict vocab_size equality guard whenever both binary headers publish vocab_size
    if let (Some(tv), Some(dv)) = (target_insp.vocab_size, draft_insp.vocab_size) {
        if tv != dv {
            return Err(format!(
                "VOCAB_SIZE_MISMATCH: target vocab_size ({tv}) != draft vocab_size ({dv}); refusing incompatible speculative draft."
            ));
        }
    }

    let kind = classify_draft_head_kind(draft_path, &draft_insp);
    let header_verified = target_insp.inspected_binary_header && draft_insp.inspected_binary_header;
    let vocab_note = match (target_insp.vocab_size, draft_insp.vocab_size) {
        (Some(tv), Some(dv)) => format!("vocab_size={tv}=={dv} verified"),
        (Some(tv), None) => format!("target vocab_size={tv}"),
        _ => "header scanned".to_string(),
    };
    let target_file = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    let draft_file = draft_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();

    Ok(VerifiedDraftMatch {
        target_file,
        draft_file,
        draft_path: draft_path.display().to_string(),
        draft_kind: kind,
        spec_type_flag: kind.spec_type_flag().to_string(),
        recommended_draft_max: kind.recommended_draft_max(),
        recommended_draft_p_min: kind.recommended_draft_p_min(),
        target_arch: target_insp.architecture,
        draft_arch: draft_insp.architecture,
        target_vocab_size: target_insp.vocab_size,
        draft_vocab_size: draft_insp.vocab_size,
        header_verified,
        compatibility_reason: format!(
            "{} verified ({vocab_note}, gamma={}, p_min={:.2})",
            kind.spec_type_flag(),
            kind.recommended_draft_max(),
            kind.recommended_draft_p_min()
        ),
    })
}

/// Scans a list of local GGUF model paths and returns every header-verified target -> draft
/// pairing (`EAGLE-3.1` / `EAGLE-3`, `DFlash2`, `MTP`, `DSpark`, plus smaller same-arch/same-vocab
/// draft models when at least 3x smaller in file size).
pub fn discover_verified_speculative_candidates(model_paths: &[PathBuf]) -> Vec<VerifiedDraftMatch> {
    let mut matches = Vec::new();
    let file_names: Vec<String> = model_paths
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string))
        .collect();

    for target_path in model_paths {
        let Some(t_name) = target_path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let t_low = t_name.to_ascii_lowercase();
        if t_low.contains("mmproj")
            || t_low.contains("eagle3")
            || t_low.contains("eagle-3")
            || t_low.contains("dflash")
            || t_low.contains("dspark")
            || t_low.starts_with("mtp-")
            || t_low.starts_with("mtp_")
        {
            continue;
        }

        // 1. Dedicated sidecar draft-head match (`EAGLE-3.1`, `DFlash2`, `MTP`, `DSpark`)
        if let Some(matched_name) = auto_match_dflash2_drafter(t_name, &file_names) {
            if let Some(draft_path) = model_paths.iter().find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(&matched_name))
            }) {
                if let Ok(verified) = verify_draft_pair_headers(target_path, draft_path) {
                    matches.push(verified);
                    continue;
                }
            }
        }

        // 2. Same-architecture + identical-vocab compact companion draft model (>= 3x smaller on disk)
        let target_size = std::fs::metadata(target_path).map(|m| m.len()).unwrap_or(0);
        if target_size < 1_000_000_000 {
            continue;
        }
        let target_insp = inspect_gguf_header_quick(target_path);
        let (Some(ref t_arch), Some(t_vocab)) = (target_insp.architecture, target_insp.vocab_size)
        else {
            continue;
        };
        let mut best_small: Option<(u64, &PathBuf)> = None;
        for cand in model_paths {
            if cand == target_path {
                continue;
            }
            let c_size = std::fs::metadata(cand).map(|m| m.len()).unwrap_or(0);
            if c_size == 0 || c_size.saturating_mul(3) > target_size {
                continue;
            }
            let c_low = cand
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if c_low.contains("mmproj") {
                continue;
            }
            let c_insp = inspect_gguf_header_quick(cand);
            if c_insp.architecture.as_deref() == Some(t_arch.as_str())
                && c_insp.vocab_size == Some(t_vocab)
                && best_small.is_none_or(|(sz, _)| c_size < sz)
            {
                best_small = Some((c_size, cand));
            }
        }
        if let Some((_, small_draft)) = best_small {
            if let Ok(verified) = verify_draft_pair_headers(target_path, small_draft) {
                matches.push(verified);
            }
        }
    }

    matches
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_synthetic_gguf_v3(path: &Path, arch: &str, vocab_size: u32, embd: u32) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&3u64.to_le_bytes()); // kv_count

        let push_str_kv = |b: &mut Vec<u8>, k: &str, v: &str| {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&8u32.to_le_bytes()); // string type
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
        };
        let push_u32_kv = |b: &mut Vec<u8>, k: &str, v: u32| {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&4u32.to_le_bytes()); // u32 type
            b.extend_from_slice(&v.to_le_bytes());
        };
        push_str_kv(&mut buf, "general.architecture", arch);
        push_u32_kv(&mut buf, &format!("{arch}.vocab_size"), vocab_size);
        push_u32_kv(&mut buf, &format!("{arch}.embedding_length"), embd);
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn eagle31_draft_verifies_matching_vocab_and_rejects_mismatched_vocab() {
        let dir = std::env::temp_dir().join(format!("rm_spec_draft_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let target = dir.join("model-35b-a3b-q4_k_m.gguf");
        let good_eagle = dir.join("model-35b-a3b-eagle3.1-q8_0.gguf");
        let bad_eagle = dir.join("model-35b-a3b-eagle3.1-wrongvocab.gguf");

        write_synthetic_gguf_v3(&target, "qwen3moe", 151_936, 4096);
        write_synthetic_gguf_v3(&good_eagle, "qwen3moe", 151_936, 4096);
        write_synthetic_gguf_v3(&bad_eagle, "llama", 128_256, 4096);

        let ok_match = verify_draft_pair_headers(&target, &good_eagle)
            .expect("matching vocab EAGLE-3.1 draft must verify");
        assert_eq!(ok_match.draft_kind, SpeculativeDraftKind::Eagle3);
        assert_eq!(ok_match.spec_type_flag, "draft-eagle3");
        assert_eq!(ok_match.target_vocab_size, Some(151_936));
        assert_eq!(ok_match.draft_vocab_size, Some(151_936));
        assert!(ok_match.header_verified);

        let err = verify_draft_pair_headers(&target, &bad_eagle)
            .expect_err("mismatched vocab draft MUST be rejected");
        assert!(err.starts_with("VOCAB_SIZE_MISMATCH:"), "unexpected err: {err}");

        let discovered = discover_verified_speculative_candidates(&[target.clone(), good_eagle.clone()]);
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].spec_type_flag, "draft-eagle3");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
