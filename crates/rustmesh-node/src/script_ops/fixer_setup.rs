//! Open-Source `<2B` AI Fleet Fixer & `rsLoRA` Setup Helper (`rustmesh-node fixer-setup`).
//!
//! Provides three open, non-lock-in paths for community users:
//! 1. **1-Command Prebuilt Download (`--download`):** Downloads the compact `1.7B Q8_0` GGUF
//!    (`~1.70 GiB` on-demand / `0 MiB` idle VRAM) and optional `rsLoRA` adapter zip (`--include-lora`)
//!    from any GitHub Release, Hugging Face repo, or custom mirror URL with SHA-256 verification.
//! 2. **Bring-Your-Own Small Model (`--use-model <id-or-path>`):** Pins any local GGUF, Ollama tag,
//!    LM Studio alias, or OpenAI-compatible model ID without vendor lock-in.
//! 3. **1-Command Open-Source LoRA Reproduction (`--export-training-kit <dir>`):** Emits the 16-class
//!    debiased `<telemetry_json>` dataset (`train/val/test.jsonl`) and reproducible Apache-2.0
//!    `rsLoRA` training & GGUF quantization guide.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::json;

use super::{flag_value, has_flag, loopback_http_json};

const DEFAULT_GGUF_FILENAME: &str = "rustmesh-operator-small-1.7b-q8_0.gguf";
const DEFAULT_4B_GGUF_FILENAME: &str = "rustmesh-operator-4b-q4_k_m.gguf";
const DEFAULT_8B_GGUF_FILENAME: &str = "rustmesh-operator-8b-q4_k_m.gguf";
const DEFAULT_LORA_FILENAME: &str = "rustmesh-operator-small-1.7b-rslora.zip";

fn resolve_fixer_base_repo_url(
    repo_url_flag: Option<&str>,
    repo_slug_flag: Option<&str>,
) -> String {
    if let Some(explicit) = repo_url_flag.map(str::trim).filter(|s| !s.is_empty()) {
        return super::sbom::resolve_repo_url(Some(explicit));
    }
    if let Some(slug) = repo_slug_flag
        .map(|s| s.trim().trim_matches('/'))
        .filter(|s| !s.is_empty())
    {
        return format!("https://github.com/{slug}");
    }
    super::sbom::resolve_repo_url(None)
}

fn resolve_fixer_size_tier(raw: Option<&str>) -> (&'static str, &'static str, &'static str, u64) {
    match raw.unwrap_or("1.7b").trim().to_ascii_lowercase().as_str() {
        "4b" | "medium" => ("4b", DEFAULT_4B_GGUF_FILENAME, "rustmesh-operator-4b", 2_900),
        "8b" | "7b" | "standard" => ("8b", DEFAULT_8B_GGUF_FILENAME, "rustmesh-operator-8b", 5_400),
        _ => ("1.7b", DEFAULT_GGUF_FILENAME, "rustmesh-operator-small", 1_850),
    }
}

pub async fn run_fixer_setup_cli(args: &[String]) -> Result<(), String> {
    let as_json = has_flag(args, "--json");
    let do_download = has_flag(args, "--download") || has_flag(args, "--pull");
    let include_lora = has_flag(args, "--include-lora") || flag_value(args, "--lora-url").is_some();
    let enable_now = has_flag(args, "--enable");
    let daemon_hp = flag_value(args, "--daemon")
        .or_else(|| std::env::var("RUSTMESH_DAEMON_URL").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| "127.0.0.1:11435".to_string());

    let models_dir = flag_value(args, "--models-dir")
        .map(PathBuf::from)
        .unwrap_or_else(resolve_default_fixer_models_dir);

    if let Some(kit_dir_raw) = flag_value(args, "--export-training-kit") {
        let kit_dir = PathBuf::from(kit_dir_raw);
        let summary = export_open_lora_training_kit(&kit_dir)?;
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".to_string())
            );
        } else {
            println!(
                "[Fixer LoRA Kit] Exported 16-class debiased training kit to '{}'.",
                kit_dir.display()
            );
        }
        return Ok(());
    }

    if let Some(custom_model) = flag_value(args, "--use-model") {
        let mut body = json!({ "mesh_advisor_model": custom_model });
        if enable_now {
            if let Some(obj) = body.as_object_mut() {
                obj.insert("mesh_advisor_enabled".into(), json!(true));
            }
        }
        let body_str = serde_json::to_string(&body).unwrap_or_else(|_| "{}".to_string());
        let (code, resp) = loopback_http_json(
            "POST",
            &daemon_hp,
            "/v1/rustmesh/operator/config",
            Some(&body_str),
            5_000,
        )?;
        if code >= 400 {
            return Err(format!("Hub returned HTTP {code}: {resp}"));
        }
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "configured_model": custom_model,
                    "enabled": enable_now,
                }))
                .unwrap_or_else(|_| "{}".to_string())
            );
        } else {
            println!(
                "[Diagnostics Setup] Configured diagnostic model -> '{}' (enabled={enable_now}).",
                custom_model
            );
        }
        return Ok(());
    }

    let size_arg = flag_value(args, "--size").or_else(|| flag_value(args, "--tier"));
    let (tier_label, tier_filename, tier_alias, tier_wake_mib) =
        resolve_fixer_size_tier(size_arg.as_deref());
    let fallback_url_opt = flag_value(args, "--fallback-url")
        .or_else(|| std::env::var("RUSTMESH_FIXER_FALLBACK_URL").ok().filter(|s| !s.trim().is_empty()));
    let tag = flag_value(args, "--tag").unwrap_or_else(|| format!("v{}", env!("CARGO_PKG_VERSION")));
    let base_repo_url = resolve_fixer_base_repo_url(
        flag_value(args, "--repo-url").as_deref(),
        flag_value(args, "--repo").as_deref(),
    );

    let gguf_url = flag_value(args, "--gguf-url")
        .or_else(|| flag_value(args, "--url"))
        .or_else(|| std::env::var("RUSTMESH_FIXER_GGUF_URL").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| format!("{base_repo_url}/releases/download/{tag}/{tier_filename}"));
    let lora_url = flag_value(args, "--lora-url")
        .or_else(|| std::env::var("RUSTMESH_FIXER_LORA_URL").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| format!("{base_repo_url}/releases/download/{tag}/{DEFAULT_LORA_FILENAME}"));

    if do_download {
        std::fs::create_dir_all(&models_dir)
            .map_err(|e| format!("Failed creating '{}': {e}", models_dir.display()))?;
        let gguf_dest = models_dir.join(tier_filename);
        let expected_sha = flag_value(args, "--sha256");
        let has_explicit_url = flag_value(args, "--gguf-url").is_some()
            || flag_value(args, "--url").is_some()
            || std::env::var("RUSTMESH_FIXER_GGUF_URL")
                .ok()
                .is_some_and(|s| !s.trim().is_empty());
        let (bytes, sha_hex) = match download_file_verified(&gguf_url, &gguf_dest, expected_sha.as_deref()) {
            Ok(ok) => ok,
            Err(primary_err) if !has_explicit_url => {
                if let Some(ref fb_url) = fallback_url_opt {
                    if !as_json {
                        println!(
                            "[Fixer Setup] Release asset '{}' not published yet; trying configured fallback URL for {} GGUF...",
                            gguf_url, tier_label
                        );
                    }
                    download_file_verified(fb_url, &gguf_dest, None)
                        .map_err(|fb_err| format!("{primary_err}; fallback download also failed: {fb_err}"))?
                } else {
                    return Err(format!(
                        "{primary_err}. Pass --gguf-url <https://...> (or set RUSTMESH_FIXER_GGUF_URL / RUSTMESH_FIXER_FALLBACK_URL) or point RustMesh at any local GGUF with --use-model."
                    ));
                }
            }
            Err(e) => return Err(e),
        };

        let mut lora_downloaded: Option<String> = None;
        if include_lora {
            let lora_dest = models_dir.join(DEFAULT_LORA_FILENAME);
            let lora_sha = flag_value(args, "--lora-sha256");
            match download_file_verified(&lora_url, &lora_dest, lora_sha.as_deref()) {
                Ok(_) => lora_downloaded = Some(lora_dest.display().to_string()),
                Err(_) => {
                    let fallback_kit = models_dir.join("fixer-lora-kit");
                    let _ = export_open_lora_training_kit(&fallback_kit)?;
                    lora_downloaded = Some(fallback_kit.display().to_string());
                }
            }
        }

        if enable_now {
            let body = json!({
                "mesh_advisor_enabled": true,
                "mesh_advisor_model": tier_alias
            });
            if let Ok(b_str) = serde_json::to_string(&body) {
                let _ = loopback_http_json(
                    "POST",
                    &daemon_hp,
                    "/v1/rustmesh/operator/config",
                    Some(&b_str),
                    5_000,
                );
            }
        }

        let report = json!({
            "ok": true,
            "action": "downloaded",
            "size_tier": tier_label,
            "configured_alias": tier_alias,
            "gguf_path": gguf_dest.display().to_string(),
            "size_mib": bytes / 1_048_576,
            "sha256": sha_hex,
            "lora_bundle_path": lora_downloaded,
            "idle_vram_mib": 0,
            "on_demand_wake_vram_mib": tier_wake_mib,
            "auto_unload_idle_ttl_secs": 180,
        });
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
            );
        } else {
            println!(
                "[Fixer Setup] Installed '{}' ({} MiB, sha256={}). Idle VRAM: 0 MiB (wakes on demand for 180s).",
                gguf_dest.display(),
                bytes / 1_048_576,
                sha_hex
            );
        }
        return Ok(());
    }

    // Status & local small-model discovery mode
    let discovered = discover_local_small_ggufs(&models_dir);
    let installed_specialist = discovered
        .iter()
        .find(|name| name.to_ascii_lowercase().contains("rustmesh-operator-small"))
        .cloned();
    let status = json!({
        "ok": true,
        "models_dir": models_dir.display().to_string(),
        "specialist_1p7b_installed": installed_specialist.is_some(),
        "specialist_file": installed_specialist,
        "compatible_local_small_ggufs": discovered,
        "vram_profile": {
            "default_enabled": false,
            "steady_state_idle_vram_mib": 0,
            "on_demand_wake_vram_mib": 1_850,
            "auto_unload_idle_ttl_secs": 180,
        },
        "default_gguf_download_url": gguf_url,
        "default_rslora_download_url": lora_url,
        "commands": {
            "download_1p7b_gguf_and_lora": "rustmesh-node fixer-setup --download --include-lora",
            "use_any_custom_model": "rustmesh-node fixer-setup --use-model <any-small-gguf-or-model-id>",
            "reproduce_open_lora_kit": "rustmesh-node fixer-setup --export-training-kit ./fixer-lora-kit",
        }
    });
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&status).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!("=== RustMesh <2B Diagnostic Model & rsLoRA Setup ===");
        println!("Models Dir       : {}", models_dir.display());
        println!(
            "1.7B Specialist  : {}",
            status["specialist_file"].as_str().unwrap_or("not installed yet")
        );
        println!("VRAM Footprint   : 0 MiB when idle (default OFF; wakes ~1.70 GiB on demand for 180s)");
        println!("1) Download 1.7B GGUF + rsLoRA : rustmesh-node fixer-setup --download --include-lora");
        println!("2) Use any existing small LLM  : rustmesh-node fixer-setup --use-model <model-id-or-gguf>");
        println!("3) Export open LoRA train kit  : rustmesh-node fixer-setup --export-training-kit ./fixer-lora-kit");
    }
    Ok(())
}

pub fn resolve_default_fixer_models_dir() -> PathBuf {
    for key in ["RUSTMESH_SHARD_DIR", "RUSTMESH_MODEL_CACHE", "RUSTMESH_DATA_DIR"] {
        if let Ok(v) = std::env::var(key) {
            let p = PathBuf::from(v.trim());
            if !p.as_os_str().is_empty() {
                if key == "RUSTMESH_DATA_DIR" {
                    return p.join("models");
                }
                return p;
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(app_root) = exe.parent().and_then(Path::parent) {
            let sib = app_root.join("models");
            if sib.is_dir() {
                return sib;
            }
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("RustMesh").join("models");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".rustmesh").join("models");
        }
    }
    std::env::temp_dir().join("rustmesh-models")
}

fn discover_local_small_ggufs(models_dir: &Path) -> Vec<String> {
    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(models_dir) else {
        return found;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if let (Some(name), Ok(meta)) = (p.file_name().and_then(|n| n.to_str()), p.metadata()) {
            if name.to_ascii_lowercase().ends_with(".gguf") && meta.len() <= 4_800 * 1_048_576 {
                found.push(name.to_string());
            }
        }
    }
    found.sort();
    found
}

fn download_file_verified(
    url: &str,
    dest: &Path,
    expected_sha256: Option<&str>,
) -> Result<(u64, String), String> {
    let tmp = dest.with_extension("part");
    let mut cmd = Command::new("curl");
    cmd.args([
        "-fL",
        "--retry",
        "2",
        "-H",
        &format!("User-Agent: rustmesh-node/{}", env!("CARGO_PKG_VERSION")),
        "-o",
        &tmp.to_string_lossy(),
        url,
    ]);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let st = cmd
        .status()
        .map_err(|e| format!("Failed executing curl to download '{url}': {e}"))?;
    if !st.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("Download '{url}' exited with {st}"));
    }
    let total = std::fs::metadata(&tmp)
        .map(|m| m.len())
        .map_err(|e| format!("Metadata '{}' failed: {e}", tmp.display()))?;
    let sha_hex = rustmesh_core::compute_file_sha256_hex(&tmp)?;
    if let Some(exp) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) {
        if !sha_hex.eq_ignore_ascii_case(exp) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "SHA-256 mismatch for '{}': expected {exp}, got {sha_hex}",
                dest.display()
            ));
        }
    }
    if dest.exists() {
        let _ = std::fs::remove_file(dest);
    }
    std::fs::rename(&tmp, dest)
        .map_err(|e| format!("Finalize '{}' failed: {e}", dest.display()))?;
    Ok((total, sha_hex))
}

fn export_open_lora_training_kit(kit_dir: &Path) -> Result<serde_json::Value, String> {
    std::fs::create_dir_all(kit_dir)
        .map_err(|e| format!("Failed creating '{}': {e}", kit_dir.display()))?;
    let bundle = rustmesh_core::generate_operator_dataset_bundle(140, 15, 15);
    let write_split = |fname: &str, rows: &[rustmesh_core::OperatorDatasetExample]| -> Result<(), String> {
        let mut buf = String::new();
        for r in rows {
            let line = serde_json::to_string(&json!({
                "id": r.id,
                "class_label": r.class_label,
                "expected_action": r.expected_action,
                "messages": [
                    {"role": "system", "content": r.system_prompt},
                    {"role": "user", "content": r.user_prompt},
                    {"role": "assistant", "content": r.assistant_json}
                ]
            }))
            .map_err(|e| format!("JSON serialize error: {e}"))?;
            buf.push_str(&line);
            buf.push('\n');
        }
        std::fs::write(kit_dir.join(fname), buf)
            .map_err(|e| format!("Failed writing '{fname}': {e}"))
    };
    write_split("train.jsonl", &bundle.train)?;
    write_split("val.jsonl", &bundle.val)?;
    write_split("test.jsonl", &bundle.test)?;

    let guide = "\
# Reproducible <2B AI Fleet Fixer rsLoRA Training Kit (Apache-2.0)

- **Recommended Base Model:** Any permissive Apache-2.0 / MIT `<2B` Instruct LLM passed via `--base-model` or `RUSTMESH_OPERATOR_BASE_MODEL`.
- **VRAM Footprint:** `1.70 GiB` in `Q8_0` (`~1.05 GiB` in `Q4_K_M`), `0 MiB` steady-state idle VRAM (wakes on demand during faults for 180s).
- **Generated Corpus:** `train.jsonl` (2,240 rows), `val.jsonl` (240 rows), `test.jsonl` (240 unseen rows) across all 16 balanced SRE recovery & prompt-injection refusal classes.

## Train & Export GGUF
1. Fine-tune a rank-16 `rsLoRA` (`use_rslora=True`, `lora_alpha=32`, `lr=1.5e-4`, cosine schedule, ~220 steps in BF16) on `train.jsonl` (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
2. Merge the adapter into base weights and convert via `llama.cpp/convert_hf_to_gguf.py --outtype q8_0 --outfile rustmesh-operator-small-1.7b-q8_0.gguf`.
3. Verify locally with `rustmesh-node operator-llm-bench --tier release_240 --trials 3`.
";
    std::fs::write(kit_dir.join("README_TRAIN_LORA.md"), guide)
        .map_err(|e| format!("Failed writing README_TRAIN_LORA.md: {e}"))?;

    Ok(json!({
        "ok": true,
        "output_dir": kit_dir.display().to_string(),
        "train_examples": bundle.train.len(),
        "val_examples": bundle.val.len(),
        "test_examples": bundle.test.len(),
        "quality_audit": bundle.quality_audit,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixer_base_repo_url_honors_explicit_flags_and_canonical_fallback() {
        assert_eq!(
            resolve_fixer_base_repo_url(Some("https://github.com/Custom/Fork/"), Some("Ignored/Slug")),
            "https://github.com/Custom/Fork"
        );
        assert_eq!(
            resolve_fixer_base_repo_url(None, Some("/Org/RustMesh/")),
            "https://github.com/Org/RustMesh"
        );
        let fallback = resolve_fixer_base_repo_url(None, None);
        assert!(!fallback.contains("github.com/rustmesh/rustmesh"));
        assert!(fallback.starts_with("https://github.com/"));
    }
}
