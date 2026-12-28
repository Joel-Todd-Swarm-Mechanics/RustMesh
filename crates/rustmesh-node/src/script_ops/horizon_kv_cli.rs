// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust CLI for HorizonKV (`rustmesh-node horizon-kv [plan | bench | sessions]`).

use std::path::PathBuf;

use rustmesh_core::horizon_kv::{
    delete_persisted_horizon_session, list_persisted_horizon_sessions, plan_horizon_kv_memory,
    run_live_horizon_kv_benchmark, run_live_turboquant_benchmark, HorizonKvPlanRequest,
};
use serde_json::json;

use super::{flag_value, has_flag};
use crate::local_engines::node_data_dir;

fn default_sessions_root() -> PathBuf {
    node_data_dir().join("horizon_kv_sessions")
}

pub fn run_horizon_kv_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let sub = args.first().map(String::as_str).unwrap_or("plan");
    let as_json = has_flag(args, "--json");
    let sessions_dir = flag_value(args, "--dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_sessions_root);

    match sub {
        "plan" => {
            let model_hint = flag_value(args, "--model").unwrap_or_else(|| "local-model".into());
            let context_tokens: usize = flag_value(args, "--context")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1_048_576);
            let hot_ring_tokens: usize = flag_value(args, "--hot-ring")
                .and_then(|s| s.parse().ok())
                .unwrap_or(512);
            let l4_work: usize = flag_value(args, "--working-set")
                .and_then(|s| s.parse().ok())
                .unwrap_or(2_048);
            let block_size: usize = flag_value(args, "--block-size")
                .and_then(|s| s.parse().ok())
                .unwrap_or(16);

            let (mut layers, mut kv_heads, mut head_dim) = (32usize, 8usize, 128usize);
            let model_path = std::path::Path::new(&model_hint);
            if model_path.is_file() {
                if let Ok(geom) = rustmesh_core::wan_split_planner::inspect_moe_geometry(
                    model_path,
                    16_384,
                    131_072,
                    16,
                ) {
                    layers = (geom.layers as usize).max(1);
                    head_dim = 128;
                    let bytes_per_tok = (geom.full_state_gib * 1_073_741_824.0) / 131_072.0;
                    let denom = (2 * layers * head_dim * 2) as f64;
                    if denom > 0.0 && bytes_per_tok > 0.0 {
                        kv_heads = (bytes_per_tok / denom).round().clamp(1.0, 64.0) as usize;
                    }
                }
            }
            if let Some(v) = flag_value(args, "--layers").and_then(|s| s.parse().ok()) {
                layers = v;
            }
            if let Some(v) = flag_value(args, "--kv-heads").and_then(|s| s.parse().ok()) {
                kv_heads = v;
            }
            if let Some(v) = flag_value(args, "--head-dim").and_then(|s| s.parse().ok()) {
                head_dim = v;
            }

            let (_gpu, total_vram_mib) = rustmesh_hw::detect_best_local_accelerator();
            let nvme_free_gb = rustmesh_hw::detect_free_disk_gb(&sessions_dir).unwrap_or(0.0);

            let plan = plan_horizon_kv_memory(&HorizonKvPlanRequest {
                model_hint: rustmesh_core::cross_os_file_name(&model_hint).to_string(),
                context_tokens,
                full_attn_layers: layers,
                kv_heads,
                head_dim,
                stock_kv_bytes_per_elem: 2,
                hot_ring_tokens,
                l4_working_set_tokens: l4_work,
                box_block_size: block_size,
                available_vram_mib: total_vram_mib as f64,
                nvme_free_gb,
            });
            if as_json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                println!("=== RustMesh HorizonKV O(1)-VRAM & Direct-IO NVMe L4 Plan ===");
                println!("Model         : {} ({layers} full-attn layers, {kv_heads} KV heads, D={head_dim})", plan.model_hint);
                println!("Context       : {} tokens", plan.context_tokens);
                println!("Stock KV VRAM : {:.2} GiB ({:.1} MiB)", plan.stock_full_kv_gib, plan.stock_full_kv_mib);
                println!("HorizonKV GPU : {:.2} MiB ({:.2} MiB hot ring + {:.2} MiB L4 working set)", plan.horizon_total_active_gpu_kv_mib, plan.horizon_hot_ring_mib, plan.horizon_working_set_mib);
                println!("VRAM Freed    : {:.2} GiB ({:.1}x reduction) | Persistent Host L4 RAM: 0 B", plan.gpu_vram_saved_gib, plan.vram_compression_ratio_x);
                println!("NVMe L4 Cold  : {:.2} GiB | DC-Box Index RAM: {:.2} MiB | Est. Cold Resume: {:.1} ms", plan.nvme_l4_archive_gib, plan.box_index_ram_mib, plan.estimated_cold_resume_ms);
            }
        }
        "bench" => {
            let tokens: usize = flag_value(args, "--tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(65_536);
            let head_dim: usize = flag_value(args, "--head-dim")
                .and_then(|s| s.parse().ok())
                .unwrap_or(128);
            let block_size: usize = flag_value(args, "--block-size")
                .and_then(|s| s.parse().ok())
                .unwrap_or(16);
            let needles: usize = flag_value(args, "--needles")
                .and_then(|s| s.parse().ok())
                .unwrap_or(8);
            let direct_io = !has_flag(args, "--buffered");
            let prefer_gpu = !has_flag(args, "--cpu-only");
            let keep_session = has_flag(args, "--keep-session");
            let session_id = flag_value(args, "--session")
                .unwrap_or_else(|| format!("cli-bench-{}", rustmesh_net::now_epoch_s()));

            let receipt = run_live_horizon_kv_benchmark(
                &sessions_dir,
                &session_id,
                tokens,
                head_dim,
                block_size,
                needles,
                direct_io,
                prefer_gpu,
                keep_session,
            )
            .map_err(std::io::Error::other)?;

            if as_json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!("=== RustMesh HorizonKV Live Direct-IO & QBox Benchmark ===");
                println!("Status       : {} (Needles: {}/{} = {:.1}%, Soundness violations: {})",
                    if receipt.ok { "PASS" } else { "FAIL" },
                    receipt.needles_recalled,
                    receipt.needles_planted,
                    receipt.recall_pct,
                    receipt.soundness_violations
                );
                println!("Accelerator  : {} ({}, parity_verified={})",
                    receipt.accelerator.backend,
                    receipt.accelerator.device_name,
                    receipt.accelerator.parity_verified
                );
                println!("Direct-IO    : {} | Tokens: {} ({} L1 boxes, {} L2 super-boxes)",
                    receipt.direct_io_mode,
                    receipt.tokens_archived,
                    receipt.num_boxes,
                    receipt.num_super_boxes
                );
                println!("NVMe Write   : {:.2} MiB in {:.1} ms ({:.1} MB/s) | Box RAM: {:.2} MiB",
                    receipt.nvme_archive_mib,
                    receipt.archive_write_ms,
                    receipt.archive_write_mb_s,
                    receipt.box_index_ram_mib
                );
                println!("Cold Resume  : {:.1} ms (save {:.1} ms) | QBox Score: {:.1} us | NVMe Read: {:.1} us | Total Query: {:.2} ms",
                    receipt.cold_resume_ms,
                    receipt.save_session_ms,
                    receipt.avg_qbox_score_us,
                    receipt.avg_nvme_read_us,
                    receipt.avg_total_query_ms
                );
            }
            if !receipt.ok {
                std::process::exit(2);
            }
        }
        "sessions" => {
            let action = args.get(1).map(String::as_str).unwrap_or("list");
            if action == "delete" {
                let Some(sid) = args.get(2).cloned().or_else(|| flag_value(args, "--id")) else {
                    return Err("Usage: rustmesh-node horizon-kv sessions delete <session_id>".into());
                };
                let deleted = delete_persisted_horizon_session(&sessions_dir, &sid)
                    .map_err(std::io::Error::other)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "session_id": sid,
                        "deleted": deleted,
                    }))?
                );
            } else {
                let sessions = list_persisted_horizon_sessions(&sessions_dir);
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "ok": true,
                            "sessions_dir": sessions_dir.display().to_string(),
                            "count": sessions.len(),
                            "sessions": sessions,
                        }))?
                    );
                } else {
                    println!(
                        "=== HorizonKV Cold-Resume Sessions ({} in {}) ===",
                        sessions.len(),
                        sessions_dir.display()
                    );
                    for s in sessions {
                        println!(
                            "  {} | {} tokens | {:.2} MiB NVMe | {} | {}",
                            s.session_id,
                            s.total_tokens,
                            (s.blk_bytes + s.box_bytes) as f64 / (1024.0 * 1024.0),
                            s.direct_io_mode,
                            s.created_at_utc
                        );
                    }
                }
            }
        }
        "turboquant-bench" => {
            let tokens: usize = flag_value(args, "--tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(4_096);
            let head_dim: usize = flag_value(args, "--head-dim")
                .and_then(|s| s.parse().ok())
                .unwrap_or(128);
            let receipt = run_live_turboquant_benchmark(tokens, head_dim);
            if as_json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "=== RustMesh TurboQuant (PolarQuant FWHT + Lloyd-Max + QJL) Benchmark ({} tokens, D={}, {}x outliers) ===",
                    receipt.tokens_benchmarked, receipt.head_dim, receipt.outlier_channel_magnitude as u32
                );
                for p in &receipt.profiles {
                    println!(
                        "  {:18} | {:4.2} bpe | {:4.2}x FP16 | cos {:6.4} | abs_err {:6.3} | bias {:+6.3} | recall {:5.1}% | {:.0} tok/s",
                        p.profile,
                        p.bits_per_elem,
                        p.compression_ratio_vs_fp16,
                        p.mean_cosine_similarity,
                        p.mean_abs_dot_error,
                        p.mean_signed_dot_bias,
                        p.top1_needle_recall_pct,
                        p.encode_tokens_per_sec
                    );
                }
            }
            if !receipt.ok {
                std::process::exit(2);
            }
        }
        other => {
            return Err(format!(
                "Unknown horizon-kv subcommand '{other}'. Use: plan | bench | turboquant-bench | sessions"
            )
            .into());
        }
    }
    Ok(())
}
