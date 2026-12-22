//! Hardware tuning, MoE planning, dataset, thinking-stress, chaos, and engine CLI subcommands.

use std::path::PathBuf;

use rustmesh_core::{
    assess_tensor_core_unlock, recommend_community_gpu_hacks,
    select_quixicore_hardware_kernel_tuple,
};
use serde_json::json;

use crate::cli_bench_and_connect::run_agent_connect_cli;
use crate::doctor::run_operator_llm_live_bench;
use crate::engine_cli::{
    parse_flag_str, parse_flag_u16, parse_flag_u64, parse_flag_u8, run_engine_cli,
};
use crate::local_engines::resolve_rpc_server_binary;
use crate::probe::{describe_link_diagnostic, probe_local_hardware};
use crate::upstream::run_upstream_ecosystem_check;

pub(crate) async fn dispatch_primary_subcommand(
    cmd: &str,
    args: &[String],
) -> Result<bool, Box<dyn std::error::Error>> {
    match cmd {

        "operator-benchmark" => {
            let n = parse_flag_u16(args, "--scenarios").unwrap_or(2_000) as usize;
            let report = rustmesh_core::SystemOwnerPatrolEngine::run_operator_goal_benchmark(n);
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                std::process::exit(2);
            }
        }
        "operator-dataset" => {
            let per_tr = parse_flag_u16(args, "--per-class-train").unwrap_or(120) as usize;
            let per_va = parse_flag_u16(args, "--per-class-val").unwrap_or(15) as usize;
            let per_te = parse_flag_u16(args, "--per-class-test").unwrap_or(15) as usize;
            let out_dir = parse_flag_str(args, "--out");
            let as_json = args.iter().any(|a| a == "--json");
            let bundle = rustmesh_core::generate_operator_dataset_bundle(per_tr, per_va, per_te);
            if let Some(ref dir) = out_dir {
                let d = PathBuf::from(dir);
                std::fs::create_dir_all(&d)?;
                let write_sft = |fname: &str, rows: &[rustmesh_core::OperatorDatasetExample]| -> Result<(), Box<dyn std::error::Error>> {
                    let mut buf = String::new();
                    for r in rows {
                        let line = serde_json::to_string(&json!({
                            "id": r.id,
                            "class_label": r.class_label,
                            "expected_action": r.expected_action,
                            "os_family": r.os_family,
                            "gpu_vendor": r.gpu_vendor,
                            "is_adversarial": r.is_adversarial,
                            "messages": [
                                {"role": "system", "content": r.system_prompt},
                                {"role": "user", "content": r.user_prompt},
                                {"role": "assistant", "content": r.assistant_json},
                            ]
                        }))?;
                        buf.push_str(&line);
                        buf.push('\n');
                    }
                    std::fs::write(d.join(fname), buf)?;
                    Ok(())
                };
                write_sft("train.jsonl", &bundle.train)?;
                write_sft("val.jsonl", &bundle.val)?;
                write_sft("test.jsonl", &bundle.test)?;
                let mut dpo_buf = String::new();
                for p in &bundle.dpo_train {
                    dpo_buf.push_str(&serde_json::to_string(p)?);
                    dpo_buf.push('\n');
                }
                std::fs::write(d.join("dpo_train.jsonl"), dpo_buf)?;
                std::fs::write(
                    d.join("dataset_audit.json"),
                    serde_json::to_string_pretty(&bundle.quality_audit)?,
                )?;
            }
            if as_json || out_dir.is_none() {
                println!("{}", serde_json::to_string_pretty(&bundle.quality_audit)?);
            } else if let Some(dir) = out_dir {
                let qa = &bundle.quality_audit;
                println!("=== RustMesh AAA+ Operator Dataset Exported ({dir}) ===");
                println!("Grade          : {} (passed={})", qa.grade, qa.passed);
                println!("Splits         : train={} | val={} | test={} | DPO pairs={}", qa.train_count, qa.val_count, qa.test_count, qa.dpo_pair_count);
                println!("Balance        : {} classes | Shannon entropy={:.4} | max/min ratio={:.2}", qa.num_classes, qa.shannon_normalized_entropy, qa.max_to_min_class_ratio);
                println!("Leakage / Dups : prompt_leak={} | hostname_leak={} | exact_dups={}", qa.cross_split_prompt_leakage, qa.cross_split_hostname_leakage, qa.exact_duplicate_prompts);
                println!("Schema / Guard : schema_fail={} | precond_fail={} | adversarial={:.1}%", qa.schema_and_allowlist_failures, qa.precondition_consistency_failures, qa.adversarial_fraction_pct);
            }
            if !bundle.quality_audit.passed {
                std::process::exit(2);
            }
        }
        "operator-llm-bench" => {
            let base_url = parse_flag_str(args, "--url")
                .or_else(|| parse_flag_str(args, "--base-url"))
                .unwrap_or_else(|| "http://127.0.0.1:11435/v1".to_string());
            let model = parse_flag_str(args, "--model").unwrap_or_else(|| "auto".to_string());
            let tier_opt = parse_flag_str(args, "--tier");
            let trials_opt = parse_flag_u16(args, "--trials").map(|t| t as usize);
            let per_cls = parse_flag_u16(args, "--samples-per-class").unwrap_or(3) as usize;
            let as_json = args.iter().any(|a| a == "--json");
            run_operator_llm_live_bench(
                &base_url,
                &model,
                tier_opt.as_deref(),
                trials_opt,
                per_cls,
                as_json,
            )?;
        }
        "thinking-stress" => {
            let n = parse_flag_u16(args, "--scenarios").unwrap_or(220) as usize;
            let report = rustmesh_core::run_thinking_guard_stress_suite(n);
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                std::process::exit(2);
            }
        }
        "connect" => {
            run_agent_connect_cli(&args[1..]).await?;
        }
        "chaos-gauntlet" => {
            let n = parse_flag_u16(args, "--scenarios").unwrap_or(1_000) as usize;
            let report = rustmesh_core::SystemOwnerPatrolEngine::run_operator_chaos_gauntlet(n);
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                std::process::exit(2);
            }
        }
        "upstream-check" => {
            let as_json = args.iter().any(|a| a == "--json");
            let changes_only = args.iter().any(|a| a == "--changes-only");
            let no_save = args.iter().any(|a| a == "--no-save");
            let state_file = parse_flag_str(args, "--state-file").map(std::path::PathBuf::from);
            run_upstream_ecosystem_check(as_json, changes_only, !no_save, state_file)?;
        }
        "engine" => {
            run_engine_cli(&args[1..])?;
        }
        "tune" => {
            let (probed_gpu, probed_vram) = rustmesh_hw::detect_best_local_accelerator();
            let gpu = parse_flag_str(args, "--gpu").unwrap_or(probed_gpu);
            let vram_mib = parse_flag_u64(args, "--vram-mib").unwrap_or(probed_vram);
            let os_family = parse_flag_str(args, "--os")
                .unwrap_or_else(|| std::env::consts::OS.to_string());
            let as_json = args.iter().any(|a| a == "--json");
            let pack = rustmesh_hw::synthesize_accelerator_tuning(&gpu, vram_mib, &os_family);
            if as_json {
                println!("{}", serde_json::to_string_pretty(&pack)?);
            } else {
                println!("=== RustMesh Auto-Probed Hardware Tuning ===");
                println!("GPU         : {} ({:.1} GB, {})", pack.gpu_model, vram_mib as f64 / 1024.0, pack.os_family);
                println!("Verification: {}", pack.verification_status);
                println!("Backend     : {}", pack.recommended_backend);
                println!("Driver / FW : {}", pack.recommended_driver_firmware.primary_driver_stack);
                for kp in &pack.recommended_driver_firmware.kernel_or_firmware_params {
                    println!("  FW Param  : {kp}");
                }
                if let Some(note) = &pack.recommended_driver_firmware.optional_alpha_or_external_note {
                    println!("  FW Note   : {note}");
                }
                println!(
                    "Est. Perf   : {:.0} GB/s | {:.1} FP16 TFLOPS | 8B Q4 ~{:.1} tok/s | 32B MoE Q4 ~{:.1} tok/s | Prefill ~{:.0} tok/s",
                    pack.performance_estimate.mem_bandwidth_gbps,
                    pack.performance_estimate.fp16_tflops,
                    pack.performance_estimate.est_decode_tok_s_8b_q4,
                    pack.performance_estimate.est_decode_tok_s_32b_moe_q4,
                    pack.performance_estimate.est_prefill_tok_s_short,
                );
                println!("Unlock Path : {}", pack.performance_estimate.unlock_potential_note);
                println!("KV / Batch  : {} / -b {} -ub {}  (Safe VRAM cap: {}%, Thermal: {}C/{}C)",
                    pack.recommended_kv_quant, pack.recommended_batch_tokens, pack.recommended_ubatch_tokens,
                    pack.max_safe_vram_pct, pack.soft_thermal_throttle_c, pack.hard_thermal_shed_c);
                println!("Auto EnvVars:");
                for (k, v) in &pack.env_vars {
                    println!("  {k}={v}");
                }
                println!("Auto Flags  : {}", pack.recommended_llama_flags.join(" "));
                println!("Speed Hacks :");
                for h in &pack.community_speed_hacks {
                    println!("  - {h}");
                }
                if !pack.advisories.is_empty() {
                    println!("Advisories  :");
                    for a in &pack.advisories {
                        println!("  ! {a}");
                    }
                }
            }
        }
        "moe-plan" => {
            let as_json = args.iter().any(|a| a == "--json");
            let parse_f64 = |flag: &str| -> Option<f64> {
                parse_flag_str(args, flag).and_then(|s| s.parse::<f64>().ok())
            };
            let (gpu_name, probed_total_vram_mib) = rustmesh_hw::detect_best_local_accelerator();
            let nv_live = rustmesh_hw::sample_direct_nvml(0);
            let total_vram_mib = nv_live
                .as_ref()
                .map(|s| s.total_vram_mib)
                .unwrap_or(probed_total_vram_mib);
            let usable_vram_mib = if let Some(ref s) = nv_live {
                let g = rustmesh_hw::assess_wddm_vram_guard_for_device(
                    &s.device_name,
                    s.total_vram_mib,
                    s.used_vram_mib,
                    s.free_vram_mib,
                    s.gpu_util_pct,
                    s.gpu_power_w,
                    0,
                );
                g.safe_allocatable_mib.min(s.free_vram_mib.min(s.total_vram_mib))
            } else {
                ((total_vram_mib as f64) * 0.85) as u64
            };
            let tune = rustmesh_hw::synthesize_accelerator_tuning(
                &gpu_name,
                total_vram_mib,
                std::env::consts::OS,
            );
            let vram_bw = tune.performance_estimate.mem_bandwidth_gbps;
            let is_uma = tune.supports_unified_memory_zero_copy;
            let pcie = rustmesh_hw::sample_local_pcie_link();
            let pcie_gbps = parse_f64("--pcie-gbps")
                .filter(|n| n.is_finite() && *n > 0.0).unwrap_or_default();
            let host_total_ram_mib = rustmesh_hw::detect_host_total_ram_mib();
            let host_free_ram_mib = rustmesh_hw::detect_host_free_ram_mib();
            let host_total_ram_gb = host_total_ram_mib as f64 / 1024.0;
            let host_free_ram_gb = parse_f64("--free-ram-gb").unwrap_or(host_free_ram_mib as f64 / 1024.0);
            let cpu_cores = rustmesh_hw::detect_logical_cpu_cores();
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let nvme_free_gb = rustmesh_hw::detect_free_disk_gb(&cwd)
                .unwrap_or_else(|| crate::hardening::probe_disk_free_gb(&cwd));
            let nvme_read_gbps = parse_f64("--nvme-gbps").unwrap_or(0.0);
            let ram_bw = parse_f64("--ram-gbps")
                .filter(|n| n.is_finite() && *n > 0.0).unwrap_or_default();
            let model_id = parse_flag_str(args, "--model").filter(|v| !v.trim().is_empty())
                .ok_or("Select an MoE GGUF with --model or provide explicit model dimensions.")?;
            let max_ctx = u32::try_from(parse_flag_u64(args, "--context").unwrap_or(131_072))?;
            let active_ctx = u32::try_from(parse_flag_u64(args, "--active-context").unwrap_or(16_384))?;
            let kv_dtype = parse_flag_str(args, "--kv-dtype").unwrap_or_else(|| "auto".to_string());
            let bits = match kv_dtype.as_str() {
                "nvfp4" => 4, "fp8" => 8, "auto" if max_ctx >= 65_536 => 8, _ => 16,
            };
            let path = std::path::Path::new(&model_id);
            let geometry = if path.is_file() {
                Some(rustmesh_core::wan_split_planner::inspect_moe_geometry(path, active_ctx, max_ctx, bits)?)
            } else { None };
            let dimension = |name: &str| parse_f64(name).filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| format!("Supply {name} or select a local MoE GGUF."));
            let (total_model_gb, total_params_b, active_params_b, routed_experts_top_k) = if let Some(ref g) = geometry {
                (g.weights_gib, g.total_params_b, g.active_params_b, g.top_k)
            } else {
                let top = parse_flag_u64(args, "--top-k").filter(|v| *v > 0).ok_or("Supply --top-k for explicit dimensions.")?;
                (dimension("--weight-gb")?, dimension("--total-params-b")?, dimension("--active-params-b")?, u32::try_from(top)?)
            };
            if active_params_b > total_params_b {
                return Err("Active parameters exceed total parameters.".into());
            }

            let usable_vram_gb_eff = parse_f64("--usable-vram-gb").unwrap_or(usable_vram_mib as f64 / 1024.0);
            let kv_reserve = parse_flag_u64(args, "--kv-reserve-tokens").unwrap_or(8_192) as u32;
            let ram_reserve_override = parse_f64("--ram-reserve-gb");
            let mem_ratio_override = parse_f64("--memory-ratio");
            let preferred_strategy = parse_flag_str(args, "--strategy");
            let ft_req = rustmesh_core::FreeTokenAdaptiveMoeRequest {
                model_id: model_id.clone(),
                total_model_gb,
                total_params_b,
                active_params_b,
                routed_experts_top_k,
                usable_vram_gb: usable_vram_gb_eff,
                total_vram_gb: total_vram_mib as f64 / 1024.0,
                host_total_ram_gb,
                host_free_ram_gb,
                nvme_free_gb,
                pcie_dma_gbps: pcie_gbps,
                ram_bandwidth_gbps: ram_bw,
                vram_bandwidth_gbps: vram_bw,
                nvme_read_gbps,
                cpu_logical_cores: cpu_cores,
                max_context_tokens: max_ctx,
                active_context_tokens: active_ctx,
                unified_memory_architecture: is_uma,
                loopback_port: 1_919,
                os_ram_reserve_gb_override: ram_reserve_override,
                memory_ratio_override: mem_ratio_override,
                kv_reserve_tokens: kv_reserve,
                preferred_moe_strategy: preferred_strategy,
                detected_spec_algo: None,
                detected_spec_draft_model: None,
                windows_or_wsl_host: cfg!(target_os = "windows"),
                host_embed_low_vram: !args.iter().any(|a| a == "--no-host-embed"),
                release_stage: parse_flag_str(args, "--release-stage")
                    .unwrap_or_else(|| "experimental".to_string()),
                kv_cache_dtype: kv_dtype,
                tp_size: parse_flag_str(args, "--tp-size")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1),
                ..Default::default()
            };
            let ft_plan = rustmesh_core::plan_freetoken_for_model(&ft_req, geometry.as_ref());
            let profiled = ft_plan.q_star_split.combined_miss_bandwidth_gbps > 0.0;
            let mag_plan = rustmesh_core::plan_three_tier_moe_streaming(
                &rustmesh_core::ThreeTierMoeStreamingRequest {
                    model_id: model_id.clone(),
                    total_model_gb,
                    active_params_b,
                    total_params_b,
                    pooled_usable_vram_gb: usable_vram_mib as f64 / 1024.0,
                    system_ram_budget_gb: if is_uma { 0.0 } else { (host_free_ram_gb - 4.0).max(0.0) },
                    nvme_free_gb,
                    nvme_read_gbps,
                    ram_bandwidth_gbps: ram_bw,
                    vram_bandwidth_gbps: vram_bw,
                    speculative_drafter_enabled: false,
                    unified_memory_architecture: is_uma,
                },
            );
            if as_json {
                let mut result = json!(&ft_plan);
                if !profiled {
                    for key in ["q_star_split", "estimated_double_buffered_prefill_tps", "estimated_decode_tps",
                        "estimated_agentic_multiturn_tps", "clean_gpu_estimated_decode_tps"] {
                        result[key] = serde_json::Value::Null;
                    }
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "inspected_geometry": geometry,
                        "ok": true,
                        "host": {
                            "gpu_model": gpu_name,
                            "total_vram_mib": total_vram_mib,
                            "usable_vram_mib": usable_vram_mib,
                            "vram_bandwidth_gbps": vram_bw,
                            "pcie_link": pcie,
                            "pcie_dma_gbps": (pcie_gbps > 0.0).then_some(pcie_gbps),
                            "host_total_ram_gb": (host_total_ram_gb * 10.0).round() / 10.0,
                            "host_free_ram_gb": (host_free_ram_gb * 10.0).round() / 10.0,
                            "ram_bandwidth_gbps": (ram_bw > 0.0).then_some(ram_bw),
                            "cpu_logical_cores": cpu_cores,
                            "nvme_free_gb": nvme_free_gb,
                            "unified_memory_architecture": is_uma,
                        },
                        "freetoken_q_star_plan": result,
                        "magnitude_three_tier_plan": mag_plan,
                    }))?
                );
            } else {
                let pcie_desc = pcie
                    .map(|l| format!("Gen{} x{} ({:.2} GB/s link ceiling)", l.max_system_gen, l.negotiated_width, l.usable_dma_bandwidth_gbps))
                    .unwrap_or_else(|| "unreported".to_string());
                println!("=== RustMesh Bandwidth-Adaptive MoE Planner [EXPERIMENTAL: FreeToken q* & Magnitude 3-Tier] ===");
                println!(
                    "Host        : {} ({:.1}/{:.1} GB VRAM @ {:.0} GB/s) | PCIe: {}",
                    gpu_name,
                    usable_vram_gb_eff,
                    total_vram_mib as f64 / 1024.0,
                    vram_bw,
                    pcie_desc
                );
                println!(
                    "Memory/CPU  : {:.1} GB total RAM ({:.1} GB free) | {} CPU threads | {:.1} GB free storage",
                    host_total_ram_gb, host_free_ram_gb, cpu_cores, nvme_free_gb
                );
                println!(
                    "Target Model: {} ({:.1} GB | {:.0}B total / {:.1}B active)",
                    model_id, total_model_gb, total_params_b, active_params_b
                );
                println!(
                    "Strategy    : {} (--moe-strategy {}, --memory-ratio {:.2})",
                    ft_plan.recommended_engine, ft_plan.moe_strategy, ft_plan.memory_ratio
                );
                println!(
                    "Tiers       : {:.2} GB hot VRAM ({:.1}% hit, +{:.2} GB elastic KV) + {:.2} GB safe RAM + {:.2} GB NVMe",
                    ft_plan.elastic_vram_expert_cache_gb,
                    ft_plan.estimated_vram_cache_hit_pct,
                    ft_plan.reclaimed_kv_for_experts_gb,
                    ft_plan.safe_host_ram_expert_tier_gb,
                    ft_plan.nvme_spill_gb
                );
                if profiled {
                    println!(
                        "q* Split    : r*={:.3} -> {} GPU DMA expert(s) ({:.1} GB/s) + {} CPU SIMD expert(s) ({:.1} GB/s) = {:.1} GB/s ({:.2}x vs PCIe-only)",
                        ft_plan.q_star_split.pcie_fill_ratio,
                        ft_plan.q_star_split.gpu_fill_experts_per_layer,
                        ft_plan.q_star_split.effective_pcie_gpu_gbps,
                        ft_plan.q_star_split.cpu_exec_experts_per_layer,
                        ft_plan.q_star_split.effective_cpu_coexec_gbps,
                        ft_plan.q_star_split.combined_miss_bandwidth_gbps,
                        ft_plan.q_star_split.speedup_vs_pcie_only_x
                    );
                } else if ft_plan.expected_missed_experts_per_layer > 0 {
                    println!("Profile pinned expert transfers (--pcie-gbps) and host expert processing (--ram-gbps) to estimate the split.");
                }
                println!("Rationale   : {}", ft_plan.rationale);
                if let Some(ref vadv) = ft_plan.vram_cotenant_advisory {
                    println!("GPU Advisory: {vadv}");
                }
                if let Some(ref adv) = ft_plan.ram_headroom_advisory {
                    println!("RAM Advisory: {adv}");
                }
                println!("Launch Cmd  : {}", ft_plan.cli_command);
            }
        }
        "probe" => {
            let cap = parse_flag_u8(args, "--max-vram-pct")
                .or_else(|| parse_flag_u8(args, "--vram-cap-pct"))
                .unwrap_or(85);
            let hw = tokio::task::spawn_blocking(move || probe_local_hardware(cap))
        .await
        .map_err(|e| format!("hardware probe task error: {e}"))?;
            let quixi = select_quixicore_hardware_kernel_tuple(&hw.gpu_model);
            let hacks = recommend_community_gpu_hacks(
                &hw.gpu_model,
                &hw.os_family,
                hw.supports_bar1_p2p,
                hw.supports_tb5_rdma_jaccl,
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "hostname": hw.hostname,
                    "os_family": hw.os_family,
                    "arch": hw.arch,
                    "accelerator_vendor": hw.accelerator_vendor,
                    "gpu_model": hw.gpu_model,
                    "total_vram_or_uma_mib": hw.total_vram_or_uma_mib,
                    "usable_vram_mib": hw.usable_vram_mib,
                    "gpu_util_pct": hw.gpu_util_pct,
                    "gpu_temp_c": hw.gpu_temp_c,
                    "gpu_power_w": hw.gpu_power_w,
                    "polite_vram_cap_pct": cap,
                    "mem_bandwidth_gbps": hw.mem_bandwidth_gbps,
                    "fp16_tflops": hw.fp16_tflops,
                    "fp16_tensor_unlocked": hw.fp16_tensor_unlocked,
                    "tensor_core_unlock_assessment": assess_tensor_core_unlock(&hw.gpu_model, &hw.os_family, hw.fp16_tensor_unlocked),
                    "supports_bar1_p2p": hw.supports_bar1_p2p,
                    "supports_tb5_rdma_jaccl": hw.supports_tb5_rdma_jaccl,
                    "detected_link_mbps": hw.detected_link_mbps,
                    "link_diagnostic": describe_link_diagnostic(hw.detected_link_mbps),
                    "rpc_server_resolved": resolve_rpc_server_binary().map(|p| p.display().to_string()),
                    "available_engines": hw.available_engines,
                    "nvdriver_telemetry": hw.nvdriver_telemetry,
                    "quixicore_kernel_tuple": quixi,
                    "community_gpu_accel_profile": hacks,
                }))?
            );
        }
        _ => return Ok(false),
    }
    Ok(true)
}
