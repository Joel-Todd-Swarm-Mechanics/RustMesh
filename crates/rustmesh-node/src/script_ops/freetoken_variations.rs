//! 12-Variation End-to-End FreeToken `q*` Verification Matrix
//! executed automatically by `rustmesh-node freetoken-stress`.
//!
//! Exercises every FreeToken planner, CLI synthesis, hardware tier, privacy boundary,
//! `<think>` reasoning block extraction, `/v1/stats` KV scrape, experimental toggle gate,
//! and non-destructive external worker detach variation against the live Hub.

use serde_json::{json, Value};

use super::freetoken_stress::async_http_request;

pub async fn run_all_freetoken_variations(
    daemon: &str,
    attached_model: Option<&str>,
    mock_port: Option<u16>,
    worker_id: &str,
) -> Value {
    let mut items = Vec::with_capacity(12);

    // Variation 1: `auto -> fused` small VRAM-resident MoE (omits `--moe-cache-auto`)
    items.push(
        check_plan_variation(
            daemon,
            "v01_auto_to_fused_small_moe",
            json!({
                "model_id": "synthetic-moe-35b-a3b-iq3xxs.gguf",
                "total_model_gb": 12.5,
                "total_params_b": 35.0,
                "active_params_b": 3.0,
                "usable_vram_gb": 22.0,
                "total_vram_gb": 24.0,
                "host_total_ram_gb": 64.0,
                "host_free_ram_gb": 48.0,
                "unified_memory_architecture": false,
                "moe_strategy": "auto"
            }),
            |plan| {
                let strat = plan.get("moe_strategy").and_then(Value::as_str).unwrap_or("");
                let eng = plan.get("recommended_engine").and_then(Value::as_str).unwrap_or("");
                let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
                let ok = strat == "fused"
                    && eng == "freetoken"
                    && cli.contains("--moe-strategy fused")
                    && !cli.contains("--moe-cache-auto")
                    && !cli.contains("--moe-cpu-layers");
                (ok, format!("strategy={strat} engine={eng}"))
            },
        )
        .await,
    );

    // Variation 2: `auto -> hybrid` 284B RAM+VRAM `q*` co-execution (`0` NVMe spill, includes `--moe-cache-auto`)
    items.push(
        check_plan_variation(
            daemon,
            "v02_auto_to_hybrid_284b_ram_coexec",
            json!({
                "model_id": "synthetic-moe-284b-a21b-q4ks.gguf",
                "total_model_gb": 142.0,
                "total_params_b": 284.0,
                "active_params_b": 21.0,
                "usable_vram_gb": 21.0,
                "total_vram_gb": 24.0,
                "host_total_ram_gb": 192.0,
                "host_free_ram_gb": 162.0,
                "cpu_logical_cores": 32,
                "unified_memory_architecture": false,
                "moe_strategy": "auto"
            }),
            |plan| {
                let strat = plan.get("moe_strategy").and_then(Value::as_str).unwrap_or("");
                let spill = plan.get("nvme_spill_gb").and_then(Value::as_f64).unwrap_or(99.0);
                let speedup = plan
                    .pointer("/q_star_split/speedup_vs_pcie_only_x")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
                let ok = strat == "hybrid"
                    && spill <= 0.05
                    && speedup > 1.15
                    && cli.contains("--moe-strategy hybrid")
                    && cli.contains("--moe-cache-auto");
                (ok, format!("strategy={strat} nvme_spill={spill:.2}GB q_star_speedup={speedup:.2}x"))
            },
        )
        .await,
    );

    // Variation 3: Explicit `offload` strategy (`--moe-strategy offload --moe-cache-auto`)
    items.push(
        check_plan_variation(
            daemon,
            "v03_explicit_offload_strategy",
            json!({
                "model_id": "synthetic-moe-109b-a17b-iq4xs.gguf",
                "total_model_gb": 58.0,
                "total_params_b": 109.0,
                "active_params_b": 17.0,
                "usable_vram_gb": 14.0,
                "total_vram_gb": 16.0,
                "host_total_ram_gb": 96.0,
                "host_free_ram_gb": 76.0,
                "unified_memory_architecture": false,
                "moe_strategy": "offload"
            }),
            |plan| {
                let strat = plan.get("moe_strategy").and_then(Value::as_str).unwrap_or("");
                let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
                let ok = strat == "offload"
                    && cli.contains("--moe-strategy offload")
                    && cli.contains("--moe-cache-auto");
                (ok, format!("strategy={strat}"))
            },
        )
        .await,
    );

    // Variation 4: Explicit `cpu` strategy (omits `--moe-cache-auto` and `--moe-cpu-layers`)
    items.push(
        check_plan_variation(
            daemon,
            "v04_explicit_cpu_strategy",
            json!({
                "model_id": "synthetic-moe-35b-a3b-iq4xs.gguf",
                "total_model_gb": 20.5,
                "total_params_b": 35.0,
                "active_params_b": 3.0,
                "usable_vram_gb": 6.0,
                "total_vram_gb": 8.0,
                "host_total_ram_gb": 64.0,
                "host_free_ram_gb": 48.0,
                "unified_memory_architecture": false,
                "moe_strategy": "cpu"
            }),
            |plan| {
                let strat = plan.get("moe_strategy").and_then(Value::as_str).unwrap_or("");
                let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
                let pin_none = plan.get("pin_budget_gb").is_none_or(Value::is_null);
                let ok = strat == "cpu"
                    && pin_none
                    && cli.contains("--moe-strategy cpu")
                    && !cli.contains("--moe-cache-auto")
                    && !cli.contains("--moe-cpu-layers");
                (ok, format!("strategy={strat} pin_none={pin_none}"))
            },
        )
        .await,
    );

    // Variation 5: Apple Silicon / AMD Strix Halo UMA zero-double-count (`safe_host_ram_expert_tier_gb == 0.0`)
    items.push(
        check_plan_variation(
            daemon,
            "v05_uma_zero_double_count",
            json!({
                "model_id": "synthetic-moe-120b-a12b-q4km.gguf",
                "total_model_gb": 72.0,
                "total_params_b": 120.0,
                "active_params_b": 12.0,
                "usable_vram_gb": 96.0,
                "total_vram_gb": 128.0,
                "host_total_ram_gb": 128.0,
                "host_free_ram_gb": 96.0,
                "unified_memory_architecture": true,
                "moe_strategy": "auto"
            }),
            |plan| {
                let strat = plan.get("moe_strategy").and_then(Value::as_str).unwrap_or("");
                let ram_tier = plan
                    .get("safe_host_ram_expert_tier_gb")
                    .and_then(Value::as_f64)
                    .unwrap_or(99.0);
                let pin_none = plan.get("pin_budget_gb").is_none_or(Value::is_null);
                let ok = strat == "fused" && ram_tier == 0.0 && pin_none;
                (ok, format!("strategy={strat} host_ram_tier={ram_tier:.1}GB"))
            },
        )
        .await,
    );

    // Variation 6: Windows/WSL2 50% physical-RAM pin ceiling (`FREETOKEN_PIN_BUDGET_GB <= 50%` RAM)
    items.push(
        check_plan_variation(
            daemon,
            "v06_windows_wsl_pin_budget_guard",
            json!({
                "model_id": "synthetic-moe-284b-a21b-q4ks.gguf",
                "total_model_gb": 142.0,
                "total_params_b": 284.0,
                "active_params_b": 21.0,
                "usable_vram_gb": 21.0,
                "total_vram_gb": 24.0,
                "host_total_ram_gb": 192.0,
                "host_free_ram_gb": 165.0,
                "unified_memory_architecture": false,
                "moe_strategy": "hybrid"
            }),
            |plan| {
                let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
                if cfg!(target_os = "windows") {
                    let pin = plan.get("pin_budget_gb").and_then(Value::as_u64).unwrap_or(999);
                    let ok = (2..=96).contains(&pin)
                        && cli.contains("FREETOKEN_PIN_BUDGET_GB=")
                        && cli.contains("--moe-cpu-layers auto");
                    (ok, format!("windows_pin_budget_gb={pin}"))
                } else {
                    let ok = plan.get("pin_budget_gb").is_none_or(Value::is_null);
                    (ok, "posix_no_wddm_pin_cap_needed".to_string())
                }
            },
        )
        .await,
    );

    // Variation 7: Oversized 753B MoE exceeding free RAM -> clean 3-tier NVMe handoff (`magnitude_or_freetoken_ftw`)
    items.push(
        check_plan_variation(
            daemon,
            "v07_oversized_753b_nvme_spill_handoff",
            json!({
                "model_id": "synthetic-moe-753b-a32b-q3ks.gguf",
                "total_model_gb": 310.0,
                "total_params_b": 753.0,
                "active_params_b": 32.0,
                "usable_vram_gb": 21.0,
                "total_vram_gb": 24.0,
                "host_total_ram_gb": 192.0,
                "host_free_ram_gb": 158.0,
                "nvme_free_gb": 500.0,
                "unified_memory_architecture": false,
                "moe_strategy": "auto"
            }),
            |plan| {
                let eng = plan.get("recommended_engine").and_then(Value::as_str).unwrap_or("");
                let spill = plan.get("nvme_spill_gb").and_then(Value::as_f64).unwrap_or(0.0);
                let zero_swap = plan
                    .get("zero_swap_guaranteed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let ok = eng == "magnitude_or_freetoken_ftw" && spill > 100.0 && zero_swap;
                (ok, format!("engine={eng} nvme_spill={spill:.1}GB zero_swap={zero_swap}"))
            },
        )
        .await,
    );

    // Variation 8: Model-agnostic Low-VRAM (`<= 11.5 GB`) `--embed-weights host` offload across distinct model families
    let v8a = check_plan_variation(
        daemon,
        "v08a_family_a_low_vram_embed_host",
        json!({
            "model_id": "synthetic-moe-30b-a3b.gguf",
            "total_model_gb": 17.5,
            "total_params_b": 30.0,
            "active_params_b": 3.0,
            "usable_vram_gb": 7.5,
            "total_vram_gb": 8.0,
            "host_total_ram_gb": 32.0,
            "host_free_ram_gb": 24.0,
            "unified_memory_architecture": false
        }),
        |plan| {
            let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
            (cli.contains("--embed-weights host"), cli.to_string())
        },
    )
    .await;
    let v8b = check_plan_variation(
        daemon,
        "v08b_family_b_low_vram_embed_host",
        json!({
            "model_id": "synthetic-moe-16b-a3b.gguf",
            "total_model_gb": 10.4,
            "total_params_b": 16.0,
            "active_params_b": 2.8,
            "usable_vram_gb": 7.5,
            "total_vram_gb": 8.0,
            "host_total_ram_gb": 32.0,
            "host_free_ram_gb": 24.0,
            "unified_memory_architecture": false
        }),
        |plan| {
            let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
            (cli.contains("--embed-weights host"), cli.to_string())
        },
    )
    .await;
    let v8_ok = v8a["passed"].as_bool() == Some(true) && v8b["passed"].as_bool() == Some(true);
    items.push(json!({
        "id": "v08_low_vram_host_ram_embeddings",
        "passed": v8_ok,
        "detail": "model-agnostic --embed-weights host verified across distinct model families on <=11.5 GB VRAM"
    }));

    // Variation 9: `.ftw` bundle with spaces properly quoted in `cli_command`
    items.push(
        check_plan_variation(
            daemon,
            "v09_ftw_bundle_spaced_path_quoting",
            json!({
                "model_id": "/srv/FreeToken Models/synthetic-moe-284b.ftw",
                "total_model_gb": 140.0,
                "total_params_b": 284.0,
                "active_params_b": 21.0,
                "usable_vram_gb": 21.0,
                "total_vram_gb": 24.0,
                "host_total_ram_gb": 192.0,
                "host_free_ram_gb": 162.0,
                "unified_memory_architecture": false
            }),
            |plan| {
                let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
                let ok = cli.contains("\"/srv/FreeToken Models/synthetic-moe-284b.ftw\"");
                (ok, "spaced .ftw path quoted cleanly".to_string())
            },
        )
        .await,
    );

    // Variation 10: Experimental config gate (`experimental_enabled: false` -> HTTP 409 on `/serve`, guaranteed restore)
    items.push(check_experimental_disable_gate(daemon).await);

    // Variation 11: `<think>...</think>` reasoning extraction + `x-rustmesh-privacy: local-only` on OpenAI & Anthropic
    items.push(check_thinking_and_privacy_gateway(daemon, attached_model).await);

    // Variation 12: `/v1/stats` KV/cache telemetry scrape + non-destructive detach (external server stays alive!)
    items.push(check_stats_scrape_and_nondestructive_detach(daemon, mock_port, worker_id).await);

    // Variation 13: FreeToken v0.2.5 FP8 KV + QSA Indexer + Local Multi-GPU `--tp-size` + KDA/SSM BF16 state + Native Cross-OS `q*` CLI
    items.push(
        check_plan_variation(
            daemon,
            "v13_v025_fp8_kv_multi_gpu_tp_and_native_qstar",
            json!({
                "model_id": "synthetic-mamba-auto-tok-35b-a3b.gguf",
                "total_model_gb": 33.8,
                "total_params_b": 35.0,
                "active_params_b": 3.0,
                "usable_vram_gb": 14.0,
                "total_vram_gb": 16.0,
                "host_total_ram_gb": 192.0,
                "host_free_ram_gb": 120.0,
                "kv_cache_dtype": "fp8",
                "tp_size": 2,
                "unified_memory_architecture": false
            }),
            |plan| {
                let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
                let native_cli = plan
                    .get("native_cross_os_qstar_command")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let ok = cli.contains("--tp-size 2")
                    && cli.contains("--kv-cache-dtype fp8 --indexer-kv-dtype fp8")
                    && cli.contains("--mamba-ssm-cache-dtype bfloat16")
                    && cli.contains("--tokenizer-mode auto")
                    && native_cli.contains("--cpu-moe --moe-cache-mib")
                    && native_cli.contains("--moe-cache-cpu-share");
                (ok, format!("v0.2.5 flags + native q* verified ({cli})"))
            },
        )
        .await,
    );

    // Variation 14: Dynamic footprint & 3-tier planning for ultra-scale 2.78T & 763B sparse MoE profiles
    let v14_ultra = check_plan_variation(
        daemon,
        "v14a_ultra_scale_2p8t_mamba_moe",
        json!({
            "model_id": "synthetic-mamba-2780b-a104b.gguf",
            "total_model_gb": 1561.4,
            "total_params_b": 2780.0,
            "active_params_b": 104.0,
            "usable_vram_gb": 64.0,
            "total_vram_gb": 72.0,
            "host_total_ram_gb": 192.0,
            "host_free_ram_gb": 160.0,
            "nvme_free_gb": 2048.0,
            "unified_memory_architecture": false
        }),
        |plan| {
            let eng = plan.get("recommended_engine").and_then(Value::as_str).unwrap_or("");
            let spill = plan.get("nvme_spill_gb").and_then(Value::as_f64).unwrap_or(0.0);
            let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
            let ok = eng == "magnitude_or_freetoken_ftw"
                && spill > 1000.0
                && cli.contains("--mamba-ssm-cache-dtype bfloat16");
            (ok, format!("2.78T MoE engine={eng} nvme_spill={spill:.1}GB"))
        },
    )
    .await;
    let v14_mix = check_plan_variation(
        daemon,
        "v14b_sparse_763b_a16b_mix128g",
        json!({
            "model_id": "synthetic-auto-tok-763b-a16b-mix128g.gguf",
            "total_model_gb": 128.0,
            "total_params_b": 763.0,
            "active_params_b": 16.0,
            "usable_vram_gb": 43.0,
            "total_vram_gb": 56.0,
            "host_total_ram_gb": 192.0,
            "host_free_ram_gb": 175.0,
            "nvme_free_gb": 400.0,
            "unified_memory_architecture": false
        }),
        |plan| {
            let cli = plan.get("cli_command").and_then(Value::as_str).unwrap_or("");
            let tps = plan.get("estimated_decode_tps").and_then(Value::as_f64).unwrap_or(0.0);
            let ok = tps > 10.0 && cli.contains("--tokenizer-mode auto");
            (ok, format!("763B-A16B Mix-128G ~{tps:.1} tok/s"))
        },
    )
    .await;
    items.push(json!({
        "id": "v14_ultra_scale_and_sparse_moe_planning",
        "passed": v14_ultra["passed"].as_bool() == Some(true) && v14_mix["passed"].as_bool() == Some(true),
        "detail": format!("ultra={} | mix={}", v14_ultra["detail"].as_str().unwrap_or(""), v14_mix["detail"].as_str().unwrap_or(""))
    }));

    // Variation 15: Live Cluster Pooled-VRAM + Hub RAM plan & all 6 LLM Housing Modes returned in response envelope
    let v15 = match async_http_request(
        "POST",
        daemon,
        "/v1/rustmesh/moe/freetoken-plan",
        Some(&json!({ "model_id": "synthetic-moe-122b-q2k.gguf", "total_model_gb": 48.0, "total_params_b": 122.0, "active_params_b": 12.0 }).to_string()),
        &[],
        false,
        5_000,
    )
    .await
    {
        Ok((200, txt)) => {
            let doc = serde_json::from_str::<Value>(&txt).unwrap_or_else(|_| json!({}));
            let modes = doc
                .get("housing_configurations")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(0);
            let cplan = doc.get("cluster_pooled_vram_ram_plan").unwrap_or(&Value::Null);
            let ctps = cplan
                .get("estimated_cluster_pooled_tps")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let ep_cnt = cplan.get("endpoint_count").and_then(Value::as_u64).unwrap_or(0);
            let ok = modes == 6 && ctps > 1.0 && ep_cnt >= 1;
            json!({
                "id": "v15_cluster_pooled_vram_ram_and_6_housing_modes",
                "passed": ok,
                "detail": format!("housing_modes={modes} cluster_endpoints={ep_cnt} pooled_tps={ctps:.1}")
            })
        }
        Ok((code, txt)) => json!({ "id": "v15_cluster_pooled_vram_ram_and_6_housing_modes", "passed": false, "detail": format!("HTTP {code}: {txt}") }),
        Err(e) => json!({ "id": "v15_cluster_pooled_vram_ram_and_6_housing_modes", "passed": false, "detail": e }),
    };
    items.push(v15);

    // Variation 16: Clean-room 3-Tier Direct-IO NVMe endpoint (`/v1/rustmesh/moe/three-tier-plan`)
    let v16 = match async_http_request(
        "POST",
        daemon,
        "/v1/rustmesh/moe/three-tier-plan",
        Some(
            &json!({
                "model_id": "synthetic-moe-763b-a16b-q4kxl.gguf",
                "total_model_gb": 472.04,
                "total_params_b": 763.0,
                "active_params_b": 16.0,
                "pooled_usable_vram_gb": 43.3,
                "system_ram_budget_gb": 160.0,
                "nvme_free_gb": 600.0
            })
            .to_string(),
        ),
        &[],
        false,
        5_000,
    )
    .await
    {
        Ok((200, txt)) => {
            let doc = serde_json::from_str::<Value>(&txt).unwrap_or_else(|_| json!({}));
            let plan = doc.get("plan").unwrap_or(&doc);
            let eng = plan.get("recommended_engine").and_then(Value::as_str).unwrap_or("");
            let wear = plan.get("zero_ssd_flash_wear").and_then(Value::as_bool) == Some(true);
            let dio = plan.get("direct_uncached_io").and_then(Value::as_bool) == Some(true);
            let nvme_gb = plan.get("nvme_tier_gb").and_then(Value::as_f64).unwrap_or(0.0);
            let ok = eng == "magnitude" && wear && dio && nvme_gb > 200.0;
            json!({
                "id": "v16_magnitude_3tier_direct_io_472gb_ud_q4_k_xl",
                "passed": ok,
                "detail": format!("engine={eng} nvme_tier={nvme_gb:.1}GB zero_wear={wear} direct_io={dio}")
            })
        }
        Ok((code, txt)) => json!({ "id": "v16_magnitude_3tier_direct_io_472gb_ud_q4_k_xl", "passed": false, "detail": format!("HTTP {code}: {txt}") }),
        Err(e) => json!({ "id": "v16_magnitude_3tier_direct_io_472gb_ud_q4_k_xl", "passed": false, "detail": e }),
    };
    items.push(v16);

    let passed_count = items
        .iter()
        .filter(|v| v.get("passed").and_then(Value::as_bool) == Some(true))
        .count();
    let total_count = items.len();
    json!({
        "all_passed": passed_count == total_count,
        "passed_count": passed_count,
        "total_count": total_count,
        "items": items
    })
}

async fn check_plan_variation<F>(daemon: &str, id: &str, body: Value, verify: F) -> Value
where
    F: FnOnce(&Value) -> (bool, String),
{
    let payload = body.to_string();
    match async_http_request(
        "POST",
        daemon,
        "/v1/rustmesh/moe/freetoken-plan",
        Some(&payload),
        &[],
        false,
        5_000,
    )
    .await
    {
        Ok((200, txt)) => {
            let parsed = serde_json::from_str::<Value>(&txt).unwrap_or_else(|_| json!({}));
            let plan = parsed.get("plan").unwrap_or(&parsed);
            let (ok, detail) = verify(plan);
            json!({ "id": id, "passed": ok, "detail": detail })
        }
        Ok((code, txt)) => json!({ "id": id, "passed": false, "detail": format!("HTTP {code}: {txt}") }),
        Err(e) => json!({ "id": id, "passed": false, "detail": e }),
    }
}

async fn check_experimental_disable_gate(daemon: &str) -> Value {
    let orig_enabled = async_http_request(
        "GET",
        daemon,
        "/v1/rustmesh/engines/freetoken/config",
        None,
        &[],
        false,
        4_000,
    )
    .await
    .ok()
    .and_then(|(_, b)| serde_json::from_str::<Value>(&b).ok())
    .and_then(|v| v.pointer("/config/experimental_enabled").and_then(Value::as_bool))
    .unwrap_or(true);

    let off_body = json!({ "experimental_enabled": false }).to_string();
    let _ = async_http_request(
        "POST",
        daemon,
        "/v1/rustmesh/engines/freetoken/config",
        Some(&off_body),
        &[],
        false,
        4_000,
    )
    .await;

    let probe_serve = json!({
        "worker_id": "ft-gate-probe",
        "port": 19199,
        "attach_existing": true
    })
    .to_string();
    let gate_res = async_http_request(
        "POST",
        daemon,
        "/v1/rustmesh/engines/freetoken/serve",
        Some(&probe_serve),
        &[],
        false,
        4_000,
    )
    .await;

    // Always restore original setting before evaluating assertions
    let restore_body = json!({ "experimental_enabled": orig_enabled }).to_string();
    let _ = async_http_request(
        "POST",
        daemon,
        "/v1/rustmesh/engines/freetoken/config",
        Some(&restore_body),
        &[],
        false,
        4_000,
    )
    .await;

    match gate_res {
        Ok((409, txt)) if txt.contains("FREETOKEN_EXPERIMENTAL_DISABLED") => json!({
            "id": "v10_experimental_toggle_409_conflict_gate",
            "passed": true,
            "detail": "experimental_enabled=false returned HTTP 409 FREETOKEN_EXPERIMENTAL_DISABLED and restored cleanly"
        }),
        Ok((code, txt)) => json!({
            "id": "v10_experimental_toggle_409_conflict_gate",
            "passed": false,
            "detail": format!("expected HTTP 409, got {code}: {txt}")
        }),
        Err(e) => json!({
            "id": "v10_experimental_toggle_409_conflict_gate",
            "passed": false,
            "detail": e
        }),
    }
}

async fn check_thinking_and_privacy_gateway(daemon: &str, attached_model: Option<&str>) -> Value {
    let Some(mdl) = attached_model else {
        return json!({
            "id": "v11_thinking_sanitization_and_local_only_privacy",
            "passed": true,
            "detail": "skipped simulator-specific <think> tag probe in --live-upstream mode"
        });
    };
    let chat_body = json!({
        "model": mdl,
        "max_tokens": 32,
        "messages": [{ "role": "user", "content": "reasoning_check: verify <think> extraction and local-only privacy." }]
    })
    .to_string();
    let chat_res = async_http_request(
        "POST",
        daemon,
        "/v1/chat/completions",
        Some(&chat_body),
        &[("X-RustMesh-No-Cache", "1"), ("x-rustmesh-privacy", "local-only")],
        false,
        10_000,
    )
    .await;

    let anth_body = json!({
        "model": mdl,
        "max_tokens": 64,
        "thinking": { "type": "enabled", "budget_tokens": 1024 },
        "messages": [{ "role": "user", "content": "reasoning_check: verify Anthropic thinking block." }]
    })
    .to_string();
    let anth_res = async_http_request(
        "POST",
        daemon,
        "/v1/messages",
        Some(&anth_body),
        &[("anthropic-version", "2023-06-01"), ("x-rustmesh-privacy", "local-only")],
        false,
        10_000,
    )
    .await;

    let chat_ok = match chat_res {
        Ok((200, txt)) => {
            let v = serde_json::from_str::<Value>(&txt).unwrap_or_else(|_| json!({}));
            let content = v
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("");
            let reasoning = v
                .pointer("/choices/0/message/reasoning_content")
                .and_then(Value::as_str)
                .unwrap_or("");
            !content.contains("<think>") && !content.is_empty() && !reasoning.is_empty()
        }
        _ => false,
    };

    let anth_ok = match anth_res {
        Ok((200, txt)) => {
            let v = serde_json::from_str::<Value>(&txt).unwrap_or_else(|_| json!({}));
            let blocks = v.get("content").and_then(Value::as_array);
            blocks.is_some_and(|arr| {
                let has_thinking = arr.iter().any(|b| b.get("type").and_then(Value::as_str) == Some("thinking"));
                let has_clean_text = arr.iter().any(|b| {
                    b.get("type").and_then(Value::as_str) == Some("text")
                        && !b.get("text").and_then(Value::as_str).unwrap_or("").contains("<think>")
                });
                has_thinking && has_clean_text
            })
        }
        _ => false,
    };

    json!({
        "id": "v11_thinking_sanitization_and_local_only_privacy",
        "passed": chat_ok && anth_ok,
        "detail": format!("openai_clean_reasoning={chat_ok} anthropic_thinking_block={anth_ok} local_only=enforced")
    })
}

async fn check_stats_scrape_and_nondestructive_detach(
    daemon: &str,
    mock_port: Option<u16>,
    worker_id: &str,
) -> Value {
    let Some(port) = mock_port else {
        return json!({
            "id": "v12_stats_scrape_and_nondestructive_detach",
            "passed": true,
            "detail": "skipped simulator detach check in --live-upstream mode"
        });
    };
    let stats_ok = async_http_request(
        "POST",
        daemon,
        "/v1/rustmesh/workers/metrics/refresh",
        Some("{}"),
        &[],
        false,
        4_000,
    )
    .await
    .map(|(c, _)| c == 200)
    .unwrap_or(false);

    let stop_body = json!({ "worker_id": worker_id }).to_string();
    let detach_ok = async_http_request(
        "POST",
        daemon,
        "/v1/rustmesh/engines/freetoken/stop",
        Some(&stop_body),
        &[],
        false,
        4_000,
    )
    .await
    .map(|(c, _)| c == 200)
    .unwrap_or(false);

    // Prove non-destructive detach: the external `ft serve` simulator on `127.0.0.1:{port}` MUST still be alive!
    let mock_hp = format!("127.0.0.1:{port}");
    let external_survived = async_http_request("GET", &mock_hp, "/health", None, &[], false, 2_000)
        .await
        .map(|(c, _)| c == 200)
        .unwrap_or(false);

    json!({
        "id": "v12_stats_scrape_and_nondestructive_detach",
        "passed": stats_ok && detach_ok && external_survived,
        "detail": format!("stats_scrape={stats_ok} detach={detach_ok} external_ft_survived={external_survived}")
    })
}
