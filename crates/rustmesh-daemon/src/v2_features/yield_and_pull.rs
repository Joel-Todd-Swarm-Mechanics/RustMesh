use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use rustmesh_core::{
    auto_match_dflash2_drafter, build_agent_connect_recipes, curated_frontier_model_catalog,
    is_allowed_model_pull_url, plan_betelgeuse_basinkv_and_moe_cache, plan_tiered_moe_parallel_and_drafting_v3,
    resolve_model_mirror_url, utc_now, CuratedModelBundle, LocalGpuYieldState, ModelRegistryMirror,
    RUSTMESH_DEFAULT_DAEMON_URL,
};
use rustmesh_net::compute_file_blake3;
use serde_json::{json, Value};

use super::*;
use crate::{verify_optional_api_key, DaemonState};

/// `GET /v1/rustmesh/yield`: Inspect current "Yield Local GPU" toggle state.
pub async fn yield_status_handler(State(st): State<DaemonState>) -> Json<Value> {
    let ys = st
        .yield_state
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let healthy_peers = st
        .mesh_hub
        .registry
        .list_peers()
        .into_iter()
        .filter(|p| p.last_tunnel_error.is_none())
        .count();
    Json(json!({
        "ok": true,
        "yield_local_gpu": ys,
        "healthy_remote_peers": healthy_peers,
        "checked_at_utc": utc_now(),
    }))
}

/// `POST /v1/rustmesh/yield`: Local GPU yield mode (protects co-tenant ML training & heavy compute).
/// Immediately stops all RustMesh-owned local workers (preserving external co-tenant
/// workloads) and routes all new inference turns to healthy remote QUIC peers.
pub async fn yield_toggle_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let enabled = payload
        .get("enabled")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let reason = payload
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or(if enabled {
            "co_tenant_ml_training_yield"
        } else {
            "resumed_hybrid_cluster_pooling"
        })
        .to_string();

    let mut drained = 0u32;
    if enabled {
        let sup_arc = Arc::clone(&st.supervisor);
        let stopped_ids: Vec<String> = tokio::task::spawn_blocking(move || {
            if let Ok(mut sup) = sup_arc.lock() {
                let local_ids: Vec<String> = sup
                    .list_workers()
                    .into_iter()
                    .filter(|w| w.uses_local_hub_gpu)
                    .map(|w| w.worker_id)
                    .collect();
                let mut stopped = Vec::new();
                for wid in local_ids {
                    if sup.stop_worker(&wid).is_ok() {
                        stopped.push(wid);
                    }
                }
                stopped
            } else {
                Vec::new()
            }
        })
        .await
        .unwrap_or_default();
        drained = stopped_ids.len() as u32;
        if !stopped_ids.is_empty() {
            if let Ok(mut eng) = st.engine.lock() {
                for wid in &stopped_ids {
                    eng.worker_supervisor.remove_worker(wid);
                }
            }
        }
    }
    let new_state = LocalGpuYieldState {
        enabled,
        reason,
        enabled_at_utc: if enabled { Some(utc_now()) } else { None },
        drained_local_workers: drained,
    };
    if let Ok(mut guard) = st.yield_state.lock() {
        *guard = new_state.clone();
    }
    // Keep patrol operator state strictly synchronized with manual yield/resume so autopilot
    // never overrides an explicit human toggle on the next 15s cycle!
    if let Ok(mut p) = st.patrol.lock() {
        p.hub_yield_active = enabled;
        p.hub_auto_yielded_by_operator = false;
    }
    let _ = st.ws_notify.send(());
    let healthy_peers = st
        .mesh_hub
        .registry
        .list_peers()
        .into_iter()
        .filter(|p| p.last_tunnel_error.is_none())
        .count();
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "yield_local_gpu": new_state,
            "healthy_remote_peers": healthy_peers,
            "message": if enabled {
                format!("Local GPU yielded ({drained} RustMesh worker(s) drained; co-tenants untouched). Routing inference to {healthy_peers} remote peer(s).")
            } else {
                "Local GPU restored to hybrid RustMesh compute pool.".to_string()
            }
        })),
    )
        .into_response()
}

/// `GET /v1/rustmesh/kv/slots`: Live Sticky KV Slot affinity table & token-savings telemetry.
pub async fn sticky_kv_slots_handler(State(st): State<DaemonState>) -> Json<Value> {
    let snap = st
        .sticky_kv_slots
        .lock()
        .map(|tbl| tbl.snapshot())
        .unwrap_or_else(|_| json!({}));
    Json(json!({
        "ok": true,
        "sticky_kv": snap,
        "checked_at_utc": utc_now(),
    }))
}

/// `POST /v1/rustmesh/betelgeuse/plan`: Live Betelgeuse BasinKV 512K + MoE expert cache +
/// Adaptive DFlash2 block-diffusion speed estimator against live cluster VRAM & RAM.
pub async fn betelgeuse_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let default_model = tel
        .warm_residents
        .first()
        .or_else(|| tel.on_disk_models.first())
        .map(String::as_str)
        .unwrap_or("");
    let model_name = payload
        .get("model_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model);
    let model_weight_gb = payload
        .get("model_weight_gb")
        .and_then(Value::as_f64)
        .unwrap_or(20.5);
    let default_vram_mib = if tel.wddm_safe_allocatable_mib > 0 {
        tel.wddm_safe_allocatable_mib
    } else {
        tel.free_vram_mib
    };
    let usable_vram_mib = payload
        .get("usable_vram_mib")
        .and_then(Value::as_u64)
        .unwrap_or(default_vram_mib);
    let host_ram_mib = payload
        .get("host_ram_mib")
        .and_then(Value::as_u64)
        .unwrap_or_else(rustmesh_hw::detect_host_total_ram_mib);
    let target_ctx = payload
        .get("target_context_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(524_288) as u32;
    let bw = payload
        .get("gpu_mem_bandwidth_gbps")
        .and_then(Value::as_f64)
        .unwrap_or_else(|| {
            rustmesh_hw::synthesize_accelerator_tuning(
                &tel.gpu_device_name,
                tel.total_vram_mib,
                std::env::consts::OS,
            )
            .performance_estimate
            .mem_bandwidth_gbps
        });
    let dflash2 = payload
        .get("dflash2_available")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let plan = plan_betelgeuse_basinkv_and_moe_cache(
        model_name,
        model_weight_gb,
        usable_vram_mib,
        host_ram_mib,
        target_ctx,
        bw,
        dflash2,
    );
    Json(json!({
        "ok": true,
        "betelgeuse_plan": plan,
        "checked_at_utc": utc_now(),
    }))
}

/// `POST /v1/rustmesh/strata/plan`: Clean-room Strata v0.2.34-aligned unified main engine planner
/// supporting NVIDIA, AMD (including Radeon 890M/880M gfx1150 Strix Point, RDNA 4 Windows WMMA,
/// OS-aware `--kv-grow`, and restored `.strata` Loop 2-step), Intel Arc Pro B70 (`--batch N`),
/// Apple Silicon, all K-quant builds, BF16 word table, DFlash2/MTP, and 128K native context KV.
pub async fn strata_plan_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let default_model = tel
        .warm_residents
        .first()
        .or_else(|| tel.on_disk_models.first())
        .map(String::as_str)
        .unwrap_or("");
    let model_name = payload
        .get("model_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model);
    let model_weight_gb = payload
        .get("model_weight_gb")
        .and_then(Value::as_f64)
        .unwrap_or(20.5);
    let gpu_model = payload
        .get("gpu_model")
        .and_then(Value::as_str)
        .unwrap_or(&tel.gpu_device_name);
    let os_family = payload
        .get("os_family")
        .and_then(Value::as_str)
        .unwrap_or(std::env::consts::OS);
    let default_vram_mib = if tel.wddm_safe_allocatable_mib > 0 {
        tel.wddm_safe_allocatable_mib
    } else {
        tel.free_vram_mib
    };
    let usable_vram_mib = payload
        .get("usable_vram_mib")
        .and_then(Value::as_u64)
        .unwrap_or(default_vram_mib);
    let host_ram_mib = payload
        .get("host_ram_mib")
        .and_then(Value::as_u64)
        .unwrap_or_else(rustmesh_hw::detect_host_total_ram_mib);
    let bw = payload
        .get("gpu_mem_bandwidth_gbps")
        .and_then(Value::as_f64)
        .unwrap_or_else(|| {
            rustmesh_hw::synthesize_accelerator_tuning(gpu_model, tel.total_vram_mib, os_family)
                .performance_estimate
                .mem_bandwidth_gbps
        });
    let coding = payload
        .get("coding_or_json_workload")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let explicit_drafting = payload.get("drafting").and_then(Value::as_str);
    let context_tokens = payload
        .get("context_tokens")
        .and_then(Value::as_u64)
        .map(|v| v.clamp(4_096, 1_048_576) as u32)
        .unwrap_or(131_072);
    let quant_build = payload.get("quant_build").and_then(Value::as_str);
    let bf16_word_table = payload.get("bf16_word_table").and_then(Value::as_bool);

    let plan = plan_tiered_moe_parallel_and_drafting_v3(
        model_name,
        model_weight_gb,
        gpu_model,
        usable_vram_mib,
        host_ram_mib,
        bw,
        coding,
        explicit_drafting,
        context_tokens,
        quant_build,
        bf16_word_table,
        os_family,
    );
    Json(json!({
        "ok": true,
        "strata_plan": plan,
        "checked_at_utc": utc_now(),
    }))
}

/// `GET /v1/rustmesh/connect`: Explicit zero-silent-config recipes wiring Claude Code, Codex CLI,
/// OpenCode, and Cursor directly into RustMesh's pooled local OpenAI/Anthropic gateway.
pub async fn agent_connect_handler(State(st): State<DaemonState>) -> Json<Value> {
    let tel = st.telemetry_rx.borrow().clone();
    let default_model = tel
        .warm_residents
        .first()
        .cloned()
        .unwrap_or_else(|| "rustmesh-auto".to_string());
    let base = RUSTMESH_DEFAULT_DAEMON_URL.trim_end_matches("/v1");
    let recipes: Vec<_> = build_agent_connect_recipes(base, &default_model)
        .into_iter()
        .filter(|r| matches!(r.tool_id.as_str(), "codex" | "opencode" | "cursor"))
        .collect();
    Json(json!({
        "ok": true,
        "gateway_base_url": base,
        "default_model": default_model,
        "cli_command": "rustmesh-node connect [codex|opencode|cursor|all] [--check|--write]",
        "recipes": recipes,
        "checked_at_utc": utc_now(),
    }))
}

/// `GET /v1/rustmesh/models/catalog`: Curated 2026/2027 GGUF + DFlash2 Model Hub catalog
/// annotated with real-time on-disk presence & auto-paired DFlash2 drafters.
pub async fn models_catalog_handler(State(st): State<DaemonState>) -> Json<Value> {
    let st_bg = st.clone();
    let local = tokio::task::spawn_blocking(move || discover_local_gguf_files(&st_bg))
        .await
        .unwrap_or_default();
    let local_names: Vec<String> = local.iter().map(|(n, _, _)| n.clone()).collect();
    let models_dir = resolve_primary_models_dir(&st);
    let external_catalog = curated_frontier_model_catalog();
    let effective_catalog: Vec<CuratedModelBundle> = if !external_catalog.is_empty() {
        external_catalog
    } else {
        local
            .iter()
            .map(|(fname, _, bytes)| {
                let size_gb = (*bytes as f64 / 1_073_741_824.0 * 100.0).round() / 100.0;
                CuratedModelBundle {
                    id: fname.to_ascii_lowercase(),
                    display_name: fname.clone(),
                    family: "local-gguf".to_string(),
                    hf_repo: String::new(),
                    gguf_file_name: fname.clone(),
                    download_url: String::new(),
                    size_gb,
                    recommended_engine: "llama_server".to_string(),
                    recommended_context: 32_768,
                    supports_basinkv_512k: false,
                    dflash2_drafter_repo: None,
                    dflash2_drafter_file: None,
                    dflash2_drafter_url: None,
                    dflash2_drafter_mib: None,
                    notes: "Dynamically discovered from local watched model folders.".to_string(),
                }
            })
            .collect()
    };
    let bundles: Vec<Value> = effective_catalog
        .into_iter()
        .map(|b| {
            let on_disk = local_names
                .iter()
                .any(|n| n.eq_ignore_ascii_case(&b.gguf_file_name));
            let drafter_on_disk = b
                .dflash2_drafter_file
                .as_deref()
                .is_some_and(|df| local_names.iter().any(|n| n.eq_ignore_ascii_case(df)));
            let matched_drafter = auto_match_dflash2_drafter(&b.gguf_file_name, &local_names);
            json!({
                "bundle": b,
                "on_disk": on_disk,
                "drafter_on_disk": drafter_on_disk,
                "auto_matched_local_drafter": matched_drafter,
            })
        })
        .collect();
    Json(json!({
        "ok": true,
        "models_dir": models_dir.display().to_string(),
        "local_gguf_count": local.len(),
        "catalog": bundles,
        "checked_at_utc": utc_now(),
    }))
}

/// `GET /v1/rustmesh/models/pulls`: Live progress of background Hugging Face model downloads.
pub async fn models_pulls_status_handler(State(st): State<DaemonState>) -> Json<Value> {
    let jobs: Vec<ModelPullJobState> = st
        .pull_jobs
        .lock()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default();
    Json(json!({
        "ok": true,
        "pull_jobs": jobs,
        "checked_at_utc": utc_now(),
    }))
}

fn is_valid_hf_repo(repo: &str) -> bool {
    let trimmed = repo.trim();
    let Some((owner, name)) = trimmed.split_once('/') else {
        return false;
    };
    if owner.is_empty()
        || name.is_empty()
        || name.contains('/')
        || owner.contains("..")
        || name.contains("..")
        || owner == "."
        || name == "."
    {
        return false;
    }
    owner
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn is_valid_hf_file(file: &str) -> bool {
    let trimmed = file.trim();
    !trimmed.is_empty()
        && trimmed != "."
        && !trimmed.contains("..")
        && !trimmed.contains('/')
        && !trimmed.contains('\\')
        && !trimmed.contains(':')
        && !trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f)
}

fn build_hardened_model_pull_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() >= 10 {
                return attempt.error("too many redirects");
            }
            let target = attempt.url().to_string();
            if is_allowed_model_pull_url(&target) {
                attempt.follow()
            } else {
                attempt.error(format!(
                    "REDIRECT_BLOCKED: redirect target '{target}' is outside verified model registries"
                ))
            }
        }))
        .build()
        .map_err(|e| format!("Failed building hardened model pull HTTP client: {e}"))
}

/// `POST /v1/rustmesh/models/pull`: Starts a resumable background Hugging Face GGUF (and
/// optional DFlash2 drafter) pull with live progress & BLAKE3 verification.
pub async fn models_pull_handler(
    State(st): State<DaemonState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(resp) = verify_optional_api_key(&st, &headers) {
        return *resp;
    }
    let pull_client = match build_hardened_model_pull_client() {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": e })),
            )
                .into_response();
        }
    };
    let mirror = match payload
        .get("mirror")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("modelscope") | Some("cn") => ModelRegistryMirror::ModelScope,
        _ => ModelRegistryMirror::HuggingFace,
    };
    let mut downloads: Vec<(String, String)> = Vec::new();
    if let Some(fixer_tier) = payload.get("fixer_tier").and_then(Value::as_str) {
        let fname = match fixer_tier.trim().to_ascii_lowercase().as_str() {
            "4b" | "medium" => "rustmesh-operator-4b-q4_k_m.gguf",
            "8b" | "7b" | "standard" => "rustmesh-operator-8b-q4_k_m.gguf",
            _ => "rustmesh-operator-small-1.7b-q8_0.gguf",
        };
        let custom_url = payload
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var("RUSTMESH_FIXER_GGUF_URL")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        let raw_hf_repo = payload
            .get("hf_repo")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var("RUSTMESH_FIXER_HF_REPO")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        let fallback_url = if let Some(hf_repo) = raw_hf_repo {
            if !is_valid_hf_repo(&hf_repo) {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": "INVALID_HF_REPO: expected 'owner/repo' using [A-Za-z0-9._-] with no '..'."
                    })),
                )
                    .into_response();
            }
            let hf_file = payload
                .get("hf_file")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(fname);
            if !is_valid_hf_file(hf_file) {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": "INVALID_HF_FILE: single basename without '/', '\\', '..', or ':' required."
                    })),
                )
                    .into_response();
            }
            Some(resolve_model_mirror_url(&hf_repo, hf_file, mirror))
        } else {
            None
        };
        let chosen_url = if let Some(u) = custom_url {
            u
        } else {
            let repo_base = std::env::var("RUSTMESH_PUBLIC_REPO_URL")
                .ok()
                .map(|s| s.trim().trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "https://github.com/joel-todd/RustMesh".to_string());
            let rel_url = format!(
                "{repo_base}/releases/download/v{}/{fname}",
                env!("CARGO_PKG_VERSION")
            );
            let rel_exists = if is_allowed_model_pull_url(&rel_url) {
                tokio::time::timeout(
                    Duration::from_secs(4),
                    pull_client.head(&rel_url).send(),
                )
                .await
                .ok()
                .and_then(|r| r.ok())
                .is_some_and(|resp| resp.status().is_success())
            } else {
                false
            };
            if rel_exists {
                rel_url
            } else if let Some(fb) = fallback_url {
                fb
            } else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "ok": false,
                        "error": format!(
                            "Release asset '{rel_url}' is not published yet. Supply 'url' (or set RUSTMESH_FIXER_GGUF_URL / RUSTMESH_FIXER_HF_REPO) or point Studio at any local GGUF."
                        )
                    })),
                )
                    .into_response();
            }
        };
        downloads.push((fname.to_string(), chosen_url));
    } else if let Some(bundle_id) = payload.get("bundle_id").and_then(Value::as_str) {
        let Some(bundle) = curated_frontier_model_catalog()
            .into_iter()
            .find(|b| b.id.eq_ignore_ascii_case(bundle_id.trim()))
        else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "ok": false, "error": format!("Unknown bundle_id '{bundle_id}'.") })),
            )
                .into_response();
        };
        let main_url = if mirror == ModelRegistryMirror::ModelScope {
            resolve_model_mirror_url(&bundle.hf_repo, &bundle.gguf_file_name, mirror)
        } else {
            bundle.download_url
        };
        downloads.push((bundle.gguf_file_name, main_url));
        if payload
            .get("include_dflash2_drafter")
            .and_then(Value::as_bool)
            .unwrap_or(true)
        {
            if let (Some(df), Some(du)) = (bundle.dflash2_drafter_file, bundle.dflash2_drafter_url) {
                let draft_url = if mirror == ModelRegistryMirror::ModelScope {
                    bundle
                        .dflash2_drafter_repo
                        .as_deref()
                        .map(|r| resolve_model_mirror_url(r, &df, mirror))
                        .unwrap_or(du)
                } else {
                    du
                };
                downloads.push((df, draft_url));
            }
        }
    } else if let (Some(fname), Some(url)) = (
        payload.get("file_name").and_then(Value::as_str),
        payload.get("url").and_then(Value::as_str),
    ) {
        let clean_name = fname.trim();
        let clean_url = url.trim();
        if !is_allowed_model_pull_url(clean_url) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "URL_BLOCKED: only verified https://huggingface.co/ or https://modelscope.cn/ GGUF URLs are permitted." })),
            )
                .into_response();
        }
        if clean_name.is_empty()
            || !clean_name.to_ascii_lowercase().ends_with(".gguf")
            || clean_name.contains("..")
            || clean_name.contains('/')
            || clean_name.contains('\\')
        {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "INVALID_FILE_NAME: basename ending in .gguf required." })),
            )
                .into_response();
        }
        downloads.push((clean_name.to_string(), clean_url.to_string()));
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Provide either 'bundle_id' or ('file_name' + 'url')." })),
        )
            .into_response();
    }

    // Enforce strict SSRF allowlist & basename validation on EVERY download entry right before spawning
    // (covers fixer_tier custom URLs, resolve_model_mirror_url outputs, catalog bundles, and direct URLs).
    for (file_name, url) in &downloads {
        if !is_allowed_model_pull_url(url) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "URL_BLOCKED: only verified https://huggingface.co/ or https://modelscope.cn/ GGUF URLs are permitted."
                })),
            )
                .into_response();
        }
        if !is_valid_hf_file(file_name) || !file_name.to_ascii_lowercase().ends_with(".gguf") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "INVALID_FILE_NAME: single basename ending in .gguf required."
                })),
            )
                .into_response();
        }
    }

    let expected_blake3_opt = payload
        .get("expected_blake3")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let models_dir = resolve_primary_models_dir(&st);
    let _ = std::fs::create_dir_all(&models_dir);
    let mut started_ids = Vec::new();
    for (dl_idx, (file_name, url)) in downloads.into_iter().enumerate() {
        let dest = models_dir.join(&file_name);
        let dest_str = dest.display().to_string();
        // Per-destination single-flight deduplication (`P1-07` fix): if an active job is already
        // downloading/verifying this exact file, return its `job_id` instead of racing on `.gguf.part`!
        if let Some(existing_active_id) = st.pull_jobs.lock().ok().and_then(|jobs| {
            jobs.values()
                .find(|j| {
                    j.dest_path == dest_str
                        && matches!(j.status.as_str(), "queued" | "downloading" | "verifying")
                })
                .map(|j| j.job_id.clone())
        }) {
            started_ids.push(existing_active_id);
            continue;
        }
        let job_id = format!("pull_{}", &uuid::Uuid::new_v4().to_string()[..8]);
        let expected_digest = if dl_idx == 0 {
            expected_blake3_opt.clone()
        } else {
            None
        };
        let init = ModelPullJobState {
            job_id: job_id.clone(),
            file_name: file_name.clone(),
            url: url.clone(),
            dest_path: dest_str,
            status: "queued".to_string(),
            bytes_downloaded: 0,
            total_bytes: None,
            progress_pct: 0.0,
            speed_mb_s: 0.0,
            blake3_hex: None,
            checksum_status: "pending".to_string(),
            error: None,
            started_at_utc: utc_now(),
            updated_at_utc: utc_now(),
        };
        if let Ok(mut jobs) = st.pull_jobs.lock() {
            // Bound pull_jobs history to <= 64 entries during multi-hour runs
            if jobs.len() >= 64 {
                let done_keys: Vec<String> = jobs
                    .iter()
                    .filter(|(_, j)| matches!(j.status.as_str(), "completed" | "failed"))
                    .map(|(k, _)| k.clone())
                    .collect();
                for k in done_keys.into_iter().take(16) {
                    jobs.remove(&k);
                }
            }
            jobs.insert(job_id.clone(), init);
        }
        started_ids.push(job_id.clone());

        let jobs_arc = st.pull_jobs.clone();
        let client = pull_client.clone();
        let ws_notify = st.ws_notify.clone();
        tokio::spawn(async move {
            let t0 = Instant::now();
            let part_path = dest.with_extension("gguf.part");
            let existing = std::fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
            let mut req = client.get(&url);
            if existing > 0 {
                req = req.header("Range", format!("bytes={existing}-"));
            }
            if let Ok(mut jobs) = jobs_arc.lock() {
                if let Some(j) = jobs.get_mut(&job_id) {
                    j.status = "downloading".to_string();
                    j.bytes_downloaded = existing;
                    j.updated_at_utc = utc_now();
                }
            }
            let res: Result<(String, String), String> = async {
                let resp = tokio::time::timeout(Duration::from_secs(60), req.send())
                    .await
                    .map_err(|_| "HTTP download connect/headers timed out after 60s".to_string())?
                    .map_err(|e| format!("HTTP download failed: {e}"))?;
                let mut downloaded = existing;
                // Handle HTTP 416 (`RANGE_NOT_SATISFIABLE`) cleanly when `.gguf.part` was already 100% downloaded
                // before an earlier daemon crash/restart (`P1-07` fix): proceed straight to BLAKE3 verification!
                if existing > 0 && resp.status() == StatusCode::RANGE_NOT_SATISFIABLE {
                    if let Ok(mut jobs) = jobs_arc.lock() {
                        if let Some(j) = jobs.get_mut(&job_id) {
                            j.total_bytes = Some(existing);
                        }
                    }
                } else {
                    if !resp.status().is_success() && resp.status() != StatusCode::PARTIAL_CONTENT {
                        return Err(format!("HTTP {}", resp.status()));
                    }
                    let resume_offset = if existing > 0 && resp.status() == StatusCode::PARTIAL_CONTENT {
                        existing
                    } else {
                        0
                    };
                    let content_len = resp.content_length().map(|l| l + resume_offset);
                    if let Ok(mut jobs) = jobs_arc.lock() {
                        if let Some(j) = jobs.get_mut(&job_id) {
                            j.total_bytes = content_len;
                        }
                    }
                    let mut file = tokio::fs::OpenOptions::new()
                        .create(true)
                        .append(resume_offset > 0)
                        .write(true)
                        .truncate(resume_offset == 0)
                        .open(&part_path)
                        .await
                        .map_err(|e| format!("File open failed: {e}"))?;
                    let mut stream = resp.bytes_stream();
                    downloaded = resume_offset;
                    let mut last_update = Instant::now();
                    while let Some(chunk_res) =
                        tokio::time::timeout(Duration::from_secs(60), stream.next())
                            .await
                            .map_err(|_| "HTTP download stalled (no data received for 60s)".to_string())?
                    {
                        let chunk = chunk_res.map_err(|e| format!("Stream read error: {e}"))?;
                        tokio::io::AsyncWriteExt::write_all(&mut file, &chunk)
                            .await
                            .map_err(|e| format!("Disk write error: {e}"))?;
                        downloaded = downloaded.saturating_add(chunk.len() as u64);
                        if last_update.elapsed() >= Duration::from_millis(500) {
                            last_update = Instant::now();
                            let secs = t0.elapsed().as_secs_f64().max(0.05);
                            let delta_bytes = downloaded.saturating_sub(resume_offset);
                            let mb_s = ((delta_bytes as f64) / (1024.0 * 1024.0)) / secs;
                            let pct = content_len
                                .filter(|&tot| tot > 0)
                                .map(|tot| ((downloaded as f64 / tot as f64) * 1000.0).round() / 10.0)
                                .unwrap_or(0.0);
                            if let Ok(mut jobs) = jobs_arc.lock() {
                                if let Some(j) = jobs.get_mut(&job_id) {
                                    j.bytes_downloaded = downloaded;
                                    j.progress_pct = pct;
                                    j.speed_mb_s = (mb_s * 10.0).round() / 10.0;
                                    j.updated_at_utc = utc_now();
                                }
                            }
                            let _ = ws_notify.send(());
                        }
                    }
                    tokio::io::AsyncWriteExt::flush(&mut file)
                        .await
                        .map_err(|e| format!("Flush error: {e}"))?;
                    drop(file);
                }
                if let Ok(mut jobs) = jobs_arc.lock() {
                    if let Some(j) = jobs.get_mut(&job_id) {
                        j.status = "verifying".to_string();
                        j.bytes_downloaded = downloaded;
                        j.progress_pct = 99.5;
                        j.updated_at_utc = utc_now();
                    }
                }
                let p_clone = part_path.clone();
                let digest = tokio::task::spawn_blocking(move || compute_file_blake3(&p_clone))
                    .await
                    .map_err(|e| format!("BLAKE3 join error: {e}"))??;
                let checksum_status = if let Some(ref exp) = expected_digest {
                    if !digest.blake3_hex.eq_ignore_ascii_case(exp) {
                        let _ = tokio::fs::remove_file(&part_path).await;
                        return Err(format!(
                            "BLAKE3 mismatch: expected {exp}, got {}. Deleted staged file.",
                            digest.blake3_hex
                        ));
                    }
                    "verified".to_string()
                } else {
                    "computed_no_expected_digest".to_string()
                };
                tokio::fs::rename(&part_path, &dest)
                    .await
                    .map_err(|e| format!("Rename completed model failed: {e}"))?;
                invalidate_local_gguf_scan_cache();
                Ok((digest.blake3_hex, checksum_status))
            }
            .await;

            if let Ok(mut jobs) = jobs_arc.lock() {
                if let Some(j) = jobs.get_mut(&job_id) {
                    match res {
                        Ok((hex, cstatus)) => {
                            j.status = "completed".to_string();
                            j.progress_pct = 100.0;
                            j.blake3_hex = Some(hex);
                            j.checksum_status = cstatus;
                            j.updated_at_utc = utc_now();
                        }
                        Err(e) => {
                            j.status = "failed".to_string();
                            j.checksum_status = "failed".to_string();
                            j.error = Some(e);
                            j.updated_at_utc = utc_now();
                        }
                    }
                }
            }
            let _ = ws_notify.send(());
        });
    }

    (
        StatusCode::ACCEPTED,
        Json(json!({
            "ok": true,
            "started_job_ids": started_ids,
            "models_dir": models_dir.display().to_string(),
            "message": "Background resumable Hugging Face pull started; monitor GET /v1/rustmesh/models/pulls.",
        })),
    )
        .into_response()
}

