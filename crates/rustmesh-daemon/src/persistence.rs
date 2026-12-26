//! Atomic Engine State Persistence, Worker Lifecycle Helpers, Prometheus Scraper Parser,
//! and Workstation Discovery Manifest Writers.

use crate::*;
use serde::Serialize;
use std::collections::VecDeque;

/// Metadata-only live workload record (never stores prompts, completions, file paths, or secrets).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ActiveWorkloadEntry {
    pub(crate) request_id: String,
    pub(crate) client_tag: String,
    pub(crate) priority: String,
    pub(crate) model: String,
    pub(crate) routed_node: String,
    pub(crate) streaming: bool,
    pub(crate) started_epoch_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct CompletedWorkloadEntry {
    pub(crate) request_id: String,
    pub(crate) client_tag: String,
    pub(crate) priority: String,
    pub(crate) model: String,
    pub(crate) routed_node: String,
    pub(crate) streaming: bool,
    pub(crate) completed_at_utc: String,
    pub(crate) latency_ms: u64,
    pub(crate) completion_tokens: u64,
    pub(crate) tok_per_s: f64,
    pub(crate) status: String,
}

/// Bounded in-memory tracker for active in-flight inference jobs and the last 12 completions.
/// Zero hard-coded project names: displays only runtime caller tags (or generic `"client"`).
#[derive(Debug, Default)]
pub(crate) struct LiveWorkloadTracker {
    pub(crate) in_flight: BTreeMap<String, ActiveWorkloadEntry>,
    pub(crate) recent: VecDeque<CompletedWorkloadEntry>,
    pub(crate) last_node_activity_epoch_s: BTreeMap<String, u64>,
}

impl LiveWorkloadTracker {
    pub(crate) fn start(
        &mut self,
        request_id: &str,
        client_tag: &str,
        priority: &str,
        model: &str,
        routed_node: &str,
        streaming: bool,
    ) {
        let clean_tag: String = client_tag
            .trim()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ' '))
            .take(40)
            .collect();
        self.in_flight.insert(
            request_id.to_string(),
            ActiveWorkloadEntry {
                request_id: request_id.to_string(),
                client_tag: if clean_tag.is_empty() {
                    "client".to_string()
                } else {
                    clean_tag
                },
                priority: priority.to_string(),
                model: model.chars().take(80).collect(),
                routed_node: routed_node.to_string(),
                streaming,
                started_epoch_ms: now_epoch_ms(),
            },
        );
        if !routed_node.is_empty() {
            self.last_node_activity_epoch_s
                .insert(routed_node.to_string(), current_epoch_s());
        }
    }

    pub(crate) fn update_route(&mut self, request_id: &str, routed_node: &str, model: &str) {
        if let Some(e) = self.in_flight.get_mut(request_id) {
            e.routed_node = routed_node.to_string();
            e.model = model.chars().take(80).collect();
        }
        if !routed_node.is_empty() {
            self.last_node_activity_epoch_s
                .insert(routed_node.to_string(), current_epoch_s());
        }
    }

    pub(crate) fn finish(
        &mut self,
        request_id: &str,
        latency_ms: u64,
        completion_tokens: u64,
        status: &str,
    ) {
        if let Some(active) = self.in_flight.remove(request_id) {
            if !active.routed_node.is_empty() {
                self.last_node_activity_epoch_s
                    .insert(active.routed_node.clone(), current_epoch_s());
            }
            let secs = (latency_ms as f64 / 1_000.0).max(0.01);
            let tps = if completion_tokens > 0 {
                ((completion_tokens as f64 / secs) * 10.0).round() / 10.0
            } else {
                0.0
            };
            self.recent.push_front(CompletedWorkloadEntry {
                request_id: active.request_id,
                client_tag: active.client_tag,
                priority: active.priority,
                model: active.model,
                routed_node: active.routed_node,
                streaming: active.streaming,
                completed_at_utc: utc_now(),
                latency_ms,
                completion_tokens,
                tok_per_s: tps,
                status: status.to_string(),
            });
            while self.recent.len() > 12 {
                self.recent.pop_back();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn active_count_for_node(&self, node_id: &str) -> u64 {
        self.in_flight
            .values()
            .filter(|e| e.routed_node == node_id)
            .count() as u64
    }

    pub(crate) fn active_counts_by_node(&self) -> std::collections::BTreeMap<String, u64> {
        let mut counts = std::collections::BTreeMap::new();
        for e in self.in_flight.values() {
            *counts.entry(e.routed_node.clone()).or_insert(0) += 1;
        }
        counts
    }

    /// Returns seconds since the last started, routed, or completed request on `node_id`.
    pub(crate) fn last_activity_age_secs(&self, node_id: &str) -> Option<u64> {
        let last = *self.last_node_activity_epoch_s.get(node_id)?;
        Some(current_epoch_s().saturating_sub(last))
    }

    pub(crate) fn snapshot(&self) -> Value {
        let now_ms = now_epoch_ms();
        let active_jobs: Vec<Value> = self
            .in_flight
            .values()
            .map(|e| {
                json!({
                    "request_id": e.request_id,
                    "client_tag": e.client_tag,
                    "priority": e.priority,
                    "model": e.model,
                    "routed_node": e.routed_node,
                    "streaming": e.streaming,
                    "elapsed_ms": now_ms.saturating_sub(e.started_epoch_ms),
                })
            })
            .collect();
        json!({
            "active_count": active_jobs.len(),
            "active_jobs": active_jobs,
            "recent_jobs": self.recent,
        })
    }
}

pub(crate) fn current_epoch_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) fn save_engine_state_snapshot(engine: &Arc<Mutex<RustMeshFrontierEngine>>, path: &PathBuf) {
    let snap = {
        let eng = engine.lock().unwrap_or_else(|p| p.into_inner());
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "saved_at_utc": utc_now(),
            "completed_requests": eng.completed_requests,
            "cumulative_generated_tokens": eng.cumulative_generated_tokens,
            "peer_failovers_total": eng.peer_failovers_total,
            "total_orchestrations": eng.peer_orchestrator.total_orchestrations,
            "total_llumnix_migrations_advised": eng.peer_orchestrator.total_llumnix_migrations_advised,
            "peer_virtual_queues": eng.peer_orchestrator.peer_queues.values().collect::<Vec<_>>(),
        })
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(txt) = serde_json::to_string_pretty(&snap) {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = path.with_extension(format!("json.{}.{}.tmp", std::process::id(), nanos));
        if std::fs::write(&tmp_path, txt).is_ok() {
            let _ = std::fs::rename(&tmp_path, path);
        }
    }
}

pub(crate) fn restore_engine_state_snapshot(engine: &Arc<Mutex<RustMeshFrontierEngine>>, path: &PathBuf) {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return;
    };
    let mut eng = engine.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(n) = val.get("completed_requests").and_then(Value::as_u64) {
        eng.completed_requests = eng.completed_requests.max(n);
    }
    if let Some(n) = val.get("cumulative_generated_tokens").and_then(Value::as_u64) {
        eng.cumulative_generated_tokens = eng.cumulative_generated_tokens.max(n);
    }
    if let Some(n) = val.get("peer_failovers_total").and_then(Value::as_u64) {
        eng.peer_failovers_total = eng.peer_failovers_total.max(n);
    }
    if let Some(arr) = val.get("peer_virtual_queues") {
        if let Ok(queues) = serde_json::from_value::<Vec<rustmesh_core::PeerLyapunovVirtualQueues>>(arr.clone()) {
            let tot_o = val.get("total_orchestrations").and_then(Value::as_u64).unwrap_or(0);
            let tot_m = val.get("total_llumnix_migrations_advised").and_then(Value::as_u64).unwrap_or(0);
            eng.peer_orchestrator.restore_peer_queues(queues, tot_o, tot_m);
        }
    }
}

pub(crate) async fn workers_status_handler(State(st): State<DaemonState>) -> Json<Value> {
    let (has_leases, retired, active_slots) = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let _ = eng.lease_arbiter.prune_expired_leases();
        let has_leases = !eng.lease_arbiter.active_leases().is_empty();
        let retired = eng
            .worker_supervisor
            .retire_expired_idle_workers(current_epoch_s(), has_leases);
        let active_slots = eng.worker_supervisor.active_slots();
        (has_leases, retired, active_slots)
    };
    let sup_status = Arc::clone(&st.supervisor);
    let (retired_os, managed_os) = tokio::task::spawn_blocking(move || {
        let mut sup = sup_status.lock().unwrap_or_else(|p| p.into_inner());
        let retired_os = sup.retire_idle_workers(has_leases);
        let managed_os = sup.list_workers();
        (retired_os, managed_os)
    })
    .await
    .unwrap_or_default();
    Json(json!({
        "ok": true,
        "idle_retired_worker_ids": retired,
        "retired_os_worker_ids": retired_os,
        "active_workers": active_slots,
        "managed_os_workers": managed_os,
    }))
}

pub(crate) async fn workers_ensure_handler(
    State(st): State<DaemonState>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let worker_id = payload
        .get("worker_id")
        .and_then(Value::as_str)
        .unwrap_or("rustmesh-managed-slot");
    let backend = ManagedInferenceBackend::from_str_lossy(
        payload
            .get("backend")
            .and_then(Value::as_str)
            .unwrap_or("mistral_rs_native"),
    );
    let tel = st.telemetry_rx.borrow().clone();
    let default_gpu = if tel.gpu_device_name.trim().is_empty() {
        "local-gpu".to_string()
    } else {
        tel.gpu_device_name.clone()
    };
    let default_model = tel
        .warm_residents
        .first()
        .or_else(|| tel.on_disk_models.first())
        .cloned()
        .unwrap_or_else(|| "rustmesh-default-model".to_string());
    let gpu = payload
        .get("gpu_model")
        .and_then(Value::as_str)
        .unwrap_or(&default_gpu);
    let model_id = payload
        .get("model_id")
        .and_then(Value::as_str)
        .unwrap_or(&default_model);
    let ctx = payload
        .get("context_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(16_384) as u32;
    let vram_mib = payload
        .get("allocated_vram_mib")
        .and_then(Value::as_u64)
        .unwrap_or(6_200);
    let cotenant = payload
        .get("is_external_cotenant")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
    let slot = eng.worker_supervisor.ensure_worker_slot(
        worker_id,
        backend,
        gpu,
        model_id,
        ctx,
        vram_mib,
        cotenant,
        current_epoch_s(),
    );
    Json(json!({
        "ok": true,
        "slot": slot,
        "total_active_workers": eng.worker_supervisor.active_slots().len(),
    }))
}

pub(crate) async fn workers_retire_idle_handler(State(st): State<DaemonState>) -> Json<Value> {
    let (has_leases, retired, remaining) = {
        let mut eng = st.engine.lock().unwrap_or_else(|p| p.into_inner());
        let _ = eng.lease_arbiter.prune_expired_leases();
        let has_leases = !eng.lease_arbiter.active_leases().is_empty();
        let retired = eng
            .worker_supervisor
            .retire_expired_idle_workers(current_epoch_s(), has_leases);
        let remaining = eng.worker_supervisor.active_slots().len();
        (has_leases, retired, remaining)
    };
    let sup_retire = Arc::clone(&st.supervisor);
    let (retired_os, remaining_os) = tokio::task::spawn_blocking(move || {
        let mut sup = sup_retire.lock().unwrap_or_else(|p| p.into_inner());
        let retired_os = sup.retire_idle_workers(has_leases);
        let remaining_os = sup.list_workers().len();
        (retired_os, remaining_os)
    })
    .await
    .unwrap_or_default();
    let _ = st.ws_notify.send(());
    Json(json!({
        "ok": true,
        "retired_worker_ids": retired,
        "retired_os_worker_ids": retired_os,
        "remaining_workers": remaining,
        "remaining_os_workers": remaining_os,
    }))
}

pub(crate) fn write_workstation_discovery_manifests(
    bind_addr: SocketAddr,
    mesh_quic_addr: SocketAddr,
    hub_node_id: &str,
) {
    let runtime_dir = runtime_dir_path();
    if std::fs::create_dir_all(&runtime_dir).is_ok() {
        let base_url = format!("http://{bind_addr}");
        let manifest = json!({
            "contract": "rustmesh.workstation_endpoint_manifest.v3",
            "version": env!("CARGO_PKG_VERSION"),
            "pid": std::process::id(),
            "base_url": base_url,
            "console_url": format!("http://{bind_addr}/"),
            "openai_v1_base_url": format!("http://{bind_addr}/v1"),
            "anthropic_messages_url": format!("http://{bind_addr}/v1/messages"),
            "embeddings_url": format!("http://{bind_addr}/v1/embeddings"),
            "health_url": format!("http://{bind_addr}/health"),
            "livez_url": format!("http://{bind_addr}/livez"),
            "readyz_url": format!("http://{bind_addr}/readyz"),
            "scheduler_url": format!("http://{bind_addr}/v1/rustmesh/scheduler"),
            "circuits_url": format!("http://{bind_addr}/v1/rustmesh/circuits"),
            "moe_plan_url": format!("http://{bind_addr}/v1/rustmesh/moe-plan"),
            "mesh_ticket_url": format!("http://{bind_addr}/v1/rustmesh/mesh/ticket"),
            "mesh_peers_url": format!("http://{bind_addr}/v1/rustmesh/mesh/peers"),
            "mesh_pipeline_url": format!("http://{bind_addr}/v1/rustmesh/mesh/pipeline"),
            "orchestrate_url": format!("http://{bind_addr}/v1/rustmesh/orchestrate"),
            "orchestrator_state_url": format!("http://{bind_addr}/v1/rustmesh/orchestrator/state"),
            "orchestrator_feedback_url": format!("http://{bind_addr}/v1/rustmesh/orchestrator/feedback"),
            "endpoints_url": format!("http://{bind_addr}/v1/rustmesh/endpoints"),
            "roadmap_url": format!("http://{bind_addr}/v1/rustmesh/roadmap"),
            "hardware_profiles_url": format!("http://{bind_addr}/v1/rustmesh/hardware-profiles"),
            "mesh_quic_addr": mesh_quic_addr.to_string(),
            "hub_node_id": hub_node_id,
            "prometheus_metrics_url": format!("http://{bind_addr}/metrics"),
            "auto_cascade_model_id": "rustmesh-auto",
            "universal_client_standard_doc": "docs/RUSTMESH_UNIVERSAL_CLIENT_STANDARD.md",
            "recommended_headers": {
                "project": "x-rustmesh-project",
                "priority": "x-rustmesh-priority",
                "slo_ms": "x-rustmesh-slo-ms",
                "privacy": "x-rustmesh-privacy",
                "request_id": "x-request-id"
            },
            "started_at_utc": utc_now(),
        });
        let manifest_json = serde_json::to_string_pretty(&manifest).unwrap_or_default();
        let client_env = json!({
            "OPENAI_BASE_URL": format!("http://{bind_addr}/v1"),
            "RUSTMESH_ENDPOINT": format!("http://{bind_addr}"),
            "RUSTMESH_OPENAI_BASE_URL": format!("http://{bind_addr}/v1"),
            "RUSTMESH_DEFAULT_MODEL": "rustmesh-auto",
            "X_RUSTMESH_PROJECT_HEADER": "x-rustmesh-project",
            "X_RUSTMESH_PRIORITY_HEADER": "x-rustmesh-priority",
            "X_RUSTMESH_SLO_MS_HEADER": "x-rustmesh-slo-ms",
            "X_RUSTMESH_PRIVACY_HEADER": "x-rustmesh-privacy",
        });
        let env_json = serde_json::to_string_pretty(&client_env).unwrap_or_default();
        let client_contract = json!({
            "contract": "rustmesh.universal_client_contract.v1",
            "version": env!("CARGO_PKG_VERSION"),
            "mandatory_gateway": {
                "base_url": format!("http://{bind_addr}"),
                "openai_base_url": format!("http://{bind_addr}/v1"),
                "anthropic_messages_url": format!("http://{bind_addr}/v1/messages"),
                "embeddings_url": format!("http://{bind_addr}/v1/embeddings"),
                "default_model_id": "rustmesh-auto",
                "health_url": format!("http://{bind_addr}/health"),
                "readyz_url": format!("http://{bind_addr}/readyz"),
                "compute_state_url": format!("http://{bind_addr}/v1/rustmesh/compute-state"),
                "orchestrate_url": format!("http://{bind_addr}/v1/rustmesh/orchestrate"),
                "orchestrator_state_url": format!("http://{bind_addr}/v1/rustmesh/orchestrator/state"),
                "orchestrator_feedback_url": format!("http://{bind_addr}/v1/rustmesh/orchestrator/feedback"),
                "endpoints_url": format!("http://{bind_addr}/v1/rustmesh/endpoints"),
                "roadmap_url": format!("http://{bind_addr}/v1/rustmesh/roadmap"),
                "workers_spawn_url": format!("http://{bind_addr}/v1/rustmesh/workers/spawn"),
                "workers_list_url": format!("http://{bind_addr}/v1/rustmesh/workers"),
                "models_fleet_url": format!("http://{bind_addr}/v1/rustmesh/models/fleet"),
                "models_sync_url": format!("http://{bind_addr}/v1/rustmesh/models/sync")
            },
            "mandatory_headers": {
                "x-rustmesh-project": "Short project slug (e.g. realtime-app, ide-agent, batch-worker)",
                "x-rustmesh-priority": "tier0_realtime | tier1_foreground_project | tier2_background_batch",
                "x-rustmesh-slo-ms": "Target end-to-end latency SLO in ms (250..120000; default derived from project tier)",
                "x-rustmesh-privacy": "Set to 'local-only' for sensitive data (fail-closed; never leaks to cloud)",
                "x-request-id": "Optional caller correlation ID (auto-generated if omitted)"
            },
            "priority_tiers": [
                {"tier": "tier0_realtime", "default_slo_ms": 2000, "use_for": "Interactive voice/UI/coding loops"},
                {"tier": "tier1_foreground_project", "default_slo_ms": 8000, "use_for": "Active interactive runs, foreground analysis, IDE agents"},
                {"tier": "tier2_background_batch", "default_slo_ms": 30000, "use_for": "Bulk indexing, nightly evals, offline synthetic batch sweeps"}
            ],
            "forbidden_anti_patterns": [
                "NEVER bypass RustMesh by calling local backend ports directly when pooling across peers.",
                "NEVER hardcode LAN peer IPs (e.g. 169.254.x.x or 192.168.x.x) in client projects: all peer compute is transparently routed over encrypted QUIC TLS 1.3 tunnels via 127.0.0.1:11435.",
                "NEVER evict or stop external co-tenant models; use /v1/rustmesh/workers/spawn with keep_warm:true for pooled remote RPC models.",
                "NEVER run raw unauthenticated rpc-server on LAN interfaces."
            ],
            "peer_reviewed_orchestration_stack": [
                "Lyapunov Drift-Plus-Penalty (Neely / BLIS llm-d EDPP 2025-2026)",
                "Preble (ICLR 2025) Distributed Prefix-Cache Routing",
                "Helix (ASPLOS 2025) Heterogeneous Max-Flow Throughput Estimation",
                "Llumnix (OSDI 2024) Live KV/Request Migration & Defragmentation Advice",
                "OSDI '24 VTC + FastServe Skip-Join MLFQ + SoCC '24 EDF + NSDI '11 DRF + AIMD",
                "Parallax Two-Phase Dynamic Pipeline + prima.cpp PRP + Zero-VRAM ngram-mod/k4v"
            ],
            "standard_documentation_path": "docs/RUSTMESH_UNIVERSAL_CLIENT_STANDARD.md",
            "updated_at_utc": utc_now()
        });
        let contract_json = serde_json::to_string_pretty(&client_contract).unwrap_or_default();
        let mut dirs = vec![runtime_dir];
        if let Ok(exe) = std::env::current_exe() {
            if let Some(root) = exe.parent().and_then(|p| p.parent()) {
                let sibling_rt = root.join("runtime");
                if sibling_rt.is_dir() && !dirs.iter().any(|d| d == &sibling_rt) {
                    dirs.push(sibling_rt);
                }
            }
        }
        for dir in dirs {
            let _ = std::fs::write(dir.join("rustmesh_endpoint.json"), &manifest_json);
            let _ = std::fs::write(dir.join("workstation_client_env.json"), &env_json);
            let _ = std::fs::write(dir.join("RUSTMESH_CLIENT_CONTRACT.json"), &contract_json);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_workload_tracker_tracks_active_and_caps_recent_history() {
        let mut tracker = LiveWorkloadTracker::default();
        tracker.start("req-1", "client-a", "tier0_realtime", "model-x", "hub", true);
        assert_eq!(tracker.active_count_for_node("hub"), 1);

        tracker.update_route("req-1", "peer-1", "model-y");
        assert_eq!(tracker.active_count_for_node("hub"), 0);
        assert_eq!(tracker.active_count_for_node("peer-1"), 1);

        tracker.finish("req-1", 200, 120, "OK");
        assert_eq!(tracker.active_count_for_node("peer-1"), 0);
        assert!(
            tracker
                .last_activity_age_secs("peer-1")
                .is_some_and(|age| age <= 5),
            "recently active peer must preserve recent activity timestamp for thermal flush deferral"
        );
        assert!(tracker.last_activity_age_secs("unknown-peer").is_none());

        for idx in 2..=16 {
            let id = format!("req-{idx}");
            tracker.start(&id, "client-b", "tier1_foreground_project", "model-z", "hub", false);
            tracker.finish(&id, 320, 32, "OK");
        }
        let snap = tracker.snapshot();
        assert_eq!(snap["active_count"].as_u64(), Some(0));
        let recent = snap["recent_jobs"].as_array().expect("recent_jobs array");
        assert_eq!(recent.len(), 12);
        assert_eq!(recent[0]["request_id"].as_str(), Some("req-16"));
        assert!(recent[0].get("prompt").is_none());
        assert!(recent[0].get("messages").is_none());
    }
}
