//! Workstation NVML/PCIe telemetry cache, Bifrost deterministic response cache, and DaemonState.

use crate::*;

#[derive(Debug, Clone)]
pub(crate) struct CachedWorkstationTelemetry {
    pub(crate) gpu_device_name: String,
    pub(crate) total_vram_mib: u64,
    pub(crate) used_vram_mib: u64,
    pub(crate) free_vram_mib: u64,
    pub(crate) gpu_util_pct: u64,
    pub(crate) gpu_temp_c: u32,
    pub(crate) gpu_power_w: u32,
    pub(crate) telemetry_source: String,
    pub(crate) thermal_throttling: bool,
    pub(crate) power_capped: bool,
    pub(crate) external_vram_mib: u64,
    pub(crate) wddm_spill_risk: bool,
    pub(crate) external_heavy_load: bool,
    pub(crate) wddm_watermark_mib: u64,
    pub(crate) wddm_safe_allocatable_mib: u64,
    pub(crate) wddm_guard_reason: String,
    pub(crate) win32_job_object_active: bool,
    pub(crate) live_pcie_gen: u32,
    pub(crate) live_pcie_width: u32,
    pub(crate) local_gpus: Vec<rustmesh_hw::GpuDeviceTelemetry>,
    pub(crate) sampled_at_epoch_ms: u64,
    pub(crate) warm_residents: Vec<String>,
    pub(crate) on_disk_models: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_fallback_gpu_card(
    name: &str,
    total_vram_mib: u64,
    used_vram_mib: u64,
    free_vram_mib: u64,
    wddm_safe_mib: u64,
    temperature_c: u32,
    power_draw_w: u32,
    utilization_gpu_pct: u32,
    pcie_gen: u32,
    pcie_width: u32,
    thermal_throttling: bool,
) -> rustmesh_hw::GpuDeviceTelemetry {
    let class = rustmesh_hw::classify_accelerator(name, total_vram_mib, std::env::consts::OS);
    let (vendor, arch) = match class {
        rustmesh_hw::AcceleratorClass::NvidiaBlackwellSm120 => ("nvidia", "blackwell_sm120"),
        rustmesh_hw::AcceleratorClass::NvidiaAdaSm89 => ("nvidia", "ada_sm89"),
        rustmesh_hw::AcceleratorClass::NvidiaAmpereDesktopSm86
        | rustmesh_hw::AcceleratorClass::NvidiaAmpereMobile8Gb
        | rustmesh_hw::AcceleratorClass::NvidiaCmpCompute => ("nvidia", "ampere_sm86"),
        rustmesh_hw::AcceleratorClass::NvidiaPascalOrTuring => ("nvidia", "pascal_turing"),
        rustmesh_hw::AcceleratorClass::AmdCdna4Gfx950 => ("amd", "cdna4_gfx950"),
        rustmesh_hw::AcceleratorClass::AmdCdna3Gfx942 => ("amd", "cdna3_gfx942"),
        rustmesh_hw::AcceleratorClass::AmdStrixHaloUmaGfx1151 => ("amd", "strix_halo_gfx1151"),
        rustmesh_hw::AcceleratorClass::AmdStrixPointUmaGfx1150 => ("amd", "strix_point_gfx1150"),
        rustmesh_hw::AcceleratorClass::AmdRdna4Gfx12 => ("amd", "rdna4_gfx12"),
        rustmesh_hw::AcceleratorClass::AmdRdna3Gfx11 => ("amd", "rdna3_gfx11"),
        rustmesh_hw::AcceleratorClass::AmdRdna2Gfx1030 => ("amd", "rdna2_gfx1030"),
        rustmesh_hw::AcceleratorClass::AmdLegacyRocmOrVulkan => ("amd", "rocm_vulkan"),
        rustmesh_hw::AcceleratorClass::IntelArcXe => ("intel", "arc_xe"),
        rustmesh_hw::AcceleratorClass::AppleSiliconUma => ("apple", "apple_silicon_uma"),
        rustmesh_hw::AcceleratorClass::GenericCpuOrVulkan => ("generic", "generic"),
    };
    let util_mem = used_vram_mib
        .saturating_mul(100)
        .checked_div(total_vram_mib)
        .unwrap_or(0)
        .min(100) as u32;
    rustmesh_hw::GpuDeviceTelemetry {
        index: 0,
        name: name.to_string(),
        vendor: vendor.to_string(),
        architecture: arch.to_string(),
        total_vram_mib,
        used_vram_mib,
        free_vram_mib,
        wddm_safe_mib,
        temperature_c,
        power_draw_w,
        power_limit_w: 0,
        utilization_gpu_pct,
        utilization_mem_pct: util_mem,
        pcie_gen,
        pcie_width,
        driver_version: String::new(),
        thermal_throttling,
    }
}

impl Default for CachedWorkstationTelemetry {
    fn default() -> Self {
        Self {
            gpu_device_name: "Probing GPU...".to_string(),
            total_vram_mib: 0,
            used_vram_mib: 0,
            free_vram_mib: 0,
            gpu_util_pct: 0,
            gpu_temp_c: 0,
            gpu_power_w: 0,
            telemetry_source: "unprobed".to_string(),
            thermal_throttling: false,
            power_capped: false,
            external_vram_mib: 0,
            wddm_spill_risk: false,
            external_heavy_load: false,
            wddm_watermark_mib: 0,
            wddm_safe_allocatable_mib: 0,
            wddm_guard_reason: "UNPROBED".to_string(),
            win32_job_object_active: is_kill_on_close_job_supported(),
            live_pcie_gen: 0,
            live_pcie_width: 0,
            local_gpus: Vec::new(),
            sampled_at_epoch_ms: now_epoch_ms(),
            warm_residents: Vec::new(),
            on_disk_models: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CachedCompletionEntry {
    pub(crate) body: Value,
    pub(crate) routed_node: String,
    pub(crate) inserted_at: Instant,
    pub(crate) last_used: Instant,
}

/// Ultra-fast `<1 ms` bounded deterministic prompt response cache (Bifrost pattern):
/// serves repeated `temperature <= 0.01` non-streaming completions straight from memory
/// with zero GPU cost, bounded to 128 entries and 300s TTL.
#[derive(Debug, Default)]
pub(crate) struct DeterministicResponseCache {
    pub(crate) entries: BTreeMap<String, CachedCompletionEntry>,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
}

impl DeterministicResponseCache {
    #[cfg(test)]
    pub(crate) fn compute_key(model: &str, payload: &Value) -> String {
        Self::compute_key_scoped("", None, "", false, model, payload)
    }

    pub(crate) fn compute_key_scoped(
        project_id: &str,
        explicit_worker_id: Option<&str>,
        caller_scope_key: &str,
        local_only: bool,
        model: &str,
        payload: &Value,
    ) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"rustmesh-resp-cache-v2\0");
        let mut feed = |tag: &str, val: &str| {
            hasher.update(tag.as_bytes());
            hasher.update(b"=");
            hasher.update((val.len() as u64).to_le_bytes().as_slice());
            hasher.update(val.as_bytes());
            hasher.update(b"\0");
        };
        feed("project", project_id);
        feed("worker", explicit_worker_id.unwrap_or(""));
        feed("caller", caller_scope_key);
        feed("local_only", if local_only { "1" } else { "0" });
        feed("model", model);
        for field in [
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
            "logit_bias",
            "logprobs",
            "top_logprobs",
            "n",
            "seed",
            "response_format",
            "stop",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "reasoning_effort",
            "thinking",
            "chat_template_kwargs",
        ] {
            let v_str = payload.get(field).map(Value::to_string).unwrap_or_default();
            feed(field, &v_str);
        }
        hasher.finalize().to_hex().to_string()
    }

    pub(crate) fn get(&mut self, key: &str) -> Option<(Value, String)> {
        let now = Instant::now();
        self.entries
            .retain(|_, v| now.duration_since(v.inserted_at) <= Duration::from_secs(300));
        if let Some(entry) = self.entries.get_mut(key) {
            entry.last_used = now;
            self.hits = self.hits.saturating_add(1);
            Some((entry.body.clone(), entry.routed_node.clone()))
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    pub(crate) fn insert(&mut self, key: String, body: Value, routed_node: String) {
        let now = Instant::now();
        if self.entries.len() >= 128 {
            if let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest_key);
            }
        }
        self.entries.insert(
            key,
            CachedCompletionEntry {
                body,
                routed_node,
                inserted_at: now,
                last_used: now,
            },
        );
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct HubPciePowerSnapshot {
    pub(crate) pcie_gen_cur: u32,
    pub(crate) pcie_gen_max: u32,
    pub(crate) pcie_width_cur: u32,
    pub(crate) pcie_width_max: u32,
    pub(crate) power_limit_w: u32,
    pub(crate) power_max_w: u32,
}

impl HubPciePowerSnapshot {
    pub(crate) fn probe_once() -> Self {
        if cfg!(target_os = "macos") {
            return Self::default();
        }
        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,power.max_limit",
            "--format=csv,noheader,nounits",
        ]);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                if let Ok(txt) = String::from_utf8(out.stdout) {
                    if let Some(line) = txt.lines().next() {
                        let p: Vec<&str> = line.split(',').map(str::trim).collect();
                        return Self {
                            pcie_gen_cur: p.first().and_then(|s| s.parse().ok()).unwrap_or(0),
                            pcie_gen_max: p.get(1).and_then(|s| s.parse().ok()).unwrap_or(0),
                            pcie_width_cur: p.get(2).and_then(|s| s.parse().ok()).unwrap_or(0),
                            pcie_width_max: p.get(3).and_then(|s| s.parse().ok()).unwrap_or(0),
                            power_limit_w: p.get(4).and_then(|s| s.parse::<f64>().ok()).map(|w| w.round() as u32).unwrap_or(0),
                            power_max_w: p.get(5).and_then(|s| s.parse::<f64>().ok()).map(|w| w.round() as u32).unwrap_or(0),
                        };
                    }
                }
            }
        }
        Self::default()
    }

    /// Static BIOS/motherboard lane bifurcation (e.g. Intel Z690/Z790 or AMD X670E sharing 8 CPU
    /// PCIe lanes with a Gen5 M.2 NVMe SSD). Exposed only as a dismissible hardware advisory tip,
    /// NEVER as a runtime PCIe degradation fault!
    pub(crate) fn is_static_bifurcated(&self) -> bool {
        self.pcie_width_max > 0 && self.pcie_width_cur > 0 && self.pcie_width_cur < self.pcie_width_max
    }

    /// True ONLY when PCIe lanes genuinely degraded at runtime below the boot-negotiated width
    /// (`live_width < boot_width`, e.g. thermal/signal/riser drop under stress) OR a desktop
    /// `>= x16` GPU is choked down to `<= x4` lanes (faulty riser, unseated card, or bottom chipset slot).
    pub(crate) fn pcie_severely_degraded(&self, live_width: u32) -> bool {
        let runtime_drop =
            live_width > 0 && self.pcie_width_cur > 0 && live_width < self.pcie_width_cur;
        let eff_width = if live_width > 0 {
            live_width
        } else {
            self.pcie_width_cur
        };
        let severe_choke = self.pcie_width_max >= 16 && eff_width > 0 && eff_width <= 4;
        runtime_drop || severe_choke
    }

    pub(crate) fn pcie_label_live(&self, live_gen: u32, live_width: u32) -> String {
        if self.pcie_width_max > 0 {
            let g = if live_gen > 0 { live_gen } else { self.pcie_gen_cur };
            let w = if live_width > 0 { live_width } else { self.pcie_width_cur };
            if g > 0 && g < self.pcie_gen_max {
                format!(
                    "Gen{} x{} (idle P8 Gen{}, max Gen{} x{})",
                    self.pcie_gen_max, w, g, self.pcie_gen_max, self.pcie_width_max
                )
            } else {
                format!(
                    "Gen{} x{} (max Gen{} x{})",
                    g.max(self.pcie_gen_max), w, self.pcie_gen_max, self.pcie_width_max
                )
            }
        } else {
            "n/a".to_string()
        }
    }

    pub(crate) fn power_label(&self) -> String {
        if self.power_max_w > 0 {
            format!("{}W / {}W max", self.power_limit_w, self.power_max_w)
        } else {
            "n/a".to_string()
        }
    }
}

#[derive(Clone)]
pub(crate) struct DaemonState {
    pub(crate) engine: Arc<Mutex<RustMeshFrontierEngine>>,
    pub(crate) patrol: Arc<Mutex<SystemOwnerPatrolEngine>>,
    pub(crate) supervisor: Arc<Mutex<RealProcessSupervisor>>,
    pub(crate) mesh_hub: Arc<MeshQuicHub>,
    pub(crate) telemetry_rx: watch::Receiver<CachedWorkstationTelemetry>,
    pub(crate) ws_notify: tokio::sync::broadcast::Sender<()>,
    pub(crate) hub_pcie_power: Arc<HubPciePowerSnapshot>,
    pub(crate) queue_waiters: Arc<DispatchWaiters>,
    pub(crate) response_cache: Arc<Mutex<DeterministicResponseCache>>,
    pub(crate) sticky_kv_slots: Arc<Mutex<StickyKvSlotTable>>,
    pub(crate) yield_state: Arc<Mutex<LocalGpuYieldState>>,
    pub(crate) workloads: Arc<Mutex<persistence::LiveWorkloadTracker>>,
    pub(crate) pull_jobs: Arc<Mutex<BTreeMap<String, v2_features::ModelPullJobState>>>,
    pub(crate) model_sync: Arc<Mutex<v2_features::ClusterModelSyncState>>,
    pub(crate) last_benchmark: Arc<Mutex<Option<Value>>>,
    pub(crate) oob_store: Arc<Mutex<oob_recovery::OobRecoveryStore>>,
    pub(crate) oob_config_path: PathBuf,
    pub(crate) patrol_run_lock: Arc<tokio::sync::Mutex<()>>,
    pub(crate) persist_lock: Arc<tokio::sync::Mutex<()>>,
    pub(crate) runtime_telemetry: Arc<runtime_telemetry::RuntimeTelemetry>,
    pub(crate) engine_bootstrap: Arc<Mutex<EngineBootstrapStatus>>,
    pub(crate) security: Arc<rbac_and_audit::EnterpriseSecurityManager>,
    pub(crate) alert_webhook: Arc<trace_and_webhooks::AlertWebhookSink>,
    pub(crate) http_client: reqwest::Client,
    pub(crate) configured_http_bind: String,
    pub(crate) upstream_openai_base: String,
    pub(crate) api_key: Option<String>,
    pub(crate) started_at: Instant,
}

pub(crate) fn build_live_parallax_candidates(
    st: &DaemonState,
    tel: &CachedWorkstationTelemetry,
) -> Vec<ParallaxNodeRuntimeState> {
    let yield_on = st.yield_state.lock().map(|y| y.enabled).unwrap_or(false);
    let mut candidates: Vec<ParallaxNodeRuntimeState> = Vec::new();
    if !yield_on {
        let local_node = local_workstation_mesh_node(&st.mesh_hub.identity.node_id, tel);
        let local_active = st
            .engine
            .lock()
            .map(|e| e.ordered_chaos.active_in_flight as u32)
            .unwrap_or(0);
        candidates.push(ParallaxNodeRuntimeState {
            node: local_node,
            gpu_temp_c: tel.gpu_temp_c,
            active_requests: local_active,
            rpc_healthy: true,
            fp16_tensor_unlocked: false,
        });
    }
    for peer in st.mesh_hub.registry.list_peers() {
        candidates.push(ParallaxNodeRuntimeState {
            node: peer.node,
            gpu_temp_c: peer.gpu_temp_c,
            active_requests: peer.active_requests,
            rpc_healthy: peer.last_tunnel_error.is_none(),
            fp16_tensor_unlocked: false,
        });
    }
    candidates
}

pub(crate) fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

type DispatchWaiters = Mutex<BTreeMap<u64, tokio::sync::oneshot::Sender<OrderedChaosDispatchDecision>>>;

/// Wakes as many highest-priority queued turns as current AIMD concurrency capacity allows.
pub(crate) fn dispatch_waiting_turns(engine: &Mutex<RustMeshFrontierEngine>, queue_waiters: &DispatchWaiters) {
    loop {
        let maybe_woke = {
            let mut eng = engine.lock().unwrap_or_else(|p| p.into_inner());
            let mut waiters = queue_waiters.lock().unwrap_or_else(|p| p.into_inner());
            match eng.ordered_chaos.pop_next_admissible(now_epoch_ms()) {
                Some(decision) => {
                    let tx = waiters.remove(&decision.ticket_id);
                    Some((decision, tx))
                }
                None => None,
            }
        };
        let Some((decision, tx_opt)) = maybe_woke else {
            break;
        };
        let undelivered = match tx_opt {
            Some(tx) => tx.send(decision).err(),
            None => Some(decision),
        };
        if let Some(decision) = undelivered {
            let mut eng = engine.lock().unwrap_or_else(|p| p.into_inner());
            eng.ordered_chaos.abandon_dispatch(decision.ticket_id);
        }
    }
}

/// Own the ticket through cancellation, even after delivery but before polling.
/// Releasing by ID is idempotent if cancellation races a failed send.
pub(crate) struct PendingDispatch<'a> {
    pub(crate) engine: &'a Mutex<RustMeshFrontierEngine>,
    pub(crate) waiters: &'a DispatchWaiters,
    pub(crate) ticket_id: u64,
    pub(crate) receiver: tokio::sync::oneshot::Receiver<OrderedChaosDispatchDecision>,
    pub(crate) claimed: bool,
}

impl Drop for PendingDispatch<'_> {
    fn drop(&mut self) {
        if self.claimed { return; }
        self.receiver.close();
        {
            let mut eng = self.engine.lock().unwrap_or_else(|p| p.into_inner());
            self.waiters.lock().unwrap_or_else(|p| p.into_inner()).remove(&self.ticket_id);
            if !eng.ordered_chaos.cancel_queued_ticket(self.ticket_id) {
                eng.ordered_chaos.abandon_dispatch(self.ticket_id);
            }
        }
        dispatch_waiting_turns(self.engine, self.waiters);
    }
}

#[test]
fn cancellation_releases_only_the_unclaimed_ticket() {
    let engine = Mutex::new(RustMeshFrontierEngine::new());
    let waiters = DispatchWaiters::default();
    let enqueue = |tier, limit, deadline| {
        let mut e = engine.lock().unwrap();
        let ticket = e.ordered_chaos.enqueue_turn(
            "rustmesh-studio", tier, 32, limit, 128, deadline, now_epoch_ms(),
        ).unwrap();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        waiters.lock().unwrap().insert(ticket.ticket_id, sender);
        PendingDispatch { engine: &engine, waiters: &waiters, ticket_id: ticket.ticket_id, receiver, claimed: false }
    };
    // Streamed request estimates from the 122B full and one-token runs.
    let foreground = enqueue(ProjectPriorityTier::Tier1ForegroundProject, 384, 320_000);
    dispatch_waiting_turns(&engine, &waiters);
    let queued = enqueue(ProjectPriorityTier::Tier2BackgroundBatch, 32, 65_000);
    drop(queued);
    let delivered = enqueue(ProjectPriorityTier::Tier2BackgroundBatch, 32, 65_000);
    dispatch_waiting_turns(&engine, &waiters);
    let id = delivered.ticket_id;
    assert_eq!(engine.lock().unwrap().ordered_chaos.active_in_flight, 2);
    drop(delivered);
    {
        let mut e = engine.lock().unwrap();
        let q = &mut e.ordered_chaos;
        q.abandon_dispatch(id);
        let l = &q.ledgers["rustmesh-studio"];
        assert!(q.queue.is_empty() && waiters.lock().unwrap().is_empty());
        assert_eq!(q.active_in_flight, 1);
        assert_eq!(l.active_tier_slots, [0, 1, 0]);
        assert_eq!((l.active_vram_mib, l.active_kv_tokens), (128, 32 + 384));
        assert_eq!(l.virtual_tokens_by_tier[2], 0.0);
        assert_eq!(l.total_completed, 0);
    }
    let mut failed = enqueue(ProjectPriorityTier::Tier2BackgroundBatch, 32, 65_000);
    failed.receiver.close();
    dispatch_waiting_turns(&engine, &waiters);
    assert_eq!(engine.lock().unwrap().ordered_chaos.active_in_flight, 1);
    drop(failed);
    drop(foreground);
    let e = engine.lock().unwrap();
    let l = &e.ordered_chaos.ledgers["rustmesh-studio"];
    assert_eq!(e.ordered_chaos.active_in_flight, 0);
    assert_eq!((l.active_slots, l.active_vram_mib, l.active_kv_tokens), (0, 0, 0));
    assert_eq!(l.virtual_tokens_consumed, 0.0);
}

/// Owns admission from receipt of a decision until the response body ends.
pub(crate) struct OrderedChaosSlotGuard {
    pub(crate) state: DaemonState,
    pub(crate) ticket_id: u64,
    pub(crate) slo_budget_ms: u64,
    pub(crate) started_at: Instant,
    pub(crate) completed: bool,
}

impl OrderedChaosSlotGuard {
    pub(crate) fn finish(mut self, completion_tokens: u64, succeeded: bool) {
        self.completed = true;
        self.record(completion_tokens, succeeded);
    }

    fn record(&self, completion_tokens: u64, succeeded: bool) {
        let elapsed_ms = self.started_at.elapsed().as_secs_f64() * 1_000.0;
        let slo_met = succeeded && (elapsed_ms as u64) <= self.slo_budget_ms;
        let (temp, vram) = {
            let tel = self.state.telemetry_rx.borrow();
            (tel.gpu_temp_c, (tel.total_vram_mib > 0).then_some(tel.free_vram_mib))
        };
        {
            let mut eng = self.state.engine.lock().unwrap_or_else(|p| p.into_inner());
            eng.ordered_chaos.complete_dispatch(
                self.ticket_id, completion_tokens, elapsed_ms, slo_met, temp, vram,
            );
        }
        dispatch_waiting_turns(&self.state.engine, &self.state.queue_waiters);
    }
}

impl Drop for OrderedChaosSlotGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.record(0, false);
        }
    }
}

/// Probes live GPU name, VRAM (total, used, free MiB), utilisation %, temperature (C), power (W),
/// and telemetry source across NVIDIA (`nvidia-smi`, multi-GPU aware), AMD ROCm (`rocm-smi`/`amd-smi`),
/// Intel Arc (`xpu-smi`/Linux DRM/Windows CIM, multi-GPU aware), and macOS Apple Silicon (`sysctl`)
/// without ever fabricating NVIDIA labels on non-NVIDIA hosts.
pub(crate) fn probe_live_gpu_telemetry() -> (String, u64, u64, u64, u64, u32, u32, &'static str) {
    #[cfg(target_os = "macos")]
    {
        if let Some(g) = rustmesh_hw::sample_all_local_gpus(0, 85).into_iter().next() {
            return (
                g.name,
                g.total_vram_mib,
                g.used_vram_mib,
                g.free_vram_mib,
                g.utilization_gpu_pct as u64,
                g.temperature_c,
                g.power_draw_w,
                "apple_metal_uma",
            );
        }
    }
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    if let Ok(out) = cmd.output() {
        if out.status.success() {
            if let Ok(txt) = String::from_utf8(out.stdout) {
                let rows: Vec<Vec<&str>> = txt
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(|l| l.split(',').map(str::trim).collect::<Vec<&str>>())
                    .filter(|p| p.len() >= 5 && !p[0].is_empty())
                    .collect();
                if !rows.is_empty() {
                    let count = rows.len();
                    let first = rows[0][0].to_string();
                    let name = if count == 1 {
                        first
                    } else if rows.iter().all(|r| r[0] == first) {
                        format!("{count}x {first}")
                    } else {
                        format!("{count}x NVIDIA ({first} + mixed)")
                    };
                    let mut total = 0u64;
                    let mut used = 0u64;
                    let mut free = 0u64;
                    let mut util_sum = 0u64;
                    let mut max_temp = 0u32;
                    let mut total_power = 0u32;
                    for p in &rows {
                        let rt = p[1].parse::<u64>().unwrap_or(0);
                        let ru = p[2].parse::<u64>().unwrap_or(0);
                        let rf = p[3].parse::<u64>().unwrap_or(rt.saturating_sub(ru));
                        total = total.saturating_add(rt);
                        used = used.saturating_add(ru);
                        free = free.saturating_add(rf);
                        util_sum = util_sum.saturating_add(p[4].parse::<u64>().unwrap_or(0));
                        max_temp = max_temp.max(p.get(5).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0));
                        total_power = total_power.saturating_add(
                            p.get(6).and_then(|s| s.parse::<f64>().ok()).map(|w| w.round() as u32).unwrap_or(0),
                        );
                    }
                    return (
                        name,
                        total,
                        used,
                        free,
                        util_sum / count as u64,
                        max_temp,
                        total_power,
                        "nvidia_smi_live",
                    );
                }
            }
        }
    }
    if let Some(amd) = rustmesh_hw::probe_amd_gpu(rustmesh_hw::detect_host_total_ram_mib()) {
        return (
            amd.device_name,
            amd.total_vram_mib,
            amd.used_vram_mib,
            amd.free_vram_mib,
            amd.gpu_util_pct as u64,
            amd.gpu_temp_c,
            amd.gpu_power_w,
            "amd_rocm_smi",
        );
    }
    if let Some(intel) = rustmesh_hw::probe_all_intel_gpus() {
        return (
            intel.display_label,
            intel.aggregate_total_vram_mib,
            intel.aggregate_total_vram_mib.saturating_sub(intel.aggregate_free_vram_mib),
            intel.aggregate_free_vram_mib,
            intel.avg_util_pct as u64,
            intel.max_temp_c,
            intel.total_power_w,
            "intel_arc_probe",
        );
    }
    let (name, _) = rustmesh_hw::detect_best_local_accelerator();
    (name, 0, 0, 0, 0, 0, 0, "os_native_unmeasured")
}

/// Discovers truly VRAM-resident models (`state == "loaded"`) vs on-disk catalog models.
pub(crate) async fn discover_upstream_model_inventory(
    client: &reqwest::Client,
    base_url: &str,
) -> (Vec<String>, Vec<String>) {
    let root = base_url.trim_end_matches('/').trim_end_matches("/v1");
    let v0_url = format!("{root}/api/v0/models");
    if let Ok(resp) = client.get(&v0_url).timeout(Duration::from_secs(2)).send().await {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<Value>().await {
                if let Some(arr) = val.get("data").and_then(Value::as_array) {
                    let mut loaded = Vec::new();
                    let mut on_disk = Vec::new();
                    for m in arr {
                        let id = match m.get("id").and_then(Value::as_str) {
                            Some(s) if !s.to_ascii_lowercase().contains("embed") => s.to_string(),
                            _ => continue,
                        };
                        let is_loaded = m.get("state").and_then(Value::as_str) == Some("loaded");
                        if is_loaded {
                            loaded.push(id);
                        } else {
                            on_disk.push(id);
                        }
                    }
                    return (loaded, on_disk);
                }
            }
        }
    }

    let url = format!("{}/models", base_url.trim_end_matches('/'));
    if let Ok(resp) = client.get(&url).timeout(Duration::from_secs(2)).send().await {
        if let Ok(val) = resp.json::<Value>().await {
            if let Some(arr) = val.get("data").and_then(Value::as_array) {
                let all: Vec<String> = arr
                    .iter()
                    .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
                    .filter(|id| !id.to_ascii_lowercase().contains("embed"))
                    .collect();
                return (all, Vec::new());
            }
        }
    }
    (Vec::new(), Vec::new())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_apple_uma_workstation_telemetry(
    local_gpus: Vec<rustmesh_hw::GpuDeviceTelemetry>,
    own_local_vram_mib: u64,
    cap_pct: u8,
    sampled_at_epoch_ms: u64,
    warm_residents: Vec<String>,
    on_disk_models: Vec<String>,
) -> Option<CachedWorkstationTelemetry> {
    let g0 = local_gpus.first()?;
    let ext = g0.used_vram_mib.saturating_sub(own_local_vram_mib);
    let pct_watermark = (g0.total_vram_mib.saturating_mul(cap_pct.clamp(50, 95) as u64)) / 100;
    let derived_watermark = g0.used_vram_mib.saturating_add(g0.wddm_safe_mib);
    let watermark_mib = derived_watermark
        .max(pct_watermark)
        .min(g0.total_vram_mib);
    let spill_risk = g0.total_vram_mib > 0
        && (g0.wddm_safe_mib == 0 || g0.used_vram_mib >= watermark_mib);
    let heavy_load = ext >= 4_096 && g0.utilization_gpu_pct >= 65;
    Some(CachedWorkstationTelemetry {
        gpu_device_name: g0.name.clone(),
        total_vram_mib: g0.total_vram_mib,
        used_vram_mib: g0.used_vram_mib,
        free_vram_mib: g0.free_vram_mib,
        gpu_util_pct: g0.utilization_gpu_pct as u64,
        gpu_temp_c: g0.temperature_c,
        gpu_power_w: g0.power_draw_w,
        telemetry_source: "apple_metal_uma".to_string(),
        thermal_throttling: g0.thermal_throttling,
        power_capped: false,
        external_vram_mib: ext,
        wddm_spill_risk: spill_risk,
        external_heavy_load: heavy_load,
        wddm_watermark_mib: watermark_mib,
        wddm_safe_allocatable_mib: g0.wddm_safe_mib,
        wddm_guard_reason: "APPLE_METAL_UMA_WIRED_GUARD".to_string(),
        win32_job_object_active: is_kill_on_close_job_supported(),
        live_pcie_gen: g0.pcie_gen,
        live_pcie_width: g0.pcie_width,
        sampled_at_epoch_ms,
        warm_residents,
        on_disk_models,
        local_gpus,
    })
}

pub(crate) async fn sample_workstation_telemetry_with_cap(
    own_local_vram_mib: u64,
    shield_pct: u8,
) -> CachedWorkstationTelemetry {
    // Include driver and task latency in the advertised sample age.
    let sampled_at_epoch_ms = now_epoch_ms();
    let (warm_residents, on_disk_models) = (Vec::new(), Vec::new());
    let cap_pct = shield_pct.clamp(50, 95);
    // Single-probe NVML fast path on Windows/Linux: avoid firing a duplicate concurrent
    // `sample_all_local_gpus` NVML call every 1,000 ms when direct NVML already yields per-card rows.
    let nvml_opt = if cfg!(target_os = "macos") {
        None
    } else {
        tokio::time::timeout(
            Duration::from_millis(750),
            tokio::task::spawn_blocking(move || sample_direct_nvml(own_local_vram_mib)),
        )
        .await
        .ok()
        .and_then(|r| r.ok())
        .flatten()
    };
    let mut local_gpus = if let Some(ref nv) = nvml_opt {
        if !nv.devices.is_empty() {
            let mut devs = nv.devices.clone();
            rustmesh_hw::apply_polite_cap_to_devices(&mut devs, cap_pct);
            devs
        } else {
            tokio::time::timeout(
                Duration::from_millis(1_200),
                tokio::task::spawn_blocking(move || {
                    rustmesh_hw::sample_all_local_gpus(own_local_vram_mib, cap_pct)
                }),
            )
            .await
            .ok()
            .and_then(|r| r.ok())
            .unwrap_or_default()
        }
    } else {
        tokio::time::timeout(
            Duration::from_millis(1_200),
            tokio::task::spawn_blocking(move || {
                rustmesh_hw::sample_all_local_gpus(own_local_vram_mib, cap_pct)
            }),
        )
        .await
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or_default()
    };

    if cfg!(target_os = "macos")
        || local_gpus
            .first()
            .is_some_and(|g| g.vendor.eq_ignore_ascii_case("apple"))
    {
        if local_gpus.is_empty() {
            let total_mib = rustmesh_hw::detect_host_total_ram_mib();
            let free_ram_mib = rustmesh_hw::detect_host_free_ram_mib();
            let used_mib = total_mib.saturating_sub(free_ram_mib);
            let max_wired_mib = (total_mib.saturating_mul(cap_pct as u64)) / 100;
            let free_uma_mib = free_ram_mib.min(max_wired_mib);
            let safe_uma_mib = max_wired_mib.saturating_sub(used_mib).min(free_uma_mib);
            local_gpus.push(rustmesh_hw::GpuDeviceTelemetry {
                index: 0,
                name: "Apple Silicon Metal GPU".to_string(),
                vendor: "apple".to_string(),
                architecture: "apple_silicon_uma".to_string(),
                total_vram_mib: total_mib,
                used_vram_mib: used_mib,
                free_vram_mib: free_uma_mib,
                wddm_safe_mib: safe_uma_mib,
                temperature_c: 0,
                power_draw_w: 0,
                power_limit_w: 0,
                utilization_gpu_pct: 0,
                utilization_mem_pct: used_mib
                    .saturating_mul(100)
                    .checked_div(total_mib)
                    .unwrap_or(0) as u32,
                pcie_gen: 0,
                pcie_width: 0,
                driver_version: String::new(),
                thermal_throttling: false,
            });
        }
        if let Some(apple_tel) = build_apple_uma_workstation_telemetry(
            local_gpus.clone(),
            own_local_vram_mib,
            cap_pct,
            sampled_at_epoch_ms,
            warm_residents.clone(),
            on_disk_models.clone(),
        ) {
            return apple_tel;
        }
    }

    if let Some(nv) = nvml_opt {
        let g = if cfg!(target_os = "windows") {
            rustmesh_hw::assess_wddm_vram_guard_for_device(
                &nv.device_name,
                nv.total_vram_mib,
                nv.used_vram_mib,
                nv.free_vram_mib,
                nv.gpu_util_pct,
                nv.gpu_power_w,
                own_local_vram_mib,
            )
        } else {
            let ext = nv.used_vram_mib.saturating_sub(own_local_vram_mib);
            rustmesh_hw::WddmGuardAssessment {
                physical_watermark_mib: nv.total_vram_mib.saturating_sub(512),
                external_vram_mib: ext,
                wddm_spill_risk: false,
                external_heavy_load: ext >= 4_096 && nv.gpu_util_pct >= 65,
                safe_allocatable_mib: nv.free_vram_mib.saturating_sub(512),
                reason: "NATIVE_UNIX_VRAM_GUARD",
            }
        };
        if local_gpus.is_empty() && nv.total_vram_mib > 0 {
            local_gpus.push(synthesize_fallback_gpu_card(
                &nv.device_name,
                nv.total_vram_mib,
                nv.used_vram_mib,
                nv.free_vram_mib,
                g.safe_allocatable_mib,
                nv.gpu_temp_c,
                nv.gpu_power_w,
                nv.gpu_util_pct,
                nv.live_pcie_gen,
                nv.live_pcie_width,
                nv.thermal_throttling,
            ));
        }
        return CachedWorkstationTelemetry {
            gpu_device_name: nv.device_name,
            total_vram_mib: nv.total_vram_mib,
            used_vram_mib: nv.used_vram_mib,
            free_vram_mib: nv.free_vram_mib,
            gpu_util_pct: nv.gpu_util_pct as u64,
            gpu_temp_c: nv.gpu_temp_c,
            gpu_power_w: nv.gpu_power_w,
            telemetry_source: "nvml_direct".to_string(),
            thermal_throttling: nv.thermal_throttling,
            power_capped: nv.power_capped,
            external_vram_mib: g.external_vram_mib,
            wddm_spill_risk: g.wddm_spill_risk,
            external_heavy_load: g.external_heavy_load,
            wddm_watermark_mib: g.physical_watermark_mib,
            wddm_safe_allocatable_mib: g.safe_allocatable_mib,
            wddm_guard_reason: g.reason.to_string(),
            win32_job_object_active: is_kill_on_close_job_supported(),
            live_pcie_gen: nv.live_pcie_gen,
            live_pcie_width: nv.live_pcie_width,
            local_gpus,
            sampled_at_epoch_ms,
            warm_residents,
            on_disk_models,
        };
    }

    let (name, total, used, free, util, temp, power, source) = tokio::time::timeout(
        Duration::from_secs(2),
        tokio::task::spawn_blocking(probe_live_gpu_telemetry),
    )
    .await
    .ok()
    .and_then(|r| r.ok())
    .unwrap_or_else(|| {
        ("CPU-only".to_string(), 0, 0, 0, 0, 0, 0, "os_native_timeout_fallback")
    });
    let g = if cfg!(target_os = "windows") {
        rustmesh_hw::assess_wddm_vram_guard_for_device(
            &name,
            total,
            used,
            free,
            util as u32,
            power,
            own_local_vram_mib,
        )
    } else {
        let ext = used.saturating_sub(own_local_vram_mib);
        let tune = rustmesh_hw::synthesize_accelerator_tuning(&name, total, std::env::consts::OS);
        let (watermark, safe_alloc, reason) = if tune.supports_unified_memory_zero_copy {
            // Apple Silicon Metal & Linux AMD Strix Halo/Point share unified system RAM:
            // enforce the 75% wired-UMA safety cap so worker spawns never starve the OS kernel.
            let cap_mib = (total.saturating_mul(tune.max_safe_vram_pct as u64)) / 100;
            let rem_under_cap = cap_mib.saturating_sub(used);
            (
                cap_mib,
                free.min(rem_under_cap).saturating_sub(512),
                "UNIFIED_MEMORY_75PCT_WIRED_GUARD",
            )
        } else {
            (
                total.saturating_sub(512),
                free.saturating_sub(512),
                "NATIVE_UNIX_VRAM_GUARD",
            )
        };
        rustmesh_hw::WddmGuardAssessment {
            physical_watermark_mib: watermark,
            external_vram_mib: ext,
            wddm_spill_risk: tune.supports_unified_memory_zero_copy && used >= watermark,
            external_heavy_load: ext >= 4_096 && util >= 65,
            safe_allocatable_mib: safe_alloc,
            reason,
        }
    };
    if local_gpus.is_empty() && total > 0 {
        local_gpus.push(synthesize_fallback_gpu_card(
            &name,
            total,
            used,
            free,
            g.safe_allocatable_mib,
            temp,
            power,
            util as u32,
            0,
            0,
            false,
        ));
    }
    CachedWorkstationTelemetry {
        gpu_device_name: name,
        total_vram_mib: total,
        used_vram_mib: used,
        free_vram_mib: free,
        gpu_util_pct: util,
        gpu_temp_c: temp,
        gpu_power_w: power,
        telemetry_source: source.to_string(),
        thermal_throttling: false,
        power_capped: false,
        external_vram_mib: g.external_vram_mib,
        wddm_spill_risk: g.wddm_spill_risk,
        external_heavy_load: g.external_heavy_load,
        wddm_watermark_mib: g.physical_watermark_mib,
        wddm_safe_allocatable_mib: g.safe_allocatable_mib,
        wddm_guard_reason: g.reason.to_string(),
        win32_job_object_active: is_kill_on_close_job_supported(),
        live_pcie_gen: 0,
        live_pcie_width: 0,
        local_gpus,
        sampled_at_epoch_ms,
        warm_residents,
        on_disk_models,
    }
}

