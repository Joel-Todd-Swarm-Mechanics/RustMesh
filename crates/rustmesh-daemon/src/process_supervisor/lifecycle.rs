//! OS child spawning, external worker attach, routing, idle reaping, and process-group teardown.

use super::*;

pub(crate) fn is_chonk_cpp_binary_path(program: &str) -> bool {
    program.to_ascii_lowercase().contains("chonk")
}

pub(crate) fn chonk_cpp_interop_env_vars(
    enable_prefetch: bool,
) -> [(&'static str, &'static str); 6] {
    [
        ("LLAMA_MOE_CACHE_FILL_CTAS", "4"),
        ("LLAMA_MOE_CACHE_BORROW", "1"),
        ("LLAMA_CHONK_GRAPH_CACHE", "1"),
        ("LLAMA_DRAFT_GPU_ARGMAX", "1"),
        ("LLAMA_TARGET_GREEDY_ARGMAX", "1"),
        (
            "LLAMA_CHONK_MOE_PREFETCH",
            if enable_prefetch { "1" } else { "0" },
        ),
    ]
}

/// Keep the endpoint reserved across network I/O without holding the mutex.
pub(crate) struct RpcRestartGuard {
    supervisor: std::sync::Arc<std::sync::Mutex<RealProcessSupervisor>>,
    endpoints: Vec<String>,
}

impl Drop for RpcRestartGuard {
    fn drop(&mut self) {
        let mut sup = self.supervisor.lock().unwrap_or_else(|p| p.into_inner());
        for endpoint in &self.endpoints {
            sup.rpc_restarts.remove(endpoint);
        }
    }
}

pub(crate) type RpcProbeGuard = RpcRestartGuard;

fn cpu_load(req: &SpawnWorkerRequest) -> bool {
    RealEngineKind::from_str_lossy(&req.engine) == RealEngineKind::NativeRust
        || (RealEngineKind::from_str_lossy(&req.engine) == RealEngineKind::LlamaServer
            && req.n_gpu_layers == Some(0)
            && req
                .device
                .as_deref()
                .is_some_and(|d| d.trim().eq_ignore_ascii_case("none"))
            && req.rpc_peers.is_empty())
}

fn reserves_host_memory(req: &SpawnWorkerRequest) -> bool {
    cpu_load(req)
        || req.split_workload.as_ref().is_some_and(|work| {
            work.max_host_layer_bytes > 0 && req.n_gpu_layers.is_some_and(|count| count < 999)
        })
}

impl RealProcessSupervisor {
    pub(crate) fn reserve_rpc_restart(
        supervisor: &std::sync::Arc<std::sync::Mutex<Self>>,
        endpoint: &str,
    ) -> Result<RpcRestartGuard, String> {
        Self::reserve_rpc_probe(supervisor, &[endpoint.to_owned()])
    }

    /// Device enumeration consumes the same single-client RPC server as a
    /// worker. Reserve all selected endpoints atomically, leaving others free.
    pub(crate) fn reserve_rpc_probe(
        supervisor: &std::sync::Arc<std::sync::Mutex<Self>>,
        endpoints: &[String],
    ) -> Result<RpcProbeGuard, String> {
        let mut sup = supervisor.lock().unwrap_or_else(|p| p.into_inner());
        sup.reap_exited();
        let mut occupied = sup.occupied_rpc_endpoints();
        let endpoints: Vec<_> = endpoints
            .iter()
            .map(|p| p.trim().to_ascii_lowercase())
            .collect();
        // An empty reservation key is the wildcard for a restart whose older
        // listener identities cannot be established from the current registry.
        if endpoints.is_empty()
            || occupied.contains("")
            || endpoints
                .iter()
                .any(|endpoint| endpoint.is_empty() || !occupied.insert(endpoint.clone()))
        {
            return Err(
                "RPC_PEER_BUSY: a selected RPC endpoint is already owned or unavailable.".into(),
            );
        }
        sup.rpc_restarts.extend(endpoints.iter().cloned());
        Ok(RpcRestartGuard {
            supervisor: supervisor.clone(),
            endpoints,
        })
    }

    /// Select the authenticated session under the same admission lock as the
    /// restart reservation. Empty aliases are valid when the listener is down.
    pub(crate) fn reserve_rpc_restart_target<T>(
        supervisor: &std::sync::Arc<std::sync::Mutex<Self>>,
        target: impl FnOnce() -> Result<(T, Vec<String>), String>,
    ) -> Result<(RpcRestartGuard, T), String> {
        let mut sup = supervisor.lock().unwrap_or_else(|p| p.into_inner());
        sup.reap_exited();
        // A stream may outlive its accepting listener. Current aliases alone
        // cannot disprove ownership of an older listener on the same peer.
        if !sup.occupied_rpc_endpoints().is_empty() {
            return Err("RPC_PEER_BUSY: restart deferred while a worker or maintenance operation owns this tunnel.".into());
        }
        let (target, aliases) = target()?;
        let mut endpoints: Vec<_> = aliases
            .iter()
            .map(|p| p.trim().to_ascii_lowercase())
            .collect();
        endpoints.push(String::new());
        sup.rpc_restarts.extend(endpoints.iter().cloned());
        Ok((
            RpcRestartGuard {
                supervisor: supervisor.clone(),
                endpoints,
            },
            target,
        ))
    }

    /// The mesh exposes one RPC listener per endpoint. A second client may
    /// complete a TCP handshake but sit behind a live worker in its accept queue.
    pub(crate) fn occupied_rpc_endpoints(&self) -> std::collections::BTreeSet<String> {
        self.workers
            .values()
            .map(|w| &w.rpc_peers)
            .chain(self.reserved_spawns.values().map(|s| &s.rpc_peers))
            .flatten()
            .map(|peer| peer.trim().to_ascii_lowercase())
            .chain(self.rpc_restarts.iter().cloned())
            .collect()
    }

    pub(super) fn reserve_spawn_slot(
        &mut self,
        req: &SpawnWorkerRequest,
        live_free_vram_mib: u64,
    ) -> Result<(String, u16, u64), String> {
        let mut normalised = req.clone();
        Self::normalise_native_request(&mut normalised)?;
        let req = &normalised;
        let worker_id = req.worker_id.trim();
        if worker_id.is_empty() {
            return Err("worker_id must not be empty.".to_string());
        }
        self.reap_exited();
        if self.workers.contains_key(worker_id) || self.reserved_spawns.contains_key(worker_id) {
            return Err(format!(
                "Worker '{worker_id}' is already running; stop it first or choose a new worker_id."
            ));
        }

        use rustmesh_core::wan_split_planner::WORKER_VRAM_MARGIN_MIB;
        let est_vram = req.estimated_vram_mib.unwrap_or(0);
        let cpu_only = (RealEngineKind::from_str_lossy(&req.engine) == RealEngineKind::NativeRust
            && !req.native_cuda())
            || req.n_gpu_layers == Some(0)
            || req
                .device
                .as_deref()
                .map(|d| d.trim().eq_ignore_ascii_case("none"))
                .unwrap_or(false);
        if est_vram > 0 && !cpu_only {
            let required_with_margin = est_vram.saturating_add(WORKER_VRAM_MARGIN_MIB);
            if live_free_vram_mib < required_with_margin {
                return Err(format!(
                    "VRAM_SAFETY_BLOCK: requested {est_vram} MiB + {WORKER_VRAM_MARGIN_MIB} MiB co-tenant margin exceeds live free VRAM ({live_free_vram_mib} MiB). Refusing to risk evicting resident co-tenant models."
                ));
            }
        }

        // New listeners can appear during reconnect. Fence RPC admissions by
        // maintenance state, rather than by an obsolete endpoint string alone.
        if !req.rpc_peers.is_empty() && self.rpc_restarts.contains("") {
            return Err("RPC_PEER_BUSY: peer RPC maintenance is still in progress.".into());
        }
        let mut occupied = self.occupied_rpc_endpoints();
        for peer in req
            .rpc_peers
            .iter()
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
        {
            if !occupied.insert(peer.to_ascii_lowercase()) {
                return Err("RPC_PEER_BUSY: another slot already uses this RPC endpoint. Reuse the running worker or replan with other peers.".into());
            }
        }
        // Two unrelated cold starts can see the same free-memory snapshot
        // before either process allocates its weights. Claim the relevant
        // pools under this lock, through child publication and readiness.
        let host_load = reserves_host_memory(req);
        let gpu_load = !cpu_only
            && !req
                .device
                .as_deref()
                .is_some_and(|mask| excludes_hub_gpu(mask, !req.rpc_peers.is_empty()));
        if host_load
            && (self.reserved_spawns.values().any(|s| s.host_load)
                || self.workers.values().any(|w| !w.ready && w.host_load))
        {
            return Err("An existing CPU model is still starting. Wait for readiness before loading another.".into());
        }
        if gpu_load
            && (self.reserved_spawns.values().any(|s| s.gpu_load)
                || self
                    .workers
                    .values()
                    .any(|w| !w.ready && w.uses_local_hub_gpu))
        {
            return Err(
                "HUB_GPU_BUSY: a local GPU worker is still starting. Replan after readiness."
                    .into(),
            );
        }
        let port = self.allocate_loopback_port(req.port)?;
        self.reserved_spawns.insert(
            worker_id.to_string(),
            SpawnReservation {
                host_load,
                gpu_load,
                port,
                rpc_peers: req.rpc_peers.clone(),
            },
        );
        Ok((worker_id.to_string(), port, est_vram))
    }

    fn prepare_and_spawn_worker_child(
        req: &SpawnWorkerRequest,
        worker_id: &str,
        port: u16,
        est_vram: u64,
        live_free_vram_mib: u64,
    ) -> Result<(LiveChildWorker, ManagedWorkerSummary, BuiltLaunchCommand), String> {
        let launch =
            Self::build_launch_command_with_free_vram(req, port, Some(live_free_vram_mib))?;

        if launch.engine == RealEngineKind::NativeRust {
            let context = launch
                .slot_context()
                .ok_or("Native worker context is missing.")?;
            let bytes = rustmesh_core::native::resident_bytes(
                Path::new(&launch.resolved_model),
                context as usize,
            )?;
            let required = bytes.div_ceil(1024 * 1024);
            let budget = rustmesh_core::wan_split_planner::cpu_budget_mib(
                rustmesh_hw::detect_host_free_ram_mib(),
                rustmesh_hw::detect_host_total_ram_mib(),
            );
            if required > budget {
                return Err(format!("HOST_MEMORY_SAFETY_BLOCK: native worker requires {required} MiB but its safe live host budget is {budget} MiB."));
            }
        }

        // Re-read host memory outside the supervisor lock at the point of use.
        if launch.engine != RealEngineKind::NativeRust
            && cpu_load(req)
            && matches!(req.spec_type.as_deref(), None | Some("none"))
            && req.draft_model_path.is_none()
            && req.control_vector_path.is_none()
            && req.mmproj_path.is_none()
        {
            use rustmesh_core::wan_split_planner::{cpu_budget_mib, plan_cpu_placement};
            let memory = plan_cpu_placement(
                Path::new(&launch.resolved_model),
                req.context_tokens.unwrap_or(8_192),
                req.parallel_slots.unwrap_or(4),
                sanitize_llama_kv_type(req.kv_cache_quant.as_deref().unwrap_or("f16")),
            )?;
            if req.split_workload.as_ref().is_some_and(|work| {
                work.cooperative || memory.host_layer_bytes > work.max_host_layer_bytes
            }) {
                return Err(
                    "CPU-only placement conflicts with the split requirement or host layer budget."
                        .into(),
                );
            }
            memory.check_budget(cpu_budget_mib(
                rustmesh_hw::detect_host_free_ram_mib(),
                rustmesh_hw::detect_host_total_ram_mib(),
            ))?;
        }

        // Fail-closed pre-flight TCP RTT check on all requested RPC peers
        if !launch.rpc_peers.is_empty() {
            let probes = probe_rpc_peers(&launch.rpc_peers, 1_500);
            if probes.len() != launch.rpc_peers.len() {
                return Err("RPC_PEER_UNREACHABLE: incomplete RPC peer preflight.".into());
            }
            let dead: Vec<String> = probes
                .iter()
                .filter(|p| !p.reachable)
                .map(|p| {
                    format!(
                        "{} ({})",
                        p.endpoint,
                        p.error.as_deref().unwrap_or("unreachable")
                    )
                })
                .collect();
            if !dead.is_empty() {
                return Err(format!(
                    "RPC_PEER_UNREACHABLE: refusing to spawn --rpc cluster with dead peer(s): {}",
                    dead.join("; ")
                ));
            }
        }

        let safe_id: String = worker_id
            .chars()
            .take(48)
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let logs_dir = crate::runtime_dir_path().join("logs");
        let _ = std::fs::create_dir_all(&logs_dir);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&logs_dir, std::fs::Permissions::from_mode(0o700));
        }
        let base_log_dir = if logs_dir.is_dir() {
            logs_dir
        } else {
            std::env::temp_dir()
        };
        // Reaping a stopped process can overlap a new launch with the same ID and port.
        let launch_id = uuid::Uuid::new_v4().simple();
        let stderr_path = base_log_dir.join(format!(
            "rustmesh_worker_{safe_id}_{port}_{launch_id}.stderr.log"
        ));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let stderr_stdio = options
            .open(&stderr_path)
            .map(Stdio::from)
            .map_err(|e| format!("Could not open a private worker log: {e}"))?;

        let tuning = (launch.engine != RealEngineKind::NativeRust).then(|| {
            let tuning_hw = detect_best_local_accelerator();
            synthesize_accelerator_tuning(&tuning_hw.0, tuning_hw.1, std::env::consts::OS)
        });

        let mut cmd = Command::new(&launch.program);
        // Scrub any inherited host `LLAMA_ARG_*` environment variables so managed workers never
        // crash with cross-model mmproj or tensor mismatches.
        for (k, _) in std::env::vars() {
            if k.to_ascii_uppercase().starts_with("LLAMA_ARG_") || k == "STRATA_QWEN4_ON_MAIN" {
                cmd.env_remove(&k);
            }
        }
        if matches!(
            launch.engine,
            RealEngineKind::LlamaServer | RealEngineKind::LlamaServerRpc
        ) {
            cmd.env_remove("GGML_RPC_SERVERS");
            // Keep RPC device discovery and the actual launch on the identical
            // endpoint list. An inherited engine config can add RPC servers.
            #[cfg(windows)]
            cmd.env_remove("APPDATA").env_remove("PROGRAMDATA");
        }
        if let Some(parent) = Path::new(&launch.program).parent() {
            if parent.is_dir() {
                cmd.current_dir(parent);
            }
        }
        cmd.args(&launch.args)
            .env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr_stdio);
        if launch.engine == RealEngineKind::Magnitude {
            cmd.env("MAGNITUDE_PORT", port.to_string())
                .env("MAGNITUDE_HOST", "127.0.0.1");
        }
        if launch.engine == RealEngineKind::Strata {
            let src = match req
                .strata_source
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("hf" | "huggingface") => "hf",
                Some("modelscope") => "modelscope",
                _ => "auto",
            };
            cmd.env("STRATA_SOURCE", src);
        }
        if launch.engine == RealEngineKind::FreeToken {
            let pin_gb = req.freetoken_pin_budget_gb.unwrap_or_else(|| {
                let total_gb = rustmesh_hw::detect_host_total_ram_mib() as f64 / 1024.0;
                let free_gb = rustmesh_hw::detect_host_free_ram_mib() as f64 / 1024.0;
                let safe_free = (free_gb - 4.0).max(2.0);
                let half_cap = (total_gb * 0.46).max(2.0);
                safe_free.min(half_cap).floor().clamp(2.0, 256.0) as u32
            });
            if cfg!(target_os = "windows") || launch.program.to_ascii_lowercase().contains("wsl") {
                let next_wslenv = match std::env::var("WSLENV") {
                    Ok(existing) if !existing.trim().is_empty() => {
                        let trimmed = existing.trim().trim_end_matches(':');
                        if trimmed
                            .split(':')
                            .any(|part| part.split('/').next() == Some("FREETOKEN_PIN_BUDGET_GB"))
                        {
                            trimmed.to_string()
                        } else {
                            format!("{trimmed}:FREETOKEN_PIN_BUDGET_GB")
                        }
                    }
                    _ => "FREETOKEN_PIN_BUDGET_GB".to_string(),
                };
                cmd.env("FREETOKEN_PIN_BUDGET_GB", pin_gb.to_string())
                    .env("WSLENV", next_wslenv);
            }
        }
        if let Some(tuning) = tuning {
            for (k, v) in &tuning.env_vars {
                cmd.env(k, v);
            }
        }
        // Out-of-process interoperability for MIT `V3sr/chonk.cpp`-built `llama-server` binaries:
        // enables parity-verified CUDA MoE cache overlap, borrowed scratch, GPU argmax, and graph caching
        // while keeping experimental prefetch opt-in (`RUSTMESH_CHONK_PREFETCH=1`) for exact token parity.
        if matches!(
            launch.engine,
            RealEngineKind::LlamaServer | RealEngineKind::LlamaServerRpc
        ) && (is_chonk_cpp_binary_path(&launch.program)
            || std::env::var("RUSTMESH_CHONK_EXTENSIONS").ok().as_deref() == Some("1"))
        {
            for (ck, cv) in chonk_cpp_interop_env_vars(
                std::env::var("RUSTMESH_CHONK_PREFETCH").ok().as_deref() == Some("1"),
            ) {
                cmd.env(ck, cv);
            }
        }
        if let Some(parent) = Path::new(&launch.program).parent() {
            if parent.is_dir() {
                rustmesh_core::apply_engine_shared_lib_env(&mut cmd, parent);
            }
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            // Explicitly pin child inference workers to NORMAL_PRIORITY_CLASS (`0x20`) alongside
            // CREATE_NO_WINDOW (`0x0800_0000`) so they NEVER inherit `rustmesh-daemon`'s
            // ABOVE_NORMAL_PRIORITY_CLASS and preempt Tokio control-plane / QUIC timer threads
            // during multi-threaded model load or prompt-eval bursts.
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;
            cmd.creation_flags(CREATE_NO_WINDOW | NORMAL_PRIORITY_CLASS);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: setpgid and prctl are async-signal-safe POSIX/Linux syscalls invoked
            // immediately before exec() to guarantee zero orphan GPU processes on daemon crash.
            unsafe {
                cmd.pre_exec(|| {
                    extern "C" {
                        fn setpgid(pid: i32, pgid: i32) -> i32;
                    }
                    let _ = setpgid(0, 0);
                    #[cfg(target_os = "linux")]
                    {
                        extern "C" {
                            fn prctl(
                                option: i32,
                                arg2: usize,
                                arg3: usize,
                                arg4: usize,
                                arg5: usize,
                            ) -> i32;
                        }
                        const PR_SET_PDEATHSIG: i32 = 1;
                        const SIGKILL: usize = 9;
                        let _ = prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);
                    }
                    Ok(())
                });
            }
        }

        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                drop(cmd);
                let _ = std::fs::remove_file(&stderr_path);
                return Err(format!(
                    "Failed to spawn {} ({}): {e}",
                    launch.engine.as_str(),
                    launch.program
                ));
            }
        };
        let win32_job_protected = attach_child_to_kill_on_close_job(&child);
        let pid = child.id();
        let now = Instant::now();
        let alias = req
            .served_model_alias
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&req.model)
            .to_string();
        let keep_warm = req.keep_warm.unwrap_or(false) || req.idle_ttl_secs == Some(0);
        let idle_ttl = if keep_warm {
            0
        } else {
            req.idle_ttl_secs.unwrap_or(300).clamp(15, 86_400)
        };

        let worker = LiveChildWorker {
            worker_id: worker_id.to_string(),
            engine: launch.engine,
            child: Some(child),
            pid,
            port: launch.loopback_port,
            base_url: launch.base_url.clone(),
            served_model_alias: alias,
            resolved_model: launch.resolved_model.clone(),
            rpc_peers: launch.rpc_peers.clone(),
            applied_optimisations: launch.applied_optimisations.clone(),
            estimated_vram_mib: est_vram,
            uses_local_hub_gpu: launch.uses_local_hub_gpu(),
            vision_mmproj_loaded: launch.vision_mmproj_loaded(),
            vision_lifecycle_mode: launch.vision_lifecycle_mode(),
            vision_mmproj_vram_mib: launch.vision_mmproj_vram_mib(),
            host_load: reserves_host_memory(req),
            slot_context: launch.slot_context(),
            idle_ttl_secs: idle_ttl,
            keep_warm,
            started_at: now,
            last_activity: now,
            ready: false,
            readiness_window: None,
            requests_served: 0,
            win32_job_protected,
            metrics_updated_at: None,
            last_completion: None,
            completions: CompletionHistory::default(),
            live_prompt_tok_s: None,
            live_decode_tok_s: None,
            live_kv_cache_usage_pct: None,
            live_requests_running: None,
            live_requests_waiting: None,
            live_prefix_cache_hit_pct: None,
            stderr_log_path: Some(stderr_path),
        };
        let summary = worker_summary(&worker, true);
        Ok((worker, summary, launch))
    }

    /// Reserve and publish under the lock. Start the child outside the lock.
    /// The result owns its cancellation guard before crossing the task boundary.
    pub fn spawn_worker_lock_minimized(
        sup_mutex: &std::sync::Arc<std::sync::Mutex<Self>>,
        req: &SpawnWorkerRequest,
        live_free_vram_mib: u64,
    ) -> Result<
        (
            ManagedWorkerSummary,
            BuiltLaunchCommand,
            PendingWorkerReadinessGuard,
        ),
        String,
    > {
        let ((worker_id, port, est_vram), rpc_teardown_wait) = {
            let mut sup = sup_mutex.lock().unwrap_or_else(|p| p.into_inner());
            let slot = sup.reserve_spawn_slot(req, live_free_vram_mib)?;
            // Single-client remote `ggml-rpc-server` peers need a short teardown window after a
            // previous worker stops to observe TCP EOF and release multi-GB CUDA memory; racing
            // them can make `RPC0` refuse connect and silently shift `tensor_split[0]` onto `RPC1`!
            let wait = if !req.rpc_peers.is_empty() {
                sup.last_local_stop_at
                    .and_then(|t| Duration::from_secs(4).checked_sub(t.elapsed()))
            } else {
                None
            };
            (slot, wait)
        };
        if let Some(delay) = rpc_teardown_wait {
            std::thread::sleep(delay);
        }
        let spawn_res = Self::prepare_and_spawn_worker_child(
            req,
            &worker_id,
            port,
            est_vram,
            live_free_vram_mib,
        );
        let mut sup = sup_mutex.lock().unwrap_or_else(|p| p.into_inner());
        sup.reserved_spawns.remove(&worker_id);
        let (worker, summary, launch) = spawn_res?;
        let pending = PendingWorkerReadinessGuard::arm(sup_mutex, &worker);
        sup.workers.insert(worker_id, worker);
        Ok((summary, launch, pending))
    }

    /// Spawns a real OS child worker after checking free VRAM headroom & RPC reachability.
    #[cfg(test)]
    pub fn spawn_worker(
        &mut self,
        req: &SpawnWorkerRequest,
        live_free_vram_mib: u64,
    ) -> Result<(ManagedWorkerSummary, BuiltLaunchCommand), String> {
        let (worker_id, port, est_vram) = self.reserve_spawn_slot(req, live_free_vram_mib)?;
        let spawn_res = Self::prepare_and_spawn_worker_child(
            req,
            &worker_id,
            port,
            est_vram,
            live_free_vram_mib,
        );
        self.reserved_spawns.remove(&worker_id);
        let (worker, summary, launch) = spawn_res?;
        self.workers.insert(worker_id, worker);
        Ok((summary, launch))
    }

    fn attach_external_loopback_worker(
        &mut self,
        worker_id: &str,
        engine: RealEngineKind,
        port: u16,
        served_model_alias: &str,
        applied_optimisations: Vec<String>,
        estimated_vram_mib: u64,
    ) -> Result<ManagedWorkerSummary, String> {
        let wid = worker_id.trim();
        if wid.is_empty() {
            return Err("worker_id must not be empty.".to_string());
        }
        if self.reserved_spawns.contains_key(wid) {
            return Err("Worker slot is reserved by an in-progress launch".into());
        }
        if let Some(existing) = self.workers.get_mut(wid) {
            if existing.child.is_some() && (!existing.ready || existing.port != port) {
                return Err("Worker slot already owns a different or starting child".into());
            }
            if existing.port == port && existing.child.is_some() {
                existing.served_model_alias = served_model_alias.to_string();
                existing.ready = true;
                return Ok(worker_summary(existing, true));
            }
            let _ = self.stop_worker(wid);
        }
        let base_url = if engine == RealEngineKind::Magnitude {
            format!("http://127.0.0.1:{port}/inference/v1")
        } else {
            format!("http://127.0.0.1:{port}/v1")
        };
        let now = Instant::now();
        let worker = LiveChildWorker {
            worker_id: wid.to_string(),
            engine,
            child: None,
            pid: 0,
            port,
            base_url,
            served_model_alias: served_model_alias.to_string(),
            resolved_model: served_model_alias.to_string(),
            rpc_peers: Vec::new(),
            applied_optimisations,
            estimated_vram_mib,
            uses_local_hub_gpu: true,
            vision_mmproj_loaded: false,
            vision_lifecycle_mode: rustmesh_core::VisionLifecycleMode::OnDemandZeroVram
                .as_str()
                .to_string(),
            vision_mmproj_vram_mib: 0,
            host_load: false,
            slot_context: None,
            idle_ttl_secs: 0,
            keep_warm: true,
            started_at: now,
            last_activity: now,
            ready: true,
            readiness_window: None,
            requests_served: 0,
            win32_job_protected: false,
            metrics_updated_at: None,
            last_completion: None,
            completions: CompletionHistory::default(),
            live_prompt_tok_s: None,
            live_decode_tok_s: None,
            live_kv_cache_usage_pct: None,
            live_requests_running: None,
            live_requests_waiting: None,
            live_prefix_cache_hit_pct: None,
            stderr_log_path: None,
        };
        let summary = worker_summary(&worker, true);
        self.workers.insert(wid.to_string(), worker);
        Ok(summary)
    }

    /// Attaches a running loopback Magnitude server (`127.0.0.1:<port>/inference/v1`) without killing owned children on the same port.
    pub fn attach_external_magnitude_worker(
        &mut self,
        worker_id: &str,
        port: u16,
        served_model_alias: &str,
        estimated_vram_mib: u64,
    ) -> Result<ManagedWorkerSummary, String> {
        self.attach_external_loopback_worker(
            worker_id,
            RealEngineKind::Magnitude,
            port,
            served_model_alias,
            vec![
                "magnitude_attached_loopback_3tier_gpu_ram_nvme_moe".to_string(),
                "magnitude_direct_uncached_readonly_nvme_zero_wear".to_string(),
                format!("magnitude_port={port}"),
            ],
            estimated_vram_mib,
        )
    }

    /// Attaches a running loopback FreeToken server (`127.0.0.1:<port>/v1`) without killing owned children on the same port.
    pub fn attach_external_freetoken_worker(
        &mut self,
        worker_id: &str,
        port: u16,
        served_model_alias: &str,
        estimated_vram_mib: u64,
    ) -> Result<ManagedWorkerSummary, String> {
        self.attach_external_loopback_worker(
            worker_id,
            RealEngineKind::FreeToken,
            port,
            served_model_alias,
            vec![
                "freetoken_attached_loopback_q_star_bandwidth_adaptive_moe".to_string(),
                "freetoken_elastic_kv_expert_vram_coexec".to_string(),
                format!("freetoken_port={port}"),
            ],
            estimated_vram_mib,
        )
    }

    /// Attaches a running loopback high-concurrency engine (`mistral.rs`, `vLLM`, `SGLang`, or `llama-server`).
    pub fn attach_external_http_worker(
        &mut self,
        worker_id: &str,
        engine: RealEngineKind,
        port: u16,
        served_model_alias: &str,
        estimated_vram_mib: u64,
    ) -> Result<ManagedWorkerSummary, String> {
        self.attach_external_loopback_worker(
            worker_id,
            engine,
            port,
            served_model_alias,
            vec![
                format!("high_concurrency_attached_engine={}", engine.as_str()),
                "live_kv_pressure_routing_enabled".to_string(),
                format!("loopback_port={port}"),
            ],
            estimated_vram_mib,
        )
    }

    /// Checks whether a worker process is still alive and returns the tail of its stderr log.
    pub fn check_worker_alive_and_stderr(&mut self, worker_id: &str) -> (bool, String) {
        if let Some(w) = self.workers.get_mut(worker_id) {
            let alive = match w.child.as_mut() {
                Some(child) => matches!(child.try_wait(), Ok(None)),
                None => true,
            };
            let tail = w
                .stderr_log_path
                .as_ref()
                .map(|p| read_file_tail_utf8(p, 8_192, 1_200))
                .unwrap_or_default();
            (alive, tail)
        } else if let Some(tail) = self.last_exited_stderr_for(worker_id) {
            (false, tail.to_string())
        } else {
            (false, "worker_not_found".to_string())
        }
    }

    pub(crate) fn idle_instance(&self, id: &str, instance: WorkerInstance) -> bool {
        self.workers.get(id).is_some_and(|w| {
            w.instance() == instance
                && w.ready
                && w.requests_served == 0
                && w.live_requests_running.unwrap_or(0) == 0
                && w.live_requests_waiting.unwrap_or(0) == 0
        })
    }

    pub fn mark_ready(&mut self, worker_id: &str, ready: bool) {
        if let Some(w) = self.workers.get_mut(worker_id) {
            w.ready = ready;
            w.last_activity = Instant::now();
        }
    }

    /// Updates a live worker's advertised model alias dynamically (e.g. adopting the exact model
    /// ID reported by Magnitude's `/inference/v1/models` after startup).
    pub fn update_served_model_alias(&mut self, worker_id: &str, alias: &str) {
        let trimmed = alias.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(w) = self.workers.get_mut(worker_id) {
            w.served_model_alias = trimmed.to_string();
            if w.resolved_model.trim().is_empty() {
                w.resolved_model = trimmed.to_string();
            }
        }
    }

    /// Updates a live worker's pin (`keep_warm`) and idle TTL policy without restarting it.
    /// Pinned workers are protected from both idle reaping and automatic cluster hot-swap eviction.
    pub fn set_worker_pin(
        &mut self,
        worker_id: &str,
        keep_warm: bool,
        idle_ttl_secs: Option<u64>,
    ) -> Result<ManagedWorkerSummary, String> {
        self.reap_exited();
        let w = self
            .workers
            .get_mut(worker_id)
            .ok_or_else(|| format!("No managed OS worker with id '{worker_id}'."))?;
        w.keep_warm = keep_warm;
        w.idle_ttl_secs = if keep_warm {
            0
        } else {
            idle_ttl_secs.unwrap_or(300).clamp(30, 86_400)
        };
        w.last_activity = Instant::now();
        let alive = match w.child.as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => true,
        };
        Ok(worker_summary(w, alive))
    }

    /// Lists idle, owned local-GPU workers eligible for graceful cluster hot-swap eviction,
    /// sorted least-recently-used first. Active in-flight workers and external co-tenants are
    /// NEVER included; pinned (`keep_warm`) workers are excluded unless `include_pinned` is true.
    pub fn list_swappable_idle_local_workers(
        &mut self,
        exclude_alias: &str,
        include_pinned: bool,
    ) -> Vec<ManagedWorkerSummary> {
        self.reap_exited();
        let exclude_low = exclude_alias.trim().to_ascii_lowercase();
        let mut eligible: Vec<(&LiveChildWorker, Duration)> = self
            .workers
            .values()
            .filter(|w| {
                w.child.is_some()
                    && is_swappable_idle_local_policy_match(w, &exclude_low, include_pinned)
            })
            .map(|w| (w, w.last_activity.elapsed()))
            .collect();
        // Longest-idle (LRU) first, breaking ties by larger VRAM footprint freed.
        eligible.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.0.estimated_vram_mib.cmp(&a.0.estimated_vram_mib))
        });
        eligible
            .into_iter()
            .map(|(w, _)| worker_summary(w, true))
            .collect()
    }

    /// Checks whether all matching ready replicas for `requested_model` are KV-saturated (`HTTP 429`).
    pub fn check_model_replicas_saturated(
        &mut self,
        requested_model: &str,
        priority: rustmesh_core::ProjectPriorityTier,
    ) -> Option<(u64, String)> {
        self.reap_exited();
        let low = requested_model.trim().to_ascii_lowercase();
        if low.is_empty() {
            return None;
        }
        let matching: Vec<&LiveChildWorker> = self
            .workers
            .values()
            .filter(|w| {
                w.ready
                    && (w.served_model_alias.eq_ignore_ascii_case(&low)
                        || w.worker_id.eq_ignore_ascii_case(&low)
                        || crate::v2_features::matches_model_filename(&w.resolved_model, &low))
            })
            .collect();
        if matching.is_empty() {
            return None;
        }
        let kv_threshold = if priority == rustmesh_core::ProjectPriorityTier::Tier0Realtime {
            99.0
        } else {
            96.0
        };
        let wait_threshold: u64 = if priority == rustmesh_core::ProjectPriorityTier::Tier0Realtime {
            24
        } else {
            8
        };
        let all_saturated = matching.iter().all(|w| {
            w.metrics_fresh()
                && w.live_kv_cache_usage_pct
                    .is_some_and(|kv| kv >= kv_threshold)
                && w.live_requests_waiting.is_some_and(|n| n >= wait_threshold)
        });
        if all_saturated {
            let max_kv = matching
                .iter()
                .filter_map(|w| w.live_kv_cache_usage_pct)
                .fold(0.0_f64, f64::max);
            let min_wait = matching
                .iter()
                .filter_map(|w| w.live_requests_waiting)
                .min()
                .unwrap_or(wait_threshold);
            let retry_after = (min_wait / 2).clamp(2, 15);
            Some((
                retry_after,
                format!(
                    "All {} replica(s) for '{}' are KV-saturated ({max_kv:.1}% KV, >= {min_wait} waiting). Back off and retry in {retry_after}s.",
                    matching.len(),
                    requested_model
                ),
            ))
        } else {
            None
        }
    }

    /// Non-mutating route lookup selecting the ready replica with lowest live KV pressure and queue depth.
    pub fn peek_route(
        &mut self,
        requested_model: &str,
        explicit_worker_id: Option<&str>,
        allowed_rpc: Option<&std::collections::HashSet<String>>,
    ) -> Option<RoutedWorkerTarget> {
        self.peek_route_for_context(requested_model, explicit_worker_id, allowed_rpc, 0)
    }

    pub(super) fn peek_route_for_context(
        &mut self,
        requested_model: &str,
        explicit_worker_id: Option<&str>,
        allowed_rpc: Option<&std::collections::HashSet<String>>,
        required_context: u32,
    ) -> Option<RoutedWorkerTarget> {
        self.peek_chat_route(
            requested_model,
            explicit_worker_id,
            allowed_rpc,
            required_context,
            true,
        )
    }

    pub(crate) fn peek_chat_route(
        &mut self,
        requested_model: &str,
        explicit_worker_id: Option<&str>,
        allowed_rpc: Option<&std::collections::HashSet<String>>,
        required_context: u32,
        allow_hub: bool,
    ) -> Option<RoutedWorkerTarget> {
        self.reap_exited();
        let eligible = |w: &LiveChildWorker| {
            w.ready
                && (allow_hub || !w.uses_local_hub_gpu)
                && w.slot_context.is_none_or(|limit| required_context <= limit)
                && allowed_rpc.is_none_or(|endpoints| {
                    (w.engine != RealEngineKind::LlamaServerRpc || !w.rpc_peers.is_empty())
                        && w.rpc_peers.iter().all(|rpc| endpoints.contains(rpc))
                })
        };
        let found_key = if let Some(wid) =
            explicit_worker_id.map(str::trim).filter(|s| !s.is_empty())
        {
            self.workers
                .get(wid)
                .filter(|w| eligible(w))
                .map(|w| w.worker_id.clone())
        } else {
            let low = requested_model.trim().to_ascii_lowercase();
            let is_auto = low.is_empty()
                || low == "rustmesh-auto"
                || low == "auto"
                || low == "meshborne-auto";
            self.workers
                .values()
                .filter(|w| {
                    eligible(w)
                        && (is_auto
                            || w.served_model_alias.eq_ignore_ascii_case(&low)
                            || (w.engine == RealEngineKind::Magnitude && low.starts_with("local:"))
                            || w.worker_id.eq_ignore_ascii_case(&low)
                            || crate::v2_features::matches_model_filename(&w.resolved_model, &low))
                })
                .min_by(|a, b| {
                    let score = |w: &LiveChildWorker| -> f64 {
                        if !w.metrics_fresh() {
                            return f64::INFINITY;
                        }
                        w.live_kv_cache_usage_pct.unwrap_or(0.0)
                            + (w.live_requests_waiting.unwrap_or(0) as f64) * 10.0
                            + (w.live_requests_running.unwrap_or(0) as f64) * 2.0
                    };
                    score(a)
                        .partial_cmp(&score(b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.requests_served.cmp(&b.requests_served))
                })
                .map(|w| w.worker_id.clone())
        }?;
        let w = self.workers.get(&found_key)?;
        Some(RoutedWorkerTarget {
            worker_id: w.worker_id.clone(),
            engine: w.engine,
            pid: w.pid,
            base_url: w.base_url.clone(),
            served_model_alias: w.served_model_alias.clone(),
            rpc_peers: w.rpc_peers.clone(),
            applied_optimisations: w.applied_optimisations.clone(),
            uses_local_hub_gpu: w.uses_local_hub_gpu,
            vision_mmproj_loaded: w.vision_mmproj_loaded,
            vision_lifecycle_mode: w.vision_lifecycle_mode.clone(),
            resolved_model: w.resolved_model.clone(),
        })
    }

    /// Selects an already-ready worker with `--mmproj` loaded for `requested_model`
    /// (enabling zero-respawn reuse of warm ephemeral or pinned vision workers).
    pub(crate) fn peek_vision_chat_route(
        &mut self,
        requested_model: &str,
        explicit_worker_id: Option<&str>,
        allowed_rpc: Option<&std::collections::HashSet<String>>,
        required_context: u32,
        allow_hub: bool,
    ) -> Option<RoutedWorkerTarget> {
        self.reap_exited();
        let eligible = |w: &LiveChildWorker| {
            w.ready
                && w.vision_mmproj_loaded
                && (allow_hub || !w.uses_local_hub_gpu)
                && w.slot_context.is_none_or(|limit| required_context <= limit)
                && allowed_rpc.is_none_or(|endpoints| {
                    (w.engine != RealEngineKind::LlamaServerRpc || !w.rpc_peers.is_empty())
                        && w.rpc_peers.iter().all(|rpc| endpoints.contains(rpc))
                })
        };
        let found_key = if let Some(wid) =
            explicit_worker_id.map(str::trim).filter(|s| !s.is_empty())
        {
            self.workers
                .get(wid)
                .filter(|w| eligible(w))
                .map(|w| w.worker_id.clone())
        } else {
            let low = requested_model.trim().to_ascii_lowercase();
            let is_auto = low.is_empty()
                || low == "rustmesh-auto"
                || low == "auto"
                || low == "meshborne-auto";
            self.workers
                .values()
                .filter(|w| {
                    eligible(w)
                        && (is_auto
                            || w.served_model_alias.eq_ignore_ascii_case(&low)
                            || w.worker_id.eq_ignore_ascii_case(&low)
                            || crate::v2_features::matches_model_filename(&w.resolved_model, &low))
                })
                .min_by_key(|w| w.requests_served)
                .map(|w| w.worker_id.clone())
        }?;
        let w = self.workers.get(&found_key)?;
        Some(RoutedWorkerTarget {
            worker_id: w.worker_id.clone(),
            engine: w.engine,
            pid: w.pid,
            base_url: w.base_url.clone(),
            served_model_alias: w.served_model_alias.clone(),
            rpc_peers: w.rpc_peers.clone(),
            applied_optimisations: w.applied_optimisations.clone(),
            uses_local_hub_gpu: w.uses_local_hub_gpu,
            vision_mmproj_loaded: w.vision_mmproj_loaded,
            vision_lifecycle_mode: w.vision_lifecycle_mode.clone(),
            resolved_model: w.resolved_model.clone(),
        })
    }

    pub(crate) fn chat_slot_context(&self, target: &RoutedWorkerTarget) -> Option<u32> {
        let worker = self.workers.get(&target.worker_id)?;
        (worker.child.is_some()
            && worker.pid == target.pid
            && matches!(
                worker.engine,
                RealEngineKind::NativeRust
                    | RealEngineKind::LlamaServer
                    | RealEngineKind::LlamaServerRpc
            ))
        .then_some(worker.slot_context)
        .flatten()
    }

    /// Charge the chosen worker once, only after template sizing and
    /// revalidation of the process, slot and currently permitted tunnels.
    pub(crate) fn confirm_chat_route(
        &mut self,
        target: &RoutedWorkerTarget,
        since: Instant,
        allowed_rpc: Option<&std::collections::HashSet<String>>,
        required_context: u32,
        allow_hub: bool,
    ) -> bool {
        if !self.route_still_current(target, since) {
            return false;
        }
        self.resolve_route_if(
            &target.served_model_alias,
            Some(&target.worker_id),
            allowed_rpc,
            required_context,
            |current| allow_hub || !current.uses_local_hub_gpu,
        )
        .is_some()
    }

    pub fn resolve_route(
        &mut self,
        requested_model: &str,
        explicit_worker_id: Option<&str>,
        allowed_rpc: Option<&std::collections::HashSet<String>>,
    ) -> Option<RoutedWorkerTarget> {
        self.resolve_route_if(requested_model, explicit_worker_id, allowed_rpc, 0, |_| {
            true
        })
    }

    pub(crate) fn resolve_route_if(
        &mut self,
        requested_model: &str,
        explicit_worker_id: Option<&str>,
        allowed_rpc: Option<&std::collections::HashSet<String>>,
        required_context: u32,
        accept: impl FnOnce(&RoutedWorkerTarget) -> bool,
    ) -> Option<RoutedWorkerTarget> {
        let target = self
            .peek_route_for_context(
                requested_model,
                explicit_worker_id,
                allowed_rpc,
                required_context,
            )
            .filter(accept)?;
        let w = self.workers.get_mut(&target.worker_id)?;
        w.last_activity = Instant::now();
        w.requests_served = w.requests_served.saturating_add(1);
        Some(target)
    }

    /// A loopback port and even a PID can be reused while an HTTP request
    /// connects. Require the original process to still own the selected route.
    pub(crate) fn route_still_current(
        &mut self,
        target: &RoutedWorkerTarget,
        started: Instant,
    ) -> bool {
        self.workers.get_mut(&target.worker_id).is_some_and(|w| {
            w.ready && w.started_at <= started && w.pid == target.pid
                && w.base_url == target.base_url && w.served_model_alias == target.served_model_alias
                && w.rpc_peers == target.rpc_peers
                // An attached service has no child handle or PID. Its
                // registration can still be checked for replacement. Only
                // actual child processes are eligible for a nonzero PID pin.
                && match w.child.as_mut() {
                    Some(child) => matches!(child.try_wait(), Ok(None)),
                    None => w.pid == 0,
                }
        })
    }

    /// Records the exit/stop reason for `worker_id` in strict FIFO order (capped at 64 entries)
    /// so alphabetically-early worker IDs (`auto-*`, `sp-managed-1*`) are never prematurely evicted.
    pub(crate) fn record_exited_stderr(&mut self, worker_id: String, reason: String) {
        const LAST_EXITED_STDERR_CAP: usize = 64;
        self.last_exited_stderr.retain(|(k, _)| k != &worker_id);
        while self.last_exited_stderr.len() >= LAST_EXITED_STDERR_CAP {
            let _ = self.last_exited_stderr.pop_front();
        }
        self.last_exited_stderr.push_back((worker_id, reason));
    }

    /// Returns the most recently recorded stderr tail or intentional stop reason for `worker_id`.
    pub fn last_exited_stderr_for(&self, worker_id: &str) -> Option<&str> {
        self.last_exited_stderr
            .iter()
            .rev()
            .find(|(k, _)| k == worker_id)
            .map(|(_, v)| v.as_str())
    }

    /// Cleanly terminates a managed OS worker by ID without holding the supervisor lock during OS wait.
    pub fn stop_worker(&mut self, worker_id: &str) -> Result<ManagedWorkerSummary, String> {
        let mut w = self
            .workers
            .remove(worker_id)
            .ok_or_else(|| format!("No managed OS worker with id '{worker_id}'."))?;
        self.record_exited_stderr(
            worker_id.to_string(),
            "stopped_by_operator_or_yield".to_string(),
        );
        let summary = worker_summary(&w, false);
        if (summary.uses_local_hub_gpu || !w.rpc_peers.is_empty()) && w.child.is_some() {
            self.last_local_stop_at = Some(Instant::now());
        }
        let stderr_path = w.stderr_log_path.take();
        if let Some(mut child) = w.child {
            terminate_process_group_or_child(&mut child);
            // Detach blocking wait + log file cleanup onto a short background OS thread so callers
            // holding or releasing `supervisor` locks NEVER stall Tokio HTTP worker threads!
            std::thread::spawn(move || {
                let _ = child.wait();
                if let Some(p) = stderr_path {
                    let _ = std::fs::remove_file(p);
                }
            });
        } else if let Some(p) = stderr_path {
            let _ = std::fs::remove_file(p);
        }
        Ok(summary)
    }

    /// True when a local-GPU child worker was stopped within `window`, allowing background Patrol
    /// ticks to skip transient 1-4s pre-teardown NVML VRAM snapshots.
    pub fn recently_stopped_local_worker_within(&self, window: Duration) -> bool {
        self.last_local_stop_at
            .is_some_and(|t| t.elapsed() < window)
    }

    /// True when `worker_id` was intentionally terminated via operator stop or polite GPU yield.
    pub fn was_stopped_by_operator_or_yield(&self, worker_id: &str) -> bool {
        self.last_exited_stderr_for(worker_id)
            .is_some_and(|s| s == "stopped_by_operator_or_yield")
    }

    /// True when at least one non-pinned RustMesh worker has exceeded its `idle_ttl_secs`.
    pub fn has_retirable_idle_workers(&self, has_active_leases: bool) -> bool {
        !has_active_leases
            && self.workers.values().any(|w| {
                w.ready
                    && !w.keep_warm
                    && w.idle_ttl_secs > 0
                    && w.live_requests_running.unwrap_or(0) == 0
                    && w.last_activity.elapsed().as_secs() >= w.idle_ttl_secs
            })
    }

    /// Terminates any RustMesh-owned child worker whose idle time >= `idle_ttl_secs`.
    pub fn retire_idle_workers(&mut self, has_active_leases: bool) -> Vec<String> {
        self.reap_exited();
        if has_active_leases {
            return Vec::new();
        }
        let expired: Vec<String> = self
            .workers
            .iter()
            .filter(|(_, w)| {
                w.ready
                    && !w.keep_warm
                    && w.idle_ttl_secs > 0
                    && w.live_requests_running.unwrap_or(0) == 0
                    && w.last_activity.elapsed().as_secs() >= w.idle_ttl_secs
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in &expired {
            if let Some(mut w) = self.workers.remove(id) {
                self.record_exited_stderr(
                    id.clone(),
                    "stopped_by_operator_or_yield".to_string(),
                );
                if w.uses_local_hub_gpu && w.child.is_some() {
                    self.last_local_stop_at = Some(Instant::now());
                }
                let stderr_path = w.stderr_log_path.take();
                if let Some(mut child) = w.child {
                    terminate_process_group_or_child(&mut child);
                    std::thread::spawn(move || {
                        let _ = child.wait();
                        if let Some(p) = stderr_path {
                            let _ = std::fs::remove_file(p);
                        }
                    });
                }
            }
        }
        expired
    }

    /// Removes workers that already exited on their own so state stays truthful.
    pub fn reap_exited(&mut self) -> Vec<String> {
        let dead: Vec<String> = self
            .workers
            .iter_mut()
            .filter_map(|(id, w)| match w.child.as_mut() {
                Some(child) => match child.try_wait() {
                    Ok(Some(_)) | Err(_) => Some(id.clone()),
                    Ok(None) => None,
                },
                None => None,
            })
            .collect();
        let mut stale_logs: Vec<PathBuf> = Vec::new();
        for id in &dead {
            if let Some(mut w) = self.workers.remove(id) {
                if let Some(p) = w.stderr_log_path.take() {
                    let tail = read_file_tail_utf8(&p, 8_192, 1_200);
                    let recorded = if tail.trim().is_empty() {
                        "<process exited with empty stderr>".to_string()
                    } else {
                        tail
                    };
                    self.record_exited_stderr(id.clone(), recorded);
                    stale_logs.push(p);
                }
            }
        }
        if !stale_logs.is_empty() {
            let _ = std::thread::Builder::new()
                .name("rustmesh-reap-unlink".into())
                .spawn(move || {
                    for p in stale_logs {
                        let _ = std::fs::remove_file(p);
                    }
                });
        }
        dead
    }

    pub fn list_workers(&mut self) -> Vec<ManagedWorkerSummary> {
        self.reap_exited();
        self.workers
            .values()
            .map(|w| worker_summary(w, true))
            .collect()
    }

    pub fn active_local_estimated_vram_mib(&self) -> u64 {
        self.workers
            .values()
            .filter(|w| w.uses_local_hub_gpu)
            .map(|w| w.estimated_vram_mib)
            .sum()
    }

    pub fn record_completion(&mut self, id: &str, started: Instant, sample: CompletionMetrics) {
        if let Some(worker) = self
            .workers
            .get_mut(id)
            .filter(|w| w.ready && w.started_at <= started)
        {
            worker
                .completions
                .record(started.duration_since(worker.started_at), &sample);
            worker.last_completion = Some((Instant::now(), sample));
        }
    }

    pub fn active_worker_metrics_targets(&self) -> Vec<(String, u16, Instant)> {
        self.workers
            .values()
            .filter(|w| w.ready)
            .map(|w| (w.worker_id.clone(), w.port, w.started_at))
            .collect()
    }

    pub fn update_worker_full_metrics(
        &mut self,
        worker_id: &str,
        snap: &WorkerLiveMetricsSnapshot,
    ) {
        if let Some(w) = self.workers.get_mut(worker_id).filter(|_| snap.has_any()) {
            w.apply_metrics(snap, Instant::now());
        }
    }

    pub fn kill_all(&mut self) {
        let keys: Vec<String> = self.workers.keys().cloned().collect();
        let mut dying: Vec<(std::process::Child, Option<PathBuf>)> = Vec::new();
        for id in keys {
            if let Some(mut w) = self.workers.remove(&id) {
                let stderr_path = w.stderr_log_path.take();
                if let Some(mut child) = w.child {
                    terminate_process_group_or_child(&mut child);
                    dying.push((child, stderr_path));
                } else if let Some(p) = stderr_path {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
        // Bounded synchronous reap (up to 2.5s total) so daemon shutdown/Drop never leaves
        // zombie GPU workers or leaked temp stderr logs behind before process exit.
        let deadline = Instant::now() + Duration::from_millis(2_500);
        for (mut child, stderr_path) in dying {
            while Instant::now() < deadline {
                if matches!(child.try_wait(), Ok(Some(_)) | Err(_)) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            if let Some(p) = stderr_path {
                let _ = std::fs::remove_file(p);
            }
        }
    }
}

/// Evaluates whether a worker satisfies the policy checks for graceful cluster hot-swap eviction
/// (ready, local-GPU resident, zero active/queued requests, pin policy respected, not excluded).
pub(super) fn is_swappable_idle_local_policy_match(
    w: &LiveChildWorker,
    exclude_low: &str,
    include_pinned: bool,
) -> bool {
    w.ready
        && w.uses_local_hub_gpu
        && (include_pinned || !w.keep_warm)
        && w.live_requests_running.unwrap_or(0) == 0
        && w.live_requests_waiting.unwrap_or(0) == 0
        && (exclude_low.is_empty()
            || (!w.served_model_alias.eq_ignore_ascii_case(exclude_low)
                && !crate::v2_features::matches_model_filename(&w.resolved_model, exclude_low)))
}

/// Terminates a child process and (on Unix) its entire process group (`SIGTERM` first with a
/// `250ms` `10 x 25ms` grace poll so Metal/MLX/llama-server release wired GPU allocations cleanly,
/// followed by `SIGKILL` across `-pgid`) so multi-process launchers never orphan GPU workers.
fn terminate_process_group_or_child(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        const SIGTERM: i32 = 15;
        const SIGKILL: i32 = 9;
        let raw_pid = child.id();
        if raw_pid > 1 && raw_pid <= (i32::MAX as u32) {
            let pgid = raw_pid as i32;
            unsafe {
                let _ = kill(-pgid, SIGTERM);
            }
            for _ in 0..10 {
                if matches!(child.try_wait(), Ok(Some(_)) | Err(_)) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            unsafe {
                let _ = kill(-pgid, SIGKILL);
            }
        }
    }
    if matches!(child.try_wait(), Ok(None)) {
        let _ = child.kill();
    }
}

/// O(1) seek-based tail reader so inspecting or reaping a worker stderr log NEVER allocates
/// multi-gigabyte files into RAM while holding `st.supervisor`.
fn read_file_tail_utf8(path: &Path, max_bytes: u64, max_chars: usize) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else {
        return String::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if len > max_bytes {
        let _ = f.seek(SeekFrom::Start(len - max_bytes));
    }
    let mut buf = Vec::with_capacity(len.min(max_bytes) as usize);
    if f.read_to_end(&mut buf).is_err() {
        return String::new();
    }
    // Strip NUL bytes so UTF-16LE Windows/WSL2 stderr banners never mask real Linux diagnostics.
    let s = String::from_utf8_lossy(&buf);
    let chars: Vec<char> = s.chars().filter(|&c| c != '\0').collect();
    let start = chars.len().saturating_sub(max_chars);
    chars[start..].iter().collect()
}
