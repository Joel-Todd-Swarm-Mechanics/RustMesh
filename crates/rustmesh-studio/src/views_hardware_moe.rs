//! Elastic RAM + GPU MoE Co-Execution card (Experimental FreeToken q* & Magnitude 3-Tier NVMe).

use egui::{CornerRadius, Frame, Margin, RichText, Stroke, Ui};
use serde_json::{json, Value};

use crate::api::{ClusterLiveSnapshot, StudioAction};
use crate::theme::{
    accent_card, badge, section_title, BG_CANVAS, BG_SURFACE, BORDER_SUBTLE, BRAND_AMBER,
    BRAND_COPPER, STATE_OK, STATE_WARN, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::{NavTab, RustMeshStudioApp};

impl RustMeshStudioApp {
    pub(crate) fn render_elastic_moe_card(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {

        // 3. Elastic RAM + GPU MoE Co-Execution (Experimental FreeToken q* & Magnitude 3-Tier NVMe)
        let hub_is_windows = crate::hub_is_windows(snap);
        accent_card(ui, BRAND_COPPER, |ui| {
            let ft_avail = snap
                .compute_state
                .pointer("/available_engines/freetoken")
                .unwrap_or(&Value::Null);
            let ft_native = ft_avail
                .get("native_binary")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let ft_wsl = ft_avail
                .get("wsl2_cuda_bridge_ready")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            section_title(
                ui,
                "Expert placement",
                "Estimate memory for mixture-of-experts models across GPU, host RAM and storage.",
            );
            let ft_is_ga = self.ft_release_stage.eq_ignore_ascii_case("ga");
            ui.horizontal_wrapped(|ui| {
                if ft_is_ga {
                    badge(ui, "FREETOKEN: GA", STATE_OK);
                } else {
                    badge(ui, "FREETOKEN: EXPERIMENTAL", STATE_WARN);
                }
                badge(
                    ui,
                    if !self.ft_experimental_enabled {
                        "FT DISABLED"
                    } else if ft_native {
                        "FT BINARY DETECTED"
                    } else if hub_is_windows && ft_wsl && self.ft_wsl_bridge_enabled {
                        "WSL2 BRIDGE DETECTED"
                    } else if ft_avail.get("default_backend").and_then(Value::as_str) == Some("llama_server") {
                        "GPU + RAM · LLAMA-SERVER FALLBACK"
                    } else {
                        "NO LOCAL ENGINE DETECTED"
                    },
                    if !self.ft_experimental_enabled {
                        TEXT_DIM
                    } else if ft_native || (hub_is_windows && ft_wsl && self.ft_wsl_bridge_enabled) {
                        TEXT_MUTED
                    } else {
                        BRAND_AMBER
                    },
                );
                badge(ui, "MAGNITUDE: 3-TIER NVME", TEXT_MUTED);
            });

            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Configured strategy {}  ·  ratio {:.2}  ·  OS RAM reserve {:.1} GiB  ·  KV reserve {} tokens  ·  FT port {} / Mag port {}",
                        crate::theme::humanize_display_token(&self.ft_moe_strategy),
                        self.ft_memory_ratio,
                        self.ft_host_ram_reserve_gb,
                        self.ft_kv_reserve_tokens,
                        self.ft_loopback_port,
                        self.magnitude_port
                    ))
                    .color(TEXT_DIM)
                    .size(11.0),
                );
                if ui
                    .small_button("Engine defaults")
                    .on_hover_text("Open engine tuning in Settings & audit")
                    .clicked()
                {
                    self.open_page(NavTab::ConfigAndAudit, crate::Page::Tuning);
                }
            });

            ui.add_space(5.0);
            let custom_mdl_trimmed = self.local_load_model_path.trim().to_string();
            let custom_draft_trimmed = self.local_load_draft_path.trim().to_string();
            ui.horizontal_wrapped(|ui| {
                let target_lbl = if custom_mdl_trimmed.is_empty() {
                    "Choose a local model above".to_string()
                } else {
                    rustmesh_core::cross_os_file_name(&custom_mdl_trimmed).to_string()
                };
                ui.label(RichText::new("Planning Model:").color(TEXT_MUTED).size(11.5));
                badge(ui, &target_lbl, TEXT_MUTED);
                if !custom_draft_trimmed.is_empty() {
                    let dl = rustmesh_core::cross_os_file_name(&custom_draft_trimmed);
                    badge(ui, &format!("Draft: {dl}"), TEXT_MUTED);
                }
            });
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        snap.online && !custom_mdl_trimmed.is_empty(),
                        egui::Button::new("Plan RAM and GPU placement"),
                    )
                    .on_hover_text(
                        "Estimate capacity. Calculating q* also needs pinned transfer and CPU expert processing measurements for this host.",
                    )
                    .clicked()
                {
                    let mut body = self.build_freetoken_payload_base();
                    if let Some(obj) = body.as_object_mut() {
                        if !custom_mdl_trimmed.is_empty() {
                            obj.insert("model_id".into(), json!(custom_mdl_trimmed));
                        }
                        if !custom_draft_trimmed.is_empty() {
                            obj.insert("draft_model_path".into(), json!(custom_draft_trimmed));
                        }
                    }
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "FreeToken q* MoE Plan".into(),
                        path: "/v1/rustmesh/moe/freetoken-plan".into(),
                        body,
                        headers: vec![],
                    });
                }
                if ui
                    .add_enabled(
                        snap.online && self.ft_experimental_enabled,
                        egui::Button::new(format!("Attach Existing FreeToken (:{})", self.ft_loopback_port)),
                    )
                    .on_hover_text(
                        "Attaches an already-running loopback `ft serve` worker on the configured port without launching a duplicate worker",
                    )
                    .clicked()
                {
                    let mut body = self.build_freetoken_payload_base();
                    if let Some(obj) = body.as_object_mut() {
                        obj.insert("attach_existing".into(), json!(true));
                        if !custom_mdl_trimmed.is_empty() {
                            obj.insert("model".into(), json!(custom_mdl_trimmed));
                        }
                        if !custom_draft_trimmed.is_empty() {
                            obj.insert("draft_model_path".into(), json!(custom_draft_trimmed));
                        }
                    }
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Attach Existing FreeToken Loopback".into(),
                        path: "/v1/rustmesh/engines/freetoken/serve".into(),
                        body,
                        headers: vec![],
                    });
                }
                if ui
                    .add_enabled(
                        snap.online && !custom_mdl_trimmed.is_empty(),
                        egui::Button::new("Plan three-tier storage"),
                    )
                    .on_hover_text("Computes GPU + DDR5 RAM + Direct-IO NVMe streaming placement for the selected model & port")
                    .clicked()
                {
                    let mut body = json!({
                        "magnitude_port": self.magnitude_port,
                        "host_ram_reserve_gb": self.ft_host_ram_reserve_gb,
                    });
                    if let Some(obj) = body.as_object_mut() {
                        if !custom_mdl_trimmed.is_empty() {
                            obj.insert("model_id".into(), json!(custom_mdl_trimmed));
                        }
                        if !custom_draft_trimmed.is_empty() {
                            obj.insert("draft_model_path".into(), json!(custom_draft_trimmed));
                        }
                    }
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Magnitude 3-Tier MoE Plan".into(),
                        path: "/v1/rustmesh/moe/three-tier-plan".into(),
                        body,
                        headers: vec![],
                    });
                }
                if ui
                    .add_enabled(
                        snap.online,
                        egui::Button::new(format!("Attach Existing Magnitude (:{})", self.magnitude_port)),
                    )
                    .on_hover_text(
                        "Attaches an already-running loopback Magnitude 3-tier worker on the configured port",
                    )
                    .clicked()
                {
                    let mut body = json!({
                        "attach_existing": true,
                        "port": self.magnitude_port,
                        "magnitude_port": self.magnitude_port,
                    });
                    if let Some(obj) = body.as_object_mut() {
                        if !custom_mdl_trimmed.is_empty() {
                            obj.insert("model".into(), json!(custom_mdl_trimmed));
                        }
                        if !custom_draft_trimmed.is_empty() {
                            obj.insert("draft_model_path".into(), json!(custom_draft_trimmed));
                        }
                    }
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Attach Existing Magnitude Loopback".into(),
                        path: "/v1/rustmesh/engines/magnitude/serve".into(),
                        body,
                        headers: vec![],
                    });
                }
            });

            if let Some(plan) = snap.moe_plan.get("plan") {
                ui.add_space(8.0);
                let model_id = plan.get("model_id").and_then(Value::as_str).unwrap_or("moe-model");
                let eng = plan
                    .get("recommended_engine")
                    .or_else(|| plan.get("engine"))
                    .and_then(Value::as_str)
                    .unwrap_or("magnitude-3tier");
                let dec_tps = plan
                    .get("estimated_decode_tps")
                    .or_else(|| plan.get("estimated_decode_tok_s"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let pre_tps = plan
                    .get("estimated_double_buffered_prefill_tps")
                    .or_else(|| plan.get("estimated_prefill_tok_s"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let rationale = plan.get("rationale").and_then(Value::as_str).unwrap_or("");

                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::same(11))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            if plan.get("experimental_stage").and_then(Value::as_str) == Some("experimental") {
                                badge(ui, "EXPERIMENTAL", STATE_WARN);
                            }
                            badge(ui, eng, BRAND_COPPER);
                            ui.label(RichText::new(model_id).strong().color(TEXT_PRIMARY).size(12.5));
                            if dec_tps > 0.0 {
                                badge(ui, &format!("Estimated {dec_tps:.1} tok/s decode"), TEXT_MUTED);
                            }
                            if pre_tps > 0.0 {
                                badge(ui, &format!("~{pre_tps:.0} tok/s prefill"), TEXT_MUTED);
                            }
                            if let Some(strat) = plan.get("moe_strategy").and_then(Value::as_str) {
                                badge(ui, &format!("--moe-strategy {strat}"), TEXT_MUTED);
                            }
                            if let Some(spd) = plan
                                .pointer("/q_star_split/speedup_vs_pcie_only_x")
                                .and_then(Value::as_f64)
                            {
                                let comb = plan
                                    .pointer("/q_star_split/combined_miss_bandwidth_gbps")
                                    .and_then(Value::as_f64)
                                    .unwrap_or(0.0);
                                badge(ui, &format!("Projected q* {comb:.1} GB/s ({spd:.2}× PCIe)"), TEXT_MUTED);
                            }
                            if let Some(pin_gb) = plan.get("pin_budget_gb").and_then(Value::as_u64) {
                                badge(ui, &format!("Pin Guard: {pin_gb} GB"), TEXT_MUTED);
                            }
                            if let Some(algo) = plan.get("spec_sidecar_algo").and_then(Value::as_str) {
                                badge(ui, &format!("Sidecar: {}", algo.to_ascii_uppercase()), STATE_OK);
                            }
                        });

                        // Visual 3-tier VRAM / Host RAM / NVMe proportional split bar (`GUI-P1-03` primary keys + FreeToken fallback)
                        let vram_tier = plan
                            .get("shared_and_hot_vram_gb")
                            .and_then(Value::as_f64)
                            .unwrap_or_else(|| {
                                plan.get("dense_attention_vram_gb")
                                    .and_then(Value::as_f64)
                                    .unwrap_or(0.0)
                                    + plan
                                        .get("elastic_vram_expert_cache_gb")
                                        .and_then(Value::as_f64)
                                        .unwrap_or(0.0)
                            });
                        let ram_tier = plan
                            .get("warm_ram_tier_gb")
                            .or_else(|| plan.get("safe_host_ram_expert_tier_gb"))
                            .or_else(|| plan.get("tier2_ram_expert_cache_gb"))
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0);
                        let nvme_tier = plan
                            .get("nvme_tier_gb")
                            .or_else(|| plan.get("nvme_spill_gb"))
                            .or_else(|| plan.get("tier3_nvme_expert_stream_gb"))
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0);
                        let sum_tiers = (vram_tier + ram_tier + nvme_tier).max(0.01);
                        if vram_tier + ram_tier + nvme_tier > 0.5 {
                            ui.add_space(6.0);
                            let bar_w = ui.available_width().max(180.0);
                            let (bar_rect, _) =
                                ui.allocate_exact_size(egui::vec2(bar_w, 12.0), egui::Sense::hover());
                            let p = ui.painter_at(bar_rect);
                            p.rect_filled(
                                bar_rect,
                                CornerRadius::same(5),
                                BG_CANVAS,
                            );
                            let w_vram = (bar_w * (vram_tier / sum_tiers) as f32).max(0.0);
                            let w_ram = (bar_w * (ram_tier / sum_tiers) as f32).max(0.0);
                            let w_nvme = (bar_w - w_vram - w_ram).max(0.0);
                            if w_vram > 0.5 {
                                p.rect_filled(
                                    egui::Rect::from_min_size(
                                        bar_rect.min,
                                        egui::vec2(w_vram, bar_rect.height()),
                                    ),
                                    CornerRadius::same(4),
                                    BRAND_COPPER,
                                );
                            }
                            if w_ram > 0.5 {
                                p.rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(bar_rect.left() + w_vram, bar_rect.top()),
                                        egui::vec2(w_ram, bar_rect.height()),
                                    ),
                                    CornerRadius::same(2),
                                    TEXT_MUTED,
                                );
                            }
                            if w_nvme > 0.5 {
                                p.rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(bar_rect.left() + w_vram + w_ram, bar_rect.top()),
                                        egui::vec2(w_nvme, bar_rect.height()),
                                    ),
                                    CornerRadius::same(4),
                                    STATE_WARN,
                                );
                            }
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!("Tier 1 GPU VRAM: {vram_tier:.1} GB"))
                                        .color(BRAND_COPPER)
                                        .size(10.5)
                                        .strong(),
                                );
                                ui.label(
                                    RichText::new(format!("·  Tier 2 Unswapped RAM: {ram_tier:.1} GB"))
                                        .color(TEXT_MUTED)
                                        .size(10.5)
                                        .strong(),
                                );
                                ui.label(
                                    RichText::new(format!("·  Tier 3 Direct-IO NVMe: {nvme_tier:.1} GB"))
                                        .color(if nvme_tier > 0.05 { STATE_WARN } else { STATE_OK })
                                        .size(10.5)
                                        .strong(),
                                );
                            });
                        }

                        if !rationale.is_empty() {
                            ui.add_space(4.0);
                            ui.add(
                                egui::Label::new(RichText::new(rationale).color(TEXT_MUTED).size(11.5))
                                    .wrap(),
                            );
                        }
                        if let Some(adv) = plan
                            .get("ram_headroom_advisory")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            ui.add(egui::Label::new(RichText::new(adv).color(STATE_WARN).size(11.0)).wrap());
                        }
                        if let Some(cplan) = snap.moe_plan.get("cluster_pooled_vram_ram_plan") {
                            let ep_cnt = cplan.get("endpoint_count").and_then(Value::as_u64).unwrap_or(1);
                            let pvram = cplan.get("pooled_usable_vram_gb").and_then(Value::as_f64).unwrap_or(0.0);
                            if ep_cnt > 1 && pvram > 0.0 {
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    badge(ui, &format!("{ep_cnt} endpoints • {pvram:.1} GB available GPU memory"), BRAND_COPPER);
                                });
                            }
                        }
                        if let Some(cli) = plan
                            .get("cli_command")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            ui.add_space(4.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(cli).monospace().color(TEXT_DIM).size(10.5),
                                )
                                .wrap(),
                            );
                            if ui.small_button("Copy Cmd").clicked() {
                                ui.ctx().copy_text(cli.to_string());
                                self.backend.show_toast("Copied MoE launch command to clipboard");
                            }
                        }
                    });
            }
        });
    }

    /// Real-time WebSocket-driven HorizonKV `O(1)`-VRAM & Direct-IO NVMe `L4` Cold-Resume card.
    pub(crate) fn render_horizon_kv_card(&mut self, ui: &mut Ui, snap: &ClusterLiveSnapshot) {
        ui.add_space(8.0);
        accent_card(ui, BRAND_COPPER, |ui| {
            let hkv = &snap.horizon_kv;
            let backend = hkv
                .pointer("/accelerator/backend")
                .and_then(Value::as_str)
                .unwrap_or("probing");
            let dev_name = hkv
                .pointer("/accelerator/device_name")
                .and_then(Value::as_str)
                .unwrap_or("");
            let dio = hkv
                .get("os_direct_io_mode")
                .and_then(Value::as_str)
                .unwrap_or("direct_io");
            let sess_cnt = hkv.get("session_count").and_then(Value::as_u64).unwrap_or(0);
            let kv_slot_cnt = hkv.get("kv_slot_sessions_count").and_then(Value::as_u64).unwrap_or(0);
            let rpc_comp_on = hkv
                .get("rpc_wire_compress_enabled")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let nvme_mib = hkv.get("total_nvme_mib").and_then(Value::as_f64).unwrap_or(0.0);
            let bench_busy = self.backend.is_path_in_flight("/v1/rustmesh/horizon-kv/bench");
            let plan_busy = self.backend.is_path_in_flight("/v1/rustmesh/horizon-kv/plan");
            let tq_busy = self
                .backend
                .is_path_in_flight("/v1/rustmesh/horizon-kv/turboquant-bench");
            let rpc_bench_busy = self
                .backend
                .is_path_in_flight("/v1/rustmesh/mesh/compressed-rpc/bench");
            let kv_save_busy = self.backend.is_path_in_flight("/v1/rustmesh/kv-sessions/save");
            let kv_restore_busy = self
                .backend
                .is_path_in_flight("/v1/rustmesh/kv-sessions/restore");

            section_title(
                ui,
                "HorizonKV O(1) NVMe L4 context",
                "Keep active GPU KV flat while paging cold int8 KV blocks via OS Direct-IO with sub-second cold resume.",
            );

            ui.horizontal_wrapped(|ui| {
                badge(
                    ui,
                    &format!("ACCEL: {}", backend.to_ascii_uppercase()),
                    if backend.contains("cuda") || backend.contains("metal") {
                        STATE_OK
                    } else {
                        TEXT_MUTED
                    },
                );
                badge(ui, &format!("IO: {}", dio.to_ascii_uppercase()), TEXT_MUTED);
                badge(
                    ui,
                    &format!("{sess_cnt} L4 · {kv_slot_cnt} slot session(s) · {nvme_mib:.1} MiB NVMe"),
                    TEXT_MUTED,
                );
                badge(
                    ui,
                    if rpc_comp_on {
                        "QUIC RPC WIRE-COMPRESS: ON"
                    } else {
                        "QUIC RPC WIRE-COMPRESS: OFF"
                    },
                    if rpc_comp_on { STATE_OK } else { TEXT_MUTED },
                );
                if !dev_name.is_empty() {
                    ui.label(RichText::new(dev_name).color(TEXT_DIM).size(10.5));
                }
            });

            ui.add_space(5.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Target context:").color(TEXT_MUTED).size(11.0));
                for (toks, lbl) in [
                    (65_536usize, "64K"),
                    (262_144usize, "256K"),
                    (524_288usize, "512K"),
                    (1_048_576usize, "1M"),
                ] {
                    if ui.selectable_label(self.hkv_context_tokens == toks, lbl).clicked() {
                        self.hkv_context_tokens = toks;
                    }
                }
                ui.add_space(8.0);
                ui.label(RichText::new("Hot ring:").color(TEXT_MUTED).size(11.0));
                ui.add(
                    egui::DragValue::new(&mut self.hkv_hot_ring_tokens)
                        .range(128..=8_192)
                        .speed(64)
                        .suffix(" tok"),
                );
                ui.add_space(8.0);
                ui.label(RichText::new("Verify size:").color(TEXT_MUTED).size(11.0));
                for (toks, lbl) in [(16_384usize, "16K"), (65_536usize, "64K"), (262_144usize, "256K")] {
                    if ui.selectable_label(self.hkv_bench_tokens == toks, lbl).clicked() {
                        self.hkv_bench_tokens = toks;
                    }
                }
                ui.checkbox(&mut self.hkv_direct_io, "Direct-IO");
                ui.checkbox(&mut self.hkv_prefer_gpu, "GPU QBox");
            });

            ui.add_space(5.0);
            let selected_mdl = self.local_load_model_path.trim().to_string();
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        snap.online && !plan_busy,
                        egui::Button::new(if plan_busy {
                            "Planning..."
                        } else {
                            "Plan HorizonKV VRAM savings"
                        }),
                    )
                    .clicked()
                {
                    let mut body = json!({
                        "context_tokens": self.hkv_context_tokens,
                        "hot_ring_tokens": self.hkv_hot_ring_tokens,
                    });
                    if !selected_mdl.is_empty() {
                        if let Some(obj) = body.as_object_mut() {
                            obj.insert("model_id".into(), json!(selected_mdl));
                        }
                    }
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "HorizonKV O(1) Memory Plan".into(),
                        path: "/v1/rustmesh/horizon-kv/plan".into(),
                        body,
                        headers: vec![],
                    });
                }

                if ui
                    .add_enabled(
                        snap.online && !bench_busy,
                        egui::Button::new(if bench_busy {
                            "Verifying L4 & QBox..."
                        } else {
                            "Run live L4 & QBox verify"
                        }),
                    )
                    .clicked()
                {
                    let body = json!({
                        "tokens": self.hkv_bench_tokens,
                        "direct_io": self.hkv_direct_io,
                        "prefer_gpu": self.hkv_prefer_gpu,
                        "keep_session": true,
                    });
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "HorizonKV Live L4 Verification".into(),
                        path: "/v1/rustmesh/horizon-kv/bench".into(),
                        body,
                        headers: vec![],
                    });
                }

                if ui
                    .add_enabled(
                        snap.online && !tq_busy,
                        egui::Button::new(if tq_busy {
                            "Benchmarking TurboQuant..."
                        } else {
                            "Run TurboQuant 3/4-bit KV bench"
                        }),
                    )
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "TurboQuant 3/4-Bit PolarQuant + QJL Bench".into(),
                        path: "/v1/rustmesh/horizon-kv/turboquant-bench".into(),
                        body: json!({ "tokens": 4096, "head_dim": 128 }),
                        headers: vec![],
                    });
                }

                if ui
                    .add_enabled(
                        snap.online && !rpc_bench_busy,
                        egui::Button::new(if rpc_bench_busy {
                            "Benchmarking QUIC RPC..."
                        } else {
                            "Verify compressed QUIC RPC"
                        }),
                    )
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Compressed QUIC RPC Wire Codec Bench".into(),
                        path: "/v1/rustmesh/mesh/compressed-rpc/bench".into(),
                        body: json!({ "tensor_kib": 512 }),
                        headers: vec![],
                    });
                }

                if ui
                    .add_enabled(
                        snap.online && !kv_save_busy,
                        egui::Button::new(if kv_save_busy {
                            "Saving KV slot..."
                        } else {
                            "Snapshot active KV session"
                        }),
                    )
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Save Multi-Turn KV Session".into(),
                        path: "/v1/rustmesh/kv-sessions/save".into(),
                        body: json!({ "session_id": "studio-active-slot", "slot_id": 0 }),
                        headers: vec![],
                    });
                }

                if ui
                    .add_enabled(
                        snap.online && !kv_restore_busy && kv_slot_cnt > 0,
                        egui::Button::new(if kv_restore_busy {
                            "Restoring KV slot..."
                        } else {
                            "Cold-resume KV session"
                        }),
                    )
                    .clicked()
                {
                    self.backend.dispatch(StudioAction::PostJson {
                        label: "Cold-Resume Multi-Turn KV Session".into(),
                        path: "/v1/rustmesh/kv-sessions/restore".into(),
                        body: json!({ "session_id": "studio-active-slot", "slot_id": 0 }),
                        headers: vec![],
                    });
                }
            });

            if let Some(plan) = hkv.get("last_plan").filter(|v| v.is_object()) {
                ui.add_space(6.0);
                let stock_gib = plan.get("stock_full_kv_gib").and_then(Value::as_f64).unwrap_or(0.0);
                let active_mib = plan
                    .get("horizon_total_active_gpu_kv_mib")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let ratio_x = plan
                    .get("vram_compression_ratio_x")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                let nvme_gib = plan
                    .get("nvme_l4_archive_gib")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let reload_ms = plan
                    .get("estimated_cold_resume_ms")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let rationale = plan.get("rationale").and_then(Value::as_str).unwrap_or("");
                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(9))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            badge(ui, &format!("Stock: {stock_gib:.2} GiB"), TEXT_MUTED);
                            badge(ui, &format!("HorizonKV GPU: {active_mib:.1} MiB ({ratio_x:.0}x smaller)"), STATE_OK);
                            badge(ui, &format!("NVMe L4: {nvme_gib:.2} GiB · ~{reload_ms:.0} ms resume"), TEXT_MUTED);
                        });
                        if !rationale.is_empty() {
                            ui.add_space(3.0);
                            ui.add(egui::Label::new(RichText::new(rationale).color(TEXT_MUTED).size(11.0)).wrap());
                        }
                    });
            }

            if let Some(rec) = hkv.get("last_bench").filter(|v| v.is_object()) {
                ui.add_space(6.0);
                let ok = rec.get("ok").and_then(Value::as_bool).unwrap_or(false);
                let toks = rec.get("tokens_archived").and_then(Value::as_u64).unwrap_or(0);
                let recall = rec.get("recall_pct").and_then(Value::as_f64).unwrap_or(0.0);
                let viol = rec.get("soundness_violations").and_then(Value::as_u64).unwrap_or(0);
                let qbox_us = rec.get("avg_qbox_score_us").and_then(Value::as_f64).unwrap_or(0.0);
                let resume_ms = rec.get("cold_resume_ms").and_then(Value::as_f64).unwrap_or(0.0);
                let mb_s = rec.get("archive_write_mb_s").and_then(Value::as_f64).unwrap_or(0.0);
                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(9))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            badge(
                                ui,
                                if ok { "L4 VERIFY PASS" } else { "L4 VERIFY FAIL" },
                                if ok { STATE_OK } else { BRAND_AMBER },
                            );
                            badge(ui, &format!("{toks} tok · {recall:.1}% recall · {viol} violations"), TEXT_PRIMARY);
                            badge(ui, &format!("QBox {qbox_us:.1} us · Resume {resume_ms:.1} ms · Write {mb_s:.0} MB/s"), TEXT_MUTED);
                        });
                    });
            }

            ui.add_space(6.0);
            if let Some(tq) = hkv.get("last_turboquant_bench").filter(|v| v.is_object()) {
                let tq_ok = tq.get("ok").and_then(Value::as_bool).unwrap_or(false);
                let tq_toks = tq
                    .get("tokens_benchmarked")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let tq_backend = tq
                    .get("accelerator_backend")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("rust_rayon_simd");
                let fp16_mib = tq.get("fp16_mib").and_then(Value::as_f64).unwrap_or(0.0);
                let comp_mib = tq
                    .get("compressed_mib")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let saved_mib = tq
                    .get("fp16_mib_saved")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let speedup_x = tq
                    .get("gpu_speedup_x")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                let profiles = tq.get("profiles").and_then(Value::as_array);
                let p3_ratio = profiles
                    .and_then(|arr| arr.first())
                    .and_then(|p| p.get("compression_ratio_vs_fp16"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let t4 = profiles.and_then(|arr| arr.get(3));
                let t4_cos = t4
                    .and_then(|p| p.get("mean_cosine_similarity"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let t4_recall = t4
                    .and_then(|p| p.get("top1_needle_recall_pct"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let kernel_is_gpu =
                    tq_backend.contains("cuda") || tq_backend.contains("metal");

                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(9))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            badge(
                                ui,
                                if tq_ok { "TURBOQUANT KV" } else { "TURBOQUANT FAIL" },
                                if tq_ok { STATE_OK } else { BRAND_AMBER },
                            );
                            badge(
                                ui,
                                &tq_backend.to_ascii_uppercase(),
                                if kernel_is_gpu { STATE_OK } else { TEXT_MUTED },
                            );
                            if p3_ratio > 0.0 {
                                badge(ui, &format!("Polar3 {p3_ratio:.2}x vs FP16"), BRAND_COPPER);
                            }
                            if t4_cos > 0.0 {
                                badge(
                                    ui,
                                    &format!("Turbo4+QJL cos {t4_cos:.4} · {t4_recall:.0}% recall"),
                                    TEXT_PRIMARY,
                                );
                            }
                            if speedup_x > 1.0 {
                                badge(ui, &format!("GPU {speedup_x:.2}x vs CPU"), STATE_OK);
                            }
                        });
                        if fp16_mib > 0.0 {
                            ui.add_space(5.0);
                            let bar_w = ui.available_width().max(180.0);
                            let (bar_rect, _) = ui.allocate_exact_size(
                                egui::vec2(bar_w, 12.0),
                                egui::Sense::hover(),
                            );
                            let p = ui.painter_at(bar_rect);
                            p.rect_filled(bar_rect, CornerRadius::same(5), BG_CANVAS);
                            let comp_frac = (comp_mib / fp16_mib).clamp(0.0, 1.0) as f32;
                            let w_comp = (bar_w * comp_frac).max(0.0);
                            let w_saved = (bar_w - w_comp).max(0.0);
                            if w_comp > 0.5 {
                                p.rect_filled(
                                    egui::Rect::from_min_size(
                                        bar_rect.min,
                                        egui::vec2(w_comp, bar_rect.height()),
                                    ),
                                    CornerRadius::same(4),
                                    BRAND_COPPER,
                                );
                            }
                            if w_saved > 0.5 {
                                p.rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(bar_rect.left() + w_comp, bar_rect.top()),
                                        egui::vec2(w_saved, bar_rect.height()),
                                    ),
                                    CornerRadius::same(4),
                                    STATE_OK,
                                );
                            }
                            ui.add_space(3.0);
                            let saved_pct = ((saved_mib / fp16_mib) * 100.0).clamp(0.0, 100.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!("Compressed KV: {comp_mib:.3} MiB"))
                                        .color(BRAND_COPPER)
                                        .size(10.5)
                                        .strong(),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "·  FP16 Saved: {saved_mib:.3} MiB ({saved_pct:.1}% reduction from {fp16_mib:.3} MiB across {tq_toks} tok)"
                                    ))
                                    .color(STATE_OK)
                                    .size(10.5)
                                    .strong(),
                                );
                            });
                        }
                    });
            } else {
                ui.label(
                    RichText::new(
                        "Run TurboQuant bench above to measure live FP16 -> 3/4-bit KV savings and GPU speedup",
                    )
                    .color(TEXT_DIM)
                    .size(11.0),
                );
            }

            if let Some(sessions) = hkv.get("sessions").and_then(Value::as_array) {
                if !sessions.is_empty() {
                    ui.add_space(6.0);
                    for s in sessions.iter().take(5) {
                        let sid = s.get("session_id").and_then(Value::as_str).unwrap_or("");
                        let toks = s.get("total_tokens").and_then(Value::as_u64).unwrap_or(0);
                        let blk_b = s.get("blk_bytes").and_then(Value::as_u64).unwrap_or(0);
                        let box_b = s.get("box_bytes").and_then(Value::as_u64).unwrap_or(0);
                        let mib = (blk_b + box_b) as f64 / (1024.0 * 1024.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("{sid}  ·  {toks} tok  ·  {mib:.2} MiB NVMe"))
                                    .monospace()
                                    .color(TEXT_MUTED)
                                    .size(10.5),
                            );
                            if !sid.is_empty() && ui.small_button("Delete").clicked() {
                                self.backend.dispatch(StudioAction::PostJson {
                                    label: format!("Delete HorizonKV session {sid}"),
                                    path: "/v1/rustmesh/horizon-kv/sessions/delete".into(),
                                    body: json!({ "session_id": sid }),
                                    headers: vec![],
                                });
                            }
                        });
                    }
                }
            }
        });
    }
}
