use super::*;

#[test]
fn invalid_layout_cannot_authorise_an_rpc_launch() {
    let plan = plan_model_split(
        &[],
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("Cargo.toml")
            .as_path(),
        1.0,
        SplitPolicy::default(),
        &SplitWorkload::default(),
    );
    assert!(!plan.ok && !plan.fits_in_selected_vram && plan.layout.is_none());
    assert!(plan.rpc_peers_ordered.is_empty());
}

fn inventory() -> Vec<NodeSplitCandidate> {
    let mut nodes: Vec<NodeSplitCandidate> =
        serde_json::from_str(&std::env::var("RUSTMESH_TEST_FLEET").unwrap()).unwrap();
    for node in &mut nodes {
        if node.is_hub && node.mem_bandwidth_gbps == 0.0 {
            let cls = rustmesh_hw::classify_accelerator(
                &node.gpu_model,
                (node.total_vram_gib * 1024.) as u64,
                &node.os_family,
            );
            let metrics = rustmesh_hw::estimate_hardware_performance(
                cls,
                &node.gpu_model,
                (node.total_vram_gib * 1024.) as u64,
                &node.os_family,
            );
            node.mem_bandwidth_gbps = metrics.mem_bandwidth_gbps;
            node.fp16_tflops = metrics.fp16_tflops;
        }
    }
    nodes
}

#[test]
#[ignore = "requires real GGUF directories and verified object lengths from the same revision"]
fn published_shards() {
    let nodes = inventory();
    let workload = match std::env::var("RUSTMESH_TEST_WORKLOAD") {
        Ok(json) => serde_json::from_str::<SplitWorkload>(&json).unwrap(),
        Err(std::env::VarError::NotPresent) => SplitWorkload {
            cooperative: true,
            ..Default::default()
        },
        Err(e) => panic!("invalid workload: {e}"),
    };
    let free_gib = rustmesh_hw::detect_host_free_ram_mib() as f64 / 1024.;
    let captures: Vec<Vec<(std::path::PathBuf, u64)>> =
        serde_json::from_str(&std::env::var("RUSTMESH_GGUF_DIRECTORIES").unwrap()).unwrap();
    assert!(!captures.is_empty());
    for (index, capture) in captures.into_iter().enumerate() {
        let (paths, sizes): (Vec<_>, Vec<_>) = capture.into_iter().unzip();
        let layout = gguf::parse_shards(&paths, Some(&sizes))
            .unwrap_or_else(|e| panic!("capture {index}: {e}"));
        if paths.len() > 1 {
            let last = paths.len() - 1;
            assert!(gguf::parse_shards(&paths[..last], Some(&sizes[..last])).is_err());
        }
        assert!(layout
            .blocks
            .iter()
            .all(|b| !b.specialised_attention || b.kv_elements != Some(0)));
        let total = sizes.iter().sum::<u64>() as f64 / profile::GIB;
        let mut plan = profile::plan_layout(
            &nodes,
            Ok(layout.into()),
            total,
            SplitPolicy::default(),
            &workload,
        );
        plan.check_host_memory(free_gib);
        let l = plan.layout.as_ref().unwrap();
        println!("{} shards={} elements={} GiB={total:.3} weights={:.3} host={:.3} residual={} specialised={} state_estimates={} admitted={} free_gib={free_gib:.3} host_layers={} ends={:?} wan_gib={:.3}",
            l.architecture,paths.len(),l.tensor_elements,l.weights_gib,l.input_host_gib,l.residual_streams,
            l.specialised_attention_blocks,l.estimated_state_blocks,plan.ok,l.host_layers,l.ends,l.wan_weight_gib);
        if plan.ok {
            verify_plan(&plan);
        }
        if l.specialised_attention_blocks > 0 && l.estimated_state_blocks > 0 {
            assert!(!plan.ok && plan.stages.is_empty());
        }
    }
}

#[test]
#[ignore = "requires an installed model and a current authenticated device inventory"]
fn current_placement() {
    let nodes = inventory();
    let path = std::path::PathBuf::from(std::env::var_os("RUSTMESH_TEST_GGUF").unwrap());
    let work: SplitWorkload =
        serde_json::from_str(&std::env::var("RUSTMESH_TEST_WORKLOAD").unwrap()).unwrap();
    let policy =
        SplitPolicy::from_str_lossy(&std::env::var("RUSTMESH_TEST_POLICY").unwrap_or_default());
    let size = crate::total_gguf_model_bytes(&path) as f64 / profile::GIB;
    let mut plan = plan_model_split(&nodes, &path, size, policy, &work);
    plan.check_host_memory(rustmesh_hw::detect_host_free_ram_mib() as f64 / 1024.);
    let l = plan.layout.as_ref().unwrap();
    if plan.ok {
        verify_plan(&plan);
    }
    // Do not echo machine IDs, paths or RPC endpoints.
    let order = plan
        .stages
        .iter()
        .map(|stage| {
            nodes
                .iter()
                .position(|n| n.node_id == stage.node_id)
                .unwrap()
        })
        .collect::<Vec<_>>();
    println!(
        "PLACEMENT {}",
        serde_json::json!({
            "ok":plan.ok,"order":order,"ends":l.ends,"tensor_split":plan.rpc_first_tensor_split,
            "budget":l.stage_budget_gib,"required":plan.stages.iter().map(|s|s.assigned_gib).collect::<Vec<_>>(),
            "weights":l.stage_weights_gib,"wan_gib":l.wan_weight_gib,"elements":l.tensor_elements,
            "positions":l.positions,"host_layers":l.host_layers,"rationale":plan.rationale
        })
    );
    assert!(plan.ok, "{}", plan.rationale);
}

fn engine_ends(plan: &TrafficAwareSplitPlan, n: usize) -> Vec<usize> {
    // llama.cpp assigns position i to the first normalised prefix strictly above i / n.
    let weights: Vec<f32> = plan
        .rpc_first_tensor_split
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let total: f32 = weights.iter().sum();
    let mut prefix = 0.0f32;
    weights
        .into_iter()
        .map(|weight| {
            prefix += weight;
            (0..n)
                .take_while(|&i| (i as f32 / n as f32) < prefix / total)
                .count()
        })
        .collect()
}

fn verify_plan(plan: &TrafficAwareSplitPlan) {
    let l = plan.layout.as_ref().unwrap();
    let ends = engine_ends(plan, l.positions - l.host_layers)
        .into_iter()
        .map(|end| l.host_layers + end)
        .collect::<Vec<_>>();
    assert_eq!(l.ends, ends);
    assert!(plan.host_ram_spill_gib * profile::GIB <= l.workload.max_host_layer_bytes as f64);
    assert_eq!(l.ends.last(), Some(&l.positions));
    assert_eq!(plan.stages.len(), l.ends.len());
    let mut previous = l.host_layers;
    let mut total = 0.0;
    for (i, s) in plan.stages.iter().enumerate() {
        assert!(l.ends[i] > previous);
        assert!(previous < l.positions - 1 - l.nextn_blocks || l.ends[i] == l.positions);
        assert!(l.stage_weights_gib[i] > 0.0);
        previous = l.ends[i];
        assert!(s.assigned_gib <= l.stage_budget_gib[i]);
        if s.is_wan && l.workload.max_wan_weight_bytes > 0 {
            assert!(
                l.stage_weights_gib[i] * profile::GIB <= l.workload.max_wan_weight_bytes as f64
            );
        }
        assert!((s.assigned_gib - l.stage_weights_gib[i] - l.stage_reserves_gib[i]).abs() < 1e-8);
        total += s.assigned_gib;
        if i < plan.rpc_peers_ordered.len() {
            assert_eq!(s.rpc_endpoint.as_ref(), Some(&plan.rpc_peers_ordered[i]));
        } else {
            assert!(s.is_hub);
        }
    }
    assert!((plan.required_vram_gib - total).abs() < 1e-8);
    assert!((l.stage_weights_gib.iter().sum::<f64>() - l.weights_gib).abs() < 1e-8);
    assert!(!plan.rationale.contains("tok/s"));
}

#[test]
#[ignore = "requires installed GGUF paths and a recorded candidate inventory, never contacts peers"]
fn replay_installed_gguf_splits() {
    // Keep hardware estimates identical to current_placement and the daemon
    // when the live inventory does not include hub bandwidth.
    let nodes = inventory();
    let paths = std::env::var_os("RUSTMESH_TEST_GGUF").unwrap();
    let mut accepted = 0;
    for file in std::env::split_paths(&paths) {
        let layout = gguf::read_layout(&file).unwrap();
        let size = crate::total_gguf_model_bytes(&file) as f64 / profile::GIB;
        let base = SplitWorkload {
            cooperative: true,
            ..Default::default()
        };
        let old = plan_traffic_aware_split(
            &nodes,
            size,
            estimate_kv_and_graph_overhead_gib(
                size,
                base.context_tokens,
                base.parallel_slots,
                base.kv_bits,
            ),
            SplitPolicy::AutoTrafficAware,
        );
        let geometry = profile::Geometry::new(&layout, &base);
        if let Some(bytes) = geometry.logit_bytes {
            assert!(bytes > 0 && bytes % 4 == 0);
            println!("Output vector {bytes} bytes");
        }
        if layout.nextn_blocks > 0 {
            let mut drafting = base.clone();
            drafting.load_mtp = true;
            let mtp = profile::Geometry::new(&layout, &drafting);
            let output = layout.blocks.len() - 1;
            let trunk = output - layout.nextn_blocks;
            for prefix in [
                &geometry.weights,
                &geometry.state,
                &geometry.active,
                &geometry.operations,
                &geometry.cache_reads,
            ] {
                assert_eq!(prefix[trunk], prefix[output]);
            }
            assert_eq!(geometry.weights.len(), mtp.weights.len());
            assert!(geometry.weights[output + 1] > geometry.weights[trunk]);
            assert!(mtp.weights[output] > mtp.weights[trunk]);
            println!(
                "NextN slots={} stored={:.3} GiB",
                layout.nextn_blocks,
                (mtp.weights[output] - mtp.weights[trunk]) / profile::GIB
            );
        }
        let mut old_wan = 0.0;
        let mut old_over_gib = 0.0f64;
        if !old.rpc_first_tensor_split.is_empty() {
            let mut start = 0;
            for (stage, end) in old
                .stages
                .iter()
                .zip(engine_ends(&old, layout.blocks.len()))
            {
                let device = nodes.iter().find(|c| c.node_id == stage.node_id).unwrap();
                let budget = device.safe_vram_gib * SAFE_VRAM_UTILIZATION_RATIO;
                old_over_gib =
                    old_over_gib.max(geometry.resident(start, end) / profile::GIB - budget);
                if stage.is_wan {
                    old_wan += (geometry.weights[end] - geometry.weights[start]) / profile::GIB;
                }
                start = end;
            }
        }
        println!(
            "{} {:.2} GiB · {} positions · experts {}/{} · old fit={} WAN={old_wan:.3} count={} peak excess={old_over_gib:.3} GiB",
            layout.architecture, size, layout.blocks.len(), layout.experts_used, layout.experts,
            old.fits_in_selected_vram, old.stages.iter().filter(|s|s.is_wan).count(),
        );
        for goal in [
            SplitGoal::Auto,
            SplitGoal::Capacity,
            SplitGoal::Interactive,
            SplitGoal::Prefill,
            SplitGoal::Throughput,
        ] {
            let w = SplitWorkload {
                goal,
                ..base.clone()
            };
            let plan = plan_model_split(&nodes, &file, size, SplitPolicy::AutoTrafficAware, &w);
            if plan.ok {
                verify_plan(&plan);
                assert!(plan.stages.len() >= 2 && !plan.rpc_peers_ordered.is_empty());
                if plan.layout.as_ref().unwrap().input_host_gib > 0.0 {
                    let mut constrained = plan.clone();
                    constrained.check_host_memory(0.0);
                    assert!(!constrained.ok);
                }
                let l = plan.layout.as_ref().unwrap();
                println!("  {goal:?} WAN={:.3} unknown_links={} state={:.3} estimated_blocks={} cuts={:?}",l.wan_weight_gib,l.missing_link_rates,l.kv_and_state_gib,l.estimated_state_blocks,l.ends);
                accepted += 1;
            } else {
                assert!(!plan.fits_in_selected_vram && plan.stages.is_empty());
                println!("  {goal:?} {}", plan.rationale);
            }
        }
        for policy in [SplitPolicy::LanOnly, SplitPolicy::IncludeWanPool] {
            let plan = plan_model_split(&nodes, &file, size, policy, &base);
            if plan.ok {
                verify_plan(&plan);
                if policy == SplitPolicy::LanOnly {
                    assert!(!plan.uses_wan_peers);
                } else {
                    assert_eq!(
                        plan.stages.len(),
                        plan.all_node_scores.iter().filter(|s| s.eligible).count()
                    );
                }
            }
            println!("  {policy:?} fit={}", plan.ok);
        }
        // Reuse only recorded devices and metrics. These are counterfactual
        // equipment subsets of one capture, not additional live networks.
        if nodes.len() <= 6 {
            let mut tried = 0;
            let mut fit = 0;
            let mut remote_only = 0;
            for mask in 0..1usize << nodes.len() {
                if mask.count_ones() < 2 {
                    continue;
                }
                let subset: Vec<_> = nodes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, c)| c.clone())
                    .collect();
                let plan = plan_model_split(&subset, &file, size, SplitPolicy::default(), &base);
                tried += 1;
                if plan.ok {
                    verify_plan(&plan);
                    assert!(plan.stages.len() >= 2);
                    fit += 1;
                    remote_only += usize::from(!plan.stages.iter().any(|s| s.is_hub));
                } else {
                    assert!(plan.stages.is_empty());
                }
            }
            println!("  Device subsets {fit}/{tried} fit including {remote_only} remote-only");
        }
        let impossible = SplitWorkload {
            extra_device_bytes: u64::MAX,
            ..base.clone()
        };
        assert!(!plan_model_split(&nodes, &file, size, SplitPolicy::default(), &impossible).ok);
        let longer = SplitWorkload {
            context_tokens: base.context_tokens * 2,
            kv_bits: 16,
            ..base.clone()
        };
        let state = |w| {
            plan_model_split(&nodes, &file, size, SplitPolicy::default(), w)
                .layout
                .unwrap()
                .kv_and_state_gib
        };
        assert!(state(&longer) >= state(&base));
    }
    assert!(accepted > 0);
}
