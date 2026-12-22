//! `rustmesh-node telemetry-analyze`: 100% offline flight-recorder & log weakness analyser.
//!
//! Runs with zero daemon or network dependency so operators can audit rotated JSONL telemetry,
//! daemon/node logs, and worker stderr logs anytime to spot bottlenecks, drops, and tuning wins.

use std::path::PathBuf;

use rustmesh_core::{analyze_offline_telemetry, discover_default_telemetry_roots};

use super::{flag_value, has_flag};

pub fn run_telemetry_analyze_cli(args: &[String]) -> Result<(), String> {
    let as_json = has_flag(args, "--json");
    let since_hours = flag_value(args, "--hours").and_then(|v| v.parse::<u64>().ok());
    let out_file = flag_value(args, "--out").map(PathBuf::from);

    let mut roots: Vec<PathBuf> = Vec::new();
    for pair in args.windows(2) {
        if pair[0] == "--dir" {
            let p = PathBuf::from(pair[1].trim());
            if !p.as_os_str().is_empty() {
                roots.push(p);
            }
        }
    }
    if roots.is_empty() {
        roots = discover_default_telemetry_roots();
    }
    if roots.is_empty() {
        return Err(
            "No telemetry directories found. Pass `--dir <path>` to point at a RustMesh runtime/log directory."
                .to_string(),
        );
    }

    let report = analyze_offline_telemetry(&roots, since_hours);
    if let Some(dest) = out_file {
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating '{}': {e}", parent.display()))?;
        }
        let body = if dest
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            serde_json::to_string_pretty(&report)
                .map_err(|e| format!("Failed serializing JSON report: {e}"))?
        } else {
            report.render_markdown()
        };
        std::fs::write(&dest, body)
            .map_err(|e| format!("Failed writing report '{}': {e}", dest.display()))?;
        if !as_json {
            println!("Wrote offline telemetry report to {}", dest.display());
        }
    }

    if as_json {
        let pretty = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed serializing JSON report: {e}"))?;
        println!("{pretty}");
    } else {
        print!("{}", report.render_markdown());
    }
    Ok(())
}
