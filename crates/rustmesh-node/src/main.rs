//! rustmesh-node: Single-Binary Battle-Tested Compute Node Agent (Windows / Linux / macOS).
//!
//! Modular layout:
//! - probe/: NVIDIA / AMD ROCm & Strix Halo / Intel Arc / Apple Silicon / PCIe / NIC telemetry probing
//! - local_engines.rs: Loopback-only `rpc-server` & `llama-server` RAII supervisors + speed-hack env injection
//! - inventory.rs: Deep chassis/BIOS/RAM/SSD inventory & hardware bottleneck scanner
//! - cleanroom.rs & script_ops/: Cross-OS installer, USB kit builder, FreeToken stress tester, and clean-room exporter
//! - quic_join_session.rs, quic_ctrl_handlers.rs, quic_shard_and_ota.rs: Mutual-Ed25519 QUIC session & OTA runtime

mod cleanroom;
mod cli_bench_and_connect;
mod cli_subcommands;
mod doctor;
mod engine_cli;
mod hardening;
mod inventory;
mod local_engines;
mod probe;
mod quic_ctrl_handlers;
mod quic_join_session;
mod quic_shard_and_ota;
mod script_ops;
mod telemetry_bundle;
mod upstream;

use std::path::Path;

#[cfg(test)]
use rustmesh_net::{now_epoch_s, MeshJoinTicket, MeshNodeIdentity};
#[cfg(test)]
use serde_json::json;

use crate::doctor::{build_local_doctor_report, print_local_doctor_report};
#[cfg(test)]
use crate::hardening::{keep_system_awake_tick, probe_disk_free_gb};
#[cfg(test)]
use crate::probe::{describe_link_diagnostic, probe_local_hardware};
#[cfg(test)]
use crate::quic_join_session::filter_verified_beacon_hub_addrs;

pub(crate) fn read_tickets_from_file(path: &Path) -> Result<Vec<String>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed reading ticket file '{}': {e}", path.display()))?;
    let tickets: Vec<String> = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#') && line.starts_with("rustmesh1:"))
        .map(str::to_string)
        .collect();
    if tickets.is_empty() {
        return Err(format!(
            "No valid 'rustmesh1:...' ticket line found in '{}'.",
            path.display()
        ));
    }
    Ok(tickets)
}

pub(crate) fn read_ticket_from_file(path: &Path) -> Result<String, String> {
    read_tickets_from_file(path)?
        .into_iter()
        .next()
        .ok_or_else(|| format!("No ticket found in '{}'.", path.display()))
}


fn usage_text() -> String {
    format!(
        "rustmesh-node v{}: Battle-Tested Rust Compute Node Agent (Windows / Linux / macOS)\n\
         Commands:\n\
           rustmesh-node doctor [--json]\n\
           rustmesh-node telemetry-bundle [--out <dir>] [--daemon 127.0.0.1:11435] [--concurrency 100] [--model <alias>] [--run-inference] [--json]\n\
           rustmesh-node telemetry-analyze [--dir <path>] [--hours <N>] [--out <report.md|json>] [--json]\n\
           rustmesh-node mcp-server [--url http://127.0.0.1:11435] [--token <api-key>] [--read-only]\n\
           rustmesh-node probe [--max-vram-pct 85]\n\
           rustmesh-node tune [--gpu \"<name>\"] [--vram-mib 8192] [--os windows|linux|macos] [--json]\n\
           rustmesh-node moe-plan --model <gguf-or-id> [--top-k 8 --weight-gb 142.0 --total-params-b 284 --active-params-b 21] [--usable-vram-gb 20.4] [--free-ram-gb 156] [--context 131072] [--json]\n\
           rustmesh-node upstream-check [--json]\n\
           rustmesh-node engine [status|check|upgrade] [--version latest|b13360] [--backend auto|cuda|vulkan|rocm|metal|cpu] [--dir <path>] [--include-cudart] [--dry-run] [--stage-only] [--json]\n\
           rustmesh-node audit [--max-vram-pct 85] [--json]\n\
           rustmesh-node inventory\n\
           rustmesh-node harden [--check]\n\
           rustmesh-node bench [--concurrency 100] [--daemon 127.0.0.1:11435] [--model rustmesh-auto] [--stream | --control-plane]\n\
           rustmesh-node eval-fixer [--tier smoke_24|fast_60|release_240] [--trials 1..3] [--daemon 127.0.0.1:11435]\n\
           rustmesh-node discover [--timeout-secs 4]\n\
           rustmesh-node hash <path-to-model.gguf>\n\
           rustmesh-node pull-shard <rustmesh1:ticket | --ticket-file join-ticket.txt> <file-name> <dest-path>\n\
           rustmesh-node repo-audit [root-path]\n\
           rustmesh-node sbom [--cargo-lock Cargo.lock] [--artifacts-dir target/release] [--out sbom.cdx.json] [--json]\n\
           rustmesh-node sign-release [--keygen] [--sign] [--verify RELEASE_PROVENANCE.json] [--windows-sign --cert-sha1 <hex>] [--macos-notarize --apple-identity <id>] [--json]\n\
           rustmesh-node export-cleanroom [--dest <dir>] [--repo-url <url>] [--copyright-holder <name>] [--init-git | --sync-existing] [--json]\n\
           rustmesh-node fixer-setup [--download] [--size 1.7b|4b|8b] [--enable] [--gguf-url <url>] [--fallback-url <url>] [--include-lora] [--use-model <id>] [--export-training-kit <dir>] [--json]\n\
           rustmesh-node install [--source-dir <dir>] [--install-dir <dir>] [--desktop-shortcut] [--uninstall] [--dry-run] [--json]\n\
           rustmesh-node package-macos-app [--source-dir <dir>] [--out <dir>] [--apple-identity <id>] [--json]\n\
           rustmesh-node build-usb-kit [--dest <dir>] [--hub 127.0.0.1:11435] [--include-hub-app] [--json]\n\
           rustmesh-node freetoken-stress [--daemon 127.0.0.1:11435] [--requests 320] [--concurrency 48] [--live-upstream <url> | --allow-local-simulator] [--model <alias>] [--json]\n\
           rustmesh-node horizon-kv [plan|bench|turboquant-bench|sessions] [--tokens 65536] [--context 1048576] [--model <gguf>] [--buffered] [--cpu-only] [--keep-session] [--json]\n\
           rustmesh-node soak-runner [--hours 4 | --minutes 30 | --seconds 120] [--daemon 127.0.0.1:11435] [--hkv-tokens 32768] [--out <report.json>] [--json]\n\
           rustmesh-node apple-silicon-stress [--json]\n\
           rustmesh-node verify-remote --host <ip> [--port 22] [--user <user>] [--os macos|linux] [--ssh-key <path>] [--password-env <ENV_VAR>] [--pull-releases-dir <dir>] [--with-freetoken] [--dry-run] [--json]\n\
           rustmesh-node chaos-gauntlet [--scenarios 1000]\n\
           rustmesh-node operator-benchmark [--scenarios 2000]\n\
           rustmesh-node operator-dataset [--out <dir>] [--per-class-train 120] [--json]\n\
           rustmesh-node operator-llm-bench [--url http://127.0.0.1:11435/v1] [--model <name|auto>] [--tier smoke_24|fast_60|release_240] [--trials 2] [--samples-per-class 3] [--json]\n\
           rustmesh-node thinking-stress [--scenarios 220]\n\
           rustmesh-node connect [codex|opencode|cursor|all] [--url http://127.0.0.1:11435] [--model rustmesh-auto] [--check] [--write] [--json]\n\
           rustmesh-node join <rustmesh1:ticket | --ticket-file join-ticket.txt | --code 123-456 --hub ip:11436 --pin hex16> [--max-vram-pct 85] [--rpc-port 50052] [--start-rpc] [--openai-port 1234 | --auto-openai] [--install-autostart] [--foreground] [--reconnect] [--name <alias>]\n\
           rustmesh-node listen [--bind 0.0.0.0:11437] --allow-hub-pubkey <64-hex> [--node-id <id>] [--max-vram-pct 85] [--rpc-port 50052] [--start-rpc] [--openai-port 1234 | --auto-openai] [--print-cert-pin]",
        env!("CARGO_PKG_VERSION")
    )
}

fn print_usage() {
    eprintln!("{}", usage_text());
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "doctor" => {
            let as_json = args.iter().any(|a| a == "--json");
            let report = build_local_doctor_report();
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_local_doctor_report(&report);
            }
        }
        "telemetry-bundle" => {
            let doctor_val = serde_json::to_value(build_local_doctor_report())?;
            telemetry_bundle::run_telemetry_bundle_cli(&args[1..], doctor_val).await?;
        }
        "telemetry-analyze" => {
            script_ops::telemetry_analyze::run_telemetry_analyze_cli(&args[1..])?;
        }
        "mcp-server" => {
            script_ops::mcp_server::run_mcp_server_cli(&args[1..])?;
        }
        "export-cleanroom" => {
            script_ops::cleanroom_export::run_export_cleanroom_cli(&args[1..])?;
        }
        "fixer-setup" => {
            script_ops::fixer_setup::run_fixer_setup_cli(&args[1..]).await?;
        }
        "sbom" => {
            script_ops::sbom::run_sbom_cli(&args[1..])?;
        }
        "sign-release" => {
            script_ops::sign_release::run_sign_release_cli(&args[1..])?;
        }
        "install" => {
            script_ops::installer::run_cross_os_install_cli(&args[1..])?;
        }
        "package-macos-app" => {
            script_ops::macos_bundle::run_package_macos_app_cli(&args[1..])?;
        }
        "build-usb-kit" => {
            script_ops::usb_kit::run_build_usb_kit_cli(&args[1..])?;
        }
        "freetoken-stress" => {
            script_ops::freetoken_stress::run_freetoken_stress_cli(&args[1..]).await?;
        }
        "horizon-kv" => {
            script_ops::horizon_kv_cli::run_horizon_kv_cli(&args[1..])?;
        }
        "soak-runner" => {
            script_ops::soak_runner::run_soak_runner_cli(&args[1..]).await?;
        }
        "apple-silicon-stress" => {
            script_ops::apple_silicon_stress::run_apple_silicon_stress_cli(&args[1..])?;
        }
        "verify-remote" => {
            script_ops::remote_verify::run_verify_remote_cli(&args[1..])?;
        }
        "join" => {
            quic_join_session::run_join_cli(&args).await?;
        }
        "--version" | "-V" | "version" => {
            println!("rustmesh-node {}", env!("CARGO_PKG_VERSION"));
        }
        "listen" => {
            quic_join_session::run_listen_cli(&args).await?;
        }
        other => {
            if !cli_subcommands::dispatch_primary_subcommand(other, &args).await?
                && !cli_bench_and_connect::dispatch_bench_and_mesh_subcommand(other, &args).await?
            {
                print_usage();
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod usage_tests {
    use super::usage_text;

    #[test]
    fn usage_lists_bench_eval_fixer_harden_and_accurate_moe_and_fixer_flags() {
        let u = usage_text();
        assert!(u.contains("rustmesh-node bench "));
        assert!(u.contains("rustmesh-node eval-fixer "));
        assert!(u.contains("rustmesh-node harden "));
        assert!(u.contains("rustmesh-node moe-plan --model "));
        assert!(u.contains("--top-k"));
        assert!(u.contains("rustmesh-node fixer-setup [--download] [--size 1.7b|4b|8b] [--enable] [--gguf-url <url>] [--fallback-url <url>]"));
        assert!(u.contains("rustmesh-node connect [codex|opencode|cursor|all]"));
    }
}

#[cfg(test)]
mod tests;