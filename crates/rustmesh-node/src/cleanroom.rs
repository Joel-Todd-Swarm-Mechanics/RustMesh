//! Pure-Rust Repository Hygiene & Safety Auditor (`rustmesh-node repo-audit`).
//!
//! Scans workspace crates (`crates/`), USB kit scripts (`usb-kit/`), documentation (`docs/`, root `.md`),
//! `.github/`, and `.gitignore` for:
//! 1. Production panic paths (`.unwrap()`, `.expect(`, `panic!(` outside `#[cfg(test)]`).
//! 2. Hardcoded local workstation paths, private keys, or personal identifiers (plus optional
//!    operator-supplied runtime patterns via `RUSTMESH_AUDIT_EXTRA_PATTERNS`).

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

pub fn run_cleanroom_repo_audit(root: &Path) -> Value {
    run_cleanroom_repo_audit_with_allowed_repo(root, None)
}

pub fn run_cleanroom_repo_audit_with_allowed_repo(
    root: &Path,
    allowed_repo_url: Option<&str>,
) -> Value {
    let mut rust_files = 0usize;
    let mut rust_lines = 0usize;
    let mut panic_hits: Vec<String> = Vec::new();
    let mut placeholder_hits: Vec<String> = Vec::new();
    let mut pii_hits: Vec<String> = Vec::new();
    let mut hardcode_hits: Vec<String> = Vec::new();
    let mut license_and_provenance_hits: Vec<String> = Vec::new();

    let allowed_repo_lower = allowed_repo_url
        .map(|u| u.trim().trim_end_matches('/').trim_end_matches(".git").to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let mut forbidden_tokens: Vec<(String, String)> = vec![
        ("c:\\users\\".into(), "hardcoded_user_profile_path".into()),
        ("d:\\users\\".into(), "hardcoded_user_profile_path".into()),
        ("e:\\users\\".into(), "hardcoded_user_profile_path".into()),
        ("e:\\codex".into(), "hardcoded_workstation_path".into()),
        ("e:\\appsdata".into(), "hardcoded_workstation_path".into()),
        ("/users/".into(), "hardcoded_macos_home_path".into()),
        ("/home/".into(), "hardcoded_linux_home_path".into()),
        ("-----begin private key-----".into(), "private_key_material".into()),
        ("-----begin openssh private key-----".into(), "private_key_material".into()),
        ("-----begin ec private key-----".into(), "private_key_material".into()),
        ("gen-lang-client-".into(), "hardcoded_gcp_project_id".into()),
        (format!("{}{}", "joe", "lt"), "personal_username".into()),
        (format!("{}{}", "tod", "dy"), "personal_username".into()),
        (format!("{}{}", "mesh", "borne"), "legacy_brand_trace".into()),
        (format!("{}{}", "mesh", "bourne"), "legacy_brand_trace".into()),
        (format!("{}{}", "jt", "5555"), "personal_github_account".into()),
        (format!("{}{}", "canb", "erra"), "hardcoded_personal_location".into()),
        (format!("{}{}", "canb", "-lab"), "hardcoded_personal_location".into()),
    ];
    let static_model_tokens: Vec<String> = vec![
        format!("{}/", "deepseek-ai"),
        format!("{}/", "unsloth"),
        format!("{}/", "orcarouter"),
        format!("{}/", "blackfrost-ai"),
        format!("{}/{}", "nvidia", "deepseek"),
        format!("{}/{}", "qwen", "qwen"),
        format!("{}/{}", "google", "gemma"),
        format!("{}/", "os-software"),
        format!("{}/", "fishaudio"),
        format!("{}/", "meta-llama"),
        format!("{}/", "huggingfacetb"),
        format!("{}-{}", "gpt", "5.6-luna"),
        format!("{}-{}", "gpt", "4o"),
        format!("{}-{}", "claude", "3.5"),
        format!("{}-{}", "claude", "4"),
        format!("{}-{}", "gemini", "2.5"),
        format!("{}-{}", "gemini", "3."),
        format!("{}-{}", "gemini", "4."),
        format!("{}{}", "llama3.3-", "70b"),
        format!("{}{}", "llama-3.3-", "70b"),
    ];
    let static_price_tokens: Vec<String> = vec![
        "approx_usd_low".into(),
        "approx_usd_high".into(),
        "approx_cost_usd".into(),
        "approx_aud".into(),
    ];
    if let Ok(extra_csv) = std::env::var("RUSTMESH_AUDIT_EXTRA_PATTERNS") {
        for raw in extra_csv.split(',') {
            let trimmed = raw.trim().to_ascii_lowercase();
            if !trimmed.is_empty() {
                forbidden_tokens.push((trimmed, "operator_custom_pattern".into()));
            }
        }
    }

    fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let p = e.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if matches!(
                name,
                "target" | ".git" | "node_modules" | "PRE_RELEASE_AUDIT_TRACKER.md"
            ) {
                continue;
            }
            if p.is_dir() {
                walk_files(&p, out);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }

    let mut targets = Vec::new();
    // In an exported clean-room directory (`authority/` absent), scan 100% of the destination tree (`P0-14`).
    // In the local development checkout (`authority/` present), scan the public surface allowlist.
    if root.join("authority").is_dir() {
        for sub in ["crates", "usb-kit", "docs", "deploy", ".github"] {
            walk_files(&root.join(sub), &mut targets);
        }
        for script_file in [
            "scripts/install.ps1",
            "scripts/install.sh",
            "scripts/Benchmark-MultiEndpointSplit.ps1",
            "scripts/train_rustmesh_operator_lora.py",
            "scripts/control_lib.py",
            "scripts/fleetctl.py",
            "scripts/lunactl.py",
            "scripts/luna_worker.py",
            "scripts/luna_reviewer.py",
            "scripts/Invoke-LunaTask.ps1",
        ] {
            let sp = root.join(script_file);
            if sp.is_file() {
                targets.push(sp);
            }
        }
        for root_file in [
            "Cargo.toml",
            "README.md",
            "AUTHORS.md",
            "CITATION.cff",
            "STATUS.md",
            "CONTRIBUTING.md",
            "GOVERNANCE.md",
            "SECURITY.md",
            "SUPPORT.md",
            "CODE_OF_CONDUCT.md",
            "DCO.md",
            "NOTICE",
            "Dockerfile",
            "server.json",
            ".gitignore",
        ] {
            let p = root.join(root_file);
            if p.is_file() {
                targets.push(p);
            }
        }
    } else {
        walk_files(root, &mut targets);
    }

    for path in targets {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let allowed_file = matches!(
            ext,
            "rs" | "html"
                | "md"
                | "txt"
                | "toml"
                | "ps1"
                | "sh"
                | "py"
                | "cmd"
                | "command"
                | "yml"
                | "yaml"
                | "svg"
                | "service"
                | "rb"
                | "json"
                | "cff"
        ) || matches!(
            fname,
            "NOTICE" | "LICENSE" | "Dockerfile" | ".gitignore" | ".gitattributes" | ".editorconfig"
        );
        if !allowed_file {
            continue;
        }
        let Ok(content) = std::fs::read_to_string(&path) else {
            continue;
        };
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .display()
            .to_string();
        let is_rs = ext == "rs";
        if is_rs {
            rust_files += 1;
            rust_lines += content.lines().count();
        }
        let norm_rel = rel.replace('\\', "/");
        // Only this tiny auditor module and cleanroom_export URL normalizer hold the generic scanner tokens.
        let is_self_auditor = norm_rel.ends_with("rustmesh-node/src/cleanroom.rs")
            || norm_rel.ends_with("rustmesh-node/src/script_ops/cleanroom_export.rs");
        // Policy documents explicitly name prohibited tools/licences (`Claude Code`, `MITNC-1.0`) to ban them.
        let is_policy_doc = matches!(
            norm_rel.as_str(),
            "CONTRIBUTING.md"
                | "DCO.md"
                | "GOVERNANCE.md"
                | "AGENTS.md"
                | ".github/PULL_REQUEST_TEMPLATE.md"
                | ".github/workflows/ci.yml"
        );
        // Note: `x-meshborne-*` / `/v1/meshborne/*` / `meshborne-auto` backward-compatible HTTP
        // header, route, and model aliases are intentional compatibility shims (`P0-10`).
        let is_compat_alias_file = norm_rel.contains("rustmesh-daemon/src/")
            || norm_rel.ends_with("rustmesh-core/src/routellm_and_leases.rs");
        let is_code_file = matches!(ext, "rs" | "html" | "ps1" | "sh" | "py");
        let is_demo_or_dataset_fixture = norm_rel.contains("/operator_dataset/");
        let mut in_test = is_rs
            && (fname == "tests.rs"
                || fname.ends_with("_tests.rs")
                || norm_rel.contains("/src/tests/"));
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if is_rs
                && (trimmed.contains("#[cfg(test)]") || trimmed.contains("#[cfg(all(test,"))
            {
                in_test = true;
            }
            let is_comment = (is_rs && (trimmed.starts_with("//") || trimmed.starts_with("///")))
                || (matches!(ext, "ps1" | "sh" | "py") && trimmed.starts_with('#'));
            if is_rs
                && !in_test
                && !trimmed.starts_with("//")
                && !is_self_auditor
                && (trimmed.contains(".unwrap()")
                    || trimmed.contains(".expect(")
                    || trimmed.contains("panic!(")
                    || trimmed.contains("todo!(")
                    || trimmed.contains("unimplemented!(")
                    || trimmed.contains("unreachable!("))
            {
                panic_hits.push(format!("{rel}:{}: {trimmed}", idx + 1));
            }
            if !is_self_auditor {
                for marker in [
                    "TODO:",
                    "FIXME:",
                    "XXX:",
                    "CHANGEME",
                    "REPLACE_ME",
                    "OWNER_GITHUB_HANDLE",
                    "NOT_YET_IMPLEMENTED",
                ] {
                    if trimmed.contains(marker) {
                        placeholder_hits.push(format!("{rel}:{}: {marker}", idx + 1));
                    }
                }
            }
            if !is_self_auditor {
                let low = trimmed.to_ascii_lowercase();
                for (tok, kind) in &forbidden_tokens {
                    if low.contains(tok.as_str()) {
                        if kind == "legacy_brand_trace"
                            && is_compat_alias_file
                            && (low.contains("x-meshborne-")
                                || low.contains("/v1/meshborne/")
                                || low.contains("meshborne-auto"))
                        {
                            continue;
                        }
                        if kind == "personal_github_account" {
                            if let Some(ref allowed_url) = allowed_repo_lower {
                                if allowed_url.contains(tok.as_str()) && low.contains(allowed_url.as_str()) {
                                    continue;
                                }
                            }
                        }
                        pii_hits.push(format!("{rel}:{} [{kind}]", idx + 1));
                    }
                }
                if contains_windows_oem_hostname(trimmed) {
                    pii_hits.push(format!("{rel}:{} [windows_oem_hostname]", idx + 1));
                }
                if contains_leaked_live_join_ticket_or_token(trimmed) {
                    pii_hits.push(format!("{rel}:{} [leaked_live_ticket_or_token]", idx + 1));
                }
                if is_code_file && !in_test && !is_comment && !is_demo_or_dataset_fixture {
                    if contains_hardcoded_windows_drive_path(trimmed) {
                        hardcode_hits.push(format!("{rel}:{} [hardcoded_drive_path]", idx + 1));
                    }
                    if contains_static_currency_literal(trimmed)
                        || static_price_tokens.iter().any(|t| low.contains(t.as_str()))
                    {
                        hardcode_hits.push(format!("{rel}:{} [hardcoded_currency_or_price]", idx + 1));
                    }
                    if static_model_tokens.iter().any(|t| low.contains(t.as_str())) {
                        hardcode_hits.push(format!("{rel}:{} [hardcoded_static_model_id]", idx + 1));
                    }
                }
                if !(is_policy_doc || is_rs && in_test) {
                    if let Some(reason) = detect_prohibited_claude_or_mitnc_line(&low, fname) {
                        license_and_provenance_hits
                            .push(format!("{rel}:{} [{reason}]", idx + 1));
                    }
                }
            }
        }
    }

    if root.join(".git").exists() {
        if let Some(git_log) = capture_recent_git_commit_log(root, 50) {
            license_and_provenance_hits.extend(audit_commit_provenance_log(&git_log));
        }
    }

    let passed = panic_hits.is_empty()
        && placeholder_hits.is_empty()
        && pii_hits.is_empty()
        && hardcode_hits.is_empty()
        && license_and_provenance_hits.is_empty();
    json!({
        "ok": true,
        "passed": passed,
        "pure_rust_files": rust_files,
        "pure_rust_lines": rust_lines,
        "production_panic_hits": panic_hits.len(),
        "placeholder_and_stub_hits": placeholder_hits.len(),
        "pii_and_local_path_hits": pii_hits.len(),
        "hardcode_hits": hardcode_hits.len(),
        "license_and_provenance_hits": license_and_provenance_hits.len(),
        "panic_details": panic_hits,
        "placeholder_details": placeholder_hits,
        "pii_details": pii_hits,
        "hardcode_details": hardcode_hits,
        "license_and_provenance_details": license_and_provenance_hits,
    })
}

/// Detects prohibited Anthropic Claude / Claude Code authorship markers or non-OSI `MITNC`
/// ("MIT + No Claude") / copyleft licence contamination in source, config, and manifest files.
pub fn detect_prohibited_claude_or_mitnc_line(low: &str, fname: &str) -> Option<&'static str> {
    let claude_markers: [(&str, &str); 5] = [
        ("co-authored-by: claude", "prohibited_claude_coauthor_trailer"),
        ("noreply@anthropic.com", "prohibited_anthropic_author_email"),
        ("generated with claude code", "prohibited_claude_code_provenance"),
        ("generated by claude", "prohibited_claude_provenance"),
        ("authored-by: claude", "prohibited_claude_author_trailer"),
    ];
    for (needle, tag) in claude_markers {
        if low.contains(needle) {
            return Some(tag);
        }
    }
    let mitnc_markers: [(&str, &str); 5] = [
        ("licenseref-mitnc", "prohibited_mitnc_license_contamination"),
        ("mitnc-1.", "prohibited_mitnc_license_contamination"),
        ("mitnc-2.", "prohibited_mitnc_license_contamination"),
        ("mit + no claude", "prohibited_mitnc_license_contamination"),
        ("no claude exclusion", "prohibited_mitnc_license_contamination"),
    ];
    for (needle, tag) in mitnc_markers {
        if low.contains(needle) {
            return Some(tag);
        }
    }
    if fname == "Cargo.toml" && low.starts_with("license") && low.contains('=') {
        for bad_lic in ["mitnc", "licenseref-", "gpl", "agpl", "sspl", "busl"] {
            if low.contains(bad_lic) {
                return Some("non_apache2_compatible_cargo_license");
            }
        }
    }
    None
}

/// Audits `git log` records formatted as `<sha>\t<author_email>\t<committer_email>\t<body>\x1e`
/// for prohibited Anthropic Claude / Claude Code authorship trailers or `MITNC` licence imports.
pub fn audit_commit_provenance_log(raw_git_log: &str) -> Vec<String> {
    let mut hits = Vec::new();
    for entry in raw_git_log.split('\x1e') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(4, '\t');
        let sha = parts.next().unwrap_or("unknown");
        let short_sha = &sha[..sha.len().min(12)];
        let author_email = parts.next().unwrap_or("").to_ascii_lowercase();
        let committer_email = parts.next().unwrap_or("").to_ascii_lowercase();
        let body = parts.next().unwrap_or("").to_ascii_lowercase();

        if author_email.ends_with("@anthropic.com") || committer_email.ends_with("@anthropic.com") {
            hits.push(format!(
                "git:{short_sha} [prohibited_anthropic_commit_identity]"
            ));
            continue;
        }
        for line in body.lines() {
            let l = line.trim();
            if (l.starts_with("co-authored-by:")
                && (l.contains("claude") || l.contains("@anthropic.com")))
                || l.contains("noreply@anthropic.com")
                || l.contains("generated with claude code")
                || l.contains("generated by claude")
            {
                hits.push(format!(
                    "git:{short_sha} [prohibited_claude_commit_provenance]"
                ));
                break;
            }
        }
    }
    hits
}

fn capture_recent_git_commit_log(root: &Path, limit: usize) -> Option<String> {
    let mut cmd = std::process::Command::new("git");
    cmd.arg("-C")
        .arg(root)
        .args([
            "log",
            "-n",
            &limit.to_string(),
            "--format=%H%x09%ae%x09%ce%x09%B%x1e",
        ]);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).to_string())
    } else {
        None
    }
}

/// Detects hardcoded Windows drive paths (`C:\...`, `D:\...`, `E:\...`) in production code lines
/// without false-triggering on Rust format strings or regex patterns.
fn contains_hardcoded_windows_drive_path(line: &str) -> bool {
    let bytes = line.as_bytes();
    for i in 0..bytes.len().saturating_sub(2) {
        if bytes[i].is_ascii_alphabetic()
            && bytes[i + 1] == b':'
            && bytes[i + 2] == b'\\'
        {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let next_ok = bytes
                .get(i + 3)
                .copied()
                .map(|c| c.is_ascii_alphanumeric() || c == b'\\')
                .unwrap_or(false);
            if prev_ok && next_ok {
                return true;
            }
        }
    }
    false
}

/// Detects static currency/price literals (`A$123`, `$499`, `~$40`) in production source code
/// without false-triggering on shell variables (`$1`, `$env:`), Rust macro `$foo`, or JS `${...}`.
fn contains_static_currency_literal(line: &str) -> bool {
    let bytes = line.as_bytes();
    for i in 0..bytes.len().saturating_sub(2) {
        if bytes[i] == b'$' && bytes[i + 1].is_ascii_digit() {
            let prev_is_aud = i > 0 && matches!(bytes[i - 1], b'A' | b'a' | b'U' | b'u' | b'~');
            let digit_count = bytes[i + 1..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count();
            // `$1`..`$9` can be shell/regex positional captures; flag `A$N` / `~$N` or `$NN+` (>= 2 digits).
            if prev_is_aud || digit_count >= 2 {
                // Exclude regex anchors or shell positional params like `${10}` or `$10` when followed by `)` / whitespace in regex.
                let prev_ok = i == 0
                    || !bytes[i - 1].is_ascii_alphanumeric()
                    || prev_is_aud;
                if prev_ok {
                    return true;
                }
            }
        }
    }
    false
}

/// Detects real Windows OEM hostnames (`DESKTOP-XXXXXXX` / `LAPTOP-XXXXXXX` where the suffix has
/// at least 5 uppercase alphanumeric characters, e.g. `DESKTOP-ABC1234`) without false-triggering
/// on CLI flags like `--desktop-shortcut` or prose like `desktop-grade`.
fn contains_windows_oem_hostname(line: &str) -> bool {
    for prefix in ["DESKTOP-", "LAPTOP-", "WIN-"] {
        let mut rest = line;
        while let Some(pos) = rest.find(prefix) {
            let after = &rest[pos + prefix.len()..];
            let alnum_upper_len = after
                .chars()
                .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
                .count();
            let has_digit = after
                .chars()
                .take(alnum_upper_len)
                .any(|c| c.is_ascii_digit());
            if alnum_upper_len >= 5 && has_digit {
                return true;
            }
            rest = after;
        }
    }
    false
}

/// Detects leaked live signed join tickets (`rustmesh1:<base64>.<ed25519_sig>`, `>= 96` payload chars)
/// or live minted RBAC tokens (`rmk_adm_<48-hex>`) without false-triggering on short synthetic
/// unit-test / showcase fixtures (`rustmesh1:abc`, `rmk_inf_8f21...`).
fn contains_leaked_live_join_ticket_or_token(line: &str) -> bool {
    if let Some(pos) = line.find("rustmesh1:") {
        let body: String = line[pos + 10..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '='))
            .collect();
        if body.len() >= 96 && body.contains('.') {
            return true;
        }
    }
    for prefix in ["rmk_adm_", "rmk_enr_", "rmk_inf_"] {
        if let Some(pos) = line.find(prefix) {
            let hex_len = line[pos + prefix.len()..]
                .chars()
                .take_while(|c| c.is_ascii_hexdigit())
                .count();
            if hex_len >= 40 {
                return true;
            }
        }
    }
    let provider_prefixes = [
        format!("{}{}", "rpa", "_"),
        format!("{}{}", "sk-proj", "-"),
        format!("{}{}", "ghp", "_"),
    ];
    for prefix in &provider_prefixes {
        if let Some(pos) = line.find(prefix.as_str()) {
            let tok_len = line[pos + prefix.len()..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                .count();
            if tok_len >= 16 {
                return true;
            }
        }
    }
    false
}
