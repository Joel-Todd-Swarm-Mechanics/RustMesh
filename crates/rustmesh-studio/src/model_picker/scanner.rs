//! Cross-OS directory scanner, multi-shard GGUF aggregator, `.ftw` / Safetensors bundle
//! detector, and typed `PickerTarget` specifications for RustMesh Studio's Model & Folder Picker.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::os_dialog::OsDialogMode;

pub const SUPPORTED_MODEL_EXTENSIONS: &[&str] = &[
    "gguf",
    "ftw",
    "strata",
    "safetensors",
    "exl2",
    "exl3",
    "bin",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PickerTarget {
    /// Primary local model to load/serve in `Models & Hardware -> Load & Serve Local Model`.
    LoadLocalModelPrimary,
    /// Optional speculative draft `.gguf` (`MTP` / `DFlash2` / `DSpark`) in `Load & Serve Local Model`.
    LoadLocalDraftSidecar,
    /// Optional reversible `.gguf` control-vector (`--control-vector` / `--control-vector-scaled`) in `Load & Serve Local Model`.
    LoadLocalControlVector,
    /// Load & serve a model directly on a specific enrolled QUIC peer (`Deploy Node Agents`).
    PeerRemoteServeModel {
        node_id: String,
        display_name: String,
    },
    /// Custom local GGUF model for `Fleet Operator -> Autonomous Fleet Diagnostics`.
    AiFixerCustomModel,
    /// Register an additional local model directory with the running Hub (`Cluster Model Sync`).
    RegisterHubModelFolder,
    /// `Config & Audit -> Shard Cache Directory` (when Hub is stopped).
    HubShardCacheDir,
    /// `Config & Audit -> Hub Binary` (when Hub is stopped).
    HubBinaryFile,
    /// `Deploy Node Agents -> Portable USB Drive Target`.
    UsbKitTargetDir,
    /// `Deploy Node Agents -> 1-Click Remote Push SSH Key or WinRM Cred XML`.
    DeployCredentialFile { winrm: bool },
    /// `Fleet Operator -> OOB Recovery Profile SSH Key`.
    OobSshKeyFile,
    /// `Fleet Operator -> OOB Recovery Profile WinRM Cred XML`.
    OobWinrmCredFile,
}

impl PickerTarget {
    pub fn dialog_mode(&self) -> OsDialogMode {
        match self {
            Self::RegisterHubModelFolder | Self::HubShardCacheDir | Self::UsbKitTargetDir => {
                OsDialogMode::Folder
            }
            Self::HubBinaryFile
            | Self::DeployCredentialFile { .. }
            | Self::OobSshKeyFile
            | Self::OobWinrmCredFile => OsDialogMode::AnyFile,
            _ => OsDialogMode::ModelFile,
        }
    }

    pub fn is_model_target(&self) -> bool {
        matches!(
            self,
            Self::LoadLocalModelPrimary
                | Self::LoadLocalDraftSidecar
                | Self::LoadLocalControlVector
                | Self::PeerRemoteServeModel { .. }
                | Self::AiFixerCustomModel
        )
    }

    pub fn supports_immediate_load(&self) -> bool {
        matches!(
            self,
            Self::LoadLocalModelPrimary
                | Self::PeerRemoteServeModel { .. }
                | Self::AiFixerCustomModel
        )
    }

    pub fn title(&self) -> String {
        match self {
            Self::LoadLocalModelPrimary => "Select Local Model to Load & Serve".to_string(),
            Self::LoadLocalDraftSidecar => {
                "Select Speculative Draft Sidecar (MTP / DFlash2 / DSpark)".to_string()
            }
            Self::LoadLocalControlVector => {
                "Select Reversible Control Vector (.gguf)".to_string()
            }
            Self::PeerRemoteServeModel { display_name, .. } => {
                format!("Select Model to Serve on Endpoint '{display_name}'")
            }
            Self::AiFixerCustomModel => {
                "Select Local Small GGUF Model for Autonomous Fleet Diagnostics".to_string()
            }
            Self::RegisterHubModelFolder => {
                "Select Local Model Folder to Index on Live Hub".to_string()
            }
            Self::HubShardCacheDir => "Select Hub Model / Shard Cache Folder".to_string(),
            Self::HubBinaryFile => "Select RustMesh Hub Daemon Binary".to_string(),
            Self::UsbKitTargetDir => "Select Portable USB Drive Folder".to_string(),
            Self::DeployCredentialFile { winrm: true } => {
                "Select WinRM Credential XML File".to_string()
            }
            Self::DeployCredentialFile { winrm: false } => {
                "Select SSH Private Key File".to_string()
            }
            Self::OobSshKeyFile => "Select OOB Recovery SSH Private Key".to_string(),
            Self::OobWinrmCredFile => "Select OOB WinRM Credential XML".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PickerEntry {
    pub name: String,
    pub path: PathBuf,
    pub is_dir: bool,
    /// `true` when a directory is itself a loadable model bundle (`.ftw` dir or HF `config.json` + `.safetensors`).
    pub is_model_bundle_dir: bool,
    pub is_supported_model_file: bool,
    pub size_bytes: u64,
    pub shard_badge: Option<String>,
    pub format_badge: Option<String>,
    pub quant_or_role_badge: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CompletedPick {
    pub target: PickerTarget,
    pub selected_path: PathBuf,
    pub load_immediately: bool,
}

pub fn format_human_bytes(bytes: u64) -> String {
    const GIB: f64 = 1_073_741_824.0;
    const MIB: f64 = 1_048_576.0;
    if bytes as f64 >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes as f64 >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

pub fn is_model_bundle_directory(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let dir_name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ftw = dir_name.ends_with(".ftw");
    if !ftw && !std::fs::read(dir.join("config.json")).ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|config| config.is_object()) {
        return false;
    }
    std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            if !e.metadata().is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0) {
                return false;
            }
            e.path()
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "safetensors" | "ftw" | "exl2" | "exl3" | "bin"
                    )
                })
        })
}

pub fn is_loadable_model_path(path: &Path) -> bool {
    if path.is_dir() {
        return is_model_bundle_directory(path);
    }
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                SUPPORTED_MODEL_EXTENSIONS
                    .iter()
                    .any(|&m| ext.eq_ignore_ascii_case(m))
            })
}

fn parse_multishard_gguf(file_name: &str) -> Option<(String, u32, u32)> {
    let low = file_name.to_ascii_lowercase();
    let stem = low.strip_suffix(".gguf")?;
    let (prefix, total_s) = stem.rsplit_once("-of-")?;
    let (base, idx_s) = prefix.rsplit_once('-')?;
    if base.is_empty()
        || idx_s.len() < 4
        || total_s.len() < 4
        || !idx_s.chars().all(|c| c.is_ascii_digit())
        || !total_s.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let idx: u32 = idx_s.parse().ok()?;
    let total: u32 = total_s.parse().ok()?;
    if idx == 0 || total < 2 || idx > total {
        return None;
    }
    Some((base.to_string(), idx, total))
}

fn extract_quant_or_role_badge(name_low: &str) -> Option<String> {
    if name_low.contains("mmproj") {
        return Some("VISION MMPROJ".to_string());
    }
    if name_low.contains("dflash2") {
        return Some("SIDECAR: DFLASH2".to_string());
    }
    if name_low.contains("dflash") {
        return Some("SIDECAR: DFLASH".to_string());
    }
    if name_low.contains("dspark") {
        return Some("SIDECAR: DSPARK".to_string());
    }
    if name_low.starts_with("mtp-") || name_low.contains("-mtp") {
        return Some("SIDECAR: MTP".to_string());
    }
    for tag in [
        "ud-q4_k_xl",
        "ud-q3_k_xl",
        "ud-q2_k_xl",
        "ud-iq4_xs",
        "hc-mxfp4",
        "mxfp4",
        "nvfp4",
        "q8_0",
        "q6_k",
        "q5_k_m",
        "q4_k_m",
        "q4_k_s",
        "iq4_xs",
        "fp8",
        "bf16",
    ] {
        if name_low.contains(tag) {
            return Some(tag.to_ascii_uppercase());
        }
    }
    None
}

pub(crate) fn build_breadcrumbs(path: &Path) -> Vec<(String, PathBuf)> {
    let mut crumbs = Vec::new();
    let mut cur = PathBuf::new();
    for comp in path.components() {
        cur.push(comp.as_os_str());
        let lbl = comp.as_os_str().to_string_lossy().to_string();
        let clean = if lbl.is_empty() || lbl == "\\" {
            "/".to_string()
        } else {
            lbl
        };
        crumbs.push((clean, cur.clone()));
    }
    if crumbs.len() > 7 {
        crumbs.split_off(crumbs.len() - 7)
    } else {
        crumbs
    }
}

/// Scans a local folder across Windows, Linux, or macOS, aggregating multi-shard GGUF sizes
/// onto Shard 1 and recognizing `.ftw` / HuggingFace `safetensors` model bundle directories.
pub fn scan_directory_for_picker(
    dir: &Path,
    show_all_files: bool,
) -> Result<Vec<PickerEntry>, String> {
    let rd = std::fs::read_dir(dir)
        .map_err(|e| format!("Cannot read folder '{}': {e}", dir.display()))?;

    let mut raw_files: Vec<(String, PathBuf, u64)> = Vec::new();
    let mut dirs_out: Vec<PickerEntry> = Vec::new();

    for ent in rd.flatten() {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if name.starts_with('.')
            && !show_all_files
            && name != ".lmstudio"
            && name != ".ollama"
            && name != ".cache"
        {
            continue;
        }
        let Ok(meta) = ent.metadata() else {
            continue;
        };
        if meta.is_dir() {
            let is_bundle = is_model_bundle_directory(&p);
            let bundle_bytes = if is_bundle {
                std::fs::read_dir(&p)
                    .ok()
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter_map(|c| c.metadata().ok().map(|m| m.len()))
                    .sum()
            } else {
                0
            };
            dirs_out.push(PickerEntry {
                quant_or_role_badge: is_bundle
                    .then(|| extract_quant_or_role_badge(&name.to_ascii_lowercase()))
                    .flatten(),
                name,
                path: p,
                is_dir: true,
                is_model_bundle_dir: is_bundle,
                is_supported_model_file: false,
                size_bytes: bundle_bytes,
                shard_badge: None,
                format_badge: is_bundle.then(|| "BUNDLE".to_string()),
            });
        } else if meta.is_file() {
            raw_files.push((name, p, meta.len()));
        }
    }

    let mut shard_totals: BTreeMap<String, (u32, u64)> = BTreeMap::new();
    for (fname, _, sz) in &raw_files {
        if let Some((base, _, total)) = parse_multishard_gguf(fname) {
            let slot = shard_totals.entry(base).or_insert((total, 0));
            slot.1 = slot.1.saturating_add(*sz);
        }
    }

    let mut files_out: Vec<PickerEntry> = Vec::new();
    for (fname, p, sz) in raw_files {
        let name_low = fname.to_ascii_lowercase();
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_model = SUPPORTED_MODEL_EXTENSIONS.iter().any(|&m| m == ext);
        if !is_model && !show_all_files {
            continue;
        }
        let mut display_bytes = sz;
        let mut shard_badge = None;
        if let Some((base, idx, total)) = parse_multishard_gguf(&fname) {
            if idx > 1 && !show_all_files {
                continue;
            }
            if idx == 1 {
                if let Some(&(tot_n, sum_b)) = shard_totals.get(&base) {
                    display_bytes = sum_b.max(sz);
                    shard_badge = Some(format!("SHARD 1/{tot_n} ({tot_n} PARTS)"));
                }
            } else {
                shard_badge = Some(format!("PART {idx}/{total}"));
            }
        }
        let fmt_badge = if ext.is_empty() {
            Some("FILE".to_string())
        } else {
            Some(ext.to_ascii_uppercase())
        };
        files_out.push(PickerEntry {
            quant_or_role_badge: extract_quant_or_role_badge(&name_low),
            name: fname,
            path: p,
            is_dir: false,
            is_model_bundle_dir: false,
            is_supported_model_file: is_model,
            size_bytes: display_bytes,
            shard_badge,
            format_badge: fmt_badge,
        });
    }

    dirs_out.sort_by(|a, b| {
        b.is_model_bundle_dir
            .cmp(&a.is_model_bundle_dir)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });
    files_out.sort_by(|a, b| {
        b.is_supported_model_file
            .cmp(&a.is_supported_model_file)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });

    dirs_out.extend(files_out);
    Ok(dirs_out)
}
