//! Pure-Rust Inference Engine Lifecycle, GGUF Architecture Guard & Atomic Upgrader.
//!
//! Solves two real-world multi-GPU cluster failure modes automatically:
//! 1. **Stale engine binaries & RPC version skew:** Probes `llama-server --version`
//!    (`b9500` vs `b13360+`), compares against the GGUF model's `general.architecture`
//!    minimum build requirement (`qwen4exp`, `gemma4`, `nemotron_h`, `deepseek_v4`),
//!    detects Hub-vs-Peer RPC build skew, and performs SHA-256 verified atomic staged
//!    upgrades from official `ggml-org/llama.cpp` GitHub Releases with automatic rollback.
//! 2. **Static PLE / N-Gram lookup-table VRAM eviction:** Inspects the first 256 KiB of
//!    any `.gguf` header (or model name) to detect architectures with massive static
//!    `per_layer_token_embd.weight` lookup tables (e.g. `qwen4exp` 10.7 GB table) and
//!    automatically recommends `-ot "per_layer_token_embd\.weight=CPU"` so real MoE
//!    compute layers stay 100% resident in GPU VRAM.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};


mod archive_safety;
mod atomic_upgrade;
mod gguf_and_compat;
mod mlx_and_mistral;
mod release_and_smoke;

pub use archive_safety::*;
pub use atomic_upgrade::*;
pub use gguf_and_compat::*;
pub use mlx_and_mistral::*;
pub use release_and_smoke::*;

#[cfg(test)]
mod tests;
