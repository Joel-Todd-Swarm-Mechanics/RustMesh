//! Bounded inspection of GGUF headers and tensor directories.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

const HEADER_LIMIT: u64 = 128 * 1024 * 1024;
const ITEM_LIMIT: u64 = 1_048_576;
const BLOCK_LIMIT: u64 = 65_536;

#[derive(Debug)]
pub(super) struct Layout {
    pub architecture: String,
    pub blocks: Vec<Block>,
    /// Trailing prediction blocks precede the output slot in engine numbering.
    pub nextn_blocks: usize,
    pub input_bytes: u64,
    /// Unclassified global tensor storage; placement and workspace remain opaque.
    pub auxiliary_bytes: u64,
    pub has_per_layer_input: bool,
    pub hidden_width: u64,
    pub output_rows: Option<u64>,
    pub residual_streams: u64,
    pub parameter_elements: u64,
    pub shared_cache: bool,
    pub experts: u64,
    pub experts_used: u64,
}

#[derive(Debug, Default)]
pub(super) struct Block {
    pub bytes: u64,
    /// Complete routed expert tensors, excluding shared experts and the router.
    pub expert_bytes: u64,
    /// A storage-based weight-read estimate, not measured execution time.
    pub active_bytes: u64,
    /// Materialised tensor elements, adjusted by the declared routed expert fraction.
    pub active_parameters: u64,
    /// Both K and V elements per token. Unknown state must be reserved by the caller.
    pub kv_elements: Option<u64>,
    pub recurrent_elements: Option<u64>,
    /// Extra FP32 convolution history for the block's per-layer input.
    pub input_history: u64,
    /// Indexed, latent or compressed attention requires backend-specific cache sizing.
    pub specialised_attention: bool,
    /// Reserve the expanded and latent cache at FP32, irrespective of requested KV quantisation.
    pub fp32_cache_bound: bool,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Value {
    Text(String),
    Numbers(Vec<u64>),
    Float(f32),
    Strings(Vec<String>),
}
type Metadata = BTreeMap<String, Value>;

pub(crate) struct Directory {
    pub(crate) metadata: Metadata,
    pub(crate) tensors: Vec<Tensor>,
}

pub(crate) struct Tensor {
    pub(crate) name: String,
    pub(crate) bytes: u64,
    pub(crate) elements: u64,
    pub(crate) rows: Option<u64>,
    pub(crate) kind: u32,
    pub(crate) offset: u64,
    pub(crate) dimensions: u32,
    pub(crate) axes: [u64; 3],
}

struct Reader {
    file: BufReader<File>,
    limit: u64,
    position: u64,
    big_endian: bool,
}

impl Reader {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.bound(N as u64)?;
        let mut buf = [0; N];
        self.file
            .read_exact(&mut buf)
            .map_err(|_| "Truncated GGUF header")?;
        self.position += N as u64;
        Ok(buf)
    }

    fn bound(&self, len: u64) -> Result<(), String> {
        if self
            .position
            .checked_add(len)
            .is_some_and(|end| end <= self.limit)
        {
            Ok(())
        } else {
            Err("GGUF header exceeds file or inspection limit".into())
        }
    }

    fn skip(&mut self, len: u64) -> Result<(), String> {
        self.bound(len)?;
        self.file
            .seek_relative(len as i64)
            .map_err(|_| "Cannot skip GGUF metadata")?;
        self.position += len;
        Ok(())
    }

    fn number(&mut self, width: usize, signed: bool) -> Result<u64, String> {
        self.bound(width as u64)?;
        let mut buf = [0u8; 8];
        let part = if self.big_endian {
            &mut buf[8 - width..]
        } else {
            &mut buf[..width]
        };
        self.file
            .read_exact(part)
            .map_err(|_| "Truncated GGUF number")?;
        self.position += width as u64;
        let sign_byte = if self.big_endian {
            part[0]
        } else {
            part[width - 1]
        };
        if signed && sign_byte & 128 != 0 {
            return Err("Negative GGUF model dimension".into());
        }
        Ok(if self.big_endian {
            u64::from_be_bytes(buf)
        } else {
            u64::from_le_bytes(buf)
        })
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(self.number(4, false)? as u32)
    }
    fn u64(&mut self) -> Result<u64, String> {
        self.number(8, false)
    }

    fn string(&mut self, retain: bool) -> Result<Option<String>, String> {
        let len = self.u64()?;
        if !retain {
            self.skip(len)?;
            return Ok(None);
        }
        if len > 4096 {
            return Err("GGUF identifier exceeds inspection limit".into());
        }
        self.bound(len)?;
        let mut buf = vec![0; len as usize];
        self.file
            .read_exact(&mut buf)
            .map_err(|_| "Truncated GGUF string")?;
        self.position += len;
        String::from_utf8(buf)
            .map(Some)
            .map_err(|_| "Invalid GGUF identifier encoding".into())
    }

    fn value(&mut self, kind: u32, retain: bool) -> Result<Option<Value>, String> {
        if kind == 8 {
            return Ok(self.string(retain)?.map(Value::Text));
        }
        if kind == 9 {
            let element = self.u32()?;
            let count = self.u64()?;
            if element == 9 || count > ITEM_LIMIT {
                return Err("GGUF metadata array exceeds inspection limit".into());
            }
            if retain && count > BLOCK_LIMIT {
                return Err("GGUF layer metadata exceeds inspection limit".into());
            }
            if !retain && element != 8 {
                return self
                    .skip(
                        count
                            .checked_mul(type_width(element)? as u64)
                            .ok_or("GGUF array overflow")?,
                    )
                    .map(|_| None);
            }
            let mut values = Vec::new();
            for _ in 0..count {
                if let Some(Value::Numbers(v)) = self.value(element, retain)? {
                    values.extend(v);
                }
            }
            return Ok(retain.then_some(Value::Numbers(values)));
        }
        let width = type_width(kind)?;
        if !retain || matches!(kind, 6 | 12) {
            self.skip(width as u64)?;
            return Ok(None);
        }
        Ok(Some(Value::Numbers(vec![
            self.number(width, matches!(kind, 1 | 3 | 5 | 11))?
        ])))
    }
}

fn type_width(kind: u32) -> Result<usize, String> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err("Unsupported GGUF metadata type".into()),
    }
}

fn retained(key: &str) -> bool {
    key == "general.architecture"
        || key == "general.alignment"
        || key.starts_with("split.")
        || [
            ".block_count",
            ".nextn_predict_layers",
            ".embedding_length",
            ".expert_count",
            ".expert_used_count",
            ".attention.head_count",
            ".attention.head_count_kv",
            ".attention.key_length",
            ".attention.value_length",
            ".attention.kv_lora_rank",
            ".rope.dimension_count",
            ".attention.compress_ratios",
            ".attention.kv_source_layers",
            ".attention.indexer.source_layers",
            ".attention.indexer.key_length",
            ".attention.indexer.top_k",
            ".ple.layers",
            ".ple.ngram_size",
            ".ple.conv_kernel",
            ".hyper_connection.count",
            ".attention.shared_kv_layers",
            ".ssm.conv_kernel",
            ".ssm.state_size",
            ".ssm.inner_size",
            ".ssm.group_count",
        ]
        .iter()
        .any(|suffix| key.ends_with(suffix))
}

fn integer(meta: &Metadata, key: &str, layer: usize) -> Option<u64> {
    match meta.get(key)? {
        Value::Numbers(values) if values.len() == 1 => values.first().copied(),
        Value::Numbers(values) => values.get(layer).copied(),
        _ => None,
    }
}

// Independent conservative storage bound for ordinary MLA: cover both expanded
// K/V across every query head and compressed latent + a full key-width RoPE row.
// Indexed/compressed auxiliary caches must not enter this path.
fn mla_cache_bound(heads: u64, key: u64, value: u64, rank: u64) -> Option<u64> {
    if [heads, key, value, rank].contains(&0) {
        return None;
    }
    key.checked_add(value)?.checked_mul(heads)?
        .checked_add(rank)?.checked_add(key)
}

// Conservative per-token KV + compressed + indexer element bound for DSA indexed
// attention architectures (e.g. `deepseek4` / `deepseek41`) that declare per-layer
// `compress_ratios` alongside `head_count_kv`, `key_length`, `value_length`, and
// optional `indexer.key_length`.
fn dsa_indexed_mla_cache_bound(
    kv_heads: u64,
    key: u64,
    value: u64,
    compress_ratio: u64,
    indexer_key: Option<u64>,
) -> Option<u64> {
    if [kv_heads, key, value].contains(&0) {
        return None;
    }
    let group = key.checked_add(value)?.checked_mul(kv_heads)?;
    let compressed = if compress_ratio > 1 {
        group.div_ceil(compress_ratio)
    } else {
        0
    };
    let index = match indexer_key {
        Some(k) if k > 0 => k.checked_mul(2)?,
        _ => 0,
    };
    group.checked_add(compressed)?.checked_add(index)
}

// Production always uses the complete local file. An offline directory replay
// can supply the exact object length verified from its HTTP Content-Range.
fn read_directory(path: &Path, object_length: Option<u64>) -> Result<Directory, String> {
    let file = File::open(path).map_err(|_| "Cannot open GGUF model")?;
    directory(file, object_length, None)
}

/// Reuse the bounded planner reader on the exact open file used for inference.
/// Only an actual worker needs the vocabulary and merge strings in memory.
pub(crate) fn native_directory(file: &File, vocab: bool) -> Result<Directory, String> {
    directory(file.try_clone().map_err(|_| "Cannot share model handle")?, None, Some(vocab))
}

fn directory(file: File, object_length: Option<u64>, native: Option<bool>) -> Result<Directory, String> {
    let size = file
        .metadata()
        .map_err(|_| "Cannot inspect GGUF file")?
        .len();
    let available = size;
    let size = object_length.unwrap_or(available);
    if size < available {
        return Err("Recorded object shorter than GGUF directory".into());
    }
    let mut r = Reader {
        file: BufReader::new(file),
        limit: available.min(HEADER_LIMIT),
        position: 0,
        big_endian: false,
    };
    if r.bytes::<4>()? != *b"GGUF" {
        return Err("Model is not GGUF".into());
    }
    let version = r.bytes::<4>()?;
    if !matches!(u32::from_le_bytes(version), 2 | 3) {
        if !matches!(u32::from_be_bytes(version), 2 | 3) {
            return Err("Unsupported GGUF version".into());
        }
        r.big_endian = true;
    }
    if native.is_some() && r.big_endian {
        return Err("Native decode requires little-endian GGUF".into());
    }
    let count = r.u64()?;
    let keys = r.u64()?;
    if count > ITEM_LIMIT || keys > ITEM_LIMIT {
        return Err("GGUF directory exceeds inspection limit".into());
    }
    let mut metadata = Metadata::new();
    for _ in 0..keys {
        let key = r.string(true)?.ok_or("Missing GGUF metadata key")?;
        let kind = r.u32()?;
        let val = if native.is_some() {
            if key.starts_with("llama.rope.scaling.") && !key.ends_with(".type") {
                return Err("Unsupported rotary scaling configuration".into());
            }
            match (key.as_str(), kind) {
                ("llama.rope.freq_base" | "llama.attention.layer_norm_rms_epsilon"
                 | "qwen35moe.rope.freq_base" | "qwen35moe.attention.layer_norm_rms_epsilon", 6) =>
                    Some(Value::Float(f32::from_bits(r.u32()?))),
                ("tokenizer.ggml.tokens" | "tokenizer.ggml.merges" | "tokenizer.ggml.token_type", 9)
                    if native == Some(true) => {
                        let element = r.u32()?;
                        let count = r.u64()?;
                        if count > ITEM_LIMIT { return Err("Vocabulary exceeds inspection limit".into()); }
                        if key.ends_with("token_type") && element == 5 {
                            let values = (0..count).map(|_| r.number(4,true)).collect::<Result<Vec<_>,_>>()?;
                            Some(Value::Numbers(values))
                        } else if element == 8 {
                            let values = (0..count).map(|_| r.string(true)?.ok_or_else(|| "Invalid token".into()))
                                .collect::<Result<Vec<_>, String>>()?;
                            Some(Value::Strings(values))
                        } else {
                            return Err("Invalid vocabulary representation".into());
                        }
                    }
                _ => r.value(kind, retained(&key) || key.starts_with("qwen35moe.") || matches!(key.as_str(),
                    "llama.context_length" | "llama.feed_forward_length" | "llama.rope.scaling.type"
                    | "tokenizer.ggml.model" | "tokenizer.ggml.pre" | "tokenizer.ggml.bos_token_id"
                    | "tokenizer.ggml.eos_token_id" | "tokenizer.ggml.add_bos_token"
                    | "tokenizer.ggml.add_eos_token"))?,
            }
        } else {
            r.value(kind, retained(&key))?
        };
        if let Some(value) = val {
            if metadata.insert(key, value).is_some() {
                return Err("Duplicate GGUF metadata key".into());
            }
        }
    }
    if count == 0 {
        // Some quantisers intentionally dedicate shard zero to the tokenizer.
        if integer(&metadata, "split.no", 0) != Some(0)
            || integer(&metadata, "split.count", 0).unwrap_or(0) < 2
            || integer(&metadata, "split.tensors.count", 0).unwrap_or(0) == 0
        {
            return Err("Empty tensor directory outside a declared metadata-first split".into());
        }
        return Ok(Directory {
            metadata,
            tensors: Vec::new(),
        });
    }
    let alignment = integer(&metadata, "general.alignment", 0).unwrap_or(32);
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 65_536 {
        return Err("Invalid GGUF tensor alignment".into());
    }
    let mut tensors = Vec::new();
    for _ in 0..count {
        let name = r.string(true)?.ok_or("Missing GGUF tensor name")?;
        let dimensions = r.u32()?;
        if dimensions == 0 || dimensions > 8 {
            return Err("Unsupported GGUF tensor dimensions".into());
        }
        let mut elements = 1u64;
        let mut rows = None;
        let mut axes = [1; 3];
        for axis in 0..dimensions {
            let dimension = r.u64()?;
            if let Some(len) = axes.get_mut(axis as usize) {
                *len = dimension;
            }
            if dimensions == 2 && axis == 1 {
                rows = Some(dimension);
            }
            if dimension == 0 {
                return Err("Empty GGUF tensor".into());
            }
            elements = elements
                .checked_mul(dimension)
                .ok_or("GGUF tensor element count overflow")?;
        }
        let kind = r.u32()?;
        let offset = r.u64()?;
        if offset % alignment != 0 {
            return Err("Unaligned GGUF tensor offset".into());
        }
        tensors.push(Tensor {
            name,
            bytes: offset,
            elements,
            rows,
            offset,
            kind,
            dimensions,
            axes,
        });
    }
    let position = r.position;
    let start = position
        .checked_add(alignment - 1)
        .ok_or("GGUF alignment overflow")?
        / alignment
        * alignment;
    let mut end = size
        .checked_sub(start)
        .ok_or("Truncated GGUF tensor directory")?;
    tensors.sort_by_key(|tensor| tensor.bytes);
    for tensor in tensors.iter_mut().rev() {
        let begin = tensor.bytes;
        tensor.offset = start.checked_add(begin).ok_or("GGUF offset overflow")?;
        tensor.bytes = end
            .checked_sub(begin)
            .filter(|n| *n > 0)
            .ok_or("Invalid GGUF tensor offsets")?;
        end = begin;
    }
    Ok(Directory { metadata, tensors })
}

/// Resolve the standard shard naming convention without trusting arbitrary path metadata.
pub(super) fn shard_paths(path: &Path) -> Result<Vec<PathBuf>, String> {
    let Some(name) = path.file_name().and_then(|v| v.to_str()) else {
        return Err("Invalid GGUF file name".into());
    };
    let Some(stem) = name.strip_suffix(".gguf") else {
        return Ok(vec![path.to_path_buf()]);
    };
    let Some((prefix, count)) = stem.rsplit_once("-of-") else {
        return Ok(vec![path.to_path_buf()]);
    };
    let Some((base, index)) = prefix.rsplit_once('-') else {
        return Ok(vec![path.to_path_buf()]);
    };
    if !index.bytes().all(|n| n.is_ascii_digit()) || !count.bytes().all(|n| n.is_ascii_digit()) {
        return Ok(vec![path.to_path_buf()]);
    }
    let n = count
        .parse::<usize>()
        .map_err(|_| "Invalid GGUF shard count")?;
    let first = index
        .parse::<usize>()
        .map_err(|_| "Invalid GGUF shard index")?;
    if !(1..=256).contains(&n) || first == 0 || first > n || index.len() > 8 || count.len() > 8 {
        return Err("GGUF shard count exceeds inspection limit".into());
    }
    let parent = path.parent().ok_or("GGUF shard directory unavailable")?;
    Ok((1..=n)
        .map(|i| {
            parent.join(format!(
                "{base}-{i:0width$}-of-{count}.gguf",
                width = index.len()
            ))
        })
        .collect())
}

/// Inspect stored tensors and cache dimensions. State and workspace not described by GGUF
/// remain unknown instead of being replaced with model-name or file-size heuristics.
pub(super) fn read_layout(path: &Path) -> Result<Layout, String> {
    let paths = shard_paths(path)?;
    parse_shards(&paths, None)
}

pub(super) fn parse_shards(
    paths: &[PathBuf],
    object_lengths: Option<&[u64]>,
) -> Result<Layout, String> {
    if paths.is_empty()
        || paths.len() > 256
        || object_lengths.is_some_and(|v| v.len() != paths.len())
    {
        return Err("Invalid GGUF shard set".into());
    }
    let mut metadata = Metadata::new();
    let mut tensors = Vec::new();
    for (index, path) in paths.iter().enumerate() {
        let directory = read_directory(path, object_lengths.map(|v| v[index]))?;
        if paths.len() > 1
            && (integer(&directory.metadata, "split.no", 0).is_none()
                || integer(&directory.metadata, "split.count", 0) != Some(paths.len() as u64))
        {
            return Err("Missing or inconsistent GGUF shard identity".into());
        }
        if integer(&directory.metadata, "split.no", 0).is_some_and(|n| n != index as u64) {
            return Err("GGUF shard index disagrees with file set".into());
        }
        for (key, value) in directory.metadata {
            if key == "split.no" {
                continue;
            }
            if let Some(old) = metadata.get(&key) {
                if old != &value {
                    return Err("GGUF shard metadata disagrees".into());
                }
            } else {
                metadata.insert(key, value);
            }
        }
        if tensors.len().saturating_add(directory.tensors.len()) > ITEM_LIMIT as usize {
            return Err("GGUF model tensor count exceeds inspection limit".into());
        }
        tensors.extend(directory.tensors);
    }
    if tensors.is_empty()
        || integer(&metadata, "split.count", 0).is_some_and(|n| n != paths.len() as u64)
        || integer(&metadata, "split.tensors.count", 0).is_some_and(|n| n != tensors.len() as u64)
    {
        return Err("Incomplete GGUF shard set".into());
    }
    let architecture = match metadata.get("general.architecture") {
        Some(Value::Text(value)) if !value.is_empty() => value.clone(),
        _ => return Err("GGUF architecture unavailable".into()),
    };
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let n = integer(&metadata, &key("block_count"), 0)
        .filter(|n| (1..=BLOCK_LIMIT).contains(n))
        .ok_or("GGUF block count unavailable")? as usize;
    let nextn_blocks = match metadata.get(&key("nextn_predict_layers")) {
        None => 0,
        Some(Value::Numbers(values)) if values.len() == 1 && values[0] < n as u64 => {
            values[0] as usize
        }
        _ => return Err("Invalid GGUF prediction layer count for a primary model".into()),
    };
    let hidden_width = integer(&metadata, &key("embedding_length"), 0)
        .filter(|n| *n > 0)
        .ok_or("GGUF embedding width unavailable")?;
    let residual_streams = integer(&metadata, &key("hyper_connection.count"), 0).unwrap_or(1);
    if residual_streams == 0 || hidden_width.checked_mul(residual_streams).is_none() {
        return Err("Invalid residual stream geometry".into());
    }
    let shared_cache = metadata.contains_key(&key("attention.kv_source_layers"))
        || metadata.contains_key(&key("attention.indexer.source_layers"))
        || integer(&metadata, &key("attention.shared_kv_layers"), 0).is_some_and(|v| v > 0);
    let parameter_elements = tensors
        .iter()
        .try_fold(0u64, |a, t| a.checked_add(t.elements))
        .ok_or("GGUF parameter count overflow")?;
    let experts = integer(&metadata, &key("expert_count"), 0).unwrap_or(0);
    let experts_used = (0..n)
        .filter_map(|i| integer(&metadata, &key("expert_used_count"), i))
        .max()
        .unwrap_or(0);
    if experts_used > experts {
        return Err("GGUF active expert count exceeds total experts".into());
    }
    let mut blocks: Vec<Block> = (0..=n).map(|_| Block::default()).collect();
    let mut recurrent = vec![false; n];
    let mut has_attention = vec![false; n];
    let mut names = BTreeSet::new();
    let mut input_bytes = 0u64;
    let mut auxiliary_bytes = 0u64;
    let mut has_per_layer_input = false;
    let mut tied_output = 0u64;
    let mut tied_parameters = 0u64;
    let mut output_exists = false;
    let mut output_rows = None;
    let mut embedding_rows = None;
    for Tensor {
        name,
        bytes,
        elements,
        rows,
        ..
    } in tensors
    {
        if !names.insert(name.clone()) {
            return Err("Duplicate GGUF tensor name".into());
        }
        // The global per-layer projections are constructed on repeating layer zero.
        let block = if name.starts_with("per_layer_model_proj.")
            || name.starts_with("per_layer_proj_norm.")
        {
            Some(("0", name.as_str()))
        } else {
            name.strip_prefix("blk.").and_then(|v| v.split_once('.'))
        };
        if let Some((index, field)) = block {
            let i = index
                .parse::<usize>()
                .ok()
                .filter(|i| *i < n)
                .ok_or("GGUF tensor block index invalid")?;
            blocks[i].bytes = blocks[i]
                .bytes
                .checked_add(bytes)
                .ok_or("GGUF block byte overflow")?;
            if field.contains("_exps.") {
                blocks[i].expert_bytes = blocks[i].expert_bytes
                    .checked_add(bytes).ok_or("GGUF routed byte overflow")?;
            }
            let used = integer(&metadata, &key("expert_used_count"), i).unwrap_or(0);
            let active = |value: u64| {
                if field.contains("_exps.") && used > 0 && used <= experts {
                    ((u128::from(value) * u128::from(used)).div_ceil(u128::from(experts))) as u64
                } else {
                    value
                }
            };
            blocks[i].active_bytes = blocks[i]
                .active_bytes
                .checked_add(active(bytes))
                .ok_or("GGUF active byte overflow")?;
            blocks[i].active_parameters = blocks[i]
                .active_parameters
                .checked_add(active(elements))
                .ok_or("GGUF active element overflow")?;
            recurrent[i] |=
                field.contains("ssm_") || field.contains("time_mix") || field.contains("recurrent");
            blocks[i].specialised_attention |= field.starts_with("attn_kv")
                || field.starts_with("attn_k_b.")
                || field.starts_with("indexer.")
                || field.starts_with("compressor_");
            has_attention[i] |= field.starts_with("attn_k.")
                || field.starts_with("attn_qkv")
                || blocks[i].specialised_attention;
        } else if name.starts_with("output")
            || name.starts_with("cls.")
            || name.starts_with("hc_head_")
        {
            blocks[n].bytes = blocks[n]
                .bytes
                .checked_add(bytes)
                .ok_or("GGUF output byte overflow")?;
            blocks[n].active_parameters = blocks[n]
                .active_parameters
                .checked_add(elements)
                .ok_or("GGUF output element overflow")?;
            if name == "output.weight" {
                output_exists = true;
                output_rows = rows;
            }
        } else if [
            "token_embd",
            "per_layer_token_embd",
            "position_embd",
            "pos_embd",
            "token_types",
            "rope_",
        ]
        .iter()
        .any(|prefix| name.starts_with(prefix))
        {
            has_per_layer_input |= name.starts_with("per_layer_token_embd.");
            input_bytes = input_bytes
                .checked_add(bytes)
                .ok_or("GGUF input byte overflow")?;
            if name.starts_with("token_embd.") {
                if name == "token_embd.weight" {
                    embedding_rows = rows;
                }
                tied_output = tied_output
                    .checked_add(bytes)
                    .ok_or("GGUF tied output byte overflow")?;
                tied_parameters = tied_parameters
                    .checked_add(elements)
                    .ok_or("GGUF tied output element overflow")?;
            }
        } else {
            // Preserve exact directory storage without guessing whether the
            // engine places vision/projector/other global tensors on host or GPU.
            auxiliary_bytes = auxiliary_bytes.checked_add(bytes)
                .ok_or("GGUF auxiliary byte overflow")?;
        }
    }
    if blocks[..n].iter().any(|b| b.bytes == 0) {
        return Err("Incomplete GGUF block directory".into());
    }
    if !output_exists {
        output_rows = embedding_rows;
        blocks[n].bytes = blocks[n]
            .bytes
            .checked_add(tied_output)
            .ok_or("GGUF tied output byte overflow")?;
        blocks[n].active_parameters = blocks[n]
            .active_parameters
            .checked_add(tied_parameters)
            .ok_or("GGUF tied output element overflow")?;
    }
    blocks[n].active_bytes = blocks[n].bytes;
    blocks[n].kv_elements = Some(0);
    let shared = integer(&metadata, &key("attention.shared_kv_layers"), 0).unwrap_or(0);
    if shared > n as u64 {
        return Err("Shared KV layer count exceeds block count".into());
    }
    // The hybrid indexed cache stores the raw and pooled key next to each
    // other. Other sparse-attention formats (including MLA) are not equivalent.
    // Select by GGUF architecture and declared geometry, never by file name.
    let qsa = architecture == "qwen4exp" && !shared_cache;
    if qsa && has_per_layer_input {
        let Some(Value::Numbers(layers)) = metadata.get(&key("ple.layers")) else {
            return Err("Missing per-layer input assignment".into());
        };
        let [layer] = layers.as_slice() else {
            return Err("Unsupported per-layer input assignment".into());
        };
        if *layer >= n as u64 {
            return Err("Input layer outside the model".into());
        }
        let layer = *layer as usize;
        blocks[layer].input_history = integer(&metadata, &key("ple.conv_kernel"), 0)
            .and_then(|k| k.checked_sub(1))
            .and_then(|k| k.checked_mul(integer(&metadata, &key("ple.ngram_size"), 0)?))
            .and_then(|v| v.checked_mul(hidden_width * residual_streams))
            .filter(|&v| v > 0)
            .ok_or("Invalid per-layer input history")?;
    }
    let mut pool_ratio = None;
    for i in 0..n {
        let value = |suffix: &str| integer(&metadata, &key(suffix), i);
        if i >= n - shared as usize
            && !has_attention[i]
            && !recurrent[i]
            && names.contains(&format!("blk.{i}.attn_q.weight"))
        {
            blocks[i].kv_elements = Some(0);
            continue;
        }
        if qsa && !recurrent[i] && blocks[i].specialised_attention {
            let ratio = value("attention.compress_ratios")
                .filter(|&r| r > 1 && pool_ratio.is_none_or(|p| p == r))
                .ok_or("Missing or inconsistent index pooling geometry")?;
            pool_ratio = Some(ratio);
            let positive = |suffix| value(suffix).filter(|&v| v > 0);
            let rows = (|| {
                let group = positive("attention.key_length")?
                    .checked_add(positive("attention.value_length")?)?
                    .checked_mul(positive("attention.head_count_kv")?)?;
                let index = positive("attention.indexer.key_length")?.checked_mul(2)?;
                positive("attention.indexer.top_k").filter(|k| k % ratio == 0)?;
                group.checked_add(index)
            })();
            blocks[i].kv_elements = rows;
            continue;
        }
        let dsa_indexed_mla = !recurrent[i]
            && !shared_cache
            && matches!(architecture.as_str(), "deepseek4" | "deepseek41")
            && has_attention[i];
        if dsa_indexed_mla {
            let positive = |suffix| value(suffix).filter(|&v| v > 0);
            let ratio = value("attention.compress_ratios").unwrap_or(0);
            let rows = (|| {
                dsa_indexed_mla_cache_bound(
                    positive("attention.head_count_kv")?,
                    positive("attention.key_length")?,
                    positive("attention.value_length")?,
                    ratio,
                    positive("attention.indexer.key_length"),
                )
            })();
            if rows.is_some() {
                blocks[i].specialised_attention = true;
                blocks[i].kv_elements = rows;
                continue;
            }
        }
        let ordinary_mla = !recurrent[i] && !shared_cache
            && value("attention.kv_lora_rank").is_some_and(|v| v > 0)
            && value("attention.compress_ratios").is_none_or(|v| v <= 1)
            && value("attention.indexer.key_length").is_none()
            && value("attention.indexer.top_k").is_none()
            && ![format!("blk.{i}.indexer."), format!("blk.{i}.compressor_")]
                .iter().any(|prefix| names.range(prefix.clone()..).next()
                    .is_some_and(|name| name.starts_with(prefix)));
        if ordinary_mla {
            blocks[i].specialised_attention = true;
            blocks[i].kv_elements = (|| mla_cache_bound(
                value("attention.head_count")?, value("attention.key_length")?
                    .max(value("rope.dimension_count").unwrap_or(0)),
                value("attention.value_length")?, value("attention.kv_lora_rank")?,
            ))();
            blocks[i].fp32_cache_bound = blocks[i].kv_elements.is_some();
            continue;
        }
        if blocks[i].specialised_attention
            || shared_cache
            || value("attention.compress_ratios").is_some_and(|v| v > 1)
            || (has_attention[i] && value("attention.kv_lora_rank").is_some() && !recurrent[i])
        {
            blocks[i].specialised_attention = true;
            continue;
        }
        // A convolution history and a recurrent state matrix are allocated
        // per sequence. A small expert FFN without either attention or state
        // does not allocate a per-token KV cache.
        if recurrent[i] && !names.contains(&format!("blk.{i}.attn_k.weight")) {
            blocks[i].recurrent_elements = (|| {
                let inner = value("ssm.inner_size")?;
                let state = value("ssm.state_size")?;
                let groups = value("ssm.group_count")?;
                let history = value("ssm.conv_kernel")?.checked_sub(1)?;
                let channels = inner.checked_add(groups.checked_mul(state)?.checked_mul(2)?)?;
                history
                    .checked_mul(channels)?
                    .checked_add(inner.checked_mul(state)?)
            })()
            .filter(|n| *n > 0);
            continue;
        }
        if !has_attention[i]
            && !recurrent[i]
            && names.contains(&format!("blk.{i}.ffn_down_exps.weight"))
        {
            blocks[i].kv_elements = Some(0);
            continue;
        }
        if recurrent[i] || !has_attention[i] || value("attention.kv_lora_rank").is_some() {
            continue;
        }
        let Some(heads) = value("attention.head_count").filter(|n| *n > 0) else {
            continue;
        };
        let Some(kv_heads) = value("attention.head_count_kv")
            .or(Some(heads))
            .filter(|n| *n > 0)
        else {
            continue;
        };
        let dimension = (hidden_width % heads == 0).then_some(hidden_width / heads);
        let key_width = value("attention.key_length").or(dimension);
        let value_width = value("attention.value_length").or(dimension);
        blocks[i].kv_elements = key_width
            .and_then(|k| value_width.and_then(|v| k.checked_add(v)))
            .and_then(|d| d.checked_mul(kv_heads));
    }
    Ok(Layout {
        architecture,
        blocks,
        nextn_blocks,
        input_bytes,
        auxiliary_bytes,
        has_per_layer_input,
        hidden_width,
        output_rows,
        parameter_elements,
        residual_streams,
        shared_cache,
        experts,
        experts_used,
    })
}

#[cfg(test)]
mod bounds_tests {
    use super::*;

    #[test]
    fn mla_bound_covers_expanded_and_latent_storage() {
        assert_eq!(mla_cache_bound(8, 64, 32, 128), Some(960));
        assert_eq!(mla_cache_bound(0, 64, 32, 128), None);
        assert_eq!(mla_cache_bound(u64::MAX, 64, 32, 128), None);
    }

    #[test]
    fn dsa_indexed_mla_bound_covers_kv_compressed_and_indexer_rows() {
        assert_eq!(dsa_indexed_mla_cache_bound(1, 512, 512, 0, Some(128)), Some(1280));
        assert_eq!(dsa_indexed_mla_cache_bound(1, 512, 512, 4, Some(128)), Some(1536));
        assert_eq!(dsa_indexed_mla_cache_bound(1, 512, 512, 128, Some(128)), Some(1288));
        assert_eq!(dsa_indexed_mla_cache_bound(0, 512, 512, 4, Some(128)), None);
    }
}
