//! Bounded GGUF admission and direct, compressed weight storage for the Rust worker.

use super::{quant, tokens::Tokenizer, Model};
use crate::wan_split_planner::gguf::{native_directory, Directory, Tensor, Value};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::Arc,
};

pub(super) struct Shape {
    pub hybrid: Option<super::hybrid::Geometry>,
    pub dim: usize,
    pub hidden: usize,
    pub blocks: usize,
    pub heads: usize,
    pub width: usize,
    pub kv: usize,
    pub ctx: usize,
    pub rms: f32,
    pub base: f32,
    pub vocab: usize,
}

fn integer(meta: &BTreeMap<String, Value>, key: &str) -> Option<usize> {
    match meta.get(key)? {
        Value::Numbers(v) if v.len() == 1 => usize::try_from(v[0]).ok(),
        _ => None,
    }
}
fn text<'a>(meta: &'a BTreeMap<String, Value>, key: &str) -> Option<&'a str> {
    if let Some(Value::Text(s)) = meta.get(key) {
        Some(s)
    } else {
        None
    }
}
impl Shape {
    fn read_hybrid(dir: &Directory, ctx: usize) -> Result<Self, String> {
        let m = &dir.metadata;
        if text(m, "tokenizer.ggml.model") != Some("gpt2")
            || text(m, "tokenizer.ggml.pre") != Some("qwen35")
            || integer(m, "split.count").unwrap_or(1) != 1
            || text(m, "qwen35moe.rope.scaling.type").is_some_and(|t| t != "none")
        {
            return Err("Expected a single native hybrid text GGUF with standard rotary positions and byte BPE".into());
        }
        let n = |key: &str, limit| {
            integer(m, &format!("qwen35moe.{key}"))
                .filter(|v| (1..=limit).contains(v))
                .ok_or_else(|| format!("Invalid hybrid metadata {key}"))
        };
        let scalar = |key: &str| match m.get(&format!("qwen35moe.{key}")) {
            Some(Value::Float(v)) if v.is_finite() && *v > 0. => Ok(*v),
            _ => Err(format!("Invalid hybrid metadata {key}")),
        };
        let nextn = integer(m, "qwen35moe.nextn_predict_layers").unwrap_or(0);
        let blocks = n("block_count", 512)?
            .checked_sub(nextn)
            .filter(|x| *x > 0)
            .ok_or("Invalid next-token heads")?;
        let dim = n("embedding_length", 32768)?;
        let hidden = n("expert_feed_forward_length", 65536)?;
        let shared = n("expert_shared_feed_forward_length", 65536)?;
        let heads = n("attention.head_count", 512)?;
        let kv_heads = n("attention.head_count_kv", heads)?;
        let width = n("attention.key_length", 1024)?;
        let rope = n("rope.dimension_count", width)?;
        let groups = n("ssm.group_count", 512)?;
        let ranks = n("ssm.time_step_rank", 512)?;
        let state = n("ssm.state_size", 512)?;
        let kernel = n("ssm.conv_kernel", 64)?;
        let experts = n("expert_count", 4096)?;
        let active = n("expert_used_count", experts.min(256))?;
        if !heads.is_multiple_of(kv_heads)
            || !rope.is_multiple_of(2)
            || !ranks.is_multiple_of(groups)
            || state * ranks != n("ssm.inner_size", 131072)?
            || n("attention.value_length", 1024)? != width
            || !(2..=n("context_length", 1 << 24)?.min(1 << 20)).contains(&ctx)
        {
            return Err("Incompatible hybrid block dimensions or context".into());
        }
        let recurrent = match m.get("qwen35moe.attention.recurrent_layers") {
            Some(Value::Numbers(v)) if v.len() >= blocks && v.iter().all(|n| *n <= 1) => {
                v[..blocks].iter().map(|x| *x == 1).collect()
            }
            None => {
                let stride = n("full_attention_interval", blocks)?;
                (1..=blocks).map(|i| i % stride != 0).collect()
            }
            _ => return Err("Invalid recurrence mask".into()),
        };
        let vocab = dir
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.rows)
            .filter(|n| (256..=1_048_576).contains(n))
            .ok_or("Missing vocabulary")? as usize;
        Ok(Self {
            dim,
            hidden,
            blocks,
            heads,
            width,
            kv: kv_heads * width,
            ctx,
            vocab,
            rms: scalar("attention.layer_norm_rms_epsilon")?,
            base: scalar("rope.freq_base")?,
            hybrid: Some(super::hybrid::Geometry {
                nextn,
                shared,
                rope,
                groups,
                ranks,
                state,
                kernel,
                experts,
                active,
                recurrent,
            }),
        })
    }
    fn read(dir: &Directory, ctx: usize) -> Result<Self, String> {
        let m = &dir.metadata;
        if text(m, "general.architecture") == Some("qwen35moe") {
            return Self::read_hybrid(dir, ctx);
        }
        if text(m, "general.architecture") != Some("llama")
            || text(m, "tokenizer.ggml.model") != Some("gpt2")
            || integer(m, "split.count").unwrap_or(1) != 1
            || integer(m, "llama.expert_count").unwrap_or(0) > 0
            || text(m, "llama.rope.scaling.type").is_some_and(|s| s != "none")
        {
            return Err("Native CPU worker supports single-file dense Llama GGUF with byte BPE and standard rotary attention".into());
        }
        let n = |key: &str| {
            integer(m, key)
                .filter(|v| *v > 0)
                .ok_or_else(|| format!("Missing or invalid {key}"))
        };
        let scalar = |key: &str| match m.get(key) {
            Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => Ok(*v),
            _ => Err(format!("Missing or invalid {key}")),
        };
        let dim = n("llama.embedding_length")?;
        let hidden = n("llama.feed_forward_length")?;
        let blocks = n("llama.block_count")?;
        let heads = n("llama.attention.head_count")?;
        let groups = n("llama.attention.head_count_kv")?;
        if dim > 32768
            || hidden > 262144
            || heads > 512
            || blocks > 512
            || !heads.is_multiple_of(groups)
            || !dim.is_multiple_of(heads)
            || !(2..=n("llama.context_length")?.min(1 << 20)).contains(&ctx)
        {
            return Err(
                "Invalid or unsupported native attention dimensions or context size".into(),
            );
        }
        let width = dim / heads;
        if !width.is_multiple_of(2)
            || width > 1024
            || [
                "llama.attention.key_length",
                "llama.attention.value_length",
                "llama.rope.dimension_count",
            ]
            .iter()
            .any(|k| integer(m, k).is_some_and(|s| s != width))
        {
            return Err("Native attention requires full rotary head width".into());
        }
        let vocab = dir
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.rows)
            .filter(|n| (256..=1_048_576).contains(n))
            .ok_or("Missing native vocabulary")? as usize;
        let rms = scalar("llama.attention.layer_norm_rms_epsilon")?;
        let base = scalar("llama.rope.freq_base")?;
        Ok(Self {
            hybrid: None,
            dim,
            hidden,
            blocks,
            heads,
            width,
            kv: groups * width,
            ctx,
            rms,
            base,
            vocab,
        })
    }
    fn footprint(&self, bytes: u64) -> Result<u64, String> {
        // Weights remain in the file representation, with two FP32 attention buffers.
        // Include the vocabulary, row scratch space and tokenizer construction peak.
        let kv = if let Some(h) = &self.hybrid {
            h.cache_bytes(self)
        } else {
            8u64 * self.blocks as u64 * self.kv as u64 * self.ctx as u64
        };
        let scratch = 512u64 * 1024 * 1024
            + self.vocab as u64 * 512
            + 4 * self.heads as u64 * self.ctx as u64;
        bytes
            .checked_add(kv + scratch)
            .ok_or_else(|| "Native memory estimate overflow".into())
    }
}

fn inspect(path: &Path, ctx: usize, vocab: bool) -> Result<(File, Directory, Shape, u64), String> {
    if !path.is_file() {
        return Err("Native model must be a regular file".into());
    }
    let file = File::open(path).map_err(|_| "Cannot open native model")?;
    let size = file
        .metadata()
        .map_err(|_| "Cannot inspect native model")?
        .len();
    let dir = native_directory(&file, vocab)?;
    let shape = Shape::read(&dir, ctx)?;
    let reserve = shape.footprint(size)?;
    Ok((file, dir, shape, reserve))
}

pub fn resident_bytes(path: &Path, context: usize) -> Result<u64, String> {
    inspect(path, context, false).map(|(_, _, _, size)| size)
}

#[derive(Clone)]
pub(super) struct Matrix {
    pub(super) kind: quant::Kind,
    pub(super) stride: usize,
    pub(super) data: Arc<Vec<u8>>,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    ))]
    pub(super) resident: Option<super::cuda::Resident>,
}

impl Matrix {
    pub(super) fn selected(&self, expert: usize, input: &[f32], out: &mut [f32]) {
        let bytes = out.len() * self.stride;
        let rows = &self.data[expert * bytes..(expert + 1) * bytes];
        // Shard each projection too. A small number of routed CPU experts
        // may otherwise leave most cores idle while the GPU handles hits.
        out.par_iter_mut()
            .with_min_len(128)
            .zip(rows.par_chunks_exact(self.stride))
            .for_each(|(dst, row)| *dst = quant::dot(self.kind, row, input));
    }
    pub(super) fn row(&self, id: usize, buf: &mut [f32]) {
        let i = id * self.stride;
        quant::unpack(self.kind, &self.data[i..i + self.stride], buf);
    }
    pub(super) fn mul(&self, input: &[f32], out: &mut [f32]) -> Result<(), String> {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        ))]
        if let Some(resident) = &self.resident {
            return resident.run(input, out);
        }
        debug_assert_eq!(out.len() * self.stride, self.data.len());
        out.par_iter_mut()
            .with_min_len(32)
            .zip(self.data.par_chunks_exact(self.stride))
            .for_each(|(y, row)| *y = quant::dot(self.kind, row, input));
        Ok(())
    }
    /// Execute two projections sharing the same input vector `input`.
    /// When both matrices are resident on the same CUDA device, uploads `input`
    /// once and runs both kernels on one stream before a single sync.
    pub(super) fn mul_pair(
        a: &Self,
        b: &Self,
        input: &[f32],
        ya: &mut [f32],
        yb: &mut [f32],
    ) -> Result<(), String> {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        ))]
        if let (Some(ra), Some(rb)) = (&a.resident, &b.resident) {
            if ra.same_device(rb) {
                return super::cuda::Resident::run_batch(input, &mut [(ra, ya), (rb, yb)]);
            }
        }
        let (ra, rb) = rayon::join(|| a.mul(input, ya), || b.mul(input, yb));
        ra?;
        rb
    }
    /// Execute three projections sharing the same input vector `input`.
    /// When all three matrices are resident on the same CUDA device, uploads `input`
    /// once and runs all three kernels on one stream before a single sync.
    pub(super) fn mul_triple(
        a: &Self,
        b: &Self,
        c: &Self,
        input: &[f32],
        ya: &mut [f32],
        yb: &mut [f32],
        yc: &mut [f32],
    ) -> Result<(), String> {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        ))]
        if let (Some(ra), Some(rb), Some(rc)) = (&a.resident, &b.resident, &c.resident) {
            if ra.same_device(rb) && ra.same_device(rc) {
                return super::cuda::Resident::run_batch(
                    input,
                    &mut [(ra, ya), (rb, yb), (rc, yc)],
                );
            }
        }
        let (ra, (rb, rc)) = rayon::join(
            || a.mul(input, ya),
            || rayon::join(|| b.mul(input, yb), || c.mul(input, yc)),
        );
        ra?;
        rb?;
        rc
    }
}

pub(super) struct Reader {
    file: File,
    remaining: BTreeMap<String, Tensor>,
}
impl Reader {
    pub(super) fn matrix(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<Matrix, String> {
        self.tensor(name, cols, rows, 1)
    }
    pub(super) fn tensor(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        planes: usize,
    ) -> Result<Matrix, String> {
        let t = self
            .remaining
            .remove(name)
            .ok_or_else(|| format!("Missing {name}"))?;
        let kind = quant::Kind::try_from(t.kind)?;
        let stride = quant::row_bytes(kind, cols)?;
        let bytes = stride
            .checked_mul(rows)
            .and_then(|x| x.checked_mul(planes))
            .ok_or("Invalid weight length")?;
        if t.axes != [cols as u64, rows as u64, planes as u64]
            || t.dimensions > 3
            || t.elements != cols as u64 * rows as u64 * planes as u64
            || bytes as u64 > t.bytes
        {
            return Err(format!("Weight shape or storage mismatch in {name}"));
        }
        let mut data = Vec::new();
        data.try_reserve_exact(bytes)
            .map_err(|_| "Insufficient RAM for weights")?;
        data.resize(bytes, 0);
        self.file
            .seek(SeekFrom::Start(t.offset))
            .and_then(|_| self.file.read_exact(&mut data))
            .map_err(|_| "Cannot read native weights")?;
        Ok(Matrix {
            kind,
            stride,
            data: Arc::new(data),
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "windows", target_os = "linux")
            ))]
            resident: None,
        })
    }
    pub(super) fn norm(&mut self, name: &str, cols: usize) -> Result<Vec<f32>, String> {
        let mut v = vec![0.0; cols];
        self.matrix(name, cols, 1)?.row(0, &mut v);
        if v.iter().any(|f| !f.is_finite()) {
            return Err("Invalid normalisation scale".into());
        }
        Ok(v)
    }
}

impl Matrix {
    // Decode each weight row once per prefill tile. Batch rows share the
    // dequantisation work and never require an expanded copy of the model.
    pub(super) fn project(
        &self,
        input: &[f32],
        output: &mut [f32],
        batch: usize,
    ) -> Result<(), String> {
        if batch == 1 {
            return self.mul(input, output);
        }
        let width = input.len() / batch;
        let rows = output.len() / batch;
        let mut transposed = vec![0.; output.len()];
        transposed
            .par_chunks_mut(batch)
            .with_min_len(16)
            .zip(self.data.par_chunks_exact(self.stride))
            .for_each_init(
                || vec![0.; width],
                |weights, (dst, src)| {
                    quant::unpack(self.kind, src, weights);
                    for (x, y) in input.chunks_exact(width).zip(dst) {
                        *y = super::decode::inner(weights, x)
                    }
                },
            );
        for (i, row) in output.chunks_exact_mut(rows).enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = transposed[j * batch + i]
            }
        }
        Ok(())
    }
}

pub(super) struct Layer {
    pub att: Vec<f32>,
    pub ffn: Vec<f32>,
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub o: Matrix,
    pub up: Matrix,
    pub gate: Matrix,
    pub down: Matrix,
}

impl Model {
    pub fn load(path: &Path, context: usize, threads: usize) -> Result<Self, String> {
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        if !(1..=cpus).contains(&threads) {
            return Err("Invalid native CPU thread count".into());
        }
        let (file, dir, s, required) = inspect(path, context, true)?;
        if required > rustmesh_hw::detect_host_free_ram_mib().saturating_mul(1 << 20) {
            return Err(
                "Insufficient available RAM for weights, attention and scratch space".into(),
            );
        }
        let mut meta = dir.metadata;
        let mut strings = |key: &str| match meta.remove(key) {
            Some(Value::Strings(v)) => Ok(v),
            _ => Err(format!("Missing {key}")),
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let merges = strings("tokenizer.ggml.merges")?;
        let kinds = match meta.remove("tokenizer.ggml.token_type") {
            Some(Value::Numbers(v)) if v.len() == s.vocab => v
                .into_iter()
                .map(|u| i32::try_from(u).map_err(|_| "Token type out of range"))
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err("Missing GGUF token types".into()),
        };
        let pre = text(&meta, "tokenizer.ggml.pre").ok_or("Missing GGUF pre-tokenisation mode")?;
        if tokens.len() != s.vocab || integer(&meta, "tokenizer.ggml.add_eos_token") == Some(1) {
            return Err("Incompatible native tokenizer metadata".into());
        }
        let eos = integer(&meta, "tokenizer.ggml.eos_token_id")
            .filter(|v| *v < s.vocab)
            .ok_or("Missing end token")? as u32;
        let bos = if integer(&meta, "tokenizer.ggml.add_bos_token") == Some(1) {
            Some(
                integer(&meta, "tokenizer.ggml.bos_token_id")
                    .filter(|v| *v < s.vocab)
                    .ok_or("Missing start token")? as u32,
            )
        } else {
            None
        };
        let tokenizer = Tokenizer::new(tokens, merges, kinds, pre)?;
        let end = tokenizer
            .special("<|im_end|>")
            .ok_or("Native chat needs a ChatML vocabulary")?;
        tokenizer
            .special("<|im_start|>")
            .ok_or("Missing role marker")?;
        let mut reader = Reader {
            file,
            remaining: BTreeMap::new(),
        };
        for t in dir.tensors {
            if reader.remaining.insert(t.name.clone(), t).is_some() {
                return Err("Repeated tensor name".into());
            }
        }
        let embedding = reader.matrix("token_embd.weight", s.dim, s.vocab)?;
        let output = if reader.remaining.contains_key("output.weight") {
            reader.matrix("output.weight", s.dim, s.vocab)?
        } else {
            embedding.clone()
        };
        let norm = reader.norm("output_norm.weight", s.dim)?;
        let mut layers = Vec::with_capacity(s.blocks);
        let mut hybrid = Vec::new();
        for i in 0..s.blocks {
            if let Some(h) = &s.hybrid {
                hybrid.push(super::hybrid::Block::load(&mut reader, &s, h, i)?);
                continue;
            }
            let w = |key: &str| format!("blk.{i}.{key}.weight");
            layers.push(Layer {
                att: reader.norm(&w("attn_norm"), s.dim)?,
                ffn: reader.norm(&w("ffn_norm"), s.dim)?,
                q: reader.matrix(&w("attn_q"), s.dim, s.dim)?,
                k: reader.matrix(&w("attn_k"), s.dim, s.kv)?,
                v: reader.matrix(&w("attn_v"), s.dim, s.kv)?,
                o: reader.matrix(&w("attn_output"), s.dim, s.dim)?,
                gate: reader.matrix(&w("ffn_gate"), s.dim, s.hidden)?,
                up: reader.matrix(&w("ffn_up"), s.dim, s.hidden)?,
                down: reader.matrix(&w("ffn_down"), s.hidden, s.dim)?,
            });
        }
        if let Some(h) = &s.hybrid {
            // The extra prediction heads are never part of the base decoder.
            reader.remaining.retain(|k, _| {
                !k.strip_prefix("blk.")
                    .and_then(|v| v.split_once('.'))
                    .and_then(|(id, _)| id.parse::<usize>().ok())
                    .is_some_and(|id| (s.blocks..s.blocks + h.nextn).contains(&id))
            });
        }
        if let Some(k) = reader.remaining.keys().next() {
            return Err(format!("Model has additional unsupported tensor {k}"));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|_| "Cannot start CPU team")?;
        Ok(Self {
            shape: s,
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "windows", target_os = "linux")
            ))]
            cuda: None,
            hybrid,
            layers,
            embedding,
            output,
            norm,
            tokenizer,
            eos,
            bos,
            end,
            pool,
            kv_cache_quant: super::KvCacheQuant::F32,
            reasoning: matches!(pre, "minicpm5" | "qwen35"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an installed supported GGUF with a byte-BPE vocabulary"]
    fn native_weight_rows_agree_with_expanded_reference() -> Result<(), String> {
        let path = std::env::var_os("RUSTMESH_TEST_GGUF").ok_or("missing model path")?;
        let path = Path::new(&path);
        let context = 2048;
        let budget = resident_bytes(path, context)?;
        let model = Model::load(path, context, 1)?;
        let text = "Three numbers in order: 238, 239, 240. 速度";
        let mut bytes = Vec::new();
        for token in model.tokenizer.encode(text, false)? {
            bytes.extend(model.tokenizer.decode(token)?);
        }
        assert_eq!(bytes, text.as_bytes());
        let mut checks = 0;
        let dense = model.layers.iter().map(|layer| {
            [
                (&layer.q, model.shape.dim),
                (&layer.k, model.shape.dim),
                (&layer.v, model.shape.dim),
                (&layer.down, model.shape.hidden),
                (&layer.up, model.shape.dim),
                (&layer.gate, model.shape.dim),
            ]
        });
        let hybrid = model
            .hybrid
            .iter()
            .map(|block| block.packed_projections(model.shape.dim));
        for group in dense.chain(hybrid) {
            for (matrix, width) in group {
                let mut input = vec![0.; width];
                let mut row = vec![0.; width];
                matrix.row(0, &mut input);
                for src in matrix.data.chunks_exact(matrix.stride).take(16) {
                    quant::unpack(matrix.kind, src, &mut row);
                    let dot = quant::dot(matrix.kind, src, &input);
                    let (exact, magnitude) = row
                        .iter()
                        .zip(&input)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .fold((0.0, 0.0), |(sum, mag), x| (sum + x, mag + x.abs()));
                    assert!((f64::from(dot) - exact).abs() <= 1e-5 * magnitude + 1e-10);
                    checks += 1;
                }
            }
        }
        assert!(checks > 0);
        println!("Native compressed rows checked={checks}, budget={budget}");
        Ok(())
    }
}
