//! In-process building blocks for the supervised, opt-in Rust worker.
//! No foreign engine ABI, system-wide model search or network fallback.
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "windows", target_os = "linux")
))]
mod cuda;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "windows", target_os = "linux")
))]
mod cuda_driver;
mod decode;
mod delta;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "windows", target_os = "linux")
))]
mod expert_cache;
mod grids;
mod hybrid;
mod iq;
mod quant;
mod tokens;
mod weights;

use serde_json::Value;
use std::time::Instant;
use tokens::Tokenizer;
pub use weights::resident_bytes;
use weights::{Layer, Matrix, Shape};

/// Supported KV cache precision modes for the native decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheQuant {
    #[default]
    F32,
    Q8_0,
    HorizonL4,
    TurboQuant4,
}

impl KvCacheQuant {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "f32" => Ok(Self::F32),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "horizon_l4" | "hkv" | "horizon" => Ok(Self::HorizonL4),
            "turboquant4" | "turboquant" | "tq4" => Ok(Self::TurboQuant4),
            other => Err(format!(
                "Unsupported native kv_cache_quant '{other}' (expected f32, q8_0, horizon_l4, or turboquant4)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8_0 => "q8_0",
            Self::HorizonL4 => "horizon_l4",
            Self::TurboQuant4 => "turboquant4",
        }
    }
}

/// Extract plain text from either a JSON string or an OpenAI text content-part array.
pub fn extract_message_text(content: &Value) -> Result<String, String> {
    match content {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                let obj = part
                    .as_object()
                    .ok_or("Each content part must be a JSON object")?;
                if obj.get("type").and_then(Value::as_str) != Some("text") {
                    return Err("Only text content parts are supported".into());
                }
                let text = obj
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or("Each text content part must include a string text field")?;
                out.push_str(text);
            }
            Ok(out)
        }
        _ => Err("Only text messages are supported".into()),
    }
}

/// Render OpenAI `system` / `developer` / `user` / `assistant` messages into Qwen3.5 / ChatML format.
pub fn render_chatml_prompt(
    messages: &[Value],
    thinking: bool,
    reasoning: bool,
    add_generation_prompt: bool,
) -> Result<String, String> {
    if thinking || messages.is_empty() {
        return Err("Native worker expects text messages without reasoning".into());
    }
    let mut rendered = String::new();
    for msg in messages {
        let raw_role = msg
            .get("role")
            .and_then(Value::as_str)
            .ok_or("Missing role")?;
        let role = match raw_role {
            "system" | "developer" => "system",
            "user" => "user",
            "assistant" => "assistant",
            _ => {
                return Err(
                    "Native worker only accepts unnamed system, user and assistant messages".into(),
                );
            }
        };
        let has_tool_calls = msg.get("tool_calls").is_some_and(|v| match v {
            Value::Null => false,
            Value::Array(arr) => !arr.is_empty(),
            _ => true,
        });
        let has_name = msg
            .get("name")
            .is_some_and(|v| !v.is_null() && v.as_str() != Some(""));
        if has_tool_calls || has_name {
            return Err(
                "Native worker only accepts unnamed system, user and assistant messages".into(),
            );
        }
        let content_val = msg
            .get("content")
            .ok_or("Only text messages are supported")?;
        let content = extract_message_text(content_val)?;
        if content.contains("<|im_start|>") || content.contains("<|im_end|>") {
            return Err("Message contains a reserved role marker".into());
        }
        rendered.push_str("<|im_start|>");
        rendered.push_str(role);
        rendered.push('\n');
        rendered.push_str(&content);
        rendered.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        rendered.push_str("<|im_start|>assistant\n");
        if reasoning {
            rendered.push_str("<think>\n\n</think>\n\n");
        }
    }
    Ok(rendered)
}

pub struct Model {
    shape: Shape,
    layers: Vec<Layer>,
    hybrid: Vec<hybrid::Block>,
    embedding: Matrix,
    norm: Vec<f32>,
    output: Matrix,
    tokenizer: Tokenizer,
    eos: u32,
    end: u32,
    bos: Option<u32>,
    reasoning: bool,
    kv_cache_quant: KvCacheQuant,
    pool: rayon::ThreadPool,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    ))]
    cuda: Option<std::sync::Arc<cuda::Device>>,
}
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub stopped: bool,
}

#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "windows", target_os = "linux")
)))]
impl Model {
    pub fn enable_cuda(&mut self, _budget_mib: u64) -> Result<(), String> {
        Err("Native CUDA is unavailable on this platform".into())
    }
    pub fn enable_cuda_on_device(
        &mut self,
        _budget_mib: u64,
        _device_index: i32,
    ) -> Result<(), String> {
        Err("Native CUDA is unavailable on this platform".into())
    }
    pub fn cuda_status(&self) -> Option<Value> {
        None
    }
}
impl Model {
    pub fn set_kv_cache_quant(&mut self, quant: &str) -> Result<(), String> {
        self.kv_cache_quant = KvCacheQuant::parse(quant)?;
        Ok(())
    }

    pub fn kv_cache_quant(&self) -> &'static str {
        self.kv_cache_quant.as_str()
    }

    /// Format the supported text-only ChatML roles without executing templates from a file.
    pub fn template(&self, messages: &[Value], thinking: bool) -> Result<String, String> {
        self.template_with_options(messages, thinking, true)
    }

    pub fn template_with_options(
        &self,
        messages: &[Value],
        thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        render_chatml_prompt(messages, thinking, self.reasoning, add_generation_prompt)
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        self.tokenize_with_options(text, true, true)
    }

    pub fn tokenize_with_options(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<u32>, String> {
        if text.len() > self.shape.ctx.saturating_mul(256).min(4 << 20) {
            return Err("Text exceeds native tokenisation budget".into());
        }
        let mut ids = self.tokenizer.encode(text, parse_special)?;
        if add_special {
            if let Some(b) = self.bos {
                ids.insert(0, b);
            }
        }
        Ok(ids)
    }

    pub fn generate(
        &mut self,
        ids: &[u32],
        max: usize,
        mut emit: impl FnMut(&str) -> bool,
    ) -> Result<Usage, String> {
        if ids.is_empty()
            || max == 0
            || ids.len().saturating_add(max) > self.shape.ctx
            || ids.iter().any(|t| *t as usize >= self.shape.vocab)
        {
            return Err("Native input or requested context out of range".into());
        }
        let started = Instant::now();
        let mut state = decode::Session::new(&self.shape, ids.len() + max, self.kv_cache_quant)?;
        let mut next = 0;
        for chunk in ids.chunks(decode::BATCH) {
            if !emit("") {
                return Err("Request cancelled".into());
            }
            next = self
                .pool
                .install(|| state.forward(self, chunk, state.past() + chunk.len() == ids.len()))?;
        }
        let prompt_ms = started.elapsed().as_secs_f64() * 1000.;
        let decode = Instant::now();
        let mut pending = Vec::new();
        let mut stopped = false;
        let mut completion_tokens = 0;
        for index in 0..max {
            if index > 0 {
                if !emit("") {
                    return Err("Request cancelled".into());
                }
                next = self.pool.install(|| state.forward(self, &[next], true))?;
            }
            completion_tokens += 1;
            if next == self.end || next == self.eos {
                stopped = true;
                break;
            }
            pending.extend(self.tokenizer.decode(next)?);
            if let Ok(piece) = std::str::from_utf8(&pending) {
                if !emit(piece) {
                    return Err("Request cancelled".into());
                }
                pending.clear();
            } else if pending.len() > 8 {
                return Err("Invalid UTF-8 in model response".into());
            }
        }
        if !pending.is_empty() && !emit(&String::from_utf8_lossy(&pending)) {
            return Err("Request cancelled".into());
        }
        Ok(Usage {
            prompt_tokens: ids.len(),
            completion_tokens,
            prompt_ms,
            decode_ms: decode.elapsed().as_secs_f64() * 1000.,
            stopped,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn kv_cache_quant_parses_f32_and_q8_0() {
        assert_eq!(KvCacheQuant::parse("f32").unwrap(), KvCacheQuant::F32);
        assert_eq!(KvCacheQuant::parse("auto").unwrap(), KvCacheQuant::F32);
        assert_eq!(KvCacheQuant::parse("q8_0").unwrap(), KvCacheQuant::Q8_0);
        assert_eq!(KvCacheQuant::parse("Q8_0").unwrap(), KvCacheQuant::Q8_0);
        assert_eq!(KvCacheQuant::parse("horizon_l4").unwrap(), KvCacheQuant::HorizonL4);
        assert_eq!(KvCacheQuant::parse("hkv").unwrap(), KvCacheQuant::HorizonL4);
        assert!(KvCacheQuant::parse("q4_0").is_err());
    }

    #[test]
    fn chatml_renders_system_user_and_multi_turn_conversations() {
        let single = vec![
            json!({"role": "system", "content": "You are concise."}),
            json!({"role": "user", "content": "Hello"}),
        ];
        let prompt = render_chatml_prompt(&single, false, true, true).unwrap();
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );

        let multi = vec![
            json!({"role": "developer", "content": [{"type": "text", "text": "Be precise."}], "name": null}),
            json!({"role": "user", "content": "2+2?"}),
            json!({"role": "assistant", "content": "4", "tool_calls": []}),
            json!({"role": "user", "content": "And 4+4?"}),
        ];
        let prompt_multi = render_chatml_prompt(&multi, false, false, true).unwrap();
        assert_eq!(
            prompt_multi,
            "<|im_start|>system\nBe precise.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\nAnd 4+4?<|im_end|>\n<|im_start|>assistant\n"
        );

        let no_gen = render_chatml_prompt(&single, false, true, false).unwrap();
        assert_eq!(
            no_gen,
            "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n"
        );
    }
}
