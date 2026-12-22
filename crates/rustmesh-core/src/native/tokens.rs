// SPDX-License-Identifier: Apache-2.0
//! Clean-room GGUF byte-BPE. Pretokenizer settings come from tokenizer metadata.
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

#[derive(Clone, Copy)]
enum Pre {
    Gpt2,
    Llama,
    MiniCpm,
    Qwen,
    Smol,
}

pub(super) struct Tokenizer {
    ids: HashMap<String, u32>,
    decoded: Vec<Vec<u8>>,
    bytes: [u32; 256],
    ranks: HashMap<(u32, u32), (usize, u32)>,
    specials: Vec<(String, u32)>,
    pre: Pre,
}

#[derive(Clone, Copy)]
struct Node {
    id: u32,
    prev: Option<usize>,
    next: Option<usize>,
    live: bool,
}

// Rank, left position, right position, old token IDs, merged token ID.
type Candidate = Reverse<(usize, usize, usize, u32, u32, u32)>;

impl Tokenizer {
    pub(super) fn new(
        tokens: Vec<String>,
        merges: Vec<String>,
        kinds: Vec<i32>,
        pre: &str,
    ) -> Result<Self, String> {
        let pre = match pre {
            "gpt2" | "gpt-2" | "default" | "" => Pre::Gpt2,
            "llama-bpe" => Pre::Llama,
            "minicpm5" => Pre::MiniCpm,
            "qwen35" => Pre::Qwen,
            "smollm" => Pre::Smol,
            other => return Err(format!("unsupported byte-BPE pretokenizer: {other}")),
        };
        if tokens.is_empty() || tokens.len() > u32::MAX as usize {
            return Err("invalid byte-BPE vocabulary size".into());
        }
        if !kinds.is_empty() && kinds.len() != tokens.len() {
            return Err("GGUF token types do not match vocabulary size".into());
        }
        let mut alphabet = HashMap::new();
        let mut extra = 256u32;
        for byte in 0..=255u8 {
            let scalar = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                u32::from(byte)
            } else {
                let scalar = extra;
                extra += 1;
                scalar
            };
            let character = char::from_u32(scalar).ok_or("invalid byte alphabet")?;
            alphabet.insert(character, byte);
        }
        let mut ids = HashMap::with_capacity(tokens.len());
        let mut decoded = Vec::with_capacity(tokens.len());
        let mut bytes = [u32::MAX; 256];
        let mut specials = Vec::new();
        for (index, token) in tokens.iter().enumerate() {
            let id = index as u32;
            if ids.insert(token.clone(), id).is_some() {
                return Err("duplicate GGUF token string".into());
            }
            let kind = kinds.get(index).copied().unwrap_or(1);
            let is_special = matches!(kind, 2..=4);
            let value = if is_special || kind == 5 {
                token.as_bytes().to_vec()
            } else if kind == 6 {
                let hex = token.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'));
                let byte = hex
                    .filter(|s| s.len() == 2)
                    .and_then(|s| u8::from_str_radix(s, 16).ok())
                    .ok_or("invalid GGUF byte fallback token")?;
                vec![byte]
            } else {
                token
                    .chars()
                    .map(|c| {
                        alphabet
                            .get(&c)
                            .copied()
                            .ok_or_else(|| format!("non-byte character in token {index}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            if !is_special && kind != 5 && value.len() == 1 {
                bytes[value[0] as usize] = id;
            }
            if is_special && !token.is_empty() {
                specials.push((token.clone(), id));
            }
            decoded.push(value);
        }
        // Some vocabularies omit individual control bytes. Validate the
        // actual input before building the merge heap, never substitute IDs.
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            let (left, right) = merge.split_once(' ').ok_or("invalid GGUF BPE merge")?;
            let a = ids.get(left).copied().ok_or("merge left token missing")?;
            let b = ids.get(right).copied().ok_or("merge right token missing")?;
            let combined = format!("{left}{right}");
            let id = ids.get(&combined).copied().ok_or("merged token missing")?;
            ranks.entry((a, b)).or_insert((rank, id));
        }
        Ok(Self {
            ids,
            decoded,
            bytes,
            ranks,
            specials,
            pre,
        })
    }

    pub(super) fn special(&self, name: &str) -> Option<u32> {
        self.ids.get(name).copied()
    }

    pub(super) fn decode(&self, id: u32) -> Result<Vec<u8>, String> {
        self.decoded
            .get(id as usize)
            .cloned()
            .ok_or_else(|| "token ID out of range".into())
    }

    pub(super) fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let found = if special {
                self.specials
                    .iter()
                    .filter_map(|(name, id)| rest.find(name).map(|at| (at, name.len(), *id)))
                    .min_by_key(|(at, len, _)| (*at, Reverse(*len)))
            } else {
                None
            };
            if let Some((at, len, id)) = found {
                self.ordinary(&rest[..at], &mut out)?;
                out.push(id);
                rest = &rest[at + len..];
            } else {
                self.ordinary(rest, &mut out)?;
                break;
            }
        }
        Ok(out)
    }

    fn ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<(), String> {
        // These models isolate numbers before applying the ByteLevel expression.
        let limit = match self.pre {
            Pre::MiniCpm => 3,
            Pre::Smol => 1,
            _ => 0,
        };
        if limit == 0 {
            return self.split(text, out);
        }
        let mut start = 0;
        let mut iter = text.char_indices().peekable();
        while let Some((at, c)) = iter.next() {
            if !c.is_numeric() {
                continue;
            }
            self.split(&text[start..at], out)?;
            let mut end = at + c.len_utf8();
            for _ in 1..limit {
                match iter.peek().copied() {
                    Some((next, digit)) if digit.is_numeric() => {
                        iter.next();
                        end = next + digit.len_utf8();
                    }
                    _ => break,
                }
            }
            self.bpe(&text[at..end], out)?;
            start = end;
        }
        self.split(&text[start..], out)
    }

    fn split(&self, text: &str, out: &mut Vec<u32>) -> Result<(), String> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let mut at = 0;
        let modern = matches!(self.pre, Pre::Llama | Pre::MiniCpm | Pre::Qwen);
        let digits = if matches!(self.pre, Pre::Qwen) { 1 } else { 3 };
        while at < chars.len() {
            let start = at;
            let suffix = &text[chars[at].0..];
            let contraction = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
                .iter()
                .find(|s| {
                    suffix.get(..s.len()).is_some_and(|part| {
                        if modern {
                            part.eq_ignore_ascii_case(s)
                        } else {
                            part == **s
                        }
                    })
                });
            if let Some(s) = contraction {
                at += s.len(); // Contractions contain only ASCII characters.
            } else {
                let first = chars[at].1;
                let next = chars.get(at + 1).map(|(_, c)| *c);
                let prefix_letter = next.is_some_and(letter)
                    && if modern {
                        first != '\r' && first != '\n' && !letter(first) && !first.is_numeric()
                    } else {
                        first == ' '
                    };
                if letter(first) || prefix_letter {
                    if prefix_letter {
                        at += 1;
                    }
                    while at < chars.len() && letter(chars[at].1) {
                        at += 1;
                    }
                } else if first.is_numeric()
                    || (!modern && first == ' ' && next.is_some_and(char::is_numeric))
                {
                    if first == ' ' {
                        at += 1;
                    }
                    let mut count = 0;
                    while at < chars.len()
                        && chars[at].1.is_numeric()
                        && (!modern || count < digits)
                    {
                        at += 1;
                        count += 1;
                    }
                } else if punctuation(first) || (first == ' ' && next.is_some_and(punctuation)) {
                    if first == ' ' {
                        at += 1;
                    }
                    while at < chars.len() && punctuation(chars[at].1) {
                        at += 1;
                    }
                    if modern {
                        while at < chars.len() && matches!(chars[at].1, '\r' | '\n') {
                            at += 1;
                        }
                    }
                } else {
                    while at < chars.len() && chars[at].1.is_whitespace() {
                        at += 1;
                    }
                    if modern {
                        // The newline alternative takes the last newline in the whitespace run.
                        if let Some(last) = (start..at)
                            .rev()
                            .find(|i| matches!(chars[*i].1, '\r' | '\n'))
                        {
                            at = last + 1;
                        } else if at < chars.len() && at - start > 1 {
                            at -= 1;
                        }
                    } else if at < chars.len() && at - start > 1 {
                        at -= 1;
                    }
                    if at == start {
                        at += 1;
                    }
                }
            }
            let begin = chars[start].0;
            let end = chars.get(at).map_or(text.len(), |(pos, _)| *pos);
            self.bpe(&text[begin..end], out)?;
        }
        Ok(())
    }

    fn offer(&self, nodes: &[Node], left: usize, heap: &mut BinaryHeap<Candidate>) {
        if let Some(right) = nodes[left].next {
            if let Some((rank, merged)) = self.ranks.get(&(nodes[left].id, nodes[right].id)) {
                heap.push(Reverse((
                    *rank,
                    left,
                    right,
                    nodes[left].id,
                    nodes[right].id,
                    *merged,
                )));
            }
        }
    }

    fn bpe(&self, text: &str, out: &mut Vec<u32>) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        if text.bytes().any(|b| self.bytes[b as usize] == u32::MAX) {
            return Err("Input contains a byte absent from the model vocabulary".into());
        }
        let mut nodes: Vec<Node> = text
            .bytes()
            .enumerate()
            .map(|(i, b)| Node {
                id: self.bytes[b as usize],
                prev: i.checked_sub(1),
                next: (i + 1 < text.len()).then_some(i + 1),
                live: true,
            })
            .collect();
        let mut heap = BinaryHeap::new();
        for i in 0..nodes.len() {
            self.offer(&nodes, i, &mut heap);
        }
        while let Some(Reverse((_, left, right, a, b, merged))) = heap.pop() {
            if !nodes[left].live
                || !nodes[right].live
                || nodes[left].next != Some(right)
                || nodes[left].id != a
                || nodes[right].id != b
            {
                continue;
            }
            nodes[left].id = merged;
            nodes[left].next = nodes[right].next;
            nodes[right].live = false;
            if let Some(next) = nodes[left].next {
                nodes[next].prev = Some(left);
            }
            if let Some(prev) = nodes[left].prev {
                self.offer(&nodes, prev, &mut heap);
            }
            self.offer(&nodes, left, &mut heap);
        }
        out.extend(nodes.into_iter().filter(|n| n.live).map(|n| n.id));
        Ok(())
    }
}

// Rust's Alphabetic property includes characters beyond Unicode L.
// Exact category and non-ASCII case-fold parity are not claimed here.
fn letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}
fn punctuation(c: char) -> bool {
    !c.is_whitespace() && !letter(c) && !c.is_numeric()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::render_chatml_prompt;
    use serde_json::json;

    fn qwen35_test_tokenizer() -> Tokenizer {
        let mut tokens = Vec::new();
        let mut kinds = Vec::new();
        let mut extra = 256u32;
        for byte in 0..=255u8 {
            let scalar = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                u32::from(byte)
            } else {
                let s = extra;
                extra += 1;
                s
            };
            tokens.push(char::from_u32(scalar).unwrap().to_string());
            kinds.push(1);
        }
        for special in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
            tokens.push(special.to_string());
            kinds.push(3);
        }
        Tokenizer::new(tokens, Vec::new(), kinds, "qwen35").unwrap()
    }

    #[test]
    fn tokenizes_system_user_and_multi_turn_chatml_prompts_cleanly() {
        let tok = qwen35_test_tokenizer();
        let im_start = tok.special("<|im_start|>").unwrap();
        let im_end = tok.special("<|im_end|>").unwrap();
        let think_open = tok.special("<think>").unwrap();
        let think_close = tok.special("</think>").unwrap();

        let two_msg = vec![
            json!({"role": "system", "content": "You are a precise assistant."}),
            json!({"role": "user", "content": "Say hi"}),
        ];
        let prompt = render_chatml_prompt(&two_msg, false, true, true).unwrap();
        let ids = tok.encode(&prompt, true).unwrap();
        assert_eq!(ids[0], im_start);
        assert!(ids.contains(&im_end));
        assert!(ids.contains(&think_open));
        assert!(ids.contains(&think_close));
        let mut decoded = Vec::new();
        for id in &ids {
            decoded.extend(tok.decode(*id).unwrap());
        }
        assert_eq!(String::from_utf8(decoded).unwrap(), prompt);

        let four_msg = vec![
            json!({"role": "system", "content": "Reply with one word."}),
            json!({"role": "user", "content": "First?"}),
            json!({"role": "assistant", "content": "Alpha"}),
            json!({"role": "user", "content": "Second?"}),
        ];
        let prompt4 = render_chatml_prompt(&four_msg, false, true, true).unwrap();
        let ids4 = tok.encode(&prompt4, true).unwrap();
        assert_eq!(
            ids4.iter().filter(|&&id| id == im_start).count(),
            5,
            "4 messages + assistant generation header"
        );
        assert_eq!(ids4.iter().filter(|&&id| id == im_end).count(), 4);
        let mut decoded4 = Vec::new();
        for id in &ids4 {
            decoded4.extend(tok.decode(*id).unwrap());
        }
        assert_eq!(String::from_utf8(decoded4).unwrap(), prompt4);

        // With parse_special=false, special tokens are split as ordinary bytes rather than control IDs.
        let raw_ids = tok.encode("<|im_start|>system\n", false).unwrap();
        assert!(!raw_ids.contains(&im_start));
    }
}
