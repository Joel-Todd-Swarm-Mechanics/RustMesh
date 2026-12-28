//! Validate a rendered, text-only chat against the selected decoder slot.
//! Only supervised llama-server children receive these private requests.
use super::*;
use crate::process_supervisor::{RealProcessSupervisor, RoutedWorkerTarget};
use serde::de::DeserializeOwned;

#[derive(Debug, Clone, Copy)]
pub(crate) struct PromptSize {
    pub(crate) input: u32,
    pub(crate) slot: u32,
    pub(crate) measured: bool,
}

impl PromptSize {
    pub(crate) fn fits(self, output: u32) -> bool {
        self.input
            .checked_add(output)
            .is_some_and(|total| total <= self.slot)
    }

    pub(super) fn label(self, res: &mut Response) {
        let h = res.headers_mut();
        h.insert("x-rustmesh-input-tokens", self.input.into());
        h.insert("x-rustmesh-slot-tokens", self.slot.into());
        let kind = if self.measured {
            "worker-tokenizer"
        } else {
            "estimate"
        };
        h.insert(
            "x-rustmesh-input-source",
            header::HeaderValue::from_static(kind),
        );
    }

    pub(crate) fn too_long(self, output: u32, id: &str) -> Response {
        let mut res = (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({
            "ok":false,"request_id":id,
            "error":{
                "type":"context_length_exceeded",
                "message":"The prompt and requested reply exceed this worker's slot. Shorten the conversation, reduce the reply limit or select a larger context.",
                "input_tokens":self.input, "max_output_tokens":output,
                "slot_tokens":self.slot, "remaining_tokens":self.slot.saturating_sub(self.input),
                "measured":self.measured
            }
        }))).into_response();
        self.label(&mut res);
        res
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum SizingError {
    Changed,
    Invalid,
    Oversize,
    Unavailable,
    Timeout,
}

impl SizingError {
    pub(super) fn response(self, id: &str) -> Response {
        let (status, description) = match self {
            Self::Changed => (
                StatusCode::CONFLICT,
                "The worker changed during prompt sizing.",
            ),
            Self::Invalid => (
                StatusCode::BAD_REQUEST,
                "The selected worker rejected the chat template or tokenisation request.",
            ),
            Self::Oversize => (
                StatusCode::PAYLOAD_TOO_LARGE,
                "The rendered prompt exceeds the gateway sizing limit.",
            ),
            Self::Unavailable => (
                StatusCode::BAD_GATEWAY,
                "The selected worker could not size this prompt.",
            ),
            Self::Timeout => (
                StatusCode::GATEWAY_TIMEOUT,
                "The prompt sizing deadline elapsed.",
            ),
        };
        (
            status,
            Json(json!({"ok":false, "request_id":id, "error":{
                "type":"prompt_sizing_failed", "message":description
            }})),
        )
            .into_response()
    }
}

// Do not forward client credentials, follow redirects or use a system proxy.
// Limit both declared and chunked bodies before deserialising a worker response.
async fn post<T: DeserializeOwned>(
    url: reqwest::Url,
    body: &Value,
) -> Result<Option<T>, SizingError> {
    use SizingError::*;
    const MAX_BYTES: usize = 16 << 20;
    static LOCAL: std::sync::OnceLock<Option<reqwest::Client>> = std::sync::OnceLock::new();
    let client = LOCAL
        .get_or_init(|| {
            reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .ok()
        })
        .as_ref()
        .ok_or(Unavailable)?;
    // Pure read-only sizing POSTs (`/tokenize`, `/apply-template`) safely retry with bounded
    // progressive backoff if a stale keep-alive loopback socket resets or the host OS briefly
    // exhausts ephemeral TCP ports (Windows WSAEADDRINUSE / os error 10048).
    let backoffs_ms = [200u64, 500, 1_000, 2_000, 3_000];
    let mut response_opt = None;
    for attempt in 0..=backoffs_ms.len() {
        match client.post(url.clone()).json(body).send().await {
            Ok(r) => {
                response_opt = Some(r);
                break;
            }
            Err(_) if attempt < backoffs_ms.len() => {
                tokio::time::sleep(Duration::from_millis(backoffs_ms[attempt])).await;
            }
            Err(_) => return Err(Unavailable),
        }
    }
    let mut response = response_opt.ok_or(Unavailable)?;
    match response.status().as_u16() {
        404 | 405 | 501 => return Ok(None),
        400 | 422 => return Err(Invalid),
        413 => return Err(Oversize),
        200 => {}
        _ => return Err(Unavailable),
    }
    let size = response.content_length().unwrap_or(0);
    if size > MAX_BYTES as u64 {
        return Err(Oversize);
    }
    let mut bytes = Vec::with_capacity(size as usize);
    while let Some(chunk) = response.chunk().await.map_err(|_| Unavailable)? {
        if chunk.len() > MAX_BYTES - bytes.len() {
            return Err(Oversize);
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|_| Unavailable)
}

#[derive(serde::Deserialize)]
struct Rendered {
    prompt: String,
}

#[derive(serde::Deserialize)]
struct TokenIds {
    tokens: Vec<u32>,
}

// Cache only exact rendered-prompt fingerprints and counts, never prompt text.
// Re-render on every request so template time/options cannot stale the count.
type TokenCountCache = std::collections::VecDeque<(blake3::Hash, u32, Instant)>;
static TOKEN_COUNTS: std::sync::OnceLock<Mutex<TokenCountCache>> = std::sync::OnceLock::new();

fn cached_count(key: blake3::Hash, input: Option<u32>) -> Option<u32> {
    let mut entries = TOKEN_COUNTS.get_or_init(Default::default).lock().ok()?;
    entries.retain(|(_, _, at)| at.elapsed() < CHAT_ATTEMPT_TIMEOUT);
    if let Some(input) = input {
        entries.retain(|(old, _, _)| old != &key);
        while entries.len() >= 64 { entries.pop_front(); }
        entries.push_back((key, input, Instant::now()));
        Some(input)
    } else {
        entries.iter().find(|(old, _, _)| old == &key).map(|(_, input, _)| *input)
    }
}

#[test]
fn token_count_cache_never_reuses_a_different_fingerprint() {
    let first = blake3::hash(b"count-cache-first");
    let second = blake3::hash(b"count-cache-second");
    assert_eq!(cached_count(first, Some(9)), Some(9));
    assert_eq!(cached_count(first, None), Some(9));
    assert_eq!(cached_count(second, None), None);
    let size = PromptSize { input: 9, slot: 10, measured: true };
    assert!(size.fits(1));
    assert!(!size.fits(u32::MAX));
}

// Image, audio and video inputs may expand into model-specific embeddings.
// Tokenising their textual markers is not a valid measurement.
fn text_only(body: &Value) -> bool {
    body.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|messages| {
            !messages.is_empty()
                && messages.iter().all(|msg| match msg.get("content") {
                    Some(Value::String(_)) => true,
                    Some(Value::Array(parts)) => parts.iter().all(|p| {
                        p.get("type").and_then(Value::as_str) == Some("text")
                            && p.get("text").is_some_and(Value::is_string)
                    }),
                    None | Some(Value::Null) => msg.get("tool_calls").is_some_and(Value::is_array),
                    _ => false,
                })
        })
}

pub(crate) async fn inspect(
    supervisor: &Mutex<RealProcessSupervisor>,
    target: &RoutedWorkerTarget,
    since: Instant,
    body: &Value,
    estimate: u32,
    budget: Duration,
) -> Result<Option<PromptSize>, SizingError> {
    use SizingError::*;
    let current = || {
        let mut sup = supervisor.lock().map_err(|_| Unavailable)?;
        if !sup.route_still_current(target, since) {
            return Err(Changed);
        }
        Ok(sup.chat_slot_context(target))
    };
    let Some(slot) = current()? else {
        return Ok(None);
    };
    let fallback = PromptSize {
        input: estimate,
        slot,
        measured: false,
    };
    if !text_only(body) {
        return Ok(Some(fallback));
    }
    let base = reqwest::Url::parse(&target.base_url).map_err(|_| Unavailable)?;
    if base.scheme() != "http"
        || base.host_str() != Some("127.0.0.1")
        || base.port().is_none()
        || !base.username().is_empty()
        || base.password().is_some()
        || base.path().trim_end_matches('/') != "/v1"
        || base.query().is_some()
        || base.fragment().is_some()
    {
        return Err(Unavailable);
    }
    let measure = async {
        let url = |path| base.join(path).map_err(|_| Unavailable);
        let Some(rendered) = post::<Rendered>(url("/apply-template")?, body).await? else {
            return Ok(fallback);
        };
        current()?;
        let key = blake3::hash(&serde_json::to_vec(&(
            &target.worker_id, target.pid, &target.base_url,
            &target.served_model_alias, &rendered.prompt,
        )).map_err(|_| Unavailable)?);
        if let Some(input) = cached_count(key, None) {
            return Ok(PromptSize { input, slot, measured: true });
        }
        let request = json!({"content":rendered.prompt, "add_special":true, "parse_special":true});
        let tokens = post::<TokenIds>(url("/tokenize")?, &request).await?;
        current()?;
        let Some(tokens) = tokens else {
            return Ok(fallback);
        };
        let input = u32::try_from(tokens.tokens.len()).map_err(|_| Oversize)?;
        if input == 0 {
            return Err(Unavailable);
        }
        cached_count(key, Some(input));
        Ok(PromptSize {
            input,
            slot,
            measured: true,
        })
    };
    tokio::time::timeout(budget.min(CHAT_RECOVERY_TIMEOUT), measure)
        .await
        .map_err(|_| Timeout)?
        .map(Some)
}
