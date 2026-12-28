//! Transport for Studio's interactive single-turn prompt. Never log prompt, key or model output.
use crate::api::ClusterLiveSnapshot;
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[derive(Clone, Debug, Eq)]
pub(crate) struct Target {
    pub id: String,
    pub pid: u64,
    pub alias: String,
    pub engine: String,
    pub peers: Vec<String>,
    pub hosted: bool,
    pub verified: bool,
    pub max_output_tokens: Option<u32>,
}
impl PartialEq for Target {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.alias == other.alias
            && self.hosted == other.hosted
            && (self.hosted
                || (self.pid == other.pid
                    && self.engine == other.engine
                    && self.peers == other.peers))
    }
}

impl Target {
    pub fn ready(snap: &ClusterLiveSnapshot) -> Vec<Self> {
        if !snap.online
            || snap
                .last_ws_frame_at
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(12))
        {
            return Vec::new();
        }
        let state = &snap.compute_state;
        let strict = state.get("managed_chat_pid_pin").and_then(Value::as_bool) == Some(true);
        let mut targets: Vec<Self> = state
            .get("managed_os_workers")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|w| {
                if w.get("ready")? != true || w.get("alive")? != true {
                    return None;
                }
                let text = |key: &str| {
                    w.get(key)?
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                };
                let engine = text("engine")?;
                let peers = w
                    .get("rpc_peers")?
                    .as_array()?
                    .iter()
                    .map(|p| p.as_str().filter(|s| !s.is_empty()).map(str::to_owned))
                    .collect::<Option<Vec<_>>>()?;
                if (peers.is_empty() && engine == "llama_server_rpc")
                    || (!peers.is_empty() && !strict)
                {
                    return None;
                }
                Some(Self {
                    id: text("worker_id")?,
                    pid: w.get("pid")?.as_u64().filter(|&v| v > 0)?,
                    alias: text("served_model_alias")?,
                    engine,
                    peers,
                    hosted: false,
                    verified: true,
                    max_output_tokens: None,
                })
            })
            .collect();
        for endpoint in state
            .get("attached_endpoints")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let state = endpoint.get("state").and_then(Value::as_str);
            if state != Some("ready")
                || endpoint.get("studio_allowed").and_then(Value::as_bool) != Some(true)
            {
                continue;
            }
            let max_output_tokens = endpoint
                .get("max_output_tokens")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0);
            let Some(id) = endpoint
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty() && !id.contains('/'))
            else {
                continue;
            };
            let label = endpoint
                .get("label")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(id);
            let prefix = format!("cloud/{id}/");
            for model in endpoint
                .get("models")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if model.get("routable").and_then(Value::as_bool) != Some(true) {
                    continue;
                }
                let Some(alias) = model
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| s.starts_with(&prefix) && s.len() > prefix.len())
                else {
                    continue;
                };
                targets.push(Self {
                    id: id.to_owned(),
                    pid: 0,
                    alias: alias.to_owned(),
                    engine: label.to_owned(),
                    peers: Vec::new(),
                    hosted: true,
                    verified: true,
                    max_output_tokens,
                });
            }
        }
        targets.sort_by(|a, b| {
            b.verified
                .cmp(&a.verified)
                .then_with(|| a.alias.cmp(&b.alias))
        });
        targets
    }
    pub fn needs_permit(&self) -> bool {
        self.hosted || !self.peers.is_empty()
    }
    pub fn label(&self) -> String {
        if self.hosted {
            return format!("{}   ·   {}   ·   Live hosted", self.alias, self.engine);
        }
        format!(
            "{}   ·   {}   ·   PID {}",
            self.alias,
            crate::theme::humanize_display_token(&self.engine),
            self.pid
        )
    }
}

pub(crate) struct Query {
    pub base: String,
    pub key: Option<String>,
    pub target: Target,
    pub prompt: String,
    pub temperature: f32,
    pub limit: u32,
    pub deadline: u32,
    pub no_thinking: bool,
    pub cloud_consent: bool,
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Readings {
    pub queue_ms: Option<u64>,
    pub input: Option<u64>,
    pub slot: Option<u64>,
    pub measured: bool,
    pub first: Option<Duration>,
    pub visible: Option<Duration>,
    pub prefill: Option<f64>,
    pub decode: Option<f64>,
    pub output: Option<u64>,
    pub predicted: Option<u64>,
    pub prompt: Option<u64>,
    pub elapsed: Option<Duration>,
}
impl Readings {
    pub fn mismatch(&self) -> bool {
        self.output.zip(self.predicted).is_some_and(|(a, b)| a != b)
    }
    pub fn wall_rate(&self) -> Option<f64> {
        let secs = self.elapsed?.as_secs_f64();
        let n = self.output?;
        (secs > 0. && !self.mismatch()).then_some(n as f64 / secs)
    }
}
pub(crate) enum Event {
    Data(String, Readings),
    Finished(String, Readings),
    Error(String),
}
pub(crate) struct Channel {
    pub tx: mpsc::Sender<Event>,
    pub ctx: egui::Context,
}
impl Channel {
    async fn send(&self, event: Event) -> Result<(), String> {
        self.tx
            .send(event)
            .await
            .map_err(|_| "Window closed".to_owned())?;
        self.ctx.request_repaint();
        Ok(())
    }
}
impl Query {
    pub async fn run(self, ui: Channel) {
        let start = Instant::now();
        let budget = Duration::from_secs(self.deadline.into());
        let result = tokio::time::timeout(budget, self.receive(start, &ui)).await;
        let message = match result {
            Err(_) => "Time limit reached. The reply is incomplete.".to_owned(),
            Ok(Err(error)) => error,
            Ok(Ok(())) => return,
        };
        let _ = ui.send(Event::Error(message)).await;
    }

    async fn receive(self, start: Instant, ui: &Channel) -> Result<(), String> {
        let budget = self.deadline.saturating_mul(1000);
        let w = self.target;
        if w.hosted && !self.cloud_consent {
            return Err("Authorise hosted processing for this run before sending.".into());
        }
        if w.hosted && (!w.alias.starts_with(&format!("cloud/{}/", w.id)) || w.id.contains('/')) {
            return Err("The selected hosted model route is invalid.".into());
        }
        if w.max_output_tokens.is_some_and(|cap| self.limit > cap) {
            return Err("Reply limit exceeds the attached endpoint maximum.".into());
        }
        let mut body = json!({"model":w.alias,"stream":true,"stream_options":{"include_usage":true},
            "messages":[{"role":"user","content":self.prompt}],"temperature":self.temperature,"max_tokens":self.limit});
        if self.no_thinking && !w.hosted {
            body["chat_template_kwargs"] = json!({"enable_thinking":false});
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .build()
            .map_err(|_| "Cannot prepare the gateway connection.")?;
        let mut request = client.post(format!(
            "{}/v1/chat/completions",
            self.base.trim_end_matches('/')
        ));
        if w.hosted {
            request = request.header("x-rustmesh-allow-cloud", "true");
        } else {
            request = request
                .header("x-rustmesh-worker-id", &w.id)
                .header("x-rustmesh-worker-pid", w.pid)
                .header("x-rustmesh-cache", "off");
        }
        for prefix in rustmesh_core::GATEWAY_HEADER_PREFIXES {
            request = request
                .header(format!("{prefix}priority"), "tier1_foreground_project")
                .header(format!("{prefix}project"), "rustmesh-studio")
                .header(format!("{prefix}slo-ms"), budget)
                .header(format!("{prefix}jit-load"), "off");
            if !w.hosted && w.peers.is_empty() {
                request = request.header(format!("{prefix}privacy"), "local-only");
            }
        }
        if let Some(k) = self.key {
            request = if w.hosted {
                request.bearer_auth(k)
            } else {
                request.header("x-api-key", k)
            };
        }
        let mut response = request
            .json(&body)
            .send()
            .await
            .map_err(|_| "Gateway request failed. Check the connection and model route.")?;
        let status = response.status();
        if !status.is_success() {
            if status.as_u16() == 422 {
                if let Ok(v) = response.json::<Value>().await {
                    let e = &v["error"];
                    if e["type"] == "context_length_exceeded" {
                        if let (Some(i), Some(s), Some(r)) = (
                            e["input_tokens"].as_u64(),
                            e["slot_tokens"].as_u64(),
                            e["remaining_tokens"].as_u64(),
                        ) {
                            let source = if e["measured"] == true {
                                "Tokenised"
                            } else {
                                "Estimated"
                            };
                            let advice = if r == 0 {
                                "Shorten the prompt or increase context.".to_owned()
                            } else {
                                format!("Set the reply limit to {r} or fewer tokens.")
                            };
                            return Err(format!(
                                "{source} prompt uses {i} of {s} tokens. {advice}"
                            ));
                        }
                    }
                }
            }
            return Err(format!(
                "Gateway returned HTTP {}. Check model availability and access.",
                status.as_u16()
            ));
        }
        let h = |name: &str| response.headers().get(name).and_then(|v| v.to_str().ok());
        if !h("content-type").is_some_and(|s| {
            s.split(';')
                .next()
                .is_some_and(|t| t.trim().eq_ignore_ascii_case("text/event-stream"))
        }) || h("x-rustmesh-execution-mode")
            != Some(if w.hosted {
                "attached_endpoint"
            } else {
                "managed_os_worker"
            })
            || h("x-rustmesh-routed-node") != Some(w.id.as_str())
        {
            return Err("The gateway did not confirm the selected model route and stream.".into());
        }
        let number = |name| h(name).and_then(|s| s.parse::<u64>().ok());
        let mut metrics = Readings {
            queue_ms: number("x-rustmesh-queue-wait-ms"),
            input: (!w.hosted)
                .then(|| number("x-rustmesh-input-tokens"))
                .flatten(),
            slot: (!w.hosted)
                .then(|| number("x-rustmesh-slot-tokens"))
                .flatten(),
            measured: !w.hosted && h("x-rustmesh-input-source") == Some("worker-tokenizer"),
            ..Default::default()
        };
        ui.send(Event::Data(String::new(), metrics)).await?;
        let mut finish = None;
        let mut line = Vec::new();
        let mut data = Vec::new();
        let mut total = 0usize;
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "Connection lost before the reply finished.")?
        {
            for part in chunk.split_inclusive(|&b| b == b'\n') {
                if line.len() + part.len() + data.len() > 1024 * 1024 {
                    return Err("The gateway sent an oversized event.".into());
                }
                line.extend_from_slice(part);
                if line.last() != Some(&b'\n') {
                    continue;
                }
                line.pop();
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                if !line.is_empty() {
                    if let Some(raw) = line.strip_prefix(b"data:") {
                        if !data.is_empty() {
                            data.push(b'\n');
                        }
                        data.extend_from_slice(raw.strip_prefix(b" ").unwrap_or(raw));
                    }
                    line.clear();
                    continue;
                }
                if data.is_empty() {
                    continue;
                }
                let elapsed = start.elapsed();
                if data.as_slice() == b"[DONE]" {
                    let reason = finish.ok_or("Stream ended without a finish reason.")?;
                    metrics.elapsed = Some(elapsed);
                    return ui.send(Event::Finished(reason, metrics)).await;
                }
                let v: Value = serde_json::from_slice(&data)
                    .map_err(|_| "The gateway returned invalid stream data.")?;
                data.clear();
                if !v["error"].is_null() {
                    return Err("The model reported an error during generation.".into());
                }
                let choice = &v["choices"][0];
                if let Some(reason) = choice["finish_reason"].as_str() {
                    finish = Some(reason.to_owned());
                }
                let delta = &choice["delta"];
                let text = delta["content"].as_str().unwrap_or_default();
                if !text.is_empty()
                    || ["reasoning_content", "reasoning"]
                        .iter()
                        .any(|key| delta[*key].as_str().is_some_and(|s| !s.is_empty()))
                {
                    metrics.first.get_or_insert(elapsed);
                }
                if !text.trim().is_empty() {
                    metrics.visible.get_or_insert(elapsed);
                }
                let timing = &v["timings"];
                let rate = |key: &str| crate::theme::measured_rate(timing.get(key));
                metrics.prefill = rate("prompt_per_second").or(metrics.prefill);
                metrics.decode = rate("predicted_per_second").or(metrics.decode);
                metrics.predicted = timing["predicted_n"].as_u64().or(metrics.predicted);
                metrics.prompt = v["usage"]["prompt_tokens"].as_u64().or(metrics.prompt);
                metrics.output = v["usage"]["completion_tokens"].as_u64().or(metrics.output);
                total += text.len();
                if total > 4 * 1024 * 1024 {
                    return Err("Reply exceeded the local display limit.".into());
                }
                ui.send(Event::Data(text.to_owned(), metrics)).await?;
            }
        }
        Err("Connection closed before the end of the stream.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_ready_excludes_unverified_and_catalog_hosted_models() {
        let snap = ClusterLiveSnapshot {
            online: true,
            last_ws_frame_at: Some(Instant::now()),
            compute_state: json!({
                "managed_chat_pid_pin": true,
                "managed_os_workers": [{
                    "worker_id": "live-worker-1",
                    "pid": 4242,
                    "ready": true,
                    "alive": true,
                    "engine": "llama_server",
                    "served_model_alias": "live-local-model",
                    "rpc_peers": []
                }],
                "attached_endpoints": [
                    {
                        "id": "vertex",
                        "label": "Vertex AI",
                        "state": "catalog",
                        "studio_allowed": true,
                        "models": [
                            { "id": "cloud/vertex/google/unverified-a", "routable": false }
                        ]
                    },
                    {
                        "id": "vertex-ready",
                        "label": "Vertex AI",
                        "state": "ready",
                        "studio_allowed": true,
                        "models": [
                            { "id": "cloud/vertex-ready/unverified-b", "routable": false },
                            { "id": "cloud/vertex-ready/verified-live", "routable": true }
                        ]
                    }
                ]
            }),
            ..Default::default()
        };

        let targets = Target::ready(&snap);
        let aliases: Vec<&str> = targets.iter().map(|t| t.alias.as_str()).collect();
        assert!(aliases.contains(&"live-local-model"));
        assert!(aliases.contains(&"cloud/vertex-ready/verified-live"));
        assert!(!aliases.contains(&"cloud/vertex/google/unverified-a"));
        assert!(!aliases.contains(&"cloud/vertex-ready/unverified-b"));
        assert!(targets.iter().all(|t| t.verified));
    }
}
