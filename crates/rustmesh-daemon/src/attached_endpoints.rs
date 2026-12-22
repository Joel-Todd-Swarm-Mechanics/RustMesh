//! Explicit, operator-attached hosted services. They never participate in GPU allocation.
use axum::{
    body::Body,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures_util::StreamExt;
use reqwest::{Client, RequestBuilder};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const INVENTORY_TTL: Duration = Duration::from_secs(300);
const MAX_BYTES: usize = 8 << 20;
const DEFER: &str = "The service is checking its inventory. No request was sent.";
const UNAUTHORISED: &str = "Service credentials rejected during inventory.";
const LIMIT_ERROR: &str = "Supply one bounded reply within the attached service's output limit.";
type Failure = &'static str;

#[derive(Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Service {
    id: String,
    label: String,
    projects: BTreeSet<String>,
    max_output_tokens: u32,
    provider: Provider,
}

#[derive(Clone, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum Provider {
    Vertex {
        project: String,
        location: String,
        publisher: String,
        #[serde(default)]
        inventory_locations: BTreeSet<String>,
    },
    Openai {
        base_url: String,
        token_env: Option<String>,
    },
}

fn slug(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn model_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 512
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/.-_:@+".contains(&b))
        && id.split('/').all(|part| !matches!(part, "" | "." | ".."))
}

impl Service {
    fn valid(&self) -> bool {
        if !slug(&self.id)
            || self.label.trim().is_empty()
            || self.label.len() > 120
            || self.max_output_tokens == 0
            || self.projects.is_empty()
        {
            return false;
        }
        match &self.provider {
            Provider::Vertex {
                project,
                location,
                publisher,
                inventory_locations,
            } => {
                slug(project)
                    && slug(location)
                    && slug(publisher)
                    && inventory_locations.len() <= 128
                    && inventory_locations.iter().all(|s| slug(s))
            }
            Provider::Openai {
                base_url,
                token_env,
            } => {
                reqwest::Url::parse(base_url).is_ok_and(|url| {
                    url.scheme() == "https"
                        && url.host_str().is_some()
                        && url.username().is_empty()
                        && url.password().is_none()
                        && url.query().is_none()
                        && url.fragment().is_none()
                }) && token_env
                    .as_ref()
                    .is_none_or(|key| slug(key) && key.starts_with("RUSTMESH_SERVICE_"))
            }
        }
    }

    fn alias(&self, model: &str) -> String {
        format!("cloud/{}/{model}", self.id)
    }

    fn chat_url(&self) -> String {
        match &self.provider {
            Provider::Vertex { project, location, .. } => format!(
                "{}/v1beta1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions",
                vertex_host(location)
            ),
            Provider::Openai { base_url, .. } => format!("{}/chat/completions", base_url.trim_end_matches('/')),
        }
    }
}

fn vertex_host(location: &str) -> String {
    if location == "global" {
        "https://aiplatform.googleapis.com".into()
    } else {
        format!("https://{location}-aiplatform.googleapis.com")
    }
}

fn load_config() -> Result<Vec<Service>, Failure> {
    use std::io::Read;
    const INVALID: Failure = "Check the private attached-endpoints.json configuration.";
    let path = crate::runtime_dir_path().join("attached-endpoints.json");
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err(INVALID),
    };
    let mut bytes = Vec::new();
    file.take(262_145)
        .read_to_end(&mut bytes)
        .map_err(|_| INVALID)?;
    if bytes.len() > 262_144 {
        return Err(INVALID);
    }
    let config: Vec<Service> = serde_json::from_slice(&bytes).map_err(|_| INVALID)?;
    let mut ids = BTreeSet::new();
    if config.len() > 64
        || config
            .iter()
            .any(|s| !s.valid() || !ids.insert(s.id.to_ascii_lowercase()))
    {
        return Err(INVALID);
    }
    Ok(config)
}

type Token = Option<(Instant, String)>;
static TOKEN: tokio::sync::Mutex<Token> = tokio::sync::Mutex::const_new(None);

async fn vertex_token() -> Result<String, Failure> {
    let mut guard = TOKEN.lock().await;
    if let Some((at, token)) = &*guard {
        // The CLI can return a token part-way through its lifetime. Look it up
        // again at the next inventory cycle, not 45 minutes after reading it.
        if at.elapsed() < INVENTORY_TTL {
            return Ok(token.clone());
        }
    }
    const AUTH: Failure =
        "Vertex credentials unavailable. Check the gateway user's Google Cloud CLI sign-in.";
    #[cfg(windows)]
    let mut cmd = tokio::process::Command::new("gcloud.cmd");
    #[cfg(not(windows))]
    let mut cmd = tokio::process::Command::new("gcloud");
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    cmd.args(["auth", "print-access-token", "--quiet"])
        .env("CLOUDSDK_CORE_DISABLE_PROMPTS", "1")
        .env("CLOUDSDK_COMPONENT_MANAGER_DISABLE_UPDATE_CHECK", "true")
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    let output = tokio::time::timeout(Duration::from_secs(15), cmd.output())
        .await
        .map_err(|_| AUTH)?
        .map_err(|_| AUTH)?;
    let token = String::from_utf8(output.stdout)
        .map_err(|_| AUTH)?
        .trim()
        .to_string();
    if !output.status.success() || token.is_empty() || token.contains(char::is_whitespace) {
        return Err(AUTH);
    }
    *guard = Some((Instant::now(), token.clone()));
    Ok(token)
}

async fn client(service: &Service) -> Result<Client, Failure> {
    let mut headers = reqwest::header::HeaderMap::new();
    let secret = match &service.provider {
        Provider::Vertex { project, .. } => {
            headers.insert(
                "x-goog-user-project",
                project.parse().map_err(|_| "Invalid project.")?,
            );
            Some(vertex_token().await?)
        }
        Provider::Openai { token_env, .. } => token_env
            .as_ref()
            .map(|key| {
                std::env::var(key)
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or("Service credential unavailable.")
            })
            .transpose()?,
    };
    if let Some(token) = secret {
        let mut value = reqwest::header::HeaderValue::from_str(&format!("Bearer {token}"))
            .map_err(|_| "Credential rejected.")?;
        value.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, value);
    }
    Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .default_headers(headers)
        .connect_timeout(Duration::from_secs(8))
        .build()
        .map_err(|_| "Cannot initialise HTTPS.")
}

async fn read_json(mut response: reqwest::Response) -> Result<Value, Failure> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| "Service response interrupted.")?
    {
        if chunk.len() > MAX_BYTES - bytes.len() {
            return Err("Service response too large.");
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes).map_err(|_| "Invalid service response.")
}

async fn pages(request: RequestBuilder, field: &str) -> Result<Vec<Value>, Failure> {
    const ERROR: Failure = "Inventory unavailable. Check service access and location.";
    let mut rows = Vec::new();
    let mut token = None::<String>;
    for _ in 0..32 {
        let mut page = request.try_clone().ok_or(ERROR)?;
        if let Some(t) = token {
            page = page.query(&[("pageToken", t)]);
        }
        let response = page
            .timeout(Duration::from_secs(12))
            .send()
            .await
            .map_err(|_| ERROR)?;
        match response.status() {
            StatusCode::UNAUTHORIZED => return Err(UNAUTHORISED),
            StatusCode::FORBIDDEN => {
                return Err("Inventory access denied. Check project permissions and location.")
            }
            StatusCode::TOO_MANY_REQUESTS => return Err("Service inventory rate limited."),
            status if !status.is_success() => return Err(ERROR),
            _ => {}
        }
        let mut data = read_json(response).await?;
        if let Some(values) = data.get_mut(field).and_then(Value::as_array_mut) {
            if rows.len() + values.len() > 8192 {
                return Err("Inventory limit exceeded.");
            }
            rows.append(values);
        } else if field != "endpoints" || !data.is_object() || data.get("error").is_some() {
            return Err(ERROR);
        }
        token = data
            .get("nextPageToken")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if token.is_none() {
            return Ok(rows);
        }
    }
    Err("Incomplete service inventory.")
}

#[derive(Default)]
struct Inventory {
    models: BTreeSet<String>,
    deployed: Option<Vec<Value>>,
    incomplete: bool,
}

async fn discover(s: &Service) -> Result<Inventory, Failure> {
    let http = client(s).await?;
    let mut found = Inventory::default();
    match &s.provider {
        Provider::Vertex {
            project,
            location,
            publisher: _,
            inventory_locations,
        } => {
            // Never scrape global publisher catalogs of undeployed models.
            // Discover only real-time deployed endpoint models on this project.
            let locations = inventory_locations
                .iter()
                .chain([location])
                .cloned()
                .collect::<BTreeSet<_>>();
            let mut tasks = futures_util::stream::iter(locations.into_iter().map(|region| {
                let url = format!(
                    "{}/v1/projects/{project}/locations/{region}/endpoints?pageSize=100",
                    vertex_host(&region)
                );
                let request = http.get(url);
                async move { (region, pages(request, "endpoints").await) }
            }))
            .buffer_unordered(4);
            let mut deployed = Vec::new();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(24);
            loop {
                let (region, rows) = match tokio::time::timeout_at(deadline, tasks.next()).await {
                    Ok(Some(pair)) => pair,
                    Ok(None) => break,
                    Err(_) => {
                        found.incomplete = true;
                        break;
                    }
                };
                let rows = match rows {
                    Ok(rows) => rows,
                    Err(UNAUTHORISED) => return Err(UNAUTHORISED),
                    Err(_) => {
                        found.incomplete = true;
                        continue;
                    }
                };
                for row in rows {
                    let deployed_models = row["deployedModels"].as_array();
                    let count = deployed_models.map_or(0, Vec::len);
                    if count > 0 {
                        if let Some(items) = deployed_models {
                            for dm in items {
                                if let Some(raw) = dm["model"].as_str().or_else(|| dm["displayName"].as_str()) {
                                    let leaf = raw.rsplit('/').next().unwrap_or(raw);
                                    if model_id(leaf) {
                                        found.models.insert(leaf.to_owned());
                                    }
                                }
                            }
                        }
                        deployed.push(
                            json!({"location":region,"label":row["displayName"],"models":count}),
                        );
                    }
                }
            }
            found.deployed = Some(deployed);
        }
        Provider::Openai { base_url, .. } => {
            let list = format!("{}/models", base_url.trim_end_matches('/'));
            for row in pages(http.get(list), "data").await? {
                if let Some(id) = row["id"].as_str().filter(|s| model_id(s)) {
                    found.models.insert(id.to_owned());
                }
            }
        }
    }
    Ok(found)
}

struct Entry {
    service: Service,
    inventory: Inventory,
    verified: BTreeMap<String, Instant>,
    checking: bool,
    checked: Option<(Instant, u64)>,
    error: Option<Failure>,
    last: Option<Value>,
    in_flight: usize,
}

impl Entry {
    fn due(&self) -> bool {
        self.checked
            .is_none_or(|(t, _)| t.elapsed() >= INVENTORY_TTL)
    }

    fn fresh(&self) -> bool {
        self.error.is_none()
            && self
                .checked
                .is_some_and(|(t, _)| t.elapsed() < INVENTORY_TTL + Duration::from_secs(60))
    }

    fn row(&self) -> Value {
        let service = &self.service;
        let kind = match service.provider {
            Provider::Vertex { .. } => "vertex",
            Provider::Openai { .. } => "openai",
        };
        let models = self
            .inventory
            .models
            .iter()
            .filter_map(|name| {
                let verified = self.fresh()
                    && self
                        .verified
                        .get(name)
                        .is_some_and(|at| at.elapsed() < Duration::from_secs(3600));
                verified.then(|| json!({"id":service.alias(name),"label":name,"routable":true}))
            })
            .collect::<Vec<_>>();
        let ready = !models.is_empty();
        let state = if self.error.is_some() {
            "unavailable"
        } else if self.checked.is_none() {
            "checking"
        } else if !self.fresh() {
            "stale"
        } else if ready {
            "ready"
        } else {
            "idle"
        };
        json!({"id":service.id,"kind":kind,"label":service.label,"state":state,
            "max_output_tokens":service.max_output_tokens, "studio_allowed":service.projects.contains("rustmesh-studio"),
            "models":models, "deployed_count":self.inventory.deployed.as_ref().filter(|_| !self.inventory.incomplete).map(Vec::len),
            "deployments":self.inventory.deployed,"last_request":self.last,"in_flight":self.in_flight,
            "checked_epoch_s":self.checked.map(|(_,s)|s),
            "detail":self.error.or(self.inventory.incomplete.then_some("Some locations could not be checked. Deployment inventory is partial."))})
    }
}

#[derive(Default)]
struct Registry {
    entries: BTreeMap<String, Entry>,
    checked_config: Option<Instant>,
    config_refreshing: bool,
    config_error: Option<Failure>,
}

fn apply_loaded_config(state: &mut Registry, config: Result<Vec<Service>, Failure>) {
    state.config_error = config.as_ref().err().copied();
    let configured = config.unwrap_or_default();
    state
        .entries
        .retain(|_, old| configured.contains(&old.service));
    for service in configured {
        state
            .entries
            .entry(service.id.clone())
            .or_insert_with(|| Entry {
                service,
                inventory: Default::default(),
                verified: Default::default(),
                checking: false,
                checked: None,
                error: None,
                last: None,
                in_flight: 0,
            });
    }
    state.checked_config = Some(Instant::now());
    state.config_refreshing = false;
}

async fn load_config_async() -> Result<Vec<Service>, Failure> {
    const INVALID: Failure = "Check the private attached-endpoints.json configuration.";
    tokio::task::spawn_blocking(load_config)
        .await
        .unwrap_or(Err(INVALID))
}

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

static INVENTORY_CHANGED: tokio::sync::Notify = tokio::sync::Notify::const_new();

async fn update(service: Service) {
    let result = tokio::time::timeout(Duration::from_secs(55), async {
        match discover(&service).await {
            Err(UNAUTHORISED) if matches!(service.provider, Provider::Vertex { .. }) => {
                // Only an idempotent catalogue read is retried. Never replay a
                // generation request or keep a rejected credential in memory.
                *TOKEN.lock().await = None;
                let retry = discover(&service).await;
                if matches!(retry, Err(UNAUTHORISED)) {
                    *TOKEN.lock().await = None;
                }
                retry
            }
            other => other,
        }
    })
    .await
    .unwrap_or(Err("Inventory check timed out."));
    let mut store = registry();
    let Some(row) = store
        .entries
        .get_mut(&service.id)
        .filter(|r| r.service == service)
    else {
        return;
    };
    row.checking = false;
    row.checked = Some((
        Instant::now(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    ));
    match result {
        Ok(inventory) => {
            row.verified.retain(|id, _| inventory.models.contains(id));
            row.inventory = inventory;
            row.error = None;
        }
        Err(error) => {
            row.error = Some(error);
            row.verified.clear();
        }
    }
    drop(store);
    INVENTORY_CHANGED.notify_waiters();
}

/// Trigger finite discovery on demand. Never wait for disk or cloud on a telemetry frame.
pub(crate) fn snapshot() -> Vec<Value> {
    let mut trigger_config_refresh = false;
    let mut spawn_updates: Vec<Service> = Vec::new();
    let rows = {
        let mut state = registry();
        if state
            .checked_config
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(2))
            && !state.config_refreshing
        {
            if tokio::runtime::Handle::try_current().is_ok() {
                state.config_refreshing = true;
                trigger_config_refresh = true;
            } else {
                let config = load_config();
                apply_loaded_config(&mut state, config);
            }
        }
        if let Some(error) = state.config_error {
            vec![json!({"state":"unavailable","label":"Service configuration","detail":error})]
        } else {
            let can_spawn = tokio::runtime::Handle::try_current().is_ok();
            state
                .entries
                .values_mut()
                .map(|entry| {
                    if can_spawn && !entry.checking && entry.due() {
                        entry.checking = true;
                        spawn_updates.push(entry.service.clone());
                    }
                    entry.row()
                })
                .collect()
        }
    };
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        for service in spawn_updates {
            handle.spawn(update(service));
        }
        if trigger_config_refresh {
            handle.spawn(async move {
                let config = load_config_async().await;
                let mut due_services = Vec::new();
                {
                    let mut state = registry();
                    apply_loaded_config(&mut state, config);
                    if state.config_error.is_none() {
                        for entry in state.entries.values_mut() {
                            if !entry.checking && entry.due() {
                                entry.checking = true;
                                due_services.push(entry.service.clone());
                            }
                        }
                    }
                }
                for service in due_services {
                    tokio::spawn(update(service));
                }
                INVENTORY_CHANGED.notify_waiters();
            });
        }
    }
    rows
}

type Completion = Box<dyn FnOnce(bool, Option<u64>) + Send>;
struct Call {
    finish: Option<Completion>,
    service: Service,
    model: String,
    start: Instant,
    tokens: Option<u64>,
    ok: bool,
    limited: bool,
    stream: Option<crate::routes_inference::SseLineAccumulator>,
}

impl Drop for Call {
    fn drop(&mut self) {
        if let Some(acc) = &mut self.stream {
            acc.finish();
            self.limited = acc.hit_token_limit;
            self.ok = acc.saw_done
                && acc.completed_chat
                && !self.limited
                && !acc.had_error
                && (acc.first_content.is_some() || acc.has_tool_delta);
            self.tokens = acc.reported_completion_tokens;
        }
        if let Some(finish) = self.finish.take() {
            finish(self.ok, self.tokens);
        }
        let mut store = registry();
        let Some(entry) = store
            .entries
            .get_mut(&self.service.id)
            .filter(|e| e.service == self.service)
        else {
            return;
        };
        entry.in_flight = entry.in_flight.saturating_sub(1);
        if self.ok && entry.fresh() && entry.inventory.models.contains(&self.model) {
            entry.verified.insert(self.model.clone(), Instant::now());
        } else if !self.ok
            && self
                .stream
                .as_ref()
                .is_none_or(|s| s.had_error || s.saw_done)
        {
            entry.verified.remove(&self.model);
        }
        entry.last = Some(json!({
            "ok":self.ok,"limited":self.limited,"model":self.service.alias(&self.model),
            "elapsed_ms":self.start.elapsed().as_secs_f64()*1000.0,
            "output_tokens":self.tokens
        }));
    }
}

fn failed(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"ok":false,"error":message}))).into_response()
}

fn admit(
    services: &[Service],
    alias: &str,
    project: &str,
    payload: &Value,
) -> Result<Call, Failure> {
    let (id, model) = alias
        .strip_prefix("cloud/")
        .and_then(|s| s.split_once('/'))
        .ok_or("Invalid service alias.")?;
    let service = services
        .iter()
        .find(|s| s.id == id && s.projects.contains(project))
        .cloned()
        .ok_or("Service is detached or the project is not authorised.")?;
    let limit = payload
        .get("max_tokens")
        .or_else(|| payload.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or_default();
    if limit == 0
        || limit > u64::from(service.max_output_tokens)
        || (payload.get("max_tokens").is_some() && payload.get("max_completion_tokens").is_some())
        || payload.get("n").is_some_and(|v| v.as_u64() != Some(1))
        || payload.get("best_of").is_some()
        || payload.get("extra_body").is_some()
    {
        return Err(LIMIT_ERROR);
    }
    let mut store = registry();
    let entry = store
        .entries
        .get_mut(id)
        .filter(|entry| entry.service == service && entry.fresh())
        .ok_or(DEFER)?;
    if !entry.inventory.models.contains(model) {
        return Err("No such model in the live inventory.");
    }
    entry.in_flight += 1;
    Ok(Call {
        service,
        model: model.to_owned(),
        start: Instant::now(),
        tokens: None,
        ok: false,
        limited: false,
        finish: None,
        stream: None,
    })
}

pub(crate) async fn chat(
    headers: &HeaderMap,
    project: &str,
    mut payload: Value,
    denied: bool,
    budget: Duration,
    begin: impl FnOnce(&str, &str) -> Completion,
) -> Response {
    let mut opts = ["x-meshborne-allow-cloud", "x-rustmesh-allow-cloud"]
        .into_iter()
        .flat_map(|name| headers.get_all(name).iter());
    if denied
        || opts.next().is_none_or(|v| v != "true")
        || opts.any(|v| v != "true")
        || project.trim().is_empty()
        || !["x-meshborne-project", "x-rustmesh-project"]
            .iter()
            .any(|k| headers.contains_key(*k))
        || ["x-meshborne-project", "x-rustmesh-project"]
            .iter()
            .any(|k| {
                headers
                    .get_all(*k)
                    .iter()
                    .any(|v| v.to_str().map(str::trim).ok() != Some(project))
            })
    {
        return failed(StatusCode::FORBIDDEN, "Hosted inference requires a named project, an explicit cloud opt-in, and no local-only or worker pin.");
    }
    let alias = payload["model"].as_str().unwrap_or_default();
    // Authenticate and check request limits before initiating discovery.
    // Headless clients share the same bounded inventory refresh as Studio.
    let started = Instant::now();
    let services = match load_config_async().await {
        Ok(list) => list,
        Err(message) => return failed(StatusCode::FORBIDDEN, message),
    };
    let mut admission = admit(&services, alias, project, &payload);
    if matches!(admission, Err(DEFER)) {
        let service_id = alias.split('/').nth(1).unwrap_or_default();
        let mut due_services = Vec::new();
        {
            let mut state = registry();
            apply_loaded_config(&mut state, Ok(services.clone()));
            for entry in state.entries.values_mut() {
                if !entry.checking && entry.due() {
                    entry.checking = true;
                    due_services.push(entry.service.clone());
                }
            }
        }
        for service in due_services {
            tokio::spawn(update(service));
        }
        loop {
            let notified = INVENTORY_CHANGED.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let checking = registry().entries.get(service_id).is_some_and(|e| e.checking);
            if !checking {
                admission = admit(&services, alias, project, &payload);
                break;
            }
            if tokio::time::timeout(budget.saturating_sub(started.elapsed()), notified).await.is_err() {
                return failed(StatusCode::GATEWAY_TIMEOUT, "Inventory deadline elapsed. No generation was sent.");
            }
        }
    }
    let mut call = match admission {
        Ok(call) => call,
        Err(DEFER) => return failed(StatusCode::SERVICE_UNAVAILABLE, "Service inventory unavailable. No generation was sent."),
        Err(LIMIT_ERROR) => return failed(StatusCode::UNPROCESSABLE_ENTITY, LIMIT_ERROR),
        Err(message) => return failed(StatusCode::FORBIDDEN, message),
    };
    let budget = budget.saturating_sub(started.elapsed());
    if budget.is_zero() {
        return failed(StatusCode::GATEWAY_TIMEOUT, "The request deadline elapsed.");
    }
    call.finish = Some(begin(alias, &call.service.id));
    payload["model"] = json!(call.model);
    let is_stream = payload["stream"].as_bool() == Some(true);
    let http = match tokio::time::timeout(budget, client(&call.service)).await {
        Ok(Ok(http)) => http,
        Ok(Err(message)) => return failed(StatusCode::SERVICE_UNAVAILABLE, message),
        Err(_) => return failed(StatusCode::GATEWAY_TIMEOUT, "Credential deadline elapsed."),
    };
    let Some(remaining) = budget
        .checked_sub(call.start.elapsed())
        .filter(|t| !t.is_zero())
    else {
        return failed(StatusCode::GATEWAY_TIMEOUT, "The request deadline elapsed.");
    };
    let response = match http
        .post(call.service.chat_url())
        .timeout(remaining)
        .json(&payload)
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(e) if e.is_timeout() => {
            return failed(StatusCode::GATEWAY_TIMEOUT, "Service deadline elapsed.")
        }
        Err(_) => {
            return failed(
                StatusCode::BAD_GATEWAY,
                "Cannot reach the attached service.",
            )
        }
    };
    let status = response.status();
    if !status.is_success() {
        if status == StatusCode::UNAUTHORIZED
            && matches!(call.service.provider, Provider::Vertex { .. })
        {
            *TOKEN.lock().await = None;
        }
        let code = if status == StatusCode::TOO_MANY_REQUESTS {
            status
        } else {
            StatusCode::BAD_GATEWAY
        };
        return failed(
            code,
            &format!("Attached service returned HTTP {}.", status.as_u16()),
        );
    }
    let endpoint = call.service.id.clone();
    let mut answer = if is_stream {
        let sse = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| {
                v.split(';')
                    .next()
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("text/event-stream"))
            });
        if !sse {
            return failed(
                StatusCode::BAD_GATEWAY,
                "Service did not return an event stream.",
            );
        }
        call.stream = Some(Default::default());
        let stream = response.bytes_stream().map(move |item| {
            if let Some(acc) = call.stream.as_mut() {
                match &item {
                    Ok(bytes) => acc.push_bytes(bytes),
                    Err(_) => acc.had_error = true,
                }
            }
            item.map_err(|_| std::io::Error::other("Service stream interrupted."))
        });
        (
            [("content-type", "text/event-stream")],
            Body::from_stream(stream),
        )
            .into_response()
    } else {
        let Ok(mut data) = read_json(response).await else {
            return failed(StatusCode::BAD_GATEWAY, "Invalid service response.");
        };
        let answer = &data["choices"][0];
        let reason = answer["finish_reason"].as_str();
        let usable = answer["message"]["content"]
            .as_str()
            .is_some_and(|v| !v.trim().is_empty())
            || answer["message"]["tool_calls"]
                .as_array()
                .is_some_and(|a| !a.is_empty());
        call.limited = reason == Some("length");
        if data.get("error").is_some_and(|e| !e.is_null())
            || reason.is_none()
            || (!usable && !call.limited)
        {
            return failed(
                StatusCode::BAD_GATEWAY,
                "Service did not return a completed answer.",
            );
        }
        call.tokens = data
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64);
        // Preserve the provider's partial answer and finish reason for the
        // caller. Only a completed response can verify the route in Studio.
        call.ok = usable && matches!(reason, Some("stop" | "tool_calls"));
        data["model"] = json!(call.service.alias(&call.model));
        Json(data).into_response()
    };
    answer.headers_mut().insert(
        "x-rustmesh-execution-mode",
        axum::http::HeaderValue::from_static("attached_endpoint"),
    );
    if let Ok(value) = endpoint.parse() {
        answer.headers_mut().insert("x-rustmesh-routed-node", value);
    }
    answer
}
