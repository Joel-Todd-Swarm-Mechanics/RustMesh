# RustMesh Universal Client Standard (`v2.3.0`)

Every local application, coding agent, or service that consumes local LLM inference, embeddings, or pooled GPU memory connects through RustMesh's single loopback gateway (`http://127.0.0.1:11435`) rather than calling raw inference backends or peer IPs directly.

---

## 1. Zero-Config Auto-Discovery

Every running `rustmesh-daemon` writes machine-readable discovery manifests in the platform's standard local runtime directory (`%LOCALAPPDATA%\RustMesh\runtime\` on Windows, `$XDG_DATA_HOME/rustmesh/runtime/` or `~/.local/share/rustmesh/runtime/` on Linux, and `~/Library/Application Support/RustMesh/runtime/` on macOS):

1. **Environment variables:**
   - `RUSTMESH_ENDPOINT` = `http://127.0.0.1:11435`
   - `RUSTMESH_OPENAI_BASE_URL` = `http://127.0.0.1:11435/v1`
2. **Machine-readable runtime contracts:**
   - `RUSTMESH_CLIENT_CONTRACT.json`
   - `rustmesh_endpoint.json`
   - `workstation_client_env.json`

**Recommended client discovery order:**
1. `RUSTMESH_OPENAI_BASE_URL` (or `${RUSTMESH_ENDPOINT}/v1`)
2. `mandatory_gateway.openai_base_url` inside `RUSTMESH_CLIENT_CONTRACT.json`
3. Default loopback fallback: `http://127.0.0.1:11435/v1`

---

## 2. Standard Request Headers

Sending these headers activates **Ordered Chaos** admission scheduling (`VTC`, `FastServe MLFQ`, `EDF`, `DRF`, `AIMD`) and the **Unified Peer Compute Orchestrator** (`Lyapunov DPP`, `Preble`, `Helix`, `Llumnix`):

| Header | Required | Values / Format | Purpose |
| :--- | :---: | :--- | :--- |
| `x-rustmesh-project` | Recommended | Short slug (e.g. `voice-ui`, `code-agent`, `batch-indexer`) | Per-project VTC token fairness ledger and DRF accounting |
| `x-rustmesh-priority` | Recommended | `tier0_realtime` \| `tier1_foreground_project` \| `tier2_background_batch` | Preemptive MLFQ/EDF queue priority |
| `x-rustmesh-slo-ms` | Optional | Integer `250` to `1800000` | Scheduling budget. Above 180 seconds, chat shares the deadline across loading, dispatch and retries. |
| `x-rustmesh-privacy` | When sensitive | `local-only` | Restrict placement to the hub and eligible local network peers. |
| `x-rustmesh-jit-load` | Optional | `off` | Disable automatic managed GGUF loading for this request. |
| `x-request-id` | Optional | Alphanumeric/UUID correlation ID | End-to-end telemetry and audit correlation |

### Priority Tiers

- **`tier0_realtime` (default SLO `2,000 ms`):** Interactive voice, live UI copilots, and active coding loops. Preempts background batch saturation immediately.
- **`tier1_foreground_project` (default SLO `8,000 ms`):** Foreground developer workflows, IDE agents, and interactive multi-step tasks.
- **`tier2_background_batch` (default SLO `30,000 ms`):** Bulk indexing, offline evaluations, and synthetic data sweeps. Uses spare pooled VRAM without starving interactive requests.

---

### Automatic loading for chat

Request an installed primary GGUF by its full filename or exact stem. A complete shard set also accepts the base before its shard suffix. An explicit worker ID selects an existing worker. Use `max_completion_tokens` or `max_tokens` to budget the reply. The planner sizes each slot for the estimated prompt and reply, then checks real tensor boundaries, device memory and the selected tunnels before launch. It can choose a single GPU, a split or an authorised CPU fallback. Background batch requests try up to four slots and reduce the count if the model cannot fit. Use the worker API to specify parallel slots, KV precision or mandatory cooperative execution.

The daemon accepts two optional limits in whole MiB. Set them in its environment before startup.

- `RUSTMESH_JIT_MAX_HOST_LAYER_MIB` caps CPU layer residency including state and scratch space. When omitted, the gateway uses live free RAM after the OS reserve. An explicit zero requires full GPU offload. Input tensors count separately against available host memory.
- `RUSTMESH_JIT_MAX_WAN_WEIGHT_MIB` caps cold weight transfers per WAN peer. Zero leaves the size uncapped. Use `local-only` to exclude WAN traffic.

Automatic chat favours full GPU offload. If some blocks must run on the CPU, interactive chat and automatic split previews also look for a local or LAN placement within the memory limits. The launch checks the per-device budget, live host RAM and the supervisor’s free memory margin.

For a model with routed experts, pass `cpu_moe: true` or `n_cpu_moe` for an initial layer count in `split_workload` with a sufficient `max_host_layer_bytes`. The split preview reports `layout.host_expert_gib`. A fixed `moe_cache_mib` apportions a GPU expert cache by tensor split. When starting the worker, `moe_cache_cpu_share` selects how many cache misses the CPU handles, from zero to one. Manual tensor overrides and engine-managed cache fitting require a manual placement.

If no GPU route fits, automatic chat can load an ordinary text model entirely in system RAM. For interactive chat this also avoids a partial offload across the WAN when the whole model fits on the host. The layer allowance must cover every block and the output head. The live memory check includes input tensors, state, scratch and the existing OS reserve. The launcher checks the model and memory again before starting the process. If the CPU option is too large, an eligible WAN split remains available.

A CPU-only worker uses zero GPU layers, the device mask `none` and no RPC peers. The configured cache precision is preserved. This fallback does not replace an explicit pooled worker request, mandatory participation, sidecar placement or a valid throughput split. A GPU split preview still describes the accelerator placement. Use the CPU option in Studio for a dedicated host-memory estimate.

If a named file cannot be placed safely, check the split preview, available RAM, worker occupancy and engine compatibility. Allow enough time for cold loading when specifying a long deadline.

### Attaching a hosted service

The gateway reads `attached-endpoints.json` from its private runtime directory. The file is optional. Without it, the gateway has no attached services. Protect the file with the same access controls as the gateway’s other settings. It contains a JSON array. Each object needs a unique `id`, a display `label`, an explicit set of authorised client slugs in `projects`, a positive `max_output_tokens` limit and a `provider` object. Include `rustmesh-studio` in the projects to allow native trials.

| Provider kind | Required settings | Optional settings |
|---|---|---|
| `vertex` | `project`, `location` and `publisher` as returned by the Google Cloud APIs | `inventory_locations` to list custom deployments in other regions |
| `openai` | `base_url` for an OpenAI-compatible HTTPS API, including its version path | `token_env` naming a gateway environment variable beginning with `RUSTMESH_SERVICE_` |

Use the gateway user’s authenticated Google Cloud CLI for Vertex. Never put tokens in the file or URL. The gateway reads model catalogues without issuing generation requests. Deployed Vertex resources are shown separately because their serving protocol can differ. No service contributes GPU memory to a cooperative split.

In Studio, open **Topology** for the inventory. In **Test a model**, deliberately select a hosted model, check its verification state and allow one non-sensitive prompt. Provider charges may apply. An unverified model can reject chat. Successful inference verifies only the exact alias for an hour or until invalidated. After a gateway restart, verify again. The gateway checks inventories on demand at five-minute intervals.

For API clients, use the exact `cloud/{service}/{model}` alias from `attached_endpoints[].models[].id` in compute state. Supply the authorised project, priority, deadline, one explicit positive reply limit and `x-rustmesh-allow-cloud: true`. A `local-only` privacy header or worker pin prevents hosted delivery. A failed request stays on its selected service. Check the response headers `x-rustmesh-execution-mode` and `x-rustmesh-routed-node` for `attached_endpoint` and the service ID. A completed stream includes a finish reason and the final completion marker.

### Checking context before generation

Read `managed_os_workers[].context_tokens_per_slot` in compute state or the same field on a managed model row. An unknown capacity is returned as null. If `managed_chat_pid_pin` is true, send `x-rustmesh-worker-id` and `x-rustmesh-worker-pid` with the exact model alias to reject accidental replacement.

For a supervised llama-server with a known per-slot capacity, the gateway renders a text conversation using the selected worker's template and counts the resulting tokens. Reply limits include any increase made by reasoning policy. When no limit is supplied, initial placement budgets 512 tokens and an existing slot needs space for at least one token. Set an explicit limit for a predictable reservation. An unpinned request can try a larger eligible replica. A pinned process is never silently replaced.

For both streamed and regular responses, look for `x-rustmesh-input-tokens`, `x-rustmesh-slot-tokens` and `x-rustmesh-input-source`. The source is `worker-tokenizer` or `estimate`. Non-text content and engines reporting an unsupported template or tokenisation endpoint can only give an estimate. Other backends may omit these headers. Use the completion's reported usage for billing and measurements.

On HTTP 422 with `error.type = context_length_exceeded`, read `input_tokens`, `max_output_tokens`, `slot_tokens`, `remaining_tokens` and `measured` from the error. Reduce the reply limit to fit the remaining tokens, shorten the conversation or choose a larger context. Template errors, oversized responses, a replaced process and timeouts are reported separately as `prompt_sizing_failed`.

## 3. Core Gateway Endpoints

| Purpose | Method & Path | Notes |
| :--- | :--- | :--- |
| Chat / Agent Inference | `POST /v1/chat/completions` | OpenAI-compatible, SSE `stream: true`, automatic CRLF-to-LF normalisation for Sticky KV & RadixKV hits, `"model": "rustmesh-auto"` or explicit alias |
| OpenAPI 3.1 & MCP Server | `GET /v1/rustmesh/openapi.json` / `rustmesh-node mcp-server` | Machine-readable schema and stdio JSON-RPC 2.0 MCP tools routed through the same scheduler, GPU lease, and privacy gates |
| Embeddings | `POST /v1/embeddings` | OpenAI-compatible embeddings |
| Live Model Inventory | `GET /v1/models` | Lists local warm models, managed workers, Magnitude 3-tier MoE models, QUIC peer models, and `rustmesh-auto` |
| Liveness & Readiness | `GET /livez` / `GET /readyz` | Microsecond liveness probe and cluster readiness probe |
| Pooled Compute State | `GET /v1/rustmesh/compute-state` | Live GPU VRAM/temperature, enrolled QUIC peers, active leases, and p50/p95/p99 latency |
| Placement Planner | `POST /v1/rustmesh/orchestrate` | Runs Lyapunov DPP + Preble + Helix + Llumnix across healthy peers |
| 3-Tier NVMe MoE Plan | `POST /v1/rustmesh/moe/three-tier-plan` | Plans GPU VRAM + Host RAM + read-only NVMe SSD expert streaming (UMA-aware) |
| Spawn Managed Worker | `POST /v1/rustmesh/workers/spawn` | Spawns loopback-isolated workers across encrypted QUIC peer tunnels |
| Stop Managed Worker | `POST /v1/rustmesh/workers/stop` | Cleanly releases pooled VRAM |

---

## 4. Integration Rules

1. **Do not bypass the loopback gateway:** Route requests through `127.0.0.1:11435` rather than calling raw backend ports directly so VRAM arbitration, thermal cooldown latches, and VTC fairness remain accurate.
2. **Never hardcode peer IPs:** All cross-machine traffic runs over authenticated, certificate-pinned **Mutual-Ed25519 QUIC TLS 1.3** tunnels behind `127.0.0.1:11435`.
3. **Preserve co-tenant GPU workloads:** RustMesh never evicts external resident models or active local ML training jobs; use managed peer workers or Yield GPU mode when local GPUs are busy.
4. **Keep system prompt prefixes stable:** Put static instructions first and pass `prompt_cache_key` on multi-turn sessions so Sticky KV and Preble reuse warm KV prefix slots.

---

## 5. Reference Client Snippets

### Rust

```rust
use reqwest::Client;
use serde_json::json;

pub async fn rustmesh_chat(
    project: &str,
    priority: &str,
    slo_ms: u64,
    local_only: bool,
    model: &str,
    messages: serde_json::Value,
) -> Result<serde_json::Value, reqwest::Error> {
    let base = std::env::var("RUSTMESH_OPENAI_BASE_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:11435/v1".to_string());
    let mut req = Client::new()
        .post(format!("{}/chat/completions", base.trim_end_matches('/')))
        .header("x-rustmesh-project", project)
        .header("x-rustmesh-priority", priority)
        .header("x-rustmesh-slo-ms", slo_ms.to_string())
        .json(&json!({
            "model": model,
            "messages": messages,
            "stream": false
        }));
    if local_only {
        req = req.header("x-rustmesh-privacy", "local-only");
    }
    req.send().await?.error_for_status()?.json().await
}
```

### TypeScript / Node.js (OpenAI SDK)

```ts
import OpenAI from "openai";

export function createRustMeshClient(project: string, opts?: {
  priority?: "tier0_realtime" | "tier1_foreground_project" | "tier2_background_batch";
  sloMs?: number;
  localOnly?: boolean;
}) {
  const headers: Record<string, string> = {
    "x-rustmesh-project": project,
    "x-rustmesh-priority": opts?.priority ?? "tier1_foreground_project",
    "x-rustmesh-slo-ms": String(opts?.sloMs ?? 8000),
  };
  if (opts?.localOnly) headers["x-rustmesh-privacy"] = "local-only";

  return new OpenAI({
    baseURL: process.env.RUSTMESH_OPENAI_BASE_URL ?? "http://127.0.0.1:11435/v1",
    apiKey: process.env.RUSTMESH_API_KEY ?? "rustmesh-local",
    defaultHeaders: headers,
  });
}
```
