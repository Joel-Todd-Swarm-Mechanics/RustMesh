//! End-to-end tests for Scoped RBAC Tokens, Per-Token RPM Quotas, Tamper-Evident
//! BLAKE3 Hash-Chained Audit Ledger (`audit.jsonl`), W3C `traceparent` Propagation,
//! and RFC-2104 HMAC-SHA256 Signed Alert Webhooks.

use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[tokio::test]
async fn scoped_rbac_enforces_least_privilege_rpm_quota_revocation_and_blake3_audit_chain() {
    let (addr, client, _hub) =
        spawn_test_daemon_opts("http://127.0.0.1:1/v1".to_string(), Some("master-admin-secret".into()))
            .await;

    // 1. Unauthenticated health probe stays public (`200`), protected endpoints return `401`
    let lz = client.get(format!("http://{addr}/livez")).send().await.unwrap();
    assert_eq!(lz.status(), StatusCode::OK);
    // W3C traceparent & x-rustmesh-trace-id headers must be present on every response
    assert!(lz.headers().contains_key("traceparent"));
    assert!(lz.headers().contains_key("x-rustmesh-trace-id"));

    let unauth = client
        .get(format!("http://{addr}/v1/rustmesh/security/rbac"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // 2. Mint an `inference` token with `rpm_limit: 2` and a `peer_enrol` token using master admin key
    let mint_inf: Value = client
        .post(format!("http://{addr}/v1/rustmesh/security/rbac/tokens"))
        .bearer_auth("master-admin-secret")
        .json(&json!({
            "label": "ci-coding-agent",
            "scope": "inference",
            "rpm_limit": 2
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mint_inf["ok"], true);
    let inf_token = mint_inf["token"].as_str().unwrap().to_string();
    let inf_id = mint_inf["token_id"].as_str().unwrap().to_string();
    assert!(inf_token.starts_with("rmk_inf_"));

    let mint_enr: Value = client
        .post(format!("http://{addr}/v1/rustmesh/security/rbac/tokens"))
        .bearer_auth("master-admin-secret")
        .json(&json!({
            "label": "rack-enrol-bot",
            "scope": "peer_enrol"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let enr_token = mint_enr["token"].as_str().unwrap().to_string();
    assert!(enr_token.starts_with("rmk_enr_"));

    // 3. `inference` token succeeds on `/v1/models` (2x), is blocked (`403`) on admin & enrol routes,
    //    and hits `429 TOKEN_RATE_LIMIT_EXCEEDED` on request #3 within the same minute!
    let m1 = client
        .get(format!("http://{addr}/v1/models"))
        .bearer_auth(&inf_token)
        .send()
        .await
        .unwrap();
    assert_eq!(m1.status(), StatusCode::OK);

    let forbidden_admin = client
        .post(format!("http://{addr}/v1/rustmesh/operator/config"))
        .bearer_auth(&inf_token)
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(forbidden_admin.status(), StatusCode::FORBIDDEN);

    let m2 = client
        .get(format!("http://{addr}/v1/models"))
        .bearer_auth(&inf_token)
        .send()
        .await
        .unwrap();
    assert_eq!(m2.status(), StatusCode::OK);

    let m3_limited = client
        .get(format!("http://{addr}/v1/models"))
        .bearer_auth(&inf_token)
        .send()
        .await
        .unwrap();
    assert_eq!(m3_limited.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(m3_limited.headers().contains_key(header::RETRY_AFTER));

    // 4. `peer_enrol` token succeeds on `/v1/rustmesh/mesh/ticket` and fails (`403`) on `/v1/models`
    let tk_ok = client
        .get(format!("http://{addr}/v1/rustmesh/mesh/ticket"))
        .bearer_auth(&enr_token)
        .send()
        .await
        .unwrap();
    assert_eq!(tk_ok.status(), StatusCode::OK);

    let enr_on_models = client
        .get(format!("http://{addr}/v1/models"))
        .bearer_auth(&enr_token)
        .send()
        .await
        .unwrap();
    assert_eq!(enr_on_models.status(), StatusCode::FORBIDDEN);

    // 5. Revoke `inference` token -> immediately returns `401 UNAUTHORIZED`
    let rev: Value = client
        .post(format!("http://{addr}/v1/rustmesh/security/rbac/revoke"))
        .bearer_auth("master-admin-secret")
        .json(&json!({ "token_id": inf_id }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rev["revoked"], true);

    let after_rev = client
        .get(format!("http://{addr}/v1/models"))
        .bearer_auth(&inf_token)
        .send()
        .await
        .unwrap();
    assert_eq!(after_rev.status(), StatusCode::UNAUTHORIZED);

    // 6. Verify BLAKE3 hash-chained `audit.jsonl` cryptographic integrity (`chain_intact == true`)
    let audit: Value = client
        .get(format!("http://{addr}/v1/rustmesh/security/audit?limit=25"))
        .bearer_auth("master-admin-secret")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(audit["chain_intact"], true);
    assert!(
        audit["verified_entries_in_active_segment"]
            .as_u64()
            .unwrap_or(0)
            >= 5
    );
}

#[tokio::test]
async fn w3c_traceparent_preserves_trace_id_and_hmac_webhook_delivers_signed_payload() {
    // Verify RFC-4231 HMAC-SHA256 test vector ("Jefe" / "what do ya want for nothing?")
    let rfc_mac = trace_and_webhooks::hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?");
    assert_eq!(
        rfc_mac,
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );

    // Reject cloud-metadata SSRF and non-HTTPS external webhooks
    assert!(trace_and_webhooks::validate_webhook_url("http://169.254.169.254/latest/meta-data").is_err());
    assert!(trace_and_webhooks::validate_webhook_url("http://hooks.slack.com/services/T0/B0/X").is_err());
    assert!(trace_and_webhooks::validate_webhook_url("https://hooks.slack.com/services/T0/B0/X").is_ok());

    let (addr, client) = spawn_test_daemon().await;

    // 1. W3C `traceparent` preserves caller's 32-hex `trace_id` and rotates child `span_id`
    let in_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736";
    let in_span_id = "00f067aa0ba902b7";
    let resp = client
        .get(format!("http://{addr}/health"))
        .header("traceparent", format!("00-{in_trace_id}-{in_span_id}-01"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get("x-rustmesh-trace-id").unwrap().to_str().unwrap(),
        in_trace_id
    );
    let out_tp = resp.headers().get("traceparent").unwrap().to_str().unwrap();
    assert!(out_tp.starts_with(&format!("00-{in_trace_id}-")));
    assert!(!out_tp.contains(in_span_id), "child span_id must rotate");

    // 2. Spin up an ephemeral loopback webhook receiver and verify `X-RustMesh-Signature-256`
    let hook_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hook_addr = hook_listener.local_addr().unwrap();
    let (sig_tx, sig_rx) = tokio::sync::oneshot::channel::<(String, String)>();
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = hook_listener.accept().await {
            let mut buf = vec![0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let raw = String::from_utf8_lossy(&buf[..n]).to_string();
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .await;
            if let Some((hdrs, body)) = raw.split_once("\r\n\r\n") {
                let sig = hdrs
                    .lines()
                    .find_map(|l| {
                        let low = l.to_ascii_lowercase();
                        low.strip_prefix("x-rustmesh-signature-256:")
                            .map(|v| v.trim().to_string())
                    })
                    .unwrap_or_default();
                let _ = sig_tx.send((sig, body.to_string()));
            }
        }
    });

    let test_res: Value = client
        .post(format!("http://{addr}/v1/rustmesh/security/alert-webhook/test"))
        .json(&json!({
            "url": format!("http://{hook_addr}/services/TOPSECRET_WEBHOOK_PATH?token=LEAKME"),
            "hmac_secret": "super-secret-signing-key"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(test_res["ok"], true);
    let returned_url = test_res["url"].as_str().unwrap_or("");
    assert!(
        returned_url.contains("***")
            && !returned_url.contains("TOPSECRET_WEBHOOK_PATH")
            && !returned_url.contains("LEAKME"),
        "alert_webhook_test_handler must return masked URL, got: {returned_url}"
    );
    assert!(rbac_and_audit::should_audit_request(
        &axum::http::Method::POST,
        "/v1/meshborne/operator/config",
        200
    ));
    let (got_sig, got_body) = sig_rx.await.unwrap();
    let expected_sig = format!(
        "sha256={}",
        trace_and_webhooks::hmac_sha256_hex(b"super-secret-signing-key", got_body.as_bytes())
    );
    assert_eq!(got_sig, expected_sig);
}

#[tokio::test]
async fn streamable_http_mcp_enforces_rbac_read_only_and_dispatches_tools_in_process() {
    let (addr, client, _hub) =
        spawn_test_daemon_opts("http://127.0.0.1:1/v1".to_string(), Some("mcp-admin-secret".into()))
            .await;

    // 1. Unauthenticated POST /mcp is rejected with 401 when RBAC is enforced
    let unauth = client
        .post(format!("http://{addr}/mcp"))
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // 2. Authenticated GET /mcp returns 405 Method Not Allowed with Allow: POST
    let get_resp = client
        .get(format!("http://{addr}/mcp"))
        .bearer_auth("mcp-admin-secret")
        .send()
        .await
        .unwrap();
    assert_eq!(get_resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(
        get_resp.headers().get(header::ALLOW).and_then(|v| v.to_str().ok()),
        Some("POST")
    );

    // 3. Authenticated initialize returns MCP 2025-03-26 serverInfo + protocol header
    let init_resp = client
        .post(format!("http://{addr}/mcp"))
        .bearer_auth("mcp-admin-secret")
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        .send()
        .await
        .unwrap();
    assert_eq!(init_resp.status(), StatusCode::OK);
    assert_eq!(
        init_resp
            .headers()
            .get("mcp-protocol-version")
            .and_then(|v| v.to_str().ok()),
        Some("2025-03-26")
    );
    let init_json: Value = init_resp.json().await.unwrap();
    assert_eq!(init_json["result"]["serverInfo"]["name"], "rustmesh-mcp");

    // 4. JSON-RPC notification returns 202 Accepted
    let notif = client
        .post(format!("http://{addr}/mcp"))
        .bearer_auth("mcp-admin-secret")
        .json(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        .send()
        .await
        .unwrap();
    assert_eq!(notif.status(), StatusCode::ACCEPTED);

    // 5. Full tools/list returns all 7 tools; ?read_only=1 returns 4 read-only tools and blocks spawn_worker
    let list_all: Value = client
        .post(format!("http://{addr}/mcp"))
        .bearer_auth("mcp-admin-secret")
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list_all["result"]["tools"].as_array().unwrap().len(), 7);

    let list_ro: Value = client
        .post(format!("http://{addr}/mcp?read_only=1"))
        .bearer_auth("mcp-admin-secret")
        .json(&json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list_ro["result"]["tools"].as_array().unwrap().len(), 4);

    let blocked_write: Value = client
        .post(format!("http://{addr}/mcp?read_only=1"))
        .bearer_auth("mcp-admin-secret")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "spawn_worker", "arguments": {"worker_id": "w1", "model": "x.gguf"}}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(blocked_write["result"]["isError"], true);

    // 6. Live in-process tools/call cluster_status succeeds with real daemon state
    let status_call: Value = client
        .post(format!("http://{addr}/mcp"))
        .bearer_auth("mcp-admin-secret")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "cluster_status", "arguments": {}}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status_call["result"]["isError"], false);
    let inner: Value =
        serde_json::from_str(status_call["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap();
    assert_eq!(inner["http_status"], 200);
    assert_eq!(inner["data"]["ok"], true);

    // 7. HorizonKV status endpoint returns cached snapshot quickly on consecutive reads
    let hkv1: Value = client
        .get(format!("http://{addr}/v1/rustmesh/horizon-kv/status"))
        .bearer_auth("mcp-admin-secret")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hkv1["ok"], true);
    let t_cached = std::time::Instant::now();
    let hkv2: Value = client
        .get(format!("http://{addr}/v1/rustmesh/horizon-kv/status"))
        .bearer_auth("mcp-admin-secret")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hkv2["checked_at_utc"], hkv1["checked_at_utc"]);
    assert!(
        t_cached.elapsed() < Duration::from_millis(250),
        "cached horizon-kv status read should complete rapidly"
    );
}
