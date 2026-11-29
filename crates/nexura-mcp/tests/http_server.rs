//! The axum router, driven with `tower::ServiceExt::oneshot` and with a real client through an
//! in-process `HttpTransport`.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode};
use axum::Router;
use common::*;
use nexura_core::{DynTool, FnTool, ToolOutput, ToolSpec};
use nexura_mcp::jsonrpc::codes;
use nexura_mcp::*;
use serde_json::{json, Value};
use tower::ServiceExt;

async fn raw(router: &Router, method: &str, headers: &[(&str, &str)], body: impl Into<Body>) -> (StatusCode, HeaderMap, Value) {
    let mut b = axum::http::Request::builder().method(method).uri("/mcp");
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    let resp = router.clone().oneshot(b.body(body.into()).unwrap()).await.unwrap();
    let (status, headers) = (resp.status(), resp.headers().clone());
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let v = if bytes.is_empty() { Value::Null } else { serde_json::from_slice(&bytes).unwrap_or(Value::Null) };
    (status, headers, v)
}

const JSON: (&str, &str) = ("content-type", "application/json");

fn meta() -> Value {
    json!({META_PROTOCOL_VERSION: "2026-07-28", META_CLIENT_INFO: {"name":"c","version":"1"}, META_CLIENT_CAPABILITIES: {}})
}

fn modern_body(id: i64, method: &str, mut params: Value) -> String {
    params["_meta"] = meta();
    json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}).to_string()
}

fn modern_headers<'a>(method: &'a str, name: Option<&'a str>) -> Vec<(&'a str, &'a str)> {
    let mut h = vec![JSON, ("mcp-protocol-version", "2026-07-28"), ("mcp-method", method)];
    if let Some(n) = name {
        h.push(("mcp-name", n));
    }
    h
}

async fn init_session(router: &Router, version: &str) -> String {
    let body = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":version,"capabilities":{},"clientInfo":{"name":"c","version":"1"}}}).to_string();
    let (st, h, v) = raw(router, "POST", &[JSON], body).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v["result"]["protocolVersion"], version);
    h.get("mcp-session-id").unwrap().to_str().unwrap().to_string()
}

#[tokio::test]
async fn handshake_session_lifecycle() {
    let server = server_with_tools(ServerConfig::new("srv", "1"));
    let r = server.router();
    let sid = init_session(&r, "2025-06-18").await;
    assert!(sid.bytes().all(|b| (0x21..=0x7e).contains(&b)));
    // notification -> 202 no body
    let (st, _, v) = raw(&r, "POST", &[JSON, ("mcp-session-id", &sid)], json!({"jsonrpc":"2.0","method":"notifications/initialized"}).to_string()).await;
    assert_eq!((st, v), (StatusCode::ACCEPTED, Value::Null));
    // request with session
    let call = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"echo","arguments":{"text":"hi"}}}).to_string();
    let (st, h, v) = raw(&r, "POST", &[JSON, ("mcp-session-id", &sid), ("mcp-protocol-version", "2025-06-18")], call.clone()).await;
    assert_eq!(st, StatusCode::OK);
    assert!(h.get("content-type").unwrap().to_str().unwrap().starts_with("application/json"));
    assert_eq!(v["result"]["content"][0]["text"], "hi");
    // missing session -> 400, unknown session -> 404
    let (st, _, v) = raw(&r, "POST", &[JSON], call.clone()).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["code"], codes::SERVER_ERROR);
    let (st, _, _) = raw(&r, "POST", &[JSON, ("mcp-session-id", "nope")], call.clone()).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    // unsupported version header -> 400
    let (st, _, _) = raw(&r, "POST", &[JSON, ("mcp-session-id", &sid), ("mcp-protocol-version", "1999-01-01")], call.clone()).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    // DELETE ends it
    let (st, _, _) = raw(&r, "DELETE", &[("mcp-session-id", &sid)], Body::empty()).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _, _) = raw(&r, "POST", &[JSON, ("mcp-session-id", &sid)], call).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, _, _) = raw(&r, "DELETE", &[("mcp-session-id", &sid)], Body::empty()).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, _, _) = raw(&r, "DELETE", &[], Body::empty()).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn initialize_negotiates_down_and_echoes_supported_version() {
    let r = server_with_tools(ServerConfig::new("srv", "1")).router();
    for v in ["2025-11-25", "2025-03-26", "2024-11-05"] {
        init_session(&r, v).await;
    }
}

#[tokio::test]
async fn session_expiry_and_eviction() {
    let mut cfg = ServerConfig::new("srv", "1");
    cfg.http.session_ttl = Duration::from_millis(50);
    let server = server_with_tools(cfg);
    let r = server.router();
    let a = init_session(&r, "2025-06-18").await;
    tokio::time::sleep(Duration::from_millis(120)).await;
    let ping = json!({"jsonrpc":"2.0","id":2,"method":"ping"}).to_string();
    let (st, _, _) = raw(&r, "POST", &[JSON, ("mcp-session-id", &a)], ping.clone()).await;
    assert_eq!(st, StatusCode::NOT_FOUND, "expired session");
}

#[tokio::test]
async fn least_recently_used_session_is_evicted_beyond_the_cap() {
    let mut cfg = ServerConfig::new("srv", "1");
    cfg.http.max_sessions = 2;
    let r = server_with_tools(cfg).router();
    let ping = json!({"jsonrpc":"2.0","id":2,"method":"ping"}).to_string();
    let s1 = init_session(&r, "2025-06-18").await;
    tokio::time::sleep(Duration::from_millis(5)).await;
    let s2 = init_session(&r, "2025-06-18").await;
    tokio::time::sleep(Duration::from_millis(5)).await;
    let s3 = init_session(&r, "2025-06-18").await;
    assert_eq!(raw(&r, "POST", &[JSON, ("mcp-session-id", &s1)], ping.clone()).await.0, StatusCode::NOT_FOUND);
    assert_eq!(raw(&r, "POST", &[JSON, ("mcp-session-id", &s2)], ping.clone()).await.0, StatusCode::OK);
    assert_eq!(raw(&r, "POST", &[JSON, ("mcp-session-id", &s3)], ping).await.0, StatusCode::OK);
}

fn slow_server(done: Arc<AtomicBool>, cancelled: Arc<AtomicBool>, started: Arc<AtomicBool>) -> McpServer {
    let server = McpServer::new(ServerConfig::new("srv", "1"));
    let t: DynTool = Arc::new(FnTool::new(ToolSpec::new("slow", "", json!({})), move |_a, ctx| {
        let (done, cancelled, started) = (done.clone(), cancelled.clone(), started.clone());
        async move {
            started.store(true, Ordering::SeqCst);
            tokio::select! {
                _ = ctx.exec.cancel.cancelled() => { cancelled.store(true, Ordering::SeqCst); Ok(ToolOutput::text("cancelled")) }
                _ = tokio::time::sleep(Duration::from_millis(300)) => { done.store(true, Ordering::SeqCst); Ok(ToolOutput::text("finished")) }
            }
        }
    }));
    server.add_tool(t).unwrap();
    server
}

#[tokio::test]
async fn handshake_session_cancellation_notification_stops_the_tool() {
    let (done, cancelled, started) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let r = slow_server(done.clone(), cancelled.clone(), started.clone()).router();
    let sid = init_session(&r, "2025-06-18").await;
    let r2 = r.clone();
    let sid2 = sid.clone();
    let call = tokio::spawn(async move {
        raw(&r2, "POST", &[JSON, ("mcp-session-id", &sid2)], json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"slow"}}).to_string()).await
    });
    while !started.load(Ordering::SeqCst) {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let (st, _, _) = raw(&r, "POST", &[JSON, ("mcp-session-id", &sid)], json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":7}}).to_string()).await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let (st, _, body) = call.await.unwrap();
    assert_eq!((st, body), (StatusCode::ACCEPTED, Value::Null), "a cancelled request gets no JSON-RPC response");
    assert!(cancelled.load(Ordering::SeqCst));
    assert!(!done.load(Ordering::SeqCst));
}

#[tokio::test]
async fn handshake_session_disconnect_is_not_cancellation() {
    let (done, cancelled, started) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let r = slow_server(done.clone(), cancelled.clone(), started).router();
    let sid = init_session(&r, "2025-06-18").await;
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/mcp")
        .header("content-type", "application/json")
        .header("mcp-session-id", &sid)
        .body(Body::from(json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"slow"}}).to_string()))
        .unwrap();
    assert!(tokio::time::timeout(Duration::from_millis(50), r.oneshot(req)).await.is_err());
    for _ in 0..100 {
        if done.load(Ordering::SeqCst) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(done.load(Ordering::SeqCst), "the work must finish despite the disconnect");
    assert!(!cancelled.load(Ordering::SeqCst));
}

#[tokio::test]
async fn batch_rules_over_http() {
    let r = server_with_tools(ServerConfig::new("srv", "1")).router();
    let batch = json!([{"jsonrpc":"2.0","id":10,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/x"},{"jsonrpc":"2.0","id":11,"method":"tools/list"}]).to_string();
    let old = init_session(&r, "2025-03-26").await;
    let (st, _, v) = raw(&r, "POST", &[JSON, ("mcp-session-id", &old)], batch.clone()).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v.as_array().unwrap().len(), 2);
    assert_eq!(v[1]["result"]["tools"].as_array().unwrap().len(), 2);
    // initialize inside a batch is refused
    let init_batch = json!([{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}]).to_string();
    let (_, _, v) = raw(&r, "POST", &[JSON, ("mcp-session-id", &old)], init_batch).await;
    assert_eq!(v[0]["error"]["code"], codes::INVALID_REQUEST);
    // batches are gone in 2025-06-18
    let new = init_session(&r, "2025-06-18").await;
    let (st, _, v) = raw(&r, "POST", &[JSON, ("mcp-session-id", &new)], batch).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["code"], codes::INVALID_REQUEST);
    // empty batch
    let (st, _, _) = raw(&r, "POST", &[JSON, ("mcp-session-id", &old)], "[]").await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    // all-notification batch -> 202
    let (st, _, _) = raw(&r, "POST", &[JSON, ("mcp-session-id", &old)], json!([{"jsonrpc":"2.0","method":"notifications/x"}]).to_string()).await;
    assert_eq!(st, StatusCode::ACCEPTED);
}

#[tokio::test]
async fn malformed_bodies() {
    let r = server_with_tools(ServerConfig::new("srv", "1")).router();
    let (st, _, v) = raw(&r, "POST", &[JSON], "{nope").await;
    assert_eq!((st, v["error"]["code"].as_i64()), (StatusCode::BAD_REQUEST, Some(codes::PARSE_ERROR)));
    let (st, _, v) = raw(&r, "POST", &[JSON], "42").await;
    assert_eq!((st, v["error"]["code"].as_i64()), (StatusCode::BAD_REQUEST, Some(codes::INVALID_REQUEST)));
    // a JSON-RPC response from the client is accepted and dropped
    let (st, _, _) = raw(&r, "POST", &[JSON], json!({"jsonrpc":"2.0","id":1,"result":{}}).to_string()).await;
    // (no session -> the handshake path refuses before reading further)
    assert!(st == StatusCode::BAD_REQUEST || st == StatusCode::ACCEPTED);
}

#[tokio::test]
async fn modern_stateless_requests_and_validation() {
    let server = server_with_tools(ServerConfig::new("srv", "1"));
    let r = server.router();
    // discover: JSON, no session header
    let (st, h, v) = raw(&r, "POST", &modern_headers("server/discover", None), modern_body(1, "server/discover", json!({}))).await;
    assert_eq!(st, StatusCode::OK);
    assert!(h.get("mcp-session-id").is_none());
    assert_eq!(v["result"]["supportedVersions"][0], "2026-07-28");
    // call with Mcp-Name
    let (st, _, v) = raw(&r, "POST", &modern_headers("tools/call", Some("echo")), modern_body(2, "tools/call", json!({"name":"echo","arguments":{"text":"yo"}}))).await;
    assert_eq!((st, v["result"]["content"][0]["text"].as_str()), (StatusCode::OK, Some("yo")));
    assert_eq!(v["result"]["resultType"], "complete");
    // header mismatches -> 400 / -32020
    let cases: Vec<(Vec<(&str, &str)>, &str)> = vec![
        (vec![JSON, ("mcp-method", "tools/call"), ("mcp-name", "echo")], "missing version header"),
        (vec![JSON, ("mcp-protocol-version", "2026-07-28"), ("mcp-name", "echo")], "missing method header"),
        (vec![JSON, ("mcp-protocol-version", "2026-07-28"), ("mcp-method", "tools/list"), ("mcp-name", "echo")], "wrong method"),
        (vec![JSON, ("mcp-protocol-version", "2026-07-28"), ("mcp-method", "tools/call")], "missing name"),
        (vec![JSON, ("mcp-protocol-version", "2026-07-28"), ("mcp-method", "tools/call"), ("mcp-name", "weather")], "wrong name"),
    ];
    for (h, why) in cases {
        let (st, _, v) = raw(&r, "POST", &h, modern_body(3, "tools/call", json!({"name":"echo","arguments":{"text":"x"}}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{why}");
        assert_eq!(v["error"]["code"], codes::HEADER_MISMATCH, "{why}");
        assert_eq!(v["id"], 3);
    }
    // an encoded Mcp-Name is decoded before comparing
    let encoded = encode_name(" echo ");
    assert!(encoded.starts_with("=?base64?"));
    let h = modern_headers("tools/call", Some(&encoded));
    let (_, _, v) = raw(&r, "POST", &h, modern_body(7, "tools/call", json!({"name":" echo ","arguments":{}}))).await;
    // no such tool (-32602), but the headers matched the body: not a -32020 mismatch
    assert_eq!(v["error"]["code"], codes::INVALID_PARAMS);
    // unsupported version -> 400 / -32022 with supported list
    let body = json!({"jsonrpc":"2.0","id":4,"method":"tools/list","params":{"_meta":{META_PROTOCOL_VERSION:"2030-01-01",META_CLIENT_CAPABILITIES:{}}}}).to_string();
    let (st, _, v) = raw(&r, "POST", &[JSON, ("mcp-protocol-version", "2030-01-01"), ("mcp-method", "tools/list")], body).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["code"], codes::UNSUPPORTED_PROTOCOL_VERSION);
    assert_eq!(v["error"]["data"]["requested"], "2030-01-01");
    // unknown method -> 404 / -32601
    let (st, _, v) = raw(&r, "POST", &modern_headers("nope/x", None), modern_body(5, "nope/x", json!({}))).await;
    assert_eq!((st, v["error"]["code"].as_i64()), (StatusCode::NOT_FOUND, Some(codes::METHOD_NOT_FOUND)));
    // unknown tool -> 400 / -32602
    let (st, _, v) = raw(&r, "POST", &modern_headers("tools/call", Some("zzz")), modern_body(6, "tools/call", json!({"name":"zzz"}))).await;
    assert_eq!((st, v["error"]["code"].as_i64()), (StatusCode::BAD_REQUEST, Some(codes::INVALID_PARAMS)));
    // notification -> 202
    let (st, _, _) = raw(&r, "POST", &[JSON, ("mcp-protocol-version", "2026-07-28")], json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"_meta":meta(),"requestId":1}}).to_string()).await;
    assert_eq!(st, StatusCode::ACCEPTED);
    // GET and DELETE are 405 for a modern-only server; handshake-capable server answers GET without session with 405 too
    let modern_only = {
        let mut c = ServerConfig::new("m", "1");
        c.protocol_versions = vec!["2026-07-28".into()];
        server_with_tools(c).router()
    };
    assert_eq!(raw(&modern_only, "GET", &[], Body::empty()).await.0, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(raw(&modern_only, "DELETE", &[("mcp-session-id", "x")], Body::empty()).await.0, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(raw(&r, "GET", &[], Body::empty()).await.0, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(raw(&r, "PUT", &[], Body::empty()).await.0, StatusCode::METHOD_NOT_ALLOWED);
}

fn encode_name(s: &str) -> String {
    nexura_mcp::headers::encode_value(s)
}

#[tokio::test]
async fn param_header_validation_on_tools_call() {
    let server = McpServer::new(ServerConfig::new("srv", "1"));
    let t: DynTool = Arc::new(FnTool::new(
        ToolSpec::new("sql", "", json!({"type":"object","properties":{"region":{"type":"string","x-mcp-header":"Region"},"n":{"type":"integer","x-mcp-header":"N"}}})),
        |a, _c| async move { Ok(ToolOutput::text(a["region"].as_str().unwrap_or("-").to_string())) },
    ));
    server.add_tool(t).unwrap();
    let r = server.router();
    let body = |args: Value| modern_body(1, "tools/call", json!({"name":"sql","arguments":args}));
    let base = || modern_headers("tools/call", Some("sql"));
    // matching
    let mut h = base();
    h.push(("mcp-param-region", "eu"));
    h.push(("mcp-param-n", "42.0"));
    let (st, _, v) = raw(&r, "POST", &h, body(json!({"region":"eu","n":42}))).await;
    assert_eq!((st, v["result"]["content"][0]["text"].as_str()), (StatusCode::OK, Some("eu")));
    // missing header while the body sets the value
    let (st, _, v) = raw(&r, "POST", &base(), body(json!({"region":"eu"}))).await;
    assert_eq!((st, v["error"]["code"].as_i64()), (StatusCode::BAD_REQUEST, Some(codes::HEADER_MISMATCH)));
    // mismatching value
    let mut h = base();
    h.push(("mcp-param-region", "us"));
    let (st, _, v) = raw(&r, "POST", &h, body(json!({"region":"eu"}))).await;
    assert_eq!((st, v["error"]["code"].as_i64()), (StatusCode::BAD_REQUEST, Some(codes::HEADER_MISMATCH)));
    // base64-encoded header for a non-ASCII value matches
    let mut h = base();
    h.push(("mcp-param-region", "=?base64?WsO8cmljaA==?="));
    let (st, _, _) = raw(&r, "POST", &h, body(json!({"region":"Zürich"}))).await;
    assert_eq!(st, StatusCode::OK);
    // absent argument and absent header is fine
    let (st, _, _) = raw(&r, "POST", &base(), body(json!({}))).await;
    assert_eq!(st, StatusCode::OK);
}

#[tokio::test]
async fn auth_origin_and_size_limits() {
    let mut cfg = ServerConfig::new("srv", "1");
    cfg.http.bearer_token = Some("s3cret".into());
    cfg.http.allowed_origins = vec!["https://app.example".into()];
    cfg.http.max_body_bytes = 256;
    let r = server_with_tools(cfg).router();
    let ping = modern_body(1, "ping", json!({}));
    let auth = ("authorization", "Bearer s3cret");
    let mut h = modern_headers("ping", None);
    // no token
    let (st, hd, _) = raw(&r, "POST", &h, ping.clone()).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    assert_eq!(hd.get("www-authenticate").unwrap(), "Bearer");
    // wrong token (same length and different length)
    for bad in ["Bearer s3cres", "Bearer s3cret-and-more", "bearer s3cret"] {
        let mut hh = h.clone();
        hh.push(("authorization", bad));
        assert_eq!(raw(&r, "POST", &hh, ping.clone()).await.0, StatusCode::UNAUTHORIZED, "{bad}");
    }
    h.push(auth);
    assert_eq!(raw(&r, "POST", &h, ping.clone()).await.0, StatusCode::OK);
    // origin: unlisted -> 403 even with a valid token; listed passes; absent passes
    let mut ho = h.clone();
    ho.push(("origin", "https://evil.example"));
    let (st, _, v) = raw(&r, "POST", &ho, ping.clone()).await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert_eq!(v["error"]["message"], "origin not allowed");
    let mut hl = h.clone();
    hl.push(("origin", "https://app.example"));
    assert_eq!(raw(&r, "POST", &hl, ping.clone()).await.0, StatusCode::OK);
    // oversize body
    let big = modern_body(2, "ping", json!({"pad": "x".repeat(1000)}));
    assert_eq!(raw(&r, "POST", &h, big).await.0, StatusCode::PAYLOAD_TOO_LARGE);
    // origin check happens before auth (a browser-origin request with no token is 403, not 401)
    let mut hn = modern_headers("ping", None);
    hn.push(("origin", "https://evil.example"));
    assert_eq!(raw(&r, "POST", &hn, ping).await.0, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn custom_path_and_wrong_path() {
    let server = server_with_tools(ServerConfig::new("srv", "1"));
    let opts = HttpServerOptions { path: "/rpc".into(), ..Default::default() };
    let r = server.router_with(opts);
    let resp = r.clone().oneshot(axum::http::Request::builder().method("POST").uri("/mcp").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let resp = r.oneshot(axum::http::Request::builder().method("POST").uri("/rpc").header("content-type", "application/json").body(Body::from(modern_body(1, "ping", json!({})))).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST); // reaches the handler (missing metadata headers)
}

#[tokio::test]
async fn dropped_request_cancels_the_running_tool() {
    let cancelled = Arc::new(AtomicBool::new(false));
    let flag = cancelled.clone();
    let server = McpServer::new(ServerConfig::new("srv", "1"));
    let t: DynTool = Arc::new(FnTool::new(ToolSpec::new("slow", "", json!({})), move |_a, ctx| {
        let flag = flag.clone();
        async move {
            let token = ctx.exec.cancel.clone();
            tokio::spawn(async move {
                token.cancelled().await;
                flag.store(true, Ordering::SeqCst);
            });
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok(ToolOutput::text("late"))
        }
    }));
    server.add_tool(t).unwrap();
    let r = server.router();
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/mcp")
        .header("content-type", "application/json")
        .header("mcp-protocol-version", "2026-07-28")
        .header("mcp-method", "tools/call")
        .header("mcp-name", "slow")
        .body(Body::from(modern_body(1, "tools/call", json!({"name":"slow"}))))
        .unwrap();
    let res = tokio::time::timeout(Duration::from_millis(100), r.oneshot(req)).await;
    assert!(res.is_err(), "request should still be running when the client gives up");
    for _ in 0..100 {
        if cancelled.load(Ordering::SeqCst) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(cancelled.load(Ordering::SeqCst));
}

// ---------------------------------------------------------------- real client against the router

#[tokio::test]
async fn modern_client_round_trip_validates_its_own_header_mirroring() {
    let server = server_with_tools(ServerConfig::new("srv", "1"));
    let t: DynTool = Arc::new(FnTool::new(
        ToolSpec::new("sql", "", json!({"type":"object","properties":{"region":{"type":"string","x-mcp-header":"Region"}}})),
        |a, _c| async move { Ok(ToolOutput::text(format!("ran in {}", a["region"].as_str().unwrap_or("?")))) },
    ));
    server.add_tool(t).unwrap();
    let transport = Arc::new(StreamableHttpTransport::new(router_http(&server), HttpClientConfig::new(URL)));
    let client = McpClient::connect(transport.clone(), fast_config()).await.unwrap();
    assert!(client.is_modern());
    assert!(transport.session_id().is_none());
    client.list_tools().await.unwrap();
    // The server rejects mismatching Mcp-Param-* headers, so success proves the two sides agree,
    // including the base64 path for non-ASCII values.
    for region in ["eu", "Zürich", " padded ", "=?base64?x?="] {
        let r = client.call_tool("sql", json!({"region": region})).await.unwrap();
        assert_eq!(r.text(), format!("ran in {region}"));
    }
    assert_eq!(client.call_tool("weather", json!({})).await.unwrap().structured_content, Some(json!({"temp":22,"unit":"C"})));
    let e = client.call_tool("nope", json!({})).await.unwrap_err();
    assert_eq!(e.rpc_code(), Some(codes::INVALID_PARAMS));
    client.close().await.unwrap();
}

#[tokio::test]
async fn legacy_client_round_trip_with_session_and_push_stream() {
    let server = server_with_tools(handshake_only("srv"));
    let transport = Arc::new(StreamableHttpTransport::new(router_http(&server), HttpClientConfig::new(URL)));
    let client = McpClient::connect(transport.clone(), fast_config()).await.unwrap();
    assert_eq!(client.era(), Some(Era::Legacy));
    let sid = transport.session_id().expect("session id assigned by initialize");
    assert_eq!(transport.protocol_version().as_deref(), Some("2025-11-25"));
    assert_eq!(client.call_tool("echo", json!({"text":"over http"})).await.unwrap().text(), "over http");
    // GET stream: list_changed arrives as a notification
    let mut rx = client.notifications();
    assert!(transport.start_listening().await.unwrap());
    tokio::time::sleep(Duration::from_millis(50)).await;
    server.add_tool(Arc::new(FnTool::new(ToolSpec::new("late", "", json!({})), |_a, _c| async move { Ok(ToolOutput::text("")) }))).unwrap();
    let n = tokio::time::timeout(Duration::from_secs(2), rx.recv()).await.unwrap().unwrap();
    assert_eq!(n.method, "notifications/tools/list_changed");
    assert_eq!(client.list_tools().await.unwrap().len(), 3);
    client.close().await.unwrap();
    assert!(sid.len() > 8);
}

#[tokio::test]
async fn delete_on_close_removes_the_server_session() {
    let server = server_with_tools(handshake_only("srv"));
    let router = server.router(); // one router = one session table
    let http: nexura_core::http::DynTransport = Arc::new(RouterTransport { router: router.clone() });
    let transport = Arc::new(StreamableHttpTransport::new(http, HttpClientConfig::new(URL)));
    let client = McpClient::connect(transport.clone(), fast_config()).await.unwrap();
    let sid = transport.session_id().unwrap();
    let ping = json!({"jsonrpc":"2.0","id":99,"method":"ping"}).to_string();
    assert_eq!(raw(&router, "POST", &[JSON, ("mcp-session-id", &sid)], ping.clone()).await.0, StatusCode::OK);
    client.close().await.unwrap();
    assert_eq!(raw(&router, "POST", &[JSON, ("mcp-session-id", &sid)], ping).await.0, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn bearer_auth_end_to_end() {
    let mut cfg = ServerConfig::new("srv", "1");
    cfg.http.bearer_token = Some("tok".into());
    let server = server_with_tools(cfg);
    let denied = McpClient::connect(Arc::new(StreamableHttpTransport::new(router_http(&server), HttpClientConfig::new(URL))), fast_config()).await.err().unwrap();
    assert!(matches!(denied, McpError::HttpStatus { status: 401 }), "{denied:?}");
    let ok = McpClient::connect(Arc::new(StreamableHttpTransport::new(router_http(&server), HttpClientConfig::new(URL).bearer("tok"))), fast_config()).await.unwrap();
    assert!(ok.is_modern());
}

#[tokio::test]
async fn binding_is_loopback_only_by_default() {
    let server = server_with_tools(ServerConfig::new("srv", "1"));
    let e = server.serve_http("0.0.0.0:0".parse().unwrap()).await.err().unwrap();
    assert!(matches!(e, McpError::Config(ref m) if m.contains("non-loopback")), "{e:?}");
    let handle = server.serve_http_loopback(0).await.unwrap();
    assert!(handle.addr.ip().is_loopback());
    assert_ne!(handle.addr.port(), 0);
    handle.shutdown().await;
    let mut cfg = ServerConfig::new("srv", "1");
    cfg.http.allow_non_loopback = true;
    let h = server_with_tools(cfg).serve_http("0.0.0.0:0".parse().unwrap()).await.unwrap();
    h.shutdown().await;
}

#[test]
fn options_debug_redacts_token() {
    let o = HttpServerOptions { bearer_token: Some("sekrit".into()), ..Default::default() };
    assert!(!format!("{o:?}").contains("sekrit"));
}
