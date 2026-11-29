//! Streamable HTTP client against scripted `MockTransport` responses.

mod common;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use common::*;
use nexura_core::http::{Method, MockResponse, MockTransport};
use nexura_mcp::jsonrpc::{codes, JsonRpcError};
use nexura_mcp::*;
use serde_json::{json, Value};

fn transport(mock: &MockTransport, cfg: HttpClientConfig) -> Arc<StreamableHttpTransport> {
    Arc::new(StreamableHttpTransport::new(mock.clone().arc(), cfg))
}

fn cfg() -> HttpClientConfig {
    HttpClientConfig::new(URL).bearer("sekrit-token")
}

fn rpc(id: i64, result: Value) -> MockResponse {
    MockResponse::json(200, json!({"jsonrpc":"2.0","id":id,"result":result}))
}

fn modern_discover(id: i64) -> MockResponse {
    rpc(id, json!({"supportedVersions":["2026-07-28"],"capabilities":{"tools":{}},"_meta":{META_SERVER_INFO:{"name":"remote","version":"2"}}}))
}

#[tokio::test]
async fn legacy_session_flow_headers_and_delete() {
    let mock = MockTransport::new();
    mock.push(MockResponse::text(404, "not found")) // server/discover: not a modern server
        .push(
            rpc(2, json!({"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"old","version":"1"}}))
                .with_header("Mcp-Session-Id", "sess-1"),
        )
        .push(MockResponse::text(202, ""))
        .push(rpc(3, json!({"tools":[{"name":"echo","inputSchema":{"type":"object"}}]})))
        .push(MockResponse::sse(&[
            (None, r#"{"jsonrpc":"2.0","method":"notifications/progress","params":{"progressToken":"zzz","progress":1}}"#),
            (None, r#"{"jsonrpc":"2.0","id":4,"result":{"content":[{"type":"text","text":"pong"}]}}"#),
        ]))
        .push(MockResponse::text(200, ""));
    let t = transport(&mock, cfg());
    let client = McpClient::connect(t.clone(), fast_config()).await.unwrap();
    assert_eq!(client.era(), Some(Era::Legacy));
    assert_eq!(client.protocol_version().as_deref(), Some("2025-06-18"));
    assert_eq!(t.session_id().as_deref(), Some("sess-1"));
    assert_eq!(client.list_tools().await.unwrap()[0].name, "echo");
    assert_eq!(client.call_tool("echo", json!({"text":"ping"})).await.unwrap().text(), "pong");
    client.close().await.unwrap();

    let reqs = mock.requests();
    assert_eq!(reqs.len(), 6);
    for r in &reqs {
        assert_eq!(r.url, URL);
        assert_eq!(r.header_value("authorization"), Some("Bearer sekrit-token"));
    }
    // 1. discover: modern headers, no session
    assert_eq!(reqs[0].method, Method::Post);
    assert_eq!(reqs[0].header_value("accept"), Some("application/json, text/event-stream"));
    assert_eq!(reqs[0].header_value("content-type"), Some("application/json"));
    assert_eq!(reqs[0].header_value("mcp-protocol-version"), Some("2026-07-28"));
    assert_eq!(reqs[0].header_value("mcp-method"), Some("server/discover"));
    assert_eq!(reqs[0].header_value("mcp-session-id"), None);
    let b0 = reqs[0].json_body().unwrap();
    assert_eq!(b0["method"], "server/discover");
    assert_eq!(b0["params"]["_meta"][META_PROTOCOL_VERSION], "2026-07-28");
    // 2. initialize: no session and no version header yet
    assert_eq!(reqs[1].header_value("mcp-session-id"), None);
    assert_eq!(reqs[1].header_value("mcp-protocol-version"), None);
    assert_eq!(reqs[1].header_value("mcp-method"), None);
    assert_eq!(reqs[1].json_body().unwrap()["params"]["protocolVersion"], "2025-11-25");
    // 3. initialized notification and later requests: session + negotiated version
    assert_eq!(reqs[2].json_body().unwrap()["method"], "notifications/initialized");
    for r in &reqs[2..] {
        assert_eq!(r.header_value("mcp-session-id"), Some("sess-1"));
        assert_eq!(r.header_value("mcp-protocol-version"), Some("2025-06-18"));
        assert_eq!(r.header_value("accept"), Some("application/json, text/event-stream"));
    }
    assert_eq!(reqs[4].json_body().unwrap()["params"], json!({"name":"echo","arguments":{"text":"ping"}}));
    // 6. DELETE on close
    assert_eq!(reqs[5].method, Method::Delete);
    assert_eq!(reqs[5].header_value("mcp-session-id"), Some("sess-1"));
}

#[tokio::test]
async fn modern_requests_are_stateless_and_mirror_headers() {
    let mock = MockTransport::new();
    let schema = json!({"type":"object","properties":{"region":{"type":"string","x-mcp-header":"Region"},"q":{"type":"string"}}});
    let bad = json!({"type":"object","properties":{"n":{"type":"number","x-mcp-header":"N"}}});
    mock.push(modern_discover(1))
        .push(rpc(2, json!({"tools":[{"name":"sql","inputSchema":schema},{"name":"bad","inputSchema":bad}],"resultType":"complete"})))
        .push(rpc(3, json!({"content":[{"type":"text","text":"rows"}],"resultType":"complete"})))
        .push(rpc(4, json!({"contents":[{"uri":"file:///ü","text":"x"}],"resultType":"complete"})));
    let client = McpClient::connect(transport(&mock, cfg()), fast_config()).await.unwrap();
    assert!(client.is_modern());
    assert_eq!(client.server_info().unwrap().implementation.unwrap().name, "remote");
    // the tool with an invalid annotation is left out over modern HTTP
    let tools = client.list_tools().await.unwrap();
    assert_eq!(tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), vec!["sql"]);
    assert_eq!(client.call_tool("sql", json!({"region":"Zürich","q":"select"})).await.unwrap().text(), "rows");
    client.read_resource("file:///ü").await.unwrap();

    let reqs = mock.requests();
    assert_eq!(reqs.len(), 4);
    for r in &reqs {
        assert_eq!(r.header_value("mcp-protocol-version"), Some("2026-07-28"));
        assert_eq!(r.header_value("mcp-session-id"), None);
        let meta = &r.json_body().unwrap()["params"]["_meta"];
        assert_eq!(meta[META_PROTOCOL_VERSION], "2026-07-28");
        assert_eq!(meta[META_CLIENT_INFO]["name"], "nexura-mcp");
        assert!(meta[META_CLIENT_CAPABILITIES].is_object());
    }
    assert_eq!(reqs[1].header_value("mcp-method"), Some("tools/list"));
    assert_eq!(reqs[1].header_value("mcp-name"), None);
    assert_eq!(reqs[2].header_value("mcp-method"), Some("tools/call"));
    assert_eq!(reqs[2].header_value("mcp-name"), Some("sql"));
    assert_eq!(reqs[2].header_value("mcp-param-region"), Some("=?base64?WsO8cmljaA==?="));
    assert_eq!(reqs[2].header_value("mcp-param-q"), None);
    assert_eq!(reqs[3].header_value("mcp-name"), Some("=?base64?ZmlsZTovLy/DvA==?="));
    client.close().await.unwrap();
    assert_eq!(mock.requests().len(), 4, "no DELETE without a session");
}

#[tokio::test]
async fn modern_unsupported_version_body_on_400_triggers_handshake_fallback() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(400, json!({"jsonrpc":"2.0","id":null,"error":{"code":-32022,"message":"Unsupported protocol version","data":{"supported":["2025-11-25","2025-06-18"]}}})))
        .push(rpc(2, json!({"protocolVersion":"2025-11-25","capabilities":{},"serverInfo":{"name":"dual","version":"1"}})))
        .push(MockResponse::text(202, ""));
    let client = McpClient::connect(transport(&mock, cfg()), fast_config()).await.unwrap();
    assert_eq!(client.era(), Some(Era::Legacy));
    assert_eq!(mock.requests().len(), 3);
}

#[tokio::test]
async fn http_405_and_400_without_rpc_body_mean_legacy_but_other_statuses_fail() {
    for status in [400u16, 405] {
        let mock = MockTransport::new();
        mock.push(MockResponse::text(status, "")).push(rpc(2, json!({"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"o","version":"1"}}))).push(MockResponse::text(202, ""));
        let client = McpClient::connect(transport(&mock, cfg()), fast_config()).await.unwrap();
        assert_eq!(client.protocol_version().as_deref(), Some("2024-11-05"));
    }
    let mock = MockTransport::new();
    mock.push(MockResponse::text(401, "{\"leak\":\"sekrit-token\"}"));
    let e = McpClient::connect(transport(&mock, cfg()), fast_config()).await.err().unwrap();
    assert!(matches!(e, McpError::HttpStatus { status: 401 }));
    let text = e.to_string();
    assert!(text.contains("401") && !text.contains("sekrit") && !text.contains("localhost"), "{text}");
}

#[tokio::test]
async fn redirects_are_refused() {
    let mock = MockTransport::new();
    mock.push(MockResponse::text(302, "").with_header("Location", "http://evil.example/steal"));
    let e = McpClient::connect(transport(&mock, cfg()), fast_config()).await.err().unwrap();
    let text = e.to_string();
    assert!(text.contains("redirect") && !text.contains("evil.example"), "{text}");
    assert_eq!(mock.requests().len(), 1);
}

#[tokio::test]
async fn session_404_is_session_expired() {
    let mock = MockTransport::new();
    mock.push(MockResponse::text(404, "")).push(rpc(2, json!({"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"o","version":"1"}}).clone()).with_header("mcp-session-id", "s")).push(MockResponse::text(202, ""));
    mock.push(MockResponse::text(404, ""));
    let client = McpClient::connect(transport(&mock, cfg()), fast_config()).await.unwrap();
    assert!(matches!(client.ping().await.unwrap_err(), McpError::SessionExpired));
}

#[tokio::test]
async fn batch_array_replies_and_sse_variants_are_understood() {
    let mock = MockTransport::new();
    mock.push(MockResponse::text(404, ""))
        .push(rpc(2, json!({"protocolVersion":"2025-03-26","capabilities":{},"serverInfo":{"name":"o","version":"1"}})))
        .push(MockResponse::text(202, ""))
        .push(MockResponse::json(200, json!([{"jsonrpc":"2.0","method":"notifications/message","params":{"level":"info","data":"x"}},{"jsonrpc":"2.0","id":3,"result":{}}])))
        // SSE with CRLF line endings and a multi-line data field
        .push(MockResponse {
            status: 200,
            headers: vec![("content-type".into(), "text/event-stream".into())],
            chunks: vec!["event: message\r\ndata: {\"jsonrpc\":\"2.0\",\r\ndata: \"id\":4,\"result\":{}}\r\n\r\n".into()],
        });
    let client = McpClient::connect(transport(&mock, cfg()), fast_config()).await.unwrap();
    let mut rx = client.notifications();
    client.ping().await.unwrap();
    assert_eq!(rx.recv().await.unwrap().method, "notifications/message");
    client.ping().await.unwrap();
}

#[tokio::test]
async fn sse_stream_ending_without_a_response_becomes_an_error_not_a_hang() {
    let mock = MockTransport::new();
    mock.push(MockResponse::text(404, ""))
        .push(rpc(2, json!({"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"o","version":"1"}})))
        .push(MockResponse::text(202, ""))
        .push(MockResponse::sse(&[(None, r#"{"jsonrpc":"2.0","method":"notifications/message","params":{}}"#)]));
    let client = McpClient::connect(transport(&mock, cfg()), fast_config()).await.unwrap();
    let e = client.ping().await.unwrap_err();
    assert!(matches!(e, McpError::JsonRpc(ref j) if j.code == codes::SERVER_ERROR), "{e:?}");
}

struct Sampler;

#[async_trait]
impl ClientHandler for Sampler {
    fn capabilities(&self) -> ClientCapabilities {
        ClientCapabilities { sampling: Some(json!({})), ..Default::default() }
    }

    async fn create_message(&self, _p: CreateMessageParams) -> Result<CreateMessageResult, JsonRpcError> {
        Ok(CreateMessageResult { role: "assistant".into(), content: ContentBlock::text("sampled"), model: "m".into(), stop_reason: None })
    }
}

#[tokio::test]
async fn server_request_inside_an_sse_stream_is_answered_with_a_posted_response() {
    let mock = MockTransport::new();
    mock.push(MockResponse::text(404, ""))
        .push(rpc(2, json!({"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"o","version":"1"}})).with_header("mcp-session-id", "s9"))
        .push(MockResponse::text(202, ""))
        .push(MockResponse::sse(&[
            (None, r#"{"jsonrpc":"2.0","id":"srv-1","method":"sampling/createMessage","params":{"messages":[{"role":"user","content":{"type":"text","text":"hi"}}],"maxTokens":5}}"#),
            (None, r#"{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"final"}]}}"#),
        ]))
        .push(MockResponse::text(202, "")); // the answer to the server's request
    let cfg2 = ClientConfig { handler: Some(Arc::new(Sampler)), ..fast_config() };
    let client = McpClient::connect(transport(&mock, cfg()), cfg2).await.unwrap();
    assert_eq!(client.call_tool("t", json!({})).await.unwrap().text(), "final");
    let mut answer = None;
    for _ in 0..100 {
        answer = mock.requests().into_iter().find(|r| r.json_body().is_some_and(|b| b["id"] == "srv-1" && b.get("method").is_none()));
        if answer.is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let answer = answer.expect("client must POST a JSON-RPC response to the server request");
    let body = answer.json_body().unwrap();
    assert_eq!(body["result"]["content"]["text"], "sampled");
    assert_eq!(answer.header_value("mcp-session-id"), Some("s9"));
    assert_eq!(answer.header_value("mcp-protocol-version"), Some("2025-06-18"));
    // initialize declared the sampling capability
    assert_eq!(mock.requests()[1].json_body().unwrap()["params"]["capabilities"]["sampling"], json!({}));
}

#[tokio::test]
async fn timeout_sends_cancelled_on_legacy_http_but_not_on_modern_http() {
    // legacy session: the request is accepted with 202 and never answered
    let mock = MockTransport::new();
    mock.push(MockResponse::text(404, ""))
        .push(rpc(2, json!({"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"o","version":"1"}})).with_header("mcp-session-id", "s"))
        .push(MockResponse::text(202, ""))
        .push(MockResponse::text(202, ""))
        .push(MockResponse::text(202, ""));
    let client = McpClient::connect(transport(&mock, cfg()), fast_config()).await.unwrap();
    let e = client.call_tool_with("t", json!({}), CallOptions { timeout: Some(Duration::from_millis(50)), ..Default::default() }).await.unwrap_err();
    assert!(e.is_timeout());
    let last = mock.last_request().unwrap().json_body().unwrap();
    assert_eq!(last["method"], "notifications/cancelled");
    assert_eq!(last["params"]["requestId"], 3);
    // modern: closing the stream is the signal, no notification is POSTed
    let mock = MockTransport::new();
    mock.push(modern_discover(1)).push(MockResponse::text(202, ""));
    let client = McpClient::connect(transport(&mock, cfg()), fast_config()).await.unwrap();
    let e = client.call_tool_with("t", json!({}), CallOptions { timeout: Some(Duration::from_millis(50)), ..Default::default() }).await.unwrap_err();
    assert!(e.is_timeout());
    assert_eq!(mock.requests().len(), 2);
}

#[tokio::test]
async fn get_stream_delivers_server_notifications_and_405_is_tolerated() {
    let mock = MockTransport::new();
    mock.push(MockResponse::text(404, ""))
        .push(rpc(2, json!({"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"o","version":"1"}})).with_header("mcp-session-id", "s"))
        .push(MockResponse::text(202, ""));
    mock.route(Method::Get, "/mcp", MockResponse::sse(&[(None, r#"{"jsonrpc":"2.0","method":"notifications/tools/list_changed"}"#)]));
    let t = transport(&mock, cfg());
    let client = McpClient::connect(t.clone(), fast_config()).await.unwrap();
    let mut rx = client.notifications();
    assert!(t.start_listening().await.unwrap());
    assert_eq!(tokio::time::timeout(Duration::from_secs(2), rx.recv()).await.unwrap().unwrap().method, "notifications/tools/list_changed");
    let get = mock.requests().into_iter().find(|r| r.method == Method::Get).unwrap();
    assert_eq!(get.header_value("accept"), Some("text/event-stream"));
    assert_eq!(get.header_value("mcp-session-id"), Some("s"));
    // a server that refuses
    let mock2 = MockTransport::new();
    mock2.push(MockResponse::text(404, "")).push(rpc(2, json!({"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"o","version":"1"}})).with_header("mcp-session-id", "s")).push(MockResponse::text(202, ""));
    mock2.route(Method::Get, "/mcp", MockResponse::text(405, ""));
    let t2 = transport(&mock2, cfg());
    let _c = McpClient::connect(t2.clone(), fast_config()).await.unwrap();
    assert!(!t2.start_listening().await.unwrap());
}

#[tokio::test]
async fn config_debug_never_prints_secrets() {
    let c = HttpClientConfig::new("http://h/mcp?key=abc").bearer("sekrit-token").header("x-api-key", "also-secret");
    let d = format!("{c:?}");
    assert!(!d.contains("sekrit") && !d.contains("also-secret") && d.contains("x-api-key"), "{d}");
}

#[tokio::test]
async fn requests_after_close_fail() {
    let mock = MockTransport::new();
    mock.push(modern_discover(1));
    let client = McpClient::connect(transport(&mock, cfg()), fast_config()).await.unwrap();
    client.close().await.unwrap();
    assert!(client.ping().await.is_err());
}
