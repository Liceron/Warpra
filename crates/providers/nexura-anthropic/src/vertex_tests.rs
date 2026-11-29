//! Claude-on-Vertex tests over `MockTransport`: URL, headers, body, streaming, errors, token sources.

use std::sync::Arc;

use nexura_core::context::ExecutionContext;
use nexura_core::error::NexuraError;
use nexura_core::http::{MockResponse, MockTransport};
use nexura_core::message::Message;
use nexura_core::model::{collect_stream, ChatModel, GenerationRequest};
use serde_json::{json, Value};

use crate::{AnthropicChat, AnthropicConfig, StaticToken, TokenFuture, TokenSource, VertexConfig};

const MODEL: &str = "claude-sonnet-4-5@20250929";

fn model(mock: &MockTransport, location: &str, tokens: Arc<dyn TokenSource>) -> AnthropicChat {
    let cfg = AnthropicConfig::builder(MODEL).for_vertex().transport(mock.clone().arc()).beta("tool-x").build().unwrap();
    AnthropicChat::new_vertex(cfg, VertexConfig::new("proj-1", location, tokens))
}

fn ok_resp() -> MockResponse {
    MockResponse::json(
        200,
        json!({"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[{"type":"text","text":"hi"}],
               "stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}),
    )
}

fn req() -> GenerationRequest {
    let mut r = GenerationRequest::new(vec![Message::user("hello")]);
    r.max_tokens = Some(64);
    r
}

#[tokio::test]
async fn raw_predict_url_headers_and_body() {
    let mock = MockTransport::new();
    mock.push(ok_resp());
    let m = model(&mock, "us-east5", Arc::new(StaticToken::new("ya29.token")));
    assert_eq!(m.model_id(), format!("vertex_anthropic:{MODEL}"));
    let r = m.generate(req(), &ExecutionContext::new()).await.unwrap();
    assert_eq!(r.message.text(), "hi");
    let http = mock.last_request().unwrap();
    assert_eq!(
        http.url,
        "https://us-east5-aiplatform.googleapis.com/v1/projects/proj-1/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-5@20250929:rawPredict"
    );
    assert_eq!(http.header_value("authorization"), Some("Bearer ya29.token"));
    assert!(http.header_value("x-api-key").is_none());
    assert!(http.header_value("anthropic-version").is_none());
    assert_eq!(http.header_value("anthropic-beta"), Some("tool-x"));
    let body: Value = http.json_body().unwrap();
    assert!(body.get("model").is_none());
    assert_eq!(body["anthropic_version"], "vertex-2023-10-16");
    assert_eq!(body["max_tokens"], 64);
    assert!(body.get("stream").is_none());
    assert_eq!(body["messages"][0]["role"], "user");
}

#[tokio::test]
async fn host_selection_by_location() {
    let t: Arc<dyn TokenSource> = Arc::new(StaticToken::new("t"));
    assert_eq!(VertexConfig::new("p", "global", t.clone()).host_url(), "https://aiplatform.googleapis.com");
    assert_eq!(VertexConfig::new("p", "eu", t.clone()).host_url(), "https://aiplatform.eu.rep.googleapis.com");
    assert_eq!(VertexConfig::new("p", "europe-west1", t.clone()).host_url(), "https://europe-west1-aiplatform.googleapis.com");
    assert_eq!(VertexConfig::new("p", "us", t).with_base_url("http://gw/").host_url(), "http://gw");
}

#[tokio::test]
async fn stream_raw_predict_decodes_sse() {
    let mock = MockTransport::new();
    let events = [
        json!({"type":"message_start","message":{"id":"msg_9","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[],"usage":{"input_tokens":7,"output_tokens":1}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}),
        json!({"type":"message_stop"}),
    ];
    let strs: Vec<String> = events.iter().map(Value::to_string).collect();
    let pairs: Vec<(Option<&str>, &str)> = events.iter().zip(&strs).map(|(e, s)| (e["type"].as_str(), s.as_str())).collect();
    mock.push(MockResponse::sse(&pairs));
    let m = model(&mock, "global", Arc::new(StaticToken::new("tok")));
    let stream = m.stream(req(), &ExecutionContext::new()).await.unwrap();
    let resp = collect_stream(stream).await.unwrap();
    assert_eq!(resp.message.text(), "Hello");
    assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
    let http = mock.last_request().unwrap();
    assert_eq!(
        http.url,
        "https://aiplatform.googleapis.com/v1/projects/proj-1/locations/global/publishers/anthropic/models/claude-sonnet-4-5@20250929:streamRawPredict"
    );
    assert_eq!(http.header_value("accept"), Some("text/event-stream"));
    let body: Value = http.json_body().unwrap();
    assert_eq!(body["stream"], true);
    assert_eq!(body["anthropic_version"], "vertex-2023-10-16");
    assert!(body.get("model").is_none());
}

#[tokio::test]
async fn google_shaped_errors_map_and_redact_token() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(403, json!({"error":{"code":403,"message":"Permission denied for token ya29.secret-token on project","status":"PERMISSION_DENIED"}})));
    mock.push(MockResponse::json(429, json!({"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}})).with_header("retry-after", "3"));
    mock.push(MockResponse::json(404, json!({"error":{"code":404,"message":"Publisher Model not found","status":"NOT_FOUND"}})));
    let m = model(&mock, "us-east5", Arc::new(StaticToken::new("ya29.secret-token")));
    let c = ExecutionContext::new();
    let e = m.generate(req(), &c).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderAuth { .. }), "{e:?}");
    assert!(!e.to_string().contains("ya29.secret-token"));
    let e = m.generate(req(), &c).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderRateLimited { .. }), "{e:?}");
    let e = m.generate(req(), &c).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderClient { status: 404, .. }), "{e:?}");
}

#[tokio::test]
async fn closure_token_source_is_called_per_request() {
    let mock = MockTransport::new();
    mock.push(ok_resp());
    mock.push(ok_resp());
    let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let c2 = counter.clone();
    let src = move || -> TokenFuture {
        let n = c2.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async move { Ok(format!("tok-{n}")) })
    };
    let m = model(&mock, "us-east5", Arc::new(src));
    let c = ExecutionContext::new();
    m.generate(req(), &c).await.unwrap();
    m.generate(req(), &c).await.unwrap();
    let reqs = mock.requests();
    assert_eq!(reqs[0].header_value("authorization"), Some("Bearer tok-0"));
    assert_eq!(reqs[1].header_value("authorization"), Some("Bearer tok-1"));
}

#[tokio::test]
async fn token_failure_surfaces_without_sending() {
    let mock = MockTransport::new();
    let src = || -> TokenFuture { Box::pin(async { Err(NexuraError::ProviderAuth { provider: "vertex".into(), message: "no creds".into() }) }) };
    let m = model(&mock, "us-east5", Arc::new(src));
    let e = m.generate(req(), &ExecutionContext::new()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderAuth { .. }));
    assert!(mock.requests().is_empty());
    // streaming path too
    let r = m.stream(req(), &ExecutionContext::new()).await;
    assert!(r.is_err());
}
