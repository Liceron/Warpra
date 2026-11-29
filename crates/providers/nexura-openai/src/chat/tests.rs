use std::time::Duration;

use nexura_core::http::{MockResponse, MockTransport};
use nexura_core::{
    collect_stream, Attachment, ChatModel, ExecutionContext, GenerationRequest, Message, NexuraError, StreamDelta, ToolCall, ToolChoice,
    ToolResult, ToolSpec,
};
use futures::StreamExt;
use serde_json::{json, Value};

use super::*;
use crate::testutil::{header, last_json};

fn model(cfg: OpenAIConfig) -> (OpenAIChat, MockTransport) {
    let t = MockTransport::new();
    (OpenAIChat::new(cfg, "gpt-test").with_transport(t.clone().arc()), t)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::new()
}

fn ok_reply() -> MockResponse {
    MockResponse::json(200, json!({"id":"chatcmpl-1","model":"gpt-test-2025","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}))
}

fn sse_chunks(chunks: &[Value]) -> MockResponse {
    let mut events: Vec<String> = chunks.iter().map(|c| c.to_string()).collect();
    events.push("[DONE]".into());
    let refs: Vec<(Option<&str>, &str)> = events.iter().map(|e| (None, e.as_str())).collect();
    MockResponse::sse(&refs)
}

fn weather_tool() -> ToolSpec {
    ToolSpec::new("get_weather", "Weather", json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}))
}

#[tokio::test]
async fn request_json_shape_covers_every_field() {
    let cfg = OpenAIConfig::openai("sk-test-key").with_organization("org-1").with_project("proj-1").with_header("x-default", "d");
    let (m, t) = model(cfg);
    t.push(ok_reply());
    let mut req = GenerationRequest::new(vec![
        Message::system("be brief"),
        Message::user("weather?"),
        Message::assistant_tool_calls(None, vec![ToolCall { id: "c1".into(), name: "get_weather".into(), arguments: json!({"city":"Paris"}), raw_arguments: Some("{\"city\": \"Paris\"}".into()) }]),
        Message::tool(&ToolResult { tool_call_id: "c1".into(), name: "get_weather".into(), content: "sunny".into(), is_error: false }),
    ])
    .with_tools(vec![weather_tool()]);
    req.tool_choice = Some(ToolChoice::Tool("get_weather".into()));
    req.parallel_tool_calls = Some(false);
    req.max_tokens = Some(99);
    req.temperature = Some(0.25);
    req.top_p = Some(0.5);
    req.seed = Some(7);
    req.stop_sequences = vec!["END".into()];
    req.presence_penalty = Some(0.1);
    req.frequency_penalty = Some(0.2);
    req.reasoning_effort = Some("low".into());
    req.user = Some("u-1".into());
    req.extra_headers.insert("x-trace".into(), "t1".into());
    req.extra = Some(serde_json::from_value(json!({"temperature": 0.9, "logit_bias": {"1": 2}})).unwrap());
    m.generate(req, &ctx()).await.unwrap();

    let r = t.last_request().unwrap();
    assert_eq!(r.url, "https://api.openai.com/v1/chat/completions");
    assert_eq!(header(&r, "authorization"), Some("Bearer sk-test-key"));
    assert_eq!(header(&r, "content-type"), Some("application/json"));
    assert_eq!(header(&r, "accept"), Some("application/json"));
    assert_eq!(header(&r, "openai-organization"), Some("org-1"));
    assert_eq!(header(&r, "openai-project"), Some("proj-1"));
    assert_eq!(header(&r, "x-default"), Some("d"));
    assert_eq!(header(&r, "x-trace"), Some("t1"));

    let b = last_json(&t);
    assert_eq!(b["model"], "gpt-test");
    assert!(b.get("stream").is_none());
    assert_eq!(b["messages"][0], json!({"role":"system","content":"be brief"}));
    assert_eq!(b["messages"][1], json!({"role":"user","content":"weather?"}));
    assert_eq!(b["messages"][2]["role"], "assistant");
    assert!(b["messages"][2].get("content").is_none());
    assert_eq!(b["messages"][2]["tool_calls"][0], json!({"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}}));
    assert_eq!(b["messages"][3], json!({"role":"tool","tool_call_id":"c1","content":"sunny","name":"get_weather"}));
    assert_eq!(b["tools"][0]["function"]["name"], "get_weather");
    assert_eq!(b["tool_choice"], json!({"type":"function","function":{"name":"get_weather"}}));
    assert_eq!(b["parallel_tool_calls"], false);
    assert_eq!(b["max_completion_tokens"], 99);
    assert!(b.get("max_tokens").is_none());
    assert_eq!(b["temperature"], 0.9, "extra is merged last");
    assert_eq!(b["top_p"], 0.5);
    assert_eq!(b["seed"], 7);
    assert_eq!(b["stop"], json!(["END"]));
    assert_eq!(b["presence_penalty"].as_f64().unwrap() as f32, 0.1);
    assert_eq!(b["frequency_penalty"].as_f64().unwrap() as f32, 0.2);
    assert_eq!(b["reasoning_effort"], "low");
    assert_eq!(b["user"], "u-1");
    assert_eq!(b["logit_bias"], json!({"1": 2}));
}

#[tokio::test]
async fn tool_choice_strings_and_unused_without_tools() {
    for (tc, expect) in [(ToolChoice::Auto, "auto"), (ToolChoice::Required, "required"), (ToolChoice::None, "none")] {
        let (m, t) = model(OpenAIConfig::openai("k"));
        t.push(ok_reply());
        let mut req = GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![weather_tool()]);
        req.tool_choice = Some(tc);
        m.generate(req, &ctx()).await.unwrap();
        assert_eq!(last_json(&t)["tool_choice"], expect);
    }
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(ok_reply());
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.tool_choice = Some(ToolChoice::Auto);
    req.parallel_tool_calls = Some(true);
    m.generate(req, &ctx()).await.unwrap();
    let b = last_json(&t);
    assert!(b.get("tool_choice").is_none() && b.get("parallel_tool_calls").is_none() && b.get("tools").is_none());
}

#[tokio::test]
async fn structured_output_response_format() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(ok_reply());
    let schema = json!({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false});
    m.generate(GenerationRequest::new(vec![Message::user("x")]).with_schema("answer", schema.clone()), &ctx()).await.unwrap();
    assert_eq!(last_json(&t)["response_format"], json!({"type":"json_schema","json_schema":{"name":"answer","schema":schema,"strict":true}}));

    // A schema that is not strict-compatible must not claim strict.
    t.push(ok_reply());
    let loose = json!({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}},"required":["a"]});
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.schema = Some(loose);
    m.generate(req, &ctx()).await.unwrap();
    let rf = &last_json(&t)["response_format"]["json_schema"];
    assert_eq!(rf["name"], "output_schema");
    assert_eq!(rf["strict"], false);
}

#[tokio::test]
async fn max_tokens_field_depends_on_server() {
    let (m, t) = model(OpenAIConfig::groq("k"));
    t.push(ok_reply());
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.max_tokens = Some(5);
    m.generate(req, &ctx()).await.unwrap();
    let b = last_json(&t);
    assert_eq!(b["max_tokens"], 5);
    assert!(b.get("max_completion_tokens").is_none());
    assert_eq!(t.last_request().unwrap().url, "https://api.groq.com/openai/v1/chat/completions");
}

#[tokio::test]
async fn attachments_become_content_parts() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(ok_reply());
    let msg = Message::user("look")
        .with_attachment(Attachment::base64("image/png", "AAAA"))
        .with_attachment(Attachment::url("image/jpeg", "https://x/y.jpg"))
        .with_attachment(Attachment { name: Some("a.pdf".into()), ..Attachment::base64("application/pdf", "JVBERi0=") })
        .with_attachment(Attachment::base64("audio/wav", "UklG"))
        .with_attachment(Attachment { name: Some("n.txt".into()), ..Attachment::base64("text/plain", "aGVsbG8=") });
    m.generate(GenerationRequest::new(vec![msg]), &ctx()).await.unwrap();
    let parts = &last_json(&t)["messages"][0]["content"];
    assert_eq!(parts[0], json!({"type":"text","text":"look"}));
    assert_eq!(parts[1], json!({"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}));
    assert_eq!(parts[2], json!({"type":"image_url","image_url":{"url":"https://x/y.jpg"}}));
    assert_eq!(parts[3], json!({"type":"file","file":{"filename":"a.pdf","file_data":"data:application/pdf;base64,JVBERi0="}}));
    assert_eq!(parts[4], json!({"type":"input_audio","input_audio":{"data":"UklG","format":"wav"}}));
    assert_eq!(parts[5], json!({"type":"text","text":"[n.txt]\nhello"}));
}

#[tokio::test]
async fn unsupported_attachment_is_rejected_before_sending() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    let msg = Message::user("x").with_attachment(Attachment::url("image/png", "gs://bucket/o.png"));
    let e = m.generate(GenerationRequest::new(vec![msg]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::Capability { .. }), "{e:?}");
    let msg = Message::user("x").with_attachment(Attachment::base64("application/zip", "AA=="));
    assert!(m.generate(GenerationRequest::new(vec![msg]), &ctx()).await.is_err());
    assert!(t.requests().is_empty());
}

#[tokio::test]
async fn azure_url_headers_and_body() {
    let cfg = OpenAIConfig::azure_openai("https://res.openai.azure.com/", "my-dep", "2024-10-21", "azkey");
    let (m, t) = model(cfg);
    t.push(ok_reply());
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.max_tokens = Some(10);
    m.generate(req, &ctx()).await.unwrap();
    let r = t.last_request().unwrap();
    assert_eq!(r.url, "https://res.openai.azure.com/openai/deployments/my-dep/chat/completions?api-version=2024-10-21");
    assert_eq!(header(&r, "api-key"), Some("azkey"));
    assert!(header(&r, "authorization").is_none());
    let b = r.json_body().unwrap();
    assert!(b.get("model").is_none());
    assert_eq!(b["max_completion_tokens"], 10);
}

#[tokio::test]
async fn azure_deployment_falls_back_to_model_name() {
    let cfg = OpenAIConfig::azure_openai("https://res.openai.azure.com", "", "v1", "k");
    let (m, t) = model(cfg);
    t.push(ok_reply());
    m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert!(t.last_request().unwrap().url.contains("/deployments/gpt-test/chat/completions?api-version=v1"));
}

#[tokio::test]
async fn custom_auth_header_and_no_key() {
    let (m, t) = model(OpenAIConfig::openai("k").with_auth(crate::AuthStyle::ApiKeyHeader("x-api-key".into())));
    t.push(ok_reply());
    m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    let r = t.last_request().unwrap();
    assert_eq!(header(&r, "x-api-key"), Some("k"));
    assert!(header(&r, "authorization").is_none());

    let (m, t) = model(OpenAIConfig::lm_studio());
    t.push(ok_reply());
    m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    let r = t.last_request().unwrap();
    assert_eq!(r.url, "http://localhost:1234/v1/chat/completions");
    assert!(header(&r, "authorization").is_none());
}

#[tokio::test]
async fn extra_headers_override_defaults_case_insensitively() {
    let (m, t) = model(OpenAIConfig::openrouter("k").with_openrouter_attribution(Some("https://a"), Some("A")));
    t.push(ok_reply());
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.extra_headers.insert("x-title".into(), "Override".into());
    m.generate(req, &ctx()).await.unwrap();
    let r = t.last_request().unwrap();
    assert_eq!(header(&r, "http-referer"), Some("https://a"));
    assert_eq!(header(&r, "x-title"), Some("Override"));
    assert_eq!(r.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("x-title")).count(), 1);
}

#[tokio::test]
async fn timeout_prefers_request_over_config() {
    let (m, t) = model(OpenAIConfig::openai("k").with_timeout(Some(Duration::from_secs(5))));
    t.push(ok_reply());
    m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!(t.last_request().unwrap().timeout, Some(Duration::from_secs(5)));
    t.push(ok_reply());
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.timeout = Some(Duration::from_secs(9));
    m.generate(req, &ctx()).await.unwrap();
    assert_eq!(t.last_request().unwrap().timeout, Some(Duration::from_secs(9)));
}

#[tokio::test]
async fn response_mapping_text_usage_ids() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, json!({
        "id":"chatcmpl-9","model":"gpt-test-0613",
        "choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"length"}],
        "usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20,
                 "prompt_tokens_details":{"cached_tokens":5,"cache_write_tokens":2},
                 "completion_tokens_details":{"reasoning_tokens":3}}
    })));
    let r = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!(r.message.text(), "hello");
    assert_eq!(r.finish_reason.as_deref(), Some("length"));
    assert_eq!(r.response_id.as_deref(), Some("chatcmpl-9"));
    assert_eq!(r.response_model.as_deref(), Some("gpt-test-0613"));
    let u = r.usage.unwrap();
    assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (Some(12), Some(8), Some(20)));
    assert_eq!((u.cached_prompt_tokens, u.cache_read_input_tokens, u.cache_creation_input_tokens, u.reasoning_tokens), (Some(5), Some(5), Some(2), Some(3)));
}

#[tokio::test]
async fn response_without_usage_reports_none() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(ok_reply());
    let r = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert!(r.usage.is_none());
}

#[tokio::test]
async fn response_tool_calls_keep_raw_arguments() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, json!({"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[
        {"id":"call_a","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}},
        {"id":"call_b","type":"function","function":{"name":"noop","arguments":""}}
    ]},"finish_reason":"tool_calls"}]})));
    let r = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!(r.finish_reason.as_deref(), Some("tool_calls"));
    let calls = &r.message.tool_calls;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].id, "call_a");
    assert_eq!(calls[0].arguments, json!({"city":"Paris"}));
    assert_eq!(calls[0].raw_arguments.as_deref(), Some("{\"city\": \"Paris\"}"));
    assert_eq!(calls[1].arguments, json!({}));
    assert!(r.message.content.is_none());
}

#[tokio::test]
async fn malformed_tool_arguments_are_errors() {
    for args in ["{not json", "[1,2]"] {
        let (m, t) = model(OpenAIConfig::openai("k"));
        t.push(MockResponse::json(200, json!({"choices":[{"message":{"tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":args}}]},"finish_reason":"tool_calls"}]})));
        let e = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderResponse { .. }), "{args}: {e:?}");
    }
}

#[tokio::test]
async fn refusal_and_content_filter_and_empty() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, json!({"choices":[{"message":{"role":"assistant","content":null,"refusal":"I can't"},"finish_reason":"stop"}]})));
    let r = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!(r.message.text(), "Model Refusal: I can't");
    assert_eq!(r.finish_reason.as_deref(), Some("refusal"));

    t.push(MockResponse::json(200, json!({"choices":[{"message":{"role":"assistant","content":null},"finish_reason":"content_filter"}]})));
    let e = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderContentFilter { .. }));

    t.push(MockResponse::json(200, json!({"choices":[]})));
    assert!(matches!(m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err(), NexuraError::ProviderResponse { .. }));
    t.push(MockResponse::text(200, "not json"));
    assert!(matches!(m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err(), NexuraError::ProviderResponse { .. }));
}

#[tokio::test]
async fn reasoning_content_is_preserved_in_provider_data() {
    let (m, t) = model(OpenAIConfig::deepseek("k"));
    t.push(MockResponse::json(200, json!({"choices":[{"message":{"role":"assistant","content":"42","reasoning_content":"thinking..."},"finish_reason":"stop"}]})));
    let r = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!(r.message.provider_data.unwrap()["thinking"][0]["thinking"], "thinking...");
}

#[tokio::test]
async fn http_errors_map_per_status() {
    let key = "sk-live-aaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let body = |code: &str, msg: &str| json!({"error":{"message":msg,"type":"x","code":code}});
    let cases: Vec<(MockResponse, &str)> = vec![
        (MockResponse::json(401, body("invalid_api_key", &format!("Incorrect API key provided: {key}"))), "PROVIDER_AUTH_ERROR"),
        (MockResponse::json(403, body("forbidden", "no")), "PROVIDER_AUTH_ERROR"),
        (MockResponse::json(429, body("rate_limit_exceeded", "slow")).with_header("retry-after", "3"), "PROVIDER_RATE_LIMITED"),
        (MockResponse::json(429, body("insufficient_quota", "pay")), "PROVIDER_QUOTA_EXCEEDED"),
        (MockResponse::json(400, body("context_length_exceeded", "too long")), "PROVIDER_CONTEXT_LENGTH"),
        (MockResponse::json(400, body("content_filter", "blocked")), "PROVIDER_CONTENT_FILTER"),
        (MockResponse::json(404, body("model_not_found", "nope")), "PROVIDER_CLIENT_ERROR"),
        (MockResponse::json(500, body("server_error", "boom")), "PROVIDER_SERVER_ERROR"),
        (MockResponse::text(503, "unavailable"), "PROVIDER_SERVER_ERROR"),
    ];
    for (resp, code) in cases {
        let (m, t) = model(OpenAIConfig::openai(key));
        t.push(resp);
        let e = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert_eq!(e.code(), code, "{e:?}");
        assert!(!e.to_string().contains(key), "key leaked: {e}");
        if code == "PROVIDER_RATE_LIMITED" {
            assert_eq!(e.retry_after(), Some(Duration::from_secs(3)));
        }
    }
}

#[tokio::test]
async fn errors_apply_to_streaming_requests_too() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(429, json!({"error":{"code":"rate_limit_exceeded","message":"x"}})));
    let e = m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.err().unwrap();
    assert!(matches!(e, NexuraError::ProviderRateLimited { .. }));
}

#[tokio::test]
async fn cancelled_context_short_circuits() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    let c = ctx();
    c.cancel.cancel();
    let e = m.generate(GenerationRequest::new(vec![Message::user("x")]), &c).await.unwrap_err();
    assert!(matches!(e, NexuraError::Cancelled));
    assert!(t.requests().is_empty());
}

#[tokio::test]
async fn streaming_text_usage_and_request_shape() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(sse_chunks(&[
        json!({"id":"c1","model":"gpt-test-x","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}),
        json!({"id":"c1","choices":[{"index":0,"delta":{"content":"Hel"}}]}),
        json!({"id":"c1","choices":[{"index":0,"delta":{"content":"lo"}}]}),
        json!({"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
        json!({"id":"c1","choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6,"prompt_tokens_details":{"cached_tokens":1}}}),
    ]));
    let s = m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    let r = t.last_request().unwrap();
    assert_eq!(header(&r, "accept"), Some("text/event-stream"));
    let b = r.json_body().unwrap();
    assert_eq!(b["stream"], true);
    assert_eq!(b["stream_options"], json!({"include_usage": true}));
    let deltas: Vec<StreamDelta> = s.map(|d| d.unwrap()).collect().await;
    assert_eq!(deltas.iter().filter(|d| matches!(d, StreamDelta::TextDelta { .. })).count(), 2);
    assert!(matches!(deltas.last().unwrap(), StreamDelta::Finish { reason: Some(r), response_id: Some(i), response_model: Some(mo) } if r == "stop" && i == "c1" && mo == "gpt-test-x"));
    let usage = deltas.iter().find_map(|d| if let StreamDelta::Usage { usage } = d { Some(usage.clone()) } else { None }).unwrap();
    assert_eq!(usage.total_tokens, Some(6));
    assert_eq!(usage.cached_prompt_tokens, Some(1));

    t.push(sse_chunks(&[
        json!({"id":"c1","choices":[{"index":0,"delta":{"content":"Hi"}}]}),
        json!({"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
        json!({"id":"c1","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}),
    ]));
    let resp = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.message.text(), "Hi");
    assert_eq!(resp.usage.unwrap().total_tokens, Some(2));
}

#[tokio::test]
async fn streaming_interleaved_tool_calls_assemble() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(sse_chunks(&[
        json!({"id":"c","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[
            {"index":0,"id":"call_a","type":"function","function":{"name":"get_weather","arguments":""}}]}}]}),
        json!({"id":"c","choices":[{"index":0,"delta":{"tool_calls":[
            {"index":1,"id":"call_b","type":"function","function":{"name":"get_time","arguments":""}}]}}]}),
        json!({"id":"c","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]}}]}),
        json!({"id":"c","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"{\"tz\":\"UTC\"}"}}]}}]}),
        json!({"id":"c","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]}}]}),
        json!({"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
        json!({"id":"c","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}),
    ]));
    let req = GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![weather_tool()]);
    let resp = collect_stream(m.stream(req, &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    let calls = &resp.message.tool_calls;
    assert_eq!(calls.len(), 2);
    assert_eq!((calls[0].id.as_str(), calls[0].name.as_str()), ("call_a", "get_weather"));
    assert_eq!(calls[0].arguments, json!({"city":"Paris"}));
    assert_eq!(calls[0].raw_arguments.as_deref(), Some("{\"city\":\"Paris\"}"));
    assert_eq!((calls[1].id.as_str(), calls[1].name.as_str()), ("call_b", "get_time"));
    assert_eq!(calls[1].arguments, json!({"tz":"UTC"}));
    assert_eq!(resp.usage.unwrap().completion_tokens, Some(20));
}

#[tokio::test]
async fn streaming_survives_arbitrary_byte_chunking() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    let full = "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"héllo\"}}]}\n\ndata: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\r\n\r\n: keepalive\n\ndata: [DONE]\n\n";
    let bytes = full.as_bytes();
    let chunks: Vec<bytes::Bytes> = bytes.chunks(7).map(bytes::Bytes::copy_from_slice).collect();
    t.push(MockResponse { status: 200, headers: vec![], chunks });
    let resp = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.message.text(), "héllo");
}

#[tokio::test]
async fn streamed_refusal_and_reasoning() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(sse_chunks(&[
        json!({"id":"c","choices":[{"index":0,"delta":{"reasoning_content":"hmm"}}]}),
        json!({"id":"c","choices":[{"index":0,"delta":{"refusal":"I can"}}]}),
        json!({"id":"c","choices":[{"index":0,"delta":{"refusal":"'t"}}]}),
        json!({"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
    ]));
    let resp = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.message.text(), "Model Refusal: I can't");
    assert_eq!(resp.finish_reason.as_deref(), Some("refusal"));
    assert_eq!(resp.message.provider_data.unwrap()["thinking"][0]["thinking"], "hmm");
}

#[tokio::test]
async fn stream_without_done_but_with_finish_is_ok_and_truncated_is_error() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(MockResponse::sse(&[
        (None, r#"{"id":"c","choices":[{"index":0,"delta":{"content":"a"}}]}"#),
        (None, r#"{"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#),
    ]));
    let resp = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.message.text(), "a");

    t.push(MockResponse::sse(&[(None, r#"{"id":"c","choices":[{"index":0,"delta":{"content":"a"}}]}"#)]));
    let e = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderResponse { .. }), "{e:?}");
}

#[tokio::test]
async fn in_stream_error_chunks_and_malformed_json() {
    let (m, t) = model(OpenAIConfig::openai("sk-secret-secret-secret-1234"));
    t.push(MockResponse::sse(&[(None, r#"{"error":{"code":"insufficient_quota","message":"quota for sk-secret-secret-secret-1234"}}"#)]));
    let e = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap_err();
    assert_eq!(e.code(), "PROVIDER_QUOTA_EXCEEDED");
    assert!(!e.to_string().contains("secret-secret"));

    t.push(MockResponse::sse(&[(None, "{oops")]));
    let e = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderResponse { .. }));
}

#[tokio::test]
async fn stream_cancellation_yields_stream_cancelled() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(sse_chunks(&[json!({"id":"c","choices":[{"index":0,"delta":{"content":"a"}}]})]));
    let c = ctx();
    let mut s = m.stream(GenerationRequest::new(vec![Message::user("x")]), &c).await.unwrap();
    c.cancel.cancel();
    let first = s.next().await.unwrap();
    assert!(matches!(first, Err(NexuraError::StreamCancelled(_))));
}

#[tokio::test]
async fn only_first_choice_is_streamed() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(sse_chunks(&[
        json!({"id":"c","choices":[{"index":0,"delta":{"content":"A"}},{"index":1,"delta":{"content":"B"}}]}),
        json!({"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"},{"index":1,"delta":{},"finish_reason":"stop"}]}),
    ]));
    let resp = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.message.text(), "A");
}

#[tokio::test]
async fn sarvam_headers_body_and_capabilities() {
    let (m, t) = model(OpenAIConfig::sarvam("sv-key"));
    t.push(ok_reply());
    let mut req = GenerationRequest::new(vec![Message::system("s"), Message::user("namaste")]);
    req.max_tokens = Some(50);
    req.temperature = Some(0.3);
    req.top_p = Some(0.9);
    req.seed = Some(1);
    req.reasoning_effort = Some("low".into());
    req.user = Some("u".into());
    m.generate(req, &ctx()).await.unwrap();
    let r = t.last_request().unwrap();
    assert_eq!(r.url, "https://api.sarvam.ai/v1/chat/completions");
    assert_eq!(header(&r, "api-subscription-key"), Some("sv-key"));
    assert!(header(&r, "authorization").is_none());
    let b = r.json_body().unwrap();
    assert_eq!(b["max_tokens"], 50);
    assert_eq!(b["temperature"].as_f64().unwrap() as f32, 0.3);
    for k in ["top_p", "seed", "reasoning_effort", "user"] {
        assert!(b.get(k).is_none(), "{k} should be dropped");
    }

    let caps = m.capabilities();
    assert!(!caps.can_tools && !caps.can_embed);
    let e = m.generate(GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![weather_tool()]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::Capability { .. }));
    let e = m.generate(GenerationRequest::new(vec![Message::user("x")]).with_schema("s", json!({"type":"object"})), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::Capability { .. }));

    t.push(sse_chunks(&[json!({"id":"c","choices":[{"index":0,"delta":{"content":"ok"}}]}), json!({"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})]));
    let _ = m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!(last_json(&t)["stream_options"], json!({"include_usage": true}));
}

#[tokio::test]
async fn model_id_is_provider_prefixed() {
    let (m, _) = model(OpenAIConfig::groq("k"));
    assert_eq!(m.model_id(), "groq:gpt-test");
}

#[tokio::test]
async fn assistant_without_content_or_calls_sends_empty_string_and_tool_requires_id() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(ok_reply());
    let mut empty = Message::assistant("");
    empty.content = None;
    m.generate(GenerationRequest::new(vec![Message::user("a"), empty, Message::user("b")]), &ctx()).await.unwrap();
    assert_eq!(last_json(&t)["messages"][1], json!({"role":"assistant","content":""}));

    let mut bad = Message::tool(&ToolResult { tool_call_id: "x".into(), name: "n".into(), content: "c".into(), is_error: false });
    bad.tool_call_id = None;
    let e = m.generate(GenerationRequest::new(vec![bad]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::Validation(_)));
}
