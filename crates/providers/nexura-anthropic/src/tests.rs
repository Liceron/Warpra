//! End-to-end tests over `MockTransport`: exact outgoing JSON/headers and parsed results.

use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::NexuraError;
use nexura_core::http::{MockResponse, MockTransport};
use nexura_core::message::{Attachment, AttachmentSource, Message, ToolCall, ToolResult};
use nexura_core::model::{collect_stream, CachePolicy, ChatModel, GenerationRequest, StreamDelta, ToolChoice};
use nexura_core::tool::ToolSpec;
use serde_json::{json, Value};

use crate::{AnthropicChat, AnthropicConfig, StructuredOutputMode, THINKING_KEY};

const OLD_MODEL: &str = "claude-3-5-sonnet-20241022";
const NEW_MODEL: &str = "claude-sonnet-4-5";

fn chat_with(mock: &MockTransport, model: &str, f: impl FnOnce(crate::AnthropicConfigBuilder) -> crate::AnthropicConfigBuilder) -> AnthropicChat {
    let b = AnthropicConfig::builder(model).api_key("test-key-123").transport(mock.clone().arc());
    AnthropicChat::new(f(b).build().unwrap())
}

fn chat(mock: &MockTransport) -> AnthropicChat {
    chat_with(mock, OLD_MODEL, |b| b)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::new()
}

fn text_resp(text: &str) -> MockResponse {
    MockResponse::json(
        200,
        json!({"id":"msg_1","type":"message","role":"assistant","model":"m-resp","content":[{"type":"text","text":text}],
               "stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}),
    )
}

fn body(mock: &MockTransport) -> Value {
    mock.last_request().unwrap().json_body().unwrap()
}

async fn run_gen(model: &AnthropicChat, req: GenerationRequest) -> nexura_core::Result<nexura_core::ModelResponse> {
    model.generate(req, &ctx()).await
}

fn weather_tool() -> ToolSpec {
    ToolSpec::new("get_weather", "Weather lookup", json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}))
}

#[test]
fn model_id_and_capabilities() {
    let m = chat(&MockTransport::new());
    assert_eq!(m.model_id(), "anthropic:claude-3-5-sonnet-20241022");
    let c = m.capabilities();
    assert!(c.can_stream && c.can_tools && c.can_structured_output && c.can_multimodal && !c.can_embed);
}

#[tokio::test]
async fn basic_request_url_headers_body_and_response() {
    let mock = MockTransport::new();
    mock.push(text_resp("hi there"));
    let model = chat(&mock);
    let resp = run_gen(&model, GenerationRequest::new(vec![Message::user("hello")])).await.unwrap();

    let req = mock.last_request().unwrap();
    assert_eq!(req.url, "https://api.anthropic.com/v1/messages");
    assert_eq!(req.header_value("x-api-key"), Some("test-key-123"));
    assert_eq!(req.header_value("anthropic-version"), Some("2023-06-01"));
    assert_eq!(req.header_value("content-type"), Some("application/json"));
    assert_eq!(req.header_value("anthropic-beta"), None);
    assert_eq!(
        req.json_body().unwrap(),
        json!({"model": OLD_MODEL, "max_tokens": 4096, "messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]})
    );
    assert_eq!(resp.message.text(), "hi there");
    assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
    assert_eq!(resp.response_id.as_deref(), Some("msg_1"));
    assert_eq!(resp.response_model.as_deref(), Some("m-resp"));
    let u = resp.usage.unwrap();
    assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (Some(3), Some(2), Some(5)));
}

#[tokio::test]
async fn custom_base_url_max_tokens_and_betas() {
    let mock = MockTransport::new();
    mock.push(text_resp("x"));
    let model = chat_with(&mock, OLD_MODEL, |b| {
        b.base_url("http://gateway.local/").default_max_tokens(1000).betas(["beta-a", "beta-b"]).extra_header("x-team", "t1")
    });
    run_gen(&model, GenerationRequest::new(vec![Message::user("a")])).await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!(req.url, "http://gateway.local/v1/messages");
    assert_eq!(req.header_value("anthropic-beta"), Some("beta-a,beta-b"));
    assert_eq!(req.header_value("x-team"), Some("t1"));
    assert_eq!(req.json_body().unwrap()["max_tokens"], 1000);

    mock.push(text_resp("x"));
    let mut r = GenerationRequest::new(vec![Message::user("a")]);
    r.max_tokens = Some(77);
    r.extra_headers.insert("X-Team".into(), "t2".into());
    run_gen(&model, r).await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!(req.json_body().unwrap()["max_tokens"], 77);
    assert_eq!(req.header_value("x-team"), Some("t2"));
    assert_eq!(req.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("x-team")).count(), 1);
}

#[tokio::test]
async fn system_is_top_level_and_joined() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let req = GenerationRequest::new(vec![Message::system("  Be brief. "), Message::user("q"), Message::system("Use French.")]);
    run_gen(&chat(&mock), req).await.unwrap();
    let b = body(&mock);
    assert_eq!(b["system"], "Be brief.\n\nUse French.");
    assert_eq!(b["messages"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn consecutive_same_role_messages_merge() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let req = GenerationRequest::new(vec![
        Message::user("a"),
        Message::user("b"),
        Message::assistant("c"),
        Message::assistant("d"),
        Message::user("e"),
    ]);
    run_gen(&chat(&mock), req).await.unwrap();
    assert_eq!(
        body(&mock)["messages"],
        json!([
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
            {"role":"assistant","content":[{"type":"text","text":"c"},{"type":"text","text":"d"}]},
            {"role":"user","content":[{"type":"text","text":"e"}]},
        ])
    );
}

#[tokio::test]
async fn tools_and_tool_results_map_to_blocks() {
    let mock = MockTransport::new();
    mock.push(text_resp("done"));
    let call_a = ToolCall::new("toolu_a", "get_weather", json!({"city":"Paris"}));
    let call_b = ToolCall::new("toolu_b", "get_weather", json!({"city":"Rome"}));
    let msgs = vec![
        Message::user("weather?"),
        Message::assistant_tool_calls(Some("Checking".into()), vec![call_a, call_b]),
        Message::tool(&ToolResult { tool_call_id: "toolu_a".into(), name: "get_weather".into(), content: "sunny".into(), is_error: false }),
        Message::tool(&ToolResult { tool_call_id: "toolu_b".into(), name: "get_weather".into(), content: "boom".into(), is_error: true }),
    ];
    let mut req = GenerationRequest::new(msgs).with_tools(vec![weather_tool()]);
    req.tool_choice = Some(ToolChoice::Auto);
    run_gen(&chat(&mock), req).await.unwrap();
    let b = body(&mock);
    assert_eq!(
        b["tools"],
        json!([{"name":"get_weather","description":"Weather lookup","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}])
    );
    assert_eq!(b["tool_choice"], json!({"type":"auto"}));
    assert_eq!(
        b["messages"][1],
        json!({"role":"assistant","content":[
            {"type":"text","text":"Checking"},
            {"type":"tool_use","id":"toolu_a","name":"get_weather","input":{"city":"Paris"}},
            {"type":"tool_use","id":"toolu_b","name":"get_weather","input":{"city":"Rome"}},
        ]})
    );
    // Both results merge into one user turn.
    assert_eq!(
        b["messages"][2],
        json!({"role":"user","content":[
            {"type":"tool_result","tool_use_id":"toolu_a","content":"sunny","is_error":false},
            {"type":"tool_result","tool_use_id":"toolu_b","content":"boom","is_error":true},
        ]})
    );
    assert_eq!(b["messages"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn tool_choice_variants_and_parallel_flag() {
    let cases: Vec<(Option<ToolChoice>, Option<bool>, Option<Value>)> = vec![
        (None, None, None),
        (Some(ToolChoice::Auto), None, Some(json!({"type":"auto"}))),
        (Some(ToolChoice::Required), None, Some(json!({"type":"any"}))),
        (Some(ToolChoice::None), None, Some(json!({"type":"none"}))),
        (Some(ToolChoice::Tool("get_weather".into())), None, Some(json!({"type":"tool","name":"get_weather"}))),
        (None, Some(false), Some(json!({"type":"auto","disable_parallel_tool_use":true}))),
        (Some(ToolChoice::Required), Some(false), Some(json!({"type":"any","disable_parallel_tool_use":true}))),
        (Some(ToolChoice::None), Some(false), Some(json!({"type":"none"}))),
        (Some(ToolChoice::Auto), Some(true), Some(json!({"type":"auto"}))),
    ];
    for (choice, parallel, expected) in cases {
        let mock = MockTransport::new();
        mock.push(text_resp("ok"));
        let mut req = GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![weather_tool()]);
        req.tool_choice = choice.clone();
        req.parallel_tool_calls = parallel;
        run_gen(&chat(&mock), req).await.unwrap();
        assert_eq!(body(&mock).get("tool_choice").cloned(), expected, "{choice:?} {parallel:?}");
    }
}

#[tokio::test]
async fn tool_choice_ignored_without_tools_and_strict_forwarded() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.tool_choice = Some(ToolChoice::Required);
    run_gen(&chat(&mock), req).await.unwrap();
    assert!(body(&mock).get("tool_choice").is_none());
    assert!(body(&mock).get("tools").is_none());

    mock.push(text_resp("ok"));
    let mut t = weather_tool();
    t.strict = Some(true);
    run_gen(&chat(&mock), GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![t])).await.unwrap();
    assert_eq!(body(&mock)["tools"][0]["strict"], true);
}

#[tokio::test]
async fn duplicate_and_empty_tool_data_rejected() {
    let mock = MockTransport::new();
    let model = chat(&mock);
    let dup = GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![weather_tool(), weather_tool()]);
    assert!(matches!(run_gen(&model, dup).await, Err(NexuraError::Validation(_))));

    let c = ToolCall::new("same", "f", json!({}));
    let dup_ids = GenerationRequest::new(vec![
        Message::assistant_tool_calls(None, vec![c.clone()]),
        Message::assistant_tool_calls(None, vec![c]),
    ]);
    assert!(matches!(run_gen(&model, dup_ids).await, Err(NexuraError::Validation(_))));

    let empty = GenerationRequest::new(vec![Message::assistant_tool_calls(None, vec![ToolCall::new(" ", "f", json!({}))])]);
    assert!(matches!(run_gen(&model, empty).await, Err(NexuraError::Validation(_))));

    let mut tool_msg = Message::tool(&ToolResult { tool_call_id: "x".into(), name: "f".into(), content: "r".into(), is_error: false });
    tool_msg.tool_call_id = None;
    assert!(matches!(run_gen(&model, GenerationRequest::new(vec![tool_msg])).await, Err(NexuraError::Validation(_))));
    assert!(mock.requests().is_empty(), "nothing is sent for invalid requests");
}

#[tokio::test]
async fn attachments_map_to_image_and_document_blocks() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    use base64::Engine;
    let text_b64 = base64::engine::general_purpose::STANDARD.encode("hello file");
    let msg = Message::user("describe")
        .with_attachment(Attachment::base64("image/png", "AAAA"))
        .with_attachment(Attachment::url("image/jpeg", "https://example.com/a.jpg"))
        .with_attachment(Attachment { mime_type: "application/pdf".into(), source: AttachmentSource::Base64 { data: "JVBER".into() }, name: Some("doc.pdf".into()) })
        .with_attachment(Attachment::url("application/pdf", "https://example.com/d.pdf"))
        .with_attachment(Attachment { mime_type: "text/plain".into(), source: AttachmentSource::Base64 { data: text_b64 }, name: Some("n.txt".into()) });
    run_gen(&chat(&mock), GenerationRequest::new(vec![msg])).await.unwrap();
    assert_eq!(
        body(&mock)["messages"][0]["content"],
        json!([
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},
            {"type":"image","source":{"type":"url","url":"https://example.com/a.jpg"}},
            {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBER"},"title":"doc.pdf"},
            {"type":"document","source":{"type":"url","url":"https://example.com/d.pdf"}},
            {"type":"document","source":{"type":"text","media_type":"text/plain","data":"hello file"},"title":"n.txt"},
            {"type":"text","text":"describe"},
        ])
    );
    assert!(mock.last_request().unwrap().header_value("anthropic-beta").is_none());
}

#[tokio::test]
async fn file_id_attachment_adds_files_beta() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let a = Attachment { mime_type: "application/pdf".into(), source: AttachmentSource::FileId { file_id: "file_123".into() }, name: None };
    let model = chat_with(&mock, OLD_MODEL, |b| b.beta("other-beta"));
    run_gen(&model, GenerationRequest::new(vec![Message::user("read").with_attachment(a)])).await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!(req.header_value("anthropic-beta"), Some("other-beta,files-api-2025-04-14"));
    assert_eq!(req.json_body().unwrap()["messages"][0]["content"][0], json!({"type":"document","source":{"type":"file","file_id":"file_123"}}));
}

#[tokio::test]
async fn unsupported_attachments_rejected_before_send() {
    let mock = MockTransport::new();
    let model = chat(&mock);
    for a in [
        Attachment::base64("audio/wav", "AAAA"),
        Attachment::url("image/png", "gs://bucket/x.png"),
        Attachment::url("text/plain", "https://example.com/x.txt"),
    ] {
        let r = run_gen(&model, GenerationRequest::new(vec![Message::user("x").with_attachment(a)])).await;
        assert!(matches!(r, Err(NexuraError::Capability { .. })), "{r:?}");
    }
    assert!(mock.requests().is_empty());
}

#[tokio::test]
async fn sampling_stop_user_and_extra_fields() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.temperature = Some(0.7);
    req.top_p = Some(0.9);
    req.top_k = Some(40);
    req.stop_sequences = vec!["END".into(), "STOP".into()];
    req.user = Some("user-42".into());
    let mut extra = serde_json::Map::new();
    extra.insert("service_tier".into(), json!("auto"));
    req.extra = Some(extra);
    run_gen(&chat(&mock), req).await.unwrap();
    let b = body(&mock);
    assert_eq!(b["temperature"], 0.7);
    assert_eq!(b["top_p"], 0.9);
    assert_eq!(b["top_k"], 40);
    assert_eq!(b["stop_sequences"], json!(["END", "STOP"]));
    assert_eq!(b["metadata"], json!({"user_id":"user-42"}));
    assert_eq!(b["service_tier"], "auto");
}

#[tokio::test]
async fn extra_cannot_override_provider_fields() {
    let mock = MockTransport::new();
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    let mut extra = serde_json::Map::new();
    extra.insert("model".into(), json!("other"));
    req.extra = Some(extra);
    assert!(matches!(run_gen(&chat(&mock), req).await, Err(NexuraError::Validation(_))));
}

#[tokio::test]
async fn sampling_params_dropped_for_models_that_reject_them() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let model = chat_with(&mock, "claude-sonnet-5-5", |b| b);
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.temperature = Some(0.2);
    req.top_p = Some(0.5);
    run_gen(&model, req).await.unwrap();
    let b = body(&mock);
    assert!(b.get("temperature").is_none() && b.get("top_p").is_none());
}

#[tokio::test]
async fn reasoning_effort_maps_to_output_config_when_supported() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let model = chat_with(&mock, "claude-sonnet-4-6", |b| b);
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.reasoning_effort = Some("minimal".into());
    run_gen(&model, req).await.unwrap();
    assert_eq!(body(&mock)["output_config"], json!({"effort":"low"}));

    mock.push(text_resp("ok"));
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.reasoning_effort = Some("high".into());
    run_gen(&chat(&mock), req).await.unwrap(); // old model: not sent
    assert!(body(&mock).get("output_config").is_none());
}

#[tokio::test]
async fn thinking_budget_maps_and_validates() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.thinking_budget_tokens = Some(2048);
    req.max_tokens = Some(4096);
    run_gen(&chat(&mock), req).await.unwrap();
    assert_eq!(body(&mock)["thinking"], json!({"type":"enabled","budget_tokens":2048}));

    let bad = |f: &dyn Fn(&mut GenerationRequest)| {
        let mut r = GenerationRequest::new(vec![Message::user("x")]);
        r.thinking_budget_tokens = Some(2048);
        r.max_tokens = Some(4096);
        f(&mut r);
        r
    };
    let model = chat(&mock);
    let too_small = bad(&|r| r.thinking_budget_tokens = Some(500));
    let not_below_max = bad(&|r| r.max_tokens = Some(2048));
    let hot = bad(&|r| r.temperature = Some(0.5));
    let narrow_top_p = bad(&|r| r.top_p = Some(0.5));
    let forced = bad(&|r| {
        r.tools = vec![weather_tool()];
        r.tool_choice = Some(ToolChoice::Required);
    });
    for r in [too_small, not_below_max, hot, narrow_top_p, forced] {
        assert!(matches!(run_gen(&model, r).await, Err(NexuraError::Validation(_))));
    }
    // temperature 1 is fine
    mock.push(text_resp("ok"));
    let mut ok = bad(&|_| {});
    ok.temperature = Some(1.0);
    run_gen(&model, ok).await.unwrap();
    // zero budget leaves thinking off
    mock.push(text_resp("ok"));
    let mut zero = GenerationRequest::new(vec![Message::user("x")]);
    zero.thinking_budget_tokens = Some(0);
    run_gen(&model, zero).await.unwrap();
    assert!(body(&mock).get("thinking").is_none());
}

fn person_schema() -> Value {
    json!({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0}},"required":["name","age"]})
}

#[tokio::test]
async fn structured_output_forced_tool_roundtrip() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"m","model":"x","content":[{"type":"tool_use","id":"toolu_s","name":"Person","input":{"name":"Ada","age":36}}],
               "stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1}}),
    ));
    let req = GenerationRequest::new(vec![Message::user("who?")]).with_schema("Person", person_schema());
    let resp = run_gen(&chat(&mock), req).await.unwrap();
    let b = body(&mock);
    assert_eq!(b["tools"][0]["name"], "Person");
    assert_eq!(b["tools"][0]["input_schema"], person_schema());
    assert_eq!(b["tool_choice"], json!({"type":"tool","name":"Person"}));
    assert!(b.get("output_config").is_none());
    let parsed: Value = serde_json::from_str(resp.message.text()).unwrap();
    assert_eq!(parsed, json!({"name":"Ada","age":36}));
    assert!(resp.message.tool_calls.is_empty());
    assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
}

#[tokio::test]
async fn structured_output_default_tool_name_and_wrapped_schema() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"content":[{"type":"tool_use","id":"t","name":"structured_output","input":{"value":["a","b"]}}],"stop_reason":"tool_use"}),
    ));
    let mut req = GenerationRequest::new(vec![Message::user("list")]);
    req.schema = Some(json!({"type":"array","items":{"type":"string"},"$defs":{"d":{"type":"string"}}}));
    let resp = run_gen(&chat(&mock), req).await.unwrap();
    let b = body(&mock);
    assert_eq!(b["tools"][0]["name"], "structured_output");
    assert_eq!(
        b["tools"][0]["input_schema"],
        json!({"type":"object","properties":{"value":{"type":"array","items":{"type":"string"}}},"required":["value"],"$defs":{"d":{"type":"string"}}})
    );
    assert_eq!(resp.message.text(), r#"["a","b"]"#);
}

#[tokio::test]
async fn structured_output_tool_mode_rejects_other_tools() {
    let mock = MockTransport::new();
    let req = GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![weather_tool()]).with_schema("P", person_schema());
    assert!(matches!(run_gen(&chat(&mock), req).await, Err(NexuraError::Capability { .. })));
}

#[tokio::test]
async fn structured_output_native_on_modern_models() {
    let mock = MockTransport::new();
    mock.push(text_resp(r#"{"name":"Ada","age":36}"#));
    let model = chat_with(&mock, NEW_MODEL, |b| b);
    let req = GenerationRequest::new(vec![Message::user("who?")]).with_tools(vec![weather_tool()]).with_schema("Person", person_schema());
    let resp = run_gen(&model, req).await.unwrap();
    let b = body(&mock);
    assert_eq!(
        b["output_config"]["format"],
        json!({"type":"json_schema","schema":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}})
    );
    assert!(b.get("tool_choice").is_none(), "native mode does not force a tool");
    assert_eq!(b["tools"].as_array().unwrap().len(), 1);
    assert_eq!(resp.message.text(), r#"{"name":"Ada","age":36}"#);
}

#[tokio::test]
async fn structured_output_native_unwraps_non_object_answers() {
    let mock = MockTransport::new();
    mock.push(text_resp(r#"{"value":[1,2,3]}"#));
    let model = chat_with(&mock, NEW_MODEL, |b| b);
    let mut req = GenerationRequest::new(vec![Message::user("nums")]);
    req.schema = Some(json!({"type":"array","items":{"type":"integer"}}));
    let resp = run_gen(&model, req).await.unwrap();
    assert_eq!(resp.message.text(), "[1,2,3]");
    assert_eq!(body(&mock)["output_config"]["format"]["schema"]["required"], json!(["value"]));
}

#[tokio::test]
async fn structured_output_modes_and_unexpressible_schemas() {
    // Forced tool even on a modern model.
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"content":[{"type":"tool_use","id":"t","name":"P","input":{"name":"a","age":1}}],"stop_reason":"tool_use"})));
    let model = chat_with(&mock, NEW_MODEL, |b| b.structured_output(StructuredOutputMode::Tool));
    run_gen(&model, GenerationRequest::new(vec![Message::user("x")]).with_schema("P", person_schema())).await.unwrap();
    assert_eq!(body(&mock)["tool_choice"]["name"], "P");

    // A map schema falls back from native to the forced tool.
    let map_schema = json!({"type":"object","additionalProperties":{"type":"string"}});
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"content":[{"type":"tool_use","id":"t","name":"M","input":{"k":"v"}}],"stop_reason":"tool_use"})));
    let model = chat_with(&mock, NEW_MODEL, |b| b);
    let resp = run_gen(&model, GenerationRequest::new(vec![Message::user("x")]).with_schema("M", map_schema.clone())).await.unwrap();
    assert_eq!(resp.message.text(), r#"{"k":"v"}"#);

    // Models that reject forced tools fail loudly instead.
    let model = chat_with(&mock, "claude-sonnet-5-5", |b| b);
    let r = run_gen(&model, GenerationRequest::new(vec![Message::user("x")]).with_schema("M", map_schema)).await;
    assert!(matches!(r, Err(NexuraError::Capability { .. })));
}

#[tokio::test]
async fn cache_system_prompt_with_ttl() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let mut req = GenerationRequest::new(vec![Message::system("sys"), Message::user("q")]).with_tools(vec![weather_tool()]);
    req.cache = Some(CachePolicy { cache_system: true, breakpoints: vec![], ttl: Some("1h".into()) });
    run_gen(&chat(&mock), req).await.unwrap();
    let b = body(&mock);
    assert_eq!(b["system"], json!([{"type":"text","text":"sys","cache_control":{"type":"ephemeral","ttl":"1h"}}]));
    assert!(b["tools"][0].get("cache_control").is_none());
}

#[tokio::test]
async fn cache_falls_back_to_last_tool_without_system() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let other = ToolSpec::new("other", "d", json!({"type":"object"}));
    let mut req = GenerationRequest::new(vec![Message::user("q")]).with_tools(vec![weather_tool(), other]);
    req.cache = Some(CachePolicy { cache_system: true, breakpoints: vec![], ttl: None });
    run_gen(&chat(&mock), req).await.unwrap();
    let b = body(&mock);
    assert!(b["tools"][0].get("cache_control").is_none());
    assert_eq!(b["tools"][1]["cache_control"], json!({"type":"ephemeral"}));
}

#[tokio::test]
async fn cache_breakpoints_land_on_last_block_of_selected_messages() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let call = ToolCall::new("toolu_1", "get_weather", json!({"city":"x"}));
    let msgs = vec![
        Message::system("sys"),                                  // 0 (no block)
        Message::user("first").with_attachment(Attachment::base64("image/png", "AA")), // 1
        Message::assistant_tool_calls(Some("calling".into()), vec![call]), // 2
        Message::tool(&ToolResult { tool_call_id: "toolu_1".into(), name: "get_weather".into(), content: "r".into(), is_error: false }), // 3
        Message::user("latest"),                                 // 4
    ];
    let mut req = GenerationRequest::new(msgs);
    req.cache = Some(CachePolicy { cache_system: true, breakpoints: vec![1, 2, 4], ttl: Some("5m".into()) });
    run_gen(&chat(&mock), req).await.unwrap();
    let b = body(&mock);
    let cc = json!({"type":"ephemeral"});
    assert_eq!(b["system"][0]["cache_control"], cc);
    assert_eq!(b["messages"][0]["content"][1]["cache_control"], cc); // last block of message 1 (text, after image)
    assert!(b["messages"][0]["content"][0].get("cache_control").is_none());
    assert_eq!(b["messages"][1]["content"][1]["cache_control"], cc); // tool_use of message 2
    // message 3 (tool_result) and 4 (text) merged into one user turn; only 4 is a breakpoint.
    assert!(b["messages"][2]["content"][0].get("cache_control").is_none());
    assert_eq!(b["messages"][2]["content"][1]["cache_control"], cc);
    assert!(!b.to_string().contains("__nexura"));
}

#[tokio::test]
async fn cache_breakpoints_are_capped_at_four_keeping_latest() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let mut msgs = vec![Message::system("s")];
    for i in 0..6 {
        msgs.push(Message::user(format!("u{i}")));
        msgs.push(Message::assistant(format!("a{i}")));
    }
    let mut req = GenerationRequest::new(msgs);
    req.cache = Some(CachePolicy { cache_system: true, breakpoints: (1..=12).collect(), ttl: None });
    run_gen(&chat(&mock), req).await.unwrap();
    let b = body(&mock);
    let s = b.to_string();
    assert_eq!(s.matches("cache_control").count(), 4);
    // 1 system + the 3 latest messages (index 10, 11, 12 -> a4? last three assistant/user blocks)
    let last = b["messages"].as_array().unwrap().last().unwrap();
    assert!(last["content"][0].get("cache_control").is_some());
}

#[tokio::test]
async fn cache_policy_validation() {
    let mock = MockTransport::new();
    let model = chat(&mock);
    let mut bad_ttl = GenerationRequest::new(vec![Message::user("x")]);
    bad_ttl.cache = Some(CachePolicy { cache_system: true, breakpoints: vec![], ttl: Some("2d".into()) });
    assert!(matches!(run_gen(&model, bad_ttl).await, Err(NexuraError::Validation(_))));
    let mut oob = GenerationRequest::new(vec![Message::user("x")]);
    oob.cache = Some(CachePolicy { cache_system: false, breakpoints: vec![5], ttl: None });
    assert!(matches!(run_gen(&model, oob).await, Err(NexuraError::Validation(_))));
}

#[tokio::test]
async fn response_with_text_tool_use_and_cache_usage() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"msg_9","model":"claude-x","content":[
            {"type":"text","text":"Let me "},
            {"type":"text","text":"check."},
            {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Oslo"}},
            {"type":"server_tool_use","id":"srv","name":"web_search","input":{}}
        ],"stop_reason":"tool_use","usage":{"input_tokens":5,"output_tokens":7,"cache_creation_input_tokens":11,"cache_read_input_tokens":13}}),
    ));
    let resp = run_gen(&chat(&mock), GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![weather_tool()])).await.unwrap();
    assert_eq!(resp.message.text(), "Let me check.");
    assert_eq!(resp.message.tool_calls.len(), 1);
    let tc = &resp.message.tool_calls[0];
    assert_eq!((tc.id.as_str(), tc.name.as_str()), ("toolu_1", "get_weather"));
    assert_eq!(tc.arguments, json!({"city":"Oslo"}));
    assert_eq!(tc.raw_arguments.as_deref(), Some(r#"{"city":"Oslo"}"#));
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    let u = resp.usage.unwrap();
    assert_eq!(u.prompt_tokens, Some(29));
    assert_eq!(u.cache_creation_input_tokens, Some(11));
    assert_eq!(u.cache_read_input_tokens, Some(13));
    assert!(resp.message.provider_data.is_none());
}

#[tokio::test]
async fn finish_reasons_from_stop_reasons() {
    for (sr, fr) in [("max_tokens", "length"), ("refusal", "refusal"), ("stop_sequence", "stop"), ("pause_turn", "pause_turn")] {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"content":[{"type":"text","text":"x"}],"stop_reason":sr})));
        let r = run_gen(&chat(&mock), GenerationRequest::new(vec![Message::user("x")])).await.unwrap();
        assert_eq!(r.finish_reason.as_deref(), Some(fr));
        assert!(r.usage.is_none());
    }
}

#[tokio::test]
async fn two_turn_tool_loop_round_trips_thinking_blocks() {
    let mock = MockTransport::new();
    let thinking = json!({"type":"thinking","thinking":"I should call the tool.","signature":"sig-abc=="});
    let redacted = json!({"type":"redacted_thinking","data":"ENC-DATA"});
    mock.push(MockResponse::json(
        200,
        json!({"id":"msg_a","model":"claude-x","content":[
            thinking, redacted,
            {"type":"text","text":"Checking."},
            {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}
        ],"stop_reason":"tool_use","usage":{"input_tokens":10,"output_tokens":20}}),
    ));
    mock.push(text_resp("It is sunny in Paris."));
    let model = chat_with(&mock, NEW_MODEL, |b| b);

    let mut req1 = GenerationRequest::new(vec![Message::user("Weather in Paris?")]).with_tools(vec![weather_tool()]);
    req1.thinking_budget_tokens = Some(2000);
    req1.max_tokens = Some(8000);
    let r1 = run_gen(&model, req1.clone()).await.unwrap();
    assert_eq!(r1.message.text(), "Checking.");
    // Shape of provider_data: {"anthropic_thinking": [blocks verbatim]}
    assert_eq!(r1.message.provider_data, Some(json!({ THINKING_KEY: [thinking, redacted] })));

    let tool_msg = Message::tool(&ToolResult { tool_call_id: "toolu_1".into(), name: "get_weather".into(), content: "sunny".into(), is_error: false });
    let mut req2 = req1;
    req2.messages = vec![Message::user("Weather in Paris?"), r1.message.clone(), tool_msg];
    let r2 = run_gen(&model, req2).await.unwrap();
    assert_eq!(r2.message.text(), "It is sunny in Paris.");

    let sent = body(&mock);
    assert_eq!(mock.requests().len(), 2);
    assert_eq!(sent["thinking"], json!({"type":"enabled","budget_tokens":2000}));
    assert_eq!(
        sent["messages"],
        json!([
            {"role":"user","content":[{"type":"text","text":"Weather in Paris?"}]},
            {"role":"assistant","content":[
                thinking, redacted,
                {"type":"text","text":"Checking."},
                {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}
            ]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"sunny","is_error":false}]},
        ])
    );
}

#[tokio::test]
async fn thinking_stays_first_when_assistant_turns_merge() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let t = json!({"type":"thinking","thinking":"t","signature":"s"});
    let mut a2 = Message::assistant("second");
    a2.provider_data = Some(json!({ THINKING_KEY: [t] }));
    let req = GenerationRequest::new(vec![Message::user("q"), Message::assistant("first"), a2]);
    run_gen(&chat(&mock), req).await.unwrap();
    assert_eq!(
        body(&mock)["messages"][1]["content"],
        json!([t, {"type":"text","text":"first"},{"type":"text","text":"second"}])
    );
}

// ---------------------------------------------------------------- errors

fn err_body(t: &str, m: &str) -> Value {
    json!({"type":"error","error":{"type":t,"message":m}})
}

#[tokio::test]
async fn http_errors_map_to_typed_errors() {
    let mock = MockTransport::new();
    let model = chat(&mock);
    let req = || GenerationRequest::new(vec![Message::user("x")]);

    mock.push(MockResponse::json(401, err_body("authentication_error", "invalid x-api-key")));
    assert!(matches!(run_gen(&model, req()).await, Err(NexuraError::ProviderAuth { .. })));

    mock.push(MockResponse::json(403, err_body("permission_error", "nope")));
    assert!(matches!(run_gen(&model, req()).await, Err(NexuraError::ProviderAuth { .. })));

    mock.push(MockResponse::json(429, err_body("rate_limit_error", "slow")).with_header("retry-after", "12"));
    match run_gen(&model, req()).await {
        Err(NexuraError::ProviderRateLimited { retry_after, quota_exceeded, .. }) => {
            assert_eq!(retry_after, Some(std::time::Duration::from_secs(12)));
            assert!(!quota_exceeded);
        }
        other => panic!("{other:?}"),
    }

    mock.push(MockResponse::json(529, err_body("overloaded_error", "Overloaded")));
    let e = run_gen(&model, req()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderServer { status: 529, .. }));
    assert!(e.is_retryable());

    mock.push(MockResponse::json(500, err_body("api_error", "oops")));
    assert!(matches!(run_gen(&model, req()).await, Err(NexuraError::ProviderServer { status: 500, .. })));

    mock.push(MockResponse::json(400, err_body("invalid_request_error", "prompt is too long: 300000 tokens > 200000 maximum")));
    assert!(matches!(run_gen(&model, req()).await, Err(NexuraError::ProviderContextLength { .. })));

    mock.push(MockResponse::json(400, err_body("invalid_request_error", "messages: roles must alternate")));
    match run_gen(&model, req()).await {
        Err(NexuraError::ProviderClient { status: 400, code, .. }) => assert_eq!(code.as_deref(), Some("invalid_request_error")),
        other => panic!("{other:?}"),
    }

    mock.push(MockResponse::text(404, "plain text"));
    assert!(matches!(run_gen(&model, req()).await, Err(NexuraError::ProviderClient { status: 404, .. })));
}

#[tokio::test]
async fn error_messages_never_contain_keys() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(401, err_body("authentication_error", "bad key test-key-123 / sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123")));
    let e = run_gen(&chat(&mock), GenerationRequest::new(vec![Message::user("x")])).await.unwrap_err();
    let s = format!("{e} {e:?}");
    assert!(!s.contains("test-key-123"), "{s}");
    assert!(!s.contains("abcdefghijklmnop"), "{s}");
}

#[tokio::test]
async fn invalid_json_success_body_is_a_response_error() {
    let mock = MockTransport::new();
    mock.push(MockResponse::text(200, "not json"));
    let e = run_gen(&chat(&mock), GenerationRequest::new(vec![Message::user("x")])).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderResponse { .. }));
}

#[tokio::test]
async fn transport_failure_surfaces_as_http_error() {
    let mock = MockTransport::new(); // nothing scripted
    let e = run_gen(&chat(&mock), GenerationRequest::new(vec![Message::user("x")])).await.unwrap_err();
    assert!(matches!(e, NexuraError::Http(_)));
}

#[tokio::test]
async fn cancelled_context_short_circuits() {
    let mock = MockTransport::new();
    let c = ctx();
    c.cancel.cancel();
    let r = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &c).await;
    assert!(matches!(r, Err(NexuraError::Cancelled)));
    assert!(mock.requests().is_empty());
}

// ---------------------------------------------------------------- streaming

fn sse(events: &[Value]) -> MockResponse {
    let owned: Vec<(String, String)> =
        events.iter().map(|e| (e["type"].as_str().unwrap().to_string(), e.to_string())).collect();
    let refs: Vec<(Option<&str>, &str)> = owned.iter().map(|(a, b)| (Some(a.as_str()), b.as_str())).collect();
    MockResponse::sse(&refs)
}

async fn collect(model: &AnthropicChat, req: GenerationRequest) -> nexura_core::Result<Vec<StreamDelta>> {
    let mut s = model.stream(req, &ctx()).await?;
    let mut out = Vec::new();
    while let Some(d) = s.next().await {
        out.push(d?);
    }
    Ok(out)
}

fn interleaved_events() -> Vec<Value> {
    vec![
        json!({"type":"message_start","message":{"id":"msg_s","type":"message","role":"assistant","model":"claude-x","content":[],"usage":{"input_tokens":25,"cache_read_input_tokens":100,"output_tokens":1}}}),
        json!({"type":"ping"}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think."}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"EqQB"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"CkYI=="}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"REDACTED"}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"I'll look "}}),
        json!({"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"that up."}}),
        json!({"type":"content_block_stop","index":2}),
        json!({"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_A","name":"get_weather","input":{}}}),
        json!({"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":""}}),
        json!({"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"city\": "}}),
        json!({"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"\"Paris\"}"}}),
        json!({"type":"content_block_stop","index":3}),
        json!({"type":"content_block_start","index":4,"content_block":{"type":"tool_use","id":"toolu_B","name":"get_weather","input":{}}}),
        json!({"type":"content_block_delta","index":4,"delta":{"type":"input_json_delta","partial_json":"{\"city\":\"Rome\"}"}}),
        json!({"type":"content_block_stop","index":4}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":42}}),
        json!({"type":"message_stop"}),
    ]
}

#[tokio::test]
async fn streaming_interleaved_thinking_text_and_tool_use() {
    let mock = MockTransport::new();
    mock.push(sse(&interleaved_events()));
    let model = chat_with(&mock, NEW_MODEL, |b| b);
    let mut req = GenerationRequest::new(vec![Message::user("weather?")]).with_tools(vec![weather_tool()]);
    req.thinking_budget_tokens = Some(2048);
    req.max_tokens = Some(4096);
    let deltas = collect(&model, req).await.unwrap();

    let sent = mock.last_request().unwrap();
    assert_eq!(sent.header_value("accept"), Some("text/event-stream"));
    assert_eq!(sent.json_body().unwrap()["stream"], true);

    let thinking_text: String =
        deltas.iter().filter_map(|d| if let StreamDelta::ThinkingDelta { text, .. } = d { Some(text.as_str()) } else { None }).collect();
    assert_eq!(thinking_text, "Let me think.");
    let sigs: Vec<&str> =
        deltas.iter().filter_map(|d| if let StreamDelta::ThinkingDelta { signature: Some(s), .. } = d { Some(s.as_str()) } else { None }).collect();
    assert_eq!(sigs, vec!["EqQB", "CkYI=="]);
    let text: String = deltas.iter().filter_map(|d| if let StreamDelta::TextDelta { text } = d { Some(text.as_str()) } else { None }).collect();
    assert_eq!(text, "I'll look that up.");

    // Tool starts carry id+name with a dense index; fragments carry only index + arguments.
    let tool_starts: Vec<(usize, &str, &str)> = deltas
        .iter()
        .filter_map(|d| match d {
            StreamDelta::ToolCallDelta { index, id: Some(id), name: Some(name), .. } => Some((*index, id.as_str(), name.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(tool_starts, vec![(0, "toolu_A", "get_weather"), (1, "toolu_B", "get_weather")]);

    // Ordering: thinking, then text, then tool calls; Finish is last, after Usage.
    let pos = |pred: &dyn Fn(&StreamDelta) -> bool| deltas.iter().position(pred).unwrap();
    assert!(pos(&|d| matches!(d, StreamDelta::ThinkingDelta { .. })) < pos(&|d| matches!(d, StreamDelta::TextDelta { .. })));
    assert!(pos(&|d| matches!(d, StreamDelta::TextDelta { .. })) < pos(&|d| matches!(d, StreamDelta::ToolCallDelta { .. })));
    assert!(matches!(deltas.last(), Some(StreamDelta::Finish { reason: Some(r), response_id: Some(id), response_model: Some(m) }) if r == "tool_calls" && id == "msg_s" && m == "claude-x"));
    let usage = deltas.iter().rev().find_map(|d| if let StreamDelta::Usage { usage } = d { Some(usage) } else { None }).unwrap();
    assert_eq!(usage.prompt_tokens, Some(125));
    assert_eq!(usage.completion_tokens, Some(42));
    assert_eq!(usage.cache_read_input_tokens, Some(100));

    // The last ProviderData holds every completed thinking block, in order.
    let pd = deltas.iter().rev().find_map(|d| if let StreamDelta::ProviderData { key, value } = d { Some((key.as_str(), value)) } else { None }).unwrap();
    assert_eq!(pd.0, THINKING_KEY);
    assert_eq!(
        pd.1,
        &json!([
            {"type":"thinking","thinking":"Let me think.","signature":"EqQBCkYI=="},
            {"type":"redacted_thinking","data":"REDACTED"}
        ])
    );
}

#[tokio::test]
async fn streamed_message_feeds_back_into_next_request() {
    let mock = MockTransport::new();
    mock.push(sse(&interleaved_events()));
    mock.push(text_resp("Paris is sunny; Rome is warm."));
    let model = chat_with(&mock, NEW_MODEL, |b| b);
    let mut req = GenerationRequest::new(vec![Message::user("weather?")]).with_tools(vec![weather_tool()]);
    req.thinking_budget_tokens = Some(2048);
    req.max_tokens = Some(4096);

    let stream = model.stream(req.clone(), &ctx()).await.unwrap();
    let resp = collect_stream(stream).await.unwrap();
    assert_eq!(resp.message.text(), "I'll look that up.");
    assert_eq!(resp.message.tool_calls.len(), 2);
    assert_eq!(resp.message.tool_calls[0].arguments, json!({"city":"Paris"}));
    assert_eq!(resp.message.tool_calls[1].arguments, json!({"city":"Rome"}));
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    let thinking = resp.message.provider_data.as_ref().unwrap()[THINKING_KEY].clone();
    assert_eq!(thinking.as_array().unwrap().len(), 2);

    let results = ["sunny", "warm"].iter().zip(&resp.message.tool_calls).map(|(c, tc)| {
        Message::tool(&ToolResult { tool_call_id: tc.id.clone(), name: tc.name.clone(), content: (*c).into(), is_error: false })
    });
    let mut msgs = vec![Message::user("weather?"), resp.message.clone()];
    msgs.extend(results);
    req.messages = msgs;
    run_gen(&model, req).await.unwrap();

    let sent = body(&mock);
    let asst = &sent["messages"][1]["content"];
    assert_eq!(asst[0]["type"], "thinking");
    assert_eq!(asst[0]["signature"], "EqQBCkYI==");
    assert_eq!(asst[1]["type"], "redacted_thinking");
    assert_eq!(asst[2], json!({"type":"text","text":"I'll look that up."}));
    assert_eq!(asst[3]["id"], "toolu_A");
    assert_eq!(asst[4]["id"], "toolu_B");
    assert_eq!(sent["messages"][2]["content"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn streaming_plain_text_with_usage_and_stop_reason() {
    let mock = MockTransport::new();
    mock.push(sse(&[
        json!({"type":"message_start","message":{"id":"m1","model":"x","usage":{"input_tokens":4,"output_tokens":1}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}),
        json!({"type":"ping"}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":9}}),
        json!({"type":"message_stop"}),
    ]));
    let r = collect_stream(chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(r.message.text(), "Hello");
    assert_eq!(r.finish_reason.as_deref(), Some("length"));
    let u = r.usage.unwrap();
    assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (Some(4), Some(9), Some(13)));
    assert!(r.message.provider_data.is_none());
}

#[tokio::test]
async fn streaming_mid_stream_error_event() {
    let mock = MockTransport::new();
    mock.push(sse(&[
        json!({"type":"message_start","message":{"id":"m1"}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"part"}}),
        json!({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}),
    ]));
    let mut s = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert!(matches!(s.next().await, Some(Ok(StreamDelta::TextDelta { .. }))));
    match s.next().await {
        Some(Err(NexuraError::ProviderServer { status: 529, .. })) => {}
        other => panic!("{other:?}"),
    }
    assert!(s.next().await.is_none(), "stream ends after an error");
}

#[tokio::test]
async fn streaming_truncated_stream_is_an_error() {
    let mock = MockTransport::new();
    mock.push(sse(&[
        json!({"type":"message_start","message":{"id":"m1"}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"cut"}}),
    ]));
    let r = collect(&chat(&mock), GenerationRequest::new(vec![Message::user("x")])).await;
    assert!(matches!(r, Err(NexuraError::ProviderResponse { .. })));
}

#[tokio::test]
async fn streaming_http_errors_are_mapped_before_the_stream_starts() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(429, err_body("rate_limit_error", "slow")).with_header("retry-after", "3"));
    let r = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await;
    assert!(matches!(r, Err(NexuraError::ProviderRateLimited { retry_after: Some(_), .. })));
    mock.push(MockResponse::json(401, err_body("authentication_error", "bad")));
    let r = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await;
    assert!(matches!(r, Err(NexuraError::ProviderAuth { .. })));
}

#[tokio::test]
async fn streaming_cancellation() {
    let mock = MockTransport::new();
    mock.push(sse(&interleaved_events()));
    let c = ctx();
    let mut s = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &c).await.unwrap();
    c.cancel.cancel();
    match s.next().await {
        Some(Err(NexuraError::StreamCancelled(_))) => {}
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn streaming_forced_tool_structured_output_is_sent_whole() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"m","model":"x","content":[{"type":"tool_use","id":"t","name":"Person","input":{"name":"Ada","age":36}}],
               "stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":2}}),
    ));
    let req = GenerationRequest::new(vec![Message::user("who?")]).with_schema("Person", person_schema());
    let deltas = collect(&chat(&mock), req).await.unwrap();
    assert_eq!(mock.requests().len(), 1);
    assert!(mock.last_request().unwrap().json_body().unwrap().get("stream").is_none());
    assert!(matches!(&deltas[0], StreamDelta::TextDelta { text } if serde_json::from_str::<Value>(text).unwrap() == json!({"name":"Ada","age":36})));
    assert!(matches!(deltas.last(), Some(StreamDelta::Finish { reason: Some(r), .. }) if r == "stop"));
}

#[tokio::test]
async fn streaming_native_wrapped_schema_holds_and_unwraps_text() {
    let mock = MockTransport::new();
    mock.push(sse(&[
        json!({"type":"message_start","message":{"id":"m"}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"{\"value\":"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"[1,2]}"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}),
        json!({"type":"message_stop"}),
    ]));
    let model = chat_with(&mock, NEW_MODEL, |b| b);
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.schema = Some(json!({"type":"array","items":{"type":"integer"}}));
    let deltas = collect(&model, req).await.unwrap();
    let texts: Vec<&str> = deltas.iter().filter_map(|d| if let StreamDelta::TextDelta { text } = d { Some(text.as_str()) } else { None }).collect();
    assert_eq!(texts, vec!["[1,2]"]);
    assert!(matches!(deltas.last(), Some(StreamDelta::Finish { .. })));
}

#[tokio::test]
async fn streaming_tool_call_without_arguments_assembles_to_empty_object() {
    let mock = MockTransport::new();
    mock.push(sse(&[
        json!({"type":"message_start","message":{"id":"m"}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_z","name":"ping_tool","input":{}}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":3}}),
        json!({"type":"message_stop"}),
    ]));
    let r = collect_stream(chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(r.message.tool_calls.len(), 1);
    assert_eq!(r.message.tool_calls[0].arguments, json!({}));
}
