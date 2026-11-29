use futures::StreamExt;
use nexura_core::http::{MockResponse, MockTransport};
use nexura_core::{
    collect_stream, Attachment, ChatModel, ExecutionContext, GenerationRequest, Message, NexuraError, StreamDelta, ToolChoice, ToolResult,
    ToolSpec,
};
use serde_json::{json, Value};

use super::*;
use crate::testutil::{header, last_json};

fn model(cfg: OpenAIConfig) -> (OpenAIResponses, MockTransport) {
    let t = MockTransport::new();
    (OpenAIResponses::new(cfg, "gpt-test").with_transport(t.clone().arc()), t)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::new()
}

fn tool() -> ToolSpec {
    ToolSpec::new("get_weather", "Weather", json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}))
}

fn text_reply() -> MockResponse {
    MockResponse::json(200, json!({"id":"resp_1","model":"gpt-test-1","status":"completed","output":[
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}]}))
}

fn tool_reply() -> Value {
    json!({"id":"resp_2","model":"gpt-test-1","status":"completed","output":[
        {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"ENC","status":"completed"},
        {"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"{\"city\": \"Rome\"}","status":"completed"}],
      "usage":{"input_tokens":10,"output_tokens":6,"total_tokens":16,
               "input_tokens_details":{"cached_tokens":4},"output_tokens_details":{"reasoning_tokens":2}}})
}

#[tokio::test]
async fn request_shape() {
    let (m, t) = model(OpenAIConfig::openai("sk-k"));
    t.push(text_reply());
    let mut req = GenerationRequest::new(vec![
        Message::system("sys one"),
        Message::system("sys two"),
        Message::user("hi").with_attachment(Attachment::base64("image/png", "AAAA")).with_attachment(Attachment::url("application/pdf", "https://x/a.pdf")),
        Message::assistant("earlier"),
        Message::assistant_tool_calls(None, vec![nexura_core::ToolCall::new("c9", "get_weather", json!({"city":"Oslo"}))]),
        Message::tool(&ToolResult { tool_call_id: "c9".into(), name: "get_weather".into(), content: "rain".into(), is_error: false }),
    ])
    .with_tools(vec![tool()]);
    req.tool_choice = Some(ToolChoice::Tool("get_weather".into()));
    req.parallel_tool_calls = Some(true);
    req.max_tokens = Some(77);
    req.temperature = Some(0.5);
    req.top_p = Some(0.8);
    req.reasoning_effort = Some("high".into());
    req.user = Some("u1".into());
    req.schema = Some(json!({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}));
    req.schema_name = Some("ans".into());
    req.extra = Some(serde_json::from_value(json!({"metadata": {"k": "v"}})).unwrap());
    let r = m.generate(req, &ctx()).await.unwrap();
    assert_eq!(r.message.text(), "hello");

    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://api.openai.com/v1/responses");
    assert_eq!(header(&rq, "authorization"), Some("Bearer sk-k"));
    let b = rq.json_body().unwrap();
    assert_eq!(b["model"], "gpt-test");
    assert_eq!(b["store"], false);
    assert_eq!(b["instructions"], "sys one\n\nsys two");
    assert!(b.get("stream").is_none());
    let input = b["input"].as_array().unwrap();
    assert_eq!(input[0], json!({"type":"message","role":"user","content":[
        {"type":"input_text","text":"hi"},
        {"type":"input_image","image_url":"data:image/png;base64,AAAA"},
        {"type":"input_file","file_url":"https://x/a.pdf"}]}));
    assert_eq!(input[1], json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":"earlier"}]}));
    assert_eq!(input[2], json!({"type":"function_call","call_id":"c9","name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}));
    assert_eq!(input[3], json!({"type":"function_call_output","call_id":"c9","output":"rain"}));
    assert_eq!(b["tools"][0], json!({"type":"function","name":"get_weather","description":"Weather","parameters":tool().parameters,"strict":false}));
    assert_eq!(b["tool_choice"], json!({"type":"function","name":"get_weather"}));
    assert_eq!(b["parallel_tool_calls"], true);
    assert_eq!(b["max_output_tokens"], 77);
    assert_eq!(b["temperature"], 0.5);
    assert_eq!(b["top_p"].as_f64().unwrap() as f32, 0.8);
    assert_eq!(b["reasoning"], json!({"effort":"high"}));
    assert_eq!(b["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(b["user"], "u1");
    assert_eq!(b["text"]["format"]["type"], "json_schema");
    assert_eq!(b["text"]["format"]["name"], "ans");
    assert_eq!(b["text"]["format"]["strict"], true);
    assert_eq!(b["metadata"], json!({"k":"v"}));
}

#[tokio::test]
async fn store_true_skips_include_and_azure_url() {
    let (m, t) = model(OpenAIConfig::azure_openai("https://r.openai.azure.com", "d", "2025-03-01-preview", "azk"));
    let m = m.with_store(true);
    t.push(text_reply());
    let mut req = GenerationRequest::new(vec![Message::user("x")]);
    req.reasoning_effort = Some("low".into());
    m.generate(req, &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://r.openai.azure.com/openai/responses?api-version=2025-03-01-preview");
    assert_eq!(header(&rq, "api-key"), Some("azk"));
    let b = rq.json_body().unwrap();
    assert_eq!(b["store"], true);
    assert!(b.get("include").is_none());
    assert_eq!(b["model"], "gpt-test");
}

#[tokio::test]
async fn response_parsing_text_usage_ids() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, json!({"id":"r","model":"m1","status":"completed","output":[
        {"type":"message","content":[{"type":"output_text","text":"a"},{"type":"output_text","text":"b"}]}],
        "usage":{"input_tokens":3,"output_tokens":4,"total_tokens":7}})));
    let r = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!(r.message.text(), "ab");
    assert_eq!(r.finish_reason.as_deref(), Some("stop"));
    assert_eq!((r.response_id.as_deref(), r.response_model.as_deref()), (Some("r"), Some("m1")));
    assert_eq!(r.usage.unwrap().total_tokens, Some(7));
    assert!(r.message.provider_data.is_none());
}

#[tokio::test]
async fn function_call_round_trip_with_reasoning_items() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, tool_reply()));
    let mut req = GenerationRequest::new(vec![Message::user("weather in Rome?")]).with_tools(vec![tool()]);
    req.reasoning_effort = Some("medium".into());
    let first = m.generate(req.clone(), &ctx()).await.unwrap();
    assert_eq!(first.finish_reason.as_deref(), Some("tool_calls"));
    let call = &first.message.tool_calls[0];
    assert_eq!((call.id.as_str(), call.name.as_str()), ("call_1", "get_weather"));
    assert_eq!(call.arguments, json!({"city":"Rome"}));
    assert_eq!(call.raw_arguments.as_deref(), Some("{\"city\": \"Rome\"}"));
    let u = first.usage.clone().unwrap();
    assert_eq!((u.cached_prompt_tokens, u.reasoning_tokens), (Some(4), Some(2)));
    let stored = &first.message.provider_data.as_ref().unwrap()[OPENAI_OUTPUT_ITEMS_KEY];
    assert_eq!(stored.as_array().unwrap().len(), 2);

    // Second turn: the assistant message (with provider_data) + tool result go back.
    t.push(text_reply());
    let mut history = req.messages.clone();
    history.push(first.message.clone());
    history.push(Message::tool(&ToolResult { tool_call_id: "call_1".into(), name: "get_weather".into(), content: "sunny".into(), is_error: false }));
    let mut req2 = req.clone();
    req2.messages = history;
    let second = m.generate(req2, &ctx()).await.unwrap();
    assert_eq!(second.message.text(), "hello");

    let input = last_json(&t)["input"].clone();
    let input = input.as_array().unwrap();
    assert_eq!(input.len(), 4, "{input:?}");
    assert_eq!(input[0]["role"], "user");
    // reasoning item first, sent back unchanged except for the output-only status field
    assert_eq!(input[1], json!({"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"ENC"}));
    assert_eq!(input[2]["type"], "function_call");
    assert_eq!(input[2]["call_id"], "call_1");
    assert_eq!(input[2]["arguments"], "{\"city\": \"Rome\"}");
    assert_eq!(input[3], json!({"type":"function_call_output","call_id":"call_1","output":"sunny"}));
}

#[tokio::test]
async fn mismatched_stored_items_fall_back_to_plain_function_calls() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(text_reply());
    let mut assistant = Message::assistant_tool_calls(Some("calling".into()), vec![nexura_core::ToolCall::new("other", "f", json!({"a":1}))]);
    assistant.provider_data = Some(json!({OPENAI_OUTPUT_ITEMS_KEY: [{"type":"function_call","call_id":"stale","name":"f","arguments":"{}"}]}));
    m.generate(GenerationRequest::new(vec![Message::user("x"), assistant]), &ctx()).await.unwrap();
    let input = last_json(&t)["input"].clone();
    assert_eq!(input[1]["content"][0]["text"], "calling");
    assert_eq!(input[2], json!({"type":"function_call","call_id":"other","name":"f","arguments":"{\"a\":1}"}));
}

#[tokio::test]
async fn refusal_incomplete_and_failed() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, json!({"status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"no"}]}]})));
    let r = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!((r.message.text(), r.finish_reason.as_deref()), ("Model Refusal: no", Some("refusal")));

    t.push(MockResponse::json(200, json!({"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","content":[{"type":"output_text","text":"cut"}]}]})));
    let r = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!(r.finish_reason.as_deref(), Some("length"));

    t.push(MockResponse::json(200, json!({"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[]})));
    let e = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderContentFilter { .. }));

    t.push(MockResponse::json(200, json!({"status":"failed","error":{"code":"server_error","message":"bad"}})));
    let e = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderServer { .. }), "{e:?}");

    t.push(MockResponse::json(200, json!({"status":"completed","output":[]})));
    assert!(matches!(m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err(), NexuraError::ProviderResponse { .. }));
}

#[tokio::test]
async fn http_error_mapping() {
    for (status, body, code) in [
        (401, json!({"error":{"code":"invalid_api_key","message":"m"}}), "PROVIDER_AUTH_ERROR"),
        (429, json!({"error":{"code":"insufficient_quota","message":"m"}}), "PROVIDER_QUOTA_EXCEEDED"),
        (400, json!({"error":{"code":"context_length_exceeded","message":"m"}}), "PROVIDER_CONTEXT_LENGTH"),
        (502, json!({"error":{"message":"m"}}), "PROVIDER_SERVER_ERROR"),
    ] {
        let (m, t) = model(OpenAIConfig::openai("k"));
        t.push(MockResponse::json(status, body));
        let e = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert_eq!(e.code(), code);
    }
}

fn ev(name: &str, data: Value) -> (String, String) {
    (name.to_string(), data.to_string())
}

fn sse(events: &[(String, String)]) -> MockResponse {
    let refs: Vec<(Option<&str>, &str)> = events.iter().map(|(n, d)| (Some(n.as_str()), d.as_str())).collect();
    MockResponse::sse(&refs)
}

#[tokio::test]
async fn streaming_text_and_usage() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(sse(&[
        ev("response.created", json!({"type":"response.created","response":{"id":"r1"}})),
        ev("response.output_text.delta", json!({"type":"response.output_text.delta","delta":"Hel"})),
        ev("response.reasoning_summary_text.delta", json!({"type":"response.reasoning_summary_text.delta","delta":"thinking"})),
        ev("response.output_text.delta", json!({"type":"response.output_text.delta","delta":"lo"})),
        ev("response.completed", json!({"type":"response.completed","response":{"id":"r1","model":"m","status":"completed","output":[],
            "usage":{"input_tokens":2,"output_tokens":3,"total_tokens":5,"output_tokens_details":{"reasoning_tokens":1}}}})),
    ]));
    let s = m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(header(&rq, "accept"), Some("text/event-stream"));
    assert_eq!(rq.json_body().unwrap()["stream"], true);
    let deltas: Vec<StreamDelta> = s.map(|d| d.unwrap()).collect().await;
    assert!(deltas.iter().any(|d| matches!(d, StreamDelta::ThinkingDelta { text, .. } if text == "thinking")));
    assert!(matches!(deltas.last().unwrap(), StreamDelta::Finish { reason: Some(r), response_id: Some(i), .. } if r == "stop" && i == "r1"));
    let u = deltas.iter().find_map(|d| if let StreamDelta::Usage { usage } = d { Some(usage.clone()) } else { None }).unwrap();
    assert_eq!((u.total_tokens, u.reasoning_tokens), (Some(5), Some(1)));
}

#[tokio::test]
async fn streaming_function_calls_with_reasoning_round_trip() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    let out_items = json!([
        {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"E"},
        {"type":"function_call","id":"fc_a","call_id":"call_a","name":"get_weather","arguments":"{\"city\":\"Paris\"}"},
        {"type":"function_call","id":"fc_b","call_id":"call_b","name":"get_time","arguments":"{}"}]);
    t.push(sse(&[
        ev("response.output_item.added", json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1"}})),
        ev("response.output_item.added", json!({"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"get_weather","arguments":""}})),
        ev("response.output_item.added", json!({"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","id":"fc_b","call_id":"call_b","name":"get_time","arguments":""}})),
        ev("response.function_call_arguments.delta", json!({"type":"response.function_call_arguments.delta","output_index":1,"item_id":"fc_a","delta":"{\"city\":"})),
        ev("response.function_call_arguments.delta", json!({"type":"response.function_call_arguments.delta","output_index":2,"item_id":"fc_b","delta":"{}"})),
        ev("response.function_call_arguments.delta", json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","delta":"\"Paris\"}"})),
        ev("response.output_item.done", json!({"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","call_id":"call_a","name":"get_weather","arguments":"{\"city\":\"Paris\"}"}})),
        ev("response.completed", json!({"type":"response.completed","response":{"id":"r2","model":"m","status":"completed","output":out_items,
            "usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}})),
    ]));
    let req = GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![tool()]);
    let resp = collect_stream(m.stream(req.clone(), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(resp.message.tool_calls.len(), 2);
    assert_eq!(resp.message.tool_calls[0].arguments, json!({"city":"Paris"}));
    assert_eq!(resp.message.tool_calls[1].name, "get_time");
    assert_eq!(resp.message.provider_data.as_ref().unwrap()[OPENAI_OUTPUT_ITEMS_KEY].as_array().unwrap().len(), 3);

    // Streamed message round-trips the reasoning item too.
    t.push(text_reply());
    let mut messages = req.messages.clone();
    messages.push(resp.message.clone());
    for id in ["call_a", "call_b"] {
        messages.push(Message::tool(&ToolResult { tool_call_id: id.into(), name: "n".into(), content: "ok".into(), is_error: false }));
    }
    m.generate(GenerationRequest { messages, ..req }, &ctx()).await.unwrap();
    let input = last_json(&t)["input"].clone();
    let types: Vec<&str> = input.as_array().unwrap().iter().map(|i| i["type"].as_str().unwrap()).collect();
    assert_eq!(types, ["message", "reasoning", "function_call", "function_call", "function_call_output", "function_call_output"]);
}

#[tokio::test]
async fn streaming_arguments_only_on_done_item() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(sse(&[
        ev("response.output_item.added", json!({"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc","call_id":"c1","name":"get_weather"}})),
        ev("response.output_item.done", json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"c1","name":"get_weather","arguments":"{\"city\":\"X\"}"}})),
        ev("response.completed", json!({"type":"response.completed","response":{"status":"completed","output":[{"type":"function_call","call_id":"c1","name":"get_weather","arguments":"{\"city\":\"X\"}"}]}})),
    ]));
    let resp = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.message.tool_calls[0].arguments, json!({"city":"X"}));
}

#[tokio::test]
async fn streaming_refusal_incomplete_error_failed_and_truncation() {
    let (m, t) = model(OpenAIConfig::openai("sk-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"));

    t.push(sse(&[
        ev("response.refusal.delta", json!({"type":"response.refusal.delta","delta":"no "})),
        ev("response.refusal.delta", json!({"type":"response.refusal.delta","delta":"way"})),
        ev("response.completed", json!({"type":"response.completed","response":{"status":"completed","output":[]}})),
    ]));
    let r = collect_stream(run(&m).await).await.unwrap();
    assert_eq!((r.message.text(), r.finish_reason.as_deref()), ("Model Refusal: no way", Some("refusal")));

    t.push(sse(&[
        ev("response.output_text.delta", json!({"type":"response.output_text.delta","delta":"par"})),
        ev("response.incomplete", json!({"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[]}})),
    ]));
    let r = collect_stream(run(&m).await).await.unwrap();
    assert_eq!((r.message.text(), r.finish_reason.as_deref()), ("par", Some("length")));

    t.push(sse(&[ev("error", json!({"type":"error","code":"insufficient_quota","message":"out of sk-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}))]));
    let e = collect_stream(run(&m).await).await.unwrap_err();
    assert_eq!(e.code(), "PROVIDER_QUOTA_EXCEEDED");
    assert!(!e.to_string().contains("aaaaaaaa"));

    t.push(sse(&[ev("response.failed", json!({"type":"response.failed","response":{"error":{"code":"context_length_exceeded","message":"m"}}}))]));
    let e = collect_stream(run(&m).await).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderContextLength { .. }));

    t.push(sse(&[ev("response.output_text.delta", json!({"type":"response.output_text.delta","delta":"x"}))]));
    let e = collect_stream(run(&m).await).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderResponse { .. }));
}

#[tokio::test]
async fn event_name_is_used_when_type_missing_and_unknown_events_ignored() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(MockResponse::sse(&[
        (Some("response.in_progress"), r#"{"foo":1}"#),
        (Some("response.output_text.delta"), r#"{"delta":"hi"}"#),
        (Some("response.completed"), r#"{"response":{"status":"completed","output":[]}}"#),
    ]));
    let r = collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(r.message.text(), "hi");
}

#[tokio::test]
async fn validation_and_attachments() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    let mut bad = Message::tool(&ToolResult { tool_call_id: "x".into(), name: "n".into(), content: "c".into(), is_error: false });
    bad.tool_call_id = None;
    assert!(matches!(m.generate(GenerationRequest::new(vec![bad]), &ctx()).await.unwrap_err(), NexuraError::Validation(_)));
    let audio = Message::user("x").with_attachment(Attachment::base64("audio/wav", "AA=="));
    assert!(matches!(m.generate(GenerationRequest::new(vec![audio]), &ctx()).await.unwrap_err(), NexuraError::Capability { .. }));
    assert!(t.requests().is_empty());

    let pm = OpenAIResponses::new(OpenAIConfig::sarvam("k"), "m").with_transport(t.clone().arc());
    let e = pm.generate(GenerationRequest::new(vec![Message::user("x")]).with_tools(vec![tool()]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::Capability { .. }));
}

#[tokio::test]
async fn file_id_attachments() {
    let (m, t) = model(OpenAIConfig::openai("k"));
    t.push(text_reply());
    let a = |mime: &str| Attachment { mime_type: mime.into(), source: nexura_core::AttachmentSource::FileId { file_id: "file-1".into() }, name: None };
    m.generate(GenerationRequest::new(vec![Message::user("").with_attachment(a("image/png")).with_attachment(a("application/pdf"))]), &ctx()).await.unwrap();
    let c = &last_json(&t)["input"][0]["content"];
    assert_eq!(c[0], json!({"type":"input_image","file_id":"file-1"}));
    assert_eq!(c[1], json!({"type":"input_file","file_id":"file-1"}));
}

async fn run(m: &OpenAIResponses) -> nexura_core::BoxDeltaStream {
    m.stream(GenerationRequest::new(vec![Message::user("x")]), &ExecutionContext::new()).await.unwrap()
}
