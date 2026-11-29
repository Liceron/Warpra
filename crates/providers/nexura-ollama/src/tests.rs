//! End-to-end tests over `MockTransport`.

use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::NexuraError;
use nexura_core::http::{MockResponse, MockTransport};
use nexura_core::message::{Attachment, Message, ToolCall, ToolResult};
use nexura_core::model::{collect_stream, ChatModel, EmbedPurpose, EmbeddingModel, GenerationRequest, StreamDelta, ToolChoice};
use nexura_core::tool::ToolSpec;
use serde_json::{json, Value};

use crate::{OllamaChat, OllamaConfig, OllamaEmbeddings};

fn cfg_with(mock: &MockTransport, f: impl FnOnce(crate::OllamaConfigBuilder) -> crate::OllamaConfigBuilder) -> OllamaConfig {
    f(OllamaConfig::builder("llama3.2").no_env().transport(mock.clone().arc())).build().unwrap()
}

fn chat(mock: &MockTransport) -> OllamaChat {
    OllamaChat::new(cfg_with(mock, |b| b))
}

fn ctx() -> ExecutionContext {
    ExecutionContext::new()
}

fn body(mock: &MockTransport) -> Value {
    mock.last_request().unwrap().json_body().unwrap()
}

fn tool() -> ToolSpec {
    ToolSpec::new("get_weather", "Weather", json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}))
}

#[tokio::test]
async fn basic_request_and_response() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"model":"llama3.2","created_at":"t","message":{"role":"assistant","content":"hello"},"done_reason":"stop","done":true,
               "prompt_eval_count":11,"eval_count":4}),
    ));
    let m = chat(&mock);
    assert_eq!(m.model_id(), "ollama:llama3.2");
    let r = m.generate(GenerationRequest::new(vec![Message::system("s"), Message::user("hi")]), &ctx()).await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!(req.url, "http://localhost:11434/api/chat");
    assert!(req.header_value("authorization").is_none());
    assert_eq!(
        req.json_body().unwrap(),
        json!({"model":"llama3.2","messages":[{"role":"system","content":"s"},{"role":"user","content":"hi"}],"stream":false})
    );
    assert_eq!(r.message.text(), "hello");
    assert_eq!(r.finish_reason.as_deref(), Some("stop"));
    assert_eq!(r.response_model.as_deref(), Some("llama3.2"));
    let u = r.usage.unwrap();
    assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (Some(11), Some(4), Some(15)));
}

#[tokio::test]
async fn options_think_format_keep_alive_and_bearer() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"message":{"role":"assistant","content":"{}"},"done":true})));
    let m = OllamaChat::new(cfg_with(&mock, |b| b.base_url("https://ollama.com/").api_key("tok-1").keep_alive("10m").option("num_ctx", 8192).option("temperature", 0.9)));
    let schema = json!({"type":"object","properties":{"a":{"type":"integer"}}});
    let mut req = GenerationRequest::new(vec![Message::user("q")]).with_schema("S", schema.clone());
    req.temperature = Some(0.2);
    req.top_p = Some(0.8);
    req.top_k = Some(30);
    req.seed = Some(5);
    req.max_tokens = Some(64);
    req.stop_sequences = vec!["STOP".into()];
    req.presence_penalty = Some(0.5);
    req.frequency_penalty = Some(0.25);
    req.thinking_budget_tokens = Some(1000);
    req.extra = Some(serde_json::from_value(json!({"raw": true})).unwrap());
    m.generate(req, &ctx()).await.unwrap();
    let r = mock.last_request().unwrap();
    assert_eq!(r.url, "https://ollama.com/api/chat");
    assert_eq!(r.header_value("authorization"), Some("Bearer tok-1"));
    let b = r.json_body().unwrap();
    assert_eq!(b["format"], schema);
    assert_eq!(b["keep_alive"], "10m");
    assert_eq!(b["think"], true);
    assert_eq!(b["raw"], true);
    assert_eq!(
        b["options"],
        json!({"num_ctx":8192,"temperature":json!(0.2f32),"top_p":json!(0.8f32),"top_k":30,"seed":5,"num_predict":64,"stop":["STOP"],
               "presence_penalty":json!(0.5f32),"frequency_penalty":json!(0.25f32)})
    );
}

#[tokio::test]
async fn keep_alive_number_and_effort_levels() {
    let mock = MockTransport::new();
    for _ in 0..3 {
        mock.push(MockResponse::json(200, json!({"message":{"role":"assistant","content":"x"},"done":true})));
    }
    let m = OllamaChat::new(cfg_with(&mock, |b| b.keep_alive_secs(-1)));
    for (effort, expect) in [("high", json!("high")), ("minimal", json!("low")), ("none", json!(false))] {
        let mut req = GenerationRequest::new(vec![Message::user("q")]);
        req.reasoning_effort = Some(effort.into());
        m.generate(req, &ctx()).await.unwrap();
        let b = body(&mock);
        assert_eq!(b["think"], expect);
        assert_eq!(b["keep_alive"], -1);
        assert!(b.get("options").is_none());
    }
}

#[tokio::test]
async fn images_and_attachment_errors() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"message":{"role":"assistant","content":"a cat"},"done":true})));
    let msg = Message::user("what").with_attachment(Attachment::base64("image/png", "QUJD"));
    chat(&mock).generate(GenerationRequest::new(vec![msg]), &ctx()).await.unwrap();
    assert_eq!(body(&mock)["messages"][0], json!({"role":"user","content":"what","images":["QUJD"]}));
    let url = Message::user("x").with_attachment(Attachment::url("image/png", "https://x/y.png"));
    assert!(chat(&mock).generate(GenerationRequest::new(vec![url]), &ctx()).await.is_err());
    let pdf = Message::user("x").with_attachment(Attachment::base64("application/pdf", "QQ=="));
    assert!(chat(&mock).generate(GenerationRequest::new(vec![pdf]), &ctx()).await.is_err());
}

#[tokio::test]
async fn tool_call_loop_synthesizes_ids_and_sends_tool_name() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"model":"llama3.2","message":{"role":"assistant","content":"","tool_calls":[
            {"function":{"name":"get_weather","arguments":{"city":"Tokyo"}}},
            {"function":{"name":"get_weather","arguments":{"city":"Rome"}}}]},"done_reason":"stop","done":true,"prompt_eval_count":3,"eval_count":2}),
    ));
    mock.push(MockResponse::json(200, json!({"message":{"role":"assistant","content":"done"},"done":true})));
    let m = chat(&mock);
    let r1 = m.generate(GenerationRequest::new(vec![Message::user("w?")]).with_tools(vec![tool()]), &ctx()).await.unwrap();
    assert_eq!(body(&mock)["tools"][0], tool().to_openai());
    assert_eq!(r1.finish_reason.as_deref(), Some("tool_calls"));
    assert!(r1.message.content.is_none());
    let calls = &r1.message.tool_calls;
    assert_eq!(calls.len(), 2);
    assert!(calls[0].id.starts_with("call_") && calls[0].id != calls[1].id);
    assert_eq!(calls[0].arguments, json!({"city":"Tokyo"}));
    assert_eq!(calls[0].raw_arguments.as_deref(), Some("{\"city\":\"Tokyo\"}"));

    let res = |c: &ToolCall, s: &str| Message::tool(&ToolResult { tool_call_id: c.id.clone(), name: String::new(), content: s.into(), is_error: false });
    let mut t1 = res(&calls[0], "11C");
    t1.name = None; // force lookup through the tool call id
    let t2 = res(&calls[1], "20C");
    let mut t2 = t2;
    t2.name = None;
    m.generate(GenerationRequest::new(vec![Message::user("w?"), r1.message.clone(), t1, t2]), &ctx()).await.unwrap();
    assert_eq!(
        body(&mock)["messages"],
        json!([
            {"role":"user","content":"w?"},
            {"role":"assistant","content":"","tool_calls":[
                {"function":{"name":"get_weather","arguments":{"city":"Tokyo"}}},
                {"function":{"name":"get_weather","arguments":{"city":"Rome"}}}]},
            {"role":"tool","content":"11C","tool_name":"get_weather"},
            {"role":"tool","content":"20C","tool_name":"get_weather"}
        ])
    );
}

#[tokio::test]
async fn provider_supplied_call_id_is_kept() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"message":{"role":"assistant","content":"","tool_calls":[{"id":"abc","function":{"name":"f","arguments":{}}}]},"done":true}),
    ));
    let r = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert_eq!(r.message.tool_calls[0].id, "abc");
}

#[tokio::test]
async fn tool_choice_handling() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"message":{"role":"assistant","content":"x"},"done":true})));
    let m = chat(&mock);
    let mut req = GenerationRequest::new(vec![Message::user("q")]).with_tools(vec![tool()]);
    req.tool_choice = Some(ToolChoice::None);
    m.generate(req, &ctx()).await.unwrap();
    assert!(body(&mock).get("tools").is_none());
    let mut req = GenerationRequest::new(vec![Message::user("q")]).with_tools(vec![tool()]);
    req.tool_choice = Some(ToolChoice::Required);
    assert!(matches!(m.generate(req, &ctx()).await, Err(NexuraError::Capability { .. })));
}

#[tokio::test]
async fn thinking_field_round_trip() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"message":{"role":"assistant","content":"42","thinking":"compute"},"done":true})));
    mock.push(MockResponse::json(200, json!({"message":{"role":"assistant","content":"ok"},"done":true})));
    let m = chat(&mock);
    let r = m.generate(GenerationRequest::new(vec![Message::user("q")]), &ctx()).await.unwrap();
    m.generate(GenerationRequest::new(vec![Message::user("q"), r.message, Message::user("again")]), &ctx()).await.unwrap();
    assert_eq!(body(&mock)["messages"][1], json!({"role":"assistant","content":"42","thinking":"compute"}));
}

#[tokio::test]
async fn ndjson_streaming_text_and_usage() {
    let mock = MockTransport::new();
    mock.push(MockResponse::ndjson(&[
        json!({"model":"llama3.2","message":{"role":"assistant","content":"Hel"},"done":false}),
        json!({"model":"llama3.2","message":{"role":"assistant","content":"lo"},"done":false}),
        json!({"model":"llama3.2","message":{"role":"assistant","content":""},"done":true,"done_reason":"length","prompt_eval_count":9,"eval_count":2}),
    ]));
    let stream = chat(&mock).stream(GenerationRequest::new(vec![Message::user("hi")]), &ctx()).await.unwrap();
    assert_eq!(body(&mock)["stream"], true);
    let r = collect_stream(stream).await.unwrap();
    assert_eq!(r.message.text(), "Hello");
    assert_eq!(r.finish_reason.as_deref(), Some("length"));
    assert_eq!(r.usage.unwrap().total_tokens, Some(11));
    assert_eq!(r.response_model.as_deref(), Some("llama3.2"));
}

#[tokio::test]
async fn ndjson_streaming_thinking_and_tool_calls() {
    let mock = MockTransport::new();
    mock.push(MockResponse::ndjson(&[
        json!({"message":{"role":"assistant","content":"","thinking":"hm"},"done":false}),
        json!({"message":{"role":"assistant","content":"","thinking":"m"},"done":false}),
        json!({"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Oslo"}}}]},"done":false}),
        json!({"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Rome"}}}]},"done":false}),
        json!({"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":1,"eval_count":1}),
    ]));
    let stream = chat(&mock).stream(GenerationRequest::new(vec![Message::user("w")]).with_tools(vec![tool()]), &ctx()).await.unwrap();
    let deltas: Vec<StreamDelta> = stream.map(|d| d.unwrap()).collect().await;
    assert!(matches!(deltas.last(), Some(StreamDelta::Finish { reason: Some(r), .. }) if r == "tool_calls"));
    let r = collect_stream(Box::pin(futures::stream::iter(deltas.into_iter().map(Ok)))).await.unwrap();
    assert_eq!(r.message.tool_calls.len(), 2);
    assert_eq!(r.message.tool_calls[0].arguments, json!({"city":"Oslo"}));
    assert_eq!(r.message.tool_calls[1].arguments, json!({"city":"Rome"}));
    assert_ne!(r.message.tool_calls[0].id, r.message.tool_calls[1].id);
    assert_eq!(r.message.provider_data.unwrap()[crate::THINKING_KEY], "hmm");
}

#[tokio::test]
async fn stream_errors() {
    let mock = MockTransport::new();
    mock.push(MockResponse::ndjson(&[json!({"message":{"role":"assistant","content":"a"},"done":false})]));
    mock.push(MockResponse::ndjson(&[json!({"error":"something broke"})]));
    let m = chat(&mock);
    let s = m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert!(matches!(collect_stream(s).await, Err(NexuraError::ProviderResponse { .. })));
    let s = m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert!(collect_stream(s).await.is_err());
}

#[tokio::test]
async fn http_errors() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(404, json!({"error":"model 'nope' not found, try pulling it first"})));
    mock.push(MockResponse::json(401, json!({"error":"unauthorized tok-9"})));
    mock.push(MockResponse::json(503, json!({"error":"server busy, please try again"})));
    mock.push(MockResponse::json(400, json!({"error":"input length exceeds the context length"})));
    let m = OllamaChat::new(cfg_with(&mock, |b| b.api_key("tok-9")));
    let req = || GenerationRequest::new(vec![Message::user("x")]);
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderClient { status: 404, .. })));
    let e = m.generate(req(), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderAuth { .. }) && !e.to_string().contains("tok-9"));
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderServer { status: 503, .. })));
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderContextLength { .. })));
}

#[tokio::test]
async fn cancelled_context() {
    let mock = MockTransport::new();
    let c = ctx();
    c.cancel.cancel();
    assert!(matches!(chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &c).await, Err(NexuraError::Cancelled)));
    assert!(mock.requests().is_empty());
}

#[tokio::test]
async fn embeddings_request_and_response() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"model":"nomic-embed-text","embeddings":[[0.5,1.0],[2.0,3.0]],"prompt_eval_count":8})));
    let cfg = OllamaConfig::builder("nomic-embed-text").no_env().keep_alive("1m").transport(mock.clone().arc()).build().unwrap();
    let m = OllamaEmbeddings::new(cfg).with_dimensions(2).with_truncate(false);
    assert_eq!(m.model_id(), "ollama:nomic-embed-text");
    assert_eq!(m.dimensions(), Some(2));
    let r = m.embed(&["a".into(), "b".into()], EmbedPurpose::Query, &ctx()).await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!(req.url, "http://localhost:11434/api/embed");
    assert_eq!(
        req.json_body().unwrap(),
        json!({"model":"nomic-embed-text","input":["a","b"],"truncate":false,"dimensions":2,"keep_alive":"1m"})
    );
    assert_eq!(r.vectors, vec![vec![0.5, 1.0], vec![2.0, 3.0]]);
    assert_eq!(r.usage.unwrap().prompt_tokens, Some(8));
}

#[tokio::test]
async fn embeddings_defaults_mismatch_and_empty() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"embeddings":[[1.0]]})));
    mock.push(MockResponse::json(200, json!({"embeddings":[[1.0]]})));
    let m = OllamaEmbeddings::new(cfg_with(&mock, |b| b));
    let r = m.embed(&["a".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(body(&mock), json!({"model":"llama3.2","input":["a"]}));
    assert!(r.usage.is_none());
    assert!(matches!(m.embed(&["a".into(), "b".into()], EmbedPurpose::Document, &ctx()).await, Err(NexuraError::ProviderResponse { .. })));
    assert!(m.embed(&[], EmbedPurpose::Document, &ctx()).await.unwrap().vectors.is_empty());
    assert_eq!(mock.requests().len(), 2);
}

#[tokio::test]
async fn list_models_get_tags() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"models":[{"name":"llama3.2:latest","model":"llama3.2:latest","modified_at":"2025-05-04T17:37:44-07:00","size":2019393189,
                          "digest":"a80c","details":{"family":"llama","parameter_size":"3.2B"}},{"name":"qwen3:8b"}]}),
    ));
    let models = chat(&mock).list_models().await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!((req.method.as_str(), req.url.as_str()), ("GET", "http://localhost:11434/api/tags"));
    assert!(req.body.is_none());
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].name, "llama3.2:latest");
    assert_eq!(models[0].size, Some(2019393189));
    assert_eq!(models[0].details.as_ref().unwrap()["family"], "llama");
    assert_eq!(models[1].size, None);
}
