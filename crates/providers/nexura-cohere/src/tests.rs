//! End-to-end tests over `MockTransport`.

use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::NexuraError;
use nexura_core::http::{MockResponse, MockTransport};
use nexura_core::message::{Attachment, Message, ToolCall, ToolResult};
use nexura_core::model::{collect_stream, ChatModel, EmbedPurpose, EmbeddingModel, GenerationRequest, StreamDelta, ToolChoice};
use nexura_core::tool::ToolSpec;
use serde_json::{json, Value};

use crate::{CohereChat, CohereConfig, CohereEmbeddings, CohereRerank, Reranker};

fn cfg(mock: &MockTransport, model: &str) -> CohereConfig {
    CohereConfig::builder(model).api_key("test-key-123").transport(mock.clone().arc()).build().unwrap()
}

fn chat(mock: &MockTransport) -> CohereChat {
    CohereChat::new(cfg(mock, "command-a-03-2025"))
}

fn body(mock: &MockTransport) -> Value {
    mock.last_request().unwrap().json_body().unwrap()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::new()
}

fn text_resp(t: &str) -> MockResponse {
    MockResponse::json(
        200,
        json!({"id":"r1","finish_reason":"COMPLETE","message":{"role":"assistant","content":[{"type":"text","text":t}]},
               "usage":{"billed_units":{"input_tokens":5,"output_tokens":7},"tokens":{"input_tokens":71,"output_tokens":9}}}),
    )
}

fn tool() -> ToolSpec {
    ToolSpec::new("get_weather", "Weather", json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}))
}

#[tokio::test]
async fn basic_request_and_response() {
    let mock = MockTransport::new();
    mock.push(text_resp("hello"));
    let m = chat(&mock);
    assert_eq!(m.model_id(), "cohere:command-a-03-2025");
    let r = m.generate(GenerationRequest::new(vec![Message::system("be brief"), Message::user("hi")]), &ctx()).await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!(req.url, "https://api.cohere.com/v2/chat");
    assert_eq!(req.header_value("authorization"), Some("Bearer test-key-123"));
    assert_eq!(req.header_value("content-type"), Some("application/json"));
    assert_eq!(
        req.json_body().unwrap(),
        json!({"model":"command-a-03-2025","stream":false,"messages":[
            {"role":"system","content":"be brief"},{"role":"user","content":"hi"}]})
    );
    assert_eq!(r.message.text(), "hello");
    assert_eq!(r.finish_reason.as_deref(), Some("stop"));
    assert_eq!(r.response_id.as_deref(), Some("r1"));
    let u = r.usage.unwrap();
    assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (Some(71), Some(9), Some(80)));
}

#[tokio::test]
async fn billed_units_used_when_tokens_absent() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"r","finish_reason":"MAX_TOKENS","message":{"role":"assistant","content":[{"type":"text","text":"x"}]},
               "usage":{"billed_units":{"input_tokens":2,"output_tokens":3}}}),
    ));
    let r = chat(&mock).generate(GenerationRequest::new(vec![Message::user("q")]), &ctx()).await.unwrap();
    assert_eq!(r.usage.unwrap().total_tokens, Some(5));
    assert_eq!(r.finish_reason.as_deref(), Some("length"));
}

#[tokio::test]
async fn all_sampling_params_and_extra() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let mut req = GenerationRequest::new(vec![Message::user("q")]);
    req.max_tokens = Some(100);
    req.temperature = Some(0.5);
    req.top_p = Some(0.9);
    req.top_k = Some(40);
    req.seed = Some(7);
    req.stop_sequences = vec!["END".into()];
    req.frequency_penalty = Some(0.1);
    req.presence_penalty = Some(0.2);
    req.thinking_budget_tokens = Some(2000);
    req.extra = Some(serde_json::from_value(json!({"safety_mode":"STRICT"})).unwrap());
    req.extra_headers.insert("x-trace".into(), "t1".into());
    chat(&mock).generate(req, &ctx()).await.unwrap();
    let b = body(&mock);
    assert_eq!(b["max_tokens"], 100);
    assert_eq!(b["temperature"], json!(0.5));
    assert_eq!(b["p"], json!(0.9f32));
    assert_eq!(b["k"], 40);
    assert_eq!(b["seed"], 7);
    assert_eq!(b["stop_sequences"], json!(["END"]));
    assert_eq!(b["frequency_penalty"], json!(0.1f32));
    assert_eq!(b["presence_penalty"], json!(0.2f32));
    assert_eq!(b["thinking"], json!({"type":"enabled","token_budget":2000}));
    assert_eq!(b["safety_mode"], "STRICT");
    assert_eq!(mock.last_request().unwrap().header_value("x-trace"), Some("t1"));
    assert!(b.get("tools").is_none());
}

#[tokio::test]
async fn tools_choice_and_tool_loop_messages() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"r","finish_reason":"TOOL_CALL","message":{"role":"assistant","tool_plan":"I will check.",
            "content":[{"type":"thinking","thinking":"hmm"}],
            "tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
            "usage":{"tokens":{"input_tokens":10,"output_tokens":5}}}),
    ));
    mock.push(text_resp("sunny"));
    let m = chat(&mock);
    let mut req = GenerationRequest::new(vec![Message::user("weather?")]).with_tools(vec![tool()]);
    req.tool_choice = Some(ToolChoice::Required);
    let r1 = m.generate(req, &ctx()).await.unwrap();
    let b = body(&mock);
    assert_eq!(b["tool_choice"], "REQUIRED");
    assert_eq!(b["tools"][0], tool().to_openai());
    assert_eq!(r1.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(r1.message.text(), "I will check.");
    assert_eq!(r1.message.tool_calls, vec![ToolCall { id: "call_1".into(), name: "get_weather".into(), arguments: json!({"city":"Paris"}), raw_arguments: Some("{\"city\":\"Paris\"}".into()) }]);

    let result = ToolResult { tool_call_id: "call_1".into(), name: "get_weather".into(), content: "{\"t\":20}".into(), is_error: false };
    let req2 = GenerationRequest::new(vec![Message::user("weather?"), r1.message.clone(), Message::tool(&result)]).with_tools(vec![tool()]);
    m.generate(req2, &ctx()).await.unwrap();
    let b = body(&mock);
    assert_eq!(
        b["messages"],
        json!([
            {"role":"user","content":"weather?"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"hmm"}],"tool_plan":"I will check.",
             "tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"{\"t\":20}"}]}
        ])
    );
    assert!(b.get("tool_choice").is_none());
}

#[tokio::test]
async fn tool_choice_none_named_and_errors() {
    let mock = MockTransport::new();
    mock.push(text_resp("a"));
    mock.push(text_resp("b"));
    let m = chat(&mock);
    let mut other = tool();
    other.name = "other".into();
    other.strict = Some(true);
    let mut req = GenerationRequest::new(vec![Message::user("q")]).with_tools(vec![tool(), other.clone()]);
    req.tool_choice = Some(ToolChoice::None);
    m.generate(req, &ctx()).await.unwrap();
    assert_eq!(body(&mock)["tool_choice"], "NONE");
    assert_eq!(body(&mock)["strict_tools"], true);

    let mut req = GenerationRequest::new(vec![Message::user("q")]).with_tools(vec![tool(), other]);
    req.tool_choice = Some(ToolChoice::Tool("other".into()));
    m.generate(req, &ctx()).await.unwrap();
    let b = body(&mock);
    assert_eq!(b["tool_choice"], "REQUIRED");
    assert_eq!(b["tools"].as_array().unwrap().len(), 1);
    assert_eq!(b["tools"][0]["function"]["name"], "other");

    let mut req = GenerationRequest::new(vec![Message::user("q")]).with_tools(vec![tool()]);
    req.tool_choice = Some(ToolChoice::Tool("missing".into()));
    assert!(matches!(m.generate(req, &ctx()).await, Err(NexuraError::Validation(_))));
    let mut req = GenerationRequest::new(vec![Message::user("q")]);
    req.tool_choice = Some(ToolChoice::Required);
    assert!(m.generate(req, &ctx()).await.is_err());
    assert_eq!(mock.requests().len(), 2);
}

#[tokio::test]
async fn structured_output_response_format() {
    let mock = MockTransport::new();
    mock.push(text_resp("{\"a\":1}"));
    let schema = json!({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]});
    let req = GenerationRequest::new(vec![Message::user("q")]).with_schema("S", schema.clone());
    chat(&mock).generate(req, &ctx()).await.unwrap();
    assert_eq!(body(&mock)["response_format"], json!({"type":"json_object","json_schema":schema}));
    // Not allowed together with tools.
    let req = GenerationRequest::new(vec![Message::user("q")]).with_schema("S", json!({"type":"object"})).with_tools(vec![tool()]);
    assert!(matches!(chat(&mock).generate(req, &ctx()).await, Err(NexuraError::Validation(_))));
}

#[tokio::test]
async fn image_attachment_blocks() {
    let mock = MockTransport::new();
    mock.push(text_resp("img"));
    let msg = Message::user("what is this").with_attachment(Attachment::base64("image/png", "QUJD")).with_attachment(Attachment::url("image/jpeg", "https://x/y.jpg"));
    chat(&mock).generate(GenerationRequest::new(vec![msg]), &ctx()).await.unwrap();
    assert_eq!(
        body(&mock)["messages"][0]["content"],
        json!([{"type":"text","text":"what is this"},
               {"type":"image_url","image_url":{"url":"data:image/png;base64,QUJD"}},
               {"type":"image_url","image_url":{"url":"https://x/y.jpg"}}])
    );
    let pdf = Message::user("x").with_attachment(Attachment::base64("application/pdf", "QQ=="));
    assert!(chat(&mock).generate(GenerationRequest::new(vec![pdf]), &ctx()).await.is_err());
}

#[tokio::test]
async fn thinking_round_trip() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"r","finish_reason":"COMPLETE","message":{"role":"assistant","content":[
            {"type":"thinking","thinking":"let me think"},{"type":"text","text":"answer"}]}}),
    ));
    mock.push(text_resp("again"));
    let m = chat(&mock);
    let r = m.generate(GenerationRequest::new(vec![Message::user("q")]), &ctx()).await.unwrap();
    assert_eq!(r.message.provider_data.as_ref().unwrap()[crate::THINKING_KEY], "let me think");
    m.generate(GenerationRequest::new(vec![Message::user("q"), r.message, Message::user("more")]), &ctx()).await.unwrap();
    assert_eq!(
        body(&mock)["messages"][1],
        json!({"role":"assistant","content":[{"type":"thinking","thinking":"let me think"},{"type":"text","text":"answer"}]})
    );
}

fn sse(events: &[Value]) -> MockResponse {
    let owned: Vec<(String, String)> = events.iter().map(|e| (e["type"].as_str().unwrap().to_string(), e.to_string())).collect();
    let pairs: Vec<(Option<&str>, &str)> = owned.iter().map(|(a, b)| (Some(a.as_str()), b.as_str())).collect();
    MockResponse::sse(&pairs)
}

#[tokio::test]
async fn streaming_text_assembly() {
    let mock = MockTransport::new();
    mock.push(sse(&[
        json!({"type":"message-start","id":"s1","delta":{"message":{"role":"assistant"}}}),
        json!({"type":"content-start","index":0,"delta":{"message":{"content":{"type":"text","text":""}}}}),
        json!({"type":"content-delta","index":0,"delta":{"message":{"content":{"text":"Hel"}}}}),
        json!({"type":"content-delta","index":0,"delta":{"message":{"content":{"text":"lo"}}}}),
        json!({"type":"content-end","index":0}),
        json!({"type":"message-end","delta":{"finish_reason":"COMPLETE","usage":{"billed_units":{"input_tokens":1,"output_tokens":2},"tokens":{"input_tokens":10,"output_tokens":2}}}}),
    ]));
    let stream = chat(&mock).stream(GenerationRequest::new(vec![Message::user("hi")]), &ctx()).await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!(req.json_body().unwrap()["stream"], true);
    assert_eq!(req.header_value("accept"), Some("text/event-stream"));
    let r = collect_stream(stream).await.unwrap();
    assert_eq!(r.message.text(), "Hello");
    assert_eq!(r.finish_reason.as_deref(), Some("stop"));
    assert_eq!(r.response_id.as_deref(), Some("s1"));
    assert_eq!(r.usage.unwrap().prompt_tokens, Some(10));
}

#[tokio::test]
async fn streaming_tool_calls_plan_and_thinking() {
    let mock = MockTransport::new();
    mock.push(sse(&[
        json!({"type":"message-start","id":"s2","delta":{"message":{"role":"assistant"}}}),
        json!({"type":"content-start","index":0,"delta":{"message":{"content":{"type":"thinking","thinking":""}}}}),
        json!({"type":"content-delta","index":0,"delta":{"message":{"content":{"thinking":"hm"}}}}),
        json!({"type":"content-end","index":0}),
        json!({"type":"tool-plan-delta","delta":{"message":{"tool_plan":"I will "}}}),
        json!({"type":"tool-plan-delta","delta":{"message":{"tool_plan":"look."}}}),
        json!({"type":"tool-call-start","index":0,"delta":{"message":{"tool_calls":{"id":"c0","type":"function","function":{"name":"get_weather","arguments":""}}}}}),
        json!({"type":"tool-call-start","index":1,"delta":{"message":{"tool_calls":{"id":"c1","type":"function","function":{"name":"get_weather","arguments":""}}}}}),
        json!({"type":"tool-call-delta","index":0,"delta":{"message":{"tool_calls":{"function":{"arguments":"{\"city\":"}}}}}),
        json!({"type":"tool-call-delta","index":1,"delta":{"message":{"tool_calls":{"function":{"arguments":"{\"city\":\"Rome\"}"}}}}}),
        json!({"type":"tool-call-delta","index":0,"delta":{"message":{"tool_calls":{"function":{"arguments":"\"Oslo\"}"}}}}}),
        json!({"type":"tool-call-end","index":0}),
        json!({"type":"tool-call-end","index":1}),
        json!({"type":"message-end","delta":{"finish_reason":"TOOL_CALL","usage":{"tokens":{"input_tokens":3,"output_tokens":4}}}}),
    ]));
    let stream = chat(&mock).stream(GenerationRequest::new(vec![Message::user("w")]).with_tools(vec![tool()]), &ctx()).await.unwrap();
    let deltas: Vec<StreamDelta> = stream.map(|d| d.unwrap()).collect().await;
    assert!(deltas.contains(&StreamDelta::ThinkingDelta { text: "hm".into(), signature: None }));
    assert!(deltas.contains(&StreamDelta::ProviderData { key: crate::THINKING_KEY.into(), value: json!("hm") }));
    assert!(matches!(deltas.last(), Some(StreamDelta::Finish { reason: Some(r), .. }) if r == "tool_calls"));
    let stream2 = futures::stream::iter(deltas.into_iter().map(Ok));
    let r = collect_stream(Box::pin(stream2)).await.unwrap();
    assert_eq!(r.message.text(), "I will look.");
    assert_eq!(r.message.tool_calls.len(), 2);
    assert_eq!(r.message.tool_calls[0].id, "c0");
    assert_eq!(r.message.tool_calls[0].arguments, json!({"city":"Oslo"}));
    assert_eq!(r.message.tool_calls[1].arguments, json!({"city":"Rome"}));
    assert_eq!(r.message.provider_data.unwrap()[crate::THINKING_KEY], "hm");
}

#[tokio::test]
async fn stream_without_message_end_is_an_error() {
    let mock = MockTransport::new();
    mock.push(sse(&[json!({"type":"message-start","id":"s","delta":{"message":{"role":"assistant"}}})]));
    let stream = chat(&mock).stream(GenerationRequest::new(vec![Message::user("hi")]), &ctx()).await.unwrap();
    assert!(collect_stream(stream).await.is_err());
}

#[tokio::test]
async fn stream_message_end_error_field() {
    let mock = MockTransport::new();
    mock.push(sse(&[json!({"type":"message-end","delta":{"finish_reason":"ERROR","error":"boom"}})]));
    let stream = chat(&mock).stream(GenerationRequest::new(vec![Message::user("hi")]), &ctx()).await.unwrap();
    assert!(matches!(collect_stream(stream).await, Err(NexuraError::ProviderResponse { .. })));
}

#[tokio::test]
async fn http_errors_are_mapped_and_redacted() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(401, json!({"message":"invalid token test-key-123"})));
    mock.push(MockResponse::json(429, json!({"message":"slow down"})).with_header("retry-after", "4"));
    mock.push(MockResponse::json(400, json!({"message":"too many tokens: size limit exceeded"})));
    mock.push(MockResponse::text(500, "oops"));
    let m = chat(&mock);
    let req = || GenerationRequest::new(vec![Message::user("x")]);
    let e = m.generate(req(), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderAuth { .. }));
    assert!(!e.to_string().contains("test-key-123"));
    let e = m.generate(req(), &ctx()).await.unwrap_err();
    assert_eq!(e.retry_after(), Some(std::time::Duration::from_secs(4)));
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderContextLength { .. })));
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderServer { status: 500, .. })));
}

#[tokio::test]
async fn cancelled_context_short_circuits() {
    let mock = MockTransport::new();
    let c = ctx();
    c.cancel.cancel();
    assert!(matches!(chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &c).await, Err(NexuraError::Cancelled)));
    assert!(mock.requests().is_empty());
}

#[tokio::test]
async fn malformed_tool_arguments_rejected() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"r","finish_reason":"TOOL_CALL","message":{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{bad"}}]}}),
    ));
    let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::MalformedToolCallArguments { .. }));
}

// ---- embeddings ----------------------------------------------------------------------------

fn embed_resp(n: usize, tokens: u64) -> MockResponse {
    let v: Vec<Value> = (0..n).map(|i| json!([i as f32, 0.5])).collect();
    MockResponse::json(200, json!({"id":"e","embeddings":{"float":v},"meta":{"billed_units":{"input_tokens":tokens}}}))
}

#[tokio::test]
async fn embed_request_and_response() {
    let mock = MockTransport::new();
    mock.push(embed_resp(2, 6));
    let m = CohereEmbeddings::new(cfg(&mock, "embed-v4.0")).with_output_dimension(256).with_truncate("END");
    assert_eq!(m.model_id(), "cohere:embed-v4.0");
    assert_eq!(m.dimensions(), Some(256));
    let r = m.embed(&["a".into(), "b".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!(req.url, "https://api.cohere.com/v2/embed");
    assert_eq!(req.header_value("authorization"), Some("Bearer test-key-123"));
    assert_eq!(
        req.json_body().unwrap(),
        json!({"model":"embed-v4.0","texts":["a","b"],"input_type":"search_document","embedding_types":["float"],"truncate":"END","output_dimension":256})
    );
    assert_eq!(r.vectors, vec![vec![0.0, 0.5], vec![1.0, 0.5]]);
    assert_eq!(r.usage.unwrap().prompt_tokens, Some(6));
    assert_eq!(r.model.as_deref(), Some("embed-v4.0"));
}

#[tokio::test]
async fn embed_query_purpose_and_known_dims() {
    let mock = MockTransport::new();
    mock.push(embed_resp(1, 1));
    let m = CohereEmbeddings::new(cfg(&mock, "embed-english-v3.0"));
    assert_eq!(m.dimensions(), Some(1024));
    let v = m.embed_query("q", &ctx()).await.unwrap();
    assert_eq!(v.len(), 2);
    let b = body(&mock);
    assert_eq!(b["input_type"], "search_query");
    assert!(b.get("truncate").is_none() && b.get("output_dimension").is_none());
}

#[tokio::test]
async fn embed_batches_of_96() {
    let mock = MockTransport::new();
    mock.push(embed_resp(96, 10));
    mock.push(embed_resp(96, 10));
    mock.push(embed_resp(8, 3));
    let m = CohereEmbeddings::new(cfg(&mock, "embed-v4.0"));
    let texts: Vec<String> = (0..200).map(|i| format!("t{i}")).collect();
    let r = m.embed(&texts, EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors.len(), 200);
    assert_eq!(r.usage.unwrap().prompt_tokens, Some(23));
    let reqs = mock.requests();
    let sizes: Vec<usize> = reqs.iter().map(|q| q.json_body().unwrap()["texts"].as_array().unwrap().len()).collect();
    assert_eq!(sizes, vec![96, 96, 8]);
    assert_eq!(reqs[2].json_body().unwrap()["texts"][0], "t192");
}

#[tokio::test]
async fn embed_custom_batch_size_and_empty_input() {
    let mock = MockTransport::new();
    mock.push(embed_resp(2, 1));
    mock.push(embed_resp(1, 1));
    let m = CohereEmbeddings::new(cfg(&mock, "embed-v4.0")).with_batch_size(2);
    m.embed(&["a".into(), "b".into(), "c".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(mock.requests().len(), 2);
    let r = m.embed(&[], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert!(r.vectors.is_empty() && r.usage.is_none());
    assert_eq!(mock.requests().len(), 2);
}

#[tokio::test]
async fn embed_count_mismatch_and_errors() {
    let mock = MockTransport::new();
    mock.push(embed_resp(1, 1));
    mock.push(MockResponse::json(429, json!({"message":"rate"})));
    let m = CohereEmbeddings::new(cfg(&mock, "embed-v4.0"));
    assert!(matches!(m.embed(&["a".into(), "b".into()], EmbedPurpose::Document, &ctx()).await, Err(NexuraError::ProviderResponse { .. })));
    assert!(matches!(m.embed(&["a".into()], EmbedPurpose::Document, &ctx()).await, Err(NexuraError::ProviderRateLimited { .. })));
}

// ---- rerank --------------------------------------------------------------------------------

#[tokio::test]
async fn rerank_request_and_results() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"id":"x","results":[{"index":2,"relevance_score":0.9},{"index":0,"relevance_score":0.1}]})));
    let rr = CohereRerank::new(cfg(&mock, "rerank-v3.5")).with_max_tokens_per_doc(512);
    let docs: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let out = rr.rerank("q", &docs, Some(2)).await.unwrap();
    let req = mock.last_request().unwrap();
    assert_eq!(req.url, "https://api.cohere.com/v2/rerank");
    assert_eq!(req.json_body().unwrap(), json!({"model":"rerank-v3.5","query":"q","documents":["a","b","c"],"top_n":2,"max_tokens_per_doc":512}));
    assert_eq!(out, vec![(2, 0.9), (0, 0.1)]);
}

#[tokio::test]
async fn rerank_via_trait_without_top_n_and_empty_docs() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"results":[{"index":0,"relevance_score":0.5}]})));
    let rr: Box<dyn Reranker> = Box::new(CohereRerank::new(cfg(&mock, "rerank-v3.5")));
    let out = rr.rerank("q", &["only".to_string()], None).await.unwrap();
    assert_eq!(out, vec![(0, 0.5)]);
    assert!(mock.last_request().unwrap().json_body().unwrap().get("top_n").is_none());
    assert!(rr.rerank("q", &[], None).await.unwrap().is_empty());
    assert_eq!(mock.requests().len(), 1);
}

#[tokio::test]
async fn rerank_invalid_index_and_error() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"results":[{"index":5,"relevance_score":0.5}]})));
    mock.push(MockResponse::json(403, json!({"message":"forbidden"})));
    let rr = CohereRerank::new(cfg(&mock, "rerank-v3.5"));
    let docs = vec!["a".to_string()];
    assert!(matches!(rr.rerank("q", &docs, None).await, Err(NexuraError::ProviderResponse { .. })));
    assert!(matches!(rr.rerank("q", &docs, None).await, Err(NexuraError::ProviderAuth { .. })));
}

#[tokio::test]
async fn cohere_rerank_implements_core_rerank_model() {
    use nexura_core::rerank::{RerankModel, RerankRequest};
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"x","results":[{"index":0,"relevance_score":0.2},{"index":2,"relevance_score":0.9},{"index":1,"relevance_score":0.5}],
               "meta":{"billed_units":{"search_units":1},"tokens":{"input_tokens":33}}}),
    ));
    let rr = CohereRerank::new(cfg(&mock, "rerank-v3.5"));
    let model: std::sync::Arc<dyn RerankModel> = std::sync::Arc::new(rr);
    assert_eq!(model.model_id(), "cohere:rerank-v3.5");
    let docs: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let mut req = RerankRequest::new("q", docs).with_top_n(2).with_return_documents(true);
    req.max_tokens_per_doc = Some(256);
    let out = model.rerank(req, &ctx()).await.unwrap();
    let r = mock.last_request().unwrap();
    assert_eq!(r.url, "https://api.cohere.com/v2/rerank");
    assert_eq!(r.header_value("authorization"), Some("Bearer test-key-123"));
    assert_eq!(r.json_body().unwrap(), json!({"model":"rerank-v3.5","query":"q","documents":["a","b","c"],"top_n":2,"max_tokens_per_doc":256}));
    assert_eq!(out.results.iter().map(|h| h.index).collect::<Vec<_>>(), vec![2, 1]);
    assert_eq!(out.results[0].document.as_deref(), Some("c"));
    assert_eq!(out.search_units, Some(1));
    assert_eq!(out.usage.unwrap().prompt_tokens, Some(33));
    assert_eq!(out.model.as_deref(), Some("rerank-v3.5"));
}

#[tokio::test]
async fn core_rerank_validation_empty_and_errors() {
    use nexura_core::rerank::{RerankModel, RerankRequest};
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"results":[{"index":0,"relevance_score":0.5}]})));
    mock.push(MockResponse::json(403, json!({"message":"forbidden test-key-123"})));
    let rr = CohereRerank::new(cfg(&mock, "rerank-v3.5"));
    assert!(RerankModel::rerank(&rr, RerankRequest::new(" ", vec!["a".into()]), &ctx()).await.is_err());
    assert!(RerankModel::rerank(&rr, RerankRequest::new("q", vec![]), &ctx()).await.unwrap().results.is_empty());
    assert!(mock.requests().is_empty());
    let out = RerankModel::rerank(&rr, RerankRequest::new("q", vec!["a".into()]), &ctx()).await.unwrap();
    assert!(out.usage.is_none() && out.search_units.is_none());
    assert!(mock.last_request().unwrap().json_body().unwrap().get("top_n").is_none());
    let err = RerankModel::rerank(&rr, RerankRequest::new("q", vec!["a".into()]), &ctx()).await.unwrap_err();
    assert!(matches!(err, NexuraError::ProviderAuth { .. }));
    assert!(!err.to_string().contains("test-key-123"));
}

// ---- bounded embedding concurrency -----------------------------------------------------------

/// Serves scripted responses in request order (via an inner [`MockTransport`]), then sleeps less
/// for every later request so later batches finish first; records the peak number in flight.
#[derive(Default)]
struct DelayedTransport {
    inner: MockTransport,
    issued: std::sync::atomic::AtomicU64,
    in_flight: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
}

#[async_trait::async_trait]
impl nexura_core::http::HttpTransport for DelayedTransport {
    async fn send(&self, req: nexura_core::http::HttpRequest) -> nexura_core::error::Result<nexura_core::http::HttpResponse> {
        use std::sync::atomic::Ordering::SeqCst;
        let n = self.issued.fetch_add(1, SeqCst);
        let resp = self.inner.send(req).await;
        let now = self.in_flight.fetch_add(1, SeqCst) + 1;
        self.peak.fetch_max(now, SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(80u64.saturating_sub(n * 10))).await;
        self.in_flight.fetch_sub(1, SeqCst);
        resp
    }
}

fn delayed() -> std::sync::Arc<DelayedTransport> {
    std::sync::Arc::new(DelayedTransport::default())
}

fn embed_texts(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("t{i}")).collect()
}

#[tokio::test]
async fn embed_batches_run_concurrently_in_input_order() {
    let dt = delayed();
    for i in 0..5 {
        dt.inner.push(MockResponse::json(200, json!({"embeddings": {"float": [[i as f64]]}})));
    }
    let e = CohereEmbeddings::new(CohereConfig::builder("embed-v4.0").api_key("k").transport(dt.clone()).build().unwrap()).with_batch_size(1);
    let r = e.embed(&embed_texts(5), EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, (0..5).map(|i| vec![i as f32]).collect::<Vec<_>>());
    let sent: Vec<_> = dt.inner.requests().into_iter().filter(|q| q.url.contains("/v2/embed")).collect();
    assert_eq!(sent.len(), 5);
    assert_eq!(dt.peak.load(std::sync::atomic::Ordering::SeqCst), 4);
}

#[tokio::test]
async fn embed_max_concurrency_one_is_sequential() {
    let dt = delayed();
    for i in 0..3 {
        dt.inner.push(MockResponse::json(200, json!({"embeddings": {"float": [[i as f64]]}})));
    }
    let e = CohereEmbeddings::new(CohereConfig::builder("embed-v4.0").api_key("k").transport(dt.clone()).build().unwrap()).with_batch_size(1).with_max_concurrency(1);
    let r = e.embed(&embed_texts(3), EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, vec![vec![0.0], vec![1.0], vec![2.0]]);
    assert_eq!(dt.peak.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn embed_first_failing_batch_in_input_order_wins() {
    let dt = delayed();
    // batch 3 (500) finishes before batch 1 (429); the earlier batch's error is returned
    for (i, status) in [200u16, 429, 200, 500].into_iter().enumerate() {
        dt.inner.push(if status == 200 { MockResponse::json(200, json!({"embeddings": {"float": [[i as f64]]}})) } else { MockResponse::json(status, json!({"message": "failed"})) });
    }
    let e = CohereEmbeddings::new(CohereConfig::builder("embed-v4.0").api_key("k").transport(dt.clone()).build().unwrap()).with_batch_size(1);
    let err = e.embed(&embed_texts(4), EmbedPurpose::Document, &ctx()).await.unwrap_err();
    assert!(matches!(err, NexuraError::ProviderRateLimited { .. }), "{err:?}");
}
