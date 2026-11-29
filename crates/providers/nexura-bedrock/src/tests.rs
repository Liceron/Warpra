//! End-to-end tests over `MockTransport`: exact URLs, headers, signed requests, bodies, streams.

use bytes::Bytes;
use chrono::{TimeZone, Utc};
use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::NexuraError;
use nexura_core::http::{MockResponse, MockTransport};
use nexura_core::message::{Attachment, Message, ToolCall, ToolResult};
use nexura_core::model::{collect_stream, CachePolicy, ChatModel, EmbedPurpose, EmbeddingModel, GenerationRequest, StreamDelta, ToolChoice};
use nexura_core::tool::ToolSpec;
use serde_json::{json, Value};

use crate::eventstream::encode_message;
use crate::sigv4::{sign_request, SigningRequest};
use crate::{AwsCredentials, BedrockChat, BedrockConfig, BedrockEmbeddings, REASONING_KEY};

const MODEL: &str = "anthropic.claude-3-5-sonnet-20241022-v2:0";
const HOST: &str = "https://bedrock-runtime.us-east-1.amazonaws.com";

fn now() -> chrono::DateTime<Utc> {
    Utc.with_ymd_and_hms(2025, 1, 2, 3, 4, 5).unwrap()
}

fn cfg_for(mock: &MockTransport, model: &str) -> BedrockConfig {
    BedrockConfig::builder(model)
        .no_env()
        .region("us-east-1")
        .credentials(AwsCredentials::new("AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"))
        .clock(now)
        .transport(mock.clone().arc())
        .build()
        .unwrap()
}

fn chat(mock: &MockTransport) -> BedrockChat {
    BedrockChat::new(cfg_for(mock, MODEL))
}

fn ctx() -> ExecutionContext {
    ExecutionContext::new()
}

fn body(mock: &MockTransport) -> Value {
    mock.last_request().unwrap().json_body().unwrap()
}

fn text_resp(t: &str) -> MockResponse {
    MockResponse::json(
        200,
        json!({"output":{"message":{"role":"assistant","content":[{"text":t}]}},"stopReason":"end_turn",
               "usage":{"inputTokens":10,"outputTokens":5,"totalTokens":15},"metrics":{"latencyMs":100}}),
    )
}

fn tool() -> ToolSpec {
    ToolSpec::new("get_weather", "Weather lookup", json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}))
}

#[tokio::test]
async fn converse_request_is_signed_with_sigv4() {
    let mock = MockTransport::new();
    mock.push(text_resp("hello"));
    let m = chat(&mock);
    assert_eq!(m.model_id(), format!("bedrock:{MODEL}"));
    let mut req = GenerationRequest::new(vec![Message::system("be brief"), Message::user("hi")]);
    req.max_tokens = Some(256);
    req.temperature = Some(0.5);
    req.top_p = Some(0.9);
    req.stop_sequences = vec!["END".into()];
    let r = m.generate(req, &ctx()).await.unwrap();

    let http = mock.last_request().unwrap();
    assert_eq!(http.url, format!("{HOST}/model/anthropic.claude-3-5-sonnet-20241022-v2%3A0/converse"));
    assert_eq!(http.header_value("content-type"), Some("application/json"));
    assert_eq!(http.header_value("x-amz-date"), Some("20250102T030405Z"));
    let payload = http.body.clone().unwrap();
    assert_eq!(http.header_value("x-amz-content-sha256"), Some(hex::encode(<sha2::Sha256 as sha2::Digest>::digest(&payload)).as_str()));
    assert!(http.header_value("x-amz-security-token").is_none());

    // The Authorization header must equal an independent re-signing of the same wire request.
    let creds = AwsCredentials::new("AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY");
    let signed = sign_request(
        &creds,
        &SigningRequest {
            method: "POST",
            url: &http.url,
            headers: &[("content-type".into(), "application/json".into())],
            body: &payload,
            region: "us-east-1",
            service: "bedrock",
            time: now(),
            include_content_sha256: true,
        },
    )
    .unwrap();
    let auth = http.header_value("authorization").unwrap();
    assert_eq!(auth, signed.headers.iter().find(|(k, _)| k == "authorization").unwrap().1);
    assert!(auth.starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20250102/us-east-1/bedrock/aws4_request, SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date, Signature="));
    // The model id's ':' is double-encoded in the canonical request.
    assert!(signed.canonical_request.contains("/model/anthropic.claude-3-5-sonnet-20241022-v2%253A0/converse"));

    assert_eq!(
        http.json_body().unwrap(),
        json!({
            "system":[{"text":"be brief"}],
            "messages":[{"role":"user","content":[{"text":"hi"}]}],
            "inferenceConfig":{"maxTokens":256,"temperature":json!(0.5f32),"topP":json!(0.9f32),"stopSequences":["END"]}
        })
    );
    assert_eq!(r.message.text(), "hello");
    assert_eq!(r.finish_reason.as_deref(), Some("stop"));
    let u = r.usage.unwrap();
    assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (Some(10), Some(5), Some(15)));
}

#[tokio::test]
async fn session_token_is_sent_and_signed() {
    let mock = MockTransport::new();
    mock.push(text_resp("x"));
    let cfg = BedrockConfig::builder("m")
        .no_env()
        .region("eu-west-1")
        .credentials(AwsCredentials::new("ASIAEXAMPLE", "secret").with_session_token("SESSION-TOKEN"))
        .clock(now)
        .transport(mock.clone().arc())
        .build()
        .unwrap();
    BedrockChat::new(cfg).generate(GenerationRequest::new(vec![Message::user("q")]), &ctx()).await.unwrap();
    let http = mock.last_request().unwrap();
    assert!(http.url.starts_with("https://bedrock-runtime.eu-west-1.amazonaws.com/model/m/converse"));
    assert_eq!(http.header_value("x-amz-security-token"), Some("SESSION-TOKEN"));
    let auth = http.header_value("authorization").unwrap();
    assert!(auth.contains("SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token,"), "{auth}");
    assert!(auth.contains("/20250102/eu-west-1/bedrock/aws4_request"));
}

#[tokio::test]
async fn bearer_api_key_auth() {
    let mock = MockTransport::new();
    mock.push(text_resp("x"));
    let cfg = BedrockConfig::builder("us.amazon.nova-pro-v1:0")
        .no_env()
        .region("us-east-1")
        .bearer_token("bedrock-api-key-123")
        .transport(mock.clone().arc())
        .build()
        .unwrap();
    BedrockChat::new(cfg).generate(GenerationRequest::new(vec![Message::user("q")]), &ctx()).await.unwrap();
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, format!("{HOST}/model/us.amazon.nova-pro-v1%3A0/converse"));
    assert_eq!(http.header_value("authorization"), Some("Bearer bedrock-api-key-123"));
    assert!(http.header_value("x-amz-date").is_none() && http.header_value("x-amz-content-sha256").is_none());
}

#[tokio::test]
async fn arn_model_id_is_url_encoded() {
    let mock = MockTransport::new();
    mock.push(text_resp("x"));
    let arn = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-3-7-sonnet-20250219-v1:0";
    BedrockChat::new(cfg_for(&mock, arn)).generate(GenerationRequest::new(vec![Message::user("q")]), &ctx()).await.unwrap();
    assert_eq!(
        mock.last_request().unwrap().url,
        format!("{HOST}/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Ainference-profile%2Fus.anthropic.claude-3-7-sonnet-20250219-v1%3A0/converse")
    );
}

#[tokio::test]
async fn tools_choice_thinking_and_tool_loop() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"output":{"message":{"role":"assistant","content":[
            {"reasoningContent":{"reasoningText":{"text":"hmm","signature":"sig1"}}},
            {"text":"Checking."},
            {"toolUse":{"toolUseId":"tu_1","name":"get_weather","input":{"city":"Paris"}}},
            {"toolUse":{"toolUseId":"tu_2","name":"get_weather","input":{"city":"Rome"}}}]}},
            "stopReason":"tool_use","usage":{"inputTokens":20,"outputTokens":9,"totalTokens":29,"cacheReadInputTokens":4,"cacheWriteInputTokens":2}}),
    ));
    mock.push(text_resp("done"));
    let m = chat(&mock);
    let mut req = GenerationRequest::new(vec![Message::user("weather?")]).with_tools(vec![tool()]);
    req.tool_choice = Some(ToolChoice::Required);
    req.thinking_budget_tokens = Some(2048);
    req.top_k = Some(50);
    let r1 = m.generate(req, &ctx()).await.unwrap();
    let b = body(&mock);
    assert_eq!(
        b["toolConfig"],
        json!({"tools":[{"toolSpec":{"name":"get_weather","description":"Weather lookup","inputSchema":{"json":tool().parameters}}}],"toolChoice":{"any":{}}})
    );
    assert_eq!(b["additionalModelRequestFields"], json!({"thinking":{"type":"enabled","budget_tokens":2048},"top_k":50}));
    assert_eq!(r1.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(r1.message.text(), "Checking.");
    assert_eq!(r1.message.tool_calls.len(), 2);
    assert_eq!(r1.message.tool_calls[0], ToolCall { id: "tu_1".into(), name: "get_weather".into(), arguments: json!({"city":"Paris"}), raw_arguments: Some("{\"city\":\"Paris\"}".into()) });
    let u = r1.usage.clone().unwrap();
    assert_eq!((u.prompt_tokens, u.cache_read_input_tokens, u.cache_creation_input_tokens, u.total_tokens), (Some(26), Some(4), Some(2), Some(29)));
    assert_eq!(r1.message.provider_data.as_ref().unwrap()[REASONING_KEY][0]["reasoningText"]["signature"], "sig1");

    let t = |id: &str, c: &str, err: bool| Message::tool(&ToolResult { tool_call_id: id.into(), name: "get_weather".into(), content: c.into(), is_error: err });
    let req2 = GenerationRequest::new(vec![Message::user("weather?"), r1.message.clone(), t("tu_1", "20C", false), t("tu_2", "boom", true)]).with_tools(vec![tool()]);
    m.generate(req2, &ctx()).await.unwrap();
    assert_eq!(
        body(&mock)["messages"],
        json!([
            {"role":"user","content":[{"text":"weather?"}]},
            {"role":"assistant","content":[
                {"reasoningContent":{"reasoningText":{"text":"hmm","signature":"sig1"}}},
                {"text":"Checking."},
                {"toolUse":{"toolUseId":"tu_1","name":"get_weather","input":{"city":"Paris"}}},
                {"toolUse":{"toolUseId":"tu_2","name":"get_weather","input":{"city":"Rome"}}}]},
            {"role":"user","content":[
                {"toolResult":{"toolUseId":"tu_1","content":[{"text":"20C"}]}},
                {"toolResult":{"toolUseId":"tu_2","content":[{"text":"boom"}],"status":"error"}}]}
        ])
    );
}

#[tokio::test]
async fn tool_choice_variants() {
    let mock = MockTransport::new();
    for _ in 0..4 {
        mock.push(text_resp("x"));
    }
    let m = chat(&mock);
    let mk = |c: Option<ToolChoice>| {
        let mut r = GenerationRequest::new(vec![Message::user("q")]).with_tools(vec![tool()]);
        r.tool_choice = c;
        r
    };
    m.generate(mk(Some(ToolChoice::Auto)), &ctx()).await.unwrap();
    assert_eq!(body(&mock)["toolConfig"]["toolChoice"], json!({"auto":{}}));
    m.generate(mk(Some(ToolChoice::Tool("get_weather".into()))), &ctx()).await.unwrap();
    assert_eq!(body(&mock)["toolConfig"]["toolChoice"], json!({"tool":{"name":"get_weather"}}));
    m.generate(mk(None), &ctx()).await.unwrap();
    assert!(body(&mock)["toolConfig"].get("toolChoice").is_none());
    m.generate(mk(Some(ToolChoice::None)), &ctx()).await.unwrap();
    assert!(body(&mock).get("toolConfig").is_none());
    assert!(m.generate(mk(Some(ToolChoice::Tool("nope".into()))), &ctx()).await.is_err());
}

#[tokio::test]
async fn attachments_become_image_and_document_blocks() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let mut doc = Attachment::base64("application/pdf", "UERG");
    doc.name = Some("my report.v2.pdf".into());
    let msg = Message::user("look")
        .with_attachment(Attachment::base64("image/png", "QUJD"))
        .with_attachment(Attachment::url("image/jpeg", "s3://bucket/key.jpg"))
        .with_attachment(doc)
        .with_attachment(Attachment::base64("text/csv", "YSxi"));
    chat(&mock).generate(GenerationRequest::new(vec![msg]), &ctx()).await.unwrap();
    assert_eq!(
        body(&mock)["messages"][0]["content"],
        json!([
            {"text":"look"},
            {"image":{"format":"png","source":{"bytes":"QUJD"}}},
            {"image":{"format":"jpeg","source":{"s3Location":{"uri":"s3://bucket/key.jpg"}}}},
            {"document":{"format":"pdf","name":"my report-v2-pdf","source":{"bytes":"UERG"}}},
            {"document":{"format":"csv","name":"document 2","source":{"bytes":"YSxi"}}}
        ])
    );
    let http = Message::user("x").with_attachment(Attachment::url("image/png", "https://x/y.png"));
    assert!(chat(&mock).generate(GenerationRequest::new(vec![http]), &ctx()).await.is_err());
    let bad = Message::user("x").with_attachment(Attachment::base64("application/zip", "QQ=="));
    assert!(chat(&mock).generate(GenerationRequest::new(vec![bad]), &ctx()).await.is_err());
}

#[tokio::test]
async fn same_role_messages_merge_and_cache_points() {
    let mock = MockTransport::new();
    mock.push(text_resp("ok"));
    let mut req = GenerationRequest::new(vec![Message::system("sys"), Message::user("a"), Message::user("b"), Message::assistant("c"), Message::user("d")]);
    req.cache = Some(CachePolicy { cache_system: true, breakpoints: vec![2], ttl: Some("1h".into()) });
    chat(&mock).generate(req, &ctx()).await.unwrap();
    let b = body(&mock);
    assert_eq!(b["system"], json!([{"text":"sys"},{"cachePoint":{"type":"default","ttl":"1h"}}]));
    assert_eq!(
        b["messages"],
        json!([
            {"role":"user","content":[{"text":"a"},{"text":"b"},{"cachePoint":{"type":"default","ttl":"1h"}}]},
            {"role":"assistant","content":[{"text":"c"}]},
            {"role":"user","content":[{"text":"d"}]}
        ])
    );
}

#[tokio::test]
async fn structured_output_defaults_and_extra() {
    let mock = MockTransport::new();
    mock.push(text_resp("{}"));
    let cfg = BedrockConfig::builder("us.amazon.nova-pro-v1:0")
        .no_env()
        .region("us-east-1")
        .no_auth()
        .base_url("http://gw.local/")
        .additional_field("service_tier", "priority")
        .transport(mock.clone().arc())
        .build()
        .unwrap();
    let schema = json!({"type":"object","properties":{"a":{"type":"integer"}}});
    let mut req = GenerationRequest::new(vec![Message::user("q")]).with_schema("Answer", schema.clone());
    req.top_k = Some(20);
    req.extra = Some(serde_json::from_value(json!({"guardrailConfig":{"guardrailIdentifier":"g","guardrailVersion":"1"}})).unwrap());
    BedrockChat::new(cfg).generate(req, &ctx()).await.unwrap();
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "http://gw.local/model/us.amazon.nova-pro-v1%3A0/converse");
    assert!(http.header_value("authorization").is_none());
    let b = http.json_body().unwrap();
    assert_eq!(b["outputConfig"], json!({"textFormat":{"type":"json_schema","structure":{"jsonSchema":{"schema":schema.to_string(),"name":"Answer"}}}}));
    assert_eq!(b["additionalModelRequestFields"], json!({"service_tier":"priority","inferenceConfig":{"topK":20}}));
    assert_eq!(b["guardrailConfig"]["guardrailIdentifier"], "g");
}

#[tokio::test]
async fn thinking_budget_validation() {
    let mock = MockTransport::new();
    let mut req = GenerationRequest::new(vec![Message::user("q")]);
    req.thinking_budget_tokens = Some(10);
    assert!(matches!(chat(&mock).generate(req, &ctx()).await, Err(NexuraError::Validation(_))));
    assert!(mock.requests().is_empty());
}

#[tokio::test]
async fn http_errors_by_exception_type() {
    let mock = MockTransport::new();
    let err = |status: u16, ty: &str, msg: &str| MockResponse::json(status, json!({"message": msg})).with_header("x-amzn-errortype", ty);
    mock.push(err(429, "ThrottlingException:http://internal.amazon.com/coral/com.amazon.bedrock/", "Too many requests").with_header("retry-after", "3"));
    mock.push(err(403, "AccessDeniedException", "You don't have access to the model"));
    mock.push(err(400, "ValidationException", "Input is too long for requested model."));
    mock.push(err(400, "ValidationException", "Malformed input request"));
    mock.push(err(429, "ModelNotReadyException", "model is warming up"));
    mock.push(err(503, "ServiceUnavailableException", "Bedrock is unable to process your request."));
    let m = chat(&mock);
    let req = || GenerationRequest::new(vec![Message::user("x")]);
    let e = m.generate(req(), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderRateLimited { .. }));
    assert_eq!(e.retry_after(), Some(std::time::Duration::from_secs(3)));
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderAuth { .. })));
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderContextLength { .. })));
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderClient { status: 400, .. })));
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderServer { status: 429, .. })));
    assert!(matches!(m.generate(req(), &ctx()).await, Err(NexuraError::ProviderServer { status: 503, .. })));
}

#[tokio::test]
async fn secrets_never_appear_in_errors() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(403, json!({"message":"bad key wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"})).with_header("x-amzn-errortype", "InvalidSignatureException"));
    let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderAuth { .. }));
    assert!(!e.to_string().contains("wJalrXUtnFEMI"), "{e}");
}

#[tokio::test]
async fn cancelled_context() {
    let mock = MockTransport::new();
    let c = ctx();
    c.cancel.cancel();
    assert!(matches!(chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &c).await, Err(NexuraError::Cancelled)));
    assert!(mock.requests().is_empty());
}

// ---- streaming -------------------------------------------------------------------------------

fn ev(event_type: &str, payload: Value) -> Vec<u8> {
    encode_message(&[(":event-type", event_type), (":content-type", "application/json"), (":message-type", "event")], payload.to_string().as_bytes())
}

fn exception(kind: &str, msg: &str) -> Vec<u8> {
    encode_message(&[(":exception-type", kind), (":content-type", "application/json"), (":message-type", "exception")], json!({"message": msg}).to_string().as_bytes())
}

fn stream_resp(messages: Vec<Vec<u8>>, chunk: usize) -> MockResponse {
    let all: Vec<u8> = messages.into_iter().flatten().collect();
    MockResponse {
        status: 200,
        headers: vec![("content-type".into(), "application/vnd.amazon.eventstream".into())],
        chunks: all.chunks(chunk).map(Bytes::copy_from_slice).collect(),
    }
}

#[tokio::test]
async fn converse_stream_text_with_arbitrary_chunking() {
    let mock = MockTransport::new();
    mock.push(stream_resp(
        vec![
            ev("messageStart", json!({"role":"assistant"})),
            ev("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"text":"Hel"}})),
            ev("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"text":"lo"}})),
            ev("contentBlockStop", json!({"contentBlockIndex":0})),
            ev("messageStop", json!({"stopReason":"end_turn"})),
            ev("metadata", json!({"usage":{"inputTokens":7,"outputTokens":3,"totalTokens":10,"cacheReadInputTokens":1},"metrics":{"latencyMs":5}})),
        ],
        13,
    ));
    let stream = chat(&mock).stream(GenerationRequest::new(vec![Message::user("hi")]), &ctx()).await.unwrap();
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, format!("{HOST}/model/anthropic.claude-3-5-sonnet-20241022-v2%3A0/converse-stream"));
    assert!(http.header_value("authorization").unwrap().contains("Credential=AKIDEXAMPLE/20250102/us-east-1/bedrock/aws4_request"));
    let r = collect_stream(stream).await.unwrap();
    assert_eq!(r.message.text(), "Hello");
    assert_eq!(r.finish_reason.as_deref(), Some("stop"));
    let u = r.usage.unwrap();
    assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens, u.cache_read_input_tokens), (Some(8), Some(3), Some(10), Some(1)));
}

#[tokio::test]
async fn converse_stream_tool_use_and_reasoning() {
    let mock = MockTransport::new();
    mock.push(stream_resp(
        vec![
            ev("messageStart", json!({"role":"assistant"})),
            ev("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"let me "}}})),
            ev("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"think"}}})),
            ev("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"reasoningContent":{"signature":"SIG"}}})),
            ev("contentBlockStop", json!({"contentBlockIndex":0})),
            ev("contentBlockDelta", json!({"contentBlockIndex":1,"delta":{"text":"On it."}})),
            ev("contentBlockStop", json!({"contentBlockIndex":1})),
            ev("contentBlockStart", json!({"contentBlockIndex":2,"start":{"toolUse":{"toolUseId":"tu_a","name":"get_weather"}}})),
            ev("contentBlockStart", json!({"contentBlockIndex":3,"start":{"toolUse":{"toolUseId":"tu_b","name":"get_weather"}}})),
            ev("contentBlockDelta", json!({"contentBlockIndex":2,"delta":{"toolUse":{"input":"{\"city\":"}}})),
            ev("contentBlockDelta", json!({"contentBlockIndex":3,"delta":{"toolUse":{"input":"{\"city\":\"Rome\"}"}}})),
            ev("contentBlockDelta", json!({"contentBlockIndex":2,"delta":{"toolUse":{"input":"\"Oslo\"}"}}})),
            ev("contentBlockStop", json!({"contentBlockIndex":2})),
            ev("contentBlockStop", json!({"contentBlockIndex":3})),
            ev("messageStop", json!({"stopReason":"tool_use"})),
            ev("metadata", json!({"usage":{"inputTokens":1,"outputTokens":2,"totalTokens":3}})),
        ],
        64,
    ));
    let stream = chat(&mock).stream(GenerationRequest::new(vec![Message::user("w")]).with_tools(vec![tool()]), &ctx()).await.unwrap();
    let deltas: Vec<StreamDelta> = stream.map(|d| d.unwrap()).collect().await;
    assert!(deltas.contains(&StreamDelta::ThinkingDelta { text: "let me ".into(), signature: None }));
    assert!(deltas.contains(&StreamDelta::ThinkingDelta { text: String::new(), signature: Some("SIG".into()) }));
    assert!(matches!(deltas.last(), Some(StreamDelta::Finish { reason: Some(r), .. }) if r == "tool_calls"));
    let r = collect_stream(Box::pin(futures::stream::iter(deltas.into_iter().map(Ok)))).await.unwrap();
    assert_eq!(r.message.text(), "On it.");
    assert_eq!(r.message.tool_calls.len(), 2);
    assert_eq!((r.message.tool_calls[0].id.as_str(), r.message.tool_calls[0].arguments.clone()), ("tu_a", json!({"city":"Oslo"})));
    assert_eq!((r.message.tool_calls[1].id.as_str(), r.message.tool_calls[1].arguments.clone()), ("tu_b", json!({"city":"Rome"})));
    assert_eq!(r.message.provider_data.unwrap()[REASONING_KEY], json!([{"reasoningText":{"text":"let me think","signature":"SIG"}}]));
}

#[tokio::test]
async fn converse_stream_redacted_reasoning_is_kept() {
    let mock = MockTransport::new();
    mock.push(stream_resp(
        vec![
            ev("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"reasoningContent":{"redactedContent":"UkVE"}}})),
            ev("contentBlockDelta", json!({"contentBlockIndex":1,"delta":{"text":"x"}})),
            ev("messageStop", json!({"stopReason":"max_tokens"})),
        ],
        1000,
    ));
    let stream = chat(&mock).stream(GenerationRequest::new(vec![Message::user("w")]), &ctx()).await.unwrap();
    let r = collect_stream(stream).await.unwrap();
    assert_eq!(r.finish_reason.as_deref(), Some("length"));
    assert_eq!(r.message.provider_data.unwrap()[REASONING_KEY], json!([{"redactedContent":"UkVE"}]));
}

#[tokio::test]
async fn converse_stream_exceptions_and_truncation() {
    let mock = MockTransport::new();
    mock.push(stream_resp(vec![ev("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"text":"a"}})), exception("throttlingException", "Too many requests")], 50));
    mock.push(stream_resp(vec![exception("validationException", "Input is too long")], 50));
    mock.push(stream_resp(vec![exception("modelStreamErrorException", "boom")], 50));
    mock.push(stream_resp(vec![ev("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"text":"a"}}))], 50)); // no messageStop
    let mut truncated = ev("messageStop", json!({"stopReason":"end_turn"}));
    truncated.truncate(truncated.len() - 2);
    mock.push(stream_resp(vec![truncated], 50));
    let m = chat(&mock);
    let run = |m: &BedrockChat| {
        let m = m.clone();
        async move { collect_stream(m.stream(GenerationRequest::new(vec![Message::user("x")]), &ExecutionContext::new()).await.unwrap()).await }
    };
    assert!(matches!(run(&m).await, Err(NexuraError::ProviderRateLimited { .. })));
    assert!(matches!(run(&m).await, Err(NexuraError::ProviderContextLength { .. })));
    assert!(matches!(run(&m).await, Err(NexuraError::ProviderServer { status: 424, .. })));
    assert!(matches!(run(&m).await, Err(NexuraError::ProviderResponse { .. })));
    assert!(matches!(run(&m).await, Err(NexuraError::ProviderResponse { .. })));
}

#[tokio::test]
async fn converse_stream_corrupt_crc_is_rejected() {
    let mock = MockTransport::new();
    let mut bad = ev("messageStop", json!({"stopReason":"end_turn"}));
    let n = bad.len();
    bad[n - 1] ^= 0xFF;
    mock.push(stream_resp(vec![bad], 100));
    let s = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
    assert!(collect_stream(s).await.is_err());
}

#[tokio::test]
async fn stream_http_error_before_body() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(403, json!({"message":"denied"})).with_header("x-amzn-errortype", "AccessDeniedException"));
    let r = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await;
    assert!(matches!(r, Err(NexuraError::ProviderAuth { .. })));
}

// ---- embeddings -------------------------------------------------------------------------------

#[tokio::test]
async fn titan_v2_embeddings_one_call_per_text() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"embedding":[0.5,1.0],"inputTextTokenCount":3,"embeddingsByType":{"float":[0.5,1.0]}})));
    mock.push(MockResponse::json(200, json!({"embedding":[2.0,3.0],"inputTextTokenCount":4})));
    let m = BedrockEmbeddings::new(cfg_for(&mock, "amazon.titan-embed-text-v2:0")).unwrap().with_dimensions(256).with_normalize(true);
    assert_eq!(m.dimensions(), Some(256));
    let r = m.embed(&["a".into(), "b".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    let reqs = mock.requests();
    assert_eq!(reqs[0].url, format!("{HOST}/model/amazon.titan-embed-text-v2%3A0/invoke"));
    assert_eq!(reqs[0].json_body().unwrap(), json!({"inputText":"a","dimensions":256,"normalize":true}));
    assert_eq!(reqs[1].json_body().unwrap()["inputText"], "b");
    assert!(reqs[0].header_value("authorization").unwrap().starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/"));
    assert_eq!(r.vectors, vec![vec![0.5, 1.0], vec![2.0, 3.0]]);
    assert_eq!(r.usage.unwrap().prompt_tokens, Some(7));
}

#[tokio::test]
async fn titan_v1_ignores_dimensions() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"embedding":[1.0],"inputTextTokenCount":1})));
    let m = BedrockEmbeddings::new(cfg_for(&mock, "amazon.titan-embed-text-v1")).unwrap().with_dimensions(256);
    m.embed(&["a".into()], EmbedPurpose::Query, &ctx()).await.unwrap();
    assert_eq!(body(&mock), json!({"inputText":"a"}));
    assert_eq!(BedrockEmbeddings::new(cfg_for(&mock, "amazon.titan-embed-text-v1")).unwrap().dimensions(), Some(1536));
}

#[tokio::test]
async fn cohere_embed_v3_flat_and_by_type_responses_with_batching() {
    let mock = MockTransport::new();
    let flat = |n: usize| MockResponse::json(200, json!({"embeddings": (0..n).map(|i| json!([i as f32])).collect::<Vec<_>>(), "id":"x","response_type":"embeddings_floats"}));
    mock.push(flat(96));
    mock.push(MockResponse::json(200, json!({"embeddings":{"float":[[9.0],[8.0]]},"response_type":"embeddings_by_type"})));
    let m = BedrockEmbeddings::new(cfg_for(&mock, "cohere.embed-english-v3")).unwrap().with_truncate("END");
    let texts: Vec<String> = (0..98).map(|i| format!("t{i}")).collect();
    let r = m.embed(&texts, EmbedPurpose::Query, &ctx()).await.unwrap();
    let reqs = mock.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].url, format!("{HOST}/model/cohere.embed-english-v3/invoke"));
    let b0 = reqs[0].json_body().unwrap();
    assert_eq!((b0["texts"].as_array().unwrap().len(), b0["input_type"].clone(), b0["embedding_types"].clone(), b0["truncate"].clone()), (96, json!("search_query"), json!(["float"]), json!("END")));
    assert!(b0.get("output_dimension").is_none());
    assert_eq!(reqs[1].json_body().unwrap()["texts"], json!(["t96", "t97"]));
    assert_eq!(r.vectors.len(), 98);
    assert_eq!(r.vectors[97], vec![8.0]);
    assert_eq!(m.dimensions(), Some(1024));
}

#[tokio::test]
async fn cohere_embed_v4_output_dimension_and_errors() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"embeddings":{"float":[[1.0,2.0]]}})));
    mock.push(MockResponse::json(200, json!({"embeddings":{"float":[[1.0]]}})));
    let m = BedrockEmbeddings::new(cfg_for(&mock, "cohere.embed-v4:0")).unwrap().with_dimensions(512);
    m.embed(&["a".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(body(&mock), json!({"texts":["a"],"input_type":"search_document","embedding_types":["float"],"output_dimension":512}));
    assert_eq!(mock.last_request().unwrap().url, format!("{HOST}/model/cohere.embed-v4%3A0/invoke"));
    // count mismatch
    assert!(matches!(m.embed(&["a".into(), "b".into()], EmbedPurpose::Document, &ctx()).await, Err(NexuraError::ProviderResponse { .. })));
    assert!(BedrockEmbeddings::new(cfg_for(&mock, "anthropic.claude-3-haiku")).is_err());
}

#[tokio::test]
async fn embeddings_http_error_mapping() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(429, json!({"message":"slow"})).with_header("x-amzn-errortype", "ThrottlingException"));
    let m = BedrockEmbeddings::new(cfg_for(&mock, "amazon.titan-embed-text-v2:0")).unwrap();
    assert!(matches!(m.embed(&["a".into()], EmbedPurpose::Document, &ctx()).await, Err(NexuraError::ProviderRateLimited { .. })));
    assert!(m.embed(&[], EmbedPurpose::Document, &ctx()).await.unwrap().vectors.is_empty());
}
