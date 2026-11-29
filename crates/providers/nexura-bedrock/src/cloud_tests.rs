//! Tests for InvokeModel embeddings (Titan multimodal, Nova), Bedrock rerank and SageMaker.

use bytes::Bytes;
use chrono::{TimeZone, Utc};
use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::NexuraError;
use nexura_core::http::{MockResponse, MockTransport};
use nexura_core::message::Message;
use nexura_core::model::{collect_stream, ChatModel, EmbedPurpose, EmbeddingModel, GenerationRequest, StreamDelta};
use nexura_core::rerank::{RerankModel, RerankRequest};
use serde_json::{json, Value};

use crate::eventstream::encode_message;
use crate::sagemaker::wire::RecordBuffer;
use crate::sagemaker::{EmbeddingFlavor, SageMakerChat, SageMakerCompletion, SageMakerConfig, SageMakerEmbeddings};
use crate::sigv4::{sign_request, SigningRequest};
use crate::{AwsCredentials, BedrockConfig, BedrockEmbeddings, BedrockRerank};

const AK: &str = "AKIDEXAMPLE";
const SK: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";

fn now() -> chrono::DateTime<Utc> {
    Utc.with_ymd_and_hms(2025, 1, 2, 3, 4, 5).unwrap()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::new()
}

fn bcfg(mock: &MockTransport, model: &str) -> BedrockConfig {
    BedrockConfig::builder(model).no_env().region("us-east-1").credentials(AwsCredentials::new(AK, SK)).clock(now).transport(mock.clone().arc()).build().unwrap()
}

fn smcfg(mock: &MockTransport) -> crate::sagemaker::SageMakerConfigBuilder {
    SageMakerConfig::builder("my-endpoint").no_env().region("us-west-2").credentials(AwsCredentials::new(AK, SK)).clock(now).transport(mock.clone().arc())
}

// ---------------------------------------------------------------- Bedrock embeddings

#[tokio::test]
async fn titan_multimodal_text_embedding() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"embedding":[0.1,0.2],"inputTextTokenCount":5})));
    let m = BedrockEmbeddings::new(bcfg(&mock, "amazon.titan-embed-image-v1")).unwrap().with_dimensions(256);
    assert_eq!(m.dimensions(), Some(256));
    let r = m.embed(&["a cat".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, vec![vec![0.1f32, 0.2]]);
    assert_eq!(r.usage.unwrap().prompt_tokens, Some(5));
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-embed-image-v1/invoke");
    assert_eq!(http.json_body().unwrap(), json!({"inputText":"a cat","embeddingConfig":{"outputEmbeddingLength":256}}));
    assert!(http.header_value("authorization").unwrap().contains("/us-east-1/bedrock/aws4_request"));
}

#[tokio::test]
async fn titan_multimodal_message_is_an_error() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"message":"Unable to process input","embedding":[]})));
    let m = BedrockEmbeddings::new(bcfg(&mock, "amazon.titan-embed-image-v1")).unwrap();
    let e = m.embed(&["x".into()], EmbedPurpose::Query, &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderResponse { .. }));
    assert_eq!(mock.last_request().unwrap().json_body().unwrap(), json!({"inputText":"x"}));
}

#[tokio::test]
async fn nova_embedding_request_purposes_and_response() {
    let mock = MockTransport::new();
    for _ in 0..2 {
        mock.push(MockResponse::json(200, json!({"embeddings":[{"embeddingType":"TEXT","embedding":[0.5,0.25,0.125]}]})));
    }
    let m = BedrockEmbeddings::new(bcfg(&mock, "amazon.nova-2-multimodal-embeddings-v1:0")).unwrap().with_dimensions(384);
    assert_eq!(m.dimensions(), Some(384));
    let r = m.embed(&["doc".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, vec![vec![0.5f32, 0.25, 0.125]]);
    assert!(r.usage.is_none(), "no usage estimate is fabricated");
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.nova-2-multimodal-embeddings-v1%3A0/invoke");
    assert_eq!(
        http.json_body().unwrap(),
        json!({"schemaVersion":"nova-multimodal-embed-v1","taskType":"SINGLE_EMBEDDING","singleEmbeddingParams":{
            "embeddingPurpose":"GENERIC_INDEX","embeddingDimension":384,"text":{"truncationMode":"END","value":"doc"}}})
    );
    m.embed(&["q".into()], EmbedPurpose::Query, &ctx()).await.unwrap();
    assert_eq!(mock.last_request().unwrap().json_body().unwrap()["singleEmbeddingParams"]["embeddingPurpose"], "TEXT_RETRIEVAL");
    // default dimension
    let m = BedrockEmbeddings::new(bcfg(&mock, "us.amazon.nova-2-multimodal-embeddings-v1:0")).unwrap();
    assert_eq!(m.dimensions(), Some(3072));
}

#[tokio::test]
async fn titan_text_loops_concurrently_but_keeps_order_and_sums_tokens() {
    let mock = MockTransport::new();
    for (v, n) in [(1.0, 2), (2.0, 3), (3.0, 4), (4.0, 5), (5.0, 6)] {
        mock.push(MockResponse::json(200, json!({"embedding":[v],"inputTextTokenCount":n})));
    }
    let m = BedrockEmbeddings::new(bcfg(&mock, "amazon.titan-embed-text-v2:0")).unwrap().with_dimensions(256).with_normalize(true);
    let texts: Vec<String> = (0..5).map(|i| format!("t{i}")).collect();
    let r = m.embed(&texts, EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors.iter().map(|v| v[0]).collect::<Vec<_>>(), vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(r.usage.unwrap().prompt_tokens, Some(20));
    let reqs = mock.requests();
    assert_eq!(reqs.len(), 5);
    assert_eq!(reqs[0].json_body().unwrap(), json!({"inputText":"t0","dimensions":256,"normalize":true}));
}

#[tokio::test]
async fn unsupported_embedding_model_rejected() {
    let mock = MockTransport::new();
    assert!(BedrockEmbeddings::new(bcfg(&mock, "anthropic.claude-3-haiku")).is_err());
}

// ---------------------------------------------------------------- Bedrock rerank

#[tokio::test]
async fn rerank_request_signing_and_normalization() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"results":[{"index":1,"relevanceScore":0.4},{"index":2,"relevanceScore":0.9},{"index":0,"relevanceScore":0.1},{"index":7,"relevanceScore":0.99}]})));
    let m = BedrockRerank::new(bcfg(&mock, "cohere.rerank-v3-5:0")).unwrap();
    assert_eq!(m.model_id(), "bedrock:cohere.rerank-v3-5:0");
    let docs: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
    let r = m.rerank(RerankRequest::new("q", docs).with_top_n(2).with_return_documents(true), &ctx()).await.unwrap();
    assert_eq!(r.results.iter().map(|h| h.index).collect::<Vec<_>>(), vec![2, 1]);
    assert_eq!(r.results[0].document.as_deref(), Some("c"));
    assert!(r.usage.is_none() && r.search_units.is_none());

    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://bedrock-agent-runtime.us-east-1.amazonaws.com/rerank");
    assert_eq!(
        http.json_body().unwrap(),
        json!({
            "queries":[{"type":"TEXT","textQuery":{"text":"q"}}],
            "sources":[
                {"type":"INLINE","inlineDocumentSource":{"type":"TEXT","textDocument":{"text":"a"}}},
                {"type":"INLINE","inlineDocumentSource":{"type":"TEXT","textDocument":{"text":"b"}}},
                {"type":"INLINE","inlineDocumentSource":{"type":"TEXT","textDocument":{"text":"c"}}}],
            "rerankingConfiguration":{"type":"BEDROCK_RERANKING_MODEL","bedrockRerankingConfiguration":{
                "modelConfiguration":{"modelArn":"arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0"},"numberOfResults":2}}
        })
    );
    let signed = sign_request(
        &AwsCredentials::new(AK, SK),
        &SigningRequest {
            method: "POST",
            url: &http.url,
            headers: &[("content-type".into(), "application/json".into())],
            body: http.body.as_ref().unwrap(),
            region: "us-east-1",
            service: "bedrock",
            time: now(),
            include_content_sha256: true,
        },
    )
    .unwrap();
    assert_eq!(http.header_value("authorization").unwrap(), signed.headers.iter().find(|(k, _)| k == "authorization").unwrap().1);
}

#[tokio::test]
async fn rerank_arn_passthrough_empty_docs_bearer_and_errors() {
    let mock = MockTransport::new();
    let arn = "arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0";
    let m = BedrockRerank::new(bcfg(&mock, arn)).unwrap();
    assert_eq!(m.model_arn(), arn);
    let r = m.rerank(RerankRequest::new("q", vec![]), &ctx()).await.unwrap();
    assert!(r.results.is_empty());
    assert!(mock.requests().is_empty());
    mock.push(MockResponse::json(429, json!({"message":"Too many requests"})).with_header("x-amzn-errortype", "ThrottlingException"));
    let e = m.rerank(RerankRequest::new("q", vec!["a".into()]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderRateLimited { .. }), "{e:?}");
    mock.push(MockResponse::json(403, json!({"message":"denied"})).with_header("x-amzn-errortype", "AccessDeniedException"));
    let e = m.rerank(RerankRequest::new("q", vec!["a".into()]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderAuth { .. }));
    let bearer = BedrockConfig::builder("amazon.rerank-v1:0").no_env().region("us-east-1").bearer_token("k").transport(mock.arc()).build().unwrap();
    assert!(BedrockRerank::new(bearer).is_err());
    let cn = BedrockConfig::builder("amazon.rerank-v1:0").no_env().region("cn-north-1").credentials(AwsCredentials::new(AK, SK)).build().unwrap();
    assert!(BedrockRerank::new(cn).unwrap().model_arn().starts_with("arn:aws-cn:bedrock:cn-north-1::"));
}

// ---------------------------------------------------------------- SageMaker

fn part(payload: &[u8]) -> Vec<u8> {
    encode_message(&[(":message-type", "event"), (":event-type", "PayloadPart"), (":content-type", "application/octet-stream")], payload)
}

fn stream_resp(chunks: Vec<Vec<u8>>) -> MockResponse {
    MockResponse { status: 200, headers: vec![("content-type".into(), "application/vnd.amazon.eventstream".into())], chunks: chunks.into_iter().map(Bytes::from).collect() }
}

fn req(text: &str) -> GenerationRequest {
    GenerationRequest::new(vec![Message::user(text)])
}

#[tokio::test]
async fn sagemaker_tgi_generate_url_signature_body_response() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!([{"generated_text":"<s>You: hi\nBot: hello there","details":{"finish_reason":"eos_token","generated_tokens":4}}])));
    let cfg = smcfg(&mock).inference_component("comp-1").build().unwrap();
    let m = SageMakerCompletion::new(cfg).with_prompt_formatter(|ms| format!("<s>You: {}\nBot:", ms[0].text()));
    assert_eq!(m.model_id(), "sagemaker:my-endpoint");
    let mut r = req("hi");
    r.temperature = Some(0.0);
    r.max_tokens = Some(0);
    r.top_p = Some(0.9);
    r.stop_sequences = vec!["\n".into()];
    let out = m.generate(r, &ctx()).await.unwrap();
    assert_eq!(out.message.text(), " hello there", "prompt echo (starting with <s>) is removed");
    assert_eq!(out.finish_reason.as_deref(), Some("stop"));
    assert_eq!(out.usage.unwrap().completion_tokens, Some(4));

    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-endpoint/invocations");
    assert_eq!(http.header_value("x-amzn-sagemaker-inference-component"), Some("comp-1"));
    assert_eq!(http.header_value("content-type"), Some("application/json"));
    assert_eq!(http.header_value("x-amz-date"), Some("20250102T030405Z"));
    assert!(http.header_value("x-amz-content-sha256").is_none());
    let b: Value = http.json_body().unwrap();
    assert_eq!(b["inputs"], "<s>You: hi\nBot:");
    assert_eq!(b["parameters"], json!({"temperature":json!(0.01f32),"top_p":json!(0.9f32),"max_new_tokens":1,"stop":["\n"]}));
    assert!(b.get("stream").is_none());
    let signed = sign_request(
        &AwsCredentials::new(AK, SK),
        &SigningRequest {
            method: "POST",
            url: &http.url,
            headers: &[("content-type".into(), "application/json".into()), ("x-amzn-sagemaker-inference-component".into(), "comp-1".into())],
            body: http.body.as_ref().unwrap(),
            region: "us-west-2",
            service: "sagemaker",
            time: now(),
            include_content_sha256: false,
        },
    )
    .unwrap();
    let auth = http.header_value("authorization").unwrap();
    assert_eq!(auth, signed.headers.iter().find(|(k, _)| k == "authorization").unwrap().1);
    assert!(auth.contains("Credential=AKIDEXAMPLE/20250102/us-west-2/sagemaker/aws4_request, SignedHeaders=content-type;host;x-amz-date;x-amzn-sagemaker-inference-component,"));
}

#[tokio::test]
async fn sagemaker_tgi_object_response_and_errors() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"generation":"plain text"})));
    mock.push(MockResponse::json(424, json!({"ErrorCode":"X","OriginalStatusCode":500,"OriginalMessage":"CUDA out of memory","LogStreamArn":"arn"})).with_header("x-amzn-errortype", "ModelError"));
    mock.push(MockResponse::json(400, json!({"Message":"Input is too long for requested model"})).with_header("x-amzn-errortype", "ValidationError"));
    mock.push(MockResponse::json(429, json!({"Message":"warming"})).with_header("x-amzn-errortype", "ModelNotReadyException"));
    mock.push(MockResponse::json(403, json!({"message":"denied"})).with_header("x-amzn-errortype", "AccessDeniedException"));
    let m = SageMakerCompletion::new(smcfg(&mock).build().unwrap());
    assert_eq!(m.generate(req("x"), &ctx()).await.unwrap().message.text(), "plain text");
    let e = m.generate(req("x"), &ctx()).await.unwrap_err();
    assert!(matches!(&e, NexuraError::ProviderServer { provider, status: 424, .. } if provider == "sagemaker"), "{e:?}");
    assert!(e.to_string().contains("CUDA out of memory"));
    assert!(matches!(m.generate(req("x"), &ctx()).await.unwrap_err(), NexuraError::ProviderContextLength { .. }));
    assert!(matches!(m.generate(req("x"), &ctx()).await.unwrap_err(), NexuraError::ProviderRateLimited { .. }));
    assert!(matches!(m.generate(req("x"), &ctx()).await.unwrap_err(), NexuraError::ProviderAuth { .. }));
}

#[tokio::test]
async fn sagemaker_tgi_stream_splits_records_across_parts_and_utf8() {
    let mock = MockTransport::new();
    let r1 = json!({"token":{"id":1,"text":"Héllo","logprob":-0.1,"special":false},"generated_text":null,"details":null}).to_string();
    let r2 = json!({"token":{"id":2,"text":" wörld","special":false},"generated_text":null,"details":null}).to_string();
    let r3 = json!({"token":{"id":3,"text":"</s>","special":true},"generated_text":"Héllo wörld","details":{"finish_reason":"eos_token","generated_tokens":3}}).to_string();
    // Record 1 is SSE-framed and cut in the middle of the multi-byte "é"; record 2 is bare and cut mid-key.
    let b1 = format!("data:{r1}\n\n").into_bytes();
    let cut = b1.iter().position(|b| *b == 0xC3).unwrap() + 1;
    let b2 = format!("{r2}\n").into_bytes();
    let b3 = format!("data:{r3}\n\n").into_bytes();
    mock.push(stream_resp(vec![part(&b1[..cut]), part(&b1[cut..]), part(&b2[..10]), part(&b2[10..]), part(&b3)]));
    let m = SageMakerCompletion::new(smcfg(&mock).build().unwrap());
    let stream = m.stream(req("hi"), &ctx()).await.unwrap();
    let deltas: Vec<StreamDelta> = stream.map(|d| d.unwrap()).collect().await;
    let text: String = deltas.iter().filter_map(|d| if let StreamDelta::TextDelta { text } = d { Some(text.as_str()) } else { None }).collect();
    assert_eq!(text, "Héllo wörld", "special tokens are not emitted");
    assert!(matches!(deltas.last(), Some(StreamDelta::Finish { reason: Some(r), .. }) if r == "stop"));
    assert!(deltas.iter().any(|d| matches!(d, StreamDelta::Usage { usage } if usage.completion_tokens == Some(3))));
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-endpoint/invocations-response-stream");
    assert_eq!(http.json_body().unwrap()["stream"], true);
}

#[tokio::test]
async fn sagemaker_stream_errors() {
    let mock = MockTransport::new();
    let exc = encode_message(&[(":message-type", "exception"), (":exception-type", "ModelStreamError"), (":content-type", "application/json")], br#"{"Message":"stream broke","ErrorCode":"StreamBroken"}"#);
    mock.push(stream_resp(vec![part(br#"data:{"token":{"text":"a"}}"#), exc]));
    let inband = br#"{"error":"Request failed during generation: Server error: CUDA error","error_type":"generation"}"#;
    mock.push(stream_resp(vec![part(inband)]));
    mock.push(stream_resp(vec![part(br#"{"token":{"text":"abc"#)]));
    let m = SageMakerCompletion::new(smcfg(&mock).build().unwrap());
    let mut items: Vec<_> = m.stream(req("x"), &ctx()).await.unwrap().collect().await;
    let err = items.pop().unwrap().unwrap_err();
    assert!(matches!(&err, NexuraError::ProviderServer { .. }), "{err:?}");
    assert!(err.to_string().contains("StreamBroken"));
    let items: Vec<_> = m.stream(req("x"), &ctx()).await.unwrap().collect().await;
    assert!(matches!(items.last().unwrap(), Err(NexuraError::ProviderServer { status: 500, .. })));
    let items: Vec<_> = m.stream(req("x"), &ctx()).await.unwrap().collect().await;
    assert!(items.last().unwrap().is_err(), "an unfinished record at EOF is an error");
}

#[test]
fn record_buffer_handles_framing_and_partial_records() {
    let mut b = RecordBuffer::new();
    assert!(b.feed(b"data: {\"a\":").is_empty());
    let got = b.feed(b"1}\n\ndata: {\"b\":2}\n\n[DONE]\n");
    assert_eq!(got, vec![json!({"a":1}), json!({"b":2})]);
    b.finish().unwrap();
    let mut b = RecordBuffer::new();
    b.feed(b"{\"a\":");
    assert!(b.finish().is_err());
    let mut b = RecordBuffer::new();
    assert_eq!(b.feed(b"{\"x\":1}{\"y\":2}"), vec![json!({"x":1}), json!({"y":2})]);
}

#[tokio::test]
async fn sagemaker_chat_generate_drops_model_and_parses_openai_response() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"c1","object":"chat.completion","model":"tgi","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}),
    ));
    let m = SageMakerChat::new(smcfg(&mock).inference_component("ic").build().unwrap(), None);
    assert_eq!(m.model_id(), "sagemaker_chat:my-endpoint");
    let mut r = req("hi");
    r.max_tokens = Some(50);
    let out = m.generate(r, &ctx()).await.unwrap();
    assert_eq!(out.message.text(), "hello");
    assert_eq!(out.usage.unwrap().total_tokens, Some(4));
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-endpoint/invocations");
    assert_eq!(http.header_value("x-amzn-sagemaker-inference-component"), Some("ic"));
    assert!(http.header_value("authorization").unwrap().starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20250102/us-west-2/sagemaker/aws4_request"));
    let b: Value = http.json_body().unwrap();
    assert!(b.get("model").is_none());
    assert_eq!(b["messages"], json!([{"role":"user","content":"hi"}]));
    assert_eq!(b["max_tokens"], 50);
}

#[tokio::test]
async fn sagemaker_chat_hf_model_name_and_extra_headers() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"id":"c","choices":[{"index":0,"message":{"role":"assistant","content":"x"},"finish_reason":"stop"}]})));
    let m = SageMakerChat::new(smcfg(&mock).build().unwrap(), Some("meta-llama/Llama-3-8B".into()));
    let mut r = req("hi");
    r.extra_headers.insert("X-Amzn-SageMaker-Custom-Attributes".into(), "trace-1".into());
    m.generate(r, &ctx()).await.unwrap();
    let http = mock.last_request().unwrap();
    assert_eq!(http.json_body().unwrap()["model"], "meta-llama/Llama-3-8B");
    assert_eq!(http.header_value("x-amzn-sagemaker-custom-attributes"), Some("trace-1"));
}

#[tokio::test]
async fn sagemaker_chat_streams_event_stream_as_openai_sse() {
    let mock = MockTransport::new();
    let c1 = json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"}}]}).to_string();
    let c2 = json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}).to_string();
    let s = format!("data:{c1}\n\ndata:{c2}\n\ndata:[DONE]\n\n").into_bytes();
    let cut = s.len() / 3;
    let cut2 = 2 * s.len() / 3;
    mock.push(stream_resp(vec![part(&s[..cut]), part(&s[cut..cut2]), part(&s[cut2..])]));
    let m = SageMakerChat::new(smcfg(&mock).build().unwrap(), None);
    let resp = collect_stream(m.stream(req("hi"), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.message.text(), "Hello");
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-endpoint/invocations-response-stream");
    assert_eq!(http.json_body().unwrap()["stream"], true);
}

#[tokio::test]
async fn sagemaker_chat_error_mapping() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(424, json!({"OriginalMessage":"boom","OriginalStatusCode":500})).with_header("x-amzn-errortype", "ModelError"));
    mock.push(MockResponse::json(403, json!({"message":"expired"})).with_header("x-amzn-errortype", "ExpiredTokenException"));
    let m = SageMakerChat::new(smcfg(&mock).build().unwrap(), None);
    let e = m.generate(req("x"), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderServer { status: 424, .. }), "{e:?}");
    assert!(matches!(m.generate(req("x"), &ctx()).await.unwrap_err(), NexuraError::ProviderAuth { .. }));
}

#[tokio::test]
async fn sagemaker_embeddings_flavours() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!([[0.1, 0.2], [0.3, 0.4]])));
    mock.push(MockResponse::json(200, json!([0.5, 0.6])));
    let m = SageMakerEmbeddings::new(smcfg(&mock).build().unwrap());
    let r = m.embed(&["a".into(), "b".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, vec![vec![0.1f32, 0.2], vec![0.3, 0.4]]);
    assert!(r.usage.is_none());
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-endpoint/invocations");
    assert_eq!(http.json_body().unwrap(), json!({"inputs":["a","b"]}));
    let r = m.embed(&["solo".into()], EmbedPurpose::Query, &ctx()).await.unwrap();
    assert_eq!(r.vectors, vec![vec![0.5f32, 0.6]], "flat TEI answer for one input");

    let c = SageMakerConfig::builder("cohere-embed-endpoint").no_env().region("us-west-2").credentials(AwsCredentials::new(AK, SK)).transport(mock.clone().arc()).build().unwrap();
    mock.push(MockResponse::json(200, json!({"embeddings":{"float":[[1.0],[2.0]]}})));
    let m = SageMakerEmbeddings::new(c);
    m.embed(&["a".into(), "b".into()], EmbedPurpose::Query, &ctx()).await.unwrap();
    assert_eq!(mock.last_request().unwrap().json_body().unwrap(), json!({"texts":["a","b"],"input_type":"search_query","embedding_types":["float"]}));

    let m = SageMakerEmbeddings::new(smcfg(&mock).build().unwrap()).with_flavor(EmbeddingFlavor::OpenAi).with_max_batch(1);
    mock.push(MockResponse::json(200, json!({"data":[{"index":0,"embedding":[7.0]}]})));
    mock.push(MockResponse::json(200, json!({"data":[{"index":0,"embedding":[8.0]}]})));
    let r = m.embed(&["x".into(), "y".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, vec![vec![7.0f32], vec![8.0]]);
    assert_eq!(mock.last_request().unwrap().json_body().unwrap(), json!({"input":["y"]}));

    mock.push(MockResponse::json(200, json!([[1.0]])));
    let m = SageMakerEmbeddings::new(smcfg(&mock).build().unwrap());
    assert!(m.embed(&["a".into(), "b".into()], EmbedPurpose::Document, &ctx()).await.is_err(), "count mismatch");
}

#[test]
fn sagemaker_config_resolution() {
    let env = |n: &str| match n {
        "AWS_ACCESS_KEY_ID" => Some("AK".to_string()),
        "AWS_SECRET_ACCESS_KEY" => Some("SK".to_string()),
        "AWS_BEARER_TOKEN_BEDROCK" => Some("ignored".to_string()),
        "AWS_REGION_NAME" => Some("cn-north-1".to_string()),
        _ => None,
    };
    let c = SageMakerConfig::builder("ep").env_lookup(env).build().unwrap();
    assert_eq!(c.base_url, "https://runtime.sagemaker.cn-north-1.amazonaws.com.cn");
    assert!(c.credentials.is_some());
    assert_eq!(c.invocations_url(true), "https://runtime.sagemaker.cn-north-1.amazonaws.com.cn/endpoints/ep/invocations-response-stream");
    assert!(SageMakerConfig::builder("ep").no_env().region("us-east-1").build().is_err(), "no credentials");
    assert!(SageMakerConfig::builder("ep").no_env().credentials(AwsCredentials::new("a", "b")).build().is_err(), "no region");
    assert!(SageMakerConfig::builder(" ").no_env().no_auth().region("r").build().is_err());
    assert!(!format!("{c:?}").contains("SK"));
}

// ---------------------------------------------------------------- bounded embedding concurrency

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

fn peak(dt: &DelayedTransport) -> usize {
    dt.peak.load(std::sync::atomic::Ordering::SeqCst)
}

fn cohere_on(dt: &std::sync::Arc<DelayedTransport>) -> BedrockEmbeddings {
    let c = BedrockConfig::builder("cohere.embed-english-v3").no_env().region("us-east-1").credentials(AwsCredentials::new(AK, SK)).clock(now).transport(dt.clone()).build().unwrap();
    BedrockEmbeddings::new(c).unwrap()
}

/// `n` vectors all equal to `[v]`.
fn cohere_page(n: usize, v: f64) -> MockResponse {
    MockResponse::json(200, json!({"embeddings": {"float": vec![vec![v]; n]}}))
}

#[tokio::test]
async fn bedrock_cohere_batches_run_concurrently_in_input_order() {
    let dt = std::sync::Arc::new(DelayedTransport::default());
    for i in 0..4 {
        dt.inner.push(cohere_page(96, i as f64));
    }
    dt.inner.push(cohere_page(1, 4.0));
    let texts: Vec<String> = (0..4 * 96 + 1).map(|i| format!("t{i}")).collect();
    let r = cohere_on(&dt).embed(&texts, EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors.len(), texts.len());
    for (i, v) in r.vectors.iter().enumerate() {
        assert_eq!(v[0], (i / 96) as f32, "vector {i}");
    }
    let reqs = dt.inner.requests();
    assert_eq!(reqs.len(), 5);
    let mut sizes: Vec<usize> = reqs.iter().map(|q| q.json_body().unwrap()["texts"].as_array().unwrap().len()).collect();
    sizes.sort_unstable();
    assert_eq!(sizes, vec![1, 96, 96, 96, 96]);
    assert_eq!(peak(&dt), 4);
}

#[tokio::test]
async fn bedrock_cohere_sequential_and_first_error_wins() {
    let dt = std::sync::Arc::new(DelayedTransport::default());
    dt.inner.push(cohere_page(96, 0.0));
    dt.inner.push(cohere_page(1, 1.0));
    let texts: Vec<String> = (0..97).map(|i| format!("t{i}")).collect();
    cohere_on(&dt).with_max_concurrency(0).embed(&texts, EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(peak(&dt), 1);

    // batch 3 (500) finishes before batch 1 (429); the earlier batch's error is returned
    let dt = std::sync::Arc::new(DelayedTransport::default());
    dt.inner.push(cohere_page(96, 0.0));
    dt.inner.push(MockResponse::json(429, json!({"message": "slow down"})));
    dt.inner.push(cohere_page(96, 2.0));
    dt.inner.push(MockResponse::json(500, json!({"message": "boom"})));
    let texts: Vec<String> = (0..4 * 96).map(|i| format!("t{i}")).collect();
    let err = cohere_on(&dt).embed(&texts, EmbedPurpose::Document, &ctx()).await.unwrap_err();
    assert!(matches!(err, NexuraError::ProviderRateLimited { .. }), "{err:?}");
}

#[tokio::test]
async fn bedrock_titan_concurrency_is_configurable() {
    let dt = std::sync::Arc::new(DelayedTransport::default());
    for i in 0..3 {
        dt.inner.push(MockResponse::json(200, json!({"embedding": [i as f64], "inputTextTokenCount": 1})));
    }
    let c = BedrockConfig::builder("amazon.titan-embed-text-v2:0").no_env().region("us-east-1").credentials(AwsCredentials::new(AK, SK)).clock(now).transport(dt.clone()).build().unwrap();
    let m = BedrockEmbeddings::new(c).unwrap().with_max_concurrency(1);
    let r = m.embed(&["a".into(), "b".into(), "c".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, vec![vec![0.0], vec![1.0], vec![2.0]]);
    assert_eq!(peak(&dt), 1);
}

#[tokio::test]
async fn sagemaker_batches_run_concurrently_in_input_order() {
    let dt = std::sync::Arc::new(DelayedTransport::default());
    for i in 0..5 {
        dt.inner.push(MockResponse::json(200, json!([[i as f64]])));
    }
    let c = SageMakerConfig::builder("my-endpoint").no_env().region("us-west-2").credentials(AwsCredentials::new(AK, SK)).clock(now).transport(dt.clone()).build().unwrap();
    let texts: Vec<String> = (0..5).map(|i| format!("t{i}")).collect();
    let m = SageMakerEmbeddings::new(c).with_max_batch(1);
    let r = m.embed(&texts, EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, (0..5).map(|i| vec![i as f32]).collect::<Vec<_>>());
    assert_eq!(dt.inner.requests().len(), 5);
    assert_eq!(peak(&dt), 4);

    let dt = std::sync::Arc::new(DelayedTransport::default());
    dt.inner.push(MockResponse::json(200, json!([[0.0]])));
    dt.inner.push(MockResponse::json(200, json!([[1.0]])));
    let c = SageMakerConfig::builder("my-endpoint").no_env().region("us-west-2").credentials(AwsCredentials::new(AK, SK)).clock(now).transport(dt.clone()).build().unwrap();
    let r = SageMakerEmbeddings::new(c).with_max_batch(1).with_max_concurrency(1).embed(&texts[..2], EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, vec![vec![0.0], vec![1.0]]);
    assert_eq!(peak(&dt), 1);
}
