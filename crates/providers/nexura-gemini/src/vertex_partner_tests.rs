//! Tests for Vertex MaaS chat, Discovery Engine rerank, multimodal embeddings and the token adapter.

use std::sync::Arc;

use nexura_core::context::ExecutionContext;
use nexura_core::error::NexuraError;
use nexura_core::http::{MockResponse, MockTransport};
use nexura_core::message::Message;
use nexura_core::model::{ChatModel, EmbedPurpose, EmbeddingModel, GenerationRequest, collect_stream};
use nexura_core::rerank::{RerankModel, RerankRequest};
use serde_json::{Value, json};

use crate::auth::StaticTokenProvider;
use crate::{GeminiConfig, MediaSource, MultimodalInput, VertexMaasChat, VertexMultimodalEmbeddings, VertexRerank, is_openapi_maas_model, vertex_token_source};

fn vcfg(loc: &str) -> GeminiConfig {
    GeminiConfig::vertex("proj-1", loc, Arc::new(StaticTokenProvider::new("ya29.tok")))
}

fn ctx() -> ExecutionContext {
    ExecutionContext::new()
}

fn req() -> GenerationRequest {
    let mut r = GenerationRequest::new(vec![Message::user("hi")]);
    r.max_tokens = Some(32);
    r
}

#[test]
fn maas_prefix_routing() {
    for m in ["meta/llama-3.3-70b-instruct-maas", "deepseek-ai/deepseek-r1-0528-maas", "qwen/qwen3-235b-a22b-instruct-2507-maas", "openai/gpt-oss-120b-maas", "zai-org/glm-4.7-maas", "google/gemma-3-12b-it-maas", "vertex_ai/meta/llama-4-scout-17b-16e-instruct-maas"] {
        assert!(is_openapi_maas_model(m), "{m}");
    }
    for m in ["gemini-2.5-flash", "mistral-large@2411", "claude-sonnet-4-5", "openai/gpt-4o"] {
        assert!(!is_openapi_maas_model(m), "{m}");
    }
}

#[tokio::test]
async fn maas_generate_url_auth_body_and_response() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"c1","object":"chat.completion","model":"meta/llama-3.3-70b-instruct-maas","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],
               "usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}),
    ));
    let m = VertexMaasChat::new("meta/llama-3.3-70b-instruct-maas", vcfg("us-central1"), mock.clone().arc()).unwrap();
    assert_eq!(m.model_id(), "vertex_maas:meta/llama-3.3-70b-instruct-maas");
    let r = m.generate(req(), &ctx()).await.unwrap();
    assert_eq!(r.message.text(), "hello");
    assert_eq!(r.usage.unwrap().total_tokens, Some(6));
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://us-central1-aiplatform.googleapis.com/v1/projects/proj-1/locations/us-central1/endpoints/openapi/chat/completions");
    assert_eq!(http.header_value("authorization"), Some("Bearer ya29.tok"));
    let b: Value = http.json_body().unwrap();
    assert_eq!(b["model"], "meta/llama-3.3-70b-instruct-maas");
    assert_eq!(b["messages"], json!([{"role":"user","content":"hi"}]));
    assert_eq!(b["max_tokens"], 32);
}

#[tokio::test]
async fn maas_global_and_multiregion_hosts() {
    let mock = MockTransport::new();
    let m = VertexMaasChat::new("vertex_ai/openai/gpt-oss-120b-maas", vcfg("global"), mock.clone().arc()).unwrap();
    assert_eq!(m.base_url(), "https://aiplatform.googleapis.com/v1/projects/proj-1/locations/global/endpoints/openapi");
    let m = VertexMaasChat::new("meta/x", vcfg("us"), mock.arc()).unwrap();
    assert_eq!(m.base_url(), "https://aiplatform.us.rep.googleapis.com/v1/projects/proj-1/locations/us/endpoints/openapi");
}

#[tokio::test]
async fn maas_streams_sse() {
    let mock = MockTransport::new();
    let chunks = [
        json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"}}]}),
        json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}),
        json!({"id":"c","model":"m","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}),
    ];
    let strs: Vec<String> = chunks.iter().map(Value::to_string).collect();
    let mut pairs: Vec<(Option<&str>, &str)> = strs.iter().map(|s| (None, s.as_str())).collect();
    pairs.push((None, "[DONE]"));
    mock.push(MockResponse::sse(&pairs));
    let m = VertexMaasChat::new("meta/llama-3.3-70b-instruct-maas", vcfg("us-central1"), mock.clone().arc()).unwrap();
    let resp = collect_stream(m.stream(req(), &ctx()).await.unwrap()).await.unwrap();
    assert_eq!(resp.message.text(), "Hello");
    let b: Value = mock.last_request().unwrap().json_body().unwrap();
    assert_eq!(b["stream"], true);
}

#[tokio::test]
async fn maas_errors_and_config_validation() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(403, json!({"error":{"code":403,"message":"Permission denied on ya29.tok","status":"PERMISSION_DENIED"}})));
    mock.push(MockResponse::json(429, json!({"error":{"code":429,"message":"quota","status":"RESOURCE_EXHAUSTED"}})));
    let m = VertexMaasChat::new("meta/x", vcfg("us-central1"), mock.clone().arc()).unwrap();
    let e = m.generate(req(), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderAuth { .. }), "{e:?}");
    assert!(!e.to_string().contains("ya29.tok"));
    let e = m.generate(req(), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderRateLimited { .. }), "{e:?}");
    assert!(VertexMaasChat::new("meta/x", GeminiConfig::api_key("k"), mock.clone().arc()).is_err());
    assert!(VertexMaasChat::new(" ", vcfg("global"), mock.arc()).is_err());
}

#[tokio::test]
async fn rerank_request_response_and_normalization() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(200, json!({"records":[{"id":"2","score":0.31},{"id":"0","score":0.9},{"id":"1","score":0.5},{"id":"9","score":0.99}]})));
    let m = VertexRerank::new("", vcfg("us-central1"), mock.clone().arc()).unwrap();
    assert_eq!(m.model_id(), "vertex:semantic-ranker-512@latest");
    let docs: Vec<String> = ["alpha", "beta", "gamma"].iter().map(|s| s.to_string()).collect();
    let r = m.rerank(RerankRequest::new("q", docs).with_top_n(2).with_return_documents(true), &ctx()).await.unwrap();
    let idx: Vec<usize> = r.results.iter().map(|h| h.index).collect();
    assert_eq!(idx, vec![0, 1], "sorted by score, out-of-range id 9 dropped, top_n applied");
    assert_eq!(r.results[0].document.as_deref(), Some("alpha"));
    assert!(r.usage.is_none() && r.search_units.is_none());
    let http = mock.last_request().unwrap();
    assert_eq!(http.url, "https://discoveryengine.googleapis.com/v1/projects/proj-1/locations/global/rankingConfigs/default_ranking_config:rank");
    assert_eq!(http.header_value("authorization"), Some("Bearer ya29.tok"));
    assert_eq!(http.header_value("x-goog-user-project"), Some("proj-1"));
    assert_eq!(
        http.json_body().unwrap(),
        json!({"model":"semantic-ranker-512@latest","query":"q","topN":2,"ignoreRecordDetailsInResponse":true,
               "records":[{"id":"0","content":"alpha"},{"id":"1","content":"beta"},{"id":"2","content":"gamma"}]})
    );
}

#[tokio::test]
async fn rerank_location_empty_docs_errors() {
    let mock = MockTransport::new();
    let m = VertexRerank::new("semantic-ranker-512@latest", vcfg("us-central1"), mock.clone().arc()).unwrap().with_ranking_location("us");
    let r = m.rerank(RerankRequest::new("q", vec![]), &ctx()).await.unwrap();
    assert!(r.results.is_empty());
    assert!(mock.requests().is_empty(), "no call for empty documents");
    assert!(m.rerank(RerankRequest::new(" ", vec!["a".into()]), &ctx()).await.is_err());
    mock.push(MockResponse::json(400, json!({"error":{"code":400,"message":"Each record needs a title or content","status":"INVALID_ARGUMENT"}})));
    let e = m.rerank(RerankRequest::new("q", vec!["a".into()]), &ctx()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ProviderClient { status: 400, .. }), "{e:?}");
    assert_eq!(mock.last_request().unwrap().url, "https://us-discoveryengine.googleapis.com/v1/projects/proj-1/locations/us/rankingConfigs/default_ranking_config:rank");
    assert!(VertexRerank::new("m", GeminiConfig::api_key("k"), mock.arc()).is_err());
}

#[tokio::test]
async fn multimodal_text_embeddings_one_instance_each_in_order() {
    let mock = MockTransport::new();
    for v in [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]] {
        mock.push(MockResponse::json(200, json!({"predictions":[{"textEmbedding": v}],"deployedModelId":"d"})));
    }
    let m = VertexMultimodalEmbeddings::new("multimodalembedding@001", vcfg("us-central1"), mock.clone().arc()).unwrap().with_dimension(256);
    assert_eq!(m.dimensions(), Some(256));
    let texts: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
    let r = m.embed(&texts, EmbedPurpose::Document, &ctx()).await.unwrap();
    assert_eq!(r.vectors, vec![vec![1.0f32, 0.0], vec![2.0, 0.0], vec![3.0, 0.0]]);
    let reqs = mock.requests();
    assert_eq!(reqs.len(), 3);
    assert_eq!(
        reqs[0].url,
        "https://us-central1-aiplatform.googleapis.com/v1/projects/proj-1/locations/us-central1/publishers/google/models/multimodalembedding@001:predict"
    );
    assert_eq!(reqs[0].json_body().unwrap(), json!({"instances":[{"text":"a"}],"parameters":{"dimension":256}}));
}

#[tokio::test]
async fn multimodal_image_and_video_response() {
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"predictions":[{"textEmbedding":[0.5],"imageEmbedding":[0.25],"videoEmbeddings":[{"startOffsetSec":0,"endOffsetSec":16,"embedding":[0.1,0.2]}]}]}),
    ));
    let m = VertexMultimodalEmbeddings::new("multimodalembedding@001", vcfg("us-central1"), mock.clone().arc()).unwrap();
    let input = MultimodalInput {
        text: Some("cat".into()),
        image: Some((MediaSource::Base64("QUJD".into()), Some("image/png".into()))),
        video: Some(MediaSource::Gcs("gs://b/v.mp4".into())),
    };
    let out = m.embed_input(&input, &ctx()).await.unwrap();
    assert_eq!(out.text, Some(vec![0.5]));
    assert_eq!(out.image, Some(vec![0.25]));
    assert_eq!(out.video[0].embedding, vec![0.1f32, 0.2]);
    assert_eq!(out.video[0].end_offset_sec, Some(16.0));
    assert_eq!(
        mock.last_request().unwrap().json_body().unwrap(),
        json!({"instances":[{"text":"cat","image":{"bytesBase64Encoded":"QUJD","mimeType":"image/png"},"video":{"gcsUri":"gs://b/v.mp4"}}]})
    );
    assert!(m.embed_input(&MultimodalInput::default(), &ctx()).await.is_err());
}

#[tokio::test]
async fn token_adapter_feeds_anthropic_vertex_mode() {
    use nexura_anthropic::{AnthropicChat, AnthropicConfig, VertexConfig};
    let mock = MockTransport::new();
    mock.push(MockResponse::json(
        200,
        json!({"id":"m","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}),
    ));
    let cfg = vcfg("us-east5");
    let src = vertex_token_source(cfg.token_provider().unwrap());
    let acfg = AnthropicConfig::builder("claude-sonnet-4-5").for_vertex().transport(mock.clone().arc()).build().unwrap();
    let chat = AnthropicChat::new_vertex(acfg, VertexConfig::new("proj-1", "us-east5", Arc::new(src)));
    let r = chat.generate(req(), &ctx()).await.unwrap();
    assert_eq!(r.message.text(), "ok");
    assert_eq!(mock.last_request().unwrap().header_value("authorization"), Some("Bearer ya29.tok"));
    assert!(GeminiConfig::api_key("k").token_provider().is_none());
}
