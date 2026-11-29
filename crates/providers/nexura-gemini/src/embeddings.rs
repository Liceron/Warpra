//! [`GeminiEmbeddings`]: [`EmbeddingModel`] for AI Studio (`:batchEmbedContents`) and Vertex AI
//! (`:predict`).
//!
//! * AI Studio: <https://ai.google.dev/api/embeddings#method:-models.batchembedcontents>
//! * Vertex AI: <https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/text-embeddings-api>

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::DynTransport;
use nexura_core::message::Usage;
use nexura_core::model::{EmbedPurpose, EmbeddingModel, EmbeddingResult};
use serde_json::{Value, json};

use crate::config::{GeminiClient, GeminiConfig};

/// Documented per-request cap of `batchEmbedContents`.
const STUDIO_MAX_BATCH: usize = 100;

/// Default number of embedding requests in flight at once (see
/// [`GeminiEmbeddings::with_max_concurrency`]).
pub const DEFAULT_MAX_CONCURRENCY: usize = 4;

fn task_type(p: EmbedPurpose) -> &'static str {
    match p {
        EmbedPurpose::Document => "RETRIEVAL_DOCUMENT",
        EmbedPurpose::Query => "RETRIEVAL_QUERY",
    }
}

/// Gemini / Vertex embedding model.
#[derive(Clone)]
pub struct GeminiEmbeddings {
    model: String,
    model_id: String,
    client: GeminiClient,
    dimensions: Option<usize>,
    max_batch: usize,
    max_concurrency: usize,
}

impl std::fmt::Debug for GeminiEmbeddings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiEmbeddings").field("model_id", &self.model_id).finish_non_exhaustive()
    }
}

impl GeminiEmbeddings {
    /// Create an embedding model (e.g. `gemini-embedding-001`).
    pub fn new(model: impl Into<String>, config: GeminiConfig, transport: DynTransport) -> Result<Self> {
        let model = model.into();
        if model.trim().is_empty() {
            return Err(NexuraError::Config("embedding model name is empty".into()));
        }
        // Vertex: gemini-embedding-001 accepts one text per request, other models up to five.
        let max_batch = if !config.is_vertex() {
            STUDIO_MAX_BATCH
        } else if model.contains("gemini-embedding") {
            1
        } else {
            5
        };
        Ok(Self {
            model_id: format!("{}:{model}", config.provider()),
            model,
            client: GeminiClient::new(config, transport),
            dimensions: None,
            max_batch,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
        })
    }

    /// AI Studio embeddings using `GEMINI_API_KEY` / `GOOGLE_API_KEY`.
    pub fn from_env(model: impl Into<String>, transport: DynTransport) -> Result<Self> {
        Self::new(model, GeminiConfig::from_env()?, transport)
    }

    /// Truncate output vectors to `n` dimensions (`outputDimensionality`).
    pub fn with_dimensions(mut self, n: usize) -> Self {
        self.dimensions = Some(n);
        self
    }

    /// Override how many texts go into one HTTP request.
    pub fn with_max_batch(mut self, n: usize) -> Self {
        self.max_batch = n.max(1);
        self
    }

    /// Requests in flight at once when a call spans several requests (minimum 1; default
    /// [`DEFAULT_MAX_CONCURRENCY`]). Vertex `gemini-embedding-*` takes one text per request, so this
    /// is the main ingest speed-up there. `1` sends them one after another; request count, inputs
    /// per request and output order do not depend on it, and the first failing request (in input
    /// order) fails the call.
    pub fn with_max_concurrency(mut self, n: usize) -> Self {
        self.max_concurrency = n.max(1);
        self
    }

    fn bad(&self, msg: &str) -> NexuraError {
        NexuraError::ProviderResponse { provider: self.client.config.provider().into(), message: msg.into() }
    }

    fn vectors_from(&self, items: &[Value], pick: impl Fn(&Value) -> Option<&Value>) -> Result<Vec<Vec<f32>>> {
        items
            .iter()
            .map(|item| {
                let vals = pick(item).and_then(Value::as_array).ok_or_else(|| self.bad("malformed embedding response"))?;
                vals.iter().map(|x| x.as_f64().map(|f| f as f32).ok_or_else(|| self.bad("non-numeric embedding value"))).collect()
            })
            .collect()
    }
}

#[async_trait]
impl EmbeddingModel for GeminiEmbeddings {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> Option<usize> {
        self.dimensions
    }

    async fn embed(&self, texts: &[String], purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        let vertex = self.client.config.is_vertex();
        // up to `max_concurrency` requests in flight; `buffered` yields results in input order
        let futs: Vec<_> = texts
            .chunks(self.max_batch)
            .map(|chunk| async move {
                // token count of this request (`None` when any prediction lacks one)
                let mut tokens: Option<u64> = Some(0);
                let none = Default::default();
                let (url, body) = if vertex {
                    let instances: Vec<Value> = chunk.iter().map(|t| json!({"content": t, "task_type": task_type(purpose)})).collect();
                    let mut body = json!({"instances": instances});
                    if let Some(d) = self.dimensions {
                        body["parameters"] = json!({"outputDimensionality": d});
                    }
                    (self.client.config.model_url(&self.model, "predict"), body)
                } else {
                    let resource = GeminiConfig::model_resource(&self.model);
                    let reqs: Vec<Value> = chunk
                        .iter()
                        .map(|t| {
                            let mut r = json!({"model": resource, "content": {"parts": [{"text": t}]}, "taskType": task_type(purpose)});
                            if let Some(d) = self.dimensions {
                                r["outputDimensionality"] = json!(d);
                            }
                            r
                        })
                        .collect();
                    (self.client.config.model_url(&self.model, "batchEmbedContents"), json!({"requests": reqs}))
                };
                let resp = self.client.post_json(url, &body, &none, None, false, ctx).await?;
                let data = resp.json().await.map_err(|_| self.bad("malformed embedding response"))?;
                let got = if vertex {
                    let preds = data.get("predictions").and_then(Value::as_array).ok_or_else(|| self.bad("malformed embedding response"))?;
                    for p in preds {
                        match p.pointer("/embeddings/statistics/token_count").and_then(Value::as_u64) {
                            Some(c) => tokens = tokens.map(|t| t + c),
                            None => tokens = None,
                        }
                    }
                    self.vectors_from(preds, |p| p.pointer("/embeddings/values"))?
                } else {
                    let embs = data.get("embeddings").and_then(Value::as_array).ok_or_else(|| self.bad("malformed embedding response"))?;
                    self.vectors_from(embs, |e| e.get("values"))?
                };
                if got.len() != chunk.len() {
                    return Err(self.bad(&format!("expected {} embeddings, got {}", chunk.len(), got.len())));
                }
                Ok((got, tokens))
            })
            .collect();
        let pages: Vec<_> = futures::stream::iter(futs).buffered(self.max_concurrency).try_collect().await?;
        let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
        let mut tokens: Option<u64> = Some(0);
        for (got, t) in pages {
            vectors.extend(got);
            tokens = tokens.zip(t).map(|(a, b)| a + b);
        }
        // batchEmbedContents reports no token counts: usage stays unknown, never estimated.
        let usage = if vertex && !texts.is_empty() {
            tokens.map(|t| Usage { prompt_tokens: Some(t), total_tokens: Some(t), ..Default::default() })
        } else {
            None
        };
        Ok(EmbeddingResult { vectors, usage, model: Some(self.model.clone()) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::StaticTokenProvider;
    use nexura_core::http::{MockResponse, MockTransport};
    use std::sync::Arc;

    fn ctx() -> ExecutionContext {
        ExecutionContext::new()
    }

    #[tokio::test]
    async fn studio_batch_embed_request_and_response() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"embeddings": [{"values": [0.1, 0.2]}, {"values": [0.3, 0.4]}]})));
        let m = GeminiEmbeddings::new("gemini-embedding-001", GeminiConfig::api_key("K"), mock.clone().arc()).unwrap().with_dimensions(2);
        assert_eq!(m.dimensions(), Some(2));
        assert_eq!(m.model_id(), "gemini:gemini-embedding-001");
        let r = m.embed(&["a".into(), "b".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
        assert_eq!(r.vectors, vec![vec![0.1f32, 0.2], vec![0.3, 0.4]]);
        assert!(r.usage.is_none(), "no token counts reported");
        let sent = mock.last_request().unwrap();
        assert_eq!(sent.url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents");
        assert_eq!(sent.header_value("x-goog-api-key"), Some("K"));
        assert_eq!(
            sent.json_body().unwrap(),
            json!({"requests": [
                {"model": "models/gemini-embedding-001", "content": {"parts": [{"text": "a"}]}, "taskType": "RETRIEVAL_DOCUMENT", "outputDimensionality": 2},
                {"model": "models/gemini-embedding-001", "content": {"parts": [{"text": "b"}]}, "taskType": "RETRIEVAL_DOCUMENT", "outputDimensionality": 2}
            ]})
        );
    }

    #[tokio::test]
    async fn studio_query_purpose_and_chunking() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"embeddings": [{"values": [1.0]}]})));
        mock.push(MockResponse::json(200, json!({"embeddings": [{"values": [2.0]}]})));
        let m = GeminiEmbeddings::new("text-embedding-004", GeminiConfig::api_key("K"), mock.clone().arc()).unwrap().with_max_batch(1);
        let v = m.embed(&["x".into(), "y".into()], EmbedPurpose::Query, &ctx()).await.unwrap();
        assert_eq!(v.vectors, vec![vec![1.0f32], vec![2.0]]);
        let reqs = mock.requests();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].json_body().unwrap()["requests"][0]["taskType"], "RETRIEVAL_QUERY");
    }

    #[tokio::test]
    async fn embed_query_and_empty_input() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"embeddings": [{"values": [0.5]}]})));
        let m = GeminiEmbeddings::new("e", GeminiConfig::api_key("K"), mock.clone().arc()).unwrap();
        assert_eq!(m.embed_query("q", &ctx()).await.unwrap(), vec![0.5f32]);
        let r = m.embed(&[], EmbedPurpose::Document, &ctx()).await.unwrap();
        assert!(r.vectors.is_empty());
        assert_eq!(mock.requests().len(), 1);
    }

    #[tokio::test]
    async fn count_mismatch_and_http_error() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"embeddings": []})));
        let m = GeminiEmbeddings::new("e", GeminiConfig::api_key("K"), mock.clone().arc()).unwrap();
        assert!(matches!(m.embed(&["a".into()], EmbedPurpose::Document, &ctx()).await, Err(NexuraError::ProviderResponse { .. })));
        mock.push(MockResponse::json(429, json!({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "x"}})));
        assert!(matches!(m.embed(&["a".into()], EmbedPurpose::Document, &ctx()).await, Err(NexuraError::ProviderRateLimited { .. })));
    }

    #[tokio::test]
    async fn vertex_predict_request_and_usage() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"predictions": [{"embeddings": {"values": [0.1, 0.2], "statistics": {"truncated": false, "token_count": 4}}}]})));
        mock.push(MockResponse::json(200, json!({"predictions": [{"embeddings": {"values": [0.3, 0.4], "statistics": {"truncated": false, "token_count": 6}}}]})));
        let cfg = GeminiConfig::vertex("p", "us-central1", Arc::new(StaticTokenProvider::new("T")));
        let m = GeminiEmbeddings::new("gemini-embedding-001", cfg, mock.clone().arc()).unwrap().with_dimensions(2);
        let r = m.embed(&["a".into(), "b".into()], EmbedPurpose::Document, &ctx()).await.unwrap();
        assert_eq!(r.vectors, vec![vec![0.1f32, 0.2], vec![0.3, 0.4]]);
        let u = r.usage.unwrap();
        assert_eq!((u.prompt_tokens, u.total_tokens), (Some(10), Some(10)));
        let reqs = mock.requests();
        assert_eq!(reqs.len(), 2, "gemini-embedding-001 takes one text per Vertex request");
        assert_eq!(
            reqs[0].url,
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/publishers/google/models/gemini-embedding-001:predict"
        );
        assert_eq!(reqs[0].header_value("authorization"), Some("Bearer T"));
        assert_eq!(
            reqs[0].json_body().unwrap(),
            json!({"instances": [{"content": "a", "task_type": "RETRIEVAL_DOCUMENT"}], "parameters": {"outputDimensionality": 2}})
        );
    }

    #[tokio::test]
    async fn vertex_batches_for_other_models_and_unknown_usage() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"predictions": [{"embeddings": {"values": [1.0]}}, {"embeddings": {"values": [2.0]}}]})));
        let cfg = GeminiConfig::vertex("p", "global", Arc::new(StaticTokenProvider::new("T")));
        let m = GeminiEmbeddings::new("text-embedding-005", cfg, mock.clone().arc()).unwrap();
        let r = m.embed(&["a".into(), "b".into()], EmbedPurpose::Query, &ctx()).await.unwrap();
        assert_eq!(mock.requests().len(), 1);
        assert!(r.usage.is_none());
        let body = mock.last_request().unwrap().json_body().unwrap();
        assert_eq!(body["instances"][1]["task_type"], "RETRIEVAL_QUERY");
        assert!(body.get("parameters").is_none());
    }

    /// Serves scripted responses in request order (via an inner [`MockTransport`]), then sleeps
    /// less for every later request so later batches finish first; records the peak in flight.
    #[derive(Default)]
    struct DelayedTransport {
        inner: MockTransport,
        issued: std::sync::atomic::AtomicU64,
        in_flight: std::sync::atomic::AtomicUsize,
        peak: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl nexura_core::http::HttpTransport for DelayedTransport {
        async fn send(&self, req: nexura_core::http::HttpRequest) -> Result<nexura_core::http::HttpResponse> {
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

    fn vertex_pred(v: f64, tokens: Option<u64>) -> MockResponse {
        let mut e = json!({"values": [v]});
        if let Some(t) = tokens {
            e["statistics"] = json!({"token_count": t});
        }
        MockResponse::json(200, json!({"predictions": [{"embeddings": e}]}))
    }

    fn vertex_on(dt: &Arc<DelayedTransport>) -> GeminiEmbeddings {
        let cfg = GeminiConfig::vertex("p", "us-central1", Arc::new(StaticTokenProvider::new("T")));
        GeminiEmbeddings::new("gemini-embedding-001", cfg, dt.clone()).unwrap()
    }

    fn five() -> Vec<String> {
        (0..5).map(|i| format!("t{i}")).collect()
    }

    #[tokio::test]
    async fn vertex_requests_run_concurrently_in_input_order() {
        let dt = Arc::new(DelayedTransport::default());
        for i in 0..5 {
            dt.inner.push(vertex_pred(i as f64, Some(i + 1)));
        }
        let r = vertex_on(&dt).embed(&five(), EmbedPurpose::Document, &ctx()).await.unwrap();
        assert_eq!(r.vectors, (0..5).map(|i| vec![i as f32]).collect::<Vec<_>>());
        assert_eq!(r.usage.unwrap().prompt_tokens, Some(15));
        let reqs = dt.inner.requests();
        assert_eq!(reqs.len(), 5, "one text per gemini-embedding Vertex request");
        assert_eq!(dt.peak.load(std::sync::atomic::Ordering::SeqCst), DEFAULT_MAX_CONCURRENCY);

        // a request without token counts makes the total unknown, whatever its position
        let dt = Arc::new(DelayedTransport::default());
        for i in 0..5 {
            dt.inner.push(vertex_pred(i as f64, (i != 3).then_some(1)));
        }
        assert!(vertex_on(&dt).embed(&five(), EmbedPurpose::Document, &ctx()).await.unwrap().usage.is_none());
    }

    #[tokio::test]
    async fn vertex_sequential_and_first_error_wins() {
        let dt = Arc::new(DelayedTransport::default());
        for i in 0..3 {
            dt.inner.push(vertex_pred(i as f64, None));
        }
        let r = vertex_on(&dt).with_max_concurrency(0).embed(&five()[..3], EmbedPurpose::Document, &ctx()).await.unwrap();
        assert_eq!(r.vectors, vec![vec![0.0], vec![1.0], vec![2.0]]);
        assert_eq!(dt.peak.load(std::sync::atomic::Ordering::SeqCst), 1);

        // request 3 (500) finishes before request 1 (429); the earlier one's error is returned
        let dt = Arc::new(DelayedTransport::default());
        dt.inner.push(vertex_pred(0.0, None));
        dt.inner.push(MockResponse::json(429, json!({"error": {"code": 429, "message": "slow", "status": "RESOURCE_EXHAUSTED"}})));
        dt.inner.push(vertex_pred(2.0, None));
        dt.inner.push(MockResponse::json(500, json!({"error": {"code": 500, "message": "boom", "status": "INTERNAL"}})));
        let err = vertex_on(&dt).embed(&five()[..4], EmbedPurpose::Document, &ctx()).await.unwrap_err();
        assert!(matches!(err, NexuraError::ProviderRateLimited { .. }), "{err:?}");
    }
}
