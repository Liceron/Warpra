//! Embeddings (`POST {base}/embeddings`).

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};
use nexura_core::http::DynTransport;
use nexura_core::{EmbedPurpose, EmbeddingModel, EmbeddingResult, ExecutionContext, NexuraError, Result, Usage};
use serde_json::{json, Map, Value};

use crate::client::{merge_extra, Client};
use crate::config::OpenAIConfig;
use crate::spec::ProviderSpec;
use crate::spec_config::SpecOptions;

/// An [`EmbeddingModel`] over an OpenAI-compatible `/embeddings` endpoint.
#[derive(Clone)]
pub struct OpenAIEmbeddings {
    client: Client,
    model: String,
    id: String,
    batch_size: usize,
    max_concurrency: usize,
    dimensions: Option<usize>,
    extra_body: Option<Map<String, Value>>,
}

impl OpenAIEmbeddings {
    /// Default number of inputs per request.
    pub const DEFAULT_BATCH_SIZE: usize = 256;

    /// Default number of batch requests in flight at once.
    pub const DEFAULT_MAX_CONCURRENCY: usize = 4;

    /// Create an embeddings client using the shared `reqwest` transport.
    pub fn new(config: OpenAIConfig, model: impl Into<String>) -> Self {
        let model = model.into();
        let id = format!("{}:{}", config.provider, model);
        Self { client: Client::new(config), model, id, batch_size: Self::DEFAULT_BATCH_SIZE, max_concurrency: Self::DEFAULT_MAX_CONCURRENCY, dimensions: None, extra_body: None }
    }

    /// Create an embeddings client for a catalogue [`ProviderSpec`]. Only providers whose spec
    /// serves embeddings have one; for the others this returns
    /// [`NexuraError::Capability`] naming the provider.
    pub fn from_spec(spec: &ProviderSpec, model: &str, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Self::from_spec_with(spec, model, SpecOptions::default(), lookup_env)
    }

    /// Like [`from_spec`](Self::from_spec) with explicit key, base, API version or `drop_params`.
    pub fn from_spec_with(spec: &ProviderSpec, model: &str, opts: SpecOptions, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        if !spec.embeddings {
            return Err(NexuraError::Capability { provider: spec.slug.clone(), capability: "embeddings".into() });
        }
        Ok(Self::new(OpenAIConfig::from_provider_spec_with(spec, model, opts, lookup_env)?, model))
    }

    /// With a spec attached: drop unsupported embedding parameters (such as `dimensions`)
    /// instead of failing.
    pub fn with_drop_params(mut self, drop: bool) -> Self {
        self.client.config.drop_params = drop;
        self
    }

    /// True when the spec rejects `dimensions` for embeddings.
    fn dimensions_rejected(&self) -> bool {
        self.client.config.spec.as_ref().is_some_and(|s| s.embedding_unsupported_params.iter().any(|p| p == "dimensions"))
    }

    /// Replace the HTTP transport (tests inject `MockTransport`).
    pub fn with_transport(mut self, transport: DynTransport) -> Self {
        self.client.transport = transport;
        self
    }

    /// Inputs per request (minimum 1).
    pub fn with_batch_size(mut self, n: usize) -> Self {
        self.batch_size = n.max(1);
        self
    }

    /// Batch requests sent concurrently when the input spans several batches (minimum 1;
    /// default [`DEFAULT_MAX_CONCURRENCY`](Self::DEFAULT_MAX_CONCURRENCY)). `1` sends them one after
    /// another. Request count, inputs per request and output order do not depend on this; the
    /// first failing batch (in input order) fails the call.
    pub fn with_max_concurrency(mut self, n: usize) -> Self {
        self.max_concurrency = n.max(1);
        self
    }

    /// Request shortened embeddings (`dimensions`, supported by `text-embedding-3-*`).
    pub fn with_dimensions(mut self, d: usize) -> Self {
        self.dimensions = Some(d);
        self
    }

    /// Extra provider-specific body fields (e.g. NVIDIA `input_type`, `truncate`).
    pub fn with_extra_body(mut self, extra: Map<String, Value>) -> Self {
        self.extra_body = Some(extra);
        self
    }

    /// The JSON body for one batch.
    pub fn build_body(&self, batch: &[String]) -> Value {
        let mut body = Map::new();
        if self.client.config.azure.is_none() {
            body.insert("model".into(), json!(self.model));
        }
        body.insert("input".into(), json!(batch));
        if let Some(d) = self.dimensions.filter(|_| !self.dimensions_rejected()) {
            body.insert("dimensions".into(), json!(d));
        }
        merge_extra(&mut body, &self.extra_body);
        Value::Object(body)
    }

    async fn embed_batch(&self, batch: &[String], ctx: &ExecutionContext) -> Result<(Vec<Vec<f32>>, Option<Usage>, Option<String>)> {
        let provider = &self.client.config.provider;
        let url = self.client.config.url("embeddings", &self.model);
        let req = self.client.post(url, &self.build_body(batch), false, &Default::default(), None);
        let resp = self.client.send(req, ctx).await?;
        let bytes = resp.bytes().await?;
        let bad = |m: &str| NexuraError::ProviderResponse { provider: provider.clone(), message: m.into() };
        let v: Value = serde_json::from_slice(&bytes).map_err(|_| bad("embedding response is not valid JSON"))?;
        let data = v.get("data").and_then(Value::as_array).ok_or_else(|| bad("embedding response has no data list"))?;
        let mut rows: Vec<(usize, Vec<f32>)> = Vec::with_capacity(data.len());
        for (pos, item) in data.iter().enumerate() {
            let emb = item.get("embedding").and_then(Value::as_array).ok_or_else(|| bad("embedding item has no float vector"))?;
            let vec = emb.iter().map(|x| x.as_f64().map(|f| f as f32)).collect::<Option<Vec<f32>>>().ok_or_else(|| bad("embedding contains non-numeric values"))?;
            let idx = item.get("index").and_then(Value::as_u64).map(|i| i as usize).unwrap_or(pos);
            rows.push((idx, vec));
        }
        rows.sort_by_key(|(i, _)| *i);
        if rows.len() != batch.len() {
            return Err(bad(&format!("expected {} embeddings, got {}", batch.len(), rows.len())));
        }
        let usage = v.get("usage").filter(|u| u.is_object()).map(|u| Usage {
            prompt_tokens: u.get("prompt_tokens").and_then(Value::as_u64),
            total_tokens: u.get("total_tokens").and_then(Value::as_u64),
            ..Default::default()
        });
        Ok((rows.into_iter().map(|(_, v)| v).collect(), usage, v.get("model").and_then(Value::as_str).map(str::to_string)))
    }
}

#[async_trait]
impl EmbeddingModel for OpenAIEmbeddings {
    fn model_id(&self) -> &str {
        &self.id
    }

    fn dimensions(&self) -> Option<usize> {
        self.dimensions
    }

    async fn embed(&self, texts: &[String], _purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        if !self.client.config.capabilities.can_embed {
            return Err(NexuraError::Capability { provider: self.client.config.provider.clone(), capability: "embeddings".into() });
        }
        if self.dimensions.is_some() && self.dimensions_rejected() && !self.client.config.drop_params {
            return Err(NexuraError::validation(format!(
                "`{}` does not support the embeddings parameter `dimensions`. To drop it instead of failing, enable drop_params.",
                self.client.config.provider
            )));
        }
        let mut vectors = Vec::with_capacity(texts.len());
        let mut usage: Option<Usage> = None;
        let mut model = None;
        // up to `max_concurrency` requests in flight; `buffered` yields results in input order
        let futs: Vec<_> = texts.chunks(self.batch_size).map(|batch| self.embed_batch(batch, ctx)).collect();
        let pages: Vec<_> = futures::stream::iter(futs).buffered(self.max_concurrency).try_collect().await?;
        for (vecs, u, m) in pages {
            vectors.extend(vecs);
            usage = match (usage, u) {
                (None, u) => u,
                (u, None) => u,
                (Some(a), Some(b)) => Some(Usage {
                    prompt_tokens: sum(a.prompt_tokens, b.prompt_tokens),
                    total_tokens: sum(a.total_tokens, b.total_tokens),
                    ..Default::default()
                }),
            };
            model = m.or(model);
        }
        Ok(EmbeddingResult { vectors, usage, model: model.or_else(|| Some(self.model.clone())) })
    }
}

fn sum(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (None, None) => None,
        (x, y) => Some(x.unwrap_or(0) + y.unwrap_or(0)),
    }
}

#[cfg(test)]
mod tests {
    use nexura_core::http::{MockResponse, MockTransport};
    use nexura_core::{EmbedPurpose, EmbeddingModel, ExecutionContext, NexuraError};
    use serde_json::json;

    use super::*;
    use crate::testutil::header;

    fn emb(cfg: OpenAIConfig) -> (OpenAIEmbeddings, MockTransport) {
        let t = MockTransport::new();
        (OpenAIEmbeddings::new(cfg, "text-embedding-3-small").with_transport(t.clone().arc()), t)
    }

    fn texts(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("t{i}")).collect()
    }

    fn reply(n: usize, offset: f64, tokens: u64) -> MockResponse {
        // returned out of order on purpose; `index` restores it
        let mut data: Vec<_> = (0..n).map(|i| json!({"object":"embedding","index":i,"embedding":[offset + i as f64, 0.5]})).collect();
        data.reverse();
        MockResponse::json(200, json!({"object":"list","data":data,"model":"text-embedding-3-small","usage":{"prompt_tokens":tokens,"total_tokens":tokens}}))
    }

    #[tokio::test]
    async fn request_shape_and_ordering() {
        let (e, t) = emb(OpenAIConfig::openai("sk-k"));
        let e = e.with_dimensions(256);
        t.push(reply(2, 0.0, 7));
        let r = e.embed(&texts(2), EmbedPurpose::Document, &ExecutionContext::new()).await.unwrap();
        let rq = t.last_request().unwrap();
        assert_eq!(rq.url, "https://api.openai.com/v1/embeddings");
        assert_eq!(header(&rq, "authorization"), Some("Bearer sk-k"));
        assert_eq!(rq.json_body().unwrap(), json!({"model":"text-embedding-3-small","input":["t0","t1"],"dimensions":256}));
        assert_eq!(r.vectors, vec![vec![0.0, 0.5], vec![1.0, 0.5]]);
        assert_eq!(r.usage.unwrap().prompt_tokens, Some(7));
        assert_eq!(r.model.as_deref(), Some("text-embedding-3-small"));
        assert_eq!(e.dimensions(), Some(256));
        assert_eq!(e.model_id(), "openai:text-embedding-3-small");
    }

    #[tokio::test]
    async fn batching_splits_requests_and_sums_usage() {
        let (e, t) = emb(OpenAIConfig::openai("k"));
        let e = e.with_batch_size(2);
        t.push(reply(2, 0.0, 3));
        t.push(reply(2, 10.0, 4));
        t.push(reply(1, 20.0, 5));
        let r = e.embed(&texts(5), EmbedPurpose::Document, &ExecutionContext::new()).await.unwrap();
        let reqs = t.requests();
        assert_eq!(reqs.len(), 3);
        assert_eq!(reqs[2].json_body().unwrap()["input"], json!(["t4"]));
        assert_eq!(r.vectors.len(), 5);
        assert_eq!(r.vectors[2][0], 10.0);
        assert_eq!(r.vectors[4][0], 20.0);
        let u = r.usage.unwrap();
        assert_eq!((u.prompt_tokens, u.total_tokens), (Some(12), Some(12)));
    }

    #[tokio::test]
    async fn empty_input_makes_no_call() {
        let (e, t) = emb(OpenAIConfig::openai("k"));
        let r = e.embed(&[], EmbedPurpose::Document, &ExecutionContext::new()).await.unwrap();
        assert!(r.vectors.is_empty());
        assert!(t.requests().is_empty());
    }

    #[tokio::test]
    async fn azure_url_has_no_model_in_body() {
        let (e, t) = emb(OpenAIConfig::azure_openai("https://r.openai.azure.com", "emb-dep", "2024-10-21", "azk"));
        t.push(reply(1, 0.0, 1));
        e.embed(&texts(1), EmbedPurpose::Query, &ExecutionContext::new()).await.unwrap();
        let rq = t.last_request().unwrap();
        assert_eq!(rq.url, "https://r.openai.azure.com/openai/deployments/emb-dep/embeddings?api-version=2024-10-21");
        assert_eq!(header(&rq, "api-key"), Some("azk"));
        assert!(rq.json_body().unwrap().get("model").is_none());
    }

    #[tokio::test]
    async fn unsupported_providers_and_mismatches_error() {
        let (e, t) = emb(OpenAIConfig::sarvam("k"));
        let err = e.embed(&texts(1), EmbedPurpose::Document, &ExecutionContext::new()).await.unwrap_err();
        assert!(matches!(err, NexuraError::Capability { .. }));
        assert!(t.requests().is_empty());

        let (e, t) = emb(OpenAIConfig::openai("k"));
        t.push(reply(1, 0.0, 1));
        let err = e.embed(&texts(2), EmbedPurpose::Document, &ExecutionContext::new()).await.unwrap_err();
        assert!(matches!(err, NexuraError::ProviderResponse { .. }));
        t.push(MockResponse::json(200, json!({"data":[{"embedding":["x"]}]})));
        assert!(e.embed(&texts(1), EmbedPurpose::Document, &ExecutionContext::new()).await.is_err());
    }

    #[tokio::test]
    async fn http_errors_and_query_helper_and_extra_body() {
        let (e, t) = emb(OpenAIConfig::openai("k"));
        t.push(MockResponse::json(429, json!({"error":{"code":"rate_limit_exceeded","message":"x"}})));
        let err = e.embed(&texts(1), EmbedPurpose::Document, &ExecutionContext::new()).await.unwrap_err();
        assert!(matches!(err, NexuraError::ProviderRateLimited { .. }));

        let mut extra = serde_json::Map::new();
        extra.insert("input_type".into(), json!("query"));
        let e = e.with_extra_body(extra);
        t.push(reply(1, 3.0, 1));
        let v = e.embed_query("q", &ExecutionContext::new()).await.unwrap();
        assert_eq!(v, vec![3.0, 0.5]);
        assert_eq!(t.last_request().unwrap().json_body().unwrap()["input_type"], "query");
    }

    /// Answers each `/embeddings` request from its body (`"t<i>"` -> `[i, 0.5]`), sleeping longer
    /// for earlier batches so later ones finish first. Inputs named `bad*` get a 400.
    #[derive(Default)]
    struct SlowTransport {
        bodies: std::sync::Mutex<Vec<Value>>,
        in_flight: std::sync::atomic::AtomicUsize,
        peak: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl nexura_core::http::HttpTransport for SlowTransport {
        async fn send(&self, req: nexura_core::http::HttpRequest) -> Result<nexura_core::http::HttpResponse> {
            use std::sync::atomic::Ordering::SeqCst;
            let body = req.json_body().unwrap();
            self.bodies.lock().unwrap().push(body.clone());
            let now = self.in_flight.fetch_add(1, SeqCst) + 1;
            self.peak.fetch_max(now, SeqCst);
            let inputs: Vec<String> = body["input"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_owned()).collect();
            let first: u64 = inputs[0].trim_start_matches(|c: char| c.is_alphabetic()).parse().unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(60u64.saturating_sub(first * 5))).await;
            self.in_flight.fetch_sub(1, SeqCst);
            let resp = if let Some(bad) = inputs.iter().find(|t| t.starts_with("bad")) {
                MockResponse::json(400, json!({"error":{"message": format!("rejected {bad}")}}))
            } else {
                let data: Vec<_> = inputs
                    .iter()
                    .enumerate()
                    .map(|(i, t)| json!({"index": i, "embedding": [t[1..].parse::<f64>().unwrap(), 0.5]}))
                    .collect();
                MockResponse::json(200, json!({"data": data, "usage": {"prompt_tokens": inputs.len(), "total_tokens": inputs.len()}}))
            };
            let t = MockTransport::new();
            t.push(resp);
            t.send(req).await
        }
    }

    fn slow(batch: usize, conc: usize) -> (OpenAIEmbeddings, std::sync::Arc<SlowTransport>) {
        let t = std::sync::Arc::new(SlowTransport::default());
        let e = OpenAIEmbeddings::new(OpenAIConfig::openai("k"), "m").with_transport(t.clone()).with_batch_size(batch).with_max_concurrency(conc);
        (e, t)
    }

    #[tokio::test]
    async fn concurrent_batches_keep_order_and_request_count() {
        let (e, t) = slow(3, 4);
        let r = e.embed(&texts(11), EmbedPurpose::Document, &ExecutionContext::new()).await.unwrap();
        assert_eq!(r.vectors.iter().map(|v| v[0]).collect::<Vec<_>>(), (0..11).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(r.usage.unwrap().prompt_tokens, Some(11));
        let mut inputs: Vec<Value> = t.bodies.lock().unwrap().iter().map(|b| b["input"].clone()).collect();
        inputs.sort_by_key(|v| v[0].as_str().unwrap()[1..].parse::<usize>().unwrap());
        assert_eq!(inputs, vec![json!(["t0", "t1", "t2"]), json!(["t3", "t4", "t5"]), json!(["t6", "t7", "t8"]), json!(["t9", "t10"])]);
        assert_eq!(t.peak.load(std::sync::atomic::Ordering::SeqCst), 4);
    }

    #[tokio::test]
    async fn max_concurrency_one_is_sequential() {
        let (e, t) = slow(2, 1);
        let r = e.embed(&texts(5), EmbedPurpose::Document, &ExecutionContext::new()).await.unwrap();
        assert_eq!(r.vectors.len(), 5);
        assert_eq!(t.peak.load(std::sync::atomic::Ordering::SeqCst), 1);
        let inputs: Vec<Value> = t.bodies.lock().unwrap().iter().map(|b| b["input"].clone()).collect();
        assert_eq!(inputs, vec![json!(["t0", "t1"]), json!(["t2", "t3"]), json!(["t4"])]);
        assert_eq!(OpenAIEmbeddings::new(OpenAIConfig::openai("k"), "m").with_max_concurrency(0).max_concurrency, 1);
    }

    #[tokio::test]
    async fn first_failing_batch_in_input_order_wins() {
        let (e, _t) = slow(1, 4);
        // `bad3` answers before `bad1` (shorter sleep), but `bad1` comes first in the input
        let input: Vec<String> = ["t0", "bad1", "t2", "bad3"].iter().map(|s| s.to_string()).collect();
        let err = e.embed(&input, EmbedPurpose::Document, &ExecutionContext::new()).await.unwrap_err();
        assert!(err.to_string().contains("bad1"), "{err}");
    }
}
