//! [`CohereEmbeddings`]: [`EmbeddingModel`] over `POST {base}/v2/embed`.
//!
//! Docs: <https://docs.cohere.com/reference/embed> (max 96 texts per call, `input_type` required
//! for v3+ models, `embedding_types` default `["float"]`, `output_dimension` for embed-v4+).

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::message::Usage;
use nexura_core::model::{EmbedPurpose, EmbeddingModel, EmbeddingResult};
use serde_json::{json, Map, Value};

use crate::config::CohereConfig;
use crate::error::PROVIDER;

/// Maximum number of texts the API accepts per call.
pub const MAX_BATCH: usize = 96;

/// Batch requests in flight at once by default (see `with_max_concurrency`).
pub const DEFAULT_MAX_CONCURRENCY: usize = 4;

/// Cohere embedding model.
#[derive(Debug, Clone)]
pub struct CohereEmbeddings {
    cfg: CohereConfig,
    model_id: String,
    output_dimension: Option<usize>,
    truncate: Option<String>,
    batch_size: usize,
    max_concurrency: usize,
}

impl CohereEmbeddings {
    /// Create from a config whose `model` is an embed model (e.g. `embed-v4.0`).
    pub fn new(cfg: CohereConfig) -> Self {
        let model_id = format!("cohere:{}", cfg.model);
        Self { cfg, model_id, output_dimension: None, truncate: None, batch_size: MAX_BATCH, max_concurrency: DEFAULT_MAX_CONCURRENCY }
    }

    /// Default config for `model`, key from the environment.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Ok(Self::new(CohereConfig::builder(model).build()?))
    }

    /// Request a specific output dimension (embed-v4 and newer).
    pub fn with_output_dimension(mut self, n: usize) -> Self {
        self.output_dimension = Some(n);
        self
    }

    /// `NONE`, `START` or `END` (API default `END`).
    pub fn with_truncate(mut self, t: impl Into<String>) -> Self {
        self.truncate = Some(t.into());
        self
    }

    /// Texts per request, clamped to `1..=96`.
    pub fn with_batch_size(mut self, n: usize) -> Self {
        self.batch_size = n.clamp(1, MAX_BATCH);
        self
    }

    /// Batch requests in flight at once when a call spans several batches (minimum 1; default
    /// [`DEFAULT_MAX_CONCURRENCY`]). `1` sends them one after another; request count, inputs per
    /// request and output order do not depend on it, and the first failing batch (in input
    /// order) fails the call.
    pub fn with_max_concurrency(mut self, n: usize) -> Self {
        self.max_concurrency = n.max(1);
        self
    }

    fn body(&self, texts: &[String], purpose: EmbedPurpose) -> Value {
        let mut b = Map::new();
        b.insert("model".into(), self.cfg.model.clone().into());
        b.insert("texts".into(), json!(texts));
        let it = match purpose {
            EmbedPurpose::Document => "search_document",
            EmbedPurpose::Query => "search_query",
        };
        b.insert("input_type".into(), it.into());
        b.insert("embedding_types".into(), json!(["float"]));
        if let Some(t) = &self.truncate {
            b.insert("truncate".into(), t.clone().into());
        }
        if let Some(d) = self.output_dimension {
            b.insert("output_dimension".into(), d.into());
        }
        Value::Object(b)
    }
}

fn known_dimensions(model: &str) -> Option<usize> {
    match model {
        "embed-english-v3.0" | "embed-multilingual-v3.0" => Some(1024),
        "embed-english-light-v3.0" | "embed-multilingual-light-v3.0" => Some(384),
        "embed-v4.0" => Some(1536),
        _ => None,
    }
}

#[async_trait]
impl EmbeddingModel for CohereEmbeddings {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> Option<usize> {
        self.output_dimension.or_else(|| known_dimensions(&self.cfg.model))
    }

    async fn embed(&self, texts: &[String], purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        // up to `max_concurrency` requests in flight; `buffered` yields results in input order
        let futs: Vec<_> = texts
            .chunks(self.batch_size)
            .map(|batch| async move {
                let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(batch.len());
                let mut tokens: Option<u64> = None;
                ctx.check_cancelled()?;
                let body = self.body(batch, purpose);
                let resp = self.cfg.post("/v2/embed", &body, &Default::default(), None, false, Some(ctx)).await?;
                let data = resp.json().await.map_err(|e| NexuraError::ProviderResponse {
                    provider: PROVIDER.into(),
                    message: format!("failed to read Cohere embed response: {e}"),
                })?;
                let floats = data
                    .pointer("/embeddings/float")
                    .and_then(Value::as_array)
                    .ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "response has no embeddings.float".into() })?;
                if floats.len() != batch.len() {
                    return Err(NexuraError::ProviderResponse {
                        provider: PROVIDER.into(),
                        message: format!("expected {} embeddings, got {}", batch.len(), floats.len()),
                    });
                }
                for v in floats {
                    let vec: Option<Vec<f32>> = v.as_array().map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect());
                    vectors.push(vec.ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "embedding is not an array".into() })?);
                }
                if let Some(t) = data.pointer("/meta/billed_units/input_tokens").and_then(Value::as_u64) {
                    *tokens.get_or_insert(0) += t;
                }
                Ok::<_, NexuraError>((vectors, tokens))
            })
            .collect();
        let pages: Vec<_> = futures::stream::iter(futs).buffered(self.max_concurrency).try_collect().await?;
        let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
        let mut tokens: Option<u64> = None;
        for (vs, t) in pages {
            vectors.extend(vs);
            if let Some(t) = t {
                *tokens.get_or_insert(0) += t;
            }
        }
        let usage = tokens.map(|t| Usage { prompt_tokens: Some(t), total_tokens: Some(t), ..Default::default() });
        Ok(EmbeddingResult { vectors, usage, model: Some(self.cfg.model.clone()) })
    }
}
