//! [`OllamaEmbeddings`]: [`EmbeddingModel`] over `POST {base}/api/embed`.
//!
//! Docs: <https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings>.

use async_trait::async_trait;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::Method;
use nexura_core::message::Usage;
use nexura_core::model::{EmbedPurpose, EmbeddingModel, EmbeddingResult};
use serde_json::{json, Map, Value};

use crate::config::OllamaConfig;
use crate::error::PROVIDER;

/// Ollama embedding model.
#[derive(Debug, Clone)]
pub struct OllamaEmbeddings {
    cfg: OllamaConfig,
    model_id: String,
    dimensions: Option<usize>,
    truncate: Option<bool>,
}

impl OllamaEmbeddings {
    /// Create from a config whose `model` is an embedding model (e.g. `nomic-embed-text`).
    pub fn new(cfg: OllamaConfig) -> Self {
        let model_id = format!("ollama:{}", cfg.model);
        Self { cfg, model_id, dimensions: None, truncate: None }
    }

    /// Default config for `model`; `OLLAMA_HOST` and `OLLAMA_API_KEY` are honoured.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Ok(Self::new(OllamaConfig::builder(model).build()?))
    }

    /// Request truncated output vectors of `n` dimensions (models that support it).
    pub fn with_dimensions(mut self, n: usize) -> Self {
        self.dimensions = Some(n);
        self
    }

    /// Whether over-long inputs are truncated (server default `true`) or rejected.
    pub fn with_truncate(mut self, t: bool) -> Self {
        self.truncate = Some(t);
        self
    }
}

#[async_trait]
impl EmbeddingModel for OllamaEmbeddings {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> Option<usize> {
        self.dimensions
    }

    async fn embed(&self, texts: &[String], _purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        ctx.check_cancelled()?;
        if texts.is_empty() {
            return Ok(EmbeddingResult { vectors: Vec::new(), usage: None, model: Some(self.cfg.model.clone()) });
        }
        let mut b = Map::new();
        b.insert("model".into(), self.cfg.model.clone().into());
        b.insert("input".into(), json!(texts));
        if let Some(t) = self.truncate {
            b.insert("truncate".into(), t.into());
        }
        if let Some(d) = self.dimensions {
            b.insert("dimensions".into(), d.into());
        }
        if let Some(k) = &self.cfg.keep_alive {
            b.insert("keep_alive".into(), k.clone());
        }
        let resp = self.cfg.send(Method::Post, "/api/embed", Some(&Value::Object(b)), &Default::default(), None, Some(ctx)).await?;
        let data = resp.json().await.map_err(|e| NexuraError::ProviderResponse {
            provider: PROVIDER.into(),
            message: format!("failed to read Ollama embed response: {e}"),
        })?;
        let embs = data
            .get("embeddings")
            .and_then(Value::as_array)
            .ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "response has no `embeddings`".into() })?;
        if embs.len() != texts.len() {
            return Err(NexuraError::ProviderResponse {
                provider: PROVIDER.into(),
                message: format!("expected {} embeddings, got {}", texts.len(), embs.len()),
            });
        }
        let mut vectors = Vec::with_capacity(embs.len());
        for e in embs {
            let v: Option<Vec<f32>> = e.as_array().map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect());
            vectors.push(v.ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "embedding is not an array".into() })?);
        }
        let usage = data
            .get("prompt_eval_count")
            .and_then(Value::as_u64)
            .map(|t| Usage { prompt_tokens: Some(t), total_tokens: Some(t), ..Default::default() });
        Ok(EmbeddingResult { vectors, usage, model: data.get("model").and_then(Value::as_str).map(String::from).or_else(|| Some(self.cfg.model.clone())) })
    }
}
