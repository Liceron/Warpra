//! [`CohereRerank`] over `POST {base}/v2/rerank`. It implements [`nexura_core::RerankModel`] (the
//! preferred interface) and keeps its inherent method and the local [`Reranker`] trait working.
//!
//! Docs: <https://docs.cohere.com/reference/rerank> (response `results[].{index, relevance_score}`,
//! `meta.billed_units.search_units`).

use async_trait::async_trait;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::message::Usage;
use nexura_core::rerank::{RerankHit, RerankModel, RerankRequest, RerankResult};
use serde_json::{json, Map, Value};

use crate::config::CohereConfig;
use crate::error::PROVIDER;

/// A document reranker. Superseded by [`nexura_core::RerankModel`]; kept for existing callers.
#[async_trait]
pub trait Reranker: Send + Sync {
    /// Score `documents` against `query`; returns `(document_index, relevance_score)` pairs ordered
    /// best first, at most `top_n` of them when given.
    async fn rerank(&self, query: &str, documents: &[String], top_n: Option<usize>) -> Result<Vec<(usize, f32)>>;
}

/// Cohere rerank model.
#[derive(Debug, Clone)]
pub struct CohereRerank {
    cfg: CohereConfig,
    model_id: String,
    max_tokens_per_doc: Option<u32>,
}

impl CohereRerank {
    /// Create from a config whose `model` is a rerank model (e.g. `rerank-v3.5`).
    pub fn new(cfg: CohereConfig) -> Self {
        let model_id = format!("cohere:{}", cfg.model);
        Self { cfg, model_id, max_tokens_per_doc: None }
    }

    /// Default config for `model`, key from the environment.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Ok(Self::new(CohereConfig::builder(model).build()?))
    }

    /// Cap tokens per document (API default 4096).
    pub fn with_max_tokens_per_doc(mut self, n: u32) -> Self {
        self.max_tokens_per_doc = Some(n);
        self
    }

    /// Rerank `documents`; see [`Reranker::rerank`].
    pub async fn rerank(&self, query: &str, documents: &[String], top_n: Option<usize>) -> Result<Vec<(usize, f32)>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let mut b = Map::new();
        b.insert("model".into(), self.cfg.model.clone().into());
        b.insert("query".into(), query.into());
        b.insert("documents".into(), json!(documents));
        if let Some(n) = top_n {
            b.insert("top_n".into(), n.into());
        }
        if let Some(n) = self.max_tokens_per_doc {
            b.insert("max_tokens_per_doc".into(), n.into());
        }
        let resp = self.cfg.post("/v2/rerank", &Value::Object(b), &Default::default(), None, false, None).await?;
        let data = resp.json().await.map_err(|e| NexuraError::ProviderResponse {
            provider: PROVIDER.into(),
            message: format!("failed to read Cohere rerank response: {e}"),
        })?;
        parse_hits(&data, documents.len())
    }
}

fn parse_hits(data: &Value, doc_count: usize) -> Result<Vec<(usize, f32)>> {
    let results = data
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "response has no `results`".into() })?;
    let mut out = Vec::with_capacity(results.len());
    for r in results {
        let idx = r.get("index").and_then(Value::as_u64).map(|i| i as usize);
        let score = r.get("relevance_score").and_then(Value::as_f64);
        match (idx, score) {
            (Some(i), Some(s)) if i < doc_count => out.push((i, s as f32)),
            _ => {
                return Err(NexuraError::ProviderResponse { provider: PROVIDER.into(), message: format!("invalid rerank result: {r}") })
            }
        }
    }
    Ok(out)
}

#[async_trait]
impl RerankModel for CohereRerank {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    async fn rerank(&self, request: RerankRequest, ctx: &ExecutionContext) -> Result<RerankResult> {
        request.validate()?;
        let model = Some(self.cfg.model.clone());
        if request.documents.is_empty() {
            return Ok(RerankResult { model, ..Default::default() });
        }
        let mut b = Map::new();
        b.insert("model".into(), self.cfg.model.clone().into());
        b.insert("query".into(), request.query.clone().into());
        b.insert("documents".into(), json!(request.documents));
        if let Some(n) = request.top_n {
            b.insert("top_n".into(), n.into());
        }
        if let Some(n) = request.max_tokens_per_doc.or(self.max_tokens_per_doc) {
            b.insert("max_tokens_per_doc".into(), n.into());
        }
        let resp = self.cfg.post("/v2/rerank", &Value::Object(b), &Default::default(), None, false, Some(ctx)).await?;
        let data = resp.json().await.map_err(|e| NexuraError::ProviderResponse {
            provider: PROVIDER.into(),
            message: format!("failed to read Cohere rerank response: {e}"),
        })?;
        let hits = parse_hits(&data, request.documents.len())?;
        let results = hits.into_iter().map(|(index, relevance_score)| RerankHit { index, relevance_score, document: None }).collect();
        let usage = data.pointer("/meta/tokens/input_tokens").and_then(Value::as_u64).map(|t| Usage {
            prompt_tokens: Some(t),
            total_tokens: Some(t),
            ..Default::default()
        });
        let search_units = data.pointer("/meta/billed_units/search_units").and_then(Value::as_u64);
        let mut out = RerankResult { results, usage, search_units, model }.normalize(request.documents.len(), request.top_n);
        if request.return_documents {
            for h in &mut out.results {
                h.document = request.documents.get(h.index).cloned();
            }
        }
        Ok(out)
    }
}

#[async_trait]
impl Reranker for CohereRerank {
    async fn rerank(&self, query: &str, documents: &[String], top_n: Option<usize>) -> Result<Vec<(usize, f32)>> {
        CohereRerank::rerank(self, query, documents, top_n).await
    }
}
