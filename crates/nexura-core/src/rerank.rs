//! Provider-level reranking: score documents against a query with a rerank API or a cross-encoder.
//!
//! Every rerank provider (Cohere, Jina, Voyage, Infinity, TEI, NVIDIA NIM, Bedrock, Vertex, ...) and
//! the gateway's `/rerank` endpoint speak this one contract.

use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::context::ExecutionContext;
use crate::error::{NexuraError, Result};
use crate::message::Usage;

/// A rerank call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankRequest {
    /// The search query.
    pub query: String,
    /// Candidate documents, scored by position.
    pub documents: Vec<String>,
    /// Return at most this many results (all when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_n: Option<usize>,
    /// Echo each document's text in the result.
    #[serde(default)]
    pub return_documents: bool,
    /// Per-document token cap, for providers that accept one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens_per_doc: Option<u32>,
}

impl RerankRequest {
    /// Rerank `documents` against `query`.
    pub fn new(query: impl Into<String>, documents: Vec<String>) -> Self {
        Self { query: query.into(), documents, top_n: None, return_documents: false, max_tokens_per_doc: None }
    }

    /// Keep the best `n` results.
    pub fn with_top_n(mut self, n: usize) -> Self {
        self.top_n = Some(n);
        self
    }

    /// Echo document text in each hit.
    pub fn with_return_documents(mut self, yes: bool) -> Self {
        self.return_documents = yes;
        self
    }

    /// Reject empty queries and an explicit `top_n` of zero.
    pub fn validate(&self) -> Result<()> {
        if self.query.trim().is_empty() {
            return Err(NexuraError::validation("rerank query must not be empty"));
        }
        if self.top_n == Some(0) {
            return Err(NexuraError::validation("rerank top_n must be at least 1"));
        }
        Ok(())
    }
}

/// One scored document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankHit {
    /// Index into [`RerankRequest::documents`].
    pub index: usize,
    /// Relevance; higher is better. Scale is provider-specific.
    pub relevance_score: f32,
    /// The document text when `return_documents` was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<String>,
}

/// Result of a rerank call: hits ordered best first.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RerankResult {
    /// Scored documents, best first.
    pub results: Vec<RerankHit>,
    /// Usage when the provider reports it (never fabricated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Search units billed (Cohere-style), when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_units: Option<u64>,
    /// Model that answered, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

impl RerankResult {
    /// Sort hits best first (stable for equal scores), drop out-of-range indices and apply `top_n`.
    /// Providers call this so every implementation returns the same shape.
    pub fn normalize(mut self, doc_count: usize, top_n: Option<usize>) -> Self {
        self.results.retain(|h| h.index < doc_count);
        self.results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
        if let Some(n) = top_n {
            self.results.truncate(n);
        }
        self
    }
}

/// A rerank model.
#[async_trait]
pub trait RerankModel: Send + Sync {
    /// Provider/model identifier, e.g. `cohere:rerank-v3.5`.
    fn model_id(&self) -> &str;

    /// Score the request's documents; hits ordered best first, at most `top_n`.
    async fn rerank(&self, request: RerankRequest, ctx: &ExecutionContext) -> Result<RerankResult>;
}

#[async_trait]
impl<T: RerankModel + ?Sized> RerankModel for Arc<T> {
    fn model_id(&self) -> &str {
        (**self).model_id()
    }
    async fn rerank(&self, request: RerankRequest, ctx: &ExecutionContext) -> Result<RerankResult> {
        (**self).rerank(request, ctx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(index: usize, s: f32) -> RerankHit {
        RerankHit { index, relevance_score: s, document: None }
    }

    #[test]
    fn normalize_sorts_filters_and_truncates() {
        let r = RerankResult { results: vec![hit(0, 0.1), hit(5, 0.9), hit(1, 0.7), hit(2, 0.7)], ..Default::default() };
        let r = r.normalize(3, Some(2));
        assert_eq!(r.results, vec![hit(1, 0.7), hit(2, 0.7)]);
    }

    #[test]
    fn validate_rejects_bad_requests() {
        assert!(RerankRequest::new(" ", vec!["a".into()]).validate().is_err());
        assert!(RerankRequest::new("q", vec!["a".into()]).with_top_n(0).validate().is_err());
        assert!(RerankRequest::new("q", vec![]).validate().is_ok());
    }

    #[test]
    fn request_json_omits_unset_fields() {
        let v = serde_json::to_value(RerankRequest::new("q", vec!["d".into()])).unwrap();
        assert_eq!(v, serde_json::json!({"query":"q","documents":["d"],"return_documents":false}));
    }
}
