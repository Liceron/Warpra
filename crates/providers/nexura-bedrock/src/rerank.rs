//! [`BedrockRerank`]: [`RerankModel`] over the Bedrock Agent Runtime `Rerank` API.
//!
//! `POST https://bedrock-agent-runtime.{region}.amazonaws.com/rerank`, SigV4 (signing name `bedrock`)
//! with the reranker model ARN (`amazon.rerank-v1:0`, `cohere.rerank-v3-5:0`). Body:
//! `{"queries":[{"type":"TEXT","textQuery":{"text"}}],"sources":[{"type":"INLINE","inlineDocumentSource":
//! {"type":"TEXT","textDocument":{"text"}}}],"rerankingConfiguration":{"type":"BEDROCK_RERANKING_MODEL",
//! "bedrockRerankingConfiguration":{"modelConfiguration":{"modelArn"},"numberOfResults"}}}`; response
//! `{"results":[{"index","relevanceScore"}]}`. Up to 1000 sources per call. Docs:
//! <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html>.
//! Bedrock API keys (bearer auth) are not accepted by this API, so SigV4 credentials are required.

use async_trait::async_trait;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::rerank::{RerankHit, RerankModel, RerankRequest, RerankResult};
use serde_json::{json, Value};

use crate::config::{BedrockAuth, BedrockConfig, SIGNING_SERVICE};
use crate::error::PROVIDER;

/// Documented maximum number of sources per call.
pub const MAX_SOURCES: usize = 1000;

/// Bedrock reranker (`amazon.rerank-v1:0`, `cohere.rerank-v3-5:0`).
#[derive(Debug, Clone)]
pub struct BedrockRerank {
    cfg: BedrockConfig,
    model_id: String,
    endpoint: String,
}

impl BedrockRerank {
    /// `cfg.model` is a reranker model id (turned into a foundation-model ARN for `cfg.region`) or a
    /// full model ARN. The endpoint is `cfg.base_url` with `bedrock-runtime` replaced by
    /// `bedrock-agent-runtime`; use [`with_endpoint`](Self::with_endpoint) for custom hosts.
    /// Fails for API-key (bearer) auth.
    pub fn new(cfg: BedrockConfig) -> Result<Self> {
        if matches!(cfg.auth, BedrockAuth::Bearer(_)) {
            return Err(NexuraError::Config("bedrock rerank: the Agent Runtime Rerank API needs SigV4 credentials, not a Bedrock API key".into()));
        }
        let endpoint = cfg.base_url.replace("bedrock-runtime", "bedrock-agent-runtime");
        Ok(Self { model_id: format!("bedrock:{}", cfg.model), cfg, endpoint })
    }

    /// Default config for `model` from `AWS_*` environment variables.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(BedrockConfig::builder(model).build()?)
    }

    /// Override the endpoint base URL (without `/rerank`).
    pub fn with_endpoint(mut self, base_url: impl Into<String>) -> Self {
        self.endpoint = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Model ARN sent as `modelArn`.
    pub fn model_arn(&self) -> String {
        if self.cfg.model.starts_with("arn:") {
            return self.cfg.model.clone();
        }
        let partition = if self.cfg.region.starts_with("cn-") {
            "aws-cn"
        } else if self.cfg.region.starts_with("us-gov-") {
            "aws-us-gov"
        } else {
            "aws"
        };
        format!("arn:{partition}:bedrock:{}::foundation-model/{}", self.cfg.region, self.cfg.model)
    }

    fn build_body(&self, req: &RerankRequest) -> Value {
        let sources: Vec<Value> = req
            .documents
            .iter()
            .map(|d| json!({"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": d}}}))
            .collect();
        json!({
            "queries": [{"type": "TEXT", "textQuery": {"text": req.query}}],
            "sources": sources,
            "rerankingConfiguration": {
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "modelConfiguration": {"modelArn": self.model_arn()},
                    "numberOfResults": req.top_n.unwrap_or(req.documents.len()).min(req.documents.len()),
                }
            }
        })
    }
}

fn resp_err(msg: impl Into<String>) -> NexuraError {
    NexuraError::ProviderResponse { provider: PROVIDER.into(), message: msg.into() }
}

#[async_trait]
impl RerankModel for BedrockRerank {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    async fn rerank(&self, request: RerankRequest, ctx: &ExecutionContext) -> Result<RerankResult> {
        request.validate()?;
        if request.documents.is_empty() {
            return Ok(RerankResult { model: Some(self.cfg.model.clone()), ..Default::default() });
        }
        if request.documents.len() > MAX_SOURCES {
            return Err(NexuraError::validation(format!("bedrock rerank accepts at most {MAX_SOURCES} documents, got {}", request.documents.len())));
        }
        ctx.check_cancelled()?;
        let body = self.build_body(&request);
        let url = format!("{}/rerank", self.endpoint);
        let resp = self.cfg.post_url(SIGNING_SERVICE, url, &body, &Default::default(), None, Some(ctx)).await?;
        let data = resp.json().await.map_err(|e| resp_err(format!("failed to read Rerank response: {e}")))?;
        let items = data.get("results").and_then(Value::as_array).ok_or_else(|| resp_err("response has no `results`"))?;
        let mut results = Vec::with_capacity(items.len());
        for it in items {
            let index = it.get("index").and_then(Value::as_u64).ok_or_else(|| resp_err("result has no index"))? as usize;
            let score = it.get("relevanceScore").and_then(Value::as_f64).ok_or_else(|| resp_err("result has no relevanceScore"))? as f32;
            let document = if request.return_documents { request.documents.get(index).cloned() } else { None };
            results.push(RerankHit { index, relevance_score: score, document });
        }
        // The API reports no usage; none is invented.
        Ok(RerankResult { results, usage: None, search_units: None, model: Some(self.cfg.model.clone()) }.normalize(request.documents.len(), request.top_n))
    }
}
