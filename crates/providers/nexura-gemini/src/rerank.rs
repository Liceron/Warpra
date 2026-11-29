//! Vertex AI ranking through the Discovery Engine ranking API as a [`RerankModel`].
//!
//! `POST https://discoveryengine.googleapis.com/v1/projects/{project}/locations/{location}/rankingConfigs/default_ranking_config:rank`
//! with `{"model","query","topN","records":[{"id","content"}],"ignoreRecordDetailsInResponse"}` and a
//! response of `{"records":[{"id","score"}]}` sorted by descending score. Docs:
//! <https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest/v1/projects.locations.rankingConfigs/rank>.

use async_trait::async_trait;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::DynTransport;
use nexura_core::rerank::{RerankHit, RerankModel, RerankRequest, RerankResult};
use serde_json::{Value, json};

use crate::config::{GeminiClient, GeminiConfig};

/// Default ranking model (the only documented one, 512-token input limit).
pub const DEFAULT_RANKING_MODEL: &str = "semantic-ranker-512@latest";

/// Discovery Engine reranker.
#[derive(Clone)]
pub struct VertexRerank {
    model: String,
    model_id: String,
    client: GeminiClient,
    project: String,
    location: String,
    base_url: Option<String>,
}

impl std::fmt::Debug for VertexRerank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VertexRerank").field("model_id", &self.model_id).field("location", &self.location).finish_non_exhaustive()
    }
}

impl VertexRerank {
    /// Create a reranker. `config` must be a Vertex config (its project is used; the project is
    /// also sent as `x-goog-user-project` unless a quota project is set). An empty `model` selects
    /// [`DEFAULT_RANKING_MODEL`]. The Discovery Engine location defaults to `global`.
    pub fn new(model: impl Into<String>, config: GeminiConfig, transport: DynTransport) -> Result<Self> {
        let Some(target) = config.vertex.clone() else {
            return Err(NexuraError::Config("vertex rerank requires a Vertex AI config (GeminiConfig::vertex)".into()));
        };
        let mut model = model.into();
        if model.trim().is_empty() {
            model = DEFAULT_RANKING_MODEL.into();
        }
        let config = if config.quota_project.is_none() { config.with_quota_project(target.project.clone()) } else { config };
        Ok(Self { model_id: format!("vertex:{model}"), model, client: GeminiClient::new(config, transport), project: target.project, location: "global".into(), base_url: None })
    }

    /// Discovery Engine location (`global`, `us`, `eu`); this is not the Vertex region.
    pub fn with_ranking_location(mut self, location: impl Into<String>) -> Self {
        self.location = location.into();
        self
    }

    /// Override scheme+host (tests, private endpoints).
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into().trim_end_matches('/').to_string());
        self
    }

    fn url(&self) -> String {
        let host = match (&self.base_url, self.location.as_str()) {
            (Some(b), _) => b.clone(),
            (None, "global") => "https://discoveryengine.googleapis.com".to_string(),
            (None, l) => format!("https://{l}-discoveryengine.googleapis.com"),
        };
        format!("{host}/v1/projects/{}/locations/{}/rankingConfigs/default_ranking_config:rank", self.project, self.location)
    }

    fn bad(msg: impl Into<String>) -> NexuraError {
        NexuraError::ProviderResponse { provider: "vertex".into(), message: msg.into() }
    }
}

#[async_trait]
impl RerankModel for VertexRerank {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    async fn rerank(&self, request: RerankRequest, ctx: &ExecutionContext) -> Result<RerankResult> {
        request.validate()?;
        if request.documents.is_empty() {
            return Ok(RerankResult { model: Some(self.model.clone()), ..Default::default() });
        }
        let records: Vec<Value> = request.documents.iter().enumerate().map(|(i, d)| json!({"id": i.to_string(), "content": d})).collect();
        let mut body = json!({"model": self.model, "query": request.query, "records": records, "ignoreRecordDetailsInResponse": true});
        if let Some(n) = request.top_n {
            body["topN"] = json!(n);
        }
        let resp = self.client.post_json(self.url(), &body, &Default::default(), None, false, ctx).await?;
        let data = resp.json().await.map_err(|_| Self::bad("malformed rank response"))?;
        let recs = data.get("records").and_then(Value::as_array).ok_or_else(|| Self::bad("rank response has no `records`"))?;
        let mut results = Vec::with_capacity(recs.len());
        for r in recs {
            let index = r.get("id").and_then(Value::as_str).and_then(|s| s.parse::<usize>().ok()).ok_or_else(|| Self::bad("record id is not an input index"))?;
            let score = r.get("score").and_then(Value::as_f64).ok_or_else(|| Self::bad("record has no score"))? as f32;
            let document = if request.return_documents { request.documents.get(index).cloned() } else { None };
            results.push(RerankHit { index, relevance_score: score, document });
        }
        // Usage and search units are not reported by the API: left unset.
        Ok(RerankResult { results, usage: None, search_units: None, model: Some(self.model.clone()) }.normalize(request.documents.len(), request.top_n))
    }
}
