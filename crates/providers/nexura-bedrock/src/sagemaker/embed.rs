//! [`SageMakerEmbeddings`]: embeddings through `InvokeEndpoint`.
//!
//! The body depends on the container flavour ([`EmbeddingFlavor`], guessed from the endpoint name by
//! [`EmbeddingFlavor::detect`] like LiteLLM): Hugging Face TEI `{"inputs": [...]}`, Cohere
//! `{"texts": [...], "input_type", "embedding_types": ["float"]}`, or the OpenAI embeddings shape
//! `{"input": [...]}` (`openai/` prefix). Responses may be a list of vectors, `{"embedding": [...]}`,
//! `{"embeddings": [...]|{"float": [...]}}` or `{"data": [{"embedding": [...]}]}`. Token usage is not
//! reported by these containers and is left unset. Voyage-shaped containers are not implemented.

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::model::{EmbedPurpose, EmbeddingModel, EmbeddingResult};
use serde_json::{json, Value};

use super::config::SageMakerConfig;
use super::wire::PROVIDER;

/// Container request/response dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingFlavor {
    /// Hugging Face TEI / TGI (`inputs`).
    HuggingFace,
    /// Cohere embed container.
    Cohere,
    /// OpenAI-compatible embeddings container.
    OpenAi,
}

impl EmbeddingFlavor {
    /// `openai/` prefix -> OpenAI, name containing `cohere` -> Cohere, else Hugging Face.
    pub fn detect(endpoint: &str) -> Self {
        if endpoint.starts_with("openai/") {
            EmbeddingFlavor::OpenAi
        } else if endpoint.to_lowercase().contains("cohere") {
            EmbeddingFlavor::Cohere
        } else {
            EmbeddingFlavor::HuggingFace
        }
    }
}

/// SageMaker embedding model.
#[derive(Clone, Debug)]
pub struct SageMakerEmbeddings {
    cfg: SageMakerConfig,
    model_id: String,
    flavor: EmbeddingFlavor,
    max_batch: usize,
    max_concurrency: usize,
    dimensions: Option<usize>,
    extra: serde_json::Map<String, Value>,
}

/// Default number of batch invocations in flight at once.
pub const DEFAULT_MAX_CONCURRENCY: usize = 4;

fn resp_err(msg: impl Into<String>) -> NexuraError {
    NexuraError::ProviderResponse { provider: PROVIDER.into(), message: msg.into() }
}

fn floats(v: &Value) -> Result<Vec<f32>> {
    v.as_array()
        .ok_or_else(|| resp_err("embedding is not an array"))?
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32).ok_or_else(|| resp_err("non-numeric embedding value")))
        .collect()
}

/// Extract `n` vectors from any supported response shape.
fn parse_vectors(data: &Value, n: usize) -> Result<Vec<Vec<f32>>> {
    let list = if let Some(a) = data.as_array() {
        a.clone()
    } else if let Some(e) = data.get("embeddings") {
        e.get("float").unwrap_or(e).as_array().cloned().ok_or_else(|| resp_err("`embeddings` is not an array"))?
    } else if let Some(d) = data.get("data").and_then(Value::as_array) {
        d.iter().map(|x| x.get("embedding").cloned().unwrap_or(Value::Null)).collect()
    } else if let Some(e) = data.get("embedding") {
        // A single `{"embedding": [...]}` (flat) or `{"embedding": [[...], ...]}`.
        if e.as_array().is_some_and(|a| a.first().is_some_and(Value::is_array)) { e.as_array().cloned().unwrap_or_default() } else { vec![e.clone()] }
    } else {
        return Err(resp_err("unexpected embedding response format"));
    };
    // A flat list of numbers is one vector (TEI with a single input).
    let vectors: Vec<Vec<f32>> = if !list.is_empty() && list.iter().all(Value::is_number) { vec![floats(&Value::Array(list))?] } else { list.iter().map(floats).collect::<Result<_>>()? };
    if vectors.len() != n {
        return Err(resp_err(format!("expected {n} embeddings, got {}", vectors.len())));
    }
    Ok(vectors)
}

impl SageMakerEmbeddings {
    /// Embedding model for the endpoint in `cfg`; the flavour is detected from the endpoint name.
    pub fn new(cfg: SageMakerConfig) -> Self {
        let flavor = EmbeddingFlavor::detect(&cfg.endpoint_name);
        Self { model_id: format!("sagemaker:{}", cfg.endpoint_name), cfg, flavor, max_batch: 32, max_concurrency: DEFAULT_MAX_CONCURRENCY, dimensions: None, extra: Default::default() }
    }

    /// Force a container dialect.
    pub fn with_flavor(mut self, f: EmbeddingFlavor) -> Self {
        self.flavor = f;
        self
    }

    /// Texts per request (default 32; endpoints define their own limits).
    pub fn with_max_batch(mut self, n: usize) -> Self {
        self.max_batch = n.max(1);
        self
    }

    /// Batch invocations in flight at once when a call spans several batches (minimum 1; default
    /// [`DEFAULT_MAX_CONCURRENCY`]). `1` sends them one after another; invocation count, inputs per
    /// invocation and output order do not depend on it, and the first failing batch (in input
    /// order) fails the call.
    pub fn with_max_concurrency(mut self, n: usize) -> Self {
        self.max_concurrency = n.max(1);
        self
    }

    /// Declared output size (reported by `dimensions()`; not sent).
    pub fn with_dimensions(mut self, n: usize) -> Self {
        self.dimensions = Some(n);
        self
    }

    /// Extra top-level body parameters (merged last).
    pub fn with_param(mut self, k: impl Into<String>, v: impl Into<Value>) -> Self {
        self.extra.insert(k.into(), v.into());
        self
    }

    fn body(&self, texts: &[String], purpose: EmbedPurpose) -> Value {
        let mut b = match self.flavor {
            EmbeddingFlavor::HuggingFace => json!({"inputs": texts}),
            EmbeddingFlavor::Cohere => json!({
                "texts": texts,
                "input_type": match purpose { EmbedPurpose::Document => "search_document", EmbedPurpose::Query => "search_query" },
                "embedding_types": ["float"],
            }),
            EmbeddingFlavor::OpenAi => json!({"input": texts}),
        };
        if let Some(o) = b.as_object_mut() {
            for (k, v) in &self.extra {
                o.insert(k.clone(), v.clone());
            }
        }
        b
    }
}

#[async_trait]
impl EmbeddingModel for SageMakerEmbeddings {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> Option<usize> {
        self.dimensions
    }

    async fn embed(&self, texts: &[String], purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        // up to `max_concurrency` invocations in flight; `buffered` yields results in input order
        let futs: Vec<_> = texts
            .chunks(self.max_batch)
            .map(|batch| async move {
                ctx.check_cancelled()?;
                let payload = serde_json::to_vec(&self.body(batch, purpose))?;
                let resp = self.cfg.invoke(false, payload, &[], None, Some(ctx)).await?;
                let data = resp.json().await.map_err(|e| resp_err(format!("failed to read embedding response: {e}")))?;
                parse_vectors(&data, batch.len())
            })
            .collect();
        let pages: Vec<Vec<Vec<f32>>> = futures::stream::iter(futs).buffered(self.max_concurrency).try_collect().await?;
        let mut vectors = Vec::with_capacity(texts.len());
        vectors.extend(pages.into_iter().flatten());
        Ok(EmbeddingResult { vectors, usage: None, model: Some(self.cfg.endpoint_name.clone()) })
    }
}
