//! [`BedrockEmbeddings`]: [`EmbeddingModel`] over `InvokeModel` (`POST /model/{modelId}/invoke`).
//!
//! Request/response bodies differ per vendor:
//! * Amazon Titan Text Embeddings (`amazon.titan-embed-text-v2:0`, `-v1`): `{"inputText","dimensions",
//!   "normalize"}` -> `{"embedding","inputTextTokenCount"}`, one text per call
//!   (<https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html>).
//! * Amazon Titan Multimodal Embeddings G1 (`amazon.titan-embed-image-v1`), text input:
//!   `{"inputText","embeddingConfig":{"outputEmbeddingLength"}}` -> `{"embedding","inputTextTokenCount","message"}`
//!   (<https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-mm.html>).
//! * Amazon Nova Multimodal Embeddings (`amazon.nova-2-multimodal-embeddings-v1:0`), text input:
//!   `{"schemaVersion":"nova-multimodal-embed-v1","taskType":"SINGLE_EMBEDDING","singleEmbeddingParams":{"embeddingPurpose",
//!   "embeddingDimension","text":{"truncationMode","value"}}}` -> `{"embeddings":[{"embeddingType","embedding"}]}`
//!   (<https://docs.aws.amazon.com/nova/latest/userguide/nova-embeddings.html>). The `schemaVersion` field follows
//!   LiteLLM; the AWS example omits it. Documents use `GENERIC_INDEX`, queries `TEXT_RETRIEVAL`.
//! * Cohere Embed (`cohere.embed-english-v3`, `cohere.embed-multilingual-v3`, `cohere.embed-v4:0`):
//!   `{"texts","input_type","embedding_types"}`, max 96 texts per call, response `embeddings` is a flat
//!   array or `{"float": [...]}`
//!   (<https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v3.html>,
//!   <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v4.html>).

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::message::Usage;
use nexura_core::model::{EmbedPurpose, EmbeddingModel, EmbeddingResult};
use serde_json::{json, Map, Value};

use crate::config::BedrockConfig;
use crate::error::PROVIDER;

/// Maximum texts per Cohere Embed call.
pub const COHERE_MAX_BATCH: usize = 96;

/// Default parallel `InvokeModel` calls: one per text for Titan / Nova, one per batch of up to
/// [`COHERE_MAX_BATCH`] texts for Cohere (see [`BedrockEmbeddings::with_max_concurrency`]).
pub const SINGLE_INPUT_CONCURRENCY: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Titan,
    TitanMultimodal,
    Cohere,
    Nova,
}

/// Bedrock embedding model (Titan or Cohere bodies, chosen from the model id).
#[derive(Debug, Clone)]
pub struct BedrockEmbeddings {
    cfg: BedrockConfig,
    model_id: String,
    family: Family,
    dimensions: Option<usize>,
    normalize: Option<bool>,
    truncate: Option<String>,
    max_concurrency: usize,
}

impl BedrockEmbeddings {
    /// Create from a config whose `model` is an embedding model id.
    ///
    /// Fails for model ids that are not `amazon.titan-embed-*`, `amazon.nova-*-embeddings-*` or `cohere.embed-*`
    /// (inference-profile prefixes such as `us.` and ARNs are recognised).
    pub fn new(cfg: BedrockConfig) -> Result<Self> {
        let m = cfg.model.as_str();
        let family = if m.contains("titan-embed-image") {
            Family::TitanMultimodal
        } else if m.contains("amazon.titan-embed") {
            Family::Titan
        } else if m.contains("amazon.nova") && m.contains("embed") {
            Family::Nova
        } else if m.contains("cohere.embed") {
            Family::Cohere
        } else {
            return Err(NexuraError::Config(format!("bedrock: unsupported embedding model '{m}' (expected amazon.titan-embed-*, amazon.nova-*-embeddings-* or cohere.embed-*)")));
        };
        let model_id = format!("bedrock:{}", cfg.model);
        Ok(Self { cfg, model_id, family, dimensions: None, normalize: None, truncate: None, max_concurrency: SINGLE_INPUT_CONCURRENCY })
    }

    /// Default config for `model` from `AWS_*` environment variables.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(BedrockConfig::builder(model).build()?)
    }

    /// Output dimensions (Titan v2: 256/512/1024; Titan multimodal: 256/384/1024; Nova: 256/384/1024/3072;
    /// Cohere embed-v4: 256/512/1024/1536).
    pub fn with_dimensions(mut self, n: usize) -> Self {
        self.dimensions = Some(n);
        self
    }

    /// Titan `normalize` flag (API default `true`).
    pub fn with_normalize(mut self, v: bool) -> Self {
        self.normalize = Some(v);
        self
    }

    /// Cohere `truncate` (`NONE`/`START`/`END` for v3, `NONE`/`LEFT`/`RIGHT` for v4).
    pub fn with_truncate(mut self, t: impl Into<String>) -> Self {
        self.truncate = Some(t.into());
        self
    }

    /// `InvokeModel` calls in flight at once (minimum 1; default [`SINGLE_INPUT_CONCURRENCY`]):
    /// one call per text for Titan / Nova, one per batch of [`COHERE_MAX_BATCH`] texts for Cohere.
    /// `1` sends them one after another; call count, inputs per call and output order do not
    /// depend on it, and the first failing call (in input order) fails the embed.
    pub fn with_max_concurrency(mut self, n: usize) -> Self {
        self.max_concurrency = n.max(1);
        self
    }

    fn is_titan_v2(&self) -> bool {
        self.cfg.model.contains("titan-embed-text-v2")
    }

    fn is_cohere_v4(&self) -> bool {
        self.cfg.model.contains("embed-v4")
    }

    fn titan_body(&self, text: &str) -> Value {
        let mut b = Map::new();
        b.insert("inputText".into(), text.into());
        if self.is_titan_v2() {
            if let Some(d) = self.dimensions {
                b.insert("dimensions".into(), d.into());
            }
            if let Some(n) = self.normalize {
                b.insert("normalize".into(), n.into());
            }
        }
        Value::Object(b)
    }

    fn titan_mm_body(&self, text: &str) -> Value {
        let mut b = json!({"inputText": text});
        if let Some(d) = self.dimensions {
            b["embeddingConfig"] = json!({"outputEmbeddingLength": d});
        }
        b
    }

    fn nova_body(&self, text: &str, purpose: EmbedPurpose) -> Value {
        let p = match purpose {
            EmbedPurpose::Document => "GENERIC_INDEX",
            EmbedPurpose::Query => "TEXT_RETRIEVAL",
        };
        json!({
            "schemaVersion": "nova-multimodal-embed-v1",
            "taskType": "SINGLE_EMBEDDING",
            "singleEmbeddingParams": {
                "embeddingPurpose": p,
                "embeddingDimension": self.dimensions.unwrap_or(NOVA_DEFAULT_DIMENSIONS),
                "text": {"truncationMode": "END", "value": text},
            }
        })
    }

    /// One `InvokeModel` call returning `(vector, input tokens)`.
    async fn invoke_single(&self, text: &str, purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<(Vec<f32>, Option<u64>)> {
        ctx.check_cancelled()?;
        let body = match self.family {
            Family::Titan => self.titan_body(text),
            Family::TitanMultimodal => self.titan_mm_body(text),
            Family::Nova => self.nova_body(text, purpose),
            Family::Cohere => unreachable!("Cohere is batched"),
        };
        let resp = self.cfg.post("invoke", &body, &Default::default(), None, Some(ctx)).await?;
        let data = resp.json().await.map_err(|e| resp_err(format!("failed to read embedding response: {e}")))?;
        if let (Family::TitanMultimodal, Some(m)) = (self.family, data.get("message").and_then(Value::as_str)) {
            return Err(resp_err(format!("embedding generation error: {m}")));
        }
        let emb = match self.family {
            Family::Nova => data.pointer("/embeddings/0/embedding"),
            _ => data.get("embedding").or_else(|| data.pointer("/embeddingsByType/float")),
        }
        .ok_or_else(|| resp_err("response has no embedding"))?;
        Ok((floats(emb)?, data.get("inputTextTokenCount").and_then(Value::as_u64)))
    }

    fn cohere_body(&self, texts: &[String], purpose: EmbedPurpose) -> Value {
        let it = match purpose {
            EmbedPurpose::Document => "search_document",
            EmbedPurpose::Query => "search_query",
        };
        let mut b = Map::new();
        b.insert("texts".into(), json!(texts));
        b.insert("input_type".into(), it.into());
        b.insert("embedding_types".into(), json!(["float"]));
        if let Some(t) = &self.truncate {
            b.insert("truncate".into(), t.clone().into());
        }
        if let (true, Some(d)) = (self.is_cohere_v4(), self.dimensions) {
            b.insert("output_dimension".into(), d.into());
        }
        Value::Object(b)
    }
}

/// Nova's default `embeddingDimension` (the API requires one).
pub const NOVA_DEFAULT_DIMENSIONS: usize = 3072;

fn floats(v: &Value) -> Result<Vec<f32>> {
    v.as_array()
        .map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect())
        .ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "embedding is not an array".into() })
}

fn resp_err(msg: impl Into<String>) -> NexuraError {
    NexuraError::ProviderResponse { provider: PROVIDER.into(), message: msg.into() }
}

#[async_trait]
impl EmbeddingModel for BedrockEmbeddings {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> Option<usize> {
        self.dimensions.or(match self.family {
            Family::Titan if self.is_titan_v2() => Some(1024),
            Family::Titan => Some(1536),
            Family::TitanMultimodal => Some(1024),
            Family::Nova => Some(NOVA_DEFAULT_DIMENSIONS),
            Family::Cohere if self.is_cohere_v4() => Some(1536),
            Family::Cohere => Some(1024),
        })
    }

    async fn embed(&self, texts: &[String], purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
        let mut tokens: Option<u64> = None;
        match self.family {
            Family::Titan | Family::TitanMultimodal | Family::Nova => {
                // One text per call: bounded-parallel, results kept in input order.
                let futs: Vec<_> = texts.iter().map(|t| self.invoke_single(t, purpose, ctx)).collect();
                let results: Vec<_> = futures::stream::iter(futs).buffered(self.max_concurrency).collect().await;
                for r in results {
                    let (v, n) = r?;
                    vectors.push(v);
                    if let Some(n) = n {
                        *tokens.get_or_insert(0) += n;
                    }
                }
            }
            Family::Cohere => {
                // one call per batch, up to `max_concurrency` in flight, results in input order
                let futs: Vec<_> = texts
                    .chunks(COHERE_MAX_BATCH)
                    .map(|batch| async move {
                        ctx.check_cancelled()?;
                        let resp = self.cfg.post("invoke", &self.cohere_body(batch, purpose), &Default::default(), None, Some(ctx)).await?;
                        let data = resp.json().await.map_err(|e| resp_err(format!("failed to read Cohere Embed response: {e}")))?;
                        let embs = data.get("embeddings").ok_or_else(|| resp_err("response has no `embeddings`"))?;
                        let arr = embs.get("float").unwrap_or(embs).as_array().ok_or_else(|| resp_err("embeddings is not an array"))?;
                        if arr.len() != batch.len() {
                            return Err(resp_err(format!("expected {} embeddings, got {}", batch.len(), arr.len())));
                        }
                        arr.iter().map(floats).collect::<Result<Vec<_>>>()
                    })
                    .collect();
                let pages: Vec<Vec<Vec<f32>>> = futures::stream::iter(futs).buffered(self.max_concurrency).try_collect().await?;
                vectors.extend(pages.into_iter().flatten());
            }
        }
        let usage = tokens.map(|t| Usage { prompt_tokens: Some(t), total_tokens: Some(t), ..Default::default() });
        Ok(EmbeddingResult { vectors, usage, model: Some(self.cfg.model.clone()) })
    }
}
