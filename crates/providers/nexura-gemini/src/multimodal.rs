//! Vertex AI multimodal embeddings (`multimodalembedding@001`).
//!
//! `POST .../publishers/google/models/multimodalembedding@001:predict` with one instance per request:
//! `{"instances":[{"text"?, "image"?: {"bytesBase64Encoded"|"gcsUri", "mimeType"?}, "video"?: {...}}],
//! "parameters":{"dimension"?}}` and predictions `{textEmbedding, imageEmbedding, videoEmbeddings[]}`.
//! `dimension` (128/256/512/1408) applies to text and image only. Docs:
//! <https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-embeddings-api>.

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::DynTransport;
use nexura_core::model::{EmbedPurpose, EmbeddingModel, EmbeddingResult};
use serde_json::{Map, Value, json};

use crate::config::{GeminiClient, GeminiConfig};

/// Parallel requests used by [`EmbeddingModel::embed`] (one text per request).
const CONCURRENCY: usize = 4;

/// Where an image or video comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaSource {
    /// Base64 payload (`bytesBase64Encoded`).
    Base64(String),
    /// Cloud Storage URI (`gcsUri`).
    Gcs(String),
}

impl MediaSource {
    fn to_json(&self, mime: Option<&str>) -> Value {
        let mut m = Map::new();
        match self {
            MediaSource::Base64(b) => m.insert("bytesBase64Encoded".into(), b.clone().into()),
            MediaSource::Gcs(u) => m.insert("gcsUri".into(), u.clone().into()),
        };
        if let Some(t) = mime {
            m.insert("mimeType".into(), t.into());
        }
        Value::Object(m)
    }
}

/// One multimodal instance (any combination of the fields).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MultimodalInput {
    /// Text to embed.
    pub text: Option<String>,
    /// Image and optional MIME type (`image/jpeg` or `image/png`).
    pub image: Option<(MediaSource, Option<String>)>,
    /// Video source.
    pub video: Option<MediaSource>,
}

/// One video segment embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoEmbedding {
    /// Segment start.
    pub start_offset_sec: Option<f64>,
    /// Segment end.
    pub end_offset_sec: Option<f64>,
    /// 1408-dimensional vector.
    pub embedding: Vec<f32>,
}

/// Embeddings for one [`MultimodalInput`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MultimodalEmbedding {
    /// `textEmbedding`.
    pub text: Option<Vec<f32>>,
    /// `imageEmbedding`.
    pub image: Option<Vec<f32>>,
    /// `videoEmbeddings`.
    pub video: Vec<VideoEmbedding>,
}

/// Vertex multimodal embedding model.
#[derive(Clone)]
pub struct VertexMultimodalEmbeddings {
    model: String,
    model_id: String,
    client: GeminiClient,
    dimension: Option<usize>,
}

impl std::fmt::Debug for VertexMultimodalEmbeddings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VertexMultimodalEmbeddings").field("model_id", &self.model_id).finish_non_exhaustive()
    }
}

fn bad(msg: impl Into<String>) -> NexuraError {
    NexuraError::ProviderResponse { provider: "vertex".into(), message: msg.into() }
}

fn floats(v: &Value) -> Result<Vec<f32>> {
    v.as_array()
        .ok_or_else(|| bad("embedding is not an array"))?
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32).ok_or_else(|| bad("non-numeric embedding value")))
        .collect()
}

impl VertexMultimodalEmbeddings {
    /// `model` is typically `multimodalembedding@001`; `config` must be a Vertex config.
    pub fn new(model: impl Into<String>, config: GeminiConfig, transport: DynTransport) -> Result<Self> {
        let model = model.into();
        if !config.is_vertex() {
            return Err(NexuraError::Config("multimodal embeddings require a Vertex AI config".into()));
        }
        if model.trim().is_empty() {
            return Err(NexuraError::Config("embedding model name is empty".into()));
        }
        Ok(Self { model_id: format!("vertex:{model}"), model, client: GeminiClient::new(config, transport), dimension: None })
    }

    /// Output size for text/image embeddings (128, 256, 512 or 1408).
    pub fn with_dimension(mut self, n: usize) -> Self {
        self.dimension = Some(n);
        self
    }

    /// Embed one instance (text, image, video or a combination).
    pub async fn embed_input(&self, input: &MultimodalInput, ctx: &ExecutionContext) -> Result<MultimodalEmbedding> {
        let mut inst = Map::new();
        if let Some(t) = &input.text {
            inst.insert("text".into(), t.clone().into());
        }
        if let Some((src, mime)) = &input.image {
            inst.insert("image".into(), src.to_json(mime.as_deref()));
        }
        if let Some(src) = &input.video {
            inst.insert("video".into(), src.to_json(None));
        }
        if inst.is_empty() {
            return Err(NexuraError::validation("multimodal input needs text, image or video"));
        }
        let mut body = json!({"instances": [Value::Object(inst)]});
        if let Some(d) = self.dimension {
            body["parameters"] = json!({"dimension": d});
        }
        let url = self.client.config.model_url(&self.model, "predict");
        let resp = self.client.post_json(url, &body, &Default::default(), None, false, ctx).await?;
        let data = resp.json().await.map_err(|_| bad("malformed multimodal embedding response"))?;
        let pred = data.pointer("/predictions/0").ok_or_else(|| bad("response has no predictions"))?;
        let mut out = MultimodalEmbedding::default();
        if let Some(v) = pred.get("textEmbedding") {
            out.text = Some(floats(v)?);
        }
        if let Some(v) = pred.get("imageEmbedding") {
            out.image = Some(floats(v)?);
        }
        for v in pred.get("videoEmbeddings").and_then(Value::as_array).into_iter().flatten() {
            out.video.push(VideoEmbedding {
                start_offset_sec: v.get("startOffsetSec").and_then(Value::as_f64),
                end_offset_sec: v.get("endOffsetSec").and_then(Value::as_f64),
                embedding: floats(v.get("embedding").ok_or_else(|| bad("video segment has no embedding"))?)?,
            });
        }
        Ok(out)
    }
}

#[async_trait]
impl EmbeddingModel for VertexMultimodalEmbeddings {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> Option<usize> {
        Some(self.dimension.unwrap_or(1408))
    }

    /// Text embeddings, one request per text (the API takes one instance), up to four in
    /// parallel, results in input order. `purpose` has no effect on this model.
    async fn embed(&self, texts: &[String], _purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        let inputs: Vec<MultimodalInput> = texts.iter().map(|t| MultimodalInput { text: Some(t.clone()), ..Default::default() }).collect();
        let futs: Vec<_> = inputs.iter().map(|i| self.embed_input(i, ctx)).collect();
        let results: Vec<Result<MultimodalEmbedding>> = futures::stream::iter(futs).buffered(CONCURRENCY).collect().await;
        let mut vectors = Vec::with_capacity(texts.len());
        for r in results {
            vectors.push(r?.text.ok_or_else(|| bad("response has no textEmbedding"))?);
        }
        Ok(EmbeddingResult { vectors, usage: None, model: Some(self.model.clone()) })
    }
}
