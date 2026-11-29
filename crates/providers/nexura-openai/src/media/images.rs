//! Image generation and editing (`images/generations`, `images/edits`).

use async_trait::async_trait;
use nexura_core::http::DynTransport;
use nexura_core::{ExecutionContext, GeneratedImage, ImageEditRequest, ImageGenerationRequest, ImageModel, ImageResult, Multipart, Result};
use serde_json::{json, Map, Value};

use super::{merge, parse_usage, spec_config, MediaClient};
use crate::config::OpenAIConfig;
use crate::spec::ProviderSpec;
use crate::spec_config::SpecOptions;

/// An [`ImageModel`] over an OpenAI-compatible images endpoint.
#[derive(Clone)]
pub struct OpenAIImages {
    inner: MediaClient,
}

impl OpenAIImages {
    /// Create an image client using the shared `reqwest` transport.
    pub fn new(config: OpenAIConfig, model: impl Into<String>) -> Self {
        Self { inner: MediaClient::new(config, model) }
    }

    /// Create an image client for a catalogue [`ProviderSpec`]; `NexuraError::Capability` unless
    /// the spec flags `images`.
    pub fn from_spec(spec: &ProviderSpec, model: &str, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Self::from_spec_with(spec, model, SpecOptions::default(), lookup_env)
    }

    /// Like [`from_spec`](Self::from_spec) with explicit key, base or API version.
    pub fn from_spec_with(spec: &ProviderSpec, model: &str, opts: SpecOptions, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Ok(Self::new(spec_config(spec, spec.images, "images", model, opts, lookup_env)?, model))
    }

    /// Replace the HTTP transport (tests inject `MockTransport`).
    pub fn with_transport(mut self, transport: DynTransport) -> Self {
        self.inner = self.inner.with_transport(transport);
        self
    }

    /// The JSON body of a generation request.
    pub fn build_generation_body(&self, req: &ImageGenerationRequest) -> Value {
        let mut body = Map::new();
        self.inner.put_model(&mut body);
        body.insert("prompt".into(), json!(req.prompt));
        if let Some(n) = req.n {
            body.insert("n".into(), json!(n));
        }
        let opt_str = [
            ("size", &req.size),
            ("quality", &req.quality),
            ("style", &req.style),
            ("response_format", &req.response_format),
            ("background", &req.background),
            ("output_format", &req.output_format),
            ("user", &req.user),
        ];
        for (k, v) in opt_str {
            if let Some(v) = v {
                body.insert(k.into(), json!(v));
            }
        }
        merge(&mut body, &req.extra);
        Value::Object(body)
    }

    /// The multipart form of an edit request (`image` for one file, `image[]` for several).
    pub fn build_edit_form(&self, req: &ImageEditRequest) -> Multipart {
        let mut form = Multipart::new();
        if !self.inner.is_azure() {
            form.text("model", &self.inner.model);
        }
        let field = if req.images.len() > 1 { "image[]" } else { "image" };
        for img in &req.images {
            form.file(field, img);
        }
        if let Some(mask) = &req.mask {
            form.file("mask", mask);
        }
        form.text("prompt", &req.prompt);
        if let Some(n) = req.n {
            form.text("n", &n.to_string());
        }
        let opt_str = [
            ("size", &req.size),
            ("quality", &req.quality),
            ("response_format", &req.response_format),
            ("background", &req.background),
            ("output_format", &req.output_format),
            ("user", &req.user),
        ];
        for (k, v) in opt_str {
            if let Some(v) = v {
                form.text(k, v);
            }
        }
        form.extra(&req.extra);
        form
    }

    fn parse(&self, v: &Value, size: Option<&String>, quality: Option<&String>) -> Result<ImageResult> {
        let data = v.get("data").and_then(Value::as_array).ok_or_else(|| self.inner.bad("image response has no data list"))?;
        let images: Vec<GeneratedImage> = data.iter().map(|d| serde_json::from_value(d.clone()).unwrap_or_default()).collect();
        let text = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        Ok(ImageResult {
            created: v.get("created").and_then(Value::as_i64).unwrap_or_else(now),
            data: images,
            usage: parse_usage(v),
            model: text("model"),
            size: text("size").or_else(|| size.filter(|s| s.as_str() != "auto").cloned()),
            quality: text("quality").or_else(|| quality.filter(|s| s.as_str() != "auto").cloned()),
        })
    }
}

fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or_default()
}

#[async_trait]
impl ImageModel for OpenAIImages {
    fn model_id(&self) -> &str {
        &self.inner.id
    }

    async fn generate_image(&self, request: ImageGenerationRequest, ctx: &ExecutionContext) -> Result<ImageResult> {
        request.validate()?;
        let req = self.inner.json_request("images/generations", &self.build_generation_body(&request), "application/json");
        let v = self.inner.send_json(req, "image", ctx).await?;
        self.parse(&v, request.size.as_ref(), request.quality.as_ref())
    }

    async fn edit_image(&self, request: ImageEditRequest, ctx: &ExecutionContext) -> Result<ImageResult> {
        request.validate()?;
        let req = self.inner.client.post_multipart(self.inner.url("images/edits"), self.build_edit_form(&request), "application/json");
        let v = self.inner.send_json(req, "image", ctx).await?;
        self.parse(&v, request.size.as_ref(), request.quality.as_ref())
    }
}
