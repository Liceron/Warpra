//! Non-chat model contracts: image generation and editing, text-to-speech, speech-to-text and
//! content moderation.
//!
//! Provider crates implement these traits; the gateway's `/images/*`, `/audio/*` and
//! `/moderations` endpoints call them through the model registry. Field names follow the OpenAI
//! HTTP API so the gateway can map request bodies one to one; anything a provider accepts beyond
//! the typed fields travels in `extra` and is merged into the provider request body.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::context::ExecutionContext;
use crate::error::{NexuraError, Result};
use crate::http::{ByteStream, HttpRequest};
use crate::message::Usage;

/// An uploaded file (audio for transcription, images for edits).
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryInput {
    /// Raw bytes.
    pub data: Bytes,
    /// File name as sent by the client (providers use the extension to detect the format).
    pub filename: String,
    /// MIME type, when known.
    pub content_type: Option<String>,
}

impl BinaryInput {
    /// A file with a name and no declared MIME type.
    pub fn new(data: impl Into<Bytes>, filename: impl Into<String>) -> Self {
        Self { data: data.into(), filename: filename.into(), content_type: None }
    }

    /// Set the MIME type.
    pub fn with_content_type(mut self, ct: impl Into<String>) -> Self {
        self.content_type = Some(ct.into());
        self
    }

    /// The declared MIME type, else one guessed from the file extension, else `application/octet-stream`.
    pub fn mime(&self) -> String {
        if let Some(ct) = &self.content_type {
            return ct.clone();
        }
        mime_from_filename(&self.filename).to_string()
    }
}

/// Best-effort MIME type for common audio and image extensions.
pub fn mime_from_filename(name: &str) -> &'static str {
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
    match ext.as_str() {
        "mp3" | "mpga" | "mpeg" => "audio/mpeg",
        "mp4" | "m4a" => "audio/mp4",
        "wav" => "audio/wav",
        "webm" => "audio/webm",
        "ogg" | "oga" => "audio/ogg",
        "flac" => "audio/flac",
        "opus" => "audio/opus",
        "aac" => "audio/aac",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        _ => "application/octet-stream",
    }
}

/// Content type for a text-to-speech `response_format` (`mp3` when unknown).
pub fn audio_content_type(format: Option<&str>) -> &'static str {
    match format.unwrap_or("mp3") {
        "opus" => "audio/opus",
        "aac" => "audio/aac",
        "flac" => "audio/flac",
        "wav" => "audio/wav",
        "pcm" => "audio/pcm",
        _ => "audio/mpeg",
    }
}

// ---------------------------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------------------------

/// `POST /images/generations`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ImageGenerationRequest {
    /// What to draw.
    pub prompt: String,
    /// Number of images (provider default when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// `1024x1024`, `1792x1024`, `auto`, ...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// `standard`, `hd`, `low`, `medium`, `high`, `auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    /// `vivid` or `natural` (DALL-E 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    /// `url` or `b64_json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// `transparent`, `opaque`, `auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    /// `png`, `jpeg`, `webp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    /// End-user id forwarded to the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// Provider-specific fields merged into the provider body.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

impl ImageGenerationRequest {
    /// A request for one prompt with provider defaults.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self { prompt: prompt.into(), ..Default::default() }
    }

    /// Reject empty prompts and `n == 0`.
    pub fn validate(&self) -> Result<()> {
        if self.prompt.trim().is_empty() {
            return Err(NexuraError::validation("image prompt must not be empty"));
        }
        if self.n == Some(0) {
            return Err(NexuraError::validation("n must be at least 1"));
        }
        Ok(())
    }
}

/// `POST /images/edits` (multipart).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageEditRequest {
    /// Edit instruction.
    pub prompt: String,
    /// Source image(s).
    pub images: Vec<BinaryInput>,
    /// Optional mask (transparent areas are edited).
    pub mask: Option<BinaryInput>,
    /// Number of images.
    pub n: Option<u32>,
    /// Output size.
    pub size: Option<String>,
    /// Quality tier.
    pub quality: Option<String>,
    /// `url` or `b64_json`.
    pub response_format: Option<String>,
    /// Background mode.
    pub background: Option<String>,
    /// Output encoding.
    pub output_format: Option<String>,
    /// End-user id.
    pub user: Option<String>,
    /// Extra form fields (string values).
    pub extra: Map<String, Value>,
}

impl ImageEditRequest {
    /// Reject an empty prompt, no images, or `n == 0`.
    pub fn validate(&self) -> Result<()> {
        if self.prompt.trim().is_empty() {
            return Err(NexuraError::validation("image edit prompt must not be empty"));
        }
        if self.images.is_empty() {
            return Err(NexuraError::validation("image edit needs at least one image"));
        }
        if self.n == Some(0) {
            return Err(NexuraError::validation("n must be at least 1"));
        }
        Ok(())
    }
}

/// One generated image: a URL or base64 data.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GeneratedImage {
    /// Hosted URL (`response_format: url`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Base64 image (`response_format: b64_json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// Prompt after provider rewriting (DALL-E 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
}

/// Result of an image generation or edit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ImageResult {
    /// Unix seconds.
    pub created: i64,
    /// Images, in order.
    pub data: Vec<GeneratedImage>,
    /// Token usage when the provider bills images by token (gpt-image-1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Model that answered, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Size actually produced (for per-image pricing), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// Quality actually produced (for per-image pricing), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
}

/// An image generation model.
#[async_trait]
pub trait ImageModel: Send + Sync {
    /// Provider/model identifier.
    fn model_id(&self) -> &str;

    /// Generate images from a prompt.
    async fn generate_image(&self, request: ImageGenerationRequest, ctx: &ExecutionContext) -> Result<ImageResult>;

    /// Edit images. Default: unsupported.
    async fn edit_image(&self, request: ImageEditRequest, ctx: &ExecutionContext) -> Result<ImageResult> {
        let _ = (request, ctx);
        Err(NexuraError::Capability { provider: self.model_id().to_string(), capability: "image edits".into() })
    }
}

#[async_trait]
impl<T: ImageModel + ?Sized> ImageModel for Arc<T> {
    fn model_id(&self) -> &str {
        (**self).model_id()
    }
    async fn generate_image(&self, request: ImageGenerationRequest, ctx: &ExecutionContext) -> Result<ImageResult> {
        (**self).generate_image(request, ctx).await
    }
    async fn edit_image(&self, request: ImageEditRequest, ctx: &ExecutionContext) -> Result<ImageResult> {
        (**self).edit_image(request, ctx).await
    }
}

// ---------------------------------------------------------------------------------------------
// Speech (text to speech)
// ---------------------------------------------------------------------------------------------

/// `POST /audio/speech`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeechRequest {
    /// Text to speak.
    pub input: String,
    /// Voice name (`alloy`, `nova`, ...).
    pub voice: String,
    /// `mp3` (default), `opus`, `aac`, `flac`, `wav`, `pcm`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// 0.25 to 4.0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    /// Voice instructions (gpt-4o-mini-tts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Provider-specific fields.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

impl SpeechRequest {
    /// Speak `input` with `voice`.
    pub fn new(input: impl Into<String>, voice: impl Into<String>) -> Self {
        Self { input: input.into(), voice: voice.into(), ..Default::default() }
    }

    /// Reject empty input or voice and out-of-range speed.
    pub fn validate(&self) -> Result<()> {
        if self.input.is_empty() {
            return Err(NexuraError::validation("speech input must not be empty"));
        }
        if self.voice.trim().is_empty() {
            return Err(NexuraError::validation("speech voice must not be empty"));
        }
        if let Some(s) = self.speed {
            if !(0.25..=4.0).contains(&s) {
                return Err(NexuraError::validation("speed must be between 0.25 and 4.0"));
            }
        }
        Ok(())
    }
}

/// Synthesised audio, streamed as it arrives from the provider.
pub struct SpeechAudio {
    /// MIME type of the audio.
    pub content_type: String,
    /// Audio bytes.
    pub body: ByteStream,
}

impl std::fmt::Debug for SpeechAudio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeechAudio").field("content_type", &self.content_type).finish_non_exhaustive()
    }
}

impl SpeechAudio {
    /// Audio already in memory.
    pub fn from_bytes(content_type: impl Into<String>, data: impl Into<Bytes>) -> Self {
        let data: Bytes = data.into();
        Self { content_type: content_type.into(), body: Box::pin(futures::stream::once(async move { Ok(data) })) }
    }

    /// Collect the whole stream.
    pub async fn collect(self) -> Result<Bytes> {
        use futures::StreamExt;
        let mut out = Vec::new();
        let mut s = self.body;
        while let Some(chunk) = s.next().await {
            out.extend_from_slice(&chunk?);
        }
        Ok(Bytes::from(out))
    }
}

/// A text-to-speech model.
#[async_trait]
pub trait SpeechModel: Send + Sync {
    /// Provider/model identifier.
    fn model_id(&self) -> &str;

    /// Synthesise speech.
    async fn synthesize(&self, request: SpeechRequest, ctx: &ExecutionContext) -> Result<SpeechAudio>;
}

#[async_trait]
impl<T: SpeechModel + ?Sized> SpeechModel for Arc<T> {
    fn model_id(&self) -> &str {
        (**self).model_id()
    }
    async fn synthesize(&self, request: SpeechRequest, ctx: &ExecutionContext) -> Result<SpeechAudio> {
        (**self).synthesize(request, ctx).await
    }
}

// ---------------------------------------------------------------------------------------------
// Transcription (speech to text)
// ---------------------------------------------------------------------------------------------

/// `POST /audio/transcriptions` and `/audio/translations` (multipart).
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionRequest {
    /// The audio file.
    pub file: BinaryInput,
    /// ISO-639-1 language hint (transcription only).
    pub language: Option<String>,
    /// Context prompt.
    pub prompt: Option<String>,
    /// `json` (default), `text`, `srt`, `verbose_json`, `vtt`.
    pub response_format: Option<String>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// `word` and/or `segment` (requires `verbose_json`).
    pub timestamp_granularities: Vec<String>,
    /// Extra form fields.
    pub extra: Map<String, Value>,
}

impl TranscriptionRequest {
    /// Transcribe `file` with provider defaults.
    pub fn new(file: BinaryInput) -> Self {
        Self { file, language: None, prompt: None, response_format: None, temperature: None, timestamp_granularities: Vec::new(), extra: Map::new() }
    }

    /// Reject an empty file.
    pub fn validate(&self) -> Result<()> {
        if self.file.data.is_empty() {
            return Err(NexuraError::validation("audio file must not be empty"));
        }
        Ok(())
    }
}

/// A transcription.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResult {
    /// Transcribed (or translated) text.
    pub text: String,
    /// Detected language, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Audio duration in seconds, when reported (used for per-second pricing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// Segment timestamps (`verbose_json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segments: Option<Value>,
    /// Word timestamps (`verbose_json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<Value>,
    /// Token usage, when the provider bills by token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// The provider's raw body for `text`, `srt` and `vtt` formats, returned verbatim to clients.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formatted: Option<String>,
}

/// A speech-to-text model.
#[async_trait]
pub trait TranscriptionModel: Send + Sync {
    /// Provider/model identifier.
    fn model_id(&self) -> &str;

    /// Transcribe audio in its own language.
    async fn transcribe(&self, request: TranscriptionRequest, ctx: &ExecutionContext) -> Result<TranscriptionResult>;

    /// Translate audio into English. Default: unsupported.
    async fn translate(&self, request: TranscriptionRequest, ctx: &ExecutionContext) -> Result<TranscriptionResult> {
        let _ = (request, ctx);
        Err(NexuraError::Capability { provider: self.model_id().to_string(), capability: "audio translations".into() })
    }
}

#[async_trait]
impl<T: TranscriptionModel + ?Sized> TranscriptionModel for Arc<T> {
    fn model_id(&self) -> &str {
        (**self).model_id()
    }
    async fn transcribe(&self, request: TranscriptionRequest, ctx: &ExecutionContext) -> Result<TranscriptionResult> {
        (**self).transcribe(request, ctx).await
    }
    async fn translate(&self, request: TranscriptionRequest, ctx: &ExecutionContext) -> Result<TranscriptionResult> {
        (**self).translate(request, ctx).await
    }
}

// ---------------------------------------------------------------------------------------------
// Moderation
// ---------------------------------------------------------------------------------------------

/// One moderation input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModerationInput {
    /// Text.
    Text {
        /// The text.
        text: String,
    },
    /// Image by URL or data URL.
    ImageUrl {
        /// `{ "url": ... }` in the OpenAI shape.
        image_url: ImageUrlRef,
    },
}

/// `{ "url": "..." }`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageUrlRef {
    /// URL or `data:` URL.
    pub url: String,
}

impl ModerationInput {
    /// A text input.
    pub fn text(t: impl Into<String>) -> Self {
        Self::Text { text: t.into() }
    }
}

/// `POST /moderations`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModerationRequest {
    /// Inputs, one verdict each.
    pub input: Vec<ModerationInput>,
}

impl ModerationRequest {
    /// Moderate plain texts.
    pub fn texts<I: IntoIterator<Item = S>, S: Into<String>>(texts: I) -> Self {
        Self { input: texts.into_iter().map(ModerationInput::text).collect() }
    }

    /// Reject an empty input list.
    pub fn validate(&self) -> Result<()> {
        if self.input.is_empty() {
            return Err(NexuraError::validation("moderation input must not be empty"));
        }
        Ok(())
    }
}

/// Verdict for one input.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModerationVerdict {
    /// Any category triggered.
    pub flagged: bool,
    /// Category name -> triggered.
    pub categories: BTreeMap<String, bool>,
    /// Category name -> score in 0..1.
    pub category_scores: BTreeMap<String, f64>,
    /// Category name -> input types that triggered it (omni models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category_applied_input_types: Option<BTreeMap<String, Vec<String>>>,
}

/// Result of a moderation call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModerationResult {
    /// Provider id (`modr-...`), when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Model that answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// One verdict per input, same order.
    pub results: Vec<ModerationVerdict>,
}

/// A moderation model.
#[async_trait]
pub trait ModerationModel: Send + Sync {
    /// Provider/model identifier.
    fn model_id(&self) -> &str;

    /// Classify each input.
    async fn moderate(&self, request: ModerationRequest, ctx: &ExecutionContext) -> Result<ModerationResult>;
}

#[async_trait]
impl<T: ModerationModel + ?Sized> ModerationModel for Arc<T> {
    fn model_id(&self) -> &str {
        (**self).model_id()
    }
    async fn moderate(&self, request: ModerationRequest, ctx: &ExecutionContext) -> Result<ModerationResult> {
        (**self).moderate(request, ctx).await
    }
}

// ---------------------------------------------------------------------------------------------
// multipart/form-data
// ---------------------------------------------------------------------------------------------

/// A hand-built `multipart/form-data` body for providers that take file uploads.
#[derive(Debug, Clone)]
pub struct Multipart {
    boundary: String,
    body: Vec<u8>,
}

impl Default for Multipart {
    fn default() -> Self {
        Self::new()
    }
}

fn header_safe(s: &str) -> String {
    s.chars().filter(|c| !matches!(c, '"' | '\r' | '\n' | '\\')).collect()
}

impl Multipart {
    /// An empty body with a fresh boundary.
    pub fn new() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or_default();
        Self { boundary: format!("----nexura{nanos:x}{n:x}"), body: Vec::new() }
    }

    /// The boundary string.
    pub fn boundary(&self) -> &str {
        &self.boundary
    }

    /// Add a text field.
    pub fn text(&mut self, name: &str, value: &str) -> &mut Self {
        self.body.extend_from_slice(
            format!("--{}\r\nContent-Disposition: form-data; name=\"{}\"\r\n\r\n{value}\r\n", self.boundary, header_safe(name)).as_bytes(),
        );
        self
    }

    /// Add a file field.
    pub fn file(&mut self, name: &str, file: &BinaryInput) -> &mut Self {
        self.body.extend_from_slice(
            format!(
                "--{}\r\nContent-Disposition: form-data; name=\"{}\"; filename=\"{}\"\r\nContent-Type: {}\r\n\r\n",
                self.boundary,
                header_safe(name),
                header_safe(&file.filename),
                header_safe(&file.mime())
            )
            .as_bytes(),
        );
        self.body.extend_from_slice(&file.data);
        self.body.extend_from_slice(b"\r\n");
        self
    }

    /// Add every scalar of `extra` as a text field (strings verbatim, other values as JSON).
    pub fn extra(&mut self, extra: &Map<String, Value>) -> &mut Self {
        for (k, v) in extra {
            match v {
                Value::Null => {}
                Value::String(s) => {
                    self.text(k, s);
                }
                other => {
                    self.text(k, &other.to_string());
                }
            }
        }
        self
    }

    /// The `content-type` header value.
    pub fn content_type(&self) -> String {
        format!("multipart/form-data; boundary={}", self.boundary)
    }

    /// Finish the body.
    pub fn finish(mut self) -> (String, Bytes) {
        self.body.extend_from_slice(format!("--{}--\r\n", self.boundary).as_bytes());
        (self.content_type(), Bytes::from(self.body))
    }

    /// Attach the finished body to `req` with its content type.
    pub fn apply(self, req: HttpRequest) -> HttpRequest {
        let (ct, body) = self.finish();
        req.header("content-type", ct).body(body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_rules() {
        assert!(ImageGenerationRequest::new(" ").validate().is_err());
        assert!(ImageGenerationRequest { n: Some(0), ..ImageGenerationRequest::new("cat") }.validate().is_err());
        assert!(ImageGenerationRequest::new("cat").validate().is_ok());
        assert!(SpeechRequest::new("hi", "alloy").validate().is_ok());
        assert!(SpeechRequest { speed: Some(5.0), ..SpeechRequest::new("hi", "alloy") }.validate().is_err());
        assert!(TranscriptionRequest::new(BinaryInput::new(Bytes::new(), "a.wav")).validate().is_err());
        assert!(ModerationRequest::default().validate().is_err());
        assert!(ImageEditRequest { prompt: "x".into(), ..Default::default() }.validate().is_err());
    }

    #[test]
    fn mime_guessing() {
        assert_eq!(BinaryInput::new(Bytes::from_static(b"x"), "talk.MP3").mime(), "audio/mpeg");
        assert_eq!(BinaryInput::new(Bytes::from_static(b"x"), "a.png").with_content_type("image/x").mime(), "image/x");
        assert_eq!(mime_from_filename("noext"), "application/octet-stream");
        assert_eq!(audio_content_type(Some("wav")), "audio/wav");
        assert_eq!(audio_content_type(None), "audio/mpeg");
    }

    #[test]
    fn multipart_body_shape() {
        let mut m = Multipart::new();
        m.text("model", "whisper-1").file("file", &BinaryInput::new(Bytes::from_static(b"RIFF"), "a\"b.wav"));
        let mut extra = Map::new();
        extra.insert("temperature".into(), serde_json::json!(0.2));
        m.extra(&extra);
        let b = m.boundary().to_string();
        let (ct, body) = m.finish();
        assert_eq!(ct, format!("multipart/form-data; boundary={b}"));
        let s = String::from_utf8(body.to_vec()).unwrap();
        assert!(s.contains("name=\"model\"\r\n\r\nwhisper-1\r\n"));
        assert!(s.contains("filename=\"ab.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n"));
        assert!(s.contains("name=\"temperature\"\r\n\r\n0.2\r\n"));
        assert!(s.ends_with(&format!("--{b}--\r\n")));
        assert_ne!(Multipart::new().boundary(), Multipart::new().boundary());
    }

    #[test]
    fn moderation_input_wire_shape() {
        let v = serde_json::to_value(ModerationInput::text("hi")).unwrap();
        assert_eq!(v, serde_json::json!({"type": "text", "text": "hi"}));
        let i: ModerationInput = serde_json::from_value(serde_json::json!({"type": "image_url", "image_url": {"url": "data:x"}})).unwrap();
        assert_eq!(i, ModerationInput::ImageUrl { image_url: ImageUrlRef { url: "data:x".into() } });
    }

    #[tokio::test]
    async fn speech_audio_collects() {
        let a = SpeechAudio::from_bytes("audio/mpeg", Bytes::from_static(b"abc"));
        assert_eq!(a.collect().await.unwrap(), Bytes::from_static(b"abc"));
    }
}
