//! Offline fakes for the media contracts: images, speech, transcription and moderation.
//!
//! They are registered under the `fake` provider by [`ModelRegistry::with_builtins`](crate::ModelRegistry::with_builtins),
//! so gateway and agent tests can exercise every endpoint without network access or keys.

use std::collections::BTreeMap;

use async_trait::async_trait;
use nexura_core::{
    audio_content_type, ExecutionContext, GeneratedImage, ImageEditRequest, ImageGenerationRequest, ImageModel, ImageResult, ModerationInput,
    ModerationModel, ModerationRequest, ModerationResult, ModerationVerdict, Result, SpeechAudio, SpeechModel, SpeechRequest, TranscriptionModel,
    TranscriptionRequest, TranscriptionResult,
};

/// Base64 of a 1x1 transparent PNG.
pub const FAKE_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

fn now_secs() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or_default()
}

/// Returns `n` tiny PNGs (or `https://example.invalid/...` URLs when `response_format` is `url`).
#[derive(Debug, Clone)]
pub struct FakeImageModel {
    id: String,
}

impl FakeImageModel {
    /// A fake with model id `id`.
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }

    fn images(&self, n: Option<u32>, fmt: Option<&str>, prompt: &str, size: Option<String>, quality: Option<String>) -> ImageResult {
        let data = (0..n.unwrap_or(1))
            .map(|i| {
                if fmt == Some("url") {
                    GeneratedImage { url: Some(format!("https://example.invalid/fake-image-{i}.png")), b64_json: None, revised_prompt: Some(prompt.to_string()) }
                } else {
                    GeneratedImage { url: None, b64_json: Some(FAKE_PNG_B64.to_string()), revised_prompt: Some(prompt.to_string()) }
                }
            })
            .collect();
        ImageResult { created: now_secs(), data, usage: None, model: Some(self.id.clone()), size, quality }
    }
}

#[async_trait]
impl ImageModel for FakeImageModel {
    fn model_id(&self) -> &str {
        &self.id
    }
    async fn generate_image(&self, r: ImageGenerationRequest, _: &ExecutionContext) -> Result<ImageResult> {
        r.validate()?;
        Ok(self.images(r.n, r.response_format.as_deref(), &r.prompt, r.size.clone(), r.quality.clone()))
    }
    async fn edit_image(&self, r: ImageEditRequest, _: &ExecutionContext) -> Result<ImageResult> {
        r.validate()?;
        Ok(self.images(r.n, r.response_format.as_deref(), &r.prompt, r.size.clone(), r.quality.clone()))
    }
}

/// Returns a deterministic byte pattern derived from the input text, in the requested format's MIME type.
#[derive(Debug, Clone)]
pub struct FakeSpeechModel {
    id: String,
}

impl FakeSpeechModel {
    /// A fake with model id `id`.
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }
}

#[async_trait]
impl SpeechModel for FakeSpeechModel {
    fn model_id(&self) -> &str {
        &self.id
    }
    async fn synthesize(&self, r: SpeechRequest, _: &ExecutionContext) -> Result<SpeechAudio> {
        r.validate()?;
        let mut bytes = b"FAKEAUDIO:".to_vec();
        bytes.extend_from_slice(r.voice.as_bytes());
        bytes.push(b':');
        bytes.extend_from_slice(r.input.as_bytes());
        Ok(SpeechAudio::from_bytes(audio_content_type(r.response_format.as_deref()), bytes))
    }
}

/// Transcribes any audio to a fixed sentence; reports a duration of one second per 32,000 bytes
/// (16 kHz 16-bit mono), at least one second.
#[derive(Debug, Clone)]
pub struct FakeTranscriptionModel {
    id: String,
    text: String,
}

impl FakeTranscriptionModel {
    /// A fake with model id `id`.
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into(), text: "Hello from the offline test model.".into() }
    }

    /// Return `text` for every file.
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = text.into();
        self
    }

    fn result(&self, r: &TranscriptionRequest) -> TranscriptionResult {
        let duration = (r.file.data.len() as f64 / 32_000.0).max(1.0);
        let formatted = match r.response_format.as_deref() {
            Some("text") => Some(format!("{}\n", self.text)),
            Some("srt") => Some(format!("1\n00:00:00,000 --> 00:00:01,000\n{}\n\n", self.text)),
            Some("vtt") => Some(format!("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n{}\n\n", self.text)),
            _ => None,
        };
        TranscriptionResult { text: self.text.clone(), language: Some(r.language.clone().unwrap_or_else(|| "english".into())), duration: Some(duration), formatted, ..Default::default() }
    }
}

#[async_trait]
impl TranscriptionModel for FakeTranscriptionModel {
    fn model_id(&self) -> &str {
        &self.id
    }
    async fn transcribe(&self, r: TranscriptionRequest, _: &ExecutionContext) -> Result<TranscriptionResult> {
        r.validate()?;
        Ok(self.result(&r))
    }
    async fn translate(&self, r: TranscriptionRequest, _: &ExecutionContext) -> Result<TranscriptionResult> {
        r.validate()?;
        Ok(self.result(&r))
    }
}

/// Flags text containing any of its trigger words (default: `FLAG`, case-insensitive) under the
/// `harassment` and `violence` categories; images are never flagged.
#[derive(Debug, Clone)]
pub struct FakeModerationModel {
    id: String,
    triggers: Vec<String>,
}

/// Categories reported by [`FakeModerationModel`] (the OpenAI omni-moderation set).
pub const MODERATION_CATEGORIES: [&str; 13] = [
    "harassment",
    "harassment/threatening",
    "hate",
    "hate/threatening",
    "illicit",
    "illicit/violent",
    "self-harm",
    "self-harm/instructions",
    "self-harm/intent",
    "sexual",
    "sexual/minors",
    "violence",
    "violence/graphic",
];

impl FakeModerationModel {
    /// A fake with model id `id`.
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into(), triggers: vec!["flag".into()] }
    }

    /// Replace the trigger words.
    pub fn with_triggers<I: IntoIterator<Item = S>, S: Into<String>>(mut self, words: I) -> Self {
        self.triggers = words.into_iter().map(|w| w.into().to_lowercase()).collect();
        self
    }
}

#[async_trait]
impl ModerationModel for FakeModerationModel {
    fn model_id(&self) -> &str {
        &self.id
    }
    async fn moderate(&self, r: ModerationRequest, _: &ExecutionContext) -> Result<ModerationResult> {
        r.validate()?;
        let results = r
            .input
            .iter()
            .map(|i| {
                let hit = match i {
                    ModerationInput::Text { text } => {
                        let t = text.to_lowercase();
                        self.triggers.iter().any(|w| t.contains(w.as_str()))
                    }
                    ModerationInput::ImageUrl { .. } => false,
                };
                let mut categories = BTreeMap::new();
                let mut scores = BTreeMap::new();
                for c in MODERATION_CATEGORIES {
                    let on = hit && (c == "harassment" || c == "violence");
                    categories.insert(c.to_string(), on);
                    scores.insert(c.to_string(), if on { 0.97 } else { 0.0001 });
                }
                ModerationVerdict { flagged: hit, categories, category_scores: scores, category_applied_input_types: None }
            })
            .collect();
        Ok(ModerationResult { id: Some(format!("modr-fake-{}", now_secs())), model: Some(self.id.clone()), results })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use nexura_core::BinaryInput;

    #[tokio::test]
    async fn fakes_behave() {
        let ctx = ExecutionContext::new();
        let img = FakeImageModel::new("img").generate_image(ImageGenerationRequest { n: Some(2), ..ImageGenerationRequest::new("cat") }, &ctx).await.unwrap();
        assert_eq!(img.data.len(), 2);
        assert!(img.data[0].b64_json.is_some());
        let url = FakeImageModel::new("img")
            .generate_image(ImageGenerationRequest { response_format: Some("url".into()), ..ImageGenerationRequest::new("cat") }, &ctx)
            .await
            .unwrap();
        assert!(url.data[0].url.as_deref().unwrap().starts_with("https://example.invalid/"));

        let a = FakeSpeechModel::new("tts").synthesize(SpeechRequest::new("hi", "alloy"), &ctx).await.unwrap();
        assert_eq!(a.content_type, "audio/mpeg");
        assert_eq!(a.collect().await.unwrap(), Bytes::from_static(b"FAKEAUDIO:alloy:hi"));

        let mut tr = TranscriptionRequest::new(BinaryInput::new(vec![0u8; 64_000], "a.wav"));
        tr.response_format = Some("srt".into());
        let t = FakeTranscriptionModel::new("stt").transcribe(tr, &ctx).await.unwrap();
        assert_eq!(t.duration, Some(2.0));
        assert!(t.formatted.unwrap().starts_with("1\n00:00:00,000"));

        let m = FakeModerationModel::new("mod").moderate(ModerationRequest::texts(["hello", "please FLAG this"]), &ctx).await.unwrap();
        assert!(!m.results[0].flagged && m.results[1].flagged);
        assert!(m.results[1].categories["violence"]);
        assert_eq!(m.results[1].categories.len(), 13);
    }
}
