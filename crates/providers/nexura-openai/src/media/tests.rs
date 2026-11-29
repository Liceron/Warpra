use bytes::Bytes;
use nexura_core::http::{HttpRequest, MockResponse, MockTransport};
use nexura_core::{
    BinaryInput, ExecutionContext, ImageEditRequest, ImageGenerationRequest, ImageModel, ImageUrlRef, ModerationInput, ModerationModel, ModerationRequest,
    NexuraError, SpeechModel, SpeechRequest, TranscriptionModel, TranscriptionRequest,
};
use serde_json::{json, Map};

use super::*;
use crate::config::OpenAIConfig;
use crate::spec::ProviderCatalog;
use crate::testutil::header;

/// One parsed multipart part.
#[derive(Debug)]
struct Part {
    name: String,
    filename: Option<String>,
    content_type: Option<String>,
    data: Vec<u8>,
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    hay[from..].windows(needle.len()).position(|w| w == needle).map(|i| i + from)
}

fn parse_multipart(req: &HttpRequest) -> Vec<Part> {
    let ct = header(req, "content-type").expect("content-type");
    let boundary = ct.strip_prefix("multipart/form-data; boundary=").expect("multipart content type");
    let body = req.body.as_ref().expect("body");
    let delim = format!("--{boundary}").into_bytes();
    let mut parts = Vec::new();
    let mut pos = find(body, &delim, 0).expect("first boundary") + delim.len();
    loop {
        if body[pos..].starts_with(b"--") {
            break;
        }
        assert!(body[pos..].starts_with(b"\r\n"));
        pos += 2;
        let head_end = find(body, b"\r\n\r\n", pos).unwrap();
        let head = String::from_utf8(body[pos..head_end].to_vec()).unwrap();
        let data_start = head_end + 4;
        let next = find(body, &[b"\r\n".as_slice(), &delim].concat(), data_start).expect("closing boundary");
        let (mut name, mut filename, mut content_type) = (String::new(), None, None);
        for line in head.split("\r\n") {
            let (k, v) = line.split_once(": ").unwrap();
            if k.eq_ignore_ascii_case("content-disposition") {
                for seg in v.split("; ") {
                    if let Some(n) = seg.strip_prefix("name=\"") {
                        name = n.trim_end_matches('"').to_string();
                    } else if let Some(f) = seg.strip_prefix("filename=\"") {
                        filename = Some(f.trim_end_matches('"').to_string());
                    }
                }
            } else if k.eq_ignore_ascii_case("content-type") {
                content_type = Some(v.to_string());
            }
        }
        parts.push(Part { name, filename, content_type, data: body[data_start..next].to_vec() });
        pos = next + 2 + delim.len();
    }
    parts
}

fn text_of(parts: &[Part], name: &str) -> Vec<String> {
    parts.iter().filter(|p| p.name == name && p.filename.is_none()).map(|p| String::from_utf8(p.data.clone()).unwrap()).collect()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::new()
}

fn images(cfg: OpenAIConfig) -> (OpenAIImages, MockTransport) {
    let t = MockTransport::new();
    (OpenAIImages::new(cfg, "gpt-image-1").with_transport(t.clone().arc()), t)
}

fn speech(cfg: OpenAIConfig) -> (OpenAISpeech, MockTransport) {
    let t = MockTransport::new();
    (OpenAISpeech::new(cfg, "tts-1").with_transport(t.clone().arc()), t)
}

fn stt(cfg: OpenAIConfig) -> (OpenAITranscription, MockTransport) {
    let t = MockTransport::new();
    (OpenAITranscription::new(cfg, "whisper-1").with_transport(t.clone().arc()), t)
}

fn moderation(cfg: OpenAIConfig) -> (OpenAIModeration, MockTransport) {
    let t = MockTransport::new();
    (OpenAIModeration::new(cfg, "omni-moderation-latest").with_transport(t.clone().arc()), t)
}

fn azure() -> OpenAIConfig {
    OpenAIConfig::azure_openai("https://r.openai.azure.com", "dep1", "2024-10-21", "azk")
}

fn audio() -> BinaryInput {
    BinaryInput::new(Bytes::from_static(b"RIFFdata"), "clip.wav")
}

// ------------------------------------------------------------------------------- images

#[tokio::test]
async fn image_generation_request_and_response() {
    let cfg = OpenAIConfig::openai("sk-k").with_organization("org-1").with_project("proj-1");
    let (m, t) = images(cfg);
    t.push(MockResponse::json(
        200,
        json!({"created": 1700000000, "data": [{"b64_json": "QUJD", "revised_prompt": "a cat"}, {"url": "https://x/y.png"}],
               "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}, "size": "1024x1024", "quality": "high"}),
    ));
    let mut extra = Map::new();
    extra.insert("moderation".into(), json!("low"));
    let req = ImageGenerationRequest {
        n: Some(2),
        size: Some("1024x1024".into()),
        quality: Some("high".into()),
        style: Some("vivid".into()),
        response_format: Some("b64_json".into()),
        background: Some("transparent".into()),
        output_format: Some("png".into()),
        user: Some("u1".into()),
        extra,
        ..ImageGenerationRequest::new("a cat")
    };
    let r = m.generate_image(req, &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.method.as_str(), "POST");
    assert_eq!(rq.url, "https://api.openai.com/v1/images/generations");
    assert_eq!(header(&rq, "authorization"), Some("Bearer sk-k"));
    assert_eq!(header(&rq, "openai-organization"), Some("org-1"));
    assert_eq!(header(&rq, "openai-project"), Some("proj-1"));
    assert_eq!(header(&rq, "content-type"), Some("application/json"));
    assert_eq!(
        rq.json_body().unwrap(),
        json!({"model": "gpt-image-1", "prompt": "a cat", "n": 2, "size": "1024x1024", "quality": "high", "style": "vivid",
               "response_format": "b64_json", "background": "transparent", "output_format": "png", "user": "u1", "moderation": "low"})
    );
    assert_eq!(r.created, 1700000000);
    assert_eq!(r.data.len(), 2);
    assert_eq!(r.data[0].b64_json.as_deref(), Some("QUJD"));
    assert_eq!(r.data[0].revised_prompt.as_deref(), Some("a cat"));
    assert_eq!(r.data[1].url.as_deref(), Some("https://x/y.png"));
    let u = r.usage.unwrap();
    assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (Some(10), Some(20), Some(30)));
    assert_eq!(r.size.as_deref(), Some("1024x1024"));
    assert_eq!(r.quality.as_deref(), Some("high"));
    assert_eq!(m.model_id(), "openai:gpt-image-1");
}

#[tokio::test]
async fn image_generation_minimal_body_and_request_fallbacks() {
    let (m, t) = images(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, json!({"created": 5, "data": [{"url": "u"}]})));
    let req = ImageGenerationRequest { size: Some("512x512".into()), quality: Some("auto".into()), ..ImageGenerationRequest::new("x") };
    let r = m.generate_image(req, &ctx()).await.unwrap();
    assert_eq!(t.last_request().unwrap().json_body().unwrap(), json!({"model": "gpt-image-1", "prompt": "x", "size": "512x512", "quality": "auto"}));
    assert_eq!(r.size.as_deref(), Some("512x512"));
    assert_eq!(r.quality, None, "auto is not a priced quality");
    assert!(r.usage.is_none());
}

#[tokio::test]
async fn image_validation_and_bad_responses() {
    let (m, t) = images(OpenAIConfig::openai("k"));
    assert!(matches!(m.generate_image(ImageGenerationRequest::new(" "), &ctx()).await.unwrap_err(), NexuraError::Validation { .. }));
    assert!(t.requests().is_empty());
    t.push(MockResponse::json(200, json!({"nodata": true})));
    assert!(matches!(m.generate_image(ImageGenerationRequest::new("x"), &ctx()).await.unwrap_err(), NexuraError::ProviderResponse { .. }));
    t.push(MockResponse::text(200, "not json"));
    assert!(matches!(m.generate_image(ImageGenerationRequest::new("x"), &ctx()).await.unwrap_err(), NexuraError::ProviderResponse { .. }));
}

#[tokio::test]
async fn image_edit_single_image_multipart() {
    let (m, t) = images(OpenAIConfig::openai("sk-k"));
    t.push(MockResponse::json(200, json!({"created": 1, "data": [{"b64_json": "AAAA"}]})));
    let mut extra = Map::new();
    extra.insert("input_fidelity".into(), json!("high"));
    extra.insert("compression".into(), json!(80));
    let req = ImageEditRequest {
        prompt: "add a hat".into(),
        images: vec![BinaryInput::new(Bytes::from_static(b"\x89PNGone"), "cat.png")],
        mask: Some(BinaryInput::new(Bytes::from_static(b"MASK"), "mask.png")),
        n: Some(1),
        size: Some("1024x1024".into()),
        quality: Some("medium".into()),
        response_format: Some("b64_json".into()),
        background: Some("opaque".into()),
        output_format: Some("webp".into()),
        user: Some("u".into()),
        extra,
    };
    let r = m.edit_image(req, &ctx()).await.unwrap();
    assert_eq!(r.data[0].b64_json.as_deref(), Some("AAAA"));
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://api.openai.com/v1/images/edits");
    assert_eq!(header(&rq, "authorization"), Some("Bearer sk-k"));
    assert!(header(&rq, "content-type").unwrap().starts_with("multipart/form-data; boundary="));
    let parts = parse_multipart(&rq);
    let img: Vec<_> = parts.iter().filter(|p| p.name == "image").collect();
    assert_eq!(img.len(), 1);
    assert_eq!(img[0].filename.as_deref(), Some("cat.png"));
    assert_eq!(img[0].content_type.as_deref(), Some("image/png"));
    assert_eq!(img[0].data, b"\x89PNGone");
    assert!(parts.iter().all(|p| p.name != "image[]"));
    let mask = parts.iter().find(|p| p.name == "mask").unwrap();
    assert_eq!((mask.filename.as_deref(), mask.data.as_slice()), (Some("mask.png"), b"MASK".as_slice()));
    for (k, v) in [
        ("model", "gpt-image-1"),
        ("prompt", "add a hat"),
        ("n", "1"),
        ("size", "1024x1024"),
        ("quality", "medium"),
        ("response_format", "b64_json"),
        ("background", "opaque"),
        ("output_format", "webp"),
        ("user", "u"),
        ("input_fidelity", "high"),
        ("compression", "80"),
    ] {
        assert_eq!(text_of(&parts, k), vec![v.to_string()], "field {k}");
    }
}

#[tokio::test]
async fn image_edit_multiple_images_use_array_field() {
    let (m, t) = images(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, json!({"created": 1, "data": [{"url": "u"}]})));
    let req = ImageEditRequest {
        prompt: "merge".into(),
        images: vec![BinaryInput::new(Bytes::from_static(b"a"), "a.png"), BinaryInput::new(Bytes::from_static(b"b"), "b.jpg")],
        ..Default::default()
    };
    m.edit_image(req, &ctx()).await.unwrap();
    let parts = parse_multipart(&t.last_request().unwrap());
    let imgs: Vec<_> = parts.iter().filter(|p| p.name == "image[]").collect();
    assert_eq!(imgs.len(), 2);
    assert_eq!(imgs[1].filename.as_deref(), Some("b.jpg"));
    assert_eq!(imgs[1].content_type.as_deref(), Some("image/jpeg"));
    assert!(parts.iter().all(|p| p.name != "image" && p.name != "mask"));
    assert!(m.edit_image(ImageEditRequest { prompt: "x".into(), ..Default::default() }, &ctx()).await.is_err());
}

#[tokio::test]
async fn image_azure_urls_headers_and_no_model_field() {
    let (m, t) = images(azure());
    t.push(MockResponse::json(200, json!({"created": 1, "data": [{"url": "u"}]})));
    t.push(MockResponse::json(200, json!({"created": 1, "data": [{"url": "u"}]})));
    m.generate_image(ImageGenerationRequest::new("x"), &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://r.openai.azure.com/openai/deployments/dep1/images/generations?api-version=2024-10-21");
    assert_eq!(header(&rq, "api-key"), Some("azk"));
    assert!(header(&rq, "authorization").is_none());
    assert_eq!(rq.json_body().unwrap(), json!({"prompt": "x"}));
    let req = ImageEditRequest { prompt: "e".into(), images: vec![BinaryInput::new(Bytes::from_static(b"a"), "a.png")], ..Default::default() };
    m.edit_image(req, &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://r.openai.azure.com/openai/deployments/dep1/images/edits?api-version=2024-10-21");
    assert_eq!(header(&rq, "api-key"), Some("azk"));
    assert!(text_of(&parse_multipart(&rq), "model").is_empty());
}

// ------------------------------------------------------------------------------- speech

#[tokio::test]
async fn speech_request_and_streamed_body() {
    let (m, t) = speech(OpenAIConfig::openai("sk-k"));
    let mut resp = MockResponse::text(200, "");
    resp.chunks = vec![Bytes::from_static(b"ID3"), Bytes::from_static(b"-chunk2"), Bytes::from_static(b"-chunk3")];
    t.push(resp.with_header("content-type", "audio/mpeg"));
    let mut extra = Map::new();
    extra.insert("stream_format".into(), json!("audio"));
    let req = SpeechRequest {
        response_format: Some("mp3".into()),
        speed: Some(1.25),
        instructions: Some("calm".into()),
        extra,
        ..SpeechRequest::new("Hello there", "nova")
    };
    let audio = m.synthesize(req, &ctx()).await.unwrap();
    assert_eq!(audio.content_type, "audio/mpeg");
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://api.openai.com/v1/audio/speech");
    assert_eq!(header(&rq, "authorization"), Some("Bearer sk-k"));
    assert_eq!(header(&rq, "content-type"), Some("application/json"));
    assert_eq!(
        rq.json_body().unwrap(),
        json!({"model": "tts-1", "input": "Hello there", "voice": "nova", "response_format": "mp3", "speed": 1.25, "instructions": "calm", "stream_format": "audio"})
    );
    // the body is a real stream: chunks arrive one by one
    use futures::StreamExt;
    let mut body = audio.body;
    assert_eq!(body.next().await.unwrap().unwrap(), Bytes::from_static(b"ID3"));
    assert_eq!(body.next().await.unwrap().unwrap(), Bytes::from_static(b"-chunk2"));
    assert_eq!(body.next().await.unwrap().unwrap(), Bytes::from_static(b"-chunk3"));
    assert!(body.next().await.is_none());
}

#[tokio::test]
async fn speech_content_type_falls_back_to_format() {
    let (m, t) = speech(OpenAIConfig::openai("k"));
    t.push(MockResponse::text(200, "WAVDATA"));
    let a = m.synthesize(SpeechRequest { response_format: Some("wav".into()), ..SpeechRequest::new("x", "alloy") }, &ctx()).await.unwrap();
    assert_eq!(a.content_type, "audio/wav");
    assert_eq!(a.collect().await.unwrap(), Bytes::from_static(b"WAVDATA"));
    t.push(MockResponse::text(200, "x").with_header("content-type", "application/octet-stream"));
    let a = m.synthesize(SpeechRequest::new("x", "alloy"), &ctx()).await.unwrap();
    assert_eq!(a.content_type, "audio/mpeg");
    t.push(MockResponse::text(200, "x").with_header("content-type", "audio/ogg; codecs=opus"));
    let a = m.synthesize(SpeechRequest::new("x", "alloy"), &ctx()).await.unwrap();
    assert_eq!(a.content_type, "audio/ogg");
    assert!(m.synthesize(SpeechRequest::new("", "alloy"), &ctx()).await.is_err());
}

#[tokio::test]
async fn speech_azure() {
    let (m, t) = speech(azure());
    t.push(MockResponse::text(200, "x"));
    m.synthesize(SpeechRequest::new("hi", "alloy"), &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://r.openai.azure.com/openai/deployments/dep1/audio/speech?api-version=2024-10-21");
    assert_eq!(header(&rq, "api-key"), Some("azk"));
    assert_eq!(rq.json_body().unwrap(), json!({"input": "hi", "voice": "alloy"}));
}

// ------------------------------------------------------------------------------- transcription

#[tokio::test]
async fn transcription_multipart_and_json_response() {
    let (m, t) = stt(OpenAIConfig::openai("sk-k"));
    t.push(MockResponse::json(200, json!({"text": "hello world", "usage": {"type": "tokens", "input_tokens": 14, "output_tokens": 45, "total_tokens": 59}})));
    let mut extra = Map::new();
    extra.insert("chunking_strategy".into(), json!("auto"));
    let req = TranscriptionRequest {
        language: Some("en".into()),
        prompt: Some("names: Ada".into()),
        response_format: Some("json".into()),
        temperature: Some(0.5),
        timestamp_granularities: vec!["word".into(), "segment".into()],
        extra,
        ..TranscriptionRequest::new(audio())
    };
    let r = m.transcribe(req, &ctx()).await.unwrap();
    assert_eq!(r.text, "hello world");
    assert!(r.formatted.is_none());
    let u = r.usage.unwrap();
    assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (Some(14), Some(45), Some(59)));
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://api.openai.com/v1/audio/transcriptions");
    assert_eq!(header(&rq, "authorization"), Some("Bearer sk-k"));
    let ct = header(&rq, "content-type").unwrap();
    assert!(ct.starts_with("multipart/form-data; boundary=----nexura"), "{ct}");
    let parts = parse_multipart(&rq);
    let file = parts.iter().find(|p| p.name == "file").unwrap();
    assert_eq!((file.filename.as_deref(), file.content_type.as_deref()), (Some("clip.wav"), Some("audio/wav")));
    assert_eq!(file.data, b"RIFFdata");
    assert_eq!(text_of(&parts, "model"), ["whisper-1"]);
    assert_eq!(text_of(&parts, "language"), ["en"]);
    assert_eq!(text_of(&parts, "prompt"), ["names: Ada"]);
    assert_eq!(text_of(&parts, "response_format"), ["json"]);
    assert_eq!(text_of(&parts, "temperature"), ["0.5"]);
    assert_eq!(text_of(&parts, "timestamp_granularities[]"), ["word", "segment"]);
    assert_eq!(text_of(&parts, "chunking_strategy"), ["auto"]);
}

#[tokio::test]
async fn transcription_verbose_json() {
    let (m, t) = stt(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(
        200,
        json!({"task": "transcribe", "language": "english", "duration": 8.47, "text": "The beach",
               "words": [{"word": "The", "start": 0.0, "end": 0.4}], "segments": [{"id": 0, "text": "The beach", "start": 0.0, "end": 3.2}],
               "usage": {"type": "duration", "seconds": 9}}),
    ));
    let req = TranscriptionRequest { response_format: Some("verbose_json".into()), ..TranscriptionRequest::new(audio()) };
    let r = m.transcribe(req, &ctx()).await.unwrap();
    assert_eq!(r.language.as_deref(), Some("english"));
    assert_eq!(r.duration, Some(8.47));
    assert_eq!(r.words.unwrap()[0]["word"], "The");
    assert_eq!(r.segments.unwrap()[0]["end"], 3.2);
    assert!(r.usage.is_none(), "duration usage carries no tokens");
    // duration falls back to usage.seconds
    t.push(MockResponse::json(200, json!({"text": "x", "usage": {"type": "duration", "seconds": 12.0}})));
    let r = m.transcribe(TranscriptionRequest::new(audio()), &ctx()).await.unwrap();
    assert_eq!(r.duration, Some(12.0));
    // minimal body without response_format
    let parts = parse_multipart(&t.last_request().unwrap());
    assert!(text_of(&parts, "response_format").is_empty() && text_of(&parts, "language").is_empty());
}

#[tokio::test]
async fn transcription_text_srt_vtt_keep_raw_body() {
    let (m, t) = stt(OpenAIConfig::openai("k"));
    for (fmt, body) in [("text", "hello\n"), ("srt", "1\n00:00:00,000 --> 00:00:01,000\nhello\n"), ("vtt", "WEBVTT\n\n00:00.000 --> 00:01.000\nhello\n")] {
        t.push(MockResponse::text(200, body));
        let req = TranscriptionRequest { response_format: Some(fmt.into()), ..TranscriptionRequest::new(audio()) };
        let r = m.transcribe(req, &ctx()).await.unwrap();
        assert_eq!(r.formatted.as_deref(), Some(body), "{fmt}");
        assert_eq!(r.text, body);
        assert!(r.duration.is_none() && r.segments.is_none());
        assert_eq!(text_of(&parse_multipart(&t.last_request().unwrap()), "response_format"), [fmt]);
    }
}

#[tokio::test]
async fn translation_uses_translations_route_without_language() {
    let (m, t) = stt(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, json!({"text": "hello"})));
    let req = TranscriptionRequest { language: Some("fr".into()), ..TranscriptionRequest::new(audio()) };
    let r = m.translate(req, &ctx()).await.unwrap();
    assert_eq!(r.text, "hello");
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://api.openai.com/v1/audio/translations");
    assert!(text_of(&parse_multipart(&rq), "language").is_empty());
}

#[tokio::test]
async fn transcription_azure_and_errors() {
    let (m, t) = stt(azure());
    t.push(MockResponse::json(200, json!({"text": "t"})));
    m.transcribe(TranscriptionRequest::new(audio()), &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://r.openai.azure.com/openai/deployments/dep1/audio/transcriptions?api-version=2024-10-21");
    assert_eq!(header(&rq, "api-key"), Some("azk"));
    assert!(text_of(&parse_multipart(&rq), "model").is_empty());
    t.push(MockResponse::json(200, json!({"text": "t"})));
    m.translate(TranscriptionRequest::new(audio()), &ctx()).await.unwrap();
    assert_eq!(t.last_request().unwrap().url, "https://r.openai.azure.com/openai/deployments/dep1/audio/translations?api-version=2024-10-21");
    t.push(MockResponse::json(200, json!({"nope": 1})));
    assert!(matches!(m.transcribe(TranscriptionRequest::new(audio()), &ctx()).await.unwrap_err(), NexuraError::ProviderResponse { .. }));
    assert!(m.transcribe(TranscriptionRequest::new(BinaryInput::new(Bytes::new(), "a.wav")), &ctx()).await.is_err());
}

// ------------------------------------------------------------------------------- moderation

#[tokio::test]
async fn moderation_text_inputs_are_plain_strings() {
    let (m, t) = moderation(OpenAIConfig::openai("sk-k"));
    t.push(MockResponse::json(
        200,
        json!({"id": "modr-1", "model": "omni-moderation-latest", "results": [
            {"flagged": true, "categories": {"violence": true, "hate": false}, "category_scores": {"violence": 0.91, "hate": 0.01},
             "category_applied_input_types": {"violence": ["text", "image"], "hate": ["text"]}},
            {"flagged": false, "categories": {"violence": false}, "category_scores": {"violence": 0.0}}]}),
    ));
    let r = m.moderate(ModerationRequest::texts(["a", "b"]), &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://api.openai.com/v1/moderations");
    assert_eq!(header(&rq, "authorization"), Some("Bearer sk-k"));
    assert_eq!(rq.json_body().unwrap(), json!({"model": "omni-moderation-latest", "input": ["a", "b"]}));
    assert_eq!(r.id.as_deref(), Some("modr-1"));
    assert_eq!(r.model.as_deref(), Some("omni-moderation-latest"));
    assert_eq!(r.results.len(), 2);
    assert!(r.results[0].flagged && !r.results[1].flagged);
    assert!(r.results[0].categories["violence"]);
    assert_eq!(r.results[0].category_scores["violence"], 0.91);
    assert_eq!(r.results[0].category_applied_input_types.as_ref().unwrap()["violence"], ["text", "image"]);
    assert!(r.results[1].category_applied_input_types.is_none());
}

#[tokio::test]
async fn moderation_mixed_inputs_are_typed_parts() {
    let (m, t) = moderation(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(200, json!({"results": [{"flagged": false, "categories": {}, "category_scores": {}}]})));
    let req = ModerationRequest {
        input: vec![ModerationInput::text("hi"), ModerationInput::ImageUrl { image_url: ImageUrlRef { url: "https://x/i.png".into() } }],
    };
    let r = m.moderate(req, &ctx()).await.unwrap();
    assert!(r.id.is_none());
    assert_eq!(
        t.last_request().unwrap().json_body().unwrap()["input"],
        json!([{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "https://x/i.png"}}])
    );
    assert!(m.moderate(ModerationRequest::default(), &ctx()).await.is_err());
    t.push(MockResponse::json(200, json!({"x": 1})));
    assert!(matches!(m.moderate(ModerationRequest::texts(["a"]), &ctx()).await.unwrap_err(), NexuraError::ProviderResponse { .. }));
}

// ------------------------------------------------------------------------------- errors

fn err_body(code: &str, msg: &str) -> serde_json::Value {
    json!({"error": {"message": msg, "type": "t", "code": code}})
}

#[tokio::test]
async fn http_errors_map_like_chat_for_every_model() {
    let key = "sk-secretsecretsecretsecretsecret";
    let (img, ti) = images(OpenAIConfig::openai(key));
    let (sp, ts) = speech(OpenAIConfig::openai(key));
    let (tr, tt) = stt(OpenAIConfig::openai(key));
    let (mo, tm) = moderation(OpenAIConfig::openai(key));
    for t in [&ti, &ts, &tt, &tm] {
        t.push(MockResponse::json(401, err_body("invalid_api_key", &format!("Incorrect API key provided: {key}"))));
        t.push(MockResponse::json(429, err_body("rate_limit_exceeded", "slow")).with_header("retry-after", "7"));
        t.push(MockResponse::json(400, err_body("invalid_request_error", "bad size")));
        t.push(MockResponse::json(500, err_body("server_error", "boom")));
    }
    macro_rules! four {
        ($call:expr) => {{
            let e1 = $call.await.unwrap_err();
            let e2 = $call.await.unwrap_err();
            let e3 = $call.await.unwrap_err();
            let e4 = $call.await.unwrap_err();
            (e1, e2, e3, e4)
        }};
    }
    let c = ctx();
    let results = vec![
        four!(img.generate_image(ImageGenerationRequest::new("x"), &c)),
        four!(async { sp.synthesize(SpeechRequest::new("x", "v"), &c).await.map(|_| ()) }),
        four!(tr.transcribe(TranscriptionRequest::new(audio()), &c)),
        four!(mo.moderate(ModerationRequest::texts(["x"]), &c)),
    ];
    for (e1, e2, e3, e4) in results {
        match &e1 {
            NexuraError::ProviderAuth { provider, message } => {
                assert_eq!(provider, "openai");
                assert!(!message.contains(key), "{message}");
                assert!(message.contains("HTTP 401"));
            }
            other => panic!("{other:?}"),
        }
        match e2 {
            NexuraError::ProviderRateLimited { retry_after, quota_exceeded, .. } => {
                assert_eq!(retry_after, Some(std::time::Duration::from_secs(7)));
                assert!(!quota_exceeded);
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(e3, NexuraError::ProviderClient { status: 400, .. }), "{e3:?}");
        assert!(matches!(e4, NexuraError::ProviderServer { status: 500, .. }), "{e4:?}");
    }
}

#[tokio::test]
async fn edit_http_error_is_mapped() {
    let (m, t) = images(OpenAIConfig::openai("k"));
    t.push(MockResponse::json(400, err_body("invalid_request_error", "bad image")));
    let req = ImageEditRequest { prompt: "e".into(), images: vec![BinaryInput::new(Bytes::from_static(b"a"), "a.png")], ..Default::default() };
    assert!(matches!(m.edit_image(req, &ctx()).await.unwrap_err(), NexuraError::ProviderClient { status: 400, .. }));
}

#[tokio::test]
async fn cancelled_context_sends_nothing() {
    let (m, t) = moderation(OpenAIConfig::openai("k"));
    let c = ctx();
    c.cancel.cancel();
    assert!(matches!(m.moderate(ModerationRequest::texts(["a"]), &c).await.unwrap_err(), NexuraError::Cancelled));
    assert!(t.requests().is_empty());
}

// ------------------------------------------------------------------------------- spec flags

fn spec(slug: &str) -> &'static crate::spec::ProviderSpec {
    ProviderCatalog::builtin().get(slug).unwrap_or_else(|| panic!("no spec for {slug}"))
}

fn env(name: &str) -> Option<String> {
    matches!(name, "GROQ_API_KEY" | "TOGETHER_API_KEY" | "AI21_API_KEY").then(|| "key-1".to_string())
}

#[test]
fn spec_flags_default_false_and_are_set_conservatively() {
    let c = ProviderCatalog::builtin();
    let flagged = |f: fn(&crate::spec::ProviderSpec) -> bool| {
        let mut v: Vec<&str> = c.iter().filter(|s| f(s)).map(|s| s.slug.as_str()).collect();
        v.sort_unstable();
        v
    };
    assert_eq!(flagged(|s| s.images), ["deepinfra", "together_ai"]);
    assert_eq!(flagged(|s| s.speech), ["deepinfra", "groq"]);
    assert_eq!(flagged(|s| s.transcription), ["deepinfra", "groq"]);
    assert!(flagged(|s| s.moderation).is_empty());
    assert!(!spec("ai21").images);
}

#[tokio::test]
async fn spec_constructors_respect_flags_and_build_urls() {
    // groq: speech + transcription
    let t = MockTransport::new();
    let m = OpenAISpeech::from_spec(spec("groq"), "playai-tts", env).unwrap().with_transport(t.clone().arc());
    t.push(MockResponse::text(200, "x"));
    m.synthesize(SpeechRequest::new("hi", "Fritz-PlayAI"), &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://api.groq.com/openai/v1/audio/speech");
    assert_eq!(header(&rq, "authorization"), Some("Bearer key-1"));
    assert_eq!(rq.json_body().unwrap()["model"], "playai-tts");
    assert_eq!(m.model_id(), "groq:playai-tts");

    let t = MockTransport::new();
    let m = OpenAITranscription::from_spec(spec("groq"), "whisper-large-v3", env).unwrap().with_transport(t.clone().arc());
    t.push(MockResponse::json(200, json!({"text": "t"})));
    m.transcribe(TranscriptionRequest::new(audio()), &ctx()).await.unwrap();
    assert_eq!(t.last_request().unwrap().url, "https://api.groq.com/openai/v1/audio/transcriptions");

    // together_ai: images only
    let t = MockTransport::new();
    let m = OpenAIImages::from_spec(spec("together_ai"), "black-forest-labs/FLUX.1-schnell", env).unwrap().with_transport(t.clone().arc());
    t.push(MockResponse::json(200, json!({"data": [{"url": "u"}]})));
    m.generate_image(ImageGenerationRequest::new("x"), &ctx()).await.unwrap();
    assert_eq!(t.last_request().unwrap().url, "https://api.together.ai/v1/images/generations");

    // deepinfra: all three, base under /v1/openai
    let t = MockTransport::new();
    let m = OpenAITranscription::from_spec(spec("deepinfra"), "openai/whisper-large-v3", |n| (n == "DEEPINFRA_API_KEY").then(|| "k".to_string())).unwrap().with_transport(t.clone().arc());
    t.push(MockResponse::json(200, json!({"text": "t"})));
    m.translate(TranscriptionRequest::new(audio()), &ctx()).await.unwrap();
    assert_eq!(t.last_request().unwrap().url, "https://api.deepinfra.com/v1/openai/audio/translations");

    // not flagged -> capability error naming the provider
    for r in [
        OpenAIImages::from_spec(spec("groq"), "m", env).err().map(|e| e.to_string()),
        OpenAISpeech::from_spec(spec("together_ai"), "m", env).err().map(|e| e.to_string()),
        OpenAITranscription::from_spec(spec("together_ai"), "m", env).err().map(|e| e.to_string()),
        OpenAIModeration::from_spec(spec("groq"), "m", env).err().map(|e| e.to_string()),
    ] {
        let e = r.expect("must not offer the capability");
        assert!(e.contains("groq") || e.contains("together_ai"), "{e}");
    }
    let e = OpenAIImages::from_spec(spec("ai21"), "m", env).err().unwrap();
    assert!(matches!(e, NexuraError::Capability { ref provider, .. } if provider == "ai21"));
    // options override base and key
    let opts = crate::SpecOptions { api_key: Some("explicit".into()), api_base: Some("https://gw.example/v1".into()), ..Default::default() };
    let t = MockTransport::new();
    let m = OpenAISpeech::from_spec_with(spec("groq"), "m", opts, |_| None).unwrap().with_transport(t.clone().arc());
    t.push(MockResponse::text(200, "x"));
    m.synthesize(SpeechRequest::new("hi", "v"), &ctx()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://gw.example/v1/audio/speech");
    assert_eq!(header(&rq, "authorization"), Some("Bearer explicit"));
}

#[test]
fn spec_json_flags_parse_and_unknown_flag_is_rejected() {
    let ok = r#"{"x": {"base_url": "https://h/v1", "api_key_env": "X_KEY", "images": true, "moderation": true}}"#;
    let c = ProviderCatalog::from_json_sources(&[ok]).unwrap();
    let s = c.get("x").unwrap();
    assert!(s.images && s.moderation && !s.speech && !s.transcription);
    assert!(ProviderCatalog::from_json_sources(&[r#"{"x": {"base_url": "https://h/v1", "api_key_env": "K", "video": true}}"#]).is_err());
}
