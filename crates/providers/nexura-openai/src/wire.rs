//! Wire helpers shared by Chat Completions and Responses: attachments, schemas, usage.

use base64::Engine;
use nexura_core::{Attachment, AttachmentSource, NexuraError, Result, Usage};
use serde_json::{json, Value};

fn unsupported(provider: &str, a: &Attachment, why: &str) -> NexuraError {
    NexuraError::Capability { provider: provider.into(), capability: format!("attachment {} ({why})", a.mime_type) }
}

fn data_url(a: &Attachment, data: &str) -> String {
    format!("data:{};base64,{}", a.mime_type, data)
}

const IMAGE_TYPES: &[&str] = &["image/jpeg", "image/jpg", "image/png", "image/gif", "image/webp"];

fn audio_format(mime: &str) -> Option<&'static str> {
    match mime {
        "audio/wav" | "audio/x-wav" | "audio/wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        _ => None,
    }
}

fn decode_text(provider: &str, a: &Attachment, data: &str) -> Result<String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|_| unsupported(provider, a, "invalid base64"))?;
    let body = String::from_utf8_lossy(&bytes).into_owned();
    Ok(format!("[{}]\n{}", a.name.as_deref().unwrap_or("file"), body))
}

fn reject_gs(provider: &str, a: &Attachment) -> Result<()> {
    if let AttachmentSource::Url { url } = &a.source {
        if url.starts_with("gs://") {
            return Err(unsupported(provider, a, "gs:// URLs are not fetchable by this provider"));
        }
    }
    Ok(())
}

/// Chat Completions content parts for a user message.
pub(crate) fn chat_content_parts(provider: &str, text: Option<&str>, atts: &[Attachment]) -> Result<Vec<Value>> {
    let mut parts = Vec::new();
    if let Some(t) = text.filter(|t| !t.is_empty()) {
        parts.push(json!({"type": "text", "text": t}));
    }
    for a in atts {
        reject_gs(provider, a)?;
        let mime = a.mime_type.as_str();
        if IMAGE_TYPES.contains(&mime) {
            let url = match &a.source {
                AttachmentSource::Base64 { data } => data_url(a, data),
                AttachmentSource::Url { url } => url.clone(),
                AttachmentSource::FileId { .. } => return Err(unsupported(provider, a, "file ids are not accepted for images in chat completions")),
            };
            parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
        } else if mime == "application/pdf" {
            let file = match &a.source {
                AttachmentSource::Base64 { data } => json!({"filename": a.name.as_deref().unwrap_or("document.pdf"), "file_data": data_url(a, data)}),
                AttachmentSource::FileId { file_id } => json!({"file_id": file_id}),
                AttachmentSource::Url { .. } => return Err(unsupported(provider, a, "PDF must be inline or a file id")),
            };
            parts.push(json!({"type": "file", "file": file}));
        } else if let (Some(fmt), AttachmentSource::Base64 { data }) = (audio_format(mime), &a.source) {
            parts.push(json!({"type": "input_audio", "input_audio": {"data": data, "format": fmt}}));
        } else if let (true, AttachmentSource::Base64 { data }) = (mime.starts_with("text/"), &a.source) {
            parts.push(json!({"type": "text", "text": decode_text(provider, a, data)?}));
        } else {
            return Err(unsupported(provider, a, "supported: JPEG/PNG/GIF/WebP, PDF, WAV/MP3, inline text"));
        }
    }
    Ok(parts)
}

/// Responses API input parts for a user message.
pub(crate) fn responses_content_parts(provider: &str, text: Option<&str>, atts: &[Attachment]) -> Result<Vec<Value>> {
    let mut parts = Vec::new();
    if let Some(t) = text.filter(|t| !t.is_empty()) {
        parts.push(json!({"type": "input_text", "text": t}));
    }
    for a in atts {
        reject_gs(provider, a)?;
        let mime = a.mime_type.as_str();
        if IMAGE_TYPES.contains(&mime) {
            let part = match &a.source {
                AttachmentSource::Base64 { data } => json!({"type": "input_image", "image_url": data_url(a, data)}),
                AttachmentSource::Url { url } => json!({"type": "input_image", "image_url": url}),
                AttachmentSource::FileId { file_id } => json!({"type": "input_image", "file_id": file_id}),
            };
            parts.push(part);
        } else if mime == "application/pdf" {
            let part = match &a.source {
                AttachmentSource::Base64 { data } => {
                    json!({"type": "input_file", "filename": a.name.as_deref().unwrap_or("document.pdf"), "file_data": data_url(a, data)})
                }
                AttachmentSource::Url { url } => json!({"type": "input_file", "file_url": url}),
                AttachmentSource::FileId { file_id } => json!({"type": "input_file", "file_id": file_id}),
            };
            parts.push(part);
        } else if let (true, AttachmentSource::Base64 { data }) = (mime.starts_with("text/"), &a.source) {
            parts.push(json!({"type": "input_text", "text": decode_text(provider, a, data)?}));
        } else {
            return Err(unsupported(provider, a, "supported: JPEG/PNG/GIF/WebP, PDF, inline text"));
        }
    }
    Ok(parts)
}

/// True when `schema` already satisfies OpenAI strict mode (every object lists all properties
/// as required and forbids additional properties), so `strict: true` is safe to send.
pub(crate) fn strict_compatible(schema: &Value) -> bool {
    match schema {
        Value::Object(o) => {
            let is_object = o.get("type").and_then(Value::as_str) == Some("object") || o.contains_key("properties");
            if is_object {
                let Some(props) = o.get("properties").and_then(Value::as_object) else {
                    return false;
                };
                if o.get("additionalProperties") != Some(&Value::Bool(false)) {
                    return false;
                }
                let required: Vec<&str> = o.get("required").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
                if !props.keys().all(|k| required.contains(&k.as_str())) {
                    return false;
                }
                if !props.values().all(strict_compatible) {
                    return false;
                }
            }
            for key in ["items", "not"] {
                if let Some(s) = o.get(key) {
                    if !strict_compatible(s) {
                        return false;
                    }
                }
            }
            for key in ["anyOf", "oneOf", "allOf"] {
                if let Some(a) = o.get(key).and_then(Value::as_array) {
                    if !a.iter().all(strict_compatible) {
                        return false;
                    }
                }
            }
            for key in ["$defs", "definitions"] {
                if let Some(d) = o.get(key).and_then(Value::as_object) {
                    if !d.values().all(strict_compatible) {
                        return false;
                    }
                }
            }
            true
        }
        _ => true,
    }
}

fn num(v: Option<&Value>) -> Option<u64> {
    v.and_then(Value::as_u64)
}

/// Chat Completions `usage` object. `prompt_tokens` already includes cached tokens and
/// `completion_tokens` already includes reasoning tokens, so those are breakdowns only.
pub(crate) fn chat_usage(u: &Value) -> Usage {
    let pd = u.get("prompt_tokens_details");
    let cached = num(pd.and_then(|d| d.get("cached_tokens")));
    Usage {
        prompt_tokens: num(u.get("prompt_tokens")),
        completion_tokens: num(u.get("completion_tokens")),
        total_tokens: num(u.get("total_tokens")),
        cached_prompt_tokens: cached,
        cache_read_input_tokens: cached,
        cache_creation_input_tokens: num(pd.and_then(|d| d.get("cache_write_tokens"))),
        reasoning_tokens: num(u.get("completion_tokens_details").and_then(|d| d.get("reasoning_tokens"))),
        ..Default::default()
    }
}

/// Responses API `usage` object.
pub(crate) fn responses_usage(u: &Value) -> Usage {
    let ind = u.get("input_tokens_details");
    let cached = num(ind.and_then(|d| d.get("cached_tokens")));
    Usage {
        prompt_tokens: num(u.get("input_tokens")),
        completion_tokens: num(u.get("output_tokens")),
        total_tokens: num(u.get("total_tokens")),
        cached_prompt_tokens: cached,
        cache_read_input_tokens: cached,
        cache_creation_input_tokens: num(ind.and_then(|d| d.get("cache_write_tokens"))),
        reasoning_tokens: num(u.get("output_tokens_details").and_then(|d| d.get("reasoning_tokens"))),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_detection() {
        let ok = json!({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false});
        assert!(strict_compatible(&ok));
        let missing_required = json!({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}},"required":["a"],"additionalProperties":false});
        assert!(!strict_compatible(&missing_required));
        let open = json!({"type":"object","properties":{"a":{"type":"string"}},"required":["a"]});
        assert!(!strict_compatible(&open));
        let nested = json!({"type":"object","properties":{"n":{"type":"array","items":{"type":"object","properties":{}}}},"required":["n"],"additionalProperties":false});
        assert!(!strict_compatible(&nested));
    }

    #[test]
    fn usage_parsing() {
        let u = chat_usage(&json!({"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,
            "prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":2}}));
        assert_eq!(u.cached_prompt_tokens, Some(4));
        assert_eq!(u.cache_read_input_tokens, Some(4));
        assert_eq!(u.reasoning_tokens, Some(2));
        assert_eq!(u.total_tokens, Some(15));
        let r = responses_usage(&json!({"input_tokens":3,"output_tokens":4,"total_tokens":7,
            "input_tokens_details":{"cached_tokens":1},"output_tokens_details":{"reasoning_tokens":3}}));
        assert_eq!((r.prompt_tokens, r.completion_tokens, r.reasoning_tokens, r.cached_prompt_tokens), (Some(3), Some(4), Some(3), Some(1)));
        assert_eq!(chat_usage(&json!({})).prompt_tokens, None);
    }
}
