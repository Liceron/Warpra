//! Error mapping for the Anthropic Messages API (port of Python `providers/errors.py` and the
//! Anthropic-specific handling in `provider.py`).
//!
//! Docs: <https://docs.anthropic.com/en/api/errors>

use std::sync::LazyLock;
use std::time::Duration;

use nexura_core::error::NexuraError;
use nexura_core::http::safe_error_snippet;
use regex::Regex;
use serde_json::Value;

/// Provider label used in every error.
pub const PROVIDER: &str = "anthropic";

static KEY_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)sk-ant-[a-zA-Z0-9_-]{20,}").expect("valid regex"));

/// Phrases providers use when the prompt exceeds the context window (matched case-insensitively).
const CONTEXT_LENGTH_PHRASES: &[&str] = &[
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "input is too long for requested model",
    "exceeds the maximum number of tokens",
    "input token count",
    "reduce the length of the messages",
    "exceeds the model's context window",
    "exceeds the context window",
    "decrease input length",
    "exceed context limit",
];

const QUOTA_CODES: &[&str] = &[
    "insufficient_quota",
    "credit_balance_exhausted",
    "billing_error",
    "organization_spend_limit_exceeded",
    "quota_exceeded",
];

/// Redact Anthropic credentials (`sk-ant-...` tokens and any explicit secret) from text.
pub fn redact(text: &str, secrets: &[&str]) -> String {
    let mut out = KEY_PATTERN.replace_all(text, "[REDACTED_ANTHROPIC_KEY]").into_owned();
    for s in secrets {
        if s.len() >= 4 {
            out = out.replace(s, "[redacted]");
        }
    }
    out
}

/// True when `message` says the prompt is longer than the model's context window.
pub fn is_context_length_message(message: &str) -> bool {
    let lower = message.to_lowercase();
    CONTEXT_LENGTH_PHRASES.iter().any(|p| lower.contains(p))
}

/// Status implied by an Anthropic error `type` (used for in-stream `error` events).
pub fn status_for_error_type(error_type: &str) -> Option<u16> {
    Some(match error_type {
        "invalid_request_error" => 400,
        "authentication_error" => 401,
        "billing_error" => 402,
        "permission_error" => 403,
        "not_found_error" => 404,
        "request_too_large" => 413,
        "rate_limit_error" => 429,
        "api_error" => 500,
        "timeout_error" => 504,
        "overloaded_error" => 529,
        _ => return None,
    })
}

/// Build the typed error for a failed status.
///
/// * 401/403 -> `ProviderAuth`; 429 -> `ProviderRateLimited` (quota codes are non-retryable);
/// * 5xx (including 529 overloaded) -> `ProviderServer`;
/// * 400/413/422 with context-window wording -> `ProviderContextLength`;
/// * content-filter codes -> `ProviderContentFilter`; everything else `ProviderClient`.
pub fn classify(
    status: u16,
    error_type: Option<&str>,
    message: &str,
    retry_after: Option<Duration>,
) -> NexuraError {
    let provider = PROVIDER.to_string();
    let message = message.to_string();
    let lower_type = error_type.map(str::to_lowercase);
    match status {
        401 | 403 => NexuraError::ProviderAuth { provider, message },
        429 => NexuraError::ProviderRateLimited {
            provider,
            message,
            retry_after,
            quota_exceeded: lower_type.as_deref().is_some_and(|t| QUOTA_CODES.contains(&t)),
        },
        s if s >= 500 => NexuraError::ProviderServer { provider, status: s, message },
        s => {
            if lower_type.as_deref().is_some_and(|t| t == "content_filter" || t == "content_policy_violation") {
                return NexuraError::ProviderContentFilter { provider, message };
            }
            if matches!(s, 400 | 413 | 422) && is_context_length_message(&message) {
                return NexuraError::ProviderContextLength { provider, message };
            }
            NexuraError::ProviderClient { provider, status: s, message, code: error_type.map(String::from) }
        }
    }
}

/// Map a non-success HTTP response (status, optional `retry-after`, raw body) to an error.
pub fn from_http_error(status: u16, retry_after: Option<Duration>, body: &str, api_key: Option<&str>) -> NexuraError {
    let secrets: Vec<&str> = api_key.into_iter().collect();
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let err = parsed.as_ref().and_then(|v| v.get("error"));
    let error_type = err.and_then(|e| e.get("type")).and_then(Value::as_str);
    let api_msg = err.and_then(|e| e.get("message")).and_then(Value::as_str);
    let raw = match api_msg {
        Some(m) => m.to_string(),
        None => body.to_string(),
    };
    let snippet = safe_error_snippet(&redact(&raw, &secrets), &secrets);
    let message = match error_type {
        Some(t) => format!("{t}: {snippet}"),
        None => snippet,
    };
    classify(status, error_type, &message, retry_after)
}

/// Map an in-stream `error` event payload (`{"type":"error","error":{"type","message"}}`).
pub fn from_stream_error(event: &Value, api_key: Option<&str>) -> NexuraError {
    let secrets: Vec<&str> = api_key.into_iter().collect();
    let err = event.get("error").filter(|e| e.is_object());
    let error_type = err.and_then(|e| e.get("type")).and_then(Value::as_str);
    let msg = err.and_then(|e| e.get("message")).and_then(Value::as_str).unwrap_or("stream error");
    let text = safe_error_snippet(&redact(msg, &secrets), &secrets);
    let message = format!("Anthropic streaming error ({}): {text}", error_type.unwrap_or("unknown"));
    match error_type.and_then(status_for_error_type) {
        Some(status) => classify(status, error_type, &message, None),
        None => NexuraError::ProviderResponse { provider: PROVIDER.into(), message },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auth_and_rate_limit() {
        let e = from_http_error(401, None, r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#, Some("sk-secret-value"));
        assert!(matches!(e, NexuraError::ProviderAuth { .. }));
        let e = from_http_error(429, Some(Duration::from_secs(7)), r#"{"error":{"type":"rate_limit_error","message":"slow down"}}"#, None);
        match e {
            NexuraError::ProviderRateLimited { retry_after, quota_exceeded, .. } => {
                assert_eq!(retry_after, Some(Duration::from_secs(7)));
                assert!(!quota_exceeded);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn overloaded_529_is_server() {
        let e = from_http_error(529, None, r#"{"error":{"type":"overloaded_error","message":"Overloaded"}}"#, None);
        assert!(matches!(e, NexuraError::ProviderServer { status: 529, .. }));
        assert!(e.is_retryable());
    }

    #[test]
    fn context_length_detection() {
        let e = from_http_error(400, None, r#"{"error":{"type":"invalid_request_error","message":"prompt is too long: 250000 tokens > 200000 maximum"}}"#, None);
        assert!(matches!(e, NexuraError::ProviderContextLength { .. }));
        let e = from_http_error(400, None, r#"{"error":{"type":"invalid_request_error","message":"max_tokens: required"}}"#, None);
        match e {
            NexuraError::ProviderClient { status, code, .. } => {
                assert_eq!(status, 400);
                assert_eq!(code.as_deref(), Some("invalid_request_error"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn secrets_are_redacted() {
        let body = r#"{"error":{"type":"authentication_error","message":"bad key sk-ant-api03-abcdefghijklmnopqrstuvwxyz and my-secret-key"}}"#;
        let e = from_http_error(401, None, body, Some("my-secret-key"));
        let s = e.to_string();
        assert!(!s.contains("abcdefghijklmnop"), "{s}");
        assert!(!s.contains("my-secret-key"), "{s}");
    }

    #[test]
    fn non_json_body_uses_snippet() {
        let e = from_http_error(502, None, "<html>bad gateway</html>", None);
        assert!(matches!(e, NexuraError::ProviderServer { status: 502, .. }));
        assert!(e.to_string().contains("bad gateway"));
    }

    #[test]
    fn stream_errors() {
        let ev = serde_json::json!({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}});
        assert!(matches!(from_stream_error(&ev, None), NexuraError::ProviderServer { status: 529, .. }));
        let ev = serde_json::json!({"type":"error","error":{"type":"mystery","message":"x"}});
        assert!(matches!(from_stream_error(&ev, None), NexuraError::ProviderResponse { .. }));
        let ev = serde_json::json!({"type":"error","error":{"type":"rate_limit_error","message":"x"}});
        assert!(matches!(from_stream_error(&ev, None), NexuraError::ProviderRateLimited { .. }));
    }
}
