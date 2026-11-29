//! Error mapping for the Cohere API.
//!
//! Docs: <https://docs.cohere.com/reference/errors> (status codes 400, 401, 403, 404, 422, 429,
//! 498, 499, 500, 501, 503, 504; body `{"message": "..."}`).

use std::time::Duration;

use nexura_core::error::NexuraError;
use nexura_core::http::safe_error_snippet;
use serde_json::Value;

/// Provider label used in every error.
pub const PROVIDER: &str = "cohere";

const CONTEXT_PHRASES: &[&str] = &[
    "too many tokens",
    "input is too long",
    "context length",
    "context window",
    "exceeds the maximum",
    "prompt is too long",
    "max_tokens_per_doc",
];

/// True when the message describes an over-long input.
pub fn is_context_length_message(message: &str) -> bool {
    let l = message.to_lowercase();
    CONTEXT_PHRASES.iter().any(|p| l.contains(p))
}

/// Map a failed HTTP response to a typed error. The API key is redacted from the message.
///
/// 401/403 -> auth; 429 -> rate limited (quota wording marks it non-retryable); >=500 -> server;
/// 400/413/422 with over-length wording -> context length; other 4xx -> client.
pub fn from_http_error(status: u16, retry_after: Option<Duration>, body: &str, api_key: Option<&str>) -> NexuraError {
    let secrets: Vec<&str> = api_key.into_iter().collect();
    let msg = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.get("message").and_then(Value::as_str).map(String::from))
        .unwrap_or_else(|| body.to_string());
    let message = safe_error_snippet(&msg, &secrets);
    let provider = PROVIDER.to_string();
    match status {
        401 | 403 => NexuraError::ProviderAuth { provider, message },
        429 => {
            let l = message.to_lowercase();
            NexuraError::ProviderRateLimited {
                provider,
                retry_after,
                quota_exceeded: l.contains("quota") || l.contains("monthly") || l.contains("trial key"),
                message,
            }
        }
        s if s >= 500 => NexuraError::ProviderServer { provider, status: s, message },
        s => {
            if matches!(s, 400 | 413 | 422) && is_context_length_message(&message) {
                NexuraError::ProviderContextLength { provider, message }
            } else {
                NexuraError::ProviderClient { provider, status: s, message, code: None }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping() {
        assert!(matches!(from_http_error(401, None, r#"{"message":"invalid api token"}"#, None), NexuraError::ProviderAuth { .. }));
        let e = from_http_error(429, Some(Duration::from_secs(3)), r#"{"message":"too many requests"}"#, None);
        assert_eq!(e.retry_after(), Some(Duration::from_secs(3)));
        assert!(e.is_retryable());
        let q = from_http_error(429, None, r#"{"message":"You are using a Trial key, which is limited to 1000 API calls / month"}"#, None);
        assert_eq!(q.code(), "PROVIDER_QUOTA_EXCEEDED");
        assert!(matches!(from_http_error(503, None, "down", None), NexuraError::ProviderServer { status: 503, .. }));
        assert!(matches!(from_http_error(504, None, "{}", None), NexuraError::ProviderServer { status: 504, .. }));
        assert!(matches!(
            from_http_error(400, None, r#"{"message":"too many tokens: size limit exceeded"}"#, None),
            NexuraError::ProviderContextLength { .. }
        ));
        assert!(matches!(from_http_error(422, None, r#"{"message":"bad field"}"#, None), NexuraError::ProviderClient { status: 422, .. }));
    }

    #[test]
    fn key_is_redacted() {
        let e = from_http_error(401, None, r#"{"message":"bad key abcd1234secret"}"#, Some("abcd1234secret"));
        assert!(!e.to_string().contains("abcd1234secret"));
    }
}
