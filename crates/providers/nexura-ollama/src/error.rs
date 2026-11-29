//! Error mapping for the Ollama API (error bodies are `{"error": "message"}`).

use std::time::Duration;

use nexura_core::error::NexuraError;
use nexura_core::http::safe_error_snippet;
use serde_json::Value;

/// Provider label used in every error.
pub const PROVIDER: &str = "ollama";

/// True when the message says the input exceeded the context window.
pub fn is_context_length_message(message: &str) -> bool {
    let l = message.to_lowercase();
    ["context length", "context window", "prompt too long", "input length exceeds", "exceeds the context", "too many tokens"].iter().any(|p| l.contains(p))
}

/// Map a failed HTTP response to a typed error; the bearer token is redacted.
///
/// 401/403 -> auth; 429 -> rate limited; >=500 -> server; 400/413 with over-length wording ->
/// context length; other 4xx (incl. 404 "model not found") -> client.
pub fn from_http_error(status: u16, retry_after: Option<Duration>, body: &str, api_key: Option<&str>) -> NexuraError {
    let secrets: Vec<&str> = api_key.into_iter().collect();
    let raw = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.get("error").and_then(Value::as_str).map(String::from))
        .unwrap_or_else(|| body.to_string());
    let message = safe_error_snippet(&raw, &secrets);
    let provider = PROVIDER.to_string();
    match status {
        401 | 403 => NexuraError::ProviderAuth { provider, message },
        429 => NexuraError::ProviderRateLimited { provider, message, retry_after, quota_exceeded: false },
        s if s >= 500 => NexuraError::ProviderServer { provider, status: s, message },
        s if matches!(s, 400 | 413) && is_context_length_message(&message) => NexuraError::ProviderContextLength { provider, message },
        s => NexuraError::ProviderClient { provider, status: s, message, code: None },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping() {
        assert!(matches!(from_http_error(401, None, r#"{"error":"unauthorized"}"#, None), NexuraError::ProviderAuth { .. }));
        assert!(matches!(from_http_error(429, None, r#"{"error":"limit"}"#, None), NexuraError::ProviderRateLimited { .. }));
        assert!(matches!(from_http_error(503, None, r#"{"error":"server busy"}"#, None), NexuraError::ProviderServer { .. }));
        assert!(matches!(
            from_http_error(400, None, r#"{"error":"input length exceeds the context length"}"#, None),
            NexuraError::ProviderContextLength { .. }
        ));
        let e = from_http_error(404, None, r#"{"error":"model 'x' not found, try pulling it first"}"#, None);
        assert!(matches!(e, NexuraError::ProviderClient { status: 404, .. }));
        assert!(e.to_string().contains("not found"));
    }

    #[test]
    fn token_redacted() {
        let e = from_http_error(401, None, r#"{"error":"bad token tok123456"}"#, Some("tok123456"));
        assert!(!e.to_string().contains("tok123456"));
    }
}
