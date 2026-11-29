//! HTTP status / error-body to [`NexuraError`] mapping and secret masking.

use std::time::Duration;

use nexura_core::http::{safe_error_snippet, HttpResponse};
use nexura_core::NexuraError;
use serde_json::Value;

/// Error codes meaning an exhausted quota or spend limit rather than a transient throttle.
const QUOTA_CODES: &[&str] = &[
    "insufficient_quota",
    "insufficient_quota_error",
    "credit_balance_exhausted",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "billing_hard_limit_reached",
    "quota_exceeded",
];

const CONTENT_FILTER_CODES: &[&str] = &["content_filter", "content_policy_violation"];

const CONTEXT_PHRASES: &[&str] = &[
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "input is too long for requested model",
    "exceeds the maximum number of tokens",
    "reduce the length of the messages",
    "exceeds the model's context window",
    "exceeds the context window",
    "decrease input length",
    "exceed context limit",
    "maximum prompt length",
    "exceeds the available context size",
];

/// Redact credential-looking tokens (`sk-...`, `key-...`, `Bearer ...`) from text.
pub fn mask_secrets(text: &str) -> String {
    fn token_len(s: &str) -> usize {
        s.bytes().take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')).count()
    }
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut prev_alnum = false;
    while i < text.len() {
        let rest = &text[i..];
        if !prev_alnum {
            let mut hit = None;
            for prefix in ["sk-", "key-"] {
                if let Some(tail) = rest.strip_prefix(prefix) {
                    let n = token_len(tail);
                    if n >= 20 {
                        hit = Some(prefix.len() + n);
                    }
                }
            }
            if hit.is_none() && rest.len() >= 7 && rest.is_char_boundary(7) && rest[..7].eq_ignore_ascii_case("bearer ") {
                let n = token_len(&rest[7..]);
                if n >= 20 {
                    hit = Some(7 + n);
                }
            }
            if let Some(len) = hit {
                out.push_str("[REDACTED_SECRET]");
                i += len;
                prev_alnum = false;
                continue;
            }
        }
        let ch = rest.chars().next().unwrap_or(' ');
        prev_alnum = ch.is_ascii_alphanumeric();
        out.push(ch);
        i += ch.len_utf8().max(1);
    }
    out
}

fn sanitize(msg: &str, secrets: &[&str]) -> String {
    let mut s = msg.to_string();
    for sec in secrets {
        if !sec.is_empty() {
            s = s.replace(sec, "[redacted]");
        }
    }
    mask_secrets(&safe_error_snippet(&s, secrets))
}

struct Parsed {
    message: String,
    codes: Vec<String>,
}

fn parse_error_body(body: &str) -> Parsed {
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return Parsed { message: body.to_string(), codes: Vec::new() };
    };
    parse_error_value(&v, body)
}

fn str_of(v: &Value) -> Option<String> {
    v.as_str().filter(|s| !s.is_empty()).map(str::to_string)
}

fn parse_error_value(v: &Value, fallback: &str) -> Parsed {
    let mut codes = Vec::new();
    let mut message = None;
    let err = v.get("error").unwrap_or(v);
    match err {
        Value::Object(o) => {
            for k in ["code", "type", "status"] {
                if let Some(s) = o.get(k).and_then(str_of) {
                    codes.push(s);
                }
            }
            message = o.get("message").and_then(str_of);
        }
        Value::String(s) => message = Some(s.clone()),
        _ => {}
    }
    if message.is_none() {
        message = v.get("message").and_then(str_of).or_else(|| match v.get("detail") {
            Some(Value::String(s)) => Some(s.clone()),
            Some(d @ (Value::Array(_) | Value::Object(_))) => Some(d.to_string()),
            _ => None,
        });
    }
    Parsed { message: message.unwrap_or_else(|| fallback.to_string()), codes }
}

fn has_code(codes: &[String], set: &[&str]) -> bool {
    codes.iter().any(|c| set.contains(&c.to_ascii_lowercase().as_str()))
}

fn is_context_length(codes: &[String], message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    has_code(codes, &["context_length_exceeded"]) || CONTEXT_PHRASES.iter().any(|p| m.contains(p))
}

fn is_quota(codes: &[String], message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    codes.iter().any(|c| {
        let l = c.to_ascii_lowercase();
        QUOTA_CODES.contains(&l.as_str()) || l.contains("perday")
    }) || m.contains("exceeded your current quota")
        || m.contains("insufficient_quota")
}

/// Map a failed HTTP response (status + already-read body) to a typed error.
///
/// * 401/403 -> `ProviderAuth`
/// * 429 -> `ProviderRateLimited` (`quota_exceeded` for quota codes; `retry_after` from the header)
/// * 4xx context-window wording/code -> `ProviderContextLength`
/// * 4xx content filter code -> `ProviderContentFilter`
/// * other 4xx -> `ProviderClient`; 5xx -> `ProviderServer`
///
/// `secrets` (the API key) and credential-looking tokens are redacted and the body is truncated.
pub fn map_error_response(provider: &str, status: u16, retry_after: Option<Duration>, body: &str, secrets: &[&str]) -> NexuraError {
    let parsed = parse_error_body(body);
    let message = format!("HTTP {status}: {}", sanitize(&parsed.message, secrets));
    let provider = provider.to_string();
    match status {
        401 | 403 => NexuraError::ProviderAuth { provider, message },
        429 => NexuraError::ProviderRateLimited {
            quota_exceeded: is_quota(&parsed.codes, &parsed.message),
            provider,
            message,
            retry_after,
        },
        400..=499 => {
            if has_code(&parsed.codes, CONTENT_FILTER_CODES) {
                NexuraError::ProviderContentFilter { provider, message }
            } else if is_context_length(&parsed.codes, &parsed.message) {
                NexuraError::ProviderContextLength { provider, message }
            } else {
                NexuraError::ProviderClient { provider, status, message, code: parsed.codes.first().cloned() }
            }
        }
        500..=599 => NexuraError::ProviderServer { provider, status, message },
        _ => NexuraError::ProviderResponse { provider, message: format!("unexpected HTTP status {status}") },
    }
}

/// Read the body of a failed response and map it with [`map_error_response`].
pub async fn error_from_response(provider: &str, resp: HttpResponse, secrets: &[&str]) -> NexuraError {
    let status = resp.status;
    let retry_after = resp.retry_after();
    let body = resp.text().await.unwrap_or_default();
    map_error_response(provider, status, retry_after, &body, secrets)
}

/// Map an error object delivered inside a 200 response (streaming `error` chunks, Responses
/// `response.failed`). `err` is the `error` object or the event itself.
pub fn error_from_payload(provider: &str, err: &Value, secrets: &[&str]) -> NexuraError {
    let parsed = parse_error_value(err, "no message");
    let message = sanitize(&parsed.message, secrets);
    let provider = provider.to_string();
    let lower: Vec<String> = parsed.codes.iter().map(|c| c.to_ascii_lowercase()).collect();
    let any = |needles: &[&str]| lower.iter().any(|c| needles.iter().any(|n| c.contains(n)));
    if has_code(&parsed.codes, CONTENT_FILTER_CODES) {
        NexuraError::ProviderContentFilter { provider, message }
    } else if is_context_length(&parsed.codes, &parsed.message) {
        NexuraError::ProviderContextLength { provider, message }
    } else if is_quota(&parsed.codes, &parsed.message) {
        NexuraError::ProviderRateLimited { provider, message, retry_after: None, quota_exceeded: true }
    } else if any(&["rate_limit"]) {
        NexuraError::ProviderRateLimited { provider, message, retry_after: None, quota_exceeded: false }
    } else if any(&["invalid_api_key", "authentication", "unauthorized", "permission"]) {
        NexuraError::ProviderAuth { provider, message }
    } else if any(&["server_error", "overloaded", "service_unavailable", "internal_error", "unavailable"]) {
        NexuraError::ProviderServer { provider, status: 500, message }
    } else {
        NexuraError::ProviderResponse { provider, message }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body(code: &str, msg: &str) -> String {
        json!({"error": {"message": msg, "type": "t", "code": code}}).to_string()
    }

    #[test]
    fn auth_statuses() {
        for s in [401, 403] {
            let e = map_error_response("openai", s, None, &body("invalid_api_key", "Incorrect API key"), &[]);
            assert!(matches!(e, NexuraError::ProviderAuth { .. }), "{e:?}");
        }
    }

    #[test]
    fn rate_limit_with_retry_after() {
        let e = map_error_response("openai", 429, Some(Duration::from_secs(7)), &body("rate_limit_exceeded", "slow down"), &[]);
        match e {
            NexuraError::ProviderRateLimited { retry_after, quota_exceeded, .. } => {
                assert_eq!(retry_after, Some(Duration::from_secs(7)));
                assert!(!quota_exceeded);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn quota_codes_detected() {
        for code in ["insufficient_quota", "billing_hard_limit_reached", "QUOTA_EXCEEDED"] {
            let e = map_error_response("openai", 429, None, &body(code, "x"), &[]);
            assert_eq!(e.code(), "PROVIDER_QUOTA_EXCEEDED", "{code}");
            assert!(!e.is_retryable());
        }
        let e = map_error_response("openai", 429, None, "{\"error\":{\"message\":\"You exceeded your current quota\"}}", &[]);
        assert_eq!(e.code(), "PROVIDER_QUOTA_EXCEEDED");
    }

    #[test]
    fn context_length_by_code_and_phrase() {
        let e = map_error_response("openai", 400, None, &body("context_length_exceeded", "too long"), &[]);
        assert!(matches!(e, NexuraError::ProviderContextLength { .. }));
        let e = map_error_response("vllm", 400, None, &body("x", "This model's maximum context length is 8192 tokens"), &[]);
        assert!(matches!(e, NexuraError::ProviderContextLength { .. }));
    }

    #[test]
    fn content_filter() {
        let e = map_error_response("azure_openai", 400, None, &body("content_filter", "blocked"), &[]);
        assert!(matches!(e, NexuraError::ProviderContentFilter { .. }));
    }

    #[test]
    fn other_client_and_server() {
        let e = map_error_response("openai", 422, None, &body("invalid_request_error", "bad"), &[]);
        match e {
            NexuraError::ProviderClient { status, code, .. } => {
                assert_eq!(status, 422);
                assert_eq!(code.as_deref(), Some("invalid_request_error"));
            }
            other => panic!("{other:?}"),
        }
        let e = map_error_response("openai", 503, None, "overloaded", &[]);
        assert!(matches!(e, NexuraError::ProviderServer { status: 503, .. }));
        assert!(e.is_retryable());
    }

    #[test]
    fn secrets_are_never_leaked() {
        let key = "my-actual-key-value";
        let b = body("x", &format!("bad key {key} and sk-abcdefghijklmnopqrstuvwxyz0123 plus Bearer abcdefghijklmnopqrstuvwxyz"));
        let e = map_error_response("openai", 400, None, &b, &[key]);
        let s = e.to_string();
        assert!(!s.contains(key), "{s}");
        assert!(!s.contains("abcdefghijklmnopqrstuvwxyz"), "{s}");
    }

    #[test]
    fn secret_straddling_truncation_is_redacted() {
        let key = "K".repeat(40);
        let msg = format!("{}{}", "a".repeat(480), key);
        let e = map_error_response("openai", 400, None, &msg, &[&key]);
        assert!(!e.to_string().contains("KKKKK"));
    }

    #[test]
    fn payload_errors() {
        let e = error_from_payload("openai", &json!({"code": "insufficient_quota", "message": "m"}), &[]);
        assert_eq!(e.code(), "PROVIDER_QUOTA_EXCEEDED");
        let e = error_from_payload("openai", &json!({"code": "server_error", "message": "m"}), &[]);
        assert!(matches!(e, NexuraError::ProviderServer { .. }));
        let e = error_from_payload("openai", &json!({"code": "weird", "message": "m"}), &[]);
        assert!(matches!(e, NexuraError::ProviderResponse { .. }));
    }

    #[test]
    fn non_json_body_is_truncated() {
        let e = map_error_response("x", 500, None, &"z".repeat(5000), &[]);
        assert!(e.to_string().len() < 700);
    }
}
