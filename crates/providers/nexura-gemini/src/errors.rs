//! HTTP / body error classification for Gemini and Vertex AI (port of the Python
//! `providers/errors.py` + Gemini provider rules).
//!
//! Error bodies follow `google.rpc.Status`: `{"error": {"code", "message", "status", "details": [...]}}`.
//! See <https://cloud.google.com/apis/design/errors>.

use std::time::Duration;

use nexura_core::NexuraError;
use nexura_core::http::safe_error_snippet;
use serde_json::Value;

/// Reasons that mean the API key itself is bad (Gemini answers 400 INVALID_ARGUMENT).
const AUTH_REASONS: &[&str] = &["API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_SERVICE_BLOCKED"];

/// Quota codes that need the account owner to act (not a transient throttle).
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
    "input token count",
    "reduce the length of the messages",
    "exceeds the model's context window",
    "exceeds the context window",
    "decrease input length",
];

/// Where an error came from, for message wording and secret redaction.
#[derive(Debug, Clone, Default)]
pub struct ErrorContext {
    /// `Some(project)` for Vertex AI (adds IAM/API-enablement hints on 401/403).
    pub vertex_project: Option<String>,
    /// Secret values (API key, bearer token) to redact from any echoed message.
    pub secrets: Vec<String>,
}

/// Provider label used in errors.
pub fn provider_name(vertex: bool) -> &'static str {
    if vertex { "vertex" } else { "gemini" }
}

/// Machine-readable codes in a JSON error body: `error.code` (if a string), `error.type`,
/// `error.status`, `details[].reason` and `details[].violations[].quotaId`.
pub fn error_body_codes(body: &Value) -> Vec<String> {
    let Some(err) = body.get("error").and_then(Value::as_object) else { return vec![] };
    let mut codes = Vec::new();
    for key in ["code", "type", "status"] {
        if let Some(s) = err.get(key).and_then(Value::as_str)
            && !s.is_empty()
        {
            codes.push(s.to_string());
        }
    }
    for d in err.get("details").and_then(Value::as_array).into_iter().flatten() {
        if let Some(r) = d.get("reason").and_then(Value::as_str)
            && !r.is_empty()
        {
            codes.push(r.to_string());
        }
        for v in d.get("violations").and_then(Value::as_array).into_iter().flatten() {
            if let Some(q) = v.get("quotaId").and_then(Value::as_str) {
                codes.push(q.to_string());
            }
        }
    }
    codes
}

/// Wait time from a `google.rpc.RetryInfo` detail (`"retryDelay": "37s"`).
pub fn google_retry_delay(body: &Value) -> Option<Duration> {
    let details = body.get("error")?.get("details")?.as_array()?;
    for d in details {
        if !d.get("@type").and_then(Value::as_str).is_some_and(|t| t.ends_with("google.rpc.RetryInfo")) {
            continue;
        }
        let delay = d.get("retryDelay").and_then(Value::as_str)?;
        let secs: f64 = delay.strip_suffix('s')?.parse().ok()?;
        if secs.is_finite() && secs >= 0.0 {
            return Some(Duration::from_secs_f64(secs));
        }
    }
    None
}

/// True when the codes say a quota or spend limit is exhausted (not a short throttle).
pub fn is_quota_code(codes: &[String]) -> bool {
    codes.iter().any(|c| {
        let l = c.to_lowercase();
        QUOTA_CODES.contains(&l.as_str()) || l.contains("perday")
    })
}

fn safe_codes(codes: &[String]) -> String {
    // Only well-formed UPPER_SNAKE status/reason codes, never free text.
    let mut seen: Vec<&str> = Vec::new();
    for c in codes {
        if is_code_like(c) && !seen.contains(&c.as_str()) {
            seen.push(c);
        }
    }
    if seen.is_empty() { String::new() } else { format!(" [{}]", seen.join(", ")) }
}

/// `^[A-Z][A-Z0-9_]{2,63}$`
pub(crate) fn is_code_like(s: &str) -> bool {
    let b = s.as_bytes();
    (3..=64).contains(&b.len())
        && b[0].is_ascii_uppercase()
        && b.iter().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == b'_')
}

fn is_context_length(msg: &str) -> bool {
    let l = msg.to_lowercase();
    CONTEXT_PHRASES.iter().any(|p| l.contains(p))
}

fn body_message(body: &Value, secrets: &[&str]) -> String {
    let Some(m) = body.pointer("/error/message").and_then(Value::as_str) else { return String::new() };
    let redacted = safe_error_snippet(m.trim(), secrets);
    redacted.chars().take(1000).collect()
}

/// Map a failed HTTP response (status >= 400) to a typed error.
///
/// * 401/403 and 400 with `API_KEY_*` reasons -> [`NexuraError::ProviderAuth`]
/// * 429 -> [`NexuraError::ProviderRateLimited`] (`quota_exceeded` for per-day / exhausted quotas)
/// * >= 500 -> [`NexuraError::ProviderServer`]
/// * 4xx with a content-filter code -> [`NexuraError::ProviderContentFilter`]
/// * 400/413/422 mentioning the context window -> [`NexuraError::ProviderContextLength`]
/// * other 4xx -> [`NexuraError::ProviderClient`]
pub fn map_http_error(
    provider: &str,
    status: u16,
    retry_after_header: Option<Duration>,
    body_text: &str,
    ctx: &ErrorContext,
) -> NexuraError {
    let body: Value = serde_json::from_str(body_text).unwrap_or(Value::Null);
    let secrets: Vec<&str> = ctx.secrets.iter().map(String::as_str).collect();
    let codes = error_body_codes(&body);
    let codes_suffix = safe_codes(&codes);
    let label = if ctx.vertex_project.is_some() { "Vertex AI" } else { "Gemini" };

    let key_rejected = status == 400 && codes.iter().any(|c| AUTH_REASONS.contains(&c.as_str()));
    if status == 401 || status == 403 || key_rejected {
        let message = match &ctx.vertex_project {
            Some(p) => format!(
                "Vertex AI refused the request (HTTP {status}){codes_suffix} for project '{p}'. Check that the Vertex AI API is enabled in that project and that this identity has the 'Vertex AI User' role."
            ),
            None => format!("Gemini authentication failed: invalid API key or access denied{codes_suffix}"),
        };
        return NexuraError::ProviderAuth { provider: provider.into(), message };
    }

    if status == 429 {
        let retry_after = retry_after_header.or_else(|| google_retry_delay(&body));
        let quota = is_quota_code(&codes);
        let mut message = format!("{label} quota exhausted or rate limit reached (HTTP 429)");
        if quota {
            message.push_str(" [quota or spend limit exhausted; not retried]");
        }
        if let Some(r) = retry_after {
            message.push_str(&format!(" (retry after {:.0}s)", r.as_secs_f64()));
        }
        return NexuraError::ProviderRateLimited { provider: provider.into(), message, retry_after, quota_exceeded: quota };
    }

    if status >= 500 {
        return NexuraError::ProviderServer {
            provider: provider.into(),
            status,
            message: format!("{label} returned error HTTP {status}{codes_suffix}"),
        };
    }

    let detail = body_message(&body, &secrets);
    let mut message = format!("{label} returned error HTTP {status}{codes_suffix}");
    if !detail.is_empty() {
        message.push_str(": ");
        message.push_str(&detail);
    }
    if let Some(c) = codes.iter().find(|c| CONTENT_FILTER_CODES.contains(&c.to_lowercase().as_str())) {
        return NexuraError::ProviderContentFilter {
            provider: provider.into(),
            message: format!("{message} (blocked by the provider's content filter: {c})"),
        };
    }
    if matches!(status, 400 | 413 | 422) && is_context_length(&detail) {
        return NexuraError::ProviderContextLength { provider: provider.into(), message };
    }
    let code = codes.iter().find(|c| is_code_like(c)).cloned();
    NexuraError::ProviderClient { provider: provider.into(), status, message, code }
}

/// Map an in-stream `{"error": {...}}` chunk.
pub fn map_stream_error(provider: &str, chunk: &Value, ctx: &ErrorContext) -> NexuraError {
    let code = chunk.pointer("/error/code").and_then(Value::as_u64).unwrap_or(0) as u16;
    if code >= 400 {
        return map_http_error(provider, code, None, &chunk.to_string(), ctx);
    }
    let secrets: Vec<&str> = ctx.secrets.iter().map(String::as_str).collect();
    let msg = body_message(chunk, &secrets);
    NexuraError::ProviderResponse {
        provider: provider.into(),
        message: format!("stream error: {}", if msg.is_empty() { "unknown error" } else { &msg }),
    }
}

/// Typed error for a prompt Gemini blocked (`promptFeedback.blockReason` set, no candidates).
pub fn blocked_prompt_error(provider: &str, data: &Value) -> Option<NexuraError> {
    let reason = data.pointer("/promptFeedback/blockReason")?.as_str().filter(|r| !r.is_empty())?;
    let safe = if is_code_like(reason) { reason } else { "BLOCKED" };
    Some(NexuraError::ProviderContentFilter {
        provider: provider.into(),
        message: format!("Gemini blocked the prompt (promptFeedback.blockReason: {safe})"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ctx() -> ErrorContext {
        ErrorContext { vertex_project: None, secrets: vec!["SECRETKEY".into()] }
    }

    #[test]
    fn invalid_key_400_is_auth() {
        let body = json!({"error": {"code": 400, "message": "API key not valid. SECRETKEY", "status": "INVALID_ARGUMENT",
            "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]}});
        let e = map_http_error("gemini", 400, None, &body.to_string(), &ctx());
        assert!(matches!(e, NexuraError::ProviderAuth { .. }), "{e:?}");
        assert!(!e.to_string().contains("SECRETKEY"));
        assert!(e.to_string().contains("API_KEY_INVALID"));
    }

    #[test]
    fn permission_denied_403_is_auth() {
        let body = json!({"error": {"code": 403, "message": "nope", "status": "PERMISSION_DENIED"}});
        let e = map_http_error("gemini", 403, None, &body.to_string(), &ctx());
        assert!(matches!(e, NexuraError::ProviderAuth { .. }));
        assert!(e.to_string().contains("PERMISSION_DENIED"));
    }

    #[test]
    fn vertex_403_hints_at_project() {
        let c = ErrorContext { vertex_project: Some("proj-1".into()), secrets: vec![] };
        let e = map_http_error("vertex", 403, None, "{}", &c);
        assert!(e.to_string().contains("proj-1"));
        assert!(e.to_string().contains("Vertex AI User"));
    }

    #[test]
    fn invalid_argument_400_is_client_error_with_message() {
        let body = json!({"error": {"code": 400, "message": "Unknown name \"foo\" at 'tools'", "status": "INVALID_ARGUMENT"}});
        match map_http_error("gemini", 400, None, &body.to_string(), &ctx()) {
            NexuraError::ProviderClient { status, message, code, .. } => {
                assert_eq!(status, 400);
                assert!(message.contains("Unknown name"));
                assert_eq!(code.as_deref(), Some("INVALID_ARGUMENT"));
            }
            e => panic!("{e:?}"),
        }
    }

    #[test]
    fn rate_limit_with_retry_info() {
        let body = json!({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "slow down",
            "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}]}});
        match map_http_error("gemini", 429, None, &body.to_string(), &ctx()) {
            NexuraError::ProviderRateLimited { retry_after, quota_exceeded, .. } => {
                assert_eq!(retry_after, Some(Duration::from_secs(37)));
                assert!(!quota_exceeded);
            }
            e => panic!("{e:?}"),
        }
    }

    #[test]
    fn header_retry_after_wins_and_daily_quota_detected() {
        let body = json!({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "q",
            "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "5s"}]}});
        match map_http_error("gemini", 429, Some(Duration::from_secs(2)), &body.to_string(), &ctx()) {
            e @ NexuraError::ProviderRateLimited { quota_exceeded: true, .. } => {
                assert_eq!(e.retry_after(), Some(Duration::from_secs(2)));
                assert!(!e.is_retryable());
                assert_eq!(e.code(), "PROVIDER_QUOTA_EXCEEDED");
            }
            e => panic!("{e:?}"),
        }
    }

    #[test]
    fn server_errors() {
        for s in [500u16, 503, 504] {
            let body = json!({"error": {"code": s, "status": "UNAVAILABLE", "message": "overloaded"}});
            let e = map_http_error("gemini", s, None, &body.to_string(), &ctx());
            assert!(matches!(e, NexuraError::ProviderServer { status, .. } if status == s));
            assert!(e.is_retryable());
        }
    }

    #[test]
    fn context_length_detected() {
        let body = json!({"error": {"code": 400, "status": "INVALID_ARGUMENT",
            "message": "The input token count (2000000) exceeds the maximum number of tokens allowed (1048575)."}});
        let e = map_http_error("gemini", 400, None, &body.to_string(), &ctx());
        assert!(matches!(e, NexuraError::ProviderContextLength { .. }));
    }

    #[test]
    fn blocked_prompt() {
        let d = json!({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}});
        let e = blocked_prompt_error("gemini", &d).unwrap();
        assert!(matches!(e, NexuraError::ProviderContentFilter { .. }));
        assert!(e.to_string().contains("PROHIBITED_CONTENT"));
        assert!(blocked_prompt_error("gemini", &json!({"promptFeedback": {}})).is_none());
        let weird = json!({"promptFeedback": {"blockReason": "evil text here"}});
        assert!(blocked_prompt_error("gemini", &weird).unwrap().to_string().contains("BLOCKED"));
    }

    #[test]
    fn stream_error_chunk() {
        let chunk = json!({"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}});
        assert!(matches!(map_stream_error("gemini", &chunk, &ctx()), NexuraError::ProviderServer { .. }));
        let odd = json!({"error": {"message": "weird"}});
        assert!(matches!(map_stream_error("gemini", &odd, &ctx()), NexuraError::ProviderResponse { .. }));
    }
}
