//! Error mapping for Bedrock Runtime.
//!
//! Errors are modeled exceptions: HTTP responses carry the exception name in the
//! `x-amzn-errortype` header (and `{"message": ...}` in the body); streams carry them as event-stream
//! `exception` messages. Docs: <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html#API_runtime_Converse_Errors>.

use std::time::Duration;

use nexura_core::error::NexuraError;
use nexura_core::http::safe_error_snippet;
use serde_json::Value;

/// Provider label used in every error.
pub const PROVIDER: &str = "bedrock";

const CONTEXT_PHRASES: &[&str] = &[
    "too long",
    "too many input tokens",
    "input is too long",
    "context length",
    "context window",
    "exceeds the maximum number of tokens",
    "prompt is too long",
    "maximum context",
    "input token count",
];

/// True when a `ValidationException` message means the input exceeded the context window.
pub fn is_context_length_message(message: &str) -> bool {
    let l = message.to_lowercase();
    CONTEXT_PHRASES.iter().any(|p| l.contains(p))
}

/// Normalise an exception name: strips a `#` namespace prefix and `:url` suffix, lower-first-char,
/// so `ThrottlingException`, `throttlingException` and `com.amazon...#ThrottlingException:http://...`
/// compare equal.
fn normalize(name: &str) -> String {
    let n = name.rsplit('#').next().unwrap_or(name);
    let n = n.split(':').next().unwrap_or(n);
    n.to_lowercase()
}

/// Map a modeled exception (HTTP error or stream exception) to a typed error.
///
/// * `ThrottlingException` -> rate limited (`ServiceQuotaExceededException` -> quota exhausted);
/// * `AccessDeniedException`, `UnrecognizedClientException`, expired/invalid credential errors -> auth;
/// * `ValidationException` -> context length when the message says the input is too long, else client;
/// * `ModelNotReadyException`, `ServiceUnavailableException`, `InternalServerException`,
///   `ModelTimeoutException`, `ModelErrorException`, `ModelStreamErrorException` -> server;
/// * `ResourceNotFoundException` -> client (404).
pub fn classify(exception: Option<&str>, status: u16, message: &str, retry_after: Option<Duration>) -> NexuraError {
    let provider = PROVIDER.to_string();
    let message = message.to_string();
    let name = exception.map(normalize).unwrap_or_default();
    match name.as_str() {
        "throttlingexception" | "toomanyrequestsexception" | "throttledexception" | "requestlimitexceeded" => {
            NexuraError::ProviderRateLimited { provider, message, retry_after, quota_exceeded: false }
        }
        "servicequotaexceededexception" => NexuraError::ProviderRateLimited { provider, message, retry_after, quota_exceeded: true },
        "accessdeniedexception" | "unrecognizedclientexception" | "expiredtokenexception" | "invalidsignatureexception"
        | "incompletesignature" | "missingauthenticationtoken" | "invalidclienttokenid" | "unauthorizedexception"
        | "signaturedoesnotmatch" => NexuraError::ProviderAuth { provider, message },
        "validationexception" => {
            if is_context_length_message(&message) {
                NexuraError::ProviderContextLength { provider, message }
            } else {
                NexuraError::ProviderClient { provider, status: if status >= 400 { status } else { 400 }, message, code: exception.map(normalize_name) }
            }
        }
        "modelnotreadyexception" | "serviceunavailableexception" | "internalserverexception" | "modeltimeoutexception"
        | "modelerrorexception" | "modelstreamerrorexception" | "internalfailure" => {
            NexuraError::ProviderServer { provider, status: if status >= 400 { status } else { 500 }, message }
        }
        "resourcenotfoundexception" => NexuraError::ProviderClient { provider, status: 404, message, code: exception.map(normalize_name) },
        _ => match status {
            401 | 403 => NexuraError::ProviderAuth { provider, message },
            429 => NexuraError::ProviderRateLimited { provider, message, retry_after, quota_exceeded: false },
            s if s >= 500 => NexuraError::ProviderServer { provider, status: s, message },
            408 => NexuraError::ProviderServer { provider, status: 408, message },
            s => {
                if matches!(s, 400 | 413) && is_context_length_message(&message) {
                    NexuraError::ProviderContextLength { provider, message }
                } else {
                    NexuraError::ProviderClient { provider, status: s, message, code: exception.map(normalize_name) }
                }
            }
        },
    }
}

fn normalize_name(name: &str) -> String {
    let n = name.rsplit('#').next().unwrap_or(name);
    n.split(':').next().unwrap_or(n).to_string()
}

/// Build the typed error for a failed HTTP response. `error_type` is the `x-amzn-errortype`
/// header; credentials in `secrets` are redacted from the message.
pub fn from_http_error(status: u16, error_type: Option<&str>, retry_after: Option<Duration>, body: &str, secrets: &[&str]) -> NexuraError {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let body_type = parsed.as_ref().and_then(|v| v.get("__type").or_else(|| v.get("code")).and_then(Value::as_str)).map(String::from);
    let msg = parsed
        .as_ref()
        .and_then(|v| v.get("message").or_else(|| v.get("Message")).and_then(Value::as_str).map(String::from))
        .unwrap_or_else(|| body.to_string());
    let exception = error_type.map(String::from).or(body_type);
    let snippet = safe_error_snippet(&msg, secrets);
    let message = match &exception {
        Some(e) => format!("{}: {snippet}", normalize_name(e)),
        None => snippet,
    };
    classify(exception.as_deref(), status, &message, retry_after)
}

/// Build the typed error for an event-stream `exception` message (`:exception-type` + JSON payload).
pub fn from_stream_exception(exception_type: &str, payload: &[u8], secrets: &[&str]) -> NexuraError {
    let v: Option<Value> = serde_json::from_slice(payload).ok();
    let msg = v
        .as_ref()
        .and_then(|v| v.get("message").and_then(Value::as_str).map(String::from))
        .unwrap_or_else(|| String::from_utf8_lossy(payload).into_owned());
    let message = format!("{exception_type}: {}", safe_error_snippet(&msg, secrets));
    let status = match normalize(exception_type).as_str() {
        "validationexception" => 400,
        "throttlingexception" => 429,
        "serviceunavailableexception" => 503,
        "modelstreamerrorexception" => 424,
        _ => 500,
    };
    classify(Some(exception_type), status, &message, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn http(status: u16, ty: &str, msg: &str) -> NexuraError {
        from_http_error(status, Some(ty), None, &format!(r#"{{"message":"{msg}"}}"#), &[])
    }

    #[test]
    fn throttling_is_rate_limit_with_retry_after() {
        let e = from_http_error(429, Some("ThrottlingException:http://internal.amazon.com/coral/"), Some(Duration::from_secs(2)), r#"{"message":"Too many requests"}"#, &[]);
        assert!(matches!(&e, NexuraError::ProviderRateLimited { quota_exceeded: false, .. }));
        assert_eq!(e.retry_after(), Some(Duration::from_secs(2)));
        assert!(e.is_retryable());
        assert!(e.to_string().contains("ThrottlingException: Too many requests"));
        assert!(matches!(http(429, "ServiceQuotaExceededException", "quota"), NexuraError::ProviderRateLimited { quota_exceeded: true, .. }));
    }

    #[test]
    fn auth_errors() {
        for ty in ["AccessDeniedException", "UnrecognizedClientException", "ExpiredTokenException", "InvalidSignatureException"] {
            assert!(matches!(http(403, ty, "denied"), NexuraError::ProviderAuth { .. }), "{ty}");
        }
        assert!(matches!(from_http_error(403, None, None, "{}", &[]), NexuraError::ProviderAuth { .. }));
    }

    #[test]
    fn validation_and_context_length() {
        assert!(matches!(http(400, "ValidationException", "Input is too long for requested model."), NexuraError::ProviderContextLength { .. }));
        assert!(matches!(
            http(400, "ValidationException", "The provided model identifier is invalid."),
            NexuraError::ProviderClient { status: 400, .. }
        ));
        assert!(matches!(http(404, "ResourceNotFoundException", "no model"), NexuraError::ProviderClient { status: 404, .. }));
    }

    #[test]
    fn server_side_exceptions() {
        assert!(matches!(http(429, "ModelNotReadyException", "warming"), NexuraError::ProviderServer { status: 429, .. }));
        assert!(matches!(http(503, "ServiceUnavailableException", "x"), NexuraError::ProviderServer { status: 503, .. }));
        assert!(matches!(http(500, "InternalServerException", "x"), NexuraError::ProviderServer { status: 500, .. }));
        assert!(matches!(http(408, "ModelTimeoutException", "x"), NexuraError::ProviderServer { status: 408, .. }));
        assert!(matches!(http(424, "ModelErrorException", "x"), NexuraError::ProviderServer { status: 424, .. }));
        assert!(http(503, "ServiceUnavailableException", "x").is_retryable());
    }

    #[test]
    fn untyped_falls_back_to_status_and_redacts() {
        assert!(matches!(from_http_error(502, None, None, "bad gateway", &[]), NexuraError::ProviderServer { status: 502, .. }));
        let e = from_http_error(403, None, None, r#"{"message":"bad token sekret-token"}"#, &["sekret-token"]);
        assert!(!e.to_string().contains("sekret-token"));
        let e = from_http_error(400, None, None, r#"{"__type":"com.amazon#ValidationException","message":"prompt is too long"}"#, &[]);
        assert!(matches!(e, NexuraError::ProviderContextLength { .. }));
    }

    #[test]
    fn stream_exceptions() {
        let e = from_stream_exception("throttlingException", br#"{"message":"slow"}"#, &[]);
        assert!(matches!(e, NexuraError::ProviderRateLimited { .. }));
        assert!(matches!(from_stream_exception("validationException", br#"{"message":"bad"}"#, &[]), NexuraError::ProviderClient { status: 400, .. }));
        assert!(matches!(from_stream_exception("internalServerException", b"{}", &[]), NexuraError::ProviderServer { status: 500, .. }));
        assert!(matches!(from_stream_exception("serviceUnavailableException", b"{}", &[]), NexuraError::ProviderServer { status: 503, .. }));
        assert!(matches!(from_stream_exception("modelStreamErrorException", b"{}", &[]), NexuraError::ProviderServer { status: 424, .. }));
        assert!(matches!(from_stream_exception("validationException", br#"{"message":"input is too long"}"#, &[]), NexuraError::ProviderContextLength { .. }));
    }
}
