//! SageMaker wire helpers: error mapping, response-stream decoding and JSON record splitting.

use std::time::Duration;

use bytes::Bytes;
use futures::{Stream, StreamExt};
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{safe_error_snippet, ByteStream};
use serde_json::Value;

use crate::error::is_context_length_message;
use crate::eventstream::{EventMessage, EventStreamDecoder};

/// Provider label for completion/embedding errors.
pub const PROVIDER: &str = "sagemaker";

fn norm(name: &str) -> String {
    let n = name.rsplit('#').next().unwrap_or(name);
    n.split(':').next().unwrap_or(n).to_lowercase()
}

/// Typed error for a modeled SageMaker exception. Names come from `x-amzn-errortype`, `__type`, or
/// an event-stream `:exception-type` (`ModelStreamError`, `InternalStreamFailure`, ...). Docs:
/// <https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html#API_runtime_InvokeEndpoint_Errors>.
pub fn classify(provider: &str, exception: Option<&str>, status: u16, message: &str, retry_after: Option<Duration>) -> NexuraError {
    let (provider, message) = (provider.to_string(), message.to_string());
    let name = exception.map(norm).unwrap_or_default();
    match name.as_str() {
        "throttlingexception" | "modelnotreadyexception" => NexuraError::ProviderRateLimited { provider, message, retry_after, quota_exceeded: false },
        "accessdeniedexception" | "unrecognizedclientexception" | "expiredtokenexception" | "invalidsignatureexception" | "missingauthenticationtoken" => {
            NexuraError::ProviderAuth { provider, message }
        }
        "validationerror" | "validationexception" => {
            if is_context_length_message(&message) {
                NexuraError::ProviderContextLength { provider, message }
            } else {
                NexuraError::ProviderClient { provider, status: if status >= 400 { status } else { 400 }, message, code: exception.map(str::to_string) }
            }
        }
        "modelerror" => {
            if is_context_length_message(&message) {
                NexuraError::ProviderContextLength { provider, message }
            } else {
                NexuraError::ProviderServer { provider, status: if status >= 400 { status } else { 424 }, message }
            }
        }
        "internalfailure" | "internalstreamfailure" | "internaldependencyexception" | "serviceunavailable" => {
            NexuraError::ProviderServer { provider, status: if status >= 400 { status } else { 500 }, message }
        }
        "modelstreamerror" => NexuraError::ProviderServer { provider, status: 502, message },
        _ => match status {
            401 | 403 => NexuraError::ProviderAuth { provider, message },
            429 => NexuraError::ProviderRateLimited { provider, message, retry_after, quota_exceeded: false },
            s if s >= 500 => NexuraError::ProviderServer { provider, status: s, message },
            s => {
                if matches!(s, 400 | 413 | 422) && is_context_length_message(&message) {
                    NexuraError::ProviderContextLength { provider, message }
                } else {
                    NexuraError::ProviderClient { provider, status: s, message, code: exception.map(str::to_string) }
                }
            }
        },
    }
}

/// Typed error for a failed HTTP response (`error_type` is the `x-amzn-errortype` header).
pub fn map_http_error(status: u16, error_type: Option<&str>, retry_after: Option<Duration>, body: &str, secrets: &[&str]) -> NexuraError {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let body_type = parsed.as_ref().and_then(|v| v.get("__type").and_then(Value::as_str)).map(String::from);
    let msg = parsed
        .as_ref()
        .and_then(|v| {
            v.get("message")
                .or_else(|| v.get("Message"))
                .or_else(|| v.get("OriginalMessage"))
                .or_else(|| v.pointer("/error/message"))
                .or_else(|| v.get("error"))
                .and_then(Value::as_str)
                .map(String::from)
        })
        .unwrap_or_else(|| body.to_string());
    let exception = error_type.map(String::from).or(body_type);
    let snippet = safe_error_snippet(&msg, secrets);
    let message = match &exception {
        Some(e) => format!("{}: {snippet}", e.rsplit('#').next().unwrap_or(e).split(':').next().unwrap_or(e)),
        None => snippet,
    };
    classify(PROVIDER, exception.as_deref(), status, &message, retry_after)
}

/// Typed error for an in-band error record (`{"error": ...}` / `error_msg`): status 429 for
/// overloaded, 422 for validation-style errors, else 500.
pub fn record_error(provider: &str, record: &Value) -> NexuraError {
    let text = record
        .pointer("/error/message")
        .or_else(|| record.get("error"))
        .or_else(|| record.pointer("/token/error_msg"))
        .or_else(|| record.get("message"))
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| safe_error_snippet(&record.to_string(), &[]));
    let status = record
        .pointer("/error/code")
        .and_then(Value::as_u64)
        .or_else(|| record.get("code").and_then(Value::as_u64))
        .map(|s| s as u16)
        .or(match record.get("error_type").and_then(Value::as_str) {
            Some("overloaded") => Some(429),
            Some("validation") | Some("template_error") | Some("missing_template_variable") | Some("tool_error") => Some(422),
            _ => None,
        })
        .filter(|s| matches!(s, 400 | 401 | 403 | 404 | 422 | 429))
        .unwrap_or(500);
    classify(provider, None, status, &format!("SageMaker endpoint streamed an error: {}", safe_error_snippet(&text, &[])), None)
}

fn exception_error(provider: &str, msg: &EventMessage) -> NexuraError {
    let ty = msg.exception_type().or_else(|| msg.error_code()).unwrap_or("UnknownException");
    let v: Option<Value> = serde_json::from_slice(&msg.payload).ok();
    let text = v
        .as_ref()
        .and_then(|v| v.get("Message").or_else(|| v.get("message")).and_then(Value::as_str).map(String::from))
        .unwrap_or_else(|| String::from_utf8_lossy(&msg.payload).into_owned());
    let code = v.as_ref().and_then(|v| v.get("ErrorCode").and_then(Value::as_str)).map(|c| format!(" ({c})")).unwrap_or_default();
    let status = if norm(ty) == "validationerror" { 400 } else { 0 };
    classify(provider, Some(ty), status, &format!("{ty}{code}: {}", safe_error_snippet(&text, &[])), None)
}

/// Decode the `InvokeEndpointWithResponseStream` AWS event stream into the container's raw byte
/// chunks. The `PayloadPart` event's payload is the container output verbatim (the `Bytes` member
/// is the event payload blob, not a JSON wrapper); `ModelStreamError` / `InternalStreamFailure`
/// exceptions become errors.
pub fn payload_stream(body: ByteStream, provider: &'static str) -> impl Stream<Item = Result<Bytes>> + Send {
    async_stream::try_stream! {
        let mut body = body;
        let mut dec = EventStreamDecoder::new();
        while let Some(chunk) = body.next().await {
            let chunk = chunk?;
            for msg in dec.feed(&chunk)? {
                match msg.message_type().unwrap_or("event") {
                    "exception" | "error" => Err(exception_error(provider, &msg))?,
                    _ => {
                        if !msg.payload.is_empty() {
                            yield Bytes::from(msg.payload);
                        }
                    }
                }
            }
        }
        if dec.pending() > 0 {
            Err(NexuraError::ProviderResponse { provider: provider.into(), message: "stream ended mid-message".into() })?;
        }
    }
}

/// Re-frame container output as SSE for the OpenAI-style decoder: lines already framed
/// (`data:`, comments, blanks) pass through, bare JSON lines get a `data: ` prefix and a blank line.
pub fn sse_reframe(body: impl Stream<Item = Result<Bytes>> + Send + 'static) -> ByteStream {
    Box::pin(async_stream::try_stream! {
        let mut body = Box::pin(body);
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = body.next().await {
            buf.extend_from_slice(&chunk?);
            while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                yield reframe_line(&line);
            }
        }
        if !buf.is_empty() {
            let mut line = buf;
            line.push(b'\n');
            yield reframe_line(&line);
        }
    })
}

fn reframe_line(line: &[u8]) -> Bytes {
    let trimmed = line.iter().copied().skip_while(|b| b.is_ascii_whitespace()).collect::<Vec<u8>>();
    if trimmed.first() == Some(&b'{') {
        let mut out = b"data: ".to_vec();
        out.extend_from_slice(trimmed.trim_ascii_end());
        out.extend_from_slice(b"\n\n");
        Bytes::from(out)
    } else {
        Bytes::copy_from_slice(line)
    }
}

/// Splits a byte stream of concatenated JSON records (possibly SSE-framed with `data:`) into
/// values. Parts may cut a record anywhere, including inside a UTF-8 sequence.
#[derive(Debug, Default)]
pub struct RecordBuffer {
    buf: Vec<u8>,
}

impl RecordBuffer {
    /// New empty buffer.
    pub fn new() -> Self {
        Self::default()
    }

    fn strip_framing(&mut self) {
        loop {
            let n = self.buf.iter().take_while(|b| b.is_ascii_whitespace()).count();
            if n > 0 {
                self.buf.drain(..n);
            }
            if self.buf.starts_with(b"data:") {
                self.buf.drain(..5);
            } else if self.buf.starts_with(b"[DONE]") {
                self.buf.drain(..6);
            } else if self.buf.starts_with(b"event:") || self.buf.starts_with(b":") {
                match self.buf.iter().position(|b| *b == b'\n') {
                    Some(p) => {
                        self.buf.drain(..=p);
                    }
                    None => return,
                }
            } else {
                return;
            }
        }
    }

    /// Feed bytes; returns every complete record now available.
    pub fn feed(&mut self, data: &[u8]) -> Vec<Value> {
        self.buf.extend_from_slice(data);
        let mut out = Vec::new();
        loop {
            self.strip_framing();
            if self.buf.is_empty() {
                break;
            }
            let mut it = serde_json::Deserializer::from_slice(&self.buf).into_iter::<Value>();
            match it.next() {
                Some(Ok(v)) => {
                    let used = it.byte_offset();
                    self.buf.drain(..used);
                    out.push(v);
                }
                Some(Err(e)) if e.is_eof() => break,
                Some(Err(_)) => {
                    // Not JSON: drop the current line so one bad record cannot wedge the stream.
                    match self.buf.iter().position(|b| *b == b'\n') {
                        Some(p) => {
                            self.buf.drain(..=p);
                        }
                        None => break,
                    }
                }
                None => break,
            }
        }
        out
    }

    /// At end of stream: error when a JSON record was left incomplete.
    pub fn finish(&mut self) -> Result<()> {
        self.strip_framing();
        if matches!(self.buf.first(), Some(b'{') | Some(b'[')) {
            return Err(NexuraError::ProviderResponse {
                provider: PROVIDER.into(),
                message: format!("SageMaker stream ended inside a record, {} bytes into it", self.buf.len()),
            });
        }
        Ok(())
    }
}
